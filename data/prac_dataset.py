"""Stage-2 16-slice slab Dataset and patient-epoch BatchSampler for PRAC-2.5D v3.2.6.

Implements Sections 1.1, 3.2, 3.4, and 7 (Stage-2 training schedule & multi-tile
ROI selection) while leaving ``data/dataset.py`` intact for ``M0_raw``.
"""

from collections import OrderedDict
import logging
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from models.stage1_localizer import prepare_stage1_input_tensor

from data.prac_preprocessing import (
    apply_2d_spatial_transform_to_stack,
    apply_delta_hu_normalization,
    build_full_image_xy_tile_grid,
    build_hu_windows,
    build_xy_tile_grid,
    compute_halo_sizes,
    compute_online_3d_sdf_and_edge,
    get_z_slab_plan,
    load_cached_mask,
    load_cached_patient,
    sample_2d_spatial_transform_params,
    slice_3d_halo_with_zero_pad,
    slice_xy_with_zero_pad,
)


logger = logging.getLogger(__name__)


def _check_tile_has_label(
    mask_zyx: np.ndarray,
    z0: int,
    slab_depth: int,
    y0: int,
    x0: int,
    crop_h: int,
    crop_w: int,
    min_label: int,
) -> tuple[bool, bool]:
    """Return (has_label_ge_min, has_tumor) inside the candidate slab+tile."""
    d = mask_zyx.shape[0]
    zs = max(0, int(z0))
    ze = min(d, int(z0) + int(slab_depth))
    if ze <= zs:
        return False, False
    sub = slice_xy_with_zero_pad(
        mask_zyx[zs:ze], y0=y0, x0=x0, crop_h=crop_h, crop_w=crop_w
    )
    has_target = bool(np.any(sub >= min_label))
    has_tumor = bool(np.any(sub == 2))
    return has_target, has_tumor


def select_training_slab_and_tile(
    mask_zyx: np.ndarray,
    roi_info: dict[str, Any],
    want_tumor: bool,
    rng: np.random.Generator,
    slab_depth: int = 16,
    crop_size: Tuple[int, int] = (192, 192),
    tile_stride: int = 96,
    roi_margin_px: int = 30,
    fallback_margin_px: int = 48,
    tumor_center_jitter: int = 4,
) -> Optional[dict[str, Any]]:
    """Select (z0, y0, x0) for one training slab following Section 7 multi-tile rules.

    Returns ``None`` if no eligible tumor/pancreas-containing tile exists even
    after expanded (+48 px) and full-image fallback (caller must resample).
    """
    d, h_res, w_res = mask_zyx.shape
    crop_h, crop_w = int(crop_size[0]), int(crop_size[1])

    loc_failed = bool(roi_info.get("localization_failed", False))
    if loc_failed:
        z_start, z_end = 0, d - 1
        bbox_yxyx = (0, h_res - 1, 0, w_res - 1)
    else:
        z_start = max(0, int(roi_info["z_start"]))
        z_end = min(d - 1, int(roi_info["z_end"]))
        bbox_yxyx = tuple(int(v) for v in roi_info["bbox_yxyx"])

    z_plan = get_z_slab_plan(
        z_start=z_start, z_end=z_end, depth_d=d, slab_depth=slab_depth
    )
    train_starts = z_plan["train_starts"]

    if want_tumor:
        fg_slices = np.where(np.any(mask_zyx == 2, axis=(1, 2)))[0]
    else:
        fg_slices = np.where(np.any(mask_zyx >= 1, axis=(1, 2)))[0]

    if len(fg_slices) == 0:
        return None

    # Sample Z slab start: tumor-positive slabs center +/- 4 slices when possible
    if z_plan["case"] == "A":
        in_roi_fg = [int(z) for z in fg_slices if z_start <= z <= z_end]
        if want_tumor and in_roi_fg:
            z_c = int(rng.choice(in_roi_fg))
            jitter = int(rng.integers(-tumor_center_jitter, tumor_center_jitter + 1))
            s_desired = z_c + jitter - (slab_depth // 2 - 1)
            z0 = int(np.clip(s_desired, train_starts[0], train_starts[-1]))
        elif not want_tumor and in_roi_fg:
            pan_only_fg = [
                int(z)
                for z in in_roi_fg
                if not np.any(mask_zyx[z] == 2)
            ]
            pool = pan_only_fg if pan_only_fg else in_roi_fg
            z_c = int(rng.choice(pool))
            s_desired = z_c - (slab_depth // 2 - 1)
            z0 = int(np.clip(s_desired, train_starts[0], train_starts[-1]))
        else:
            z0 = int(rng.choice(train_starts))
    else:
        z0 = int(train_starts[0])

    min_label = 2 if want_tumor else 1

    def _filter_tiles(
        tiles: Sequence[Tuple[int, int]], z_origin: int
    ) -> list[Tuple[int, int]]:
        eligible: list[Tuple[int, int]] = []
        pan_only_eligible: list[Tuple[int, int]] = []
        for y0, x0 in tiles:
            has_tgt, has_tum = _check_tile_has_label(
                mask_zyx, z_origin, slab_depth, y0, x0, crop_h, crop_w, min_label
            )
            if has_tgt:
                eligible.append((y0, x0))
                if not want_tumor and not has_tum:
                    pan_only_eligible.append((y0, x0))
        if not want_tumor and pan_only_eligible:
            return pan_only_eligible
        return eligible

    # Tier 1: Stage-1 ROI (+30 px margin)
    if loc_failed:
        roi_tiles = build_full_image_xy_tile_grid(
            (h_res, w_res), tile_size=crop_h, stride=tile_stride
        )
        tier = "stage1_full_fallback"
    else:
        roi_tiles, _ = build_xy_tile_grid(
            bbox_yxyx,
            (h_res, w_res),
            margin_px=roi_margin_px,
            tile_size=crop_h,
            stride=tile_stride,
        )
        tier = "stage1_roi"

    candidates = _filter_tiles(roi_tiles, z0)
    if candidates:
        y0, x0 = candidates[int(rng.integers(len(candidates)))]
        return {"z0": z0, "y0": y0, "x0": x0, "fallback_tier": tier}

    # Tier 2: Expanded Stage-1 ROI (+48 px margin)
    if not loc_failed:
        exp_tiles, _ = build_xy_tile_grid(
            bbox_yxyx,
            (h_res, w_res),
            margin_px=fallback_margin_px,
            tile_size=crop_h,
            stride=tile_stride,
        )
        candidates = _filter_tiles(exp_tiles, z0)
        if candidates:
            y0, x0 = candidates[int(rng.integers(len(candidates)))]
            return {"z0": z0, "y0": y0, "x0": x0, "fallback_tier": "expanded_48px"}

    # Tier 3: Deterministic full-image 192x192 XY tiling grid over (H_res, W_res)
    full_tiles = build_full_image_xy_tile_grid(
        (h_res, w_res), tile_size=crop_h, stride=tile_stride
    )
    candidates = _filter_tiles(full_tiles, z0)
    if candidates:
        y0, x0 = candidates[int(rng.integers(len(candidates)))]
        return {"z0": z0, "y0": y0, "x0": x0, "fallback_tier": "full_image"}

    return None


class PRACSlabBatchSampler(Sampler[list[tuple[int, bool, int]]]):
    """Shuffles training patients per epoch and yields 2 slabs/patient (75% tumor / 25% pancreas)."""

    def __init__(
        self,
        num_patients: int,
        tumor_patient_indices: Sequence[int],
        pancreas_patient_indices: Sequence[int],
        batch_size: int = 2,
        slabs_per_patient: int = 2,
        tumor_slab_prob: float = 0.75,
        seed: int = 42,
    ) -> None:
        if num_patients <= 0:
            raise ValueError("num_patients must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if not pancreas_patient_indices:
            raise ValueError("At least one pancreas-containing patient is required.")

        self.num_patients = int(num_patients)
        self.tumor_patient_indices = list(int(i) for i in tumor_patient_indices)
        self.pancreas_patient_indices = list(int(i) for i in pancreas_patient_indices)
        self.tumor_set = set(self.tumor_patient_indices)
        self.pancreas_set = set(self.pancreas_patient_indices)
        self.batch_size = int(batch_size)
        self.slabs_per_patient = int(slabs_per_patient)
        self.tumor_slab_prob = float(tumor_slab_prob)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _plan_epoch_batches(
        self, epoch: int
    ) -> list[list[tuple[int, bool, int]]]:
        rng = np.random.default_rng(self.seed + int(epoch) * 1009)
        order = list(range(self.num_patients))
        rng.shuffle(order)

        total_slots = self.num_patients * self.slabs_per_patient
        if self.tumor_patient_indices:
            n_tumor = int(round(total_slots * self.tumor_slab_prob))
        else:
            n_tumor = 0

        want_tumor_flags = [True] * n_tumor + [False] * (total_slots - n_tumor)
        rng.shuffle(want_tumor_flags)

        requests: list[tuple[int, bool, int]] = []
        slot_idx = 0
        for p_idx in order:
            for _ in range(self.slabs_per_patient):
                want_tum = want_tumor_flags[slot_idx]
                slot_idx += 1
                chosen_p = p_idx
                if want_tum and chosen_p not in self.tumor_set:
                    chosen_p = self.tumor_patient_indices[
                        int(rng.integers(len(self.tumor_patient_indices)))
                    ]
                elif (not want_tum) and chosen_p not in self.pancreas_set:
                    chosen_p = self.pancreas_patient_indices[
                        int(rng.integers(len(self.pancreas_patient_indices)))
                    ]
                sample_seed = int(rng.integers(0, 2**31 - 1))
                requests.append((chosen_p, want_tum, sample_seed))

        rng.shuffle(requests)
        return [
            requests[i : i + self.batch_size]
            for i in range(0, len(requests), self.batch_size)
        ]

    def __len__(self) -> int:
        total_slots = self.num_patients * self.slabs_per_patient
        return (total_slots + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[tuple[int, bool, int]]]:
        batches = self._plan_epoch_batches(self.epoch)
        self.epoch += 1
        yield from batches


class PRACStage2SlabDataset(Dataset):
    """Stage-2 16-slice slab Dataset with 3D XYZ-halo online SDF and raw-HU shift."""

    def __init__(
        self,
        patient_records: Sequence[dict[str, Any]],
        cache_dir: str | Path,
        roi_records: dict[str, dict[str, Any]],
        config: dict[str, Any],
        is_train: bool = True,
        cache_size: int = 16,
        compute_sdf: bool = True,
    ) -> None:
        self.patient_records = list(patient_records)
        self.cache_dir = Path(cache_dir)
        self.roi_records = roi_records
        self.config = config
        self.is_train = bool(is_train)
        self.cache_size = max(1, int(cache_size))
        self.compute_sdf = bool(compute_sdf)

        model_cfg = config.get("model", {})
        data_cfg = config.get("data", {})
        aug_cfg = config.get("augmentation", {})
        train_cfg = config.get("training", {})

        self.in_channels = int(model_cfg.get("in_channels", 3))
        self.slab_depth = int(data_cfg.get("slab_depth", 16))
        crop_sz = data_cfg.get("crop_size", [192, 192])
        self.crop_size = (int(crop_sz[0]), int(crop_sz[1]))
        self.tile_stride = int(data_cfg.get("tile_stride", 96))
        self.roi_margin_px = int(data_cfg.get("xy_roi_margin_px", 30))
        self.fallback_margin_px = int(data_cfg.get("xy_roi_fallback_margin_px", 48))
        self.tumor_center_jitter = int(data_cfg.get("tumor_center_jitter_slices", 4))
        self.sdf_halo_mm = float(data_cfg.get("sdf_halo_mm", 30.0))
        self.sdf_scale_mm = float(data_cfg.get("sdf_scale_mm", 10.0))
        self.inplane_mm = float(data_cfg.get("target_inplane_spacing_mm", [0.80, 0.80])[0])
        self.hu_clip_min = float(data_cfg.get("hu_clip_min", -150.0))
        self.seed = int(train_cfg.get("seed", 42))

        self.aug_enabled = bool(aug_cfg.get("enabled", True)) and self.is_train
        self.xy_flip_prob = float(aug_cfg.get("xy_flip_prob", 0.5))
        self.rotate_90_prob = float(aug_cfg.get("rotate_90_prob", 0.5))
        scale_r = aug_cfg.get("scale_range", [0.85, 1.15])
        self.scale_range = (float(scale_r[0]), float(scale_r[1]))
        self.elastic_warp = bool(aug_cfg.get("elastic_warp", True))
        hu_r = aug_cfg.get("hu_shift_range", [-10.0, 10.0])
        self.hu_shift_range = (float(hu_r[0]), float(hu_r[1]))
        dhu_s = aug_cfg.get("delta_hu_scale_jitter", [0.9, 1.1])
        self.delta_hu_scale_jitter = (float(dhu_s[0]), float(dhu_s[1]))
        dhu_b = aug_cfg.get("delta_hu_shift_jitter", [-0.05, 0.05])
        self.delta_hu_shift_jitter = (float(dhu_b[0]), float(dhu_b[1]))

        self._volume_cache: OrderedDict[
            int, tuple[np.ndarray, np.ndarray, dict[str, Any], Optional[np.ndarray]]
        ] = OrderedDict()

        # Scan cached masks once to know which patients are tumor-positive / pancreas-positive
        self.tumor_patient_indices: list[int] = []
        self.pancreas_patient_indices: list[int] = []
        for idx, rec in enumerate(self.patient_records):
            pid = str(rec["patient_id"])
            if pid not in self.roi_records:
                raise KeyError(f"Missing Stage-1 ROI entry for patient '{pid}'.")
            mask_arr = load_cached_mask(self.cache_dir, pid)
            if bool(np.any(mask_arr == 2)):
                self.tumor_patient_indices.append(idx)
            if bool(np.any(mask_arr >= 1)):
                self.pancreas_patient_indices.append(idx)

    def __len__(self) -> int:
        return len(self.patient_records)

    def _get_patient_data(
        self, patient_idx: int
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any], Optional[np.ndarray]]:
        if patient_idx in self._volume_cache:
            self._volume_cache.move_to_end(patient_idx)
            return self._volume_cache[patient_idx]

        pid = str(self.patient_records[patient_idx]["patient_id"])
        ct_zyx, mask_zyx, meta = load_cached_patient(self.cache_dir, pid, load_mask=True)
        if mask_zyx is None:
            raise FileNotFoundError(f"Cached mask missing for training patient '{pid}'.")

        delta_hu_vol: Optional[np.ndarray] = None
        if self.in_channels == 4:
            roi = self.roi_records[pid]
            mu_eff = float(roi.get("mu_eff", 85.0))
            sigma_eff = float(roi.get("sigma_eff", 25.0))
            delta_hu_vol = apply_delta_hu_normalization(ct_zyx, mu_eff, sigma_eff)

        entry = (ct_zyx, mask_zyx, meta, delta_hu_vol)
        self._volume_cache[patient_idx] = entry
        while len(self._volume_cache) > self.cache_size:
            self._volume_cache.popitem(last=False)
        return entry

    def __getitem__(
        self, request: int | tuple[int, bool, int]
    ) -> dict[str, Any]:
        if isinstance(request, tuple):
            patient_idx, want_tumor, sample_seed = (
                int(request[0]),
                bool(request[1]),
                int(request[2]),
            )
        else:
            patient_idx = int(request)
            want_tumor = patient_idx in set(self.tumor_patient_indices)
            sample_seed = self.seed + patient_idx

        rng = np.random.default_rng(sample_seed)
        selected = None
        chosen_p_idx = patient_idx
        chosen_want_tumor = want_tumor
        max_attempts = 8

        for attempt in range(max_attempts):
            ct_zyx, mask_zyx, meta, delta_hu_vol = self._get_patient_data(chosen_p_idx)
            pid = str(self.patient_records[chosen_p_idx]["patient_id"])
            roi = self.roi_records[pid]
            res = select_training_slab_and_tile(
                mask_zyx=mask_zyx,
                roi_info=roi,
                want_tumor=chosen_want_tumor,
                rng=rng,
                slab_depth=self.slab_depth,
                crop_size=self.crop_size,
                tile_stride=self.tile_stride,
                roi_margin_px=self.roi_margin_px,
                fallback_margin_px=self.fallback_margin_px,
                tumor_center_jitter=self.tumor_center_jitter,
            )
            if res is not None:
                selected = (ct_zyx, mask_zyx, meta, delta_hu_vol, pid, res)
                break

            logger.warning(
                "Localization failure on patient '%s' (want_tumor=%s, attempt=%d); resampling.",
                pid,
                chosen_want_tumor,
                attempt + 1,
            )
            pool = (
                self.tumor_patient_indices
                if chosen_want_tumor and self.tumor_patient_indices
                else self.pancreas_patient_indices
            )
            chosen_p_idx = pool[int(rng.integers(len(pool)))]

        if selected is None:
            raise RuntimeError(
                f"Failed to sample an eligible tile (want_tumor={want_tumor}) after {max_attempts} attempts."
            )

        ct_zyx, mask_zyx, meta, delta_hu_vol, pid, res = selected
        z0, y0, x0 = int(res["z0"]), int(res["y0"]), int(res["x0"])
        d, _, _ = ct_zyx.shape
        dz = float(meta["res_zooms"][2])
        crop_h, crop_w = self.crop_size

        h_z, h_xy = compute_halo_sizes(
            dz=dz, sdf_halo_mm=self.sdf_halo_mm, inplane_mm=self.inplane_mm
        )
        grid_h = crop_h + 2 * h_xy
        grid_w = crop_w + 2 * h_xy
        if grid_h != grid_w:
            raise ValueError(f"Expected square crop, got {self.crop_size}.")

        y_z_start = z0 - h_z if self.compute_sdf else z0
        y_z_end = z0 + self.slab_depth + h_z if self.compute_sdf else z0 + self.slab_depth
        y_ext = slice_3d_halo_with_zero_pad(
            mask_zyx,
            y_z_start,
            y_z_end,
            y0 - h_xy,
            y0 + crop_h + h_xy,
            x0 - h_xy,
            x0 + crop_w + h_xy,
        )

        # Pad out-of-bounds CT_raw with hu_clip_min (-150 HU) so [0,1] windows equal 0.0
        ct_raw_ext = np.full(
            (self.slab_depth, grid_h, grid_w),
            self.hu_clip_min,
            dtype=np.float32,
        )
        valid_z = np.zeros(self.slab_depth, dtype=bool)
        sz0, sz1 = max(0, z0), min(d, z0 + self.slab_depth)
        sy0, sy1 = max(0, y0 - h_xy), min(ct_zyx.shape[1], y0 + crop_h + h_xy)
        sx0, sx1 = max(0, x0 - h_xy), min(ct_zyx.shape[2], x0 + crop_w + h_xy)
        if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
            dz0, dz1 = sz0 - z0, (sz0 - z0) + (sz1 - sz0)
            dy0, dy1 = sy0 - (y0 - h_xy), (sy0 - (y0 - h_xy)) + (sy1 - sy0)
            dx0, dx1 = sx0 - (x0 - h_xy), (sx0 - (x0 - h_xy)) + (sx1 - sx0)
            ct_raw_ext[dz0:dz1, dy0:dy1, dx0:dx1] = ct_zyx[sz0:sz1, sy0:sy1, sx0:sx1]
            valid_z[dz0:dz1] = True

        delta_hu_ext: Optional[np.ndarray] = None
        if self.in_channels == 4:
            assert delta_hu_vol is not None
            delta_hu_ext = slice_3d_halo_with_zero_pad(
                delta_hu_vol,
                z0,
                z0 + self.slab_depth,
                y0 - h_xy,
                y0 + crop_h + h_xy,
                x0 - h_xy,
                x0 + crop_w + h_xy,
            )

        if self.aug_enabled:
            t_params = sample_2d_spatial_transform_params(
                grid_size=grid_h,
                rng=rng,
                xy_flip_prob=self.xy_flip_prob,
                rotate_90_prob=self.rotate_90_prob,
                scale_range=self.scale_range,
                elastic_warp=self.elastic_warp,
            )
            ct_raw_ext = apply_2d_spatial_transform_to_stack(
                ct_raw_ext, t_params, order=1, cval=self.hu_clip_min
            )
            y_ext = apply_2d_spatial_transform_to_stack(
                y_ext, t_params, order=0, cval=0
            )
            if delta_hu_ext is not None:
                delta_hu_ext = apply_2d_spatial_transform_to_stack(
                    delta_hu_ext, t_params, order=1, cval=0.0
                )
            delta_hu_shift = float(rng.uniform(*self.hu_shift_range))
            dhu_scale = float(rng.uniform(*self.delta_hu_scale_jitter))
            dhu_shift = float(rng.uniform(*self.delta_hu_shift_jitter))
        else:
            delta_hu_shift = 0.0
            dhu_scale = 1.0
            dhu_shift = 0.0

        if self.compute_sdf:
            y_crop, s_gt, y_edge = compute_online_3d_sdf_and_edge(
                y_ext=y_ext,
                valid_z=valid_z,
                h_z=h_z,
                h_xy=h_xy,
                dz=dz,
                crop_size=self.crop_size,
                inplane_mm=self.inplane_mm,
                sdf_scale_mm=self.sdf_scale_mm,
            )
        else:
            y_crop = y_ext[:, h_xy : h_xy + crop_h, h_xy : h_xy + crop_w].astype(
                np.int64, copy=True
            )
            y_crop[~valid_z] = 0
            s_gt = np.zeros((self.slab_depth, crop_h, crop_w), dtype=np.float32)
            y_edge = np.zeros((self.slab_depth, crop_h, crop_w), dtype=np.float32)

        ct_raw_crop = ct_raw_ext[:, h_xy : h_xy + crop_h, h_xy : h_xy + crop_w]
        ct_windows = build_hu_windows(ct_raw_crop, delta_hu=delta_hu_shift)

        if self.in_channels == 4:
            assert delta_hu_ext is not None
            dhu_crop = delta_hu_ext[:, h_xy : h_xy + crop_h, h_xy : h_xy + crop_w]
            dhu_crop = np.clip(dhu_crop * dhu_scale + dhu_shift, -1.0, 1.0).astype(
                np.float32
            )
            image_np = np.concatenate(
                [ct_windows, dhu_crop[:, None, :, :]], axis=1
            ).astype(np.float32, copy=False)
        else:
            image_np = ct_windows

        # Case C: ensure padded Z slices are exact zeros across all channels
        image_np[~valid_z] = 0.0

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image_np)).to(torch.float32),
            "mask": torch.from_numpy(np.ascontiguousarray(y_crop)).to(torch.long),
            "s_gt": torch.from_numpy(np.ascontiguousarray(s_gt)).unsqueeze(1).to(torch.float32),
            "y_edge": torch.from_numpy(np.ascontiguousarray(y_edge)).unsqueeze(1).to(torch.float32),
            "dz": torch.tensor([dz], dtype=torch.float32),
            "valid_z": torch.from_numpy(np.ascontiguousarray(valid_z)).to(torch.bool),
            "patient_id": pid,
            "slab_start": z0,
            "tile_yx": (y0, x0),
            "slab_type": "tumor" if chosen_want_tumor else "pancreas",
            "fallback_tier": res["fallback_tier"],
        }


def prac_stage2_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate Stage-2 16-slice slab items into batch tensors."""
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "s_gt": torch.stack([b["s_gt"] for b in batch], dim=0),
        "y_edge": torch.stack([b["y_edge"] for b in batch], dim=0),
        "dz": torch.stack([b["dz"] for b in batch], dim=0),
        "valid_z": torch.stack([b["valid_z"] for b in batch], dim=0),
        "patient_id": [b["patient_id"] for b in batch],
        "slab_start": torch.tensor([b["slab_start"] for b in batch], dtype=torch.long),
        "tile_yx": [b["tile_yx"] for b in batch],
        "slab_type": [b["slab_type"] for b in batch],
        "fallback_tier": [b["fallback_tier"] for b in batch],
    }


def create_stage2_train_dataloader(
    train_records: Sequence[dict[str, Any]],
    cache_dir: str | Path,
    roi_records: dict[str, dict[str, Any]],
    config: dict[str, Any],
    device: Optional[torch.device] = None,
    compute_sdf: bool = True,
) -> DataLoader:
    """Build Stage-2 training DataLoader with PRACSlabBatchSampler."""
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})

    dataset = PRACStage2SlabDataset(
        patient_records=train_records,
        cache_dir=cache_dir,
        roi_records=roi_records,
        config=config,
        is_train=True,
        cache_size=int(data_cfg.get("volume_cache_size", 16)),
        compute_sdf=compute_sdf,
    )

    batch_size = int(train_cfg.get("batch_size", data_cfg.get("batch_size", 2)))
    slabs_per_patient = int(data_cfg.get("slabs_per_patient_per_epoch", 2))
    tumor_prob = float(data_cfg.get("tumor_slab_prob", 0.75))
    seed = int(train_cfg.get("seed", 42))

    batch_sampler = PRACSlabBatchSampler(
        num_patients=len(dataset),
        tumor_patient_indices=dataset.tumor_patient_indices,
        pancreas_patient_indices=dataset.pancreas_patient_indices,
        batch_size=batch_size,
        slabs_per_patient=slabs_per_patient,
        tumor_slab_prob=tumor_prob,
        seed=seed,
    )

    num_workers = int(data_cfg.get("num_workers", 2))
    use_cuda = device is not None and device.type == "cuda"
    pin_memory = bool(data_cfg.get("pin_memory", True)) and use_cuda

    worker_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        worker_kwargs["persistent_workers"] = bool(
            data_cfg.get("persistent_workers", True)
        )
        worker_kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=prac_stage2_collate_fn,
        **worker_kwargs,
    )


class Stage1SliceBatchSampler(Sampler[list[tuple[int, int, int]]]):
    """Sample 16 axial slices/patient/epoch (70% Y_union > 0, 30% Y_union == 0)."""

    def __init__(
        self,
        patient_pos_neg_slices: Sequence[tuple[list[int], list[int]]],
        batch_size: int = 16,
        slices_per_patient: int = 16,
        positive_slice_ratio: float = 0.70,
        seed: int = 42,
    ) -> None:
        if not patient_pos_neg_slices:
            raise ValueError("patient_pos_neg_slices cannot be empty.")
        self.patient_pos_neg_slices = [
            (list(pos), list(neg)) for pos, neg in patient_pos_neg_slices
        ]
        self.batch_size = int(batch_size)
        self.slices_per_patient = int(slices_per_patient)
        self.positive_slice_ratio = float(positive_slice_ratio)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _plan_epoch_batches(self, epoch: int) -> list[list[tuple[int, int, int]]]:
        rng = np.random.default_rng(self.seed + int(epoch) * 1009)
        n_patients = len(self.patient_pos_neg_slices)
        total_slots = n_patients * self.slices_per_patient
        n_pos_target = int(round(total_slots * self.positive_slice_ratio))
        want_pos = [True] * n_pos_target + [False] * (total_slots - n_pos_target)
        rng.shuffle(want_pos)

        patient_order = list(range(n_patients))
        rng.shuffle(patient_order)

        requests: list[tuple[int, int, int]] = []
        slot = 0
        for p_idx in patient_order:
            pos_slices, neg_slices = self.patient_pos_neg_slices[p_idx]
            for _ in range(self.slices_per_patient):
                is_pos = want_pos[slot]
                slot += 1
                if is_pos and pos_slices:
                    s_idx = int(pos_slices[int(rng.integers(len(pos_slices)))])
                elif (not is_pos) and neg_slices:
                    s_idx = int(neg_slices[int(rng.integers(len(neg_slices)))])
                elif pos_slices:
                    s_idx = int(pos_slices[int(rng.integers(len(pos_slices)))])
                else:
                    s_idx = int(neg_slices[int(rng.integers(len(neg_slices)))])
                sample_seed = int(rng.integers(0, 2**31 - 1))
                requests.append((p_idx, s_idx, sample_seed))

        rng.shuffle(requests)
        return [
            requests[i : i + self.batch_size]
            for i in range(0, len(requests), self.batch_size)
        ]

    def __len__(self) -> int:
        total_slots = len(self.patient_pos_neg_slices) * self.slices_per_patient
        return (total_slots + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[list[tuple[int, int, int]]]:
        batches = self._plan_epoch_batches(self.epoch)
        self.epoch += 1
        yield from batches


class Stage1SliceDataset(Dataset):
    """2D axial slice dataset for Stage-1 ResNet18-U-Net training (256x256 ImageNet-norm)."""

    def __init__(
        self,
        patient_records: Sequence[dict[str, Any]],
        cache_dir: str | Path,
        config: dict[str, Any],
        is_train: bool = True,
        cache_size: int = 16,
    ) -> None:
        self.patient_records = list(patient_records)
        self.cache_dir = Path(cache_dir)
        self.config = config
        self.is_train = bool(is_train)
        self.cache_size = max(1, int(cache_size))

        model_cfg = config.get("model", {})
        data_cfg = config.get("data", {})
        aug_cfg = config.get("augmentation", {})
        train_cfg = config.get("training", {})

        in_sz = model_cfg.get("input_size", [256, 256])
        self.input_size = (int(in_sz[0]), int(in_sz[1]))
        self.hu_clip_min = float(data_cfg.get("hu_clip_min", -150.0))
        self.seed = int(train_cfg.get("seed", 42))

        self.aug_enabled = bool(aug_cfg.get("enabled", True)) and self.is_train
        self.xy_flip_prob = float(aug_cfg.get("xy_flip_prob", 0.5))
        self.rotate_90_prob = float(aug_cfg.get("rotate_90_prob", 0.5))
        scale_r = aug_cfg.get("scale_range", [0.85, 1.15])
        self.scale_range = (float(scale_r[0]), float(scale_r[1]))
        self.shift_frac = float(aug_cfg.get("shift_frac", 0.10))
        hu_r = aug_cfg.get("hu_shift_range", [-10.0, 10.0])
        self.hu_shift_range = (float(hu_r[0]), float(hu_r[1]))

        self._volume_cache: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.patient_pos_neg_slices: list[tuple[list[int], list[int]]] = []
        for rec in self.patient_records:
            pid = str(rec["patient_id"])
            mask_arr = load_cached_mask(self.cache_dir, pid)
            has_fg = np.any(mask_arr >= 1, axis=(1, 2))
            pos_idx = [int(z) for z in np.where(has_fg)[0]]
            neg_idx = [int(z) for z in np.where(~has_fg)[0]]
            self.patient_pos_neg_slices.append((pos_idx, neg_idx))

    def __len__(self) -> int:
        return len(self.patient_records)

    def _get_volumes(self, patient_idx: int) -> tuple[np.ndarray, np.ndarray]:
        if patient_idx in self._volume_cache:
            self._volume_cache.move_to_end(patient_idx)
            return self._volume_cache[patient_idx]
        pid = str(self.patient_records[patient_idx]["patient_id"])
        ct_zyx, mask_zyx, _ = load_cached_patient(self.cache_dir, pid, load_mask=True)
        if mask_zyx is None:
            raise FileNotFoundError(f"Cached mask missing for Stage-1 patient '{pid}'.")
        self._volume_cache[patient_idx] = (ct_zyx, mask_zyx)
        while len(self._volume_cache) > self.cache_size:
            self._volume_cache.popitem(last=False)
        return ct_zyx, mask_zyx

    def __getitem__(self, request: int | tuple[int, int, int]) -> dict[str, Any]:
        if isinstance(request, tuple):
            patient_idx, slice_idx, sample_seed = (
                int(request[0]),
                int(request[1]),
                int(request[2]),
            )
        else:
            patient_idx = int(request)
            pos, neg = self.patient_pos_neg_slices[patient_idx]
            slice_idx = int(pos[0] if pos else neg[0])
            sample_seed = self.seed + patient_idx

        ct_zyx, mask_zyx = self._get_volumes(patient_idx)
        pid = str(self.patient_records[patient_idx]["patient_id"])
        ct_2d = ct_zyx[slice_idx].astype(np.float32)
        y_union_2d = (mask_zyx[slice_idx] >= 1).astype(np.uint8)

        if self.aug_enabled:
            rng = np.random.default_rng(sample_seed)
            if rng.random() < self.xy_flip_prob:
                ct_2d = np.flip(ct_2d, axis=1)
                y_union_2d = np.flip(y_union_2d, axis=1)
            if rng.random() < self.xy_flip_prob:
                ct_2d = np.flip(ct_2d, axis=0)
                y_union_2d = np.flip(y_union_2d, axis=0)
            if rng.random() < self.rotate_90_prob:
                k = int(rng.integers(1, 4))
                ct_2d = np.rot90(ct_2d, k=k)
                y_union_2d = np.rot90(y_union_2d, k=k)

            h, w = ct_2d.shape
            scale = float(rng.uniform(*self.scale_range))
            dy = float(rng.uniform(-self.shift_frac, self.shift_frac)) * h
            dx = float(rng.uniform(-self.shift_frac, self.shift_frac)) * w
            cy, cx = (h - 1.0) / 2.0, (w - 1.0) / 2.0
            yy, xx = np.meshgrid(
                np.arange(h, dtype=np.float32),
                np.arange(w, dtype=np.float32),
                indexing="ij",
            )
            gy = cy + (yy - cy) / scale - dy
            gx = cx + (xx - cx) / scale - dx
            coords = [gy, gx]
            ct_2d = map_coordinates(
                np.ascontiguousarray(ct_2d),
                coords,
                order=1,
                mode="constant",
                cval=self.hu_clip_min,
                prefilter=False,
            )
            y_union_2d = map_coordinates(
                np.ascontiguousarray(y_union_2d),
                coords,
                order=0,
                mode="constant",
                cval=0,
                prefilter=False,
            )
            delta_hu_shift = float(rng.uniform(*self.hu_shift_range))
        else:
            delta_hu_shift = 0.0

        # Raw-HU shift BEFORE [0, 1] windowing and ImageNet normalization
        win_3hw = build_hu_windows(ct_2d, delta_hu=delta_hu_shift)
        win_t = torch.from_numpy(np.ascontiguousarray(win_3hw)).unsqueeze(0)
        img_256 = prepare_stage1_input_tensor(win_t, target_size=self.input_size).squeeze(0)

        y_t = (
            torch.from_numpy(np.ascontiguousarray(y_union_2d))
            .unsqueeze(0)
            .unsqueeze(0)
            .to(torch.float32)
        )
        if y_t.shape[-2:] != self.input_size:
            y_t = F.interpolate(y_t, size=self.input_size, mode="nearest")

        return {
            "image": img_256,
            "mask": y_t.squeeze(0),
            "patient_id": pid,
            "slice_idx": slice_idx,
        }


def stage1_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "mask": torch.stack([b["mask"] for b in batch], dim=0),
        "patient_id": [b["patient_id"] for b in batch],
        "slice_idx": torch.tensor([b["slice_idx"] for b in batch], dtype=torch.long),
    }


def create_stage1_train_dataloader(
    train_records: Sequence[dict[str, Any]],
    cache_dir: str | Path,
    config: dict[str, Any],
    device: Optional[torch.device] = None,
) -> DataLoader:
    data_cfg = config.get("data", {})
    train_cfg = config.get("training", {})

    dataset = Stage1SliceDataset(
        patient_records=train_records,
        cache_dir=cache_dir,
        config=config,
        is_train=True,
        cache_size=int(data_cfg.get("volume_cache_size", 16)),
    )
    batch_sampler = Stage1SliceBatchSampler(
        patient_pos_neg_slices=dataset.patient_pos_neg_slices,
        batch_size=int(train_cfg.get("batch_size", data_cfg.get("batch_size", 16))),
        slices_per_patient=int(data_cfg.get("slices_per_patient_per_epoch", 16)),
        positive_slice_ratio=float(data_cfg.get("positive_slice_ratio", 0.70)),
        seed=int(train_cfg.get("seed", 42)),
    )

    num_workers = int(data_cfg.get("num_workers", 2))
    use_cuda = device is not None and device.type == "cuda"
    pin_memory = bool(data_cfg.get("pin_memory", True)) and use_cuda
    worker_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        worker_kwargs["persistent_workers"] = bool(
            data_cfg.get("persistent_workers", True)
        )
        worker_kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))

    return DataLoader(
        dataset,
        batch_sampler=batch_sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=stage1_collate_fn,
        **worker_kwargs,
    )
