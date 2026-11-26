"""Memory-conscious PyTorch Dataset and DataLoader builders for 2D axial CT slices."""

from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.preprocessing import (
    PreprocessConfig,
    SynchronizedAugmentor,
    extract_axial_slice,
    load_nifti_canonical,
    pad_or_crop_slice_pair,
    preprocess_ct_volume,
    validate_volume_pair,
)


def summarize_slice_distribution(records: list[dict[str, Any]]) -> dict[str, int]:
    """Aggregate slice-level class presence counts across patient split records."""
    total = sum(int(r.get("num_slices", 0)) for r in records)
    bg_only = sum(int(r.get("bg_only_slices", 0)) for r in records)
    pancreas = sum(int(r.get("pancreas_slices", 0)) for r in records)
    mass = sum(int(r.get("mass_slices", 0)) for r in records)
    both = sum(int(r.get("both_slices", 0)) for r in records)
    return {
        "total_slices": total,
        "background_only_slices": bg_only,
        "pancreas_containing_slices": pancreas,
        "mass_containing_slices": mass,
        "both_containing_slices": both,
    }


class PancreasSliceDataset(Dataset):
    """2D axial slice Dataset for MSD Task07 Pancreas with bounded LRU volume cache.

    Reads NIfTI volumes lazily and keeps at most ``cache_size`` preprocessed
    3D volumes in RAM per worker process to respect tight memory limits while
    avoiding repeated gzip decompression across consecutive slices.
    Includes all slices (including background-only slices).
    """

    def __init__(
        self,
        patient_records: list[dict[str, Any]],
        data_root: str | Path,
        preprocess_config: Optional[PreprocessConfig] = None,
        augmentor: Optional[SynchronizedAugmentor] = None,
        cache_size: int = 4,
    ) -> None:
        self.patient_records = list(patient_records)
        self.data_root = Path(data_root)
        self.preprocess = preprocess_config or PreprocessConfig()
        self.augmentor = augmentor
        self.cache_size = max(1, int(cache_size))

        # Per-instance (and per-DataLoader-worker) bounded LRU cache:
        # patient_idx -> (preprocessed_image_vol, mask_vol)
        self._volume_cache: OrderedDict[int, Tuple[np.ndarray, np.ndarray]] = OrderedDict()

        # Build flat index of (patient_idx, slice_idx) across all axial slices
        self.samples: list[Tuple[int, int]] = []
        for p_idx, record in enumerate(self.patient_records):
            num_slices = record.get("num_slices")
            if num_slices is None:
                # Header-only read (does not decompress voxel payload)
                img_path = self.data_root / record["image_relpath"]
                canonical = nib.as_closest_canonical(nib.load(str(img_path)))
                num_slices = int(canonical.shape[2])
            for s_idx in range(int(num_slices)):
                self.samples.append((p_idx, s_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def _get_volumes(self, patient_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Retrieve preprocessed 3D (image, mask) volumes via bounded LRU cache."""
        if patient_idx in self._volume_cache:
            self._volume_cache.move_to_end(patient_idx)
            return self._volume_cache[patient_idx]

        record = self.patient_records[patient_idx]
        img_path = self.data_root / record["image_relpath"]
        mask_path = self.data_root / record["mask_relpath"]

        img_vol, img_affine, _ = load_nifti_canonical(img_path, is_mask=False)
        mask_vol, mask_affine, _ = load_nifti_canonical(mask_path, is_mask=True)
        validate_volume_pair(
            img_vol.shape,
            img_affine,
            mask_vol.shape,
            mask_affine,
            patient_id=record["patient_id"],
        )

        img_vol = preprocess_ct_volume(
            img_vol,
            clip_hu=self.preprocess.clip_hu,
            hu_min=self.preprocess.hu_min,
            hu_max=self.preprocess.hu_max,
            normalization=self.preprocess.normalization,
        )

        self._volume_cache[patient_idx] = (img_vol, mask_vol)
        while len(self._volume_cache) > self.cache_size:
            self._volume_cache.popitem(last=False)

        return img_vol, mask_vol

    def __getitem__(self, index: int) -> dict[str, Any]:
        patient_idx, slice_idx = self.samples[index]
        record = self.patient_records[patient_idx]
        img_vol, mask_vol = self._get_volumes(patient_idx)

        image_2d = extract_axial_slice(img_vol, slice_idx)
        mask_2d = extract_axial_slice(mask_vol, slice_idx)

        image_2d, mask_2d = pad_or_crop_slice_pair(
            image_2d, mask_2d, self.preprocess.target_slice_size
        )

        if self.augmentor is not None:
            image_2d, mask_2d = self.augmentor(image_2d, mask_2d)

        image_tensor = torch.from_numpy(np.ascontiguousarray(image_2d)).unsqueeze(0).to(
            torch.float32
        )
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask_2d)).to(torch.long)

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "patient_id": record["patient_id"],
            "slice_idx": int(slice_idx),
        }


def _safe_slice_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Collate 2D slices and raise a clear diagnostic if axial dimensions differ."""
    shapes = {tuple(item["image"].shape[1:]) for item in batch}
    if len(shapes) > 1:
        details = [(item["patient_id"], tuple(item["image"].shape[1:])) for item in batch]
        raise RuntimeError(
            "Incompatible axial slice shapes within batch while target_slice_size is null: "
            f"{details}. Set data.target_slice_size in your YAML config (e.g., [512, 512]) "
            "to enable deterministic non-interpolating padding/cropping."
        )

    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),
        "mask": torch.stack([item["mask"] for item in batch], dim=0),
        "patient_id": [item["patient_id"] for item in batch],
        "slice_idx": torch.tensor([item["slice_idx"] for item in batch], dtype=torch.long),
    }


def create_dataloaders(
    splits_payload: dict[str, Any],
    data_root: str | Path,
    config: dict[str, Any],
    device: Optional[torch.device] = None,
) -> dict[str, DataLoader]:
    """Build train, validation, and test DataLoaders from ``splits.json`` and config."""
    data_cfg = config.get("data", {})
    aug_cfg = config.get("augmentation", {})
    eval_cfg = config.get("evaluation", {})
    train_cfg = config.get("training", {})

    target_size = data_cfg.get("target_slice_size")
    if target_size is not None:
        target_size = (int(target_size[0]), int(target_size[1]))

    preprocess_cfg = PreprocessConfig(
        clip_hu=bool(data_cfg.get("clip_hu", True)),
        hu_min=float(data_cfg.get("hu_min", -200.0)),
        hu_max=float(data_cfg.get("hu_max", 300.0)),
        normalization=str(data_cfg.get("normalization", "zscore")),
        target_slice_size=target_size,
    )

    augmentor: Optional[SynchronizedAugmentor] = None
    if aug_cfg.get("enabled", True):
        augmentor = SynchronizedAugmentor(
            horizontal_flip_prob=float(aug_cfg.get("horizontal_flip_prob", 0.5)),
            vertical_flip_prob=float(aug_cfg.get("vertical_flip_prob", 0.0)),
            rotate_90_prob=float(aug_cfg.get("rotate_90_prob", 0.5)),
            seed=int(train_cfg.get("seed", 42)),
        )

    cache_size = int(data_cfg.get("volume_cache_size", 4))
    splits = splits_payload["splits"]

    train_ds = PancreasSliceDataset(
        splits["train"],
        data_root=data_root,
        preprocess_config=preprocess_cfg,
        augmentor=augmentor,
        cache_size=cache_size,
    )
    val_ds = PancreasSliceDataset(
        splits["val"],
        data_root=data_root,
        preprocess_config=preprocess_cfg,
        augmentor=None,
        cache_size=cache_size,
    )
    test_ds = PancreasSliceDataset(
        splits["test"],
        data_root=data_root,
        preprocess_config=preprocess_cfg,
        augmentor=None,
        cache_size=cache_size,
    )

    batch_size = int(data_cfg.get("batch_size", 2))
    eval_batch_size = int(eval_cfg.get("batch_size", batch_size))
    num_workers = int(data_cfg.get("num_workers", 2))
    use_cuda = device is not None and device.type == "cuda"
    pin_memory = bool(data_cfg.get("pin_memory", True)) and use_cuda

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_safe_slice_collate_fn,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_safe_slice_collate_fn,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_safe_slice_collate_fn,
        ),
    }
