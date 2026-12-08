"""PRAC-2.5D v3.2.6 canonical RAS+ preprocessing, disk cache, HU windows, and 3D halo SDF.

Implements Sections 1.1, 3, and 4.2 of the PRAC-2.5D v3.2.6 Master Plan while
keeping ``data/preprocessing.py`` intact for the ``M0_raw`` baseline.
"""

import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import nibabel as nib
from nibabel.affines import rescale_affine
from nibabel.orientations import apply_orientation, ornt_transform
from nibabel.processing import resample_from_to
import numpy as np
from scipy.ndimage import (
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    label as ndimage_label,
    map_coordinates,
)

from data.preprocessing import validate_volume_pair


_CONN_26 = np.ones((3, 3, 3), dtype=int)


def _as_3d_nifti(img: nib.Nifti1Image) -> nib.Nifti1Image:
    if len(img.shape) == 3:
        return img
    if len(img.shape) == 4 and img.shape[3] == 1:
        data = np.asarray(img.dataobj)[..., 0]
        return nib.Nifti1Image(data, img.affine, header=img.header)
    raise ValueError(f"Expected 3D NIfTI volume, got shape {img.shape}.")


def load_native_nifti(
    path: str | Path, is_mask: bool = False
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Load a NIfTI volume in its exact original native grid without reorientation."""
    img = _as_3d_nifti(nib.load(str(path)))
    affine = np.asarray(img.affine, dtype=np.float64)
    zooms = img.header.get_zooms()[:3]
    spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))
    if is_mask:
        raw = np.asarray(img.dataobj)
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"Non-finite values in mask: {path}")
        arr = np.rint(raw).astype(np.uint8)
    else:
        arr = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Non-finite values in CT image: {path}")
    return arr, affine, spacing


def reorient_and_resample_patient(
    image_path: str | Path,
    mask_path: Optional[str | Path] = None,
    patient_id: str = "",
    target_inplane_mm: Tuple[float, float] = (0.80, 0.80),
    outlier_dz_min_mm: float = 1.0,
    outlier_dz_max_mm: float = 5.0,
    fallback_dz_mm: float = 2.5,
    hu_clip_min: float = -150.0,
    hu_clip_max: float = 300.0,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict[str, Any]]:
    """Reorient to canonical RAS+, resample in-plane to 0.80x0.80 mm, and permute to (Z, Y, X)."""
    orig_img = _as_3d_nifti(nib.load(str(image_path)))
    orig_shape = tuple(int(s) for s in orig_img.shape[:3])
    orig_affine = np.asarray(orig_img.affine, dtype=np.float64)

    can_img = nib.as_closest_canonical(orig_img)
    axcodes = nib.aff2axcodes(can_img.affine)
    if axcodes != ("R", "A", "S"):
        raise AssertionError(
            f"[{patient_id}] Expected canonical RAS+ orientation, got {axcodes}."
        )

    can_shape = tuple(int(s) for s in can_img.shape[:3])
    can_affine = np.asarray(can_img.affine, dtype=np.float64)
    can_zooms = tuple(float(z) for z in can_img.header.get_zooms()[:3])

    can_lbl: Optional[nib.Nifti1Image] = None
    if mask_path is not None:
        orig_lbl = _as_3d_nifti(nib.load(str(mask_path)))
        if tuple(int(s) for s in orig_lbl.shape[:3]) != orig_shape:
            raise ValueError(
                f"[{patient_id}] Original image shape {orig_shape} != mask shape {orig_lbl.shape[:3]}."
            )
        raw_lbl_check = np.asarray(orig_lbl.dataobj)
        if not np.all(np.isfinite(raw_lbl_check)):
            raise ValueError(f"[{patient_id}] Non-finite values found in mask.")
        if not np.allclose(raw_lbl_check, np.rint(raw_lbl_check), atol=1e-5):
            raise ValueError(f"[{patient_id}] Non-integer labels found in mask.")

        can_lbl = nib.as_closest_canonical(orig_lbl)
        lbl_axcodes = nib.aff2axcodes(can_lbl.affine)
        if lbl_axcodes != ("R", "A", "S"):
            raise AssertionError(
                f"[{patient_id}] Expected canonical RAS+ mask orientation, got {lbl_axcodes}."
            )
        validate_volume_pair(
            can_shape,
            can_affine,
            tuple(int(s) for s in can_lbl.shape[:3]),
            np.asarray(can_lbl.affine, dtype=np.float64),
            patient_id=patient_id,
        )

    dx, dy, dz = can_zooms
    dz_is_outlier = (dz < float(outlier_dz_min_mm)) or (dz > float(outlier_dz_max_mm))
    target_dz = float(fallback_dz_mm) if dz_is_outlier else float(dz)
    target_zooms = (
        float(target_inplane_mm[0]),
        float(target_inplane_mm[1]),
        target_dz,
    )

    res_shape_ras = (
        max(1, int(round(can_shape[0] * dx / target_zooms[0]))),
        max(1, int(round(can_shape[1] * dy / target_zooms[1]))),
        can_shape[2]
        if not dz_is_outlier
        else max(1, int(round(can_shape[2] * dz / target_dz))),
    )
    res_affine = np.asarray(
        rescale_affine(can_affine, can_shape, target_zooms, res_shape_ras),
        dtype=np.float64,
    )

    res_img_nii = resample_from_to(
        can_img, (res_shape_ras, res_affine), order=3, mode="nearest"
    )
    ct_ras = np.asarray(res_img_nii.get_fdata(dtype=np.float32), dtype=np.float32)
    if not np.all(np.isfinite(ct_ras)):
        raise ValueError(f"[{patient_id}] Non-finite values produced during CT resampling.")

    ct_zyx = np.clip(
        np.transpose(ct_ras, (2, 1, 0)),
        float(hu_clip_min),
        float(hu_clip_max),
    ).astype(np.float16)

    mask_zyx: Optional[np.ndarray] = None
    if can_lbl is not None:
        res_lbl_nii = resample_from_to(
            can_lbl, (res_shape_ras, res_affine), order=0, mode="constant", cval=0
        )
        lbl_ras = np.rint(np.asarray(res_lbl_nii.dataobj)).astype(np.uint8)
        mask_zyx = np.transpose(lbl_ras, (2, 1, 0)).astype(np.uint8, copy=False)

    meta: dict[str, Any] = {
        "patient_id": patient_id,
        "orig_shape": list(orig_shape),
        "orig_affine": orig_affine.tolist(),
        "can_shape": list(can_shape),
        "can_affine": can_affine.tolist(),
        "can_zooms": list(can_zooms),
        "res_shape": list(res_shape_ras),
        "res_affine": res_affine.tolist(),
        "res_zooms": list(target_zooms),
        "res_zyx_shape": list(ct_zyx.shape),
    }
    return ct_zyx, mask_zyx, meta


def prepare_patient_cache(
    patient_records: Sequence[dict[str, Any]],
    data_root: str | Path,
    cache_dir: str | Path,
    config: Optional[dict[str, Any]] = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Build compressed (.npz: float16 CT + optional uint8 mask) and meta.json cache for patients."""
    root = Path(data_root)
    out_dir = Path(cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = (config or {}).get("data", {})
    inplane = tuple(
        float(v) for v in data_cfg.get("target_inplane_spacing_mm", [0.80, 0.80])
    )
    dz_min = float(data_cfg.get("outlier_dz_min_mm", 1.0))
    dz_max = float(data_cfg.get("outlier_dz_max_mm", 5.0))
    dz_fallback = float(data_cfg.get("fallback_dz_mm", 2.5))
    hu_min = float(data_cfg.get("hu_clip_min", -150.0))
    hu_max = float(data_cfg.get("hu_clip_max", 300.0))

    manifest: list[dict[str, Any]] = []
    for rec in patient_records:
        pid = str(rec["patient_id"])
        npz_file = out_dir / f"{pid}.npz"
        meta_file = out_dir / f"{pid}_meta.json"
        has_mask = bool(rec.get("mask_relpath"))

        already_cached = npz_file.is_file() and meta_file.is_file()
        if not overwrite and already_cached and has_mask:
            with np.load(npz_file) as data:
                already_cached = "mask" in data
        if not overwrite and already_cached:
            with meta_file.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            manifest.append(meta)
            continue

        img_path = root / rec["image_relpath"]
        mask_path = (root / rec["mask_relpath"]) if has_mask else None
        ct_zyx, mask_zyx, meta = reorient_and_resample_patient(
            image_path=img_path,
            mask_path=mask_path,
            patient_id=pid,
            target_inplane_mm=(inplane[0], inplane[1]),
            outlier_dz_min_mm=dz_min,
            outlier_dz_max_mm=dz_max,
            fallback_dz_mm=dz_fallback,
            hu_clip_min=hu_min,
            hu_clip_max=hu_max,
        )

        if mask_zyx is not None:
            np.savez_compressed(npz_file, ct=ct_zyx, mask=mask_zyx)
        else:
            np.savez_compressed(npz_file, ct=ct_zyx)
        with meta_file.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        manifest.append(meta)

    with (out_dir / "cache_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_cached_patient(
    cache_dir: str | Path,
    patient_id: str,
    load_mask: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], dict[str, Any]]:
    """Load cached float16 CT, optional uint8 mask, and meta.json for ``patient_id``."""
    cdir = Path(cache_dir)
    npz_path = cdir / f"{patient_id}.npz"
    mask_zyx: Optional[np.ndarray] = None

    if npz_path.is_file():
        with np.load(npz_path) as data:
            ct_zyx = data["ct"]
            if load_mask and "mask" in data:
                mask_zyx = data["mask"]
    else:
        ct_zyx = np.load(cdir / f"{patient_id}_ct.npy")
        mask_path = cdir / f"{patient_id}_mask.npy"
        if load_mask and mask_path.is_file():
            mask_zyx = np.load(mask_path)

    with (cdir / f"{patient_id}_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    return ct_zyx, mask_zyx, meta


def load_cached_mask(
    cache_dir: str | Path,
    patient_id: str,
) -> np.ndarray:
    """Load only the cached uint8 mask for ``patient_id`` (.npz or legacy _mask.npy)."""
    cdir = Path(cache_dir)
    npz_path = cdir / f"{patient_id}.npz"
    if npz_path.is_file():
        with np.load(npz_path) as data:
            if "mask" not in data:
                raise FileNotFoundError(
                    f"Cached mask missing in '{npz_path}' for patient '{patient_id}'."
                )
            return data["mask"]
    mask_path = cdir / f"{patient_id}_mask.npy"
    if not mask_path.is_file():
        raise FileNotFoundError(
            f"Cached mask not found at '{npz_path}' or '{mask_path}'."
        )
    return np.load(mask_path, mmap_mode="r")


def reconstruct_to_native_grid(
    pred_res_zyx: np.ndarray,
    meta: dict[str, Any],
    is_probability: bool = False,
) -> nib.Nifti1Image:
    """Invert (Z, Y, X) permutation, resample to canonical grid, and reorient to original grid."""
    if pred_res_zyx.ndim == 4:
        channels = [
            np.asarray(
                reconstruct_to_native_grid(
                    pred_res_zyx[c], meta, is_probability=True
                ).dataobj,
                dtype=np.float32,
            )
            for c in range(pred_res_zyx.shape[0])
        ]
        orig_affine = np.asarray(meta["orig_affine"], dtype=np.float64)
        stacked = np.stack(channels, axis=-1)
        return nib.Nifti1Image(stacked, orig_affine)

    if pred_res_zyx.ndim != 3:
        raise ValueError(
            f"Expected 3D (D,H,W) or 4D (C,D,H,W) prediction, got {pred_res_zyx.shape}."
        )

    res_affine = np.asarray(meta["res_affine"], dtype=np.float64)
    can_shape = tuple(int(s) for s in meta["can_shape"])
    can_affine = np.asarray(meta["can_affine"], dtype=np.float64)
    orig_shape = tuple(int(s) for s in meta["orig_shape"])
    orig_affine = np.asarray(meta["orig_affine"], dtype=np.float64)

    pred_res_ras = np.transpose(pred_res_zyx, (2, 1, 0))
    dtype = np.float32 if is_probability else np.uint8
    pred_res_nii = nib.Nifti1Image(pred_res_ras.astype(dtype, copy=False), res_affine)

    order = 1 if is_probability else 0
    pred_can_nii = resample_from_to(
        pred_res_nii,
        (can_shape, can_affine),
        order=order,
        mode="constant",
        cval=0.0 if is_probability else 0,
    )
    pred_can_ras = np.asarray(pred_can_nii.dataobj)
    if is_probability:
        pred_can_ras = pred_can_ras.astype(np.float32, copy=False)
    else:
        pred_can_ras = np.rint(pred_can_ras).astype(np.uint8)

    can_ornt = nib.io_orientation(can_affine)
    orig_ornt = nib.io_orientation(orig_affine)
    pred_orig = apply_orientation(pred_can_ras, ornt_transform(can_ornt, orig_ornt))
    if tuple(int(s) for s in pred_orig.shape[:3]) != orig_shape:
        raise AssertionError(
            f"Reconstructed shape {pred_orig.shape[:3]} != orig_shape {orig_shape}."
        )
    return nib.Nifti1Image(pred_orig.astype(dtype, copy=False), orig_affine)


def build_hu_windows(hu_raw: np.ndarray, delta_hu: float = 0.0) -> np.ndarray:
    """Apply raw-HU shift BEFORE [0, 1] windowing across the 3 canonical CT windows."""
    hu_shifted = hu_raw.astype(np.float32) + float(delta_hu)
    windows = ((-120.0, 240.0), (-40.0, 160.0), (0.0, 120.0))
    chans = [(np.clip(hu_shifted, lo, hi) - lo) / (hi - lo) for lo, hi in windows]
    return np.stack(chans, axis=-3).astype(np.float32, copy=False)


def compute_delta_hu_stats(
    hu_raw: np.ndarray,
    p_union: np.ndarray,
) -> Tuple[float, float, int]:
    """Compute NaN/Inf-safe patient healthy-parenchyma (mu_eff, sigma_eff) from P_union."""
    hu_f = hu_raw.astype(np.float32, copy=False)
    p_f = p_union.astype(np.float32, copy=False)
    omega = (p_f > 0.5) & (hu_f >= 10.0) & (hu_f <= 200.0)
    n_omega = int(omega.sum())

    if n_omega < 50:
        return 85.0, 25.0, n_omega

    hu_omega = hu_f[omega]
    mu_p = float(np.percentile(hu_omega, 70.0))
    q75, q25 = np.percentile(hu_omega, [75.0, 25.0])
    sigma_p = max(float(q75 - q25) / 1.349, 5.0)
    w = 1.0 / (1.0 + math.exp(-(float(n_omega) - 200.0) / 50.0))
    mu_eff = float(w * mu_p + (1.0 - w) * 85.0)
    sigma_eff = max(float(w * sigma_p + (1.0 - w) * 25.0), 5.0)
    return mu_eff, sigma_eff, n_omega


def apply_delta_hu_normalization(
    hu_raw: np.ndarray,
    mu_eff: float,
    sigma_eff: float,
) -> np.ndarray:
    """Compute clipped [-1, +1] parenchyma-relative attenuation map from (mu_eff, sigma_eff)."""
    raw = (hu_raw.astype(np.float32) - float(mu_eff)) / (float(sigma_eff) + 1e-5)
    return np.nan_to_num(
        np.clip(raw, -4.0, 4.0) / 4.0, nan=0.0, posinf=1.0, neginf=-1.0
    ).astype(np.float32)


def compute_delta_hu(
    hu_raw: np.ndarray,
    p_union: np.ndarray,
) -> Tuple[np.ndarray, float, float, int]:
    """Compute NaN/Inf-safe 3D delta_HU volume and (mu_eff, sigma_eff, |Omega|)."""
    mu_eff, sigma_eff, n_omega = compute_delta_hu_stats(hu_raw, p_union)
    delta_hu_vol = apply_delta_hu_normalization(hu_raw, mu_eff, sigma_eff)
    return delta_hu_vol, mu_eff, sigma_eff, n_omega


def extract_largest_3d_cc_mask(binary_mask: np.ndarray) -> np.ndarray:
    """Extract the largest 26-connected 3D component of a boolean mask."""
    mask = np.asarray(binary_mask, dtype=bool)
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    cc, _ = ndimage_label(mask, structure=_CONN_26)
    counts = np.bincount(cc.ravel())
    counts[0] = 0
    largest = int(np.argmax(counts))
    return cc == largest


def extract_valid_3d_cc_mask(
    binary_mask: np.ndarray,
    voxel_vol_mm3: float,
    min_cc_vol_mm3: float,
) -> np.ndarray:
    """Keep union of 26-connected 3D components with volume >= min_cc_vol_mm3.

    Falls back to ``extract_largest_3d_cc_mask`` if ``binary_mask`` is non-empty
    but no single component reaches ``min_cc_vol_mm3``.
    """
    mask = np.asarray(binary_mask, dtype=bool)
    if not np.any(mask):
        return np.zeros_like(mask, dtype=bool)
    cc, _ = ndimage_label(mask, structure=_CONN_26)
    counts = np.bincount(cc.ravel())
    counts[0] = 0
    component_vols_mm3 = counts.astype(np.float64) * float(voxel_vol_mm3)
    valid_labels = np.flatnonzero(
        (np.arange(counts.size) > 0) & (component_vols_mm3 >= float(min_cc_vol_mm3))
    )
    if valid_labels.size == 0:
        return extract_largest_3d_cc_mask(mask)
    keep = np.zeros(counts.size, dtype=bool)
    keep[valid_labels] = True
    return keep[cc]


def compute_z_active_interval(
    z_min: int,
    z_max: int,
    depth_d: int,
    margin: int = 2,
) -> Tuple[int, int]:
    """Expand active Z range by +/- margin clamped to [0, D - 1]."""
    z_start = max(0, int(z_min) - int(margin))
    z_end = min(int(depth_d) - 1, int(z_max) + int(margin))
    return z_start, z_end


def get_z_slab_plan(
    z_start: int,
    z_end: int,
    depth_d: int,
    slab_depth: int = 16,
    infer_stride: int = 8,
) -> dict[str, Any]:
    """Compute Case A / B / C 16-slice Z-slab start indices for training and inference."""
    d = int(depth_d)
    zs = max(0, int(z_start))
    ze = min(d - 1, int(z_end))
    if d <= 0:
        raise ValueError(f"depth_d must be positive, got {depth_d}.")

    l_act = ze - zs + 1
    if d < slab_depth:
        pad_before = (slab_depth - d) // 2
        s = -pad_before
        return {
            "case": "C",
            "z_start": zs,
            "z_end": ze,
            "l_act": l_act,
            "train_starts": [s],
            "infer_starts": [s],
        }

    if l_act >= slab_depth:
        last_s = ze - slab_depth + 1
        train_starts = list(range(zs, last_s + 1))
        infer_starts = list(range(zs, last_s + 1, int(infer_stride)))
        if not infer_starts or infer_starts[-1] < last_s:
            infer_starts.append(last_s)
        return {
            "case": "A",
            "z_start": zs,
            "z_end": ze,
            "l_act": l_act,
            "train_starts": train_starts,
            "infer_starts": infer_starts,
        }

    z_mid = (zs + ze) // 2
    s = max(0, min(d - slab_depth, z_mid - (slab_depth // 2 - 1)))
    return {
        "case": "B",
        "z_start": zs,
        "z_end": ze,
        "l_act": l_act,
        "train_starts": [s],
        "infer_starts": [s],
    }


def extract_z_slab_with_valid_mask(
    vol_zyx: np.ndarray,
    start_z: int,
    slab_depth: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a Z-slab [start_z : start_z + slab_depth] with zero-padding and valid_z mask."""
    d, h, w = vol_zyx.shape
    slab = np.zeros((slab_depth, h, w), dtype=vol_zyx.dtype)
    valid_z = np.zeros(slab_depth, dtype=bool)

    src_start = max(0, int(start_z))
    src_end = min(d, int(start_z) + int(slab_depth))
    if src_end > src_start:
        dst_start = src_start - int(start_z)
        dst_end = dst_start + (src_end - src_start)
        slab[dst_start:dst_end] = vol_zyx[src_start:src_end]
        valid_z[dst_start:dst_end] = True
    return slab, valid_z


def compute_xy_axis_starts(
    axis_min: int,
    axis_max: int,
    full_len: int,
    tile_size: int = 192,
    stride: int = 96,
) -> list[int]:
    """Compute inclusive 1D tile start coordinates covering [axis_min, axis_max]."""
    a_min = max(0, int(axis_min))
    a_max = min(int(full_len) - 1, int(axis_max))
    span = a_max - a_min + 1
    max_valid_start = max(0, int(full_len) - int(tile_size))

    if span <= tile_size:
        center_start = (a_min + a_max) // 2 - (tile_size // 2)
        if full_len >= tile_size:
            low_bound = max(0, a_max - tile_size + 1)
            high_bound = min(max_valid_start, a_min)
            start = int(np.clip(center_start, low_bound, high_bound))
        else:
            start = 0
        return [start]

    last = max(0, min(max_valid_start, a_max - tile_size + 1))
    starts = list(range(a_min, last + 1, int(stride)))
    if not starts or starts[-1] < last:
        starts.append(last)
    return starts


def build_xy_tile_grid(
    bbox_yxyx: Tuple[int, int, int, int],
    image_hw: Tuple[int, int],
    margin_px: int = 30,
    tile_size: int = 192,
    stride: int = 96,
) -> Tuple[list[Tuple[int, int]], Tuple[int, int, int, int]]:
    """Expand inclusive [y_min, y_max, x_min, x_max] box and build 192x192 tile grid."""
    h_res, w_res = int(image_hw[0]), int(image_hw[1])
    y_min, y_max, x_min, x_max = (int(v) for v in bbox_yxyx)

    exp_y_min = max(0, y_min - int(margin_px))
    exp_y_max = min(h_res - 1, y_max + int(margin_px))
    exp_x_min = max(0, x_min - int(margin_px))
    exp_x_max = min(w_res - 1, x_max + int(margin_px))

    y_starts = compute_xy_axis_starts(
        exp_y_min, exp_y_max, h_res, tile_size=tile_size, stride=stride
    )
    x_starts = compute_xy_axis_starts(
        exp_x_min, exp_x_max, w_res, tile_size=tile_size, stride=stride
    )
    tiles = [(ys, xs) for ys in y_starts for xs in x_starts]
    return tiles, (exp_y_min, exp_y_max, exp_x_min, exp_x_max)


def build_full_image_xy_tile_grid(
    image_hw: Tuple[int, int],
    tile_size: int = 192,
    stride: int = 96,
) -> list[Tuple[int, int]]:
    """Construct deterministic full-image 192x192 XY tiling grid over (H_res, W_res)."""
    h_res, w_res = int(image_hw[0]), int(image_hw[1])
    tiles, _ = build_xy_tile_grid(
        bbox_yxyx=(0, max(0, h_res - 1), 0, max(0, w_res - 1)),
        image_hw=(h_res, w_res),
        margin_px=0,
        tile_size=tile_size,
        stride=stride,
    )
    return tiles


def slice_xy_with_zero_pad(
    arr: np.ndarray,
    y0: int,
    x0: int,
    crop_h: int = 192,
    crop_w: int = 192,
) -> np.ndarray:
    """Slice [y0:y0+crop_h, x0:x0+crop_w] on last two axes, zero-padding out-of-bounds."""
    h_res, w_res = arr.shape[-2], arr.shape[-1]
    out_shape = arr.shape[:-2] + (crop_h, crop_w)
    out = np.zeros(out_shape, dtype=arr.dtype)

    sy0 = max(0, int(y0))
    sy1 = min(h_res, int(y0) + int(crop_h))
    sx0 = max(0, int(x0))
    sx1 = min(w_res, int(x0) + int(crop_w))
    if sy1 > sy0 and sx1 > sx0:
        dy0 = sy0 - int(y0)
        dy1 = dy0 + (sy1 - sy0)
        dx0 = sx0 - int(x0)
        dx1 = dx0 + (sx1 - sx0)
        out[..., dy0:dy1, dx0:dx1] = arr[..., sy0:sy1, sx0:sx1]
    return out


def slice_3d_halo_with_zero_pad(
    arr_zyx: np.ndarray,
    z0: int,
    z1: int,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
) -> np.ndarray:
    """Extract 3D subarray [z0:z1, y0:y1, x0:x1], zero-padding only out-of-bounds indices."""
    d, h, w = arr_zyx.shape
    out = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=arr_zyx.dtype)

    sz0, sz1 = max(0, z0), min(d, z1)
    sy0, sy1 = max(0, y0), min(h, y1)
    sx0, sx1 = max(0, x0), min(w, x1)
    if sz1 > sz0 and sy1 > sy0 and sx1 > sx0:
        dz0, dz1 = sz0 - z0, (sz0 - z0) + (sz1 - sz0)
        dy0, dy1 = sy0 - y0, (sy0 - y0) + (sy1 - sy0)
        dx0, dx1 = sx0 - x0, (sx0 - x0) + (sx1 - sx0)
        out[dz0:dz1, dy0:dy1, dx0:dx1] = arr_zyx[sz0:sz1, sy0:sy1, sx0:sx1]
    return out


def compute_halo_sizes(
    dz: float,
    sdf_halo_mm: float = 30.0,
    inplane_mm: float = 0.80,
) -> Tuple[int, int]:
    """Return (h_z, h_xy) halo margins in voxels covering >= 30 mm around the crop."""
    h_z = int(math.ceil(float(sdf_halo_mm) / float(dz)))
    h_xy = int(math.ceil(float(sdf_halo_mm) / float(inplane_mm)))
    return h_z, h_xy


def sample_2d_spatial_transform_params(
    grid_size: int,
    rng: np.random.Generator,
    xy_flip_prob: float = 0.5,
    rotate_90_prob: float = 0.5,
    scale_range: Tuple[float, float] = (0.85, 1.15),
    elastic_warp: bool = True,
    elastic_alpha: float = 8.0,
    elastic_sigma: float = 16.0,
) -> dict[str, Any]:
    """Sample one synchronized 2D transform T on the extended (268x268) spatial grid."""
    flip_h = bool(rng.random() < float(xy_flip_prob))
    flip_v = bool(rng.random() < float(xy_flip_prob))
    rot_k = int(rng.integers(1, 4)) if rng.random() < float(rotate_90_prob) else 0
    scale = float(rng.uniform(float(scale_range[0]), float(scale_range[1])))

    c = (float(grid_size) - 1.0) / 2.0
    yy, xx = np.meshgrid(
        np.arange(grid_size, dtype=np.float32),
        np.arange(grid_size, dtype=np.float32),
        indexing="ij",
    )
    gy = c + (yy - c) / scale
    gx = c + (xx - c) / scale

    if elastic_warp:
        dy = gaussian_filter(
            rng.uniform(-1.0, 1.0, size=(grid_size, grid_size)).astype(np.float32),
            sigma=float(elastic_sigma),
            mode="reflect",
        )
        dx = gaussian_filter(
            rng.uniform(-1.0, 1.0, size=(grid_size, grid_size)).astype(np.float32),
            sigma=float(elastic_sigma),
            mode="reflect",
        )
        dy_std = max(float(np.std(dy)), 1e-6)
        dx_std = max(float(np.std(dx)), 1e-6)
        gy = gy + (dy / dy_std) * (float(elastic_alpha) * 0.4)
        gx = gx + (dx / dx_std) * (float(elastic_alpha) * 0.4)

    return {
        "flip_h": flip_h,
        "flip_v": flip_v,
        "rot_k": rot_k,
        "scale": scale,
        "grid_y": gy.astype(np.float32, copy=False),
        "grid_x": gx.astype(np.float32, copy=False),
    }


def apply_2d_spatial_transform_to_stack(
    stack_zyx: np.ndarray,
    params: dict[str, Any],
    order: int,
    cval: float = 0.0,
) -> np.ndarray:
    """Apply the identical 2D spatial transform T slice-wise to a (Z, H, W) stack."""
    arr = stack_zyx
    if params["flip_h"]:
        arr = np.flip(arr, axis=2)
    if params["flip_v"]:
        arr = np.flip(arr, axis=1)
    if params["rot_k"] > 0:
        arr = np.rot90(arr, k=int(params["rot_k"]), axes=(1, 2))

    coords = [params["grid_y"], params["grid_x"]]
    out = np.empty_like(arr, dtype=np.float32 if order > 0 else arr.dtype)
    for t in range(arr.shape[0]):
        warped = map_coordinates(
            arr[t].astype(np.float32 if order > 0 else arr.dtype, copy=False),
            coords,
            order=order,
            mode="constant",
            cval=cval,
            prefilter=False,
        )
        out[t] = warped
    return out


def compute_online_3d_sdf_and_edge(
    y_ext: np.ndarray,
    valid_z: np.ndarray,
    h_z: int,
    h_xy: int,
    dz: float,
    crop_size: Tuple[int, int] = (192, 192),
    inplane_mm: float = 0.80,
    sdf_scale_mm: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute post-augmentation 3D SDF S_gt and slice-wise morphological Y_edge."""
    y_union_ext = y_ext >= 1
    if np.all(y_union_ext):
        s_gt_ext = np.ones(y_ext.shape, dtype=np.float32)
    elif not np.any(y_union_ext):
        s_gt_ext = -np.ones(y_ext.shape, dtype=np.float32)
    else:
        sampling = (float(dz), float(inplane_mm), float(inplane_mm))
        d_in = distance_transform_edt(y_union_ext, sampling=sampling)
        d_out = distance_transform_edt(~y_union_ext, sampling=sampling)
        s_gt_ext = np.tanh((d_in - d_out) / float(sdf_scale_mm)).astype(np.float32)

    crop_h, crop_w = int(crop_size[0]), int(crop_size[1])
    slab_depth = int(valid_z.shape[0])
    y_crop = y_ext[
        h_z : h_z + slab_depth, h_xy : h_xy + crop_h, h_xy : h_xy + crop_w
    ].astype(np.int64, copy=True)
    s_gt = s_gt_ext[
        h_z : h_z + slab_depth, h_xy : h_xy + crop_h, h_xy : h_xy + crop_w
    ].astype(np.float32, copy=True)

    y_crop[~valid_z] = 0
    s_gt[~valid_z] = 0.0

    y_edge = np.zeros_like(s_gt, dtype=np.float32)
    for t in range(y_crop.shape[0]):
        if not valid_z[t]:
            continue
        tum_t = y_crop[t] == 2
        if np.any(tum_t):
            eroded = binary_erosion(tum_t, border_value=0)
            y_edge[t] = np.logical_xor(tum_t, eroded).astype(np.float32)

    return y_crop, s_gt, y_edge


def extract_stage1_roi_and_delta_hu(
    p_union_zyx: np.ndarray,
    hu_raw_zyx: np.ndarray,
    res_zooms: Sequence[float],
    threshold: float = 0.35,
    retry_threshold: float = 0.15,
    min_cc_vol_mm3: float = 500.0,
    z_margin: int = 2,
    xy_margin_px: int = 30,
    tile_size: int = 192,
    stride: int = 96,
    z_inference_stride: int = 8,
    slab_depth: int = 16,
) -> dict[str, Any]:
    """Compute Stage-1 ROI bounds, XY tile grid, Z-slab plan, and safe delta_HU stats.

    Operates strictly on Stage-1 predicted ``p_union_zyx`` and ``hu_raw_zyx``
    without accessing ground-truth labels.
    """
    if p_union_zyx.shape != hu_raw_zyx.shape:
        raise ValueError(
            f"Shape mismatch between p_union {p_union_zyx.shape} and hu_raw {hu_raw_zyx.shape}."
        )
    d, h_res, w_res = p_union_zyx.shape
    voxel_vol_mm3 = float(np.prod([float(v) for v in res_zooms[:3]]))

    used_threshold = float(threshold)
    cc_mask = extract_valid_3d_cc_mask(
        p_union_zyx > used_threshold, voxel_vol_mm3, min_cc_vol_mm3
    )
    cc_vol_mm3 = float(cc_mask.sum()) * voxel_vol_mm3

    if cc_vol_mm3 < float(min_cc_vol_mm3):
        used_threshold = float(retry_threshold)
        cc_mask = extract_valid_3d_cc_mask(
            p_union_zyx > used_threshold, voxel_vol_mm3, min_cc_vol_mm3
        )
        cc_vol_mm3 = float(cc_mask.sum()) * voxel_vol_mm3

    if not np.any(cc_mask):
        localization_failed = True
        z_start, z_end = 0, d - 1
        bbox_yxyx = [0, h_res - 1, 0, w_res - 1]
        expanded_bbox_yxyx = [0, h_res - 1, 0, w_res - 1]
        tiles = build_full_image_xy_tile_grid(
            (h_res, w_res), tile_size=tile_size, stride=stride
        )
        z_plan = get_z_slab_plan(
            0, d - 1, d, slab_depth=slab_depth, infer_stride=z_inference_stride
        )
    else:
        localization_failed = False
        zs, ys, xs = np.where(cc_mask)
        z_start, z_end = compute_z_active_interval(
            int(zs.min()), int(zs.max()), d, margin=z_margin
        )
        bbox_yxyx = [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())]
        tiles, exp_box = build_xy_tile_grid(
            tuple(bbox_yxyx),
            (h_res, w_res),
            margin_px=xy_margin_px,
            tile_size=tile_size,
            stride=stride,
        )
        expanded_bbox_yxyx = list(exp_box)
        z_plan = get_z_slab_plan(
            z_start,
            z_end,
            d,
            slab_depth=slab_depth,
            infer_stride=z_inference_stride,
        )

    mu_eff, sigma_eff, n_omega = compute_delta_hu_stats(hu_raw_zyx, p_union_zyx)
    return {
        "z_start": int(z_start),
        "z_end": int(z_end),
        "bbox_yxyx": bbox_yxyx,
        "expanded_bbox_yxyx": expanded_bbox_yxyx,
        "tiles": [[int(y0), int(x0)] for y0, x0 in tiles],
        "z_plan": z_plan,
        "mu_eff": float(mu_eff),
        "sigma_eff": float(sigma_eff),
        "omega_voxels": int(n_omega),
        "used_threshold": float(used_threshold),
        "cc_volume_mm3": float(cc_vol_mm3),
        "localization_failed": bool(localization_failed),
    }


def build_roi_coverage_mask(
    shape_zyx: Tuple[int, int, int],
    roi_dict: dict[str, Any],
    tile_size: int = 192,
    slab_depth: int = 16,
) -> np.ndarray:
    """Build boolean 3D ROI coverage mask over all inference Z-slabs and XY-tiles."""
    d, h_res, w_res = (int(v) for v in shape_zyx)
    roi_mask = np.zeros((d, h_res, w_res), dtype=bool)
    z_starts = roi_dict["z_plan"]["infer_starts"]
    tiles = roi_dict["tiles"]
    for z0 in z_starts:
        zs = max(0, int(z0))
        ze = min(d, int(z0) + int(slab_depth))
        if ze <= zs:
            continue
        for y0, x0 in tiles:
            ys = max(0, int(y0))
            ye = min(h_res, int(y0) + int(tile_size))
            xs = max(0, int(x0))
            xe = min(w_res, int(x0) + int(tile_size))
            if ye > ys and xe > xs:
                roi_mask[zs:ze, ys:ye, xs:xe] = True
    return roi_mask


def audit_stage1_roi_coverage(
    prob_volumes: dict[str, np.ndarray | str | Path],
    cache_dir: str | Path,
    patient_ids: Sequence[str],
    threshold: float = 0.35,
    retry_threshold: float = 0.15,
    min_cc_vol_mm3: float = 500.0,
    z_margin: int = 2,
    xy_margin_px: int = 30,
    tile_size: int = 192,
    stride: int = 96,
    z_inference_stride: int = 8,
    slab_depth: int = 16,
    min_mean_coverage: float = 0.99,
    min_scan_coverage: float = 0.95,
    audit_retry_threshold: float = 0.25,
    audit_retry_xy_margin_px: int = 48,
) -> dict[str, Any]:
    """Audit tumor ROI coverage on OOF train + val scans and auto-widen if < 99%."""
    cdir = Path(cache_dir)
    candidates = [
        (float(threshold), int(xy_margin_px), int(z_margin)),
        (float(audit_retry_threshold), int(audit_retry_xy_margin_px), int(z_margin)),
        (float(retry_threshold), int(audit_retry_xy_margin_px), int(z_margin) + 2),
        (float(retry_threshold), max(64, int(audit_retry_xy_margin_px) + 16), int(z_margin) + 4),
    ]

    history: list[dict[str, Any]] = []
    final_result: Optional[dict[str, Any]] = None

    for cand_thr, cand_xy, cand_zm in candidates:
        rois: dict[str, dict[str, Any]] = {}
        coverages: dict[str, float] = {}
        for pid in patient_ids:
            ct_zyx, mask_zyx, meta = load_cached_patient(cdir, pid, load_mask=True)
            prob_entry = prob_volumes[pid]
            p_union = (
                np.load(prob_entry)
                if isinstance(prob_entry, (str, Path))
                else prob_entry
            )
            roi = extract_stage1_roi_and_delta_hu(
                p_union_zyx=p_union,
                hu_raw_zyx=ct_zyx,
                res_zooms=meta["res_zooms"],
                threshold=cand_thr,
                retry_threshold=retry_threshold,
                min_cc_vol_mm3=min_cc_vol_mm3,
                z_margin=cand_zm,
                xy_margin_px=cand_xy,
                tile_size=tile_size,
                stride=stride,
                z_inference_stride=z_inference_stride,
                slab_depth=slab_depth,
            )
            rois[pid] = roi
            if mask_zyx is not None:
                tum = mask_zyx == 2
                tum_sum = int(tum.sum())
                if tum_sum > 0:
                    roi_mask = build_roi_coverage_mask(
                        mask_zyx.shape,
                        roi,
                        tile_size=tile_size,
                        slab_depth=slab_depth,
                    )
                    cov = float(np.sum(tum & roi_mask) / tum_sum)
                    coverages[pid] = cov
                    del roi_mask
            del p_union, ct_zyx, mask_zyx

        cov_vals = list(coverages.values())
        mean_cov = float(np.mean(cov_vals)) if cov_vals else 1.0
        min_cov = float(np.min(cov_vals)) if cov_vals else 1.0
        passed = (mean_cov >= float(min_mean_coverage)) and (
            min_cov >= float(min_scan_coverage)
        )
        attempt_summary = {
            "threshold": cand_thr,
            "xy_margin_px": cand_xy,
            "z_margin": cand_zm,
            "mean_coverage": mean_cov,
            "min_coverage": min_cov,
            "num_tumor_scans_audited": len(cov_vals),
            "num_localization_failures": sum(
                1 for r in rois.values() if r["localization_failed"]
            ),
            "passed": bool(passed),
        }
        history.append(attempt_summary)
        final_result = {
            "passed": bool(passed),
            "selected_params": {
                "threshold": cand_thr,
                "retry_threshold": float(retry_threshold),
                "min_cc_vol_mm3": float(min_cc_vol_mm3),
                "xy_margin_px": cand_xy,
                "z_margin": cand_zm,
            },
            "mean_coverage": mean_cov,
            "min_coverage": min_cov,
            "per_patient_coverage": coverages,
            "rois": rois,
            "history": history,
        }
        if passed:
            break

    assert final_result is not None
    return final_result
