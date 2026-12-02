"""Preprocessing, configuration loading, and synchronized augmentation for CT volumes."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Optional, Tuple
import warnings

import nibabel as nib
import numpy as np
import yaml


@dataclass
class PreprocessConfig:
    """Configuration for 3D CT and mask preprocessing."""

    clip_hu: bool = True
    hu_min: float = -200.0
    hu_max: float = 300.0
    normalization: str = "zscore"
    target_slice_size: Optional[Tuple[int, int]] = None


def _deep_merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a shallow copy of ``base``."""
    merged: dict[str, Any] = dict(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge_dicts(merged[key], val)
        else:
            merged[key] = val
    return merged


def _load_config_recursive(path: Path, visited: set[Path]) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved in visited:
        raise ValueError(f"Circular base_config inheritance detected at: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    visited.add(resolved)
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}

    base_ref = config.pop("base_config", None)
    if base_ref:
        base_path = Path(base_ref)
        if not base_path.is_absolute():
            base_path = path.parent / base_path
        base_cfg = _load_config_recursive(base_path, visited)
        config = _deep_merge_dicts(base_cfg, config)
    return config


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary.

    Supports optional ``base_config`` inheritance (relative to the child YAML
    directory) with recursive dictionary merging; existing flat configs without
    ``base_config`` load identically.
    """
    return _load_config_recursive(Path(config_path), visited=set())


def resolve_data_root(
    cli_data_root: Optional[str | Path] = None,
    config: Optional[dict[str, Any]] = None,
) -> Path:
    """Resolve dataset root from CLI argument, MSD_DATA_ROOT env var, or config."""
    if cli_data_root is not None:
        return Path(cli_data_root)
    env_root = os.environ.get("MSD_DATA_ROOT")
    if env_root:
        return Path(env_root)
    if config is not None and config.get("paths", {}).get("data_root"):
        return Path(config["paths"]["data_root"])
    return Path("./data/Task07_Pancreas")


def is_nifti_file(path: Path) -> bool:
    """Return True for valid NIfTI files while ignoring macOS AppleDouble files."""
    if not path.is_file():
        return False
    name = path.name
    if name.startswith(".") or name.startswith("._"):
        return False
    return name.endswith(".nii.gz") or name.endswith(".nii")


def extract_patient_id(path: Path) -> str:
    """Extract patient identifier from a `.nii` or `.nii.gz` filename."""
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def load_nifti_canonical(
    path: str | Path, is_mask: bool = False
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """Load a NIfTI volume and reorient it to canonical RAS orientation.

    In canonical RAS orientation:
        - Axis 0: Left -> Right (R)
        - Axis 1: Posterior -> Anterior (A)
        - Axis 2: Inferior -> Superior (S) — axial slicing axis

    Args:
        path: Path to `.nii` or `.nii.gz` file.
        is_mask: When True, verifies discrete integer labels without
            interpolation and returns ``int64`` array; otherwise returns
            ``float32`` CT intensities.

    Returns:
        Tuple of ``(volume_array, canonical_affine, voxel_spacing)``.
    """
    nii = nib.load(str(path))
    canonical = nib.as_closest_canonical(nii)
    affine = np.asarray(canonical.affine, dtype=np.float64)
    zooms = canonical.header.get_zooms()[:3]
    spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]))

    if is_mask:
        raw = np.asarray(canonical.dataobj)
        if not np.all(np.isfinite(raw)):
            raise ValueError(f"Non-finite values found in mask: {path}")
        rounded = np.rint(raw)
        if not np.allclose(raw, rounded, atol=1e-5):
            raise ValueError(
                f"Mask contains non-integer values (possible interpolation artifact): {path}"
            )
        array = rounded.astype(np.int64)
    else:
        array = np.asarray(canonical.get_fdata(dtype=np.float32), dtype=np.float32)
        if not np.all(np.isfinite(array)):
            raise ValueError(f"Non-finite values found in CT image: {path}")

    return array, affine, spacing


def validate_volume_pair(
    image_shape: Tuple[int, ...],
    image_affine: np.ndarray,
    mask_shape: Tuple[int, ...],
    mask_affine: np.ndarray,
    patient_id: str = "",
) -> None:
    """Verify that image and mask share matching spatial dimensions and geometry."""
    prefix = f"[{patient_id}] " if patient_id else ""
    if image_shape[:3] != mask_shape[:3]:
        raise ValueError(
            f"{prefix}Spatial shape mismatch between image {image_shape[:3]} "
            f"and mask {mask_shape[:3]}."
        )
    if not np.allclose(image_affine, mask_affine, atol=1e-2):
        raise ValueError(
            f"{prefix}Affine geometry mismatch between image and mask.\n"
            f"Image affine:\n{image_affine}\nMask affine:\n{mask_affine}"
        )
    if not np.allclose(image_affine, mask_affine, atol=1e-4):
        warnings.warn(
            f"{prefix}Minor affine floating-point difference detected (<=1e-2).",
            stacklevel=2,
        )


def preprocess_ct_volume(
    volume: np.ndarray,
    clip_hu: bool = True,
    hu_min: float = -200.0,
    hu_max: float = 300.0,
    normalization: str = "zscore",
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply configurable HU clipping and intensity normalization to a 3D CT volume.

    Note:
        The default clipping window [-200, 300] HU and per-volume Z-score
        normalization are initial experimental settings for abdominal CT
        and can be adjusted in ``configs/default.yaml`` after dataset inspection.
    """
    vol = volume.astype(np.float32, copy=True)

    if clip_hu:
        vol = np.clip(vol, float(hu_min), float(hu_max))

    norm = (normalization or "none").lower()
    if norm == "zscore":
        mean = float(vol.mean())
        std = float(vol.std())
        vol = (vol - mean) / (std + eps)
    elif norm == "minmax":
        vmin = float(vol.min())
        vmax = float(vol.max())
        vol = (vol - vmin) / (vmax - vmin + eps)
    elif norm == "none":
        pass
    else:
        raise ValueError(
            f"Unsupported normalization mode '{normalization}'. "
            "Expected 'zscore', 'minmax', or 'none'."
        )

    return vol.astype(np.float32, copy=False)


def extract_axial_slice(volume: np.ndarray, slice_idx: int) -> np.ndarray:
    """Extract a 2D axial slice along the canonical superior-inferior axis (axis 2)."""
    return volume[:, :, slice_idx]


def pad_or_crop_slice_pair(
    image_2d: np.ndarray,
    mask_2d: np.ndarray,
    target_size: Optional[Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministically center-pad or center-crop a 2D slice pair without interpolation.

    Only applied when ``target_size`` is explicitly specified in configuration.
    Mask padding uses class 0 (background) so discrete integer labels are preserved.
    """
    if target_size is None:
        return image_2d, mask_2d

    target_h, target_w = int(target_size[0]), int(target_size[1])
    h, w = image_2d.shape

    # Pad if smaller than target_size
    pad_h = max(0, target_h - h)
    pad_w = max(0, target_w - w)
    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        img_pad_val = float(image_2d.min())
        image_2d = np.pad(
            image_2d,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=img_pad_val,
        )
        mask_2d = np.pad(
            mask_2d,
            ((pad_top, pad_bottom), (pad_left, pad_right)),
            mode="constant",
            constant_values=0,
        )

    # Center-crop if larger than target_size
    h, w = image_2d.shape
    if h > target_h:
        start_h = (h - target_h) // 2
        image_2d = image_2d[start_h : start_h + target_h, :]
        mask_2d = mask_2d[start_h : start_h + target_h, :]
    if w > target_w:
        start_w = (w - target_w) // 2
        image_2d = image_2d[:, start_w : start_w + target_w]
        mask_2d = mask_2d[:, start_w : start_w + target_w]

    return image_2d, mask_2d


class SynchronizedAugmentor:
    """Conservative, lossless 2D augmentations synchronized across image and mask.

    Uses only exact axis flips and 90-degree rotations so segmentation masks
    never undergo spatial interpolation and always preserve exact integer labels.
    """

    def __init__(
        self,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.0,
        rotate_90_prob: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        self.horizontal_flip_prob = float(horizontal_flip_prob)
        self.vertical_flip_prob = float(vertical_flip_prob)
        self.rotate_90_prob = float(rotate_90_prob)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def __call__(
        self, image_2d: np.ndarray, mask_2d: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.rng.random() < self.horizontal_flip_prob:
            image_2d = np.flip(image_2d, axis=1)
            mask_2d = np.flip(mask_2d, axis=1)

        if self.rng.random() < self.vertical_flip_prob:
            image_2d = np.flip(image_2d, axis=0)
            mask_2d = np.flip(mask_2d, axis=0)

        if self.rng.random() < self.rotate_90_prob:
            k = int(self.rng.integers(1, 4))
            image_2d = np.rot90(image_2d, k=k)
            mask_2d = np.rot90(mask_2d, k=k)

        return np.ascontiguousarray(image_2d), np.ascontiguousarray(mask_2d)
