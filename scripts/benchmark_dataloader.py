"""Benchmark baseline slice shuffling vs. PatientGroupedBatchSampler DataLoader."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import (
    PancreasSliceDataset,
    PatientGroupedBatchSampler,
    _safe_slice_collate_fn,
    _worker_init_fn,
)
from data.preprocessing import (
    PreprocessConfig,
    SynchronizedAugmentor,
    load_config,
    resolve_data_root,
)
from data.splitting import create_patient_splits, discover_labelled_patients, load_splits


def simulate_worker_lru_cache(
    batch_indices: list[list[int]],
    samples: list[tuple[int, int]],
    num_workers: int,
    cache_size: int,
) -> dict[str, Any]:
    """Compute exact per-worker LRU hits/misses for a sequence of batches."""
    effective_workers = max(1, int(num_workers))
    caches: list[OrderedDict[int, bool]] = [
        OrderedDict() for _ in range(effective_workers)
    ]
    hits = 0
    misses = 0

    for b_idx, batch in enumerate(batch_indices):
        worker_cache = caches[b_idx % effective_workers]
        for sample_idx in batch:
            patient_idx, _ = samples[sample_idx]
            if patient_idx in worker_cache:
                hits += 1
                worker_cache.move_to_end(patient_idx)
            else:
                misses += 1
                worker_cache[patient_idx] = True
                while len(worker_cache) > cache_size:
                    worker_cache.popitem(last=False)

    total = hits + misses
    return {
        "hits": hits,
        "misses": misses,
        "total_fetches": total,
        "hit_rate": (hits / total) if total > 0 else 0.0,
    }


def _make_synthetic_records(root: Path, num_patients: int = 20, num_slices: int = 24) -> list[dict[str, Any]]:
    images_tr = root / "imagesTr"
    labels_tr = root / "labelsTr"
    images_tr.mkdir(parents=True, exist_ok=True)
    labels_tr.mkdir(parents=True, exist_ok=True)

    affine = np.eye(4)
    rng = np.random.default_rng(42)
    for i in range(num_patients):
        pid = f"syn_{i:03d}"
        vol = rng.normal(40.0, 50.0, size=(64, 64, num_slices)).astype(np.float32)
        mask = np.zeros((64, 64, num_slices), dtype=np.uint8)
        mask[20:40, 20:40, 4 : num_slices - 4] = 1
        nib.save(nib.Nifti1Image(vol, affine), str(images_tr / f"{pid}.nii.gz"))
        nib.save(nib.Nifti1Image(mask, affine), str(labels_tr / f"{pid}.nii.gz"))

    records, _ = discover_labelled_patients(root)
    return records


def _run_loader_benchmark(
    label: str,
    loader: DataLoader,
    dataset: PancreasSliceDataset,
    epochs: int,
    max_batches: int | None,
) -> dict[str, Any]:
    dataset.reset_cache_stats()
    total_slices = 0
    total_batches = 0
    unique_epoch0: set[tuple[str, int]] = set()

    t0 = time.perf_counter()
    for ep in range(epochs):
        if hasattr(loader.batch_sampler, "set_epoch"):
            loader.batch_sampler.set_epoch(ep)
        for b_idx, batch in enumerate(loader):
            bs = batch["image"].shape[0]
            total_slices += bs
            total_batches += 1
            if ep == 0:
                for pid, s_idx in zip(batch["patient_id"], batch["slice_idx"].tolist()):
                    unique_epoch0.add((pid, int(s_idx)))
            if max_batches is not None and (b_idx + 1) >= max_batches:
                break
    elapsed = time.perf_counter() - t0

    res = {
        "mode": label,
        "epochs": epochs,
        "batches_measured": total_batches,
        "slices_measured": total_slices,
        "unique_slices_epoch0": len(unique_epoch0),
        "elapsed_sec": round(elapsed, 4),
        "slices_per_sec": round(total_slices / max(elapsed, 1e-9), 2),
        "batches_per_sec": round(total_batches / max(elapsed, 1e-9), 2),
    }
    if loader.num_workers == 0:
        res["in_process_cache_stats"] = dataset.get_cache_stats()
    return res


def run_benchmark(
    patient_records: list[dict[str, Any]],
    data_root: Path,
    config: dict[str, Any],
    epochs: int = 1,
    max_batches: int | None = None,
    num_workers_override: int | None = None,
) -> dict[str, Any]:
    data_cfg = config.get("data", {})
    aug_cfg = config.get("augmentation", {})
    train_cfg = config.get("training", {})

    batch_size = int(data_cfg.get("batch_size", 2))
    num_workers = (
        int(num_workers_override)
        if num_workers_override is not None
        else int(data_cfg.get("num_workers", 2))
    )
    cache_size = int(data_cfg.get("volume_cache_size", 4))
    patient_window_size = max(
        1, min(int(data_cfg.get("patient_window_size", cache_size)), cache_size)
    )
    seed = int(train_cfg.get("seed", 42))

    preprocess_cfg = PreprocessConfig(
        clip_hu=bool(data_cfg.get("clip_hu", True)),
        hu_min=float(data_cfg.get("hu_min", -200.0)),
        hu_max=float(data_cfg.get("hu_max", 300.0)),
        normalization=str(data_cfg.get("normalization", "zscore")),
        target_slice_size=data_cfg.get("target_slice_size"),
    )

    augmentor = None
    if aug_cfg.get("enabled", True):
        augmentor = SynchronizedAugmentor(
            horizontal_flip_prob=float(aug_cfg.get("horizontal_flip_prob", 0.5)),
            vertical_flip_prob=float(aug_cfg.get("vertical_flip_prob", 0.0)),
            rotate_90_prob=float(aug_cfg.get("rotate_90_prob", 0.5)),
            seed=seed,
        )

    ds_baseline = PancreasSliceDataset(
        patient_records,
        data_root=data_root,
        preprocess_config=preprocess_cfg,
        augmentor=augmentor,
        cache_size=cache_size,
    )
    ds_grouped = PancreasSliceDataset(
        patient_records,
        data_root=data_root,
        preprocess_config=preprocess_cfg,
        augmentor=augmentor,
        cache_size=cache_size,
    )

    # Simulate exact LRU behavior across the full epoch order
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(ds_baseline)).tolist()
    baseline_batches = [perm[i : i + batch_size] for i in range(0, len(perm), batch_size)]
    if max_batches is not None:
        baseline_batches_sim = baseline_batches[:max_batches]
    else:
        baseline_batches_sim = baseline_batches
    baseline_lru = simulate_worker_lru_cache(
        baseline_batches_sim, ds_baseline.samples, num_workers, cache_size
    )

    grouped_sampler = PatientGroupedBatchSampler(
        ds_grouped.samples,
        batch_size=batch_size,
        patient_window_size=patient_window_size,
        seed=seed,
        drop_last=False,
    )
    grouped_batches = grouped_sampler._plan_epoch_batches(0)
    grouped_batches_sim = (
        grouped_batches[:max_batches] if max_batches is not None else grouped_batches
    )
    grouped_lru = simulate_worker_lru_cache(
        grouped_batches_sim, ds_grouped.samples, num_workers, cache_size
    )

    worker_kwargs: dict[str, Any] = {}
    if num_workers > 0:
        worker_kwargs["persistent_workers"] = bool(
            data_cfg.get("persistent_workers", True)
        )
        worker_kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))
        worker_kwargs["worker_init_fn"] = _worker_init_fn

    baseline_loader = DataLoader(
        ds_baseline,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=_safe_slice_collate_fn,
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
    )
    grouped_loader = DataLoader(
        ds_grouped,
        batch_sampler=grouped_sampler,
        num_workers=num_workers,
        collate_fn=_safe_slice_collate_fn,
        **worker_kwargs,
    )

    baseline_metrics = _run_loader_benchmark(
        "baseline_slice_shuffle",
        baseline_loader,
        ds_baseline,
        epochs=epochs,
        max_batches=max_batches,
    )
    baseline_metrics["simulated_per_worker_lru"] = baseline_lru

    grouped_metrics = _run_loader_benchmark(
        "patient_grouped_window",
        grouped_loader,
        ds_grouped,
        epochs=epochs,
        max_batches=max_batches,
    )
    grouped_metrics["simulated_per_worker_lru"] = grouped_lru

    speedup = baseline_metrics["elapsed_sec"] / max(grouped_metrics["elapsed_sec"], 1e-9)

    return {
        "settings": {
            "num_patients": len(patient_records),
            "total_slices": len(ds_grouped),
            "batch_size": batch_size,
            "num_workers": num_workers,
            "volume_cache_size": cache_size,
            "patient_window_size": patient_window_size,
            "persistent_workers": worker_kwargs.get("persistent_workers", False),
            "prefetch_factor": worker_kwargs.get("prefetch_factor", None),
        },
        "baseline_slice_shuffle": baseline_metrics,
        "patient_grouped_window": grouped_metrics,
        "measured_wall_time_speedup": round(speedup, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark baseline slice-shuffle vs PatientGroupedBatchSampler DataLoader."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--splits-path", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-patients", type=int, default=None)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run benchmark on a temporary synthetic NIfTI cohort.",
    )
    args = parser.parse_args()

    config = load_config(args.config) if Path(args.config).is_file() else {}

    if args.synthetic:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            records = _make_synthetic_records(root, num_patients=20, num_slices=24)
            if args.max_patients is not None:
                records = records[: args.max_patients]
            result = run_benchmark(
                records,
                data_root=root,
                config=config,
                epochs=args.epochs,
                max_batches=args.max_batches,
                num_workers_override=args.num_workers,
            )
            print(json.dumps(result, indent=2))
        return

    data_root = resolve_data_root(args.data_root, config)
    if args.splits_path and Path(args.splits_path).is_file():
        payload = load_splits(args.splits_path)
        records = payload["splits"]["train"]
    else:
        output_dir = Path(
            config.get("paths", {}).get("output_dir", "./outputs/baseline_unet")
        )
        default_splits = output_dir / config.get("paths", {}).get(
            "splits_file", "splits.json"
        )
        if default_splits.is_file():
            payload = load_splits(default_splits)
            records = payload["splits"]["train"]
        else:
            records, _ = discover_labelled_patients(data_root)

    if args.max_patients is not None:
        records = records[: args.max_patients]

    result = run_benchmark(
        records,
        data_root=data_root,
        config=config,
        epochs=args.epochs,
        max_batches=args.max_batches,
        num_workers_override=args.num_workers,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
