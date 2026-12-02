"""Checkpoint saving and loading for resumable Kaggle/local training."""

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
    seed: int,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    epochs_without_improvement: int = 0,
    extra_state: Optional[dict[str, Any]] = None,
) -> Path:
    """Persist full training state so interrupted sessions can resume cleanly."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "epochs_without_improvement": int(epochs_without_improvement),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "config": config,
        "seed": int(seed),
    }
    if extra_state is not None:
        payload["extra_state"] = dict(extra_state)

    torch.save(payload, str(out_path))
    return out_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load model weights and optional optimizer/scheduler/scaler states."""
    ckpt_path = Path(path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    # weights_only=False because checkpoints also store config dicts and metrics
    checkpoint = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    return checkpoint
