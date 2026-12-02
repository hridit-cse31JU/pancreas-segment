"""Training utilities: loss functions, metrics, checkpointing, and trainer."""

from training.checkpoint import load_checkpoint, save_checkpoint
from training.drive_backup import (
    DriveBackupConfig,
    DriveBackupError,
    DriveBackupManager,
)
from training.losses import (
    CombinedCEDiceLoss,
    ForegroundSoftDiceLoss,
    MulticlassCrossEntropyLoss,
    build_loss_from_config,
)
from training.metrics import (
    aggregate_cohort_metrics,
    compute_binary_segmentation_metrics,
    compute_hd95_mm,
    compute_multiclass_patient_metrics,
)
from training.prac_losses import (
    Flat3ClassLoss,
    HierarchicalSDFLoss,
    Stage1UnionLoss,
    build_prac_loss_from_config,
    focal_tversky,
    masked_mean,
    soft_dice_loss,
)
from training.prac_metrics import (
    aggregate_prac_cohort_metrics,
    apply_postprocessing,
    compute_lesion_detection_metrics,
    compute_max_3d_diameter_mm,
    compute_nsd_mm,
    compute_paired_wilcoxon,
    compute_prac_patient_metrics,
    compute_tcia_fp_metrics,
)
from training.prac_trainer import (
    Stage1Trainer,
    Stage2Trainer,
    build_3d_gaussian_weights,
    build_warmup_cosine_scheduler,
    predict_stage1_union_prob_volume,
    predict_stage2_patient_probs,
    probabilities_to_discrete_mask,
    run_stage2_dry_run,
    set_prac_seed,
)
from training.trainer import Trainer, select_device, set_seed

__all__ = [
    "MulticlassCrossEntropyLoss",
    "ForegroundSoftDiceLoss",
    "CombinedCEDiceLoss",
    "build_loss_from_config",
    "masked_mean",
    "soft_dice_loss",
    "focal_tversky",
    "Stage1UnionLoss",
    "Flat3ClassLoss",
    "HierarchicalSDFLoss",
    "build_prac_loss_from_config",
    "compute_hd95_mm",
    "compute_binary_segmentation_metrics",
    "compute_multiclass_patient_metrics",
    "aggregate_cohort_metrics",
    "compute_nsd_mm",
    "compute_max_3d_diameter_mm",
    "compute_lesion_detection_metrics",
    "apply_postprocessing",
    "compute_prac_patient_metrics",
    "aggregate_prac_cohort_metrics",
    "compute_paired_wilcoxon",
    "compute_tcia_fp_metrics",
    "save_checkpoint",
    "load_checkpoint",
    "DriveBackupConfig",
    "DriveBackupError",
    "DriveBackupManager",
    "Trainer",
    "select_device",
    "set_seed",
    "Stage1Trainer",
    "Stage2Trainer",
    "build_3d_gaussian_weights",
    "build_warmup_cosine_scheduler",
    "predict_stage1_union_prob_volume",
    "predict_stage2_patient_probs",
    "probabilities_to_discrete_mask",
    "run_stage2_dry_run",
    "set_prac_seed",
]
