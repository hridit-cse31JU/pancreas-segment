"""Evaluation utilities for reconstructing 3D predictions from 2D U-Net slices."""

from evaluation.evaluate import (
    evaluate_cohort,
    predict_patient_volume,
    save_prediction_nifti,
    save_qualitative_visualization,
)
from evaluation.prac_evaluate import (
    compare_prac_runs_wilcoxon,
    evaluate_prac_cohort,
    evaluate_tcia_healthy_controls,
    extract_stage1_rois_inference_only,
    generate_stage1_oof_and_eval_rois,
    load_stage1_fold_models,
    tune_prac_on_validation,
)

__all__ = [
    "predict_patient_volume",
    "save_prediction_nifti",
    "save_qualitative_visualization",
    "evaluate_cohort",
    "load_stage1_fold_models",
    "extract_stage1_rois_inference_only",
    "generate_stage1_oof_and_eval_rois",
    "tune_prac_on_validation",
    "evaluate_prac_cohort",
    "compare_prac_runs_wilcoxon",
    "evaluate_tcia_healthy_controls",
]
