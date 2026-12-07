"""PRAC-2.5D v3.2.6 Stage-1 OOF/Ensemble ROI and Stage-2 3D evaluation utilities.

Preserves ``evaluation/evaluate.py`` intact for the ``M0_raw`` baseline.
"""

import csv
import json
from pathlib import Path
import tempfile
from typing import Any, Optional, Sequence

import numpy as np
import torch

from data.prac_preprocessing import (
    audit_stage1_roi_coverage,
    extract_stage1_roi_and_delta_hu,
    load_cached_patient,
    load_native_nifti,
    prepare_patient_cache,
)
from data.preprocessing import extract_patient_id, is_nifti_file
from evaluation.evaluate import save_prediction_nifti, save_qualitative_visualization
from models.prac_unet import PRAC25DUNet
from models.stage1_localizer import Stage1ResNet18UNet
from training.checkpoint import load_checkpoint
from training.prac_metrics import (
    aggregate_prac_cohort_metrics,
    apply_postprocessing,
    compute_paired_wilcoxon,
    compute_prac_patient_metrics,
    compute_tcia_fp_metrics,
)
from training.prac_trainer import (
    predict_stage1_union_prob_volume,
    predict_stage2_patient_probs,
    probabilities_to_discrete_mask,
)


def load_stage1_fold_models(
    stage1_dir: str | Path,
    num_folds: int,
    config: dict[str, Any],
    device: torch.device,
) -> list[Stage1ResNet18UNet]:
    """Load all trained Stage-1 fold checkpoints (with pretrained=False before loading)."""
    s1_dir = Path(stage1_dir)
    groups = int(config.get("model", {}).get("groups", 8))
    models: list[Stage1ResNet18UNet] = []
    for k in range(int(num_folds)):
        ckpt_path = s1_dir / f"stage1_fold{k}_best.pth"
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Stage-1 fold {k} best checkpoint not found: {ckpt_path}"
            )
        model = Stage1ResNet18UNet(pretrained=False, groups=groups).to(device)
        load_checkpoint(ckpt_path, model=model, map_location=device)
        model.eval()
        models.append(model)
    return models


def extract_stage1_rois_inference_only(
    models: Stage1ResNet18UNet | Sequence[Stage1ResNet18UNet],
    patient_records: Sequence[dict[str, Any]],
    cache_dir: str | Path,
    config: dict[str, Any],
    device: torch.device,
    roi_params: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Run Stage-1 ensemble inference and extract ROIs without accessing ground truth."""
    cdir = Path(cache_dir)
    roi_cfg = config.get("roi", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    in_sz = model_cfg.get("input_size", [256, 256])
    input_size = (int(in_sz[0]), int(in_sz[1]))
    infer_bs = int(roi_cfg.get("infer_batch_size", 32))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    rois: dict[str, dict[str, Any]] = {}
    for rec in patient_records:
        pid = str(rec["patient_id"])
        # Load CT + meta ONLY (load_mask=False guarantees zero ground-truth access)
        ct_zyx, _, meta = load_cached_patient(cdir, pid, load_mask=False)
        p_union = predict_stage1_union_prob_volume(
            models=models,
            ct_zyx=ct_zyx,
            device=device,
            batch_size=infer_bs,
            input_size=input_size,
            use_amp=use_amp,
        )
        rois[pid] = extract_stage1_roi_and_delta_hu(
            p_union_zyx=p_union,
            hu_raw_zyx=ct_zyx,
            res_zooms=meta["res_zooms"],
            threshold=float(roi_params["threshold"]),
            retry_threshold=float(roi_params["retry_threshold"]),
            min_cc_vol_mm3=float(roi_params["min_cc_vol_mm3"]),
            z_margin=int(roi_params["z_margin"]),
            xy_margin_px=int(roi_params["xy_margin_px"]),
            tile_size=int(roi_cfg.get("tile_size", 192)),
            stride=int(roi_cfg.get("tile_stride", 96)),
            z_inference_stride=int(roi_cfg.get("z_inference_stride", 8)),
            slab_depth=int(roi_cfg.get("slab_depth", 16)),
        )
    return rois


def generate_stage1_oof_and_eval_rois(
    splits_payload: dict[str, Any],
    folds_payload: dict[str, Any],
    cache_dir: str | Path,
    stage1_dir: str | Path,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Generate strict OOF train ROIs, ensemble val/test ROIs, and run coverage audit."""
    cdir = Path(cache_dir)
    s1_dir = Path(stage1_dir)
    s1_dir.mkdir(parents=True, exist_ok=True)

    folds = folds_payload["folds"]
    num_folds = len(folds)
    roi_cfg = config.get("roi", {})
    model_cfg = config.get("model", {})
    train_cfg = config.get("training", {})

    in_sz = model_cfg.get("input_size", [256, 256])
    input_size = (int(in_sz[0]), int(in_sz[1]))
    infer_bs = int(roi_cfg.get("infer_batch_size", 32))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    fold_models = load_stage1_fold_models(
        stage1_dir=s1_dir, num_folds=num_folds, config=config, device=device
    )

    train_ids = [str(r["patient_id"]) for r in splits_payload["splits"]["train"]]
    val_recs = splits_payload["splits"]["val"]
    val_ids = [str(r["patient_id"]) for r in val_recs]
    oof_fold_map: dict[str, int] = {}

    with tempfile.TemporaryDirectory(prefix="stage1_oof_probs_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        # Stream per-patient float16 probability maps to disk so peak RAM stays bounded
        prob_volumes: dict[str, Path] = {}

        # 1. Strict OOF predictions for training patients (each patient predicted ONLY by its held-out fold)
        for k in range(num_folds):
            fold_val_recs = folds[f"fold_{k}"]["val"]
            fold_train_ids = {str(r["patient_id"]) for r in folds[f"fold_{k}"]["train"]}
            model_k = fold_models[k]
            for rec in fold_val_recs:
                pid = str(rec["patient_id"])
                if pid in fold_train_ids:
                    raise AssertionError(f"OOF leakage detected for patient '{pid}' in fold {k}.")
                if pid in oof_fold_map:
                    raise AssertionError(f"Duplicate OOF patient '{pid}'.")
                ct_zyx, _, _ = load_cached_patient(cdir, pid, load_mask=False)
                p_union = predict_stage1_union_prob_volume(
                    models=model_k,
                    ct_zyx=ct_zyx,
                    device=device,
                    batch_size=infer_bs,
                    input_size=input_size,
                    use_amp=use_amp,
                )
                prob_path = tmp_dir / f"{pid}_prob.npy"
                np.save(prob_path, p_union.astype(np.float16))
                prob_volumes[pid] = prob_path
                oof_fold_map[pid] = k
                del ct_zyx, p_union

        if set(oof_fold_map.keys()) != set(train_ids):
            raise AssertionError(
                "OOF predictions do not cover exact Protocol-A training patients."
            )

        # 2. 5-fold ensemble predictions on val (no GT used for predictions)
        for rec in val_recs:
            pid = str(rec["patient_id"])
            ct_zyx, _, _ = load_cached_patient(cdir, pid, load_mask=False)
            p_union = predict_stage1_union_prob_volume(
                models=fold_models,
                ct_zyx=ct_zyx,
                device=device,
                batch_size=infer_bs,
                input_size=input_size,
                use_amp=use_amp,
            )
            prob_path = tmp_dir / f"{pid}_prob.npy"
            np.save(prob_path, p_union.astype(np.float16))
            prob_volumes[pid] = prob_path
            del ct_zyx, p_union

        # 3. Coverage audit on OOF train + val (never touches test)
        audit_res = audit_stage1_roi_coverage(
            prob_volumes=prob_volumes,
            cache_dir=cdir,
            patient_ids=train_ids + val_ids,
            threshold=float(roi_cfg.get("threshold", 0.35)),
            retry_threshold=float(roi_cfg.get("retry_threshold", 0.15)),
            min_cc_vol_mm3=float(roi_cfg.get("min_cc_volume_mm3", 500.0)),
            z_margin=int(roi_cfg.get("z_safety_margin", 2)),
            xy_margin_px=int(roi_cfg.get("xy_margin_px", 30)),
            tile_size=int(roi_cfg.get("tile_size", 192)),
            stride=int(roi_cfg.get("tile_stride", 96)),
            z_inference_stride=int(roi_cfg.get("z_inference_stride", 8)),
            slab_depth=int(roi_cfg.get("slab_depth", 16)),
            min_mean_coverage=float(roi_cfg.get("audit_min_mean_coverage", 0.99)),
            min_scan_coverage=float(roi_cfg.get("audit_min_scan_coverage", 0.95)),
            audit_retry_threshold=float(roi_cfg.get("audit_retry_threshold", 0.25)),
            audit_retry_xy_margin_px=int(roi_cfg.get("audit_retry_xy_margin_px", 48)),
        )

    train_rois: dict[str, dict[str, Any]] = {}
    for pid in train_ids:
        entry = dict(audit_res["rois"][pid])
        entry["oof_fold"] = oof_fold_map[pid]
        train_rois[pid] = entry

    val_rois = {pid: dict(audit_res["rois"][pid]) for pid in val_ids}

    # 4. Inference-only 5-fold ensemble ROI extraction on test using locked audit params
    test_recs = splits_payload["splits"]["test"]
    test_rois = extract_stage1_rois_inference_only(
        models=fold_models,
        patient_records=test_recs,
        cache_dir=cdir,
        config=config,
        device=device,
        roi_params=audit_res["selected_params"],
    )

    with (s1_dir / "stage1_rois_train_oof.json").open("w", encoding="utf-8") as f:
        json.dump(train_rois, f, indent=2)
    with (s1_dir / "stage1_rois_val.json").open("w", encoding="utf-8") as f:
        json.dump(val_rois, f, indent=2)
    with (s1_dir / "stage1_rois_test.json").open("w", encoding="utf-8") as f:
        json.dump(test_rois, f, indent=2)

    audit_summary = {
        "passed": audit_res["passed"],
        "selected_params": audit_res["selected_params"],
        "mean_coverage": audit_res["mean_coverage"],
        "min_coverage": audit_res["min_coverage"],
        "per_patient_coverage": audit_res["per_patient_coverage"],
        "history": audit_res["history"],
    }
    with (s1_dir / "stage1_coverage_audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    return {
        "train_rois": train_rois,
        "val_rois": val_rois,
        "test_rois": test_rois,
        "audit": audit_summary,
    }


def _save_per_patient_csv(
    rows: list[dict[str, Any]], csv_path: Path
) -> None:
    if not rows:
        return
    fieldnames = ["patient_id"] + [k for k in rows[0].keys() if k != "patient_id"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def tune_prac_on_validation(
    model: PRAC25DUNet,
    val_records: Sequence[dict[str, Any]],
    val_rois: dict[str, dict[str, Any]],
    cache_dir: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Tune threshold tau in {0.35..0.55} and PP0/PP1/PP2 on validation split ONLY."""
    cdir = Path(cache_dir)
    droot = Path(data_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = config.get("evaluation", {})
    train_cfg = config.get("training", {})
    use_tta = bool(eval_cfg.get("tta_4x_xy_flip", True))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    infer_bs = int(eval_cfg.get("infer_batch_size", 2))
    tau_grid = [float(t) for t in eval_cfg.get("threshold_grid", [0.35, 0.40, 0.45, 0.50, 0.55])]
    vmin_grid = [
        float(v)
        for v in eval_cfg.get("postprocessing_vmin_candidates", [0, 15, 30, 50, 100])
    ]

    # Run Stage-2 inference ONCE per val patient (zero GT used during prediction)
    val_preds_native: dict[str, dict[str, Any]] = {}
    for rec in val_records:
        pid = str(rec["patient_id"])
        ct_zyx, _, meta = load_cached_patient(cdir, pid, load_mask=False)
        probs_native, _ = predict_stage2_patient_probs(
            model=model,
            ct_zyx=ct_zyx,
            meta=meta,
            roi_dict=val_rois[pid],
            config=config,
            device=device,
            use_tta=use_tta,
            infer_batch_size=infer_bs,
            use_amp=use_amp,
        )
        gt_orig, orig_affine, orig_spacing = load_native_nifti(
            droot / rec["mask_relpath"], is_mask=True
        )
        val_preds_native[pid] = {
            "probs": probs_native,
            "gt_vol": gt_orig,
            "spacing": orig_spacing,
            "affine": orig_affine,
        }

    # Build PP candidates: PP0, PP1, and PP2 across V_min grid
    pp_candidates: list[tuple[str, Optional[float]]] = [("pp0", 0.0), ("pp1", 50.0)]
    for vmin in vmin_grid:
        pp_candidates.append(("pp2", vmin))

    grid_results: list[dict[str, Any]] = []
    best_entry: Optional[dict[str, Any]] = None

    for tau in tau_grid:
        for pp_mode, vmin in pp_candidates:
            per_patient_fast: list[dict[str, Any]] = []
            for rec in val_records:
                pid = str(rec["patient_id"])
                item = val_preds_native[pid]
                raw_mask = probabilities_to_discrete_mask(
                    item["probs"], tumor_threshold=tau, union_threshold=0.50
                )
                pp_mask = apply_postprocessing(
                    raw_mask,
                    spacing=item["spacing"],
                    mode=pp_mode,
                    v_min_mm3=vmin if pp_mode == "pp2" else None,
                )
                m = compute_prac_patient_metrics(
                    pred_vol=pp_mask,
                    gt_vol=item["gt_vol"],
                    spacing=item["spacing"],
                    compute_surfaces=False,
                )
                m["patient_id"] = pid
                per_patient_fast.append(m)

            agg = aggregate_prac_cohort_metrics(per_patient_fast)
            tum_mean = float(agg["tumor_3d"]["dice"]["mean"] or 0.0)
            small_mean = float(agg["small_tumor_combined"]["dice"]["mean"] or tum_mean)
            entry = {
                "tumor_threshold": tau,
                "pp_mode": pp_mode,
                "v_min_mm3": vmin,
                "val_tumor_dice": tum_mean,
                "val_small_tumor_dice": small_mean,
                "val_pancreas_dice": float(agg["pancreas_3d"]["dice"]["mean"] or 0.0),
                "summary": agg,
            }
            grid_results.append(entry)
            if best_entry is None or (
                (tum_mean > best_entry["val_tumor_dice"] + 1e-6)
                or (
                    abs(tum_mean - best_entry["val_tumor_dice"]) <= 1e-6
                    and small_mean > best_entry["val_small_tumor_dice"] + 1e-6
                )
            ):
                best_entry = entry

    assert best_entry is not None
    best_tau = float(best_entry["tumor_threshold"])

    # Compute full surface metrics for PP0, PP1, and best PP2 at best_tau on validation
    def _full_pp_summary(mode: str, vmin_val: Optional[float]) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for rec in val_records:
            pid = str(rec["patient_id"])
            item = val_preds_native[pid]
            raw_mask = probabilities_to_discrete_mask(
                item["probs"], tumor_threshold=best_tau, union_threshold=0.50
            )
            pp_mask = apply_postprocessing(
                raw_mask,
                spacing=item["spacing"],
                mode=mode,
                v_min_mm3=vmin_val if mode == "pp2" else None,
            )
            m = compute_prac_patient_metrics(
                pred_vol=pp_mask,
                gt_vol=item["gt_vol"],
                spacing=item["spacing"],
                compute_surfaces=True,
            )
            m["patient_id"] = pid
            rows.append(m)
        return aggregate_prac_cohort_metrics(rows)

    pp2_best_entries = [
        e for e in grid_results if e["pp_mode"] == "pp2" and e["tumor_threshold"] == best_tau
    ]
    best_pp2_entry = max(
        pp2_best_entries,
        key=lambda e: (e["val_tumor_dice"], e["val_small_tumor_dice"]),
    )

    locked_decision = {
        "tumor_threshold": best_tau,
        "union_threshold": 0.50,
        "pp_mode": best_entry["pp_mode"],
        "v_min_mm3": best_entry["v_min_mm3"],
        "tta_4x_xy_flip": use_tta,
        "selected_on_split": "val",
    }
    tuning_payload = {
        "locked_decision": locked_decision,
        "pp_ablation_at_best_tau": {
            "pp0": _full_pp_summary("pp0", 0.0),
            "pp1": _full_pp_summary("pp1", 50.0),
            "pp2_best": _full_pp_summary("pp2", best_pp2_entry["v_min_mm3"]),
            "pp2_best_v_min_mm3": best_pp2_entry["v_min_mm3"],
        },
        "grid_results": grid_results,
    }
    with (out_dir / "val_tuning_results.json").open("w", encoding="utf-8") as f:
        json.dump(tuning_payload, f, indent=2)
    with (out_dir / "locked_eval_decision.json").open("w", encoding="utf-8") as f:
        json.dump(locked_decision, f, indent=2)
    return tuning_payload


@torch.no_grad()
def evaluate_prac_cohort(
    model: PRAC25DUNet,
    patient_records: Sequence[dict[str, Any]],
    rois: dict[str, dict[str, Any]],
    cache_dir: str | Path,
    data_root: str | Path,
    output_dir: str | Path,
    config: dict[str, Any],
    device: torch.device,
    tumor_threshold: float = 0.50,
    union_threshold: float = 0.50,
    pp_mode: str = "pp0",
    v_min_mm3: Optional[float] = None,
) -> dict[str, Any]:
    """Evaluate trained Stage-2 model on native NIfTI grids with 3D Gaussian blending + TTA."""
    cdir = Path(cache_dir)
    droot = Path(data_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_cfg = config.get("evaluation", {})
    train_cfg = config.get("training", {})
    use_tta = bool(eval_cfg.get("tta_4x_xy_flip", True))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    infer_bs = int(eval_cfg.get("infer_batch_size", 2))
    save_nifti = bool(eval_cfg.get("save_nifti_predictions", True))
    save_vis = bool(eval_cfg.get("save_visualizations", True))
    max_vis = int(eval_cfg.get("max_visualizations", 10))

    per_patient: list[dict[str, Any]] = []
    vis_saved = 0

    for rec in patient_records:
        pid = str(rec["patient_id"])
        ct_zyx, _, meta = load_cached_patient(cdir, pid, load_mask=False)
        probs_native, _ = predict_stage2_patient_probs(
            model=model,
            ct_zyx=ct_zyx,
            meta=meta,
            roi_dict=rois[pid],
            config=config,
            device=device,
            use_tta=use_tta,
            infer_batch_size=infer_bs,
            use_amp=use_amp,
        )
        raw_pred = probabilities_to_discrete_mask(
            probs_native,
            tumor_threshold=tumor_threshold,
            union_threshold=union_threshold,
        )
        gt_vol, gt_affine, gt_spacing = load_native_nifti(
            droot / rec["mask_relpath"], is_mask=True
        )
        pred_vol = apply_postprocessing(
            raw_pred,
            spacing=gt_spacing,
            mode=pp_mode,
            v_min_mm3=v_min_mm3 if pp_mode == "pp2" else None,
        )

        metrics = compute_prac_patient_metrics(
            pred_vol=pred_vol,
            gt_vol=gt_vol,
            spacing=gt_spacing,
            compute_surfaces=True,
        )
        metrics["patient_id"] = pid
        metrics["volume_shape"] = list(gt_vol.shape)
        metrics["voxel_spacing_mm"] = list(gt_spacing)
        metrics["localization_failed"] = bool(rois[pid].get("localization_failed", False))
        per_patient.append(metrics)

        if save_nifti:
            save_prediction_nifti(
                pred_vol,
                affine=gt_affine,
                output_path=out_dir / "predictions" / f"{pid}_pred.nii.gz",
            )
        if save_vis and vis_saved < max_vis:
            ct_native, _, _ = load_native_nifti(
                droot / rec["image_relpath"], is_mask=False
            )
            save_qualitative_visualization(
                ct_vol=np.clip(ct_native, -150.0, 300.0),
                gt_vol=gt_vol,
                pred_vol=pred_vol,
                patient_id=pid,
                output_path=out_dir / "visualizations" / f"{pid}_overlay.png",
            )
            vis_saved += 1

    summary = aggregate_prac_cohort_metrics(per_patient)
    _save_per_patient_csv(per_patient, out_dir / "evaluation_per_patient.csv")
    payload = {
        "eval_settings": {
            "tumor_threshold": float(tumor_threshold),
            "union_threshold": float(union_threshold),
            "pp_mode": str(pp_mode),
            "v_min_mm3": v_min_mm3,
            "tta_4x_xy_flip": use_tta,
        },
        "summary": summary,
        "per_patient": per_patient,
    }
    with (out_dir / "evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def compare_prac_runs_wilcoxon(
    summary_a_path: str | Path,
    summary_b_path: str | Path,
    metric_key: str = "tumor_dice",
    output_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """Run paired two-sided Wilcoxon signed-rank test between two evaluation summaries."""
    with Path(summary_a_path).open("r", encoding="utf-8") as f:
        data_a = json.load(f)
    with Path(summary_b_path).open("r", encoding="utf-8") as f:
        data_b = json.load(f)

    map_a = {r["patient_id"]: r for r in data_a["per_patient"]}
    map_b = {r["patient_id"]: r for r in data_b["per_patient"]}
    if set(map_a.keys()) != set(map_b.keys()):
        raise ValueError("Paired Wilcoxon comparison requires identical patient IDs.")

    pids = sorted(map_a.keys())
    if metric_key == "tumor_dice":
        pids = [p for p in pids if map_a[p].get("tumor_gt_positive")]
    elif metric_key == "pancreas_dice":
        pids = [p for p in pids if map_a[p].get("pancreas_gt_positive")]

    scores_a = [float(map_a[p][metric_key]) for p in pids]
    scores_b = [float(map_b[p][metric_key]) for p in pids]
    res = compute_paired_wilcoxon(scores_a, scores_b)
    res["metric_key"] = metric_key
    res["model_a"] = str(summary_a_path)
    res["model_b"] = str(summary_b_path)
    res["patient_ids"] = pids

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    return res


@torch.no_grad()
def evaluate_tcia_healthy_controls(
    stage1_models: Stage1ResNet18UNet | Sequence[Stage1ResNet18UNet],
    stage2_model: PRAC25DUNet,
    tcia_root: str | Path,
    tcia_cache_dir: str | Path,
    output_dir: str | Path,
    stage1_config: dict[str, Any],
    stage2_config: dict[str, Any],
    device: torch.device,
    roi_params: dict[str, Any],
    tumor_threshold: float = 0.50,
    union_threshold: float = 0.50,
    pp_mode: str = "pp0",
    v_min_mm3: Optional[float] = None,
) -> dict[str, Any]:
    """Zero-shot evaluation on tumor-free TCIA Pancreas-CT scans (with or without GT pancreas)."""
    root = Path(tcia_root)
    cdir = Path(tcia_cache_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Support either MSD-style imagesTr/labelsTr (or images/labels) or flat directory of NIfTIs
    img_dir = root / "imagesTr" if (root / "imagesTr").is_dir() else (
        root / "images" if (root / "images").is_dir() else root
    )
    lbl_dir = root / "labelsTr" if (root / "labelsTr").is_dir() else (
        root / "labels" if (root / "labels").is_dir() else None
    )

    images = {
        extract_patient_id(p): p
        for p in sorted(img_dir.iterdir())
        if is_nifti_file(p)
    }
    if not images:
        raise RuntimeError(f"No NIfTI scans found under TCIA directory: {img_dir}")

    labels: dict[str, Path] = {}
    if lbl_dir is not None and lbl_dir.is_dir():
        labels = {
            extract_patient_id(p): p
            for p in sorted(lbl_dir.iterdir())
            if is_nifti_file(p)
        }

    records: list[dict[str, Any]] = []
    for pid, img_p in images.items():
        rec: dict[str, Any] = {
            "patient_id": pid,
            "image_relpath": img_p.relative_to(root).as_posix(),
        }
        if pid in labels:
            rec["mask_relpath"] = labels[pid].relative_to(root).as_posix()
        records.append(rec)

    prepare_patient_cache(records, data_root=root, cache_dir=cdir, config=stage2_config)
    rois = extract_stage1_rois_inference_only(
        models=stage1_models,
        patient_records=records,
        cache_dir=cdir,
        config=stage1_config,
        device=device,
        roi_params=roi_params,
    )

    eval_cfg = stage2_config.get("evaluation", {})
    train_cfg = stage2_config.get("training", {})
    use_tta = bool(eval_cfg.get("tta_4x_xy_flip", True))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"
    infer_bs = int(eval_cfg.get("infer_batch_size", 2))
    save_nifti = bool(eval_cfg.get("save_nifti_predictions", False))

    per_patient: list[dict[str, Any]] = []
    for rec in records:
        pid = rec["patient_id"]
        ct_zyx, _, meta = load_cached_patient(cdir, pid, load_mask=False)
        probs_native, _ = predict_stage2_patient_probs(
            model=stage2_model,
            ct_zyx=ct_zyx,
            meta=meta,
            roi_dict=rois[pid],
            config=stage2_config,
            device=device,
            use_tta=use_tta,
            infer_batch_size=infer_bs,
            use_amp=use_amp,
        )
        raw_pred = probabilities_to_discrete_mask(
            probs_native,
            tumor_threshold=tumor_threshold,
            union_threshold=union_threshold,
        )
        orig_spacing = tuple(float(z) for z in meta["can_zooms"])
        orig_affine = np.asarray(meta["orig_affine"], dtype=np.float64)

        if "mask_relpath" in rec:
            gt_vol, orig_affine, orig_spacing = load_native_nifti(
                root / rec["mask_relpath"], is_mask=True
            )
            # Enforce healthy-control assumption cleanly (pancreas label 1, 0 tumor)
            gt_healthy = np.where(gt_vol >= 1, 1, 0).astype(np.uint8)
        else:
            _, _, orig_spacing = load_native_nifti(
                root / rec["image_relpath"], is_mask=False
            )
            gt_healthy = np.zeros(raw_pred.shape, dtype=np.uint8)

        pred_vol = apply_postprocessing(
            raw_pred,
            spacing=orig_spacing,
            mode=pp_mode,
            v_min_mm3=v_min_mm3 if pp_mode == "pp2" else None,
        )

        if "mask_relpath" in rec:
            m = compute_prac_patient_metrics(
                pred_vol=pred_vol,
                gt_vol=gt_healthy,
                spacing=orig_spacing,
                compute_surfaces=True,
            )
        else:
            voxel_vol_mm3 = float(np.prod(orig_spacing[:3]))
            fp_vox = int((pred_vol == 2).sum())
            m = {
                "pancreas_gt_positive": False,
                "tumor_gt_positive": False,
                "mass_gt_positive": False,
                "mass_pred_voxels": fp_vox,
                "pred_tumor_volume_ml": float(fp_vox * voxel_vol_mm3 / 1000.0),
            }
        m["patient_id"] = pid
        m["localization_failed"] = bool(rois[pid].get("localization_failed", False))
        per_patient.append(m)

        if save_nifti:
            save_prediction_nifti(
                pred_vol,
                affine=orig_affine,
                output_path=out_dir / "predictions" / f"{pid}_pred.nii.gz",
            )

    summary = compute_tcia_fp_metrics(per_patient)
    _save_per_patient_csv(per_patient, out_dir / "tcia_per_patient.csv")
    payload = {
        "summary": summary,
        "per_patient": per_patient,
    }
    with (out_dir / "tcia_evaluation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
