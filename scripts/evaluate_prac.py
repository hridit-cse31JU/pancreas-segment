"""Evaluate PRAC-2.5D Stage-2 models (val tuning, locked test, Wilcoxon, TCIA-80)."""

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocessing import load_config, resolve_data_root
from data.splitting import load_splits
from evaluation.prac_evaluate import (
    compare_prac_runs_wilcoxon,
    evaluate_prac_cohort,
    evaluate_tcia_healthy_controls,
    load_stage1_fold_models,
    tune_prac_on_validation,
)
from models.prac_unet import build_stage2_model_from_config
from training.checkpoint import load_checkpoint
from training.prac_trainer import set_prac_seed
from training.trainer import select_device


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate PRAC-2.5D Stage-2 model on val, test, Wilcoxon, or TCIA-80."
    )
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--stage1-dir", type=str, default=None)
    parser.add_argument("--stage1-config", type=str, default="configs/stage1_localizer.yaml")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--splits-path", type=str, default=None)
    parser.add_argument("--rois-path", type=str, default=None)
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Tune threshold tau in {0.35..0.55} and PP0/PP1/PP2 on validation split ONLY.",
    )
    parser.add_argument("--decision-json", type=str, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--pp-mode", type=str, default=None, choices=["pp0", "pp1", "pp2"])
    parser.add_argument("--vmin", type=float, default=None)
    parser.add_argument("--tcia-root", type=str, default=None)
    parser.add_argument("--tcia-cache-dir", type=str, default=None)
    parser.add_argument("--compare-summary-a", type=str, default=None)
    parser.add_argument("--compare-summary-b", type=str, default=None)
    parser.add_argument("--compare-out", type=str, default=None)
    args = parser.parse_args()

    # Optional standalone paired Wilcoxon comparison mode
    if args.compare_summary_a and args.compare_summary_b:
        w_res = compare_prac_runs_wilcoxon(
            args.compare_summary_a,
            args.compare_summary_b,
            output_path=args.compare_out,
        )
        print(json.dumps(w_res, indent=2))
        return

    if not args.checkpoint:
        raise ValueError("--checkpoint is required for model evaluation.")

    config = load_config(args.config)
    paths_cfg = config.get("paths", {})
    exp_name = config.get("experiment_name", "stage2")
    output_dir = Path(
        args.output_dir or paths_cfg.get("output_dir", f"./outputs/{exp_name}")
    )
    cache_dir = Path(args.cache_dir or paths_cfg.get("cache_dir", "./outputs/prac_cache"))
    stage1_dir = Path(
        args.stage1_dir or paths_cfg.get("stage1_dir", "./outputs/stage1_localizer")
    )

    train_cfg = config.get("training", {})
    set_prac_seed(
        seed=int(train_cfg.get("seed", 42)),
        deterministic=bool(train_cfg.get("deterministic", True)),
    )
    device = select_device()

    model = build_stage2_model_from_config(config).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)
    model.eval()

    # Load locked validation decision if present (or CLI overrides)
    decision_path = Path(args.decision_json or output_dir / "locked_eval_decision.json")
    locked = {}
    if decision_path.is_file():
        with decision_path.open("r", encoding="utf-8") as f:
            locked = json.load(f)

    eff_tau = float(args.tau if args.tau is not None else locked.get("tumor_threshold", 0.50))
    eff_pp = str(args.pp_mode if args.pp_mode is not None else locked.get("pp_mode", "pp0"))
    eff_vmin = args.vmin if args.vmin is not None else locked.get("v_min_mm3")

    # TCIA-80 healthy-control evaluation mode
    if args.tcia_root:
        s1_cfg = load_config(args.stage1_config)
        audit_path = stage1_dir / "stage1_coverage_audit.json"
        if audit_path.is_file():
            with audit_path.open("r", encoding="utf-8") as f:
                roi_params = json.load(f)["selected_params"]
        else:
            roi_cfg = s1_cfg.get("roi", {})
            roi_params = {
                "threshold": float(roi_cfg.get("threshold", 0.35)),
                "retry_threshold": float(roi_cfg.get("retry_threshold", 0.15)),
                "min_cc_vol_mm3": float(roi_cfg.get("min_cc_volume_mm3", 500.0)),
                "xy_margin_px": int(roi_cfg.get("xy_margin_px", 30)),
                "z_margin": int(roi_cfg.get("z_safety_margin", 2)),
            }
        n_folds = int(s1_cfg.get("splitting", {}).get("n_folds", 5))
        s1_models = load_stage1_fold_models(stage1_dir, n_folds, s1_cfg, device)
        tcia_cache = Path(args.tcia_cache_dir or cache_dir / "tcia_cache")
        res = evaluate_tcia_healthy_controls(
            stage1_models=s1_models,
            stage2_model=model,
            tcia_root=args.tcia_root,
            tcia_cache_dir=tcia_cache,
            output_dir=output_dir / "eval_tcia",
            stage1_config=s1_cfg,
            stage2_config=config,
            device=device,
            roi_params=roi_params,
            tumor_threshold=eff_tau,
            pp_mode=eff_pp,
            v_min_mm3=eff_vmin,
        )
        print(json.dumps(res["summary"], indent=2))
        return

    if args.split == "test" and not args.tune and not decision_path.is_file() and (
        args.tau is None or args.pp_mode is None
    ):
        raise RuntimeError(
            f"Refusing to evaluate test split without locked validation decision ({decision_path}). "
            "Run --split val --tune first to lock threshold and post-processing on validation."
        )

    data_root = resolve_data_root(args.data_root, config)
    splits_path = Path(
        args.splits_path or cache_dir / paths_cfg.get("splits_file", "splits.json")
    )
    splits_payload = load_splits(splits_path)

    if args.tune:
        if args.split != "val":
            raise ValueError(
                "Threshold and post-processing tuning (--tune) is strictly restricted to split='val'."
            )
        val_rois_path = Path(args.rois_path or stage1_dir / "stage1_rois_val.json")
        with val_rois_path.open("r", encoding="utf-8") as f:
            val_rois = json.load(f)
        tuning_res = tune_prac_on_validation(
            model=model,
            val_records=splits_payload["splits"]["val"],
            val_rois=val_rois,
            cache_dir=cache_dir,
            data_root=data_root,
            output_dir=output_dir,
            config=config,
            device=device,
        )
        print(json.dumps(tuning_res["locked_decision"], indent=2))
        return

    default_rois = (
        stage1_dir / "stage1_rois_val.json"
        if args.split == "val"
        else stage1_dir / "stage1_rois_test.json"
    )
    rois_path = Path(args.rois_path or default_rois)
    with rois_path.open("r", encoding="utf-8") as f:
        rois = json.load(f)

    eval_res = evaluate_prac_cohort(
        model=model,
        patient_records=splits_payload["splits"][args.split],
        rois=rois,
        cache_dir=cache_dir,
        data_root=data_root,
        output_dir=output_dir / f"eval_{args.split}",
        config=config,
        device=device,
        tumor_threshold=eff_tau,
        pp_mode=eff_pp,
        v_min_mm3=eff_vmin,
    )
    print(json.dumps(eval_res["summary"], indent=2))


if __name__ == "__main__":
    main()
