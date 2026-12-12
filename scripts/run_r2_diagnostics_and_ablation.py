"""Strict diagnostics, stress tests, progressive ablation, and backbone ablation (Revision 2).

All evaluations operate strictly on the audited subject-disjoint MIMIC-BP split
(228 held-out test subjects, 4,560 fixed query segments) using frozen source models.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

import os

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
OUT_ROOT = Path(os.environ.get("UAQM_RESULTS_DIR", str(REPO_ROOT / "results")))
DIAG_DIR = OUT_ROOT / "diagnostics"
OUTPUT_ROOT = Path(os.environ.get("UAQM_OUTPUT_ROOT", str(REPO_ROOT / "outputs")))

sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aqm_bp_shared_v9 as base
import aqm_bp_shared_v11_protocol as v11
import revision_runtime as rt
from run_synergy_ablation import make_model_class
from run_r2_complete_pipeline import (
    DATA_ROOT_MIMIC,
    SPLIT_DIR,
    CompleteUAQMPipeline,
    extract_split_bundle,
    load_verified_models,
    run_dual_anchor_inference,
)
from common_eval import (
    CLASS_NAMES,
    bp_to_stage,
    per_class_summary,
    personalize_predictions,
    regression_summary,
    safe_spearman,
    within_subject_tracking_analysis,
    write_csv,
    write_json,
)


def preload_batches(loader: DataLoader) -> List[dict]:
    """Load and filter a fixed evaluation DataLoader into RAM once (~45 MB) to avoid repeated disk/CPU filtering."""
    return [batch for batch in loader]


@torch.no_grad()
def eval_pipeline_under_perturbation(
    loader: DataLoader,
    opt_model: torch.nn.Module,
    dual_model: torch.nn.Module,
    head_model: torch.nn.Module,
    head_state: Dict[str, torch.Tensor],
    pipeline: CompleteUAQMPipeline,
    test_sup: Dict[str, np.ndarray],
    cfg,
    device: str,
    drop_modality: str | None = None,
    missing_prob: float = 0.0,
    noise_std: float = 0.0,
) -> Dict[str, float]:
    """Evaluate frozen complete UAQM-MedFuse (k=10 clean support) under synthetic perturbation."""
    qry_p = run_dual_anchor_inference(
        loader, opt_model, dual_model, head_model, head_state, cfg, device,
        drop_modality=drop_modality, missing_prob=missing_prob, noise_std=noise_std, seed_offset=1000,
    )
    res = pipeline.predict(test_sup, qry_p, k=10, mode="shrinkage_affine")
    reg = regression_summary(qry_p["y_true"], res["y_pred_reg"])
    ov, _ = per_class_summary(qry_p["y_cls"], res["p_fused"].argmax(axis=1), qry_p["subject_ids"], res["p_fused"])
    return {
        **reg,
        "accuracy": ov["accuracy"],
        "macro_f1": ov["macro_f1"],
        "stage2_recall": ov["stage2_recall"],
        "stage2_auprc": ov["stage2_auprc"],
        "mean_alpha_ppg": float(qry_p["alpha_A"][:, 0].mean()),
        "mean_alpha_ecg": float(qry_p["alpha_A"][:, 1].mean()),
        "mean_alpha_joint": float(qry_p["alpha_A"][:, 2].mean()),
        "mean_alpha_cross": float(qry_p["alpha_A"][:, 3].mean()),
    }


@torch.no_grad()
def eval_single_backbone_conditions(
    variant_name: str,
    quality_on: bool,
    credibility_on: bool,
    ckpt_path: Path,
    sup_loader: DataLoader,
    qry_loader: DataLoader,
    cfg,
    device: str,
    ridge_lambda=(12.0, 6.0),
    eb_slope_prior=(1.0, 0.5),
) -> List[dict]:
    """Evaluate a from-scratch strict backbone across clean and degraded conditions."""
    model_cls = make_model_class(quality_on, credibility_on)
    model = model_cls(cfg).to(device)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()

    def run_pass(loader, drop_modality=None, missing_prob=0.0, noise_std=0.0):
        yt, yp, sids, segs = [], [], [], []
        for b_idx, batch in enumerate(loader):
            yt.append(batch["y_reg"].numpy())
            sids.extend(str(s) for s in batch["subject_id"])
            segs.extend(int(i) for i in batch["seg_idx"])
            dev_b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            if drop_modality is not None or noise_std > 0:
                dev_b = base.apply_eval_condition(
                    dev_b, cfg, drop_modality=drop_modality, missing_prob=missing_prob,
                    noise_std=noise_std, batch_seed=int(cfg.SEED + 2000 + b_idx),
                )
            pr, _ = model(
                dev_b["ppg"], dev_b["ecg"], dev_b["num"],
                dev_b["ppg_qfeat"], dev_b["ecg_qfeat"], dev_b["num_qfeat"], dev_b["avail"],
            )
            yp.append(pr.cpu().numpy())
        return (
            np.concatenate(yt, axis=0).astype(np.float32),
            np.concatenate(yp, axis=0).astype(np.float32),
            np.asarray(sids, dtype=str),
            np.asarray(segs, dtype=np.int64),
        )

    sup_yt, sup_yp, sup_sids, sup_segs = run_pass(sup_loader)
    rows = []
    conditions = [
        ("clean", None, 0.0, 0.0),
        ("ppg_drop_50", "ppg", 0.50, 0.0),
        ("ppg_drop_100", "ppg", 1.00, 0.0),
        ("ecg_drop_50", "ecg", 0.50, 0.0),
        ("ecg_drop_100", "ecg", 1.00, 0.0),
        ("noise_0.30", None, 0.0, 0.30),
    ]
    for cond_name, dm, mp, ns in conditions:
        qry_yt, qry_yp, qry_sids, _ = run_pass(qry_loader, dm, mp, ns)
        cal_yp = personalize_predictions(
            sup_yt, sup_yp, sup_sids, sup_segs, qry_yp, qry_sids, k=10, mode="shrinkage_affine",
            shrinkage_tau=0.0, ridge_lambda=ridge_lambda, eb_slope_prior=eb_slope_prior,
        )
        reg_raw = regression_summary(qry_yt, qry_yp)
        reg_cal = regression_summary(qry_yt, cal_yp)
        rows.append(
            {
                "variant": variant_name,
                "quality_routing": quality_on,
                "learned_credibility": credibility_on,
                "condition": cond_name,
                "raw_mae_sbp": reg_raw["mae_sbp"],
                "raw_mae_dbp": reg_raw["mae_dbp"],
                "raw_mae_mean": reg_raw["mae_mean"],
                "k10_mae_sbp": reg_cal["mae_sbp"],
                "k10_mae_dbp": reg_cal["mae_dbp"],
                "k10_mae_mean": reg_cal["mae_mean"],
                "k10_bias_sbp": reg_cal["bias_sbp"],
                "k10_sd_sbp": reg_cal["sd_sbp"],
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="UAQM-MedFuse R2 strict diagnostics & ablations.")
    parser.add_argument("--only-joint-grid", action="store_true", help="Run only the 25-point 2D PPG-dropout x noise grid.")
    args = parser.parse_args()

    t0 = time.time()
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    rt.install_runtime_patches()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = rt.strict_cfg("optlong", str(DATA_ROOT_MIMIC), device=device, batch_size=64)
    cfg.OUTPUT_NAME = "bspc_revision_r2_diagnostics"

    opt_model, dual_model, head_model, head_state, _ = load_verified_models(cfg, device)
    splits = rt.assert_disjoint(SPLIT_DIR)
    test_sup_ds = v11.IndexedMIMICBPDataset(cfg, splits["test_support"], cfg.CROP_LEN, mode="eval", seed=cfg.SEED)
    test_qry_ds = v11.IndexedMIMICBPDataset(cfg, splits["test_query"], cfg.CROP_LEN, mode="eval", seed=cfg.SEED)
    sup_loader = DataLoader(test_sup_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))
    qry_loader = DataLoader(test_qry_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))

    val_sup = extract_split_bundle("mimic_val_support", sup_loader, opt_model, dual_model, head_model, head_state, cfg, device)
    val_qry = extract_split_bundle("mimic_val_query", qry_loader, opt_model, dual_model, head_model, head_state, cfg, device)
    test_sup = extract_split_bundle("mimic_test_support", sup_loader, opt_model, dual_model, head_model, head_state, cfg, device)
    test_qry = extract_split_bundle("mimic_test_query", qry_loader, opt_model, dual_model, head_model, head_state, cfg, device)

    # Preload clean evaluation batches once into RAM so repeated stress & ablation passes stay GPU-bound (~10x faster)
    t_pre = time.time()
    sup_batches = preload_batches(sup_loader)
    qry_batches = preload_batches(qry_loader)
    print(f"[diag] Preloaded {len(sup_batches)} support + {len(qry_batches)} query batches in {time.time() - t_pre:.1f}s", flush=True)

    pipeline = CompleteUAQMPipeline(cfg)
    pipeline.fit_on_source_validation(val_sup, val_qry)

    if args.only_joint_grid:
        print("[diag] Running 5x5 real GPU joint PPG-dropout x Gaussian-noise stress grid...", flush=True)
        grid_rows = []
        for mp in (0.00, 0.25, 0.50, 0.75, 1.00):
            for ns in (0.00, 0.10, 0.20, 0.30, 0.40):
                met = eval_pipeline_under_perturbation(
                    qry_batches, opt_model, dual_model, head_model, head_state,
                    pipeline, test_sup, cfg, device,
                    drop_modality="ppg" if mp > 0 else None, missing_prob=mp, noise_std=ns,
                )
                grid_rows.append({"ppg_missing_prob": mp, "noise_std": ns, **met})
                print(
                    f"  grid(ppg_drop={mp:.2f}, noise={ns:.2f}) -> mean_MAE={met['mae_mean']:.2f} "
                    f"SBP={met['mae_sbp']:.2f} macroF1={met['macro_f1']:.3f} alpha_ecg={met['mean_alpha_ecg']:.3f}",
                    flush=True,
                )
        write_csv(DIAG_DIR / "joint_dropout_noise_grid_2d.csv", grid_rows)
        print(f"[diag] 25-point 2D stress grid finished in {time.time() - t0:.1f}s", flush=True)
        return

    # 1. Strict Progressive Module Ablation (k=10 fixed test-query, 4,560 segments)
    y_true = test_qry["y_true"]
    y_cls = test_qry["y_cls"]
    sids = test_qry["subject_ids"]
    high_mask = y_true[:, 0] >= 140.0

    sm_pred = personalize_predictions(
        test_sup["y_true"], test_sup["pred_A"], test_sup["subject_ids"], test_sup["seg_indices"],
        test_qry["pred_A"], sids, k=10, mode="support_mean",
    )
    opt_aff = personalize_predictions(
        test_sup["y_true"], test_sup["pred_A"], test_sup["subject_ids"], test_sup["seg_indices"],
        test_qry["pred_A"], sids, k=10, mode="shrinkage_affine",
        shrinkage_tau=pipeline.shrinkage_tau, ridge_lambda=pipeline.ridge_lambda, eb_slope_prior=pipeline.eb_slope_prior,
    )
    dual_aff = personalize_predictions(
        test_sup["y_true"], test_sup["pred_B"], test_sup["subject_ids"], test_sup["seg_indices"],
        test_qry["pred_B"], sids, k=10, mode="shrinkage_affine",
        shrinkage_tau=pipeline.shrinkage_tau, ridge_lambda=pipeline.ridge_lambda, eb_slope_prior=pipeline.eb_slope_prior,
    )
    full_res = pipeline.predict(test_sup, test_qry, k=10, mode="shrinkage_affine")

    ablation_variants = [
        ("Support mean (k=10, model-free)", sm_pred, None, bp_to_stage(sm_pred)),
        ("Anchor A (Opt-long QESF+URC) + affine", opt_aff, full_res["p_reg_A"], bp_to_stage(opt_aff)),
        ("Anchor B (Dual-max QESF+URC) + affine", dual_aff, full_res["p_reg_B"], bp_to_stage(dual_aff)),
        ("Dual-Anchor Blend + POCR (no ADBF/TBC)", full_res["y_base_reg"], full_res["p_reg_base"], bp_to_stage(full_res["y_base_reg"])),
        ("UAQM-MedFuse w/o TBC (QESF+URC+ADBF+POCR)", full_res["y_base_reg"], full_res["p_fused"], full_res["p_fused"].argmax(axis=1)),
        ("Complete UAQM-MedFuse (all 5 modules)", full_res["y_pred_reg"], full_res["p_fused"], full_res["p_fused"].argmax(axis=1)),
    ]
    prog_rows = []
    for name, pred_r, prob_c, pred_c in ablation_variants:
        reg = regression_summary(y_true, pred_r)
        ov, _ = per_class_summary(y_cls, pred_c, sids, prob_c)
        trk = within_subject_tracking_analysis(y_true, pred_r, sm_pred, sids)
        prog_rows.append(
            {
                "configuration": name,
                "mae_mean": reg["mae_mean"],
                "mae_sbp": reg["mae_sbp"],
                "mae_dbp": reg["mae_dbp"],
                "bias_sbp": reg["bias_sbp"],
                "sd_sbp": reg["sd_sbp"],
                "high_sbp_bias": float(np.mean(pred_r[high_mask, 0] - y_true[high_mask, 0])),
                "high_sbp_mae": float(np.mean(np.abs(pred_r[high_mask, 0] - y_true[high_mask, 0]))),
                "accuracy": ov["accuracy"],
                "macro_f1": ov["macro_f1"],
                "stage2_recall": ov["stage2_recall"],
                "stage2_f1": ov["stage2_f1"],
                "stage2_auprc": ov["stage2_auprc"],
                "within_r_sbp_median": trk["median_within_r_sbp"],
                "mean_subj_gain_sbp": trk["mean_subject_gain_sbp"],
            }
        )
    write_csv(DIAG_DIR / "progressive_module_ablation.csv", prog_rows)

    # 2. BP-range stratified error and bias (strict complete pipeline k=10 vs support-mean k=10)
    sbp_bins = [("<100", 0, 100), ("100-119", 100, 120), ("120-129", 120, 130), ("130-139", 130, 140), ("140-159", 140, 160), (">=160", 160, 400)]
    dbp_bins = [("<60", 0, 60), ("60-79", 60, 80), ("80-89", 80, 90), (">=90", 90, 300)]
    range_rows = []
    for sys_name, pr in (("UAQM-MedFuse (k=10)", full_res["y_pred_reg"]), ("UAQM-MedFuse w/o TBC", full_res["y_base_reg"]), ("Support mean (k=10)", sm_pred)):
        for label, lo, hi in sbp_bins:
            m = (y_true[:, 0] >= lo) & (y_true[:, 0] < hi)
            if m.sum() == 0:
                continue
            err = pr[m, 0] - y_true[m, 0]
            range_rows.append({
                "system": sys_name, "target": "SBP", "bin": label, "n_segments": int(m.sum()),
                "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
                "sd": float(np.std(err, ddof=1)) if m.sum() > 1 else 0.0,
                "under_rate": float(np.mean(err < 0)),
            })
        for label, lo, hi in dbp_bins:
            m = (y_true[:, 1] >= lo) & (y_true[:, 1] < hi)
            if m.sum() == 0:
                continue
            err = pr[m, 1] - y_true[m, 1]
            range_rows.append({
                "system": sys_name, "target": "DBP", "bin": label, "n_segments": int(m.sum()),
                "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
                "sd": float(np.std(err, ddof=1)) if m.sum() > 1 else 0.0,
                "under_rate": float(np.mean(err < 0)),
            })
    write_csv(DIAG_DIR / "bp_range_breakdown.csv", range_rows)

    # 3. Strict uncertainty-error correlation & deciles
    unc = full_res["unc_comb"]
    ae_sbp = np.abs(full_res["y_pred_reg"][:, 0] - y_true[:, 0])
    ae_dbp = np.abs(full_res["y_pred_reg"][:, 1] - y_true[:, 1])
    ae_mean = 0.5 * (ae_sbp + ae_dbp)
    edges = np.quantile(unc, np.linspace(0, 1, 11))
    dec_rows = []
    for d in range(10):
        m = (unc >= edges[d]) & (unc < edges[d + 1] if d < 9 else unc <= edges[d + 1])
        dec_rows.append({
            "decile": d + 1, "n_segments": int(m.sum()),
            "unc_mean": float(unc[m].mean()),
            "mae_sbp": float(ae_sbp[m].mean()), "mae_dbp": float(ae_dbp[m].mean()),
            "mae_mean": float(ae_mean[m].mean()),
            "median_ae_sbp": float(np.median(ae_sbp[m])),
        })
    write_csv(DIAG_DIR / "uncertainty_deciles.csv", dec_rows)
    write_json(DIAG_DIR / "uncertainty_summary.json", {
        "spearman_unc_ae_sbp": safe_spearman(unc, ae_sbp),
        "spearman_unc_ae_dbp": safe_spearman(unc, ae_dbp),
        "spearman_unc_ae_mean": safe_spearman(unc, ae_mean),
        "decile1_mae_sbp": dec_rows[0]["mae_sbp"],
        "decile10_mae_sbp": dec_rows[-1]["mae_sbp"],
    })

    # 4. Strict Missing-Modality & Additive Gaussian Noise Stress Tests (Complete UAQM-MedFuse k=10)
    print("[diag] Running strict missing-modality and Gaussian-noise stress tests...", flush=True)
    miss_rows = []
    for mod in ("ppg", "ecg"):
        for mp in (0.00, 0.25, 0.50, 0.75, 1.00):
            met = eval_pipeline_under_perturbation(
                qry_batches, opt_model, dual_model, head_model, head_state,
                pipeline, test_sup, cfg, device, drop_modality=mod, missing_prob=mp, noise_std=0.0,
            )
            miss_rows.append({"modality": mod, "missing_prob": mp, **met})
    write_csv(DIAG_DIR / "strict_missing_modality_stress.csv", miss_rows)

    noise_rows = []
    for ns in (0.00, 0.05, 0.10, 0.20, 0.30, 0.40):
        met = eval_pipeline_under_perturbation(
            qry_batches, opt_model, dual_model, head_model, head_state,
            pipeline, test_sup, cfg, device, drop_modality=None, missing_prob=0.0, noise_std=ns,
        )
        noise_rows.append({"noise_std": ns, **met})
    write_csv(DIAG_DIR / "strict_noise_stress.csv", noise_rows)

    # 5. Strict From-Scratch Backbone Architectural Ablation (q0_u0, q1_u0, q1_u1)
    print("[diag] Evaluating from-scratch strict backbone architectural ablation...", flush=True)
    arch_rows: List[dict] = []
    backbones = [
        ("q0_u0 (Uniform Router + Equal Cred)", False, False, OUTPUT_ROOT / "bspc_revision_factorial_q0_u0_seed42" / "best_model.pt"),
        ("q1_u0 (QESF Sparse Routing + Equal Cred)", True, False, OUTPUT_ROOT / "bspc_revision_factorial_q1_u0_seed42" / "best_model.pt"),
        ("q1_u1 (Full QESF + Learned URC Cred)", True, True, OUTPUT_ROOT / rt.OPT_NAME / "best_model.pt"),
    ]
    for v_name, q_on, u_on, ckpt in backbones:
        if ckpt.exists():
            arch_rows.extend(eval_single_backbone_conditions(
                v_name, q_on, u_on, ckpt, sup_batches, qry_batches, cfg, device,
                ridge_lambda=pipeline.ridge_lambda, eb_slope_prior=pipeline.eb_slope_prior,
            ))
    write_csv(DIAG_DIR / "strict_backbone_arch_ablation.csv", arch_rows)

    # 6. Export one clean, representative synchronized 10-second MIMIC-BP PPG+ECG segment for TikZ Figure 1
    sample_item = test_qry_ds[12]
    np.savez_compressed(
        DIAG_DIR / "sample_waveform_for_tikz.npz",
        ppg=sample_item["ppg"].numpy().squeeze(),
        ecg=sample_item["ecg"].numpy().squeeze(),
        y_reg=sample_item["y_reg"].numpy(),
        subject_id=str(sample_item["subject_id"]),
    )

    print(f"[diag] ALL DIAGNOSTICS DONE in {time.time() - t0:.1f}s -> {DIAG_DIR}", flush=True)


if __name__ == "__main__":
    main()
