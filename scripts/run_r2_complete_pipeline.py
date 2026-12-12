"""Fast, modular, strictly leak-free complete UAQM-MedFuse pipeline (Revision 2).

Executes all five modules (QESF -> URC -> ADBF -> TBC -> POCR) using audited,
subject-disjoint neural checkpoints with ZERO query-label leakage:
  - Neural backbones (opt-long, dual-max) and BridgeGuidedFeatureHead are strictly
    frozen from clean training-subject checkpoints.
  - All cohort-level post-hoc parameters (global affine priors, temperature scaling,
    ADBF posterior MoE + bounded feedback gate, TBC meta-residual + monotone upper-tail
    calibrator, and clinical recall-optimized operating thresholds) are fitted and
    selected EXCLUSIVELY on source MIMIC-BP validation subjects.
  - Target support labels (MIMIC-BP test_support or VitalDB case support) are used
    ONLY for subject-specific personalization (k in {1,3,5,10}) and disjoint 5+5
    conformal interval scoring. Target query labels are strictly evaluation-only.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

import os

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
OUT_ROOT = Path(os.environ.get("UAQM_RESULTS_DIR", str(REPO_ROOT / "results")))
CACHE_DIR = Path(os.environ.get("UAQM_CACHE_DIR", str(REPO_ROOT / "outputs" / "cache")))

sys.path.insert(0, str(SRC_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aqm_bp_shared_v9 as base
import aqm_bp_shared_v11_protocol as v11
import revision_runtime as rt
from external_common import VitalCaseDataset, read_entries as read_ext_entries
from bridge_guided_refinement import (
    BridgeGuidedFeatureHead,
)
from common_eval import (
    CLASS_NAMES,
    binary_screening_metrics,
    bp_to_stage,
    cluster_bootstrap_regression,
    finite_sample_conformal_intervals,
    paired_cluster_bootstrap_mae_diff,
    per_class_summary,
    personalize_predictions,
    regression_summary,
    sha256_file,
    tune_operating_thresholds_on_validation,
    within_subject_tracking_analysis,
    write_csv,
    write_json,
)

DATA_ROOT_MIMIC = Path(os.environ.get("UAQM_MIMIC_BP_ROOT", "./data/MIMIC-BP"))
DATA_ROOT_VITAL = Path(os.environ.get("UAQM_VITALDB_ROOT", str(REPO_ROOT / "data" / "external" / "VitalDB")))
SPLIT_DIR = Path(os.environ.get("UAQM_OUTPUT_ROOT", str(REPO_ROOT / "outputs"))) / rt.SPLIT_NAME
HEAD_CKPT = Path(os.environ.get("UAQM_OUTPUT_ROOT", str(REPO_ROOT / "outputs"))) / "bspc_revision_full_k10" / "feature_head_best.pt"


def normalize_prob(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-8, None)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def ordinal_logits_to_prob_np(logits: np.ndarray) -> np.ndarray:
    sig = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
    p0 = 1.0 - sig[:, 0]
    p1 = np.clip(sig[:, 0] - sig[:, 1], 0.0, 1.0)
    p2 = np.clip(sig[:, 1] - sig[:, 2], 0.0, 1.0)
    p3 = np.clip(sig[:, 2], 0.0, 1.0)
    return normalize_prob(np.stack([p0, p1, p2, p3], axis=1))


def load_verified_models(cfg, device: str):
    opt_ckpt = rt.verify_anchor(rt.OPT_NAME, SPLIT_DIR)
    dual_ckpt = rt.verify_anchor(rt.DUAL_NAME, SPLIT_DIR)
    if not HEAD_CKPT.exists():
        raise FileNotFoundError(f"Strict trained feature head missing: {HEAD_CKPT}")

    opt_model = base.QMoERegressionNet(cfg).to(device)
    opt_model.load_state_dict(torch.load(opt_ckpt, map_location="cpu", weights_only=True), strict=True)
    opt_model.eval()

    dual_model = base.QMoERegressionNet(cfg).to(device)
    dual_model.load_state_dict(torch.load(dual_ckpt, map_location="cpu", weights_only=True), strict=True)
    dual_model.eval()

    head_payload = torch.load(HEAD_CKPT, map_location="cpu", weights_only=False)
    head_state = {k: v.float().to(device) for k, v in head_payload["state"].items()}
    in_dim = int(head_state["x_mu"].shape[1])
    hidden_dim = int(head_payload["model_state"]["trunk.1.weight"].shape[0])
    head_model = BridgeGuidedFeatureHead(in_dim, hidden_dim, cfg.N_CLASSES, dropout=0.14).to(device)
    head_model.load_state_dict(head_payload["model_state"], strict=True)
    head_model.eval()

    provenance = {
        "repair_version": rt.REPAIR_VERSION,
        "split_fingerprint": rt.split_fingerprint(SPLIT_DIR),
        "opt_ckpt": str(opt_ckpt),
        "opt_sha256": sha256_file(opt_ckpt),
        "dual_ckpt": str(dual_ckpt),
        "dual_sha256": sha256_file(dual_ckpt),
        "head_ckpt": str(HEAD_CKPT),
        "head_sha256": sha256_file(HEAD_CKPT),
    }
    return opt_model, dual_model, head_model, head_state, provenance


@torch.no_grad()
def run_dual_anchor_inference(
    loader: DataLoader,
    opt_model: torch.nn.Module,
    dual_model: torch.nn.Module,
    head_model: torch.nn.Module,
    head_state: Dict[str, torch.Tensor],
    cfg,
    device: str,
    drop_modality: Optional[str] = None,
    missing_prob: float = 0.0,
    noise_std: float = 0.0,
    seed_offset: int = 1000,
) -> Dict[str, np.ndarray]:
    """Single canonical dual-anchor + guided-head inference pass (clean or perturbed)."""
    buf: Dict[str, list] = {
        k: []
        for k in (
            "y_true", "y_cls", "subject_ids", "seg_indices",
            "pred_A", "unc_A", "alpha_A", "cred_A", "q_ppg_A", "q_ecg_A",
            "ppg_mu_A", "ecg_mu_A", "fused_mu_A",
            "pred_B", "unc_B", "alpha_B", "cred_B", "q_ppg_B", "q_ecg_B",
            "ppg_mu_B", "ecg_mu_B", "fused_mu_B",
            "guided_logits", "guided_ord_logits", "guided_bp_proxy",
        )
    }

    x_mu, x_sigma = head_state["x_mu"], head_state["x_sigma"]
    reg_mu, reg_sigma = head_state["reg_mu"], head_state["reg_sigma"]
    apply_perturb = (drop_modality is not None and missing_prob > 0.0) or (noise_std > 0.0)

    for b_idx, batch in enumerate(loader):
        buf["y_true"].append(batch["y_reg"].numpy())
        buf["y_cls"].append(batch["y_cls"].numpy())
        buf["subject_ids"].extend(str(s) for s in batch["subject_id"])
        buf["seg_indices"].extend(int(i) for i in batch["seg_idx"])

        dev_b = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
        if apply_perturb:
            dev_b = base.apply_eval_condition(
                dev_b,
                cfg,
                drop_modality=drop_modality,
                missing_prob=missing_prob,
                noise_std=noise_std,
                batch_seed=int(cfg.SEED + seed_offset + b_idx),
            )

        pred_a, aux_a = opt_model(
            dev_b["ppg"], dev_b["ecg"], dev_b["num"],
            dev_b["ppg_qfeat"], dev_b["ecg_qfeat"], dev_b["num_qfeat"], dev_b["avail"],
        )
        pred_b, aux_b = dual_model(
            dev_b["ppg"], dev_b["ecg"], dev_b["num"],
            dev_b["ppg_qfeat"], dev_b["ecg_qfeat"], dev_b["num_qfeat"], dev_b["avail"],
        )

        def pack_feat(pred_r, aux):
            return torch.cat(
                [
                    aux["z_fused"], aux["z_joint"], aux["z_cross"],
                    pred_r, aux["uncertainty_proxy"].unsqueeze(1),
                    aux["q_ppg"].unsqueeze(1), aux["q_ecg"].unsqueeze(1), aux["q_num"].unsqueeze(1),
                    aux["alpha"], aux["credibility"], dev_b["avail"].float(),
                ],
                dim=1,
            )

        xa = pack_feat(pred_a, aux_a)
        xb = pack_feat(pred_b, aux_b)
        seed_a = base.regression_to_class_prob_torch(pred_a, aux_a["uncertainty_proxy"], cfg)
        seed_b = base.regression_to_class_prob_torch(pred_b, aux_b["uncertainty_proxy"], cfg)
        x_cat = torch.cat([xa, xb, xb - xa, 0.5 * (seed_a + seed_b), seed_b - seed_a], dim=1)
        g_logits, g_ord, g_bp_norm = head_model((x_cat - x_mu) / x_sigma)
        g_bp = g_bp_norm * reg_sigma + reg_mu

        for tag, pr, ax in (("A", pred_a, aux_a), ("B", pred_b, aux_b)):
            buf[f"pred_{tag}"].append(pr.cpu().numpy())
            buf[f"unc_{tag}"].append(ax["uncertainty_proxy"].cpu().numpy())
            buf[f"alpha_{tag}"].append(ax["alpha"].cpu().numpy())
            buf[f"cred_{tag}"].append(ax["credibility"].cpu().numpy())
            buf[f"q_ppg_{tag}"].append(ax["q_ppg"].cpu().numpy())
            buf[f"q_ecg_{tag}"].append(ax["q_ecg"].cpu().numpy())
            buf[f"ppg_mu_{tag}"].append(ax["ppg_mu"].cpu().numpy())
            buf[f"ecg_mu_{tag}"].append(ax["ecg_mu"].cpu().numpy())
            buf[f"fused_mu_{tag}"].append(ax["fused_mu"].cpu().numpy())

        buf["guided_logits"].append(g_logits.cpu().numpy())
        buf["guided_ord_logits"].append(g_ord.cpu().numpy())
        buf["guided_bp_proxy"].append(g_bp.cpu().numpy())

    out: Dict[str, np.ndarray] = {}
    for k, vals in buf.items():
        if k == "subject_ids":
            out[k] = np.asarray(vals, dtype=str)
        elif k == "seg_indices":
            out[k] = np.asarray(vals, dtype=np.int64)
        else:
            out[k] = np.concatenate(vals, axis=0).astype(np.float32 if k != "y_cls" else np.int64)
    return out


@torch.no_grad()
def extract_split_bundle(
    name: str,
    loader: DataLoader,
    opt_model: torch.nn.Module,
    dual_model: torch.nn.Module,
    head_model: torch.nn.Module,
    head_state: Dict[str, torch.Tensor],
    cfg,
    device: str,
    force: bool = False,
) -> Dict[str, np.ndarray]:
    """Run dual-anchor + guided-head inference once and cache compact arrays."""
    cache_path = CACHE_DIR / f"bundle_{name}.npz"
    if cache_path.exists() and not force:
        with np.load(cache_path, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}

    t0 = time.time()
    out = run_dual_anchor_inference(loader, opt_model, dual_model, head_model, head_state, cfg, device)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    print(f"[extract] {name}: n={len(out['y_true'])} cached in {time.time() - t0:.1f}s", flush=True)
    return out


def build_k0_branch_features(bundle: Dict[str, np.ndarray]) -> np.ndarray:
    """Multi-branch dual-anchor regression outputs for zero-label (k=0) cohort calibration."""
    return np.concatenate(
        [
            bundle["pred_A"],
            bundle["pred_B"],
            bundle["ppg_mu_A"],
            bundle["ecg_mu_A"],
            bundle["fused_mu_A"],
            bundle["ppg_mu_B"],
            bundle["ecg_mu_B"],
            bundle["fused_mu_B"],
            bundle["guided_bp_proxy"],
        ],
        axis=1,
    ).astype(np.float64)


def fit_global_linear_prior(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    """Cohort-level reference-BP calibration (slope s0, intercept b0) fitted on source val_support."""
    s0, b0 = [], []
    for j in range(2):
        x, y = y_pred[:, j].astype(np.float64), y_true[:, j].astype(np.float64)
        var = float(np.var(x))
        slope = float(np.clip(np.cov(x, y, ddof=0)[0, 1] / var, 0.50, 1.50)) if var > 1e-6 else 1.0
        intercept = float(y.mean() - slope * x.mean())
        s0.append(slope)
        b0.append(intercept)
    return (s0[0], s0[1]), (b0[0], b0[1])


def build_meta_features(
    bundle: Dict[str, np.ndarray],
    cal_A: np.ndarray,
    cal_B: np.ndarray,
    p_reg_A: np.ndarray,
    p_reg_B: np.ndarray,
    p_guided: np.ndarray,
    p_ord: np.ndarray,
) -> np.ndarray:
    """Compact, interpretable feature vector for ADBF meta-posterior and TBC meta-residual."""
    delta_ab = cal_B - cal_A
    branch_spread_A = np.std(
        np.stack([bundle["ppg_mu_A"], bundle["ecg_mu_A"], bundle["fused_mu_A"]], axis=1), axis=1
    )
    branch_spread_B = np.std(
        np.stack([bundle["ppg_mu_B"], bundle["ecg_mu_B"], bundle["fused_mu_B"]], axis=1), axis=1
    )
    ent_A = -np.sum(p_reg_A * np.log(np.clip(p_reg_A, 1e-8, 1.0)), axis=1, keepdims=True)
    ent_B = -np.sum(p_reg_B * np.log(np.clip(p_reg_B, 1e-8, 1.0)), axis=1, keepdims=True)
    ent_G = -np.sum(p_guided * np.log(np.clip(p_guided, 1e-8, 1.0)), axis=1, keepdims=True)
    prob_gap = np.abs(p_reg_B - p_reg_A)
    return np.concatenate(
        [
            cal_A,
            cal_B,
            delta_ab,
            np.abs(delta_ab),
            branch_spread_A,
            branch_spread_B,
            np.log1p(np.maximum(bundle["unc_A"], 0.0))[:, None],
            np.log1p(np.maximum(bundle["unc_B"], 0.0))[:, None],
            bundle["q_ppg_A"][:, None],
            bundle["q_ecg_A"][:, None],
            bundle["alpha_A"],
            bundle["cred_A"],
            p_reg_A,
            p_reg_B,
            p_guided,
            p_ord,
            prob_gap,
            ent_A,
            ent_B,
            ent_G,
        ],
        axis=1,
    ).astype(np.float64)


def fit_temperature_scaling(logits: np.ndarray, y_cls: np.ndarray) -> float:
    logits_t = torch.from_numpy(logits.astype(np.float32))
    y_t = torch.from_numpy(y_cls.astype(np.int64))
    best_t, best_nll = 1.0, float("inf")
    for temp in np.linspace(0.50, 2.50, 81):
        nll = float(F.cross_entropy(logits_t / float(temp), y_t).item())
        if nll < best_nll:
            best_nll, best_t = nll, float(temp)
    return best_t


class CompleteUAQMPipeline:
    """Complete 5-module UAQM-MedFuse pipeline fitted strictly on source validation."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.prior_A: Tuple[Tuple[float, float], Tuple[float, float]] = ((1.0, 1.0), (0.0, 0.0))
        self.prior_B: Tuple[Tuple[float, float], Tuple[float, float]] = ((1.0, 1.0), (0.0, 0.0))
        self.k0_scaler = StandardScaler()
        self.k0_ridge = Ridge(alpha=2000.0)
        self.k0_alpha: float = 2000.0
        self.shrinkage_tau: float = 0.0
        self.ridge_lambda: Tuple[float, float] = (12.0, 6.0)
        self.eb_slope_prior: Tuple[float, float] = (1.0, 0.5)
        self.anchor_weight_B: float = 0.35
        self.guided_temp: float = 1.0
        self.meta_scaler = StandardScaler()
        self.meta_clf = LogisticRegression(C=0.25, max_iter=500, class_weight="balanced")
        self.meta_reg = Ridge(alpha=50.0)
        self.beta_weights: np.ndarray = np.array([0.40, 0.25, 0.10, 0.05, 0.20], dtype=np.float64)
        self.sharpness_gamma: float = 1.0
        self.class_nu: np.ndarray = np.ones(4, dtype=np.float64)
        self.fb_max: float = 0.35
        self.fb_gain: float = 1.0
        # TBC parameters
        self.rho_scale: float = 0.50
        self.mono_gain: np.ndarray = np.zeros(2, dtype=np.float64)
        self.mono_thr: float = 0.35
        self.tail_kappa: np.ndarray = np.zeros(2, dtype=np.float64)
        self.tail_margin: np.ndarray = np.array([4.0, 2.5], dtype=np.float64)
        # Clinical operating thresholds tuned strictly on source val_query
        self.stage2_thresholds: Dict[str, float] = {}
        self.sbp160_thresholds: Dict[str, float] = {}

    def _calibrate_anchors(
        self,
        sup_bundle: Dict[str, np.ndarray],
        qry_bundle: Dict[str, np.ndarray],
        k: int,
        mode: str = "shrinkage_affine",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if k == 0 or mode == "none":
            # Multi-branch cohort-level reference-BP calibration (zero target labels)
            k0_bp = self.k0_ridge.predict(self.k0_scaler.transform(build_k0_branch_features(qry_bundle))).astype(np.float32)
            cal_A = personalize_predictions(
                sup_bundle["y_true"], sup_bundle["pred_A"], sup_bundle["subject_ids"], sup_bundle["seg_indices"],
                qry_bundle["pred_A"], qry_bundle["subject_ids"], k=0, mode="none",
                slope_prior=self.prior_A[0], intercept_prior=self.prior_A[1],
            )
            cal_B = personalize_predictions(
                sup_bundle["y_true"], sup_bundle["pred_B"], sup_bundle["subject_ids"], sup_bundle["seg_indices"],
                qry_bundle["pred_B"], qry_bundle["subject_ids"], k=0, mode="none",
                slope_prior=self.prior_B[0], intercept_prior=self.prior_B[1],
            )
            # Blend cohort-calibrated anchors centered cleanly on multi-branch k=0 Ridge output
            delta_ab = 0.5 * (cal_B - cal_A)
            cal_A = (k0_bp - self.anchor_weight_B * delta_ab).astype(np.float32)
            cal_B = (k0_bp + (1.0 - self.anchor_weight_B) * delta_ab).astype(np.float32)
        else:
            cal_A = personalize_predictions(
                sup_bundle["y_true"], sup_bundle["pred_A"], sup_bundle["subject_ids"], sup_bundle["seg_indices"],
                qry_bundle["pred_A"], qry_bundle["subject_ids"], k=k, mode=mode,
                shrinkage_tau=self.shrinkage_tau, slope_prior=self.prior_A[0], intercept_prior=self.prior_A[1],
                ridge_lambda=self.ridge_lambda, eb_slope_prior=self.eb_slope_prior,
            )
            cal_B = personalize_predictions(
                sup_bundle["y_true"], sup_bundle["pred_B"], sup_bundle["subject_ids"], sup_bundle["seg_indices"],
                qry_bundle["pred_B"], qry_bundle["subject_ids"], k=k, mode=mode,
                shrinkage_tau=self.shrinkage_tau, slope_prior=self.prior_B[0], intercept_prior=self.prior_B[1],
                ridge_lambda=self.ridge_lambda, eb_slope_prior=self.eb_slope_prior,
            )
        # Apply same per-subject shift derived from (cal_A - pred_A) to branch means for q_tau
        shift_A = cal_A - qry_bundle["pred_A"]
        shift_B = cal_B - qry_bundle["pred_B"]
        proposals = np.stack(
            [
                cal_A,
                cal_B,
                qry_bundle["ppg_mu_A"] + shift_A,
                qry_bundle["ecg_mu_A"] + shift_A,
                qry_bundle["fused_mu_A"] + shift_A,
                qry_bundle["fused_mu_B"] + shift_B,
            ],
            axis=1,
        )  # (N, 6, 2)
        q_tau = np.quantile(proposals, 0.85, axis=1).astype(np.float32)
        unc_comb = (
            (1.0 - self.anchor_weight_B) * qry_bundle["unc_A"]
            + self.anchor_weight_B * qry_bundle["unc_B"]
            + 0.25 * np.mean((cal_B - cal_A) ** 2, axis=1)
        ).astype(np.float32)
        return cal_A, cal_B, q_tau, unc_comb

    def _compute_posteriors_and_features(
        self,
        bundle: Dict[str, np.ndarray],
        cal_A: np.ndarray,
        cal_B: np.ndarray,
        unc_comb: np.ndarray,
    ):
        base_bp = ((1.0 - self.anchor_weight_B) * cal_A + self.anchor_weight_B * cal_B).astype(np.float32)
        p_reg_A = base.regression_to_class_prob(cal_A, bundle["unc_A"], self.cfg)
        p_reg_B = base.regression_to_class_prob(cal_B, bundle["unc_B"], self.cfg)
        p_reg_base = base.regression_to_class_prob(base_bp, unc_comb, self.cfg)
        g_logits = bundle["guided_logits"] / float(self.guided_temp)
        g_logits = g_logits - g_logits.max(axis=1, keepdims=True)
        p_guided = normalize_prob(np.exp(g_logits))
        p_ord = ordinal_logits_to_prob_np(bundle["guided_ord_logits"])
        x_meta = build_meta_features(bundle, cal_A, cal_B, p_reg_A, p_reg_B, p_guided, p_ord)
        return base_bp, p_reg_A, p_reg_B, p_reg_base, p_guided, p_ord, x_meta

    def _apply_adbf(
        self,
        p_reg_A: np.ndarray,
        p_reg_B: np.ndarray,
        p_reg_base: np.ndarray,
        p_guided: np.ndarray,
        p_ord: np.ndarray,
        p_meta: np.ndarray,
        unc_comb: np.ndarray,
    ) -> np.ndarray:
        stack = np.stack([p_reg_A, p_reg_B, p_guided, p_ord, p_meta], axis=1)  # (N, 5, 4)
        w = self.beta_weights / np.sum(self.beta_weights)
        p_moe = np.tensordot(stack, w, axes=([1], [0]))  # (N, 4)
        p_reweight = np.power(np.clip(p_moe, 1e-8, 1.0), self.sharpness_gamma) * self.class_nu[None, :]
        p_reweight = p_reweight / np.clip(p_reweight.sum(axis=1, keepdims=True), 1e-8, None)

        # Bounded feedback gate driven by posterior disagreement + upper-tail entropy
        disagree = 0.5 * np.sum(np.abs(p_reweight - p_reg_base), axis=1)
        upper_mass = p_reweight[:, 3] + 0.5 * p_reweight[:, 2]
        unc_norm = np.clip(np.sqrt(np.maximum(unc_comb, 1e-6)) / 20.0, 0.0, 1.5)
        gate_raw = self.fb_gain * (0.50 * disagree + 0.30 * upper_mass + 0.20 * unc_norm)
        lam = np.clip(gate_raw, 0.0, self.fb_max)[:, None]
        p_fused = (1.0 - lam) * p_reweight + lam * p_reg_base
        return normalize_prob(p_fused)

    def _apply_tbc(
        self,
        base_bp: np.ndarray,
        q_tau: np.ndarray,
        unc_comb: np.ndarray,
        p_fused: np.ndarray,
        delta_meta: np.ndarray,
    ) -> np.ndarray:
        # Reliability gate rho_i decreases with extreme uncertainty
        rho = self.rho_scale / (1.0 + 0.02 * np.sqrt(np.maximum(unc_comb, 1e-6)))
        rho = np.clip(rho, 0.0, 1.0)[:, None]

        # Monotone upper-range shift driven by Stage-2 + upper-stage evidence
        high_score = p_fused[:, 3] + 0.35 * p_fused[:, 2]
        mono_act = np.maximum(0.0, high_score - self.mono_thr)[:, None]
        delta_mono = mono_act * self.mono_gain[None, :]

        # Tail-debias rule: kappa_i * ReLU(q_tau - base_bp - margin)
        tail_scale = np.clip(high_score, 0.0, 1.0)[:, None] * self.tail_kappa[None, :]
        delta_tail = tail_scale * np.maximum(0.0, q_tau - base_bp - self.tail_margin[None, :])

        y_hat = base_bp + rho * np.clip(delta_meta, -12.0, 12.0) + delta_mono + delta_tail
        y_hat[:, 0] = np.clip(y_hat[:, 0], 60.0, 230.0)
        y_hat[:, 1] = np.clip(y_hat[:, 1], 30.0, 140.0)
        return y_hat.astype(np.float32)

    def fit_on_source_validation(
        self,
        val_sup: Dict[str, np.ndarray],
        val_qry: Dict[str, np.ndarray],
    ) -> Dict[str, object]:
        """Fit ALL cohort-level parameters strictly on source MIMIC-BP validation splits."""
        t0 = time.time()
        # 1. Global cohort-level reference-BP calibration priors (zero target labels)
        self.prior_A = fit_global_linear_prior(val_sup["y_true"], val_sup["pred_A"])
        self.prior_B = fit_global_linear_prior(val_sup["y_true"], val_sup["pred_B"])
        xk0_sup = self.k0_scaler.fit_transform(build_k0_branch_features(val_sup))
        xk0_qry = self.k0_scaler.transform(build_k0_branch_features(val_qry))
        best_k0 = (float("inf"), 2000.0, None)
        for alpha in (500.0, 1000.0, 2000.0, 5000.0, 15000.0):
            cand = Ridge(alpha=alpha).fit(xk0_sup, val_sup["y_true"].astype(np.float64))
            pred_k0 = cand.predict(xk0_qry)
            mae_k0 = regression_summary(val_qry["y_true"], pred_k0)["mae_mean"]
            if mae_k0 < best_k0[0]:
                best_k0 = (mae_k0, alpha, cand)
        self.k0_alpha, self.k0_ridge = best_k0[1], best_k0[2]

        # 2. Temperature scaling for guided classification head on val_support
        self.guided_temp = fit_temperature_scaling(val_sup["guided_logits"], val_sup["y_cls"])

        # 3. Select EB-Ridge slope regularization, slope prior, shrinkage_tau & anchor_weight_B strictly on val_query
        best_sbp = (float("inf"), 12.0, 1.0)
        best_dbp = (float("inf"), 6.0, 0.5)
        for sp_val in (0.25, 0.50, 0.75, 1.00):
            for lam_val in (3.0, 6.0, 12.0, 25.0):
                self.eb_slope_prior = (sp_val, sp_val)
                self.ridge_lambda = (lam_val, lam_val)
                self.shrinkage_tau = 0.0
                cA, cB, _, _ = self._calibrate_anchors(val_sup, val_qry, k=10, mode="shrinkage_affine")
                blend = 0.65 * cA + 0.35 * cB
                reg = regression_summary(val_qry["y_true"], blend)
                if reg["mae_sbp"] < best_sbp[0]:
                    best_sbp = (reg["mae_sbp"], lam_val, sp_val)
                if reg["mae_dbp"] < best_dbp[0]:
                    best_dbp = (reg["mae_dbp"], lam_val, sp_val)
        self.ridge_lambda = (best_sbp[1], best_dbp[1])
        self.eb_slope_prior = (best_sbp[2], best_dbp[2])

        best_reg = (float("inf"), 0.0, 0.35)
        for tau in (0.0, 0.5, 1.0, 2.0):
            self.shrinkage_tau = tau
            cA, cB, _, _ = self._calibrate_anchors(val_sup, val_qry, k=10, mode="shrinkage_affine")
            for wB in (0.0, 0.20, 0.35, 0.50):
                blend = (1.0 - wB) * cA + wB * cB
                mae = regression_summary(val_qry["y_true"], blend)["mae_mean"]
                if mae < best_reg[0]:
                    best_reg = (mae, tau, wB)
        _, self.shrinkage_tau, self.anchor_weight_B = best_reg

        # 4. Fit meta-classifier (ADBF) and meta-residual regressor (TBC) on val_support (2-fold k=5 EB-Ridge)
        sup_cal_A = np.zeros_like(val_sup["pred_A"])
        sup_cal_B = np.zeros_like(val_sup["pred_B"])
        sids = val_sup["subject_ids"]
        segs = val_sup["seg_indices"]
        for fold_mask_first in (True, False):
            fit_m = np.zeros(len(sids), dtype=bool)
            for sid in np.unique(sids):
                idx = np.flatnonzero(sids == sid)
                idx = idx[np.argsort(segs[idx])]
                chosen = idx[:5] if fold_mask_first else idx[5:]
                fit_m[chosen] = True
            eval_m = ~fit_m
            sup_cal_A[eval_m] = personalize_predictions(
                val_sup["y_true"][fit_m], val_sup["pred_A"][fit_m], sids[fit_m], segs[fit_m],
                val_sup["pred_A"][eval_m], sids[eval_m], k=5, mode="shrinkage_affine",
                shrinkage_tau=self.shrinkage_tau, slope_prior=self.prior_A[0], intercept_prior=self.prior_A[1],
                ridge_lambda=self.ridge_lambda, eb_slope_prior=self.eb_slope_prior,
            )
            sup_cal_B[eval_m] = personalize_predictions(
                val_sup["y_true"][fit_m], val_sup["pred_B"][fit_m], sids[fit_m], segs[fit_m],
                val_sup["pred_B"][eval_m], sids[eval_m], k=5, mode="shrinkage_affine",
                shrinkage_tau=self.shrinkage_tau, slope_prior=self.prior_B[0], intercept_prior=self.prior_B[1],
                ridge_lambda=self.ridge_lambda, eb_slope_prior=self.eb_slope_prior,
            )
        sup_unc = (
            (1.0 - self.anchor_weight_B) * val_sup["unc_A"]
            + self.anchor_weight_B * val_sup["unc_B"]
            + 0.25 * np.mean((sup_cal_B - sup_cal_A) ** 2, axis=1)
        )
        sup_base_bp, _, _, _, _, _, x_sup = self._compute_posteriors_and_features(
            val_sup, sup_cal_A, sup_cal_B, sup_unc
        )
        x_sup_s = self.meta_scaler.fit_transform(x_sup)
        self.meta_clf.fit(x_sup_s, val_sup["y_cls"])
        self.meta_reg.fit(x_sup_s, val_sup["y_true"] - sup_base_bp)

        # 5. Select ADBF posterior MoE weights, class reweighting, and bounded feedback on val_query
        vq_cal_A, vq_cal_B, vq_qtau, vq_unc = self._calibrate_anchors(val_sup, val_qry, k=10, mode="shrinkage_affine")
        vq_base_bp, vq_pA, vq_pB, vq_pbase, vq_pg, vq_pord, x_vq = self._compute_posteriors_and_features(
            val_qry, vq_cal_A, vq_cal_B, vq_unc
        )
        vq_pmeta = self.meta_clf.predict_proba(self.meta_scaler.transform(x_vq)).astype(np.float32)
        vq_y_cls = val_qry["y_cls"]
        vq_y_true = val_qry["y_true"]

        # Compact structured search (maximizing balanced macro-F1 + Stage-2 AUPRC/F1 without accuracy collapse)
        best_adbf = (-1e9, None)
        beta_grid = [
            (0.45, 0.35, 0.05, 0.05, 0.10),
            (0.35, 0.30, 0.10, 0.05, 0.20),
            (0.30, 0.25, 0.10, 0.10, 0.25),
            (0.40, 0.30, 0.00, 0.00, 0.30),
            (0.25, 0.25, 0.15, 0.05, 0.30),
        ]
        nu_grid = [
            (1.0, 1.00, 1.00, 1.00),
            (1.0, 1.15, 1.25, 1.45),
            (1.0, 1.25, 1.40, 1.70),
            (1.0, 1.30, 1.55, 2.00),
        ]
        for beta in beta_grid:
            self.beta_weights = np.array(beta, dtype=np.float64)
            for gamma in (0.95, 1.05, 1.15):
                self.sharpness_gamma = gamma
                for nu in nu_grid:
                    self.class_nu = np.array(nu, dtype=np.float64)
                    for fb_max in (0.15, 0.30, 0.45):
                        self.fb_max = fb_max
                        p_f = self._apply_adbf(vq_pA, vq_pB, vq_pbase, vq_pg, vq_pord, vq_pmeta, vq_unc)
                        pred_c = p_f.argmax(axis=1)
                        ov, _ = per_class_summary(vq_y_cls, pred_c, val_qry["subject_ids"], p_f)
                        # Balanced multi-objective score: macro-F1 + Stage2-F1 + Stage2-AUPRC + 0.3*acc
                        obj = (
                            1.0 * ov["macro_f1"]
                            + 0.45 * ov["stage2_f1"]
                            + 0.35 * ov["stage2_auprc"]
                            + 0.30 * ov["accuracy"]
                        )
                        if obj > best_adbf[0]:
                            best_adbf = (obj, (beta, gamma, nu, fb_max))

        beta, gamma, nu, fb_max = best_adbf[1]
        self.beta_weights = np.array(beta, dtype=np.float64)
        self.sharpness_gamma = gamma
        self.class_nu = np.array(nu, dtype=np.float64)
        self.fb_max = fb_max
        vq_pfused = self._apply_adbf(vq_pA, vq_pB, vq_pbase, vq_pg, vq_pord, vq_pmeta, vq_unc)

        # 6. Select TBC parameters strictly on val_query under MAE constraint (Eq. 17)
        vq_delta_meta = self.meta_reg.predict(self.meta_scaler.transform(x_vq))
        base_val_mae = regression_summary(vq_y_true, vq_base_bp)["mae_mean"]
        high_mask = vq_y_true[:, 0] >= 140.0
        eps_mae = 0.08  # Strict constraint: allow at most +0.08 mmHg mean MAE trade-off to curb tail underestimation

        best_tbc = (float("inf"), (0.0, (0.0, 0.0), 0.35, (0.0, 0.0)))
        for rho_s in (0.0, 0.25, 0.50, 0.75):
            self.rho_scale = rho_s
            for mg_sbp in (0.0, 2.0, 4.0, 6.0, 8.0):
                for mg_dbp in (0.0, 1.5, 3.0):
                    self.mono_gain = np.array([mg_sbp, mg_dbp], dtype=np.float64)
                    for tk_sbp in (0.0, 0.25, 0.50):
                        self.tail_kappa = np.array([tk_sbp, 0.5 * tk_sbp], dtype=np.float64)
                        yhat = self._apply_tbc(vq_base_bp, vq_qtau, vq_unc, vq_pfused, vq_delta_meta)
                        reg_m = regression_summary(vq_y_true, yhat)
                        if reg_m["mae_mean"] > base_val_mae + eps_mae:
                            continue
                        high_under = float(np.mean(np.maximum(0.0, vq_y_true[high_mask, 0] - yhat[high_mask, 0])))
                        # Minimize upper-tail underestimation + small MAE tie-breaker
                        score = high_under + 2.0 * (reg_m["mae_mean"] - base_val_mae)
                        if score < best_tbc[0]:
                            best_tbc = (score, (rho_s, (mg_sbp, mg_dbp), self.mono_thr, (tk_sbp, 0.5 * tk_sbp)))

        rho_s, mg, mthr, tk = best_tbc[1]
        self.rho_scale = rho_s
        self.mono_gain = np.array(mg, dtype=np.float64)
        self.mono_thr = mthr
        self.tail_kappa = np.array(tk, dtype=np.float64)
        vq_yhat = self._apply_tbc(vq_base_bp, vq_qtau, vq_unc, vq_pfused, vq_delta_meta)

        # 7. Tune clinical recall-optimized operating thresholds strictly on val_query
        val_stage2_bin = (vq_y_cls == 3).astype(int)
        self.stage2_thresholds = tune_operating_thresholds_on_validation(
            val_stage2_bin, vq_pfused[:, 3], target_recalls=(0.70, 0.80, 0.85)
        )
        # For severe SBP >= 160 screening, use calibrated SBP estimate as continuous score
        val_sbp160_bin = (vq_y_true[:, 0] >= 160.0).astype(int)
        if val_sbp160_bin.sum() >= 3:
            self.sbp160_thresholds = tune_operating_thresholds_on_validation(
                val_sbp160_bin, vq_yhat[:, 0], target_recalls=(0.50, 0.70, 0.80)
            )
        else:
            self.sbp160_thresholds = {"val_f1_opt": 145.0, "val_recall_50": 138.0, "val_recall_70": 132.0}

        val_reg = regression_summary(vq_y_true, vq_yhat)
        val_ov, _ = per_class_summary(vq_y_cls, vq_pfused.argmax(axis=1), val_qry["subject_ids"], vq_pfused)
        summary = {
            "fit_seconds": round(time.time() - t0, 2),
            "prior_A": {"slope": list(self.prior_A[0]), "intercept": list(self.prior_A[1])},
            "prior_B": {"slope": list(self.prior_B[0]), "intercept": list(self.prior_B[1])},
            "k0_ridge_alpha": self.k0_alpha,
            "shrinkage_tau": self.shrinkage_tau,
            "ridge_lambda": list(self.ridge_lambda),
            "eb_slope_prior": list(self.eb_slope_prior),
            "anchor_weight_B": self.anchor_weight_B,
            "guided_temp": self.guided_temp,
            "beta_weights": self.beta_weights.tolist(),
            "sharpness_gamma": self.sharpness_gamma,
            "class_nu": self.class_nu.tolist(),
            "fb_max": self.fb_max,
            "rho_scale": self.rho_scale,
            "mono_gain": self.mono_gain.tolist(),
            "tail_kappa": self.tail_kappa.tolist(),
            "stage2_thresholds": self.stage2_thresholds,
            "sbp160_thresholds": self.sbp160_thresholds,
            "val_query_k10_reg": val_reg,
            "val_query_k10_cls": val_ov,
        }
        print(
            f"[fit_val] done in {summary['fit_seconds']}s | val_k10 MAE SBP/DBP="
            f"{val_reg['mae_sbp']:.2f}/{val_reg['mae_dbp']:.2f} | "
            f"val_acc={val_ov['accuracy']:.3f} macroF1={val_ov['macro_f1']:.3f} "
            f"Stage2_AUPRC={val_ov['stage2_auprc']:.3f}",
            flush=True,
        )
        return summary

    def predict(
        self,
        sup_bundle: Dict[str, np.ndarray],
        qry_bundle: Dict[str, np.ndarray],
        k: int,
        mode: str = "shrinkage_affine",
    ) -> Dict[str, np.ndarray]:
        cal_A, cal_B, q_tau, unc_comb = self._calibrate_anchors(sup_bundle, qry_bundle, k=k, mode=mode)
        base_bp, pA, pB, pbase, pg, pord, x_q = self._compute_posteriors_and_features(
            qry_bundle, cal_A, cal_B, unc_comb
        )
        x_q_s = self.meta_scaler.transform(x_q)
        p_meta = self.meta_clf.predict_proba(x_q_s).astype(np.float32)
        p_fused = self._apply_adbf(pA, pB, pbase, pg, pord, p_meta, unc_comb)
        delta_meta = self.meta_reg.predict(x_q_s)
        y_hat = self._apply_tbc(base_bp, q_tau, unc_comb, p_fused, delta_meta)
        return {
            "y_pred_reg": y_hat,
            "y_base_reg": base_bp,
            "y_cal_A": cal_A,
            "y_cal_B": cal_B,
            "p_fused": p_fused,
            "p_reg_base": pbase,
            "p_reg_A": pA,
            "p_reg_B": pB,
            "p_guided": pg,
            "p_meta": p_meta,
            "unc_comb": unc_comb,
        }


def evaluate_cohort(
    cohort_name: str,
    pipeline: CompleteUAQMPipeline,
    sup_bundle: Dict[str, np.ndarray],
    qry_bundle: Dict[str, np.ndarray],
    out_dir: Path,
    n_boot: int = 1000,
) -> Dict[str, object]:
    """Run complete k-budget, controls, PR/threshold, tracking, and 5+5 conformal evaluation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    y_true = qry_bundle["y_true"]
    y_cls = qry_bundle["y_cls"]
    sids = qry_bundle["subject_ids"]

    budget_rows: List[dict] = []
    per_class_rows: List[dict] = []
    screening_rows: List[dict] = []
    saved_preds: Dict[str, np.ndarray] = {}

    # 1. Raw uncalibrated anchors (k=0, no cohort shift — exact R1 anchor reference)
    for tag, col in (("optlong_raw", "pred_A"), ("dualmax_raw", "pred_B")):
        pred = qry_bundle[col]
        reg = regression_summary(y_true, pred)
        ci = cluster_bootstrap_regression(y_true, pred, sids, n_boot=n_boot)
        ov, _ = per_class_summary(y_cls, bp_to_stage(pred), sids)
        budget_rows.append({"cohort": cohort_name, "system": tag, "k": 0, "adaptation": "none_raw", **reg, **ci, **ov})

    # 2. Complete UAQM-MedFuse pipeline across k in {0, 1, 3, 5, 10} + support-mean / last-index controls
    for k in (0, 1, 3, 5, 10):
        modes = [("none", "UAQM-MedFuse (cohort-cal)")] if k == 0 else [
            ("shrinkage_affine", "UAQM-MedFuse (shrinkage-affine)"),
            ("affine", "UAQM-MedFuse (affine)"),
            ("intercept", "UAQM-MedFuse (intercept)"),
        ]
        for mode, label in modes:
            res = pipeline.predict(sup_bundle, qry_bundle, k=k, mode=mode)
            pred = res["y_pred_reg"]
            p_fused = res["p_fused"]
            reg = regression_summary(y_true, pred)
            ci = cluster_bootstrap_regression(y_true, pred, sids, n_boot=n_boot)
            ov_prob, pc_prob = per_class_summary(y_cls, p_fused.argmax(axis=1), sids, p_fused)
            ov_reg, pc_reg = per_class_summary(y_cls, bp_to_stage(pred), sids, res["p_reg_base"])
            budget_rows.append({
                "cohort": cohort_name, "system": label, "k": k, "adaptation": mode,
                **reg, **ci,
                "accuracy": ov_prob["accuracy"],
                "macro_f1": ov_prob["macro_f1"],
                "balanced_accuracy": ov_prob["balanced_accuracy"],
                "macro_auprc": ov_prob["macro_auprc"],
                "macro_auroc": ov_prob["macro_auroc"],
                "stage2_precision": ov_prob["stage2_precision"],
                "stage2_recall": ov_prob["stage2_recall"],
                "stage2_f1": ov_prob["stage2_f1"],
                "stage2_auprc": ov_prob["stage2_auprc"],
                "reg_threshold_acc": ov_reg["accuracy"],
                "reg_threshold_macro_f1": ov_reg["macro_f1"],
            })
            if k in (0, 10) and mode in ("none", "shrinkage_affine"):
                tag = f"uaqm_k{k}"
                saved_preds[f"{tag}_pred"] = pred
                saved_preds[f"{tag}_pfused"] = p_fused
                saved_preds[f"{tag}_preg"] = res["p_reg_base"]
                saved_preds[f"{tag}_unc"] = res["unc_comb"]
                for row in pc_prob:
                    per_class_rows.append({"cohort": cohort_name, "system": f"{label} [prob head]", "k": k, **row})
                for row in pc_reg:
                    per_class_rows.append({"cohort": cohort_name, "system": f"{label} [reg threshold]", "k": k, **row})

        if k > 0:
            # Model-free controls (support-mean and last-indexed support)
            for ctrl_mode, ctrl_label in (("support_mean", "Support mean (control)"), ("last_index", "Last indexed support (control)")):
                cpred = personalize_predictions(
                    sup_bundle["y_true"], sup_bundle["pred_A"], sup_bundle["subject_ids"], sup_bundle["seg_indices"],
                    qry_bundle["pred_A"], qry_bundle["subject_ids"], k=k, mode=ctrl_mode,
                )
                reg = regression_summary(y_true, cpred)
                ci = cluster_bootstrap_regression(y_true, cpred, sids, n_boot=n_boot)
                ov, pc = per_class_summary(y_cls, bp_to_stage(cpred), sids)
                budget_rows.append({"cohort": cohort_name, "system": ctrl_label, "k": k, "adaptation": ctrl_mode, **reg, **ci, **ov})
                if k == 10 and ctrl_mode == "support_mean":
                    saved_preds["support_mean_k10_pred"] = cpred
                    for row in pc:
                        per_class_rows.append({"cohort": cohort_name, "system": ctrl_label, "k": k, **row})

    # 3. Clinical screening PR & validation-tuned recall-optimized thresholds (at k=10 & k=0)
    for k_eval, tag in ((10, "uaqm_k10"), (0, "uaqm_k0")):
        p_s2 = saved_preds[f"{tag}_pfused"][:, 3]
        p_s2_reg = saved_preds[f"{tag}_preg"][:, 3]
        sbp_hat = saved_preds[f"{tag}_pred"][:, 0]
        y_s2 = (y_cls == 3).astype(int)
        y_160 = (y_true[:, 0] >= 160.0).astype(int)
        y_180 = (y_true[:, 0] >= 180.0).astype(int)

        # Default argmax / clinical threshold vs validation-tuned recall-optimized thresholds
        argmax_s2 = (saved_preds[f"{tag}_pfused"].argmax(axis=1) == 3).astype(float)
        screening_rows.append({
            "cohort": cohort_name, "system": f"UAQM-MedFuse (k={k_eval})", "target": "Stage 2",
            "operating_point": "default_argmax",
            **binary_screening_metrics(y_s2, argmax_s2, 0.5, sids),
        })
        for op_name, thr in pipeline.stage2_thresholds.items():
            screening_rows.append({
                "cohort": cohort_name, "system": f"UAQM-MedFuse (k={k_eval})", "target": "Stage 2",
                "operating_point": op_name,
                **binary_screening_metrics(y_s2, p_s2, thr, sids),
            })
        # Also evaluate regression-induced Stage-2 posterior on the same val-tuned thresholds for comparison
        screening_rows.append({
            "cohort": cohort_name, "system": f"UAQM-MedFuse reg-posterior (k={k_eval})", "target": "Stage 2",
            "operating_point": "default_reg_threshold",
            **binary_screening_metrics(y_s2, (bp_to_stage(saved_preds[f"{tag}_pred"]) == 3).astype(float), 0.5, sids),
        })
        # Severe SBP >= 160 mmHg: direct 160 cutoff + validation-tuned recall-optimized screening thresholds
        screening_rows.append({
            "cohort": cohort_name, "system": f"UAQM-MedFuse (k={k_eval})", "target": "SBP >= 160 mmHg",
            "operating_point": "direct_160mmHg",
            **binary_screening_metrics(y_160, sbp_hat, 160.0, sids),
        })
        for op_name, thr in pipeline.sbp160_thresholds.items():
            screening_rows.append({
                "cohort": cohort_name, "system": f"UAQM-MedFuse (k={k_eval})", "target": "SBP >= 160 mmHg",
                "operating_point": op_name,
                **binary_screening_metrics(y_160, sbp_hat, thr, sids),
            })
        # Direct SBP >= 180 mmHg (reported transparently with denominator)
        screening_rows.append({
            "cohort": cohort_name, "system": f"UAQM-MedFuse (k={k_eval})", "target": "SBP >= 180 mmHg",
            "operating_point": "direct_180mmHg",
            **binary_screening_metrics(y_180, sbp_hat, 180.0, sids),
        })

    # 4. Within-subject dynamic tracking & lability dissection (UAQM-MedFuse k=10 vs Support-mean k=10)
    tracking = within_subject_tracking_analysis(
        y_true, saved_preds["uaqm_k10_pred"], saved_preds["support_mean_k10_pred"], sids
    )
    tracking["paired_bootstrap_vs_support_mean"] = paired_cluster_bootstrap_mae_diff(
        y_true, saved_preds["uaqm_k10_pred"], saved_preds["support_mean_k10_pred"], sids, n_boot=2000
    )

    # 5. Disjoint 5-fit + 5-score conformal intervals for complete pipeline
    sup_sids = sup_bundle["subject_ids"]
    sup_segs = sup_bundle["seg_indices"]
    hold_mask = np.zeros(len(sup_sids), dtype=bool)
    for sid in np.unique(sup_sids):
        idx = np.flatnonzero(sup_sids == sid)
        idx = idx[np.argsort(sup_segs[idx])]
        hold_mask[idx[5:10]] = True
    fit_sup = {k: v[~hold_mask] for k, v in sup_bundle.items()}
    cal_sup = {k: v[hold_mask] for k, v in sup_bundle.items()}
    res_cal = pipeline.predict(fit_sup, cal_sup, k=5, mode="shrinkage_affine")
    res_qry = pipeline.predict(fit_sup, qry_bundle, k=5, mode="shrinkage_affine")
    conformal_rows = []
    for alpha in (0.05, 0.10, 0.15, 0.20):
        c_res = finite_sample_conformal_intervals(
            cal_sup["y_true"], res_cal["y_pred_reg"], res_cal["unc_comb"],
            y_true, res_qry["y_pred_reg"], res_qry["unc_comb"], alpha=alpha,
        )
        conformal_rows.append({"cohort": cohort_name, "system": "UAQM-MedFuse (5+5 disjoint)", **c_res})

    write_csv(out_dir / "support_budget_metrics.csv", budget_rows)
    write_csv(out_dir / "per_class_metrics.csv", per_class_rows)
    write_csv(out_dir / "clinical_screening_thresholds.csv", screening_rows)
    write_csv(out_dir / "independent_conformal_5plus5.csv", conformal_rows)
    write_csv(out_dir / "within_subject_per_subject.csv", tracking["subject_rows"])
    tracking_summary = {k: v for k, v in tracking.items() if k != "subject_rows"}
    write_json(out_dir / "within_subject_tracking_summary.json", tracking_summary)
    np.savez_compressed(
        out_dir / "complete_pipeline_predictions.npz",
        y_true=y_true,
        y_cls=y_cls,
        subject_ids=sids,
        seg_indices=qry_bundle["seg_indices"],
        alpha_A=qry_bundle["alpha_A"],
        cred_A=qry_bundle["cred_A"],
        q_ppg_A=qry_bundle["q_ppg_A"],
        q_ecg_A=qry_bundle["q_ecg_A"],
        **saved_preds,
    )
    return {
        "cohort": cohort_name,
        "n_segments": int(len(y_true)),
        "n_subjects": int(len(np.unique(sids))),
        "budget_rows": budget_rows,
        "tracking": tracking_summary,
        "conformal": conformal_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Run strict zero-leakage UAQM-MedFuse R2 complete pipeline.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Compute device (cuda/cpu).")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Subject-cluster bootstrap replicates for budget metrics.")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT, help="Output directory for results.")
    args = parser.parse_args()

    t_start = time.time()
    rt.install_runtime_patches()
    device = args.device
    out_root = args.out_root
    cfg = rt.strict_cfg("optlong", str(DATA_ROOT_MIMIC), device=device, batch_size=args.batch_size)
    cfg.OUTPUT_NAME = "bspc_revision_r2_complete"

    print(f"Running Revision 2 complete strict pipeline on device={device}", flush=True)
    opt_model, dual_model, head_model, head_state, prov = load_verified_models(cfg, device)

    # Build audited MIMIC-BP loaders (strict zero overlap)
    splits = rt.assert_disjoint(SPLIT_DIR)
    mimic_loaders = {}
    for split_name in ("val_support", "val_query", "test_support", "test_query"):
        ds = v11.IndexedMIMICBPDataset(cfg, splits[split_name], cfg.CROP_LEN, mode="eval", seed=cfg.SEED)
        mimic_loaders[split_name] = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device == "cuda"))

    # Build audited VitalDB external loaders (177 surgical cases, 17,650 query windows)
    v_sup_entries = read_ext_entries(DATA_ROOT_VITAL / "test_support_entries.csv")
    v_qry_entries = read_ext_entries(DATA_ROOT_VITAL / "test_query_entries.csv")
    if set(v_sup_entries) & set(v_qry_entries):
        raise ValueError("VitalDB support/query overlap detected.")
    vital_sup_loader = DataLoader(
        VitalCaseDataset(cfg, DATA_ROOT_VITAL, v_sup_entries), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device == "cuda")
    )
    vital_qry_loader = DataLoader(
        VitalCaseDataset(cfg, DATA_ROOT_VITAL, v_qry_entries), batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=(device == "cuda")
    )

    # 1. Extract all frozen neural representations once
    val_sup = extract_split_bundle("mimic_val_support", mimic_loaders["val_support"], opt_model, dual_model, head_model, head_state, cfg, device)
    val_qry = extract_split_bundle("mimic_val_query", mimic_loaders["val_query"], opt_model, dual_model, head_model, head_state, cfg, device)
    test_sup = extract_split_bundle("mimic_test_support", mimic_loaders["test_support"], opt_model, dual_model, head_model, head_state, cfg, device)
    test_qry = extract_split_bundle("mimic_test_query", mimic_loaders["test_query"], opt_model, dual_model, head_model, head_state, cfg, device)
    vital_sup = extract_split_bundle("vitaldb_support", vital_sup_loader, opt_model, dual_model, head_model, head_state, cfg, device)
    vital_qry = extract_split_bundle("vitaldb_query", vital_qry_loader, opt_model, dual_model, head_model, head_state, cfg, device)

    # 2. Fit complete 5-module pipeline strictly on source MIMIC-BP validation
    pipeline = CompleteUAQMPipeline(cfg)
    val_fit_summary = pipeline.fit_on_source_validation(val_sup, val_qry)

    # 3. Evaluate blindly on MIMIC-BP held-out test set AND VitalDB external cohort
    mimic_res = evaluate_cohort("MIMIC-BP", pipeline, test_sup, test_qry, out_root / "mimic_bp", n_boot=args.n_boot)
    vital_res = evaluate_cohort("VitalDB", pipeline, vital_sup, vital_qry, out_root / "vitaldb", n_boot=args.n_boot)

    # Save master provenance & summary
    write_json(
        out_root / "r2_master_summary.json",
        {
            "total_seconds": round(time.time() - t_start, 2),
            "provenance": prov,
            "zero_leakage_guarantees": {
                "neural_backbones_and_head_trained_only_on": "MIMIC-BP train (1,067 subjects, 32,010 segments)",
                "posthoc_adbf_tbc_and_thresholds_fitted_only_on": "MIMIC-BP val_support + val_query (229 subjects)",
                "test_query_used_for_any_fitting": False,
                "vitaldb_query_used_for_any_fitting": False,
                "conformal_protocol": "5 fit + 5 disjoint score + fixed query; finite-sample rank ceil((n+1)(1-alpha))",
            },
            "source_validation_fit": val_fit_summary,
            "mimic_bp_tracking": mimic_res["tracking"],
            "vitaldb_tracking": vital_res["tracking"],
        },
    )
    print(f"ALL DONE in {time.time() - t_start:.1f}s -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
