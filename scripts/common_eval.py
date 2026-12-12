"""Clean, audited evaluation utilities for UAQM-MedFuse Revision 2.

All metrics operate on fixed query sets with subject-clustered uncertainty
quantification, strict separation of validation tuning from test evaluation,
and zero leakage of query labels into any fitting or threshold selection step.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

CLASS_NAMES: Tuple[str, ...] = ("Normal", "Elevated", "Stage 1", "Stage 2")


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for k in row.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bp_to_stage(y_reg: np.ndarray) -> np.ndarray:
    """2017 ACC/AHA segment-level BP stages (higher stage dominates)."""
    y_reg = np.asarray(y_reg, dtype=np.float32)
    sbp, dbp = y_reg[:, 0], y_reg[:, 1]
    stage = np.zeros(len(y_reg), dtype=np.int64)
    stage[(sbp >= 120.0) & (sbp < 130.0) & (dbp < 80.0)] = 1
    stage[((sbp >= 130.0) & (sbp < 140.0)) | ((dbp >= 80.0) & (dbp < 90.0))] = 2
    stage[(sbp >= 140.0) | (dbp >= 90.0)] = 3
    return stage


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(pearsonr(x, y)[0])


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if x.size < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(spearmanr(x, y).correlation)


def regression_summary(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = y_pred - y_true
    abs_err = np.abs(err)
    out: Dict[str, float] = {}
    for idx, tag in ((0, "sbp"), (1, "dbp")):
        e = err[:, idx]
        ae = abs_err[:, idx]
        out[f"mae_{tag}"] = float(np.mean(ae))
        out[f"rmse_{tag}"] = float(np.sqrt(np.mean(e ** 2)))
        out[f"bias_{tag}"] = float(np.mean(e))
        out[f"sd_{tag}"] = float(np.std(e, ddof=1))
        out[f"within5_{tag}"] = float(np.mean(ae <= 5.0))
        out[f"within10_{tag}"] = float(np.mean(ae <= 10.0))
        out[f"within15_{tag}"] = float(np.mean(ae <= 15.0))
        out[f"pearson_{tag}"] = safe_pearson(y_true[:, idx], y_pred[:, idx])
    out["mae_mean"] = 0.5 * (out["mae_sbp"] + out["mae_dbp"])
    return out


def cluster_bootstrap_regression(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Subject-cluster bootstrap 95% confidence intervals (vectorized)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    sids = np.asarray(subject_ids).astype(str)
    unique_sids, inv = np.unique(sids, return_inverse=True)
    n_subj = len(unique_sids)
    err = y_pred - y_true
    ae = np.abs(err)

    # Pre-aggregate per-subject sums and counts for instant vectorized bootstrap
    counts = np.bincount(inv, minlength=n_subj).astype(np.float64)
    ae_sbp_sum = np.bincount(inv, weights=ae[:, 0], minlength=n_subj)
    ae_dbp_sum = np.bincount(inv, weights=ae[:, 1], minlength=n_subj)
    err_sbp_sum = np.bincount(inv, weights=err[:, 0], minlength=n_subj)
    err_dbp_sum = np.bincount(inv, weights=err[:, 1], minlength=n_subj)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_subj, size=(n_boot, n_subj))
    tot_n = counts[draws].sum(axis=1)
    boot_mae_sbp = ae_sbp_sum[draws].sum(axis=1) / tot_n
    boot_mae_dbp = ae_dbp_sum[draws].sum(axis=1) / tot_n
    boot_mae_mean = 0.5 * (boot_mae_sbp + boot_mae_dbp)
    boot_bias_sbp = err_sbp_sum[draws].sum(axis=1) / tot_n
    boot_bias_dbp = err_dbp_sum[draws].sum(axis=1) / tot_n

    def ci(arr: np.ndarray) -> Tuple[float, float]:
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return float(lo), float(hi)

    sbp_lo, sbp_hi = ci(boot_mae_sbp)
    dbp_lo, dbp_hi = ci(boot_mae_dbp)
    mean_lo, mean_hi = ci(boot_mae_mean)
    bs_lo, bs_hi = ci(boot_bias_sbp)
    bd_lo, bd_hi = ci(boot_bias_dbp)
    return {
        "mae_sbp_ci_low": sbp_lo,
        "mae_sbp_ci_high": sbp_hi,
        "mae_dbp_ci_low": dbp_lo,
        "mae_dbp_ci_high": dbp_hi,
        "mae_mean_ci_low": mean_lo,
        "mae_mean_ci_high": mean_hi,
        "bias_sbp_ci_low": bs_lo,
        "bias_sbp_ci_high": bs_hi,
        "bias_dbp_ci_low": bd_lo,
        "bias_dbp_ci_high": bd_hi,
    }


def paired_cluster_bootstrap_mae_diff(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_baseline: np.ndarray,
    subject_ids: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired subject-cluster bootstrap 95% CI on (baseline MAE - model MAE).

    Positive values indicate lower MAE for `pred_model` relative to `pred_baseline`.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    ae_m = np.abs(np.asarray(pred_model, dtype=np.float64) - y_true)
    ae_b = np.abs(np.asarray(pred_baseline, dtype=np.float64) - y_true)
    diff = ae_b - ae_m  # positive => model improves over baseline

    sids = np.asarray(subject_ids).astype(str)
    unique_sids, inv = np.unique(sids, return_inverse=True)
    n_subj = len(unique_sids)
    counts = np.bincount(inv, minlength=n_subj).astype(np.float64)
    diff_sbp_sum = np.bincount(inv, weights=diff[:, 0], minlength=n_subj)
    diff_dbp_sum = np.bincount(inv, weights=diff[:, 1], minlength=n_subj)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_subj, size=(n_boot, n_subj))
    tot_n = counts[draws].sum(axis=1)
    boot_sbp = diff_sbp_sum[draws].sum(axis=1) / tot_n
    boot_dbp = diff_dbp_sum[draws].sum(axis=1) / tot_n
    boot_mean = 0.5 * (boot_sbp + boot_dbp)

    return {
        "gain_sbp_point": float(diff[:, 0].mean()),
        "gain_sbp_ci_low": float(np.percentile(boot_sbp, 2.5)),
        "gain_sbp_ci_high": float(np.percentile(boot_sbp, 97.5)),
        "gain_dbp_point": float(diff[:, 1].mean()),
        "gain_dbp_ci_low": float(np.percentile(boot_dbp, 2.5)),
        "gain_dbp_ci_high": float(np.percentile(boot_dbp, 97.5)),
        "gain_mean_point": float(0.5 * (diff[:, 0].mean() + diff[:, 1].mean())),
        "gain_mean_ci_low": float(np.percentile(boot_mean, 2.5)),
        "gain_mean_ci_high": float(np.percentile(boot_mean, 97.5)),
    }


def per_class_summary(
    y_true_cls: np.ndarray,
    y_pred_cls: np.ndarray,
    subject_ids: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], List[dict]]:
    y_true_cls = np.asarray(y_true_cls, dtype=np.int64)
    y_pred_cls = np.asarray(y_pred_cls, dtype=np.int64)
    sids = np.asarray(subject_ids).astype(str)

    rows: List[dict] = []
    f1s, precs, recs, auprcs, aurocs = [], [], [], [], []
    for c, name in enumerate(CLASS_NAMES):
        pos = y_true_cls == c
        pred_pos = y_pred_cls == c
        tp = int(np.sum(pos & pred_pos))
        fp = int(np.sum((~pos) & pred_pos))
        fn = int(np.sum(pos & (~pred_pos)))
        tn = int(np.sum((~pos) & (~pred_pos)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f2 = 5.0 * prec * rec / (4.0 * prec + rec) if (4.0 * prec + rec) > 0 else 0.0
        n_pos = int(np.sum(pos))
        n_subj = int(len(np.unique(sids[pos]))) if n_pos > 0 else 0
        ap = float("nan")
        auc_v = float("nan")
        if y_prob is not None and 0 < n_pos < len(y_true_cls):
            ap = float(average_precision_score(pos.astype(int), y_prob[:, c]))
            auc_v = float(roc_auc_score(pos.astype(int), y_prob[:, c]))
            auprcs.append(ap)
            aurocs.append(auc_v)
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)
        rows.append(
            {
                "class_id": c,
                "class_name": name,
                "support_segments": n_pos,
                "support_subjects": n_subj,
                "prevalence": float(n_pos / len(y_true_cls)),
                "precision": float(prec),
                "recall": float(rec),
                "specificity": float(spec),
                "f1": float(f1),
                "f2": float(f2),
                "auprc": ap,
                "auroc": auc_v,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    overall = {
        "accuracy": float(np.mean(y_true_cls == y_pred_cls)),
        "macro_f1": float(np.mean(f1s)),
        "macro_precision": float(np.mean(precs)),
        "macro_recall": float(np.mean(recs)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_cls, y_pred_cls)),
        "macro_auprc": float(np.mean(auprcs)) if auprcs else float("nan"),
        "macro_auroc": float(np.mean(aurocs)) if aurocs else float("nan"),
        "stage2_precision": float(rows[3]["precision"]),
        "stage2_recall": float(rows[3]["recall"]),
        "stage2_f1": float(rows[3]["f1"]),
        "stage2_auprc": float(rows[3]["auprc"]),
    }
    return overall, rows


def binary_screening_metrics(
    y_true_bin: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    subject_ids: np.ndarray,
) -> Dict[str, float]:
    y_true = np.asarray(y_true_bin, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    sids = np.asarray(subject_ids).astype(str)
    pred = scores >= float(threshold)
    tp = int(np.sum(y_true & pred))
    fp = int(np.sum((~y_true) & pred))
    fn = int(np.sum(y_true & (~pred)))
    tn = int(np.sum((~y_true) & (~pred)))
    n = len(y_true)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    f2 = 5.0 * prec * rec / (4.0 * prec + rec) if (4.0 * prec + rec) > 0 else 0.0
    ap = float(average_precision_score(y_true.astype(int), scores)) if 0 < int(y_true.sum()) < n else float("nan")
    auroc = float(roc_auc_score(y_true.astype(int), scores)) if 0 < int(y_true.sum()) < n else float("nan")
    return {
        "threshold": float(threshold),
        "n_positive_segments": int(y_true.sum()),
        "n_positive_subjects": int(len(np.unique(sids[y_true]))) if y_true.any() else 0,
        "prevalence": float(y_true.mean()),
        "alert_rate": float(pred.mean()),
        "precision_ppv": float(prec),
        "recall_sensitivity": float(rec),
        "fnr": float(1.0 - rec),
        "specificity": float(spec),
        "npv": float(npv),
        "f1": float(f1),
        "f2": float(f2),
        "auprc": ap,
        "auroc": auroc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def tune_operating_thresholds_on_validation(
    val_y_bin: np.ndarray,
    val_scores: np.ndarray,
    target_recalls: Sequence[float] = (0.70, 0.80, 0.85),
) -> Dict[str, float]:
    """Select F1-opt, F2-opt, Youden-J, and target-recall thresholds strictly on validation."""
    y = np.asarray(val_y_bin, dtype=int)
    s = np.asarray(val_scores, dtype=np.float64)
    prec, rec, thr = precision_recall_curve(y, s)
    # precision_recall_curve returns len(thr) == len(prec) - 1
    p_t, r_t = prec[:-1], rec[:-1]
    f1 = np.divide(2.0 * p_t * r_t, p_t + r_t, out=np.zeros_like(p_t), where=(p_t + r_t) > 0)
    f2 = np.divide(5.0 * p_t * r_t, 4.0 * p_t + r_t, out=np.zeros_like(p_t), where=(4.0 * p_t + r_t) > 0)

    thresholds: Dict[str, float] = {
        "val_f1_opt": float(thr[int(np.argmax(f1))]),
        "val_f2_opt": float(thr[int(np.argmax(f2))]),
    }
    fpr, tpr, roc_thr = roc_curve(y, s)
    youden_idx = int(np.argmax(tpr - fpr))
    thresholds["val_youden_j"] = float(roc_thr[youden_idx])

    for target in target_recalls:
        eligible = np.flatnonzero(r_t >= float(target))
        if len(eligible) > 0:
            # Highest precision (equivalently highest threshold) achieving target recall
            best_idx = int(eligible[np.argmax(p_t[eligible])])
            thresholds[f"val_recall_{int(round(target * 100))}"] = float(thr[best_idx])
        else:
            thresholds[f"val_recall_{int(round(target * 100))}"] = float(np.min(thr))
    return thresholds


def finite_sample_conformal_intervals(
    cal_true: np.ndarray,
    cal_pred: np.ndarray,
    cal_unc: np.ndarray,
    query_true: np.ndarray,
    query_pred: np.ndarray,
    query_unc: np.ndarray,
    alpha: float,
) -> Dict[str, float]:
    """Uncertainty-scaled empirical intervals with finite-sample rank ceil((n+1)(1-alpha))."""
    cal_scale = np.maximum(np.sqrt(np.maximum(np.asarray(cal_unc, dtype=np.float64).reshape(-1, 1), 1e-6)), 1e-6)
    qry_scale = np.maximum(np.sqrt(np.maximum(np.asarray(query_unc, dtype=np.float64).reshape(-1, 1), 1e-6)), 1e-6)
    scores = np.abs(np.asarray(cal_true, dtype=np.float64) - np.asarray(cal_pred, dtype=np.float64)) / cal_scale
    n = len(scores)
    rank = min(n, int(np.ceil((n + 1) * (1.0 - float(alpha))))) - 1
    q = np.sort(scores, axis=0)[rank]
    half_width = qry_scale * q.reshape(1, 2)
    low = query_pred - half_width
    high = query_pred + half_width
    covered = (query_true >= low) & (query_true <= high)
    return {
        "alpha": float(alpha),
        "nominal_coverage": float(1.0 - alpha),
        "n_cal_segments": int(n),
        "sbp_coverage": float(np.mean(covered[:, 0])),
        "dbp_coverage": float(np.mean(covered[:, 1])),
        "sbp_mean_width": float(np.mean(2.0 * half_width[:, 0])),
        "dbp_mean_width": float(np.mean(2.0 * half_width[:, 1])),
        "q_sbp": float(q[0]),
        "q_dbp": float(q[1]),
    }


def personalize_predictions(
    support_true: np.ndarray,
    support_pred: np.ndarray,
    support_sids: np.ndarray,
    support_segs: np.ndarray,
    query_pred: np.ndarray,
    query_sids: np.ndarray,
    k: int,
    mode: str = "shrinkage_affine",
    shrinkage_tau: float = 0.0,
    slope_prior: Tuple[float, float] = (1.0, 1.0),
    intercept_prior: Tuple[float, float] = (0.0, 0.0),
    slope_bounds: Tuple[float, float] = (0.80, 1.22),
    ridge_lambda: Tuple[float, float] = (12.0, 6.0),
    eb_slope_prior: Tuple[float, float] = (1.0, 0.5),
    eb_slope_bounds: Tuple[float, float] = (0.0, 2.5),
) -> np.ndarray:
    """Vectorized subject-specific personalization using ONLY the first k ordered support segments.

    Modes:
      - 'none' (k=0): applies cohort-level prior (slope_prior * pred + intercept_prior) with zero target labels.
      - 'support_mean': model-free subject mean of k support labels.
      - 'last_index': model-free last-indexed support label.
      - 'intercept': subject-specific intercept shift (y_s - pred_s).mean().
      - 'affine': unshrunk clipped subject OLS affine [0.80, 1.22] (legacy anchor comparability).
      - 'shrinkage_affine': Empirical-Bayes Ridge-slope affine personalization with validation-tuned
        per-target ridge penalty `ridge_lambda` and slope prior `eb_slope_prior`, bounded to `eb_slope_bounds`,
        plus optional subject-to-cohort shrinkage weight `w = k / (k + shrinkage_tau)`.
    """
    q_pred = np.asarray(query_pred, dtype=np.float64)
    s0 = np.asarray(slope_prior, dtype=np.float64)
    b0 = np.asarray(intercept_prior, dtype=np.float64)
    if k == 0 or mode == "none":
        return (q_pred * s0[None, :] + b0[None, :]).astype(np.float32)

    sup_sids = np.asarray(support_sids).astype(str)
    qry_sids = np.asarray(query_sids).astype(str)
    sup_segs = np.asarray(support_segs, dtype=np.int64)
    sup_y = np.asarray(support_true, dtype=np.float64)
    sup_p = np.asarray(support_pred, dtype=np.float64)

    uniq_sids, q_gid = np.unique(qry_sids, return_inverse=True)
    n_subj = len(uniq_sids)

    # Gather first-k ordered support indices per unique query subject once (vectorized)
    sup_idx = np.empty((n_subj, k), dtype=np.int64)
    for i, sid in enumerate(uniq_sids):
        s_idx = np.flatnonzero(sup_sids == sid)
        s_idx = s_idx[np.argsort(sup_segs[s_idx])][:k]
        if len(s_idx) != k:
            raise ValueError(f"Subject {sid}: required {k} support samples, found {len(s_idx)}")
        sup_idx[i] = s_idx

    sy = sup_y[sup_idx]  # (U, k, 2)
    sp = sup_p[sup_idx]  # (U, k, 2)
    my = sy.mean(axis=1)  # (U, 2)
    mx = sp.mean(axis=1)  # (U, 2)

    if mode == "support_mean":
        return my[q_gid].astype(np.float32)
    if mode == "last_index":
        return sy[:, -1, :][q_gid].astype(np.float32)
    if mode == "intercept":
        return (q_pred + (my - mx)[q_gid]).astype(np.float32)

    if mode == "affine":
        s_hat = np.ones((n_subj, 2), dtype=np.float64)
        if k >= 3:
            dx = sp - mx[:, None, :]
            dy = sy - my[:, None, :]
            vx = (dx * dx).mean(axis=1)
            cov = (dx * dy).mean(axis=1)
            valid = vx > 1e-12
            raw_s = np.divide(cov, vx, out=np.ones_like(cov), where=valid)
            s_hat = np.where(valid, np.clip(raw_s, slope_bounds[0], slope_bounds[1]), 1.0)
        b_hat = my - s_hat * mx
        return (s_hat[q_gid] * q_pred + b_hat[q_gid]).astype(np.float32)

    if mode == "shrinkage_affine":
        lam = np.asarray(ridge_lambda, dtype=np.float64)[None, :]
        sp_prior = np.asarray(eb_slope_prior, dtype=np.float64)[None, :]
        if k >= 3:
            dx = sp - mx[:, None, :]
            dy = sy - my[:, None, :]
            vx = (dx * dx).mean(axis=1)
            cov = (dx * dy).mean(axis=1)
            s_hat = np.clip((cov + lam * sp_prior) / (vx + lam + 1e-9), eb_slope_bounds[0], eb_slope_bounds[1])
        else:
            s_hat = np.broadcast_to(sp_prior, (n_subj, 2)).copy()
        b_hat = my - s_hat * mx
        w = float(k) / (float(k) + float(shrinkage_tau))
        s_u = w * s_hat + (1.0 - w) * s0[None, :]
        b_u = w * b_hat + (1.0 - w) * b0[None, :]
        return (s_u[q_gid] * q_pred + b_u[q_gid]).astype(np.float32)

    raise ValueError(f"Unknown personalization mode: {mode}")


def within_subject_tracking_analysis(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    support_mean_pred: np.ndarray,
    subject_ids: np.ndarray,
) -> Dict[str, object]:
    """Dissect waveform fusion vs constant support-mean across dynamic tracking & lability strata."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    sm_pred = np.asarray(support_mean_pred, dtype=np.float64)
    sids = np.asarray(subject_ids).astype(str)

    # Global dynamic deviations around each subject's support mean
    delta_true = y_true - sm_pred
    delta_pred = y_pred - sm_pred

    # Per-subject metrics
    subj_rows = []
    for sid in np.unique(sids):
        m = sids == sid
        yt, yp, ys = y_true[m], y_pred[m], sm_pred[m]
        mae_m_sbp = float(np.mean(np.abs(yp[:, 0] - yt[:, 0])))
        mae_s_sbp = float(np.mean(np.abs(ys[:, 0] - yt[:, 0])))
        mae_m_dbp = float(np.mean(np.abs(yp[:, 1] - yt[:, 1])))
        mae_s_dbp = float(np.mean(np.abs(ys[:, 1] - yt[:, 1])))
        sd_sbp = float(np.std(yt[:, 0], ddof=1)) if len(yt) > 1 else 0.0
        sd_dbp = float(np.std(yt[:, 1], ddof=1)) if len(yt) > 1 else 0.0
        r_sbp = safe_pearson(yt[:, 0], yp[:, 0])
        r_dbp = safe_pearson(yt[:, 1], yp[:, 1])
        subj_rows.append(
            {
                "subject_id": sid,
                "n_segments": int(m.sum()),
                "sbp_sd": sd_sbp,
                "dbp_sd": sd_dbp,
                "model_mae_sbp": mae_m_sbp,
                "support_mean_mae_sbp": mae_s_sbp,
                "gain_sbp": mae_s_sbp - mae_m_sbp,
                "model_mae_dbp": mae_m_dbp,
                "support_mean_mae_dbp": mae_s_dbp,
                "gain_dbp": mae_s_dbp - mae_m_dbp,
                "within_r_sbp": r_sbp,
                "within_r_dbp": r_dbp,
            }
        )

    gains_sbp = np.array([r["gain_sbp"] for r in subj_rows], dtype=np.float64)
    gains_dbp = np.array([r["gain_dbp"] for r in subj_rows], dtype=np.float64)
    r_sbp_arr = np.array([r["within_r_sbp"] for r in subj_rows if np.isfinite(r["within_r_sbp"])], dtype=np.float64)
    r_dbp_arr = np.array([r["within_r_dbp"] for r in subj_rows if np.isfinite(r["within_r_dbp"])], dtype=np.float64)

    p_wilcoxon_sbp = float(wilcoxon(gains_sbp, zero_method="wilcox").pvalue) if np.any(gains_sbp != 0) else 1.0
    p_wilcoxon_dbp = float(wilcoxon(gains_dbp, zero_method="wilcox").pvalue) if np.any(gains_dbp != 0) else 1.0

    # Excursion strata: |y_true - support_mean| >= threshold
    excursions = {}
    for thr in (5.0, 10.0, 15.0, 20.0):
        mask = np.abs(delta_true[:, 0]) >= thr
        n_seg = int(mask.sum())
        if n_seg > 0:
            m_mae = float(np.mean(np.abs(y_pred[mask, 0] - y_true[mask, 0])))
            s_mae = float(np.mean(np.abs(sm_pred[mask, 0] - y_true[mask, 0])))
            dir_acc = float(np.mean(np.sign(delta_pred[mask, 0]) == np.sign(delta_true[mask, 0])))
            r_exc = safe_pearson(delta_true[mask, 0], delta_pred[mask, 0])
            excursions[f"abs_delta_sbp_ge_{int(thr)}"] = {
                "n_segments": n_seg,
                "n_subjects": int(len(np.unique(sids[mask]))),
                "model_mae_sbp": m_mae,
                "support_mean_mae_sbp": s_mae,
                "mae_gain_sbp": s_mae - m_mae,
                "directional_agreement": dir_acc,
                "delta_pearson_r": r_exc,
            }

    # Subject SBP lability quartiles (Q1 lowest variability -> Q4 highest variability)
    sds = np.array([r["sbp_sd"] for r in subj_rows], dtype=np.float64)
    q_edges = np.quantile(sds, [0.0, 0.25, 0.50, 0.75, 1.0])
    quartiles = []
    for qi in range(4):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        if qi < 3:
            sub = [r for r in subj_rows if lo <= r["sbp_sd"] < hi]
        else:
            sub = [r for r in subj_rows if lo <= r["sbp_sd"] <= hi]
        sub_sids = {r["subject_id"] for r in sub}
        seg_mask = np.isin(sids, list(sub_sids))
        m_mae = float(np.mean(np.abs(y_pred[seg_mask, 0] - y_true[seg_mask, 0])))
        s_mae = float(np.mean(np.abs(sm_pred[seg_mask, 0] - y_true[seg_mask, 0])))
        r_vals = [r["within_r_sbp"] for r in sub if np.isfinite(r["within_r_sbp"])]
        quartiles.append(
            {
                "quartile": f"Q{qi + 1}",
                "sbp_sd_min": float(lo),
                "sbp_sd_max": float(hi),
                "n_subjects": len(sub),
                "n_segments": int(seg_mask.sum()),
                "model_mae_sbp": m_mae,
                "support_mean_mae_sbp": s_mae,
                "mae_gain_sbp": s_mae - m_mae,
                "median_within_r_sbp": float(np.median(r_vals)) if r_vals else float("nan"),
                "mean_within_r_sbp": float(np.mean(r_vals)) if r_vals else float("nan"),
                "pct_subjects_improved": float(100.0 * np.mean([r["gain_sbp"] > 0 for r in sub])),
            }
        )

    return {
        "n_subjects": len(subj_rows),
        "n_segments": len(y_true),
        "pooled_delta_pearson_sbp": safe_pearson(delta_true[:, 0], delta_pred[:, 0]),
        "pooled_delta_pearson_dbp": safe_pearson(delta_true[:, 1], delta_pred[:, 1]),
        "mean_within_r_sbp": float(np.mean(r_sbp_arr)) if len(r_sbp_arr) else float("nan"),
        "median_within_r_sbp": float(np.median(r_sbp_arr)) if len(r_sbp_arr) else float("nan"),
        "iqr_within_r_sbp": [float(np.percentile(r_sbp_arr, 25)), float(np.percentile(r_sbp_arr, 75))] if len(r_sbp_arr) else [float("nan"), float("nan")],
        "mean_within_r_dbp": float(np.mean(r_dbp_arr)) if len(r_dbp_arr) else float("nan"),
        "median_within_r_dbp": float(np.median(r_dbp_arr)) if len(r_dbp_arr) else float("nan"),
        "pct_subjects_improved_sbp": float(100.0 * np.mean(gains_sbp > 0)),
        "pct_subjects_improved_dbp": float(100.0 * np.mean(gains_dbp > 0)),
        "mean_subject_gain_sbp": float(np.mean(gains_sbp)),
        "mean_subject_gain_dbp": float(np.mean(gains_dbp)),
        "wilcoxon_p_sbp": p_wilcoxon_sbp,
        "wilcoxon_p_dbp": p_wilcoxon_dbp,
        "excursions": excursions,
        "lability_quartiles": quartiles,
        "subject_rows": subj_rows,
    }
