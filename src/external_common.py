"""Utilities for controlled comparisons and independent VitalDB case evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
import aqm_bp_shared_v9 as shared


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return str(value)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=convert), encoding="utf-8")


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_entries(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [(r["subject_id"], int(r["seg_idx"])) for r in csv.DictReader(stream)]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class VitalCaseDataset(shared.MIMICBPDataset):
    """Reuse corrected source preprocessing, without the source's 30-segment assumption."""
    def __init__(self, cfg, data_root, entries):
        self.cfg = cfg
        self.root = Path(data_root)
        self.index = list(entries)
        self.crop_len = int(cfg.CROP_LEN)
        self.mode = "eval"
        self.rng = random.Random(42)
        self.cache = {}
        manifest = json.loads((self.root / "external_manifest.json").read_text(encoding="utf-8"))
        if manifest["output_sampling_rate"] != cfg.SAMPLE_RATE:
            raise ValueError("External/source sampling-rate mismatch.")
        if manifest["window_samples"] != cfg.CROP_LEN:
            raise ValueError("External/source window-length mismatch; prepare again at source length.")
        if not self.index:
            raise ValueError("External split is empty.")
        self.subjects = sorted({sid for sid, _ in self.index})
        label_cache = {}
        self.sample_classes = []
        for sid, seg in self.index:
            if sid not in label_cache:
                with np.load(self.root / "cases" / f"{sid}.npz", allow_pickle=False) as data:
                    label_cache[sid] = data["labels"]
            sbp, dbp = label_cache[sid][seg]
            self.sample_classes.append(shared.bp_to_risk_class(float(sbp), float(dbp)))
        self.class_counts = np.bincount(self.sample_classes, minlength=cfg.N_CLASSES).tolist()

    def _load_subject(self, sid):
        if sid not in self.cache:
            if len(self.cache) >= 8:
                self.cache.pop(next(iter(self.cache)))
            with np.load(self.root / "cases" / f"{sid}.npz", allow_pickle=False) as data:
                self.cache[sid] = {k: data[k].copy() for k in ("ppg", "ecg", "labels")}
        return self.cache[sid]


def subset(out, index):
    index = np.asarray(index)
    n = len(out["y_true_reg"])
    return {key: value[index] if isinstance(value, np.ndarray) and value.ndim and len(value) == n else value
            for key, value in out.items()}


def adapt_intercept(query, support, k, mode="offset"):
    """Nested case-local offsets/affine fits; no query fit or pooled-label fallback."""
    result = np.asarray(query["y_pred_reg"], dtype=np.float32).copy()
    if k == 0:
        if mode != "offset":
            raise ValueError("Calibration-only baselines require k > 0.")
        return result
    support_subjects = np.asarray(support["subject_ids"]).astype(str)
    query_subjects = np.asarray(query["subject_ids"]).astype(str)
    for sid in np.unique(query_subjects):
        indices = np.flatnonzero(support_subjects == sid)
        indices = indices[np.argsort(support["seg_indices"][indices], kind="stable")][:k]
        if len(indices) != k:
            raise ValueError(f"{sid}: expected {k} labelled support rows, found {len(indices)}.")
        mask = query_subjects == sid
        if mode == "offset":
            offset = (support["y_true_reg"][indices] - support["y_pred_reg"][indices]).mean(axis=0)
            result[mask] += offset
        elif mode == "affine":
            # Exact same fixed calibration rule as core_personalization.py.
            # One-point/low-variance support uses unit slope (offset only).
            for j in range(2):
                x, y = support["y_pred_reg"][indices, j], support["y_true_reg"][indices, j]
                slope = 1.0
                if k >= 3 and np.std(x) > 1e-6:
                    slope = float(np.clip(np.dot(x-x.mean(), y-y.mean()) / np.dot(x-x.mean(), x-x.mean()), 0.80, 1.22))
                result[mask, j] = slope * result[mask, j] + float(y.mean() - slope * x.mean())
        elif mode == "support_mean":
            result[mask] = support["y_true_reg"][indices].mean(axis=0)
        elif mode == "support_last":
            result[mask] = support["y_true_reg"][indices[-1]]
        else:
            raise ValueError(mode)
    return result


def metric_bundle(y_true, y_pred, subjects, bootstrap=1000, seed=42):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.ndim != 2 or y_true.shape[1] != 2:
        raise ValueError("Expected matching n-by-2 SBP/DBP arrays.")
    if not np.isfinite(y_pred).all() or not np.isfinite(y_true).all():
        raise ValueError("Non-finite reference or prediction.")
    cls_true, cls_pred = shared.reg_to_class_np(y_true), shared.reg_to_class_np(y_pred)
    p, r, f, counts = precision_recall_fscore_support(cls_true, cls_pred, labels=range(4), zero_division=0)
    perclass = [{"class": i, "precision": float(p[i]), "recall": float(r[i]),
                 "f1": float(f[i]), "support": int(counts[i])} for i in range(4)]
    tail = []
    for threshold in (160, 180):
        positive = y_true[:, 0] >= threshold
        detected = y_pred[:, 0] >= threshold
        tp, fn = int(np.sum(positive & detected)), int(np.sum(positive & ~detected))
        fp, tn = int(np.sum(~positive & detected)), int(np.sum(~positive & ~detected))
        tail.append({"sbp_threshold": threshold, "n_positive": tp + fn, "tp": tp, "fn": fn,
                     "fp": fp, "tn": tn, "sensitivity": tp / (tp + fn) if tp + fn else None,
                     "false_negative_rate": fn / (tp + fn) if tp + fn else None})
    metrics = {**shared.regression_metrics(y_true, y_pred), "n_segments": len(y_true),
               "n_clusters": len(np.unique(subjects)), "accuracy_from_bp": float(np.mean(cls_true == cls_pred)),
               "macro_f1_four_classes": float(np.mean(f)),
               "balanced_accuracy_present_classes": float(np.mean(r[counts > 0])),
               "confusion_matrix": confusion_matrix(cls_true, cls_pred, labels=range(4)).tolist()}
    # Resample whole cases/subjects. These CIs concern segment-weighted MAE, not certification.
    clusters = np.unique(subjects)
    if bootstrap > 0 and len(clusters) > 1:
        errors = np.abs(y_pred - y_true)
        sums = np.stack([errors[np.asarray(subjects) == sid].sum(axis=0) for sid in clusters])
        sizes = np.asarray([np.sum(np.asarray(subjects) == sid) for sid in clusters])
        rng = np.random.default_rng(seed)
        estimates = []
        for _ in range(bootstrap):
            selected = rng.integers(0, len(clusters), len(clusters))
            estimates.append(sums[selected].sum(axis=0) / sizes[selected].sum())
        bounds = np.percentile(np.asarray(estimates), [2.5, 97.5], axis=0)
        for dim, label in enumerate(("sbp", "dbp")):
            metrics[f"mae_{label}_cluster_ci95"] = bounds[:, dim].tolist()
    return metrics, perclass, tail


def save_evaluation(directory, out, pred, metadata, bootstrap=1000):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    pred = np.asarray(pred, dtype=np.float32)
    metrics, perclass, tail = metric_bundle(out["y_true_reg"], pred, out["subject_ids"], bootstrap)
    write_json(directory / "metrics.json", {**metadata, "metrics": metrics})
    write_csv(directory / "per_class.csv", perclass)
    write_csv(directory / "tail_detection.csv", tail)
    write_csv(directory / "bp_ranges.csv", shared.build_bp_range_table(out["y_true_reg"], pred))
    write_csv(directory / "cluster_errors.csv", shared.build_subjectwise_error_table(
        out["y_true_reg"], pred, np.asarray(out["subject_ids"]).astype(str).tolist()))
    np.savez_compressed(directory / "query_predictions.npz", y_true_reg=out["y_true_reg"], y_pred_reg=pred,
                        subject_ids=np.asarray(out["subject_ids"]).astype(str),
                        seg_indices=np.asarray(out["seg_indices"]),
                        y_true_cls=shared.reg_to_class_np(out["y_true_reg"]),
                        y_pred_cls=shared.reg_to_class_np(pred))
    return metrics
