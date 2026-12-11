"""Process-local corrections; original project files are never overwritten.

Call install_runtime_patches() before constructing any MIMIC-BP dataset.
All new experiments must use the same preprocessing implementation.
"""
from __future__ import annotations
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
REPAIR_VERSION = "bspc_revision_v1_sync_normalized_qfeat_disjoint_scratch"
SPLIT_NAME = "bspc_revision_strict_split"
OPT_NAME = "bspc_revision_optlong_strict_scratch"
DUAL_NAME = "bspc_revision_dualmax_strict"


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def read_entries(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return [(r["subject_id"], int(r["seg_idx"])) for r in csv.DictReader(f)]


def save_entries(path, entries):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "seg_idx"])
        writer.writerows(entries)


def split_fingerprint(split_dir):
    digest = hashlib.sha256()
    for name in ("train", "val_support", "val_query", "test_support", "test_query"):
        digest.update((Path(split_dir) / f"{name}_entries.csv").read_bytes())
    return digest.hexdigest()


def assert_disjoint(split_dir):
    splits = {n: read_entries(Path(split_dir) / f"{n}_entries.csv")
              for n in ("train", "val_support", "val_query", "test_support", "test_query")}
    train = {s for s, _ in splits["train"]}
    val = {s for n in ("val_support", "val_query") for s, _ in splits[n]}
    test = {s for n in ("test_support", "test_query") for s, _ in splits[n]}
    if train & val or train & test or val & test:
        raise ValueError("Subject overlap detected: strict training is prohibited.")
    for prefix in ("val", "test"):
        if set(splits[f"{prefix}_support"]) & set(splits[f"{prefix}_query"]):
            raise ValueError("Support/query segment overlap detected.")
    return splits


def synchronized_crop(ppg, ecg, length, rng, training):
    """One temporal offset for both channels; reject unequal source lengths."""
    if len(ppg) != len(ecg):
        raise ValueError(f"Unsynchronized source lengths PPG={len(ppg)}, ECG={len(ecg)}")
    n = len(ppg)
    if n >= length:
        start = rng.randint(0, n - length) if training else (n - length) // 2
        return ppg[start:start + length], ecg[start:start + length]
    pad = length - n
    left = pad // 2
    return (np.pad(ppg, (left, pad - left), mode="constant"),
            np.pad(ecg, (left, pad - left), mode="constant"))


def corrected_getitem(self, idx):
    import torch
    import aqm_bp_shared_v9 as base
    sid, seg_idx = self.index[idx]
    item = self._load_subject(sid)
    ppg, ecg = synchronized_crop(
        np.asarray(item["ppg"][seg_idx], dtype=np.float32),
        np.asarray(item["ecg"][seg_idx], dtype=np.float32),
        self.crop_len, self.rng, self.mode == "train")
    ppg = base.safe_bandpass_filter(ppg, self.cfg.SAMPLE_RATE, *self.cfg.PPG_BAND)
    ecg = base.safe_bandpass_filter(ecg, self.cfg.SAMPLE_RATE, *self.cfg.ECG_BAND)
    ppg, ecg = base.zscore_1d(ppg), base.zscore_1d(ecg)
    label = np.asarray(item["labels"][seg_idx], dtype=np.float32)
    # Descriptor scales are identical in clean, augmented, and external evaluation.
    ppg_q = base.robust_quality_features_np(ppg, self.cfg.SAMPLE_RATE, self.cfg.QFEAT_DIM)
    ecg_q = base.robust_quality_features_np(ecg, self.cfg.SAMPLE_RATE, self.cfg.QFEAT_DIM)
    return {
        "ppg": torch.as_tensor(ppg[None, :], dtype=torch.float32),
        "ecg": torch.as_tensor(ecg[None, :], dtype=torch.float32),
        "num": torch.zeros(self.cfg.NUM_DIM),
        "ppg_qfeat": torch.as_tensor(ppg_q), "ecg_qfeat": torch.as_tensor(ecg_q),
        "num_qfeat": torch.zeros(self.cfg.QFEAT_DIM),
        "avail": torch.tensor([1.0, 1.0, 0.0]),
        "y_reg": torch.as_tensor(label),
        "y_cls": torch.tensor(base.bp_to_risk_class(*map(float, label)), dtype=torch.long),
        "subject_id": sid, "seg_idx": int(seg_idx),
    }


def exact_tensor_quality(signal_batch, fs=125, qfeat_dim=10):
    import torch
    import aqm_bp_shared_v9 as base
    rows = [base.robust_quality_features_np(x, fs, qfeat_dim)
            for x in signal_batch[:, 0, :].detach().cpu().numpy()]
    return torch.as_tensor(np.stack(rows), device=signal_batch.device, dtype=signal_batch.dtype)


def install_runtime_patches():
    import aqm_bp_shared_v9 as base
    base.MIMICBPDataset.__getitem__ = corrected_getitem
    # Augmentation resolves this module-global function at call time. Exact numpy
    # definitions eliminate the earlier sample/population-std discrepancy too.
    base.tensor_quality_features = exact_tensor_quality


def strict_cfg(anchor="optlong", data_root=None, device=None, epochs=None, batch_size=24):
    install_runtime_patches()
    import aqm_bp_shared_v10_2_multi_protocol as multi
    if anchor == "dualmax":
        import train_aqm_medfuse_mimic_bp_reg_v10_2_optlong_stageaware_dualmax_protocol as stage
        cfg = stage.build_stageaware_cfg()
        cfg.OUTPUT_NAME = DUAL_NAME
    else:
        cfg = multi.make_v10_2_optimized_long_cfg()
        cfg.OUTPUT_NAME = OPT_NAME
    cfg.PROJECT_ROOT = str(PROJECT_ROOT)
    cfg.SPLIT_PROTOCOL = "subject_disjoint_fewshot_personalized"
    cfg.SUBJECT_POOL = "all"
    cfg.SUBJECTWISE_SPLIT_RATIOS = (0.70, 0.15, 0.15)
    cfg.FEWSHOT_SUPPORT_QUERY_COUNTS = (10, 20)
    cfg.PROTOCOL_SEED = 42
    cfg.SEED = 42
    cfg.PROTOCOL_ID = f"bspc_revision_{anchor}_strict"
    cfg.PROTOCOL_NAME = "Strict subject-disjoint retraining; synchronized crops; normalized descriptors"
    cfg.PROTOCOL_STRICTNESS_RANK = 1
    cfg.NUM_WORKERS = 0
    cfg.BATCH_SIZE = int(batch_size)
    cfg.INIT_CKPT_PATH = ""  # optlong must be trained from random initialization
    cfg.USE_OPTUNA_BEST = False
    cfg.OPTUNA_OVERRIDE_PATH = ""
    if data_root:
        cfg.DATA_ROOT = str(Path(data_root).resolve())
    if device:
        cfg.DEVICE = device
    if epochs is not None:
        cfg.EPOCHS = int(epochs)
        cfg.EARLY_STOPPING_PATIENCE = max(8, int(epochs) // 3)
    return cfg


def checkpoint_path(output_name):
    directory = PROJECT_ROOT / "outputs" / output_name
    for path in (directory / "best_model.pt", directory / f"{output_name}_best.pt"):
        if path.exists():
            return path
    raise FileNotFoundError(f"No strict checkpoint exists in {directory}; run strict_anchor_runner first.")


def verify_anchor(output_name, split_dir):
    directory = PROJECT_ROOT / "outputs" / output_name
    state = json.loads((directory / "revision_provenance.json").read_text(encoding="utf-8"))
    if state.get("repair_version") != REPAIR_VERSION:
        raise ValueError("Checkpoint is not from the corrected runtime.")
    if state.get("split_fingerprint") != split_fingerprint(split_dir):
        raise ValueError("Anchor split mismatch: retraining is required.")
    if not state.get("training_completed"):
        raise ValueError("Anchor training has not completed; refusing partial/legacy checkpoint.")
    assert_disjoint(directory)
    return checkpoint_path(output_name)


def budget_entries(entries, k, holdout=False):
    grouped = {}
    for sid, seg in entries:
        grouped.setdefault(sid, []).append(seg)
    result = []
    for sid in sorted(grouped):
        # Nested budgets preserve original affine-personalization ordering.
        segs = sorted(grouped[sid])
        chosen = segs[k:] if holdout else segs[:k]
        result.extend((sid, i) for i in chosen)
    return result


def fixed_loaders(cfg, split_dir, support_k=10, conformal_query=False):
    """Reuse exact split CSVs. k=0 fits global post-hoc steps on validation only."""
    import aqm_bp_shared_v11_protocol as v11
    import aqm_bp_shared_v10_2_multi_protocol as multi
    splits = assert_disjoint(split_dir)
    if support_k not in (0, 1, 3, 5, 10):
        raise ValueError("k must be one of 0,1,3,5,10")
    active = dict(splits)
    if support_k == 0:
        # No test labels enter any fit. Existing pipeline expects a nonempty global
        # calibration loader, so explicitly use validation subjects for this fit.
        active["test_support"] = splits["val_support"]
    else:
        active["test_support"] = budget_entries(splits["test_support"], support_k)
    if conformal_query:
        if support_k != 5:
            raise ValueError("Independent conformal query pass requires k=5 fit + 5 holdout.")
        active["test_query"] = budget_entries(splits["test_support"], 5, holdout=True)
    datasets = {n: v11.IndexedMIMICBPDataset(cfg, rows, cfg.CROP_LEN,
                mode="train" if n == "train" else "eval", seed=cfg.SEED)
                for n, rows in active.items()}
    out = PROJECT_ROOT / "outputs" / cfg.OUTPUT_NAME
    out.mkdir(parents=True, exist_ok=True)
    for n, rows in active.items():
        save_entries(out / f"{n}_entries.csv", rows)
    manifest = multi.build_protocol_manifest(cfg)
    manifest.update({"repair_version": REPAIR_VERSION,
        "support_k_test": support_k,
        "query_definition": "fixed original test query" if not conformal_query else "reserved test support rows 6-10",
        "k0_global_calibration": "validation subjects only" if support_k == 0 else None,
        "split_fingerprint": split_fingerprint(split_dir)})
    write_json(out / "protocol_manifest.json", manifest)
    return multi.ProtocolLoaders(
        ds_train=datasets["train"],
        train_loader=multi._make_train_loader(datasets["train"], cfg, "regression"),
        val_query_loader=multi._make_eval_loader(datasets["val_query"], cfg),
        val_calib_loader=multi._make_eval_loader(datasets["val_support"], cfg),
        test_query_loader=multi._make_eval_loader(datasets["test_query"], cfg),
        test_calib_loader=multi._make_eval_loader(datasets["test_support"], cfg),
        split_datasets=datasets, manifest=manifest)
