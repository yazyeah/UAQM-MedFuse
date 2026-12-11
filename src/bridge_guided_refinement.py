from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import train_aqm_medfuse_mimic_bp_reg_v10_2_optlong_dualbackbone_bridge_protocol as bridge_script
import train_aqm_medfuse_mimic_bp_reg_v10_2_optlong_stageaware_dualmax_protocol as stage_script
from aqm_bp_shared_v9 import apply_eval_condition, proxy_regression_metrics, regression_to_class_prob_torch


def build_guided_cfg():
    cfg = bridge_script.build_bridge_cfg()
    cfg.OUTPUT_NAME = "mimic_bp_reg_v10_2_dualmax_bridgeguided_refine_proto"
    cfg.PROTOCOL_ID = "v10.2_dualmax_bridgeguided_refine"
    cfg.PROTOCOL_NAME = (
        "v10.2 dualmax bridge-guided refinement protocol "
        "(dualmax corrected regression + robust feature-head classification)"
    )
    cfg.BATCH_SIZE = min(int(cfg.BATCH_SIZE), 4)
    cfg.NUM_WORKERS = 0
    cfg.SUBJECT_AFFINE_MIN_SHOTS = max(int(cfg.SUBJECT_AFFINE_MIN_SHOTS), 3)
    cfg.CALIBRATION_SHRINKAGE = 2.0
    cfg.VAL_CAL_SCORE_BLEND = 0.82

    cfg.HEAD_EPOCHS = 36
    cfg.HEAD_PATIENCE = 8
    cfg.HEAD_BATCH_SIZE = 256
    cfg.HEAD_EVAL_BATCH_SIZE = 1024
    cfg.HEAD_LR = 2.2e-4
    cfg.HEAD_WEIGHT_DECAY = 1.8e-4
    cfg.HEAD_LABEL_SMOOTHING = 0.04
    cfg.HEAD_FOCAL_GAMMA = 1.4
    cfg.HEAD_KD_WEIGHT = 0.10
    cfg.HEAD_ORD_WEIGHT = 0.20
    cfg.HEAD_BP_WEIGHT = 0.035
    cfg.HEAD_DROPOUT = 0.16
    cfg.HEAD_HIDDEN_DIM = 320
    cfg.HEAD_NOISE_STD = 0.05
    cfg.HEAD_MISSING_ECG = 0.25
    cfg.HEAD_MISSING_PPG = 0.15
    cfg.HEAD_BLEND_WEIGHTS = (0.30, 0.50, 0.70, 0.85)
    return cfg


def make_eval_loader(ds_or_loader, cfg):
    if isinstance(ds_or_loader, DataLoader):
        return ds_or_loader
    return DataLoader(
        ds_or_loader,
        batch_size=int(cfg.BATCH_SIZE),
        shuffle=False,
        num_workers=int(cfg.NUM_WORKERS),
        pin_memory=cfg.DEVICE == "cuda",
        persistent_workers=bool(cfg.NUM_WORKERS > 0),
    )


def move_batch(batch: dict, device: str):
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def infer_cls_prefix(metrics: Dict[str, float]) -> str:
    for key in metrics.keys():
        if key.startswith("cls_acc_"):
            return key.replace("cls_acc_", "", 1)
    raise KeyError("No cls_acc_* key found.")


def class_summary(metrics: Dict[str, float], prefix: str) -> Dict[str, float]:
    rare = [
        float(metrics.get(f"cls_f1_{prefix}_Elevated", 0.0)),
        float(metrics.get(f"cls_f1_{prefix}_Stage1", 0.0)),
        float(metrics.get(f"cls_f1_{prefix}_Stage2", 0.0)),
    ]
    return {
        "acc": float(metrics[f"cls_acc_{prefix}"]),
        "macro_f1": float(metrics[f"cls_f1_macro_{prefix}"]),
        "balanced_acc": float(metrics[f"cls_balanced_acc_{prefix}"]),
        "ece": float(metrics.get(f"cls_ece_{prefix}", 0.0)),
        "rare_f1_mean": float(np.mean(rare)),
        "rare_f1_min": float(np.min(rare)),
    }


def classification_candidate_score(metrics: Dict[str, float], prefix: str) -> float:
    return float(
        bridge_script.classification_selection_score(metrics, prefix)
        + 0.20 * float(metrics[f"cls_acc_{prefix}"])
    )


def blend_probabilities(prob_a: np.ndarray, prob_b: np.ndarray, weight_b: float) -> np.ndarray:
    prob = (1.0 - float(weight_b)) * np.asarray(prob_a, dtype=np.float32) + float(weight_b) * np.asarray(prob_b, dtype=np.float32)
    return bridge_script.normalize_prob(prob)


def build_candidate_row(candidate: str, source: str, metrics: Dict[str, float], prefix: str) -> dict:
    return {
        "candidate": candidate,
        "source": source,
        "group": "classification",
        "score": float(classification_candidate_score(metrics, prefix)),
        **class_summary(metrics, prefix),
    }


def _eval_cfg(cfg, device: str):
    eval_cfg = copy.deepcopy(cfg)
    eval_cfg.DEVICE = device
    if device == "cpu":
        eval_cfg.NUM_WORKERS = 0
    return eval_cfg


def extract_feature_bank_pass(model, loader, cfg, drop_modality=None, missing_prob=0.0, noise_std=0.0):
    model.eval()
    feats, seed_probs, y_cls, y_reg = [], [], [], []
    subject_ids, seg_indices = [], []
    for batch_idx, batch in enumerate(loader):
        subject_ids.extend(list(batch["subject_id"]))
        seg_indices.extend([int(x) for x in batch["seg_idx"]])
        batch = move_batch(batch, cfg.DEVICE)
        batch = apply_eval_condition(
            batch,
            cfg,
            drop_modality=drop_modality,
            missing_prob=missing_prob,
            noise_std=noise_std,
            batch_seed=int(cfg.SEED + batch_idx),
        )
        pred_reg, aux = model(
            batch["ppg"],
            batch["ecg"],
            batch["num"],
            batch["ppg_qfeat"],
            batch["ecg_qfeat"],
            batch["num_qfeat"],
            batch["avail"],
        )
        uncertainty = aux["uncertainty_proxy"].unsqueeze(1)
        q_ppg = aux["q_ppg"].unsqueeze(1)
        q_ecg = aux["q_ecg"].unsqueeze(1)
        q_num = aux["q_num"].unsqueeze(1)
        feat = torch.cat(
            [
                aux["z_fused"],
                aux["z_joint"],
                aux["z_cross"],
                pred_reg,
                uncertainty,
                q_ppg,
                q_ecg,
                q_num,
                aux["alpha"],
                aux["credibility"],
                batch["avail"].float(),
            ],
            dim=1,
        )
        feats.append(feat.detach().cpu())
        seed_probs.append(regression_to_class_prob_torch(pred_reg, aux["uncertainty_proxy"], cfg).detach().cpu())
        y_cls.append(batch["y_cls"].detach().cpu())
        y_reg.append(batch["y_reg"].detach().cpu())
    return {
        "x": torch.cat(feats, dim=0).float(),
        "seed_prob": torch.cat(seed_probs, dim=0).float(),
        "y": torch.cat(y_cls, dim=0).long(),
        "y_reg": torch.cat(y_reg, dim=0).float(),
        "subject_ids": subject_ids,
        "seg_indices": np.asarray(seg_indices, dtype=np.int64),
    }


def extract_feature_bank_from_ckpt(ckpt_path: Path, ds_or_loader, cfg, label: str, **kwargs):
    loader = make_eval_loader(ds_or_loader, cfg)
    target_device = cfg.DEVICE if (cfg.DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
    model = None
    try:
        run_cfg = _eval_cfg(cfg, target_device)
        model = bridge_script.load_model_from_ckpt(run_cfg, ckpt_path, device=target_device)
        return extract_feature_bank_pass(model, loader, run_cfg, **kwargs)
    except Exception as exc:
        if target_device == "cuda" and bridge_script.is_cuda_oom(exc):
            print(f"CUDA OOM during {label}; retrying this feature pass on CPU...")
            bridge_script.safe_cuda_cleanup()
            if model is not None:
                del model
                model = None
            run_cfg = _eval_cfg(cfg, "cpu")
            model = bridge_script.load_model_from_ckpt(run_cfg, ckpt_path, device="cpu")
            return extract_feature_bank_pass(model, loader, run_cfg, **kwargs)
        raise
    finally:
        if model is not None:
            del model
        bridge_script.safe_cuda_cleanup()


def concat_feature_banks(banks: List[dict]) -> dict:
    return {
        "x": torch.cat([bank["x"] for bank in banks], dim=0),
        "seed_prob": torch.cat([bank["seed_prob"] for bank in banks], dim=0),
        "y": torch.cat([bank["y"] for bank in banks], dim=0),
        "y_reg": torch.cat([bank["y_reg"] for bank in banks], dim=0),
        "subject_ids": sum([list(bank["subject_ids"]) for bank in banks], []),
        "seg_indices": np.concatenate([bank["seg_indices"] for bank in banks], axis=0),
    }


class BridgeGuidedFeatureHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, n_classes: int, dropout: float):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.cls_head = nn.Sequential(
            nn.Dropout(dropout * 0.75),
            nn.Linear(hidden_dim, n_classes),
        )
        self.ord_head = nn.Sequential(
            nn.Dropout(dropout * 0.50),
            nn.Linear(hidden_dim, n_classes - 1),
        )
        self.bp_head = nn.Sequential(
            nn.Dropout(dropout * 0.50),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor):
        h = self.trunk(x)
        return self.cls_head(h), self.ord_head(h), self.bp_head(h)


def focal_ce_loss(logits: torch.Tensor, target: torch.Tensor, class_weights: torch.Tensor, gamma: float, label_smoothing: float) -> torch.Tensor:
    ce = F.cross_entropy(
        logits,
        target,
        weight=class_weights,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    pt = torch.exp(-ce)
    return (torch.pow(1.0 - pt, float(gamma)) * ce).mean()


def ordinal_targets(y: torch.Tensor, n_classes: int) -> torch.Tensor:
    levels = []
    for cls_idx in range(1, n_classes):
        levels.append((y >= cls_idx).float().unsqueeze(1))
    return torch.cat(levels, dim=1)


def build_train_loader(bank: dict, cfg):
    x = bank["x"]
    y = bank["y"]
    y_reg = bank["y_reg"]
    seed_prob = bank["seed_prob"]
    class_counts = torch.bincount(y, minlength=cfg.N_CLASSES).float().clamp_min(1.0)
    class_w = 1.0 / torch.sqrt(class_counts)
    class_w = class_w / class_w.mean()
    hardness = 1.0 - seed_prob.max(dim=1).values
    tail_bonus = torch.ones_like(hardness)
    tail_bonus = torch.where(y == 1, torch.full_like(tail_bonus, 1.08), tail_bonus)
    tail_bonus = torch.where(y == 2, torch.full_like(tail_bonus, 1.18), tail_bonus)
    tail_bonus = torch.where(y == 3, torch.full_like(tail_bonus, 1.35), tail_bonus)
    sample_w = (class_w[y] * (0.70 + 1.10 * hardness) * tail_bonus).double()
    ds = TensorDataset(x, y, y_reg, seed_prob)
    sampler = WeightedRandomSampler(sample_w, len(sample_w), replacement=True)
    return DataLoader(ds, batch_size=int(cfg.HEAD_BATCH_SIZE), sampler=sampler)


def build_plain_loader(bank: dict, batch_size: int):
    ds = TensorDataset(bank["x"], bank["y"], bank["y_reg"], bank["seed_prob"])
    return DataLoader(ds, batch_size=int(batch_size), shuffle=False)


def prepare_bank_state(train_bank: dict):
    x_mu = train_bank["x"].mean(dim=0, keepdim=True)
    x_sigma = train_bank["x"].std(dim=0, keepdim=True).clamp_min(1e-6)
    reg_mu = train_bank["y_reg"].mean(dim=0, keepdim=True)
    reg_sigma = train_bank["y_reg"].std(dim=0, keepdim=True).clamp_min(1e-6)
    return {
        "x_mu": x_mu,
        "x_sigma": x_sigma,
        "reg_mu": reg_mu,
        "reg_sigma": reg_sigma,
    }


def normalize_bank(bank: dict, state: dict) -> dict:
    return {
        **bank,
        "x": ((bank["x"] - state["x_mu"]) / state["x_sigma"]).float(),
        "y_reg_norm": ((bank["y_reg"] - state["reg_mu"]) / state["reg_sigma"]).float(),
    }


def state_tensor_to_device(tensor: torch.Tensor, device: str) -> torch.Tensor:
    return tensor.to(device) if torch.is_tensor(tensor) else torch.as_tensor(tensor, device=device)


def apply_policy(prob: np.ndarray, gamma: float, class_weights: Tuple[float, float, float, float]) -> np.ndarray:
    prob = np.clip(np.asarray(prob, dtype=np.float32), 1e-8, None)
    prob = np.power(prob, float(gamma), dtype=np.float32)
    prob = prob * np.asarray(class_weights, dtype=np.float32).reshape(1, -1)
    prob = prob / np.clip(prob.sum(axis=1, keepdims=True), 1e-8, None)
    return prob.astype(np.float32)


def evaluate_head(model: nn.Module, bank: dict, state: dict, cfg, prefix: str, temperature: float = 1.0, policy_row: dict | None = None):
    loader = build_plain_loader(bank, cfg.HEAD_EVAL_BATCH_SIZE)
    model.eval()
    prob_parts, bp_parts = [], []
    with torch.no_grad():
        for xb, _, _, _ in loader:
            xb = xb.to(cfg.DEVICE)
            logits, _, bp_proxy = model(xb)
            prob = torch.softmax(logits / float(temperature), dim=1)
            bp_pred = bp_proxy * state_tensor_to_device(state["reg_sigma"], cfg.DEVICE) + state_tensor_to_device(state["reg_mu"], cfg.DEVICE)
            prob_parts.append(prob.cpu().numpy())
            bp_parts.append(bp_pred.cpu().numpy())
    prob = np.concatenate(prob_parts, axis=0)
    if policy_row is not None:
        prob = apply_policy(
            prob,
            policy_row["gamma"],
            (
                policy_row["w_normal"],
                policy_row["w_elevated"],
                policy_row["w_stage1"],
                policy_row["w_stage2"],
            ),
        )
    pred = prob.argmax(axis=1).astype(np.int64)
    bp_proxy = np.concatenate(bp_parts, axis=0)
    metrics = stage_script.risk_classification_metrics(bank["y"].numpy(), pred, prob, cfg, prefix=prefix)
    reg_proxy_metrics = proxy_regression_metrics(bank["y_reg"].numpy(), bp_proxy, prefix=prefix)
    return prob, pred, metrics, reg_proxy_metrics


def search_temperature(model: nn.Module, calib_bank: dict, cfg):
    rows = []
    best_t = 1.0
    best_nll = float("inf")
    loader = build_plain_loader(calib_bank, cfg.HEAD_EVAL_BATCH_SIZE)
    y_all = calib_bank["y"]
    logits_parts = []
    model.eval()
    with torch.no_grad():
        for xb, _, _, _ in loader:
            xb = xb.to(cfg.DEVICE)
            logits, _, _ = model(xb)
            logits_parts.append(logits.cpu())
    logits_full = torch.cat(logits_parts, dim=0)
    for temperature in np.linspace(0.80, 1.80, 26):
        nll = F.cross_entropy(logits_full / float(temperature), y_all, reduction="mean").item()
        rows.append({"temperature": float(temperature), "nll": float(nll)})
        if nll < best_nll:
            best_nll = float(nll)
            best_t = float(temperature)
    return best_t, rows


def search_policy(prob: np.ndarray, y_true: np.ndarray, cfg):
    rows = []
    best_row = None
    gamma_grid = [0.90, 1.00, 1.10, 1.20, 1.30]
    w_elevated_grid = [1.00, 1.10, 1.25, 1.40]
    w_stage1_grid = [1.00, 1.15, 1.30, 1.50]
    w_stage2_grid = [1.00, 1.20, 1.40, 1.60]
    for gamma in gamma_grid:
        for w_elevated in w_elevated_grid:
            for w_stage1 in w_stage1_grid:
                for w_stage2 in w_stage2_grid:
                    adj_prob = apply_policy(prob, gamma, (1.0, w_elevated, w_stage1, w_stage2))
                    pred = adj_prob.argmax(axis=1).astype(np.int64)
                    metrics = stage_script.risk_classification_metrics(y_true, pred, adj_prob, cfg, prefix="guided_calib")
                    score = classification_candidate_score(metrics, "guided_calib")
                    row = {
                        "gamma": float(gamma),
                        "w_normal": 1.0,
                        "w_elevated": float(w_elevated),
                        "w_stage1": float(w_stage1),
                        "w_stage2": float(w_stage2),
                        "score": float(score),
                        **metrics,
                    }
                    rows.append(row)
                    if best_row is None or row["score"] > best_row["score"]:
                        best_row = row
    assert best_row is not None
    rows.sort(key=lambda row: row["score"], reverse=True)
    return best_row, rows


def run_guided_head(train_bank: dict, val_bank: dict, val_noise_bank: dict, val_ecg_bank: dict, cfg):
    state = prepare_bank_state(train_bank)
    train_bank = normalize_bank(train_bank, state)
    val_bank = normalize_bank(val_bank, state)
    val_noise_bank = normalize_bank(val_noise_bank, state)
    val_ecg_bank = normalize_bank(val_ecg_bank, state)

    train_loader = build_train_loader(train_bank, cfg)
    class_counts = torch.bincount(train_bank["y"], minlength=cfg.N_CLASSES).float().clamp_min(1.0)
    class_weights = (1.0 / torch.sqrt(class_counts)).to(cfg.DEVICE)
    class_weights = class_weights / class_weights.mean()

    ord_target_train = ordinal_targets(train_bank["y"], cfg.N_CLASSES)
    pos_count = ord_target_train.sum(dim=0).clamp_min(1.0)
    neg_count = (ord_target_train.shape[0] - pos_count).clamp_min(1.0)
    ord_pos_weight = (neg_count / pos_count).to(cfg.DEVICE)

    model = BridgeGuidedFeatureHead(
        int(train_bank["x"].shape[1]),
        int(cfg.HEAD_HIDDEN_DIM),
        int(cfg.N_CLASSES),
        float(cfg.HEAD_DROPOUT),
    ).to(cfg.DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.HEAD_LR),
        weight_decay=float(cfg.HEAD_WEIGHT_DECAY),
    )

    best_state = None
    best_score = float("-inf")
    best_metrics = None
    patience = 0
    epoch_rows = []
    x_mu = state_tensor_to_device(state["x_mu"], cfg.DEVICE)
    x_sigma = state_tensor_to_device(state["x_sigma"], cfg.DEVICE)

    for epoch in range(1, int(cfg.HEAD_EPOCHS) + 1):
        model.train()
        losses = []
        for xb, yb, y_reg_b, seed_prob_b in train_loader:
            xb = xb.to(cfg.DEVICE)
            yb = yb.to(cfg.DEVICE)
            y_reg_b = y_reg_b.to(cfg.DEVICE)
            seed_prob_b = seed_prob_b.to(cfg.DEVICE)
            x_norm = (xb - x_mu) / x_sigma

            optimizer.zero_grad()
            logits, ord_logits, bp_proxy = model(x_norm)
            loss_cls = focal_ce_loss(
                logits,
                yb,
                class_weights,
                gamma=float(cfg.HEAD_FOCAL_GAMMA),
                label_smoothing=float(cfg.HEAD_LABEL_SMOOTHING),
            )
            loss_kd = F.kl_div(
                F.log_softmax(logits / 1.25, dim=1),
                seed_prob_b,
                reduction="batchmean",
            )
            ord_target = ordinal_targets(yb, cfg.N_CLASSES).to(cfg.DEVICE)
            loss_ord = F.binary_cross_entropy_with_logits(ord_logits, ord_target, pos_weight=ord_pos_weight)
            y_reg_norm = (y_reg_b - state_tensor_to_device(state["reg_mu"], cfg.DEVICE)) / state_tensor_to_device(state["reg_sigma"], cfg.DEVICE)
            loss_bp = F.smooth_l1_loss(bp_proxy, y_reg_norm)
            loss = (
                loss_cls
                + float(cfg.HEAD_KD_WEIGHT) * loss_kd
                + float(cfg.HEAD_ORD_WEIGHT) * loss_ord
                + float(cfg.HEAD_BP_WEIGHT) * loss_bp
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            optimizer.step()
            losses.append(float(loss.item()))

        _, _, clean_metrics, _ = evaluate_head(model, val_bank, state, cfg, prefix="guided_val")
        _, _, noise_metrics, _ = evaluate_head(model, val_noise_bank, state, cfg, prefix="guided_noise")
        _, _, ecg_metrics, _ = evaluate_head(model, val_ecg_bank, state, cfg, prefix="guided_missing_ecg")
        score = float(
            classification_candidate_score(clean_metrics, "guided_val")
            + 0.06 * float(noise_metrics["cls_f1_macro_guided_noise"])
            + 0.08 * float(ecg_metrics["cls_f1_macro_guided_missing_ecg"])
        )
        epoch_row = {
            "epoch": int(epoch),
            "train_loss": float(np.mean(losses)) if losses else float("nan"),
            "score": float(score),
            **clean_metrics,
            **noise_metrics,
            **ecg_metrics,
        }
        epoch_rows.append(epoch_row)
        print(
            f"[Head Epoch {epoch:03d}] "
            f"train_loss={epoch_row['train_loss']:.4f} | "
            f"val_acc={clean_metrics['cls_acc_guided_val']:.3f} | "
            f"val_f1={clean_metrics['cls_f1_macro_guided_val']:.3f} | "
            f"noise_f1={noise_metrics['cls_f1_macro_guided_noise']:.3f} | "
            f"ecgmiss_f1={ecg_metrics['cls_f1_macro_guided_missing_ecg']:.3f} | "
            f"score={score:.4f}"
        )
        if score > best_score:
            best_score = float(score)
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {
                "clean": clean_metrics,
                "noise": noise_metrics,
                "ecg": ecg_metrics,
            }
            patience = 0
        else:
            patience += 1
            if patience >= int(cfg.HEAD_PATIENCE):
                break

    assert best_state is not None and best_metrics is not None
    model.load_state_dict(best_state)
    return model, state, best_metrics, epoch_rows


def print_candidate_table(title: str, rows: List[dict]):
    print(title)
    for rank, row in enumerate(rows, start=1):
        if rank > 6:
            break
        print(
            f"  {rank}. {row['candidate']} | score={row['score']:.4f} | "
            f"acc={row.get('acc', float('nan')):.4f} | "
            f"macro_f1={row.get('macro_f1', float('nan')):.4f} | "
            f"balanced_acc={row.get('balanced_acc', float('nan')):.4f}"
        )


def build_selected_classification_prob(candidate: str, dualmax_hybrid_prob: np.ndarray, guided_prob: np.ndarray) -> np.ndarray:
    if candidate == "dualmax_hybrid":
        return bridge_script.normalize_prob(dualmax_hybrid_prob)
    if candidate == "guided_head":
        return bridge_script.normalize_prob(guided_prob)
    if candidate.startswith("guided_blend_dual"):
        weight_dual = float(candidate.replace("guided_blend_dual", "")) / 100.0
        return blend_probabilities(guided_prob, dualmax_hybrid_prob, weight_dual)
    raise ValueError(f"Unsupported selected classification candidate: {candidate}")


def build_noise_or_missing_row(reg_out: dict, cls_prob: np.ndarray, cfg, prefix: str, key_name: str, key_value: float) -> dict:
    y_true = np.asarray(reg_out["y_true_cls"], dtype=np.int64)
    cls_pred = np.asarray(cls_prob, dtype=np.float32).argmax(axis=1).astype(np.int64)
    cls_metrics = stage_script.risk_classification_metrics(y_true, cls_pred, cls_prob, cfg, prefix=prefix)
    return {
        key_name: float(key_value),
        **reg_out["metrics_reg"],
        **stage_script.hybrid_metrics_for_compat(cls_metrics, prefix),
        **reg_out["uncertainty_metrics"],
    }


def main():
    cfg = build_guided_cfg()
    stage_script.seed_everything(cfg.SEED)
    ckpt_path = bridge_script.pick_dualmax_best_checkpoint(cfg)
    cfg.INIT_CKPT_PATH = str(ckpt_path)

    out_root, fig_dir, art_dir, tbl_dir = stage_script.ensure_out_dirs(cfg)
    loaders = stage_script.build_protocol_loaders(cfg, task="regression")
    stage_script.save_json(out_root / "protocol_manifest.json", loaders.manifest)

    print(f"Using device: {cfg.DEVICE}")
    print(f"Protocol rank: {cfg.PROTOCOL_STRICTNESS_RANK}")
    print(f"Split protocol: {cfg.SPLIT_PROTOCOL}")
    print(f"Protocol name: {cfg.PROTOCOL_NAME}")
    print(f"Dualmax best checkpoint: {ckpt_path}")

    print("Collecting dualmax baseline bundle...")
    dual_bundle = bridge_script.collect_bundle(ckpt_path, loaders, cfg, cfg.SEED, "dualmax")
    best_policy = dual_bundle["val_bundle"]["policy"]
    print(
        "dualmax best stage-aware policy: "
        f"reg_source={best_policy['reg_source']} | "
        f"blend={best_policy['meta_blend_weight']:.3f} | "
        f"gamma={best_policy['gamma']:.3f} | "
        f"shift={best_policy['shift_scale']:.3f} | "
        f"score={best_policy['score']:.4f}"
    )

    print("Extracting clean and robustness-augmented feature banks...")
    train_clean_bank = extract_feature_bank_from_ckpt(ckpt_path, loaders.ds_train, cfg, "train_clean")
    train_noise_bank = extract_feature_bank_from_ckpt(
        ckpt_path, loaders.ds_train, cfg, "train_noise", noise_std=float(cfg.HEAD_NOISE_STD)
    )
    train_ecg_bank = extract_feature_bank_from_ckpt(
        ckpt_path, loaders.ds_train, cfg, "train_missing_ecg", drop_modality="ecg", missing_prob=float(cfg.HEAD_MISSING_ECG)
    )
    train_bank = concat_feature_banks([train_clean_bank, train_noise_bank, train_ecg_bank])

    val_clean_bank = extract_feature_bank_from_ckpt(ckpt_path, loaders.val_query_loader, cfg, "val_clean")
    val_noise_bank = extract_feature_bank_from_ckpt(
        ckpt_path, loaders.val_query_loader, cfg, "val_noise", noise_std=float(cfg.HEAD_NOISE_STD)
    )
    val_ecg_bank = extract_feature_bank_from_ckpt(
        ckpt_path, loaders.val_query_loader, cfg, "val_missing_ecg", drop_modality="ecg", missing_prob=float(cfg.HEAD_MISSING_ECG)
    )
    calib_clean_bank = extract_feature_bank_from_ckpt(ckpt_path, loaders.val_calib_loader, cfg, "calib_clean")
    test_clean_bank = extract_feature_bank_from_ckpt(ckpt_path, loaders.test_query_loader, cfg, "test_clean")

    print("Training bridge-guided feature head...")
    head_model, head_state, best_head_metrics, head_epoch_rows = run_guided_head(
        train_bank,
        val_clean_bank,
        val_noise_bank,
        val_ecg_bank,
        cfg,
    )
    torch.save(
        {
            "model_state": head_model.state_dict(),
            "state": {
                "x_mu": head_state["x_mu"],
                "x_sigma": head_state["x_sigma"],
                "reg_mu": head_state["reg_mu"],
                "reg_sigma": head_state["reg_sigma"],
            },
        },
        out_root / "feature_head_best.pt",
    )

    calib_clean_bank_norm = normalize_bank(calib_clean_bank, head_state)
    val_clean_bank_norm = normalize_bank(val_clean_bank, head_state)
    test_clean_bank_norm = normalize_bank(test_clean_bank, head_state)

    temperature, temperature_rows = search_temperature(head_model, calib_clean_bank_norm, cfg)
    base_calib_prob, _, _, _ = evaluate_head(
        head_model,
        calib_clean_bank_norm,
        head_state,
        cfg,
        prefix="guided_calib_base",
        temperature=temperature,
    )
    best_policy_row, policy_rows = search_policy(base_calib_prob, calib_clean_bank_norm["y"].numpy(), cfg)

    guided_val_prob, guided_val_pred, guided_val_metrics, _ = evaluate_head(
        head_model,
        val_clean_bank_norm,
        head_state,
        cfg,
        prefix="guided_val",
        temperature=temperature,
        policy_row=best_policy_row,
    )
    guided_test_prob, guided_test_pred, guided_test_metrics, _ = evaluate_head(
        head_model,
        test_clean_bank_norm,
        head_state,
        cfg,
        prefix="guided_test",
        temperature=temperature,
        policy_row=best_policy_row,
    )

    dual_val_prefix = infer_cls_prefix(dual_bundle["val_bundle"]["hybrid_metrics"])
    dual_test_prefix = infer_cls_prefix(dual_bundle["test_bundle"]["hybrid_metrics"])
    dualmax_hybrid_val_metrics = dual_bundle["val_bundle"]["hybrid_metrics"]
    dualmax_hybrid_test_metrics = dual_bundle["test_bundle"]["hybrid_metrics"]

    classification_candidates = [
        build_candidate_row("dualmax_hybrid", "dualmax", dualmax_hybrid_val_metrics, dual_val_prefix),
        build_candidate_row("guided_head", "guided_head", guided_val_metrics, "guided_val"),
    ]
    for weight in cfg.HEAD_BLEND_WEIGHTS:
        name = f"guided_blend_dual{int(round(100.0 * float(weight)))}"
        blend_val_prob = blend_probabilities(guided_val_prob, dual_bundle["val_bundle"]["hybrid_prob"], float(weight))
        blend_val_pred = blend_val_prob.argmax(axis=1).astype(np.int64)
        blend_val_metrics = stage_script.risk_classification_metrics(
            val_clean_bank_norm["y"].numpy(),
            blend_val_pred,
            blend_val_prob,
            cfg,
            prefix="guided_blend_val",
        )
        classification_candidates.append(build_candidate_row(name, "blend", blend_val_metrics, "guided_blend_val"))
    classification_candidates.sort(key=lambda row: row["score"], reverse=True)

    regression_candidates = []
    for candidate_name, reg_out, calib_out in [
        ("dualmax_corrected", dual_bundle["val_bundle"]["query_corr"], dual_bundle["val_bundle"]["calib_corr"]),
        ("dualmax_stageaware", dual_bundle["val_bundle"]["stageaware"], dual_bundle["val_bundle"]["calib_stageaware"]),
    ]:
        conformal = stage_script.summarize_conformal_tradeoff(calib_out, reg_out, cfg)
        regression_candidates.append(
            {
                "candidate": candidate_name,
                "source": "dualmax",
                "group": "regression",
                "score": float(bridge_script.regression_selection_score(reg_out["metrics_reg"], conformal)),
                **reg_out["metrics_reg"],
                **conformal,
            }
        )
    regression_candidates.sort(key=lambda row: row["score"])

    print_candidate_table("Validation regression candidates (lower is better):", regression_candidates)
    print_candidate_table("Validation classification candidates (higher is better):", classification_candidates)

    selected_reg_row = regression_candidates[0]
    selected_cls_row = classification_candidates[0]
    print(
        "Selected guided strategy: "
        f"reg={selected_reg_row['candidate']} (score={selected_reg_row['score']:.4f}) | "
        f"cls={selected_cls_row['candidate']} (score={selected_cls_row['score']:.4f})"
    )

    if selected_reg_row["candidate"] == "dualmax_stageaware":
        selected_reg = dual_bundle["test_bundle"]["stageaware"]
        selected_calib = dual_bundle["test_bundle"]["calib_stageaware"]
    else:
        selected_reg = dual_bundle["test_bundle"]["query_corr"]
        selected_calib = dual_bundle["test_bundle"]["calib_corr"]

    selected_cls_prob = build_selected_classification_prob(
        selected_cls_row["candidate"],
        dual_bundle["test_bundle"]["hybrid_prob"],
        guided_test_prob,
    )
    selected_cls_pred = selected_cls_prob.argmax(axis=1).astype(np.int64)
    selected_cls_metrics = stage_script.risk_classification_metrics(
        np.asarray(selected_reg["y_true_cls"], dtype=np.int64),
        selected_cls_pred,
        selected_cls_prob,
        cfg,
        prefix="selected_final",
    )

    dualmax_hybrid_test_prob = np.asarray(dual_bundle["test_bundle"]["hybrid_prob"], dtype=np.float32)
    dualmax_hybrid_test_pred = np.asarray(dual_bundle["test_bundle"]["hybrid_pred"], dtype=np.int64)

    low, high, conformal_default = stage_script.conformal_from_outputs(
        selected_calib,
        selected_reg,
        alpha=cfg.CONFORMAL_ALPHA,
    )
    conformal_rows = []
    for alpha in cfg.CONFORMAL_ALPHAS:
        _, _, met = stage_script.conformal_from_outputs(selected_calib, selected_reg, alpha=alpha)
        conformal_rows.append({"alpha": alpha, **met})

    cond_rows = stage_script.build_conditional_coverage_table(
        selected_reg["y_true_reg"],
        low,
        high,
        selected_reg["quality"],
        cfg,
    )
    calib_curve_rows = stage_script.build_calibration_curve_table(
        np.asarray(selected_reg["y_true_cls"], dtype=np.int64),
        selected_cls_prob,
        n_bins=cfg.ECE_BINS,
    )
    dualmax_curve_rows = stage_script.build_calibration_curve_table(
        np.asarray(dual_bundle["test_bundle"]["query_corr"]["y_true_cls"], dtype=np.int64),
        dualmax_hybrid_test_prob,
        n_bins=cfg.ECE_BINS,
    )
    guided_curve_rows = stage_script.build_calibration_curve_table(
        test_clean_bank_norm["y"].numpy(),
        guided_test_prob,
        n_bins=cfg.ECE_BINS,
    )
    bp_range_rows = stage_script.build_bp_range_table(selected_reg["y_true_reg"], selected_reg["y_pred_reg"])
    bp_range_rows_raw = stage_script.build_bp_range_table(
        dual_bundle["test_raw_query"]["y_true_reg"],
        dual_bundle["test_raw_query"]["y_pred_reg"],
    )
    subject_rows = stage_script.build_subjectwise_error_table(
        selected_reg["y_true_reg"],
        selected_reg["y_pred_reg"],
        selected_reg["subject_ids"],
    )
    subject_rows_raw = stage_script.build_subjectwise_error_table(
        dual_bundle["test_raw_query"]["y_true_reg"],
        dual_bundle["test_raw_query"]["y_pred_reg"],
        dual_bundle["test_raw_query"]["subject_ids"],
    )
    subject_gain_rows = stage_script.build_subject_gain_table(dual_bundle["test_raw_query"], selected_reg)
    error_cdf_rows = stage_script.build_error_cdf_rows(selected_reg["y_true_reg"], selected_reg["y_pred_reg"])
    split_dist_rows = stage_script.build_split_distribution_rows(loaders.split_datasets, cfg)

    print("Running guided noise robustness sweep...")
    noise_rows = []
    for noise_std in cfg.NOISE_STDS:
        noise_raw = bridge_script.collect_outputs_bridge(
            ckpt_path,
            loaders.test_query_loader,
            cfg,
            f"guided_noise_{str(noise_std).replace('.', '_')}",
            noise_std=float(noise_std),
        )
        noise_eval = stage_script.apply_stageaware_stack(
            noise_raw,
            dual_bundle["test_bundle"]["calib_state"],
            dual_bundle["test_bundle"]["reg_models"],
            dual_bundle["test_bundle"]["clf_models"],
            dual_bundle["test_bundle"]["centroids"],
            dual_bundle["test_bundle"]["policy"],
            cfg,
            prefix=f"guided_noise_{str(noise_std).replace('.', '_')}",
        )
        noise_reg = noise_eval["stageaware"] if selected_reg_row["candidate"] == "dualmax_stageaware" else noise_eval["query_corr"]
        noise_bank = normalize_bank(
            extract_feature_bank_from_ckpt(
                ckpt_path,
                loaders.test_query_loader,
                cfg,
                f"guided_noise_bank_{str(noise_std).replace('.', '_')}",
                noise_std=float(noise_std),
            ),
            head_state,
        )
        noise_guided_prob, _, _, _ = evaluate_head(
            head_model,
            noise_bank,
            head_state,
            cfg,
            prefix=f"guided_noise_head_{str(noise_std).replace('.', '_')}",
            temperature=temperature,
            policy_row=best_policy_row,
        )
        noise_selected_prob = build_selected_classification_prob(
            selected_cls_row["candidate"],
            noise_eval["hybrid_prob"],
            noise_guided_prob,
        )
        noise_rows.append(
            build_noise_or_missing_row(
                noise_reg,
                noise_selected_prob,
                cfg,
                prefix=f"guided_noise_{str(noise_std).replace('.', '_')}",
                key_name="noise_std",
                key_value=float(noise_std),
            )
        )

    print("Running guided missing-modality sweep...")
    missing_rows = []
    for missing_prob in cfg.MISSING_PROBS:
        ppg_raw = bridge_script.collect_outputs_bridge(
            ckpt_path,
            loaders.test_query_loader,
            cfg,
            f"guided_ppg_missing_{str(missing_prob).replace('.', '_')}",
            drop_modality="ppg",
            missing_prob=float(missing_prob),
        )
        ecg_raw = bridge_script.collect_outputs_bridge(
            ckpt_path,
            loaders.test_query_loader,
            cfg,
            f"guided_ecg_missing_{str(missing_prob).replace('.', '_')}",
            drop_modality="ecg",
            missing_prob=float(missing_prob),
        )
        ppg_eval = stage_script.apply_stageaware_stack(
            ppg_raw,
            dual_bundle["test_bundle"]["calib_state"],
            dual_bundle["test_bundle"]["reg_models"],
            dual_bundle["test_bundle"]["clf_models"],
            dual_bundle["test_bundle"]["centroids"],
            dual_bundle["test_bundle"]["policy"],
            cfg,
            prefix=f"guided_ppg_missing_{str(missing_prob).replace('.', '_')}",
        )
        ecg_eval = stage_script.apply_stageaware_stack(
            ecg_raw,
            dual_bundle["test_bundle"]["calib_state"],
            dual_bundle["test_bundle"]["reg_models"],
            dual_bundle["test_bundle"]["clf_models"],
            dual_bundle["test_bundle"]["centroids"],
            dual_bundle["test_bundle"]["policy"],
            cfg,
            prefix=f"guided_ecg_missing_{str(missing_prob).replace('.', '_')}",
        )
        ppg_reg = ppg_eval["stageaware"] if selected_reg_row["candidate"] == "dualmax_stageaware" else ppg_eval["query_corr"]
        ecg_reg = ecg_eval["stageaware"] if selected_reg_row["candidate"] == "dualmax_stageaware" else ecg_eval["query_corr"]
        ppg_bank = normalize_bank(
            extract_feature_bank_from_ckpt(
                ckpt_path,
                loaders.test_query_loader,
                cfg,
                f"guided_ppg_bank_{str(missing_prob).replace('.', '_')}",
                drop_modality="ppg",
                missing_prob=float(missing_prob),
            ),
            head_state,
        )
        ecg_bank = normalize_bank(
            extract_feature_bank_from_ckpt(
                ckpt_path,
                loaders.test_query_loader,
                cfg,
                f"guided_ecg_bank_{str(missing_prob).replace('.', '_')}",
                drop_modality="ecg",
                missing_prob=float(missing_prob),
            ),
            head_state,
        )
        ppg_guided_prob, _, _, _ = evaluate_head(
            head_model,
            ppg_bank,
            head_state,
            cfg,
            prefix=f"guided_ppg_head_{str(missing_prob).replace('.', '_')}",
            temperature=temperature,
            policy_row=best_policy_row,
        )
        ecg_guided_prob, _, _, _ = evaluate_head(
            head_model,
            ecg_bank,
            head_state,
            cfg,
            prefix=f"guided_ecg_head_{str(missing_prob).replace('.', '_')}",
            temperature=temperature,
            policy_row=best_policy_row,
        )
        ppg_selected_prob = build_selected_classification_prob(selected_cls_row["candidate"], ppg_eval["hybrid_prob"], ppg_guided_prob)
        ecg_selected_prob = build_selected_classification_prob(selected_cls_row["candidate"], ecg_eval["hybrid_prob"], ecg_guided_prob)
        ppg_metrics = stage_script.risk_classification_metrics(
            np.asarray(ppg_reg["y_true_cls"], dtype=np.int64),
            ppg_selected_prob.argmax(axis=1).astype(np.int64),
            ppg_selected_prob,
            cfg,
            prefix=f"guided_ppg_missing_{str(missing_prob).replace('.', '_')}",
        )
        ecg_metrics = stage_script.risk_classification_metrics(
            np.asarray(ecg_reg["y_true_cls"], dtype=np.int64),
            ecg_selected_prob.argmax(axis=1).astype(np.int64),
            ecg_selected_prob,
            cfg,
            prefix=f"guided_ecg_missing_{str(missing_prob).replace('.', '_')}",
        )
        missing_rows.append(
            {
                "missing_prob": float(missing_prob),
                "ppg_missing_mae_sbp": float(ppg_reg["metrics_reg"]["mae_sbp"]),
                "ppg_missing_mae_dbp": float(ppg_reg["metrics_reg"]["mae_dbp"]),
                "ppg_missing_cls_f1_macro_from_reg": float(ppg_metrics[f"cls_f1_macro_guided_ppg_missing_{str(missing_prob).replace('.', '_')}"]),
                "ecg_missing_mae_sbp": float(ecg_reg["metrics_reg"]["mae_sbp"]),
                "ecg_missing_mae_dbp": float(ecg_reg["metrics_reg"]["mae_dbp"]),
                "ecg_missing_cls_f1_macro_from_reg": float(ecg_metrics[f"cls_f1_macro_guided_ecg_missing_{str(missing_prob).replace('.', '_')}"]),
            }
        )

    print("Running guided few-shot sweep...")
    few_shot_rows = []
    for shot in sorted(set(int(x) for x in cfg.FEW_SHOT_SWEEP)):
        shot_prefix = f"guided_shot{shot}"
        if shot <= 0 or not cfg.USE_SUBJECT_CALIBRATION:
            shot_reg = selected_reg
            shot_cls_prob = selected_cls_prob
            shot_cls_metrics = selected_cls_metrics
            n_rows_used = 0
        else:
            shot_bundle = stage_script.fit_stageaware_bundle(
                dual_bundle["test_raw_calib"],
                dual_bundle["test_raw_query"],
                cfg,
                seed=cfg.SEED + 101 * shot,
                prefix=shot_prefix,
                policy=dual_bundle["val_bundle"]["policy"],
                tune_policy=False,
                n_shots=shot,
            )
            shot_reg = shot_bundle["stageaware"] if selected_reg_row["candidate"] == "dualmax_stageaware" else shot_bundle["query_corr"]
            shot_cls_prob = build_selected_classification_prob(
                selected_cls_row["candidate"],
                shot_bundle["hybrid_prob"],
                guided_test_prob,
            )
            shot_cls_pred = shot_cls_prob.argmax(axis=1).astype(np.int64)
            shot_cls_metrics = stage_script.risk_classification_metrics(
                np.asarray(shot_reg["y_true_cls"], dtype=np.int64),
                shot_cls_pred,
                shot_cls_prob,
                cfg,
                prefix=shot_prefix,
            )
            n_rows_used = int(shot_bundle["n_rows_used"])
        few_shot_rows.append(
            {
                "n_shots": int(shot),
                **shot_reg["metrics_reg"],
                **bridge_script.hybrid_metrics_for_compat_auto(shot_cls_metrics),
                **shot_reg["uncertainty_metrics"],
                "calibration_enabled": bool(shot > 0 and cfg.USE_SUBJECT_CALIBRATION),
                "n_rows_used": int(n_rows_used),
            }
        )

    print("Measuring runtime profiles...")
    runtime = bridge_script.measure_runtime_bridge(ckpt_path, next(iter(loaders.test_query_loader)), cfg, "dualmax_refine")

    paper_metrics_raw = stage_script.build_paper_metrics(dual_bundle["test_raw_query"]["metrics_reg"])
    paper_metrics_corrected = stage_script.build_paper_metrics(dual_bundle["test_bundle"]["query_corr"]["metrics_reg"])
    paper_metrics_stageaware = stage_script.build_paper_metrics(dual_bundle["test_bundle"]["stageaware"]["metrics_reg"])
    paper_metrics_selected = stage_script.build_paper_metrics(selected_reg["metrics_reg"])
    paper_metrics_guided_head = stage_script.build_paper_metrics(selected_reg["metrics_reg"])

    selected_compat = stage_script.hybrid_metrics_for_compat(selected_cls_metrics, "selected_final")
    dualmax_hybrid_compat = stage_script.hybrid_metrics_for_compat(dualmax_hybrid_test_metrics, dual_test_prefix)
    guided_test_compat = stage_script.hybrid_metrics_for_compat(guided_test_metrics, "guided_test")

    variant_rows = [
        {
            "branch": "dualmax",
            "variant": "raw",
            **dual_bundle["test_raw_query"]["metrics_reg"],
            **dual_bundle["test_raw_query"]["metrics_cls_from_reg"],
        },
        {
            "branch": "dualmax",
            "variant": "corrected",
            **dual_bundle["test_bundle"]["query_corr"]["metrics_reg"],
            **dual_bundle["test_bundle"]["query_corr"]["metrics_cls_from_reg"],
            **stage_script.summarize_conformal_tradeoff(
                dual_bundle["test_bundle"]["calib_corr"],
                dual_bundle["test_bundle"]["query_corr"],
                cfg,
            ),
        },
        {
            "branch": "dualmax",
            "variant": "stageaware",
            **dual_bundle["test_bundle"]["stageaware"]["metrics_reg"],
            **dualmax_hybrid_compat,
            **stage_script.summarize_conformal_tradeoff(
                dual_bundle["test_bundle"]["calib_stageaware"],
                dual_bundle["test_bundle"]["stageaware"],
                cfg,
            ),
        },
        {
            "branch": "dualmax",
            "variant": "guided_head",
            **selected_reg["metrics_reg"],
            **guided_test_compat,
            **{f"conformal_{k}": v for k, v in conformal_default.items()},
        },
        {
            "branch": "dualmax",
            "variant": "selected",
            **selected_reg["metrics_reg"],
            **selected_compat,
            **{f"conformal_{k}": v for k, v in conformal_default.items()},
        },
    ]

    selection_strategy = {
        "regression_candidate": selected_reg_row["candidate"],
        "classification_candidate": selected_cls_row["candidate"],
        "regression_score": float(selected_reg_row["score"]),
        "classification_score": float(selected_cls_row["score"]),
        "top_regression_candidates": regression_candidates[:6],
        "top_classification_candidates": classification_candidates[:6],
        "temperature": float(temperature),
        "decision_policy": best_policy_row,
    }

    final_results = {
        "device": cfg.DEVICE,
        "protocol_id": cfg.PROTOCOL_ID,
        "protocol_rank": int(cfg.PROTOCOL_STRICTNESS_RANK),
        "split_protocol": cfg.SPLIT_PROTOCOL,
        "protocol_manifest": loaders.manifest,
        "checkpoint_dualmax": str(ckpt_path),
        "selection_strategy": selection_strategy,
        "runtime": runtime,
        "head_training_best_metrics": best_head_metrics,
        "paper_metrics_raw": paper_metrics_raw,
        "paper_metrics": paper_metrics_selected,
        "paper_metrics_guided_head": paper_metrics_guided_head,
        "paper_metrics_reg_corrected": paper_metrics_corrected,
        "paper_metrics_reg_stageaware": paper_metrics_stageaware,
        "paper_metrics_selected": paper_metrics_selected,
        "test_dualmax_raw": {
            **dual_bundle["test_raw_query"]["metrics_reg"],
            **dual_bundle["test_raw_query"]["metrics_cls_from_reg"],
            **dual_bundle["test_raw_query"]["uncertainty_metrics"],
        },
        "test_dualmax_corrected": {
            **dual_bundle["test_bundle"]["query_corr"]["metrics_reg"],
            **dual_bundle["test_bundle"]["query_corr"]["metrics_cls_from_reg"],
            **dual_bundle["test_bundle"]["query_corr"]["uncertainty_metrics"],
        },
        "test_dualmax_stageaware": {
            **dual_bundle["test_bundle"]["stageaware"]["metrics_reg"],
            **dualmax_hybrid_compat,
            **dual_bundle["test_bundle"]["stageaware"]["uncertainty_metrics"],
        },
        "test_guided_head": {
            **selected_reg["metrics_reg"],
            **guided_test_compat,
            **selected_reg["uncertainty_metrics"],
        },
        "test_selected": {
            **selected_reg["metrics_reg"],
            **selected_compat,
            **selected_reg["uncertainty_metrics"],
            **{f"conformal_{k}": v for k, v in conformal_default.items()},
        },
    }

    stage_script.save_json(out_root / "final_results.json", final_results)
    stage_script.save_json(out_root / "selected_strategy.json", selection_strategy)
    stage_script.save_json(out_root / "paper_metrics_raw.json", paper_metrics_raw)
    stage_script.save_json(out_root / "paper_metrics.json", paper_metrics_selected)
    stage_script.save_json(out_root / "paper_metrics_dualmax_raw.json", paper_metrics_raw)
    stage_script.save_json(out_root / "paper_metrics_dualmax_corrected.json", paper_metrics_corrected)
    stage_script.save_json(out_root / "paper_metrics_dualmax_stageaware.json", paper_metrics_stageaware)
    stage_script.save_json(out_root / "paper_metrics_guided_head.json", paper_metrics_guided_head)
    stage_script.save_json(out_root / "paper_metrics_reg_corrected.json", paper_metrics_corrected)
    stage_script.save_json(out_root / "paper_metrics_reg_stageaware.json", paper_metrics_stageaware)
    stage_script.save_json(out_root / "paper_metrics_selected.json", paper_metrics_selected)
    stage_script.save_json(out_root / "runtime_metrics.json", runtime)
    stage_script.save_json(
        out_root / "protocol_summary.json",
        {
            "protocol_id": cfg.PROTOCOL_ID,
            "protocol_name": cfg.PROTOCOL_NAME,
            "selected_regression_candidate": selected_reg_row["candidate"],
            "selected_classification_candidate": selected_cls_row["candidate"],
            "selected_mae_mean": float(selected_reg["metrics_reg"]["mae_mean"]),
            "selected_macro_f1": float(selected_cls_metrics["cls_f1_macro_selected_final"]),
            "selected_balanced_acc": float(selected_cls_metrics["cls_balanced_acc_selected_final"]),
            "selected_acc": float(selected_cls_metrics["cls_acc_selected_final"]),
        },
    )
    bridge_script.save_rows_csv_flexible(out_root / "feature_head_epoch_log.csv", head_epoch_rows)
    bridge_script.save_rows_csv_flexible(out_root / "guided_temperature_search.csv", temperature_rows)
    bridge_script.save_rows_csv_flexible(out_root / "guided_decision_policy_search.csv", policy_rows)
    bridge_script.save_rows_csv_flexible(out_root / "classification_candidates_val.csv", classification_candidates)
    bridge_script.save_rows_csv_flexible(out_root / "regression_candidates_val.csv", regression_candidates)
    bridge_script.save_rows_csv_flexible(out_root / "raw_corrected_stageaware_summary.csv", bridge_script.sanitize_rows_for_csv(variant_rows))
    stage_script.save_rows_csv(out_root / "conformal_sweep.csv", conformal_rows)
    stage_script.save_rows_csv(out_root / "conditional_coverage.csv", cond_rows)
    stage_script.save_rows_csv(out_root / "calibration_curve.csv", calib_curve_rows)
    stage_script.save_rows_csv(out_root / "noise_metrics.csv", noise_rows)
    stage_script.save_rows_csv(out_root / "missing_modality_metrics.csv", missing_rows)
    stage_script.save_rows_csv(out_root / "few_shot_sweep.csv", few_shot_rows)
    stage_script.save_rows_csv(out_root / "error_cdf.csv", error_cdf_rows)
    stage_script.save_rows_csv(out_root / "split_class_distribution.csv", split_dist_rows)
    stage_script.save_rows_csv(tbl_dir / "bp_range_metrics.csv", bp_range_rows)
    stage_script.save_rows_csv(tbl_dir / "bp_range_metrics_raw.csv", bp_range_rows_raw)
    stage_script.save_rows_csv(tbl_dir / "subjectwise_error.csv", subject_rows)
    stage_script.save_rows_csv(tbl_dir / "subjectwise_error_raw.csv", subject_rows_raw)
    stage_script.save_rows_csv(tbl_dir / "subject_calibration_gain.csv", subject_gain_rows)

    stage_script.save_regression_npz(art_dir / "test_outputs_regression_raw.npz", dual_bundle["test_raw_query"])
    stage_script.save_regression_npz(art_dir / "test_outputs_regression_corrected.npz", dual_bundle["test_bundle"]["query_corr"])
    stage_script.save_regression_npz(art_dir / "test_outputs_regression_stageaware.npz", dual_bundle["test_bundle"]["stageaware"])
    stage_script.save_regression_npz(art_dir / "test_outputs_regression_selected.npz", selected_reg)

    stage_script.plot_scatter_true_vs_pred(selected_reg["y_true_reg"], selected_reg["y_pred_reg"], fig_dir, filename="scatter_true_vs_pred.png")
    stage_script.plot_bland_altman(selected_reg["y_true_reg"], selected_reg["y_pred_reg"], fig_dir, filename="bland_altman.png")
    stage_script.plot_scatter_true_vs_pred(
        dual_bundle["test_bundle"]["query_corr"]["y_true_reg"],
        dual_bundle["test_bundle"]["query_corr"]["y_pred_reg"],
        fig_dir,
        filename="scatter_true_vs_pred_dualmax_corrected.png",
    )
    stage_script.plot_bland_altman(
        dual_bundle["test_bundle"]["query_corr"]["y_true_reg"],
        dual_bundle["test_bundle"]["query_corr"]["y_pred_reg"],
        fig_dir,
        filename="bland_altman_dualmax_corrected.png",
    )
    stage_script.plot_confusion(np.asarray(selected_reg["y_true_cls"], dtype=np.int64), selected_cls_pred, list(cfg.CLASS_NAMES), fig_dir, "confusion_matrix_selected_final.png")
    stage_script.plot_confusion(np.asarray(dual_bundle["test_bundle"]["stageaware"]["y_true_cls"], dtype=np.int64), dualmax_hybrid_test_pred, list(cfg.CLASS_NAMES), fig_dir, "confusion_matrix_dualmax_hybrid.png")
    stage_script.plot_confusion(test_clean_bank_norm["y"].numpy(), guided_test_pred, list(cfg.CLASS_NAMES), fig_dir, "confusion_matrix_guided_head.png")
    stage_script.plot_roc_pr(np.asarray(selected_reg["y_true_cls"], dtype=np.int64), selected_cls_prob, cfg, fig_dir, prefix="selected_final")
    stage_script.plot_roc_pr(np.asarray(dual_bundle["test_bundle"]["stageaware"]["y_true_cls"], dtype=np.int64), dualmax_hybrid_test_prob, cfg, fig_dir, prefix="dualmax_hybrid")
    stage_script.plot_roc_pr(test_clean_bank_norm["y"].numpy(), guided_test_prob, cfg, fig_dir, prefix="guided_head")
    stage_script.plot_calibration(calib_curve_rows, fig_dir, filename="calibration_curve.png")
    stage_script.plot_calibration(dualmax_curve_rows, fig_dir, filename="calibration_curve_dualmax_hybrid.png")
    stage_script.plot_calibration(guided_curve_rows, fig_dir, filename="calibration_curve_guided_head.png")
    stage_script.plot_quality_conditional_coverage(cond_rows, fig_dir)
    stage_script.plot_sharpness_vs_coverage(conformal_rows, fig_dir)
    stage_script.plot_uncertainty_error_corr(
        np.asarray(selected_reg["uncertainty"], dtype=np.float32),
        np.abs(np.asarray(selected_reg["y_pred_reg"], dtype=np.float32) - np.asarray(selected_reg["y_true_reg"], dtype=np.float32)).mean(axis=1),
        fig_dir,
    )
    stage_script.plot_router_heatmap(np.asarray(selected_reg["alpha"], dtype=np.float32), selected_reg["y_true_reg"], fig_dir, ["PPG", "ECG", "Joint", "Cross"])
    stage_script.plot_error_cdf(error_cdf_rows, fig_dir)
    stage_script.plot_bp_range_bias(bp_range_rows, fig_dir)
    stage_script.plot_subject_calibration_gain(subject_gain_rows, fig_dir)
    stage_script.plot_split_class_distribution(split_dist_rows, fig_dir, cfg)
    stage_script.plot_noise_robustness(noise_rows, fig_dir)
    stage_script.plot_missing_modality_curve(missing_rows, fig_dir)
    stage_script.plot_few_shot_curve(few_shot_rows, fig_dir)

    print(f"Selected regression candidate: {selected_reg_row['candidate']}")
    print(f"Selected classification candidate: {selected_cls_row['candidate']}")
    print(f"Done. Guided refinement results saved to: {out_root}")


if __name__ == "__main__":
    main()
