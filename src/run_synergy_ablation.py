"""Equal-budget, from-scratch 2x2 test of quality routing and learned credibility.

This is an architectural interaction experiment, not a proof of clinical safety.
All four conditions share the corrected input pipeline and fixed subject split.
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import revision_runtime as runtime

VARIANTS = ("q0_u0", "q1_u0", "q0_u1", "q1_u1")


def make_model_class(quality_on, credibility_on):
    import torch
    import torch.nn as nn
    import aqm_bp_shared_v9 as base

    class ConstantQuality(nn.Module):
        def forward(self, x):
            return x.new_ones((len(x), 1))

    class UniformRouter(nn.Module):
        def forward(self, x):
            return x.new_zeros((len(x), 4))

    class FactorialModel(base.QMoERegressionNet):
        def __init__(self, cfg):
            super().__init__(cfg)
            if not quality_on:
                self.backbone.ppg_q = ConstantQuality()
                self.backbone.ecg_q = ConstantQuality()
                self.backbone.num_q = ConstantQuality()
                self.backbone.router = UniformRouter()

        def forward(self, ppg, ecg, num, ppg_qfeat, ecg_qfeat, num_qfeat, avail):
            prediction, aux = super().forward(
                ppg, ecg, num, ppg_qfeat, ecg_qfeat, num_qfeat, avail)
            if not credibility_on:
                # Equal weights over available PPG, ECG and fused branches.
                # Retain the same branch means/variances and all other losses.
                mask = torch.cat((avail[:, :2], avail[:, :2].amax(1, keepdim=True)), 1)
                weights = mask / mask.sum(1, keepdim=True).clamp_min(1)
                means = torch.stack([aux[k] for k in ("ppg_mu", "ecg_mu", "fused_mu")], 1)
                variances = torch.stack([
                    aux[k].exp().mean(1) for k in ("ppg_logvar", "ecg_logvar", "fused_logvar")], 1)
                prediction = (weights[..., None] * means).sum(1)
                disagreement = (weights * (means - prediction[:, None]).square().mean(2)).sum(1)
                aux["credibility"] = weights
                aux["uncertainty_proxy"] = (weights * variances).sum(1) + disagreement
            return prediction, aux

    return FactorialModel


def run_one(args, variant, seed):
    import train_aqm_medfuse_mimic_bp_reg_v10_2_common as common
    quality_on, credibility_on = variant[1] == "1", variant[4] == "1"
    cfg = runtime.strict_cfg("optlong", args.data_root, args.device, args.epochs, args.batch_size)
    cfg.OUTPUT_NAME = f"bspc_revision_factorial_{variant}_seed{seed}"
    cfg.PROTOCOL_ID = cfg.OUTPUT_NAME
    cfg.PROTOCOL_NAME = f"From-scratch 2x2: quality routing={quality_on}; learned credibility={credibility_on}"
    cfg.SEED = seed
    cfg.PROTOCOL_SEED = 42  # fixed subjects and fixed support/query across seeds
    cfg.ENABLE_EPOCH_RESUME = False
    cfg.INIT_CKPT_PATH = ""
    if not quality_on:
        cfg.TOPK_EXPERTS = 4
        cfg.ROUTER_DENSE_BLEND = 0.0
        cfg.LAMBDA_Q = cfg.LAMBDA_ROUTER = cfg.LAMBDA_BAL = 0.0
    if not credibility_on:
        cfg.LAMBDA_CRED = 0.0
    destination = runtime.PROJECT_ROOT / "outputs" / cfg.OUTPUT_NAME
    if destination.exists():
        raise FileExistsError(f"Refusing to mix/overwrite an existing factorial run: {destination}")
    if args.dry_run:
        print(json.dumps({"output": str(destination), "quality_on": quality_on,
                          "credibility_on": credibility_on, "seed": seed,
                          "epochs": cfg.EPOCHS, "split_seed": cfg.PROTOCOL_SEED}, indent=2))
        return
    original_class = common.QMoERegressionNet
    common.QMoERegressionNet = make_model_class(quality_on, credibility_on)
    try:
        common.run_regression_experiment(cfg)
        runtime.assert_disjoint(destination)
        runtime.write_json(destination / "factorial_provenance.json", {
            "repair_version": runtime.REPAIR_VERSION,
            "variant": variant, "quality_on": quality_on,
            "learned_credibility_on": credibility_on, "seed": seed,
            "epochs_budget": cfg.EPOCHS,
            "split_fingerprint": runtime.split_fingerprint(destination),
            "training_completed": True, "initialization": "random",
            "scope": "waveform backbone interaction; same tail losses and personalization; no final ADSF/STC search",
        })
    finally:
        common.QMoERegressionNet = original_class


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=("all",) + VARIANTS, default="all")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--data-root", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    for seed in args.seeds:
        for variant in VARIANTS if args.variant == "all" else (args.variant,):
            run_one(args, variant, seed)


if __name__ == "__main__":
    main()
