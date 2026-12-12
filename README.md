# UAQM-MedFuse: Underestimation-Sensitive Quality-Driven Multimodal Fusion for Cuffless Blood Pressure Estimation and BP-Stage Classification

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/yazyeah/UAQM-MedFuse)
[![Journal](https://img.shields.io/badge/Journal-Elsevier%20BSPC-0E8A7D)](https://www.sciencedirect.com/journal/biomedical-signal-processing-and-control)
[![License: MIT](https://img.shields.io/badge/License-MIT-1B4F72.svg)](LICENSE)
[![Protocol](https://img.shields.io/badge/Protocol-Strict%20Zero--Leakage-2E86AB)](#audited-zero-leakage-benchmark-results)

Official refactored, strictly leak-free reproducibility codebase, audited benchmark summaries, and native LaTeX/TikZ architecture sources for:

> **UAQM-MedFuse: Underestimation-Sensitive Quality-Driven Multimodal Fusion for Cuffless Blood Pressure Estimation and BP-stage Classification**  
> Yuang Zhou\*, Junyuan Qin, and Aoxuan Li  
> *Dundee International Institute, Central South University, Changsha, China*  
> *Submitted to [Biomedical Signal Processing and Control (BSPC)](https://www.sciencedirect.com/journal/biomedical-signal-processing-and-control)*  
> *Interactive Codebase Wiki:* [DeepWiki — yazyeah/UAQM-MedFuse](https://deepwiki.com/yazyeah/UAQM-MedFuse)

> **Clinical Scope Disclaimer:** UAQM-MedFuse is an investigational research benchmark designed to study underestimation-sensitive cuffless blood pressure modeling under strict subject-disjoint evaluation. It is **not** clinically validated under ISO 81060-2, ISO 81060-3:2022, or IEEE 1708-2025, and must **not** be used for diagnostic screening, acute hypertensive crisis detection, or clinical decision-making.

> **Data Governance Notice:** Raw MIMIC-BP and VitalDB physiological waveforms, subject identifiers, and trained binary checkpoints are intentionally excluded. All published tables contain strictly anonymized, aggregate or de-identified benchmark metrics. Users must obtain raw datasets directly from the official PhysioNet/MIMIC-BP and VitalDB repositories under their respective data-use agreements.

---

## Five-Module Architecture Overview

UAQM-MedFuse integrates five modular components trained and evaluated under a strictly subject-disjoint, zero-leakage protocol (split SHA-256 `e84c165365ed98e5fc5a3c0f264b3884c55edadbb43f2c4022215544a4dbd400`):

### 1. QESF — Quality-Aware Encoding and Sparse Fusion
Dual-stream multi-scale Res-SE + Transformer encoders ($N = 3$, $h = 8$, $d_{\text{model}} = 160$) paired with a 10-descriptor quality predictor and top-2 sparse mixture-of-experts router (PPG, ECG, Joint, and Cross experts) that smoothly offloads probability mass to ECG (`9% → 62%`) under PPG sensor loss.

<p align="center">
  <img src="figures/Fig_01_QESF.png" alt="Module 1: Quality-Aware Encoding and Sparse Fusion (QESF)" width="96%"/>
</p>

### 2. URC — Uncertainty-Aware Regression and Credibility Aggregation
Three heteroscedastic regression branches (PPG, ECG, Fused) combined via learned credibility weights into base BP estimate $\hat{\mathbf{y}}_i^{(0)}$, decomposed aleatoric + epistemic uncertainty proxy $u_i$, and regression-induced stage posterior $\mathbf{p}_i^{\text{reg}}$.

<p align="center">
  <img src="figures/Fig_02_URC.png" alt="Module 2: Uncertainty-Aware Regression and Credibility Aggregation (URC)" width="96%"/>
</p>

### 3. ADBF — Anchor-Guided Decision and Bounded Posterior Fusion
Two frozen strict anchors feed a 1,784-d feature bank and guided multi-task MLP; five audited posterior experts (`Reg-A`, `Reg-B`, `Guided-Cls`, `Ord`, `Meta-Clf`) are combined via validation-selected convex weights, class-prior reweighting ($\nu = (1.00, 1.30, 1.55, 2.00)$), and an uncertainty-bounded feedback gate ($\lambda_i \in [0, 0.15]$) supporting validation-frozen recall-optimized screening thresholds.

<p align="center">
  <img src="figures/Fig_03_ADBF.png" alt="Module 3: Anchor-Guided Decision and Bounded Posterior Fusion (ADBF)" width="96%"/>
</p>

### 4. TBC — Tail-Bias Calibration and Residual Correction
Three validation-fitted additive upper-tail pathways governed by an explicit validation degradation guard ($\Delta\text{MAE}_{\text{val}} \le +0.08\text{ mmHg}$; observed test cost $+0.038\text{ mmHg}$) and physiological clipping (`[60, 230] / [30, 140]` mmHg).

<p align="center">
  <img src="figures/Fig_04_TBC.png" alt="Module 4: Tail-Bias Calibration and Residual Correction (TBC)" width="96%"/>
</p>

### 5. POCR — Reference-BP Calibration, Subject Personalization, and Conformal Intervals
Explicit operational separation between zero-label multi-branch Ridge cohort reference-BP calibration ($k = 0$, $\alpha = 500$ validation-selected), Empirical-Bayes Ridge-slope personalization ($k = 1, 3, 5, 10$; $\lambda = (6, 6)$, $s^{\text{pr}} = (1.0, 0.5)$ validation-selected, slope $\in [0, 2.5]$), and strictly disjoint `5 + 5` uncertainty-scaled conformal intervals with finite-sample order rank $\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil$.

<p align="center">
  <img src="figures/Fig_05_POCR.png" alt="Module 5: Reference-BP Calibration, Subject Personalization, and Conformal Intervals (POCR)" width="96%"/>
</p>

---

## Audited Zero-Leakage Benchmark Results

All neural encoders and guided heads are trained strictly on MIMIC-BP training subjects (**1,067 subjects**, 32,010 segments); all post-hoc cohort calibrators, personalization priors, fusion weights, tail gates, and clinical screening thresholds are fitted exclusively on MIMIC-BP validation subjects (**229 subjects**); held-out MIMIC-BP test subjects (**228 subjects**, 4,560 query segments) and external VitalDB surgical cases (**177 cases**, 17,650 query windows) are evaluated strictly frozen.

### 1. MIMIC-BP Internal Held-Out Test Set (228 subjects, 4,560 query segments)

| System | k | SBP MAE | DBP MAE | Mean MAE | SBP Bias | SBP SD | Accuracy | Macro-F1 | Stage-2 Recall / AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anchor A (raw, uncalibrated) | 0 | 21.11 | 10.78 | 15.95 | +18.04 | 17.82 | 0.142 | 0.145 | 0.000 / --- |
| UAQM-MedFuse (cohort-cal) | 0 | 14.28 | 9.19 | 11.73 | +1.21 | 17.59 | 0.629 | 0.247 | 0.009 / 0.110 |
| Support mean (model-free control) | 10 | 9.95 | 5.59 | 7.77 | -0.02 | 13.12 | 0.708 | 0.479 | 0.351 / --- |
| **UAQM-MedFuse (EB-Ridge, complete)** | **10** | **9.44** | **5.26** | **7.35** | **+0.43** | **12.55** | **0.720** | **0.521** | **0.509 / 0.596** |

- **Paired Subject-Cluster Bootstrap (2,000 replicates, k = 10 vs. Support Mean):** Significant gains on **both** targets — SBP MAE gain **`+0.52 mmHg`** (95% CI `[+0.28, +0.75] mmHg`, Wilcoxon $p = 1.9 \times 10^{-6}$, `63.2%` of subjects improved); DBP MAE gain **`+0.32 mmHg`** (95% CI `[+0.18, +0.48] mmHg`, $p = 1.1 \times 10^{-6}$, `62.7%` improved); mean BP gain **`+0.42 mmHg`** (95% CI `[+0.25, +0.59] mmHg`).
- **Dynamic BP Excursions ($|\Delta\text{SBP}|$):** SBP MAE gains grow monotonically from **`+1.31 mmHg`** ($\ge 5$ mmHg, `56.8%` directional agreement) to **`+1.97 mmHg`** ($\ge 10$), **`+2.56 mmHg`** ($\ge 15$), and **`+3.07 mmHg`** ($\ge 20$ mmHg, `64.0%` directional agreement, $r = 0.450$). Positive gains hold across **all four** lability quartiles Q1--Q4 (`+0.19`, `+0.13`, `+0.51`, and **`+1.24 mmHg`** in Q4), with median within-subject $r = 0.305$ (SBP) and $0.282$ (DBP).
- **Stage-2 Screening Frontier (Validation-Frozen Cutoffs):** Argmax `50.9%` recall (`58.4%` PPV, `6.3%` alert) → Val-F2 `67.1%` (`44.1%` PPV, `10.9%` alert) → Val-R80 `80.5%` (`31.6%` PPV, `18.3%` alert) → Val-R85 `88.1%` (`23.3%` PPV, `27.3%` alert; Stage 2 `AUPRC = 0.596`, `AUROC = 0.914`). Severe SBP ≥ 160 mmHg (`AUPRC = 0.080`): direct `1/30` (`3.3%`), Val-R80 (`>=142.0` mmHg) `13/30` (`43.3%` at `6.4%` PPV), Val-Youden-J (`>=131.6` mmHg) `23/30` (`76.7%` at `5.7%` PPV); SBP ≥ 180 mmHg: `0/1`.
- **Upper-Tail Bias Reduction (TBC):** High-SBP ($\ge 140$ mmHg) signed bias reduced from `-16.36` (support mean) and `-12.95` (without TBC) to **`-10.75 mmHg`** (high-SBP MAE `15.32 → 15.19 mmHg`); $\ge 160$ mmHg bias reduced from `-36.73` to **`-28.39 mmHg`** at `+0.038 mmHg` overall MAE trade-off.
- **25-Point Joint 2D Stress Grid (5 × 5 PPG Dropout × Gaussian Noise):** Mean BP MAE transitions smoothly from **`7.35 mmHg`** (clean) to **`8.70 mmHg`** (100% PPG dropout) and **`9.49 mmHg`** (100% PPG loss + $\sigma = 0.40$ noise; ECG routing weight sustained at `0.603–0.620`).

<p align="center">
  <img src="figures/Fig_08_agreement_and_range_bias.png" alt="Regression Agreement, 3D Error Surface, and Range-Stratified Bias" width="92%"/>
</p>

<p align="center">
  <img src="figures/Fig_09_classification_pr_recall_screening.png" alt="Imbalance-Aware Classification, Precision-Recall Curves, and 3D Clinical Screening Frontier" width="92%"/>
</p>

<p align="center">
  <img src="figures/Fig_11_robustness_and_quality_validation.png" alt="Joint 2D Sensor-Loss x Noise Robustness Surface and Quality Predictor Validation" width="92%"/>
</p>

### 2. Complete Frozen External Validation on VitalDB (177 surgical cases, 17,650 windows)

| System | k | SBP MAE | DBP MAE | Mean MAE | SBP / DBP Bias | Accuracy | Stage-2 AUPRC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Anchor A (raw, frozen) | 0 | 20.56 | 10.08 | 15.32 | +14.36 / +0.28 | 0.156 | --- |
| **UAQM-MedFuse (cohort-cal, frozen)** | **0** | **15.44** | **10.66** | **13.05** | **-3.31 / -5.69** | **0.689** | **0.174** |
| UAQM-MedFuse (early-window pers.) | 10 | 20.54 | 11.15 | 15.85 | +8.35 / +4.97 | 0.544 | 0.171 |
| Support mean (control) | 10 | 20.94 | 11.58 | 16.26 | +7.44 / +4.81 | 0.537 | --- |

- **Perioperative Drift & Tracking:** Anesthesia-induced BP drift degrades early-window personalization ($k \ge 1$) for both UAQM-MedFuse and support mean relative to zero-label cohort calibration ($k = 0$) and causes disjoint `5 + 5` conformal under-coverage (`89.5% / 79.2%` SBP at `95% / 90%` nominal targets vs. `96.4% / 92.3%` on MIMIC-BP). Even under surgical drift, UAQM-MedFuse ($k = 10$) tracks fluctuations diagonally ($r = 0.425 / 0.562$; median within-case $r = 0.290$ SBP, $0.308$ DBP) and outperforms support mean across all four variability quartiles (mean BP gain **`+0.42 mmHg`**, 95% CI `[+0.02, +0.83] mmHg`; DBP gain **`+0.43 mmHg`**, 95% CI `[+0.07, +0.81] mmHg`; dynamic excursion gain **`+1.28 mmHg`** at $|\Delta\text{SBP}| \ge 20$ mmHg).

<p align="center">
  <img src="figures/Fig_12_vitaldb_external_complete.png" alt="External Frozen Transfer Validation on VitalDB Surgical Cohort" width="92%"/>
</p>

---

## Repository Layout

```text
UAQM-MedFuse/
├── README.md                              # Overview, 5 module diagrams, audited tables, and result previews
├── CITATION.cff                           # Software and manuscript citation metadata
├── LICENSE                                # MIT License
├── requirements.txt                       # Python dependencies
├── configs/                               # Example environment and path templates
├── src/                                   # Core model backbones, zero-leakage preprocessing & dataset utilities
│   ├── aqm_bp_shared_v9.py                # Dual-stream QESF + SparseMoE + URC heteroscedastic regression backbone
│   ├── aqm_bp_shared_v11_protocol.py      # Protocol metrics and stage utilities
│   ├── bridge_guided_refinement.py        # ADBF dual-anchor feature bank and guided multi-task MLP
│   ├── revision_runtime.py                # Synchronized cropping, normalized 10-descriptor quality features, SHA-256 split audit
│   ├── external_common.py                 # VitalCaseDataset and external VitalDB evaluation helpers
│   ├── run_synergy_ablation.py            # From-scratch 2x2 quality-routing x credibility backbone ablation factory
│   ├── generate_mimic_bp_subject_splits.py# Strict 70/15/15 subject-disjoint split generator
│   └── scan_mimic_bp_inventory.py         # MIMIC-BP dataset integrity and inventory scanner
├── scripts/                               # Refactored zero-leakage evaluation, figure & audit suite
│   ├── common_eval.py                     # Vectorized metrics, Empirical-Bayes Ridge-slope POCR, bootstrap CIs, 5+5 conformal
│   ├── run_r2_complete_pipeline.py        # End-to-end frozen 5-module MIMIC-BP & VitalDB evaluation
│   ├── run_r2_diagnostics_and_ablation.py # Preloaded-batch ablations & 25-pt 2D GPU stress grid
│   ├── generate_r2_figures.py             # Non-homogenous 2D + 3D figure generator (Figs. 6-13)
│   ├── verify_r2_integrity.py             # Automated zero-leakage and result-integrity verification suite
│   └── README_REPRODUCIBILITY.md          # Detailed zero-leakage reproduction instructions
├── results/                               # Audited aggregate CSV/JSON summaries (no raw patient data)
│   ├── r2_master_summary.json             # Provenance, split SHA-256, validation params, bootstrap CIs
│   ├── mimic_bp/                          # Support budgets, per-class, screening thresholds, 5+5 conformal, tracking
│   ├── vitaldb/                           # Complete frozen 5-module external transfer metrics (177 cases)
│   └── diagnostics/                       # Ablations, BP-range bias, 25-pt 2D stress grid, uncertainty deciles
├── figures/                               # All 13 publication-ready manuscript figures (Figs. 1-13)
└── tikz/                                  # Reproducible native LaTeX/TikZ sources for Figs. 1-5 + assets/
```

---

## Quick Start & Reproducibility

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify all published audited CSV/JSON summaries & zero-leakage flags
python scripts/verify_r2_integrity.py

# 3. Configure local dataset paths (see configs/paths.example.ps1 or paths.example.yaml)
export UAQM_MIMIC_BP_ROOT="/path/to/MIMIC-BP"
export UAQM_VITALDB_ROOT="/path/to/vitaldb_prepared"
export UAQM_OUTPUT_ROOT="./outputs"

# 4. Run full zero-leakage 5-module evaluation on MIMIC-BP and external VitalDB
python scripts/run_r2_complete_pipeline.py

# 5. Run strict ablations, stress diagnostics, and 25-point 2D GPU stress grid
python scripts/run_r2_diagnostics_and_ablation.py
python scripts/run_r2_diagnostics_and_ablation.py --only-joint-grid

# 6. Regenerate all 2D + 3D experimental figures (Figs. 6-13)
python scripts/generate_r2_figures.py
```

---

## Citation

If you use this codebase or audited zero-leakage benchmark protocol, please cite our manuscript (`CITATION.cff`) alongside the official MIMIC-BP (Sanches et al., *Scientific Data* 2024) and VitalDB (Lee et al., *Scientific Data* 2022) datasets.
