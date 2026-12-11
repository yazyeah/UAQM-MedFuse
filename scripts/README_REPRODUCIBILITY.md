# UAQM-MedFuse (BSPC Major Revision 2) — Refactored Leak-Free Scripts

This directory contains the refactored, modular, zero-leakage experiment and figure-generation codebase for **UAQM-MedFuse** (*Biomedical Signal Processing and Control*, Manuscript `BSPC-D-26-08343R1`, Major Revision 2).

## Design Improvements over Legacy Scripts
1. **Zero Data Leakage**: All neural backbones (`Anchor A`, `Anchor B`) and the guided multi-task feature head are strictly frozen checkpoints trained exclusively on MIMIC-BP training subjects (1,067 subjects, 32,010 segments; split SHA-256 `e84c165365ed98e5fc5a3c0f264b3884c55edadbb43f2c4022215544a4dbd400`). Every cohort calibration prior, posterior mixture weight, class-reweighting factor, tail-bias calibration parameter, and clinical screening threshold is fitted exclusively on MIMIC-BP validation subjects (229 subjects) and applied untouched to MIMIC-BP test subjects (228 subjects, 4,560 segments) and external VitalDB surgical cases (177 cases, 17,650 query windows).
2. **Runtime & Code Simplification**: Replaces the monolithic legacy `v10_18` 3.1M-candidate grid search (>12 hours) with clean, deterministic, vectorized routines completing the entire MIMIC-BP + VitalDB five-module evaluation in **~15 seconds** (cached) / **~2.5 minutes** (from raw checkpoints).
3. **Clean Separation of Concerns**:
   - `common_eval.py`: Shared deterministic metrics (regression, subject-cluster bootstrap 95% CIs including paired-difference CIs, per-class precision/recall/F1/AUPRC/AUROC, within-subject tracking, dynamic excursion & lability-quartile breakdowns, validation-tuned clinical operating thresholds, empirical-Bayes shrinkage affine personalization, and disjoint `5 + 5` conformal intervals with finite-sample rank $\lceil(n_{\mathrm{cal}}+1)(1-\alpha)\rceil$).
   - `run_r2_complete_pipeline.py`: End-to-end strict five-module evaluation on MIMIC-BP and complete frozen external transfer to VitalDB across $k \in \{0, 1, 3, 5, 10\}$ with shared canonical dual-anchor inference and CLI options (`--device`, `--batch-size`, `--n-boot`, `--out-root`).
   - `run_r2_diagnostics_and_ablation.py`: Progressive five-module ablation, from-scratch backbone architectural ablation (`Dense-Base`, `+QESF`, `+QESF+URC`), BP-range bias breakdown, uncertainty deciles, missing-modality stress tests, additive Gaussian noise stress tests, and a 25-point real GPU 2D joint PPG-dropout $\times$ noise stress grid (`--only-joint-grid`).
   - `generate_r2_figures.py`: Publication-grade matplotlib generator producing all 7 real-data thumbnails embedded in the Vaswani-style TikZ diagrams (`Fig_01`–`Fig_05`) and all 8 non-homogenous 2D + real 3D experimental result figures (`Fig_06`–`Fig_13`).
   - `verify_r2_integrity.py`: Automated 16-check verification suite validating zero-leakage provenance, NaN/Inf absence, 25-point stress-grid monotonicity, manuscript numeric parity, citation density ($\le 2$ per sentence), and `booktabs` table compliance.

## Reproducibility Commands (Windows PowerShell / Python 3.13 + CUDA)

```powershell
# 1. Run complete strict 5-module UAQM-MedFuse evaluation on MIMIC-BP & VitalDB
& "<LOCAL_DATA_ROOT> "run_r2_complete_pipeline.py"

# 2. Run strict diagnostics, stress tests, progressive & architectural ablations
& "<LOCAL_DATA_ROOT> "run_r2_diagnostics_and_ablation.py"
& "<LOCAL_DATA_ROOT> "run_r2_diagnostics_and_ablation.py" --only-joint-grid

# 3. Regenerate all real-data TikZ mini-plots and manuscript 2D+3D Figures 6-13
& "<LOCAL_DATA_ROOT> "generate_r2_figures.py"

# 4. Run automated 16-check integrity and manuscript parity verification suite
& "<LOCAL_DATA_ROOT> "verify_r2_integrity.py"
```

## Outputs
- `../results/mimic_bp/`: Support budgets, per-class metrics, clinical screening thresholds, disjoint `5 + 5` conformal intervals, within-subject tracking summaries, and full test predictions.
- `../results/vitaldb/`: Identical complete-pipeline external validation suite on 177 VitalDB surgical cases (17,650 windows).
- `../results/diagnostics/`: Progressive module ablation, architectural ablation, BP-range breakdown, uncertainty deciles, and missing-modality/noise stress curves.
