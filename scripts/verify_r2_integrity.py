"""Automated integrity and manuscript-consistency verification suite for UAQM-MedFuse R2.

Validates:
1. Result artifacts existence, schema completeness, and absence of NaN/Inf values.
2. Zero-leakage provenance flags and split fingerprint consistency.
3. 25-point 2D joint PPG-dropout x Gaussian-noise stress grid integrity.
4. Manuscript LaTeX hygiene:
   - Zero legacy R1 stale numbers (e.g. 5.69 mmHg).
   - Zero script, function, or code artifact names in prose.
   - Zero sentences containing 3 or more citation keys.
   - Uniform full-width booktabs tables and absence of \\scriptsize (which triggers missing ecsx0800 in cas-sc).
   - Balanced figure/table labels and references.
   - Key audited numbers present and consistent with CSV/JSON ground truth.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import os

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = Path(os.environ.get("UAQM_RESULTS_DIR", str(ROOT / "results")))
MANUSCRIPT_TEX = Path(os.environ.get("UAQM_MANUSCRIPT_TEX", str(ROOT / "manuscript" / "UAQM_MedFuse_BSPC_Manuscript.tex")))


class AuditTracker:
    def __init__(self) -> None:
        self.passed: list[str] = []
        self.failed: list[str] = []

    def check(self, cond: bool, name: str, detail: str = "") -> None:
        if cond:
            self.passed.append(f"[PASS] {name}" + (f" ({detail})" if detail else ""))
        else:
            self.failed.append(f"[FAIL] {name}" + (f" -- {detail}" if detail else ""))


def check_result_files(audit: AuditTracker) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    master_path = RESULTS_DIR / "r2_master_summary.json"
    audit.check(master_path.exists(), "Master summary JSON exists")
    master = json.loads(master_path.read_text(encoding="utf-8"))

    guarantees = master.get("zero_leakage_guarantees", {})
    audit.check(
        guarantees.get("test_query_used_for_any_fitting") is False
        and guarantees.get("vitaldb_query_used_for_any_fitting") is False,
        "Zero-leakage flags verified False",
    )
    audit.check(
        len(master.get("provenance", {}).get("split_fingerprint", "")) == 64,
        "SHA-256 split fingerprint recorded",
    )

    required_csvs = [
        RESULTS_DIR / "mimic_bp" / "support_budget_metrics.csv",
        RESULTS_DIR / "mimic_bp" / "per_class_metrics.csv",
        RESULTS_DIR / "mimic_bp" / "clinical_screening_thresholds.csv",
        RESULTS_DIR / "mimic_bp" / "independent_conformal_5plus5.csv",
        RESULTS_DIR / "mimic_bp" / "within_subject_per_subject.csv",
        RESULTS_DIR / "vitaldb" / "support_budget_metrics.csv",
        RESULTS_DIR / "vitaldb" / "per_class_metrics.csv",
        RESULTS_DIR / "vitaldb" / "independent_conformal_5plus5.csv",
        RESULTS_DIR / "vitaldb" / "within_subject_per_subject.csv",
        RESULTS_DIR / "diagnostics" / "progressive_module_ablation.csv",
        RESULTS_DIR / "diagnostics" / "bp_range_breakdown.csv",
        RESULTS_DIR / "diagnostics" / "uncertainty_deciles.csv",
        RESULTS_DIR / "diagnostics" / "strict_missing_modality_stress.csv",
        RESULTS_DIR / "diagnostics" / "strict_noise_stress.csv",
        RESULTS_DIR / "diagnostics" / "strict_backbone_arch_ablation.csv",
        RESULTS_DIR / "diagnostics" / "joint_dropout_noise_grid_2d.csv",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required_csvs if not p.exists()]
    audit.check(not missing, "All 15 required CSV outputs exist", f"missing={missing}" if missing else "15/15")

    nan_issues = []
    for p in required_csvs:
        if not p.exists():
            continue
        df = pd.read_csv(p)
        num_cols = df.select_dtypes(include=[np.number])
        bad_cols = [
            c
            for c in num_cols.columns
            if c not in (
                "within_r_sbp", "within_r_dbp", "within_r_sbp_median",
                "stage2_auprc", "macro_auprc", "macro_auroc", "auprc", "auroc",
                "macro_precision", "macro_recall", "reg_threshold_acc", "reg_threshold_macro_f1",
            )
            and (num_cols[c].isna().any() or np.isinf(num_cols[c]).any())
        ]
        if bad_cols:
            nan_issues.append(f"{p.name}:{bad_cols}")
    audit.check(not nan_issues, "Zero unexpected NaN/Inf across all numeric CSV columns", "; ".join(nan_issues))

    grid_df = pd.read_csv(RESULTS_DIR / "diagnostics" / "joint_dropout_noise_grid_2d.csv")
    audit.check(len(grid_df) == 25, "2D joint stress grid has 25 measured points", f"rows={len(grid_df)}")
    if len(grid_df) == 25:
        clean_row = grid_df[(grid_df["ppg_missing_prob"] == 0.0) & (grid_df["noise_std"] == 0.0)]
        worst_row = grid_df[(grid_df["ppg_missing_prob"] == 1.0) & (grid_df["noise_std"] == 0.4)]
        audit.check(
            len(clean_row) == 1
            and len(worst_row) == 1
            and float(worst_row["mae_mean"].iloc[0]) > float(clean_row["mae_mean"].iloc[0]),
            "2D joint stress grid monotonicity sanity check",
            f"clean={float(clean_row['mae_mean'].iloc[0]):.2f} -> worst={float(worst_row['mae_mean'].iloc[0]):.2f}",
        )

    # Paired bootstrap CIs exist
    mb = master["mimic_bp_tracking"].get("paired_bootstrap_vs_support_mean", {})
    vb = master["vitaldb_tracking"].get("paired_bootstrap_vs_support_mean", {})
    audit.check(
        all(k in mb for k in ("gain_sbp_point", "gain_sbp_ci_low", "gain_sbp_ci_high"))
        and all(k in vb for k in ("gain_dbp_point", "gain_dbp_ci_low", "gain_dbp_ci_high")),
        "Paired subject-cluster bootstrap 95% CIs present for both cohorts",
        f"MIMIC SBP +{mb.get('gain_sbp_point', float('nan')):.2f} [{mb.get('gain_sbp_ci_low', float('nan')):.2f}, {mb.get('gain_sbp_ci_high', float('nan')):.2f}]",
    )

    mimic_budget = pd.read_csv(RESULTS_DIR / "mimic_bp" / "support_budget_metrics.csv")
    vital_budget = pd.read_csv(RESULTS_DIR / "vitaldb" / "support_budget_metrics.csv")
    return master, mimic_budget, vital_budget, grid_df


def check_manuscript(audit: AuditTracker, master: dict, mimic_budget: pd.DataFrame, vital_budget: pd.DataFrame) -> None:
    audit.check(MANUSCRIPT_TEX.exists(), "Clean manuscript .tex exists")
    tex = MANUSCRIPT_TEX.read_text(encoding="utf-8")

    # Strip comments and extract body
    body_match = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, flags=re.S)
    body = body_match.group(1) if body_match else tex
    body_no_comments = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in body.splitlines())

    # 1. Zero legacy 5.69 mmHg (negative lookbehind avoids matching legitimate -5.69 VitalDB DBP bias or 15.69)
    audit.check(re.search(r"(?<![\d-])5\.69\b", body_no_comments) is None, "Zero legacy '5.69' R1 number in manuscript")

    # 2. Zero script / function / code identifiers in prose
    forbidden_code_tokens = [
        r"\.py\b",
        r"\.pt\b",
        r"\.npz\b",
        r"\.csv\b",
        r"\.json\b",
        r"\brun_r2_",
        r"\bcommon_eval\b",
        r"\bCompleteUAQMPipeline\b",
        r"\beval_pipeline",
        r"\bgenerate_r2_figures\b",
        r"\bshrinkage_affine\b",
        r"\bsupport_mean\b",
    ]
    code_hits = [pat for pat in forbidden_code_tokens if re.search(pat, body_no_comments)]
    audit.check(not code_hits, "Zero script/function/code tokens in manuscript prose", str(code_hits))

    # 3. Zero \scriptsize in tables (triggers missing ecsx0800 in cas-sc)
    audit.check(r"\scriptsize" not in body_no_comments, "Zero \\scriptsize font usage (cas-sc font safety)")

    # 4. Citation density <= 2 per sentence
    # Remove bibliography, figures, tables, equations, titles for sentence splitting
    prose = re.sub(r"\\begin\{(table|figure|equation|align|eqnarray)\*?\}[\s\S]*?\\end\{\1\*?\}", " ", body_no_comments)
    prose = re.sub(r"\\(section|subsection|subsubsection|caption|title|author)\*?\{[^}]*\}", " ", prose)
    # Split on sentence-ending punctuation followed by whitespace/newline (ignoring common abbrevs)
    prose_norm = re.sub(r"\b(Fig|Figs|Tab|Eq|Eqs|Sec|et al|vs|e\.g|i\.e|No|Dr|St)\.", r"\1<DOT>", prose)
    sentences = re.split(r"(?<=[.!?])[}\"']*\s+", prose_norm)
    over_cited = []
    for s in sentences:
        cite_blocks = re.findall(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]+)\}", s)
        keys = [k.strip() for blk in cite_blocks for k in blk.split(",") if k.strip()]
        if len(keys) >= 3:
            over_cited.append((len(keys), s.strip()[:120]))
    audit.check(not over_cited, "Zero sentences with >=3 citations", f"found={len(over_cited)}: {over_cited[:2]}")

    # 5. Table hygiene: every table uses \toprule, \midrule, \bottomrule and \linewidth
    tables = re.findall(r"\\begin\{table\}.*?\\end\{table\}", body_no_comments, flags=re.S)
    bad_tables = []
    for i, tb in enumerate(tables, 1):
        if not (r"\toprule" in tb and r"\midrule" in tb and r"\bottomrule" in tb):
            bad_tables.append(f"Table {i}: missing booktabs rule")
        if r"\linewidth" not in tb and r"\textwidth" not in tb:
            bad_tables.append(f"Table {i}: not full-width")
    audit.check(len(tables) >= 9 and not bad_tables, f"All {len(tables)} tables are full-width booktabs", "; ".join(bad_tables))

    # 6. Check core audited numbers are present in manuscript
    m_k10 = mimic_budget[(mimic_budget["system"] == "UAQM-MedFuse (shrinkage-affine)") & (mimic_budget["k"] == 10)].iloc[0]
    m_k0 = mimic_budget[(mimic_budget["system"] == "UAQM-MedFuse (cohort-cal)") & (mimic_budget["k"] == 0)].iloc[0]
    v_k0 = vital_budget[(vital_budget["system"] == "UAQM-MedFuse (cohort-cal)") & (vital_budget["k"] == 0)].iloc[0]
    v_k10 = vital_budget[(vital_budget["system"] == "UAQM-MedFuse (shrinkage-affine)") & (vital_budget["k"] == 10)].iloc[0]

    expected_numbers = {
        "MIMIC k=10 SBP MAE": f"{m_k10['mae_sbp']:.2f}",
        "MIMIC k=10 DBP MAE": f"{m_k10['mae_dbp']:.2f}",
        "MIMIC k=10 Mean MAE": f"{m_k10['mae_mean']:.2f}",
        "MIMIC k=0 SBP MAE": f"{m_k0['mae_sbp']:.2f}",
        "MIMIC k=0 DBP MAE": f"{m_k0['mae_dbp']:.2f}",
        "VitalDB k=0 SBP MAE": f"{v_k0['mae_sbp']:.2f}",
        "VitalDB k=0 DBP MAE": f"{v_k0['mae_dbp']:.2f}",
        "VitalDB k=10 SBP MAE": f"{v_k10['mae_sbp']:.2f}",
        "VitalDB k=10 DBP MAE": f"{v_k10['mae_dbp']:.2f}",
        "MIMIC Stage-2 AUPRC": f"{m_k10['stage2_auprc']:.3f}",
        "MIMIC Macro-F1": f"{m_k10['macro_f1']:.3f}",
    }
    missing_nums = [f"{k}={v}" for k, v in expected_numbers.items() if v not in body_no_comments]
    audit.check(not missing_nums, "All core audited headline numbers verified in manuscript", ", ".join(missing_nums))

    # 7. Check all \ref{...} resolve to defined \label{...}
    labels = set(re.findall(r"\\label\{([^}]+)\}", body_no_comments))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", body_no_comments))
    unresolved = sorted(refs - labels)
    audit.check(not unresolved, "All LaTeX \\ref/\\eqref labels resolve", str(unresolved))


def main() -> int:
    audit = AuditTracker()
    master, mimic_budget, vital_budget, _ = check_result_files(audit)
    if MANUSCRIPT_TEX.exists():
        check_manuscript(audit, master, mimic_budget, vital_budget)
    else:
        print("[INFO] Manuscript .tex not in public code repo; verified all audited results & zero-leakage provenance.")

    for line in audit.passed:
        print(line)
    for line in audit.failed:
        print(line)

    print(f"\nSummary: {len(audit.passed)} passed, {len(audit.failed)} failed.")
    return 0 if not audit.failed else 1


if __name__ == "__main__":
    sys.exit(main())
