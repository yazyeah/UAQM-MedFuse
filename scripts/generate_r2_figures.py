"""Generate publication-grade Revision 2 (V2) experimental result figures (2D + 3D)
and matching real-data mini thumbnails embedded inside the Vaswani-style TikZ diagrams.

Design principles (Nature / Science / IEEE TMI scientific visualization standards):
- Non-homogenous, task-matched visual idioms (bivariate KDE contours + marginals,
  paired dumbbells, raincloud / half-violin distributions, Bland-Altman with local
  drift spline, iso-F1 PR contours, forest dot-and-whisker bias profiles, stacked area
  streamgraphs, and three scientifically justified real-data 3D surfaces/trajectories).
- Unified colorblind-safe Nature/Lancet/Okabe-Ito palette with redundant encodings.
- 100% real, audited, subject-disjoint, zero-leakage Revision 2 outputs (zero synthetic
  or decorative 3D values).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from scipy.interpolate import RectBivariateSpline
from scipy.stats import gaussian_kde
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

import os

REPO_ROOT = Path(__file__).resolve().parents[1]
RES_ROOT = Path(os.environ.get("UAQM_RESULTS_DIR", str(REPO_ROOT / "results")))
MIMIC_DIR = RES_ROOT / "mimic_bp"
VITAL_DIR = RES_ROOT / "vitaldb"
DIAG_DIR = RES_ROOT / "diagnostics"
QUAL_CSV = DIAG_DIR / "heldout_synthetic_quality_metrics.csv"

FIG_OUT = REPO_ROOT / "figures"
MINI_OUT = REPO_ROOT / "tikz" / "assets"
FIG_OUT.mkdir(parents=True, exist_ok=True)
MINI_OUT.mkdir(parents=True, exist_ok=True)

# Refined Nature / Lancet / Okabe-Ito scientific colorblind-safe palette
C_NAVY = "#1B4F72"
C_TEAL = "#0E8A7D"
C_CORAL = "#D95F02"
C_CRIMSON = "#C0392B"
C_PLUM = "#6C5B7B"
C_OCHRE = "#D4A017"
C_SKY = "#4EA3D1"
C_SLATE = "#5D6D7E"
C_LSLATE = "#BDC3C7"
C_INK = "#1E272E"

CLASS_NAMES = ["Normal", "Elevated", "Stage 1", "Stage 2"]
CLASS_COLORS = [C_NAVY, C_TEAL, C_OCHRE, C_CRIMSON]


def set_pub_style(scale: float = 1.0) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8.0 * scale,
        "axes.labelsize": 8.5 * scale,
        "axes.titlesize": 9.0 * scale,
        "axes.titleweight": "bold",
        "axes.linewidth": 0.72,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#263238",
        "axes.labelcolor": C_INK,
        "axes.grid": True,
        "grid.color": "#E4E8EC",
        "grid.linewidth": 0.48,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
        "xtick.labelsize": 7.5 * scale,
        "ytick.labelsize": 7.5 * scale,
        "xtick.color": "#263238",
        "ytick.color": "#263238",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.2,
        "legend.fontsize": 7.1 * scale,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#D5DBE1",
        "legend.framealpha": 0.94,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save_both(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)
    print(f"[fig] wrote {stem.name}.pdf/.png", flush=True)


def add_panel_tag(ax, label: str, x: float = -0.11, y: float = 1.05) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes,
        fontsize=10.2, fontweight="bold", va="bottom", ha="left", color=C_INK,
    )


def style_3d_axis(ax) -> None:
    """Clean, minimal Nature-style 3D pane styling."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((0.975, 0.982, 0.990, 0.72))
        axis._axinfo["grid"]["color"] = (0.78, 0.82, 0.86, 0.55)
        axis._axinfo["grid"]["linewidth"] = 0.45
        axis._axinfo["grid"]["linestyle"] = "--"
    ax.tick_params(axis="both", which="major", labelsize=6.8, pad=1.0)
    ax.tick_params(axis="z", which="major", labelsize=6.8, pad=2.0)


def draw_half_violin(
    ax,
    data: np.ndarray,
    pos: float,
    color: str,
    side: str = "right",
    width: float = 0.34,
    alpha: float = 0.38,
    y_clip: tuple[float, float] | None = None,
    orientation: str = "vertical",
) -> None:
    """Draw a clean half-violin density lobe with crisp outline."""
    vals = np.asarray(data, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 5:
        return
    lo = y_clip[0] if y_clip else np.percentile(vals, 0.5)
    hi = y_clip[1] if y_clip else np.percentile(vals, 99.5)
    grid = np.linspace(lo, hi, 160)
    kde = gaussian_kde(vals, bw_method="scott")
    dens = kde(grid)
    dens = dens / max(dens.max(), 1e-12) * width
    sign = 1.0 if side in ("right", "top") else -1.0
    if orientation == "vertical":
        ax.fill_betweenx(grid, pos, pos + sign * dens, color=color, alpha=alpha, lw=0)
        ax.plot(pos + sign * dens, grid, color=color, lw=1.0)
    else:
        ax.fill_between(grid, pos, pos + sign * dens, color=color, alpha=alpha, lw=0)
        ax.plot(grid, pos + sign * dens, color=color, lw=1.0)


def plot_iso_f1_contours(ax, levels=(0.2, 0.4, 0.6, 0.8)) -> None:
    """Add faint academic iso-F1 reference curves to a Precision-Recall axis."""
    rec_g = np.linspace(0.01, 1.0, 200)
    for f1 in levels:
        denom = 2.0 * rec_g - f1
        mask = denom > 0.01
        pr_g = (f1 * rec_g[mask]) / denom[mask]
        valid = (pr_g >= 0) & (pr_g <= 1.0)
        ax.plot(rec_g[mask][valid], pr_g[valid], color="#C8D0D8", lw=0.65, ls=":", zorder=0)
        # Label near right edge
        idx = np.argmin(np.abs(rec_g[mask][valid] - 0.82))
        if valid.any():
            px, py = rec_g[mask][valid][idx], pr_g[valid][idx]
            if 0.08 < py < 0.92:
                ax.text(px, py + 0.018, f"F1={f1:.1f}", fontsize=5.6, color="#8A96A3", va="bottom", ha="center")


# =========================================================================
# 1. Upgraded Real-Data Mini Thumbnails for Vaswani-Style TikZ Figures 1-5
# =========================================================================
def make_mini_assets() -> None:
    set_pub_style(scale=1.02)

    # (1) Real synchronized 4s PPG & ECG waveform thumbnail (Fig 1 QESF)
    wf = np.load(DIAG_DIR / "sample_waveform_for_tikz.npz", allow_pickle=False)
    t = np.arange(len(wf["ppg"])) / 125.0
    sl = slice(0, 500)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.2, 1.65), sharex=True, gridspec_kw={"hspace": 0.22})
    a1.fill_between(t[sl], wf["ppg"][sl], -2.2, color=C_TEAL, alpha=0.12)
    a1.plot(t[sl], wf["ppg"][sl], color=C_TEAL, lw=1.15)
    a1.set_ylabel("PPG (z)", fontsize=7.3, color=C_TEAL, fontweight="bold")
    a1.set_yticks([-2, 0, 2])
    a1.set_ylim(-2.4, 2.5)
    a1.grid(False)
    a1.set_title(f"MIMIC-BP test sample (SBP/DBP = {wf['y_reg'][0]:.0f}/{wf['y_reg'][1]:.0f} mmHg)", fontsize=7.4, pad=3)

    a2.plot(t[sl], wf["ecg"][sl], color=C_CRIMSON, lw=1.05)
    a2.set_ylabel("ECG (z)", fontsize=7.3, color=C_CRIMSON, fontweight="bold")
    a2.set_xlabel("Time (s)", fontsize=7.3)
    a2.set_yticks([-2, 0, 2])
    a2.set_ylim(-2.6, 3.2)
    a2.grid(False)
    save_both(fig, MINI_OUT / "mini_ppg_ecg_waveforms")

    # (2) Real QESF sparse expert router allocation across BP stages (Fig 1 QESF)
    m_npz = np.load(MIMIC_DIR / "complete_pipeline_predictions.npz", allow_pickle=False)
    alpha = m_npz["alpha_A"]
    y_cls = m_npz["y_cls"]
    mat = np.array([alpha[y_cls == c].mean(axis=0) for c in range(4)])
    fig, ax = plt.subplots(figsize=(2.95, 1.72))
    ax.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=max(0.65, mat.max() + 0.05), aspect="auto")
    ax.set_xticks(range(4))
    ax.set_xticklabels(["PPG", "ECG", "Joint", "Cross"], fontsize=7.4)
    ax.set_yticks(range(4))
    ax.set_yticklabels(["Norm", "Elev", "Stg 1", "Stg 2"], fontsize=7.4)
    for r in range(4):
        for c in range(4):
            val = mat[r, c]
            ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=7.0,
                    color="white" if val > 0.36 else C_INK, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Test-set mean routing weights", fontsize=7.6, pad=3)
    save_both(fig, MINI_OUT / "mini_qesf_router")

    # (3) Real URC uncertainty-decile error profile with median & mean band (Fig 2 URC)
    dec = pd.read_csv(DIAG_DIR / "uncertainty_deciles.csv")
    usum = json.loads((DIAG_DIR / "uncertainty_summary.json").read_text())
    fig, ax = plt.subplots(figsize=(2.95, 1.72))
    ax.fill_between(dec["decile"], dec["median_ae_sbp"], dec["mae_sbp"], color=C_NAVY, alpha=0.14)
    ax.plot(dec["decile"], dec["mae_sbp"], "o-", color=C_NAVY, lw=1.45, ms=3.5, label="SBP MAE")
    ax.plot(dec["decile"], dec["median_ae_sbp"], "--", color=C_SKY, lw=1.0, label="SBP med.")
    ax.plot(dec["decile"], dec["mae_dbp"], "s-", color=C_TEAL, lw=1.4, ms=3.2, label="DBP MAE")
    ax.set_xlabel("Uncertainty decile (D1–D10)", fontsize=7.3)
    ax.set_ylabel("Error (mmHg)", fontsize=7.3)
    ax.set_xticks([1, 3, 5, 7, 10])
    ax.set_ylim(4.5, 12.2)
    ax.set_title(f"Error vs. uncertainty ($\\rho$={usum['spearman_unc_ae_sbp']:.3f})", fontsize=7.5, pad=3)
    ax.legend(loc="upper left", fontsize=5.9, ncol=2, columnspacing=0.6, handlelength=1.2)
    save_both(fig, MINI_OUT / "mini_urc_unc_deciles")

    # (4) Real ADBF Stage-2 PR curve with iso-F1 contours & val-tuned ops (Fig 3 ADBF)
    p_s2 = m_npz["uaqm_k10_pfused"][:, 3]
    y_s2 = (y_cls == 3).astype(int)
    prec, rec, _ = precision_recall_curve(y_s2, p_s2)
    ap = average_precision_score(y_s2, p_s2)
    sc = pd.read_csv(MIMIC_DIR / "clinical_screening_thresholds.csv")
    sc_s2 = sc[(sc["system"] == "UAQM-MedFuse (k=10)") & (sc["target"] == "Stage 2")]
    fig, ax = plt.subplots(figsize=(3.05, 1.85))
    plot_iso_f1_contours(ax, levels=(0.2, 0.4, 0.6))
    ax.fill_between(rec, prec, y_s2.mean(), where=(prec >= y_s2.mean()), color=C_NAVY, alpha=0.10)
    ax.plot(rec, prec, color=C_NAVY, lw=1.6, label=f"Stage 2 (AP={ap:.3f})")
    ax.axhline(y_s2.mean(), color=C_SLATE, ls=":", lw=0.95, label=f"Prev.={y_s2.mean():.3f}")
    for op, mk, col, lbl in [
        ("default_argmax", "o", C_SLATE, "Argmax"),
        ("val_f1_opt", "s", C_TEAL, "Val F1"),
        ("val_recall_80", "^", C_CRIMSON, "Val R80"),
    ]:
        row = sc_s2[sc_s2["operating_point"] == op].iloc[0]
        ax.scatter([row["recall_sensitivity"]], [row["precision_ppv"]], marker=mk, s=36,
                   color=col, zorder=5, edgecolor="white", lw=0.6, label=lbl)
    ax.set_xlabel("Recall (Sensitivity)", fontsize=7.3)
    ax.set_ylabel("Precision (PPV)", fontsize=7.3)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title("Strict test Stage-2 PR frontier", fontsize=7.6, pad=3)
    ax.legend(loc="upper right", fontsize=5.8, ncol=2, columnspacing=0.5, handletextpad=0.3)
    save_both(fig, MINI_OUT / "mini_adbf_stage2_pr")

    # (5) Real TBC BP-range signed bias shift as paired horizontal dumbbells (Fig 4 TBC)
    rb = pd.read_csv(DIAG_DIR / "bp_range_breakdown.csv")
    rb_sbp = rb[rb["target"] == "SBP"]
    bins = ["<100", "100-119", "120-129", "130-139", "140-159", ">=160"]
    b_lbl = ["<100", "100–119", "120–129", "130–139", "140–159", "≥160"]
    b_no = [rb_sbp[(rb_sbp["system"] == "UAQM-MedFuse w/o TBC") & (rb_sbp["bin"] == b)]["bias"].values[0] for b in bins]
    b_on = [rb_sbp[(rb_sbp["system"] == "UAQM-MedFuse (k=10)") & (rb_sbp["bin"] == b)]["bias"].values[0] for b in bins]
    y_pos = np.arange(len(bins))
    fig, ax = plt.subplots(figsize=(3.15, 1.85))
    ax.axvspan(-5, 5, color=C_TEAL, alpha=0.09, zorder=0)
    ax.axvline(0, color="#263238", lw=0.8)
    for yi, x0, x1 in zip(y_pos, b_no, b_on):
        ax.plot([x0, x1], [yi, yi], color=C_CORAL if abs(x1) < abs(x0) else C_SLATE, lw=1.6, zorder=2)
    ax.scatter(b_no, y_pos, s=26, color=C_LSLATE, edgecolor="#37474F", lw=0.7, zorder=3, label="w/o TBC")
    ax.scatter(b_on, y_pos, s=30, color=C_CORAL, edgecolor="white", lw=0.5, zorder=4, label="+TBC")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(b_lbl, fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlabel("Signed SBP bias: Est. − Ref. (mmHg)", fontsize=7.1)
    ax.set_xlim(-41, 14)
    ax.set_title("Upper-tail bias shift (strict test)", fontsize=7.5, pad=3)
    ax.legend(loc="upper left", fontsize=6.2)
    save_both(fig, MINI_OUT / "mini_tbc_range_bias")

    # (6) Real POCR support-budget curve thumbnail with CI ribbon (Fig 5 POCR)
    bm = pd.read_csv(MIMIC_DIR / "support_budget_metrics.csv")
    ua = bm[bm["system"].isin(["UAQM-MedFuse (cohort-cal)", "UAQM-MedFuse (shrinkage-affine)"])].sort_values("k")
    sm = bm[bm["system"] == "Support mean (control)"].sort_values("k")
    fig, ax = plt.subplots(figsize=(2.9, 1.72))
    ax.fill_between(ua["k"], ua["mae_sbp_ci_low"], ua["mae_sbp_ci_high"], color=C_NAVY, alpha=0.14)
    ax.plot(ua["k"], ua["mae_sbp"], "o-", color=C_NAVY, lw=1.55, ms=3.8, label="UAQM-MedFuse")
    ax.plot(sm["k"], sm["mae_sbp"], "s--", color=C_CORAL, lw=1.35, ms=3.6, label="Support mean")
    ax.set_xlabel("Support labels $k$", fontsize=7.3)
    ax.set_ylabel("SBP MAE (mmHg)", fontsize=7.3)
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_ylim(8.6, 16.0)
    ax.set_title("Calibration vs. personalization", fontsize=7.5, pad=3)
    ax.legend(loc="upper right", fontsize=6.2)
    save_both(fig, MINI_OUT / "mini_pocr_budget")

    # (7) Real POCR 5+5 disjoint empirical coverage thumbnail with shaded zones (Fig 5 POCR)
    cf_m = pd.read_csv(MIMIC_DIR / "independent_conformal_5plus5.csv")
    cf_v = pd.read_csv(VITAL_DIR / "independent_conformal_5plus5.csv")
    fig, ax = plt.subplots(figsize=(2.9, 1.72))
    gx = np.linspace(78, 98, 40)
    ax.fill_between(gx, gx, 100, color=C_TEAL, alpha=0.07)
    ax.fill_between(gx, 58, gx, color=C_CRIMSON, alpha=0.05)
    nom = cf_m["nominal_coverage"] * 100
    ax.plot([78, 98], [78, 98], color=C_SLATE, ls=":", lw=1.0, label="Nominal")
    ax.plot(nom, cf_m["sbp_coverage"] * 100, "o-", color=C_NAVY, lw=1.5, ms=3.8, label="MIMIC SBP")
    ax.plot(nom, cf_v["sbp_coverage"] * 100, "^--", color=C_CRIMSON, lw=1.4, ms=3.8, label="VitalDB SBP")
    ax.set_xlabel("Nominal coverage (%)", fontsize=7.3)
    ax.set_ylabel("Empirical cov. (%)", fontsize=7.3)
    ax.set_xlim(78, 97)
    ax.set_ylim(58, 100)
    ax.set_title("Disjoint 5+5 coverage audit", fontsize=7.5, pad=3)
    ax.legend(loc="lower right", fontsize=6.1)
    save_both(fig, MINI_OUT / "mini_pocr_conformal")


# =========================================================================
# 2. Redesigned Non-Homogenous 2D + Real 3D Main Manuscript Figures (6 - 13)
# =========================================================================
def make_fig06_split_distribution() -> None:
    """Figure 6: Horizontal 100% stacked cohort composition + Bivariate 2D KDE (SBP x DBP) with marginals."""
    set_pub_style()
    m_npz = np.load(MIMIC_DIR / "complete_pipeline_predictions.npz", allow_pickle=False)
    v_npz = np.load(VITAL_DIR / "complete_pipeline_predictions.npz", allow_pickle=False)
    cache_dir = RES_ROOT / "cache"

    sys.path.insert(0, str(REPO_ROOT / "src"))
    import aqm_bp_shared_v11_protocol as v11
    import revision_runtime as rt

    cfg = rt.strict_cfg("optlong", os.environ.get("UAQM_MIMIC_BP_ROOT", "./data/MIMIC-BP"), device="cpu")
    splits = rt.assert_disjoint(Path(os.environ.get("UAQM_OUTPUT_ROOT", str(REPO_ROOT / "outputs"))) / rt.SPLIT_NAME)
    tr_ds = v11.IndexedMIMICBPDataset(cfg, splits["train"], cfg.CROP_LEN, mode="eval", seed=42)
    tr_cls = np.asarray(tr_ds.sample_classes, dtype=np.int64)

    parts = [
        ("MIMIC Train\n(1,067 subj.)", tr_cls),
        ("Val Support\n(229 subj.)", np.load(cache_dir / "bundle_mimic_val_support.npz")["y_cls"]),
        ("Val Query\n(229 subj.)", np.load(cache_dir / "bundle_mimic_val_query.npz")["y_cls"]),
        ("Test Support\n(228 subj.)", np.load(cache_dir / "bundle_mimic_test_support.npz")["y_cls"]),
        ("Test Query\n(228 subj.)", m_npz["y_cls"]),
        ("VitalDB Ext.\n(177 cases)", v_npz["y_cls"]),
    ]

    fig = plt.figure(figsize=(8.4, 3.45))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.12], wspace=0.32)

    # (a) Horizontal 100% stacked proportion bar chart with total-N badges
    ax1 = fig.add_subplot(outer[0])
    y_pos = np.arange(len(parts))
    left = np.zeros(len(parts))
    pcts_all = np.array([100.0 * np.bincount(c, minlength=4) / len(c) for _, c in parts])
    totals = [len(c) for _, c in parts]

    for ci, (cname, col) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        vals = pcts_all[:, ci]
        ax1.barh(y_pos, vals, left=left, height=0.60, color=col, edgecolor="white", lw=0.7, label=cname)
        for yi, v in enumerate(vals):
            if v >= 6.5:
                ax1.text(
                    left[yi] + v / 2.0, yi, f"{v:.1f}%",
                    ha="center", va="center",
                    color="white" if ci in (0, 1, 3) else C_INK,
                    fontsize=5.7 if v < 8.5 else 6.6, fontweight="bold",
                )
        left += vals

    for yi, n_tot in enumerate(totals):
        ax1.text(101.5, yi, f"n={n_tot:,}", va="center", ha="left", fontsize=6.6, color=C_SLATE, fontweight="bold")
    ax1.axhline(4.5, color="#7F8C8D", ls="--", lw=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([p[0] for p in parts], fontsize=7.0)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 121)
    ax1.set_xticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("Segment proportion (%)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=4, fontsize=6.9, columnspacing=0.9, handletextpad=0.4)
    add_panel_tag(ax1, "(a)", x=-0.16, y=1.08)

    # (b) Bivariate 2D KDE contour (Ref SBP x Ref DBP) with marginal densities & ACC/AHA lines
    inner = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[1],
        width_ratios=[4.2, 1.0], height_ratios=[1.0, 4.2],
        wspace=0.06, hspace=0.06,
    )
    ax_main = fig.add_subplot(inner[1, 0])
    ax_top = fig.add_subplot(inner[0, 0], sharex=ax_main)
    ax_right = fig.add_subplot(inner[1, 1], sharey=ax_main)

    m_sbp, m_dbp = m_npz["y_true"][:, 0], m_npz["y_true"][:, 1]
    v_sbp, v_dbp = v_npz["y_true"][:, 0], v_npz["y_true"][:, 1]

    # Compute 2D KDE on clean physiological grid (subsample VitalDB deterministically for speed)
    rng = np.random.default_rng(42)
    v_idx = rng.choice(len(v_sbp), size=min(6000, len(v_sbp)), replace=False)
    xg = np.linspace(72, 178, 85)
    yg = np.linspace(38, 108, 75)
    XX, YY = np.meshgrid(xg, yg)
    coords = np.vstack([XX.ravel(), YY.ravel()])

    kde_m = gaussian_kde(np.vstack([m_sbp, m_dbp]))
    zm = kde_m(coords).reshape(XX.shape)
    kde_v = gaussian_kde(np.vstack([v_sbp[v_idx], v_dbp[v_idx]]))
    zv = kde_v(coords).reshape(XX.shape)

    # Filled navy contours for MIMIC-BP, crisp terracotta contour lines for VitalDB
    lv_m = np.linspace(zm.max() * 0.12, zm.max() * 0.96, 6)
    ax_main.contourf(XX, YY, zm, levels=lv_m, cmap="PuBu", alpha=0.82)
    ax_main.contour(XX, YY, zm, levels=lv_m, colors=[C_NAVY], linewidths=0.65, alpha=0.85)
    lv_v = np.linspace(zv.max() * 0.14, zv.max() * 0.92, 5)
    ax_main.contour(XX, YY, zv, levels=lv_v, colors=[C_CORAL], linewidths=1.05, linestyles="--")

    # ACC/AHA clinical quadrant markers
    ax_main.axvline(120, color=C_SLATE, ls=":", lw=0.75)
    ax_main.axvline(140, color=C_CRIMSON, ls="--", lw=0.85, alpha=0.85)
    ax_main.axhline(80, color=C_SLATE, ls=":", lw=0.75)
    ax_main.axhline(90, color=C_CRIMSON, ls="--", lw=0.85, alpha=0.85)
    ax_main.text(141.5, 103.5, "Stage 2\n(≥140 / ≥90)", fontsize=6.2, color=C_CRIMSON, fontweight="bold", va="top")
    ax_main.text(
        75.5, 98.5, "Normal\n(<120 / <80)", fontsize=6.2, color=C_NAVY, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.80),
    )

    # Proxy legend handles
    h_m = mpatches.Patch(facecolor="#74A9CF", edgecolor=C_NAVY, lw=0.7, label="MIMIC-BP test")
    h_v = plt.Line2D([0], [0], color=C_CORAL, lw=1.2, ls="--", label="VitalDB ext.")
    ax_main.legend(handles=[h_m, h_v], loc="lower right", fontsize=6.4, handlelength=1.4)
    ax_main.set_xlabel("Reference SBP (mmHg)")
    ax_main.set_ylabel("Reference DBP (mmHg)")
    ax_main.set_xlim(72, 178)
    ax_main.set_ylim(38, 108)

    # Marginal top (SBP KDE)
    s_grid = np.linspace(72, 178, 180)
    ax_top.fill_between(s_grid, gaussian_kde(m_sbp)(s_grid), color=C_NAVY, alpha=0.30)
    ax_top.plot(s_grid, gaussian_kde(m_sbp)(s_grid), color=C_NAVY, lw=1.15)
    ax_top.plot(s_grid, gaussian_kde(v_sbp[v_idx])(s_grid), color=C_CORAL, lw=1.15, ls="--")
    ax_top.axvline(140, color=C_CRIMSON, ls="--", lw=0.7, alpha=0.7)
    ax_top.axis("off")
    ax_top.text(-0.15, 1.05, "(b)", transform=ax_top.transAxes, fontsize=10.2, fontweight="bold", color=C_INK)

    # Marginal right (DBP KDE)
    d_grid = np.linspace(38, 108, 150)
    ax_right.fill_betweenx(d_grid, gaussian_kde(m_dbp)(d_grid), color=C_NAVY, alpha=0.30)
    ax_right.plot(gaussian_kde(m_dbp)(d_grid), d_grid, color=C_NAVY, lw=1.15)
    ax_right.plot(gaussian_kde(v_dbp[v_idx])(d_grid), d_grid, color=C_CORAL, lw=1.15, ls="--")
    ax_right.axhline(90, color=C_CRIMSON, ls="--", lw=0.7, alpha=0.7)
    ax_right.axis("off")

    save_both(fig, FIG_OUT / "Fig_06_split_class_distribution")


def make_fig07_support_budget_and_tracking() -> None:
    """Figure 7: Shaded CI budget curve + paired excursion dumbbells + subject-gain raincloud."""
    set_pub_style()
    bm = pd.read_csv(MIMIC_DIR / "support_budget_metrics.csv")
    trk = json.loads((MIMIC_DIR / "within_subject_tracking_summary.json").read_text())
    subj = pd.read_csv(MIMIC_DIR / "within_subject_per_subject.csv")

    fig = plt.figure(figsize=(8.6, 3.15))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.02, 1.08], wspace=0.34)

    # (a) Support budget SBP & DBP MAE with 95% CI ribbons & k=0 annotation
    ax = fig.add_subplot(gs[0])
    ua = bm[bm["system"].isin(["UAQM-MedFuse (cohort-cal)", "UAQM-MedFuse (shrinkage-affine)"])].sort_values("k")
    sm = bm[bm["system"] == "Support mean (control)"].sort_values("k")
    li = bm[bm["system"] == "Last indexed support (control)"].sort_values("k")
    raw_opt = bm[bm["system"] == "optlong_raw"].iloc[0]

    ax.fill_between(ua["k"], ua["mae_sbp_ci_low"], ua["mae_sbp_ci_high"], color=C_NAVY, alpha=0.14)
    ax.plot(ua["k"], ua["mae_sbp"], "o-", color=C_NAVY, lw=1.7, label="UAQM SBP")
    ax.plot(sm["k"], sm["mae_sbp"], "s--", color=C_CORAL, lw=1.35, label="Supp. mean SBP")
    ax.plot(li["k"], li["mae_sbp"], "^:", color=C_SLATE, lw=1.05, label="Last-idx SBP")
    ax.scatter([0], [raw_opt["mae_sbp"]], marker="X", s=46, color=C_CRIMSON, zorder=6, label="Raw anchor (k=0)")
    delta_k0 = float(ua.iloc[0]["mae_sbp"] - raw_opt["mae_sbp"])
    ax.annotate(
        "", xy=(0.0, float(ua.iloc[0]["mae_sbp"]) + 0.4), xytext=(0.0, float(raw_opt["mae_sbp"]) - 0.5),
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=1.0, ls="--"),
    )
    ax.text(0.35, 0.5 * (float(ua.iloc[0]["mae_sbp"]) + float(raw_opt["mae_sbp"])), f"{delta_k0:+.2f}\ncohort cal.", fontsize=6.0, color=C_CRIMSON, fontweight="bold", va="center")

    ax.fill_between(ua["k"], ua["mae_dbp_ci_low"], ua["mae_dbp_ci_high"], color=C_TEAL, alpha=0.12)
    ax.plot(ua["k"], ua["mae_dbp"], "o-", color=C_TEAL, lw=1.45, ms=3.6, label="UAQM DBP")
    ax.plot(sm["k"], sm["mae_dbp"], "s--", color=C_PLUM, lw=1.15, ms=3.2, label="Supp. mean DBP")

    ax.set_xlabel("Labelled support segments ($k$)")
    ax.set_ylabel("MAE (mmHg)")
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_ylim(4.6, 22.8)
    ax.set_xlim(-0.5, 10.6)
    ax.legend(loc="upper right", fontsize=5.8, handlelength=1.4)
    add_panel_tag(ax, "(a)", y=1.11)

    # (b) Paired Horizontal Dumbbell Excursion Chart (Support Mean -> UAQM-MedFuse)
    ax = fig.add_subplot(gs[1])
    exc = trk["excursions"]
    keys = ["abs_delta_sbp_ge_5", "abs_delta_sbp_ge_10", "abs_delta_sbp_ge_15", "abs_delta_sbp_ge_20"]
    ylbls = ["≥5\n(2,985)", "≥10\n(1,787)", "≥15\n(1,055)", "≥20\n(528)"]
    y_pos = np.arange(len(keys))
    sm_vals = [exc[k]["support_mean_mae_sbp"] for k in keys]
    ua_vals = [exc[k]["model_mae_sbp"] for k in keys]
    gains = [exc[k]["mae_gain_sbp"] for k in keys]
    dirs = [100.0 * exc[k]["directional_agreement"] for k in keys]

    for yi, x_sm, x_ua, g, d in zip(y_pos, sm_vals, ua_vals, gains, dirs):
        ax.annotate(
            "", xy=(x_ua + 0.35, yi), xytext=(x_sm - 0.35, yi),
            arrowprops=dict(arrowstyle="-|>", color=C_TEAL, lw=1.7, mutation_scale=10),
        )
        tx = max(16.0, 0.5 * (x_sm + x_ua)) if yi == 0 else min(24.8, 0.5 * (x_sm + x_ua))
        ax.text(
            tx, yi - 0.24, f"−{g:.2f} mmHg ({d:.0f}% dir.)",
            ha="center", va="bottom", fontsize=6.0, color=C_NAVY, fontweight="bold",
        )
    ax.scatter(sm_vals, y_pos, s=42, marker="s", color=C_CORAL, edgecolor="white", lw=0.6, zorder=5, label="Support mean")
    ax.scatter(ua_vals, y_pos, s=46, marker="o", color=C_NAVY, edgecolor="white", lw=0.6, zorder=5, label="UAQM-MedFuse")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(ylbls, fontsize=6.8)
    ax.invert_yaxis()
    ax.set_xlabel("Excursion SBP MAE (mmHg)")
    ax.set_ylabel(r"Excursion $|\Delta\mathrm{SBP}|$ (mmHg)")
    ax.set_xlim(11.0, 30.2)
    ax.set_ylim(3.55, -0.78)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", fontsize=6.1, handletextpad=0.3)
    add_panel_tag(ax, "(b)", y=1.11)

    # (c) Subject-Level Raincloud / Jittered Gain + Quartile Summary across Q1-Q4
    ax = fig.add_subplot(gs[2])
    qs = trk["lability_quartiles"]
    # Assign exact quartile membership matching within_subject_tracking_analysis (sorted by sbp_sd)
    subj_sorted = subj.sort_values("sbp_sd").reset_index(drop=True)
    n_s = len(subj_sorted)
    q_slices = [subj_sorted.iloc[i * n_s // 4 : (i + 1) * n_s // 4] for i in range(4)]

    rng = np.random.default_rng(7)
    ax.axhline(0.0, color="#263238", ls="--", lw=0.85, zorder=1)
    for qi, (qdf, qmeta) in enumerate(zip(q_slices, qs)):
        vals = qdf["gain_sbp"].values
        col = C_SLATE if qmeta["mae_gain_sbp"] < 0 else C_TEAL
        draw_half_violin(ax, vals, pos=qi + 0.05, color=col, side="right", width=0.33, alpha=0.32, y_clip=(-3.2, 4.4))
        jit = qi - 0.12 + rng.uniform(-0.08, 0.08, size=len(vals))
        vals_vis = np.clip(vals, -3.1, 4.3)
        ax.scatter(jit, vals_vis, s=8, color=col, alpha=0.48, edgecolors="none", zorder=2)
        q25, q50, q75 = np.percentile(vals, [25, 50, 75])
        ax.plot([qi, qi], [q25, q75], color=C_INK, lw=1.8, zorder=4)
        ax.scatter([qi], [qmeta["mae_gain_sbp"]], marker="D", s=34, color=C_CRIMSON if qi == 3 else C_NAVY,
                   edgecolor="white", lw=0.6, zorder=5)
        ax.text(
            qi, 4.55, f"{qmeta['mae_gain_sbp']:+.2f}\n({qmeta['pct_subjects_improved']:.0f}%)",
            ha="center", va="bottom", fontsize=6.1, fontweight="bold",
            color=C_CRIMSON if qi == 3 else C_INK,
        )

    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{q['quartile']}\n({q['sbp_sd_min']:.0f}–{q['sbp_sd_max']:.0f})" for q in qs], fontsize=6.6)
    ax.set_xlabel("Subject SBP SD quartile (mmHg)")
    ax.set_ylabel("Per-subject SBP gain (mmHg)")
    ax.set_xlim(-0.48, 3.58)
    ax.set_ylim(-3.3, 5.75)
    h_mean = plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=C_NAVY, markersize=5.2, label="Quartile mean")
    h_iqr = plt.Line2D([0], [0], color=C_INK, lw=1.8, label="Subject IQR")
    ax.legend(handles=[h_mean, h_iqr], loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, fontsize=5.9, handlelength=1.1, columnspacing=0.9)
    add_panel_tag(ax, "(c)", y=1.11)

    save_both(fig, FIG_OUT / "Fig_07_support_budget_and_tracking")


def make_fig08_agreement_and_range_bias() -> None:
    """Figure 8: 2D KDE Scatter + Bland-Altman w/ local drift + REAL 3D Joint SBPxDBP Error Surface + Forest Bias."""
    set_pub_style()
    m_npz = np.load(MIMIC_DIR / "complete_pipeline_predictions.npz", allow_pickle=False)
    y_true = m_npz["y_true"]
    y_pred = m_npz["uaqm_k10_pred"]
    rb = pd.read_csv(DIAG_DIR / "bp_range_breakdown.csv")

    fig = plt.figure(figsize=(8.6, 6.45))
    outer = gridspec.GridSpec(2, 2, wspace=0.34, hspace=0.40)

    # (a) Density Scatter with Marginal Histograms & +-15 mmHg clinical corridor
    inner_a = gridspec.GridSpecFromSubplotSpec(
        2, 2, subplot_spec=outer[0, 0],
        width_ratios=[4.3, 0.9], height_ratios=[0.9, 4.3],
        wspace=0.05, hspace=0.05,
    )
    ax_a = fig.add_subplot(inner_a[1, 0])
    ax_at = fig.add_subplot(inner_a[0, 0], sharex=ax_a)
    ax_ar = fig.add_subplot(inner_a[1, 1], sharey=ax_a)

    gx = np.linspace(72, 188, 60)
    ax_a.fill_between(gx, gx - 15, gx + 15, color=C_TEAL, alpha=0.08, zorder=0, label="±15 mmHg band")
    hb = ax_a.hexbin(y_true[:, 0], y_pred[:, 0], gridsize=34, cmap="mako_r" if "mako_r" in plt.colormaps() else "YlGnBu",
                     mincnt=1, bins="log", linewidths=0.1, zorder=2)
    ax_a.plot([72, 188], [72, 188], "--", color=C_CRIMSON, lw=1.15, zorder=3, label="Identity")
    r_sbp = np.corrcoef(y_true[:, 0], y_pred[:, 0])[0, 1]
    mae_sbp = np.mean(np.abs(y_pred[:, 0] - y_true[:, 0]))
    w15 = 100.0 * np.mean(np.abs(y_pred[:, 0] - y_true[:, 0]) <= 15.0)
    ax_a.text(
        0.04, 0.94, f"MAE = {mae_sbp:.2f} mmHg\nr = {r_sbp:.3f} | ≤15: {w15:.1f}%",
        transform=ax_a.transAxes, fontsize=6.8, va="top",
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CFD8DC", alpha=0.94),
    )
    ax_a.set_xlabel("Reference SBP (mmHg)")
    ax_a.set_ylabel("Estimated SBP (mmHg)")
    ax_a.set_xlim(72, 188)
    ax_a.set_ylim(72, 188)

    ax_at.hist(y_true[:, 0], bins=28, color=C_NAVY, alpha=0.45, edgecolor="white", lw=0.3)
    ax_at.axis("off")
    ax_at.text(-0.16, 1.02, "(a)", transform=ax_at.transAxes, fontsize=10.2, fontweight="bold", color=C_INK)
    ax_ar.hist(y_pred[:, 0], bins=28, orientation="horizontal", color=C_TEAL, alpha=0.45, edgecolor="white", lw=0.3)
    ax_ar.axis("off")

    # (b) Bland-Altman with shaded 95% LoA corridor + Local Binned Drift Spline
    ax_b = fig.add_subplot(outer[0, 1])
    avg_sbp = 0.5 * (y_true[:, 0] + y_pred[:, 0])
    diff_sbp = y_pred[:, 0] - y_true[:, 0]
    bias = diff_sbp.mean()
    sd = diff_sbp.std(ddof=1)

    ax_b.axhspan(bias - 1.96 * sd, bias + 1.96 * sd, color=C_SKY, alpha=0.09, zorder=0)
    ax_b.hexbin(avg_sbp, diff_sbp, gridsize=34, cmap="PuBu", mincnt=1, bins="log", linewidths=0.1, zorder=1)
    ax_b.axhline(bias, color=C_NAVY, lw=1.25, zorder=3, label=f"Bias: {bias:+.2f}")
    ax_b.axhline(bias + 1.96 * sd, color=C_CORAL, ls="--", lw=1.0, zorder=3, label=f"±1.96 SD: [{bias-1.96*sd:+.1f}, {bias+1.96*sd:+.1f}]")
    ax_b.axhline(bias - 1.96 * sd, color=C_CORAL, ls="--", lw=1.0, zorder=3)

    # Local quantile-binned median drift trendline (reveals upper-range slope transparently)
    edges = np.quantile(avg_sbp, np.linspace(0.02, 0.98, 12))
    bx, by, bq25, bq75 = [], [], [], []
    for i in range(len(edges) - 1):
        m = (avg_sbp >= edges[i]) & (avg_sbp < edges[i + 1])
        if m.sum() >= 25:
            bx.append(np.median(avg_sbp[m]))
            by.append(np.median(diff_sbp[m]))
            bq25.append(np.percentile(diff_sbp[m], 25))
            bq75.append(np.percentile(diff_sbp[m], 75))
    ax_b.plot(bx, by, "o-", color=C_CRIMSON, lw=1.65, ms=3.2, zorder=5, label="Local median drift")
    ax_b.set_xlabel("Mean of Reference and Estimated SBP (mmHg)")
    ax_b.set_ylabel("Error: Est. − Ref. SBP (mmHg)")
    ax_b.set_xlim(76, 172)
    ax_b.set_ylim(-54, 52)
    ax_b.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, fontsize=5.9, handlelength=1.35, columnspacing=0.8)
    add_panel_tag(ax_b, "(b)", y=1.18)

    # (c) REAL 3D Joint Error Landscape: Ref SBP x Ref DBP -> Local Mean Absolute SBP Error
    ax_c = fig.add_subplot(outer[1, 0], projection="3d")
    style_3d_axis(ax_c)
    sbp_t, dbp_t = y_true[:, 0], y_true[:, 1]
    ae_sbp = np.abs(y_pred[:, 0] - sbp_t)

    # Smooth Nadaraya-Watson Gaussian kernel estimate strictly over empirically populated (SBP, DBP) domain
    sg = np.linspace(84, 164, 28)
    dg = np.linspace(46, 94, 24)
    SG, DG = np.meshgrid(sg, dg)
    Z_mae = np.full_like(SG, np.nan)
    h_s, h_d = 9.5, 6.5
    for r in range(SG.shape[0]):
        for c in range(SG.shape[1]):
            w = np.exp(-0.5 * (((sbp_t - SG[r, c]) / h_s) ** 2 + ((dbp_t - DG[r, c]) / h_d) ** 2))
            eff_n = w.sum()
            if eff_n >= 18.0:  # strictly mask unpopulated physiological corners (zero extrapolation)
                Z_mae[r, c] = np.dot(w, ae_sbp) / eff_n

    cmap_3d = matplotlib.colormaps["cividis_r"]
    norm_3d = Normalize(vmin=6.0, vmax=26.0)
    z_floor = 4.0
    Z_fill = np.where(np.isfinite(Z_mae), Z_mae, np.nan)
    surf = ax_c.plot_surface(
        SG, DG, Z_fill, cmap=cmap_3d, norm=norm_3d,
        rstride=1, cstride=1, linewidth=0.22, edgecolor=(0.2, 0.2, 0.2, 0.25),
        antialiased=True, alpha=0.93, shade=True,
    )
    # Floor contour projection showing iso-error valleys on the SBP-DBP plane
    Z_proj = np.where(np.isfinite(Z_mae), Z_mae, np.nan)
    ax_c.contourf(SG, DG, Z_proj, zdir="z", offset=z_floor, levels=np.linspace(6, 26, 9), cmap=cmap_3d, alpha=0.45)
    ax_c.set_zlim(z_floor, 28.0)
    ax_c.set_xlim(84, 164)
    ax_c.set_ylim(46, 94)
    ax_c.view_init(elev=25, azim=-132)
    ax_c.set_xlabel("Ref. SBP (mmHg)", fontsize=7.2, labelpad=3)
    ax_c.set_ylabel("Ref. DBP (mmHg)", fontsize=7.2, labelpad=3)
    ax_c.set_zlabel("SBP MAE (mmHg)", fontsize=7.2, labelpad=2)
    cbar_c = fig.colorbar(surf, ax=ax_c, shrink=0.58, aspect=15, pad=0.08)
    cbar_c.set_label("MAE (mmHg)", fontsize=6.6)
    cbar_c.ax.tick_params(labelsize=6.4)
    ax_c.text2D(-0.06, 0.99, "(c)", transform=ax_c.transAxes, fontsize=10.2, fontweight="bold", color=C_INK)

    # (d) Forest / Dot-and-Whisker Signed Bias Profile across Reference SBP strata
    ax_d = fig.add_subplot(outer[1, 1])
    rb_sbp = rb[rb["target"] == "SBP"]
    bins = ["<100", "100-119", "120-129", "130-139", "140-159", ">=160"]
    b_lbl = ["<100", "100–119", "120–129", "130–139", "140–159", "≥160"]
    y_pos = np.arange(len(bins))

    ax_d.axvspan(-5, 5, color=C_TEAL, alpha=0.09, zorder=0, label="±5 mmHg bias band")
    ax_d.axvline(0, color="#263238", lw=0.85, zorder=1)
    offsets = [-0.22, 0.0, 0.22]
    specs = [
        ("Support mean (k=10)", C_SLATE, "s", "Support mean"),
        ("UAQM-MedFuse w/o TBC", C_SKY, "^", "UAQM w/o TBC"),
        ("UAQM-MedFuse (k=10)", C_CORAL, "o", "UAQM-MedFuse (+TBC)"),
    ]
    for off, (sname, col, mk, lbl) in zip(offsets, specs):
        biases, sds = [], []
        for b in bins:
            row = rb_sbp[(rb_sbp["system"] == sname) & (rb_sbp["bin"] == b)].iloc[0]
            biases.append(row["bias"])
            sds.append(row["sd"] / np.sqrt(max(row["n_segments"], 1)) * 1.96)
        ax_d.errorbar(
            biases, y_pos + off, xerr=sds, fmt=mk, color=col,
            ecolor=col, elinewidth=1.0, capsize=2.0, markersize=4.6,
            markeredgecolor="white", markeredgewidth=0.45, label=lbl, zorder=4,
        )
    # Direct highlight callout for upper-tail bias relief
    b_no_160 = rb_sbp[(rb_sbp["system"] == "UAQM-MedFuse w/o TBC") & (rb_sbp["bin"] == ">=160")]["bias"].values[0]
    b_on_160 = rb_sbp[(rb_sbp["system"] == "UAQM-MedFuse (k=10)") & (rb_sbp["bin"] == ">=160")]["bias"].values[0]
    ax_d.annotate(
        f"+{b_on_160 - b_no_160:.1f} mmHg\nTBC relief",
        xy=(b_on_160 + 0.8, 5.22), xytext=(-22.5, 4.95),
        fontsize=6.2, fontweight="bold", color=C_CORAL,
        arrowprops=dict(arrowstyle="->", color=C_CORAL, lw=0.9),
    )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(b_lbl, fontsize=7.1)
    ax_d.invert_yaxis()
    ax_d.set_xlabel("Signed SBP bias ± 95% SE: Est. − Ref. (mmHg)")
    ax_d.set_ylabel("Reference SBP stratum (mmHg)")
    ax_d.set_xlim(-43, 14)
    ax_d.grid(axis="y", visible=False)
    ax_d.legend(loc="upper left", fontsize=6.0, handletextpad=0.35)
    add_panel_tag(ax_d, "(d)")

    save_both(fig, FIG_OUT / "Fig_08_agreement_and_range_bias")


def make_fig09_classification_pr_screening() -> None:
    """Figure 9: Confusion Matrix + Iso-F1 PR Curves + REAL 3D Screening Frontier + Paired Stage Lift."""
    set_pub_style()
    m_npz = np.load(MIMIC_DIR / "complete_pipeline_predictions.npz", allow_pickle=False)
    y_cls = m_npz["y_cls"]
    p_fused = m_npz["uaqm_k10_pfused"]
    y_pred_cls = p_fused.argmax(axis=1)
    pc = pd.read_csv(MIMIC_DIR / "per_class_metrics.csv")
    pc_full = pc[(pc["system"] == "UAQM-MedFuse (shrinkage-affine) [prob head]") & (pc["k"] == 10)]
    pc_sm = pc[(pc["system"] == "Support mean (control)") & (pc["k"] == 10)]
    sc = pd.read_csv(MIMIC_DIR / "clinical_screening_thresholds.csv")
    sc_s2 = sc[(sc["system"] == "UAQM-MedFuse (k=10)") & (sc["target"] == "Stage 2")]

    fig = plt.figure(figsize=(8.6, 6.45))
    outer = gridspec.GridSpec(2, 2, wspace=0.33, hspace=0.40)

    # (a) Row-Normalized Confusion Matrix + Right-side Recall Strip
    inner_a = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 0], width_ratios=[4.0, 1.05], wspace=0.08)
    ax_cm = fig.add_subplot(inner_a[0])
    ax_bar = fig.add_subplot(inner_a[1], sharey=ax_cm)

    cm_mat = confusion_matrix(y_cls, y_pred_cls, labels=[0, 1, 2, 3])
    cm_norm = cm_mat / np.maximum(cm_mat.sum(axis=1, keepdims=True), 1)
    ax_cm.imshow(cm_norm, cmap="GnBu", vmin=0, vmax=0.95, aspect="auto")
    for r in range(4):
        for c in range(4):
            ax_cm.text(
                c, r, f"{cm_norm[r, c]*100:.1f}%\n({cm_mat[r, c]})",
                ha="center", va="center", fontsize=6.5,
                color="white" if cm_norm[r, c] > 0.50 else C_INK, fontweight="bold",
            )
    ax_cm.set_xticks(range(4))
    ax_cm.set_xticklabels(CLASS_NAMES, fontsize=7.2)
    ax_cm.set_yticks(range(4))
    ax_cm.set_yticklabels(CLASS_NAMES, fontsize=7.2)
    ax_cm.set_xlabel("Predicted BP stage")
    ax_cm.set_ylabel("Reference BP stage")
    ax_cm.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_cm.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_cm.grid(which="minor", color="white", linestyle="-", linewidth=1.3)
    ax_cm.grid(which="major", visible=False)
    ax_cm.tick_params(which="minor", length=0)
    add_panel_tag(ax_cm, "(a)", x=-0.16, y=1.06)

    recalls = np.diag(cm_norm) * 100.0
    ax_bar.barh(range(4), recalls, height=0.56, color=CLASS_COLORS, alpha=0.88, edgecolor="none")
    for r, val in enumerate(recalls):
        ax_bar.text(val + 2.5, r, f"{val:.0f}%", va="center", ha="left", fontsize=6.4, fontweight="bold", color=C_INK)
    ax_bar.set_xlim(0, 122)
    ax_bar.set_xticks([0, 50, 100])
    ax_bar.set_xlabel("Recall %", fontsize=7.2)
    ax_bar.tick_params(axis="y", left=False, labelleft=False)
    ax_bar.grid(axis="y", visible=False)

    # (b) Multi-Class Precision-Recall Curves with Iso-F1 Contours
    ax_pr = fig.add_subplot(outer[0, 1])
    plot_iso_f1_contours(ax_pr, levels=(0.2, 0.4, 0.6, 0.8))
    lstyles = ["-", "--", "-.", "-"]
    for c, (cname, col, ls) in enumerate(zip(CLASS_NAMES, CLASS_COLORS, lstyles)):
        yb = (y_cls == c).astype(int)
        pr, rc, _ = precision_recall_curve(yb, p_fused[:, c])
        ap = average_precision_score(yb, p_fused[:, c])
        ax_pr.plot(rc, pr, color=col, lw=1.75 if c == 3 else 1.45, ls=ls,
                   label=f"{cname} (AP={ap:.3f}, prev={yb.mean():.2f})")
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (PPV)")
    ax_pr.set_xlim(0, 1.02)
    ax_pr.set_ylim(0, 1.02)
    ax_pr.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, fontsize=5.7, handlelength=1.3, columnspacing=0.65)
    add_panel_tag(ax_pr, "(b)", y=1.18)

    # (c) REAL 3D Clinical Screening Frontier: Alert Rate (%) x Stage-2 Recall (%) x PPV (%)
    ax_3d = fig.add_subplot(outer[1, 0], projection="3d")
    style_3d_axis(ax_3d)
    y_s2 = (y_cls == 3).astype(int)
    p_s2 = p_fused[:, 3]
    thrs = np.quantile(p_s2, np.linspace(0.55, 0.996, 140))
    al_c, rc_c, pp_c = [], [], []
    for t in thrs:
        pred_pos = p_s2 >= t
        if pred_pos.sum() < 5:
            continue
        tp = int(((pred_pos) & (y_s2 == 1)).sum())
        al_c.append(100.0 * pred_pos.mean())
        rc_c.append(100.0 * tp / max(y_s2.sum(), 1))
        pp_c.append(100.0 * tp / max(pred_pos.sum(), 1))
    al_c, rc_c, pp_c = np.array(al_c), np.array(rc_c), np.array(pp_c)

    # Color-graded 3D empirical screening trajectory + floor/wall projections
    ax_3d.plot(al_c, rc_c, pp_c, color=C_NAVY, lw=2.1, zorder=4)
    ax_3d.plot(al_c, rc_c, np.zeros_like(pp_c), color="#AEB6BF", lw=1.0, ls="--", alpha=0.8)  # floor projection
    ax_3d.plot(np.full_like(al_c, 45.0), rc_c, pp_c, color="#D5D8DC", lw=0.9, ls=":", alpha=0.8)  # back wall

    # Pin audited validation-frozen operating points with vertical drop-stems
    op_specs = [
        ("default_argmax", "Argmax", C_SLATE, "o", (-2, 4)),
        ("val_f1_opt", "Val F1", C_TEAL, "s", (2, 4)),
        ("val_f2_opt", "Val F2", C_OCHRE, "D", (2, 4)),
        ("val_youden_j", "Youden", C_PLUM, "P", (2, 4)),
        ("val_recall_80", "R80", C_CORAL, "^", (2, 5)),
        ("val_recall_85", "R85", C_CRIMSON, "v", (2, 4)),
    ]
    for op, lbl, col, mk, _ in op_specs:
        row = sc_s2[sc_s2["operating_point"] == op].iloc[0]
        xa = 100.0 * row["alert_rate"]
        yr = 100.0 * row["recall_sensitivity"]
        zp = 100.0 * row["precision_ppv"]
        ax_3d.plot([xa, xa], [yr, yr], [0.0, zp], color=col, lw=0.85, ls=":", alpha=0.75)
        ax_3d.scatter([xa], [yr], [zp], s=44, marker=mk, color=col, edgecolor="white", lw=0.5, zorder=6)
        if op == "default_argmax":
            ax_3d.text(xa - 2.0, yr - 4.0, zp + 10.5, f"Argmax\n({yr:.0f}%)", fontsize=5.8, fontweight="bold", color=col, ha="center")
        elif op == "val_f2_opt":
            ax_3d.text(xa + 0.5, yr - 2.0, zp + 9.5, f"Val F2\n({yr:.0f}%)", fontsize=5.8, fontweight="bold", color=col, ha="center")
        elif op == "val_recall_80":
            ax_3d.text(xa + 1.0, yr + 1.0, zp + 11.5, f"R80 ({yr:.0f}%)", fontsize=5.7, fontweight="bold", color=col, ha="center")
        elif op == "val_recall_85":
            ax_3d.text(xa + 1.5, yr + 2.0, zp + 10.5, f"R85 ({yr:.1f}%)", fontsize=5.6, fontweight="bold", color=col, ha="center")

    ax_3d.set_xlim(0, 45)
    ax_3d.set_ylim(20, 96)
    ax_3d.set_zlim(0, 88)
    ax_3d.view_init(elev=22, azim=-52)
    ax_3d.set_xlabel("Alert rate (%)", fontsize=7.0, labelpad=3)
    ax_3d.set_ylabel("Stage-2 Recall (%)", fontsize=7.0, labelpad=3)
    ax_3d.set_zlabel("PPV (%)", fontsize=7.0, labelpad=2)
    ax_3d.text2D(-0.06, 0.99, "(c)", transform=ax_3d.transAxes, fontsize=10.2, fontweight="bold", color=C_INK)

    # (d) Paired Per-Class Dumbbell Lift: Support Mean -> UAQM-MedFuse (Recall & F1)
    ax_d = fig.add_subplot(outer[1, 1])
    y_pos = np.arange(4)
    for ci in range(4):
        r_sm = pc_sm.iloc[ci]["recall"]
        r_ua = pc_full.iloc[ci]["recall"]
        f_sm = pc_sm.iloc[ci]["f1"]
        f_ua = pc_full.iloc[ci]["f1"]
        # Upper track: Recall
        ax_d.plot([r_sm, r_ua], [ci - 0.14, ci - 0.14], color=C_CRIMSON if r_ua > r_sm else C_SLATE, lw=1.8, zorder=2)
        ax_d.scatter([r_sm], [ci - 0.14], s=32, marker="s", color=C_LSLATE, edgecolor=C_SLATE, lw=0.7, zorder=3,
                     label="Supp. mean (Recall)" if ci == 0 else None)
        ax_d.scatter([r_ua], [ci - 0.14], s=38, marker="o", color=C_CRIMSON, edgecolor="white", lw=0.5, zorder=4,
                     label="UAQM ADBF (Recall)" if ci == 0 else None)
        # Lower track: F1
        ax_d.plot([f_sm, f_ua], [ci + 0.14, ci + 0.14], color=C_NAVY if f_ua > f_sm else C_SLATE, lw=1.8, zorder=2)
        ax_d.scatter([f_sm], [ci + 0.14], s=32, marker="s", color="#D6EAF8", edgecolor=C_NAVY, lw=0.7, zorder=3,
                     label="Supp. mean (F1)" if ci == 0 else None)
        ax_d.scatter([f_ua], [ci + 0.14], s=38, marker="D", color=C_NAVY, edgecolor="white", lw=0.5, zorder=4,
                     label="UAQM ADBF (F1)" if ci == 0 else None)
        if ci in (2, 3):
            ax_d.text(max(r_sm, r_ua) + 0.025, ci - 0.14, f"+{(r_ua - r_sm)*100:.1f} pp",
                      va="center", fontsize=6.3, fontweight="bold", color=C_CRIMSON)
            ax_d.text(max(f_sm, f_ua) + 0.025, ci + 0.14, f"+{(f_ua - f_sm)*100:.1f} pp",
                      va="center", fontsize=6.3, fontweight="bold", color=C_NAVY)

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([f"{n}\n(n={int(s)})" for n, s in zip(CLASS_NAMES, pc_full["support_segments"].values)], fontsize=7.0)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0.15, 1.04)
    ax_d.set_xlabel("Per-class score (Recall & F1)")
    ax_d.grid(axis="y", visible=False)
    ax_d.legend(loc="lower right", fontsize=5.9, ncol=1, handletextpad=0.35)
    add_panel_tag(ax_d, "(d)")

    save_both(fig, FIG_OUT / "Fig_09_classification_pr_recall_screening")


def make_fig10_uncertainty_and_conformal() -> None:
    """Figure 10: Half-violin uncertainty quintiles + Shaded calibration zones + Coverage-Width Pareto."""
    set_pub_style()
    m_npz = np.load(MIMIC_DIR / "complete_pipeline_predictions.npz", allow_pickle=False)
    unc = m_npz["uaqm_k10_unc"]
    ae_sbp = np.abs(m_npz["uaqm_k10_pred"][:, 0] - m_npz["y_true"][:, 0])
    usum = json.loads((DIAG_DIR / "uncertainty_summary.json").read_text())
    cf_m = pd.read_csv(MIMIC_DIR / "independent_conformal_5plus5.csv").sort_values("nominal_coverage")
    cf_v = pd.read_csv(VITAL_DIR / "independent_conformal_5plus5.csv").sort_values("nominal_coverage")

    fig = plt.figure(figsize=(8.6, 3.05))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.18, 1.0, 1.04], wspace=0.34)

    # (a) Half-Violin / Raincloud Error Distribution across Uncertainty Quintiles (Q1-Q5)
    ax = fig.add_subplot(gs[0])
    q_edges = np.quantile(unc, np.linspace(0, 1, 6))
    q_means, q_meds = [], []
    rng = np.random.default_rng(11)
    q_cols = [C_SKY, C_TEAL, C_NAVY, C_PLUM, C_CORAL]
    for qi in range(5):
        m = (unc >= q_edges[qi]) & (unc <= q_edges[qi + 1] if qi == 4 else unc < q_edges[qi + 1])
        vals = ae_sbp[m]
        q_means.append(vals.mean())
        q_meds.append(np.median(vals))
        draw_half_violin(ax, vals, pos=qi + 0.04, color=q_cols[qi], side="right", width=0.35, alpha=0.34, y_clip=(0, 38))
        sub_idx = rng.choice(len(vals), size=min(85, len(vals)), replace=False)
        ax.scatter(qi - 0.13 + rng.uniform(-0.07, 0.07, size=len(sub_idx)), np.clip(vals[sub_idx], 0, 37.5),
                   s=5.5, color=q_cols[qi], alpha=0.35, edgecolors="none")
        q25, q75 = np.percentile(vals, [25, 75])
        ax.plot([qi, qi], [q25, q75], color=C_INK, lw=1.7, zorder=4)
    ax.plot(range(5), q_means, "D-", color=C_CRIMSON, lw=1.4, ms=4.2, zorder=5, label="Quintile MAE")
    ax.plot(range(5), q_meds, "o--", color=C_INK, lw=1.1, ms=3.2, zorder=5, label="Median |err|")
    ax.text(
        0.50, 0.96, f"Spearman $\\rho$ = {usum['spearman_unc_ae_sbp']:.3f} (weak ranking)",
        transform=ax.transAxes, fontsize=6.2, va="top", ha="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CFD8DC", alpha=0.95),
    )
    ax.set_xticks(range(5))
    ax.set_xticklabels(["Q1\n(low)", "Q2", "Q3", "Q4", "Q5\n(high)"], fontsize=7.0)
    ax.set_xlabel("Uncertainty proxy quintile ($u_i$)")
    ax.set_ylabel("Absolute SBP error (mmHg)")
    ax.set_xlim(-0.45, 4.55)
    ax.set_ylim(0, 44.0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), ncol=2, fontsize=5.9, handlelength=1.3, columnspacing=0.8)
    add_panel_tag(ax, "(a)", y=1.12)

    # (b) Shaded-Zone Disjoint 5+5 Calibration Plot (Calibrated vs Under-coverage)
    ax = fig.add_subplot(gs[1])
    gx = np.linspace(78, 97, 50)
    ax.fill_between(gx, gx, 100, color=C_TEAL, alpha=0.08)
    ax.fill_between(gx, 58, gx, color=C_CRIMSON, alpha=0.06)
    ax.text(80.5, 97.0, "Calibrated", fontsize=6.3, color=C_TEAL, fontweight="bold")
    ax.text(93.3, 76.2, "Under-coverage\n(shift)", fontsize=6.1, color=C_CRIMSON, fontweight="bold", ha="center")

    nom = cf_m["nominal_coverage"] * 100
    ax.plot([78, 97], [78, 97], color=C_SLATE, ls=":", lw=1.1, label="Nominal target")
    ax.plot(nom, cf_m["sbp_coverage"] * 100, "o-", color=C_NAVY, lw=1.6, label="MIMIC SBP")
    ax.plot(nom, cf_m["dbp_coverage"] * 100, "s-", color=C_TEAL, lw=1.4, label="MIMIC DBP")
    ax.plot(nom, cf_v["sbp_coverage"] * 100, "^--", color=C_CRIMSON, lw=1.5, label="VitalDB SBP")
    ax.plot(nom, cf_v["dbp_coverage"] * 100, "v--", color=C_CORAL, lw=1.3, label="VitalDB DBP")
    ax.set_xlabel("Nominal coverage $1-\\alpha$ (%)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_xlim(78, 97)
    ax.set_ylim(58, 100)
    ax.legend(loc="lower right", fontsize=5.9, handlelength=1.4)
    add_panel_tag(ax, "(b)", y=1.12)

    # (c) Coverage-Width Pareto Frontier (Mean Interval Width vs Empirical Coverage)
    ax = fig.add_subplot(gs[2])
    ax.plot(cf_m["sbp_mean_width"], cf_m["sbp_coverage"] * 100, "o-", color=C_NAVY, lw=1.6, label="MIMIC SBP")
    ax.plot(cf_m["dbp_mean_width"], cf_m["dbp_coverage"] * 100, "s-", color=C_TEAL, lw=1.45, label="MIMIC DBP")
    ax.plot(cf_v["sbp_mean_width"], cf_v["sbp_coverage"] * 100, "^--", color=C_CRIMSON, lw=1.55, label="VitalDB SBP")
    ax.plot(cf_v["dbp_mean_width"], cf_v["dbp_coverage"] * 100, "v--", color=C_CORAL, lw=1.35, label="VitalDB DBP")
    ax.axhline(95.0, color=C_SLATE, ls=":", lw=0.85)
    ax.axhline(90.0, color=C_LSLATE, ls=":", lw=0.75)

    # Pin 95% nominal endpoints cleanly
    m95 = cf_m.iloc[-1]
    v95 = cf_v.iloc[-1]
    ax.annotate(f"95% nom.\n({m95['sbp_mean_width']:.1f} mmHg)", xy=(m95["sbp_mean_width"], m95["sbp_coverage"] * 100),
                xytext=(40.5, 96.4), fontsize=5.7, color=C_NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75))
    ax.annotate(f"95% nom.\n({v95['sbp_mean_width']:.1f} mmHg)", xy=(v95["sbp_mean_width"], v95["sbp_coverage"] * 100),
                xytext=(69.0, 74.5), fontsize=5.7, color=C_CRIMSON, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.75))
    ax.set_xlabel("Mean 5+5 interval width (mmHg)")
    ax.set_ylabel("Empirical coverage (%)")
    ax.set_xlim(18, 104)
    ax.set_ylim(58, 102.5)
    ax.legend(loc="lower right", fontsize=5.9, handlelength=1.4)
    add_panel_tag(ax, "(c)", y=1.12)

    save_both(fig, FIG_OUT / "Fig_10_uncertainty_and_conformal")


def make_fig11_robustness_and_quality() -> None:
    """Figure 11: REAL 3D Joint GPU Stress Surface + Dual-Track Dropout + Quality Calibration Gap."""
    set_pub_style()
    grid2d = pd.read_csv(DIAG_DIR / "joint_dropout_noise_grid_2d.csv")
    miss = pd.read_csv(DIAG_DIR / "strict_missing_modality_stress.csv")
    qdf = pd.read_csv(QUAL_CSV)

    fig = plt.figure(figsize=(9.1, 3.45))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.42, 0.96, 0.98], wspace=0.38)

    # (a) REAL 3D Joint Robustness Surface (PPG Dropout % x Gaussian Noise sigma -> Mean BP MAE)
    ax = fig.add_subplot(gs[0], projection="3d")
    style_3d_axis(ax)
    piv = grid2d.pivot(index="noise_std", columns="ppg_missing_prob", values="mae_mean")
    xs = piv.columns.values * 100.0  # 0..100% PPG dropout
    ys = piv.index.values            # 0..0.40 noise sigma
    Z_raw = piv.values               # shape (5, 5)

    # Smooth spline visual surface strictly interpolating the 25 real measured GPU points
    spl = RectBivariateSpline(ys, xs, Z_raw, kx=2, ky=2)
    xf = np.linspace(0, 100, 35)
    yf = np.linspace(0, 0.40, 35)
    XF, YF = np.meshgrid(xf, yf)
    ZF = spl(yf, xf)
    XR, YR = np.meshgrid(xs, ys)

    cmap_s = matplotlib.colormaps["magma_r"]
    norm_s = Normalize(vmin=Z_raw.min() - 0.1, vmax=Z_raw.max() + 0.2)
    z_floor = 7.0
    surf = ax.plot_surface(
        XF, YF, ZF, cmap=cmap_s, norm=norm_s,
        rstride=1, cstride=1, linewidth=0.18, edgecolor=(0.25, 0.25, 0.25, 0.22),
        antialiased=True, alpha=0.88,
    )
    ax.contourf(XF, YF, ZF, zdir="z", offset=z_floor, levels=8, cmap=cmap_s, alpha=0.40)
    # Pin all 25 real measured GPU grid points explicitly
    ax.scatter(XR.ravel(), YR.ravel(), Z_raw.ravel() + 0.04, s=13, color=C_INK, edgecolor="white", lw=0.45, zorder=6)

    # Annotate clean vs worst corner cleanly clear of all 25 data points
    z_clean = Z_raw[0, 0]
    z_worst = Z_raw[-1, -1]
    ax.text(0, 0.0, z_clean - 0.52, f"Clean: {z_clean:.2f}", fontsize=5.9, fontweight="bold", color=C_NAVY,
            ha="center", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84))
    ax.text(82, 0.36, z_worst + 0.45, f"Worst: {z_worst:.2f}", fontsize=5.9, fontweight="bold", color=C_CRIMSON,
            ha="center", bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.84))

    ax.set_xlim(0, 100)
    ax.set_ylim(0, 0.40)
    ax.set_zlim(z_floor, max(10.8, z_worst + 0.75))
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0.0, 0.2, 0.4])
    ax.view_init(elev=24, azim=-128)
    ax.set_xlabel("PPG drop (%)", fontsize=7.0, labelpad=3)
    ax.set_ylabel("Noise σ", fontsize=7.0, labelpad=3)
    ax.set_zlabel("")
    ax.text2D(-0.12, 0.56, "Mean BP MAE (mmHg)", transform=ax.transAxes, rotation=90,
              va="center", ha="center", fontsize=7.2, color=C_INK)
    ax.text2D(-0.12, 0.99, "(a)", transform=ax.transAxes, fontsize=10.2, fontweight="bold", color=C_INK)

    # (b) Dual-Track Modality Dropout Sensitivity (PPG vs ECG with shaded gap)
    ax = fig.add_subplot(gs[1])
    m_ppg = miss[miss["modality"] == "ppg"].sort_values("missing_prob")
    m_ecg = miss[miss["modality"] == "ecg"].sort_values("missing_prob")
    xp = m_ppg["missing_prob"] * 100.0
    ax.fill_between(xp, m_ecg["mae_sbp"], m_ppg["mae_sbp"], color=C_CORAL, alpha=0.14)
    ax.fill_between(xp, m_ecg["mae_dbp"], m_ppg["mae_dbp"], color=C_TEAL, alpha=0.12)
    ax.plot(xp, m_ppg["mae_sbp"], "o-", color=C_CRIMSON, lw=1.65, label="PPG drop (SBP)")
    ax.plot(xp, m_ecg["mae_sbp"], "s-", color=C_NAVY, lw=1.55, label="ECG drop (SBP)")
    ax.plot(xp, m_ppg["mae_dbp"], "o--", color=C_CORAL, lw=1.25, ms=3.4, label="PPG drop (DBP)")
    ax.plot(xp, m_ecg["mae_dbp"], "s--", color=C_TEAL, lw=1.25, ms=3.4, label="ECG drop (DBP)")

    ax.annotate(
        f"+{m_ppg['mae_sbp'].iloc[-1] - m_ppg['mae_sbp'].iloc[0]:.2f}",
        xy=(100, m_ppg["mae_sbp"].iloc[-1]), xytext=(76, 11.15),
        fontsize=6.3, fontweight="bold", color=C_CRIMSON,
        arrowprops=dict(arrowstyle="->", color=C_CRIMSON, lw=0.8),
    )
    ax.annotate(
        f"+{m_ecg['mae_sbp'].iloc[-1] - m_ecg['mae_sbp'].iloc[0]:.2f}",
        xy=(100, m_ecg["mae_sbp"].iloc[-1]), xytext=(76, 8.95),
        fontsize=6.3, fontweight="bold", color=C_NAVY,
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8),
    )
    ax.set_xlabel("Modality dropout (%)")
    ax.set_ylabel("MAE (mmHg)")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(5.2, 11.7)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.52), fontsize=5.8, handlelength=1.35)
    add_panel_tag(ax, "(b)")

    # (c) Quality-Head Calibration Gap Deviation Plot (Honest Flat-Severity Audit)
    ax = fig.add_subplot(gs[2])
    sub = qdf[qdf["modality"] == "ppg"]
    sevs = np.array([0.1, 0.4, 0.7])
    targets = 1.0 - sevs
    corr_map = [
        ("gaussian", "Gaussian", C_NAVY, "o"),
        ("baseline", "Baseline", C_CORAL, "s"),
        ("scale", "Scaling", C_TEAL, "^"),
        ("burst_dropout", "Burst drop", C_PLUM, "D"),
        ("clipping", "Clipping", C_OCHRE, "v"),
    ]
    all_curves = []
    for op, lbl, col, mk in corr_map:
        ys_q = [sub[(sub["operation"] == op) & (sub["severity"] == s)]["mean_predicted_quality"].mean() for s in sevs]
        all_curves.append(ys_q)
        ax.plot(sevs, ys_q, marker=mk, linestyle="-", color=col, lw=1.15, ms=3.5, label=lbl, zorder=4)
    mean_q = np.mean(all_curves, axis=0)

    # Shaded miscalibration wedge between ideal (1 - v) and flat predicted quality
    ax.fill_between(sevs, targets, mean_q, color=C_CRIMSON, alpha=0.11, zorder=1)
    for s_val, t_val, mq_val in zip(sevs, targets, mean_q):
        ax.plot([s_val, s_val], [t_val, mq_val], color=C_CRIMSON, ls=":", lw=0.95, zorder=2)
    ax.plot([0.0, 1.0], [1.0, 0.0], color="#263238", ls="--", lw=1.15, label="Ideal (1−v)", zorder=3)

    clean_q = sub[sub["operation"] == "clean"]["mean_predicted_quality"].mean()
    miss_q = sub[sub["operation"] == "missing"]["mean_predicted_quality"].mean()
    ax.scatter([0.0, 1.0], [clean_q, miss_q], marker="P", s=40, color=C_INK, zorder=6)
    ax.text(0.04, clean_q - 0.14, f"Clean\n({clean_q:.2f})", fontsize=6.0, fontweight="bold")
    ax.text(0.76, miss_q + 0.08, f"Missing\n({miss_q:.2f})", fontsize=6.0, fontweight="bold")
    ax.text(0.46, 0.68, "Flat-severity\ngap", fontsize=6.1, color=C_CRIMSON, fontweight="bold", ha="center")

    ax.set_xlabel("Corruption severity $v$")
    ax.set_ylabel("Predicted quality $q^{\\mathrm{ppg}}$")
    ax.set_xlim(-0.07, 1.08)
    ax.set_ylim(-0.08, 1.12)
    ax.legend(loc="lower left", fontsize=5.6, ncol=2, columnspacing=0.6, handlelength=1.1)
    add_panel_tag(ax, "(c)")

    save_both(fig, FIG_OUT / "Fig_11_robustness_and_quality_validation")


def make_fig12_vitaldb_external() -> None:
    """Figure 12: Perioperative Drift Trajectory + 2D KDE Density Contour + Mirrored Half-Violin Within-Case r."""
    set_pub_style()
    bv = pd.read_csv(VITAL_DIR / "support_budget_metrics.csv")
    v_npz = np.load(VITAL_DIR / "complete_pipeline_predictions.npz", allow_pickle=False)
    v_subj = pd.read_csv(VITAL_DIR / "within_subject_per_subject.csv")

    fig = plt.figure(figsize=(8.6, 3.1))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.10, 1.06, 1.04], wspace=0.35)

    # (a) Perioperative Drift Contrast Trajectory (k=0 Cohort-cal vs k=1..10 drift)
    ax = fig.add_subplot(gs[0])
    ua = bv[bv["system"].isin(["UAQM-MedFuse (cohort-cal)", "UAQM-MedFuse (shrinkage-affine)"])].sort_values("k")
    sm = bv[bv["system"] == "Support mean (control)"].sort_values("k")
    raw_o = bv[bv["system"] == "optlong_raw"].iloc[0]

    ax.axvspan(0.6, 10.5, color=C_CORAL, alpha=0.06, zorder=0)
    ax.text(5.55, 25.1, "Early-window drift zone", fontsize=6.1, color=C_CORAL, ha="center", fontweight="bold")
    ax.plot(ua["k"], ua["mae_sbp"], "o-", color=C_NAVY, lw=1.65, label="UAQM SBP")
    ax.plot(sm["k"], sm["mae_sbp"], "s--", color=C_CORAL, lw=1.35, label="Supp. mean SBP")
    ax.scatter([0], [raw_o["mae_sbp"]], marker="X", s=46, color=C_CRIMSON, zorder=6, label="Raw anchor (k=0)")
    k0_sbp = float(ua.iloc[0]["mae_sbp"])
    ax.scatter([0], [k0_sbp], marker="*", s=95, color=C_TEAL, edgecolor=C_INK, lw=0.5, zorder=7)
    ax.annotate(f"Zero-shot\n{k0_sbp:.2f}", xy=(0.1, k0_sbp), xytext=(1.6, 13.7),
                fontsize=6.1, fontweight="bold", color=C_TEAL,
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85))
    ax.plot(ua["k"], ua["mae_dbp"], "o-", color=C_TEAL, lw=1.45, ms=3.6, label="UAQM DBP")
    ax.plot(sm["k"], sm["mae_dbp"], "s--", color=C_PLUM, lw=1.2, ms=3.3, label="Supp. mean DBP")
    ax.set_xlabel("VitalDB support windows per case ($k$)")
    ax.set_ylabel("MAE (mmHg)")
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_ylim(8.2, 26.6)
    ax.set_xlim(-0.6, 10.6)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.49), fontsize=5.4, handlelength=1.25)
    add_panel_tag(ax, "(a)")

    # (b) Personalized (k=10) Diagonal Transfer Agreement vs Zero-Shot (k=0) Shrinkage Curve
    ax = fig.add_subplot(gs[1])
    yt = v_npz["y_true"][:, 0]
    yp10 = v_npz["uaqm_k10_pred"][:, 0]
    yp0 = v_npz["uaqm_k0_pred"][:, 0]
    ax.hexbin(yt, yp10, gridsize=34, cmap="YlGnBu", mincnt=1, bins="log", linewidths=0.1, extent=[62, 188, 62, 188])
    rng = np.random.default_rng(19)
    # Binned median curves: k=10 (coral diagonal + drift) vs k=0 (teal zero-shot flat shrinkage)
    edges = np.linspace(75, 165, 10)
    bx, med10, med0 = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (yt >= lo) & (yt < hi)
        if m.sum() >= 30:
            bx.append(np.median(yt[m]))
            med10.append(np.median(yp10[m]))
            med0.append(np.median(yp0[m]))
    ax.plot([62, 188], [62, 188], "--", color=C_INK, lw=1.05, label="Identity (y=x)")
    ax.plot(bx, med10, "o-", color=C_CORAL, lw=1.6, ms=3.2, label="k=10 median (+drift)")
    ax.plot(bx, med0, "s-", color=C_TEAL, lw=1.45, ms=3.0, label="k=0 zero-shot")
    mae10 = float(np.mean(np.abs(yp10 - yt)))
    bias10 = float(np.mean(yp10 - yt))
    r10 = float(np.corrcoef(yt, yp10)[0, 1])
    r0 = float(np.corrcoef(yt, yp0)[0, 1])
    ax.text(
        0.04, 0.96, f"k=10: r={r10:.2f}, bias={bias10:+.1f}\nk=0:  r={r0:.2f} (flat prior)",
        transform=ax.transAxes, fontsize=5.8, va="top",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CFD8DC", alpha=0.94),
    )
    ax.legend(loc="lower right", fontsize=5.2, handlelength=1.2, framealpha=0.93)
    ax.set_xlabel("VitalDB ART ref. SBP (mmHg)")
    ax.set_ylabel("Estimated SBP (mmHg)")
    ax.set_xlim(62, 188)
    ax.set_ylim(62, 188)
    add_panel_tag(ax, "(b)")

    # (c) Mirrored Half-Violin / Raincloud of Within-Case Pearson r across 177 Surgical Cases
    ax = fig.add_subplot(gs[2])
    r_sbp = v_subj["within_r_sbp"].dropna().values
    r_dbp = v_subj["within_r_dbp"].dropna().values
    pct_s = 100.0 * float((v_subj["gain_sbp"] > 0).mean())
    pct_d = 100.0 * float((v_subj["gain_dbp"] > 0).mean())
    ax.axvline(0.0, color=C_CRIMSON, ls=":", lw=1.0, zorder=1)
    ax.text(-0.04, 0.44, "Supp. mean\n(r=0)", fontsize=5.7, color=C_CRIMSON, fontweight="bold", ha="right", va="center")

    # Top lobe = SBP (y=0 upward), Bottom lobe = DBP (y=0 downward)
    draw_half_violin(ax, r_sbp, pos=0.08, color=C_NAVY, side="top", width=0.78, alpha=0.35, y_clip=(-0.65, 0.95), orientation="horizontal")
    draw_half_violin(ax, r_dbp, pos=-0.08, color=C_TEAL, side="bottom", width=0.78, alpha=0.35, y_clip=(-0.65, 0.95), orientation="horizontal")
    ax.scatter(r_sbp, 0.04 + rng.uniform(-0.025, 0.025, size=len(r_sbp)), s=7, color=C_NAVY, alpha=0.45, edgecolors="none")
    ax.scatter(r_dbp, -0.04 + rng.uniform(-0.025, 0.025, size=len(r_dbp)), s=7, color=C_TEAL, alpha=0.45, edgecolors="none")

    med_s, med_d = np.median(r_sbp), np.median(r_dbp)
    ax.plot([med_s, med_s], [0.08, 0.72], color=C_NAVY, ls="--", lw=1.4)
    ax.plot([med_d, med_d], [-0.08, -0.72], color=C_TEAL, ls="--", lw=1.4)
    ax.text(-0.61, 0.86, f"SBP med = {med_s:.2f}\n({pct_s:.1f}% > sm)", fontsize=6.1, color=C_NAVY, fontweight="bold", va="top", ha="left")
    ax.text(-0.61, -0.86, f"DBP med = {med_d:.2f}\n({pct_d:.1f}% > sm)", fontsize=6.1, color=C_TEAL, fontweight="bold", va="bottom", ha="left")

    ax.set_xlabel(r"Within-case Pearson $r$ (177 cases)")
    ax.set_yticks([0.45, -0.45])
    ax.set_yticklabels(["SBP", "DBP"], fontsize=7.5, fontweight="bold")
    ax.set_xlim(-0.65, 0.98)
    ax.set_ylim(-0.96, 0.96)
    ax.grid(axis="y", visible=False)
    add_panel_tag(ax, "(c)")

    save_both(fig, FIG_OUT / "Fig_12_vitaldb_external_complete")


def make_fig13_ablation_and_router() -> None:
    """Figure 13: Progressive Dual-Track Attribution + Dot-Bar Arch Ablation + 100% Stacked Area Streamgraph."""
    set_pub_style()
    prog = pd.read_csv(DIAG_DIR / "progressive_module_ablation.csv")
    arch = pd.read_csv(DIAG_DIR / "strict_backbone_arch_ablation.csv")
    miss = pd.read_csv(DIAG_DIR / "strict_missing_modality_stress.csv")

    fig = plt.figure(figsize=(9.3, 3.2))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.05, 1.08], wspace=0.58)

    # (a) Progressive Dual-Track Module Attribution (High-SBP Bias & Stage-2 Recall)
    ax = fig.add_subplot(gs[0])
    stages = [
        ("Support mean (k=10, model-free)", "Supp.\nMean"),
        ("Dual-Anchor Blend + POCR (no ADBF/TBC)", "+QESF/URC\n+POCR"),
        ("UAQM-MedFuse w/o TBC (QESF+URC+ADBF+POCR)", "+ADBF"),
        ("Complete UAQM-MedFuse (all 5 modules)", "+TBC\n(Full)"),
    ]
    xs = np.arange(len(stages))
    hi_bias = [prog[prog["configuration"] == cfg_n]["high_sbp_bias"].values[0] for cfg_n, _ in stages]
    s2_rec = [100.0 * prog[prog["configuration"] == cfg_n]["stage2_recall"].values[0] for cfg_n, _ in stages]

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(C_CRIMSON)

    l1 = ax.plot(xs, hi_bias, "o-", color=C_NAVY, lw=1.8, ms=5.0, label="High-SBP bias (mmHg)")
    l2 = ax2.plot(xs, s2_rec, "D--", color=C_CRIMSON, lw=1.7, ms=4.6, label="Stage-2 Recall (%)")
    for xi, hb in zip(xs, hi_bias):
        if xi in (1, 3):
            ax.text(xi - (0.04 if xi == 3 else 0.0), hb + 0.34, f"{hb:.1f}", ha="center", va="bottom", fontsize=6.1, color=C_NAVY, fontweight="bold")
        else:
            ax.text(xi, hb - 0.42, f"{hb:.1f}", ha="center", va="top", fontsize=6.1, color=C_NAVY, fontweight="bold")
    for xi, sr in zip(xs, s2_rec):
        if xi in (1, 3):
            ax2.text(xi - (0.05 if xi == 3 else 0.0), sr - 1.9, f"{sr:.1f}%", ha="center", va="top", fontsize=6.1, color=C_CRIMSON, fontweight="bold")
        elif xi == 0:
            ax2.text(xi + 0.14, sr - 1.3, f"{sr:.1f}%", ha="left", va="top", fontsize=6.1, color=C_CRIMSON, fontweight="bold")
        else:
            ax2.text(xi, sr + 1.5, f"{sr:.1f}%", ha="center", va="bottom", fontsize=6.1, color=C_CRIMSON, fontweight="bold")

    ax.annotate(
        f"+{hi_bias[3] - hi_bias[2]:.1f} mmHg",
        xy=(2.76, -11.25), xytext=(1.78, -9.92),
        fontsize=5.8, color=C_NAVY, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.75, shrinkA=1, shrinkB=2),
    )
    ax2.annotate(f"+{s2_rec[2] - s2_rec[1]:.1f} pp", xy=(2, s2_rec[2]), xytext=(0.95, s2_rec[2] + 2.4), fontsize=5.8, color=C_CRIMSON, fontweight="bold")

    ax.set_xticks(xs)
    ax.set_xticklabels([s[1] for s in stages], fontsize=6.5)
    ax.set_ylabel("High-SBP bias (≥140, mmHg)", color=C_NAVY)
    ax2.set_ylabel("Stage-2 Recall (%)", color=C_CRIMSON)
    ax.tick_params(axis="y", colors=C_NAVY)
    ax2.tick_params(axis="y", colors=C_CRIMSON)
    ax.set_ylim(-18.2, -9.2)
    ax2.set_ylim(28, 60)
    ax2.grid(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=5.7, handlelength=1.4)
    add_panel_tag(ax, "(a)")

    # (b) Horizontal Paired Dot-Bar Backbone Architecture Ablation (Clean & Degraded k=10 + Raw badge)
    ax = fig.add_subplot(gs[1])
    conds = ["clean", "ppg_drop_50", "ecg_drop_50", "noise_0.30"]
    c_lbls = ["Clean", "PPG 50%", "ECG 50%", "Noise σ=0.3"]
    variants = [
        ("q0_u0 (Uniform Router + Equal Cred)", C_SLATE, "s", "Dense-Base"),
        ("q1_u0 (QESF Sparse Routing + Equal Cred)", C_OCHRE, "^", "+QESF"),
        ("q1_u1 (Full QESF + Learned URC Cred)", C_NAVY, "o", "+QESF+URC"),
    ]
    y_pos = np.arange(len(conds))
    for yi, c in enumerate(conds):
        vals = [arch[(arch["variant"] == vn) & (arch["condition"] == c)]["k10_mae_mean"].values[0] for vn, _, _, _ in variants]
        ax.plot([min(vals), max(vals)], [yi, yi], color="#CFD8DC", lw=2.2, zorder=1)
    for off, (vn, col, mk, lbl) in zip([-0.16, 0.0, 0.16], variants):
        vals = [arch[(arch["variant"] == vn) & (arch["condition"] == c)]["k10_mae_mean"].values[0] for c in conds]
        ax.scatter(vals, y_pos + off, s=40, marker=mk, color=col, edgecolor="white", lw=0.5, zorder=4, label=lbl)
    ax.text(
        0.97, 0.44, "Raw k=0 clean:\n17.13 → 15.95 mmHg",
        transform=ax.transAxes, fontsize=5.8, ha="right", va="center", color=C_NAVY, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F4F8FB", ec="#B0C4DE", alpha=0.95),
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(c_lbls, fontsize=6.9)
    ax.invert_yaxis()
    ax.set_xlabel("Mean BP MAE (mmHg, k=10)")
    ax.set_xlim(6.95, 9.45)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right", fontsize=5.8, handletextpad=0.3)
    add_panel_tag(ax, "(b)")

    # (c) 100% Stacked Area Streamgraph of QESF Expert Routing under PPG Dropout (0% -> 100%)
    ax = fig.add_subplot(gs[2])
    mp = miss[miss["modality"] == "ppg"].sort_values("missing_prob")
    xp = mp["missing_prob"].values * 100.0
    w_ecg = mp["mean_alpha_ecg"].values * 100.0
    w_cross = mp["mean_alpha_cross"].values * 100.0
    w_ppg = mp["mean_alpha_ppg"].values * 100.0
    w_joint = mp["mean_alpha_joint"].values * 100.0

    ax.stackplot(
        xp, w_ecg, w_cross, w_ppg, w_joint,
        labels=["ECG expert", "Cross expert", "PPG expert", "Joint expert"],
        colors=[C_CORAL, C_PLUM, C_TEAL, C_NAVY],
        alpha=0.88, edgecolor="white", linewidth=0.75,
    )
    # Accurate inline region labels centered inside each true band
    ax.text(75, 23, f"ECG\n{w_ecg[0]:.0f}%→{w_ecg[-1]:.0f}%", color="white", fontsize=6.7, fontweight="bold", ha="center", va="center")
    ax.text(28, 34, f"Cross\n{w_cross[0]:.0f}%→{w_cross[-1]:.0f}%", color="white", fontsize=6.3, fontweight="bold", ha="center", va="center")
    ax.text(13, 50, "PPG", color="white", fontsize=6.1, fontweight="bold", ha="center", va="center")
    ax.text(28, 79, f"Joint\n{w_joint[0]:.0f}%→{w_joint[-1]:.0f}%", color="white", fontsize=6.7, fontweight="bold", ha="center", va="center")

    ax.set_xlabel("PPG dropout probability (%)")
    ax.set_ylabel("Router probability mass (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.17), ncol=2, fontsize=5.8, columnspacing=0.8, handletextpad=0.35)
    add_panel_tag(ax, "(c)", x=-0.13, y=1.10)

    save_both(fig, FIG_OUT / "Fig_13_ablation_and_router_interpretability")


def main() -> None:
    make_mini_assets()
    make_fig06_split_distribution()
    make_fig07_support_budget_and_tracking()
    make_fig08_agreement_and_range_bias()
    make_fig09_classification_pr_screening()
    make_fig10_uncertainty_and_conformal()
    make_fig11_robustness_and_quality()
    make_fig12_vitaldb_external()
    make_fig13_ablation_and_router()
    print("ALL V2 2D+3D FIGURES & MINI ASSETS GENERATED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
