"""Generate crisp, publication-grade vector (PDF + 300-DPI PNG) figures for the DeltaTabICL paper.

Outputs under `paper/figures/`:
  - fig_architecture.pdf / .png       : Dual-stage zero-init DeltaTabICL architecture diagram
  - fig_reg_and_sem.pdf  / .png       : 2-panel key results (11-dataset Regression + 18-dataset Phase B, all 5 regimes)
  - fig_hier_attn_heatmaps.pdf / .png : True per-layer x per-head heatmaps of learned 3-level missingness biases
  - fig_step_sweep.pdf / .png         : 1k -> 5k continual post-training convergence curves (Appendix)
  - Copies selected high-res figures from `results/figures/`
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "results"
OUT_DIR = REPO_ROOT / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_architecture_figure():
    fig, ax = plt.subplots(figsize=(10.6, 4.75))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111827", lw=1.4, fontsize=8.2):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        if body:
            top_pad = 0.12 if h < 0.85 else 0.18
            body_shift = 0.09 if h < 0.85 else 0.14
            ax.text(x + w / 2, y + h - top_pad, title, ha="center", va="top",
                    fontsize=fontsize + 0.4, fontweight="bold", color=title_color)
            ax.text(x + w / 2, y + h / 2 - body_shift, body, ha="center", va="center",
                    fontsize=fontsize - 0.5, color="#1f2937", linespacing=1.22)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=fontsize + 0.4, fontweight="bold", color=title_color)

    def arrow(x1, y1, x2, y2, color="#374151", ls="-", lw=1.4):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                            color=color, linestyle=ls, linewidth=lw),
        )

    # Phase A container (raised slightly to leave clean routing corridor y=1.40..1.85)
    p_a = patches.FancyBboxPatch((2.15, 1.88), 8.25, 2.72,
                                 boxstyle="round,pad=0.06,rounding_size=0.12",
                                 facecolor="#f8fafc", edgecolor="#3b82f6", linewidth=1.2, linestyle="--")
    ax.add_patch(p_a)
    ax.text(2.30, 4.48, "Phase A: Missingness Adaptation (4-Family Priors, LoRA-84, QueryMask15, 2.73–2.86 MB, FP32)",
            fontsize=8.3, fontweight="bold", color="#1d4ed8", va="top")

    # Phase B container
    p_b = patches.FancyBboxPatch((2.15, 0.12), 5.35, 1.32,
                                 boxstyle="round,pad=0.06,rounding_size=0.12",
                                 facecolor="#fffbeb", edgecolor="#d97706", linewidth=1.2, linestyle="--")
    ax.add_patch(p_b)
    ax.text(2.30, 1.34, "Phase B: SemanticAdapter (39 Tables, 0.69% params, +0.76 MB)",
            fontsize=8.3, fontweight="bold", color="#b45309", va="top")

    # Input Table
    box(0.15, 2.20, 1.70, 1.65, "Input Table",
        "Values X (NaNs)\nMissing Mask M\nContext Size N\nColumn Names",
        fc="#f1f5f9", ec="#475569", lw=1.5)

    # Phase A modules
    box(2.35, 2.40, 1.85, 1.60, "ColEmbedding +",
        "Zero-Init NaN Lin (M1)\n+15% QueryMask (QM15)\nLoRA (r=8, QKV+FFN)\nOpt. L1 Bias / Fourier",
        fc="#dbeafe", ec="#2563eb")
    box(4.55, 2.40, 1.85, 1.60, "RowInteractor",
        "Frozen TabICLv2\n+ LoRA (r=8, QKV+FFN)\nL2 HierBias (TF_row)\nCell Tokens (TF_row[:-1])",
        fc="#dbeafe", ec="#2563eb")
    box(6.75, 2.86, 1.75, 1.15, "ICLPredictor",
        "Frozen + LoRA (r=8)\nL3 HierBias + Row\nCompleteness Proj.",
        fc="#dbeafe", ec="#2563eb")

    # Outputs
    box(8.85, 2.92, 1.38, 1.02, "Prediction",
        "Clf Logits /\nReg Quantiles\n(1-Pass)",
        fc="#dcfce7", ec="#16a34a", title_color="#166534")
    box(6.75, 1.98, 1.75, 0.72, "Opt. CCMM (M1+CCMM/M3)",
        "Zero-Shot impute()",
        fc="#ede9fe", ec="#7c3aed", title_color="#5b21b6", fontsize=7.4)
    box(8.85, 1.98, 1.38, 0.72, "Imputed X",
        "1-Pass (-11~13%\nRMSE vs Mean)",
        fc="#ede9fe", ec="#7c3aed", title_color="#5b21b6", fontsize=7.5)

    # Phase B modules
    box(2.35, 0.24, 2.25, 0.80, "Frozen all-MiniLM-L6-v2",
        "Schema Column Names -> 384-d",
        fc="#fef3c7", ec="#d97706", title_color="#92400e", fontsize=7.9)
    box(4.95, 0.24, 2.38, 0.80, "Zero-Init Proj + Decay w(N)",
        "w(N) = 1 / (1 + (N/128)^2)\nN=16: 0.99  |  N=800: 0.025",
        fc="#fde68a", ec="#b45309", title_color="#92400e", fontsize=7.8)

    # Callout badge
    box(7.75, 0.24, 2.65, 1.08, "Step-0 Numerical Equivalence",
        "All new branches zero-initialized\nClf/Reg diff <= 2.3e-5 | Sem diff = 0.0\nTotal Delta: 2.73-3.57 MB",
        fc="#f0fdf4", ec="#15803d", title_color="#166534", fontsize=7.8)

    # Main flow arrows
    arrow(1.91, 3.18, 2.29, 3.18)
    arrow(4.26, 3.18, 4.49, 3.18)
    arrow(6.46, 3.42, 6.69, 3.42)
    arrow(8.56, 3.42, 8.79, 3.42)

    # CCMM branch arrow (clean orthogonal routing)
    ax.plot([5.48, 5.48], [2.34, 2.34], color="#7c3aed")
    ax.plot([5.48, 5.48, 6.69], [2.34, 2.34, 2.34], color="#7c3aed", lw=0)  # placeholder
    ax.plot([5.48, 5.48], [2.34, 2.18], color="#7c3aed", lw=1.4)
    arrow(5.48, 2.18, 6.69, 2.18, color="#7c3aed")
    arrow(8.56, 2.34, 8.79, 2.34, color="#7c3aed")

    # Phase B input arrows
    ax.plot([1.00, 1.00], [2.14, 0.64], color="#b45309", lw=1.4)
    arrow(1.00, 0.64, 2.29, 0.64, color="#b45309")
    arrow(4.66, 0.64, 4.89, 0.64, color="#b45309")

    # Clean orthogonal residual arrow from Phase B up through the corridor (y=1.66) into ColEmbedding bottom
    # Exits near right end of yellow box (x=7.22), completely clear of Phase B header text
    ax.plot([7.22, 7.22], [1.10, 1.66], color="#b45309", lw=1.5)
    ax.plot([7.22, 3.27], [1.66, 1.66], color="#b45309", lw=1.5)
    arrow(3.27, 1.66, 3.27, 2.34, color="#b45309", lw=1.5)
    ax.text(5.25, 1.66, "+ Residual Schema Prior", fontsize=7.8, fontweight="bold", color="#b45309",
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#f59e0b", lw=0.8))

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_architecture.pdf/.png")


def make_reg_and_sem_figure():
    b0_reg = json.loads((RES_DIR / "eval_official_reg_full.json").read_text(encoding="utf-8"))["results"]
    gbdt_reg = json.loads((RES_DIR / "full_baseline_probe_reg.json").read_text(encoding="utf-8"))
    gbdt_tuned_path = RES_DIR / "eval_gbdt_tuned_reg_full.json"
    gbdt_tuned = json.loads(gbdt_tuned_path.read_text(encoding="utf-8")) if gbdt_tuned_path.exists() else {}
    m1_reg = json.loads((RES_DIR / "runs" / "m1_reg" / "eval_step-05000_full.json").read_text(encoding="utf-8"))["results"]
    m4_reg = json.loads((RES_DIR / "runs" / "m4_reg" / "eval_step-05000_full.json").read_text(encoding="utf-8"))["results"]

    sem18 = json.loads((RES_DIR / "eval_semantic_ext18.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2))

    # --- Panel A: 11-Dataset Regression (nRMSE ↓) ---
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]
    reg_labels = ["Clean", "MCAR\n30%", "Block\n30%", "MNAR\nCensor", "MNAR\nInform."]
    x = np.arange(len(regimes))
    w = 0.145

    xgb_src = gbdt_tuned.get("xgboost_tuned", gbdt_reg["xgboost"])
    lgb_src = gbdt_tuned.get("lightgbm_tuned", gbdt_reg["lightgbm"])
    xgb_lbl = "XGBoost (Tuned)" if "xgboost_tuned" in gbdt_tuned else "XGBoost"
    lgb_lbl = "LightGBM (Tuned)" if "lightgbm_tuned" in gbdt_tuned else "LightGBM"

    series_a = [
        (xgb_lbl, [xgb_src[r]["mean_nrmse"] for r in regimes], "#94a3b8"),
        (lgb_lbl, [lgb_src[r]["mean_nrmse"] for r in regimes], "#cbd5e1"),
        ("CatBoost", [gbdt_reg["catboost"][r]["mean_nrmse"] for r in regimes], "#64748b"),
        ("TabICLv2 (B0)", [b0_reg[r]["mean_nrmse"] for r in regimes], "#3b82f6"),
        ("DeltaTabICL M1", [m1_reg[r]["mean_nrmse"] for r in regimes], "#16a34a"),
        ("DeltaTabICL M4", [m4_reg[r]["mean_nrmse"] for r in regimes], "#7c3aed"),
    ]
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(series_a))
    for (lbl, vals, col), off in zip(series_a, offsets):
        ax1.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.5)

    for idx in [1, 2, 3, 4]:
        v = m1_reg[regimes[idx]]["mean_nrmse"]
        ax1.text(x[idx] + offsets[4], v + 0.008, "**", ha="center", va="bottom",
                 fontsize=8.5, fontweight="bold", color="#15803d")
    ax1.text(x[1] + offsets[5], m4_reg["mcar_30"]["mean_nrmse"] + 0.008, "**", ha="center", va="bottom",
             fontsize=8.5, fontweight="bold", color="#6d28d9")

    ax1.set_xticks(x)
    ax1.set_xticklabels(reg_labels)
    ax1.set_ylabel("Mean nRMSE (↓ lower is better)")
    ax1.set_title("(a) 11-Dataset TabArena Regression (** p < 0.01 vs B0)")
    ax1.set_ylim(0.40, 0.785)
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(ncol=3, frameon=False, loc="upper center", fontsize=7.5)

    # --- Panel B: ALL 5 Regimes on 18 Unseen Semantic Datasets (no cherry-picking!) ---
    sem_regimes = ["fewshot_16", "fewshot_32", "fewshot_64", "fewshot_64_mcar30", "fullshot_5fold"]
    sem_labels = ["FS-16", "FS-32", "FS-64*", "FS-64 +\nMCAR 30%", "Full-Shot\n(800)"]
    x2 = np.arange(len(sem_regimes))
    w2 = 0.25

    b0_s = [sem18["Official TabICLv2 (B0)"][r]["mean_auc"] for r in sem_regimes]
    m3_s = [sem18["Phase A (m3_clf)"][r]["mean_auc"] for r in sem_regimes]
    s1_s = [sem18["S1_ext (Col+Decay)"][r]["mean_auc"] for r in sem_regimes]

    ax2.bar(x2 - w2, b0_s, width=w2, label="Official TabICLv2 (B0)", color="#3b82f6", edgecolor="white")
    ax2.bar(x2, m3_s, width=w2, label="Phase A (M3)", color="#16a34a", edgecolor="white")
    ax2.bar(x2 + w2, s1_s, width=w2, label="Phase A+B (S1_ext)", color="#ea580c", edgecolor="white")

    for idx, r in enumerate(sem_regimes):
        d = s1_s[idx] - b0_s[idx]
        if abs(d) < 0.0005:
            txt = "0.000"
        elif r == "fewshot_64":
            txt = f"{d:+.3f}*"
        elif r == "fewshot_64_mcar30":
            txt = f"{d:+.3f}**"
        else:
            txt = f"{d:+.3f}"
        ax2.text(x2[idx] + w2, s1_s[idx] + 0.005, txt, ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", color="#c2410c")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(sem_labels)
    ax2.set_ylabel("Mean Held-Out ROC-AUC (↑ higher is better)")
    ax2.set_title("(b) 18 Unseen Datasets: All 5 Semantic Regimes")
    ax2.set_ylim(0.68, 0.925)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig_reg_and_sem.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_reg_and_sem.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_reg_and_sem.pdf/.png")


def make_hier_attn_heatmaps():
    """True per-layer x per-head heatmaps of learned effective missing-key biases."""
    def load_matrices(run_name: str):
        ckpt = torch.load(RES_DIR / "runs" / run_name / "step-05000.pt", map_location="cpu", weights_only=False)
        sd = ckpt.get("delta_state_dict", ckpt.get("state_dict", ckpt))
        # Effective bias when a key is fully missing (m = [1, 1, 1]): sum over input dim=1 -> shape (L, H)
        col = np.stack([sd[f"hier_bias.col_bias.{i}.weight"].float().sum(dim=1).numpy() for i in range(3)], axis=0)
        row = np.stack([sd[f"hier_bias.row_bias.{i}.weight"].float().sum(dim=1).numpy() for i in range(3)], axis=0)
        icl = np.stack([sd[f"hier_bias.icl_bias.{i}.weight"].float().sum(dim=1).numpy() for i in range(12)], axis=0)
        return col, row, icl

    m3_col, m3_row, m3_icl = load_matrices("m3_clf")
    m4_col, m4_row, m4_icl = load_matrices("m4_reg")

    fig = plt.figure(figsize=(11.2, 5.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 2.3], wspace=0.28, hspace=0.42)

    rows_data = [
        ("m3_clf (Classification)", [m3_col, m3_row, m3_icl]),
        ("m4_reg (Regression)", [m4_col, m4_row, m4_icl]),
    ]
    col_titles = [
        "L1: TF_col (3 blocks × 8 heads)",
        "L2: TF_row (3 blocks × 8 heads)",
        "L3: TF_icl (12 blocks × 8 heads)",
    ]

    vabs = max(
        np.abs(m3_col).max(), np.abs(m3_row).max(), np.abs(m3_icl).max(),
        np.abs(m4_col).max(), np.abs(m4_row).max(), np.abs(m4_icl).max(),
    )
    vmax = min(float(vabs), 1.0)

    im_last = None
    for r_idx, (row_lbl, mats) in enumerate(rows_data):
        for c_idx, mat in enumerate(mats):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            # Transpose to (heads=8, layers) so layers run horizontally
            mat_t = mat.T
            im_last = ax.imshow(mat_t, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.2, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(f"{row_lbl}\nHead Index", fontsize=8.5, fontweight="bold")
            else:
                ax.set_ylabel("Head", fontsize=8.0)
            ax.set_xlabel("Block Index", fontsize=8.2)
            ax.set_yticks(range(8))
            ax.set_xticks(range(mat.shape[0]))
            ax.spines["top"].set_visible(True)
            ax.spines["right"].set_visible(True)

    cbar = fig.colorbar(im_last, ax=fig.get_axes(), fraction=0.018, pad=0.02)
    cbar.set_label("Effective Missing-Key Attention Bias (Blue: Suppressive, Red: Diagnostic)", fontsize=8.5)

    fig.savefig(OUT_DIR / "fig_hier_attn_heatmaps.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_hier_attn_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_hier_attn_heatmaps.pdf/.png")


def make_step_sweep_figure():
    """1k -> 5k continual post-training convergence curves (fast suite) for Appendix."""
    steps = [1000, 2000, 3000, 4000, 5000]

    def load_curve(run_name: str, regime: str, metric: str):
        vals = []
        for st in steps:
            d = json.loads((RES_DIR / "runs" / run_name / f"eval_step-{st:05d}.json").read_text(encoding="utf-8"))
            r = d.get("results", d)
            vals.append(r[regime][metric])
        return vals

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.6))

    # Panel A: Regression MCAR 30% (fast suite)
    for run, lbl, col, mk in [
        ("m1_reg", "M1 (LoRA+NaN)", "#16a34a", "o"),
        ("m2_reg", "M2 (+HierAttn)", "#0ea5e9", "s"),
        ("m3_reg", "M3 (+CCMM)", "#f59e0b", "^"),
        ("m4_reg", "M4 (+Fourier)", "#7c3aed", "D"),
    ]:
        ax1.plot(steps, load_curve(run, "mcar_30", "mean_nrmse"), marker=mk, label=lbl, color=col, lw=1.8)
    ax1.set_title("(a) Regression Convergence (MCAR 30%, nRMSE ↓)")
    ax1.set_xlabel("Post-Training Steps")
    ax1.set_ylabel("Mean nRMSE (↓)")
    ax1.set_xticks(steps)
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(frameon=False, fontsize=8.0)

    # Panel B: Classification MCAR 30% (fast suite)
    for run, lbl, col, mk in [
        ("m1_clf", "M1 (LoRA+NaN)", "#16a34a", "o"),
        ("m2_clf", "M2 (+HierAttn)", "#0ea5e9", "s"),
        ("m3_clf", "M3 (+CCMM)", "#f59e0b", "^"),
        ("m4_clf", "M4 (+Fourier)", "#7c3aed", "D"),
    ]:
        ax2.plot(steps, load_curve(run, "mcar_30", "mean_auc"), marker=mk, label=lbl, color=col, lw=1.8)
    ax2.set_title("(b) Classification Convergence (MCAR 30%, ROC-AUC ↑)")
    ax2.set_xlabel("Post-Training Steps")
    ax2.set_ylabel("Mean ROC-AUC (↑)")
    ax2.set_xticks(steps)
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(frameon=False, fontsize=8.0)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig_step_sweep.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_step_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_step_sweep.pdf/.png")


def copy_selected_figures():
    to_copy = [
        "fig1_missingness_clf_full.png",
        "fig2_imputation_rmse.png",
        "fig5_semantic_ablation.png",
    ]
    for fn in to_copy:
        src = RES_DIR / "figures" / fn
        if src.exists():
            shutil.copy2(src, OUT_DIR / fn)
            print(f"Copied {fn} -> paper/figures/")


if __name__ == "__main__":
    make_architecture_figure()
    make_reg_and_sem_figure()
    make_hier_attn_heatmaps()
    make_step_sweep_figure()
    copy_selected_figures()
