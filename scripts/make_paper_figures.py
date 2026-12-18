"""Generate crisp, publication-grade vector (PDF + 300-DPI PNG) figures for the OmniTabICL TMLR paper.

Outputs under `paper/figures/`:
  - fig_architecture.pdf / .png : Dual-stage zero-init OmniTabICL architecture diagram
  - fig_reg_and_sem.pdf  / .png : 2-panel key results (11-dataset Regression + 18-dataset Phase B)
  - Copies selected high-res interpretability & imputation figures from `results/figures/`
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
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#111827", lw=1.4, fontsize=8.3):
        rect = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(rect)
        if body:
            top_pad = 0.14 if h < 0.85 else 0.22
            body_shift = 0.08 if h < 0.85 else 0.14
            ax.text(x + w / 2, y + h - top_pad, title, ha="center", va="top",
                    fontsize=fontsize + 0.5, fontweight="bold", color=title_color)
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

    # Background stage containers
    p_a = patches.FancyBboxPatch((2.15, 1.55), 8.15, 2.65,
                                 boxstyle="round,pad=0.06,rounding_size=0.12",
                                 facecolor="#f8fafc", edgecolor="#3b82f6", linewidth=1.2, linestyle="--")
    ax.add_patch(p_a)
    ax.text(2.30, 4.05, "Phase A: MissTabICL (Online Synthetic Priors, 5k steps, ~2.8 MB delta, FP32)",
            fontsize=8.8, fontweight="bold", color="#1d4ed8", va="top")

    p_b = patches.FancyBboxPatch((2.15, 0.12), 5.35, 1.22,
                                 boxstyle="round,pad=0.06,rounding_size=0.12",
                                 facecolor="#fffbeb", edgecolor="#d97706", linewidth=1.2, linestyle="--")
    ax.add_patch(p_b)
    ax.text(2.30, 1.24, "Phase B: SemanticAdapter (39 Meta-Train Tables, 0.69% params, +0.76 MB)",
            fontsize=8.5, fontweight="bold", color="#b45309", va="top")

    # Input Table
    box(0.15, 1.85, 1.70, 1.65, "Input Table",
        "Values X (NaNs)\nMissing Mask M\nContext Size N\nColumn Names",
        fc="#f1f5f9", ec="#475569", lw=1.5)

    # Phase A modules
    box(2.35, 2.10, 1.85, 1.55, "ColEmbedding +",
        "Zero-Init NaN Lin\nResidual Fourier (M4)\n84-Layer LoRA (r=8)\nL1 HierBias (TF_col)",
        fc="#dbeafe", ec="#2563eb")
    box(4.55, 2.10, 1.85, 1.55, "RowInteractor",
        "Frozen TabICLv2\n+ LoRA (QKV+FFN)\nL2 HierBias (TF_row)\nCell Tokens (TF_row[:-1])",
        fc="#dbeafe", ec="#2563eb")
    box(6.75, 2.52, 1.75, 1.15, "ICLPredictor",
        "Frozen + LoRA\nL3 HierBias + Row\nCompleteness Gate",
        fc="#dbeafe", ec="#2563eb")

    # Outputs
    box(8.80, 2.58, 1.35, 1.00, "Prediction",
        "Clf Logits /\nReg Quantiles\n(1-Pass)",
        fc="#dcfce7", ec="#16a34a", title_color="#166534")
    box(6.75, 1.66, 1.75, 0.70, "CCMM Head (M3/M4)",
        "Zero-Shot impute()",
        fc="#ede9fe", ec="#7c3aed", title_color="#5b21b6", fontsize=7.9)
    box(8.80, 1.66, 1.35, 0.70, "Imputed X",
        "1-Pass (-11~13%\nRMSE vs Mean)",
        fc="#ede9fe", ec="#7c3aed", title_color="#5b21b6", fontsize=7.6)

    # Phase B modules
    box(2.35, 0.25, 2.25, 0.78, "Frozen all-MiniLM-L6-v2",
        "Schema Column Names -> 384-d",
        fc="#fef3c7", ec="#d97706", title_color="#92400e", fontsize=8.0)
    box(4.95, 0.25, 2.35, 0.78, "Zero-Init Proj + Decay w(N)",
        "w(N) = 1 / (1 + (N/128)^2)\nN=16: 0.99  |  N=800: 0.025",
        fc="#fde68a", ec="#b45309", title_color="#92400e", fontsize=7.9)

    # Callout badge
    box(7.70, 0.25, 2.60, 0.98, "Step-0 Exact Equivalence",
        "All new branches zero-initialized\nClf/Reg diff < 2.3e-5 | Sem diff = 0.0\nTotal Delta: 2.81-3.57 MB",
        fc="#f0fdf4", ec="#15803d", title_color="#166534", fontsize=7.8)

    # Arrows
    arrow(1.85, 2.85, 2.35, 2.85)
    arrow(4.20, 2.85, 4.55, 2.85)
    arrow(6.40, 3.05, 6.75, 3.05)
    arrow(8.50, 3.05, 8.80, 3.05)
    arrow(5.48, 2.10, 5.48, 1.99, color="#7c3aed")
    arrow(5.48, 1.99, 6.75, 1.99, color="#7c3aed")
    arrow(8.50, 1.99, 8.80, 1.99, color="#7c3aed")

    # Phase B arrows
    arrow(1.00, 1.85, 1.00, 0.64, color="#b45309")
    arrow(1.00, 0.64, 2.35, 0.64, color="#b45309")
    arrow(4.60, 0.64, 4.95, 0.64, color="#b45309")
    # Residual injection from Phase B up into ColEmbedding
    ax.annotate(
        "", xy=(3.27, 2.10), xytext=(5.60, 1.03),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35",
                        color="#b45309", linewidth=1.5, connectionstyle="arc3,rad=-0.18"),
    )
    ax.text(3.75, 1.70, "+ Residual", fontsize=7.8, fontweight="bold", color="#b45309",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#f8fafc", edgecolor="none"))

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT_DIR / "fig_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_architecture.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_architecture.pdf/.png")


def make_reg_and_sem_figure():
    # Load regression results
    b0_reg = json.loads((RES_DIR / "eval_official_reg_full.json").read_text(encoding="utf-8"))["results"]
    gbdt_reg = json.loads((RES_DIR / "full_baseline_probe_reg.json").read_text(encoding="utf-8"))
    m1_reg = json.loads((RES_DIR / "runs" / "m1_reg" / "eval_step-05000_full.json").read_text(encoding="utf-8"))["results"]
    m4_reg = json.loads((RES_DIR / "runs" / "m4_reg" / "eval_step-05000_full.json").read_text(encoding="utf-8"))["results"]

    # Load 18-dataset Phase B results
    sem18 = json.loads((RES_DIR / "eval_semantic_ext18.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # --- Panel A: 11-Dataset Regression (nRMSE ↓) ---
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]
    reg_labels = ["Clean", "MCAR\n30%", "Block\n30%", "MNAR\nCensor", "MNAR\nInform."]
    x = np.arange(len(regimes))
    w = 0.145

    series_a = [
        ("XGBoost", [gbdt_reg["xgboost"][r]["mean_nrmse"] for r in regimes], "#94a3b8"),
        ("LightGBM", [gbdt_reg["lightgbm"][r]["mean_nrmse"] for r in regimes], "#cbd5e1"),
        ("CatBoost", [gbdt_reg["catboost"][r]["mean_nrmse"] for r in regimes], "#64748b"),
        ("TabICLv2 (B0)", [b0_reg[r]["mean_nrmse"] for r in regimes], "#3b82f6"),
        ("OmniTabICL M1", [m1_reg[r]["mean_nrmse"] for r in regimes], "#16a34a"),
        ("OmniTabICL M4", [m4_reg[r]["mean_nrmse"] for r in regimes], "#7c3aed"),
    ]
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(series_a))
    for (lbl, vals, col), off in zip(series_a, offsets):
        ax1.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.5)

    # Mark statistically significant improvements (p < 0.01) for M1 on all 4 missingness regimes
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

    # --- Panel B: 18-Dataset Held-Out Phase B Semantic Evaluation (ROC-AUC ↑) ---
    sem_regimes = ["fewshot_16", "fewshot_32", "fewshot_64_mcar30", "fullshot_5fold"]
    sem_labels = ["Few-Shot\n16", "Few-Shot\n32", "FS-64 +\nMCAR 30%", "Full-Shot\n(800)"]
    x2 = np.arange(len(sem_regimes))
    w2 = 0.24

    b0_s = [sem18["Official TabICLv2 (B0)"][r]["mean_auc"] for r in sem_regimes]
    m3_s = [sem18["Phase A (m3_clf)"][r]["mean_auc"] for r in sem_regimes]
    s1_s = [sem18["S1_ext (Col+Decay)"][r]["mean_auc"] for r in sem_regimes]

    ax2.bar(x2 - w2, b0_s, width=w2, label="Official TabICLv2 (B0)", color="#3b82f6", edgecolor="white")
    ax2.bar(x2, m3_s, width=w2, label="Phase A (M3)", color="#16a34a", edgecolor="white")
    ax2.bar(x2 + w2, s1_s, width=w2, label="Phase A+B (S1_ext, Col+Decay)", color="#ea580c", edgecolor="white")

    # Annotate deltas on S1_ext
    for idx, r in enumerate(sem_regimes):
        d = s1_s[idx] - b0_s[idx]
        if abs(d) < 0.0005:
            txt = "0.000"
        else:
            txt = f"{d:+.3f}" + ("**" if r == "fewshot_64_mcar30" else "")
        ax2.text(x2[idx] + w2, s1_s[idx] + 0.005, txt, ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color="#c2410c")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(sem_labels)
    ax2.set_ylabel("Mean Held-Out ROC-AUC (↑ higher is better)")
    ax2.set_title("(b) 18 Unseen Datasets: Phase B Cold-Start & Full-Shot Decay")
    ax2.set_ylim(0.68, 0.925)
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(frameon=False, loc="upper left", fontsize=7.8)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "fig_reg_and_sem.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig_reg_and_sem.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_reg_and_sem.pdf/.png")


def copy_selected_figures():
    to_copy = [
        "fig1_missingness_clf_full.png",
        "fig2_imputation_rmse.png",
        "fig3_hier_attn_m3_clf.png",
        "fig3_hier_attn_m4_reg.png",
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
    copy_selected_figures()
