"""Generate publication-grade figures for MissTabICL (GitHub README, technical report & resume).

Produces up to 4 clean figures under `results/figures/`:
  1. fig1_missingness_{task}_{suite}.png : Grouped comparison across all 5 missingness regimes
  2. fig2_imputation_rmse.png            : Zero-shot CCMM imputation RMSE vs Mean-Impute per dataset
  3. fig3_hier_attn_mechanistic.png      : Mechanistic analysis of our 3-level Hierarchical Missingness Bias
                                           (TF_col / TF_row / TF_icl layer-by-layer learned bias!)
  4. fig4_training_curves.png            : Label loss & CCMM reconstruction loss trajectories

Usage:
    D:/miniconda3/envs/tabmod/python.exe plot_results.py --suite fast
    D:/miniconda3/envs/tabmod/python.exe plot_results.py --suite full --ckpt results/runs/m3_clf/step-05000.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = RES_DIR / "figures"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": 180,
})


def plot_missingness_comparison(task: str, suite: str):
    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]
    pretty = ["Clean\n(0% NaN)", "MCAR\n(30% Rand)", "Block\n(30% Block)", "MNAR\n(Tail Censor)", "MNAR\n(Informative)"]
    m_key = "mean_auc" if task == "clf" else "mean_nrmse"

    series: list[tuple[str, list[float]]] = []
    if suite == "fast":
        probe_path = RES_DIR / "missingness_baseline_probe.json"
        if probe_path.exists():
            probe = json.loads(probe_path.read_text(encoding="utf-8"))[task]
            for mk, lbl in [
                ("tabicl", "Official TabICLv2 (B0)"),
                ("tabicl_na_ind", "TabICLv2 + 0/1 Cols"),
                ("xgboost", "XGBoost (Native NaN)"),
            ]:
                series.append((lbl, [probe[r][mk][m_key] for r in regimes]))
    else:
        off_p = RES_DIR / f"eval_official_{task}_full.json"
        if off_p.exists():
            res = json.loads(off_p.read_text(encoding="utf-8"))["results"]
            series.append(("Official TabICLv2 (B0)", [res[r][m_key] for r in regimes]))

    runs_dir = RES_DIR / "runs"
    if runs_dir.exists():
        for run_dir in sorted(runs_dir.iterdir()):
            if not run_dir.is_dir() or run_dir.name.startswith("smoke_"):
                continue
            for ef in sorted(run_dir.glob("eval_*.json")):
                if "_si" in ef.stem:
                    continue
                data = json.loads(ef.read_text(encoding="utf-8"))
                if data.get("task") != task or data.get("suite", "fast") != suite:
                    continue
                res = data["results"]
                series.append((run_dir.name, [res[r][m_key] for r in regimes]))

    if len(series) < 2:
        return None

    x = np.arange(len(regimes))
    n = len(series)
    width = min(0.78 / n, 0.22)
    colors = ["#4C72B0", "#8172B3", "#999999", "#DD8452", "#55A868", "#C44E52", "#64B5CD"]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, (lbl, vals) in enumerate(series):
        offset = (i - (n - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.92, label=lbl, color=colors[i % len(colors)], edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + (0.004 if task == "clf" else 0.008),
                    f"{h:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90 if n >= 5 else 0)

    ax.set_xticks(x)
    ax.set_xticklabels(pretty)
    ax.set_ylabel("ROC-AUC (higher is better)" if task == "clf" else "nRMSE (lower is better)")
    ax.set_title(f"MissTabICL vs Baselines Across Realistic Missingness Regimes ({task.upper()}, {suite} suite)")
    if task == "clf":
        ymin = max(0.4, min(v for _, vs in series for v in vs) - 0.05)
        ax.set_ylim(ymin, min(1.02, max(v for _, vs in series for v in vs) + 0.06))
    else:
        ax.set_ylim(0, max(v for _, vs in series for v in vs) * 1.18)
    ax.legend(frameon=False, ncol=min(3, n), loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    out = FIG_DIR / f"fig1_missingness_{task}_{suite}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_imputation_rmse():
    """Plot per-dataset zero-shot CCMM imputation RMSE vs Mean Impute."""
    runs_dir = RES_DIR / "runs"
    if not runs_dir.exists():
        return None
    candidates = []
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir() or run_dir.name.startswith("smoke_"):
            continue
        for ef in sorted(run_dir.glob("eval_*.json")):
            data = json.loads(ef.read_text(encoding="utf-8"))
            if data.get("imputation"):
                candidates.append((run_dir.name, data["imputation"]))
    if not candidates:
        return None

    # Deduplicate by run_name keeping latest; prefer full cloud runs (m3_*/m4_*) when available
    by_run = dict(candidates)
    cloud_keys = [k for k in by_run if k.startswith(("m3_", "m4_"))]
    if cloud_keys:
        # Show cloud 5k-step arms + best local regression rehearsal for clean, uncluttered comparison
        keep = cloud_keys + ([k for k in ["reh_m3_reg"] if k in by_run])
        by_run = {k: by_run[k] for k in keep}
    ds_names = [p["name"] for p in next(iter(by_run.values()))["per_dataset"]]
    base_vals = [p["mean_rmse"] for p in next(iter(by_run.values()))["per_dataset"]]

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(ds_names) + 1)
    n = len(by_run) + 1
    w = min(0.76 / n, 0.21)
    palette = ["#999999", "#55A868", "#DD8452", "#4C72B0", "#C44E52"]

    all_series = [("Mean Imputation (Baseline)", base_vals + [float(np.mean(base_vals))])]
    for rname, imp in by_run.items():
        vals = [p["ccmm_rmse"] for p in imp["per_dataset"]]
        all_series.append((f"DeltaTabICL ({rname})", vals + [float(np.mean(vals))]))

    for i, (lbl, vals) in enumerate(all_series):
        off = (i - (n - 1) / 2.0) * w
        bars = ax.bar(x + off, vals, width=w * 0.88, label=lbl, color=palette[i % len(palette)], edgecolor="white")
        for j, b in enumerate(bars):
            h = b.get_height()
            txt = f"{h:.3f}"
            if i > 0:
                pct = 100.0 * (h - all_series[0][1][j]) / all_series[0][1][j]
                txt += f"\n({pct:+.1f}%)"
            ax.text(b.get_x() + b.get_width() / 2, h + 0.015, txt, ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(ds_names + ["Mean\n(4 Datasets)"])
    ax.set_ylabel("Standardized Imputation RMSE (lower is better)")
    ax.set_title("Zero-Shot Missing Value Imputation via CCMM Head (30% MCAR)")
    ax.set_ylim(0, max(v for _, vs in all_series for v in vs) * 1.24)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    fig.tight_layout()
    out = FIG_DIR / "fig2_imputation_rmse.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_hier_attn_mechanistic(ckpt_path: Path):
    """Visualize learned per-layer missingness bias across TF_col, TF_row, and TF_icl."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = payload["delta_state_dict"]
    if not any(k.startswith("hier_bias.") for k in sd):
        return None

    def _collect(prefix: str):
        items = [(int(k.split(".")[2]), v.float().numpy()) for k, v in sd.items() if k.startswith(prefix) and k.endswith(".weight")]
        items.sort(key=lambda t: t[0])
        return items

    col_w = _collect("hier_bias.col_bias.")
    row_w = _collect("hier_bias.row_bias.")
    icl_w = _collect("hier_bias.icl_bias.")

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    specs = [
        (axes[0], col_w, "Level 1: TF_col (Column Attention)", "#4C72B0"),
        (axes[1], row_w, "Level 2: TF_row (Row Interaction)", "#DD8452"),
        (axes[2], icl_w, "Level 3: TF_icl (Context Learning)", "#55A868"),
    ]
    for ax, items, title, color in specs:
        layers = [idx for idx, _ in items]
        means = [float(w.mean()) for _, w in items]
        stds = [float(w.std()) for _, w in items]
        ax.axhline(0.0, color="black", linewidth=0.9, linestyle="--", alpha=0.6)
        ax.bar(layers, means, yerr=stds, capsize=3, color=color, alpha=0.82, edgecolor="white")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Transformer Block Index")
        ax.set_xticks(layers)
    axes[0].set_ylabel("Learned Missing-Key Bias (mean ± head std)")
    fig.suptitle(f"Mechanistic Analysis of 3-Level Hierarchical Missingness-Aware Attention ({ckpt_path.parent.name})", y=1.03, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / f"fig3_hier_attn_{ckpt_path.parent.name}.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_curves():
    runs_dir = RES_DIR / "runs"
    if not runs_dir.exists():
        return None
    runs = []
    for run_dir in sorted(runs_dir.iterdir()):
        hp = run_dir / "history.json"
        if hp.exists() and not run_dir.name.startswith(("smoke_", "sem_")):
            runs.append((run_dir.name, json.loads(hp.read_text(encoding="utf-8"))))
    if not runs:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for name, hist in runs:
        steps = [h["step"] for h in hist]
        lbl = [h["lbl_loss"] for h in hist]
        ccmm = [h["ccmm_loss"] for h in hist]
        ax1.plot(steps, lbl, marker="o", markersize=3.5, label=name)
        ax2.plot(steps, ccmm, marker="o", markersize=3.5, label=name)
    ax1.set_title("Label Prediction Loss (CE / Pinball)")
    ax1.set_xlabel("Post-Training Step")
    ax1.set_ylabel("Loss")
    ax1.legend(frameon=False, fontsize=8.5)
    ax2.set_title("CCMM Masked Feature Reconstruction Loss")
    ax2.set_xlabel("Post-Training Step")
    ax2.set_ylabel("Smooth L1 Loss")
    ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    out = FIG_DIR / "fig4_training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_semantic_ablation():
    """Plot Phase B held-out zero-shot semantic & few-shot ablation across 8 unseen TabArena datasets."""
    p = RES_DIR / "eval_semantic_full_ablation.json"
    if not p.exists():
        return None
    data = json.loads(p.read_text(encoding="utf-8"))
    regimes = ["fewshot_16", "fewshot_32", "fewshot_64", "fewshot_64_mcar30", "fullshot_5fold"]
    pretty = ["Few-Shot 16\n(Cold Start)", "Few-Shot 32\n(Cold Start)", "Few-Shot 64", "FS-64 +\nMCAR 30%", "Full-Shot\n(800 rows)"]
    order = [
        ("Official TabICLv2 (B0)", "#4C72B0"),
        ("Phase A: m3_clf (5k)", "#999999"),
        ("S1: MiniLM Col-Only", "#55A868"),
        ("S5: MiniLM Col + AdaptGate", "#2E8B57"),
        ("S2: MiniLM Cell-Only", "#C44E52"),
        ("S3: MiniLM + AdaptGate", "#DD8452"),
        ("S4: BGE-small + AdaptGate", "#8172B3"),
    ]
    series = [(lbl, col, [data[lbl][r]["mean_auc"] for r in regimes]) for lbl, col in order if lbl in data]
    if len(series) < 2:
        return None

    x = np.arange(len(regimes))
    n = len(series)
    width = min(0.80 / n, 0.16)
    fig, ax = plt.subplots(figsize=(10.6, 4.7))
    for i, (lbl, col, vals) in enumerate(series):
        off = (i - (n - 1) / 2.0) * width
        bars = ax.bar(x + off, vals, width=width * 0.90, label=lbl, color=col, edgecolor="white", linewidth=0.5)
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(pretty)
    ax.set_ylabel("ROC-AUC (higher is better)")
    ax.set_title("Phase B: Held-Out Zero-Shot Semantic & Few-Shot Ablation (8 Unseen TabArena Datasets)")
    ax.set_ylim(0.58, 0.89)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    out = FIG_DIR / "fig5_semantic_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_semantic_ablation.pdf", bbox_inches="tight")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["fast", "full"], default="fast")
    ap.add_argument("--ckpt", default=None, help="Specific delta .pt checkpoint for fig3 mechanistic plot")
    args = ap.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved = []
    for task in ["clf", "reg"]:
        p = plot_missingness_comparison(task, args.suite)
        if p:
            saved.append(p)
    p2 = plot_imputation_rmse()
    if p2:
        saved.append(p2)

    if args.ckpt:
        p3 = plot_hier_attn_mechanistic(Path(args.ckpt))
        if p3:
            saved.append(p3)
    else:
        # Auto-plot latest non-smoke checkpoints
        for rname in ["mvp_m3_500", "mvp_m4_reg_bal_500", "m3_clf", "m4_clf", "m3_reg", "m4_reg"]:
            rdir = RES_DIR / "runs" / rname
            if rdir.exists():
                ckpts = sorted(rdir.glob("step-*.pt"))
                if ckpts:
                    p3 = plot_hier_attn_mechanistic(ckpts[-1])
                    if p3:
                        saved.append(p3)

    p4 = plot_training_curves()
    if p4:
        saved.append(p4)

    p5 = plot_semantic_ablation()
    if p5:
        saved.append(p5)

    print(f"[plot] Generated {len(saved)} figures in {FIG_DIR}:")
    for p in saved:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
