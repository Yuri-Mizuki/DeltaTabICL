"""Generate publication-grade Figure: Missingness-Rate Sweep & Test-Time Missingness Shift
(`paper/figures/fig_stress_and_shift.pdf` and `.png`).
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.0, 1.35]})

# ---- Panel (a): Regression MCAR Missingness-Rate Sweep ----
rates = np.array([10, 30, 50, 70])
b0_reg = np.array([0.5461, 0.6619, 0.7598, 0.8565])
m1_reg = np.array([0.5371, 0.6498, 0.7466, 0.8502])
m4_reg = np.array([0.5348, 0.6483, 0.7439, 0.8481])

ax1.plot(rates, b0_reg, "o--", color="#64748b", lw=2.0, ms=6, label="Official TabICLv2 (B0)")
ax1.plot(rates, m1_reg, "s-", color="#0ea5e9", lw=2.0, ms=6, label="DeltaTabICL M1 (LoRA+NaN)")
ax1.plot(rates, m4_reg, "D-", color="#7c3aed", lw=2.2, ms=6, label="DeltaTabICL M4 (+CCMM+Fourier)")

# Reference Tuned XGBoost at 30/50/70%
xgb_rates = np.array([30, 50, 70])
xgb_vals = np.array([0.6833, 0.7775, 0.8659])
ax1.plot(xgb_rates, xgb_vals, "^:", color="#ef4444", lw=1.6, ms=5.5, alpha=0.85, label="XGBoost-Tuned (Native NaN)")

for r, v_b0, v_m4 in zip(rates, b0_reg, m4_reg):
    diff = v_m4 - v_b0
    ax1.annotate(
        f"{diff:+.3f}*",
        xy=(r, v_m4),
        xytext=(0, -15),
        textcoords="offset points",
        ha="center",
        fontsize=7.8,
        color="#5b21b6",
        fontweight="bold",
    )

ax1.set_xticks(rates)
ax1.set_xticklabels([f"{r}%" for r in rates])
ax1.set_xlabel("MCAR Missingness Rate")
ax1.set_ylabel("Mean nRMSE (↓)")
ax1.set_title("(a) Regression Missingness-Rate Sweep (11 TabArena)")
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.set_ylim(0.49, 0.90)
ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

# ---- Panel (b): Test-Time Missingness Shift (Train Clean -> Test 50% MCAR) ----
labels = [
    "XGB-Tuned\n+MeanImp",
    "TabICLv2\n(B0)",
    "TabPFNv2\n(Native NaN)",
    "XGB-Tuned\n+MissAug",
    "Delta\nM1",
    "Delta\nM2",
    "Delta\nM1+QMask15",
    "Delta\nM3 (+CCMM)",
]
reg_asym = [0.8535, 0.8707, 0.8592, 0.7772, 0.8585, 0.8499, 0.7459, 0.7455]
clf_ll = [0.5334, 0.5533, 0.5312, 0.4591, 0.5408, 0.5033, 0.4447, 0.4373]

x = np.arange(len(labels))
w = 0.36

colors_reg = ["#94a3b8", "#64748b", "#f59e0b", "#fb7185", "#38bdf8", "#3b82f6", "#10b981", "#7c3aed"]
colors_clf = ["#cbd5e1", "#94a3b8", "#fcd34d", "#fda4af", "#7dd3fc", "#93c5fd", "#6ee7b7", "#a78bfa"]

bars1 = ax2.bar(x - w / 2, reg_asym, width=w, color=colors_reg, edgecolor="#1e293b", lw=0.6, label="Regression nRMSE (↓, 11 tables)")
bars2 = ax2.bar(x + w / 2, clf_ll, width=w, color=colors_clf, edgecolor="#1e293b", lw=0.6, hatch="//", label="Classification Log-Loss (↓, 25 tables)")

for b in bars1:
    h = b.get_height()
    ax2.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
for b in bars2:
    h = b.get_height()
    ax2.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.0)

ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=8.0)
ax2.set_ylabel("Error (↓, Lower is Better)")
ax2.set_title("(b) Test-Time Missingness Shift (Train Clean → Test 50% MCAR)")
ax2.set_ylim(0.35, 1.04)
ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

plt.tight_layout()
for ext in ("pdf", "png"):
    out_p = OUT_DIR / f"fig_stress_and_shift.{ext}"
    fig.savefig(out_p, dpi=220, bbox_inches="tight")
    print(f"Saved {out_p}")
plt.close(fig)
