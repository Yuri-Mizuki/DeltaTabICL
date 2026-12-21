"""Generate crisp publication-grade Figure: Missingness-Rate Sweep & Test-Time Missingness Shift
(`paper/figures/fig_stress_and_shift.pdf` and `.png`).
Uses separate left/right y-axes in Panel (b) so Regression nRMSE and Classification Log-Loss
are never conflated on a single shared axis, with non-overlapping x-tick labels.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "paper" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.25), gridspec_kw={"width_ratios": [0.92, 1.48]})

# ---- Panel (a): Regression MCAR Missingness-Rate Sweep ----
rates = np.array([10, 30, 50, 70])
b0_reg = np.array([0.5461, 0.6619, 0.7598, 0.8565])
m1_reg = np.array([0.5371, 0.6498, 0.7466, 0.8502])
m4_reg = np.array([0.5348, 0.6483, 0.7439, 0.8481])

ax1.spines["right"].set_visible(False)
ax1.plot(rates, b0_reg, "o--", color="#64748b", lw=2.0, ms=5.5, label="Official TabICLv2 (B0)")
ax1.plot(rates, m1_reg, "s-", color="#0ea5e9", lw=2.0, ms=5.5, label="DeltaTabICL M1 (LoRA+NaN)")
ax1.plot(rates, m4_reg, "D-", color="#7c3aed", lw=2.2, ms=5.5, label="DeltaTabICL M4 (+CCMM+Fourier)")

xgb_rates = np.array([30, 50, 70])
xgb_vals = np.array([0.6833, 0.7775, 0.8659])
ax1.plot(xgb_rates, xgb_vals, "^:", color="#ef4444", lw=1.6, ms=5.2, alpha=0.85, label="XGBoost-Tuned (Native NaN)")

for r, v_b0, v_m4 in zip(rates, b0_reg, m4_reg):
    diff = v_m4 - v_b0
    ax1.annotate(
        f"{diff:+.3f}*",
        xy=(r, v_m4),
        xytext=(0, -14),
        textcoords="offset points",
        ha="center",
        fontsize=7.6,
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
ax1.legend(loc="upper left", frameon=True, framealpha=0.92)

# ---- Panel (b): Test-Time Missingness Shift (Twin Y-Axes: Reg nRMSE vs Clf Log-Loss) ----
labels = [
    "TabICLv2\n(B0)",
    "TabPFNv2",
    "XGB-Tuned\n+MissAug",
    "M1",
    "M2",
    "M1+\nQM15",
    "M1+\nCCMM",
    "M3\n(3-seed)",
]
reg_asym = [0.8707, 0.8592, 0.7772, 0.8585, 0.8499, 0.7459, 0.7450, 0.7471]
clf_ll   = [0.5533, 0.5312, 0.4591, 0.5408, 0.5033, 0.4447, 0.4471, 0.4373]

x = np.arange(len(labels))
w = 0.36

ax2_r = ax2.twinx()
ax2_r.spines["top"].set_visible(False)

c_reg = "#2563eb"
c_clf = "#d97706"

bars1 = ax2.bar(x - w / 2, reg_asym, width=w, color=c_reg, alpha=0.88, edgecolor="#1e3a8a", lw=0.6, label="Regression nRMSE (↓, left axis)")
bars2 = ax2_r.bar(x + w / 2, clf_ll, width=w, color=c_clf, alpha=0.85, edgecolor="#92400e", lw=0.6, hatch="//", label="Classification Log-Loss (↓, right axis)")

for b in bars1:
    h = b.get_height()
    ax2.text(b.get_x() + b.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", va="bottom", fontsize=6.6, color="#1e3a8a", fontweight="bold")
for b in bars2:
    h = b.get_height()
    ax2_r.text(b.get_x() + b.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=6.6, color="#92400e")

ax2.set_xticks(x)
ax2.set_xticklabels(labels, fontsize=7.6)
ax2.set_ylabel("Regression nRMSE (↓, 11 tables)", color=c_reg)
ax2_r.set_ylabel("Classification Log-Loss (↓, 25 tables)", color=c_clf)
ax2.tick_params(axis="y", labelcolor=c_reg)
ax2_r.tick_params(axis="y", labelcolor=c_clf)
ax2.set_ylim(0.68, 0.93)
ax2_r.set_ylim(0.38, 0.62)
ax2.set_title("(b) Test-Time Shift (Clean Train → 50% MCAR Test)")
ax2.grid(True, axis="y", linestyle="--", alpha=0.30)

h1, l1 = ax2.get_legend_handles_labels()
h2, l2 = ax2_r.get_legend_handles_labels()
ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, framealpha=0.92)

plt.tight_layout()
for ext in ("pdf", "png"):
    out_p = OUT_DIR / f"fig_stress_and_shift.{ext}"
    fig.savefig(out_p, dpi=240, bbox_inches="tight")
    print(f"Saved {out_p}")
plt.close(fig)
