"""Aggregate and print a publication-ready Markdown comparison table across Official, XGBoost, and MissTabICL runs.

Supports both:
  - `--suite fast` (9 clf / 4 reg cached probe suite)
  - `--suite full` (36 TabArena datasets: 25 clf + 11 reg, with Wilcoxon paired p-value & 7 natural-NaN subset!)

Usage:
    D:/miniconda3/envs/tabmod/python.exe compare_results.py --task clf --suite fast
    D:/miniconda3/envs/tabmod/python.exe compare_results.py --task clf --suite full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"


def _paired_p(vals_model: dict[str, float], vals_base: dict[str, float]) -> str:
    common = sorted(set(vals_model) & set(vals_base))
    if len(common) < 6:
        return "—"
    diffs = np.array([vals_model[k] - vals_base[k] for k in common], dtype=np.float64)
    if np.allclose(diffs, 0.0):
        return "1.00"
    try:
        _, p = wilcoxon(diffs, zero_method="wilcox")
        return f"{p:.3f}" if p >= 0.001 else "<.001"
    except Exception:
        return "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["clf", "reg"], default="clf")
    ap.add_argument("--suite", choices=["fast", "full"], default="fast")
    args = ap.parse_args()

    regimes = ["clean", "mcar_30", "block_30", "mnar_censor_30", "mnar_informative_30"]
    metric_key = "mean_auc" if args.task == "clf" else "mean_nrmse"
    per_key = "auc" if args.task == "clf" else "nrmse"
    higher_better = args.task == "clf"

    rows = []
    official_scores: dict[str, float] = {}
    official_per: dict[str, dict[str, float]] = {}

    if args.suite == "fast":
        probe_path = RES_DIR / "missingness_baseline_probe.json"
        if probe_path.exists():
            probe = json.loads(probe_path.read_text(encoding="utf-8"))[args.task]
            for m_key, label in [
                ("tabicl", "Official TabICLv2 (B0)"),
                ("tabicl_na_ind", "TabICLv2 + 0/1 Cols (B1)"),
                ("xgboost", "XGBoost Native NaN (B1)"),
            ]:
                scores = {r: probe[r][m_key][metric_key] for r in regimes if r in probe}
                per = {
                    r: {p["name"]: p[per_key] for p in probe[r][m_key]["per_dataset"]}
                    for r in regimes
                    if r in probe
                }
                if m_key == "tabicl":
                    official_scores, official_per = scores, per
                rows.append((label, scores, per, None))
    else:
        off_full = RES_DIR / f"eval_official_{args.task}_full.json"
        if off_full.exists():
            data = json.loads(off_full.read_text(encoding="utf-8"))
            res = data["results"]
            official_scores = {r: res[r][metric_key] for r in regimes if r in res}
            official_per = {
                r: {p["name"]: p[per_key] for p in res[r]["per_dataset"]}
                for r in regimes
                if r in res
            }
            rows.append(("Official TabICLv2 (B0)", official_scores, official_per, None))
        # Also include optional full-suite baseline probe (XGBoost / naive 0/1 cols) if present
        probe_full = RES_DIR / f"full_baseline_probe_{args.task}.json"
        if probe_full.exists():
            pf = json.loads(probe_full.read_text(encoding="utf-8"))
            for m_key, label in [
                ("tabicl_na_ind", "TabICLv2 + 0/1 Cols (B1)"),
                ("xgboost", "XGBoost Native NaN (B1)"),
                ("lightgbm", "LightGBM Native NaN (B2)"),
                ("catboost", "CatBoost Native NaN (B3)"),
            ]:
                if m_key not in pf:
                    continue
                scores = {r: pf[m_key][r][metric_key] for r in regimes if r in pf[m_key]}
                per = {
                    r: {p["name"]: p[per_key] for p in pf[m_key][r]["per_dataset"]}
                    for r in regimes
                    if r in pf[m_key]
                }
                rows.append((label, scores, per, None))

    runs_dir = RES_DIR / "runs"
    if runs_dir.exists():
        for run_dir in sorted(runs_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            for eval_file in sorted(run_dir.glob("eval_*.json")):
                data = json.loads(eval_file.read_text(encoding="utf-8"))
                if data.get("task") != args.task:
                    continue
                file_suite = data.get("suite", "fast")
                if file_suite != args.suite:
                    continue
                res = data["results"]
                scores = {r: res[r][metric_key] for r in regimes if r in res}
                per = {
                    r: {p["name"]: p[per_key] for p in res[r]["per_dataset"]}
                    for r in regimes
                    if r in res
                }
                imp = data.get("imputation")
                imp_str = (
                    f"{imp['mean_ccmm_rmse']:.4f} (base {imp['mean_baseline_rmse']:.4f})"
                    if imp
                    else "—"
                )
                rows.append((data["tag"], scores, per, imp_str))

    metric_name = "ROC-AUC (↑)" if higher_better else "nRMSE (↓)"
    print(f"### Task: {args.task.upper()} | Suite: {args.suite} | Metric: {metric_name}\n")
    hdr = "| Model | " + " | ".join(regimes) + " | Avg Missing Δ vs B0 | Impute RMSE |"
    sep = "|---|" + "---:|" * len(regimes) + "---:|---|"
    print(hdr)
    print(sep)

    miss_regimes = [r for r in regimes if r != "clean"]
    for label, scores, per, imp_str in rows:
        cells = []
        deltas = []
        for r in regimes:
            v = scores.get(r)
            if v is None:
                cells.append("—")
                continue
            if official_scores and r in official_scores and label != "Official TabICLv2 (B0)":
                d = v - official_scores[r]
                if r in miss_regimes:
                    deltas.append(d)
                p_str = ""
                if args.suite == "full" and r in per and r in official_per:
                    ps = _paired_p(per[r], official_per[r])
                    if ps != "—":
                        p_str = f", p={ps}"
                cells.append(f"{v:.4f} ({d:+.4f}{p_str})")
            else:
                cells.append(f"{v:.4f}")
        avg_d = f"{sum(deltas)/len(deltas):+.4f}" if deltas else "—"
        print(f"| {label} | " + " | ".join(cells) + f" | {avg_d} | {imp_str or '—'} |")

    # If full suite clf, also report the 7 naturally-missing real-world datasets on `clean`!
    man_path = RES_DIR / "benchmark_cache" / "suite_manifest.json"
    if args.suite == "full" and args.task == "clf" and man_path.exists() and rows:
        man = json.loads(man_path.read_text(encoding="utf-8"))
        nat_names = [d["name"] for d in man["datasets"] if d["task"] == "clf" and d["orig_na_rate"] > 0]
        if nat_names:
            print(f"\n#### Natural Real-World Missingness Subset ({len(nat_names)} datasets, `clean` = native NaNs only)\n")
            print("| Model | Natural-NaN Mean AUC | Δ vs B0 |")
            print("|---|---:|---:|")
            off_nat = None
            for label, _, per, _ in rows:
                if "clean" not in per:
                    continue
                vals = [per["clean"][n] for n in nat_names if n in per["clean"]]
                if not vals:
                    continue
                m_val = float(np.mean(vals))
                if label == "Official TabICLv2 (B0)":
                    off_nat = m_val
                    print(f"| {label} | {m_val:.4f} | — |")
                else:
                    d_str = f"{m_val - off_nat:+.4f}" if off_nat is not None else "—"
                    print(f"| {label} | {m_val:.4f} | {d_str} |")


if __name__ == "__main__":
    main()
