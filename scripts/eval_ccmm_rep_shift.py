"""Mechanistic verification of CCMM representation alignment under test-time missingness shift.

For each dataset in the 36-dataset TabArena benchmark (11 regression + 25 classification),
under `asym_test_mcar_50` (clean training context, 50% MCAR query rows), this script measures
how much each model's `TF_row` query-row representation shifts relative to the identical clean
query row:
  - Cosine distance:      1 - cos(r_clean, r_mcar50)          (lower = closer to clean)
  - Relative L2 shift:    ||r_mcar50 - r_clean||_2 / ||r_clean||_2  (scale-invariant)
  - Raw L2 distance:      ||r_mcar50 - r_clean||_2

If training-time CCMM regularizes `TF_row` to map incomplete queries closer to clean-row
representations, M1+CCMM / M3 / M4 should exhibit markedly smaller representation shift than
B0 / M0 / M1 — turning the Section 4.3 conjecture into direct empirical evidence.

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_ccmm_rep_shift.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from eval_stress_probe import build_inferencer, inject_stress, safe_wilcoxon  # noqa: E402
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from probe_missingness import _pos_idx  # noqa: E402


@torch.no_grad()
def extract_query_row_repr(inf, X_tr, y_tr, X_te) -> torch.Tensor:
    """Extract TF_row output representation (n_test, C*E) for the first ensemble view (E=1)."""
    variants, _, _, train_size = inf._prepare_variants(X_tr, y_tr, X_te)
    Xv, Mv, yv, _, _, _ = variants[0]
    model = inf.model
    Xt = torch.from_numpy(Xv).unsqueeze(0).to(inf.device)
    Mt = torch.from_numpy(Mv).unsqueeze(0).to(inf.device)
    yt = torch.from_numpy(np.asarray(yv, dtype=np.float32)).unsqueeze(0).to(inf.device)

    X_imp, nan_mask = model.context_impute(Xt, train_size)
    miss = nan_mask | Mt
    col_emb, m_grp = model._run_col_embedder(X_imp, miss, yt, train_size)
    row_repr, _ = model._run_row_interactor(col_emb, m_grp, return_cell_tokens=False)
    return row_repr[0, train_size:].detach().float().cpu()  # (n_test, C*E)


def eval_task_rep_shift(task: str, items, models: list[tuple[str, str | None]], device: str = "cuda") -> dict:
    is_clf = task == "clf"
    out = {}
    print(f"\n================ TF_ROW REPRESENTATION SHIFT ({task.upper()}, {len(items)} datasets, 5-fold) ================", flush=True)

    for mname, ckpt in models:
        t0 = time.time()
        inf = build_inferencer(task, ckpt, device=device, n_estimators=1)
        per_ds = []
        for idx_ds, it in enumerate(items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]

            X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
            splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) if is_clf else KFold(n_splits=5, shuffle=True, random_state=42)
            splits = splitter.split(np.zeros(len(y_raw)), y_raw) if is_clf else splitter.split(np.zeros(len(y_raw)))

            cos_dists, rel_l2s, raw_l2s = [], [], []
            for tr_idx, te_idx in splits:
                X_tr = _pos_idx(X_raw, tr_idx)
                y_tr = y_raw[tr_idx]
                R_clean = extract_query_row_repr(inf, X_tr, y_tr, _pos_idx(X_raw, te_idx))
                R_mcar = extract_query_row_repr(inf, X_tr, y_tr, _pos_idx(X_m, te_idx))

                cos_sim = F.cosine_similarity(R_clean, R_mcar, dim=-1)
                cos_d = (1.0 - cos_sim).mean().item()
                diff_norm = (R_mcar - R_clean).norm(dim=-1)
                clean_norm = R_clean.norm(dim=-1).clamp_min(1e-8)
                rel_l2 = (diff_norm / clean_norm).mean().item()
                raw_l2 = diff_norm.mean().item()

                cos_dists.append(cos_d)
                rel_l2s.append(rel_l2)
                raw_l2s.append(raw_l2)

            per_ds.append({
                "name": name,
                "cos_dist": float(np.mean(cos_dists)),
                "rel_l2": float(np.mean(rel_l2s)),
                "raw_l2": float(np.mean(raw_l2s)),
            })

        out[mname] = {
            "mean_cos_dist": float(np.mean([d["cos_dist"] for d in per_ds])),
            "mean_rel_l2": float(np.mean([d["rel_l2"] for d in per_ds])),
            "mean_raw_l2": float(np.mean([d["raw_l2"] for d in per_ds])),
            "per_dataset": per_ds,
        }
        print(
            f"  [{mname:10s}] cos_dist={out[mname]['mean_cos_dist']:.4f} | "
            f"rel_l2={out[mname]['mean_rel_l2']:.4f} | raw_l2={out[mname]['mean_raw_l2']:.4f} "
            f"({time.time() - t0:.1f}s)",
            flush=True,
        )
        del inf
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out


def format_summary_md(res: dict) -> str:
    lines = ["# CCMM Mechanistic Verification: TF_row Representation Shift (Clean vs 50% MCAR Query)\n"]
    for task_key, title in [("regression", "Regression (11 TabArena Datasets)"), ("classification", "Classification (25 TabArena Datasets)")]:
        sub = res[task_key]
        b0_cos = [d["cos_dist"] for d in sub["B0"]["per_dataset"]]
        b0_rel = [d["rel_l2"] for d in sub["B0"]["per_dataset"]]
        m1_cos = [d["cos_dist"] for d in sub["M1"]["per_dataset"]]
        m1_rel = [d["rel_l2"] for d in sub["M1"]["per_dataset"]]

        lines.append(f"## {title}\n")
        lines.append("| Model | Cos Dist (↓) | Δ vs B0 | p vs B0 | p vs M1 | Rel L2 Shift (↓) | Δ vs B0 | p vs B0 | p vs M1 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mname, data in sub.items():
            c_vals = [d["cos_dist"] for d in data["per_dataset"]]
            r_vals = [d["rel_l2"] for d in data["per_dataset"]]
            cm, rm = data["mean_cos_dist"], data["mean_rel_l2"]
            dc = cm - sub["B0"]["mean_cos_dist"]
            dr = rm - sub["B0"]["mean_rel_l2"]
            pc_b0 = safe_wilcoxon(c_vals, b0_cos) if mname != "B0" else 1.0
            pc_m1 = safe_wilcoxon(c_vals, m1_cos) if mname != "M1" else 1.0
            pr_b0 = safe_wilcoxon(r_vals, b0_rel) if mname != "B0" else 1.0
            pr_m1 = safe_wilcoxon(r_vals, m1_rel) if mname != "M1" else 1.0
            lines.append(
                f"| {mname} | {cm:.4f} | {dc:+.4f} | {pc_b0:.4f} | {pc_m1:.4f} | "
                f"{rm:.4f} | {dr:+.4f} | {pr_b0:.4f} | {pr_m1:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    man = json.loads((REPO_ROOT / "results/benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    reg_models = [
        ("B0", None),
        ("M0", str(REPO_ROOT / "results/runs/m0_lora_reg/step-05000.pt")),
        ("M1", str(REPO_ROOT / "results/runs/m1_reg/step-05000.pt")),
        ("M2", str(REPO_ROOT / "results/runs/m2_reg/step-05000.pt")),
        ("M1+CCMM", str(REPO_ROOT / "results/runs/m1c_reg/step-05000.pt")),
        ("M3", str(REPO_ROOT / "results/runs/m3_reg/step-05000.pt")),
        ("M4", str(REPO_ROOT / "results/runs/m4_reg/step-05000.pt")),
    ]
    clf_models = [
        ("B0", None),
        ("M1", str(REPO_ROOT / "results/runs/m1_clf/step-05000.pt")),
        ("M2", str(REPO_ROOT / "results/runs/m2_clf/step-05000.pt")),
        ("M1+CCMM", str(REPO_ROOT / "results/runs/m1c_clf/step-05000.pt")),
        ("M3", str(REPO_ROOT / "results/runs/m3_clf/step-05000.pt")),
        ("M4", str(REPO_ROOT / "results/runs/m4_clf/step-05000.pt")),
    ]

    res = {
        "regression": eval_task_rep_shift("reg", reg_items, reg_models, device=device),
        "classification": eval_task_rep_shift("clf", clf_items, clf_models, device=device),
    }

    out_json = REPO_ROOT / "results/eval_ccmm_rep_shift.json"
    out_md = REPO_ROOT / "results/summary_ccmm_rep_shift.md"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    md_text = format_summary_md(res)
    out_md.write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    print(f"Saved: {out_json} and {out_md}", flush=True)


if __name__ == "__main__":
    main()
