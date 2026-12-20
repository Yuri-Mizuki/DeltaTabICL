"""Held-Out Zero-Shot Semantic & Few-Shot Evaluator for Phase B (OmniTabICL-Semantic).

Evaluates strictly on the 8 COMPLETELY UNSEEN TabArena semantic datasets
(`HELD_OUT_SEMANTIC_TEST`) across 4 challenging regimes:
  1. `fewshot_16`        : 16 training rows (extreme cold start)
  2. `fewshot_32`        : 32 training rows (realistic cold start)
  3. `fewshot_64`        : 64 training rows (low-data regime)
  4. `fewshot_64_mcar30` : 64 training rows + 30% MCAR missingness (Phase A + B synergy!)

Compares Official TabICLv2 (B0), Phase A (`m3_clf`), and Phase A+B (`OmniTabICL-Semantic`)
using identical stratified splits & missingness masks (5 repeats per dataset).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from deltatabicl.semantic import FrozenTextEncoder  # noqa: E402
from scripts.train_semantic import HELD_OUT_SEMANTIC_TEST  # noqa: E402


def stratified_fewshot_split(y: np.ndarray, n_train: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(seed)
    classes = np.unique(y)
    tr_parts, rem_parts = [], []
    for c in classes:
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        take = min(2, max(1, len(idx) // 4))
        tr_parts.append(idx[:take])
        rem_parts.append(idx[take:])
    tr_idx = np.concatenate(tr_parts)
    rem = np.concatenate(rem_parts)
    rng.shuffle(rem)
    need = max(0, n_train - len(tr_idx))
    tr_idx = np.concatenate([tr_idx, rem[:need]])
    te_idx = rem[need:]
    return tr_idx, te_idx


def inject_mcar_df(df: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    out = df.copy()
    mask = rng.rand(*out.shape) < rate
    for j in range(out.shape[1]):
        if mask[:, j].any():
            out.iloc[mask[:, j], j] = np.nan
    return out


def eval_model_on_heldout(
    inferencer: MissTabICLInferencer,
    items: list,
    *,
    repeats: int = 5,
    seed: int = 42,
) -> dict:
    regimes = [
        ("fewshot_16", 16, 0.0),
        ("fewshot_32", 32, 0.0),
        ("fewshot_64", 64, 0.0),
        ("fewshot_64_mcar30", 64, 0.30),
        ("fullshot_5fold", -1, 0.0),
    ]
    summary = {}
    for rname, n_tr, mcar_rate in regimes:
        per_ds = []
        for it in items:
            df = it.X if isinstance(it.X, pd.DataFrame) else pd.DataFrame(it.X)
            y = LabelEncoder().fit_transform(np.asarray(it.y))
            n_cls = len(np.unique(y))
            aucs = []
            if n_tr < 0:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                for tr_idx, te_idx in skf.split(df, y):
                    X_tr = df.iloc[tr_idx].reset_index(drop=True)
                    X_te = df.iloc[te_idx].reset_index(drop=True)
                    probs = inferencer.predict_proba(X_tr, y[tr_idx], X_te)
                    if n_cls == 2:
                        auc = float(roc_auc_score(y[te_idx], probs[:, 1]))
                    else:
                        auc = float(roc_auc_score(y[te_idx], probs, multi_class="ovr", average="macro"))
                    aucs.append(auc)
            else:
                for rep in range(repeats):
                    tr_idx, te_idx = stratified_fewshot_split(y, n_tr, seed + rep * 97 + len(it.name))
                    X_tr = df.iloc[tr_idx].reset_index(drop=True)
                    X_te = df.iloc[te_idx].reset_index(drop=True)
                    if mcar_rate > 0.0:
                        X_tr = inject_mcar_df(X_tr, mcar_rate, seed + rep * 131)
                        X_te = inject_mcar_df(X_te, mcar_rate, seed + rep * 131 + 1)
                    probs = inferencer.predict_proba(X_tr, y[tr_idx], X_te)
                    if n_cls == 2:
                        auc = float(roc_auc_score(y[te_idx], probs[:, 1]))
                    else:
                        auc = float(roc_auc_score(y[te_idx], probs, multi_class="ovr", average="macro"))
                    aucs.append(auc)
            per_ds.append({"name": it.name, "auc": float(np.mean(aucs))})
        mean_auc = float(np.mean([p["auc"] for p in per_ds]))
        summary[rname] = {"mean_auc": mean_auc, "per_dataset": per_ds}
        print(f"  [{rname:18s}] Mean Held-Out AUC = {mean_auc:.4f}", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=[], help="List of label=path pairs (or 'official')")
    ap.add_argument("--suite_path", default=None, help="Optional extended semantic suite pickle ({train, heldout})")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n_estimators", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    orig_ho_names = set(HELD_OUT_SEMANTIC_TEST)
    if args.suite_path:
        suite_obj = load_pickle_compat(Path(args.suite_path))
        heldout = suite_obj["heldout"]
        if "orig_heldout_names" in suite_obj:
            orig_ho_names = set(suite_obj["orig_heldout_names"])
    else:
        man = json.loads((REPO_ROOT / "results" / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
        all_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
        heldout = [it for it in all_items if it.name in HELD_OUT_SEMANTIC_TEST]
    print(f"[eval_semantic] Evaluating on {len(heldout)} strictly held-out semantic datasets ({args.repeats} repeats each)")

    encoders: dict[str, FrozenTextEncoder] = {}

    def get_encoder(model_name: str) -> FrozenTextEncoder:
        if model_name not in encoders:
            enc_tag = model_name.replace("/", "_").replace("-", "_")
            cp = REPO_ROOT / "results" / "benchmark_cache" / f"text_cache_{enc_tag}.pt"
            encoders[model_name] = FrozenTextEncoder(model_name=model_name, device=args.device, cache_path=cp)
        return encoders[model_name]

    all_res = {}
    for spec in args.ckpts:
        t0 = time.time()
        if spec == "official":
            label = "Official TabICLv2 (B0)"
            cfg = MissTabICLConfig(task="clf", use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
            model = MissTabICL.from_official(cfg, device=args.device)
        else:
            label, path = spec.split("=", 1)
            model, _ = MissTabICL.load_delta(path, device=args.device)

        enc_used = get_encoder(model.cfg.sem_model_name) if model.cfg.use_semantic else None
        print(
            f"\n=== {label} (sem={model.cfg.use_semantic}, mode={model.cfg.sem_mode}, "
            f"gate={model.cfg.sem_adaptive_gate}, decay_n0={model.cfg.sem_decay_n0}, "
            f"enc={model.cfg.sem_model_name if model.cfg.use_semantic else 'none'}) ===",
            flush=True,
        )
        if model.semantic_adapter is not None and (model.semantic_adapter.adaptive_gate or model.semantic_adapter.decay_n0 > 0):
            gates_str = ", ".join(
                f"N={n}:({model.semantic_adapter.get_context_gates(n, torch.device(args.device), torch.float32)[0].item():.3f},{model.semantic_adapter.get_context_gates(n, torch.device(args.device), torch.float32)[1].item():.3f})"
                for n in [16, 32, 64, 256, 800]
            )
            print(f"  [Effective Gate (g_col, g_cell)] {gates_str}", flush=True)
        inf = MissTabICLInferencer(
            model,
            n_estimators=args.n_estimators,
            text_encoder=enc_used,
            device=args.device,
            seed=42,
        )
        all_res[label] = eval_model_on_heldout(inf, heldout, repeats=args.repeats)
        print(f"  Done in {time.time() - t0:.1f}s", flush=True)

    for enc in encoders.values():
        enc.save_cache()

    # Print clean Markdown comparison tables (with Wilcoxon paired p-value & W/T/L)
    regimes = ["fewshot_16", "fewshot_32", "fewshot_64", "fewshot_64_mcar30", "fullshot_5fold"]
    b0 = all_res.get("Official TabICLv2 (B0)")

    def _paired_stats(per_m: list[dict], per_b: list[dict], subset: set[str] | None = None):
        dm = {p["name"]: p["auc"] for p in per_m if subset is None or p["name"] in subset}
        db = {p["name"]: p["auc"] for p in per_b if subset is None or p["name"] in subset}
        common = sorted(set(dm) & set(db))
        diffs = np.array([dm[k] - db[k] for k in common], dtype=np.float64)
        mean_m = float(np.mean([dm[k] for k in common]))
        mean_d = float(np.mean(diffs))
        wins = int(np.sum(diffs > 1e-4))
        losses = int(np.sum(diffs < -1e-4))
        ties = len(common) - wins - losses
        if len(common) < 6 or np.allclose(diffs, 0.0):
            p_str = "—"
        else:
            try:
                _, p = wilcoxon(diffs, zero_method="wilcox")
                p_str = f"{p:.4f}" if p >= 0.0001 else "<.0001"
            except Exception:
                p_str = "—"
        return mean_m, mean_d, p_str, f"{wins}/{ties}/{losses}"

    def _render_table(title: str, subset: set[str] | None = None) -> str:
        lines = [
            f"### {title}\n",
            "| Model | Few-Shot 16 | Few-Shot 32 | Few-Shot 64 | FS-64 + MCAR 30% | Full-Shot (800) | Avg Few-Shot Δ vs B0 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for label, res in all_res.items():
            cells = []
            fs_deltas = []
            for r in regimes:
                if b0 and label != "Official TabICLv2 (B0)":
                    v, d, p_str, wtl = _paired_stats(res[r]["per_dataset"], b0[r]["per_dataset"], subset)
                    if r != "fullshot_5fold":
                        fs_deltas.append(d)
                    cells.append(f"{v:.4f} ({d:+.4f}, p={p_str}, {wtl})")
                else:
                    vals = [p["auc"] for p in res[r]["per_dataset"] if subset is None or p["name"] in subset]
                    cells.append(f"{float(np.mean(vals)):.4f}")
            avg_d = f"{float(np.mean(fs_deltas)):+.4f}" if fs_deltas else "—"
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {avg_d} |")
        return "\n".join(lines)

    md_parts = [_render_table(f"Phase B: Held-Out Zero-Shot Semantic Benchmark ({len(heldout)} Unseen Datasets, ROC-AUC ↑)")]
    if len(heldout) > len(orig_ho_names):
        md_parts.append("\n" + _render_table("Original 8 Held-Out TabArena Subset (ROC-AUC ↑)", subset=orig_ho_names))
    md_text = "\n".join(md_parts)
    print("\n" + md_text)

    out_path = Path(args.out) if args.out else (REPO_ROOT / "results" / "eval_semantic_heldout.json")
    out_path.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path = out_path.with_suffix(".md")
    md_path.write_text(md_text + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path} & {md_path}")


if __name__ == "__main__":
    main()
