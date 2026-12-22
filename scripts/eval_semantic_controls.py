"""Phase B Causal Attribution Controls: Inference-Time Shuffle/Zero & Retrained Shuffled-Name Control.

Tests whether Phase B's cold-start AUC gains stem from genuine column-name semantics
rather than generic capacity / real-OpenML domain adaptation / prior calibration.

Modes run:
  1. Existing `S1_ext_B0` (`sem_col_decay_ext_b0/step-00600.pt`) evaluated with:
     - `real`     : true column-name MiniLM embeddings
     - `shuffled` : global cross-dataset permutation of held-out column embeddings (3 seeds averaged? No, seed 101, 202, 303!)
     - `zero`     : zero vectors (verifies adapter cleanly reduces to B0)
  2. Existing `S1_ext` (`sem_col_decay_ext/step-00600.pt`) evaluated with:
     - `real`, `shuffled` (seed 101), `zero` (verifies adapter cleanly reduces to m3_clf)
  3. Retrained `S1_ext_B0_shuf` (`sem_col_decay_ext_b0_shuf/step-00600.pt`) if present,
     evaluated with `shuffled` (same condition as training) and `real`!
  4. Optional `--include_const`: retrained `S1_ext_B0_const` if present.

Outputs:
  - results/eval_semantic_controls.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deltatabicl.eval_data import load_pickle_compat  # noqa: E402
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL  # noqa: E402
from deltatabicl.semantic import FrozenTextEncoder, clean_column_name, is_meaningful_col_name  # noqa: E402
from scripts.eval_semantic import eval_model_on_heldout  # noqa: E402


class OverrideEncoder:
    """Wraps FrozenTextEncoder to remap column strings to shuffled/constant/zero embeddings."""

    def __init__(self, base: FrozenTextEncoder, mapping: Dict[str, np.ndarray] | None = None, mode: str = "real"):
        self.base = base
        self.mapping = mapping or {}
        self.mode = mode
        self.model_name = base.model_name

    @property
    def dim(self) -> int:
        return self.base.dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self.mode == "real":
            return self.base.encode(texts)
        if self.mode == "zero":
            return np.zeros((len(texts), self.dim), dtype=np.float32)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            if t in self.mapping:
                out[i] = self.mapping[t]
            else:
                out[i] = self.base.encode([t])[0]
        return out


def build_global_shuffle_map(items: list, base_enc: FrozenTextEncoder, seed: int) -> Dict[str, np.ndarray]:
    unique_cols = []
    seen = set()
    for it in items:
        df = it.X if isinstance(it.X, pd.DataFrame) else pd.DataFrame(it.X)
        for c in df.columns:
            if is_meaningful_col_name(c):
                txt = clean_column_name(c)
                if txt not in seen:
                    seen.add(txt)
                    unique_cols.append(txt)
    embs = base_enc.encode(unique_cols)
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(unique_cols))
    # Guarantee derangement where possible
    for i in range(len(unique_cols)):
        if perm[i] == i and len(unique_cols) > 1:
            j = (i + 1) % len(unique_cols)
            perm[i], perm[j] = perm[j], perm[i]
    return {unique_cols[i]: embs[perm[i]].copy() for i in range(len(unique_cols))}


def build_constant_map(items: list, base_enc: FrozenTextEncoder) -> Dict[str, np.ndarray]:
    unique_cols = []
    seen = set()
    for it in items:
        df = it.X if isinstance(it.X, pd.DataFrame) else pd.DataFrame(it.X)
        for c in df.columns:
            if is_meaningful_col_name(c):
                txt = clean_column_name(c)
                if txt not in seen:
                    seen.add(txt)
                    unique_cols.append(txt)
    embs = base_enc.encode(unique_cols)
    mv = embs.mean(axis=0, keepdims=True)
    mv = mv / (np.linalg.norm(mv, axis=1, keepdims=True) + 1e-8)
    vec = mv[0].astype(np.float32)
    return {t: vec.copy() for t in unique_cols}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--n_estimators", type=int, default=4)
    ap.add_argument("--out", default=str(REPO_ROOT / "results/eval_semantic_controls.json"))
    args = ap.parse_args()

    suite = load_pickle_compat(REPO_ROOT / "results/benchmark_cache/semantic_suite_ext.pkl")
    heldout = suite["heldout"]
    orig8 = set(suite["orig_heldout_names"])
    new10 = {it.name for it in heldout if it.name not in orig8}
    all18 = orig8 | new10

    enc_name = "sentence-transformers/all-MiniLM-L6-v2"
    cache_path = REPO_ROOT / "results/benchmark_cache/text_cache_sentence_transformers_all_MiniLM_L6_v2.pt"
    base_enc = FrozenTextEncoder(model_name=enc_name, device=args.device, cache_path=cache_path)
    shuf_map = build_global_shuffle_map(heldout, base_enc, seed=101)
    const_map = build_constant_map(heldout, base_enc)
    base_enc.save_cache()

    specs = [
        ("S1_ext_B0_real", REPO_ROOT / "results/runs/sem_col_decay_ext_b0/step-00600.pt", "real", None),
        ("S1_ext_B0_inf_shuf", REPO_ROOT / "results/runs/sem_col_decay_ext_b0/step-00600.pt", "shuffled", shuf_map),
        ("S1_ext_B0_inf_zero", REPO_ROOT / "results/runs/sem_col_decay_ext_b0/step-00600.pt", "zero", None),
        ("S1_ext_real", REPO_ROOT / "results/runs/sem_col_decay_ext/step-00600.pt", "real", None),
        ("S1_ext_inf_shuf", REPO_ROOT / "results/runs/sem_col_decay_ext/step-00600.pt", "shuffled", shuf_map),
        ("S1_ext_B0_retrain_shuf_eval_shuf", REPO_ROOT / "results/runs/sem_col_decay_ext_b0_shuf/step-00600.pt", "shuffled", shuf_map),
        ("S1_ext_B0_retrain_shuf_eval_real", REPO_ROOT / "results/runs/sem_col_decay_ext_b0_shuf/step-00600.pt", "real", None),
        ("S1_ext_B0_retrain_const_eval_const", REPO_ROOT / "results/runs/sem_col_decay_ext_b0_const/step-00600.pt", "constant", const_map),
    ]

    all_res = {}
    for label, ckpt, mode, mapping in specs:
        if not ckpt.exists():
            print(f"[skip] {label}: missing {ckpt}", flush=True)
            continue
        t0 = time.time()
        print(f"\n=== {label} (mode={mode}) ===", flush=True)
        model, _ = MissTabICL.load_delta(ckpt, device=args.device)
        enc = OverrideEncoder(base_enc, mapping=mapping, mode=mode)
        inf = MissTabICLInferencer(model, n_estimators=args.n_estimators, text_encoder=enc, device=args.device, seed=42)
        all_res[label] = eval_model_on_heldout(inf, heldout, repeats=args.repeats)
        print(f"  Done in {time.time()-t0:.1f}s", flush=True)
        del inf, model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Paired comparisons against B0 and real-vs-shuffled
    ext_b0_ref = json.loads((REPO_ROOT / "results/eval_semantic_ext18.json").read_text(encoding="utf-8"))
    b0_ref = ext_b0_ref["Official TabICLv2 (B0)"]
    m3_ref = ext_b0_ref["Phase A (m3_clf)"]
    summary = {}
    regimes = ["fewshot_16", "fewshot_32", "fewshot_64", "fewshot_64_mcar30", "fullshot_5fold"]

    def _stats(a_per, b_per, subset):
        da = {p["name"]: p["auc"] for p in a_per if p["name"] in subset}
        db = {p["name"]: p["auc"] for p in b_per if p["name"] in subset}
        ks = sorted(set(da) & set(db))
        diff = np.array([da[k] - db[k] for k in ks])
        p = 1.0 if np.allclose(diff, 0.0) else float(wilcoxon(diff).pvalue)
        return {
            "mean_a": float(np.mean([da[k] for k in ks])),
            "mean_delta": float(diff.mean()),
            "median_delta": float(np.median(diff)),
            "p": p,
            "wins": int((diff > 1e-4).sum()),
            "n": len(ks),
        }

    print("\n================ PHASE B CONTROL SUMMARY (FS-16 / FS-32 / FS-64 / FS-64+MCAR30 / Full) ================", flush=True)
    for label, res in all_res.items():
        summary[label] = {}
        ref_base = m3_ref if label.startswith("S1_ext_") and not label.startswith("S1_ext_B0") else b0_ref
        ref_name = "m3_clf" if ref_base is m3_ref else "B0"
        print(f"\n[{label}] (vs {ref_name}):", flush=True)
        for r in regimes:
            summary[label][r] = {}
            for sname, sset in [("all18", all18), ("orig8", orig8), ("new10", new10)]:
                st = _stats(res[r]["per_dataset"], ref_base[r]["per_dataset"], sset)
                summary[label][r][sname] = st
            s18, so, sn = summary[label][r]["all18"], summary[label][r]["orig8"], summary[label][r]["new10"]
            print(f"  {r:18s} | all18={s18['mean_a']:.4f} ({s18['mean_delta']:+.4f}, p={s18['p']:.4f}, {s18['wins']}/18) | orig8={so['mean_delta']:+.4f} (p={so['p']:.4f}) | new10={sn['mean_delta']:+.4f} (p={sn['p']:.4f})", flush=True)

    # Direct real vs shuffled tests
    direct = {}
    for pair in [
        ("S1_ext_B0_real", "S1_ext_B0_inf_shuf"),
        ("S1_ext_real", "S1_ext_inf_shuf"),
        ("S1_ext_B0_real", "S1_ext_B0_retrain_shuf_eval_shuf"),
        ("S1_ext_B0_real", "S1_ext_B0_retrain_const_eval_const"),
    ]:
        a, b = pair
        if a in all_res and b in all_res:
            key = f"{a}_vs_{b}"
            direct[key] = {}
            print(f"\n[DIRECT {a} vs {b}]:", flush=True)
            for r in regimes:
                direct[key][r] = {sn: _stats(all_res[a][r]["per_dataset"], all_res[b][r]["per_dataset"], ss) for sn, ss in [("all18", all18), ("orig8", orig8), ("new10", new10)]}
                s18, so, sn = direct[key][r]["all18"], direct[key][r]["orig8"], direct[key][r]["new10"]
                print(f"  {r:18s} | all18 diff={s18['mean_delta']:+.4f} (p={s18['p']:.4f}, {s18['wins']}/18) | orig8={so['mean_delta']:+.4f} (p={so['p']:.4f}) | new10={sn['mean_delta']:+.4f} (p={sn['p']:.4f})", flush=True)

    payload = {"results": all_res, "summary_vs_base": summary, "direct_comparisons": direct}
    out_p = Path(args.out)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
