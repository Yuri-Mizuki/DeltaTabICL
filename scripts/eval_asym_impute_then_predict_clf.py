"""Evaluate 'Impute-then-Predict' (KNN / MICE / MissForest fit on clean train fold -> Official B0)
under `asym_test_mcar_50` (Train Clean -> Test 50% MCAR) on the 25 TabArena classification datasets.

Mirrors `eval_asym_impute_then_predict.py` (regression) for methodological consistency in Table 3.

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_asym_impute_then_predict_clf.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from eval_impute_then_predict import _impute_fold_numeric  # noqa: E402
from eval_stress_probe import inject_stress, multiclass_brier  # noqa: E402
from probe_missingness import _pos_idx  # noqa: E402

RES_DIR = REPO_ROOT / "results"


def safe_w(a, b):
    try:
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return float("nan")


def main():
    man = json.loads((RES_DIR / "benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    clf_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))

    cfg = MissTabICLConfig(task="clf", use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
    model = MissTabICL.from_official(cfg, device="cuda")
    inf = MissTabICLInferencer(model, n_estimators=4, device="cuda", seed=42)

    qm = json.loads((RES_DIR / "runs/m1_qmask_clf/eval_step-05000_asym50.json").read_text(encoding="utf-8"))
    qm_auc = {p["name"]: p["auc"] for p in qm["per_dataset"]}
    qm_ll = {p["name"]: p["logloss"] for p in qm["per_dataset"]}
    qm_br = {p["name"]: p["brier"] for p in qm["per_dataset"]}

    out = {}
    for method in ("knn5", "mice", "missforest"):
        t0 = time.time()
        per = []
        imp_times = []
        for idx_ds, it in enumerate(clf_items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]
            X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            n_c = len(np.unique(y_raw))
            aucs, lls, brs = [], [], []
            for f_i, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(y_raw)), y_raw)):
                X_tr_c = _pos_idx(X_raw, tr_idx)
                X_te_m = _pos_idx(X_m, te_idx)
                X_tr_imp, X_te_imp, imp_ms = _impute_fold_numeric(X_tr_c, X_te_m, method, seed=42 + f_i)
                imp_times.append(imp_ms)
                proba = inf.predict_proba(X_tr_imp, y_raw[tr_idx], X_te_imp)
                proba = np.clip(proba, 1e-7, 1.0 - 1e-7)
                proba = proba / proba.sum(axis=1, keepdims=True)
                y_te = y_raw[te_idx]
                auc = roc_auc_score(y_te, proba[:, 1]) if n_c == 2 else roc_auc_score(y_te, proba, multi_class="ovr", average="macro")
                aucs.append(float(auc))
                lls.append(float(log_loss(y_te, proba, labels=list(range(n_c)))))
                brs.append(multiclass_brier(y_te, proba))
            per.append({
                "name": name,
                "auc": float(np.mean(aucs)),
                "logloss": float(np.mean(lls)),
                "brier": float(np.mean(brs)),
            })

        names = [p["name"] for p in per]
        auc_v = [p["auc"] for p in per]
        ll_v = [p["logloss"] for p in per]
        br_v = [p["brier"] for p in per]

        out[method] = {
            "mean_auc": float(np.mean(auc_v)),
            "mean_logloss": float(np.mean(ll_v)),
            "mean_brier": float(np.mean(br_v)),
            "mean_imp_ms": float(np.mean(imp_times)),
            "p_auc_vs_qm15": safe_w(auc_v, [qm_auc[k] for k in names]),
            "p_ll_vs_qm15": safe_w(ll_v, [qm_ll[k] for k in names]),
            "p_brier_vs_qm15": safe_w(br_v, [qm_br[k] for k in names]),
            "per_dataset": per,
        }
        print(
            f"[{method:10s}+B0] asym_test_mcar_50 CLF: "
            f"AUC={out[method]['mean_auc']:.4f} (p={out[method]['p_auc_vs_qm15']:.5f}) | "
            f"LL={out[method]['mean_logloss']:.4f} (p={out[method]['p_ll_vs_qm15']:.5f}) | "
            f"Brier={out[method]['mean_brier']:.4f} (p={out[method]['p_brier_vs_qm15']:.5f}) | "
            f"imp_time={out[method]['mean_imp_ms']:.1f}ms/fold ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out_p = RES_DIR / "eval_asym_impute_then_predict_clf.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
