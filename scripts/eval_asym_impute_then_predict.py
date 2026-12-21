"""Evaluate 'Impute-then-Predict' (KNN / MICE / MissForest fit on clean train fold -> Official B0)
under `asym_test_mcar_50` (Train Clean -> Test 50% MCAR) on the 11 TabArena regression datasets.

Usage:
    D:/miniconda3/envs/tabmod/python.exe scripts/eval_asym_impute_then_predict.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.model_selection import KFold

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (REPO_ROOT, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from deltatabicl.inference import MissTabICLInferencer  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from eval_impute_then_predict import _impute_fold_numeric  # noqa: E402
from eval_stress_probe import inject_stress  # noqa: E402
from probe_missingness import _pos_idx  # noqa: E402

RES_DIR = REPO_ROOT / "results"


def safe_w(a, b):
    try:
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return float("nan")


def main():
    man = json.loads((RES_DIR / "benchmark_cache/suite_manifest.json").read_text(encoding="utf-8"))
    reg_items = load_pickle_compat(resolve_repo_path(man["reg_path"]))

    cfg = MissTabICLConfig(task="reg", use_nan_embed=False, lora_rank=0, use_hier_attn=False, use_ccmm=False)
    model = MissTabICL.from_official(cfg, device="cuda")
    inf = MissTabICLInferencer(model, n_estimators=4, device="cuda", seed=42)

    qm = json.loads((RES_DIR / "runs/m1_qmask_reg/eval_step-05000_asym50.json").read_text(encoding="utf-8"))
    m1c = json.loads((RES_DIR / "runs/m1c_reg/eval_step-05000_asym50.json").read_text(encoding="utf-8"))
    qm_v = [p["nrmse"] for p in qm["per_dataset"]]
    m1c_v = [p["nrmse"] for p in m1c["per_dataset"]]

    out = {}
    for method in ("knn5", "mice", "missforest"):
        t0 = time.time()
        per = []
        imp_times = []
        for idx_ds, it in enumerate(reg_items):
            X_raw = it.X if hasattr(it, "X") else it["X"]
            y_raw = it.y if hasattr(it, "y") else it["y"]
            name = it.name if hasattr(it, "name") else it["name"]
            X_m = inject_stress(X_raw, "mcar_50", seed=42 + idx_ds * 17)
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            nrmses = []
            for f_i, (tr_idx, te_idx) in enumerate(kf.split(np.zeros(len(y_raw)))):
                X_tr_c = _pos_idx(X_raw, tr_idx)
                X_te_m = _pos_idx(X_m, te_idx)
                X_tr_imp, X_te_imp, imp_ms = _impute_fold_numeric(X_tr_c, X_te_m, method, seed=42 + f_i)
                imp_times.append(imp_ms)
                pred = inf.predict(X_tr_imp, y_raw[tr_idx], X_te_imp)
                rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
                sd = float(np.std(y_raw[te_idx])) + 1e-12
                nrmses.append(rmse / sd)
            per.append({"name": name, "nrmse": float(np.mean(nrmses))})
        vals = [p["nrmse"] for p in per]
        out[method] = {
            "mean_nrmse": float(np.mean(vals)),
            "mean_imp_ms": float(np.mean(imp_times)),
            "p_vs_qm15": safe_w(vals, qm_v),
            "p_vs_m1c": safe_w(vals, m1c_v),
            "per_dataset": per,
        }
        print(
            f"[{method:10s}+B0] asym_test_mcar_50: nRMSE={out[method]['mean_nrmse']:.4f} "
            f"(vs QM15 {out[method]['mean_nrmse']-np.mean(qm_v):+.4f}, p={out[method]['p_vs_qm15']:.4f}; "
            f"vs M1c p={out[method]['p_vs_m1c']:.4f}) | imp_time={out[method]['mean_imp_ms']:.1f}ms/fold ({time.time()-t0:.1f}s)",
            flush=True,
        )

    out_p = RES_DIR / "eval_asym_impute_then_predict_reg.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
