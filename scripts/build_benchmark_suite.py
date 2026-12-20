"""Build a resume-grade 30+ dataset benchmark suite from TabArena v0.1 (classification + regression).

Unlike `lite/eval_data.py` (which capped at <=10 features and only kept 9 clf datasets),
this script pulls up to 25-30 classification tasks and 10-15 regression tasks directly from
the official 51 TabArena v0.1 OpenML tasks (<=80 features, <=1000 rows stratified/subsampled),
preserving raw pandas DataFrames (categorical + numeric + natural real-world NaNs!).

Also tags datasets that natively contain real-world missing values (`orig_na_rate > 0`).

Usage:
    D:/miniconda3/envs/tabmod/python.exe build_benchmark_suite.py --max_clf 25 --max_reg 12 --max_rows 1000
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from deltatabicl.eval_data import TABARENA_TASK_IDS, TabData, _subsample  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "benchmark_cache"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_clf", type=int, default=25)
    ap.add_argument("--max_reg", type=int, default=12)
    ap.add_argument("--max_rows", type=int, default=1000)
    ap.add_argument("--max_features", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from openml.tasks import TaskType, get_task

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clf_items, reg_items = [], []
    meta_rows = []
    t0 = time.time()

    print(f"[bench] Scanning {len(TABARENA_TASK_IDS)} TabArena v0.1 tasks "
          f"(target: {args.max_clf} clf + {args.max_reg} reg, <= {args.max_features} cols, <= {args.max_rows} rows)...",
          flush=True)

    for tid in TABARENA_TASK_IDS:
        if len(clf_items) >= args.max_clf and len(reg_items) >= args.max_reg:
            break
        try:
            task = get_task(tid, download_splits=False)
            is_clf = task.task_type_id == TaskType.SUPERVISED_CLASSIFICATION
            is_reg = task.task_type_id == TaskType.SUPERVISED_REGRESSION
            if is_clf and len(clf_items) >= args.max_clf:
                continue
            if is_reg and len(reg_items) >= args.max_reg:
                continue
            if not (is_clf or is_reg):
                continue

            ds = task.get_dataset(download_data=False)
            n_feat = getattr(ds, "qualities", {}).get("NumberOfFeatures") if getattr(ds, "qualities", None) else None
            if n_feat is not None and (n_feat - 1) > args.max_features:
                continue

            X_df, y = ds.get_data(target=task.target_name, dataset_format="dataframe")[:2]
            if X_df.shape[1] < 2 or X_df.shape[1] > args.max_features or len(y) < 150:
                continue

            # Drop rows with missing target
            valid_y = ~pd.isna(y)
            if not valid_y.all():
                X_df = X_df.loc[valid_y].reset_index(drop=True)
                y = y.loc[valid_y].reset_index(drop=True)

            if is_clf:
                y_arr = LabelEncoder().fit_transform(np.asarray(y).astype(str))
                n_classes = int(len(np.unique(y_arr)))
                if n_classes < 2 or n_classes > 10:
                    continue
                # Ensure every class has >= 5 samples after subsampling
                Xs, ys = _subsample(X_df, y_arr, args.max_rows, args.seed, stratified=True)
                counts = np.bincount(ys)
                if counts.min() < 5:
                    continue
                orig_na = float(Xs.isna().to_numpy().mean())
                n_num = len(Xs.select_dtypes(include="number").columns)
                item = TabData(
                    name=f"task{tid}",
                    X=Xs.reset_index(drop=True),
                    y=ys,
                    task="clf",
                    source="tabarena",
                    n_rows=len(ys),
                    n_cols=Xs.shape[1],
                    n_classes=n_classes,
                )
                clf_items.append(item)
                meta_rows.append({
                    "name": item.name, "ds_name": ds.name, "task": "clf",
                    "rows": item.n_rows, "cols": item.n_cols, "num_cols": n_num,
                    "classes": n_classes, "orig_na_rate": round(orig_na, 4),
                })
                print(f"  [CLF {len(clf_items):2d}/{args.max_clf}] task{tid} ({ds.name[:24]:24s}) "
                      f"shape=({item.n_rows},{item.n_cols}) num={n_num} c={n_classes} orig_na={orig_na:.3f}", flush=True)
            else:
                y_arr = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=np.float32)
                fin = np.isfinite(y_arr)
                if fin.sum() < 150:
                    continue
                X_df, y_arr = X_df.iloc[fin].reset_index(drop=True), y_arr[fin]
                Xs, ys = _subsample(X_df, y_arr, args.max_rows, args.seed, stratified=False)
                if float(np.std(ys)) < 1e-8:
                    continue
                orig_na = float(Xs.isna().to_numpy().mean())
                n_num = len(Xs.select_dtypes(include="number").columns)
                item = TabData(
                    name=f"task{tid}",
                    X=Xs.reset_index(drop=True),
                    y=ys,
                    task="reg",
                    source="tabarena",
                    n_rows=len(ys),
                    n_cols=Xs.shape[1],
                    n_classes=None,
                )
                reg_items.append(item)
                meta_rows.append({
                    "name": item.name, "ds_name": ds.name, "task": "reg",
                    "rows": item.n_rows, "cols": item.n_cols, "num_cols": n_num,
                    "classes": None, "orig_na_rate": round(orig_na, 4),
                })
                print(f"  [REG {len(reg_items):2d}/{args.max_reg}] task{tid} ({ds.name[:24]:24s}) "
                      f"shape=({item.n_rows},{item.n_cols}) num={n_num} orig_na={orig_na:.3f}", flush=True)
        except Exception as e:
            warnings.warn(f"task{tid} skipped: {e}")

    clf_path = OUT_DIR / f"tabarena_clf_n{len(clf_items)}_r{args.max_rows}_s{args.seed}.pkl"
    reg_path = OUT_DIR / f"tabarena_reg_n{len(reg_items)}_r{args.max_rows}_s{args.seed}.pkl"
    with open(clf_path, "wb") as f:
        pickle.dump(clf_items, f)
    with open(reg_path, "wb") as f:
        pickle.dump(reg_items, f)

    meta_path = OUT_DIR / "suite_manifest.json"
    meta_path.write_text(
        json.dumps({
            "clf_path": clf_path.relative_to(REPO_ROOT).as_posix(),
            "reg_path": reg_path.relative_to(REPO_ROOT).as_posix(),
            "n_clf": len(clf_items),
            "n_reg": len(reg_items),
            "n_natural_missing": sum(1 for r in meta_rows if r["orig_na_rate"] > 0),
            "datasets": meta_rows,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n[bench] Done in {time.time() - t0:.1f}s: {len(clf_items)} clf + {len(reg_items)} reg "
          f"(natural NaN datasets: {sum(1 for r in meta_rows if r['orig_na_rate'] > 0)}) -> {OUT_DIR}")


if __name__ == "__main__":
    main()
