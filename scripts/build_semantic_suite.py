"""Build an extended, strictly disjoint semantic benchmark suite for Phase B (OmniTabICL-Semantic).

Preserves the original 25-dataset TabArena cache untouched, keeps all 8 original
`HELD_OUT_SEMANTIC_TEST` datasets in Held-Out, keeps the 16 original non-anonymous
TabArena datasets in Meta-Train, and expands both splits using remaining TabArena v0.1
tasks + OpenML-CC18 (suite 99) + curated OpenML tabular classification tasks with genuine
meaningful column names (>=60% meaningful cols, 4..60 cols, 2..10 classes, <=1000 rows).

Strict deduplication by OpenML dataset ID, normalized name, and column-schema signature
guarantees ZERO overlap between Meta-Train and Held-Out Test.

Outputs:
  - results/benchmark_cache/semantic_suite_ext.pkl
  - results/benchmark_cache/semantic_suite_ext_manifest.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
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

from deltatabicl.eval_data import TABARENA_TASK_IDS, TabData, _subsample, load_pickle_compat, resolve_repo_path  # noqa: E402
from deltatabicl.semantic import clean_column_name, is_meaningful_col_name  # noqa: E402
from scripts.train_semantic import EXCLUDE_ANONYMOUS, HELD_OUT_SEMANTIC_TEST  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "benchmark_cache"

# Extra curated OpenML classification task IDs (real-world business/medical/tabular schemas)
EXTRA_OPENML_TASK_IDS = [
    # Classic real-world schema datasets on OpenML
    31, 37, 43, 45, 49, 53, 219, 2074, 2079, 3021, 3022, 3481, 3549, 3560, 3573,
    3902, 3903, 3904, 3913, 3917, 3918, 7592, 9910, 9946, 9952, 9957, 9960, 9964,
    9971, 9976, 9977, 9978, 9981, 9985, 10093, 10101, 14952, 14954, 14965, 14969,
    14970, 125920, 125922, 146195, 146800, 146817, 146819, 146820, 146821, 146822,
    146824, 146825, 167119, 167120, 167121, 167124, 167125, 167140, 167141, 168329,
    168330, 168331, 168335, 168337, 168338, 168908, 168909, 168910, 168911, 168912,
    190408, 190410, 190411, 190412,
]


def _norm_name(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).lower())


def _schema_sig(df: pd.DataFrame) -> tuple:
    cols = tuple(sorted(clean_column_name(c).lower() for c in df.columns))
    return (len(cols), cols)


def _meaningful_ratio(df: pd.DataFrame) -> float:
    if df.shape[1] == 0:
        return 0.0
    good = sum(1 for c in df.columns if is_meaningful_col_name(c))
    return good / float(df.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_new", type=int, default=38, help="Target number of NEW semantic datasets to add")
    ap.add_argument("--new_heldout", type=int, default=10, help="How many NEW datasets to place in Held-Out (added to original 8)")
    ap.add_argument("--max_rows", type=int, default=1000)
    ap.add_argument("--min_cols", type=int, default=4)
    ap.add_argument("--max_cols", type=int, default=60)
    ap.add_argument("--min_meaningful", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import openml
    from openml.tasks import TaskType, get_task

    t0 = time.time()
    man = json.loads((OUT_DIR / "suite_manifest.json").read_text(encoding="utf-8"))
    orig_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
    orig_meta_by_name = {m["name"]: m for m in man.get("datasets", []) if m.get("task") == "clf"}

    train_items: list[TabData] = []
    heldout_items: list[TabData] = []
    meta_rows: list[dict] = []

    seen_tids: set[int] = set()
    seen_names: set[str] = set()
    seen_sigs: set[tuple] = set()

    for it in orig_items:
        m = re.match(r"task(\d+)", it.name)
        if m:
            seen_tids.add(int(m.group(1)))
        ds_name = orig_meta_by_name.get(it.name, {}).get("ds_name", it.name)
        seen_names.add(_norm_name(ds_name))
        if isinstance(it.X, pd.DataFrame):
            seen_sigs.add(_schema_sig(it.X))
        if it.name in EXCLUDE_ANONYMOUS:
            continue
        ratio = _meaningful_ratio(it.X) if isinstance(it.X, pd.DataFrame) else 0.0
        row_info = {
            "name": it.name,
            "ds_name": ds_name,
            "split": "heldout_orig" if it.name in HELD_OUT_SEMANTIC_TEST else "train_orig",
            "rows": it.n_rows,
            "cols": it.n_cols,
            "classes": it.n_classes,
            "meaningful_ratio": round(ratio, 3),
        }
        meta_rows.append(row_info)
        if it.name in HELD_OUT_SEMANTIC_TEST:
            heldout_items.append(it)
        else:
            train_items.append(it)

    print(
        f"[sem_suite] Seeded with {len(train_items)} orig Meta-Train + {len(heldout_items)} orig Held-Out "
        f"(targeting +{args.target_new} new datasets)...",
        flush=True,
    )

    # Gather candidate task IDs: remaining TabArena + OpenML-CC18 (suite 99) + curated extras
    cand_tids: list[int] = []
    for tid in TABARENA_TASK_IDS:
        if tid not in seen_tids:
            cand_tids.append(tid)
    try:
        cc18 = openml.study.get_suite(99)
        for tid in cc18.tasks:
            if tid not in seen_tids and tid not in cand_tids:
                cand_tids.append(int(tid))
    except Exception as e:
        print(f"  [warn] Could not fetch OpenML-CC18 suite 99: {e}", flush=True)
    for tid in EXTRA_OPENML_TASK_IDS:
        if tid not in seen_tids and tid not in cand_tids:
            cand_tids.append(tid)

    print(f"[sem_suite] Scanning {len(cand_tids)} candidate OpenML tasks...", flush=True)
    new_items: list[tuple[TabData, dict]] = []
    seen_dids: set[int] = set()

    for tid in cand_tids:
        if len(new_items) >= args.target_new:
            break
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                task = get_task(tid, download_splits=False)
                if task.task_type_id != TaskType.SUPERVISED_CLASSIFICATION:
                    continue
                did = int(task.dataset_id)
                if did in seen_dids:
                    continue
                ds = task.get_dataset(download_data=False)
                norm_n = _norm_name(ds.name)
                if norm_n in seen_names:
                    continue
                quals = getattr(ds, "qualities", None) or {}
                n_feat = quals.get("NumberOfFeatures")
                n_inst = quals.get("NumberOfInstances")
                n_cls_q = quals.get("NumberOfClasses")
                if n_feat is not None and ((n_feat - 1) < args.min_cols or (n_feat - 1) > args.max_cols):
                    continue
                if n_inst is not None and (n_inst < 200 or n_inst > 200000):
                    continue
                if n_cls_q is not None and (n_cls_q < 2 or n_cls_q > 10):
                    continue

                X_df, y = ds.get_data(target=task.target_name, dataset_format="dataframe")[:2]
                if not isinstance(X_df, pd.DataFrame):
                    continue
                if X_df.shape[1] < args.min_cols or X_df.shape[1] > args.max_cols or len(y) < 200:
                    continue

                ratio = _meaningful_ratio(X_df)
                if ratio < args.min_meaningful:
                    continue

                sig = _schema_sig(X_df)
                if sig in seen_sigs:
                    continue

                valid_y = ~pd.isna(y)
                if not valid_y.all():
                    X_df = X_df.loc[valid_y].reset_index(drop=True)
                    y = y.loc[valid_y].reset_index(drop=True)
                y_arr = LabelEncoder().fit_transform(np.asarray(y).astype(str))
                n_classes = int(len(np.unique(y_arr)))
                if n_classes < 2 or n_classes > 10:
                    continue

                Xs, ys = _subsample(X_df, y_arr, args.max_rows, args.seed, stratified=True)
                if np.bincount(ys).min() < 8:
                    continue

                item = TabData(
                    name=f"oml_t{tid}",
                    X=Xs.reset_index(drop=True),
                    y=ys,
                    task="clf",
                    source="openml_semantic",
                    n_rows=len(ys),
                    n_cols=Xs.shape[1],
                    n_classes=n_classes,
                )
                info = {
                    "name": item.name,
                    "task_id": tid,
                    "dataset_id": did,
                    "ds_name": ds.name,
                    "rows": item.n_rows,
                    "cols": item.n_cols,
                    "classes": n_classes,
                    "meaningful_ratio": round(ratio, 3),
                }
                new_items.append((item, info))
                seen_dids.add(did)
                seen_names.add(norm_n)
                seen_sigs.add(sig)
                print(
                    f"  [NEW {len(new_items):2d}/{args.target_new}] {item.name:10s} ({ds.name[:28]:28s}) "
                    f"shape=({item.n_rows},{item.n_cols}) c={n_classes} mean_col={ratio:.2f}",
                    flush=True,
                )
        except Exception as e:
            print(f"  [skip] tid={tid}: {type(e).__name__}: {str(e)[:80]}", flush=True)
            continue

    # Deterministic split of new_items into heldout vs train
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(len(new_items))
    n_new_ho = min(args.new_heldout, max(0, len(new_items) // 3))
    ho_idx = set(perm[:n_new_ho].tolist())

    for i, (it, info) in enumerate(new_items):
        if i in ho_idx:
            info["split"] = "heldout_new"
            heldout_items.append(it)
        else:
            info["split"] = "train_new"
            train_items.append(it)
        meta_rows.append(info)

    # Final sanity assertion: zero name overlap
    tr_names = {it.name for it in train_items}
    ho_names = {it.name for it in heldout_items}
    assert tr_names.isdisjoint(ho_names), "Overlap detected between train and heldout!"

    out_pkl = OUT_DIR / "semantic_suite_ext.pkl"
    out_man = OUT_DIR / "semantic_suite_ext_manifest.json"
    with open(out_pkl, "wb") as f:
        pickle.dump(
            {
                "train": train_items,
                "heldout": heldout_items,
                "orig_heldout_names": sorted(HELD_OUT_SEMANTIC_TEST),
                "meta": meta_rows,
            },
            f,
        )
    out_man.write_text(
        json.dumps(
            {
                "n_train": len(train_items),
                "n_heldout": len(heldout_items),
                "n_heldout_orig": len(HELD_OUT_SEMANTIC_TEST),
                "n_heldout_new": len(heldout_items) - len(HELD_OUT_SEMANTIC_TEST),
                "pkl_path": str(out_pkl.relative_to(REPO_ROOT)),
                "datasets": meta_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"\n[sem_suite] DONE in {time.time() - t0:.1f}s -> {out_pkl}\n"
        f"  Meta-Train = {len(train_items)} datasets | Held-Out Test = {len(heldout_items)} datasets "
        f"(8 orig + {len(heldout_items) - len(HELD_OUT_SEMANTIC_TEST)} new), ZERO overlap!",
        flush=True,
    )


if __name__ == "__main__":
    main()
