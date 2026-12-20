"""Self-contained evaluation dataset utilities (TabArena v0.1 + OpenML regression + sklearn fallback).

All caches are stored locally inside `<repo_root>/results/data_cache/`.
Includes backwards-compatible unpickling for legacy `.pkl` caches created with `eval_data.TabData`.
"""

from __future__ import annotations

import pickle
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = REPO_ROOT / "results" / "data_cache"

# Official TabArena v0.1 OpenML task IDs (51 tasks)
TABARENA_TASK_IDS = [
    363612, 363613, 363614, 363615, 363616, 363618, 363619, 363620,
    363621, 363623, 363624, 363625, 363626, 363627, 363628, 363629,
    363630, 363631, 363632, 363671, 363672, 363673, 363674, 363675,
    363676, 363677, 363678, 363679, 363681, 363682, 363683, 363684,
    363685, 363686, 363689, 363691, 363693, 363694, 363696, 363697,
    363698, 363699, 363700, 363702, 363704, 363705, 363706, 363707,
    363708, 363711, 363712,
]

# Fast regression suite from OpenML (skipped gracefully if unavailable)
REG_DATASET_NAMES = ["pol", "elevators", "wine_quality-white", "wine_quality-red", "abalone", "puma8NH"]


@dataclass
class TabData:
    name: str
    X: object  # Raw features (DataFrame or ndarray)
    y: np.ndarray
    task: str  # "clf" | "reg"
    source: str  # "openml" | "sklearn-fallback" | "tabarena-v0.1"
    n_rows: int
    n_cols: int
    n_classes: int | None = None


class _CompatUnpickler(pickle.Unpickler):
    """Allows loading legacy `.pkl` caches saved under `eval_data` or `omnitabicl`."""

    def find_class(self, module: str, name: str):
        if module == "eval_data" and name == "TabData":
            return TabData
        if module == "omnitabicl" or module.startswith("omnitabicl."):
            module = "deltatabicl" + module[len("omnitabicl"):]
        return super().find_class(module, name)


def load_pickle_compat(path: Path | str):
    """Load a benchmark `.pkl` file, transparently remapping legacy `eval_data.TabData`."""
    with open(path, "rb") as f:
        return _CompatUnpickler(f).load()


def resolve_repo_path(path_str: str | Path) -> Path:
    """Resolve a manifest path relative to REPO_ROOT if it is not already an existing absolute path."""
    p = Path(path_str)
    if p.is_absolute():
        if p.exists():
            return p
        # Fallback: recover relative path under results/benchmark_cache if moved across machines
        candidate = REPO_ROOT / "results" / "benchmark_cache" / p.name
        if candidate.exists():
            return candidate
        return p
    return (REPO_ROOT / p).resolve()


def _subsample(X, y, max_rows: int, seed: int, stratified: bool):
    """Subsample DataFrame or ndarray; uses StratifiedShuffleSplit for classification."""
    if len(y) <= max_rows:
        return X, np.asarray(y)
    if stratified:
        try:
            from sklearn.model_selection import StratifiedShuffleSplit
            split = StratifiedShuffleSplit(n_splits=1, train_size=max_rows, random_state=seed)
            idx, _ = next(split.split(np.zeros(len(y)), y))
            Xs = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]
            return Xs, np.asarray(y)[idx]
        except Exception:
            pass
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(y), size=max_rows, replace=False)
    Xs = X.iloc[idx] if isinstance(X, pd.DataFrame) else X[idx]
    return Xs, np.asarray(y)[idx]


def numeric_matrix(X) -> np.ndarray:
    """Convert DataFrame/ndarray to float32 ndarray (one-hot categoricals, 0-filled NaNs)."""
    if isinstance(X, pd.DataFrame):
        out = {}
        for c in X.columns:
            s = X[c]
            if pd.api.types.is_numeric_dtype(s):
                out[c] = pd.to_numeric(s, errors="coerce").fillna(0.0)
            else:
                dummies = pd.get_dummies(s.astype("category"), dummy_na=True, prefix=str(c))
                for dc in dummies.columns:
                    out[dc] = dummies[dc].astype(np.float32)
        X = pd.DataFrame(out)
    arr = np.array(X, dtype=np.float32, copy=True)
    arr[~np.isfinite(arr)] = 0.0
    return arr


def load_classification_openml(max_datasets: int = 12, max_rows: int = 1000, max_features: int = 10, seed: int = 42):
    """Load fast TabArena-lite classification datasets (<= max_features)."""
    from openml.tasks import TaskType, get_task

    out = []
    for tid in TABARENA_TASK_IDS:
        if len(out) >= max_datasets:
            break
        try:
            task = get_task(tid, download_splits=False)
            if task.task_type_id != TaskType.SUPERVISED_CLASSIFICATION:
                continue
            dataset = task.get_dataset(download_data=False)
            n_feat = None
            if hasattr(dataset, "get_qualities"):
                try:
                    n_feat = dataset.get_qualities().get("NumberOfFeatures")
                except Exception:
                    n_feat = None
            elif getattr(dataset, "qualities", None):
                n_feat = dataset.qualities.get("NumberOfFeatures")
            if n_feat is not None and n_feat - 1 > max_features:
                continue
            X_df, y = dataset.get_data(target=task.target_name, dataset_format="dataframe")[:2]
            if n_feat is None and X_df.shape[1] > max_features:
                continue
            y = LabelEncoder().fit_transform(np.asarray(y).astype(str))
            n_classes = int(len(np.unique(y)))
            if n_classes < 2 or n_classes > 10:
                continue
            Xs, ys = _subsample(X_df, y, max_rows, seed, stratified=True)
            out.append(
                TabData(
                    f"task{tid}", Xs, ys, "clf", "openml",
                    n_rows=len(ys), n_cols=X_df.shape[1], n_classes=n_classes,
                )
            )
        except Exception as e:
            warnings.warn(f"OpenML task {tid} failed, skipping: {e}")
    return out


def load_regression_openml(max_datasets: int = 6, max_rows: int = 1000, seed: int = 42):
    """Load small OpenML regression datasets by name."""
    import openml
    from openml.datasets import get_dataset

    out = []
    for name in REG_DATASET_NAMES:
        if len(out) >= max_datasets:
            break
        try:
            found = openml.datasets.list_datasets(status="active", data_name=name)
            if not found:
                continue
            did = sorted(found.keys())[0]
            ds = get_dataset(did, download_data=False)
            X_df, y = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")[:2]
            y = pd.to_numeric(pd.Series(y), errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            if len(y) < 200:
                continue
            Xs, ys = _subsample(X_df, y, max_rows, seed, stratified=False)
            out.append(TabData(f"openml-{name}", Xs, ys, "reg", "openml", n_rows=len(ys), n_cols=X_df.shape[1]))
        except Exception as e:
            warnings.warn(f"Regression dataset {name} failed, skipping: {e}")
    return out


def load_sklearn_fallback(seed: int = 42):
    """Offline fallback using built-in scikit-learn datasets."""
    from sklearn.datasets import (
        fetch_california_housing,
        fetch_covtype,
        load_breast_cancer,
        load_diabetes,
        load_digits,
        load_iris,
        load_wine,
    )

    specs = [
        ("iris", load_iris, "clf"),
        ("wine", load_wine, "clf"),
        ("breast_cancer", load_breast_cancer, "clf"),
        ("digits", load_digits, "clf"),
        ("covtype", fetch_covtype, "clf"),
        ("diabetes", load_diabetes, "reg"),
        ("california", fetch_california_housing, "reg"),
    ]
    out = []
    for name, loader, task in specs:
        try:
            data = loader()
            X, y = data.data, np.asarray(data.target)
            if task == "clf":
                y = LabelEncoder().fit_transform(y.astype(str))
                Xs, ys = _subsample(X, y, 800, seed, stratified=True)
                out.append(
                    TabData(
                        f"sk-{name}", Xs, ys, "clf", "sklearn-fallback",
                        n_rows=len(ys), n_cols=X.shape[1], n_classes=int(len(np.unique(ys))),
                    )
                )
            else:
                Xs, ys = _subsample(X, y, 800, seed, stratified=False)
                out.append(
                    TabData(
                        f"sk-{name}", Xs, ys, "reg", "sklearn-fallback",
                        n_rows=len(ys), n_cols=X.shape[1],
                    )
                )
        except Exception as e:
            warnings.warn(f"sklearn {name} failed: {e}")
    return out


def load_eval_suite(task: str = "clf", max_rows: int = 1000, max_datasets: int | None = None, seed: int = 42, use_cache: bool = True):
    """Load cached fast evaluation suite (OpenML with sklearn fallback)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{task}_rows{max_rows}_seed{seed}"
    cache_file = CACHE_DIR / f"{tag}.npz"

    if use_cache and cache_file.exists():
        z = np.load(cache_file, allow_pickle=True)
        items = [
            TabData(
                str(n), X, y, str(t), str(s),
                n_rows=len(y), n_cols=X.shape[1],
                n_classes=(int(c) if c >= 0 else None),
            )
            for n, X, y, t, s, c in zip(z["names"], z["X"], z["y"], z["task"], z["source"], z["n_classes"])
        ]
    else:
        if task == "clf":
            items = load_classification_openml(max_rows=max_rows, seed=seed)
        else:
            items = load_regression_openml(max_rows=max_rows, seed=seed)
        if len(items) < 3:
            warnings.warn(f"{task} OpenML fetched <3 datasets ({len(items)}); falling back to sklearn.")
            items = [it for it in load_sklearn_fallback(seed=seed) if it.task == task]
        X_arrs = [numeric_matrix(it.X) for it in items]
        X_obj = np.empty(len(X_arrs), dtype=object)
        for i, a in enumerate(X_arrs):
            X_obj[i] = a
        y_arrs = [np.asarray(it.y) for it in items]
        y_obj = np.empty(len(y_arrs), dtype=object)
        for i, a in enumerate(y_arrs):
            y_obj[i] = a
        np.savez_compressed(
            cache_file,
            names=np.array([it.name for it in items]),
            X=X_obj,
            y=y_obj,
            task=np.array([it.task for it in items]),
            source=np.array([it.source for it in items]),
            n_classes=np.array([it.n_classes if it.n_classes is not None else -1 for it in items]),
        )

    if max_datasets:
        items = items[:max_datasets]
    return items


def load_eval_frames_clf(max_rows: int = 1000, seed: int = 42, use_cache: bool = True) -> list[TabData]:
    """Load fast TabArena-lite classification DataFrames (preserving categorical columns)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"frames_clf_rows{max_rows}_seed{seed}.pkl"
    if use_cache and cache_file.exists():
        return load_pickle_compat(cache_file)
    items = load_classification_openml(max_datasets=12, max_rows=max_rows, seed=seed)
    if len(items) < 3:
        warnings.warn(f"clf OpenML fetched <3 datasets ({len(items)}); falling back to sklearn.")
        items = [it for it in load_sklearn_fallback(seed=seed) if it.task == "clf"]
    with open(cache_file, "wb") as f:
        pickle.dump(items, f)
    return items


# Register module alias so direct pickle.load() of legacy caches also succeeds if eval_data is imported
sys.modules.setdefault("eval_data", sys.modules[__name__])
