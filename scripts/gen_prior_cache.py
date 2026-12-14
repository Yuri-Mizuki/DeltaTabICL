"""Threaded clean graph_scm prior cache generator (Windows 8GB-RAM safe!).

Generates N filtered clean `graph_scm` tables once using lightweight Python threads
(avoiding Windows multiprocessing 1.9GB/worker commit memory overhead) and saves them
to a single compact `.pt` file (~65 MB per 1024 tables of 512x32).

During post-training (`train_post.py --prior_cache ...`), each sampled table receives:
  - fresh random row permutation & train/test split size
  - fresh random feature permutation & class label permutation
  - fresh Kumo 4-family missingness masks on every step!

Usage:
    D:/miniconda3/envs/tabmod/python.exe gen_prior_cache.py --task clf --n_tables 1024 --seq_len 512 --max_features 32
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from tabicl.prior._dataset import PriorDataset
from tabicl.prior.graph_lib._config import PriorConfig


def _gen_chunk(args_tuple):
    chunk_size, task, seq_len, min_features, max_features = args_tuple
    prior_cfg = PriorConfig(
        filter_unpredictable_datasets=True,
        remove_trivial_datasets=True,
    )
    ds = PriorDataset(
        batch_size=chunk_size,
        batch_size_per_gp=min(4, chunk_size),
        min_features=min_features,
        max_features=max_features,
        max_classes=0 if task == "reg" else 10,
        min_seq_len=None,
        max_seq_len=seq_len,
        log_seq_len=False,
        min_train_size=0.3,
        max_train_size=0.85,
        replay_small=False,
        prior_type="graph_scm",
        regression=(task == "reg"),
        config=prior_cfg,
        n_jobs=1,
        num_threads_per_generate=1,
        device="cpu",
    )
    X, y, d, seq_lens, _ = next(iter(ds))
    if X.is_nested:
        X = X.to_padded_tensor(padding=0.0)
    if y.is_nested:
        y = y.to_padded_tensor(padding=0.0)
    # Keep valid tables only (filter out GraphSCM -100 zeroed tables)
    if task == "clf":
        valid = (y >= 0).all(dim=1)
    else:
        valid = torch.isfinite(y).all(dim=1) & ~((y == -100.0).all(dim=1))
    X = X[valid, :seq_len, :max_features].to(torch.float16)  # float16 saves 2x disk & RAM
    y = y[valid, :seq_len].to(torch.int16 if task == "clf" else torch.float32)
    d = d[valid].to(torch.int16)
    return X, y, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["clf", "reg"], default="clf")
    ap.add_argument("--n_tables", type=int, default=1024)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--min_features", type=int, default=4)
    ap.add_argument("--max_features", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--chunk_size", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else (
        Path(__file__).resolve().parent.parent
        / "results"
        / "prior_cache"
        / f"{args.task}_n{args.n_tables}_r{args.seq_len}_c{args.max_features}.pt"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    Xs, ys, ds_list = [], [], []
    collected = 0
    t0 = time.time()
    print(f"[cache] Generating {args.n_tables} filtered {args.task} tables "
          f"(r={args.seq_len}, c={args.min_features}..{args.max_features}, threads={args.threads})...", flush=True)

    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        while collected < args.n_tables:
            n_jobs = args.threads * 2
            jobs = [(args.chunk_size, args.task, args.seq_len, args.min_features, args.max_features)] * n_jobs
            for Xc, yc, dc in ex.map(_gen_chunk, jobs):
                if len(Xc) == 0:
                    continue
                Xs.append(Xc)
                ys.append(yc)
                ds_list.append(dc)
                collected += len(Xc)
            elapsed = time.time() - t0
            rate = collected / max(1e-6, elapsed)
            print(f"  collected {min(collected, args.n_tables):5d}/{args.n_tables} "
                  f"({elapsed:.1f}s, {rate:.1f} tables/s)", flush=True)

    X_all = torch.cat(Xs, dim=0)[: args.n_tables]
    y_all = torch.cat(ys, dim=0)[: args.n_tables]
    d_all = torch.cat(ds_list, dim=0)[: args.n_tables]

    torch.save({"X": X_all, "y": y_all, "d": d_all, "meta": vars(args)}, out_path)
    mb = out_path.stat().st_size / (1024**2)
    print(f"[cache] Saved {len(X_all)} tables ({mb:.1f} MB) in {time.time() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
