"""Phase B: Cross-Dataset Episodic Semantic Meta-Training for OmniTabICL.

Trains ONLY the lightweight zero-init `SemanticAdapter` (~148K params, 0.5% of backbone)
on a strictly disjoint pool of 16 real-world TabArena datasets (leaving 8 rich semantic
datasets completely held-out for zero-shot cross-dataset evaluation!).

Can initialize either from:
  - Official TabICLv2 (default), OR
  - Any Phase A checkpoint (e.g. `--init_delta results/runs/m3_clf/step-05000.pt`) to
    produce the unified 3-in-1 `OmniTabICL` (Missingness + Imputation + Semantics)!

Runs comfortably on a single RTX 4060 8GB in ~4-6 minutes (< 1.5 GB VRAM).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tabicl._sklearn.preprocessing import TransformToNumerical  # noqa: E402

from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path  # noqa: E402
from deltatabicl.inference import _extract_missing_mask, _reorder_mask_like_tfm  # noqa: E402
from deltatabicl.missing_prior import inject_batch_missingness  # noqa: E402
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig  # noqa: E402
from deltatabicl.semantic import FrozenTextEncoder, extract_table_semantics  # noqa: E402

# Strictly disjoint dataset-level split (ZERO overlap between Meta-Train and Held-Out Test!)
HELD_OUT_SEMANTIC_TEST = {
    "task363618",  # Bank Marketing (13 cols, 8 text)
    "task363626",  # German Credit (20 cols, 13 text)
    "task363628",  # Airline Satisfaction (21 cols, 16 text)
    "task363632",  # E-Commerce Shipping (10 cols, 4 text)
    "task363679",  # HR Job Change (12 cols, 10 text)
    "task363681",  # In-Vehicle Coupon (24 cols, 22 text)
    "task363684",  # Customer Campaign (25 cols, 9 text)
    "task363685",  # Maternal Health Risk (6 cols, 3-class medical)
}
EXCLUDE_ANONYMOUS = {"task363674"}  # purely anonymous s12..s15


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total: int, warmup: int, peak: float, min_lr: float) -> float:
    if step < warmup:
        return peak * float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_lr + 0.5 * (peak - min_lr) * (1.0 + math.cos(math.pi * min(1.0, prog)))


def prepare_semantic_pool(
    items: list,
    encoder: FrozenTextEncoder,
    *,
    include_names: set[str],
) -> List[dict]:
    """Precompute numerical transforms + MiniLM semantic embeddings once per dataset."""
    pool = []
    for it in items:
        if it.name not in include_names:
            continue
        df = it.X if isinstance(it.X, pd.DataFrame) else pd.DataFrame(it.X)
        y_num = LabelEncoder().fit_transform(np.asarray(it.y)).astype(np.int64)
        n_classes = int(len(np.unique(y_num)))
        if n_classes < 2 or n_classes > 10:
            continue

        raw_m = _extract_missing_mask(df)
        x_enc = TransformToNumerical(verbose=False)
        X_num = x_enc.fit_transform(df).astype(np.float32)
        m_ord, is_num, col_order = _reorder_mask_like_tfm(df, raw_m, x_enc)

        # Standardize numeric columns gently for stable training episodes
        X_std = X_num.copy()
        for j in range(X_std.shape[1]):
            if is_num[j]:
                col = X_std[:, j]
                valid = ~m_ord[:, j]
                if valid.any():
                    mu = float(np.mean(col[valid]))
                    sd = float(np.std(col[valid])) + 1e-6
                    X_std[:, j] = np.clip((col - mu) / sd, -4.0, 4.0)
                    X_std[m_ord[:, j], j] = np.nan

        col_emb, cell_emb, cell_mask = extract_table_semantics(df, encoder)
        pool.append({
            "name": it.name,
            "X": X_std,                                 # (N, H) float32 (numeric NaN preserved)
            "mask": m_ord,                              # (N, H) bool
            "is_num": is_num,                           # (H,) bool
            "y": y_num,                                 # (N,) int64
            "n_classes": n_classes,
            "col_sem": col_emb[col_order],              # (H, D) float32
            "cell_sem": cell_emb[:, col_order, :],      # (N, H, D) float32
            "cell_sem_mask": cell_mask[:, col_order],   # (N, H) float32
        })
    return pool


def sample_episode(
    ds: dict,
    rng: np.random.RandomState,
    *,
    min_train: int = 16,
    max_train: int = 96,
    n_test: int = 128,
    max_cols: int = 48,
    col_drop_prob: float = 0.20,
    sem_drop_prob: float = 0.15,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample a randomized few-shot classification episode with column & class permutations."""
    N, H = ds["X"].shape
    y = ds["y"]
    classes = np.unique(y)
    n_cls = len(classes)

    hi_tr = min(max_train, max(16, N - 64))
    lo_tr = min(min_train, hi_tr)
    n_tr = lo_tr if lo_tr >= hi_tr else int(rng.randint(lo_tr, hi_tr + 1))
    n_te = min(n_test, N - n_tr)

    # Guarantee at least 2 examples per class in train context when possible
    tr_idx_list = []
    rem_pool = []
    for c in classes:
        c_idx = np.where(y == c)[0]
        rng.shuffle(c_idx)
        take = min(2, max(1, len(c_idx) // 3))
        tr_idx_list.append(c_idx[:take])
        rem_pool.append(c_idx[take:])
    tr_idx = np.concatenate(tr_idx_list)
    rem = np.concatenate(rem_pool)
    rng.shuffle(rem)

    need_more = max(0, n_tr - len(tr_idx))
    tr_idx = np.concatenate([tr_idx, rem[:need_more]])
    te_idx = rem[need_more : need_more + n_te]
    rng.shuffle(tr_idx)
    rng.shuffle(te_idx)
    row_idx = np.concatenate([tr_idx, te_idx])
    train_size = len(tr_idx)

    # Column subsampling + random permutation (prevents column-position memorization)
    keep_h = H
    if H > 4 and rng.rand() < 0.5:
        keep_h = max(3, int(round(H * (1.0 - rng.uniform(0.0, col_drop_prob)))))
    keep_h = min(keep_h, max_cols)
    col_perm = rng.permutation(H)[:keep_h]

    # Random class label permutation (prevents class-ID memorization)
    cls_perm = rng.permutation(n_cls)
    y_ep = cls_perm[y[row_idx]]

    X_ep = ds["X"][row_idx][:, col_perm].copy()
    M_ep = ds["mask"][row_idx][:, col_perm].copy()
    col_sem = ds["col_sem"][col_perm].copy()
    cell_sem = ds["cell_sem"][row_idx][:, col_perm, :].copy()
    cell_sem_mask = ds["cell_sem_mask"][row_idx][:, col_perm].copy()

    # Independent channel dropout for robustness
    if rng.rand() < sem_drop_prob:
        col_sem[:] = 0.0
    if rng.rand() < sem_drop_prob:
        cell_sem[:] = 0.0
        cell_sem_mask[:] = 0.0

    return (
        torch.from_numpy(X_ep).unsqueeze(0),
        torch.from_numpy(M_ep).unsqueeze(0),
        torch.from_numpy(y_ep[:train_size].astype(np.float32)).unsqueeze(0),
        torch.from_numpy(y_ep[train_size:].astype(np.int64)).unsqueeze(0),
        torch.from_numpy(col_sem).unsqueeze(0),
        torch.from_numpy(cell_sem).unsqueeze(0),
        torch.from_numpy(cell_sem_mask).unsqueeze(0),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Run name under results/runs/")
    ap.add_argument("--init_delta", default=None, help="Optional Phase A delta ckpt (e.g. results/runs/m3_clf/step-05000.pt)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--accum_steps", type=int, default=8, help="Episodes per optimizer update")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min_lr", type=float, default=1e-5)
    ap.add_argument("--warmup_steps", type=int, default=40)
    ap.add_argument("--weight_decay", type=float, default=5e-2)
    ap.add_argument("--sem_bottleneck", type=int, default=128)
    ap.add_argument("--sem_dropout", type=float, default=0.2)
    ap.add_argument("--adaptive_gate", action="store_true", help="Enable Context-Size Adaptive Semantic Gate")
    ap.add_argument("--sem_decay_n0", type=float, default=0.0, help="Smooth prior-decay scale N0 for 1/(1+(N/N0)^2); 0=off")
    ap.add_argument("--suite_path", default=None, help="Optional extended semantic suite pickle ({train, heldout})")
    ap.add_argument("--encoder_name", default="sentence-transformers/all-MiniLM-L6-v2", help="Frozen HF text encoder")
    ap.add_argument("--sem_mode", choices=["both", "col_only", "cell_only"], default="both", help="Channel ablation mode")
    ap.add_argument("--max_train", type=int, default=512, help="Max train rows per episode for log-uniform sampling")
    ap.add_argument("--miss_prob", type=float, default=0.35, help="Prob of extra Kumo missingness during semantic episodes")
    ap.add_argument("--control_mode", choices=["none", "shuffled", "constant"], default="none",
                    help="Negative control: 'shuffled' globally permutes col_sem across Meta-Train; 'constant' replaces with mean unit vector")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    seed_everything(args.seed)
    run_dir = REPO_ROOT / "results" / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Load Meta-Train pool (either extended semantic suite or default 16-dataset TabArena pool)
    if args.suite_path:
        suite_obj = load_pickle_compat(Path(args.suite_path))
        train_items = suite_obj["train"]
        train_names = {it.name for it in train_items}
        n_heldout = len(suite_obj["heldout"])
        all_items = train_items
    else:
        man = json.loads((REPO_ROOT / "results" / "benchmark_cache" / "suite_manifest.json").read_text(encoding="utf-8"))
        all_items = load_pickle_compat(resolve_repo_path(man["clf_path"]))
        train_names = {it.name for it in all_items if it.name not in HELD_OUT_SEMANTIC_TEST and it.name not in EXCLUDE_ANONYMOUS}
        n_heldout = len(HELD_OUT_SEMANTIC_TEST)

    enc_tag = args.encoder_name.replace("/", "_").replace("-", "_")
    cache_path = REPO_ROOT / "results" / "benchmark_cache" / f"text_cache_{enc_tag}.pt"
    encoder = FrozenTextEncoder(model_name=args.encoder_name, device=args.device, cache_path=cache_path)
    t0 = time.time()
    pool = prepare_semantic_pool(all_items, encoder, include_names=train_names)
    encoder.save_cache()
    if args.control_mode != "none":
        ctrl_rng = np.random.RandomState(args.seed + 9999)
        all_vecs = np.concatenate([d["col_sem"] for d in pool], axis=0)
        nonzero_mask = np.linalg.norm(all_vecs, axis=1) > 1e-6
        nz_vecs = all_vecs[nonzero_mask].copy()
        if args.control_mode == "shuffled":
            perm = ctrl_rng.permutation(len(nz_vecs))
            repl = nz_vecs[perm]
        else:
            mean_v = nz_vecs.mean(axis=0, keepdims=True)
            mean_v = mean_v / (np.linalg.norm(mean_v, axis=1, keepdims=True) + 1e-8)
            repl = np.repeat(mean_v, len(nz_vecs), axis=0)
        cursor = 0
        for d in pool:
            cs = d["col_sem"].copy()
            for j in range(cs.shape[0]):
                if np.linalg.norm(cs[j]) > 1e-6:
                    cs[j] = repl[cursor]
                    cursor += 1
            d["col_sem"] = cs
        print(f"[sem_train] Applied control_mode='{args.control_mode}' across {cursor} non-zero Meta-Train column vectors!")
    print(f"[sem_train] Prepared {len(pool)} disjoint Meta-Train datasets in {time.time() - t0:.1f}s "
          f"(held-out test={n_heldout} datasets strictly untouched!)")

    # Build model (optionally initializing Phase A weights from --init_delta)
    if args.init_delta:
        payload = torch.load(args.init_delta, map_location="cpu", weights_only=False)
        base_cfg_dict = dict(payload["miss_cfg"])
        base_cfg_dict.update({
            "use_semantic": True,
            "sem_dim": encoder.dim,
            "sem_bottleneck": args.sem_bottleneck,
            "sem_dropout": args.sem_dropout,
            "sem_adaptive_gate": args.adaptive_gate,
            "sem_decay_n0": args.sem_decay_n0,
            "sem_model_name": args.encoder_name,
            "sem_mode": args.sem_mode,
            "recompute": True,
        })
        cfg = MissTabICLConfig(**base_cfg_dict)
        model = MissTabICL.from_official(cfg, device=args.device)
        _, unexpected = model.load_state_dict(payload["delta_state_dict"], strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys loading init_delta: {unexpected}")
        print(f"[sem_train] Loaded Phase A weights from {args.init_delta}")
    else:
        cfg = MissTabICLConfig(
            task="clf",
            use_nan_embed=False,
            lora_rank=0,
            use_hier_attn=False,
            use_ccmm=False,
            use_semantic=True,
            sem_dim=encoder.dim,
            sem_bottleneck=args.sem_bottleneck,
            sem_dropout=args.sem_dropout,
            sem_adaptive_gate=args.adaptive_gate,
            sem_decay_n0=args.sem_decay_n0,
            sem_model_name=args.encoder_name,
            sem_mode=args.sem_mode,
            recompute=True,
        )
        model = MissTabICL.from_official(cfg, device=args.device)

    # Freeze everything EXCEPT semantic_adapter so Phase A & clean backbone never drift!
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("semantic_adapter.")

    sem_params = [p for p in model.parameters() if p.requires_grad]
    n_sem = sum(p.numel() for p in sem_params)
    print(f"[sem_train] Trainable SemanticAdapter params: {n_sem:,} ({100.0 * n_sem / sum(p.numel() for p in model.parameters()):.2f}%)")

    optimizer = torch.optim.AdamW(sem_params, lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.RandomState(args.seed)
    miss_gen = torch.Generator(device="cpu").manual_seed(args.seed + 777)

    (run_dir / "manifest.json").write_text(
        json.dumps({"args": vars(args), "miss_cfg": cfg.to_dict(), "train_datasets": [d["name"] for d in pool]}, indent=2),
        encoding="utf-8",
    )

    if "cuda" in args.device:
        torch.cuda.reset_peak_memory_stats()

    model.train()
    history = []
    t_start = time.time()
    t_win = t_start

    for step in range(1, args.steps + 1):
        lr = cosine_lr(step - 1, args.steps, min(args.warmup_steps, args.steps // 5), args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        step_acc = 0.0
        n_ok = 0

        for _ in range(args.accum_steps):
            ds = pool[int(rng.randint(0, len(pool)))]
            # Sample train_size log-uniformly in [16, max_train] so gate/decay sees both cold-start & large-context!
            if args.adaptive_gate or args.sem_decay_n0 > 0.0:
                hi_tr = min(args.max_train, max(32, ds["X"].shape[0] - 128))
                n_tr_log = int(round(2.0 ** rng.uniform(math.log2(16), math.log2(max(32, hi_tr)))))
                X_ep, M_ep, y_tr, y_te, col_sem, cell_sem, cell_sem_mask = sample_episode(
                    ds, rng, min_train=n_tr_log, max_train=n_tr_log
                )
            else:
                X_ep, M_ep, y_tr, y_te, col_sem, cell_sem, cell_sem_mask = sample_episode(ds, rng)

            # Optional Kumo missingness augmentation (synchronizing cell_sem_mask when cells are masked!)
            if args.miss_prob > 0.0 and float(torch.rand((), generator=miss_gen).item()) < args.miss_prob:
                y_full = torch.cat([y_tr, y_te.float()], dim=1)
                d_t = torch.tensor([X_ep.shape[2]], dtype=torch.long)
                X_clean_tmp = torch.nan_to_num(X_ep, nan=0.0)
                X_inj, inj_mask, _ = inject_batch_missingness(
                    X_clean_tmp, y_full, d_t, train_size=y_tr.shape[1],
                    apply_prob=1.0, ccmm_extra_prob=0.0, regression=False, gen=miss_gen,
                )
                M_ep = M_ep | inj_mask
                X_ep = torch.where(inj_mask, torch.tensor(float("nan")), X_ep)
                cell_sem_mask = cell_sem_mask * (~inj_mask).float()

            X_ep = X_ep.to(args.device)
            M_ep = M_ep.to(args.device)
            y_tr = y_tr.to(args.device)
            y_te = y_te.to(args.device)
            col_sem = col_sem.to(args.device)
            cell_sem = cell_sem.to(args.device)
            cell_sem_mask = cell_sem_mask.to(args.device)

            logits = model(
                X_ep, y_tr,
                missing_mask=M_ep,
                col_sem=col_sem,
                cell_sem=cell_sem,
                cell_sem_mask=cell_sem_mask,
            )
            n_cls = int(ds["n_classes"])
            logits_c = logits[0, :, :n_cls].float()
            tgt = y_te[0]
            loss = F.cross_entropy(logits_c, tgt)
            if not torch.isfinite(loss):
                continue
            (loss / args.accum_steps).backward()
            step_loss += float(loss.item())
            step_acc += float((logits_c.argmax(dim=-1) == tgt).float().mean().item())
            n_ok += 1

        if n_ok > 0:
            torch.nn.utils.clip_grad_norm_(sem_params, 1.0)
            optimizer.step()
            step_loss /= n_ok
            step_acc /= n_ok

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            now = time.time()
            vram = int(torch.cuda.max_memory_allocated() / 1e6) if "cuda" in args.device else 0
            rec = {"step": step, "lr": lr, "loss": step_loss, "acc": step_acc, "vram_mb": vram, "dt": now - t_win}
            history.append(rec)
            print(f"step {step:4d}/{args.steps} | lr={lr:.2e} | loss={step_loss:.4f} acc={step_acc:.3f} | vram={vram}MB | {now - t_win:.1f}s", flush=True)
            t_win = now

        if step % args.save_every == 0 or step == args.steps:
            # Temporarily mark all Phase A + Phase B delta weights as requires_grad for compact save_delta
            # so load_delta() restores the complete unified model in one file!
            delta_prefixes = ("nan_lin.", "hier_bias.", "ccmm_head.", "fourier_embed.", "semantic_adapter.")
            saved_flags = {}
            for k, p in model.named_parameters():
                saved_flags[k] = p.requires_grad
                if k.startswith(delta_prefixes) or "lora_" in k:
                    p.requires_grad = True
            ckpt_path = run_dir / f"step-{step:05d}.pt"
            model.save_delta(ckpt_path, extra={"step": step, "loss": step_loss, "acc": step_acc})
            for k, p in model.named_parameters():
                p.requires_grad = saved_flags[k]

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[sem_train] Finished {args.steps} steps in {time.time() - t_start:.1f}s -> {run_dir}")


if __name__ == "__main__":
    main()
