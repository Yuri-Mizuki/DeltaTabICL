"""Parameter-efficient continual post-training for MissTabICL.

Loads official TabICLv2 (28M) weights and performs targeted post-training with:
  - Kumo 4-family missingness injection (mixed with clean tables to prevent catastrophic forgetting)
  - Block 1: Kumo zero-init NaN-aware embedding + LoRA
  - Block 2: Original 3-level Hierarchical Missingness-Aware Attention (TF_col / TF_row / TF_icl)
  - Block 3: LimiX-2 CCMM masked feature reconstruction objective
  - Block 4: TabFM Residual Fourier cell embedding (optional)

Works both on local RTX 4060 8GB (smoke / MVP validation) and cloud RTX 4090 24GB (full runs).

Example (local 8GB smoke test, ~3-5 min):
    D:/miniconda3/envs/tabmod/python.exe train_post.py --name smoke_m3 --steps 100 --seq_len 512 --max_features 32 --batch_size 8 --micro_batch_size 2

Example (cloud RTX 4090 24GB full run, ~3-5 hours):
    python train_post.py --name m3_full_clf --steps 10000 --seq_len 1024 --max_features 80 --batch_size 32 --micro_batch_size 4 --num_workers 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tabicl.prior._dataset import PriorDataset
from tabicl.prior.graph_lib._config import PriorConfig

from deltatabicl.missing_prior import inject_batch_missingness
from deltatabicl.model_wrapper import MissTabICL, MissTabICLConfig, compute_ccmm_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_cache_iterator(cache_path: str, micro_batch_size: int, task: str, seed: int):
    """Fast infinite iterator over a cached clean prior `.pt` with fresh row/col/class perms & split."""
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    X_all = payload["X"]  # (N, R, C) float16
    y_all = payload["y"]  # (N, R)
    d_all = payload["d"]  # (N,)
    N, R, _ = X_all.shape
    rng = torch.Generator(device="cpu").manual_seed(seed + 777)

    while True:
        idx = torch.randint(0, N, (micro_batch_size,), generator=rng)
        Xb = X_all[idx].float().clone()
        yb = y_all[idx].clone()
        db = d_all[idx].long().clone()

        # Group-consistent feature cap & random row/feature/label augmentations
        max_f = int(db.max().item())
        Xb = Xb[:, :, :max_f]
        for b in range(micro_batch_size):
            # Random row shuffle
            rperm = torch.randperm(R, generator=rng)
            Xb[b] = Xb[b, rperm]
            yb[b] = yb[b, rperm]
            # Random active feature permutation
            ac = int(db[b].item())
            if ac > 1:
                fperm = torch.randperm(ac, generator=rng)
                Xb[b, :, :ac] = Xb[b, :, fperm]
            # Random class permutation for classification
            if task == "clf":
                n_c = int(yb[b].max().item()) + 1
                if n_c >= 2:
                    cperm = torch.randperm(n_c, generator=rng)
                    yb[b] = cperm[yb[b].long()].to(yb.dtype)

        # Fresh random train_size in [0.35, 0.85] * R
        frac = 0.35 + 0.50 * float(torch.rand((), generator=rng).item())
        tr_sz = max(32, min(R - 16, int(round(frac * R))))
        seq_lens = torch.full((micro_batch_size,), R, dtype=torch.long)
        train_sizes = torch.full((micro_batch_size,), tr_sz, dtype=torch.long)
        yield Xb, yb, db, seq_lens, train_sizes


def build_dataloader(args):
    if args.prior_cache:
        return build_cache_iterator(args.prior_cache, args.micro_batch_size, args.task, args.seed)
    prior_cfg = PriorConfig(
        filter_unpredictable_datasets=True,
        remove_trivial_datasets=True,
    )
    ds = PriorDataset(
        batch_size=args.micro_batch_size,
        batch_size_per_gp=args.micro_batch_size,
        min_features=args.min_features,
        max_features=args.max_features,
        max_classes=0 if args.task == "reg" else 10,
        min_seq_len=args.min_seq_len,
        max_seq_len=args.seq_len,
        log_seq_len=(args.min_seq_len is not None),
        min_train_size=0.3,
        max_train_size=0.85,
        replay_small=False,
        prior_type="graph_scm",
        regression=(args.task == "reg"),
        config=prior_cfg,
        n_jobs=1,
        num_threads_per_generate=1,
        device="cpu",
    )
    return DataLoader(
        ds,
        batch_size=None,
        num_workers=args.num_workers,
        prefetch_factor=4 if args.num_workers > 0 else None,
        persistent_workers=(args.num_workers > 0),
        pin_memory=("cuda" in args.device),
    )


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def compute_label_loss(pred: Tensor, y_test: Tensor, task: str) -> tuple[Tensor, float]:
    if task == "reg":
        n_q = pred.shape[-1]
        alphas = torch.linspace(0.0, 1.0, n_q + 2, device=pred.device, dtype=pred.dtype)[1:-1].view(1, 1, -1)
        errors = y_test.unsqueeze(-1).to(pred.dtype) - pred
        loss = torch.maximum(alphas * errors, (alphas - 1.0) * errors).mean()
        return loss, float("nan")
    logits = pred.flatten(end_dim=-2).float()
    targets = y_test.long().flatten()
    loss = F.cross_entropy(logits, targets)
    with torch.no_grad():
        acc = float((logits.argmax(dim=-1) == targets).float().mean().item())
    return loss, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Run name under results/runs/")
    ap.add_argument("--task", choices=["clf", "reg"], default="clf")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--seq_len", type=int, default=512)
    ap.add_argument("--min_seq_len", type=int, default=None)
    ap.add_argument("--min_features", type=int, default=4)
    ap.add_argument("--max_features", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=8, help="Effective batch size (tables/step)")
    ap.add_argument("--micro_batch_size", type=int, default=2, help="Micro batch size per forward pass")
    ap.add_argument("--num_workers", type=int, default=0, help="0 on Windows 8GB smoke; 4-8 on Linux 4090")
    ap.add_argument("--prior_cache", default=None, help="Optional cached clean prior .pt (from gen_prior_cache.py) for fast local runs")

    # Architecture toggles (for clean 4-block ablations!)
    ap.add_argument("--no_nan_embed", action="store_true", help="Disable Block 1 Kumo NaN-aware embedding")
    ap.add_argument("--lora_rank", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16.0)
    ap.add_argument("--lora_qkv", action="store_true", help="Also apply LoRA to MultiheadAttention in_proj_weight (Q/K/V)")
    ap.add_argument("--no_hier_attn", action="store_true", help="Disable Block 2 3-level HierMissingAttn")
    ap.add_argument("--no_ccmm", action="store_true", help="Disable Block 3 LimiX-2 CCMM reconstruction head")
    ap.add_argument("--use_fourier", action="store_true", help="Enable Block 4 TabFM residual Fourier embedding")
    ap.add_argument("--num_freqs", type=int, default=16)
    ap.add_argument("--unfreeze_backbone", action="store_true")

    # Missingness & loss hyperparameters
    ap.add_argument("--miss_prob", type=float, default=0.65, help="Fraction of tables receiving Kumo missingness")
    ap.add_argument("--ccmm_extra_prob", type=float, default=0.15)
    ap.add_argument("--force_query_extra_mask", action="store_true", help="Apply ccmm_extra_prob to query rows even when --no_ccmm is set (causal control)")
    ap.add_argument("--mcar_only", action="store_true", help="Use MCAR-only missingness prior instead of 4-family prior (prior ablation)")
    ap.add_argument("--ccmm_weight", type=float, default=-1.0, help="CCMM loss weight (-1 = auto: 0.10 for clf, 0.02 for reg — avoids gradient interference)")
    ap.add_argument("--lr", type=float, default=1e-4, help="Base LR for LoRA / backbone")
    ap.add_argument("--new_lr_mult", type=float, default=8.0, help="LR multiplier for new zero-init missingness/CCMM heads")
    ap.add_argument("--min_lr", type=float, default=5e-6)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--weight_decay", type=float, default=1e-2)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--amp", action="store_true", help="Enable bf16 autocast (off by default: fp32 matches TabICLv2 stage1 & avoids bf16 drift)")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.ccmm_weight < 0:
        args.ccmm_weight = 0.02 if args.task == "reg" else 0.10

    seed_everything(args.seed)
    run_dir = REPO_ROOT / "results" / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    cfg = MissTabICLConfig(
        task=args.task,
        use_nan_embed=not args.no_nan_embed,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_qkv=args.lora_qkv,
        use_hier_attn=not args.no_hier_attn,
        use_ccmm=not args.no_ccmm,
        use_fourier=args.use_fourier,
        num_freqs=args.num_freqs,
        unfreeze_backbone=args.unfreeze_backbone,
        recompute=True,
    )

    print(f"[train] Building MissTabICL ({args.name}) from official TabICLv2 ({args.task})...")
    model = MissTabICL.from_official(cfg, device=args.device)
    ps = model.param_summary()
    print(f"[train] Params: total={ps['total']:,} trainable={ps['trainable']:,} "
          f"({100.0 * ps['trainable'] / ps['total']:.2f}%) lora_layers={ps['lora_layers']}")

    # Save manifest
    manifest = {"args": vars(args), "miss_cfg": cfg.to_dict(), "params": ps}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Differential LR: brand-new zero-init branches (nan_lin / hier_bias / ccmm_head / fourier) learn faster
    # while LoRA/backbone updates stay gentle to preserve clean-table zero-shot performance!
    new_prefixes = ("nan_lin.", "hier_bias.", "ccmm_head.", "fourier_embed.")
    new_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith(new_prefixes)]
    base_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith(new_prefixes)]
    param_groups = [
        {"params": base_params, "lr": args.lr, "lr_mult": 1.0},
        {"params": new_params, "lr": args.lr * args.new_lr_mult, "lr_mult": args.new_lr_mult},
    ]
    trainable_params = base_params + new_params
    optimizer = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)

    loader = build_dataloader(args)
    data_iter = iter(loader)
    accum_steps = max(1, math.ceil(args.batch_size / args.micro_batch_size))

    use_bf16 = args.amp and ("cuda" in args.device) and torch.cuda.is_bf16_supported()
    miss_gen = torch.Generator(device="cpu").manual_seed(args.seed + 1000)

    if "cuda" in args.device:
        torch.cuda.reset_peak_memory_stats()

    model.train()
    history = []
    t_start = time.time()
    t_window = t_start

    for step in range(1, args.steps + 1):
        lr = cosine_lr(step - 1, args.steps, min(args.warmup_steps, args.steps // 5), args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr * pg["lr_mult"]

        optimizer.zero_grad(set_to_none=True)
        step_lbl_loss = 0.0
        step_ccmm_loss = 0.0
        step_acc = 0.0
        n_valid_micro = 0

        for _ in range(accum_steps):
            X, y, d, seq_lens, train_sizes = next(data_iter)
            if X.is_nested:
                X = X.to_padded_tensor(padding=0.0)
            if y.is_nested:
                y = y.to_padded_tensor(padding=0.0)

            seq_len = int(seq_lens[0].item())
            train_size = int(train_sizes[0].item())
            max_f = int(d.max().item())
            X_clean = X[:, :seq_len, :max_f].float()
            y_cur = y[:, :seq_len]

            # Filter out invalid/degenerate tables (where GraphSCM zeroed y to -100)
            if args.task == "clf" and (y_cur < 0).any():
                valid_b = (y_cur >= 0).all(dim=1)
                if not valid_b.any():
                    continue
                X_clean, y_cur, d = X_clean[valid_b], y_cur[valid_b], d[valid_b]

            # Inject Kumo 4-family missingness on CPU (deterministic generator), keep X_clean for CCMM!
            X_masked, _, _ = inject_batch_missingness(
                X_clean,
                y_cur,
                d,
                train_size=train_size,
                apply_prob=args.miss_prob,
                ccmm_extra_prob=args.ccmm_extra_prob if (cfg.use_ccmm or args.force_query_extra_mask) else 0.0,
                regression=(args.task == "reg"),
                mcar_only=args.mcar_only,
                gen=miss_gen,
            )

            X_clean = X_clean.to(args.device, non_blocking=True)
            X_masked = X_masked.to(args.device, non_blocking=True)
            y_train = y_cur[:, :train_size].to(args.device, non_blocking=True)
            y_test = y_cur[:, train_size:].to(args.device, non_blocking=True)

            try:
                def _step_forward():
                    if cfg.use_ccmm:
                        pred, ccmm_pred, m_grp = model(X_masked, y_train, return_ccmm=True)
                    else:
                        pred = model(X_masked, y_train, return_ccmm=False)
                        ccmm_pred, m_grp = None, None
                    lbl_loss, acc = compute_label_loss(pred, y_test, args.task)
                    if cfg.use_ccmm and ccmm_pred is not None:
                        c_loss = compute_ccmm_loss(
                            ccmm_pred, X_clean, m_grp, model.base.col_embedder.feature_grouping, train_size
                        )
                    else:
                        c_loss = lbl_loss.new_zeros(())
                    loss = (lbl_loss + args.ccmm_weight * c_loss) / accum_steps
                    return loss, lbl_loss, c_loss, acc

                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss, lbl_loss, c_loss, acc = _step_forward()
                else:
                    loss, lbl_loss, c_loss, acc = _step_forward()

                if not torch.isfinite(loss):
                    print(f"[warn] step {step}: non-finite loss, skipping micro-batch")
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss.backward()
                step_lbl_loss += float(lbl_loss.item())
                step_ccmm_loss += float(c_loss.item())
                if not math.isnan(acc):
                    step_acc += acc
                n_valid_micro += 1

            except torch.cuda.OutOfMemoryError:
                print(f"[warn] step {step}: CUDA OOM on shape {tuple(X_masked.shape)}, skipping")
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                continue

        if n_valid_micro == 0:
            continue

        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()

        avg_lbl = step_lbl_loss / n_valid_micro
        avg_ccmm = step_ccmm_loss / n_valid_micro
        avg_acc = step_acc / n_valid_micro if args.task == "clf" else float("nan")

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            dt = time.time() - t_window
            t_window = time.time()
            vram_mb = torch.cuda.max_memory_allocated() / (1024**2) if "cuda" in args.device else 0.0
            rec = {
                "step": step,
                "lr": lr,
                "lbl_loss": avg_lbl,
                "ccmm_loss": avg_ccmm,
                "acc": None if math.isnan(avg_acc) else avg_acc,
                "vram_mb": round(vram_mb, 1),
                "elapsed_s": round(time.time() - t_start, 1),
            }
            history.append(rec)
            acc_str = f" acc={avg_acc:.3f}" if args.task == "clf" else ""
            print(
                f"step {step:5d}/{args.steps} | lr={lr:.2e} | lbl={avg_lbl:.4f} | ccmm={avg_ccmm:.4f}{acc_str} "
                f"| vram={vram_mb:.0f}MB | {dt:.1f}s",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            ckpt_path = run_dir / f"step-{step:05d}.pt"
            model.save_delta(ckpt_path, extra={"step": step, "history_tail": history[-5:]})

    (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"[train] Finished {args.steps} steps in {time.time() - t_start:.1f}s -> {run_dir}")


if __name__ == "__main__":
    main()
