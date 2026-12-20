"""Kumo-style realistic missingness injection for TabICLv2 synthetic prior tensors.

Ported cleanly (pure PyTorch, zero dependency on `sdm`) from NVIDIA Kumo Tabular:
  structured-data-models/sdm/prior/tabular/transform/missing/
    - MaskRandom      (MCAR)
    - MaskStructured  (MaskRows / MaskBlock / MaskByTarget / MaskCensoring [MAR & MNAR])
    - MaskLatent      (Unobserved latent factor driving correlated missingness blocks)
    - MaskNearEmpty   (Sparse overlapping observed-row families)

Plus LimiX-2 style CCMM extra query-row masking support:
  - Returns `(X_masked, missing_mask)` while keeping `X_clean` untouched for CCMM reconstruction loss!
  - Guarantees no row or active column becomes 100% NaN.
  - Never masks target `y`.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor


def _sample_count(total: int, low: float, high: float, gen: Optional[torch.Generator]) -> int:
    if total <= 0:
        return 0
    frac = low + (high - low) * float(torch.rand((), generator=gen).item())
    return max(1, min(total, int(round(frac * total))))


def _rand_int(low: int, high_inclusive: int, gen: Optional[torch.Generator]) -> int:
    if high_inclusive <= low:
        return low
    return int(torch.randint(low, high_inclusive + 1, (), generator=gen).item())


def mask_random(X: Tensor, rate_range: Tuple[float, float] = (0.05, 0.45), gen: Optional[torch.Generator] = None) -> Tensor:
    """MCAR: independent random cell masking."""
    rate = rate_range[0] + (rate_range[1] - rate_range[0]) * float(torch.rand((), generator=gen).item())
    return torch.rand(X.shape, device=X.device, generator=gen) < rate


def mask_rows(X: Tensor, gen: Optional[torch.Generator] = None) -> Tensor:
    """Row dropout: same subset of rows missing across 50%-90% of columns."""
    R, C = X.shape
    mask = torch.zeros((R, C), dtype=torch.bool, device=X.device)
    rc = _sample_count(R, 0.05, 0.30, gen)
    cc = _sample_count(C, 0.50, 0.90, gen)
    rows = torch.randperm(R, device=X.device, generator=gen)[:rc]
    cols = torch.randperm(C, device=X.device, generator=gen)[:cc]
    mask[rows[:, None], cols[None, :]] = True
    return mask


def mask_block(X: Tensor, gen: Optional[torch.Generator] = None) -> Tensor:
    """Block missingness: 1-3 correlated blocks of columns missing on random row subsets."""
    R, C = X.shape
    mask = torch.zeros((R, C), dtype=torch.bool, device=X.device)
    if C < 2:
        return mask
    n_blocks = _rand_int(1, min(3, max(1, C // 2)), gen)
    for _ in range(n_blocks):
        rc = _sample_count(R, 0.15, 0.65, gen)
        cc = _rand_int(max(1, min(2, C)), min(max(2, C // 2), C), gen)
        rows = torch.randperm(R, device=X.device, generator=gen)[:rc]
        cols = torch.randperm(C, device=X.device, generator=gen)[:cc]
        mask[rows[:, None], cols[None, :]] = True
    return mask


def mask_by_target(X: Tensor, y: Tensor, regression: bool = False, gen: Optional[torch.Generator] = None) -> Tensor:
    """Target-correlated informative missingness (Kumo MaskByTarget, covering sparse to heavy regimes)."""
    R, C = X.shape
    mask = torch.zeros((R, C), dtype=torch.bool, device=X.device)
    if C < 1 or R < 4:
        return mask
    # Cover both sparse (1-3 cols) and broad (30%-70% of cols) informative missingness
    if float(torch.rand((), generator=gen).item()) < 0.5:
        cc = _rand_int(1, min(max(3, C // 3), C), gen)
    else:
        cc = _sample_count(C, 0.30, 0.70, gen)
    cols = torch.randperm(C, device=X.device, generator=gen)[:cc]

    if regression:
        tail_count = _sample_count(R, 0.20, 0.50, gen)
        order = torch.argsort(y.float())
        high_tail = float(torch.rand((), generator=gen).item()) < 0.5
        cand_rows = order[-tail_count:] if high_tail else order[:tail_count]
    else:
        classes = torch.unique(y.long())
        if classes.numel() < 2:
            return mask
        cls_idx = _rand_int(0, int(classes.numel()) - 1, gen)
        cand_rows = (y.long() == classes[cls_idx]).nonzero(as_tuple=False).flatten()

    if cand_rows.numel() == 0:
        return mask

    # Probabilistic masking inside target group (55-85%) + mild background (5-10%) for realism
    p_in = 0.55 + 0.30 * float(torch.rand((), generator=gen).item())
    row_prob = torch.full((R,), 0.08, device=X.device)
    row_prob[cand_rows] = p_in
    for col in cols.tolist():
        mask[:, col] = torch.rand((R,), device=X.device, generator=gen) < row_prob
    return mask


def mask_censoring(X: Tensor, gen: Optional[torch.Generator] = None) -> Tensor:
    """MAR / MNAR tail censoring (Kumo MaskCensoring + heavy multi-column censoring coverage)."""
    R, C = X.shape
    mask = torch.zeros((R, C), dtype=torch.bool, device=X.device)
    if C < 1 or R < 8:
        return mask
    # 50% localized censoring (1-6 cols), 50% broad multi-column censoring (40%-100% of cols, 15%-45% tail)
    broad = float(torch.rand((), generator=gen).item()) < 0.5
    if broad:
        n_dest = _sample_count(C, 0.40, 1.00, gen)
        tail_range = (0.15, 0.45)
    else:
        n_dest = _rand_int(1, min(max(6, C // 2), C), gen)
        tail_range = (0.10, 0.35)
    dests = torch.randperm(C, device=X.device, generator=gen)[:n_dest]

    for dst in dests.tolist():
        # 60% self-censoring (MNAR), 40% cross-column censoring (MAR)
        if C > 1 and float(torch.rand((), generator=gen).item()) < 0.4:
            src = _rand_int(0, C - 2, gen)
            if src >= dst:
                src += 1
        else:
            src = dst

        vals = X[:, src]
        count = _sample_count(R, tail_range[0], tail_range[1], gen)
        order = torch.argsort(vals)
        high_tail = float(torch.rand((), generator=gen).item()) < 0.5
        tail_rows = order[-count:] if high_tail else order[:count]
        # Soft probabilistic edge (85% inside tail, 5% outside)
        prob = torch.full((R,), 0.05, device=X.device)
        prob[tail_rows] = 0.85
        mask[:, dst] = torch.rand((R,), device=X.device, generator=gen) < prob
    return mask


def mask_latent(X: Tensor, gen: Optional[torch.Generator] = None) -> Tensor:
    """Unobserved latent factor driving correlated missingness blocks (Kumo MaskLatent)."""
    R, C = X.shape
    mask = torch.zeros((R, C), dtype=torch.bool, device=X.device)
    if C < 3 or R < 8:
        return mask

    proxy_count = _rand_int(1, min(3, C - 1), gen)
    perm = torch.randperm(C, device=X.device, generator=gen)
    proxies = perm[:proxy_count]
    remaining = perm[proxy_count:]
    col_count = _sample_count(remaining.numel(), 0.25, 0.70, gen)
    target_cols = remaining[:col_count]

    w = torch.randn((proxy_count,), device=X.device, dtype=X.dtype, generator=gen)
    score = X[:, proxies] @ w
    score = (score - score.mean()) / score.std().clamp_min(1e-6)
    noise_scale = math.exp(math.log(0.25) + (math.log(1.0) - math.log(0.25)) * float(torch.rand((), generator=gen).item()))
    score = score + noise_scale * torch.randn((R,), device=X.device, dtype=X.dtype, generator=gen)

    prevalence = 0.15 + 0.40 * float(torch.rand((), generator=gen).item())
    thr = torch.quantile(score.float(), 1.0 - prevalence)
    factor = score > thr  # (R,)

    rate_off = 0.0 + 0.08 * float(torch.rand((), generator=gen).item())
    rate_on = 0.35 + 0.50 * float(torch.rand((), generator=gen).item())
    row_rate = torch.where(factor, rate_on, rate_off)  # (R,)

    for col in target_cols.tolist():
        mask[:, col] = torch.rand((R,), device=X.device, generator=gen) < row_rate
    return mask


def mask_near_empty(X: Tensor, gen: Optional[torch.Generator] = None) -> Tensor:
    """Near-empty sparse column families (Kumo MaskNearEmpty, moderated so cols stay usable)."""
    R, C = X.shape
    mask = torch.zeros((R, C), dtype=torch.bool, device=X.device)
    if C < 2 or R < 16:
        return mask
    cc = _sample_count(C, 0.20, 0.55, gen)
    cols = torch.randperm(C, device=X.device, generator=gen)[:cc]
    n_groups = _rand_int(1, min(3, cc), gen)
    groups = torch.randint(0, n_groups, (cc,), device=X.device, generator=gen)
    for g in range(n_groups):
        g_cols = cols[groups == g]
        if g_cols.numel() == 0:
            continue
        obs_frac = 0.10 + 0.25 * float(torch.rand((), generator=gen).item())
        obs_count = max(8, int(round(obs_frac * R)))
        obs_rows = torch.randperm(R, device=X.device, generator=gen)[:obs_count]
        g_mask = torch.ones((R,), dtype=torch.bool, device=X.device)
        g_mask[obs_rows] = False
        mask[:, g_cols] = g_mask[:, None]
    return mask


def _sanitize_mask(mask: Tensor, train_size: int, gen: Optional[torch.Generator] = None) -> Tensor:
    """Guarantee every active column has >= 2 observed train cells and no row is 100% masked."""
    R, C = mask.shape
    mask = mask.clone()
    # Ensure each column has at least 2 observed entries in training rows
    if train_size >= 2:
        for j in range(C):
            obs_tr = (~mask[:train_size, j]).sum().item()
            if obs_tr < 2:
                keep = torch.randperm(train_size, device=mask.device, generator=gen)[:2]
                mask[keep, j] = False
    # Ensure no row is completely masked
    all_masked_rows = mask.all(dim=1).nonzero(as_tuple=False).flatten()
    if all_masked_rows.numel() > 0:
        unmask_cols = torch.randint(0, C, (all_masked_rows.numel(),), device=mask.device, generator=gen)
        mask[all_masked_rows, unmask_cols] = False
    return mask


def inject_batch_missingness(
    X: Tensor,
    y: Tensor,
    d: Tensor,
    train_size: int,
    *,
    apply_prob: float = 0.65,
    ccmm_extra_prob: float = 0.15,
    regression: bool = False,
    mcar_only: bool = False,
    gen: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Inject Kumo-style missingness into a batch of tables `(B, T, H)`.

    Parameters
    ----------
    X : Tensor of shape (B, T, H)
        Clean standardized synthetic tables.
    y : Tensor of shape (B, T)
        Targets (never masked).
    d : Tensor of shape (B,)
        Number of active (non-padded) features per table.
    train_size : int
        Context / query split index.
    apply_prob : float
        Probability each table receives Kumo missingness (remaining tables stay clean to prevent forgetting,
        except optional mild query masking if `ccmm_extra_prob > 0`).
    ccmm_extra_prob : float
        Additional random query-row cell masking rate on missing tables (or mild masking for CCMM supervision).
    regression : bool
        Whether targets are continuous regression targets.

    Returns
    -------
    X_masked : Tensor (B, T, H)
        Copy of X with `torch.nan` at masked positions.
    miss_mask : Tensor (B, T, H), bool
        True wherever a cell was masked (only within active columns `< d[b]`).
    is_missing_table : Tensor (B,), bool
        Whether table b received Kumo missingness.
    """
    B, T, H = X.shape
    X_masked = X.clone()
    miss_mask = torch.zeros((B, T, H), dtype=torch.bool, device=X.device)
    is_missing_table = torch.zeros((B,), dtype=torch.bool, device=X.device)

    for b in range(B):
        active_c = int(min(int(d[b].item()), H))
        if active_c < 2:
            continue

        if float(torch.rand((), generator=gen).item()) >= apply_prob:
            # Keep table clean for clean-data preservation!
            continue

        is_missing_table[b] = True
        Xb = X[b, :, :active_c]
        yb = y[b]

        # Sample one of the 4 Kumo missingness families (or MCAR-only for prior ablation):
        # 0: Random (25%), 1: Structured (40%: Rows/Block/ByTarget/Censoring), 2: Latent (25%), 3: NearEmpty (10%)
        if mcar_only:
            m = mask_random(Xb, rate_range=(0.05, 0.45), gen=gen)
        else:
            u = float(torch.rand((), generator=gen).item())
            if u < 0.25:
                m = mask_random(Xb, rate_range=(0.05, 0.45), gen=gen)
            elif u < 0.65:
                sub = float(torch.rand((), generator=gen).item())
                if sub < 0.22:
                    m = mask_rows(Xb, gen=gen)
                elif sub < 0.48:
                    m = mask_block(Xb, gen=gen)
                elif sub < 0.72:
                    m = mask_by_target(Xb, yb, regression=regression, gen=gen)
                else:
                    m = mask_censoring(Xb, gen=gen)
                # 50% chance to also layer censoring (mirrors Kumo MaskStructured)
                if sub < 0.72 and float(torch.rand((), generator=gen).item()) < 0.35:
                    m = m | mask_censoring(Xb, gen=gen)
            elif u < 0.90:
                m = mask_latent(Xb, gen=gen)
            else:
                m = mask_near_empty(Xb, gen=gen)

        # Optional extra query-row cell/column masking for LimiX-2 CCMM dense supervision
        if ccmm_extra_prob > 0.0 and train_size < T:
            q_len = T - train_size
            extra_q = torch.rand((q_len, active_c), device=X.device, generator=gen) < ccmm_extra_prob
            m[train_size:] = m[train_size:] | extra_q

        m = _sanitize_mask(m, train_size=train_size, gen=gen)
        miss_mask[b, :, :active_c] = m
        X_masked[b, :, :active_c] = Xb.masked_fill(m, float("nan"))

    return X_masked, miss_mask, is_missing_table
