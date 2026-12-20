"""MissTabICL: Weight-compatible architectural upgrade on top of official TabICLv2 (28M).

Synthesizes 4 frontier tabular foundation models + an original 3-level missingness-aware attention:
  - Block 1 (Kumo):   Zero-init NaN-aware cell embedding (`nan_lin`) + context-only nanmean imputation + LoRA
  - Block 2 (Ours):   Hierarchical Missingness-Aware Attention across TF_col -> TF_row -> TF_icl (per-head, zero-init)
  - Block 3 (LimiX-2): CCMM masked feature reconstruction head on TF_row[:-1] tokens + zero-shot `impute()`
  - Block 4 (TabFM):  Zero-init Residual Fourier / Spectral cell embedding (high-resolution numeric/regression boost)

Guaranteed Step-0 Exact Equivalence:
  Every newly attached branch is strictly zero-initialized, so at step 0 (before post-training),
  MissTabICL produces identical logits to the official TabICLv2 checkpoint (< 1e-5 diff).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import torch
from torch import Tensor, nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
from torch.utils.checkpoint import checkpoint

from tabicl._model.tabicl import TabICL
from tabicl._model.layers import MultiheadAttentionBlock

from deltatabicl.semantic import SemanticAdapter, group_semantic_tensors


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class MissTabICLConfig:
    task: str = "clf"               # "clf" or "reg"
    use_nan_embed: bool = True      # Block 1: Kumo NaN-aware embedding
    lora_rank: int = 8              # Block 1: LoRA rank (0 = disabled)
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_qkv: bool = False          # Also apply LoRA to MultiheadAttention in_proj_weight (Q/K/V)
    use_hier_attn: bool = True      # Block 2 (Ours): 3-level hierarchical missingness-aware attention
    use_ccmm: bool = True           # Block 3 (LimiX-2): CCMM masked feature reconstruction head
    use_fourier: bool = False       # Block 4 (TabFM): Residual Fourier cell embedding
    num_freqs: int = 16             # Fourier frequencies per feature slot
    use_semantic: bool = False      # Phase B: Dual-channel zero-init SemanticAdapter (col names + text cells)
    sem_dim: int = 384              # Frozen text encoder hidden dim (e.g. 384 for MiniLM / bge-small)
    sem_bottleneck: int = 128       # Bottleneck dim inside SemanticAdapter
    sem_dropout: float = 0.1        # Dropout inside SemanticAdapter
    sem_adaptive_gate: bool = False # Context-size adaptive semantic gate conditioned on log2(train_size)
    sem_decay_n0: float = 0.0       # Optional smooth prior decay envelope 1/(1+(N/N0)^2); 0=disabled
    sem_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    sem_mode: str = "both"          # "both" | "col_only" | "cell_only"
    unfreeze_backbone: bool = False # If True, unfreeze full 28M backbone instead of LoRA-only
    recompute: bool = True          # Gradient checkpointing (saves VRAM on 8GB GPU)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Lightweight LoRA wrapper (zero external dependencies)
# ---------------------------------------------------------------------------

class LoRALinear(nn.Module):
    """Drop-in LoRA wrapper around an existing frozen nn.Linear layer."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, dtype=base.weight.dtype, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B is strictly 0 -> step-0 output is mathematically identical to base(x)

    @property
    def weight(self) -> Tensor:
        """Dynamic effective weight for callers (like MultiheadAttention.out_proj) reading `.weight` directly."""
        return self.base.weight + (self.lora_B @ self.lora_A) * self.scaling

    @property
    def bias(self) -> Optional[Tensor]:
        return self.base.bias

    def forward(self, x: Tensor) -> Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B)
        return out + delta * self.scaling


class LoRAWeightParam(nn.Module):
    """Zero-init low-rank additive parametrization for raw weight tensors (e.g. MultiheadAttention.in_proj_weight)."""

    def __init__(self, out_features: int, in_features: int, rank: int = 8, alpha: float = 16.0,
                 dtype: Optional[torch.dtype] = None, device: Optional[torch.device] = None):
        super().__init__()
        self.scaling = alpha / float(rank)
        self.lora_A = nn.Parameter(torch.empty(rank, in_features, dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank, dtype=dtype, device=device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B is strictly 0 -> step-0 weight is mathematically identical to original

    def forward(self, weight: Tensor) -> Tensor:
        return weight + (self.lora_B @ self.lora_A) * self.scaling


def inject_lora(
    module: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    include_qkv: bool = False,
) -> int:
    """Wrap `attn.out_proj`, `linear1`, `linear2` (and optionally `attn.in_proj_weight` Q/K/V) with LoRA."""
    if rank <= 0:
        return 0
    count = 0
    for m in module.modules():
        if isinstance(m, MultiheadAttentionBlock):
            if include_qkv and getattr(m.attn, "in_proj_weight", None) is not None:
                w = m.attn.in_proj_weight
                w.requires_grad = False
                parametrize.register_parametrization(
                    m.attn,
                    "in_proj_weight",
                    LoRAWeightParam(w.shape[0], w.shape[1], rank=rank, alpha=alpha, dtype=w.dtype, device=w.device),
                    unsafe=True,
                )
                count += 1
            if isinstance(m.attn.out_proj, nn.Linear):
                m.attn.out_proj = LoRALinear(m.attn.out_proj, rank=rank, alpha=alpha, dropout=dropout)
                count += 1
            if isinstance(m.linear1, nn.Linear):
                m.linear1 = LoRALinear(m.linear1, rank=rank, alpha=alpha, dropout=dropout)
                count += 1
            if isinstance(m.linear2, nn.Linear):
                m.linear2 = LoRALinear(m.linear2, rank=rank, alpha=alpha, dropout=dropout)
                count += 1
    return count


# ---------------------------------------------------------------------------
# Block 4: TabFM-style Residual Fourier Cell Embedding (zero-initialized)
# ---------------------------------------------------------------------------

class ResidualFourierEmbed(nn.Module):
    """Learnable sin/cos Fourier feature expansion with zero-init projection (masked on NaN)."""

    def __init__(self, group_size: int, embed_dim: int, num_freqs: int = 16):
        super().__init__()
        self.group_size = group_size
        self.num_freqs = num_freqs
        # Log-spaced initial frequencies spanning low to high numeric resolution
        init_f = torch.exp(torch.linspace(math.log(0.25), math.log(8.0), num_freqs))
        self.freqs = nn.Parameter(init_f.view(1, num_freqs).repeat(group_size, 1))  # (G_s, F)
        self.proj = nn.Linear(group_size * 2 * num_freqs, embed_dim, bias=False)
        nn.init.zeros_(self.proj.weight)  # Strictly 0 at step 0

    def forward(self, x_grp: Tensor, m_grp: Tensor) -> Tensor:
        """
        x_grp : (..., group_size) imputed standardized feature values
        m_grp : (..., group_size) float mask (1.0 where missing, 0.0 where observed)
        """
        # Mask out imputed values so missing cells do not emit spurious Fourier ripples
        obs = (1.0 - m_grp).unsqueeze(-1)  # (..., group_size, 1)
        angles = x_grp.unsqueeze(-1) * self.freqs * (2.0 * math.pi)  # (..., group_size, F)
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1) * obs  # (..., group_size, 2F)
        flat = fourier.flatten(-2)  # (..., group_size * 2F)
        return self.proj(flat.to(self.proj.weight.dtype))


# ---------------------------------------------------------------------------
# Block 2 (Original Core): 3-Level Hierarchical Missingness-Aware Attention
# ---------------------------------------------------------------------------

class HierMissingBias(nn.Module):
    """Generates per-head zero-init attention biases for TF_col, TF_row, and TF_icl."""

    def __init__(
        self,
        group_size: int,
        col_blocks: int,
        col_nhead: int,
        row_blocks: int,
        row_nhead: int,
        icl_blocks: int,
        icl_nhead: int,
        icl_dim: int,
    ):
        super().__init__()
        # Level 1 (TF_col): each block has per-head linear map from group missingness (group_size -> col_nhead)
        self.col_bias = nn.ModuleList([nn.Linear(group_size, col_nhead, bias=False) for _ in range(col_blocks)])
        # Level 2 (TF_row): each block has per-head linear map from group missingness (group_size -> row_nhead)
        self.row_bias = nn.ModuleList([nn.Linear(group_size, row_nhead, bias=False) for _ in range(row_blocks)])
        # Level 3 (TF_icl): row completeness stats [miss_rate, miss_rate^2, any_miss] ->
        #   (a) additive row representation embedding, and (b) per-block per-head key bias on context rows
        self.icl_row_proj = nn.Linear(3, icl_dim, bias=False)
        self.icl_bias = nn.ModuleList([nn.Linear(3, icl_nhead, bias=False) for _ in range(icl_blocks)])

        # Strictly zero-initialize every parameter -> step 0 is 100% identical to official TabICLv2!
        for mod in list(self.col_bias) + list(self.row_bias) + list(self.icl_bias) + [self.icl_row_proj]:
            nn.init.zeros_(mod.weight)

    def col_attn_mask(self, block_idx: int, m_feat_train: Tensor, num_inds: int) -> Tensor:
        """m_feat_train: (B, G, train_size, group_size) -> (B, G, col_nhead, num_inds, train_size)."""
        # (B, G, train_size, nh) -> (B, G, nh, 1, train_size) -> expand
        b = self.col_bias[block_idx](m_feat_train).permute(0, 1, 3, 2).unsqueeze(-2)
        return b.expand(-1, -1, -1, num_inds, -1)

    def row_attn_mask(self, block_idx: int, m_grp: Tensor, num_cls: int, tgt_len: int) -> Tensor:
        """m_grp: (B, T, G, group_size) -> (B, T, row_nhead, tgt_len, num_cls + G)."""
        B, T, G, _ = m_grp.shape
        feat_b = self.row_bias[block_idx](m_grp)  # (B, T, G, nh)
        cls_b = torch.zeros((B, T, num_cls, feat_b.shape[-1]), dtype=feat_b.dtype, device=feat_b.device)
        full_b = torch.cat([cls_b, feat_b], dim=2)  # (B, T, C+G, nh)
        return full_b.permute(0, 1, 3, 2).unsqueeze(-2).expand(-1, -1, -1, tgt_len, -1)

    def row_stats(self, missing: Tensor) -> Tensor:
        """missing: (B, T, H) bool/float -> (B, T, 3): [rate, rate^2, any_miss]."""
        rate = missing.float().mean(dim=-1, keepdim=True)
        any_m = (rate > 0.0).float()
        return torch.cat([rate, rate * rate, any_m], dim=-1)

    def icl_row_delta(self, stats: Tensor, dtype: torch.dtype) -> Tensor:
        return self.icl_row_proj(stats.to(dtype))

    def icl_attn_mask(self, block_idx: int, stats_train: Tensor, tgt_len: int) -> Tensor:
        """stats_train: (B, train_size, 3) -> (B, icl_nhead, tgt_len, train_size)."""
        b = self.icl_bias[block_idx](stats_train).permute(0, 2, 1).unsqueeze(-2)  # (B, nh, 1, train_size)
        return b.expand(-1, -1, tgt_len, -1)


# ---------------------------------------------------------------------------
# Official checkpoint loader helper
# ---------------------------------------------------------------------------

def load_official_tabicl(task: str = "clf", checkpoint_path: Optional[str] = None, device: str = "cpu") -> Tuple[TabICL, dict]:
    """Load official TabICLv2 checkpoint from local HF cache (offline-safe) or explicit path."""
    if checkpoint_path is None:
        from huggingface_hub import hf_hub_download

        fname = "tabicl-classifier-v2-20260212.ckpt" if task == "clf" else "tabicl-regressor-v2-20260212.ckpt"
        try:
            checkpoint_path = hf_hub_download(repo_id="jingang/TabICL", filename=fname, local_files_only=True)
        except Exception:
            checkpoint_path = hf_hub_download(repo_id="jingang/TabICL", filename=fname, local_files_only=False)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_cfg = dict(ckpt["config"])
    model = TabICL(**model_cfg)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), model_cfg


# ---------------------------------------------------------------------------
# Main upgraded model: MissTabICL
# ---------------------------------------------------------------------------

class MissTabICL(nn.Module):
    """Upgraded TabICLv2 supporting native NaN awareness, 3-level HierMissingAttn, CCMM, and Fourier."""

    def __init__(self, base: TabICL, cfg: MissTabICLConfig):
        super().__init__()
        self.base = base
        self.cfg = cfg

        # Enable/disable gradient checkpointing on backbone blocks
        self.base.col_embedder.tf_col.recompute = cfg.recompute
        self.base.row_interactor.recompute = cfg.recompute
        self.base.icl_predictor.tf_icl.recompute = cfg.recompute

        # Freeze base backbone by default (unless unfreeze_backbone=True)
        if not cfg.unfreeze_backbone:
            for p in self.base.parameters():
                p.requires_grad = False

        # Block 1a: LoRA adapters across TF_col, TF_row, TF_icl
        self.n_lora_layers = 0
        if not cfg.unfreeze_backbone and cfg.lora_rank > 0:
            self.n_lora_layers = inject_lora(
                self.base,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                dropout=cfg.lora_dropout,
                include_qkv=cfg.lora_qkv,
            )

        embed_dim = self.base.embed_dim
        group_size = self.base.col_feature_group_size if self.base.col_feature_group else 1
        self.group_size = group_size
        self.embed_dim = embed_dim
        self.num_cls = self.base.row_num_cls
        icl_dim = embed_dim * self.num_cls

        # Block 1b: Kumo zero-init NaN-aware embedding
        if cfg.use_nan_embed:
            self.nan_lin = nn.Linear(group_size, embed_dim, bias=False)
            nn.init.zeros_(self.nan_lin.weight)
        else:
            self.nan_lin = None

        # Block 4: TabFM zero-init residual Fourier cell embedding
        if cfg.use_fourier:
            self.fourier_embed = ResidualFourierEmbed(group_size, embed_dim, num_freqs=cfg.num_freqs)
        else:
            self.fourier_embed = None

        # Phase B: Dual-channel zero-init Semantic Adapter (column names + text cells)
        if cfg.use_semantic:
            self.semantic_adapter = SemanticAdapter(
                sem_dim=cfg.sem_dim,
                embed_dim=embed_dim,
                group_size=group_size,
                bottleneck=cfg.sem_bottleneck,
                dropout=cfg.sem_dropout,
                adaptive_gate=cfg.sem_adaptive_gate,
                decay_n0=cfg.sem_decay_n0,
            )
        else:
            self.semantic_adapter = None

        # Block 2 (Ours): 3-level Hierarchical Missingness-Aware Attention
        if cfg.use_hier_attn:
            self.hier_bias = HierMissingBias(
                group_size=group_size,
                col_blocks=self.base.col_num_blocks,
                col_nhead=self.base.col_nhead,
                row_blocks=self.base.row_num_blocks,
                row_nhead=self.base.row_nhead,
                icl_blocks=self.base.icl_num_blocks,
                icl_nhead=self.base.icl_nhead,
                icl_dim=icl_dim,
            )
        else:
            self.hier_bias = None

        # Block 3 (LimiX-2): CCMM masked feature reconstruction head
        if cfg.use_ccmm:
            self.ccmm_head = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, group_size),
            )
        else:
            self.ccmm_head = None

    @classmethod
    def from_official(
        cls,
        cfg: MissTabICLConfig,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu",
    ) -> "MissTabICL":
        base, _ = load_official_tabicl(task=cfg.task, checkpoint_path=checkpoint_path, device=device)
        return cls(base, cfg).to(device)

    def param_summary(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable, "lora_layers": self.n_lora_layers}

    # --- Context-only NaN imputation (matches Kumo cell_embedding.py:57-69) ---
    @staticmethod
    def context_impute(X: Tensor, train_size: int) -> Tuple[Tensor, Tensor]:
        """Replace NaNs in X (B, T, H) with context-only column nanmean in strict fp32 (no test leakage)."""
        missing = torch.isnan(X)
        if not missing.any():
            return X, missing
        orig_dtype = X.dtype
        X_f32 = X.float()
        obs_tr = X_f32[:, :train_size, :]
        valid = ~torch.isnan(obs_tr)
        denom = valid.sum(dim=1, keepdim=True).clamp_min(1)
        mean = torch.where(valid, obs_tr, torch.zeros_like(obs_tr)).sum(dim=1, keepdim=True) / denom
        X_imp = torch.where(missing, mean, X_f32).to(orig_dtype)
        return X_imp, missing

    def _run_col_embedder(
        self,
        X_imp: Tensor,
        missing: Tensor,
        y_train: Tensor,
        train_size: int,
        col_sem: Optional[Tensor] = None,
        cell_sem: Optional[Tensor] = None,
        cell_sem_mask: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Run ColEmbedding with optional NaN-aware, Fourier, SemanticAdapter, and TF_col missingness bias.

        Returns
        -------
        col_out : Tensor (B, T, G, E)  (active feature groups only; CLS slots prepended in row stage)
        m_grp   : Tensor (B, T, G, group_size) float missingness indicators
        """
        ce = self.base.col_embedder
        X_grp = ce.feature_grouping(X_imp)             # (B, T, G, group_size)
        m_grp = ce.feature_grouping(missing.float())   # (B, T, G, group_size)

        features = X_grp.transpose(1, 2)               # (B, G, T, group_size)
        m_feat = m_grp.transpose(1, 2)                 # (B, G, T, group_size)

        src = ce.in_linear(features)                   # (B, G, T, E)
        if self.nan_lin is not None:
            src = src + self.nan_lin(m_feat.to(src.dtype))
        if self.fourier_embed is not None:
            src = src + self.fourier_embed(features, m_feat)
        if self.semantic_adapter is not None and (col_sem is not None or cell_sem is not None):
            col_grp, cell_grp, cell_mask_grp = group_semantic_tensors(
                col_sem if col_sem is not None else torch.zeros((X_imp.shape[0], X_imp.shape[2], self.semantic_adapter.sem_dim), device=X_imp.device, dtype=src.dtype),
                cell_sem,
                cell_sem_mask,
                ce.feature_grouping,
                self.base.col_feature_group,
                self.group_size,
            )
            src = src + self.semantic_adapter(
                col_grp if (col_sem is not None and self.cfg.sem_mode != "cell_only") else None,
                cell_grp if (self.cfg.sem_mode != "col_only") else None,
                cell_mask_grp if (self.cfg.sem_mode != "col_only") else None,
                train_size=train_size,
                dtype=src.dtype,
            )

        # Target-aware embedding (train rows only)
        if ce.target_aware:
            y_exp = y_train.unsqueeze(1).expand(-1, features.shape[1], -1)  # (B, G, train_size)
            if ce.max_classes > 0:
                num_classes = int(y_train.max().item()) + 1
                if num_classes <= ce.max_classes:
                    y_emb = ce.y_encoder(y_exp.float())
                    src = src.clone()
                    src[..., :train_size, :] = src[..., :train_size, :] + y_emb
                    src = self._run_tf_col(src, m_feat, train_size)
                else:
                    bases = ce._compute_mixed_radix_bases(num_classes)
                    accum = torch.zeros_like(src)
                    for d_idx in range(len(bases)):
                        y_dig = ce._extract_mixed_radix_digit(y_exp, d_idx, bases)
                        y_emb = ce.y_encoder(y_dig.float())
                        s_tmp = src.clone()
                        s_tmp[..., :train_size, :] = src[..., :train_size, :] + y_emb
                        accum = accum + self._run_tf_col(s_tmp, m_feat, train_size)
                    src = accum / len(bases)
            else:
                y_emb = ce.y_encoder(y_exp.unsqueeze(-1))
                src = src.clone()
                src[..., :train_size, :] = src[..., :train_size, :] + y_emb
                src = self._run_tf_col(src, m_feat, train_size)
        else:
            src = self._run_tf_col(src, m_feat, train_size)

        if ce.affine:
            weights = ce.ln_w(ce.out_w(src))
            biases = ce.ln_b(ce.out_b(src))
            src = features * weights + biases

        return src.transpose(1, 2), m_grp  # (B, T, G, E), (B, T, G, group_size)

    def _run_tf_col(self, src: Tensor, m_feat: Tensor, train_size: int) -> Tensor:
        """Run SetTransformer blocks with optional Level-1 (TF_col) missingness attention bias."""
        tf_col = self.base.col_embedder.tf_col
        use_bias = self.hier_bias is not None and bool((m_feat[..., :train_size, :] > 0).any().item())
        m_tr = m_feat[..., :train_size, :].to(src.dtype) if use_bias else None

        out = src
        for b_idx, block in enumerate(tf_col.blocks):
            if not use_bias:
                if tf_col.recompute and self.training:
                    out = checkpoint(partial(block, train_size=train_size), out, use_reentrant=False)
                else:
                    out = block(out, train_size=train_size)
            else:
                def _isab_with_bias(x_in: Tensor, blk=block, idx=b_idx) -> Tensor:
                    *bshape, _, d_m = x_in.shape
                    ind = blk.ind_vectors.expand(*bshape, blk.num_inds, d_m)
                    am = self.hier_bias.col_attn_mask(idx, m_tr, blk.num_inds).to(x_in.dtype)
                    hidden = blk.multihead_attn1(
                        ind, x_in[..., :train_size, :], x_in[..., :train_size, :], attn_mask=am
                    )
                    return blk.multihead_attn2(x_in, hidden, hidden)

                if tf_col.recompute and self.training:
                    out = checkpoint(_isab_with_bias, out, use_reentrant=False)
                else:
                    out = _isab_with_bias(out)
        return out

    def _run_row_interactor(
        self, col_emb: Tensor, m_grp: Tensor, return_cell_tokens: bool = False
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Run RowInteraction with optional Level-2 (TF_row) missingness bias & CCMM token tap."""
        ri = self.base.row_interactor
        B, T, G, E = col_emb.shape
        cls_tokens = ri.cls_tokens.expand(B, T, ri.num_cls, E)
        embeddings = torch.cat([cls_tokens, col_emb], dim=2)  # (B, T, C+G, E)

        rope = ri.tf_row.rope
        use_bias = self.hier_bias is not None and bool((m_grp > 0).any().item())
        m_grp_cast = m_grp.to(embeddings.dtype) if use_bias else None

        # First (num_blocks - 1) full self-attention blocks
        for b_idx, block in enumerate(ri.tf_row.blocks[:-1]):
            am = (
                self.hier_bias.row_attn_mask(b_idx, m_grp_cast, ri.num_cls, embeddings.shape[2]).to(embeddings.dtype)
                if use_bias
                else None
            )
            if ri.recompute and self.training:
                embeddings = checkpoint(
                    partial(block, attn_mask=am, rope=rope), embeddings, use_reentrant=False
                )
            else:
                embeddings = block(embeddings, attn_mask=am, rope=rope)

        # Tap contextualized cell tokens for LimiX-2 CCMM before compressing into CLS!
        cell_tokens = embeddings[:, :, ri.num_cls :, :] if return_cell_tokens else None

        # Last block: only CLS tokens query the full sequence
        last_idx = len(ri.tf_row.blocks) - 1
        last_block = ri.tf_row.blocks[-1]
        am_last = (
            self.hier_bias.row_attn_mask(last_idx, m_grp_cast, ri.num_cls, ri.num_cls).to(embeddings.dtype)
            if use_bias
            else None
        )
        if ri.recompute and self.training:
            cls_out = checkpoint(
                lambda emb: last_block(
                    q=emb[..., : ri.num_cls, :], k=emb, v=emb, attn_mask=am_last, rope=rope
                ),
                embeddings,
                use_reentrant=False,
            )
        else:
            cls_out = last_block(
                q=embeddings[..., : ri.num_cls, :], k=embeddings, v=embeddings, attn_mask=am_last, rope=rope
            )

        cls_out = ri.out_ln(cls_out)
        row_repr = cls_out.flatten(-2)  # (B, T, C*E)
        return row_repr, cell_tokens

    def _run_icl_predictor(self, R: Tensor, missing: Tensor, y_train: Tensor, train_size: int) -> Tensor:
        """Run ICLearning with optional Level-3 (TF_icl) row-completeness bias."""
        icl = self.base.icl_predictor
        if icl.max_classes > 0:
            Ry_train = icl.y_encoder(y_train.float())
        else:
            Ry_train = icl.y_encoder(y_train.unsqueeze(-1))

        R = R.clone()
        R[:, :train_size] = R[:, :train_size] + Ry_train

        use_bias = self.hier_bias is not None and bool(missing.any().item())
        if use_bias:
            stats = self.hier_bias.row_stats(missing)  # (B, T, 3)
            R = R + self.hier_bias.icl_row_delta(stats, R.dtype)
            stats_tr = stats[:, :train_size, :].to(R.dtype)
        else:
            stats_tr = None

        tf_icl = icl.tf_icl
        out = R
        T = R.shape[1]
        for b_idx, block in enumerate(tf_icl.blocks):
            am = (
                self.hier_bias.icl_attn_mask(b_idx, stats_tr, T).to(out.dtype)
                if use_bias
                else None
            )
            if tf_icl.recompute and self.training:
                out = checkpoint(
                    partial(block, train_size=train_size, attn_mask=am, rope=tf_icl.rope),
                    out,
                    use_reentrant=False,
                )
            else:
                out = block(q=out, train_size=train_size, attn_mask=am, rope=tf_icl.rope)

        if icl.norm_first:
            out = icl.ln(out)
        return icl.decoder(out[:, train_size:])  # (B, test_size, out_dim)

    def forward(
        self,
        X: Tensor,
        y_train: Tensor,
        *,
        missing_mask: Optional[Tensor] = None,
        col_sem: Optional[Tensor] = None,
        cell_sem: Optional[Tensor] = None,
        cell_sem_mask: Optional[Tensor] = None,
        return_ccmm: bool = False,
    ) -> Union[Tensor, Tuple[Tensor, Optional[Tensor], Tensor]]:
        """Forward pass for training or inference.

        Parameters
        ----------
        X : Tensor (B, T, H)
            May contain `torch.nan` for missing numeric cells (imputed via context-only nanmean).
        y_train : Tensor (B, train_size)
            Training labels (classification class indices or standardized regression targets).
        missing_mask : Optional[Tensor] (B, T, H), bool
            Optional explicit missing mask (e.g., so categorical columns can keep their out-of-range
            `-1` ordinal code while still activating `nan_lin` and `HierMissingBias`).
            If None, inferred from `torch.isnan(X)`.
        return_ccmm : bool
            If True and `self.ccmm_head is not None`, also returns `(ccmm_pred, m_grp)` where
            `ccmm_pred` has shape `(B, T, G, group_size)` predicting the clean grouped feature values.
        """
        train_size = y_train.shape[1]
        X_imp, nan_mask = self.context_impute(X, train_size)
        missing = (nan_mask | missing_mask.bool()) if missing_mask is not None else nan_mask

        col_emb, m_grp = self._run_col_embedder(
            X_imp,
            missing,
            y_train,
            train_size,
            col_sem=col_sem,
            cell_sem=cell_sem,
            cell_sem_mask=cell_sem_mask,
        )
        want_ccmm = return_ccmm and (self.ccmm_head is not None)
        row_repr, cell_tokens = self._run_row_interactor(col_emb, m_grp, return_cell_tokens=want_ccmm)
        pred = self._run_icl_predictor(row_repr, missing, y_train, train_size)

        if not return_ccmm:
            return pred

        ccmm_pred = self.ccmm_head(cell_tokens) if (want_ccmm and cell_tokens is not None) else None
        return pred, ccmm_pred, m_grp

    @torch.no_grad()
    def impute(
        self,
        X: Tensor,
        y_train: Tensor,
        *,
        missing_mask: Optional[Tensor] = None,
        col_sem: Optional[Tensor] = None,
        cell_sem: Optional[Tensor] = None,
        cell_sem_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Zero-shot missing value imputation via CCMM head (3-way group averaged back to (B, T, H))."""
        if self.ccmm_head is None:
            raise RuntimeError("CCMM head is disabled; enable `use_ccmm=True` to call impute().")
        B, T, H = X.shape
        train_size = y_train.shape[1]
        X_imp, nan_mask = self.context_impute(X, train_size)
        missing = (nan_mask | missing_mask.bool()) if missing_mask is not None else nan_mask
        col_emb, m_grp = self._run_col_embedder(
            X_imp,
            missing,
            y_train,
            train_size,
            col_sem=col_sem,
            cell_sem=cell_sem,
            cell_sem_mask=cell_sem_mask,
        )
        _, cell_tokens = self._run_row_interactor(col_emb, m_grp, return_cell_tokens=True)
        pred_grp = self.ccmm_head(cell_tokens)  # (B, T, G, group_size)

        # Invert `feature_group="same"` circular shift: slot i of group g corresponds to col (g + 2**i) % H
        if self.base.col_feature_group:
            accum = torch.zeros((B, T, H), dtype=pred_grp.dtype, device=X.device)
            counts = torch.zeros((1, 1, H), dtype=pred_grp.dtype, device=X.device)
            idxs = torch.arange(H, device=X.device)
            for i in range(self.group_size):
                target_cols = (idxs + (2**i)) % H
                accum.index_add_(dim=2, index=target_cols, source=pred_grp[:, :, :, i])
                counts[:, :, target_cols] += 1.0
            recon = accum / counts.clamp_min(1.0)
        else:
            recon = pred_grp.squeeze(-1)

        return torch.where(nan_mask, recon.to(X.dtype), X)

    @torch.no_grad()
    def predict_with_self_impute(
        self,
        X: Tensor,
        y_train: Tensor,
        *,
        missing_mask: Optional[Tensor] = None,
        alpha: float = 0.7,
        clip_range: float = 4.0,
    ) -> Tensor:
        """Test-Time 2-Pass Self-Imputation inference:
        Pass 1: CCMM head imputes missing numeric cells (clamped to standardized range).
        Pass 2: Blend CCMM values with context nanmean (weight `alpha`) while STILL passing the exact
                original `missing_mask` so `nan_lin` & `HierMissingBias` retain 100% of MNAR signal!
        """
        if alpha <= 0.0 or self.ccmm_head is None:
            return self.forward(X, y_train, missing_mask=missing_mask)
        train_size = y_train.shape[1]
        X_mean_imp, nan_mask = self.context_impute(X, train_size)
        full_mask = (nan_mask | missing_mask.bool()) if missing_mask is not None else nan_mask
        if not nan_mask.any():
            return self.forward(X, y_train, missing_mask=full_mask)
        X_ccmm = self.impute(X, y_train, missing_mask=full_mask).clamp(-clip_range, clip_range)
        X_pass2 = torch.where(nan_mask, alpha * X_ccmm + (1.0 - alpha) * X_mean_imp, X_mean_imp)
        return self.forward(X_pass2, y_train, missing_mask=full_mask)

    # --- Compact delta checkpoint save/load (only saves trainable delta weights: ~2-3 MB!) ---
    def save_delta(self, path: Union[str, Path], extra: Optional[dict] = None) -> None:
        delta_state = {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}
        payload = {
            "miss_cfg": self.cfg.to_dict(),
            "delta_state_dict": delta_state,
            "extra": extra or {},
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)

    @classmethod
    def load_delta(
        cls,
        path: Union[str, Path],
        official_ckpt_path: Optional[str] = None,
        device: str = "cpu",
    ) -> Tuple["MissTabICL", dict]:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        cfg = MissTabICLConfig(**payload["miss_cfg"])
        model = cls.from_official(cfg, checkpoint_path=official_ckpt_path, device=device)
        missing_k, unexpected_k = model.load_state_dict(payload["delta_state_dict"], strict=False)
        if unexpected_k:
            raise RuntimeError(f"Unexpected keys in delta checkpoint: {unexpected_k}")
        return model, payload.get("extra", {})


def compute_ccmm_loss(
    ccmm_pred: Tensor,
    X_clean: Tensor,
    m_grp: Tensor,
    feature_grouping_fn,
    train_size: int,
    query_only: bool = False,
) -> Tensor:
    """Compute Smooth L1 (Huber) reconstruction loss on masked feature cells."""
    X_clean_grp = feature_grouping_fn(X_clean)  # (B, T, G, group_size)
    if query_only:
        pred = ccmm_pred[:, train_size:]
        tgt = X_clean_grp[:, train_size:]
        mask = m_grp[:, train_size:] > 0.5
    else:
        pred = ccmm_pred
        tgt = X_clean_grp
        mask = m_grp > 0.5

    n_masked = int(mask.sum().item())
    if n_masked == 0:
        return ccmm_pred.sum() * 0.0
    return F.smooth_l1_loss(pred[mask].float(), tgt[mask].float(), beta=1.0)
