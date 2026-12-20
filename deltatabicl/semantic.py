"""Phase B: Dual-Channel Zero-Init Semantic Adapter for OmniTabICL.

Extracts column-name and categorical/text cell embeddings via a frozen lightweight
language model (default: `sentence-transformers/all-MiniLM-L6-v2`, 384-dim) with
unique-string deduplication & caching, and injects them into TabICLv2's `ColEmbedding`
via strictly zero-initialized residual projections (guaranteeing exact Step-0 equivalence).
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
import torch.nn.functional as F


_CAMEL_RE1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_RE2 = re.compile(r"([a-z0-9])([A-Z])")
_SEP_RE = re.compile(r"[_\-\./]+")
_WS_RE = re.compile(r"\s+")


def clean_column_name(name: object) -> str:
    """Turn raw column identifiers (e.g. 'MonthsSinceLastDonation', 'credit_amount') into readable text."""
    s = str(name).strip()
    if not s:
        return "feature"
    s = _CAMEL_RE1.sub(r"\1 \2", s)
    s = _CAMEL_RE2.sub(r"\1 \2", s)
    s = _SEP_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s or "feature"


def is_meaningful_col_name(name: object) -> bool:
    """Return False for purely anonymous names like '0', 'col_1', 'x3', 'V12', 'f0'."""
    s = str(name).strip()
    if not s:
        return False
    if re.fullmatch(r"(?i)(?:col|feat|feature|var|att|attr|x|v|f|s)?[_\-]?\d+", s):
        return False
    return True


class FrozenTextEncoder:
    """Frozen HuggingFace transformer encoder with mean pooling, L2 norm, and string caching."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        cache_path: Optional[str | Path] = None,
        batch_size: int = 128,
        max_length: int = 48,
    ):
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        self.cache_path = Path(cache_path) if cache_path else None

        self._tokenizer = None
        self._model = None
        self._dim: Optional[int] = None
        self._cache: Dict[str, np.ndarray] = {}

        if self.cache_path and self.cache_path.exists():
            try:
                data = torch.load(self.cache_path, map_location="cpu", weights_only=False)
                if data.get("model_name") == self.model_name:
                    self._cache = data.get("cache", {})
                    if self._cache:
                        self._dim = int(next(iter(self._cache.values())).shape[0])
            except Exception:
                self._cache = {}

    def _lazy_load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModel, AutoTokenizer

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True)
        except Exception:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=False)
            self._model = AutoModel.from_pretrained(self.model_name, local_files_only=False)
        self._model.eval().to(self.device)
        for p in self._model.parameters():
            p.requires_grad = False
        self._dim = int(self._model.config.hidden_size)

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._lazy_load()
        assert self._dim is not None
        return self._dim

    def save_cache(self) -> None:
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_name": self.model_name, "cache": self._cache}, self.cache_path)

    @torch.no_grad()
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of strings into (N, D) L2-normalized float32 embeddings."""
        if len(texts) == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            self._lazy_load()
            assert self._tokenizer is not None and self._model is not None
            for start in range(0, len(missing), self.batch_size):
                chunk = missing[start : start + self.batch_size]
                toks = self._tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                toks = {k: v.to(self.device) for k, v in toks.items()}
                out = self._model(**toks).last_hidden_state  # (B, L, D)
                mask = toks["attention_mask"].unsqueeze(-1).float()  # (B, L, 1)
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
                pooled = F.normalize(pooled.float(), p=2, dim=-1).cpu().numpy().astype(np.float32)
                for txt, vec in zip(chunk, pooled):
                    self._cache[txt] = vec

        return np.stack([self._cache[t] for t in texts], axis=0).astype(np.float32)


def extract_table_semantics(
    X_df: pd.DataFrame,
    encoder: FrozenTextEncoder,
    *,
    col_names: Optional[Sequence[str]] = None,
    include_col_names: bool = True,
    include_text_cells: bool = True,
    max_unique_per_col: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract dual-channel semantic embeddings for a tabular DataFrame.

    Returns
    -------
    col_emb   : (H, D) float32       — column-name embeddings (0 for anonymous names if disabled)
    cell_emb  : (T, H, D) float32    — categorical/text cell embeddings (0 for numeric & NaN cells)
    cell_mask : (T, H) float32       — 1.0 where a text cell embedding is active, else 0.0
    """
    if not isinstance(X_df, pd.DataFrame):
        X_df = pd.DataFrame(X_df)

    T, H = X_df.shape
    D = encoder.dim
    names = list(col_names) if col_names is not None else [str(c) for c in X_df.columns]

    # Channel 1: Column-name embeddings
    col_emb = np.zeros((H, D), dtype=np.float32)
    if include_col_names and H > 0:
        active_idx = [j for j, nm in enumerate(names) if is_meaningful_col_name(nm)]
        if active_idx:
            cleaned = [clean_column_name(names[j]) for j in active_idx]
            vecs = encoder.encode(cleaned)
            for idx, vec in zip(active_idx, vecs):
                col_emb[idx] = vec

    # Channel 2: Non-numeric (categorical / string) cell embeddings with column context
    cell_emb = np.zeros((T, H, D), dtype=np.float32)
    cell_mask = np.zeros((T, H), dtype=np.float32)
    if include_text_cells and T > 0 and H > 0:
        for j in range(H):
            s = X_df.iloc[:, j]
            if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                continue
            valid = ~pd.isna(s).to_numpy(dtype=bool)
            if not valid.any():
                continue
            raw_vals = s.astype(str).to_numpy()
            # Deduplicate unique strings in this column
            uniq_vals = list(dict.fromkeys(raw_vals[valid].tolist()))
            if len(uniq_vals) > max_unique_per_col:
                # High-cardinality IDs (e.g. random numeric employee IDs stored as category): skip text noise
                if all(re.fullmatch(r"\d+", v.strip()) for v in uniq_vals[:32]):
                    continue
            col_prefix = clean_column_name(names[j]) if is_meaningful_col_name(names[j]) else ""
            val_to_prompt = {
                v: (f"{col_prefix}: {v.strip()}" if col_prefix else v.strip())
                for v in uniq_vals
            }
            prompts = [val_to_prompt[v] for v in uniq_vals]
            vecs = encoder.encode(prompts)
            val_to_vec = dict(zip(uniq_vals, vecs))
            valid_indices = np.nonzero(valid)[0]
            for r in valid_indices:
                cell_emb[r, j] = val_to_vec[raw_vals[r]]
                cell_mask[r, j] = 1.0

    return col_emb, cell_emb, cell_mask


def group_semantic_tensors(
    col_emb: Tensor,
    cell_emb: Optional[Tensor],
    cell_mask: Optional[Tensor],
    feature_grouping_fn,
    col_feature_group: bool,
    group_size: int,
) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
    """Align raw (B, H, D) and (B, T, H, D) semantic tensors with TabICLv2's circular feature grouping.

    Returns
    -------
    col_grp       : (B, G, group_size, D)
    cell_grp      : (B, G, T, group_size, D) or None
    cell_mask_grp : (B, G, T, group_size) or None
    """
    B, H, D = col_emb.shape
    if col_feature_group:
        idxs = torch.arange(H, device=col_emb.device)
        # Match TabICLv2 circular shift: slot i of group g -> col (g + 2**i) % H
        gather_idx = torch.stack([(idxs + (2**i)) % H for i in range(group_size)], dim=-1)  # (H, group_size)
        col_grp = col_emb[:, gather_idx, :]  # (B, H, group_size, D)
        if cell_emb is not None and cell_mask is not None:
            # cell_emb: (B, T, H, D) -> gather along H -> (B, T, H, group_size, D) -> transpose(1, 2)
            cell_grp = cell_emb[:, :, gather_idx, :].transpose(1, 2)  # (B, H, T, group_size, D)
            cell_mask_grp = cell_mask[:, :, gather_idx].transpose(1, 2)  # (B, H, T, group_size)
        else:
            cell_grp, cell_mask_grp = None, None
    else:
        col_grp = col_emb.unsqueeze(2)  # (B, H, 1, D)
        if cell_emb is not None and cell_mask is not None:
            cell_grp = cell_emb.transpose(1, 2).unsqueeze(3)  # (B, H, T, 1, D)
            cell_mask_grp = cell_mask.transpose(1, 2).unsqueeze(3)  # (B, H, T, 1)
        else:
            cell_grp, cell_mask_grp = None, None
    return col_grp, cell_grp, cell_mask_grp


class SemanticAdapter(nn.Module):
    """Dual-channel zero-initialized semantic residual adapter for ColEmbedding.

    Injects:
      1. Column-name semantics (broadcast over rows)
      2. Categorical / free-text cell semantics (masked to active text cells only)

    Optional Context-Size Adaptive Gate (`adaptive_gate=True`):
      Conditions per-channel multiplicative gates on normalized `log2(train_size)`,
      allowing the model to rely heavily on semantic priors in few-shot cold-start
      regimes (N=16..32) while smoothly attenuating semantic residuals in large-sample
      regimes (N=256..800+) where pure statistical ICL already excels.

    Both output projections are strictly zero-initialized, guaranteeing exact Step-0
    equivalence (0.00e+00 diff) with official TabICLv2 and Phase A (MissTabICL) weights.
    """

    def __init__(
        self,
        sem_dim: int = 384,
        embed_dim: int = 128,
        group_size: int = 3,
        bottleneck: int = 128,
        dropout: float = 0.1,
        adaptive_gate: bool = False,
        decay_n0: float = 0.0,
    ):
        super().__init__()
        self.sem_dim = sem_dim
        self.embed_dim = embed_dim
        self.group_size = group_size
        self.adaptive_gate = adaptive_gate
        self.decay_n0 = float(decay_n0)

        self.col_in = nn.Sequential(
            nn.Linear(sem_dim, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.col_out = nn.Linear(bottleneck * group_size, embed_dim, bias=False)
        nn.init.zeros_(self.col_out.weight)  # Strictly 0 at step 0

        self.cell_in = nn.Sequential(
            nn.Linear(sem_dim, bottleneck),
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cell_out = nn.Linear(bottleneck * group_size, embed_dim, bias=False)
        nn.init.zeros_(self.cell_out.weight)  # Strictly 0 at step 0

        if adaptive_gate:
            # Tiny 2-layer MLP mapping [log2(train_size)/10, 1/sqrt(train_size)] -> (g_col, g_cell) in (0, 2)
            self.ctx_gate = nn.Sequential(
                nn.Linear(2, 16),
                nn.GELU(),
                nn.Linear(16, 2),
            )
            # Initialize output to 0 -> 2 * sigmoid(0) = 1.0 (neutral gate at step 0)
            nn.init.zeros_(self.ctx_gate[-1].weight)
            nn.init.zeros_(self.ctx_gate[-1].bias)
        else:
            self.ctx_gate = None

    def get_context_gates(self, train_size: int, device: torch.device, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        """Compute (g_col, g_cell) conditioned on context size `train_size`.

        When `decay_n0 > 0`, applies a smooth Bayesian prior-decay envelope
        `w(N) = 1 / (1 + (N / N0)^2)` so semantic priors dominate in few-shot regimes
        and smoothly vanish in full-shot regimes (preventing large-N degradation).
        """
        ts = max(1.0, float(train_size))
        if self.decay_n0 > 0.0:
            env = 1.0 / (1.0 + (ts / self.decay_n0) ** 2)
        else:
            env = 1.0

        if self.ctx_gate is None:
            g = torch.tensor(env, device=device, dtype=dtype)
            return g, g
        feat = torch.tensor([math.log2(ts) / 10.0, 1.0 / math.sqrt(ts)], device=device, dtype=dtype)
        gates = 2.0 * torch.sigmoid(self.ctx_gate(feat)) * env
        return gates[0], gates[1]

    def forward(
        self,
        col_grp: Optional[Tensor],
        cell_grp: Optional[Tensor] = None,
        cell_mask_grp: Optional[Tensor] = None,
        *,
        train_size: int = 64,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """
        col_grp       : (B, G, group_size, D_sem) or None
        cell_grp      : (B, G, T, group_size, D_sem) or None
        cell_mask_grp : (B, G, T, group_size) or None

        Returns residual tensor broadcastable to `src` of shape (B, G, T, E).
        """
        ref = col_grp if col_grp is not None else cell_grp
        assert ref is not None, "At least one of col_grp or cell_grp must be provided"
        g_col, g_cell = self.get_context_gates(train_size, ref.device, dtype)

        delta: Optional[Tensor] = None

        if col_grp is not None:
            # (B, G, group_size, D_sem) -> (B, G, group_size, bottleneck) -> (B, G, 1, E)
            h_col = self.col_in(col_grp.to(dtype))
            col_res = (self.col_out(h_col.flatten(-2)) * g_col).unsqueeze(2)
            delta = col_res

        if cell_grp is not None:
            # (B, G, T, group_size, D_sem) -> (B, G, T, group_size, bottleneck)
            h_cell = self.cell_in(cell_grp.to(dtype))
            if cell_mask_grp is not None:
                h_cell = h_cell * cell_mask_grp.to(dtype).unsqueeze(-1)
            cell_res = self.cell_out(h_cell.flatten(-2)) * g_cell  # (B, G, T, E)
            delta = cell_res if delta is None else (delta + cell_res)

        assert delta is not None
        return delta
