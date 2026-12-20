"""NaN-preserving inference & imputation wrapper for MissTabICL.

Key design (fixes TabICLv2's SimpleImputer blind spot without breaking PowerTransformer / EnsembleGenerator):
  1. Record exact missingness mask `M = isna(X)` BEFORE `TransformToNumerical` (both numeric & categorical cols).
  2. Run official `TransformToNumerical` + `EnsembleGenerator` (none/power + OutlierRemover + Latin shuffles).
  3. Restore `X_variant[M_variant] = np.nan` right before calling `MissTabICL.forward()` so the model sees
     the EXACT native missingness pattern synchronized with feature permutations!
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.preprocessing import LabelEncoder

from tabicl._sklearn.preprocessing import EnsembleGenerator, TransformToNumerical

from .model_wrapper import MissTabICL
from .semantic import FrozenTextEncoder, extract_table_semantics


def _extract_missing_mask(X) -> np.ndarray:
    """Return boolean array (n_rows, n_cols) where True indicates missing / non-finite."""
    if isinstance(X, pd.DataFrame):
        m = X.isna().to_numpy(dtype=bool, copy=True)
        # Also catch +/-inf in numeric columns
        for j, dt in enumerate(X.dtypes):
            if pd.api.types.is_numeric_dtype(dt):
                vals = pd.to_numeric(X.iloc[:, j], errors="coerce").to_numpy(dtype=np.float64)
                m[:, j] |= ~np.isfinite(vals)
        return m
    arr = np.asarray(X, dtype=np.float64)
    return ~np.isfinite(arr)


def _reorder_mask_like_tfm(X, raw_mask: np.ndarray, tfm: TransformToNumerical) -> Tuple[np.ndarray, np.ndarray, list[int]]:
    """Align raw missing mask & track which output columns are numeric vs categorical + column order."""
    if not isinstance(X, pd.DataFrame) or not hasattr(tfm.tfm_, "transformers_"):
        n_c = raw_mask.shape[1]
        return raw_mask, np.ones(n_c, dtype=bool), list(range(n_c))
    col_order = []
    is_num = []
    for name, trans, pos in tfm.tfm_.transformers_:
        if trans != "drop":
            col_order.extend(list(pos))
            is_num.extend([name == "continuous"] * len(pos))
    return raw_mask[:, col_order], np.asarray(is_num, dtype=bool), col_order


class MissTabICLInferencer:
    """Fast reusable inferencer holding a single MissTabICL model on GPU across folds/datasets."""

    def __init__(
        self,
        model: MissTabICL,
        *,
        n_estimators: int = 4,
        norm_methods: Optional[list[str]] = None,
        softmax_temperature: float = 0.9,
        self_impute_alpha: float = 0.0,
        text_encoder: Optional[FrozenTextEncoder] = None,
        device: str = "cuda",
        use_amp: bool = False,
        seed: int = 42,
    ):
        self.model = model.to(device).eval()
        self.task = model.cfg.task
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods or ["none", "power"]
        self.softmax_temperature = softmax_temperature
        self.self_impute_alpha = self_impute_alpha
        self.text_encoder = text_encoder
        self.device = device
        self.use_amp = use_amp and ("cuda" in device)
        self.seed = seed

    def _prepare_variants(self, X_train, y_train, X_test):
        """Run official TabICL preprocessing while tracking exact NaN mask into each ensemble view."""
        raw_m_tr = _extract_missing_mask(X_train)
        raw_m_te = _extract_missing_mask(X_test)

        x_enc = TransformToNumerical(verbose=False)
        X_tr_num = x_enc.fit_transform(X_train)
        X_te_num = x_enc.transform(X_test)

        m_tr, is_num, col_order = _reorder_mask_like_tfm(X_train, raw_m_tr, x_enc)
        m_te, _, _ = _reorder_mask_like_tfm(X_test, raw_m_te, x_enc)

        # Optional Phase B: extract & align dual-channel semantic embeddings
        sem_col_full = sem_cell_full = sem_mask_full = None
        if self.model.cfg.use_semantic and self.text_encoder is not None:
            df_tr = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
            df_te = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test, columns=df_tr.columns)
            df_all = pd.concat([df_tr, df_te], axis=0, ignore_index=True)
            c_emb, cell_emb, cell_m = extract_table_semantics(df_all, self.text_encoder)
            sem_col_full = c_emb[col_order]
            sem_cell_full = cell_emb[:, col_order, :]
            sem_mask_full = cell_m[:, col_order]

        is_clf = self.task == "clf"
        if is_clf:
            y_enc = LabelEncoder()
            y_tr_num = y_enc.fit_transform(y_train)
            y_mean, y_std = 0.0, 1.0
        else:
            y_enc = None
            y_tr_raw = np.asarray(y_train, dtype=np.float32)
            y_mean = float(np.mean(y_tr_raw))
            y_std = float(np.std(y_tr_raw)) + 1e-12
            y_tr_num = (y_tr_raw - y_mean) / y_std

        ens = EnsembleGenerator(
            classification=is_clf,
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods,
            feat_shuffle_method="latin",
            class_shuffle_method="shift",
            random_state=self.seed,
        )
        ens.fit(X_tr_num, y_tr_num)
        data = ens.transform(X_te_num, mode="both")

        # Filter mask columns identically to `ens.unique_filter_`
        keep_mask = np.asarray(ens.unique_filter_.features_to_keep_, dtype=bool)
        m_full = np.concatenate([m_tr[:, keep_mask], m_te[:, keep_mask]], axis=0)
        is_num_kept = is_num[keep_mask]
        if sem_col_full is not None:
            sem_col_kept = sem_col_full[keep_mask]
            sem_cell_kept = sem_cell_full[:, keep_mask, :]
            sem_mask_kept = sem_mask_full[:, keep_mask]
        else:
            sem_col_kept = sem_cell_kept = sem_mask_kept = None

        variants = []
        for norm_method, (X_ens, y_ens) in data.items():
            shuffles = ens.feature_shuffles_[norm_method]
            y_patterns = ens.class_shuffles_[norm_method] if is_clf else [None] * len(shuffles)
            for idx, (f_shuf, y_pat) in enumerate(zip(shuffles, y_patterns)):
                Xv = X_ens[idx].astype(np.float32, copy=True)
                Mv = m_full[:, f_shuf]
                num_v = is_num_kept[f_shuf]
                # Only restore NaN (for context-only nanmean) on NUMERIC columns;
                # CATEGORICAL columns preserve their out-of-range `-1` ordinal code while STILL passing Mv!
                Xv[Mv & num_v[None, :]] = np.nan
                sem_v = (
                    (sem_col_kept[f_shuf], sem_cell_kept[:, f_shuf, :], sem_mask_kept[:, f_shuf])
                    if sem_col_kept is not None
                    else None
                )
                variants.append((Xv, Mv, y_ens[idx], y_pat, norm_method, sem_v))

        return variants, y_enc, (y_mean, y_std), len(y_tr_num)

    @torch.no_grad()
    def predict_proba(self, X_train, y_train, X_test) -> np.ndarray:
        assert self.task == "clf"
        variants, y_enc, _, train_size = self._prepare_variants(X_train, y_train, X_test)
        n_classes = len(y_enc.classes_)
        n_test = len(X_test)
        logits_sum = np.zeros((n_test, n_classes), dtype=np.float64)

        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if self.use_amp else torch.no_grad()
        for Xv, Mv, yv, y_pat, _, sem_v in variants:
            Xt = torch.from_numpy(Xv).unsqueeze(0).to(self.device)
            Mt = torch.from_numpy(Mv).unsqueeze(0).to(self.device)
            yt = torch.from_numpy(np.asarray(yv, dtype=np.float32)).unsqueeze(0).to(self.device)
            sem_kw = {}
            if sem_v is not None:
                sem_kw = {
                    "col_sem": torch.from_numpy(sem_v[0]).unsqueeze(0).to(self.device),
                    "cell_sem": torch.from_numpy(sem_v[1]).unsqueeze(0).to(self.device),
                    "cell_sem_mask": torch.from_numpy(sem_v[2]).unsqueeze(0).to(self.device),
                }
            with amp_ctx:
                if self.self_impute_alpha > 0.0 and not sem_kw:
                    out = self.model.predict_with_self_impute(Xt, yt, missing_mask=Mt, alpha=self.self_impute_alpha)
                else:
                    out = self.model(Xt, yt, missing_mask=Mt, **sem_kw)
                logits = out[0, :, :n_classes].float().cpu().numpy()
            # Undo class shuffle (y_shuffled = y_pat[y], so original class c lives at slot y_pat[c])
            logits_sum += logits[:, y_pat]

        avg_logits = torch.from_numpy(logits_sum / len(variants))
        probs = F.softmax(avg_logits / self.softmax_temperature, dim=-1).numpy()
        return probs.astype(np.float32)

    @torch.no_grad()
    def predict(self, X_train, y_train, X_test) -> np.ndarray:
        assert self.task == "reg"
        variants, _, (y_mean, y_std), _ = self._prepare_variants(X_train, y_train, X_test)
        preds = []
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if self.use_amp else torch.no_grad()
        for Xv, Mv, yv, _, _, sem_v in variants:
            Xt = torch.from_numpy(Xv).unsqueeze(0).to(self.device)
            Mt = torch.from_numpy(Mv).unsqueeze(0).to(self.device)
            yt = torch.from_numpy(np.asarray(yv, dtype=np.float32)).unsqueeze(0).to(self.device)
            sem_kw = {}
            if sem_v is not None:
                sem_kw = {
                    "col_sem": torch.from_numpy(sem_v[0]).unsqueeze(0).to(self.device),
                    "cell_sem": torch.from_numpy(sem_v[1]).unsqueeze(0).to(self.device),
                    "cell_sem_mask": torch.from_numpy(sem_v[2]).unsqueeze(0).to(self.device),
                }
            with amp_ctx:
                if self.self_impute_alpha > 0.0 and not sem_kw:
                    q_pred = self.model.predict_with_self_impute(Xt, yt, missing_mask=Mt, alpha=self.self_impute_alpha)[0].float()
                else:
                    q_pred = self.model(Xt, yt, missing_mask=Mt, **sem_kw)[0].float()  # (n_test, num_quantiles)
                # Point estimate = mean across predicted quantiles (matches TabICLv2 quantile mean)
                p = q_pred.mean(dim=-1).cpu().numpy()
            preds.append(p * y_std + y_mean)
        return np.mean(preds, axis=0).astype(np.float32)

    @torch.no_grad()
    def impute_numeric_standardized(
        self, X_train_clean: np.ndarray, y_train: np.ndarray, X_test_clean: np.ndarray, test_mask: np.ndarray
    ) -> Tuple[float, float]:
        """Evaluate zero-shot imputation quality on standardized numeric matrix.

        Returns `(ccmm_rmse, mean_impute_rmse)` on masked test cells (`test_mask == True`).
        """
        mean = np.nanmean(X_train_clean, axis=0, keepdims=True)
        std = np.nanstd(X_train_clean, axis=0, keepdims=True) + 1e-6
        X_tr_s = np.clip((X_train_clean - mean) / std, -4.0, 4.0).astype(np.float32)
        X_te_s = np.clip((X_test_clean - mean) / std, -4.0, 4.0).astype(np.float32)

        X_te_masked = X_te_s.copy()
        X_te_masked[test_mask] = np.nan
        X_all = np.concatenate([X_tr_s, X_te_masked], axis=0)

        if self.task == "clf":
            y_tr_num = LabelEncoder().fit_transform(y_train).astype(np.float32)
        else:
            y_tr_raw = np.asarray(y_train, dtype=np.float32)
            y_tr_num = (y_tr_raw - y_tr_raw.mean()) / (y_tr_raw.std() + 1e-12)

        Xt = torch.from_numpy(X_all).unsqueeze(0).to(self.device)
        yt = torch.from_numpy(y_tr_num).unsqueeze(0).to(self.device)
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if self.use_amp else torch.no_grad()
        with amp_ctx:
            X_recon = self.model.impute(Xt, yt)[0, len(X_tr_s) :].float().cpu().numpy()

        true_vals = X_te_s[test_mask]
        pred_vals = X_recon[test_mask]
        ccmm_rmse = float(np.sqrt(np.mean((pred_vals - true_vals) ** 2)))
        # Train mean in standardized space is ~0.0
        mean_rmse = float(np.sqrt(np.mean((0.0 - true_vals) ** 2)))
        return ccmm_rmse, mean_rmse
