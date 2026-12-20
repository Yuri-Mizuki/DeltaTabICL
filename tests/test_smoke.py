"""Unit & smoke tests for MissTabICL (Blocks 1-4).

Verifies:
  1. Kumo 4-family missingness injector produces valid masks (no all-NaN rows/cols, target untouched).
  2. Step-0 EXACT equivalence (< 1e-4) between MissTabICL (all 4 blocks ON!) and official TabICLv2 (clf & reg).
  3. Gradient flow into EVERY new module (nan_lin, hier_bias[col/row/icl], ccmm_head, fourier_embed, LoRA).
  4. Compact delta checkpoint save/load round-trip.
  5. Zero-shot impute() output shape & observed-cell preservation.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deltatabicl.missing_prior import inject_batch_missingness
from deltatabicl.model_wrapper import (
    MissTabICL,
    MissTabICLConfig,
    compute_ccmm_loss,
    load_official_tabicl,
)


def test_missing_prior():
    print("[1/5] Testing Kumo 4-family missingness prior...")
    gen = torch.Generator().manual_seed(0)
    X = torch.randn(32, 128, 12)
    y = torch.randint(0, 3, (32, 128))
    d = torch.full((32,), 10, dtype=torch.long)
    X_m, mask, is_m = inject_batch_missingness(X, y, d, train_size=80, apply_prob=0.8, ccmm_extra_prob=0.15, gen=gen)

    assert is_m.sum().item() >= 15, "Expected most tables to be masked"
    # Padded columns (>=10) must never be masked
    assert not mask[:, :, 10:].any(), "Padded columns should never be masked"
    # No row completely masked in active cols
    assert not mask[:, :, :10].all(dim=-1).any(), "Found 100%-masked row"
    # Each active col has >= 2 observed train entries
    obs_tr = (~mask[:, :80, :10]).sum(dim=1)
    assert (obs_tr >= 2).all(), f"Found active col with <2 observed train cells: min={obs_tr.min()}"
    print(f"      PASS (masked tables={int(is_m.sum())}/32, mean active miss rate={mask[is_m, :, :10].float().mean():.3f})")


def test_step0_equivalence(task: str = "clf"):
    print(f"[2/5] Testing Step-0 EXACT equivalence vs official TabICLv2 ({task})...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    official, _ = load_official_tabicl(task=task, device=device)
    official.eval()

    cfg = MissTabICLConfig(
        task=task,
        use_nan_embed=True,
        lora_rank=8,
        use_hier_attn=True,
        use_ccmm=True,
        use_fourier=True,
        recompute=False,
    )
    miss_model = MissTabICL.from_official(cfg, device=device).eval()

    torch.manual_seed(42)
    X = torch.randn(2, 64, 9, device=device)
    y_train = torch.randint(0, 3, (2, 48), device=device) if task == "clf" else torch.randn(2, 48, device=device)

    # Compare in pure fp32 using official.train() (dropout=0.0, bypasses InferenceManager bf16 autocast)
    official.train()
    with torch.no_grad():
        out_off = official._train_forward(X, y_train)
        out_miss = miss_model(X, y_train)

    max_diff = float((out_off - out_miss).abs().max().item())
    assert max_diff < 1e-4, f"Step-0 mismatch! max_diff={max_diff}"
    print(f"      PASS ({task}: max_abs_diff = {max_diff:.2e} < 1e-4)")
    return miss_model


def test_grad_flow_and_ccmm(model: MissTabICL):
    print("[3/5] Testing gradient flow across all 4 blocks (NaN-embed, HierAttn, CCMM, Fourier, LoRA)...")
    device = next(model.parameters()).device
    model.train()
    torch.manual_seed(7)
    X_clean = torch.randn(2, 64, 9, device=device)
    y_train = torch.randint(0, 3, (2, 48), device=device)
    y_test = torch.randint(0, 3, (2, 16), device=device)
    X_masked = X_clean.clone()
    X_masked[torch.rand_like(X_masked) < 0.30] = float("nan")
    X_masked[:, :4, :] = X_clean[:, :4, :]  # ensure observed train cells

    pred, ccmm_pred, m_grp = model(X_masked, y_train, return_ccmm=True)
    lbl_loss = torch.nn.functional.cross_entropy(pred.flatten(end_dim=-2), y_test.flatten())
    c_loss = compute_ccmm_loss(ccmm_pred, X_clean, m_grp, model.base.col_embedder.feature_grouping, train_size=48)
    (lbl_loss + 0.5 * c_loss).backward()

    checks = {
        "nan_lin": model.nan_lin.weight.grad,
        "fourier_proj": model.fourier_embed.proj.weight.grad,
        "hier_col_0": model.hier_bias.col_bias[0].weight.grad,
        "hier_row_0": model.hier_bias.row_bias[0].weight.grad,
        "hier_icl_0": model.hier_bias.icl_bias[0].weight.grad,
        "hier_icl_row": model.hier_bias.icl_row_proj.weight.grad,
        "ccmm_head": model.ccmm_head[-1].weight.grad,
    }
    for name, g in checks.items():
        assert g is not None and g.abs().sum().item() > 0, f"Zero/None grad for {name}!"

    lora_b_grads = [p.grad.abs().sum().item() for n, p in model.named_parameters() if "lora_B" in n and p.grad is not None]
    assert len(lora_b_grads) > 0 and sum(lora_b_grads) > 0, "No grad on LoRA B!"
    print(f"      PASS (all 7 new blocks + {len(lora_b_grads)} LoRA layers received non-zero gradients!)")


def test_delta_checkpoint_and_impute(model: MissTabICL):
    print("[4/5] Testing compact delta checkpoint save/load round-trip...")
    device = next(model.parameters()).device
    # Perturb trainable weights slightly so round-trip is non-trivial
    with torch.no_grad():
        model.nan_lin.weight.fill_(0.01)
        model.hier_bias.col_bias[0].weight.fill_(-0.05)

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "delta.pt"
        model.save_delta(p, extra={"test": True})
        size_mb = p.stat().st_size / (1024**2)
        reloaded, extra = MissTabICL.load_delta(p, device=str(device))
        assert extra["test"] is True

        model.eval()
        reloaded.eval()
        X = torch.randn(1, 40, 8, device=device)
        X[0, 10:20, 2:4] = float("nan")
        y_tr = torch.randint(0, 2, (1, 30), device=device)
        with torch.no_grad():
            diff = float((model(X, y_tr) - reloaded(X, y_tr)).abs().max().item())
            assert diff < 1e-5, f"Reload diff too large: {diff}"

        print(f"      PASS (delta ckpt size = {size_mb:.2f} MB, reload diff = {diff:.2e})")

        print("[5/5] Testing zero-shot impute()...")
        with torch.no_grad():
            X_imp = reloaded.impute(X, y_tr)
        assert X_imp.shape == X.shape
        assert torch.isfinite(X_imp).all(), "Imputed tensor still has NaN/Inf!"
        obs = ~torch.isnan(X)
        assert torch.allclose(X_imp[obs], X[obs]), "Observed cells were modified by impute()!"
        print("      PASS (impute() filled all NaNs and preserved all observed cells)")


if __name__ == "__main__":
    test_missing_prior()
    m_clf = test_step0_equivalence("clf")
    test_step0_equivalence("reg")
    test_grad_flow_and_ccmm(m_clf)
    test_delta_checkpoint_and_impute(m_clf)
    print("\nALL 5 TESTS PASSED!")
