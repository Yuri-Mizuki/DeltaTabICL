#!/usr/bin/env bash
# =============================================================================
# MissTabICL Cloud Ablation Runner (Single Linux RTX 4090 24GB, ~64GB RAM, 8+ CPU)
# =============================================================================
# Estimated runtime & cost on RTX 4090 (~2 RMB/hour):
#   - Official B0 full 36-dataset baseline eval : ~10 min  (~0.3 RMB)
#   - Each 5,000-step online post-training arm  : ~2.5-3.5h (~6-7 RMB)
#   - Full 4-arm CLF ablation (M1->M4)          : ~12-14h  (~25-30 RMB)
#   - Full 4-arm REG ablation (M1->M4)          : ~10-12h  (~22-28 RMB)
#   - Total CLF + REG full resume-grade suite   : ~24-26h  (~50-70 RMB!)
#
# Usage:
#   bash scripts/run_cloud_ablations.sh clf     # Classification M1->M4 only
#   bash scripts/run_cloud_ablations.sh reg     # Regression M1->M4 only
#   bash scripts/run_cloud_ablations.sh all     # Both CLF and REG + figures
# =============================================================================

set -euo pipefail
MODE="${1:-all}"
PYTHON="${PYTHON:-python}"
STEPS="${STEPS:-5000}"
SEQ_LEN="${SEQ_LEN:-1024}"
MAX_FEAT="${MAX_FEAT:-64}"
BS="${BS:-32}"
MICRO_BS="${MICRO_BS:-4}"
WORKERS="${WORKERS:-8}"

cd "$(dirname "$0")/.."
export PYTHONHASHSEED=42

echo "=== [Pre-flight] Running 5-part unit test ==="
$PYTHON tests/test_smoke.py

if [ ! -f "results/benchmark_cache/tabarena_clf_n25_r1000_s42.pkl" ] || [ ! -f "results/benchmark_cache/tabarena_reg_n11_r1000_s42.pkl" ]; then
    echo "=== [Pre-flight] Building 36-dataset TabArena benchmark cache ==="
    $PYTHON scripts/build_benchmark_suite.py --max_clf 25 --max_reg 12 --max_rows 1000
fi

run_arm() {
    local name="$1"
    local task="$2"
    shift 2
    local final_ckpt="results/runs/${name}/step-$(printf '%05d' "$STEPS").pt"
    if [ -f "$final_ckpt" ]; then
        echo "=== [Skip] ${name} already has ${final_ckpt} ==="
    else
        echo "=== [Train] ${name} (task=${task}, steps=${STEPS}, seq=${SEQ_LEN}, feat=${MAX_FEAT}) ==="
        $PYTHON scripts/train_post.py \
            --name "$name" \
            --task "$task" \
            --steps "$STEPS" \
            --seq_len "$SEQ_LEN" \
            --max_features "$MAX_FEAT" \
            --batch_size "$BS" \
            --micro_batch_size "$MICRO_BS" \
            --num_workers "$WORKERS" \
            --lora_qkv \
            --lr 1e-4 \
            --new_lr_mult 10.0 \
            --miss_prob 0.70 \
            --ccmm_extra_prob 0.15 \
            --ccmm_weight -1 \
            --log_every 100 \
            --save_every 1000 \
            --seed 42 \
            "$@"
    fi

    echo "=== [Sweep] Fast-suite checkpoint curve for ${name} (detects overfitting / best step) ==="
    for ckpt in results/runs/${name}/step-*.pt; do
        [ -f "$ckpt" ] || continue
        $PYTHON scripts/eval_miss.py --ckpt "$ckpt" --task "$task" --suite fast --n_estimators 4
    done

    echo "=== [Eval] ${name} on FULL 36-dataset TabArena suite ==="
    $PYTHON scripts/eval_miss.py --ckpt "$final_ckpt" --task "$task" --suite full --n_estimators 4
    # If CCMM is enabled (m3 / m4), also evaluate Test-Time 2-Pass Self-Imputation (zero training cost!)
    if [[ "$name" == m3_* || "$name" == m4_* ]]; then
        echo "=== [Eval + Self-Impute] ${name} (alpha=0.7) on FULL suite ==="
        $PYTHON scripts/eval_miss.py --ckpt "$final_ckpt" --task "$task" --suite full --n_estimators 4 --self_impute_alpha 0.7
    fi
}

if [[ "$MODE" == "clf" || "$MODE" == "all" ]]; then
    if [ ! -f "results/eval_official_clf_full.json" ]; then
        echo "=== [B0] Evaluating Official TabICLv2 (CLF, 25 datasets) ==="
        $PYTHON scripts/eval_miss.py --official --task clf --suite full --n_estimators 4
    fi
    # M1: Block 1 only (Kumo NaN-aware + 4-family missing prior + LoRA)
    run_arm "m1_clf" "clf" --no_hier_attn --no_ccmm
    # M2: + Block 2 (Original 3-level Hierarchical Missingness-Aware Attention)
    run_arm "m2_clf" "clf" --no_ccmm
    # M3: + Block 3 (LimiX-2 CCMM masked feature reconstruction + zero-shot imputation)
    run_arm "m3_clf" "clf"
    # M4: + Block 4 (TabFM Residual Fourier Cell Embedding)
    run_arm "m4_clf" "clf" --use_fourier

    echo "=== [Summary] Classification Full-Suite Table ==="
    $PYTHON scripts/compare_results.py --task clf --suite full | tee results/summary_clf_full.md
fi

if [[ "$MODE" == "reg" || "$MODE" == "all" ]]; then
    if [ ! -f "results/eval_official_reg_full.json" ]; then
        echo "=== [B0] Evaluating Official TabICLv2 (REG, 11 datasets) ==="
        $PYTHON scripts/eval_miss.py --official --task reg --suite full --n_estimators 4
    fi
    run_arm "m1_reg" "reg" --no_hier_attn --no_ccmm
    run_arm "m2_reg" "reg" --no_ccmm
    run_arm "m3_reg" "reg"
    run_arm "m4_reg" "reg" --use_fourier

    echo "=== [Summary] Regression Full-Suite Table ==="
    $PYTHON scripts/compare_results.py --task reg --suite full | tee results/summary_reg_full.md
fi

echo "=== [Plots] Generating publication-grade figures ==="
$PYTHON scripts/plot_results.py --suite full
echo "=== ALL DONE! Download results/ (delta ckpts + JSON + figures) and shut down the cloud instance! ==="
