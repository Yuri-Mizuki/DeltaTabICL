#!/usr/bin/env bash
# =============================================================================
# TMLR Revision Minimal Ablation Runner (Single Linux RTX 4090 24GB)
# =============================================================================
# Minimal 3-arm suite (~9h total on 1x RTX 4090, ~18-20 RMB; or 3h on 3x 4090):
#   1. m0_lora_reg (seed 42): LoRA-only control (--no_nan_embed --no_hier_attn --no_ccmm)
#   2. m3_reg_s43  (seed 43): M3 multi-seed #2 (verifies symmetric + asym_test_mcar_50)
#   3. m3_reg_s44  (seed 44): M3 multi-seed #3 (3-seed mean +/- std with existing seed 42)
#
# Each arm automatically runs:
#   - 5,000-step FP32 online post-training
#   - Full 11-dataset TabArena 5-regime eval (clean, mcar_30, block_30, mnar_censor_30, mnar_informative_30)
#   - Asymmetric shift eval (asym_test_mcar_50: Train Clean -> Test 50% MCAR)
#
# Usage:
#   bash scripts/run_tmlr_ablations.sh           # Run all 3 arms sequentially
#   bash scripts/run_tmlr_ablations.sh m0        # Run only m0_lora_reg (for parallel cards)
#   bash scripts/run_tmlr_ablations.sh s43       # Run only m3_reg_s43
#   bash scripts/run_tmlr_ablations.sh s44       # Run only m3_reg_s44
# =============================================================================

set -euo pipefail
TARGET="${1:-all}"
PYTHON="${PYTHON:-python}"
STEPS="${STEPS:-5000}"

# Prevent OpenBLAS/MKL/OMP thread oversubscription across DataLoader workers
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Auto-cap DataLoader workers to leave 2 CPU cores for main process & GPU dispatch
CPU_CORES="$(nproc 2>/dev/null || echo 8)"
DEFAULT_WORKERS=$(( CPU_CORES > 4 ? CPU_CORES - 2 : 2 ))
if [ "$DEFAULT_WORKERS" -gt 10 ]; then DEFAULT_WORKERS=10; fi
WORKERS="${WORKERS:-$DEFAULT_WORKERS}"
echo "=== [Env] CPU_CORES=${CPU_CORES}, DataLoader WORKERS=${WORKERS} ==="

cd "$(dirname "$0")/.."

if [ ! -f "results/benchmark_cache/tabarena_reg_n11_r1000_s42.pkl" ]; then
    echo "=== [Pre-flight] Building TabArena benchmark cache ==="
    $PYTHON scripts/build_benchmark_suite.py --max_clf 25 --max_reg 12 --max_rows 1000
fi

eval_asym_reg() {
    local name="$1"
    local ckpt="$2"
    echo "=== [Eval Asym Shift] ${name} (asym_test_mcar_50, 11 TabArena reg) ==="
    $PYTHON -c "
import json, sys
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold
sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from eval_stress_probe import build_inferencer, inject_stress
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path
from probe_missingness import _pos_idx

man = json.loads(Path('results/benchmark_cache/suite_manifest.json').read_text(encoding='utf-8'))
reg_items = load_pickle_compat(resolve_repo_path(man['reg_path']))
inf = build_inferencer('reg', '${ckpt}', device='cuda', n_estimators=4)
per = []
for idx_ds, it in enumerate(reg_items):
    X_raw = it.X if hasattr(it, 'X') else it['X']
    y_raw = it.y if hasattr(it, 'y') else it['y']
    ds_name = it.name if hasattr(it, 'name') else it['name']
    X_m = inject_stress(X_raw, 'mcar_50', seed=42 + idx_ds * 17)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    nrmses = []
    for tr_idx, te_idx in kf.split(np.zeros(len(y_raw))):
        pred = inf.predict(_pos_idx(X_raw, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
        rmse = float(np.sqrt(np.mean((pred - y_raw[te_idx]) ** 2)))
        sd = float(np.std(y_raw[te_idx])) + 1e-12
        nrmses.append(rmse / sd)
    per.append({'name': ds_name, 'nrmse': float(np.mean(nrmses))})
out = {'name': '${name}', 'ckpt': '${ckpt}', 'mean_nrmse': float(np.mean([p['nrmse'] for p in per])), 'per_dataset': per}
out_p = Path('results/runs/${name}/eval_step-05000_asym50.json')
out_p.write_text(json.dumps(out, indent=2), encoding='utf-8')
print(f'[ASYM_50] ${name}: mean_nrmse={out[\"mean_nrmse\"]:.4f} -> {out_p}', flush=True)
"
}

run_arm() {
    local name="$1"
    local seed="$2"
    shift 2
    local final_ckpt="results/runs/${name}/step-$(printf '%05d' "$STEPS").pt"
    if [ -f "$final_ckpt" ]; then
        echo "=== [Skip Train] ${name} already has ${final_ckpt} ==="
    else
        echo "=== [Train] ${name} (reg, seed=${seed}, steps=${STEPS}) ==="
        $PYTHON scripts/train_post.py \
            --name "$name" \
            --task reg \
            --steps "$STEPS" \
            --seq_len 1024 \
            --max_features 64 \
            --batch_size 32 \
            --micro_batch_size 4 \
            --num_workers "$WORKERS" \
            --lora_qkv \
            --lr 1e-4 \
            --new_lr_mult 10.0 \
            --miss_prob 0.70 \
            --ccmm_extra_prob 0.15 \
            --ccmm_weight -1 \
            --log_every 100 \
            --save_every 1000 \
            --seed "$seed" \
            "$@"
    fi

    echo "=== [Eval Full 5-Regime] ${name} ==="
    $PYTHON scripts/eval_miss.py --ckpt "$final_ckpt" --task reg --suite full --n_estimators 4
    eval_asym_reg "$name" "$final_ckpt"
}

if [[ "$TARGET" == "all" || "$TARGET" == "m0" ]]; then
    run_arm "m0_lora_reg" 42 --no_nan_embed --no_hier_attn --no_ccmm
fi

if [[ "$TARGET" == "all" || "$TARGET" == "s43" ]]; then
    run_arm "m3_reg_s43" 43
fi

if [[ "$TARGET" == "all" || "$TARGET" == "s44" ]]; then
    run_arm "m3_reg_s44" 44
fi

echo "=== ALL REQUESTED TMLR ABLATIONS DONE ==="
echo "Download: results/runs/{m0_lora_reg,m3_reg_s43,m3_reg_s44}/"
