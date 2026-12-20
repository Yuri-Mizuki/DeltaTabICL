#!/usr/bin/env bash
# =============================================================================
# TMLR Revision Part-2 Multi-Seed Runner (Linux RTX 4090 24GB)
# =============================================================================
# Completes full 3-seed coverage for ALL headline models in the abstract:
#   - m3_clf_s43, m3_clf_s44 : 3-seed mean +/- std for Classification M3 (incl. asym_test_mcar_50 AUC/LL/Brier)
#   - m1_reg_s43, m1_reg_s44 : 3-seed mean +/- std for Regression M1 (symmetric 4-regime Holm headline)
#
# Usage:
#   bash scripts/run_tmlr_seeds_part2.sh all      # All 4 arms (~18h on 1x 4090, ~36 RMB)
#   bash scripts/run_tmlr_seeds_part2.sh clf      # Only m3_clf s43/s44 (~9h, ~18 RMB)
#   bash scripts/run_tmlr_seeds_part2.sh m1       # Only m1_reg s43/s44 (~9h, ~18 RMB)
#   bash scripts/run_tmlr_seeds_part2.sh clf43    # Single arm (for multi-GPU parallel)
#   bash scripts/run_tmlr_seeds_part2.sh clf44
#   bash scripts/run_tmlr_seeds_part2.sh m1_43
#   bash scripts/run_tmlr_seeds_part2.sh m1_44
# =============================================================================

set -euo pipefail
TARGET="${1:-all}"
PYTHON="${PYTHON:-python}"
STEPS="${STEPS:-5000}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

CPU_CORES="$(nproc 2>/dev/null || echo 8)"
DEFAULT_WORKERS=$(( CPU_CORES > 4 ? CPU_CORES - 2 : 2 ))
if [ "$DEFAULT_WORKERS" -gt 10 ]; then DEFAULT_WORKERS=10; fi
WORKERS="${WORKERS:-$DEFAULT_WORKERS}"
echo "=== [Env] CPU_CORES=${CPU_CORES}, DataLoader WORKERS=${WORKERS} ==="

cd "$(dirname "$0")/.."

eval_asym_clf() {
    local name="$1"
    local ckpt="$2"
    echo "=== [Eval Asym Shift CLF] ${name} (asym_test_mcar_50, 25 TabArena) ==="
    $PYTHON -c "
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from eval_stress_probe import build_inferencer, inject_stress, multiclass_brier
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path
from probe_missingness import _pos_idx

man = json.loads(Path('results/benchmark_cache/suite_manifest.json').read_text(encoding='utf-8'))
clf_items = load_pickle_compat(resolve_repo_path(man['clf_path']))
inf = build_inferencer('clf', '${ckpt}', device='cuda', n_estimators=4)
per = []
for idx_ds, it in enumerate(clf_items):
    X_raw, y_raw = it.X, it.y
    X_m = inject_stress(X_raw, 'mcar_50', seed=42 + idx_ds * 17)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_c = len(np.unique(y_raw))
    aucs, lls, brs = [], [], []
    for tr_idx, te_idx in skf.split(np.zeros(len(y_raw)), y_raw):
        proba = inf.predict_proba(_pos_idx(X_raw, tr_idx), y_raw[tr_idx], _pos_idx(X_m, te_idx))
        proba = np.clip(np.asarray(proba[:, :n_c], dtype=np.float64), 1e-7, 1.0 - 1e-7)
        proba /= proba.sum(axis=1, keepdims=True)
        aucs.append(roc_auc_score(y_raw[te_idx], proba[:, 1]) if n_c == 2 else roc_auc_score(y_raw[te_idx], proba, multi_class='ovr', average='macro'))
        lls.append(log_loss(y_raw[te_idx], proba, labels=list(range(n_c))))
        brs.append(multiclass_brier(y_raw[te_idx], proba))
    per.append({'name': it.name, 'auc': float(np.nanmean(aucs)), 'logloss': float(np.nanmean(lls)), 'brier': float(np.nanmean(brs))})
out = {
    'name': '${name}',
    'ckpt': '${ckpt}',
    'mean_auc': float(np.mean([p['auc'] for p in per])),
    'mean_logloss': float(np.mean([p['logloss'] for p in per])),
    'mean_brier': float(np.mean([p['brier'] for p in per])),
    'per_dataset': per,
}
out_p = Path('results/runs/${name}/eval_step-05000_asym50.json')
out_p.write_text(json.dumps(out, indent=2), encoding='utf-8')
print(f'[ASYM_50 CLF] ${name}: AUC={out[\"mean_auc\"]:.4f} LL={out[\"mean_logloss\"]:.4f} Brier={out[\"mean_brier\"]:.4f} -> {out_p}', flush=True)
"
}

eval_asym_reg() {
    local name="$1"
    local ckpt="$2"
    echo "=== [Eval Asym Shift REG] ${name} (asym_test_mcar_50, 11 TabArena) ==="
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
print(f'[ASYM_50 REG] ${name}: mean_nrmse={out[\"mean_nrmse\"]:.4f} -> {out_p}', flush=True)
"
}

run_arm() {
    local name="$1"
    local task="$2"
    local seed="$3"
    shift 3
    local final_ckpt="results/runs/${name}/step-$(printf '%05d' "$STEPS").pt"
    if [ -f "$final_ckpt" ]; then
        echo "=== [Skip Train] ${name} already has ${final_ckpt} ==="
    else
        echo "=== [Train] ${name} (task=${task}, seed=${seed}, steps=${STEPS}) ==="
        $PYTHON scripts/train_post.py \
            --name "$name" \
            --task "$task" \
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
    $PYTHON scripts/eval_miss.py --ckpt "$final_ckpt" --task "$task" --suite full --n_estimators 4
    if [ "$task" = "clf" ]; then
        eval_asym_clf "$name" "$final_ckpt"
    else
        eval_asym_reg "$name" "$final_ckpt"
    fi
}

if [[ "$TARGET" == "all" || "$TARGET" == "clf" || "$TARGET" == "clf43" ]]; then
    run_arm "m3_clf_s43" "clf" 43
fi
if [[ "$TARGET" == "all" || "$TARGET" == "clf" || "$TARGET" == "clf44" ]]; then
    run_arm "m3_clf_s44" "clf" 44
fi
if [[ "$TARGET" == "all" || "$TARGET" == "m1" || "$TARGET" == "m1_43" ]]; then
    run_arm "m1_reg_s43" "reg" 43 --no_hier_attn --no_ccmm
fi
if [[ "$TARGET" == "all" || "$TARGET" == "m1" || "$TARGET" == "m1_44" ]]; then
    run_arm "m1_reg_s44" "reg" 44 --no_hier_attn --no_ccmm
fi

echo "=== ALL PART-2 MULTI-SEED RUNS DONE ==="
