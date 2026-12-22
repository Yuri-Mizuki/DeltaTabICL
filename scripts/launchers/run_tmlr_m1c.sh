#!/usr/bin/env bash
# =============================================================================
# TMLR Revision Part-3: M1+CCMM ablation (CCMM WITHOUT HierAttn)
# =============================================================================
# Purpose: turn the cumulative ablation (M1 -> M2 -> M3) into a separable one.
#   m1c_reg : LoRA + NaN-entry + CCMM (no HierAttn), regression
#   m1c_clf : LoRA + NaN-entry + CCMM (no HierAttn), classification
# Each arm: 5,000-step FP32 training, full 5-regime eval, asym_test_mcar_50 eval.
#
# Usage (WORKERS must be set manually if nproc is misreported inside the container):
#   WORKERS=12 bash scripts/run_tmlr_m1c.sh all     # both arms (~10h on 1x 4090)
#   WORKERS=12 bash scripts/run_tmlr_m1c.sh reg     # regression only
#   WORKERS=12 bash scripts/run_tmlr_m1c.sh clf     # classification only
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
if [ "$DEFAULT_WORKERS" -gt 12 ]; then DEFAULT_WORKERS=12; fi
WORKERS="${WORKERS:-$DEFAULT_WORKERS}"
echo "=== [Env] nproc=${CPU_CORES}, DataLoader WORKERS=${WORKERS} (set WORKERS=12 manually if nproc says 1) ==="

cd "$(dirname "$0")/.."

eval_asym() {
    local name="$1"
    local task="$2"
    local ckpt="$3"
    echo "=== [Eval Asym Shift ${task}] ${name} ==="
    $PYTHON -c "
import json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from eval_stress_probe import build_inferencer, inject_stress, multiclass_brier
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path
from probe_missingness import _pos_idx

task = '${task}'
man = json.loads(Path('results/benchmark_cache/suite_manifest.json').read_text(encoding='utf-8'))
items = load_pickle_compat(resolve_repo_path(man['clf_path' if task == 'clf' else 'reg_path']))
inf = build_inferencer(task, '${ckpt}', device='cuda', n_estimators=4)
per = []
for idx_ds, it in enumerate(items):
    X_raw = it.X if hasattr(it, 'X') else it['X']
    y_raw = it.y if hasattr(it, 'y') else it['y']
    nm = it.name if hasattr(it, 'name') else it['name']
    X_m = inject_stress(X_raw, 'mcar_50', seed=42 + idx_ds * 17)
    if task == 'clf':
        n_c = len(np.unique(y_raw))
        aucs, lls, brs = [], [], []
        for tr, te in StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y_raw)), y_raw):
            p = inf.predict_proba(_pos_idx(X_raw, tr), y_raw[tr], _pos_idx(X_m, te))
            p = np.clip(np.asarray(p[:, :n_c], dtype=np.float64), 1e-7, 1 - 1e-7)
            p /= p.sum(axis=1, keepdims=True)
            aucs.append(roc_auc_score(y_raw[te], p[:, 1]) if n_c == 2 else roc_auc_score(y_raw[te], p, multi_class='ovr', average='macro'))
            lls.append(log_loss(y_raw[te], p, labels=list(range(n_c))))
            brs.append(multiclass_brier(y_raw[te], p))
        per.append({'name': nm, 'auc': float(np.nanmean(aucs)), 'logloss': float(np.nanmean(lls)), 'brier': float(np.nanmean(brs))})
    else:
        ns = []
        for tr, te in KFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y_raw))):
            pr = inf.predict(_pos_idx(X_raw, tr), y_raw[tr], _pos_idx(X_m, te))
            ns.append(float(np.sqrt(np.mean((pr - y_raw[te]) ** 2))) / (float(np.std(y_raw[te])) + 1e-12))
        per.append({'name': nm, 'nrmse': float(np.mean(ns))})
out = {'name': '${name}', 'per_dataset': per}
if task == 'clf':
    for k in ('auc', 'logloss', 'brier'):
        out['mean_' + k] = float(np.mean([p[k] for p in per]))
    print('[ASYM_50 CLF] ${name}:', {k: round(out['mean_' + k], 4) for k in ('auc', 'logloss', 'brier')}, flush=True)
else:
    out['mean_nrmse'] = float(np.mean([p['nrmse'] for p in per]))
    print('[ASYM_50 REG] ${name}: mean_nrmse=%.4f' % out['mean_nrmse'], flush=True)
Path('results/runs/${name}/eval_step-05000_asym50.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
"
}

run_arm() {
    local name="$1"
    local task="$2"
    local final_ckpt="results/runs/${name}/step-$(printf '%05d' "$STEPS").pt"
    if [ -f "$final_ckpt" ]; then
        echo "=== [Skip Train] ${name} ==="
    else
        echo "=== [Train] ${name} (task=${task}, LoRA+NaN+CCMM, NO HierAttn) ==="
        $PYTHON scripts/train_post.py \
            --name "$name" --task "$task" --steps "$STEPS" \
            --seq_len 1024 --max_features 64 \
            --batch_size 32 --micro_batch_size 4 --num_workers "$WORKERS" \
            --lora_qkv --lr 1e-4 --new_lr_mult 10.0 \
            --miss_prob 0.70 --ccmm_extra_prob 0.15 --ccmm_weight -1 \
            --log_every 100 --save_every 1000 --seed 42 \
            --no_hier_attn
    fi
    echo "=== [Eval Full 5-Regime] ${name} ==="
    $PYTHON scripts/eval_miss.py --ckpt "$final_ckpt" --task "$task" --suite full --n_estimators 4
    eval_asym "$name" "$task" "$final_ckpt"
}

if [[ "$TARGET" == "all" || "$TARGET" == "reg" ]]; then run_arm "m1c_reg" "reg"; fi
if [[ "$TARGET" == "all" || "$TARGET" == "clf" ]]; then run_arm "m1c_clf" "clf"; fi

echo "=== ALL M1+CCMM RUNS DONE ==="
