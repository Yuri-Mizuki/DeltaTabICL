#!/usr/bin/env bash
# =============================================================================
# TMLR P0 Controls Turnkey Cloud Runner (1x RTX 4090 24GB, ~12-13h total)
# =============================================================================
# Runs the 6 highest-leverage P0 reviewer controls (2x2 CCMM factorial + Full-FT + MCAR-only):
#   1. m1_qmask_reg     : M1 + 15% query extra mask (NO CCMM head), regression (~3h)
#   2. m1_qmask_clf     : M1 + 15% query extra mask (NO CCMM head), classification (~3h)
#   3. m1c_noqmask_reg  : M1 + CCMM head with extra=0 (NO query extra mask), regression (~3h)
#   4. m1c_noqmask_clf  : M1 + CCMM head with extra=0 (NO query extra mask), classification (~3h)
#   5. fullft_m1_reg    : Full 28M backbone fine-tuning (NO LoRA freeze), regression (~3.5h)
#   6. m1_mcar_only_reg : M1 trained on MCAR-only prior (4-family prior ablation), reg (~3h)
#
# Usage:
#   WORKERS=10 bash scripts/run_tmlr_p0_controls.sh all      # all 6 arms (~18h, ~35-40 RMB)
#   WORKERS=10 bash scripts/run_tmlr_p0_controls.sh reg_core # 4 reg arms only (~12h, ~25 RMB)
#   WORKERS=10 bash scripts/run_tmlr_p0_controls.sh qmask    # arms 1-2
#   WORKERS=10 bash scripts/run_tmlr_p0_controls.sh ccmm0    # arms 3-4
#   WORKERS=10 bash scripts/run_tmlr_p0_controls.sh fullft   # arm 5
#   WORKERS=10 bash scripts/run_tmlr_p0_controls.sh mcar     # arm 6
# =============================================================================

set -euo pipefail
TARGET="${1:-all}"
PYTHON="${PYTHON:-python}"
STEPS="${STEPS:-5000}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=42

CPU_CORES="$(nproc 2>/dev/null || echo 8)"
DEFAULT_WORKERS=$(( CPU_CORES > 4 ? CPU_CORES - 2 : 2 ))
if [ "$DEFAULT_WORKERS" -gt 12 ]; then DEFAULT_WORKERS=12; fi
WORKERS="${WORKERS:-$DEFAULT_WORKERS}"
echo "=== [Env] nproc=${CPU_CORES}, DataLoader WORKERS=${WORKERS} ==="

cd "$(dirname "$0")/.."

eval_asym_and_repshift() {
    local name="$1"
    local task="$2"
    local ckpt="$3"
    echo "=== [Eval Asym Shift + TF_row RepShift ${task}] ${name} ==="
    $PYTHON -c "
import json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
sys.path.insert(0, '.')
sys.path.insert(0, 'scripts')
from eval_stress_probe import build_inferencer, inject_stress, multiclass_brier
from eval_ccmm_rep_shift import extract_query_row_repr
from deltatabicl.eval_data import load_pickle_compat, resolve_repo_path
from probe_missingness import _pos_idx

task = '${task}'
man = json.loads(Path('results/benchmark_cache/suite_manifest.json').read_text(encoding='utf-8'))
items = load_pickle_compat(resolve_repo_path(man['clf_path' if task == 'clf' else 'reg_path']))

# 1. asym_test_mcar_50 predictive eval (E=4)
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
del inf
torch.cuda.empty_cache()

# 2. TF_row representation shift (E=1)
inf1 = build_inferencer(task, '${ckpt}', device='cuda', n_estimators=1)
rep_per = []
for idx_ds, it in enumerate(items):
    X_raw = it.X if hasattr(it, 'X') else it['X']
    y_raw = it.y if hasattr(it, 'y') else it['y']
    nm = it.name if hasattr(it, 'name') else it['name']
    X_m = inject_stress(X_raw, 'mcar_50', seed=42 + idx_ds * 17)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42) if task == 'clf' else KFold(n_splits=5, shuffle=True, random_state=42)
    splits = splitter.split(np.zeros(len(y_raw)), y_raw) if task == 'clf' else splitter.split(np.zeros(len(y_raw)))
    cos_ds, rel_l2s = [], []
    for tr, te in splits:
        R_c = extract_query_row_repr(inf1, _pos_idx(X_raw, tr), y_raw[tr], _pos_idx(X_raw, te))
        R_m = extract_query_row_repr(inf1, _pos_idx(X_raw, tr), y_raw[tr], _pos_idx(X_m, te))
        cos_ds.append((1.0 - F.cosine_similarity(R_c, R_m, dim=-1)).mean().item())
        rel_l2s.append(((R_m - R_c).norm(dim=-1) / R_c.norm(dim=-1).clamp_min(1e-8)).mean().item())
    rep_per.append({'name': nm, 'cos_dist': float(np.mean(cos_ds)), 'rel_l2': float(np.mean(rel_l2s))})
rep_out = {
    'name': '${name}',
    'mean_cos_dist': float(np.mean([p['cos_dist'] for p in rep_per])),
    'mean_rel_l2': float(np.mean([p['rel_l2'] for p in rep_per])),
    'per_dataset': rep_per,
}
print('[REP_SHIFT %s] ${name}: cos_dist=%.4f rel_l2=%.4f' % (task.upper(), rep_out['mean_cos_dist'], rep_out['mean_rel_l2']), flush=True)
Path('results/runs/${name}/eval_step-05000_repshift.json').write_text(json.dumps(rep_out, indent=2), encoding='utf-8')
"
}

run_arm() {
    local name="$1"
    local task="$2"
    shift 2
    local final_ckpt="results/runs/${name}/step-$(printf '%05d' "$STEPS").pt"
    if [ -f "$final_ckpt" ]; then
        echo "=== [Skip Train] ${name} ==="
    else
        echo "=== [Train] ${name} (task=${task}, extra_args=$*) ==="
        $PYTHON scripts/train_post.py \
            --name "$name" --task "$task" --steps "$STEPS" \
            --seq_len 1024 --max_features 64 \
            --batch_size 32 --micro_batch_size 4 --num_workers "$WORKERS" \
            --miss_prob 0.70 --log_every 100 --save_every 1000 --seed 42 \
            --no_hier_attn \
            "$@"
    fi
    echo "=== [Eval Full 5-Regime] ${name} ==="
    $PYTHON scripts/eval_miss.py --ckpt "$final_ckpt" --task "$task" --suite full --n_estimators 4
    eval_asym_and_repshift "$name" "$task" "$final_ckpt"
}

# Arm 1 & 2: M1 + 15% query extra mask (NO CCMM)
if [[ "$TARGET" == "all" || "$TARGET" == "qmask" || "$TARGET" == "reg_core" ]]; then
    run_arm "m1_qmask_reg" "reg" --no_ccmm --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --ccmm_extra_prob 0.15 --force_query_extra_mask
fi
if [[ "$TARGET" == "all" || "$TARGET" == "qmask" ]]; then
    run_arm "m1_qmask_clf" "clf" --no_ccmm --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --ccmm_extra_prob 0.15 --force_query_extra_mask
fi

# Arm 3 & 4: M1 + CCMM head with ccmm_extra_prob=0.0 (completes exact 2x2 factorial!)
if [[ "$TARGET" == "all" || "$TARGET" == "ccmm0" || "$TARGET" == "reg_core" ]]; then
    run_arm "m1c_noqmask_reg" "reg" --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --ccmm_extra_prob 0.0 --ccmm_weight -1
fi
if [[ "$TARGET" == "all" || "$TARGET" == "ccmm0" ]]; then
    run_arm "m1c_noqmask_clf" "clf" --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --ccmm_extra_prob 0.0 --ccmm_weight -1
fi

# Arm 5: Full Fine-Tuning control (unfreeze entire 28M backbone, no LoRA, same NaN-entry + 4-family prior)
if [[ "$TARGET" == "all" || "$TARGET" == "fullft" || "$TARGET" == "reg_core" ]]; then
    run_arm "fullft_m1_reg" "reg" --no_ccmm --lora_rank 0 --unfreeze_backbone --lr 2e-5 --new_lr_mult 10.0
fi

# Arm 6: MCAR-only prior ablation (M1 trained only on MCAR instead of 4-family prior)
if [[ "$TARGET" == "all" || "$TARGET" == "mcar" || "$TARGET" == "reg_core" ]]; then
    run_arm "m1_mcar_only_reg" "reg" --no_ccmm --lora_qkv --lr 1e-4 --new_lr_mult 10.0 --mcar_only
fi

# Pack all new results for easy download
tar -czf tmlr_p0_results.tar.gz \
    results/runs/m1_qmask_reg \
    results/runs/m1_qmask_clf \
    results/runs/m1c_noqmask_reg \
    results/runs/m1c_noqmask_clf \
    results/runs/fullft_m1_reg \
    results/runs/m1_mcar_only_reg \
    2>/dev/null || true

echo "=== ALL TMLR P0 CONTROLS DONE -> tmlr_p0_results.tar.gz ==="
