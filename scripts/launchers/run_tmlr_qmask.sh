#!/usr/bin/env bash
# =============================================================================
# TMLR Causal Control: M1 + 15% Query-Only Extra Masking (WITHOUT CCMM Head)
# =============================================================================
# Purpose: disentangle whether the large test-time missingness shift gain of
# M1+CCMM / M3 comes from:
#   (a) the 15% extra query-row masking (`ccmm_extra_prob=0.15`), or
#   (b) the CCMM masked feature reconstruction loss (`ccmm_head`).
#
#   m1_qmask_reg : LoRA + NaN-entry + 15% query extra mask (NO HierAttn, NO CCMM), reg
#   m1_qmask_clf : LoRA + NaN-entry + 15% query extra mask (NO HierAttn, NO CCMM), clf
#
# Hyperparameters are 100% identical to `scripts/run_tmlr_m1c.sh` (m1c_reg / m1c_clf).
#
# Usage:
#   WORKERS=12 bash scripts/run_tmlr_qmask.sh all   # both arms (~10h on 1x 4090)
#   WORKERS=12 bash scripts/run_tmlr_qmask.sh reg   # regression only (~5h)
#   WORKERS=12 bash scripts/run_tmlr_qmask.sh clf   # classification only (~5h)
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
    local final_ckpt="results/runs/${name}/step-$(printf '%05d' "$STEPS").pt"
    if [ -f "$final_ckpt" ]; then
        echo "=== [Skip Train] ${name} ==="
    else
        echo "=== [Train] ${name} (task=${task}, LoRA+NaN + 15% query extra mask, NO HierAttn, NO CCMM) ==="
        $PYTHON scripts/train_post.py \
            --name "$name" --task "$task" --steps "$STEPS" \
            --seq_len 1024 --max_features 64 \
            --batch_size 32 --micro_batch_size 4 --num_workers "$WORKERS" \
            --lora_qkv --lr 1e-4 --new_lr_mult 10.0 \
            --miss_prob 0.70 --ccmm_extra_prob 0.15 --force_query_extra_mask \
            --log_every 100 --save_every 1000 --seed 42 \
            --no_hier_attn --no_ccmm
    fi
    echo "=== [Eval Full 5-Regime] ${name} ==="
    $PYTHON scripts/eval_miss.py --ckpt "$final_ckpt" --task "$task" --suite full --n_estimators 4
    eval_asym_and_repshift "$name" "$task" "$final_ckpt"
}

if [[ "$TARGET" == "all" || "$TARGET" == "reg" ]]; then run_arm "m1_qmask_reg" "reg"; fi
if [[ "$TARGET" == "all" || "$TARGET" == "clf" ]]; then run_arm "m1_qmask_clf" "clf"; fi

echo "=== ALL M1+QMASK CAUSAL CONTROL RUNS DONE ==="
