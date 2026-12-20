import json
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

R = Path('D:/project/TabModelResearch/tabicl_miss_ccmm/results')


def J(p):
    return json.loads((R / p).read_text(encoding='utf-8'))


def w(a, b):
    try:
        return float(wilcoxon(a, b).pvalue)
    except Exception:
        return float('nan')


regs = ['clean', 'mcar_30', 'block_30', 'mnar_censor_30', 'mnar_informative_30']

b0r = J('eval_official_reg_full.json')['results']
reg = {k: J(f'runs/{d}/eval_step-05000_full.json')['results'] for k, d in
       [('M0', 'm0_lora_reg'), ('M1', 'm1_reg'), ('M2', 'm2_reg'), ('M1c', 'm1c_reg'), ('M3', 'm3_reg'), ('M4', 'm4_reg')]}
print('=== REGRESSION symmetric (nRMSE, lower better) ===')
d_m1c, d_m1, d_m3 = [], [], []
for r in regs:
    vals = {k: [p['nrmse'] for p in reg[k][r]['per_dataset']] for k in reg}
    bv = [p['nrmse'] for p in b0r[r]['per_dataset']]
    line = f'{r:20s} B0={np.mean(bv):.4f} | ' + ' | '.join(f'{k}={np.mean(v):.4f}' for k, v in vals.items())
    line += f' || M1c vs B0 p={w(vals["M1c"], bv):.4f}; M1c vs M1 p={w(vals["M1c"], vals["M1"]):.4f}; M1c vs M3 p={w(vals["M1c"], vals["M3"]):.4f}'
    print(line)
    if r != 'clean':
        d_m1c.append(np.mean(vals['M1c']) - np.mean(bv))
        d_m1.append(np.mean(vals['M1']) - np.mean(bv))
        d_m3.append(np.mean(vals['M3']) - np.mean(bv))
print(f'Avg miss delta vs B0: M1={np.mean(d_m1):+.4f}  M1c={np.mean(d_m1c):+.4f}  M3={np.mean(d_m3):+.4f}')

st = J('eval_stress_probe.json')
b0a = [p['nrmse'] for p in st['regression']['B0']['asym_test_mcar_50']['per_dataset']]
m1_a = [p['nrmse'] for p in st['regression']['M1']['asym_test_mcar_50']['per_dataset']]
m4_a = [p['nrmse'] for p in st['regression']['M4']['asym_test_mcar_50']['per_dataset']]
m1c_a = J('runs/m1c_reg/eval_step-05000_asym50.json')
v = [p['nrmse'] for p in m1c_a['per_dataset']]
print('\n=== REGRESSION asym_test_mcar_50 ===')
print(f'B0={np.mean(b0a):.4f} | M1={np.mean(m1_a):.4f} | M1c={m1c_a["mean_nrmse"]:.4f} '
      f'(vs B0 {m1c_a["mean_nrmse"] - np.mean(b0a):+.4f}, p={w(v, b0a):.4f}; vs M1 p={w(v, m1_a):.4f}; vs M4 p={w(v, m4_a):.4f}) '
      f'| M2=0.8499 | M3 3-seed=0.7471 | M4={np.mean(m4_a):.4f}')

b0c = J('eval_official_clf_full.json')['results']
clf = {k: J(f'runs/{d}/eval_step-05000_full.json')['results'] for k, d in
       [('M1', 'm1_clf'), ('M2', 'm2_clf'), ('M1c', 'm1c_clf'), ('M3', 'm3_clf'), ('M4', 'm4_clf')]}
print('\n=== CLASSIFICATION symmetric (AUC, higher better) ===')
for r in regs:
    vals = {k: [p['auc'] for p in clf[k][r]['per_dataset']] for k in clf}
    bv = [p['auc'] for p in b0c[r]['per_dataset']]
    line = f'{r:20s} B0={np.mean(bv):.4f} | ' + ' | '.join(f'{k}={np.mean(v):.4f}' for k, v in vals.items())
    line += f' || M1c vs B0 p={w(vals["M1c"], bv):.4f}; M1c vs M3 p={w(vals["M1c"], vals["M3"]):.4f}'
    print(line)

print('\n=== CLASSIFICATION asym_test_mcar_50 ===')
a = st['classification']
m1c_c = J('runs/m1c_clf/eval_step-05000_asym50.json')
for met in ['auc', 'logloss', 'brier']:
    bv = [p[met] for p in a['B0']['asym_test_mcar_50']['per_dataset']]
    v = [p[met] for p in m1c_c['per_dataset']]
    m3v = [p[met] for p in a['M3']['asym_test_mcar_50']['per_dataset']]
    m1v = [p[met] for p in a['M1']['asym_test_mcar_50']['per_dataset']]
    print(f'{met:8s}: B0={np.mean(bv):.4f} | M1={np.mean(m1v):.4f} | M1c={np.mean(v):.4f} '
          f'(vs B0 p={w(v, bv):.5f}; vs M3 p={w(v, m3v):.4f}) | M3 s42={np.mean(m3v):.4f}')
