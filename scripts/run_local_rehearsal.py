"""Local RTX 4060 CRN Ablation Rehearsal Runner (~32 min total, $0 cost).

Runs 4 strictly-paired 500-step arms with the upgraded broad `mask_censoring` prior:
  1. reh_m1_clf : Block 1 only (Kumo NaN-aware + LoRA)
  2. reh_m2_clf : + Block 2 (Original 3-level Hierarchical Missingness-Aware Attention)
  3. reh_m3_clf : + Block 3 (LimiX-2 CCMM head)
  4. reh_m3_reg : Regression M3 (no Fourier) with upgraded broad `mask_censoring`
                  -> directly isolates whether broad censoring + no-Fourier fixes `mnar_censor_30`!

Automatically evaluates every arm on `eval_miss.py` and prints full comparison tables.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
PY = sys.executable
CLF_CACHE = ROOT / "results" / "prior_cache" / "clf_n1024_r512_c32.pt"
REG_CACHE = ROOT / "results" / "prior_cache" / "reg_n512_r512_c32.pt"


def run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(str(c) for c in cmd)}", flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    t0 = time.time()
    arms = [
        ("reh_m1_clf", "clf", CLF_CACHE, ["--no_hier_attn", "--no_ccmm"]),
        ("reh_m2_clf", "clf", CLF_CACHE, ["--no_ccmm"]),
        ("reh_m3_clf", "clf", CLF_CACHE, []),
        ("reh_m3_reg", "reg", REG_CACHE, []),
    ]

    for name, task, cache, extra in arms:
        ckpt = ROOT / "results" / "runs" / name / "step-00500.pt"
        if not ckpt.exists():
            run([
                PY, SCRIPTS_DIR / "train_post.py",
                "--name", name,
                "--task", task,
                "--prior_cache", cache,
                "--steps", "500",
                "--batch_size", "8",
                "--micro_batch_size", "2",
                "--lr", "1e-4",
                "--new_lr_mult", "10.0",
                "--miss_prob", "0.70",
                "--ccmm_extra_prob", "0.15",
                "--ccmm_weight", "-1",
                "--log_every", "100",
                "--save_every", "500",
                "--seed", "42",
                *extra,
            ])
        eval_json = ROOT / "results" / "runs" / name / "eval_step-00500.json"
        if not eval_json.exists():
            run([PY, SCRIPTS_DIR / "eval_miss.py", "--ckpt", ckpt, "--task", task, "--suite", "fast", "--n_estimators", "4"])

    print("\n================ LOCAL REHEARSAL SUMMARY ================", flush=True)
    run([PY, SCRIPTS_DIR / "compare_results.py", "--task", "clf", "--suite", "fast"])
    run([PY, SCRIPTS_DIR / "compare_results.py", "--task", "reg", "--suite", "fast"])
    print(f"\n[rehearsal] All 4 arms finished in {(time.time() - t0) / 60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
