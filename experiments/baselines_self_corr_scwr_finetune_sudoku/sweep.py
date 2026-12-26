#!/usr/bin/env python
"""baselines_self_corr_scwr_finetune_sudoku -- self-correction fine-tuning toward random wrong digits on the cells the
model itself gets wrong (`scwr`: each blank cell where f_theta(z_0) is wrong takes a random wrong digit with
probability `wrong rate`) against the original loss, the argmax target and random wrong digits anywhere. Design:
EXPERIMENT.md.

Cells: method x gamma x wrong rate x seed. The recipe, init checkpoints, samplers and job header are those of
../baselines_self_corr_finetune_sudoku/sweep.py, imported, so that a cell differs from its `ctrl` / `sc` / `scr` cells
only in the self-correction knobs.

ORCHESTRATION ONLY. Idempotent: a cell whose last e2 result exists or whose job is queued is skipped; a resubmitted
OUTPUT_DIR resumes from checkpoints/last.ckpt.

Usage:  python sweep.py [--only SUBSTR] [--dry-run]
"""
import argparse
import os
import subprocess
import sys
import textwrap

from simple_slurm import Slurm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines_self_corr_finetune_sudoku'))
import sweep as ref  # noqa: E402

PROJECT = 'baselines_self_corr_scwr_finetune_sudoku'
LOGS = f'{ref.REPO}/experiments/{PROJECT}/logs'
OUT = f'{ref.SFM_HOME}/outputs/{PROJECT}'
# gpu only (it holds desa's nodes too): with `desa,gpu` the scheduler spends its 100 jobs per user on desa. A short time
# limit lets jobs backfill. kuleshov-compute-02: desa's A6000s are kept for large models; the other two cannot read /share/desa/nfs02
SBATCH = {**ref.SBATCH, 'partition': 'gpu', 'constraint': '3090|a5000|a40|a6000|a5500|6000ada|l40s|a100|h100',
          'exclude': 'yu-compute-01,ellis-compute-02,kuleshov-compute-02'}

LR = '3e-4'
RATES = ('0.20', '0.30', '0.50', '0.70', '1.0')
GAMMAS = ('1.0', '0.9', '0.5')
CELLS = [(m, f'scwr-g{g}-w{w}', s) for s in ref.SEEDS for g in GAMMAS for w in RATES for m in ref.METHODS]


def sc_knobs(arm):
  gamma, rate = (x[1:] for x in arm.split('-')[1:])
  return (f'SELF_CORRECTION=True SELF_CORRECTION_TARGET=wrong_random SELF_CORRECTION_WRONG_RATE={rate} '
          f"SELF_CORRECTION_GAMMA={gamma} SELF_CORRECTION_RAMP='[0,0]'")


ref.sc_knobs = sc_knobs   # ref.body writes the job text with this experiment's arms


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--only', default='', help='substring filter on the job name')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(LOGS, exist_ok=True)
  active = set(subprocess.run(['squeue', '-h', '-u', 'sc3379', '-o', '%j'], capture_output=True, text=True,
                              check=True).stdout.split())
  n = 0
  for method, arm, seed in CELLS:
    tag = ref.tag_of(method, arm, LR, seed)
    name, tdir = f'{PROJECT}_{tag}', f'{OUT}/{tag}'
    if (args.only not in name or name in active
        or os.path.exists(f'{tdir}/eval/{ref.eval_dir(ref.SCORE_AT[-1], 2, 180)}/results.json')):
      continue
    text = ref.body(method, arm, LR, seed, tdir)
    n += 1
    if args.dry_run:
      print(f'  [dry] {name}\n{textwrap.indent(text, "      ")}')
      continue
    slurm = Slurm(job_name=name, time='3:00:00', output=f'{LOGS}/{name}_%j.log', **SBATCH)
    print(f'  submitted {name}: job {slurm.sbatch(text)}')
  print(f'{n} jobs')


if __name__ == '__main__':
  main()
