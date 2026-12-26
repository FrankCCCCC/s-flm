#!/usr/bin/env python
"""baselines_self_corr_scr_finetune_sudoku -- self-correction fine-tuning toward RANDOM wrong digits (`scr`: each blank
cell takes a wrong digit with probability `wrong rate`) against the original loss and the argmax target. Design:
EXPERIMENT.md.

Cells: method x gamma x wrong rate x seed. The recipe, init checkpoints, samplers and job header are those of
../baselines_self_corr_finetune_sudoku/sweep.py, imported, so that a cell differs from its `ctrl` / `sc` cells only in
the self-correction knobs. Stage `check` retrains the argmax cells of seed 1 of the three models that experiment
trained in November, with today's code: do the copied results still hold?

ORCHESTRATION ONLY. Idempotent: a cell whose last e2 result exists or whose job is queued is skipped; a resubmitted
OUTPUT_DIR resumes from checkpoints/last.ckpt.

Usage:  python sweep.py --stage {check,scr} [--only SUBSTR] [--dry-run]
"""
import argparse
import os
import subprocess
import sys
import textwrap

from simple_slurm import Slurm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'baselines_self_corr_finetune_sudoku'))
import sweep as ref  # noqa: E402

PROJECT = 'baselines_self_corr_scr_finetune_sudoku'
LOGS = f'{ref.REPO}/experiments/{PROJECT}/logs'
OUT = f'{ref.SFM_HOME}/outputs/{PROJECT}'
# GPU types and time limit as in ../baselines_self_corr_scwr_finetune_sudoku (the cells of 2026-12-22: 3090|a5000|a40, 24 h).
# kuleshov-compute-02: desa's A6000s are kept for large models; the other two cannot read /share/desa/nfs02
SBATCH = {**ref.SBATCH, 'constraint': '3090|a5000|a40|a6000|a5500|6000ada|l40s|a100|h100',
          'exclude': 'yu-compute-01,ellis-compute-02,kuleshov-compute-02'}

LR = '3e-4'
RATES = ('0.05', '0.10', '0.15', '0.20', '0.30', '0.40', '0.50',
         '0.60', '0.70', '0.80', '0.90', '1.0')   # second row: added by the user, 2026-12-24
GAMMAS = ('1.0', '0.9', '0.5')
STAGES = {   # (method, arm, seed); one seed of the whole grid before the next
  'check': [(m, 'sc', 1) for m in ('duo', 'sfm', 'eflm')],
  'scr': [(m, f'scr-g{g}-w{w}', s) for s in ref.SEEDS for g in GAMMAS for w in RATES for m in ref.METHODS],
}


def sc_knobs(arm):
  target, gamma, rate = 'argmax', '1.0', '0.15'   # `sc`; the argmax target does not read the rate
  if arm != 'sc':
    target, (gamma, rate) = 'random', (x[1:] for x in arm.split('-')[1:])
  return (f'SELF_CORRECTION=True SELF_CORRECTION_TARGET={target} SELF_CORRECTION_WRONG_RATE={rate} '
          f"SELF_CORRECTION_GAMMA={gamma} SELF_CORRECTION_RAMP='[0,0]'")


ref.sc_knobs = sc_knobs   # ref.body writes the job text with this experiment's arms


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', required=True, choices=list(STAGES))
  ap.add_argument('--only', default='', help='substring filter on the job name')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(LOGS, exist_ok=True)
  active = set(subprocess.run(['squeue', '-h', '-u', 'sc3379', '-o', '%j'], capture_output=True, text=True,
                              check=True).stdout.split())
  n = 0
  for method, arm, seed in STAGES[args.stage]:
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
  print(f'stage {args.stage}: {n} jobs')


if __name__ == '__main__':
  main()
