#!/usr/bin/env python
"""baselines_self_corr_pretrain_sudoku -- does self-correction pretraining (gamma_t = 0 up to tau, then every board
on the bridge toward the model's own argmax f_theta(z_0)) beat each model's original loss for DUO (NELBO),
S-FLM+trunc+ada (CE) and EFLM+auto+trunc (SNR-weighted CE) on Sudoku hard?  Spec: setup.md, design: EXPERIMENT.md.

Cells: method x arm x seed. `ctrl` trains 20k steps from scratch with the original loss and keeps a full checkpoint
every 5k; `cut{tau}` is ctrl of the same seed up to tau (its checkpoint copied to last.ckpt, never linked: the run
overwrites it), then trains steps tau..20k with SELF_CORRECTION_GAMMA 1, RAMP [tau, tau]; `cut{tau}-g{gamma}` keeps
only a share gamma of each micro-batch on the self-correction bridge after tau (the rest on the data bridge), at each
method's best gamma-1 switch (BEST_TAU). Each cell scores its 20k
checkpoint twice (EVALS): e1 = exact velocity over the whole vocabulary / DUO at T 1; e2 = top-1 velocity / DUO at
T 1e-3; greedy last step everywhere. Stage `few` (eval only, 2026-11-20) scores every cell's 20k checkpoint at FEW
sampling steps with both samplers (eval/e<i>_s<n>): does self-correction reach an accuracy in fewer sampling steps?

GPUs: desa Ampere (A5000 / A6000), 128 x 2 accumulation as in the spec; the 2080 Ti (Turing) is excluded so every
cell runs the same attention kernels (experiments/sudoku_reproduce: 2080 Ti cells scored differently).

ORCHESTRATION ONLY -- calls scripts/{train,sample}/sudoku/<method>.sh. Idempotent: a cell whose e2 result exists or
whose job is queued is skipped; a cut cell whose ctrl checkpoint at tau does not exist yet is skipped (rerun later);
a resubmitted OUTPUT_DIR resumes from checkpoints/last.ckpt.

Usage:  python sweep.py --stage {ctrl,cut,cut-opt,cut12500,gamma,few} [--only SUBSTR] [--dry-run]
"""
import argparse
import glob
import os
import subprocess
import textwrap
import time

from simple_slurm import Slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROJECT = 'baselines_self_corr_pretrain_sudoku'
LOGS = f'{REPO}/experiments/{PROJECT}/logs'
SFM_HOME = '/share/desa/nfs02/sc3379/sfm_home'   # env + HF cache
OUT = f'{SFM_HOME}/outputs/{PROJECT}'
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'
# user 2026-12-19 (RePlaid): the desa A6000s are kept for large models, any other free GPU of the cluster may be
# used: the 24 GB Ampere cards of the gpu partition (the other cells ran on desa's A5000 / A6000). That partition is
# preemptible: a requeued job resumes from its last checkpoint. yu-compute-01 cannot read
# /share/desa/nfs02: a job that lands there ends at once, without a log.
SBATCH = dict(partition='gpu', constraint='3090|a5000', exclude='yu-compute-01', gres='gpu:1', ntasks=1,
              cpus_per_task=1, mem='24G', requeue=True)

MAX_STEPS = 20000
FEW = (4, 8, 16, 32, 64, 128)   # sampling steps of stage `few`
SEEDS = (1, 2, 3)
EFLM = 'RHO=5.0 TAU_MAX=0.25 SNR_CE=true FORWARD_TYPE=naive'   # experiments/eflm_rescale_auto_sudoku best (51.1 +- 3.5)
METHODS = {   # script stem, training knobs, (e1, e2) sampler knobs
  'duo': ('duo', '', ('TEMPERATURE=1.0 NOISE_REMOVAL=greedy', 'TEMPERATURE=1e-3 NOISE_REMOVAL=greedy')),
  'sfm': ('sfm_truncated_adaptive', 'LR=3e-4', ('VELOCITY=exact TOPK_VELOCITY=-1', 'VELOCITY=exact TOPK_VELOCITY=1')),
  'eflm': ('eflm_rescale_auto', f'{EFLM} LR=1e-3',
           (f'{EFLM} VELOCITY=exact TOPK_VELOCITY=-1', f'{EFLM} VELOCITY=exact TOPK_VELOCITY=1')),
  # user 2026-12-19: RePlaid at the paper's defaults (NELBO, learned schedule, embeddings / schedule at LR 1e-2), no
  # self-conditioning; e1 / e2 = its DDPM sampler with e_theta over the vocabulary / the argmax word
  'replaid': ('replaid', '', ('TOPK_VELOCITY=-1', 'TOPK_VELOCITY=1')),
}
CKPT_EVERY = 5000   # ctrl's checkpoint grid: a cut cell forks ctrl at the last multiple <= tau
ALL = tuple(METHODS)
BEST_TAU = {'sfm': 10000, 'duo': 12500, 'eflm': 15000}   # each method's best switch at gamma 1 (RESULTS.md)
# stage -> [(arm, tau, gamma after tau, methods)]
STAGES = {'ctrl': [('ctrl', None, None, ALL)], 'cut': [('cut10000', 10000, 1.0, ALL)],
          'cut-opt': [('cut5000', 5000, 1.0, ALL), ('cut15000', 15000, 1.0, ALL)],
          'cut12500': [('cut12500', 12500, 1.0, ALL)],   # user 2026-11-17: forks ctrl's 10k checkpoint, 2.5k more steps of the original loss
          # user 2026-11-18: soft mixing after the switch, the rest of each micro-batch stays on the data bridge as a
          # supervised anchor (Let It Go lambda_simple 0.1 ~ gamma 0.9; ProSeCo / SCOPE 1:1 = gamma 0.5)
          'gamma': [(f'cut{tau}-g{g}', tau, g, (m,)) for m, tau in BEST_TAU.items() for g in (0.9, 0.5)]}
STAGES['few'] = [cell for cells in STAGES.values() for cell in cells]   # every cell, ctrl first


def tag_of(method, arm, seed):
  return f'm-{method}_arm-{arm}_s-{seed}'


def fork_ckpt(method, seed, tau):
  """ctrl's checkpoint of this seed at the last multiple of CKPT_EVERY <= tau, once written (older than 2 minutes);
  None before."""
  fork = tau // CKPT_EVERY * CKPT_EVERY
  found = [p for p in glob.glob(f'{OUT}/{tag_of(method, "ctrl", seed)}/checkpoints/[0-9]*-{fork}.ckpt')
           if time.time() - os.path.getmtime(p) > 120]
  assert len(found) <= 1, found
  return found[0] if found else None


def header(tag):
  return textwrap.dedent(f'''\
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline
    export HF_HOME={SFM_HOME}/hf_cache XDG_CACHE_HOME={SFM_HOME}/cache MPLCONFIGDIR={SFM_HOME}/cache/matplotlib
    export WANDB_CACHE_DIR={SFM_HOME}/cache/wandb WANDB_CONFIG_DIR={SFM_HOME}/cache/wandb
    export TMPDIR=/home/sc3379/tmp/bscs_${{SLURM_JOB_ID}}; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
    export PATH={SFM_HOME}/envs/sfm/bin:$PATH
    cd {REPO}
    echo "[$(date)] {tag} on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
    ''')


def eval_dir(i, n):
  return f'e{i}' if n == 180 else f'e{i}_s{n}'


def evals_text(method, tdir, sampling):
  """Both samplers on the 20k checkpoint at each sampling-step count, then DONE."""
  stem, _, evals = METHODS[method]
  text = f'ckpt=$(ls {tdir}/checkpoints/*-{MAX_STEPS}.ckpt)\n'
  for i, ev in enumerate(evals, 1):
    for n in sampling:
      e = eval_dir(i, n)
      text += textwrap.dedent(f'''\
        [ -f {tdir}/eval/{e}/results.json ] || {{ echo "[$(date)] EVAL {e}"; \\
          {ev} STEPS={n} SEED=1 DIFFICULTY=hard CACHE_DIR={CACHE} CKPT_PATH=$ckpt OUTPUT_DIR={tdir}/eval/{e} DEVICES=1 \\
          bash -c "$(cat scripts/sample/sudoku/{stem}.sh)" scripts/sample/sudoku/{stem}.sh; }}
        ''')
  return text + f'echo "[$(date)] DONE"\n'


def body(method, arm, tau, gamma, seed, tdir):
  stem, knobs, _ = METHODS[method]
  sc = '' if tau is None else (f'SELF_CORRECTION=True SELF_CORRECTION_TARGET=argmax SELF_CORRECTION_GAMMA={gamma} '
                               f"SELF_CORRECTION_RAMP='[{tau},{tau}]' ")
  fork = '' if tau is None else (f'[ -f {tdir}/checkpoints/last.ckpt ] || '
                                 f'cp {fork_ckpt(method, seed, tau)} {tdir}/checkpoints/last.ckpt\n')
  return header(tag_of(method, arm, seed)) + f'mkdir -p {tdir}/checkpoints\n' + fork + textwrap.dedent(f'''\
    {knobs} {sc}SEED={seed} DIFFICULTY=hard CACHE_DIR={CACHE} OUTPUT_DIR={tdir} DEVICES=1 PER_GPU_BS=128 \\
        bash -c "$(cat scripts/train/sudoku/{stem}.sh)" scripts/train/sudoku/{stem}.sh
    ''') + evals_text(method, tdir, (180,))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', required=True, choices=list(STAGES))
  ap.add_argument('--only', default='', help='substring filter on the job name')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(LOGS, exist_ok=True)
  active = set(subprocess.run(['squeue', '-h', '-u', 'sc3379', '-o', '%j'], capture_output=True,
                              text=True).stdout.split())
  n = 0
  for arm, tau, gamma, methods in STAGES[args.stage]:
    for method in methods:
      for seed in SEEDS:
        tag = tag_of(method, arm, seed)
        few = args.stage == 'few'
        name, tdir = f'{PROJECT}_{tag}' + '_few' * few, f'{OUT}/{tag}'
        done = [f'{tdir}/eval/{eval_dir(i, n)}/results.json' for i in (1, 2) for n in (FEW if few else (180,))]
        if (args.only not in name or name in active or all(map(os.path.exists, done))
            or (few and not glob.glob(f'{tdir}/checkpoints/*-{MAX_STEPS}.ckpt'))   # not trained yet
            or (tau is not None and not os.path.exists(f'{tdir}/checkpoints/last.ckpt')
                and fork_ckpt(method, seed, tau) is None)):
          continue
        text = header(tag) + evals_text(method, tdir, FEW) if few else body(method, arm, tau, gamma, seed, tdir)
        n += 1
        if args.dry_run:
          print(f'  [dry] {name}\n{textwrap.indent(text, "      ")}')
          continue
        slurm = Slurm(job_name=name, time='2:00:00' if few else '24:00:00', output=f'{LOGS}/{name}_%j.log', **SBATCH)
        print(f'  submitted {name}: job {slurm.sbatch(text)}')
  print(f'stage {args.stage}: {n} jobs')


if __name__ == '__main__':
  main()
