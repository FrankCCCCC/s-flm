#!/usr/bin/env python
"""baselines_self_corr_finetune_sudoku -- does self-correction FINE-TUNING (every board on the bridge toward the
model's own argmax f_theta(z_0), the loss still each model's own loss against the data) improve trained DUO,
S-FLM+trunc+ada and EFLM+auto+trunc on Sudoku hard, as it did for HBFM (experiments/hbfm_self_corr_sudoku: sc 3e-4
cosine-10k 72.2 vs ctrl 55-60)?  Design: EXPERIMENT.md.

Cells: method x arm x LR x seed. Each starts from the 20k checkpoint of the same method's and seed's `ctrl` run of
../baselines_self_corr_pretrain_sudoku (its EMA weights, fresh AdamW, step 0: FINETUNE_PATH) and trains STEPS steps
on a cosine LR schedule (1000 warmup steps, decay to 1e-6 at STEPS). `ctrl` keeps the original loss (what more
training does by itself); `sc` puts every board on the self-correction bridge, `sc-g<gamma>` a share gamma of each
micro-batch (the rest on the data bridge). Each cell scores its SCORE_AT checkpoints with the pretrain experiment's
two samplers (e1, e2). Stage `few` (eval only, 2026-11-20) scores every cell's SCORE_AT checkpoints at FEW sampling
steps with both samplers (eval/step-<N>_e<i>_s<n>): does self-correction reach an accuracy in fewer sampling steps?

ORCHESTRATION ONLY -- calls scripts/{train,sample}/sudoku/<method>.sh. Idempotent: a cell whose last e2 result exists
or whose job is queued is skipped; a resubmitted OUTPUT_DIR resumes from checkpoints/last.ckpt.

Stage `psi` (eval only, 2026-12-19; setup.md Evaluations 3 / 4) scores every cell's SCORE_AT checkpoints with the
Psi-sampler on top of both samplers (e3 = e1 + Psi, e4 = e2 + Psi) at every PSI setting and sampling-step count
(eval/step-<N>_e<3|4>_<setting>[_s<n>]).

Usage:  python sweep.py --stage {1,gamma,few,psi} [--only SUBSTR] [--dry-run]
"""
import argparse
import glob
import os
import subprocess
import textwrap
import time

from simple_slurm import Slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROJECT = 'baselines_self_corr_finetune_sudoku'
LOGS = f'{REPO}/experiments/{PROJECT}/logs'
SFM_HOME = '/share/desa/nfs02/sc3379/sfm_home'
OUT = f'{SFM_HOME}/outputs/{PROJECT}'
BASE = f'{SFM_HOME}/outputs/baselines_self_corr_pretrain_sudoku'   # m-<method>_arm-ctrl_s-<seed>/checkpoints/*-20000.ckpt
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'
# Ampere only, like the pretrain experiment (the 2080 Ti runs other attention kernels). user 2026-12-19 (RePlaid,
# stage psi): the desa A6000s are kept for large models, any other free GPU of the cluster may be used: the 24 GB
# Ampere cards of the gpu partition (the earlier cells ran on desa's A5000 / A6000). That partition is preemptible: a
# requeued job resumes from its last checkpoint and skips the evals it has. yu-compute-01 cannot read
# /share/desa/nfs02: a job that lands there ends at once, without a log.
SBATCH = dict(partition='gpu', constraint='3090|a5000', exclude='yu-compute-01', gres='gpu:1', ntasks=1,
              cpus_per_task=1, mem='24G', requeue=True)

STEPS = 10000
SCORE_AT = (5000, 10000)
FEW = (4, 8, 16, 32, 64, 128)   # sampling steps of stage `few`
WARMUP = 1000
SEEDS = (1, 2, 3)
EFLM = 'RHO=5.0 TAU_MAX=0.25 SNR_CE=true FORWARD_TYPE=naive'
METHODS = {   # script stem, training knobs (LR comes from the cell), (e1, e2) sampler knobs
  'duo': ('duo', '', ('TEMPERATURE=1.0 NOISE_REMOVAL=greedy', 'TEMPERATURE=1e-3 NOISE_REMOVAL=greedy')),
  'sfm': ('sfm_truncated_adaptive', '', ('VELOCITY=exact TOPK_VELOCITY=-1', 'VELOCITY=exact TOPK_VELOCITY=1')),
  'eflm': ('eflm_rescale_auto', EFLM, (f'{EFLM} VELOCITY=exact TOPK_VELOCITY=-1', f'{EFLM} VELOCITY=exact TOPK_VELOCITY=1')),
  # user 2026-12-19: RePlaid, every parameter group at the fine-tune LR like the other models (pretrained with its
  # embeddings and schedule at 1e-2); e1 / e2 = its DDPM sampler with e_theta over the vocabulary / the argmax word
  'replaid': ('replaid', 'EMBED_LR=3e-4', ('TOPK_VELOCITY=-1', 'TOPK_VELOCITY=1')),
}
# Psi-sampler settings (setup.md Evaluations 3 / 4): eval-dir suffix -> sampler knobs. A constant kappa_t for every
# model; DUO also the paper's rescale schedule.
PSI = {f'k{k}': f'PSI_KAPPA={k}' for k in ('0.99', '0.95', '0.9', '0.8')}
PSI_DUO = {'eta0.05': 'PSI_ETA=0.05'}
GAMMA = {'sc': 1.0, 'sc-g0.9': 0.9, 'sc-g0.5': 0.5}   # arm -> share of each micro-batch on the self-correction bridge
STAGES = {
  # HBFM's best fine-tune recipe (3e-4, cosine ending at 10k) on all three baselines, against the same schedule with
  # the original loss
  '1': [(m, arm, '3e-4', s) for m in METHODS for arm in ('ctrl', 'sc') for s in SEEDS],
  # user 2026-11-18: soft mixing, the rest of each micro-batch stays on the data bridge as a supervised anchor
  # (Let It Go lambda_simple 0.1 ~ gamma 0.9; ProSeCo / SCOPE 1:1 = gamma 0.5)
  'gamma': [(m, arm, '3e-4', s) for m in METHODS for arm in ('sc-g0.9', 'sc-g0.5') for s in SEEDS],
}
STAGES['few'] = STAGES['1'] + STAGES['gamma']   # every cell
STAGES['psi'] = STAGES['few']


def sc_knobs(arm):
  if arm == 'ctrl':
    return ''
  return (f'SELF_CORRECTION=True SELF_CORRECTION_TARGET=argmax SELF_CORRECTION_GAMMA={GAMMA[arm]} '
          "SELF_CORRECTION_RAMP='[0,0]'")


def tag_of(method, arm, lr, seed):
  return f'm-{method}_arm-{arm}_lr-{lr}_s-{seed}'


def init_ckpt(method, seed):
  """The pretrain experiment's ctrl checkpoint at 20k, once written (older than 2 minutes); None before."""
  found = [p for p in glob.glob(f'{BASE}/m-{method}_arm-ctrl_s-{seed}/checkpoints/*-20000.ckpt')
           if time.time() - os.path.getmtime(p) > 120]
  assert len(found) <= 1, found
  return found[0] if found else None


def header(tag):
  return textwrap.dedent(f'''\
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline
    export HF_HOME={SFM_HOME}/hf_cache XDG_CACHE_HOME={SFM_HOME}/cache MPLCONFIGDIR={SFM_HOME}/cache/matplotlib
    export WANDB_CACHE_DIR={SFM_HOME}/cache/wandb WANDB_CONFIG_DIR={SFM_HOME}/cache/wandb
    export TMPDIR=/home/sc3379/tmp/bscf_${{SLURM_JOB_ID}}; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
    export PATH={SFM_HOME}/envs/sfm/bin:$PATH
    cd {REPO}
    echo "[$(date)] {tag} on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
    ''')


def eval_dir(step, i, n, psi=''):
  """psi: the Psi setting's suffix; Evaluations 3 / 4 are samplers 1 / 2 with it."""
  e = f'step-{step}_e{i + 2}_{psi}' if psi else f'step-{step}_e{i}'
  return e if n == 180 else f'{e}_s{n}'


def psi_settings(method):
  return {**PSI, **(PSI_DUO if method == 'duo' else {})}


def evals_text(method, tdir, steps, sampling, psi=('',)):
  """Both samplers on each checkpoint at each sampling-step count (and each Psi setting of `psi`), then DONE."""
  stem, _, evals = METHODS[method]
  text = ''
  for step in steps:
    for i, ev in enumerate(evals, 1):
      for p in psi:
        for n in sampling:
          e = eval_dir(step, i, n, p)
          text += textwrap.dedent(f'''\
            [ -f {tdir}/eval/{e}/results.json ] || {{ echo "[$(date)] EVAL {e}"; \\
              {ev} {psi_settings(method).get(p, '')} STEPS={n} SEED=1 DIFFICULTY=hard CACHE_DIR={CACHE} \\
              CKPT_PATH=$(ls {tdir}/checkpoints/*-{step}.ckpt) OUTPUT_DIR={tdir}/eval/{e} DEVICES=1 \\
              bash -c "$(cat scripts/sample/sudoku/{stem}.sh)" scripts/sample/sudoku/{stem}.sh; }}
            ''')
  return text + 'echo "[$(date)] DONE"\n'


def body(method, arm, lr, seed, tdir):
  stem, knobs, _ = METHODS[method]
  return header(tag_of(method, arm, lr, seed)) + textwrap.dedent(f'''\
    {knobs} {sc_knobs(arm)} LR={lr} LR_SCHED=cosine LR_WARMUP={WARMUP} MAX_STEPS={STEPS} CKPT_EVERY={SCORE_AT[0]} \\
        FINETUNE_PATH={init_ckpt(method, seed)} SEED={seed} DIFFICULTY=hard CACHE_DIR={CACHE} OUTPUT_DIR={tdir} \\
        DEVICES=1 PER_GPU_BS=128 bash -c "$(cat scripts/train/sudoku/{stem}.sh)" scripts/train/sudoku/{stem}.sh
    ''') + evals_text(method, tdir, SCORE_AT, (180,))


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
  for method, arm, lr, seed in STAGES[args.stage]:
    tag = tag_of(method, arm, lr, seed)
    few, psi = args.stage == 'few', args.stage == 'psi'
    name, tdir = f'{PROJECT}_{tag}' + '_few' * few + '_psi' * psi, f'{OUT}/{tag}'
    settings = tuple(psi_settings(method)) if psi else ('',)
    done = [f'{tdir}/eval/{eval_dir(step, i, n, p)}/results.json'
            for step in (SCORE_AT if few or psi else SCORE_AT[-1:]) for i in (1, 2) for p in settings
            for n in (FEW if few else FEW + (180,) if psi else (180,))]
    if args.only not in name or name in active or all(map(os.path.exists, done)):
      continue
    if few or psi:
      if not glob.glob(f'{tdir}/checkpoints/*-{SCORE_AT[-1]}.ckpt'):
        continue   # not trained yet
      text = header(tag) + evals_text(method, tdir, SCORE_AT, FEW + (180,) * psi, settings)
    elif init_ckpt(method, seed) is None:
      continue   # its init, the pretrain experiment's ctrl run, is not trained yet
    else:
      text = body(method, arm, lr, seed, tdir)
    n += 1
    if args.dry_run:
      print(f'  [dry] {name}\n{textwrap.indent(text, "      ")}')
      continue
    slurm = Slurm(job_name=name, time='2:00:00' if few else '12:00:00' if psi else '24:00:00',
                  output=f'{LOGS}/{name}_%j.log', **SBATCH)
    print(f'  submitted {name}: job {slurm.sbatch(text)}')
  print(f'stage {args.stage}: {n} jobs')


if __name__ == '__main__':
  main()
