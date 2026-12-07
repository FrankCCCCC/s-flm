#!/usr/bin/env python
"""Submit the SFT runs of setup.md to SLURM: one job per (method, seed), scripts/train/<TASK>/<method>.sh.

A job that is queued or whose last checkpoint exists is skipped; a resubmitted run resumes from its last.ckpt.
If the data cache does not exist yet, the first job builds it and the others start 20 min after it starts.

Usage: python sweep.py --partition desa [--gpus 2] [--dry_run]
"""
import argparse
import glob
import os
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'owt_opencode_finetune'
TASK = 'code'
HELDOUT = 1_000   # OpenCoder problems held out of the SFT data (data=opencoder-heldout scores them)
METHODS = ('duo', 'sfm', 'mdlm', 'ar')
SEEDS = (1, 2, 3)
LR = '3e-3'
STEPS = 30_000
CKPT_EVERY = 5_000
EXCLUDE = 'desa-compute-01,kuleshov-compute-03'


def body(method, seed, run, gpus):
  script = f'scripts/train/{TASK}/{method}.sh'
  return f'''#!/bin/bash
set -e
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash
export PATH=/home/sc3379/anaconda3/envs/sfm/bin:$PATH NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export TMPDIR=/home/sc3379/tmp/{NAME}_$SLURM_JOB_ID; mkdir -p $TMPDIR
cd {REPO}
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BS=$(( MEM >= 70000 ? 32 : MEM >= 39000 ? 16 : 8 ))   # per-GPU batch at seq 1024 (global batch 256)
LR={LR} SEED={seed} MAX_EPOCHS=-1 DEVICES={gpus} PER_GPU_BS=$BS OUTPUT_DIR={REPO}/outputs/{NAME}/{run} \\
RUN_NAME={run} WANDB_GROUP={NAME} bash -c "$(cat {script})" {script} data.heldout_size={HELDOUT} \\
  ++trainer.max_steps={STEPS} ++callbacks.epochs.every_n_epochs=0 ++callbacks.epochs.every_n_train_steps={CKPT_EVERY} \\
  ++wandb.offline=false ++wandb.project={NAME}
'''


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--partition', default='desa')
  ap.add_argument('--gpus', type=int, default=2, choices=(1, 2, 4, 8), help='GPUs per job')
  ap.add_argument('--dry_run', action='store_true')
  a = ap.parse_args()
  cache_ready = glob.glob(f'{REPO}/data_cache/opencoder_*_heldout{HELDOUT}_bs1024_*gpt2')
  queued = set(subprocess.run(['squeue', '--me', '-h', '-o', '%j'], capture_output=True, text=True).stdout.split())
  os.makedirs(f'{REPO}/experiments/{NAME}/logs', exist_ok=True)
  first = None
  for method in METHODS:
    for seed in SEEDS:
      run = f'{method}_seed{seed}'
      job = f'{NAME}_{run}'
      if job in queued or glob.glob(f'{REPO}/outputs/{NAME}/{run}/checkpoints/*_step{STEPS}_*.ckpt'):
        print('skip', job)
        continue
      cmd = ['sbatch', '--parsable', f'--job-name={job}', f'--partition={a.partition}', f'--gres=gpu:{a.gpus}',
             f'--cpus-per-task={5 * a.gpus}', '--mem=96G', f'--exclude={EXCLUDE}',
             f'--output={REPO}/experiments/{NAME}/logs/{job}_%j.log']
      if first and not cache_ready:
        cmd.append(f'--dependency=after:{first}+20')
      if a.dry_run:
        print(' '.join(cmd) + '\n' + body(method, seed, run, a.gpus))
        first = first or '<first job id>'
        continue
      r = subprocess.run(cmd, input=body(method, seed, run, a.gpus), capture_output=True, text=True)
      print(job, r.stdout.strip(), r.stderr.strip())
      first = first or r.stdout.strip().split(';')[0]


if __name__ == '__main__':
  main()
