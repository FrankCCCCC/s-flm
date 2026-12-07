#!/usr/bin/env python
"""Submit the SFT runs of setup.md to SLURM: one job per (method, seed), scripts/train/<TASK>/<method>.sh.

A job that is queued or whose last checkpoint exists is skipped; a resubmitted run resumes from its last.ckpt.
If the SmolLM data cache does not exist yet, the first job builds it and the others start 20 min after it starts.

Usage: python sweep.py --partition desa [--gpus 2] [--dry_run]
"""
import argparse
import glob
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'tinygsm_opencode_finetune'
TASK = 'code'
DATA = 'opencoder'
HELDOUT = 1_000   # OpenCoder problems held out of the SFT data (data=opencoder-heldout scores them)
INIT = '/share/desa/nfs02/sc3379/sfm_home/s-flm_release/tinygsm_sft_init'   # released ckpts, EMA + loop counters reset
METHODS = ('duo', 'sfm', 'mdlm', 'ar')
SEEDS = (1, 2, 3)
LR = '1e-4'
WARMUP = 2_500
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
BS=$(( MEM >= 70000 ? 64 : MEM >= 39000 ? 32 : 16 ))   # per-GPU batch at seq 512 (global batch 512)
LR={LR} WARMUP={WARMUP} SEED={seed} MAX_EPOCHS=-1 DEVICES={gpus} GLOBAL_BATCH=512 PER_GPU_BS=$BS SEQ_LEN=512 \\
INIT_CKPT={INIT}/{method}.ckpt OUTPUT_DIR={REPO}/outputs/{NAME}/{run} RUN_NAME={run} WANDB_GROUP={NAME} \\
bash -c "$(cat {script})" {script} data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M data.heldout_size={HELDOUT} \\
  ++trainer.max_steps={STEPS} ++callbacks.epochs.every_n_epochs=0 ++callbacks.epochs.every_n_train_steps={CKPT_EVERY} \\
  ++wandb.offline=false ++wandb.project={NAME}
'''


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--partition', default='desa')
  ap.add_argument('--gpus', type=int, default=2, choices=(1, 2, 4, 8), help='GPUs per job')
  ap.add_argument('--dry_run', action='store_true')
  a = ap.parse_args()
  missing = [f'{INIT}/{m}.ckpt' for m in METHODS if not os.path.exists(f'{INIT}/{m}.ckpt')]
  if missing and not a.dry_run:
    sys.exit(f'missing init checkpoints: {missing}')
  cache_ready = glob.glob(f'{REPO}/data_cache/{DATA}_*_heldout{HELDOUT}_bs512_*SmolLM-135M')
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
