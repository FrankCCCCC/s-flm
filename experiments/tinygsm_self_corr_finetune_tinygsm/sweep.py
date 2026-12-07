#!/usr/bin/env python
"""tinygsm_self_corr_finetune_tinygsm (setup.md): SFT (ctrl) vs self-correction (sc) fine-tuning of the released
TinyGSM checkpoints of DUO, S-FLM, MDLM and AR; pass@1 on the GSM8K test set.

Runs   m-<method>_d-<data>_a-<arm>_s-<seed>: 30k steps from the release, LR 1e-4, global batch 512
  data   all: TinyGSM / hard: the method's pass@5 = 0 subset (DUO and S-FLM only)
  arm    ctrl: original loss / sc_g-<gamma>_t-<tau>: self-correction (argmax target), share gamma, schedule sampling tau
Evals  <run>/eval/c-<step>/<sampler>_n-<sampling steps>/results.json at checkpoint steps 0 (the release, run
       m-<method>_init), 5k, 10k, 20k, 30k; samplers e1 / e2 of setup.md, DUO's with each evidence weight w

Orchestration only: one SLURM job per run (scripts/train/tinygsm/<stem>.sh) and one per (run, checkpoint, sampler)
looping over the sampling steps (scripts/sample/tinygsm/<stem>.sh). A job whose name is queued or whose outputs exist
is skipped; a resubmitted run resumes from its last.ckpt.

Usage (sfm env, login node):
  python sweep.py --stage train [--gpus 4] [--partition desa] [--dry-run]
  python sweep.py --stage eval [--dry-run]      # the checkpoints saved so far: rerun while training goes on
"""
import argparse
import glob
import os
import subprocess

import simple_slurm
from huggingface_hub import snapshot_download

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'tinygsm_self_corr_finetune_tinygsm'
OUT = f'{REPO}/outputs/{NAME}'
ENV = '/home/sc3379/anaconda3/envs/sfm'
RELEASE = '/share/desa/nfs02/sc3379/sfm_home/s-flm_release/tinygsm'   # HF jdeschena/s-flm tinygsm/
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'   # TinyGSM + GSM8K test caches (dataloader.py)
HARD = '/share/desa/nfs02/sc3379/sfm_home/self_corr_data_cache'   # HF FrankCCCCC/self_corr_data_cache
EXCLUDE = 'desa-compute-01,kuleshov-compute-03'   # 11 GB 2080 Ti; A5000s out of memory when every rank loads the release

SEEDS = (1, 2, 3)
GAMMAS = (1.0, 0.9, 0.5)
TAUS = (0.5, 0.8, 1.0)
MAX_STEPS = 30_000
CKPTS = (5_000, 10_000, 20_000, 30_000)   # evaluated checkpoints besides the release (step 0)
SAMPLING_STEPS = (4, 8, 16, 32, 64, 128, 180, 1024)
W = (0.0, 0.4, 0.45, 0.5, 1.0)   # DUO evidence weight: e1 sampler.last_step_evidence, e2 sampler.posterior_decode_weight

METHODS = {   # script stem, release checkpoint, {sampler: sample-script knobs}
  'duo': ('duo', 'duo.ckpt', {
    **{f'e1_w-{w}': f'TEMPERATURE=1.0 NOISE_REMOVAL=greedy LAST_STEP_EVIDENCE={w}' for w in W},
    **{f'e2_w-{w}': f'TEMPERATURE=1e-3 NOISE_REMOVAL=greedy POSTERIOR_DECODE={w != 0} POSTERIOR_DECODE_WEIGHT={w}'
       for w in W}}),
  'sfm': ('sfm_sphere_dit_truncated_adaptive_no_renorm', 'sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt',
          {'e1': 'VELOCITY=exact TOPK_VELOCITY=-1', 'e2': 'VELOCITY=exact TOPK_VELOCITY=1'}),
  'mdlm': ('mdlm', 'mdlm.ckpt',
           {'e1': 'TEMPERATURE=1.0 NOISE_REMOVAL=greedy', 'e2': 'TEMPERATURE=1e-3 NOISE_REMOVAL=greedy'}),
  'ar': ('ar', 'ar.ckpt', {'e1': 'TEMPERATURE=1.0', 'e2': 'TEMPERATURE=1e-3 GREEDY=True'}),
}
SC_METHODS = ('duo', 'sfm')   # the methods with sc arms and a hard subset
SC = ("SELF_CORRECTION=True SELF_CORRECTION_TARGET=argmax SELF_CORRECTION_GAMMA={} SELF_CORRECTION_RAMP='[0,0]' "
      'SELF_CORRECTION_TAU={}')

HEADER = f'''export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PATH={ENV}/bin:$PATH
export TMPDIR=/home/sc3379/tmp/{NAME}_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {REPO}
'''


def runs():
  """{run: (method, data, seed, training knobs)}"""
  out = {}
  for m in METHODS:
    arms = {'ctrl': ''}
    if m in SC_METHODS:
      arms.update({f'sc_g-{g}_t-{t}': SC.format(g, t) for g in GAMMAS for t in TAUS})
    for data in ('all', 'hard') if m in SC_METHODS else ('all',):
      for arm, knobs in arms.items():
        for seed in SEEDS:
          out[f'm-{m}_d-{data}_a-{arm}_s-{seed}'] = (m, data, seed, knobs)
  return out


def submit(job, body, gpus, args):
  if args.dry_run:
    return print(f'--- {job}\n{body}')
  slurm = simple_slurm.Slurm(job_name=job, partition=args.partition, exclude=EXCLUDE, gres=f'gpu:{gpus}', ntasks=1,
                             cpus_per_task=4 * gpus, mem=f'{40 * gpus}G', time='7-00:00:00',
                             output=f'{REPO}/experiments/{NAME}/logs/{job}_%j.log')
  print(job, slurm.sbatch(body, shell='/bin/bash', verbose=False))


def train(args, queued):
  if not args.dry_run:
    snapshot_download('FrankCCCCC/self_corr_data_cache', repo_type='dataset', local_dir=HARD)
  for run, (m, data, seed, knobs) in runs().items():
    job, out = f'{NAME}_{run}', f'{OUT}/{run}'
    if job in queued or glob.glob(f'{out}/checkpoints/*-{MAX_STEPS}.ckpt'):
      continue
    stem, init, _ = METHODS[m]
    cache = f'{HARD}/tinygsm_pretrained/hard_k5/{m}' if data == 'hard' else CACHE
    submit(job, HEADER + f'''python experiment.py {out} {NAME} {run}
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
BS=$(( MEM > 60000 ? 64 : MEM > 40000 ? 32 : 16 ))   # per-GPU batch; the global batch stays 512
{knobs} SEED={seed} LR=1e-4 MAX_STEPS={MAX_STEPS} CKPT_EVERY=5000 FINETUNE_PATH={RELEASE}/{init} DEVICES={args.gpus} \\
  PER_GPU_BS=$BS NUM_WORKERS=2 OUTPUT_DIR={out} CACHE_DIR={cache} bash scripts/train/tinygsm/{stem}.sh
''', args.gpus, args)


def evaluate(args, queued):
  cells = [(f'm-{m}_init', m, 0, f'{RELEASE}/{init}') for m, (_, init, _) in METHODS.items()]
  for run, (m, *_) in runs().items():
    for step in CKPTS:
      cells += [(run, m, step, ckpt) for ckpt in glob.glob(f'{OUT}/{run}/checkpoints/*-{step}.ckpt')]
  for run, m, step, ckpt in cells:
    stem, _, samplers = METHODS[m]
    steps = {'': ''} if m == 'ar' else {f'_n-{n}': f'STEPS={n} ' for n in SAMPLING_STEPS}   # AR: no sampling steps
    for sampler, knobs in samplers.items():
      job, cmds = f'{NAME}_{run}_c-{step}_{sampler}', ''
      for suffix, n in steps.items():
        ev = f'{OUT}/{run}/eval/c-{step}/{sampler}{suffix}'
        if not os.path.exists(f'{ev}/results.json'):
          cmds += (f'{knobs} {n}DEVICES=1 CKPT_PATH={ckpt} OUTPUT_DIR={ev} CACHE_DIR={CACHE} '
                   f'bash scripts/sample/tinygsm/{stem}.sh\n')
      if cmds and job not in queued:
        submit(job, HEADER + cmds, 1, args)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', choices=('train', 'eval'), required=True)
  ap.add_argument('--partition', default='desa')
  ap.add_argument('--gpus', type=int, default=4, choices=(1, 2, 4, 8), help='GPUs per training run')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(f'{REPO}/experiments/{NAME}/logs', exist_ok=True)
  queued = set(subprocess.run(['squeue', '--me', '-h', '-o', '%j'], capture_output=True, text=True).stdout.split())
  (train if args.stage == 'train' else evaluate)(args, queued)


if __name__ == '__main__':
  main()
