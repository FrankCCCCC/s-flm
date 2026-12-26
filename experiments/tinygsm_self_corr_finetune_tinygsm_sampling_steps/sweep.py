#!/usr/bin/env python
"""tinygsm_self_corr_finetune_tinygsm_sampling_steps (EXPERIMENT.md): GSM8K test accuracy against the number of
sampling steps of 8 checkpoints of tinygsm_self_corr_finetune_tinygsm (CONFIGS), samplers e1 / e2, 3 seeds.

Most cells were evaluated on EPFL; their outputs are copied (by the user) to SRC with the checkpoints. This sweep
evaluates the missing cells on unicorn's `gpu` partition, one 1-GPU job per cell: those of a fine-tuned run once its
checkpoint is in SRC (but 180 sampling steps, which EPFL ran for every run: copied with the run), those of a release
(RELEASE, here) at once:
  S-FLM e1 (float64 velocity over the 49k words: ~20x slower on an RTX A6000 than an A100) on A100 / H100 / H200 /
  B200 from 128 sampling steps on, on any 48 GB GPU below; every other cell on any 48 GB GPU
Results: <SRC or OUT>/<run>/eval/c-<step>/<sampler>_n-<sampling steps>/results.json (OUT: this sweep's).

Usage (sfm env, login node or the tick job):
  python sweep.py [--dry-run]          # submits the missing cells whose checkpoint is here; exit code 3 while a
                                       # cell of CONFIGS has no result (also the EPFL ones still being copied)
  python sweep.py --check [--dry-run]  # re-evaluates 2 EPFL cells here (OUT/check): does this checkout + GPU agree?
"""
import argparse
import glob
import json
import os
import subprocess

import simple_slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'tinygsm_self_corr_finetune_tinygsm_sampling_steps'
EXP = f'{REPO}/experiments/{NAME}'
OUT = f'{REPO}/outputs/{NAME}'
SRC = '/share/desa/nfs01/sc3379/workspace/research/sfm_output/tinygsm_self_corr_finetune_tinygsm'   # EPFL's runs
RELEASE = '/share/desa/nfs02/sc3379/sfm_home/s-flm_release/tinygsm'   # HF jdeschena/s-flm tinygsm/: step-0 checkpoints
ENV = '/home/sc3379/anaconda3/envs/sfm'
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'   # GSM8K test cache (dataloader.py)

SEEDS = (1, 2, 3)
STEP = 10_000   # fine-tuning steps of the evaluated checkpoints (0: the release, run m-<method>_init)
SAMPLING_STEPS = (4, 8, 16, 32, 64, 128, 180, 1024)
EPFL_ONLY = 180   # sampling steps that EPFL evaluated for every run
FP64 = 'a100|h100|h200|b200'   # GPUs with fast float64
ANY = 'a6000|6000ada|' + FP64   # 48 GB or more

METHODS = {   # script stem (scripts/sample/tinygsm), release checkpoint, {sampler: sample-script knobs}
  'duo': ('duo', 'duo.ckpt', {f'{e}_w-{w}': f'TEMPERATURE={t} NOISE_REMOVAL=greedy ' + (
    f'LAST_STEP_EVIDENCE={w}' if e == 'e1' else f'POSTERIOR_DECODE={w != 0} POSTERIOR_DECODE_WEIGHT={w}')
    for e, t in (('e1', '1.0'), ('e2', '1e-3')) for w in (0.0, 0.5)}),
  'sfm': ('sfm_sphere_dit_truncated_adaptive_no_renorm', 'sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt',
          {'e1': 'VELOCITY=exact TOPK_VELOCITY=-1', 'e2': 'VELOCITY=exact TOPK_VELOCITY=1'}),
}   # (tinygsm_self_corr_finetune_tinygsm's)
SC = {'duo': 'a-sc_g-1.0_t-0.5', 'sfm': 'a-sc_g-1.0_t-1.0'}   # self-correction: gamma 1.0, schedule sampling tau
                                                              # (user: the paper's, 0.5 DUO / 1.0 S-FLM)
CONFIGS = {   # (method, role): (runs, checkpoint step, {e1 / e2: sampler}); role = the line (color) in plot.py
  ('duo', 'init'): (['m-duo_init'], 0, {'e1': 'e1_w-0.0', 'e2': 'e2_w-0.0'}),
  ('duo', 'sft_full'): ([f'm-duo_d-all_a-ctrl_s-{s}' for s in SEEDS], STEP, {'e1': 'e1_w-0.0', 'e2': 'e2_w-0.0'}),
  ('duo', 'sft_hard'): ([f'm-duo_d-hard_a-ctrl_s-{s}' for s in SEEDS], STEP, {'e1': 'e1_w-0.0', 'e2': 'e2_w-0.0'}),
  ('duo', 'sc_hard'): ([f'm-duo_d-hard_{SC["duo"]}_s-{s}' for s in SEEDS], STEP, {'e1': 'e1_w-0.5', 'e2': 'e2_w-0.5'}),
  ('sfm', 'init'): (['m-sfm_init'], 0, {'e1': 'e1', 'e2': 'e2'}),
  ('sfm', 'sft_full'): ([f'm-sfm_d-all_a-ctrl_s-{s}' for s in SEEDS], STEP, {'e1': 'e1', 'e2': 'e2'}),
  ('sfm', 'sft_hard'): ([f'm-sfm_d-hard_a-ctrl_s-{s}' for s in SEEDS], STEP, {'e1': 'e1', 'e2': 'e2'}),
  ('sfm', 'sc_hard'): ([f'm-sfm_d-hard_{SC["sfm"]}_s-{s}' for s in SEEDS], STEP, {'e1': 'e1', 'e2': 'e2'}),
}
CHECK = [('sfm', 'm-sfm_d-hard_a-ctrl_s-1', 'e2', 180), ('sfm', 'm-sfm_d-hard_a-ctrl_s-1', 'e1', 16),   # stored:
         ('duo', 'm-duo_d-hard_a-ctrl_s-1', 'e2_w-0.0', 180), ('duo', 'm-duo_d-hard_a-ctrl_s-1', 'e2_w-0.0', 128)]
# 17.29 / 9.78 / 32.98 / 34.95 %; DUO: is the dip at 180 sampling steps (ran inside the training job) real?


def result(run, step, sampler, n):
  """results.json of a cell (EPFL's, else this sweep's: the S-FLM pre-trained cells exist in both, EPFL's match the
  SFT runs' and the paper's), or None"""
  for root in (SRC, OUT):
    p = f'{root}/{run}/eval/c-{step}/{sampler}_n-{n}/results.json'
    if os.path.exists(p):
      with open(p) as f:
        return json.load(f)
  return None


def copied(ckpt, m):
  """a checkpoint in SRC is completely copied: no rsync temp file of it, and at least the size of the release's (a
  fine-tuned one is a few KB larger; a second copy also writes partial files under the final name)"""
  d, f = os.path.split(ckpt)
  return not glob.glob(f'{d}/.{f}.*') and os.path.getsize(ckpt) >= os.path.getsize(f'{RELEASE}/{METHODS[m][1]}')


def cells():
  """every (method, run, step, sampler, sampling steps) of CONFIGS"""
  return [(m, run, step, samplers[e], n) for (m, _), (runs, step, samplers) in CONFIGS.items()
          for run in runs for e in samplers for n in SAMPLING_STEPS]


def submit(job, m, sampler, n, ckpt, ev, args):
  """one eval job; it skips itself if its results.json exists (a requeued job)"""
  stem, _, knobs = METHODS[m]
  body = f'''export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH={ENV}/bin:$PATH
export TMPDIR=/home/sc3379/tmp/tgss_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {REPO}
echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
ls {ckpt} > /dev/null || exit 1
[ -f {ev}/results.json ] || {knobs[sampler]} STEPS={n} DEVICES=1 CKPT_PATH={ckpt} OUTPUT_DIR={ev} CACHE_DIR={CACHE} \\
  bash scripts/sample/tinygsm/{stem}.sh
'''
  gpus = FP64 if m == 'sfm' and sampler == 'e1' and n >= 128 else ANY
  if args.dry_run:
    return print(f'--- {job} ({gpus})\n{body}')
  exclude = 'yu-compute-01' + (',snavely-compute-02' if gpus == FP64 else '')   # it has RTX A6000s beside its A100s
  slurm = simple_slurm.Slurm(job_name=job, partition='gpu', constraint=gpus, exclude=exclude, gres='gpu:1',
                             ntasks=1, cpus_per_task=4, mem='48G', time='12:00:00', requeue=True,
                             output=f'{EXP}/logs/{job}_%j.log')
  print(job, gpus, slurm.sbatch(body, shell='/bin/bash', verbose=False))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--check', action='store_true')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(f'{EXP}/logs', exist_ok=True)
  queued = set(subprocess.run(['squeue', '--me', '-h', '-o', '%j'], capture_output=True, text=True,
                              check=True).stdout.split())
  if args.check:
    for m, run, sampler, n in CHECK:
      job, ckpt = f'{NAME}_check_{run}_{sampler}_n-{n}', glob.glob(f'{SRC}/{run}/checkpoints/*-{STEP}.ckpt')[0]
      if job not in queued and not os.path.exists(f'{OUT}/check/{run}/{sampler}_n-{n}/results.json'):
        submit(job, m, sampler, n, ckpt, f'{OUT}/check/{run}/{sampler}_n-{n}', args)
    return
  missing = [c for c in cells() if result(*c[1:]) is None]
  for m, run, step, sampler, n in missing:
    job = f'{NAME}_{run}_c-{step}_{sampler}_n-{n}'
    ckpt = ([c for c in glob.glob(f'{SRC}/{run}/checkpoints/*-{step}.ckpt') if copied(c, m)] if step else
            [f'{RELEASE}/{METHODS[m][1]}'])
    if ckpt and job not in queued and (n != EPFL_ONLY or not step):
      submit(job, m, sampler, n, ckpt[0], f'{OUT}/{run}/eval/c-{step}/{sampler}_n-{n}', args)
  print(f'{len(missing)} of {len(cells())} cells without a result')
  raise SystemExit(3 if missing else 0)


if __name__ == '__main__':
  main()
