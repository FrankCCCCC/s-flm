#!/usr/bin/env python
"""tinygsm_self_corr_finetune_opencode (setup.md): SFT (ctrl) vs self-correction (sc) fine-tuning of DUO and S-FLM,
starting from the TinyGSM release already fine-tuned on OpenCoder (experiments/tinygsm_opencode_finetune of the s-flm
checkout, seed 1, its latest converged checkpoint); pass@1 on HumanEval and the 1,000 held-out OpenCoder problems.

Runs   m-<method>_d-<data>_a-<arm>_s-<seed>: 30k steps from the init, LR 1e-4 after a 2.5k-step warmup, global batch 512
  data   all: OpenCoder (1,000 problems held out) / hard: the method's pass@5 = 0 subset
  arm    ctrl: original loss / sc_g-<gamma>_t-<tau>: self-correction (argmax target), share gamma, schedule sampling tau
Evals  <run>/eval/c-<step>/<sampler>_<humaneval|heldout>/results.json at checkpoint steps 0 (the init, run
       m-<method>_init), 5k, 10k, 20k, 30k;
       256 sampling steps; samplers e1 / e2 of setup.md, DUO's with each evidence weight w

Orchestration only: one SLURM job per run (scripts/train/code/<method>.sh) and one per run evaluating all its
checkpoints (scripts/sample/code/<method>.sh), which waits for the run's training job if that is queued. A job
whose name is queued or whose outputs exist is skipped; a resubmitted run resumes from its last.ckpt.

Usage (sfm env, login node):
  python sweep.py --stage train [--gpus 2] [--partition desa] [--dry-run]
  python sweep.py --stage eval [--dry-run]
"""
import argparse
import glob
import itertools
import os
import subprocess

import simple_slurm
from huggingface_hub import snapshot_download

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'tinygsm_self_corr_finetune_opencode'
OUT = f'{REPO}/outputs/{NAME}'
ENV = '/home/sc3379/anaconda3/envs/sfm'
SFT = '/share/desa/nfs02/sc3379/sfm_home/outputs/tinygsm_opencode_finetune'   # the SFT runs' checkpoints (backup)
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'   # caches of the SFT (dataloader.py)
HARD = '/share/desa/nfs02/sc3379/sfm_home/self_corr_data_cache'   # HF FrankCCCCC/self_corr_data_cache
HARD_DIR = 'tinygsm_pretrained/opencode_finetune/hard_k5'
# 11 GB 2080 Ti; training on the A6000s only: one per-GPU batch (32) for every run, since S-FLM's adaptive schedule
# refits once per micro-batch, so its accumulate_grad_batches would change the schedule on the 24 GB A5000s
EXCLUDE = {'train': 'desa-compute-01,kuleshov-compute-03', 'eval': 'desa-compute-01'}

# user 2026-12-14: only seed 1, the hard subset, ctrl and sc gamma 0.9 x tau {0.5, 0.8} (setup.md: seeds {1, 2, 3},
# all + hard, gamma {1.0, 0.9} x tau {0.5, 0.8, 1.0})
SEEDS = (1,)
DATA = ('hard',)
GAMMAS = (0.9,)
TAUS = (0.5, 0.8)
MAX_STEPS = 30_000
CKPT_EVERY = 5_000
WARMUP = 2_500
CKPTS = (5_000, 10_000, 20_000, 30_000)   # evaluated checkpoints besides the init (step 0)
SAMPLING_STEPS = 256
TEST = {'humaneval': ('DATA=humaneval', ''),   # sample-script knob, hydra override
        'heldout': ('DATA=opencoder-heldout', 'data.heldout_size=1000')}
W = (0.0, 0.4, 0.45, 0.5, 1.0)   # DUO evidence weight: e1 sampler.last_step_evidence, e2 sampler.posterior_decode_weight

METHODS = {   # init checkpoint (latest converged; the hard subset's checkpoint), {sampler: (sample-script knobs, overrides)}
  'duo': ('duo_seed1/checkpoints/ep677_step151875_val0.1047.ckpt', {
    **{f'e1_w-{w}': ('TEMPERATURE=1.0', f'sampler.noise_removal=greedy sampler.last_step_evidence={w}') for w in W},
    **{f'e2_w-{w}': ('TEMPERATURE=1e-3', f'sampler.noise_removal=greedy sampler.posterior_decode={w != 0} '
                                         f'sampler.posterior_decode_weight={w}') for w in W}}),
  'sfm': ('sfm_seed1/checkpoints/ep454_step101250_val0.4174.ckpt',
          {'e1': ('TOPK_VELOCITY=-1', ''), 'e2': ('TOPK_VELOCITY=1', '')}),   # exact velocity, greedy last step
}
SC = ("training.self_correction=True training.self_correction_target=argmax training.self_correction_gamma={} "
      "'training.self_correction_ramp=[0,0]' training.self_correction_tau={}")

HEADER = f'''export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PATH={ENV}/bin:$PATH
export TMPDIR=/home/sc3379/tmp/{NAME}_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {REPO}
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
'''


def runs():
  """{run: (method, data, seed, training overrides)}, seed 1 of every cell first (the submission order)"""
  arms = {'ctrl': '', **{f'sc_g-{g}_t-{t}': SC.format(g, t) for g in GAMMAS for t in TAUS}}
  return {f'm-{m}_d-{data}_a-{arm}_s-{seed}': (m, data, seed, knobs)
          for seed in SEEDS for m in METHODS for data in DATA for arm, knobs in arms.items()}


def submit(job, body, gpus, args, after=None):
  if args.dry_run:
    return print(f'--- {job} (after {after})\n{body}')
  slurm = simple_slurm.Slurm(job_name=job, partition=args.partition, exclude=EXCLUDE[args.stage], gres=f'gpu:{gpus}',
                             ntasks=1, cpus_per_task=4 * gpus, mem=f'{48 * gpus}G', time='7-00:00:00',
                             output=f'{REPO}/experiments/{NAME}/logs/{job}_%j.log',
                             **({'dependency': f'afterany:{after}'} if after else {}))
  print(job, slurm.sbatch(body, shell='/bin/bash', verbose=False))


def train(args, queued):
  if not args.dry_run:
    snapshot_download('FrankCCCCC/self_corr_data_cache', repo_type='dataset', local_dir=HARD,
                      allow_patterns=f'{HARD_DIR}/*')
  for run, (m, data, seed, knobs) in runs().items():
    job, out = f'{NAME}_{run}', f'{OUT}/{run}'
    if job in queued or glob.glob(f'{out}/checkpoints/*_step{MAX_STEPS}_*.ckpt'):
      continue
    cache = f'{HARD}/{HARD_DIR}/{m}' if data == 'hard' else CACHE
    submit(job, HEADER + f'''python experiment.py {out} {NAME} {run}
LR=1e-4 WARMUP={WARMUP} SEED={seed} MAX_EPOCHS=-1 DEVICES={args.gpus} GLOBAL_BATCH=512 PER_GPU_BS=32 SEQ_LEN=512 \\
  NUM_WORKERS=2 INIT_CKPT={SFT}/{METHODS[m][0]} OUTPUT_DIR={out} RUN_NAME={run} WANDB_GROUP={NAME} CACHE_DIR={cache} \\
  bash scripts/train/code/{m}.sh data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M data.heldout_size=1000 \\
  ++trainer.max_steps={MAX_STEPS} ++callbacks.epochs.every_n_epochs=0 ++callbacks.epochs.every_n_train_steps={CKPT_EVERY} \\
  ++wandb.project={NAME} {knobs}
''', args.gpus, args)


def evaluate(args, queued):
  cells = {f'm-{m}_init': (m, {0: f'{SFT}/{init}'}) for m, (init, _) in METHODS.items()}
  for run, (m, *_) in runs().items():
    # the oldest checkpoint of a step: a run resumed at a checkpoint step saves a second `_val0.0000` copy of it
    cells[run] = (m, {k: f'$(ls -tr {OUT}/{run}/checkpoints/*_step{k}_*.ckpt | head -1)' for k in CKPTS})
  for run, (m, ckpts) in cells.items():
    job, after, cmds = f'{NAME}_{run}_eval', queued.get(f'{NAME}_{run}'), ''
    if job in queued or not (after or run.endswith('_init') or glob.glob(f'{OUT}/{run}/checkpoints/*_step{MAX_STEPS}_*')):
      continue   # queued, or its training is neither queued nor finished
    for step, ckpt in ckpts.items():
      for (sampler, (knobs, extra)), (d, (data, over)) in itertools.product(METHODS[m][1].items(), TEST.items()):
        ev = f'{OUT}/{run}/eval/c-{step}/{sampler}_{d}'
        if not os.path.exists(f'{ev}/results.json'):
          cmds += (f'{knobs} {data} CKPT_PATH={ckpt} OUTPUT_DIR={ev} SEQ_LEN=512 STEPS={SAMPLING_STEPS} EVAL_BS=$EBS '
                   f'CACHE_DIR={CACHE} bash scripts/sample/code/{m}.sh '
                   f'data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M {over} {extra}\n')
    if cmds:
      submit(job, HEADER + 'EBS=$(( MEM > 40000 ? 16 : 8 ))\n' + cmds, 1, args, after)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', choices=('train', 'eval'), required=True)
  ap.add_argument('--partition', default='desa')
  ap.add_argument('--gpus', type=int, default=2, choices=(1, 2, 4, 8), help='GPUs per training run')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(f'{REPO}/experiments/{NAME}/logs', exist_ok=True)
  out = subprocess.run(['squeue', '--me', '-h', '-o', '%j %i'], capture_output=True, text=True).stdout
  queued = dict(line.split() for line in out.splitlines())   # job name -> id
  (train if args.stage == 'train' else evaluate)(args, queued)


if __name__ == '__main__':
  main()
