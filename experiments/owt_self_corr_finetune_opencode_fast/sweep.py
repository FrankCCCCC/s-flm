#!/usr/bin/env python
"""tinygsm_self_corr_finetune_countdown (setup.md): SFT (ctrl) vs self-correction (sc) fine-tuning of DUO and S-FLM,
starting from the TinyGSM release already fine-tuned on Countdown (experiments/tinygsm_countdown_finetune of the s-flm
checkout, seed 1, its latest converged checkpoint); accuracy on a fixed 1,000-problem subset of the Countdown test set.

Runs   m-<method>_d-<data>_a-<arm>_s-<seed>: 1.5k steps from the init, LR 1e-4 after a 125-step warmup, global batch 512
  data   all: Countdown / hard: the method's pass@5 = 0 subset
  arm    ctrl: original loss / sc_g-<gamma>_t-<tau>: self-correction (argmax target), share gamma, schedule sampling tau
Evals  <run>/eval/c-<step>/<sampler>/results.json at checkpoint steps 0 (the init, run m-<method>_init), 500, 1k, 1.5k;
       256 sampling steps; samplers e1 / e2 of setup.md, DUO's with each evidence weight w

Orchestration only: one SLURM job per run (scripts/train/countdown/<method>.sh) and one per run evaluating all its
checkpoints (scripts/sample/countdown/<method>.sh), which waits for the run's training job if that is queued. A job
whose name is queued (desa or G3) or whose outputs exist is skipped; a resubmitted run resumes from its last.ckpt.

--site g3 runs on G3's B200 node as ch2263 (account claire, QoS claire: one B200 at a time): ch2263 cannot read desa,
so `--stage sync` copies the code, the test cache and the hard subsets to ch2263's /home; a G3 training job trains on 1
B200 (per-GPU batch 64: accumulation 8 as on desa), its checkpoints on the node's /scratch (experiment.py; ch2263's
/home has a quota), then evaluates them; `--stage eval --site g3` evaluates a run trained on desa after pushing its
checkpoints to the node's /scratch; `--stage pull` copies the results.json files back here.

Usage (sfm env, login node):
  python sweep.py --stage train [--site g3] [--gpus 2] [--partition desa] [--dry-run]
  python sweep.py --stage eval [--site g3 | --per-cell] [--dry-run]
  python sweep.py --stage {sync,pull}
"""
import argparse
import glob
import os
import shlex
import subprocess

import simple_slurm
from huggingface_hub import snapshot_download

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'tinygsm_self_corr_finetune_countdown'
OUT = f'{REPO}/outputs/{NAME}'
ENV = '/home/sc3379/anaconda3/envs/sfm'
SFT = '/share/desa/nfs02/sc3379/sfm_home/outputs/tinygsm_countdown_finetune'   # the SFT runs' checkpoints (backup)
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'   # Countdown caches of the SFT (dataloader.py)
HARD = '/share/desa/nfs02/sc3379/sfm_home/self_corr_data_cache'   # HF FrankCCCCC/self_corr_data_cache
HARD_DIR = 'tinygsm_pretrained/countdown_finetune/hard_k5'
# 11 GB 2080 Ti; training on the A6000s only: one per-GPU batch (32) for every run, since S-FLM's adaptive schedule
# refits once per micro-batch, so its accumulate_grad_batches would change the schedule on the 24 GB A5000s
# evals: the A5000s (user 2026-12-14: the G3-queued DUO evals to kuleshov-compute-03; kc-02's CPUs are full)
EXCLUDE = {'train': 'desa-compute-01,kuleshov-compute-03', 'eval': 'desa-compute-01,kuleshov-compute-02'}
# G3 (user 2026-12-14: desa and ch2263 on unicorn and G3)
SSH = 'ssh -o BatchMode=yes -i /home/sc3379/.ssh/unicorn_internal'
CH_HOST = 'ch2263@unicorn-login-02.coecis.cornell.edu'   # its /home is mounted on G3 too
CH = '/home/ch2263/syc_workspace'
CH_REPO = f'{CH}/s-flm-sctask'   # copy of this checkout's code (--stage sync)
CH_HARD = f'{CH}/self_corr_data_cache'   # copy of HARD_DIR
G3_NODE = 'g3-compute-17'   # B200 (the B300s' sm_103 breaks the env's Triton)
G3_CKPT = f'/scratch/ch2263/syc_workspace/sctask/{NAME}'   # on G3_NODE
G3_SRUN = (f'/usr/local/slurm/current/bin/srun -M g3 --account=claire --partition=g3 --qos=g3 --nodelist={G3_NODE} '
           '-n1 --cpus-per-task=1 --mem=2G --time=60 --immediate=300 --quiet -u')   # a CPU step on G3_NODE (rsync)
CODE = ('*.py requirements.txt callbacks configs data databench models numeric optims random_features scripts trainer')

# user 2026-12-14: only seed 1, the hard subset, ctrl and sc gamma 0.9 x tau {0.5, 0.8} (setup.md: seeds {1, 2, 3},
# all + hard, gamma {1.0, 0.9} x tau {0.5, 0.8, 1.0})
SEEDS = (1,)
DATA = ('hard',)
GAMMAS = (0.9,)
TAUS = (0.5, 0.8)
MAX_STEPS = 1_500
CKPT_EVERY = 500
WARMUP = 125
CKPTS = (500, 1_000, 1_500)   # evaluated checkpoints besides the init (step 0)
SAMPLING_STEPS = 256
TEST = 'DATA=countdown-test', 'data.test_size=1000'   # sample-script knob, hydra override
TEST_CACHE = 'countdown_test1000_HuggingFaceTB__SmolLM-135M'   # its cache (dataloader.py), built by the smoke test
W = (0.0, 0.4, 0.45, 0.5, 1.0)   # DUO evidence weight: e1 sampler.last_step_evidence, e2 sampler.posterior_decode_weight

METHODS = {   # init checkpoint (latest converged; the hard subset's checkpoint), {sampler: (sample-script knobs, overrides)}
  'duo': ('duo_seed1/checkpoints/ep1609_step67500_val0.3577.ckpt', {
    **{f'e1_w-{w}': ('TEMPERATURE=1.0', f'sampler.noise_removal=greedy sampler.last_step_evidence={w}') for w in W},
    **{f'e2_w-{w}': ('TEMPERATURE=1e-3', f'sampler.noise_removal=greedy sampler.posterior_decode={w != 0} '
                                         f'sampler.posterior_decode_weight={w}') for w in W}}),
  'sfm': ('sfm_seed1/checkpoints/ep1073_step45000_val1.1651.ckpt',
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
G3_HEADER = f'''#!/bin/bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash WANDB_MODE=offline PATH=/scratch/ch2263/envs/sfm/bin:$PATH
export HF_HOME={CH}/s-flm-tgsft_hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; unset HF_DATASETS_CACHE
export TMPDIR=/scratch/ch2263/tmp/{NAME}_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {CH_REPO}
EBS=32
'''


def runs():
  """{run: (method, data, seed, training overrides)}, seed 1 of every cell first (the submission order)"""
  arms = {'ctrl': '', **{f'sc_g-{g}_t-{t}': SC.format(g, t) for g in GAMMAS for t in TAUS}}
  return {f'm-{m}_d-{data}_a-{arm}_s-{seed}': (m, data, seed, knobs)
          for seed in SEEDS for m in METHODS for data in DATA for arm, knobs in arms.items()}


def ch(cmd, stdin=None):
  """Run `cmd` in a login shell of ch2263 on the unicorn login node."""
  return subprocess.run(f'{SSH} {CH_HOST} {shlex.quote("bash -lc " + shlex.quote(cmd))}', shell=True, input=stdin,
                        capture_output=True, text=True, check=True).stdout


def rsync(src, dest, node=False):
  """rsync to ch2263 (node: onto G3_NODE's local disk)."""
  subprocess.run(f'rsync -a --mkpath -e {shlex.quote(SSH)} ' + (f'--rsync-path={shlex.quote(G3_SRUN + " rsync")} ' if node
                 else '') + f'{src} {CH_HOST}:{dest}/', shell=True, check=True)


def submit(job, body, gpus, args, after=None):
  if args.dry_run:
    return print(f'--- {job} (after {after})\n{body}')
  slurm = simple_slurm.Slurm(job_name=job, partition=args.partition, exclude=EXCLUDE[args.stage], gres=f'gpu:{gpus}',
                             ntasks=1, cpus_per_task=4 * gpus, mem=f'{48 * gpus}G', time='7-00:00:00',
                             output=f'{REPO}/experiments/{NAME}/logs/{job}_%j.log',
                             **({'dependency': f'afterany:{after}'} if after else {}))
  print(job, slurm.sbatch(body, shell='/bin/bash', verbose=False))


def finished(run):
  """Trained on desa, or trained and evaluated on G3 (results pulled)."""
  m = run.split('_')[0][2:]
  return bool(glob.glob(f'{OUT}/{run}/checkpoints/*_step{MAX_STEPS}_*.ckpt')) or all(
    os.path.exists(f'{OUT}/{run}/eval/c-{MAX_STEPS}/{sampler}/results.json') for sampler in METHODS[m][1])


def train(args, queued):
  if not args.dry_run:
    snapshot_download('FrankCCCCC/self_corr_data_cache', repo_type='dataset', local_dir=HARD,
                      allow_patterns=f'{HARD_DIR}/*')
  g3 = args.site == 'g3'
  for run, (m, data, seed, knobs) in runs().items():
    job = f'{NAME}_{run}'
    if job in queued or finished(run):
      continue
    out = f'{CH_REPO}/outputs/{NAME}/{run}' if g3 else f'{OUT}/{run}'
    init = f'{G3_CKPT}/m-{m}_init/{os.path.basename(METHODS[m][0])}' if g3 else f'{SFT}/{METHODS[m][0]}'
    cache = f'{CH_HARD if g3 else HARD}/{HARD_DIR}/{m}' if data == 'hard' else CACHE
    gpus, bs = (1, 64) if g3 else (args.gpus, 32)
    body = f'''python experiment.py {out} {NAME} {run}
LR=1e-4 WARMUP={WARMUP} SEED={seed} MAX_EPOCHS=-1 DEVICES={gpus} GLOBAL_BATCH=512 PER_GPU_BS={bs} SEQ_LEN=512 \\
  NUM_WORKERS=2 INIT_CKPT={init} OUTPUT_DIR={out} RUN_NAME={run} WANDB_GROUP={NAME} CACHE_DIR={cache} \\
  bash scripts/train/countdown/{m}.sh data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M \\
  ++trainer.max_steps={MAX_STEPS} ++callbacks.epochs.every_n_epochs=0 ++callbacks.epochs.every_n_train_steps={CKPT_EVERY} \\
  ++wandb.project={NAME} {knobs}
'''
    if not g3:
      submit(job, HEADER + body, gpus, args)
      continue
    # then its evals, on the checkpoints just written
    body += ''.join(eval_cmds(run, m, {k: f'$(ls -tr {out}/checkpoints/*_step{k}_*.ckpt | head -1)' for k in CKPTS},
                              True).values())
    g3_submit(job, G3_HEADER + body, args)


def evaluate(args, queued):
  cells = {f'm-{m}_init': (m, {0: f'{SFT}/{init}'}) for m, (init, _) in METHODS.items()}
  for run, (m, *_) in runs().items():
    # the oldest checkpoint of a step: a run resumed at a checkpoint step saves a second `_val0.0000` copy of it
    cells[run] = (m, {k: f'$(ls -tr {OUT}/{run}/checkpoints/*_step{k}_*.ckpt | head -1)' for k in CKPTS})
  g3 = args.site == 'g3'
  for run, (m, ckpts) in cells.items():
    job, after, cmds = f'{NAME}_{run}_eval', queued.get(f'{NAME}_{run}'), ''
    done = run.endswith('_init') or glob.glob(f'{OUT}/{run}/checkpoints/*_step{MAX_STEPS}_*')   # trained on desa
    if job in queued or not (done or after and not g3) or str(after).startswith('g3:'):
      continue   # queued, or its training is not finished (desa: nor queued), or trained + evaluated in a G3 job
    if g3:   # the files now, pushed to G3_NODE
      ckpts = {k: c if run.endswith('_init') else sorted(glob.glob(f'{OUT}/{run}/checkpoints/*_step{k}_*.ckpt'),
                                                          key=os.path.getmtime)[0] for k, c in ckpts.items()}
    cmds = eval_cmds(run, m, {k: f'{G3_CKPT}/{run}/{os.path.basename(c)}' for k, c in ckpts.items()} if g3 else ckpts, g3)
    cmds = {cell: cmd for cell, cmd in cmds.items() if f'{job}_{cell}' not in queued}   # not queued as its own job
    if not cmds:
      continue
    if g3:
      if not args.dry_run:
        rsync(' '.join(ckpts.values()), f'{G3_CKPT}/{run}', node=True)
      g3_submit(job, G3_HEADER + ''.join(cmds.values()), args)
    elif args.per_cell:   # one 1-GPU job per cell
      for cell, cmd in cmds.items():
        submit(f'{job}_{cell}', HEADER + 'EBS=$(( MEM > 40000 ? 16 : 8 ))\n' + cmd, 1, args, after)
    else:
      submit(job, HEADER + 'EBS=$(( MEM > 40000 ? 16 : 8 ))\n' + ''.join(cmds.values()), 1, args, after)


def eval_cmds(run, m, ckpts, g3):
  """{c-<step>_<sampler>: command} of the eval cells ({step: checkpoint} x samplers) of `run` without a results.json
  here; on G3 each also skips itself if its results.json exists there (a requeued job)."""
  out, cache, cmds = (f'{CH_REPO}/outputs/{NAME}', f'{CH_REPO}/data_cache', {}) if g3 else (OUT, CACHE, {})
  for step, ckpt in ckpts.items():
    for sampler, (knobs, extra) in METHODS[m][1].items():
      ev = f'{out}/{run}/eval/c-{step}/{sampler}'
      if not os.path.exists(f'{OUT}/{run}/eval/c-{step}/{sampler}/results.json'):
        cmds[f'c-{step}_{sampler}'] = (
          f'[ -f {ev}/results.json ] || {knobs} {TEST[0]} CKPT_PATH={ckpt} OUTPUT_DIR={ev} SEQ_LEN=512 '
          f'STEPS={SAMPLING_STEPS} EVAL_BS=$EBS CACHE_DIR={cache} bash scripts/sample/countdown/{m}.sh '
          f'data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M {TEST[1]} {extra}\n')
  return cmds


def g3_submit(job, body, args):
  if args.dry_run:
    return print(f'--- {job} (G3)\n{body}')
  print(job, ch(f'sbatch -M g3 --account=claire --qos=claire --partition=g3 --nodelist={G3_NODE} '
                f'--gres=gpu:nvidia_b200:1 --cpus-per-task=4 --mem=64G --time=1-00:00:00 --requeue --job-name={job} '
                f'--output={CH_REPO}/experiments/{NAME}/logs/{job}_%j.log', body).strip())


def sync():
  """Copy the code and the test cache to CH_REPO."""
  subprocess.run(f'cd {REPO} && rsync -aR --mkpath -e {shlex.quote(SSH)} {CODE} {CH_HOST}:{CH_REPO}/', shell=True,
                 check=True)
  rsync(f'{CACHE}/{TEST_CACHE}', f'{CH_REPO}/data_cache')
  rsync(f'{HARD}/{HARD_DIR}/*', f'{CH_HARD}/{HARD_DIR}')
  ch(f'mkdir -p {CH_REPO}/experiments/{NAME}/logs')


def pull():
  subprocess.run(f"rsync -a --prune-empty-dirs --include='*/' --include=results.json --exclude='*' -e {shlex.quote(SSH)} "
                 f'{CH_HOST}:{CH_REPO}/outputs/{NAME}/ {OUT}/', shell=True, check=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', choices=('train', 'eval', 'sync', 'pull'), required=True)
  ap.add_argument('--partition', default='desa')
  ap.add_argument('--site', choices=('desa', 'g3'), default='desa', help='where the eval jobs run')
  ap.add_argument('--gpus', type=int, default=2, choices=(1, 2, 4, 8), help='GPUs per training run')
  ap.add_argument('--per-cell', action='store_true', help='desa evals: one job per cell (checkpoint x sampler)')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(f'{REPO}/experiments/{NAME}/logs', exist_ok=True)
  if args.stage in ('sync', 'pull'):
    return (sync if args.stage == 'sync' else pull)()
  out = subprocess.run(['squeue', '--me', '-h', '-o', '%j %i'], capture_output=True, text=True).stdout
  queued = dict(line.split() for line in out.splitlines())   # job name -> id (desa)
  queued.update(line.split() for line in ch('squeue -M g3 -u ch2263 -h -o "%j g3:%i"').splitlines()
                if line and not line.startswith('CLUSTER'))   # and G3
  (train if args.stage == 'train' else evaluate)(args, queued)


if __name__ == '__main__':
  main()
