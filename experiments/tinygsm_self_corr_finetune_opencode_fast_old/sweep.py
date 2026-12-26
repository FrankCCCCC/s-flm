#!/usr/bin/env python
"""tinygsm_self_corr_finetune_opencode_fast (setup.md): SFT (ctrl) vs self-correction (sc) fine-tuning of DUO and
S-FLM for 6k steps, from the TinyGSM release already fine-tuned on OpenCoder (experiments/tinygsm_opencode_finetune of
the s-flm checkout, seed 1, its latest converged checkpoint); pass@1 on HumanEval and 1,000 held-out OpenCoder problems.

Runs   m-<method>_d-<data>_a-<arm>_s-1: 6k steps from the init, LR 1e-4 after a 500-step warmup, global batch 512
  data   all: OpenCoder / hard: the method's pass@5 = 0 subset
  arm    ctrl: original loss / sc_g-<gamma>_t-<tau>: self-correction (argmax target), share gamma, schedule sampling tau
Evals  <run>/eval/c-<step>/<sampler>_<humaneval|heldout>/results.json at steps 0 (the init, run m-<method>_init), 1k,
       ..., 6k; 256 sampling steps; samplers e1 / e2 of setup.md, DUO's with each evidence weight w

Sites (user 2026-12-19: desa and ch2263 on unicorn and G3):
  desa  every training (2 GPUs; S-FLM on A6000s only: per-GPU batch 32, accumulation 8, as S-FLM's adaptive schedule
        refits once per micro-batch; DUO also on A5000s at 16) and, per checkpoint, a 1-GPU eval job after the
        training job: DUO's 20 cells, S-FLM's e2 cells (A6000s)
  ch2263  S-FLM's e1 cells (float64 velocity over the vocabulary: ~10 h per held-out cell on an A6000), on
        nlplarge-compute-01's A100s ('ch') or G3's g3-compute-17 B200 ('g3'; one GPU for ch2263's group). ch2263
        cannot read desa: `--stage sync` copies the code, data caches and inits to its /home (mounted on G3 too);
        `--stage tick` pulls the results, then copies each finished S-FLM checkpoint to that /home and submits its e1
        job to the site with fewer of our pending jobs (at most MAX_PENDING each; the job deletes the copy when done);
        since 2026-12-20 (user) also DUO eval jobs on G3 under QoS g3 (no group GPU cap, preemptible), taken from the
        end of desa's eval queue (tick_duo)
DUO's step-0 cells are those of ../tinygsm_self_corr_finetune_opencode (same checkpoint and samplers, A5000, batch 8;
copied into outputs/<NAME>/m-duo_init by hand). S-FLM's init is evaluated here (e1 on the A100s, e2 on an A6000).

Orchestration only: a job whose name is queued (desa, ch or G3) or whose outputs exist is skipped; a resubmitted run
resumes from its last.ckpt.

Usage (sfm env, login node):
  python sweep.py --stage sync
  python sweep.py --stage train [--dry-run]   # trainings + their desa eval jobs
  python sweep.py --stage tick [--dry-run]    # pull + S-FLM e1 jobs; exit code 3 once every e1 cell is here
"""
import argparse
import glob
import itertools
import os
import shlex
import subprocess
import time

import simple_slurm
from huggingface_hub import snapshot_download

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'tinygsm_self_corr_finetune_opencode_fast'
OUT = f'{REPO}/outputs/{NAME}'
ENV = '/home/sc3379/anaconda3/envs/sfm'
SFT = '/share/desa/nfs02/sc3379/sfm_home/outputs/tinygsm_opencode_finetune'   # the SFT runs' checkpoints (backup)
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'   # caches of the SFT (dataloader.py)
CACHES = ('opencoder_educational_instruct_heldout1000_HuggingFaceTB__SmolLM-135M', 'humaneval_HuggingFaceTB__SmolLM-135M')
HARD = '/share/desa/nfs02/sc3379/sfm_home/self_corr_data_cache'   # HF FrankCCCCC/self_corr_data_cache
HARD_DIR = 'tinygsm_pretrained/opencode_finetune/hard_k5'
EXCLUDE = {'duo': 'desa-compute-01', 'sfm': 'desa-compute-01,kuleshov-compute-03'}   # 2080 Ti; S-FLM: A6000s only
# ch2263 (unicorn and G3)
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=30 -i /home/sc3379/.ssh/unicorn_internal'
CH_HOST = 'ch2263@unicorn-login-02.coecis.cornell.edu'   # its /home is mounted on G3 too
CH = '/home/ch2263/syc_workspace'
CH_REPO = f'{CH}/s-flm-sctask'   # copy of this checkout's code (--stage sync)
CH_SFT = f'{CH}/tinygsm_opencode_finetune'   # copy of the S-FLM init
CH_PUSH = f'{CH}/{NAME}_ckpts'   # S-FLM checkpoints waiting for their e1 cells
CODE = '*.py requirements.txt callbacks configs data databench models numeric optims random_features scripts trainer'
MAX_PENDING = 2   # our pending e1 jobs per ch2263 site
DOWN = set()   # ch2263 sites whose squeue failed in this call

SEEDS = (1,)   # user 2026-12-19: seed 1 only, DUO and S-FLM only
DATA = ('all', 'hard')
GAMMAS = (1.0, 0.9)
TAUS = (0.5, 0.8, 1.0)
MAX_STEPS = 6_000
CKPT_EVERY = 1_000
WARMUP = 500
CKPTS = tuple(range(CKPT_EVERY, MAX_STEPS + 1, CKPT_EVERY))   # evaluated checkpoints besides the init (step 0)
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
BS=$(( MEM > 40000 ? 32 : 16 )) EBS=$(( MEM > 40000 ? 16 : 8 ))
'''
CH_HEADER = {   # ch2263's jobs; TMPDIR short (a long one overflows the dataloader workers' AF_UNIX socket path)
  'ch': f'''#!/bin/bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=/home/ch2263/miniconda3/envs/sfm/bin:$PATH
export HF_HOME={CH}/s-flm-tgsft_hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; unset HF_DATASETS_CACHE
export TMPDIR=/scratch/ch2263/t/$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {CH_REPO}
EBS=32
''',
  'g3': f'''#!/bin/bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash WANDB_MODE=offline PATH=/scratch/ch2263/envs/sfm/bin:$PATH
export HF_HOME={CH}/s-flm-tgsft_hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; unset HF_DATASETS_CACHE
export TMPDIR=/scratch/ch2263/tmp/{NAME}_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {CH_REPO}
EBS=32
'''}
CH_SBATCH = {   # resources of ch2263's jobs (nlplarge only: nlplarge-claire-highpri preempts ch2263's own sessions)
  'ch': '--partition=nlplarge --nodelist=nlplarge-compute-01 --gres=gpu:1 --cpus-per-task=4 --mem=64G --time=7-00:00:00',
  'g3': ('-M g3 --account=claire --qos=claire --partition=g3 --nodelist=g3-compute-17 --gres=gpu:nvidia_b200:1 '
         '--cpus-per-task=4 --mem=64G --time=1-00:00:00 --requeue')}   # the B300s' sm_103 breaks the env's Triton
# DUO eval jobs on G3 (user 2026-12-20): QoS g3 has no group GPU cap; claire jobs preempt (requeue) them
CH_SBATCH['g3-duo'] = CH_SBATCH['g3'].replace('--qos=claire', '--qos=g3')


def runs():
  """{run: (method, data, seed, training overrides)}"""
  arms = {'ctrl': '', **{f'sc_g-{g}_t-{t}': SC.format(g, t) for g in GAMMAS for t in TAUS}}
  return {f'm-{m}_d-{data}_a-{arm}_s-{seed}': (m, data, seed, knobs)
          for seed in SEEDS for m in METHODS for data in DATA for arm, knobs in arms.items()}


def ch(cmd, stdin=None):
  """Run `cmd` in a login shell of ch2263 on the unicorn login node."""
  return subprocess.run(f'{SSH} {CH_HOST} {shlex.quote("bash -lc " + shlex.quote(cmd))}', shell=True, input=stdin,
                        capture_output=True, text=True, check=True).stdout


def rsync(src, dest, opts=''):
  subprocess.run(f'rsync -a --mkpath {opts} -e {shlex.quote(SSH)} {src} {CH_HOST}:{dest}/', shell=True, check=True)


def submit(job, body, gpus, m, args, after=None):
  if args.dry_run:
    return print(f'--- {job} (desa, after {after})\n{body}')
  slurm = simple_slurm.Slurm(job_name=job, partition='desa', exclude=EXCLUDE[m], gres=f'gpu:{gpus}', ntasks=1,
                             cpus_per_task=4 * gpus, mem=f'{48 * gpus}G', time='7-00:00:00',
                             output=f'{REPO}/experiments/{NAME}/logs/{job}_%j.log',
                             **({'dependency': f'afterany:{after}'} if after else {}))
  print(job, slurm.sbatch(body, shell='/bin/bash', verbose=False))


def ch_submit(where, job, body, args):
  if args.dry_run:
    return print(f'--- {job} ({where})\n{body}')
  print(job, where, ch(f'sbatch --parsable {CH_SBATCH[where]} --job-name={job} '
                       f'--output={CH_REPO}/experiments/{NAME}/logs/{job}_%j.log', body).strip())


def train_cmd(run):
  m, data, seed, knobs = runs()[run]
  return f'''python experiment.py {OUT}/{run} {NAME} {run}
LR=1e-4 WARMUP={WARMUP} SEED={seed} MAX_EPOCHS=-1 DEVICES=2 GLOBAL_BATCH=512 PER_GPU_BS=$BS SEQ_LEN=512 \\
  NUM_WORKERS=2 INIT_CKPT={SFT}/{METHODS[m][0]} OUTPUT_DIR={OUT}/{run} RUN_NAME={run} WANDB_GROUP={NAME} \\
  CACHE_DIR={f"{HARD}/{HARD_DIR}/{m}" if data == "hard" else CACHE} \\
  bash scripts/train/code/{m}.sh data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M data.heldout_size=1000 \\
  ++trainer.max_steps={MAX_STEPS} ++callbacks.epochs.every_n_epochs=0 ++callbacks.epochs.every_n_train_steps={CKPT_EVERY} \\
  ++wandb.project={NAME} {knobs}
'''


def eval_cmds(run, m, ckpts, samplers, remote=False):
  """Commands of the eval cells ({step: checkpoint} x samplers x tests) of `run` without a results.json here; each
  also skips itself if its results.json exists where it runs (a requeued job)."""
  out, cache = (f'{CH_REPO}/outputs/{NAME}', f'{CH_REPO}/data_cache') if remote else (OUT, CACHE)
  cmds = ''
  for step, ckpt in ckpts.items():
    for sampler, (t, (data, over)) in itertools.product(samplers, TEST.items()):
      knobs, extra = METHODS[m][1][sampler]
      ev = f'{out}/{run}/eval/c-{step}/{sampler}_{t}'
      if not os.path.exists(f'{OUT}/{run}/eval/c-{step}/{sampler}_{t}/results.json'):
        cmds += (f'[ -f {ev}/results.json ] || {knobs} {data} CKPT_PATH={ckpt} OUTPUT_DIR={ev} SEQ_LEN=512 '
                 f'STEPS={SAMPLING_STEPS} EVAL_BS=$EBS CACHE_DIR={cache} bash scripts/sample/code/{m}.sh '
                 f'data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M {over} {extra}\n')
  return cmds


def desa_samplers(m):
  return [s for s in METHODS[m][1] if m == 'duo' or s == 'e2']


def queued_jobs():
  """{job name: (id, state)} of ours on desa, ch and G3; a ch2263 site whose squeue fails (e.g. the Slurm database is
  down: no `-M g3`) goes into DOWN"""
  out = subprocess.run(['squeue', '--me', '-h', '-o', '%j %i %T'], capture_output=True, text=True).stdout
  jobs = {j: (i, s) for j, i, s in (line.split() for line in out.splitlines())}
  for where, flag in (('ch', ''), ('g3', '-M g3 ')):
    try:
      lines = ch(f'squeue {flag}-u ch2263 -h -o "%j %i %T"').splitlines()
    except subprocess.CalledProcessError:
      print(f'{where}: squeue failed, no submission there')
      DOWN.add(where)
      continue
    jobs.update((j, (f'{where}:{i}', s)) for j, i, s in (
      line.split() for line in lines if line and not line.startswith('CLUSTER')))
  return jobs


def train(args, queued):
  if not args.dry_run:
    snapshot_download('FrankCCCCC/self_corr_data_cache', repo_type='dataset', local_dir=HARD,
                      allow_patterns=f'{HARD_DIR}/*')
  for run, (m, *_) in sorted(runs().items(), key=lambda r: r[1][0] != 'sfm'):   # S-FLM first: the A6000s only
    job = f'{NAME}_{run}'
    if job not in queued and not glob.glob(f'{OUT}/{run}/checkpoints/*_step{MAX_STEPS}_*.ckpt'):
      submit(job, HEADER + train_cmd(run), 2, m, args)
  queued = queued_jobs() if not args.dry_run else queued
  for run, (m, *_) in runs().items():   # per checkpoint, after the training job (oldest file of a step: a run resumed
    after = queued.get(f'{NAME}_{run}', (None,))[0]   # at a checkpoint step saves a second `_val0.0000` copy of it)
    for k in CKPTS:
      job = f'{NAME}_{run}_eval_c-{k}'
      cmds = eval_cmds(run, m, {k: f'$(ls -tr {OUT}/{run}/checkpoints/*_step{k}_*.ckpt | head -1)'}, desa_samplers(m))
      if job not in queued and cmds:
        submit(job, HEADER + cmds, 1, m, args, after)
  cmds = eval_cmds('m-sfm_init', 'sfm', {0: f'{SFT}/{METHODS["sfm"][0]}'}, ['e2'])   # S-FLM init e2: an A6000
  if f'{NAME}_m-sfm_init_eval' not in queued and cmds:
    submit(f'{NAME}_m-sfm_init_eval', HEADER + cmds, 1, 'sfm', args)


def tick(args):
  """Pull the results; submit the e1 job of each S-FLM checkpoint that is ready (written >= 10 min ago)."""
  pull()
  queued = queued_jobs()
  pending = {w: sum(j.startswith(NAME) and i.startswith(w) and s == 'PENDING' and '_g3eval_' not in j
                    for j, (i, s) in queued.items()) for w in ('ch', 'g3') if w not in DOWN}
  todo = 0
  cells = [('m-sfm_init', 0, f'{CH_SFT}/{METHODS["sfm"][0]}')] + [
    (run, k, None) for run, (m, *_) in runs().items() if m == 'sfm' for k in CKPTS]
  for run, k, ckpt in cells:
    job = f'{NAME}_{run}_e1_c-{k}'
    if not eval_cmds(run, 'sfm', {k: ''}, ['e1']):
      continue
    todo += 1
    files = sorted(glob.glob(f'{OUT}/{run}/checkpoints/*_step{k}_*.ckpt'), key=os.path.getmtime)
    if job in queued or not (ckpt or files and time.time() - os.path.getmtime(files[0]) > 600):
      continue
    where = min(pending, key=pending.get, default=None)
    if where is None or pending[where] >= MAX_PENDING:
      continue
    if not ckpt:   # copy it to ch2263's /home; the job deletes the copy once both cells are done
      ckpt = f'{CH_PUSH}/{run}/{os.path.basename(files[0])}'
      if not args.dry_run:
        rsync(files[0], os.path.dirname(ckpt))
    cmds = eval_cmds(run, 'sfm', {k: ckpt}, ['e1'], remote=True)
    if ckpt.startswith(CH_PUSH):
      cmds += (f'ls {CH_REPO}/outputs/{NAME}/{run}/eval/c-{k}/e1_*/results.json | wc -l | grep -qx {len(TEST)} '
               f'&& rm {ckpt}\n')
    ch_submit(where, job, CH_HEADER[where] + cmds, args)
    pending[where] += 1
  print(time.strftime('%F %T'), 'e1 cells to do:', todo, 'pending:', pending)
  return todo + tick_duo(args, queued)


def tick_duo(args, queued):
  """Submit to G3 (QoS g3) the eval job of each ready DUO checkpoint whose desa eval job has not started, the end of
  desa's queue first (desa starts the lowest job ids first; a desa job skips each cell whose results.json the tick has
  pulled from G3 by then). Returns the number of DUO checkpoints with missing cells."""
  todo, cands = 0, []
  for run, (m, *_) in runs().items():
    for k in CKPTS if m == 'duo' else ():
      if not eval_cmds(run, m, {k: ''}, desa_samplers(m)):
        continue
      todo += 1
      desa = queued.get(f'{NAME}_{run}_eval_c-{k}')
      files = sorted(glob.glob(f'{OUT}/{run}/checkpoints/*_step{k}_*.ckpt'), key=os.path.getmtime)
      if (f'{NAME}_{run}_g3eval_c-{k}' not in queued and (desa is None or desa[1] == 'PENDING') and files
          and time.time() - os.path.getmtime(files[0]) > 600):
        cands.append((int(desa[0]) if desa else 0, run, k, files[0]))
  pending = sum('_g3eval_' in j and s == 'PENDING' for j, (i, s) in queued.items())
  for _, run, k, f in sorted(cands, reverse=True):
    if 'g3' in DOWN or pending >= MAX_PENDING:
      break
    ckpt = f'{CH_PUSH}/{run}/{os.path.basename(f)}'   # the job deletes the copy once its cells are done
    if not args.dry_run:
      rsync(f, os.path.dirname(ckpt))
    cmds = eval_cmds(run, 'duo', {k: ckpt}, desa_samplers('duo'), remote=True)
    outs = ' '.join(f'{CH_REPO}/outputs/{NAME}/{run}/eval/c-{k}/{s}_{t}/results.json'
                    for s in desa_samplers('duo') for t in TEST
                    if not os.path.exists(f'{OUT}/{run}/eval/c-{k}/{s}_{t}/results.json'))
    ch_submit('g3-duo', f'{NAME}_{run}_g3eval_c-{k}', CH_HEADER['g3'] + cmds + f'ls {outs} > /dev/null && rm {ckpt}\n',
              args)
    pending += 1
  print(time.strftime('%F %T'), 'DUO checkpoints with cells to do:', todo, 'G3 candidates:', len(cands),
        'G3 pending:', pending)
  return todo


def sync():
  """Copy the code, the evaluation caches and the S-FLM init to ch2263's /home."""
  subprocess.run(f'cd {REPO} && rsync -aR --mkpath -e {shlex.quote(SSH)} {CODE} {CH_HOST}:{CH_REPO}/', shell=True,
                 check=True)
  rsync(' '.join(f'{CACHE}/{c}' for c in CACHES), f'{CH_REPO}/data_cache')
  rsync(f'{SFT}/{METHODS["sfm"][0]}', f'{CH_SFT}/{os.path.dirname(METHODS["sfm"][0])}')
  ch(f'mkdir -p {CH_REPO}/experiments/{NAME}/logs {CH_REPO}/outputs/{NAME} {CH_PUSH}')


def pull():
  subprocess.run(f"rsync -a --ignore-existing --prune-empty-dirs --include='*/' --include=results.json --exclude='*' "
                 f'-e {shlex.quote(SSH)} {CH_HOST}:{CH_REPO}/outputs/{NAME}/ {OUT}/', shell=True, check=True)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', choices=('train', 'tick', 'sync'), required=True)
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(f'{REPO}/experiments/{NAME}/logs', exist_ok=True)
  if args.stage == 'sync':
    return sync()
  if args.stage == 'train':
    return train(args, queued_jobs())
  raise SystemExit(0 if tick(args) else 3)


if __name__ == '__main__':
  main()
