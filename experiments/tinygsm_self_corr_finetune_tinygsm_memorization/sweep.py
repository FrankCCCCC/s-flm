#!/usr/bin/env python
"""tinygsm_self_corr_finetune_tinygsm_memorization (setup.md): how many of the problems that the released / SFT /
self-correction TinyGSM checkpoints of DUO, S-FLM, MDLM and AR answer correctly are memorized? No new training.

Checkpoints  those of ../tinygsm_self_corr_finetune_tinygsm (`source`: its runs and samplers), copied to SRC: the
             release (run m-<method>_init, step 0) and every fine-tuned run at 5k / 10k / 20k / 30k steps
Cells        <run>/eval/c-<step>/<set>/<sampler>/results.json: 180 sampling steps on a 2,000-problem set of
             databench/tinygsm, tinygsm_train (every checkpoint) or hard_subset (the model's own; fine-tuned DUO and
             S-FLM). gsm8k_test = the evaluations stored in SRC: nothing to run. report.py computes the metrics.
Jobs         one per (run, step, sampler): its 1-2 cells. The paper's arms first, then the rest (`tier`): the other
             arms at the paper's DUO evidence weights, then DUO's other evidence weights. Within each, the release
             and the 10k-step checkpoints (the paper's Table) before 5k / 20k / 30k.

Sites (user 2026-12-22: desa and ch2263, on unicorn and G3; 2026-12-23: or any other partition's GPUs)
  sc3379 on unicorn (LOCAL)
    desa  kuleshov-compute-02 / -03 (A6000 / A5000)
    gpu   the other labs' idle workstation and data-center GPUs of 24 GB or more (partition `gpu`: its jobs are
          preempted and requeued), or a desa GPU. Not the RTX 3090s: two of them died under these jobs in ~200
          GPU-hours
    fp64  partition `gpu`'s A100 / H100 / H200
  ch2263 (REMOTE): it cannot read desa, so `--stage sync` copies the code and the evaluation sets to its /home
  (mounted on unicorn and G3); the tick copies each checkpoint a job needs and deletes the copies that no queued
  job reads (that /home has a quota)
    ch    nlplarge-compute-01 (A100), partition nlplarge
    g3    G3's g3-compute-17 (B200), QoS claire: one GPU for the whole group
  S-FLM e1 computes its velocity in float64 over the 49k words, ~20x slower on an A6000 than on an A100: it runs
  only at the sites of FLOAT64, which take it first.

Orchestration only (a cell is scripts/sample/tinygsm/<method>.sh with CACHE_DIR = its set). A job whose name is
queued at one of the sites, whose cells all have results, or that was submitted MAX_TRIES times is not submitted.

Usage (sfm env, login node or the tick job):
  python sweep.py --stage prep              # CPU job: evaluation sets + dictionaries (databench/tinygsm), check_data.py
  python sweep.py --stage sync              # code + evaluation sets -> ch2263
  python sweep.py --stage tick [--sites g3,desa] [--only RE] [--smoke] [--dry-run]
      pulls ch2263's results, then submits jobs while a site has fewer than MAX_PENDING of ours pending;
      exit code 3 while a cell has no result
      --smoke: 4 sampling steps, outputs/<NAME>_smoke (a test of the pipeline; --only picks the jobs)
"""
import argparse
import collections
import glob
import importlib.util
import os
import re
import shlex
import subprocess
import time

import simple_slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'tinygsm_self_corr_finetune_tinygsm_memorization'
EXP = f'{REPO}/experiments/{NAME}'
OUT = f'{REPO}/outputs/{NAME}'
ENV = '/home/sc3379/anaconda3/envs/sfm'
SRC = '/share/desa/nfs01/sc3379/workspace/research/sfm_output/tinygsm_self_corr_finetune_tinygsm'   # the source runs
RELEASE = '/share/desa/nfs02/sc3379/sfm_home/s-flm_release/tinygsm'   # HF jdeschena/s-flm tinygsm/: step 0
DATA = '/share/desa/nfs02/sc3379/workspace/research/self_corr_data_cache'   # HF FrankCCCCC/self_corr_data_cache
TINYGSM = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'   # TinyGSM as dataloader.py prepares it
SETS = f'{DATA}/tinygsm_subsample'   # the evaluation sets and dictionaries (databench/tinygsm)
# ch2263
SSH = 'ssh -o BatchMode=yes -o ConnectTimeout=30 -i /home/sc3379/.ssh/unicorn_internal'
CH_HOST = 'ch2263@unicorn-login-02.coecis.cornell.edu'
G3_HOST = 'ch2263@g3-login-01.coecis.cornell.edu'   # G3's own login node: `-M g3` from unicorn needs the Slurm database
CH = '/home/ch2263/syc_workspace'
CH_REPO = f'{CH}/s-flm-sctask'   # copy of this checkout's code (--stage sync)
CH_SETS = f'{CH}/self_corr_data_cache/tinygsm_subsample'
CH_PUSH = f'{CH}/{NAME}_ckpts'   # <run>/c-<step>/: the checkpoints that ch2263's jobs read
CODE = '*.py requirements.txt callbacks configs data databench models numeric optims random_features scripts trainer'

# Sites, in the order the tick serves them (--sites). Every job: 1 GPU, 8 hours (a job takes 1 to 5).
# yu-compute-01, ellis-compute-02: they cannot read /share/desa, a job there ends at once, without a log;
# kuleshov-compute-01, nikola-compute-12: one of their 3090s died ("CUDA error: unspecified launch failure",
# 2026-12-23 03:00 and 12:13) and jobs that get it fail at CUDA initialization
BROKEN = 'yu-compute-01,ellis-compute-02,kuleshov-compute-01,nikola-compute-12'
# partition `gpu`: its idle GPUs are on nodes with few CPUs and little memory left; a job uses one core and ~5 GB
IDLE = dict(requeue=True, cpus_per_task=1, mem='8G')
LOCAL = {   # sc3379's: simple_slurm arguments
  'desa': dict(partition='desa', exclude='desa-compute-01'),   # not the 2080 Ti node
  # desa too: a job that waited for an idle GPU only would keep its cells from desa meanwhile
  # not unicorn-compute-01: 2080 Tis beside its A40s
  'gpu': dict(IDLE, partition='desa,gpu', constraint='a6000|6000ada|a5000|a40|l40s|a5500|blackwell|6000maxq',
              exclude=f'{BROKEN},unicorn-compute-01'),
  # not snavely-compute-02: it has the feature a100 and A6000s too
  'fp64': dict(IDLE, partition='gpu', constraint='a100|h100|h200', exclude=f'{BROKEN},snavely-compute-02')}
REMOTE = {   # ch2263's: (login node, sbatch arguments). nlplarge only: nlplarge-claire-highpri preempts ch2263's own
  # sessions. G3: the B200 node whose scratch holds the env (the B300s' sm_103 breaks the env's Triton)
  'ch': (CH_HOST, '--partition=nlplarge --nodelist=nlplarge-compute-01 --gres=gpu:1'),
  'g3': (G3_HOST, '--account=claire --qos=claire --partition=g3 --nodelist=g3-compute-17 --gres=gpu:nvidia_b200:1')}
FLOAT64 = ('g3', 'fp64', 'ch')   # the sites whose GPUs are fast in float64
MAX_PENDING = {'g3': 2, 'fp64': 4, 'ch': 2, 'desa': 8, 'gpu': 40}   # our pending jobs per site
# `ch`: other nlplarge users hold its A100s (2026-12-23: estimated start Dec 25 16:10), so few jobs wait there
SITES = 'g3,fp64,ch,desa,gpu'
MAX_TRIES = 3   # submissions of a job
DOWN = set()   # sites whose squeue failed in this call


def load_source():
  """sweep.py of the source experiment: METHODS (script stem, release checkpoint, {sampler: knobs}), runs(), CKPTS"""
  spec = importlib.util.spec_from_file_location(
    'source', f'{REPO}/experiments/tinygsm_self_corr_finetune_tinygsm/sweep.py')
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


source = load_source()
SAMPLING_STEPS = 180
HARD_SUBSET = {'duo': 'hard_subset_duo', 'sfm': 'hard_subset_sflm'}   # the model's own hard subset
PAPER_SC = {'duo': '_a-sc_g-1.0_t-0.5_', 'sfm': '_a-sc_g-1.0_t-1.0_'}   # the paper's self-correction arm: gamma, tau
PAPER_W = ('w-0.0', 'w-0.5')   # the paper's DUO evidence weights
PAPER_STEP = 10_000   # the fine-tuning steps of the paper's Table

LOCAL_HEADER = f'''export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH={ENV}/bin:$PATH
export TMPDIR=/home/sc3379/tmp/tgmem_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {REPO}
'''
REMOTE_HEADER = {   # TMPDIR short: a long one overflows the dataloader workers' AF_UNIX socket path
  'ch': f'''#!/bin/bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash WANDB_MODE=offline
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=/home/ch2263/miniconda3/envs/sfm/bin:$PATH
export HF_HOME={CH}/s-flm-tgsft_hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; unset HF_DATASETS_CACHE
export TMPDIR=/scratch/ch2263/t/$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {CH_REPO}
''',
  'g3': f'''#!/bin/bash
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash WANDB_MODE=offline PATH=/scratch/ch2263/envs/sfm/bin:$PATH
export HF_HOME={CH}/s-flm-tgsft_hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; unset HF_DATASETS_CACHE
export TMPDIR=/scratch/ch2263/tmp/tgmem_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {CH_REPO}
'''}
# DUO with an evidence weight decodes through several float64 [batch, length, vocabulary] tensors: the source
# experiment's batch 32 needs more than the 24 GB of an A5000, which gets 16
GPU = '''HOST="$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"; echo $HOST
DUO_BATCH=$(( $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) > 40000 ? 32 : 16 ))
'''


def tier(job):
  """0: the paper's arms, run first (setup.md): init, ctrl and the paper's sc arm; DUO with w in {0, 0.5}.
  Then the rest: 1 = the other sc arms at those evidence weights, 2 = DUO's other evidence weights."""
  run, method, _, sampler = job
  if method == 'duo' and not sampler.endswith(PAPER_W):
    return 2
  return 0 if '_a-sc_' not in run or PAPER_SC[method] in run else 1


def in_paper(job):
  return tier(job) == 0


def needs_float64(job):
  return job[1] == 'sfm' and job[3] == 'e1'


def slow(job):
  """DUO e2 with an evidence weight decodes the posterior at every step: ~2 h per cell, twice the other cells"""
  return job[1] == 'duo' and job[3].startswith('e2') and not job[3].endswith('w-0.0')


def rank(job):
  """the order of the jobs: by tier; in the last tier DUO's e2 jobs before its e1 jobs (in e1 the evidence weight
  only enters the last sampling step, so those cells repeat the same sampling: they come last); then the release and
  the 10k-step checkpoints (the paper's Table) before the other steps"""
  return tier(job), tier(job) == 2 and job[3].startswith('e1'), job[2] not in (0, PAPER_STEP)


def jobs():
  """every job (run, method, step, sampler), in the order they are run (rank)"""
  out = [(f'm-{m}_init', m, 0, sampler) for m, (_, _, samplers) in source.METHODS.items() for sampler in samplers]
  out += [(run, m, step, sampler) for step in source.CKPTS for run, (m, *_) in source.runs().items()
          for sampler in source.METHODS[m][2]]
  return sorted(out, key=rank)


def name(job):
  run, _, step, sampler = job
  return f'{NAME}_{run}_c-{step}_{sampler}'


def sets(method, step):
  """{evaluation set: its folder under tinygsm_subsample} of a checkpoint"""
  hard = {'hard_subset': HARD_SUBSET[method]} if step and method in HARD_SUBSET else {}
  return {'tinygsm_train': 'tinygsm_train', **hard}


def result(run, step, evaluation_set, sampler, out=OUT):
  return f'{out}/{run}/eval/c-{step}/{evaluation_set}/{sampler}/results.json'


def missing(job, args):
  """the evaluation sets of a job without a result here"""
  run, method, step, sampler = job
  return [s for s in sets(method, step) if not os.path.exists(result(run, step, s, sampler, args.out))]


def commands(job, checkpoint, out, sets_dir, args):
  """The sample-script calls of the job's missing cells; each also skips itself if its result exists where it runs
  (a requeued job), and notes its node and GPU in host.txt."""
  run, method, step, sampler = job
  stem, _, samplers = source.METHODS[method]
  knobs = samplers[sampler] + (' EVAL_BS=$DUO_BATCH' if method == 'duo' else '')
  text = ''
  for evaluation_set in missing(job, args):
    ev = os.path.dirname(result(run, step, evaluation_set, sampler, out))
    text += (f'[ -f {ev}/results.json ] || {{ {knobs} STEPS={args.sampling_steps} DEVICES=1 '
             f'CKPT_PATH={checkpoint} OUTPUT_DIR={ev} CACHE_DIR={sets_dir}/{sets(method, step)[evaluation_set]} '
             f'bash scripts/sample/tinygsm/{stem}.sh && echo $HOST > {ev}/host.txt; }}\n')
  return text


def checkpoint(job):
  run, method, step, _ = job
  return glob.glob(f'{SRC}/{run}/checkpoints/*-{step}.ckpt')[0] if step else f'{RELEASE}/{source.METHODS[method][1]}'


def ssh(host, cmd, stdin=None):
  """Run `cmd` in a login shell of ch2263 on a login node."""
  return subprocess.run(f'{SSH} {host} {shlex.quote("bash -lc " + shlex.quote(cmd))}', shell=True, input=stdin,
                        capture_output=True, text=True, check=True).stdout


def rsync(src, dest):
  subprocess.run(f'rsync -a --mkpath -e {shlex.quote(SSH)} {src} {CH_HOST}:{dest}/', shell=True, check=True)


def submit(site, job, args):
  """Submit the job at the site; returns its Slurm id."""
  log = f'{name(job)}_%j.log'
  if site in LOCAL:
    body = LOCAL_HEADER + GPU + commands(job, checkpoint(job), args.out, SETS, args)
  else:   # the checkpoint goes to ch2263's /home first (rsync copies nothing if it is there)
    pushed = f'{CH_PUSH}/{job[0]}/c-{job[2]}'
    if not args.dry_run:
      rsync(checkpoint(job), pushed)
    body = REMOTE_HEADER[site] + GPU + commands(job, f'{pushed}/{os.path.basename(checkpoint(job))}',
                                                f'{CH_REPO}/outputs/{os.path.basename(args.out)}', CH_SETS, args)
  if args.dry_run:
    return print(f'--- {name(job)} ({site})\n{body}')
  if site in LOCAL:   # the site goes in the job's comment, for queued_jobs
    slurm = simple_slurm.Slurm(**{
      'job_name': name(job), 'comment': site, 'gres': 'gpu:1', 'ntasks': 1, 'cpus_per_task': 4, 'mem': '24G',
      'time': '08:00:00', 'output': f'{EXP}/logs/{log}', **LOCAL[site]})
    return slurm.sbatch(body, shell='/bin/bash', verbose=False)
  host, resources = REMOTE[site]
  return ssh(host, f'sbatch --parsable {resources} --cpus-per-task=4 --mem=24G --time=08:00:00 --requeue '
                   f'--job-name={name(job)} --output={CH_REPO}/experiments/{NAME}/logs/{log}', body).strip()


def queued_jobs(sites):
  """{job name: [(site, state)]} of ours at the sites; a ch2263 site whose squeue fails goes into DOWN"""
  out = subprocess.run(['squeue', '--me', '-h', '-o', '%j %T %k'], capture_output=True, text=True, check=True).stdout
  queued = collections.defaultdict(list)
  for job, state, comment in (line.split()[:3] for line in out.splitlines()):
    site = 'desa' if comment == '(null)' else comment   # the site is the job's comment; the first jobs have none
    if site in sites:
      queued[job].append((site, state))
  for site in sites:
    if site in REMOTE:
      try:
        lines = ssh(REMOTE[site][0], 'squeue -u ch2263 -h -o "%j %T"').splitlines()
      except subprocess.CalledProcessError:
        print(f'{site}: squeue failed, no submission there')
        DOWN.add(site)
        continue
      for job, state in (line.split() for line in lines):
        queued[job].append((site, state))
  return queued


def pull(args):
  subprocess.run(f"rsync -a --ignore-existing --prune-empty-dirs --include='*/' --include=results.json "
                 f"--include=host.txt --exclude='*' -e {shlex.quote(SSH)} "
                 f'{CH_HOST}:{CH_REPO}/outputs/{os.path.basename(args.out)}/ {args.out}/', shell=True, check=True)


def clean(todo, queued):
  """Delete ch2263's copy of each checkpoint that no job queued at its sites reads: its /home has a quota."""
  needed = {f'{job[0]}/c-{job[2]}' for job in todo if any(site in REMOTE for site, _ in queued.get(name(job), []))}
  unused = [d for d in ssh(CH_HOST, f'cd {CH_PUSH} && ls -d */c-* 2> /dev/null || true').split() if d not in needed]
  if unused:
    ssh(CH_HOST, f'cd {CH_PUSH} && rm -rf ' + ' '.join(unused))


def tick(args):
  """Pull the results of ch2263; per site, submit its next jobs while fewer than MAX_PENDING of ours are pending
  there. Returns the number of jobs with a cell to do."""
  sites = args.sites.split(',')
  remote = bool(set(sites) & set(REMOTE))
  if remote:
    pull(args)
  todo = [job for job in jobs() if missing(job, args)]
  queued = queued_jobs(sites)
  tries = {}   # {job name: submissions so far}
  if os.path.exists(f'{EXP}/logs/submitted.txt'):
    with open(f'{EXP}/logs/submitted.txt') as f:
      for line in f:
        tries[line.split()[3]] = tries.get(line.split()[3], 0) + 1
  given_up = [name(job) for job in todo if tries.get(name(job), 0) >= MAX_TRIES and name(job) not in queued]
  states = [entry for job in todo for entry in queued.get(name(job), [])]   # (site, state) of the queued jobs
  for site in sites:
    if site in DOWN:
      continue
    pending = states.count((site, 'PENDING'))
    if site in FLOAT64:   # S-FLM e1: only at these sites, which take it first within each tier
      order = sorted(todo, key=lambda job: (tier(job), not needs_float64(job)))
    else:   # desa's jobs are never preempted, partition gpu's are: at equal rank desa takes the slow jobs first,
      # the idle GPUs take them last
      order = sorted((job for job in todo if not needs_float64(job)),
                     key=lambda job: (*rank(job), slow(job) != (site == 'desa')))
    for job in order:
      if pending >= MAX_PENDING[site]:
        break
      # g3's GPU is ours at once: it also takes a job that only waits for a GPU at fp64 or ch (once started, that
      # one skips the cells it finds done)
      entries = queued.get(name(job), [])
      waits = site == 'g3' and all(entry in (('fp64', 'PENDING'), ('ch', 'PENDING')) for entry in entries)
      if entries and not waits or name(job) in given_up or not re.search(args.only, name(job)):
        continue
      try:
        job_id = submit(site, job, args)
      except subprocess.CalledProcessError as error:   # e.g. ch2263's quota at the copy of a checkpoint
        print(f'{site}: {error}; no more submission there')
        break
      queued[name(job)].append((site, 'PENDING'))
      states.append((site, 'PENDING'))
      pending += 1
      if job_id and not args.smoke:
        with open(f'{EXP}/logs/submitted.txt', 'a') as f:
          f.write(f'{time.strftime("%F %T")} {site} {name(job)} {job_id}\n')
      print(site, name(job), job_id, flush=True)
  if remote and not args.dry_run and not args.smoke:
    clean(todo, queued)
  count = ', '.join(f'{site} {states.count((site, "RUNNING"))} + {states.count((site, "PENDING"))}' for site in sites)
  print(time.strftime('%F %T'), f'jobs to do: {len(todo)} of {len(jobs())}; running + pending: {count}; '
        f'given up after {MAX_TRIES} tries: {len(given_up)} {given_up[:5]}', flush=True)
  return len(todo)


def prep():
  """CPU job: the evaluation sets and the dictionaries under SETS, then their checks."""
  data = f'--self_corr_data_cache {DATA}'
  body = f'''export PATH={ENV}/bin:$PATH HF_HUB_OFFLINE=1
cd {REPO}
set -e
python -m databench.tinygsm.dict_builder {data} --tinygsm_cache_dir {TINYGSM} --num_workers 32
python -m databench.tinygsm.tinygsm_train_subsample {data} --tinygsm_cache_dir {TINYGSM}
python -m databench.tinygsm.hard_subset_subsample {data}
python experiments/{NAME}/check_data.py
'''
  slurm = simple_slurm.Slurm(job_name=f'{NAME}_prep', partition='default_partition', constraint='avx2', ntasks=1,
                             cpus_per_task=32, mem='96G', time='04:00:00', output=f'{EXP}/logs/prep_%j.log')
  print('prep', slurm.sbatch(body, shell='/bin/bash', verbose=False))


def sync():
  """Copy the code and the evaluation sets to ch2263's /home."""
  subprocess.run(f'cd {REPO} && rsync -aR --mkpath -e {shlex.quote(SSH)} {CODE} {CH_HOST}:{CH_REPO}/', shell=True,
                 check=True)
  rsync(' '.join(f'{SETS}/{folder}' for folder in ('tinygsm_train', *HARD_SUBSET.values())), CH_SETS)
  ssh(CH_HOST, f'mkdir -p {CH_REPO}/experiments/{NAME}/logs {CH_REPO}/outputs/{NAME} {CH_REPO}/outputs/{NAME}_smoke '
               f'{CH_PUSH}')


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', choices=('prep', 'sync', 'tick'), required=True)
  ap.add_argument('--sites', default=SITES)
  ap.add_argument('--only', default='', help='tick: regex on the job name')
  ap.add_argument('--smoke', action='store_true')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  args.out, args.sampling_steps = (f'{OUT}_smoke', 4) if args.smoke else (OUT, SAMPLING_STEPS)
  os.makedirs(f'{EXP}/logs', exist_ok=True)
  if args.stage == 'prep':
    return prep()
  if args.stage == 'sync':
    return sync()
  raise SystemExit(3 if tick(args) else 0)


if __name__ == '__main__':
  main()
