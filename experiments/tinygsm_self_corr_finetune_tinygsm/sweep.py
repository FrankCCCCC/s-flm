#!/usr/bin/env python
"""tinygsm_self_corr_finetune_tinygsm (setup.md): SFT (ctrl) vs self-correction (sc) fine-tuning of the released
TinyGSM checkpoints of DUO, S-FLM, MDLM and AR; pass@1 on the GSM8K test set.

Runs   m-<method>_d-<data>_a-<arm>_s-<seed>: 30k steps from the release, LR 1e-4, global batch 512
  data   all: TinyGSM / hard: the method's pass@5 = 0 subset (DUO and S-FLM only)
  arm    ctrl: original loss / sc_g-<gamma>_t-<tau>: self-correction (argmax target), share gamma, schedule sampling tau
Evals  <run>/eval/c-<step>/<sampler>_n-<sampling steps>/results.json at checkpoint steps 0 (the release, run
       m-<method>_init), 5k, 10k, 20k, 30k; samplers e1 / e2 of setup.md, DUO's with each evidence weight w

Orchestration only, on EPFL Run:AI (project PROJECT): one job per run, and the Run:AI login lasts 1 h, so nothing can
be submitted when a checkpoint appears. A job (jobs/<job>.sh, after the prep job) is a worker (worker.sh): it runs the
first task of jobs/tasks.txt that has work left and that no job is running, then the next one. The tasks, in order:
  <run>.train     the training (scripts/train/tinygsm/<stem>.sh), which also evaluates each of its checkpoints once it
                  is saved, with FIRST sampling steps (scripts/sample/tinygsm/<stem>.sh, on the training's first GPU);
                  the runs of PRIORITY first
  <run>.eval-<step>   the evals missing of a checkpoint of a trained run
A task logs to logs/<job of its run>.log; a preempted run resumes from its last.ckpt. A job that is queued is not
submitted again; a run whose outputs exist has no task.

Usage (any python 3, login node, after `runai login`):
  python sweep.py --stage prep [--dry-run]               # CPU job: release, hard subsets, data caches (prep_data.sh)
  python sweep.py --stage train [--gpus 1] [--only RE] [--dry-run]   # the tasks + a job per unfinished run (RE: of
                                                                      # these runs only; '^$' rewrites the tasks only)
  python sweep.py --stage eval [--dry-run]               # the release (step 0) + the evals missing of saved checkpoints
"""
import argparse
import glob
import os
import re
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'tinygsm_self_corr_finetune_tinygsm'
EXP = f'{REPO}/experiments/{NAME}'
OUT = f'{REPO}/outputs/{NAME}'
S = '/mnt/lidiap-alignai/scratch/yctang'
ENV = f'{S}/conda/envs/sfm'   # prep_env.sh
RELEASE = f'{S}/syc_workspace/sfm_home/s-flm_release/tinygsm'   # HF jdeschena/s-flm tinygsm/
CACHE = f'{REPO}/data_cache'   # TinyGSM + GSM8K test caches (dataloader.py)
HARD = f'{S}/syc_workspace/sfm_home/self_corr_data_cache'   # HF FrankCCCCC/self_corr_data_cache

PROJECT = 'lidiap-alignai-yctang'
IMAGE = 'docker.io/vllm/vllm-openai@sha256:770fe65b2c73ee74a5c42165cf3433de4048cc2cd9c57a937ca4e35aba5aa87b'
POOL = 'default,h100'   # A100 80 GB, then H100 80 GB
PREP = 'tgsc-prep'   # the prep job; the others wait for the last line of its log

SEEDS = (1, 2, 3)
GAMMAS = (1.0, 0.9, 0.5)
TAUS = (0.5, 0.8, 1.0)
MAX_STEPS = 30_000
CKPTS = (5_000, 10_000, 20_000, 30_000)   # evaluated checkpoints besides the release (step 0)
SAMPLING_STEPS = (4, 8, 16, 32, 64, 128, 180, 1024)
FIRST = 180   # the sampling steps a training evaluates at each checkpoint
TODO_STEPS = (FIRST,)   # the sampling steps still to evaluate: the others were cancelled on Dec 17 (results so far kept)
PRIORITY = (('sfm', 'hard'), ('duo', 'hard'), ('sfm', 'all'))   # (method, data) of the runs to train first, in order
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

HEADER = f'''export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PATH={ENV}/bin:$PATH
export HOME=/home/yctang USER=yctang LOGNAME=yctang PYTHONNOUSERSITE=1 HF_HOME={S}/hf_cache   # the pod's uid has no name
cd {REPO}
'''
WAIT = f'until grep -qs PREP_DONE {EXP}/logs/{PREP}.log; do sleep 60; done   # prep_data.sh\n'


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


def job_name(run):
  """Run:AI job name (lowercase letters, digits, '-') of a run, e.g. tgsc-d-hard-m-duo-a-sc-g0p9-t0p5-s-2: the names
  of the jobs queued on Dec 8, whose scripts (jobs/) were then rewritten for these runs"""
  m, d, a, s = re.fullmatch(r'm-(\w+?)_d-(\w+?)_a-(.+)_s-(\d)', run).groups()
  return f'tgsc-d-{d}-m-{m}-a-{a.replace("_g-", "-g").replace("_t-", "-t").replace(".", "p")}-s-{s}'


def write(path, body):
  """writes a script only if it changes: on this NFS, a job that is running it then dies of 'Stale file handle'"""
  if not os.path.exists(path) or open(path).read() != body:
    with open(path + '.tmp', 'w') as f:
      f.write(body)
    os.replace(path + '.tmp', path)


def submit(job, body, gpus, args):
  if args.dry_run:
    return print(f'--- {job}\n{body}')
  write(f'{EXP}/jobs/{job}.sh', body)
  cmd = ['runai', 'submit', '--name', job, '-p', PROJECT, '--image', IMAGE, '--gpu', str(gpus),
         '--cpu', str(4 * max(gpus, 1)), '--cpu-limit', str(8 * max(gpus, 1)), '--memory', f'{40 * max(gpus, 1)}Gi',
         '--memory-limit', f'{80 * max(gpus, 1)}Gi', '--run-as-uid', '312751', '--run-as-gid', '10459',
         '--supplemental-groups', '86770', '--large-shm', '--backoff-limit', '2',
         '--existing-pvc', 'claimname=lidiap-alignai-scratch,path=/mnt/lidiap-alignai/scratch',
         '--existing-pvc', 'claimname=home,path=/home/yctang'] + (['--node-pools', POOL] if gpus else [])
  cmd += ['--command', '--', '/bin/bash', '-c', f'bash {EXP}/jobs/{job}.sh >> {EXP}/logs/{job}.log 2>&1']
  r = subprocess.run(cmd, capture_output=True, text=True)
  print(job, (r.stdout + r.stderr).strip().splitlines()[0])


def eval_cmds(run, m, step, ckpt, sampling_steps):
  """the sample-script calls of a checkpoint whose results are missing; a failed one does not stop the job"""
  stem, _, samplers = METHODS[m]
  steps = {'': ''} if m == 'ar' else {f'_n-{n}': f'STEPS={n} ' for n in sampling_steps}   # AR: no sampling steps
  cmds = ''
  for suffix, n in steps.items():
    for sampler, knobs in samplers.items():
      ev = f'{OUT}/{run}/eval/c-{step}/{sampler}{suffix}'
      cmds += (f'[ -f {ev}/results.json ] || {knobs} {n}DEVICES=1 CUDA_VISIBLE_DEVICES=0 CKPT_PATH={ckpt} '
               f'OUTPUT_DIR={ev} CACHE_DIR={CACHE} bash scripts/sample/tinygsm/{stem}.sh || echo "FAILED {ev}"\n')
  return cmds


def done(run, m, step):
  return all(os.path.exists(f'{OUT}/{run}/eval/c-{step}/{sampler}{"" if m == "ar" else f"_n-{n}"}/results.json')
             for sampler in METHODS[m][2] for n in TODO_STEPS)


def prep(args, queued):
  if PREP not in queued:
    submit(PREP, HEADER + f'bash {EXP}/prep_data.sh\n', 0, args)


def train(args, queued):
  todo = {run: v for run, v in runs().items() if not all(done(run, v[0], step) for step in CKPTS)}
  order = sorted(todo, key=lambda run: (PRIORITY + (todo[run][:2],)).index(todo[run][:2]))
  os.makedirs(f'{EXP}/jobs/tasks', exist_ok=True)
  tasks = {}   # {script: (job, shell test: work left?, body)}
  for run in order:
    m, data, seed, knobs = todo[run]
    job, out = job_name(run), f'{OUT}/{run}'
    stem, init, samplers = METHODS[m]
    cache = f'{HARD}/tinygsm_pretrained/hard_k5/{m}' if data == 'hard' else CACHE
    last = f'ls {out}/checkpoints/*-{MAX_STEPS}.ckpt > /dev/null 2>&1'
    first = f'{out}/eval/c-*/*{"" if m == "ar" else f"_n-{FIRST}"}/results.json'
    # per-GPU batch 32 (the global batch stays 512): batch 64 takes 47-67 GB of the A100's 80, no room for the evals
    body = f'''python experiment.py {out} {NAME} {run}
train() {{
  {last} && return 0
  {knobs} SEED={seed} LR=1e-4 MAX_STEPS={MAX_STEPS} CKPT_EVERY=5000 FINETUNE_PATH={RELEASE}/{init} DEVICES={args.gpus} \\
    PER_GPU_BS=32 NUM_WORKERS=2 OUTPUT_DIR={out} CACHE_DIR={cache} bash scripts/train/tinygsm/{stem}.sh
}}
train &
TRAIN=$!
ckpt() {{   # <step>: wait for the checkpoint (or the end of the training), print its path
  until ls {out}/checkpoints/*-$1.ckpt > /dev/null 2>&1; do kill -0 $TRAIN 2> /dev/null || break; sleep 60; done
  sleep 120; ls {out}/checkpoints/*-$1.ckpt 2> /dev/null | head -1
}}
'''
    for step in CKPTS:
      body += f'C=$(ckpt {step}); if [ -n "$C" ]; then\n{eval_cmds(run, m, step, "$C", (FIRST,))}fi\n'
    tasks[f'{run}.train.sh'] = (job, f'! {last} || [ $(ls {first} 2> /dev/null | wc -l) -lt {len(samplers) * len(CKPTS)} ]',
                                body + 'wait $TRAIN\n')
  for step in CKPTS:
    for run in order:
      m, out = todo[run][0], f'{OUT}/{run}'
      n, suffix = len(METHODS[m][2]), '' if m == 'ar' else f'_n-{FIRST}'   # of TODO_STEPS
      tasks[f'{run}.eval-{step}.sh'] = (
        job_name(run), f'ls {out}/checkpoints/*-{MAX_STEPS}.ckpt > /dev/null 2>&1 && '
        f'[ $(ls {out}/eval/c-{step}/*{suffix}/results.json 2> /dev/null | wc -l) -lt {n} ]',
        f'C=$(ls {out}/checkpoints/*-{step}.ckpt | head -1)\n' + eval_cmds(run, m, step, '$C', TODO_STEPS))
  if not args.dry_run:
    for script, (_, _, body) in tasks.items():
      write(f'{EXP}/jobs/tasks/{script}', body)
    write(f'{EXP}/jobs/tasks.txt', ''.join(f'{job} {script} {test}\n' for script, (job, test, _) in tasks.items()))
  for run in todo:
    job, body = job_name(run), HEADER + WAIT + f'bash {EXP}/worker.sh\n'
    if job not in queued and re.search(args.only, run):
      submit(job, body, args.gpus, args)
    elif not args.dry_run:
      write(f'{EXP}/jobs/{job}.sh', body)   # a queued job is a worker from its next start


def evaluate(args, queued):
  cells = [(f'm-{m}_init', m, 0, f'{RELEASE}/{init}') for m, (_, init, _) in METHODS.items()]
  for run, (m, *_) in runs().items():
    if job_name(run) not in queued:   # a queued run evaluates its own checkpoints
      for step in CKPTS:
        cells += [(run, m, step, ckpt) for ckpt in glob.glob(f'{OUT}/{run}/checkpoints/*-{step}.ckpt')]
  for run, m, step, ckpt in cells:
    job = f'tgsc-init-m-{m}-k0-e1' if step == 0 else f'{job_name(run)}-c-{step // 1000}'
    if not done(run, m, step) and job not in queued:
      submit(job, HEADER + WAIT + eval_cmds(run, m, step, ckpt, TODO_STEPS), 1, args)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--stage', choices=('prep', 'train', 'eval'), required=True)
  ap.add_argument('--gpus', type=int, default=1, choices=(1, 2, 4, 8), help='GPUs per training run')
  ap.add_argument('--only', default='', help='train: regex on the run name, to submit some runs before others')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  os.makedirs(f'{EXP}/logs', exist_ok=True)
  os.makedirs(f'{EXP}/jobs', exist_ok=True)
  r = subprocess.run(['runai', 'list', 'jobs', '-p', PROJECT], capture_output=True, text=True)
  assert args.dry_run or 'NAME' in r.stdout, 'runai list jobs failed: runai login?'   # not "nothing is queued"
  queued = {l.split()[0] for l in r.stdout.splitlines()
            if l.startswith('tgsc-') and l.split()[1] in ('Pending', 'Running', 'ContainerCreating', 'Init')}
  {'prep': prep, 'train': train, 'eval': evaluate}[args.stage](args, queued)


if __name__ == '__main__':
  main()
