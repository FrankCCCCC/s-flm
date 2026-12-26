#!/usr/bin/env python
"""tinygsm_self_corr_finetune_opencode_fast (setup.md): SFT (ctrl) vs self-correction (sc) fine-tuning on OpenCoder
for 6k steps, from the TinyGSM releases already fine-tuned on OpenCoder; pass@1 on HumanEval and 1,000 held-out problems.

Stages, all submitted at once and chained by dependencies (a stage whose predecessor failed is dropped from the queue):
  fetch   the init checkpoints (method x seed) from Hugging Face
  passk   DUO / S-FLM, per seed: 5 answers per training problem with the init checkpoint, one array task per pool chunk
  hard    the method's and seed's pass@5 = 0 subset from them (databench/opencoder/hard_subset.py)
  train   m-<method>_d-<all|hard>_a-<arm>_s-<seed>; arm ctrl / sc_g-<gamma>_t-<tau>; MDLM and AR: all, ctrl
  eval    <run>/eval/c-<step>/<sampler>_<humaneval|heldout>/results.json, a job per checkpoint; step 0 is the run
          m-<method>_init_s-<seed>; S-FLM's e1 (float64 velocity over the vocabulary, slow) in a job of its own
Runs are written to OUT. The pool of training problems comes from ../owt_tinygsm_code_self_corr_finetune_fast/launch_finetune.sh.

Orchestration only: a job that is queued or whose outputs exist is skipped, so a rerun submits what is missing; a
resubmitted training resumes from its last.ckpt. ../owt_self_corr_finetune_opencode_fast/sweep.py differs only in the
constants of the first block.

Usage (sfm env, login node): python sweep.py --partition desa [--gpus 2] [--dry_run]
"""
import argparse
import glob
import itertools
import json
import os
import subprocess

import simple_slurm

NAME = 'tinygsm_self_corr_finetune_opencode_fast'
TOKENIZER, LENGTH = 'HuggingFaceTB/SmolLM-135M', 512
BATCH = (32, 16, 32), (16, 8, 16)   # per-GPU batch of training, evaluation, pass@5 on > 40 GB cards / smaller ones
INIT_DIR = 'tinygsm_opencode_finetune'   # in HF
HARD_DIR = 'tinygsm_pretrained/opencode_finetune/hard_k5_seed{}'
POOL = '/share/desa/nfs02/sc3379/sfm_home/outputs/tinygsm_opencode_finetune/pool_k5'   # as in launch_finetune.sh
CKPT = {   # final-step SFT checkpoint of each seed: the init and the hard subset's model
  'duo': {1: 'ep690_step155000_val0.1096', 2: 'ep690_step155000_val0.1108', 3: 'ep690_step155000_val0.1057'},
  'sfm': {1: 'ep690_step155000_val0.7227', 2: 'ep468_step105000_val0.3380', 3: 'ep311_step70000_val0.3732'},
  'mdlm': {1: 'ep690_step155000_val0.1205', 2: 'ep690_step155000_val0.1220', 3: 'ep468_step105000_val0.1021'},
  'ar': {1: 'ep133_step30000_val0.1501', 2: 'ep133_step30000_val0.1500', 3: 'ep133_step30000_val0.1505'},
}

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = f'/share/desa/nfs02/experiments/owt_tinygsm_code_self_corr_finetune_fast/{NAME}'
ENV = '/home/sc3379/anaconda3/envs/sfm'
HF = 'FrankCCCCC/owt_tinygsm_code_countdown_finetune'
INIT = f'/share/desa/nfs02/sc3379/sfm_home/{HF.split("/")[1]}'   # local copy of the init checkpoints
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'   # as in launch_finetune.sh
HARD = '/share/desa/nfs02/sc3379/sfm_home/self_corr_data_cache'
EXCLUDE = {'sfm': 'desa-compute-01,kuleshov-compute-03'}   # 48 GB cards only: its schedule refits per micro-batch
EXCLUDE_DEFAULT = 'desa-compute-01'   # 2080 Ti

SEEDS = (1, 2, 3)
GAMMAS = (1.0, 0.9)
TAUS = (0.5, 0.8, 1.0)
MAX_STEPS, CKPT_EVERY, WARMUP = 6_000, 1_000, 500
SAMPLING_STEPS = 256
TEST = {'humaneval': ('DATA=humaneval', ''),   # sample-script knob, hydra override
        'heldout': ('DATA=opencoder-heldout', 'data.heldout_size=1000')}
W = (0.0, 0.4, 0.45, 0.5, 1.0)   # DUO evidence weight: e1 sampler.last_step_evidence, e2 sampler.posterior_decode_weight
SAMPLERS = {   # {method: {sampler: (sample-script knobs, hydra overrides)}}
  'duo': {**{f'e1_w-{w}': ('TEMPERATURE=1.0', f'sampler.noise_removal=greedy sampler.last_step_evidence={w}') for w in W},
          **{f'e2_w-{w}': ('TEMPERATURE=1e-3', f'sampler.noise_removal=greedy sampler.posterior_decode={w != 0} '
                                               f'sampler.posterior_decode_weight={w}') for w in W}},
  'sfm': {'e1': ('TOPK_VELOCITY=-1', ''), 'e2': ('TOPK_VELOCITY=1', '')},   # exact velocity, greedy last step
  'mdlm': {'e1': ('TEMPERATURE=1.0', 'sampler.noise_removal=greedy'),
           'e2': ('TEMPERATURE=1e-3', 'sampler.noise_removal=greedy')},
  'ar': {'e1': ('TEMPERATURE=1.0', ''), 'e2': ('GREEDY=True', '')},
}
PASSK_SAMPLER = {'duo': 'e2_w-0.0', 'sfm': 'e2'}
SC = ("training.self_correction=True training.self_correction_target=argmax training.self_correction_gamma={} "
      "'training.self_correction_ramp=[0,0]' training.self_correction_tau={}")

HEADER = f'''export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline PATH={ENV}/bin:$PATH
export TMPDIR=/home/sc3379/tmp/{NAME}_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf $TMPDIR' EXIT
cd {REPO}
'''
GPU_HEADER = HEADER + f'''MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ $MEM -gt 40000 ]; then BS={BATCH[0][0]} EBS={BATCH[0][1]} PBS={BATCH[0][2]}; else BS={BATCH[1][0]} EBS={BATCH[1][1]} PBS={BATCH[1][2]}; fi
'''


def init_file(m, seed):
  return f'{INIT_DIR}/{m}_seed{seed}/checkpoints/{CKPT[m][seed]}.ckpt'


def runs():
  """{run: (method, data, seed, training overrides)}, S-FLM first (it has fewer GPUs to choose from)"""
  arms = {'ctrl': '', **{f'sc_g-{g}_t-{t}': SC.format(g, t) for g in GAMMAS for t in TAUS}}
  out = {f'm-{m}_d-{data}_a-{arm}_s-{seed}': (m, data, seed, knobs)
         for m in ('sfm', 'duo') for seed in SEEDS for data in ('all', 'hard') for arm, knobs in arms.items()}
  return out | {f'm-{m}_d-all_a-ctrl_s-{seed}': (m, 'all', seed, '') for m in ('mdlm', 'ar') for seed in SEEDS}


def train_cmd(run, gpus):
  m, data, seed, knobs = runs()[run]
  return f'''python experiment.py {OUT}/{run} {NAME} {run}
LR=1e-4 WARMUP={WARMUP} SEED={seed} MAX_EPOCHS=-1 DEVICES={gpus} GLOBAL_BATCH=512 PER_GPU_BS=$BS SEQ_LEN={LENGTH} \\
  NUM_WORKERS=2 INIT_CKPT={INIT}/{init_file(m, seed)} OUTPUT_DIR={OUT}/{run} RUN_NAME={run} WANDB_GROUP={NAME} \\
  CACHE_DIR={f"{HARD}/{HARD_DIR.format(seed)}/{m}" if data == "hard" else CACHE} \\
  bash scripts/train/code/{m}.sh data.tokenizer_name_or_path={TOKENIZER} data.heldout_size=1000 \\
  ++trainer.max_steps={MAX_STEPS} ++callbacks.epochs.every_n_epochs=0 ++callbacks.epochs.every_n_train_steps={CKPT_EVERY} \\
  ++wandb.project={NAME} {knobs}
'''


def sample_cmd(m, sampler, test, ckpt, out, batch, cache=CACHE, seed=1):
  (knobs, extra), (data, over) = SAMPLERS[m][sampler], TEST[test]
  return (f'[ -f {out}/results.json ] || {knobs} {data} CKPT_PATH={ckpt} OUTPUT_DIR={out} SEQ_LEN={LENGTH} SEED={seed} '
          f'STEPS={SAMPLING_STEPS} EVAL_BS={batch} CACHE_DIR={cache} bash scripts/sample/code/{m}.sh '
          f'data.tokenizer_name_or_path={TOKENIZER} {over} {extra}\n')


def eval_cmds(run, m, step, ckpt, samplers):
  """The cells of a checkpoint without a results.json"""
  cells = {f'{OUT}/{run}/eval/c-{step}/{s}_{t}': (s, t) for s, t in itertools.product(samplers, TEST)}
  return ''.join(sample_cmd(m, s, t, ckpt, out, '$EBS') for out, (s, t) in cells.items()
                 if not os.path.exists(f'{out}/results.json'))


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--partition', required=True)
  ap.add_argument('--gpus', type=int, default=2, choices=(1, 2, 4, 8), help='GPUs per training job')
  ap.add_argument('--dry_run', action='store_true')
  args = ap.parse_args()
  logs = f'{REPO}/experiments/{NAME}/logs'
  if not args.dry_run:
    os.makedirs(logs, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
  queued = dict(line.split() for line in subprocess.run(
    ['squeue', '--me', '-h', '-o', '%j %F'], capture_output=True, text=True, check=True).stdout.splitlines())

  def submit(job, body, after=None, gpus=0, m=None, **kw):
    """Submit `job` unless it is queued, to start once the job `after` has succeeded; returns its id."""
    job = f'{NAME}_{job}'
    if job in queued:
      return queued[job]
    if after:
      kw |= {'dependency': f'afterok:{after}', 'kill_on_invalid_dep': 'yes'}
    if gpus:
      kw |= {'gres': f'gpu:{gpus}'}
    kw = {'job_name': job, 'partition': args.partition, 'exclude': EXCLUDE.get(m, EXCLUDE_DEFAULT), 'ntasks': 1,
          'cpus_per_task': 4 * max(gpus, 1), 'mem': f'{48 * max(gpus, 1)}G', 'time': '7-00:00:00', **kw}
    body = (GPU_HEADER if gpus else HEADER) + body
    if args.dry_run:
      print(f'--- {kw}\n{body}')
      return f'<{job}>'
    log = f'{logs}/{job}_%A_%a.log' if 'array' in kw else f'{logs}/{job}_%j.log'
    i = simple_slurm.Slurm(output=log, **kw).sbatch(body, shell='/bin/bash', verbose=False)
    print(job, i)
    return i

  files = [init_file(m, s) for m in CKPT for s in SEEDS]
  fetch = None if all(os.path.exists(f'{INIT}/{f}') for f in files) else submit(
    'fetch', f'huggingface-cli download {HF} {" ".join(files)} --local-dir {INIT}\n')

  hard = {}   # {(method, seed): id of the job building its subset, None if the subset exists}
  chunks = json.load(open(f'{POOL}/pool.json'))['chunks'] if os.path.exists(f'{POOL}/pool.json') else 0
  assert chunks or args.dry_run, f'no {POOL}/pool.json: run launch_finetune.sh'
  for m, seed in itertools.product(PASSK_SAMPLER, SEEDS):
    out, passk = f'{HARD}/{HARD_DIR.format(seed)}/{m}', f'{OUT}/m-{m}_init_s-{seed}/passk_k5'
    hard[m, seed] = None
    if os.path.exists(f'{out}/hard.json'):
      continue
    missing = [str(c) for c in range(chunks) if not os.path.exists(f'{passk}/c{c:03d}/results.json')]
    after = submit(f'm-{m}_s-{seed}_passk', 'C=$(printf c%03d $SLURM_ARRAY_TASK_ID)\n' + sample_cmd(
      m, PASSK_SAMPLER[m], 'heldout', f'{INIT}/{init_file(m, seed)}', f'{passk}/$C', '$PBS', f'{POOL}/$C', seed),
      fetch, 1, m, array=','.join(missing)) if missing else None
    hard[m, seed] = submit(
      f'm-{m}_s-{seed}_hard', f'python databench/opencoder/hard_subset.py hard --pool {POOL} --passk {passk} --out {out} '
      f'--cache_dir {CACHE} --tokenizer {TOKENIZER} --length {LENGTH}\n', after)

  def evaluate(run, m, step, ckpt, after):
    for group in (['e1'], ['e2']) if m == 'sfm' else (list(SAMPLERS[m]),):
      cmds = eval_cmds(run, m, step, ckpt, group)
      if cmds:
        submit(f'{run}_eval{"_" + group[0] if m == "sfm" else ""}_c-{step}', cmds, after, 1, m)

  for m, seed in itertools.product(CKPT, SEEDS):
    evaluate(f'm-{m}_init_s-{seed}', m, 0, f'{INIT}/{init_file(m, seed)}', fetch)
  for run, (m, data, seed, _) in runs().items():
    done = glob.glob(f'{OUT}/{run}/checkpoints/*_step{MAX_STEPS}_*.ckpt')
    train = None if done else submit(f'{run}_train', train_cmd(run, args.gpus),
                                     hard[m, seed] if data == 'hard' else fetch, args.gpus, m)
    for k in range(CKPT_EVERY, MAX_STEPS + 1, CKPT_EVERY):   # oldest file of a step: a run resumed at a checkpoint
      evaluate(run, m, k, f'$(ls -tr {OUT}/{run}/checkpoints/*_step{k}_*.ckpt | head -1)', train)   # step saves a copy


if __name__ == '__main__':
  main()
