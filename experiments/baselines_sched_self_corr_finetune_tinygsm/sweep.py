#!/usr/bin/env python
"""baselines_sched_self_corr_finetune_tinygsm -- self-correction fine-tuning with schedule sampling (tau) on the hard
problems (pass@K = 0) or on all data, against the original loss, for DUO (NELBO) and S-FLM+trunc+ada (CE) on TinyGSM.
Spec: setup.md, design: EXPERIMENT.md.

Runs (seed 1; 30k steps from the released checkpoint, LR 1e-4, global batch 512): d-<data>_m-<method>_a-<arm>
  data  all: the whole training set / hard: the problems of the pool (make_pool.py) that the init gets right in none
        of K samples (e2 sampler, 180 steps; --stage passk, then --stage hard)
  arm   ctrl (original loss) / sc-g<gamma>-t<tau> (self-correction, argmax target; schedule sampling tau)
  d-all ctrl and tau 1 = the runs of baselines_self_corr_pretrain_tinygsm (same recipe): not rerun.

Site: GCP (Cluster Toolkit Slurm over IAP, code copy GCP_REPO from --sync-code). A training job keeps its checkpoints
on the VM's disk (<run>/checkpoints is a link) and syncs them to BUCKET every 5 minutes; a requeued job resumes from
the last*.ckpt there. supervise.sh (on the controller) moves a pending job through its pools.

ORCHESTRATION ONLY -- calls scripts/{train,sample}/tinygsm/<method>.sh. Idempotent: a job whose output exists or whose
name is queued is skipped.

Usage (sfm env python, from desa):
  python sweep.py --sync-code                    # code + supervise.sh -> GCP
  python sweep.py --stage passk [--dry-run]      # pass@K of the init on the pool chunks
  python sweep.py --stage hard [--dry-run]       # desa compute node: hard sets -> caches on desa and GCP
  python sweep.py --stage train [--dry-run]      # training runs whose data is ready
  python sweep.py --stage eval [--dry-run]       # GSM8K evals of the checkpoints in BUCKET
  python sweep.py --migrate                      # results, logs, step checkpoints -> desa
"""
import argparse
import atexit
import glob
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import textwrap
import time

import simple_slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'baselines_sched_self_corr_finetune_tinygsm'
SFM_HOME = '/share/desa/nfs02/sc3379/sfm_home'
OUT_DESA = f'{SFM_HOME}/outputs/{NAME}'
K = 5   # pass@K (setup.md)
GAMMAS = (1.0, 0.9, 0.5, 0.1)
TAUS = (0.2, 0.5, 0.8, 1.0)
MAX_STEPS = 30000

G = '/home/sc3379_cornell_edu'
GCP_REPO = f'{G}/s-flm-sched'
GOUT = f'{GCP_REPO}/outputs/{NAME}'
REL = f'{G}/sfm_home/s-flm_release/tinygsm'   # the released checkpoints (HF jdeschena/s-flm tinygsm/)
CACHE = f'{G}/sfm_home/data_cache_tgsm'   # the TinyGSM cache (same fingerprint as desa's)
HARD = f'{G}/sfm_home/{NAME}/hard_k{K}'   # <method>/: the cache with the hard problems as its train split
BUCKET = f'gs://slurm-mlslurmhyp84824/bssc'   # pool chunks (data/), checkpoints (<run>/)
SSH = ('ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/home/sc3379/.ssh/google_compute_known_hosts '
       '-o ProxyCommand="/home/sc3379/google-cloud-sdk/bin/gcloud compute start-iap-tunnel %h 22 --listen-on-stdin '
       '--zone us-central1-a --project leave-one-out --verbosity=error" -i /home/sc3379/.ssh/google_compute_engine')
HOST = 'sc3379_cornell_edu@mlslurmhyp-controller'
GCLOUD = '/home/sc3379/google-cloud-sdk/bin/gcloud'
# first pool of each job kind; supervise.sh moves a pending job through the rest
POOL = {'train': 'a100-40g-x8-spot', 'passk': 'a100-80g-x4-use5', 'passk1': 'l4-24g-x1', 'eval': 'a100-40g-x1',
        'eval1': 'a100-40g-x1'}
# VMs every job of which hangs in its first step (one GPU stops: Nov 26 jobs 1336, 1573, rank 2 on a10080gx8nodes-0)
BAD_NODES = 'mlslurmhyp-a10080gx8nodes-0'
CODE = ['*.py', 'configs', 'models', 'numeric', 'callbacks', 'scripts', 'data', 'trainer',
        f'experiments/{NAME}/sweep.py', f'experiments/{NAME}/setup.md', f'experiments/{NAME}/supervise.sh']

SC = "SELF_CORRECTION=True SELF_CORRECTION_TARGET=argmax SELF_CORRECTION_GAMMA={} SELF_CORRECTION_RAMP='[0,0]' " \
     'SELF_CORRECTION_TAU={}'
METHODS = {   # script stem, released checkpoint, (e1, e2) sampler knobs
  'duo': ('duo', f'{REL}/duo.ckpt', ('TEMPERATURE=1.0 NOISE_REMOVAL=greedy', 'TEMPERATURE=1e-3 NOISE_REMOVAL=greedy')),
  'sfm': ('sfm_sphere_dit_truncated_adaptive_no_renorm', f'{REL}/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt',
          ('VELOCITY=exact TOPK_VELOCITY=-1', 'VELOCITY=exact TOPK_VELOCITY=1')),
}
# trained on desa: none since Nov 25 21:30 EST (the 4 d-hard runs g0.9 t0.5 / t0.8 failed within 5 min: on kc-03's
# A5000s every rank restores the release checkpoint onto GPU 0 (~2.7 GB each) -> out of memory; kc-02 has a GPU that
# "requires reset"); they train on GCP
DESA_RUNS = []
PASSK_BS = 96   # eval batch on an 80 GB A100 (DUO at 32: 18 GB)
CHUNKS_PER_JOB = 4
# hard sets from the chunks with results when --stage hard runs, not all of them (user, Nov 25 20:45 EST: d-hard
# asap, ~88 % of DUO's pool and ~75-80 % of S-FLM's done); hard.json lists the chunks used
HARD_PARTIAL = True
STEPS = (10000, 20000, MAX_STEPS)
SAMPLING = (180, 4, 8, 16, 32, 64, 128, 1024)   # sampling steps of the GSM8K evals, in the order they run
PREV = f'{SFM_HOME}/outputs/baselines_self_corr_pretrain_tinygsm'   # d-all ctrl / tau 1 runs and every init eval


def runs():
  """{run: (method, data, knobs)}; d-all ctrl and tau 1 are baselines_self_corr_pretrain_tinygsm's runs"""
  out = {}
  for data in ('hard', 'all'):
    for m in METHODS:
      arms = {'ctrl': ''} if data == 'hard' else {}
      arms.update({f'sc-g{g}-t{t}': SC.format(g, t) for g in GAMMAS for t in TAUS if data == 'hard' or t < 1})
      out.update({f'd-{data}_m-{m}_a-{a}': (m, data, knobs) for a, knobs in arms.items()})
  return out


def sh(cmd, stdin=None, timeout=600):
  """Run `cmd` on the GCP controller."""
  return subprocess.run(f'{SSH} {HOST} {shlex.quote(cmd)}', shell=True, input=stdin, capture_output=True, text=True,
                        timeout=timeout)


def listing(cmd):
  """sh() output split, or None when ssh or the command failed: one IAP hiccup must not read as 'nothing queued /
  nothing done' and resubmit every run or eval (each sh() is its own tunnel)"""
  r = sh(cmd)
  return None if r.returncode else r.stdout.split()


def header():
  return textwrap.dedent(f'''\
    set -e
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_IB_DISABLE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline
    export TMPDIR=/tmp/bssc_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
    export PATH=/opt/conda/envs/sfm/bin:$PATH PYTHONPATH={G}/pyfix HF_HOME={G}/sfm_home/hf
    export XDG_CACHE_HOME={G}/sfm_home/cache WANDB_CACHE_DIR={G}/sfm_home/cache/wandb WANDB_CONFIG_DIR={G}/sfm_home/cache/wandb
    cd {GCP_REPO}
    hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
    unset CUDA_VISIBLE_DEVICES; NGPU=$(nvidia-smi -L | wc -l)
    ''')


def script(kind, stem):
  path = f'scripts/{kind}/tinygsm/{stem}.sh'
  return f'bash -c "$(cat {path})" {path}'   # read up front: editing the script never breaks a running job


def submit(job, body, kind, dry):
  """whole VMs (--exclusive): the job uses every GPU of its VM(s); supervise.sh gives a training job its pool's node
  count (8 x 1-GPU, 4 x 2-GPU or 1 x 4 / 8-GPU VMs)"""
  slurm = simple_slurm.Slurm(job_name=job, partition=POOL[kind], gres='gpu:1', nodes=1, ntasks_per_node=1,
                             requeue=True, exclusive=True, exclude=BAD_NODES,
                             output=f'{GCP_REPO}/experiments/{NAME}/logs/{job}_%j.log')
  slurm.add_cmd(body)
  text = slurm.script(shell='/bin/bash', convert=False)
  if dry:
    print(f'--- {job}\n{text}')
    return
  r = sh('sbatch', stdin=text)
  print(job, r.stdout.strip(), r.stderr.strip())


def sync_code():
  """dev2 code -> GCP_REPO (the training and eval code of this experiment); pool chunks -> BUCKET."""
  sh(f'mkdir -p {GCP_REPO}/experiments/{NAME}/logs {GOUT}')
  files = ' '.join(c for pat in CODE for c in sorted(glob.glob(f'{REPO}/{pat}')))
  rel = ' '.join(os.path.relpath(f, REPO) for f in files.split())
  r = subprocess.run(f'cd {REPO} && rsync -aR --exclude __pycache__ -e {shlex.quote(SSH)} {rel} '
                     f'{HOST}:{GCP_REPO}/', shell=True, capture_output=True, text=True)
  print('code rsync rc', r.returncode, r.stderr[-1500:])
  r = subprocess.run(f'{GCLOUD} storage rsync -r --project leave-one-out {OUT_DESA}/data/pool_k{K} '
                     f'{BUCKET}/data/pool_k{K}', shell=True, capture_output=True, text=True)
  print('pool -> bucket rc', r.returncode, r.stderr[-800:])


def passk_desa(dry, n):
  """the last n chunks of each method that are not done on either site and not running on GCP, one desa job (GPU)
  each; GCP works from the first chunk, so the two sites meet in the middle"""
  queued = set(subprocess.run(['squeue', '-h', '-u', 'sc3379', '-o', '%j'], capture_output=True, text=True).stdout.split())
  busy = set()   # (method, chunk) of GCP's running pass@K jobs: passk1_ = one chunk, passk_ = CHUNKS_PER_JOB from it
  for j in sh('squeue -u $USER -h -t R -o %j').stdout.split():
    if mm := re.fullmatch(rf'{NAME}_passk(1?)_m-(\w+)_c-(\d+)', j):
      busy |= {(mm[2], f'c{int(mm[3]) + i:03d}') for i in range(1 if mm[1] else CHUNKS_PER_JOB)}
  have = set(sh(f'cd {GOUT} 2>/dev/null && find passk_k{K} -name results.json').stdout.split())
  chunks = sorted(os.path.basename(c) for c in glob.glob(f'{OUT_DESA}/data/pool_k{K}/c*'))
  stems = {'duo': 'duo', 'sfm': 'sfm_sphere_dit_truncated_adaptive_no_renorm'}
  inits = {'duo': f'{SFM_HOME}/s-flm_release/tinygsm/duo.ckpt',
           'sfm': f'{SFM_HOME}/s-flm_release/tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt'}
  os.makedirs(f'{REPO}/experiments/{NAME}/logs', exist_ok=True)
  for m, (_, _, (_, e2)) in METHODS.items():
    todo = [c for c in reversed(chunks) if not os.path.exists(f'{OUT_DESA}/passk_k{K}/m-{m}/{c}/results.json')
            and (m, c) not in busy and f'passk_k{K}/m-{m}/{c}/results.json' not in have][:n]
    for c in todo:
      job = f'{NAME}_passk-desa_m-{m}_c-{c[1:]}'
      if job in queued:
        continue
      path = f'scripts/sample/tinygsm/{stems[m]}.sh'
      body = textwrap.dedent(f'''\
        export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline HF_HOME={SFM_HOME}/hf_cache
        export XDG_CACHE_HOME={SFM_HOME}/cache MPLCONFIGDIR={SFM_HOME}/cache/matplotlib PATH={SFM_HOME}/envs/sfm/bin:$PATH
        export TMPDIR=/home/sc3379/tmp/bssc_${{SLURM_JOB_ID}}; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
        cd {REPO}
        {e2} STEPS=180 EVAL_BS=32 DEVICES=1 CKPT_PATH={inits[m]} OUTPUT_DIR={OUT_DESA}/passk_k{K}/m-{m}/{c} \\
          CACHE_DIR={OUT_DESA}/data/pool_k{K}/{c} bash -c "$(cat {path})" {path}
        ''')
      if dry:
        print(f'--- {job}\n{body}')
        continue
      slurm = simple_slurm.Slurm(job_name=job, partition='desa', exclude='desa-compute-01', gres='gpu:1', ntasks=1,
                                 cpus_per_task=2, mem='32G', time='8:00:00', requeue=True,
                                 output=f'{REPO}/experiments/{NAME}/logs/{job}_%j.log')
      print(job, slurm.sbatch(body))


def passk_l4(dry, skip):
  """pass@K on GCP's 1-GPU L4 VMs (24 GB: batch 32): one chunk per job, from the last chunk backwards, past the last
  `skip` chunks (desa's); every site skips a chunk whose results exist."""
  queued = set(sh('squeue -u $USER -h -o %j').stdout.split())
  have = set(sh(f'cd {GOUT} 2>/dev/null && find passk_k{K} -name results.json').stdout.split())
  have |= {os.path.relpath(p, OUT_DESA) for p in glob.glob(f'{OUT_DESA}/passk_k{K}/m-*/c*/results.json')}
  chunks = sorted(os.path.basename(c) for c in glob.glob(f'{OUT_DESA}/data/pool_k{K}/c*'))
  for m, (stem, init, (_, e2)) in METHODS.items():
    if os.path.exists(f'{OUT_DESA}/hard_k{K}/{m}/hard.json'):
      continue   # hard set built (HARD_PARTIAL): no more pass@K
    for c in list(reversed(chunks))[skip:]:
      job = f'{NAME}_passk1_m-{m}_c-{c[1:]}'
      if f'passk_k{K}/m-{m}/{c}/results.json' in have or job in queued:
        continue
      body = header() + textwrap.dedent(f'''\
        gcloud storage cp -r {BUCKET}/data/pool_k{K}/{c} $TMPDIR/
        [ -f {GOUT}/passk_k{K}/m-{m}/{c}/results.json ] || CUDA_VISIBLE_DEVICES=0 {e2} STEPS=180 EVAL_BS=32 DEVICES=1 \\
          CKPT_PATH={init} OUTPUT_DIR={GOUT}/passk_k{K}/m-{m}/{c} CACHE_DIR=$TMPDIR/{c} {script("sample", stem)}
        ''')
      submit(job, body, 'passk1', dry)


def passk(dry):
  """pass@K of each method's init: CHUNKS_PER_JOB pool chunks per job, one chunk per GPU at a time."""
  queued = set(sh('squeue -u $USER -h -o %j').stdout.split())
  have = set(sh(f'cd {GOUT} 2>/dev/null && find passk_k{K} -name results.json').stdout.split())
  have |= {os.path.relpath(p, OUT_DESA) for p in glob.glob(f'{OUT_DESA}/passk_k{K}/m-*/c*/results.json')}
  chunks = sorted(os.path.basename(c) for c in glob.glob(f'{OUT_DESA}/data/pool_k{K}/c*'))
  for m, (stem, init, (_, e2)) in METHODS.items():
    if os.path.exists(f'{OUT_DESA}/hard_k{K}/{m}/hard.json'):
      continue   # hard set built (HARD_PARTIAL): no more pass@K
    for i in range(0, len(chunks), CHUNKS_PER_JOB):
      todo = [c for c in chunks[i:i + CHUNKS_PER_JOB] if f'passk_k{K}/m-{m}/{c}/results.json' not in have]
      job = f'{NAME}_passk_m-{m}_c-{chunks[i][1:]}'
      if not todo or job in queued:
        continue
      body = header() + ''.join(f'gcloud storage cp -r {BUCKET}/data/pool_k{K}/{c} $TMPDIR/\n' for c in todo)
      body += 'run() {  # <gpu> <chunk>...\n  g=$1; shift\n  for c in "$@"; do\n'
      body += (f'    [ -f {GOUT}/passk_k{K}/m-{m}/$c/results.json ] || CUDA_VISIBLE_DEVICES=$g {e2} STEPS=180 '
               f'EVAL_BS={PASSK_BS} DEVICES=1 CKPT_PATH={init} OUTPUT_DIR={GOUT}/passk_k{K}/m-{m}/$c '
               f'CACHE_DIR=$TMPDIR/$c {script("sample", stem)} || echo "chunk $c failed"\n')
      body += '  done\n}\n'
      body += f'C=({" ".join(todo)})\n'
      body += 'for g in $(seq 0 $((NGPU - 1))); do run $g $(for j in "${!C[@]}"; do [ $((j % NGPU)) = $g ] && echo ${C[$j]}; done) & done\nwait\n'
      submit(job, body, 'passk', dry)


def hard(dry):
  """pass@K of the pool -> each method's hard set (right in none of its K samples) -> a cache whose train split is that
  set (validation: a link to the full cache's), on desa and on GCP. Run on a desa compute node (it writes ~GBs)."""
  import json
  import datasets
  tgsm = 'tiny_gsm_bs512_answer_only_filtered_train_on_pad_HuggingFaceTB__SmolLM-135M'
  desa_cache = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'   # = CACHE on GCP (same fingerprint)
  chunks = sorted(os.path.basename(c) for c in glob.glob(f'{OUT_DESA}/data/pool_k{K}/c*'))
  ready = set(sh(f'ls {HARD} 2>/dev/null').stdout.split())
  for m in METHODS:
    out = f'{OUT_DESA}/hard_k{K}/{m}'
    if m in ready:
      continue
    if not os.path.exists(f'{out}/hard.json'):
      flags = {}
      for c in chunks:
        p = f'{OUT_DESA}/passk_k{K}/m-{m}/{c}/results.json'   # desa's or migrated from GCP
        if not os.path.exists(p):
          continue
        try:
          with open(p) as f:
            flags[c] = ''.join('1' if r['correct'] else '0' for r in json.load(f)['records'])
        except ValueError:   # two jobs wrote the chunk before main.py wrote atomically: recompute it
          if not dry and time.time() - os.path.getmtime(p) > 120:
            print(f'{m} {c}: broken results.json, deleted on desa and GCP')
            os.remove(p)
            sh(f'rm -f {GOUT}/passk_k{K}/m-{m}/{c}/results.json')
      print(f'{m}: pass@{K} results for {len(flags)} of {len(chunks)} chunks')
      if (len(flags) < len(chunks) and not HARD_PARTIAL) or dry:
        continue
      hard_idx, n = [], 0
      for c in sorted(flags):
        index = datasets.load_from_disk(f'{OUT_DESA}/data/pool_k{K}/{c}/gsm8k_test_HuggingFaceTB__SmolLM-135M_with_text')['train_index']
        assert len(index) == len(flags[c])
        for j in range(0, len(index), K):
          n += 1
          if '1' not in flags[c][j:j + K]:
            hard_idx.append(index[j])
      print(f'{m}: {len(hard_idx)} of {n} pool problems have pass@{K} = 0')
      tmp = f'{out}.tmp'
      shutil.rmtree(tmp, ignore_errors=True)
      src = datasets.load_from_disk(f'{desa_cache}/{tgsm}')['train']
      src.select(hard_idx).save_to_disk(f'{tmp}/{tgsm}/train')
      os.symlink(f'{desa_cache}/{tgsm}/validation', f'{tmp}/{tgsm}/validation')
      with open(f'{tmp}/{tgsm}/dataset_dict.json', 'w') as f:
        json.dump({'splits': ['train', 'validation']}, f)
      with open(f'{tmp}/hard.json', 'w') as f:
        json.dump({'k': K, 'pool_problems': n, 'chunks': sorted(flags), 'train_index': hard_idx}, f)
      os.rename(tmp, out)
    subprocess.run(f'{GCLOUD} storage rsync -r --project leave-one-out {out}/{tgsm}/train {BUCKET}/hard_k{K}/{m}/train',
                   shell=True, check=True)
    r = sh(f'set -e; rm -rf {HARD}.tmp/{m}; d={HARD}.tmp/{m}/{tgsm}; mkdir -p $d; '
           f'gcloud storage cp -r {BUCKET}/hard_k{K}/{m}/train $d/; '
           f'ln -sfn {CACHE}/{tgsm}/validation $d/validation; cp {CACHE}/{tgsm}/dataset_dict.json $d/; '
           f'mkdir -p {HARD}; mv {HARD}.tmp/{m} {HARD}/{m}', timeout=1800)
    print(f'{m}: GCP cache rc {r.returncode} {r.stderr[-500:]}')


def train_desa(dry):
  """DESA_RUNS on desa, 8 GPUs each (A6000 48 GB: per-GPU 32 x 2 accumulation; A5000 24 GB: 16 x 4; batch 64 takes
  47-67 GB per GPU on GCP's A100s); their step checkpoints go to
  BUCKET every 10 minutes, so --stage eval finds them like GCP's"""
  queued = set(subprocess.run(['squeue', '-h', '-u', 'sc3379', '-o', '%j'], capture_output=True, text=True).stdout.split())
  for run in DESA_RUNS:
    m, data, knobs = runs()[run]
    stem = METHODS[m][0]
    cache = f'{OUT_DESA}/hard_k{K}/{m}' if data == 'hard' else '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'
    r, job = f'{OUT_DESA}/{run}', f'{NAME}_{run}'
    if job in queued or not os.path.isdir(cache) or glob.glob(f'{r}/checkpoints/*-{MAX_STEPS}.ckpt'):
      continue
    init = {'duo': 'duo.ckpt', 'sfm': 'sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt'}[m]
    sync = f'{GCLOUD} storage rsync --project leave-one-out -x ".*last.*|.*best.*" {r}/checkpoints {BUCKET}/{run}'
    body = textwrap.dedent(f'''\
      export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
      export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline HF_HOME={SFM_HOME}/hf_cache
      export XDG_CACHE_HOME={SFM_HOME}/cache MPLCONFIGDIR={SFM_HOME}/cache/matplotlib PATH={SFM_HOME}/envs/sfm/bin:$PATH
      export TMPDIR=/home/sc3379/tmp/bssc_${{SLURM_JOB_ID}}; mkdir -p $TMPDIR {r}/checkpoints; trap 'rm -rf "$TMPDIR"' EXIT
      cd {REPO}
      MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); BS=$(( MEM > 60000 ? 64 : MEM > 40000 ? 32 : 16 ))
      echo "$(hostname) $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1), per-GPU batch $BS"
      (while true; do sleep 600; {sync} > /dev/null 2>&1; done) &
      {knobs} LR=1e-4 MAX_STEPS={MAX_STEPS} SEED=1 FINETUNE_PATH={SFM_HOME}/s-flm_release/tinygsm/{init} LAST_EVERY=1000 \\
        DEVICES=8 PER_GPU_BS=$BS NUM_WORKERS=2 OUTPUT_DIR={r} CACHE_DIR={cache} bash -c "$(cat scripts/train/tinygsm/{stem}.sh)" scripts/train/tinygsm/{stem}.sh
      {sync}
      ''')
    if dry:
      print(f'--- {job}\n{body}')
      continue
    slurm = simple_slurm.Slurm(job_name=job, partition='desa', exclude='desa-compute-01', gres='gpu:8', ntasks=1,
                               cpus_per_task=16, mem='160G', time='2-00:00:00', requeue=True,
                               output=f'{REPO}/experiments/{NAME}/logs/{job}_%j.log')
    print(job, slurm.sbatch(body))


def train(dry):
  if not dry:   # a requeued job (spot preemption) has lost the exclusion: running jobs cannot take one
    sh(f'for id in $(squeue -u $USER -h -t PD -o "%i %j" | grep "{NAME}_d-" | grep -v "_s-" | cut -d" " -f1); do '
       f'scontrol update JobId=$id ExcNodeList={BAD_NODES}; done')
  queued = listing('squeue -u $USER -h -o %j')
  done = listing(f'{GCLOUD.split("/")[-1]} storage ls "{BUCKET}/*/*-{MAX_STEPS}.ckpt" 2>/dev/null')
  if queued is None or done is None:
    print('train: squeue or bucket listing failed, no submissions this tick')
    return
  queued, done = set(queued), set(done)
  hard_ready = set(sh(f'ls {HARD} 2>/dev/null').stdout.split())
  for run, (m, data, knobs) in runs().items():
    job = f'{NAME}_{run}'
    if run in DESA_RUNS or job in queued or any(f'/{run}/' in d for d in done) or (data == 'hard' and m not in hard_ready):
      continue
    stem, init, _ = METHODS[m]
    r, b, ck = f'{GOUT}/{run}', f'{BUCKET}/{run}', f'/tmp/bssc_ckpt/{run}'
    # one VM or several (multi-node DDP: srun, one task per GPU, Lightning's SLURM environment); global rank 0 = this
    # node saves the checkpoints (VM disk), every node reads the resume point (copied from the bucket)
    body = header() + textwrap.dedent(f'''\
      NN=${{SLURM_JOB_NUM_NODES:-1}}; MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
      BS=$([ "$MEM" -gt 60000 ] && echo 64 || echo 32)   # batch 64 takes 47-67 GB per GPU
      echo "nodes $NN x GPUs $NGPU ($MEM MiB), per-GPU batch $BS"
      [ $((NN * NGPU)) -ge 4 ] || {{ echo "too few GPUs for a run"; exit 1; }}
      mkdir -p {r}; ln -sfn {ck} {r}/checkpoints
      srun -N $NN --ntasks-per-node=1 bash -c 'mkdir -p {ck}; gcloud storage cp "{b}/last*.ckpt" {ck}/ 2>/dev/null || true'
      (while true; do sleep 300; gcloud storage rsync {ck} {b} > /dev/null 2>&1; done) &
      SYNC=$!
      export NN NGPU BS
      cat > {r}/task.sh <<'EOF'
      unset CUDA_VISIBLE_DEVICES; mkdir -p $TMPDIR
      {knobs} LR=1e-4 MAX_STEPS={MAX_STEPS} SEED=1 FINETUNE_PATH={init} LAST_EVERY=1000 NUM_NODES=$NN DEVICES=$NGPU \\
        PER_GPU_BS=$BS NUM_WORKERS=8 OUTPUT_DIR={r} CACHE_DIR={HARD + "/" + m if data == "hard" else CACHE} {script("train", stem)}
      EOF
      if [ $NN -eq 1 ]; then bash {r}/task.sh
      else SLURM_JOB_NAME={job} srun -N $NN --ntasks-per-node=$NGPU --kill-on-bad-exit=1 bash {r}/task.sh; fi
      kill $SYNC 2>/dev/null || true; pkill -f "storage rsync {ck} " || true; sleep 10   # one upload of a file at a time
      for i in 1 2 3 4 5; do gcloud storage rsync {ck} {b} && break; sleep 60; done   # a 503 lost a final checkpoint
      ''')
    submit(job, body, 'train', dry)


def tag(i, n):
  """eval name: e<i> at 180 sampling steps, e<i>_s<n> otherwise (as baselines_self_corr_pretrain_tinygsm)"""
  return f'e{i}' if n == 180 else f'e{i}_s{n}'


def evaluate(dry):
  """GSM8K evals of every training checkpoint in BUCKET, two 1-GPU jobs per checkpoint and sampler: `_e<i>` = 180
  sampling steps (the main table; S-FLM e1, float64 over the vocabulary, on A100s, the rest on L4s first) and
  `_e<i>_more` = the other step counts (A100s first: 1024 steps take ~7 h on an L4), submitted only while no 180-step
  job is pending, so the main table comes first; those of 10k / 20k only while none of the last step is pending (the
  sampling-steps table is at the last step)."""
  queued, pending = listing('squeue -u $USER -h -o %j'), listing('squeue -u $USER -h -t PD -o %j')
  have = listing(f'cd {GOUT} 2>/dev/null && find . -name results.json')
  if queued is None or pending is None or have is None:
    print('eval: squeue or results listing failed, no submissions this tick')
    return
  queued, have = set(queued), set(have)
  pending_180 = any(re.search(r'_s-\d+_e\d$', j) for j in pending)
  pending_last = any(re.search(rf'_s-{STEPS[-1]}_e\d_more$', j) for j in pending)
  ckpts = sh(f'gcloud storage ls "{BUCKET}/d-*/*.ckpt" 2>/dev/null').stdout.split()
  for run, (m, _, _) in runs().items():
    stem, _, evals = METHODS[m]
    for step in STEPS:
      ckpt = next((c for c in ckpts if f'/{run}/' in c and c.endswith(f'-{step}.ckpt')), None)
      for i, ev in enumerate(evals, 1):
        for part, ns in (('', (180,)), ('_more', tuple(n for n in SAMPLING if n != 180))):
          todo = [n for n in ns if f'./{run}/eval/step{step}_{tag(i, n)}/results.json' not in have]
          job = f'{NAME}_{run}_s-{step}_e{i}{part}'
          if ckpt is None or not todo or job in queued or (part and (pending_180 or (step != STEPS[-1] and pending_last))):
            continue
          body = header() + f'gcloud storage cp {ckpt} $TMPDIR/ckpt.ckpt\n' + ''.join(
            f'[ -f {GOUT}/{run}/eval/step{step}_{tag(i, n)}/results.json ] || CUDA_VISIBLE_DEVICES=0 {ev} STEPS={n} '
            f'DEVICES=1 CKPT_PATH=$TMPDIR/ckpt.ckpt OUTPUT_DIR={GOUT}/{run}/eval/step{step}_{tag(i, n)} '
            f'CACHE_DIR={CACHE} {script("sample", stem)} || echo "eval {n} failed"\n' for n in todo)
          submit(job, body, 'eval' if (m, i) == ('sfm', 1) or part else 'eval1', dry)


def migrate():
  """GCP -> desa: eval results, pass@K results and job logs (rsync over IAP); step checkpoints (BUCKET)."""
  os.makedirs(OUT_DESA, exist_ok=True)
  r = subprocess.run(f'rsync -a --include="*/" --include="results.json" --exclude="*" -e {shlex.quote(SSH)} '
                     f'{HOST}:{GOUT}/ {OUT_DESA}/ && mkdir -p {REPO}/experiments/{NAME}/logs/gcp && '
                     f'rsync -a -e {shlex.quote(SSH)} {HOST}:{GCP_REPO}/experiments/{NAME}/logs/ '
                     f'{REPO}/experiments/{NAME}/logs/gcp/', shell=True, capture_output=True, text=True)
  print('results rsync rc', r.returncode, r.stderr[-1000:])
  r = subprocess.run(f'rsync -a --include="*/" --include="results.json" --exclude="*" -e {shlex.quote(SSH)} '
                     f'{OUT_DESA}/passk_k{K}/ {HOST}:{GOUT}/passk_k{K}/', shell=True, capture_output=True, text=True)
  print('desa pass@K -> GCP rc', r.returncode, r.stderr[-500:])   # so GCP's jobs skip the chunks desa did
  ls = subprocess.run(f'{GCLOUD} storage ls --project leave-one-out {BUCKET}/', shell=True, capture_output=True,
                      text=True).stdout.split()
  present = {p.rstrip('/').split('/')[-1] for p in ls}
  for run in runs():
    if run not in present or run in DESA_RUNS:   # no checkpoint uploaded yet / trained on desa
      continue
    r = subprocess.run(f'{GCLOUD} storage rsync --project leave-one-out -x ".*last.*|.*best.*" {BUCKET}/{run} '
                       f'{OUT_DESA}/{run}/checkpoints', shell=True, capture_output=True, text=True)
    if r.returncode:
      print(run, 'checkpoints rc', r.returncode, r.stderr[-300:].strip())


def locked():
  """one orchestrator at a time (tick.sh jobs, manual runs): mkdir is atomic on NFS; a lock older than 1 h is stale"""
  lock = f'{REPO}/experiments/{NAME}/logs/.lock'
  try:
    os.mkdir(lock)
  except FileExistsError:
    if time.time() - os.path.getmtime(lock) < 3600:
      return False
    os.rmdir(lock)
    os.mkdir(lock)
  atexit.register(os.rmdir, lock)
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))   # timeout's SIGTERM still releases the lock
  return True


def main():
  if not locked():
    return print('another orchestrator holds the lock')
  ap = argparse.ArgumentParser()
  ap.add_argument('--sync-code', action='store_true')
  ap.add_argument('--migrate', action='store_true')
  ap.add_argument('--stage', choices=['passk', 'passk-desa', 'passk-l4', 'hard', 'train', 'train-desa', 'eval'])
  ap.add_argument('--n', type=int, default=16, help='passk-desa: chunks per method; passk-l4: chunks to leave to desa')
  ap.add_argument('--dry-run', action='store_true')
  args = ap.parse_args()
  if args.sync_code:
    return sync_code()
  if args.migrate:
    return migrate()
  if args.stage == 'passk-desa':
    return passk_desa(args.dry_run, args.n)
  if args.stage == 'passk-l4':
    return passk_l4(args.dry_run, args.n)
  {'passk': passk, 'hard': hard, 'train': train, 'train-desa': train_desa, 'eval': evaluate}[args.stage](args.dry_run)


if __name__ == '__main__':
  main()
