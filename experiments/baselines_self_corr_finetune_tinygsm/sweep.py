#!/usr/bin/env python
"""baselines_self_corr_pretrain_tinygsm -- does self-correction fine-tuning (every sequence on the bridge toward the
model's own argmax f_theta(z_0), the loss still against the data) beat the original loss for DUO (NELBO) and
S-FLM+trunc+ada (CE) on TinyGSM?  Spec: setup.md, design: EXPERIMENT.md.

Runs (seed 1): m-{duo,sfm}_arm-{ctrl,sc,sc-g<gamma>}, each fine-tuned 30k steps (LR 1e-4, global batch 512, seq 512) from the
released checkpoint of its method (FINETUNE_PATH); sc-g<gamma> (GAMMAS, soft mixing): a share gamma of each
micro-batch's sequences on the self-correction bridge, the rest on the data bridge (sc = gamma 1). Metric: GSM8K test accuracy at 180 and 1024 (SAMPLING) and 4 ... 128 (FEW) sampling steps (other than 180: <e>_s<n>), EMA weights, of
the init (step 0, shared by ctrl and sc: run m-<method>_init) and of the 10k / 20k / 30k checkpoints, under two
samplers (EVALS): e1 = exact velocity over the whole vocabulary / DUO at T 1; e2 = top-1 velocity / DUO at T 1e-3;
greedy last step everywhere. -> <run>/eval/step<N>_<e>/results.json

Site: GCP (project leave-one-out, Cluster Toolkit Slurm over IAP), code copy GCP_REPO (--sync-code). Training: one
8-GPU (or 4-GPU) A100 VM per run, the per-GPU micro-batch set at job start from the GPU memory; spot VMs requeue and
resume from last.ckpt (LAST_EVERY). Evals: one 1-GPU A100 VM each (S-FLM's exact velocity runs in float64: A100 only).
--migrate (a desa CPU job) copies the GCP outputs to desa (OUT_DESA) and deletes on GCP each step checkpoint whose
evals are done, once its desa copy matches.

ORCHESTRATION ONLY -- calls scripts/{train,sample}/tinygsm/<method>.sh. Idempotent: a run / eval whose results exist
or whose job is queued is skipped; a resubmitted run resumes from checkpoints/last.ckpt.

Usage (sfm env python, from desa):
  python sweep.py --sync-code | --setup | --smoke     # code copy / release checkpoints on GCP / 2-step crash test
  python sweep.py [--runs r1,r2] [--dry-run]          # training jobs
  python sweep.py --stage [--dry-run]                 # evals of every finished checkpoint
  python sweep.py --migrate                           # GCP -> desa copy + GCP cleanup (one pass)
  python sweep.py --report                            # table into RESULTS.md (from the desa copy)
"""
import argparse
import glob
import json
import os
import shlex
import subprocess
import textwrap

import simple_slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NAME = 'baselines_self_corr_pretrain_tinygsm'
MAX_STEPS = 30000
STEPS = (10000, 20000, MAX_STEPS)
SAMPLING = (180, 1024)   # sampling steps of every eval; 1024 = the paper's TinyGSM setting (added 2026-11-20)
FEW = (4, 8, 16, 32, 64, 128)   # few-step evals (2026-11-20: does self-correction reach an accuracy in fewer steps?); one job per checkpoint and sampler runs them all
SFM_HOME = '/share/desa/nfs02/sc3379/sfm_home'
OUT_DESA = f'{SFM_HOME}/outputs/{NAME}'
RESULTS = f'{REPO}/experiments/{NAME}/RESULTS.md'

G = '/home/sc3379_cornell_edu'
GCP_REPO = f'{G}/s-flm-bsc'
OUT = f'{GCP_REPO}/outputs/{NAME}'
REL = f'{G}/sfm_home/s-flm_release/tinygsm'   # the released checkpoints (HF jdeschena/s-flm tinygsm/)
CACHE = f'{G}/sfm_home/data_cache_tgsm'
SSH = ('ssh -o BatchMode=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/home/sc3379/.ssh/google_compute_known_hosts '
       '-o ProxyCommand="/home/sc3379/google-cloud-sdk/bin/gcloud compute start-iap-tunnel %h 22 --listen-on-stdin '
       '--zone us-central1-a --project leave-one-out --verbosity=error" -i /home/sc3379/.ssh/google_compute_engine')
HOST = 'sc3379_cornell_edu@mlslurmhyp-controller'
# whole VMs; bsct_supervise.sh on the controller moves a requeued job to the next pool
TRAIN_POOLS = ('a100-80g-x8,a100-80g-x8-use5,a100-40g-x8,a100-80g-x8-spot,a100-80g-x8-use5-spot,a100-40g-x8-spot,'
               'a100-80g-x4-spot,a100-80g-x4-use5,a100-40g-x4')   # gres gpu:4 fits both; the job uses every GPU of its VM
EVAL_POOLS = 'a100-80g-x1,a100-40g-x1,a100-80g-x1-use5'
# --multinode fallback (2026-11-17: every 4/8-GPU pool stocked out for hours while 1-GPU VMs booted); all nodes of a
# job come from one of these; 2 x 40 GB measured 2.95 s/step at accumulation 8 (DDP over the VPC, no NVLink)
MN_POOLS = 'a100-80g-x1,a100-80g-x1-use5,a100-40g-x1'
CODE = ['*.py', 'configs', 'models', 'numeric', 'callbacks', 'scripts', 'data', 'trainer',
        f'experiments/{NAME}/sweep.py', f'experiments/{NAME}/setup.md']

SC = "SELF_CORRECTION=True SELF_CORRECTION_TARGET=argmax SELF_CORRECTION_GAMMA={} SELF_CORRECTION_RAMP='[0,0]'"
GAMMAS = (0.9, 0.5, 0.1)   # soft mixing (2026-11-18): gamma 1 collapsed for both methods
ARMS = {'ctrl': '', 'sc': SC.format(1.0), **{f'sc-g{g}': SC.format(g) for g in GAMMAS}}
METHODS = {   # script stem, released checkpoint, (e1, e2) sampler knobs, per-GPU batch for >= 70 / >= 39 GB GPUs
  'duo': ('duo', f'{REL}/duo.ckpt',
          ('TEMPERATURE=1.0 NOISE_REMOVAL=greedy', 'TEMPERATURE=1e-3 NOISE_REMOVAL=greedy'), (64, 32)),
  'sfm': ('sfm_sphere_dit_truncated_adaptive_no_renorm', f'{REL}/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt',
          ('VELOCITY=exact TOPK_VELOCITY=-1', 'VELOCITY=exact TOPK_VELOCITY=1'), (64, 32)),
}
RUNS = {f'm-{m}_arm-{a}': (m, knobs) for m in METHODS for a, knobs in ARMS.items()}


def sh(cmd, stdin=None, timeout=600):
  """Run `cmd` on the GCP controller."""
  return subprocess.run(f'{SSH} {HOST} {shlex.quote(cmd)}', shell=True, input=stdin, capture_output=True, text=True,
                        timeout=timeout)


def header():
  # TMPDIR on the VM's own disk: Triton / inductor caches on the shared Filestore broke parallel ranks before
  return textwrap.dedent(f'''\
    set -e
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_IB_DISABLE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline
    export TMPDIR=/tmp/bsct_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
    export PATH=/opt/conda/envs/sfm/bin:$PATH PYTHONPATH={G}/pyfix HF_HOME={G}/sfm_home/hf
    export XDG_CACHE_HOME={G}/sfm_home/cache WANDB_CACHE_DIR={G}/sfm_home/cache/wandb WANDB_CONFIG_DIR={G}/sfm_home/cache/wandb
    cd {GCP_REPO}
    hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1
    MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    DEV=$(python -c "import torch; print(torch.cuda.device_count())")
    ''')


def script(kind, stem):
  path = f'scripts/{kind}/tinygsm/{stem}.sh'
  return f'bash -c "$(cat {path})" {path}'   # read up front: editing the script never breaks a running job


def train_cmd(run, tdir, steps=MAX_STEPS, last_every=1000):
  method, knobs = RUNS[run]
  stem, init, _, (big, mid) = METHODS[method]
  return (f'BS=$(( MEM >= 70000 ? {big} : {mid} )); echo "GPUs $DEV, per-GPU batch $BS"\n'
          f'(cat {CACHE}/tiny_gsm_bs512_*/train/*.arrow > /dev/null &)\n'
          f'{knobs} LR=1e-4 MAX_STEPS={steps} SEED=1 FINETUNE_PATH={init} LAST_EVERY={last_every} DEVICES=$DEV '
          f'PER_GPU_BS=$BS NUM_WORKERS=8 OUTPUT_DIR={tdir} CACHE_DIR={CACHE} {script("train", stem)}\n')


def claim(tdir):
  """A run may have two queued jobs (one 4/8-GPU VM, one multi-node over 1-GPU VMs, whichever boots first): the job
  that starts owns the run dir unless its recorded owner is still running; a job that does not own it exits."""
  return textwrap.dedent(f'''\
    mkdir -p {tdir}
    owner=$(cat {tdir}/.owner 2>/dev/null || true)
    if [ -n "$owner" ] && [ "$owner" != "$SLURM_JOB_ID" ] && squeue -h -j "$owner" -t R 2>/dev/null | grep -q .; then
      echo "run owned by running job $owner, exiting"; exit 0
    fi
    echo $SLURM_JOB_ID > {tdir}/.owner
    ''')


def train_body(run, nodes=0):
  """nodes 0: one job on a whole 4/8-GPU VM; nodes N: N one-GPU VMs, one srun task each (Lightning's SLURM env)."""
  tdir = f'{OUT}/{run}'
  if not nodes:
    return (header().replace('DEV=$(', 'unset CUDA_VISIBLE_DEVICES; DEV=$(') + claim(tdir) + train_cmd(run, tdir))
  cmd = (f'export TMPDIR=/tmp/bsct_$SLURM_JOB_ID; mkdir -p $TMPDIR; cd {GCP_REPO}; '
         + train_cmd(run, tdir).replace('DEVICES=$DEV', f'NUM_NODES={nodes} DEVICES=1').split('\n', 2)[2])
  return (header().replace('SLURM_JOB_NAME=bash ', '') + claim(tdir) + train_cmd(run, tdir).split('\n')[0] + '\n'
          + f'export BS\nsrun --ntasks-per-node=1 bash -c {shlex.quote(cmd)}\n')


def submit(job, body, partition, gpus, dry, nodes=1):
  slurm = simple_slurm.Slurm(job_name=job, partition=partition, gres=f'gpu:{gpus}', nodes=nodes, ntasks_per_node=1,
                             requeue=True, exclusive=True, output=f'{GCP_REPO}/experiments/{NAME}/logs/{job}_%j.log')
  slurm.add_cmd(body)
  text = slurm.script(shell='/bin/bash', convert=False)
  if dry:
    print(f'--- {job}\n{text}')
    return
  r = sh('sbatch', stdin=text)
  print(job, r.stdout.strip(), r.stderr.strip())


def tag(i, n):
  """Eval name: e<i> at 180 sampling steps (the first evals), e<i>_s<n> otherwise."""
  return f'e{i}' if n == 180 else f'e{i}_s{n}'


def evals_todo(queued):
  """(job, body) of every eval whose checkpoint is written (2 minutes old) and whose results are missing."""
  ls = sh(f'cd {OUT} || exit 0; find . -name "*.ckpt" -mmin +2; find . -name results.json').stdout.split()
  have = {p[2:] for p in ls}
  todo = []
  for method, (stem, init, evals, _) in METHODS.items():
    ckpts = [(f'm-{method}_init', 0, init)] + [
      (run, s, f'{OUT}/{run}/checkpoints/{c}') for run in RUNS if RUNS[run][0] == method for s in STEPS
      for c in [next((p.split('/')[-1] for p in have if p.startswith(f'{run}/checkpoints/') and p.endswith(f'-{s}.ckpt')), None)]
      if c]
    for run, step, ckpt in ckpts:
      for i, ev in enumerate(evals, 1):
        def one(n):   # (results dir, sample command) at n sampling steps
          rel = f'{run}/eval/step{step}_{tag(i, n)}'
          return rel, (f'{ev} STEPS={n} DEVICES=1 CKPT_PATH={ckpt} OUTPUT_DIR={OUT}/{rel} '
                       f'CACHE_DIR={CACHE} {script("sample", stem)}\n')
        for n in SAMPLING:
          job, (rel, cmd) = f'{NAME}_{run}_step-{step}_{tag(i, n)}', one(n)
          if job in queued or f'{rel}/results.json' in have:
            continue
          todo.append((job, header() + cmd))
        few = [one(n) for n in FEW if f'{one(n)[0]}/results.json' not in have]
        job = f'{NAME}_{run}_step-{step}_e{i}_few'
        if few and job not in queued:
          todo.append((job, header() + ''.join(f'[ -f {OUT}/{rel}/results.json ] || {cmd}' for rel, cmd in few)))
  return todo


def md5(path, remote):
  out = sh(f'md5sum {path}', timeout=1800).stdout if remote else subprocess.run(
    ['md5sum', path], capture_output=True, text=True).stdout
  return out.split()[0] if out else None


def migrate():
  """GCP -> desa: copy everything but last.ckpt (the resume point, rewritten every LAST_EVERY steps); then delete on
  GCP each step checkpoint whose two evals are done and whose desa copy has the same md5, and the last.ckpt of a run
  out of the queue whose final checkpoint is gone that way."""
  os.makedirs(OUT_DESA, exist_ok=True)
  r = subprocess.run(f'rsync -a --partial --exclude "last*.ckpt" -e {shlex.quote(SSH)} {HOST}:{OUT}/ {OUT_DESA}/ && '
                     f'rsync -a -e {shlex.quote(SSH)} {HOST}:{GCP_REPO}/experiments/{NAME}/logs/ '
                     f'{REPO}/experiments/{NAME}/logs/gcp/', shell=True, capture_output=True, text=True)
  print('rsync rc', r.returncode, r.stderr[-2000:])
  queued = set(sh('squeue -u $USER -h -o %j').stdout.split())
  remote = sh(f'cd {OUT} && ls */checkpoints/*.ckpt').stdout.split()
  for rel in remote:
    run, name = rel.split('/')[0], rel.split('/')[-1]
    if name.startswith('last'):
      steps_left = any(p.startswith(f'{run}/') and not p.split('/')[-1].startswith('last') for p in remote)
      done = (f'{NAME}_{run}' not in queued and not steps_left
              and glob.glob(f'{OUT_DESA}/{run}/checkpoints/*-{MAX_STEPS}.ckpt'))
      if done:
        print('delete on GCP', rel, sh(f'rm {OUT}/{rel}').returncode)
      continue
    step = name.rsplit('-', 1)[-1][:-len('.ckpt')]
    done = all(os.path.exists(f'{OUT_DESA}/{run}/eval/step{step}_{tag(i, n)}/results.json')
               for i in (1, 2) for n in SAMPLING + FEW)
    if done and os.path.exists(f'{OUT_DESA}/{rel}') and md5(f'{OUT_DESA}/{rel}', False) == md5(f'{OUT}/{rel}', True):
      print('delete on GCP', rel, sh(f'rm {OUT}/{rel}').returncode)


def report():
  def acc(run, step, i, n):
    p = f'{OUT_DESA}/{run}/eval/step{step}_{tag(i, n)}/results.json'
    if not os.path.exists(p):
      return ''
    with open(p) as f:
      r = json.load(f)
    return f'{100 * r["accuracy"]:.2f} ({r["num_correct"]})'
  cols = [0] + list(STEPS)
  tables = []
  for n in FEW + SAMPLING:
    lines = [f'{n} sampling steps:\n', '| run | eval | ' + ' | '.join(f'{s // 1000}k' for s in cols) + ' |',
             '|---|---|' + '---:|' * len(cols)]
    for run, (method, _) in RUNS.items():
      for i in (1, 2):
        lines.append(f'| {run} | e{i} | '
                     + ' | '.join(acc(f'm-{method}_init' if s == 0 else run, s, i, n) for s in cols) + ' |')
    tables.append('\n'.join(lines))
  table = '\n\n'.join(tables)
  text = open(RESULTS).read() if os.path.exists(RESULTS) else '# Results\n'
  begin, end = '<!-- report:begin -->', '<!-- report:end -->'
  if begin in text:
    text = text[:text.index(begin)] + f'{begin}\n{table}\n{end}' + text[text.index(end) + len(end):]
  else:
    text += f'\n## GSM8K accuracy (%, correct of 1319)\n\n{begin}\n{table}\n{end}\n'
  open(RESULTS, 'w').write(text)
  print(table)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument('--runs', default=','.join(RUNS))
  ap.add_argument('--sync-code', action='store_true')
  ap.add_argument('--setup', action='store_true')
  ap.add_argument('--smoke', action='store_true')
  ap.add_argument('--stage', action='store_true')
  ap.add_argument('--migrate', action='store_true')
  ap.add_argument('--report', action='store_true')
  ap.add_argument('--multinode', type=int, default=0, help='training: N one-GPU VMs per run instead of one 4/8-GPU VM')
  ap.add_argument('--force', action='store_true', help='training: submit even if a job of that name is queued (held)')
  ap.add_argument('--dry-run', action='store_true')
  a = ap.parse_args()

  if a.sync_code:
    r = subprocess.run(f'cd {REPO} && rsync -a --relative --exclude __pycache__ -e {shlex.quote(SSH)} '
                       f'{" ".join(CODE)} {HOST}:{GCP_REPO}/', shell=True, capture_output=True, text=True)
    print(r.stdout, r.stderr, 'rc', r.returncode)
    print(sh(f'mkdir -p {GCP_REPO}/experiments/{NAME}/logs {OUT}').stderr)
    return
  if a.setup:   # the S-FLM checkpoint is already on GCP (hbfm_tinygsm_512); the DUO one comes from desa
    print(sh(f'mkdir -p {REL}/sfm && cd {REL} && ([ -f sfm/{os.path.basename(METHODS["sfm"][1])} ] || '
             f'cp {G}/s-flm-tgsm/checkpoints/tinygsm/sfm/{os.path.basename(METHODS["sfm"][1])} sfm/) && ls -la . sfm',
             timeout=1800).stdout)
    r = subprocess.run(f'rsync -a --partial -e {shlex.quote(SSH)} {SFM_HOME}/s-flm_release/tinygsm/duo.ckpt {HOST}:{REL}/',
                       shell=True, capture_output=True, text=True)
    print('duo rsync rc', r.returncode, r.stderr[-1000:])
    return
  if a.migrate:
    migrate()
    return
  if a.report:
    report()
    return

  queued = set(sh('squeue -u $USER -h -o %j').stdout.split())
  if a.smoke:   # 2 optimizer steps of every run on one GPU (crash test of the init load and self-correction)
    body = header() + 'set +e\n' + f'nvidia-smi --query-gpu=memory.used --format=csv,noheader -l 5 > {G}/tmp/bsct_smoke_mem_$SLURM_JOB_ID.txt &\n'
    for run in RUNS:
      body += f'echo "[$(date)] SMOKE {run}"\n' + train_cmd(run, f'{G}/tmp/bsct_smoke/{run}', steps=2, last_every=0)
    body += f'rm -rf {G}/tmp/bsct_smoke/*/checkpoints\necho "[$(date)] SMOKE DONE"\n'
    submit(f'{NAME}_smoke', body, 'a100-80g-x1,a100-80g-x1-use5', 1, a.dry_run)
    return
  if a.stage:
    for job, body in evals_todo(queued):
      submit(job, body, EVAL_POOLS, 1, a.dry_run)
    return
  for run in a.runs.split(','):
    # multi-node jobs are named apart so bsct_supervise.sh (8/4-GPU pool rotation) leaves them alone
    job = f'bsct-mn{a.multinode}_{run}' if a.multinode else f'{NAME}_{run}'
    if ((job in queued and not a.force) or glob.glob(f'{OUT_DESA}/{run}/checkpoints/*-{MAX_STEPS}.ckpt')
        or sh(f'ls {OUT}/{run}/checkpoints/*-{MAX_STEPS}.ckpt').stdout):
      print('skip (queued or done)', job)
      continue
    if a.multinode:
      submit(job, train_body(run, a.multinode), MN_POOLS, 1, a.dry_run, nodes=a.multinode)
    else:
      submit(job, train_body(run), TRAIN_POOLS, 4, a.dry_run)


if __name__ == '__main__':
  main()
