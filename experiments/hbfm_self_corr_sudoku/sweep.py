#!/usr/bin/env python
"""hbfm_self_corr_sudoku -- fine-tune the pre-trained HBFM on bridges toward its own prediction.

Spec: `setup.md`. Design and hypothesis: `EXPERIMENT.md`.

Every cell fine-tunes the hbfm_rlf_ada_curv checkpoint of its seed (cb-4, rate 3, K -0.5, horosphere,
LR 3e-4: 59.1 +- 7.5 % boards) for 20k steps with CE against the data, from the EMA weights, on the
2080 Ti. arm `sc` noises toward the argmax of f_theta(z_0) (training.self_correction); arm `scs` toward
its softmax-weighted sum over normalized word embeddings; arm `scr` toward random wrong digits on 15 % of
the blank cells, no forward pass; arm `sc5k` noises toward the argmax
of the same run's fixed 5k-step checkpoint, which errs on training boards as often as the
final model does on validation boards; arm `ctrl` is the same fine-tune on the data bridge, the control
for what 20k more steps do by themselves.

ORCHESTRATION ONLY -- calls scripts/train/sudoku/hbfm.sh + scripts/sample/sudoku/hbfm.sh. Idempotent:
a cell whose last step is scored or whose job is queued is skipped; a resubmitted OUTPUT_DIR resumes
from checkpoints/last.ckpt.

Usage:  python sweep.py --stage {base,noop,smoke,1,2} [--only SUBSTR] [--dry-run]
        python sweep.py --stage curve   (score the finished checkpoints of the running cells)
        python sweep.py --stage diag --only SUBSTR   (diag.py on the last checkpoint of the finished cells)
        python report.py                ->  the table in RESULTS.md
"""
import argparse
import glob
import os
import subprocess
import textwrap

from simple_slurm import Slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROJECT = 'hbfm_self_corr_sudoku'
EXP = f'{REPO}/experiments/{PROJECT}'
LOGS = f'{EXP}/logs'
SFM_HOME = '/share/desa/nfs02/sc3379/sfm_home'   # env + HF cache (the repo's outputs/ and data_cache/ links into /share/thickstun are not readable)
OUT = f'{SFM_HOME}/outputs/{PROJECT}'
S_FLM = '/share/desa/nfs02/sc3379/workspace/research/s-flm'
CACHE = f'{S_FLM}/data_cache'
PRETRAINED = (f'{S_FLM}/outputs/hbfm_rlf_ada_curv/cb-4_mode-exp_rate-3_k-0.5_ub-na_tm-6_fwd-horo_lr-3e-4_seed-{{seed}}'
              '/checkpoints/last.ckpt')
GEOMETRY = ("EMBED_DIM=9 PROD_FACTOR_DIM='[3,3,3]' PROD_FACTOR_CURV='[-0.5,-0.5,-0.5]' GAUSS_CURV=-0.5 "
            'CURV_BOUND=4 PROPOSAL_RATE=3 T_MAX=6 FORWARD_TYPE=horosphere')
# Any free 2080 Ti: desa-compute-01 first, the shared gpu partition otherwise; a preempted job requeues and resumes.
SBATCH = dict(partition='desa,gpu', gres='gpu:nvidia_geforce_rtx_2080_ti:1', ntasks=1, cpus_per_task=1, mem='14G', requeue=True)

MAX_STEPS = 20000
CKPT_EVERY = 2500
WARMUP = 1000
SCORE_EVERY = 5000   # seeds 2 and 3: score less often than they checkpoint
TARGET = {'scs': 'softmax', 'scr': 'random'}   # training.self_correction_target of the arms, default argmax


def cell(lr, sched='constant', arm='sc', seed=1, steps=MAX_STEPS, every=CKPT_EVERY, warmup=WARMUP, score_every=None):
    return dict(lr=lr, sched=sched, arm=arm, seed=seed, steps=steps, every=every, warmup=warmup,
                score_every=score_every or every)


STAGES = {
    # A run with LR 0 at its one step: eval must give the pre-trained checkpoint's accuracy back.
    'noop': [cell('3e-4', steps=1, every=1)],
    # Does it run, how fast, and how quickly does accuracy move in the first 1000 steps.
    'smoke': [cell('1e-4', arm=arm, steps=1000, every=250, warmup=100) for arm in ('sc', 'ctrl')],
    # Seed 1: the LR under a cosine decay, which ends on small steps, and one control.
    '1': [cell(lr, 'cosine') for lr in ('1e-5', '3e-5', '1e-4', '3e-4')] + [cell('1e-4', 'cosine', 'ctrl')],
}


def tag_of(c):
    tag = f'arm-{c["arm"]}_lr-{c["lr"]}_sched-{c["sched"]}_seed-{c["seed"]}'
    return tag if c['steps'] == MAX_STEPS else f'{tag}_steps-{c["steps"]}'


def prelude(tag):
    return textwrap.dedent(f'''\
        export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline
        export HF_HOME={SFM_HOME}/hf_cache XDG_CACHE_HOME={SFM_HOME}/cache MPLCONFIGDIR={SFM_HOME}/cache/matplotlib
        export WANDB_CACHE_DIR={SFM_HOME}/cache/wandb WANDB_CONFIG_DIR={SFM_HOME}/cache/wandb
        export TMPDIR=/home/sc3379/tmp/sc_${{SLURM_JOB_ID}}; mkdir -p $TMPDIR
        trap 'rm -rf "$TMPDIR"' EXIT
        export PATH={SFM_HOME}/envs/sfm/bin:$PATH
        cd {REPO}
        echo "[$(date)] {tag} on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
        ''')


def eval_ckpts(c, tdir):
    """Score every step checkpoint not scored yet (finished writing: older than 2 minutes)."""
    return textwrap.dedent(f'''\
        for ckpt in $(find {tdir}/checkpoints -name '[0-9]*-[0-9]*.ckpt' -mmin +2 | sort -t- -k2 -n); do
          step=$(basename $ckpt .ckpt); step=${{step##*-}}
          [ $((step % {c.get('score_every', 1)})) -eq 0 ] || continue
          [ -f {tdir}/eval/step-$step/results.json ] && continue
          echo "[$(date)] EVAL step $step"
          SEED={c['seed']} {GEOMETRY} GLOBAL_BATCH=256 CACHE_DIR={CACHE} CKPT_PATH=$ckpt \\
              OUTPUT_DIR={tdir}/eval/step-$step DEVICES=1 bash scripts/sample/sudoku/hbfm.sh
        done
        ''')


def train_body(c, tdir):
    tag = os.path.basename(tdir)
    predictor = PRETRAINED.format(seed=c['seed']).replace('last.ckpt', '26-5000.ckpt') if c['arm'] == 'sc5k' else ''
    return prelude(tag) + textwrap.dedent(f'''\
        python experiment.py {tdir} {PROJECT} {tag}
        LR={c['lr']} LR_SCHED={c['sched']} LR_WARMUP={c['warmup']} SEED={c['seed']} {GEOMETRY} \\
            FINETUNE_PATH={PRETRAINED.format(seed=c['seed'])} SELF_CORRECTION={c['arm'] != 'ctrl'} \\
            SELF_CORRECTION_TARGET={TARGET.get(c['arm'], 'argmax')} SELF_CORRECTION_PREDICTOR={predictor} \\
            CACHE_DIR={CACHE} OUTPUT_DIR={tdir} DEVICES=1 PER_GPU_BS=128 GLOBAL_BATCH=256 NUM_WORKERS=2 \\
            MAX_STEPS={c['steps']} CKPT_EVERY={c['every']} bash scripts/train/sudoku/hbfm.sh
        sleep 150   # the last checkpoint passes the 2-minute filter of the scoring loop
        ''') + eval_ckpts(c, tdir) + f'echo "[$(date)] DONE {tag}"\n'


def base_body(seed):
    """The pre-trained checkpoint under this code: board accuracy and the correction diagnostic."""
    tdir = f'{OUT}/base_seed-{seed}'
    ckpt = PRETRAINED.format(seed=seed)
    return prelude(f'base_seed-{seed}') + textwrap.dedent(f'''\
        SEED={seed} {GEOMETRY} GLOBAL_BATCH=256 CACHE_DIR={CACHE} CKPT_PATH={ckpt} \\
            OUTPUT_DIR={tdir}/eval DEVICES=1 bash scripts/sample/sudoku/hbfm.sh
        python experiments/{PROJECT}/diag.py --ckpt {ckpt} --out {tdir}/diag.json --cache {CACHE} --seed {seed}
        ''')


def diag_body(tdir, seed, step):
    """The correction diagnostic of a cell's end-of-schedule checkpoint, on validation and training boards."""
    return prelude(f'diag_{os.path.basename(tdir)}') + ''.join(textwrap.dedent(f'''\
        python experiments/{PROJECT}/diag.py --ckpt $(ls {tdir}/checkpoints/*-{step}.ckpt) --out {tdir}/diag_{split}.json \\
            --cache {CACHE} --seed {seed} --split {split}
        ''') for split in ('valid', 'train'))


def submit(name, body, hours, dry):
    if dry:
        print(f'  [dry] {name}\n{textwrap.indent(body, "      ")}')
        return
    slurm = Slurm(job_name=name, time=f'{hours}:00:00', output=f'{LOGS}/{name}_%j.log', **SBATCH)
    print(f'  submitted {name}: job {slurm.sbatch(body)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True)
    ap.add_argument('--only', default='', help='substring filter on the job name')
    ap.add_argument('--cells', default='', help='stage 2: LR:SCHED[:ARM] list, e.g. 1e-4:cosine:sc,1e-4:cosine:ctrl')
    ap.add_argument('--seeds', default='2,3', help='stage 2: comma list of seeds')
    ap.add_argument('--steps', type=int, default=MAX_STEPS, help='stage 2: total steps, where the cosine also ends')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    out = subprocess.run(['squeue', '-h', '-u', 'sc3379', '-o', '%j'], capture_output=True, text=True).stdout
    active = set(out.split())

    jobs = []
    if args.stage == 'base':
        jobs = [(f'hbfm_sc_base_seed-{s}', base_body(s), 2) for s in (1, 2, 3)
                if not os.path.exists(f'{OUT}/base_seed-{s}/diag.json')]
    elif args.stage == 'curve':
        for tdir in sorted(glob.glob(f'{OUT}/arm-*')):
            tag = os.path.basename(tdir)
            seed = int(tag.split('_seed-')[1].split('_')[0])
            jobs.append((f'hbfm_sc_curve_{tag}', prelude(tag) + eval_ckpts(dict(seed=seed), tdir), 6))
    elif args.stage == 'diag':
        for tdir in sorted(glob.glob(f'{OUT}/arm-*')):
            tag = os.path.basename(tdir)
            seed = int(tag.split('_seed-')[1].split('_')[0])
            step = int(tag.split('_steps-')[1]) if '_steps-' in tag else MAX_STEPS
            if os.path.exists(f'{tdir}/eval/step-{step}/results.json') and not os.path.exists(f'{tdir}/diag_train.json'):
                jobs.append((f'hbfm_sc_diag_{tag}', diag_body(tdir, seed, step), 1))
    else:
        if args.stage == '2':
            cells = [cell(lr, sched, *arm, seed=int(s), steps=args.steps, score_every=SCORE_EVERY) for s in args.seeds.split(',')
                     for lr, sched, *arm in (x.split(':') for x in args.cells.split(','))]
        else:
            cells = STAGES[args.stage]
        for c in cells:
            tdir = f'{OUT}/{tag_of(c)}'
            if not os.path.exists(f'{tdir}/eval/step-{c["steps"]}/results.json'):
                jobs.append((f'hbfm_sc_{tag_of(c)}', train_body(c, tdir), 30))

    jobs = [j for j in jobs if args.only in j[0] and j[0] not in active]
    for name, body, hours in jobs:
        submit(name, body, hours, args.dry_run)
    print(f'stage {args.stage}: {len(jobs)} jobs')


if __name__ == '__main__':
    main()
