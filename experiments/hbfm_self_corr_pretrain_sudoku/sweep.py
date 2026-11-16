#!/usr/bin/env python
"""hbfm_self_corr_pretrain_sudoku -- pretrain HBFM on a mix of the data bridge and the self-correction bridge.

Design and hypothesis: `EXPERIMENT.md`. Every cell trains the hbfm_rlf_ada_curv recipe from scratch (cb-4, rate 3,
K -0.5, horosphere, LR 3e-4 constant after 2500 warmup steps, 20k steps, batch 256, EMA 0.9999) on the 2080 Ti.
A share gamma_t of each micro-batch's boards runs on the bridge toward the model's own prediction f_theta(z_0)
(training.self_correction_gamma / _ramp), the rest on the data bridge; the CE is against the data on both.
arm `sc`: the argmax of f_theta(z_0); arm `scs`: its softmax-weighted sum over normalized word embeddings;
arm `ctrl`: gamma = 0, the original recipe under this code.

ORCHESTRATION ONLY -- calls scripts/train/sudoku/hbfm.sh + scripts/sample/sudoku/hbfm.sh. Idempotent: a cell whose
last step is scored or whose job is queued is skipped; a resubmitted OUTPUT_DIR resumes from checkpoints/last.ckpt.

Usage:  python sweep.py --stage {smoke,1,2,half23} [--only SUBSTR] [--dry-run]
        python sweep.py --stage diag  (diag.py of hbfm_self_corr_sudoku on the step-20k checkpoint of finished cells)
        python sweep.py --stage viz   (the two Sudoku figures of visualization/ on the seed-1 cells)
        python report.py              ->  the tables in RESULTS.md
"""
import argparse
import glob
import os
import subprocess
import textwrap

from simple_slurm import Slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROJECT = 'hbfm_self_corr_pretrain_sudoku'
EXP = f'{REPO}/experiments/{PROJECT}'
LOGS = f'{EXP}/logs'
FIGURES = f'{EXP}/figures'
SFM_HOME = '/share/desa/nfs02/sc3379/sfm_home'   # env + HF cache (the repo's outputs/ and data_cache/ links are dead)
OUT = f'{SFM_HOME}/outputs/{PROJECT}'
S_FLM = '/share/desa/nfs02/sc3379/workspace/research/s-flm'
CACHE = f'{S_FLM}/data_cache'
# The gamma = 0 recipe as trained in Oct 2026 under the parent branch: the reference of every seed.
PRETRAINED = f'{S_FLM}/outputs/hbfm_rlf_ada_curv/cb-4_mode-exp_rate-3_k-0.5_ub-na_tm-6_fwd-horo_lr-3e-4_seed-{{seed}}'
GEOMETRY = ("EMBED_DIM=9 PROD_FACTOR_DIM='[3,3,3]' PROD_FACTOR_CURV='[-0.5,-0.5,-0.5]' GAUSS_CURV=-0.5 "
            'CURV_BOUND=4 PROPOSAL_RATE=3 T_MAX=6 FORWARD_TYPE=horosphere')
# Any free 2080 Ti: desa-compute-01 first, the shared gpu partition otherwise; a preempted job requeues and resumes.
SBATCH = dict(partition='desa,gpu', gres='gpu:nvidia_geforce_rtx_2080_ti:1', ntasks=1, cpus_per_task=1, mem='14G', requeue=True)

MAX_STEPS = 20000
WARMUP = 2500
CKPT_EVERY = 2500
SCORE_EVERY = 5000
TARGET = {'sc': 'argmax', 'scs': 'softmax'}
# gamma_t: (gamma, [start, end]) of the half-cosine rise from 0 (trainer_base.self_correction_gamma).
CURVES = {
    'rise': (1.0, (WARMUP, MAX_STEPS)),   # 0 through the LR warmup, then up to all boards at the last step
    'half': (0.5, (WARMUP, 2 * WARMUP)),  # 0 through the LR warmup, up to half the boards by step 5k, then held
}


def cell(arm, curve='', seed=1, steps=MAX_STEPS, every=CKPT_EVERY, gamma=None, ramp=None):
    g, r = CURVES.get(curve, (0.0, (0, 0)))
    return dict(arm=arm, curve=curve, seed=seed, steps=steps, every=every,
                gamma=g if gamma is None else gamma, ramp=r if ramp is None else ramp)


def tag_of(c):
    curve = f'_curve-{c["curve"]}' if c['curve'] else ''
    tag = f'arm-{c["arm"]}{curve}_seed-{c["seed"]}'
    return tag if c['steps'] == MAX_STEPS else f'{tag}_steps-{c["steps"]}'


STAGES = {
    # Runs end to end through the mixing, with the share already > 0 at step 1.
    'smoke': [cell(arm, 'smoke', steps=300, every=300, gamma=0.5, ramp=(0, 100)) for arm in ('sc', 'scs')],
    # Seed 1 of every config first: it also feeds the figures.
    '1': [cell('ctrl')] + [cell(arm, curve) for curve in ('rise', 'half') for arm in ('sc', 'scs')],
    '2': [cell(arm, 'rise', seed=s) for s in (2, 3) for arm in ('sc', 'scs')] + [cell('ctrl', seed=s) for s in (2, 3)],
    'half23': [cell(arm, 'half', seed=s) for s in (2, 3) for arm in ('sc', 'scs')],
}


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


def eval_ckpts(seed, tdir):
    """Score every SCORE_EVERY-step checkpoint not scored yet (finished writing: older than 2 minutes)."""
    return textwrap.dedent(f'''\
        for ckpt in $(find {tdir}/checkpoints -name '[0-9]*-[0-9]*.ckpt' -mmin +2 | sort -t- -k2 -n); do
          step=$(basename $ckpt .ckpt); step=${{step##*-}}
          [ $((step % {SCORE_EVERY})) -eq 0 ] || continue
          [ -f {tdir}/eval/step-$step/results.json ] && continue
          echo "[$(date)] EVAL step $step"
          SEED={seed} {GEOMETRY} GLOBAL_BATCH=256 CACHE_DIR={CACHE} CKPT_PATH=$ckpt \\
              OUTPUT_DIR={tdir}/eval/step-$step DEVICES=1 bash scripts/sample/sudoku/hbfm.sh
        done
        ''')


def train_body(c, tdir):
    tag = os.path.basename(tdir)
    ramp = f'[{c["ramp"][0]},{c["ramp"][1]}]'
    return prelude(tag) + textwrap.dedent(f'''\
        python experiment.py {tdir} {PROJECT} {tag}
        LR=3e-4 LR_SCHED=constant LR_WARMUP={WARMUP} SEED={c['seed']} {GEOMETRY} \\
            SELF_CORRECTION={c['arm'] != 'ctrl'} SELF_CORRECTION_TARGET={TARGET.get(c['arm'], 'argmax')} \\
            SELF_CORRECTION_GAMMA={c['gamma']} SELF_CORRECTION_RAMP='{ramp}' \\
            CACHE_DIR={CACHE} OUTPUT_DIR={tdir} DEVICES=1 PER_GPU_BS=128 GLOBAL_BATCH=256 NUM_WORKERS=2 \\
            MAX_STEPS={c['steps']} CKPT_EVERY={c['every']} bash scripts/train/sudoku/hbfm.sh
        ''') + ('' if c['steps'] < SCORE_EVERY else 'sleep 150   # the last checkpoint passes the 2-minute filter\n'
                + eval_ckpts(c['seed'], tdir)) + f'echo "[$(date)] DONE {tag}"\n'


def diag_body(tdir, seed):
    """diag.py (hbfm_self_corr_sudoku) on the step-20k checkpoint, on validation and training boards."""
    return prelude(f'diag_{os.path.basename(tdir)}') + ''.join(textwrap.dedent(f'''\
        python experiments/hbfm_self_corr_sudoku/diag.py --ckpt $(ls {tdir}/checkpoints/*-{MAX_STEPS}.ckpt) \\
            --out {tdir}/diag_{split}.json --cache {CACHE} --seed {seed} --split {split}
        ''') for split in ('valid', 'train'))


def viz_body(tdir, ckpt, name):
    """visualization/: the boards stage by stage coloured by the model's confidence, and the empty-cell /
    board accuracy of the argmax along the sampler on the 2000 validation boards."""
    return prelude(f'viz_{name}') + textwrap.dedent(f'''\
        python visualization/sudoku_boards_stages.py {tdir} --ckpt {ckpt} --cache {CACHE} --color confidence \\
            --out {FIGURES}/boards_stages_{name}.png
        python visualization/sudoku_acc_diffusion_time.py {tdir} --ckpt {ckpt} --cache {CACHE} \\
            --out {FIGURES}/acc_diffusion_time_{name}.png
        ''')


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
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    os.makedirs(LOGS, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    out = subprocess.run(['squeue', '-h', '-u', 'sc3379', '-o', '%j'], capture_output=True, text=True).stdout
    active = set(out.split())

    jobs = []
    if args.stage == 'diag':
        for tdir in sorted(glob.glob(f'{OUT}/arm-*_seed-[0-9]')):
            seed = int(tdir.split('_seed-')[1])
            if os.path.exists(f'{tdir}/eval/step-{MAX_STEPS}/results.json') and not os.path.exists(f'{tdir}/diag_train.json'):
                jobs.append((f'hbfm_scp_diag_{os.path.basename(tdir)}', diag_body(tdir, seed), 1))
    elif args.stage == 'viz':
        os.makedirs(FIGURES, exist_ok=True)
        cells = [(PRETRAINED.format(seed=1), 'last.ckpt', 'pretrained_oct_seed-1')]
        cells += [(tdir, f'{os.path.basename(c)}', os.path.basename(tdir)) for tdir in sorted(glob.glob(f'{OUT}/arm-*_seed-1'))
                  for c in glob.glob(f'{tdir}/checkpoints/*-{MAX_STEPS}.ckpt')]
        jobs = [(f'hbfm_scp_viz_{name}', viz_body(tdir, ckpt, name), 2) for tdir, ckpt, name in cells
                if not os.path.exists(f'{FIGURES}/acc_diffusion_time_{name}.json')]
    else:
        for c in STAGES[args.stage]:
            tdir = f'{OUT}/{tag_of(c)}'
            done = (f'{tdir}/eval/step-{c["steps"]}/results.json' if c['steps'] >= SCORE_EVERY
                    else f'{tdir}/checkpoints/last.ckpt')
            if not os.path.exists(done):
                jobs.append((f'hbfm_scp_{tag_of(c)}', train_body(c, tdir), 1 if c['steps'] < SCORE_EVERY else 30))

    jobs = [j for j in jobs if args.only in j[0] and j[0] not in active]
    for name, body, hours in jobs:
        submit(name, body, hours, args.dry_run)
    print(f'stage {args.stage}: {len(jobs)} jobs')


if __name__ == '__main__':
    main()
