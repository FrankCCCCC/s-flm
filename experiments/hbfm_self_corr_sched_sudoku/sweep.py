#!/usr/bin/env python
"""hbfm_self_corr_sched_sudoku -- which gamma_t schedule (share of self-correction boards) gives the best HBFM
board accuracy after 20k pretraining steps.

Design and hypothesis: `EXPERIMENT.md`. Every cell is the recipe of ../hbfm_self_corr_pretrain_sudoku (cb-4, rate 3,
K -0.5, horosphere, LR 3e-4 constant after 2500 warmup steps, 20k steps, batch 256, EMA 0.9999, 2080 Ti) with the
`sc` target (the argmax of f_theta(z_0)) and its own gamma_t curve. A curve is 0 up to some step s0, so the cell
is that experiment's `ctrl` run of the same seed up to s0: it resumes from ctrl's full checkpoint (weights, EMA,
optimizer, LR schedule, data position) at the last multiple of 2500 <= s0 and trains only the remaining steps.

ORCHESTRATION ONLY -- calls scripts/train/sudoku/hbfm.sh + scripts/sample/sudoku/hbfm.sh. Idempotent: a cell whose
last step is scored or whose job is queued is skipped; a resubmitted OUTPUT_DIR resumes from checkpoints/last.ckpt.

Usage:  python sweep.py --stage {smoke,1} [--only SUBSTR] [--dry-run]
"""
import argparse
import glob
import os
import subprocess
import textwrap

from simple_slurm import Slurm

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROJECT = 'hbfm_self_corr_sched_sudoku'
EXP = f'{REPO}/experiments/{PROJECT}'
LOGS = f'{EXP}/logs'
SFM_HOME = '/share/desa/nfs02/sc3379/sfm_home'   # env + HF cache (the repo's outputs/ and data_cache/ links are dead)
OUT = f'{SFM_HOME}/outputs/{PROJECT}'
# ctrl (gamma = 0) and the `rise` / `half` curves come from here; every cell of this experiment forks a ctrl run.
BASE = f'{SFM_HOME}/outputs/hbfm_self_corr_pretrain_sudoku'
CACHE = '/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache'
GEOMETRY = ("EMBED_DIM=9 PROD_FACTOR_DIM='[3,3,3]' PROD_FACTOR_CURV='[-0.5,-0.5,-0.5]' GAUSS_CURV=-0.5 "
            'CURV_BOUND=4 PROPOSAL_RATE=3 T_MAX=6 FORWARD_TYPE=horosphere')
# Any free 2080 Ti: desa-compute-01 first, the shared gpu partition otherwise; a preempted job requeues and resumes.
SBATCH = dict(partition='desa,gpu', gres='gpu:nvidia_geforce_rtx_2080_ti:1', ntasks=1, cpus_per_task=1, mem='14G', requeue=True)

MAX_STEPS = 20000
WARMUP = 2500
CKPT_EVERY = 2500   # ctrl's checkpoint grid, hence the fork points
SCORE_EVERY = 5000
SEEDS = (1, 2, 3)
# gamma_t: (gamma, [s0, s1]) of the half-cosine rise from 0 (trainer_base.self_correction_gamma); s0 = s1 is a step.
CURVES = {f'step{s}': (1.0, (s, s)) for s in (5000, 7500, 10000, 12500, 15000)}
CURVES['ctrlfork'] = (0.0, (0, 0))   # smoke: ctrl itself, resumed, to check the fork reproduces ctrl
# Stage 2, soft schedules at the self-correction budget (mean gamma_t over the 20k steps) of a stage-1 step:
# 0.5 as step10000: a half-cosine rise centered at 10k, 5k or 10k wide; gamma = 2/3 held from 5k.
CURVES['cos7500to12500'] = (1.0, (7500, 12500))
CURVES['cos5000to15000'] = (1.0, (5000, 15000))
CURVES['g067from5000'] = (2 / 3, (5000, 5000))
# 0.375 as step12500: gamma = 0.75 held from 10k; gamma = 0.5 held from 5k.
CURVES['g075from10000'] = (0.75, (10000, 10000))
CURVES['g050from5000'] = (0.5, (5000, 5000))


def cell(curve, seed=1, steps=MAX_STEPS, every=CKPT_EVERY, fork=None):
    gamma, ramp = CURVES[curve]
    if fork is None:
        fork = ramp[0] // CKPT_EVERY * CKPT_EVERY
    return dict(curve=curve, seed=seed, steps=steps, every=every, gamma=gamma, ramp=ramp, fork=fork)


def tag_of(c):
    tag = f'curve-{c["curve"]}_seed-{c["seed"]}'
    return tag if c['steps'] == MAX_STEPS else f'{tag}_steps-{c["steps"]}'


STAGES = {
    # 300 steps from ctrl seed 1 at 17.5k: gamma = 0 must log ctrl's loss; step must log gamma = 1 from the first step.
    'smoke': [cell('ctrlfork', steps=17800, every=10000, fork=17500), cell('step15000', steps=17600, every=10000, fork=17500)],
    # The switch step: CE alone up to s, then every board on the self-correction bridge.
    '1': [cell(f'step{s}', seed) for seed in SEEDS for s in (5000, 7500, 10000, 12500, 15000)],
    # Soft gamma_t against the hard step of the same budget: is a mix better than CE, then self-correction alone?
    '2': [cell(curve, seed) for seed in SEEDS
          for curve in ('cos7500to12500', 'cos5000to15000', 'g067from5000', 'g075from10000', 'g050from5000')],
}


def prelude(tag):
    return textwrap.dedent(f'''\
        export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 SLURM_JOB_NAME=bash NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline
        export HF_HOME={SFM_HOME}/hf_cache XDG_CACHE_HOME={SFM_HOME}/cache MPLCONFIGDIR={SFM_HOME}/cache/matplotlib
        export WANDB_CACHE_DIR={SFM_HOME}/cache/wandb WANDB_CONFIG_DIR={SFM_HOME}/cache/wandb
        export TMPDIR=/home/sc3379/tmp/sched_${{SLURM_JOB_ID}}; mkdir -p $TMPDIR
        trap 'rm -rf "$TMPDIR"' EXIT
        export PATH={SFM_HOME}/envs/sfm/bin:$PATH
        cd {REPO}
        echo "[$(date)] {tag} on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader)"
        ''')


def eval_ckpts(seed, tdir):
    """Score every SCORE_EVERY-step checkpoint of this cell not scored yet (finished writing: older than 2 minutes)."""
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


def fork_ckpt(c):
    """ctrl's checkpoint of this seed at the fork step (a copy, never a link: the run overwrites last.ckpt)."""
    found = glob.glob(f'{BASE}/arm-ctrl_seed-{c["seed"]}/checkpoints/[0-9]*-{c["fork"]}.ckpt')
    assert len(found) == 1, f'no unique ctrl checkpoint at step {c["fork"]}: {found}'
    return found[0]


def train_body(c, tdir):
    tag = os.path.basename(tdir)
    ramp = f'[{c["ramp"][0]},{c["ramp"][1]}]'
    return prelude(tag) + textwrap.dedent(f'''\
        mkdir -p {tdir}/checkpoints
        [ -f {tdir}/checkpoints/last.ckpt ] || cp {fork_ckpt(c)} {tdir}/checkpoints/last.ckpt
        LR=3e-4 LR_SCHED=constant LR_WARMUP={WARMUP} SEED={c['seed']} {GEOMETRY} \\
            SELF_CORRECTION={c['gamma'] > 0} SELF_CORRECTION_TARGET=argmax \\
            SELF_CORRECTION_GAMMA={c['gamma']} SELF_CORRECTION_RAMP='{ramp}' \\
            CACHE_DIR={CACHE} OUTPUT_DIR={tdir} DEVICES=1 PER_GPU_BS=128 GLOBAL_BATCH=256 NUM_WORKERS=2 \\
            MAX_STEPS={c['steps']} CKPT_EVERY={c['every']} bash scripts/train/sudoku/hbfm.sh
        ''') + ('' if c['steps'] < MAX_STEPS else 'sleep 150   # the last checkpoint passes the 2-minute filter\n'
                + eval_ckpts(c['seed'], tdir)) + f'echo "[$(date)] DONE {tag}"\n'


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
    for c in STAGES[args.stage]:
        tdir = f'{OUT}/{tag_of(c)}'
        done = (f'{tdir}/eval/step-{MAX_STEPS}/results.json' if c['steps'] == MAX_STEPS
                else f'{tdir}/main.log')
        if not os.path.exists(done):
            # about 2 s per step on a 2080 Ti, plus about 13 minutes per scored checkpoint
            hours = 1 if c['steps'] < MAX_STEPS else 4 + (MAX_STEPS - c['fork']) // 1000
            jobs.append((f'hbfm_sched_{tag_of(c)}', train_body(c, tdir), hours))

    jobs = [j for j in jobs if args.only in j[0] and j[0] not in active]
    for name, body, hours in jobs:
        submit(name, body, hours, args.dry_run)
    print(f'stage {args.stage}: {len(jobs)} jobs')


if __name__ == '__main__':
    main()
