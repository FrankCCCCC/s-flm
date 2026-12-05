#!/bin/bash
# Countdown accuracy of a Countdown SFT checkpoint (scripts/train/countdown/sfm.sh): one answer per problem of DATA
# (countdown-heldout: the validation problems; countdown-test: the 10k test problems), scored by countdown_verifier.py
# -> ${OUTPUT_DIR}/results.json. Extra hydra overrides can be appended as arguments.

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CKPT_PATH="${CKPT_PATH:?set CKPT_PATH}"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/eval_runs/countdown/sfm}"
DATA="${DATA:-countdown-heldout}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-1}"
EVAL_BS="${EVAL_BS:-16}"
SEQ_LEN="${SEQ_LEN:-1024}"
STEPS="${STEPS:-1024}"
TOPK_VELOCITY="${TOPK_VELOCITY:--1}"   # 1 = top-1 velocity (near greedy), -1 = the full-vocabulary expected velocity
TEMPERATURE="${TEMPERATURE:-1.0}"
SEED="${SEED:-1}"

cd "${REPO_ROOT}"

python -u -m main \
    mode=countdown_eval \
    eval.checkpoint_path="${CKPT_PATH}" \
    data="${DATA}" \
    data.cache_dir="${CACHE_DIR}" \
    model=small-sphere-dit \
    model.init=ngpt \
    model.length="${SEQ_LEN}" \
    algo=sfm \
    algo.renormalize_weights=False \
    algo.invert_time_convention=false \
    noise=log-linear-adaptive \
    noise.alpha_max=0.121 \
    noise.adaptive_refit_every=50 \
    noise.adaptive_buffer_size=25600 \
    noise.adaptive_ema=0.9 \
    noise.adaptive_uniform_mix=1e-3 \
    sampler=sfm \
    sampler.noise_removal=greedy \
    sampler.velocity=exact \
    sampler.top_k_velocity="${TOPK_VELOCITY}" \
    sampler.steps="${STEPS}" \
    sampler.temperature="${TEMPERATURE}" \
    seed="${SEED}" \
    loader.eval_batch_size="${EVAL_BS}" \
    loader.num_workers=4 \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    countdown.output_dir="${OUTPUT_DIR}" \
    hydra.run.dir="${OUTPUT_DIR}" \
    "$@"
