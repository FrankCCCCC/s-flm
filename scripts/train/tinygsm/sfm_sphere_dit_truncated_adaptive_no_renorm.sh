#!/bin/bash

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/tinygsm/sfm_sphere_dit_truncated_adaptive_no_renorm}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-8}"
PER_GPU_BS="${PER_GPU_BS:-64}"
NUM_WORKERS="${NUM_WORKERS:-16}"
MAX_STEPS="${MAX_STEPS:-250_000}"
LR="${LR:-3e-4}"
SEED="${SEED:-1}"                    # global random seed (L.seed_everything)
FINETUNE_PATH="${FINETUNE_PATH:-}"   # checkpoint to fine-tune from (training.finetune_path: its EMA weights, fresh optimizer); empty = fresh init
SELF_CORRECTION="${SELF_CORRECTION:-False}"   # True: noise toward the model's prediction f_theta(z_0), the loss still against the data (training.self_correction)
SELF_CORRECTION_TARGET="${SELF_CORRECTION_TARGET:-argmax}"   # argmax / softmax / random (training.self_correction_target)
SELF_CORRECTION_GAMMA="${SELF_CORRECTION_GAMMA:-1.0}"   # share of the sequences on the self-correction bridge, the rest on the data bridge (training.self_correction_gamma)
SELF_CORRECTION_RAMP="${SELF_CORRECTION_RAMP:-[0,0]}"   # [start,end] steps of the half-cosine rise of that share from 0 (training.self_correction_ramp)
SELF_CORRECTION_TAU="${SELF_CORRECTION_TAU:-1.0}"   # schedule sampling: the self-correction rows only at times up to tau, 0 = noise, 1 = data (training.self_correction_tau)
CKPT_EVERY="${CKPT_EVERY:-10_000}"   # steps between the kept step checkpoints (callbacks.checkpoint_every_n_steps.every_n_train_steps)
LAST_EVERY="${LAST_EVERY:-0}"   # > 0: also refresh last.ckpt (the resume point) every LAST_EVERY steps, e.g. on spot VMs; 0 = only with the CKPT_EVERY checkpoints

LAST_ARGS=()
if [ "${LAST_EVERY}" -gt 0 ]; then
  LAST_ARGS=(
    +callbacks.last_every_n_steps._target_=lightning.pytorch.callbacks.ModelCheckpoint
    +callbacks.last_every_n_steps.dirpath="${OUTPUT_DIR}/checkpoints"
    +callbacks.last_every_n_steps.every_n_train_steps=${LAST_EVERY}
    +callbacks.last_every_n_steps.save_top_k=0
    +callbacks.last_every_n_steps.save_last=True
  )
fi

GLOBAL_BS=512
BUF_SIZE=$((50 * GLOBAL_BS))

cd "${REPO_ROOT}"

python -u -m main \
    data=tiny-gsm \
    data.cache_dir="${CACHE_DIR}" \
    data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M \
    data.wrap=False \
    data.train_on_prompt=False \
    data.train_on_pad=True \
    data.filter_too_long=True \
    model=small-sphere-dit \
    model.init=ngpt \
    model.length=512 \
    algo=sfm \
    algo.renormalize_weights=False \
    algo.invert_time_convention=false \
    noise=log-linear-adaptive \
    noise.alpha_max=0.121 \
    noise.adaptive_plot_profile=true \
    noise.adaptive_refit_every=50 \
    noise.adaptive_buffer_size=${BUF_SIZE} \
    noise.adaptive_ema=0.9 \
    noise.adaptive_uniform_mix=1e-3 \
    seed="${SEED}" \
    optim.lr="${LR}" \
    training.finetune_path="${FINETUNE_PATH}" \
    training.self_correction="${SELF_CORRECTION}" \
    training.self_correction_target="${SELF_CORRECTION_TARGET}" \
    training.self_correction_gamma="${SELF_CORRECTION_GAMMA}" \
    training.self_correction_ramp="${SELF_CORRECTION_RAMP}" \
    training.self_correction_tau="${SELF_CORRECTION_TAU}" \
    loader.global_batch_size=${GLOBAL_BS} \
    loader.batch_size="${PER_GPU_BS}" \
    loader.eval_batch_size="${PER_GPU_BS}" \
    loader.num_workers="${NUM_WORKERS}" \
    eval.generate_samples=False \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    trainer.val_check_interval=10_000 \
    trainer.max_steps="${MAX_STEPS}" \
    trainer.limit_val_batches=500 \
    callbacks.checkpoint_every_n_steps.every_n_train_steps="${CKPT_EVERY}" \
    "${LAST_ARGS[@]}" \
    hydra.run.dir="${OUTPUT_DIR}"
