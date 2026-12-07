#!/bin/bash

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/tinygsm/duo}"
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
SELF_CORRECTION_FIT_SCHEDULE="${SELF_CORRECTION_FIT_SCHEDULE:-True}"   # LOSS_TYPE=ada_ce: False = only the data rows fit the adaptive schedule (training.self_correction_fit_schedule)
LOSS_TYPE="${LOSS_TYPE:-elbo}"       # elbo: the NELBO on the log-linear schedule / ada_ce: the plain CE at noise levels drawn by the adaptive (InfoNoise) log-linear schedule (algo.loss_type)
ADA_UNIFORM_MIX="${ADA_UNIFORM_MIX:-1e-3}"   # ada_ce: share of the uniform density in the schedule's draw of t; 1.0 = no adaptation, the plain CE on the log-linear schedule (noise.adaptive_uniform_mix)
ADAPTIVE="${ADAPTIVE:-False}"   # True: the adaptive log-linear schedule (the ada_ce settings below) with any LOSS_TYPE; with LOSS_TYPE=elbo this is ada_elbo, the NELBO on the adaptive schedule. ada_ce always uses it
POSTERIOR_MODEL_PARAM_WEIGHT="${POSTERIOR_MODEL_PARAM_WEIGHT:-0.0}"   # w: x_theta = softmax(logits + w log q(z_t | x)), the posterior parametrization; 0 = the regular softmax(logits) (algo.posterior_model_param_weight)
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

# ada_ce: the adaptive schedule, with the settings of sfm_sphere_dit_truncated_adaptive_no_renorm.sh
if [ "${LOSS_TYPE}" = "ada_ce" ] || [ "${ADAPTIVE}" = "True" ]; then
  NOISE_ARGS=(noise=log-linear-adaptive noise.adaptive_refit_every=50 noise.adaptive_buffer_size=$((50 * 512)) noise.adaptive_ema=0.9 noise.adaptive_uniform_mix=${ADA_UNIFORM_MIX})
else
  NOISE_ARGS=(noise=log-linear)
fi

cd "${REPO_ROOT}"

python -u -m main \
    data=tiny-gsm \
    data.cache_dir="${CACHE_DIR}" \
    data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M \
    data.wrap=False \
    data.train_on_prompt=False \
    data.train_on_pad=True \
    data.filter_too_long=True \
    model=small \
    model.length=512 \
    algo=duo-base \
    algo.loss_type="${LOSS_TYPE}" \
    algo.posterior_model_param_weight="${POSTERIOR_MODEL_PARAM_WEIGHT}" \
    "${NOISE_ARGS[@]}" \
    seed="${SEED}" \
    optim.lr="${LR}" \
    training.finetune_path="${FINETUNE_PATH}" \
    training.self_correction="${SELF_CORRECTION}" \
    training.self_correction_target="${SELF_CORRECTION_TARGET}" \
    training.self_correction_gamma="${SELF_CORRECTION_GAMMA}" \
    training.self_correction_ramp="${SELF_CORRECTION_RAMP}" \
    training.self_correction_tau="${SELF_CORRECTION_TAU}" \
    training.self_correction_fit_schedule="${SELF_CORRECTION_FIT_SCHEDULE}" \
    loader.global_batch_size=512 \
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
