#!/bin/bash

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CKPT_PATH="${CKPT_PATH:-${REPO_ROOT}/checkpoints/tinygsm/duo.ckpt}"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/eval_runs/tinygsm/duo}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-1}"
STEPS="${STEPS:-32}"
TEMPERATURE="${TEMPERATURE:-1.0}"     # divides the logits; ~0 (e.g. 1e-3) puts the prediction on its top word, the analog of top_k_velocity=1
NOISE_REMOVAL="${NOISE_REMOVAL:-ancestral}"   # last step: ancestral (sample) / greedy (argmax)
EVAL_BS="${EVAL_BS:-32}"
LOSS_TYPE="${LOSS_TYPE:-elbo}"         # ada_ce: the sampler's steps follow the adaptive schedule the checkpoint was trained with (scripts/train/tinygsm/duo.sh); elbo: the log-linear schedule
ADAPTIVE="${ADAPTIVE:-False}"          # True: the adaptive schedule of the checkpoint with any LOSS_TYPE: set it for a checkpoint trained with ADAPTIVE=True (ada_elbo). ada_ce always uses it
POSTERIOR_MODEL_PARAM_WEIGHT="${POSTERIOR_MODEL_PARAM_WEIGHT:-0.0}"   # the checkpoint's training value (part of the model; algo.posterior_model_param_weight)
POSTERIOR_DECODE="${POSTERIOR_DECODE:-False}"   # True: the temperature and the greedy last step act on log x_theta + w log(b / a) [word on display] (sampler.posterior_decode)
POSTERIOR_DECODE_WEIGHT="${POSTERIOR_DECODE_WEIGHT:-1.0}"   # w of POSTERIOR_DECODE: 1 = the posterior of x_0, 0 = x_theta alone (sampler.posterior_decode_weight)
LAST_STEP_EVIDENCE="${LAST_STEP_EVIDENCE:-0.0}"   # TEMPERATURE=1, standard decode: the greedy last step takes the argmax of log x_theta + w log(b / a) [word on display] (sampler.last_step_evidence)

if [ "${LOSS_TYPE}" = "ada_ce" ] || [ "${ADAPTIVE}" = "True" ]; then
  NOISE_ARGS=(noise=log-linear-adaptive noise.adaptive_refit_every=50 noise.adaptive_buffer_size=$((50 * 512)) noise.adaptive_ema=0.9 noise.adaptive_uniform_mix=1e-3)
else
  NOISE_ARGS=(noise=log-linear)
fi

cd "${REPO_ROOT}"

python -u -m main \
    mode=gsm8k_eval \
    eval.checkpoint_path="${CKPT_PATH}" \
    data=gsm8k-test \
    data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M \
    data.cache_dir="${CACHE_DIR}" \
    model=small \
    model.length=512 \
    algo=duo-base \
    algo.loss_type="${LOSS_TYPE}" \
    algo.posterior_model_param_weight="${POSTERIOR_MODEL_PARAM_WEIGHT}" \
    "${NOISE_ARGS[@]}" \
    sampler=ancestral \
    sampler.steps="${STEPS}" \
    sampler.noise_removal="${NOISE_REMOVAL}" \
    sampler.temperature="${TEMPERATURE}" \
    sampler.posterior_decode="${POSTERIOR_DECODE}" \
    sampler.posterior_decode_weight="${POSTERIOR_DECODE_WEIGHT}" \
    sampler.last_step_evidence="${LAST_STEP_EVIDENCE}" \
    loader.eval_batch_size="${EVAL_BS}" \
    loader.num_workers=4 \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    gsm8k.output_dir="${OUTPUT_DIR}" \
    +wandb.offline=True \
    hydra.run.dir="${OUTPUT_DIR}"
