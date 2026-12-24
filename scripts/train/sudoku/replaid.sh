#!/bin/bash
# Training for RePlaid (Yang et al., 2026; papers/Continuous Diffusion Scales
# Competitively with Discrete Diffusion for Language.pdf) without
# self-conditioning: Gaussian diffusion on unit-norm word embeddings of
# EMBED_DIM dimensions, trained on the VDM NELBO with a learned noise schedule
# and the output prior; the clues read their own embedding table.

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
DIFFICULTY="${DIFFICULTY:-easy}"      # easy / medium / hard
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/sudoku/replaid_${DIFFICULTY}}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-1}"
PER_GPU_BS="${PER_GPU_BS:-256}"      # micro-batch per GPU (accumulation = 256 / (DEVICES x PER_GPU_BS))
SEED="${SEED:-1}"                    # global random seed (L.seed_everything)
LR="${LR:-3e-4}"                     # AdamW learning rate of the backbone
EMBED_LR="${EMBED_LR:-1e-2}"         # learning rate of the word embeddings and of the noise schedule (the paper's; algo.embed_lr)
EMBED_DIM="${EMBED_DIM:-16}"         # dimension of the word embeddings the diffusion runs on (the paper's)
MAX_STEPS="${MAX_STEPS:-20000}"
CKPT_EVERY="${CKPT_EVERY:-5000}"
LR_SCHED="${LR_SCHED:-constant}"        # constant: flat after the warmup / cosine: the same warmup, then cosine decay to 1e-6 at MAX_STEPS
LR_WARMUP="${LR_WARMUP:-2500}"          # linear warmup steps
FINETUNE_PATH="${FINETUNE_PATH:-}"      # fine-tune from this checkpoint's EMA weights (fresh optimizer, step 0); empty = from scratch
if [ -n "${FINETUNE_PATH}" ]; then PRIOR_WARMUP="${PRIOR_WARMUP:-0}"; else PRIOR_WARMUP="${PRIOR_WARMUP:-5000}"; fi   # steps over which the output prior is ramped in (algo.output_prior_warmup_steps); a fine-tuned model already has it
SELF_CORRECTION="${SELF_CORRECTION:-False}"   # True: noise toward the model's prediction f_theta(z_0), the loss still against the data (training.self_correction)
SELF_CORRECTION_TARGET="${SELF_CORRECTION_TARGET:-argmax}"   # argmax / softmax / random / wrong_random (training.self_correction_target)
SELF_CORRECTION_WRONG_RATE="${SELF_CORRECTION_WRONG_RATE:-0.15}"   # random: probability a blank cell gets a wrong digit / wrong_random: a wrongly predicted one (training.self_correction_wrong_rate)
SELF_CORRECTION_GAMMA="${SELF_CORRECTION_GAMMA:-1.0}"   # share of the sequences on the self-correction bridge, the rest on the data bridge (training.self_correction_gamma)
SELF_CORRECTION_RAMP="${SELF_CORRECTION_RAMP:-[0,0]}"   # [start,end] steps of the half-cosine rise of that share from 0 (training.self_correction_ramp)
SELF_CORRECTION_ORIGIN_T="${SELF_CORRECTION_ORIGIN_T:-1.0}"   # noise time of the state the prediction is made from: 1 = pure noise, s < 1 = the data bridge at s (training.self_correction_origin_t)

case "${LR_SCHED}" in
  constant) SCHED_ARGS=(lr_scheduler.num_warmup_steps=${LR_WARMUP}) ;;
  cosine) SCHED_ARGS=(lr_scheduler=cosine_decay_warmup lr_scheduler.warmup_t=${LR_WARMUP} lr_scheduler.t_initial=$((MAX_STEPS - LR_WARMUP))) ;;
  *) echo "LR_SCHED must be constant or cosine, got ${LR_SCHED}" >&2; exit 1 ;;
esac

cd "${REPO_ROOT}"

python -u -m main \
    data=sudoku \
    data.cache_dir="${CACHE_DIR}" \
    data.difficulty="${DIFFICULTY}" \
    seed="${SEED}" \
    model=tiny-sphere-dit \
    +model.embed_dim="${EMBED_DIM}" \
    +model.prompt_embed=true \
    optim.lr="${LR}" \
    "${SCHED_ARGS[@]}" \
    training.finetune_path="${FINETUNE_PATH}" \
    algo=replaid \
    algo.embed_lr="${EMBED_LR}" \
    algo.output_prior_warmup_steps="${PRIOR_WARMUP}" \
    noise=learned-gamma \
    sampler=replaid \
    training.self_correction="${SELF_CORRECTION}" \
    training.self_correction_target="${SELF_CORRECTION_TARGET}" \
    training.self_correction_wrong_rate="${SELF_CORRECTION_WRONG_RATE}" \
    training.self_correction_gamma="${SELF_CORRECTION_GAMMA}" \
    training.self_correction_ramp="${SELF_CORRECTION_RAMP}" \
    training.self_correction_origin_t="${SELF_CORRECTION_ORIGIN_T}" \
    loader.global_batch_size=256 \
    loader.batch_size=${PER_GPU_BS} \
    loader.eval_batch_size=256 \
    loader.num_workers=8 \
    eval.generate_samples=False \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    trainer.val_check_interval=20_000 \
    trainer.limit_val_batches=0 \
    trainer.max_steps=${MAX_STEPS} \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=${CKPT_EVERY} \
    hydra.run.dir="${OUTPUT_DIR}"
