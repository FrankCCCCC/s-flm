#!/bin/bash

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/tinygsm/ar}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-8}"
PER_GPU_BS="${PER_GPU_BS:-64}"
NUM_WORKERS="${NUM_WORKERS:-16}"
MAX_STEPS="${MAX_STEPS:-250_000}"
LR="${LR:-3e-4}"
SEED="${SEED:-1}"                    # global random seed (L.seed_everything)
FINETUNE_PATH="${FINETUNE_PATH:-}"   # checkpoint to fine-tune from (training.finetune_path: its EMA weights, fresh optimizer); empty = fresh init
CKPT_EVERY="${CKPT_EVERY:-10_000}"   # steps between the kept step checkpoints (callbacks.checkpoint_every_n_steps.every_n_train_steps)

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
    algo=ar \
    sampler=ar \
    seed="${SEED}" \
    optim.lr="${LR}" \
    training.finetune_path="${FINETUNE_PATH}" \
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
    hydra.run.dir="${OUTPUT_DIR}"
