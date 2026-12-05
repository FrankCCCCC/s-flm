#!/bin/bash
# Code SFT (HumanEval-style OpenCoder educational_instruct, data/opencoder.yaml) of the released OWT S-FLM checkpoint (sphere-DiT, truncated adaptive schedule) (experiments/owt_sft/EXPERIMENT.md).
# Prompt clean and outside the loss; loss on answer + EOS + EOS padding. Constant LR after WARMUP steps, a fresh
# EMA, one weights-only checkpoint per epoch (+ last.ckpt every 100 steps for resuming). Extra hydra overrides
# can be appended as arguments.

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
INIT_CKPT="${INIT_CKPT:-/share/desa/nfs02/sc3379/sfm_home/s-flm_release/owt_sft_init/sfm.ckpt}"   # prep_init.py
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/code/sfm}"
RUN_NAME="${RUN_NAME:-code_sfm}"
WANDB_GROUP="${WANDB_GROUP:-code}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-2}"
GLOBAL_BATCH="${GLOBAL_BATCH:-256}"
PER_GPU_BS="${PER_GPU_BS:-8}"
NUM_WORKERS="${NUM_WORKERS:-4}"
SEQ_LEN="${SEQ_LEN:-1024}"
LR="${LR:-1e-4}"
WARMUP="${WARMUP:-100}"
MAX_EPOCHS="${MAX_EPOCHS:-5}"
SEED="${SEED:-1}"

cd "${REPO_ROOT}"

python -u -m main \
    data=opencoder \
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
    training.finetune_path="${INIT_CKPT}" \
    optim.lr="${LR}" \
    lr_scheduler=constant_warmup \
    lr_scheduler.num_warmup_steps="${WARMUP}" \
    seed="${SEED}" \
    loader.global_batch_size="${GLOBAL_BATCH}" \
    loader.batch_size="${PER_GPU_BS}" \
    loader.eval_batch_size="${PER_GPU_BS}" \
    loader.num_workers="${NUM_WORKERS}" \
    eval.generate_samples=False \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    trainer.max_steps=-1 \
    +trainer.max_epochs="${MAX_EPOCHS}" \
    trainer.val_check_interval=1.0 \
    trainer.check_val_every_n_epoch=1 \
    trainer.log_every_n_steps=10 \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=100 \
    callbacks.checkpoint_every_n_steps.save_top_k=0 \
    +callbacks.checkpoint_monitor.save_weights_only=True \
    +callbacks.epochs._target_=lightning.pytorch.callbacks.ModelCheckpoint \
    +callbacks.epochs.dirpath="${OUTPUT_DIR}/checkpoints" \
    +callbacks.epochs.every_n_epochs=1 \
    +callbacks.epochs.save_top_k=-1 \
    +callbacks.epochs.save_weights_only=True \
    "+callbacks.epochs.filename='ep{epoch:02d}_step{step}_val{val/nll:.4f}'" \
    +callbacks.epochs.auto_insert_metric_name=False \
    wandb.project=code \
    wandb.group="${WANDB_GROUP}" \
    +wandb.name="${RUN_NAME}" \
    +wandb.offline=true \
    hydra.run.dir="${OUTPUT_DIR}" \
    "$@"
