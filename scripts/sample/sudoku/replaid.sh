#!/bin/bash
# Eval for RePlaid: board accuracy with its DDPM ancestral sampler.
# EMBED_DIM must match training.

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CKPT_PATH="${CKPT_PATH:?set CKPT_PATH to the trained RePlaid sudoku checkpoint}"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
DIFFICULTY="${DIFFICULTY:-easy}"      # easy / medium / hard
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/eval_runs/sudoku/replaid_${DIFFICULTY}}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-1}"
SEED="${SEED:-1}"                     # seed of the board sampler
STEPS="${STEPS:-180}"                 # network evaluations: STEPS - 1 updates and the readout
TOPK_VELOCITY="${TOPK_VELOCITY:--1}"  # 1 = the argmax word's embedding, -1 = the average over the vocabulary
PSI_KAPPA="${PSI_KAPPA:-1.0}"         # Psi-sampler: probability a token keeps the sampler's own step (sampler.psi_kappa); 1 = the plain sampler
EMBED_DIM="${EMBED_DIM:-16}"          # must match training

cd "${REPO_ROOT}"

python -u -m main \
    mode=sudoku_eval \
    seed="${SEED}" \
    eval.checkpoint_path="${CKPT_PATH}" \
    eval.strict_loading=false \
    data=sudoku \
    data.cache_dir="${CACHE_DIR}" \
    data.difficulty="${DIFFICULTY}" \
    model=tiny-sphere-dit \
    +model.embed_dim="${EMBED_DIM}" \
    +model.prompt_embed=true \
    algo=replaid \
    noise=learned-gamma \
    sampler=replaid \
    sampler.noise_removal=greedy \
    sampler.top_k_velocity="${TOPK_VELOCITY}" \
    sampler.psi_kappa="${PSI_KAPPA}" \
    sampler.steps="${STEPS}" \
    sudoku.batch_size=64 \
    loader.eval_batch_size=64 \
    loader.num_workers=4 \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    sudoku.output_dir="${OUTPUT_DIR}" \
    +wandb.offline=True \
    hydra.run.dir="${OUTPUT_DIR}"
