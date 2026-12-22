#!/bin/bash

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CKPT_PATH="${CKPT_PATH:?set CKPT_PATH to the trained Duo sudoku checkpoint}"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
DIFFICULTY="${DIFFICULTY:-easy}"      # easy / medium / hard
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/eval_runs/sudoku/duo_${DIFFICULTY}}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-1}"
STEPS="${STEPS:-180}"
TEMPERATURE="${TEMPERATURE:-1.0}"     # divides the logits; ~0 (e.g. 1e-3) puts the prediction on its top word, the analog of top_k_velocity=1
NOISE_REMOVAL="${NOISE_REMOVAL:-ancestral}"   # last step: ancestral (sample) / greedy (argmax)
PSI_KAPPA="${PSI_KAPPA:-1.0}"         # Psi-sampler: probability a token keeps the ancestral step (sampler.psi_kappa); 1 = the ancestral sampler
PSI_ETA="${PSI_ETA:-0.0}"             # > 0: the Psi paper's rescale schedule instead of a constant kappa (sampler.psi_eta)

cd "${REPO_ROOT}"

python -u -m main \
    mode=sudoku_eval \
    eval.checkpoint_path="${CKPT_PATH}" \
    eval.strict_loading=false \
    data=sudoku \
    data.cache_dir="${CACHE_DIR}" \
    data.difficulty="${DIFFICULTY}" \
    model=tiny \
    algo=duo-base \
    sampler=ancestral \
    sampler.steps="${STEPS}" \
    sampler.noise_removal="${NOISE_REMOVAL}" \
    sampler.temperature="${TEMPERATURE}" \
    sampler.psi_kappa="${PSI_KAPPA}" \
    sampler.psi_eta="${PSI_ETA}" \
    sudoku.batch_size=64 \
    loader.eval_batch_size=64 \
    loader.num_workers=4 \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    sudoku.output_dir="${OUTPUT_DIR}" \
    +wandb.offline=True \
    hydra.run.dir="${OUTPUT_DIR}"
