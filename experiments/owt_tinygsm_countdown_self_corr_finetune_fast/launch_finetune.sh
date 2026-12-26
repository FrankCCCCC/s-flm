#!/bin/bash
# Launch the two self-correction experiments, experiments/{owt,tinygsm}_self_corr_finetune_countdown_fast (run on the
# login node), for gpt2 / 1024 (OWT) and SmolLM-135M / 512 (TinyGSM):
#   1. the Countdown data caches (SFT, 1000-problem test subset): databench/countdown/prep_data.py on a compute node (an
#      existing cache is loaded, not rebuilt)
#   2. the training problems the pass@5 = 0 hard subsets are chosen from: databench/countdown/hard_subset.py pool on a
#      compute node (an existing pool is kept)
#   3. the two sweeps: fetch the init checkpoints, hard subsets, trainings, evaluations (SLURM jobs chained by
#      dependencies; rerun this script to submit what is missing)
# Usage: bash experiments/owt_tinygsm_countdown_self_corr_finetune_fast/launch_finetune.sh <partition> [--gpus N] [--dry_run]
#   (--gpus / --dry_run go to the sweeps; with --dry_run, steps 1-2 only print what they would run)
set -euo pipefail
PARTITION="${1:?usage: bash experiments/owt_tinygsm_countdown_self_corr_finetune_fast/launch_finetune.sh <partition> [--gpus N] [--dry_run]}"; shift
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY=/home/sc3379/anaconda3/envs/sfm/bin/python
CACHE=/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache   # CACHE and POOL of the sweeps
POOLS=/share/desa/nfs02/sc3379/sfm_home/outputs
DRY=0
case " $* " in *" --dry_run "*) DRY=1 ;; esac
cd "${REPO}"

run() {   # a CPU step on a compute node of the partition
  if [ "${DRY}" = 1 ]; then echo "[dry run] srun -p ${PARTITION} ... python $*"; return; fi
  srun -p "${PARTITION}" --exclude=desa-compute-01 --cpus-per-task=16 --mem=64G --time=3:00:00 \
    -J bash env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 TMPDIR=/home/sc3379/tmp "${PY}" "$@"
}

for x in "owt gpt2 1024" "tinygsm HuggingFaceTB/SmolLM-135M 512"; do
  read -r PRE TOKENIZER LENGTH <<< "${x}"
  ARGS=(--tokenizer "${TOKENIZER}" --length "${LENGTH}" --cache_dir "${CACHE}")
  run databench/countdown/prep_data.py "${ARGS[@]}" --test_size 1000
  run databench/countdown/hard_subset.py pool --pool "${POOLS}/${PRE}_countdown_finetune/pool_k5" "${ARGS[@]}"
done

for exp in owt_self_corr_finetune_countdown_fast tinygsm_self_corr_finetune_countdown_fast; do
  "${PY}" "experiments/${exp}/sweep.py" --partition "${PARTITION}" "$@"
done
