#!/bin/bash
# Launch the four SFT experiments, experiments/{owt,tinygsm}_{countdown,opencode}_finetune (run on the login node):
#   1. the OpenCoder data caches with 1000 held-out problems, for gpt2 / 1024 (OWT) and SmolLM-135M / 512 (TinyGSM):
#      databench/opencoder/prep_data.py on a compute node (an existing cache is loaded, not rebuilt)
#   2. the TinyGSM starting checkpoints (released ones, EMA + loop counters reset) if missing: trainer/prep_init.py on a
#      compute node; the OWT ones are owt_sft_init/ (made for experiments/owt_sft)
#   3. the four sweeps, 12 SLURM jobs each
# Usage: bash experiments/owt_tinygsm_code_countdown_finetune/launch_finetune.sh <partition> [--gpus N] [--dry_run]
#   (--gpus / --dry_run go to the sweeps; with --dry_run, steps 1-2 only print what they would run)
set -euo pipefail
PARTITION="${1:?usage: bash experiments/owt_tinygsm_code_countdown_finetune/launch_finetune.sh <partition> [--gpus N] [--dry_run]}"; shift
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
PY=/home/sc3379/anaconda3/envs/sfm/bin/python
RELEASE=/share/desa/nfs02/sc3379/sfm_home/s-flm_release
SMOLLM=HuggingFaceTB/SmolLM-135M
DRY=0
case " $* " in *" --dry_run "*) DRY=1 ;; esac
cd "${REPO}"

run() {   # a CPU step on a compute node of the partition
  if [ "${DRY}" = 1 ]; then echo "[dry run] srun -p ${PARTITION} ... python $*"; return; fi
  srun -p "${PARTITION}" --exclude=desa-compute-01,kuleshov-compute-03 --cpus-per-task=8 --mem=64G --time=3:00:00 \
    -J bash env TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 TMPDIR=/home/sc3379/tmp "${PY}" "$@"
}

# 1. OpenCoder data caches
run databench/opencoder/prep_data.py --tokenizer gpt2 --length 1024 --heldout_size 1000
run databench/opencoder/prep_data.py --tokenizer "${SMOLLM}" --length 512 --heldout_size 1000

# 2. TinyGSM starting checkpoints
INIT="${RELEASE}/tinygsm_sft_init"
if ls "${INIT}"/{ar,mdlm,duo,sfm}.ckpt > /dev/null 2>&1; then
  echo "TinyGSM starting checkpoints exist: ${INIT}"
else
  SRC=/home/sc3379/tmp/tinygsm_prep_src   # prep_init.py reads <src>/{ar,mdlm,duo,sfm}.ckpt: link the released files
  if [ "${DRY}" = 0 ]; then
    mkdir -p "${SRC}"
    for m in ar mdlm duo; do ln -sfn "${RELEASE}/tinygsm/${m}.ckpt" "${SRC}/${m}.ckpt"; done
    ln -sfn "${RELEASE}/tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt" "${SRC}/sfm.ckpt"
  fi
  run trainer/prep_init.py "${SRC}" "${INIT}" data.tokenizer_name_or_path="${SMOLLM}" model.length=512
fi

# 3. the sweeps
for p in owt_countdown_finetune owt_opencode_finetune tinygsm_countdown_finetune tinygsm_opencode_finetune; do
  echo "=== ${p}"
  "${PY}" "experiments/${p}/sweep.py" --partition "${PARTITION}" "$@"
done
