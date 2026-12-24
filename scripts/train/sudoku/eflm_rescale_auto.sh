#!/bin/bash
# Training for E-FLM with fixed embedding norm R on the AUTONOMOUS clock:
# tau = tau_max * (1 - t) with noise fraction 1 - alpha_t = exp(-tau), so the
# bridge drift is the time-invariant v(X) = y - X (slides/jul09_2026) and every
# sampler step advances the same d_tau. SNR_CE=true swaps the plain CE for the
# VDM (Eq. 16) -SNR'(t)/2-weighted CE variational bound.

set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
DIFFICULTY="${DIFFICULTY:-easy}"      # easy / medium / hard
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/sudoku/eflm_rescale_auto_${DIFFICULTY}}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-1}"
SEED="${SEED:-1}"                    # global random seed (L.seed_everything)
LR="${LR:-3e-4}"                     # AdamW learning rate
SELF_COND="${SELF_COND:-false}"      # LangFlow-style self-conditioning
# self-conditioning leaves the self-cond params unused on ~75% of steps (p_self_cond);
# default ddp strategy (find_unused_parameters=false) errors on that -> enable when self-cond.
if [ "${SELF_COND}" = "true" ]; then SC_STRAT="strategy.find_unused_parameters=true"; else SC_STRAT=""; fi
RHO="${RHO:-1.0}"                    # fixed embedding norm R (rho_min = rho_max = RHO)
TAU_MAX="${TAU_MAX:-1.455}"            # autonomous-clock horizon tau*(RHO=1) (noise floor exp(-TAU_MAX))
SNR_CE="${SNR_CE:-false}"            # weight the CE by -SNR'(t)/2 (VDM variational bound)
FORWARD_TYPE="${FORWARD_TYPE:-naive}" # gaussian: logits are a residual on log N(xt; a_t e_v, b_t^2 I) / naive: plain logits
COV_WEIGHT="${COV_WEIGHT:-false}"    # weight the CE by |alpha_t'| (dt -> d alpha); not with SNR_CE or an adaptive schedule
LOSS_TYPE="${LOSS_TYPE:-ce}"         # ce: denoising CE / elbo: the VDM NELBO (-SNR'(t)/2 ||e - E_p[e]||^2 + reconstruction CE + prior KL; algo.loss_type)
SELF_CORRECTION="${SELF_CORRECTION:-False}"   # True: noise toward the model's prediction f_theta(z_0), the loss still against the data (training.self_correction)
SELF_CORRECTION_TARGET="${SELF_CORRECTION_TARGET:-argmax}"   # argmax / softmax / random / wrong_random (training.self_correction_target)
SELF_CORRECTION_WRONG_RATE="${SELF_CORRECTION_WRONG_RATE:-0.15}"   # random: probability a blank cell gets a wrong digit / wrong_random: a wrongly predicted one (training.self_correction_wrong_rate)
SELF_CORRECTION_GAMMA="${SELF_CORRECTION_GAMMA:-1.0}"   # share of the sequences on the self-correction bridge, the rest on the data bridge (training.self_correction_gamma)
SELF_CORRECTION_RAMP="${SELF_CORRECTION_RAMP:-[0,0]}"   # [start,end] steps of the half-cosine rise of that share from 0 (training.self_correction_ramp)
MAX_STEPS="${MAX_STEPS:-20000}"
CKPT_EVERY="${CKPT_EVERY:-5000}"
PER_GPU_BS="${PER_GPU_BS:-256}"      # micro-batch per GPU (accumulation = GLOBAL_BATCH / (DEVICES x PER_GPU_BS))
LR_SCHED="${LR_SCHED:-constant}"        # constant: flat after the warmup / cosine: the same warmup, then cosine decay to 1e-6 at MAX_STEPS
LR_WARMUP="${LR_WARMUP:-2500}"          # linear warmup steps
FINETUNE_PATH="${FINETUNE_PATH:-}"      # fine-tune from this checkpoint's EMA weights (fresh optimizer, step 0); empty = from scratch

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
    optim.lr="${LR}" \
    "${SCHED_ARGS[@]}" \
    training.finetune_path="${FINETUNE_PATH}" \
    algo=eflm \
    algo.invert_time_convention=false \
    algo.self_conditioning="${SELF_COND}" \
    algo.rho_min="${RHO}" \
    algo.rho_max="${RHO}" \
    algo.snr_weighted_ce="${SNR_CE}" \
    algo.noise_sched_cov_weight="${COV_WEIGHT}" \
    algo.forward_type="${FORWARD_TYPE}" \
    algo.loss_type="${LOSS_TYPE}" \
    noise=autonomous \
    noise.tau_max="${TAU_MAX}" \
    training.self_correction="${SELF_CORRECTION}" \
    training.self_correction_target="${SELF_CORRECTION_TARGET}" \
    training.self_correction_wrong_rate="${SELF_CORRECTION_WRONG_RATE}" \
    training.self_correction_gamma="${SELF_CORRECTION_GAMMA}" \
    training.self_correction_ramp="${SELF_CORRECTION_RAMP}" \
    loader.global_batch_size=256 \
    loader.batch_size=${PER_GPU_BS} \
    loader.eval_batch_size=${PER_GPU_BS} \
    loader.num_workers=8 \
    eval.generate_samples=False \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    ${SC_STRAT} \
    trainer.val_check_interval=20_000 \
    trainer.limit_val_batches=0 \
    trainer.max_steps=${MAX_STEPS} \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=${CKPT_EVERY} \
    hydra.run.dir="${OUTPUT_DIR}"
