#!/bin/bash
# HBFM (hyperbolic bridge DLM). Single Sudoku training run: tiny-hyperbolic-dit
# with the product manifold (H^FACTOR_DIM_K)^(EMBED_DIM/FACTOR_DIM) lifted into
# the DiT by model.embed_dim (HyperbolicDiT.in_proj). The heat-time proposal is
# stated in UNIT time (exp rate UNIT_PROPOSAL_RATE * |K|): the 32 factors'
# evidence adds, and with a 12-token vocabulary an untrained model already
# resolves a cell by unit time ~0.1, so the default rate is 20 (mean tau 0.05).
set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
DIFFICULTY="${DIFFICULTY:-hard}"        # easy / medium / hard
GAUSS_CURV="${GAUSS_CURV:--1.0}"        # Gaussian curvature K < 0 of every factor
EMBED_DIM="${EMBED_DIM:-96}"            # manifold dim; null = DiT hidden size
FACTOR_DIM="${FACTOR_DIM:-3}"           # H^FACTOR_DIM factors, EMBED_DIM/FACTOR_DIM of them
PROD_FACTOR_DIM="${PROD_FACTOR_DIM:-${FACTOR_DIM}}"   # hydra value of algo.prod_factor_dim: an int (equal split) or a list like [3,3,3]
PROD_FACTOR_CURV="${PROD_FACTOR_CURV:-${GAUSS_CURV}}" # hydra value of algo.prod_factor_gaussian_curvature: a float or a list; GAUSS_CURV stays the scalar |K| used for the unit-time conversions
CURV_BOUND="${CURV_BOUND:-1.0}"         # adaptive curvature: position i runs at lambda_i * K, lambda_i in [1 / CURV_BOUND, CURV_BOUND] predicted by the DiT (algo.curvature_bound); 1.0 = off
INIT="${INIT:-ngpt}"
RANDOM_FEATURE_TYPE="${RANDOM_FEATURE_TYPE:-null}"   # input map of the state fed to the DiT: null = the Poincaré coordinates / sphere = hyperbolic-harmonic features (SphericalFeature)
SPHERE_DEGREE="${SPHERE_DEGREE:-4}"   # sphere map only: max degree L, (L+1)^2 + radial channels per H^3 factor
SPHERE_RADIAL_SCALES="${SPHERE_RADIAL_SCALES:-[1,2,4,8,16,32]}"   # radial channels tanh(s / c) of the sphere map, a hydra list
SPHERE_RADIAL_TYPE="${SPHERE_RADIAL_TYPE:-exp_decay}"   # radial profile of the sphere map: exp_decay = f_l(s) (SphericalFeature.radial notes why a flat f_l = 1 was removed); phase = f_l(s) with the tanh channels replaced by the boundary-phase eigenfunctions, mu = 2 + i / c (Re / Im per scale and (l, m), no MC form)
SPHERE_MC_SAMPLES="${SPHERE_MC_SAMPLES:-null}"   # Monte-Carlo sphere features: boundary angles w ~ P(z,.) per H^3 factor (unit weights, fresh each forward); null = closed form; needs RANDOM_FEATURE_TYPE=sphere
LR="${LR:-3e-4}"
LR_SCHED="${LR_SCHED:-constant}"        # constant: flat after the warmup / cosine: the same warmup, then cosine decay to 1e-6 at MAX_STEPS
LR_WARMUP="${LR_WARMUP:-2500}"          # linear warmup steps
FINETUNE_PATH="${FINETUNE_PATH:-}"      # fine-tune from this checkpoint's EMA weights (fresh optimizer, step 0); empty = from scratch
SELF_CORRECTION="${SELF_CORRECTION:-False}"   # True: noise toward the model's prediction f_theta(z_0), still CE against the data (training.self_correction)
SELF_CORRECTION_TARGET="${SELF_CORRECTION_TARGET:-argmax}"   # argmax: toward the predicted word / softmax: toward the softmax-weighted sum over normalized word embeddings
SELF_CORRECTION_GAMMA="${SELF_CORRECTION_GAMMA:-1.0}"   # share of the sequences on the self-correction bridge, the rest on the data bridge (training.self_correction_gamma)
SELF_CORRECTION_RAMP="${SELF_CORRECTION_RAMP:-[0,0]}"   # [start,end] steps of the half-cosine rise of that share from 0 (training.self_correction_ramp)
SEED="${SEED:-1}"
UNIT_PROPOSAL_RATE="${UNIT_PROPOSAL_RATE:-20}"    # exp rate in unit-model time
READOUT_PRECISION="${READOUT_PRECISION:-float32}" # float64 / float32 (u stays < 3 here)
FORWARD_TYPE="${FORWARD_TYPE:-horosphere}"  # horosphere: logits are a residual on the Busemann log-densities / naive: plain logits
LOSS_TYPE="${LOSS_TYPE:-ce}"            # ce: importance-weighted denoising CE / elbo: the NELBO, importance-weighted path-KL + reconstruction CE at the horizon (algo.loss_type)
TIME_CONVERSION_MODE="${TIME_CONVERSION_MODE:-exp}"        # exp | trunc_exp | unif (algo.time_conversion_mode)
TIME_RANGE_UPPER_BOUND="${TIME_RANGE_UPPER_BOUND:-1.0}"    # physical heat-time range of trunc_exp / unif (unused by exp)
UNIT_T_MAX="${UNIT_T_MAX:-0.5}"         # sampler horizon in unit time; MUST mirror the default in scripts/sample/sudoku/hbfm.sh, because trunc_exp / unif validate T_MAX <= TIME_RANGE_UPPER_BOUND at train init too
MAX_STEPS="${MAX_STEPS:-20000}"
CKPT_EVERY="${CKPT_EVERY:-5000}"
PER_GPU_BS="${PER_GPU_BS:-256}"
GLOBAL_BATCH="${GLOBAL_BATCH:-256}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/sudoku/hbfm_${DIFFICULTY}}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-1}"
PROPOSAL_RATE="${PROPOSAL_RATE:-$(python -c "print(${UNIT_PROPOSAL_RATE} * abs(${GAUSS_CURV}))")}"  # physical algo.time_exp_rate
T_MAX="${T_MAX:-$(python -c "print(${UNIT_T_MAX} / abs(${GAUSS_CURV}))")}"   # physical sampler.t_max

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
    model=tiny-hyperbolic-dit \
    model.embed_dim=${EMBED_DIM} \
    model.init="${INIT}" \
    model.random_feature_type=${RANDOM_FEATURE_TYPE} \
    model.sphere_degree=${SPHERE_DEGREE} \
    model.sphere_radial_scales="${SPHERE_RADIAL_SCALES}" \
    model.sphere_radial_type=${SPHERE_RADIAL_TYPE} \
    model.sphere_mc_samples=${SPHERE_MC_SAMPLES} \
    optim.lr="${LR}" \
    "${SCHED_ARGS[@]}" \
    training.finetune_path="${FINETUNE_PATH}" \
    training.self_correction="${SELF_CORRECTION}" \
    training.self_correction_target="${SELF_CORRECTION_TARGET}" \
    training.self_correction_gamma="${SELF_CORRECTION_GAMMA}" \
    training.self_correction_ramp="${SELF_CORRECTION_RAMP}" \
    seed="${SEED}" \
    algo=hbfm \
    algo.prod_factor_dim="${PROD_FACTOR_DIM}" \
    algo.prod_factor_gaussian_curvature="${PROD_FACTOR_CURV}" \
    algo.curvature_bound=${CURV_BOUND} \
    algo.time_exp_rate=${PROPOSAL_RATE} \
    algo.time_conversion_mode=${TIME_CONVERSION_MODE} \
    algo.time_range_upper_bound=${TIME_RANGE_UPPER_BOUND} \
    algo.readout_precision=${READOUT_PRECISION} \
    algo.forward_type=${FORWARD_TYPE} \
    algo.loss_type=${LOSS_TYPE} \
    sampler=hbfm \
    sampler.t_max=${T_MAX} \
    noise=log-linear \
    loader.global_batch_size=${GLOBAL_BATCH} \
    loader.batch_size=${PER_GPU_BS} \
    loader.eval_batch_size=${PER_GPU_BS} \
    loader.num_workers=${NUM_WORKERS:-8} \
    eval.generate_samples=False \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    trainer.val_check_interval=20_000 \
    trainer.limit_val_batches=0 \
    trainer.max_steps=${MAX_STEPS} \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=${CKPT_EVERY} \
    hydra.run.dir="${OUTPUT_DIR}" 
