#!/bin/bash
# HBFM — eval ONE TinyStories checkpoint: valid PPL (ppl_eval) + GenPPL (sample_eval).
# MODEL / SEQ_LEN / EMBED_DIM / FACTOR_DIM / GAUSS_CURV / rate / NOISE MUST match training.
# The sampler horizon is given in UNIT time (UNIT_T_MAX = |K| t_max), like the
# training proposal (see scripts/train/tinystories/hbfm.sh).
set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export CUDA_VISIBLE_DEVICES=0

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CKPT_PATH="${CKPT_PATH:?set CKPT_PATH=/abs/path/to/checkpoint.ckpt}"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/tinystories/eval/hbfm}"
DEVICES="${DEVICES:-1}"
EVAL_BS="${EVAL_BS:-16}"
STEPS="${STEPS:-180}"
VELOCITY="${VELOCITY:-exact}"
TOPK_VELOCITY="${TOPK_VELOCITY:-1}"       # -1 = posterior-mean drift over the whole vocabulary
NOISE_REMOVAL="${NOISE_REMOVAL:-greedy}"
STEP_TYPE="${STEP_TYPE:-em}"             # em: Euler-Maruyama / ode: probability-flow ODE / sde: diffusion scaled by g(t / t_max) (GT_METHOD)
GT_METHOD="${GT_METHOD:-linear}"
TEMPERATURE="${TEMPERATURE:-1.0}"
RUN_PPL_EVAL="${RUN_PPL_EVAL:-true}"   # false: GenPPL pass only
LOSS_TYPE="${LOSS_TYPE:-ce}"           # objective of the ppl_eval pass (algo.loss_type): elbo = the NELBO, ce = the denoising CE bound it trained on
PPL_JSON="${PPL_JSON:-${OUTPUT_DIR}/ppl.json}"   # where the ppl_eval metrics go
SEED="${SEED:-1}"                      # seed of the ppl_eval pass (the (t, noise) draws)
SAMPLING_EPS="${SAMPLING_EPS:-1e-3}"   # training.sampling_eps of the ppl_eval pass: under exp it sets the NELBO's horizon
RUN_SAMPLE_EVAL="${RUN_SAMPLE_EVAL:-true}"   # false: ppl_eval pass only
MODEL="${MODEL:-small-hyperbolic-dit}"
SEQ_LEN="${SEQ_LEN:-256}"
INIT="${INIT:-ngpt}"
EMBED_DIM="${EMBED_DIM:-96}"
RANDOM_FEATURE_TYPE="${RANDOM_FEATURE_TYPE:-null}"   # must match training: null = the Poincaré coordinates / sphere
SPHERE_DEGREE="${SPHERE_DEGREE:-4}"   # sphere map only; must match training
SPHERE_RADIAL_SCALES="${SPHERE_RADIAL_SCALES:-[1,2,4,8,16,32]}"   # must match training
SPHERE_RADIAL_TYPE="${SPHERE_RADIAL_TYPE:-exp_decay}"   # must match training (no checkpoint key)
SPHERE_MC_SAMPLES="${SPHERE_MC_SAMPLES:-null}"   # MC sphere features at sampling; may differ from training (null = exact closed form, the MC map's mean)
FACTOR_DIM="${FACTOR_DIM:-3}"
GAUSS_CURV="${GAUSS_CURV:--1.0}"
CURV_BOUND="${CURV_BOUND:-1.0}"         # adaptive curvature bound (algo.curvature_bound); must match training, it adds an output channel
UNIT_PROPOSAL_RATE="${UNIT_PROPOSAL_RATE:-5}"
READOUT_PRECISION="${READOUT_PRECISION:-float64}"
FORWARD_TYPE="${FORWARD_TYPE:-naive}"     # must match training
TIME_CONVERSION_MODE="${TIME_CONVERSION_MODE:-exp}"        # must match training
TIME_RANGE_UPPER_BOUND="${TIME_RANGE_UPPER_BOUND:-1.0}"    # must match training; unif / trunc_exp require T_MAX <= this
GLOBAL_BATCH="${GLOBAL_BATCH:-512}"       # training global batch: the adaptive buffer size (50 * batch) must match the checkpoint
UNIT_T_MAX="${UNIT_T_MAX:-2}"    # (H^3)^32 resolves tokens at u < 1; 180 steps -> dtau 0.011 over the decision phase
LIMIT_VAL_BATCHES="${LIMIT_VAL_BATCHES:-1.0}"   # <1.0 only for smoke tests
PROPOSAL_RATE="${PROPOSAL_RATE:-$(python -c "print(${UNIT_PROPOSAL_RATE} * abs(${GAUSS_CURV}))")}"  # physical algo.time_exp_rate
T_MAX="${T_MAX:-$(python -c "print(${UNIT_T_MAX} / abs(${GAUSS_CURV}))")}"   # physical sampler horizon

cd "${REPO_ROOT}"
mkdir -p "${OUTPUT_DIR}"

MARGS=(
    model=${MODEL}
    model.length=${SEQ_LEN}
    model.embed_dim=${EMBED_DIM}
    model.init=${INIT}
    model.random_feature_type=${RANDOM_FEATURE_TYPE}
    model.sphere_degree=${SPHERE_DEGREE}
    model.sphere_radial_scales="${SPHERE_RADIAL_SCALES}"
    model.sphere_radial_type=${SPHERE_RADIAL_TYPE}
    model.sphere_mc_samples=${SPHERE_MC_SAMPLES}
    algo=hbfm
    algo.prod_factor_dim=${FACTOR_DIM}
    algo.prod_factor_gaussian_curvature=${GAUSS_CURV}
    algo.curvature_bound=${CURV_BOUND}
    algo.time_exp_rate=${PROPOSAL_RATE}
    algo.time_conversion_mode=${TIME_CONVERSION_MODE}
    algo.time_range_upper_bound=${TIME_RANGE_UPPER_BOUND}
    algo.forward_type=${FORWARD_TYPE}
    algo.readout_precision=${READOUT_PRECISION}
    algo.loss_type=${LOSS_TYPE}
    noise=log-linear
    training.sampling_eps=${SAMPLING_EPS}
    loader.global_batch_size=${GLOBAL_BATCH}
    sampler=hbfm
    sampler.velocity=${VELOCITY}
    sampler.top_k_velocity=${TOPK_VELOCITY}
    sampler.steps=${STEPS}
    sampler.t_max=${T_MAX}
    sampler.noise_removal=${NOISE_REMOVAL}
    sampler.step_type=${STEP_TYPE}
    sampler.gt_method=${GT_METHOD}
)

# (1) validation perplexity (the importance-weighted denoising bound)
if [ "${RUN_PPL_EVAL}" = "true" ]; then
python -u -m main \
    mode=ppl_eval \
    data=tinystories \
    data.cache_dir="${CACHE_DIR}" \
    strategy=single-device \
    "${MARGS[@]}" \
    eval.checkpoint_path="${CKPT_PATH}" \
    eval.strict_loading=false \
    eval.results_json_path="${PPL_JSON}" \
    seed=${SEED} \
    eval.generate_samples=False \
    loader.eval_batch_size=${EVAL_BS} \
    loader.num_workers=4 \
    trainer.num_nodes=1 \
    trainer.devices="${DEVICES}" \
    trainer.limit_val_batches=${LIMIT_VAL_BATCHES} \
    +wandb.offline=true \
    hydra.run.dir="${OUTPUT_DIR}/ppl"
fi

# (2) generative perplexity + samples
if [ "${RUN_SAMPLE_EVAL}" = "true" ]; then
python -u -m main \
    mode=sample_eval \
    data=tinystories \
    data.cache_dir="${CACHE_DIR}" \
    strategy=single-device \
    "${MARGS[@]}" \
    eval.checkpoint_path="${CKPT_PATH}" \
    eval.strict_loading=false \
    eval.compute_generative_perplexity=True \
    eval.results_json_path="${OUTPUT_DIR}/samples_genppl.json" \
    sampler.num_sample_batches=${NUM_SAMPLE_BATCHES:-4} \
    sampler.temperature=${TEMPERATURE} \
    loader.eval_batch_size=${EVAL_BS} \
    loader.num_workers=4 \
    trainer.num_nodes=1 \
    trainer.devices="${DEVICES}" \
    +wandb.offline=true \
    hydra.run.dir="${OUTPUT_DIR}/sample"
fi
