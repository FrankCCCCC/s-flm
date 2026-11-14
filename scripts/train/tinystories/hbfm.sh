#!/bin/bash
# HBFM (hyperbolic bridge DLM). Single TinyStories training run.
# The product manifold H^{FACTOR_DIM}_K x ... over EMBED_DIM channels is lifted
# into the small DiT by model.embed_dim < hidden_size (HyperbolicDiT.in_proj).
# The heat-time proposal is specified in UNIT time: with curvature K the bridge on
# H_K at time t is the unit-model bridge at tau = |K| t, so the exp rate is
# UNIT_PROPOSAL_RATE * |K| and a curvature sweep changes only the scale
# R = 1/sqrt|K| of the Poincare-ball state the DiT sees. The rate is set by the
# manifold: the factors' evidence adds, so (H^3)^32 resolves a token at u < 1
# (untrained CE is 0 past tau ~ 0.5); rate 5 (mean tau 0.2) covers that range.
set -euo pipefail
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CACHE_DIR="${CACHE_DIR:-${REPO_ROOT}/data_cache}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/tinystories/hbfm}"
RUN_NAME="${RUN_NAME:-hbfm}"
WANDB_GROUP="${WANDB_GROUP:-hbfm}"
NUM_NODES="${NUM_NODES:-1}"
DEVICES="${DEVICES:-1}"
MAX_STEPS="${MAX_STEPS:-30000}"
PER_GPU_BS="${PER_GPU_BS:-16}"
GLOBAL_BATCH="${GLOBAL_BATCH:-512}"
CKPT_EVERY="${CKPT_EVERY:-2500}"
MODEL="${MODEL:-small-hyperbolic-dit}"
SEQ_LEN="${SEQ_LEN:-256}"
LR="${LR:-3e-4}"
LR_SCHED="${LR_SCHED:-constant}"          # constant: flat after the 2500-step warmup (configs/lr_scheduler/constant_warmup) / cosine: the same warmup, then cosine decay to 1e-6 at step LR_DECAY_STEPS / linear: the same warmup, then linear decay to 0 at step LR_DECAY_STEPS / wsd: the same warmup, LR_HOLD_STEPS at the peak, then cosine decay to 0 at step LR_DECAY_STEPS
LR_DECAY_STEPS="${LR_DECAY_STEPS:-${MAX_STEPS}}"   # cosine: the step the decay ends at (the full run length when training in stages)
LR_SCHED_FROM="${LR_SCHED_FROM:-0}"      # cosine: the step of a constant-LR checkpoint (past its warmup) it resumes; the scheduler counts from 0 there, so no warmup and the decay spans LR_DECAY_STEPS - LR_SCHED_FROM
LR_HOLD_STEPS="${LR_HOLD_STEPS:-3500}"   # wsd: steps at the peak LR after the 2500-step warmup, then a cosine decay to 0 at step LR_DECAY_STEPS
SEED="${SEED:-1}"
SAMPLING_EPS="${SAMPLING_EPS:-1e-3}"     # training.sampling_eps: t ~ U[eps, 1]; under exp the horizon is ln(1/eps) / PROPOSAL_RATE
DROPOUT="${DROPOUT:-0.1}"           # model.dropout of the DiT blocks (configs/model default 0.1)
INIT="${INIT:-ngpt}"
RANDOM_FEATURE_TYPE="${RANDOM_FEATURE_TYPE:-null}"   # input map of the state fed to the DiT: null = the Poincaré coordinates / sphere = hyperbolic-harmonic features (SphericalFeature)
SPHERE_DEGREE="${SPHERE_DEGREE:-4}"   # sphere map only: max degree L, (L+1)^2 + radial channels per H^3 factor
SPHERE_RADIAL_SCALES="${SPHERE_RADIAL_SCALES:-[1,2,4,8,16,32]}"   # radial channels tanh(s / c) of the sphere map, a hydra list
SPHERE_RADIAL_TYPE="${SPHERE_RADIAL_TYPE:-exp_decay}"   # radial profile of the sphere map: exp_decay = f_l(s) (SphericalFeature.radial notes why a flat f_l = 1 was removed); phase = f_l(s) with the tanh channels replaced by the boundary-phase eigenfunctions, mu = 2 + i / c (Re / Im per scale and (l, m), no MC form)
SPHERE_MC_SAMPLES="${SPHERE_MC_SAMPLES:-null}"   # Monte-Carlo sphere features: boundary angles w ~ P(z,.) per H^3 factor (unit weights, fresh each forward); null = closed form; needs RANDOM_FEATURE_TYPE=sphere
EMBED_DIM="${EMBED_DIM:-96}"              # manifold dim; null = DiT hidden size
PRETRAINED_EMBED="${PRETRAINED_EMBED:-null}"   # HF model id (e.g. gpt2) for the word embedding, PCA-reduced to EMBED_DIM; null = random init (INIT)
EMBED_TRAINABLE="${EMBED_TRAINABLE:-true}"   # false freezes the word embedding
FACTOR_DIM="${FACTOR_DIM:-3}"             # H^FACTOR_DIM factors, EMBED_DIM/FACTOR_DIM of them
GAUSS_CURV="${GAUSS_CURV:--1.0}"          # Gaussian curvature K < 0 of every factor
CURV_BOUND="${CURV_BOUND:-1.0}"           # adaptive curvature: position i runs at lambda_i * K, lambda_i in [1 / CURV_BOUND, CURV_BOUND] predicted by the DiT (algo.curvature_bound); 1.0 = off
UNIT_PROPOSAL_RATE="${UNIT_PROPOSAL_RATE:-5}"     # exp rate in unit-model time (see below)
READOUT_PRECISION="${READOUT_PRECISION:-float64}"  # float64 / float32 (see configs/algo/hbfm.yaml)
FORWARD_TYPE="${FORWARD_TYPE:-naive}"     # naive: plain logits / horosphere: residual on the Busemann log-densities
LOSS_TYPE="${LOSS_TYPE:-ce}"              # ce: importance-weighted denoising CE / elbo: the NELBO (path-KL rate + reconstruction CE at the horizon)
ELBO_NUM_WORDS="${ELBO_NUM_WORDS:-null}"   # LOSS_TYPE=elbo: null = exact path-KL rate / S >= 2 = Monte-Carlo estimate over S sampled words (algo.elbo_num_words)
TIME_CONVERSION_MODE="${TIME_CONVERSION_MODE:-exp}"        # exp | trunc_exp | unif (algo.time_conversion_mode)
TIME_RANGE_UPPER_BOUND="${TIME_RANGE_UPPER_BOUND:-1.0}"    # physical heat-time range of trunc_exp / unif (unused by exp)
KEEP_EVERY="${KEEP_EVERY:-5000}"          # persistent keep-{step}.ckpt every N steps (0 = off); must differ from CKPT_EVERY
UNIT_T_MAX="${UNIT_T_MAX:-2}"             # sampler horizon in unit time (as scripts/sample/tinystories/hbfm.sh)
PROPOSAL_RATE="${PROPOSAL_RATE:-$(python -c "print(${UNIT_PROPOSAL_RATE} * abs(${GAUSS_CURV}))")}"  # physical algo.time_exp_rate
T_MAX="${T_MAX:-$(python -c "print(${UNIT_T_MAX} / abs(${GAUSS_CURV}))")}"   # physical sampler.t_max; trunc_exp / unif require T_MAX <= TIME_RANGE_UPPER_BOUND (validated at init)

# keep-{step}.ckpt every KEEP_EVERY steps, never deleted: a second ModelCheckpoint next to the rolling one.
KEEP_ARGS=()
if [ "${KEEP_EVERY}" -gt 0 ]; then
  KEEP_ARGS=(
    +callbacks.keep_every_n_steps._target_=lightning.pytorch.callbacks.ModelCheckpoint
    +callbacks.keep_every_n_steps.dirpath="${OUTPUT_DIR}/checkpoints"
    "+callbacks.keep_every_n_steps.filename='keep-{step}'"
    +callbacks.keep_every_n_steps.every_n_train_steps=${KEEP_EVERY}
    +callbacks.keep_every_n_steps.save_top_k=-1
    +callbacks.keep_every_n_steps.auto_insert_metric_name=False
  )
fi

case "${LR_SCHED}" in
  constant) SCHED_ARGS=() ;;
  cosine) W=$(( LR_SCHED_FROM > 0 ? 0 : 2500 ))
    SCHED_ARGS=(lr_scheduler=cosine_decay_warmup lr_scheduler.warmup_t=${W} lr_scheduler.t_initial=$((LR_DECAY_STEPS - LR_SCHED_FROM - W))) ;;
  linear) SCHED_ARGS=(lr_scheduler=linear_decay_warmup lr_scheduler.num_training_steps=${LR_DECAY_STEPS}) ;;
  wsd) SCHED_ARGS=(lr_scheduler=wsd_warmup lr_scheduler.num_stable_steps=${LR_HOLD_STEPS} lr_scheduler.num_decay_steps=$((LR_DECAY_STEPS - 2500 - LR_HOLD_STEPS))) ;;
  *) echo "LR_SCHED must be constant, cosine, linear or wsd, got ${LR_SCHED}" >&2; exit 1 ;;
esac

cd "${REPO_ROOT}"
python -u -m main \
    seed=${SEED} \
    data=tinystories \
    data.cache_dir="${CACHE_DIR}" \
    model=${MODEL} \
    model.length=${SEQ_LEN} \
    model.embed_dim=${EMBED_DIM} \
    model.pretrained_embed=${PRETRAINED_EMBED} \
    model.embed_trainable=${EMBED_TRAINABLE} \
    model.init=${INIT} \
    model.dropout=${DROPOUT} \
    model.random_feature_type=${RANDOM_FEATURE_TYPE} \
    model.sphere_degree=${SPHERE_DEGREE} \
    model.sphere_radial_scales="${SPHERE_RADIAL_SCALES}" \
    model.sphere_radial_type=${SPHERE_RADIAL_TYPE} \
    model.sphere_mc_samples=${SPHERE_MC_SAMPLES} \
    algo=hbfm \
    algo.prod_factor_dim=${FACTOR_DIM} \
    algo.prod_factor_gaussian_curvature=${GAUSS_CURV} \
    algo.curvature_bound=${CURV_BOUND} \
    algo.time_exp_rate=${PROPOSAL_RATE} \
    algo.time_conversion_mode=${TIME_CONVERSION_MODE} \
    algo.time_range_upper_bound=${TIME_RANGE_UPPER_BOUND} \
    algo.forward_type=${FORWARD_TYPE} \
    algo.readout_precision=${READOUT_PRECISION} \
    algo.loss_type=${LOSS_TYPE} \
    algo.elbo_num_words=${ELBO_NUM_WORDS} \
    sampler=hbfm \
    sampler.t_max=${T_MAX} \
    noise=log-linear \
    training.sampling_eps=${SAMPLING_EPS} \
    optim.lr=${LR} \
    "${SCHED_ARGS[@]}" \
    loader.global_batch_size=${GLOBAL_BATCH} \
    loader.batch_size=${PER_GPU_BS} \
    loader.eval_batch_size=${PER_GPU_BS} \
    loader.num_workers=${NUM_WORKERS:-8} \
    eval.generate_samples=False \
    trainer.num_nodes="${NUM_NODES}" \
    trainer.devices="${DEVICES}" \
    trainer.max_steps=${MAX_STEPS} \
    trainer.val_check_interval=60_000 \
    trainer.limit_val_batches=0 \
    trainer.num_sanity_val_steps=0 \
    callbacks.checkpoint_every_n_steps.every_n_train_steps=${CKPT_EVERY} \
    callbacks.checkpoint_every_n_steps.save_top_k=${SAVE_TOPK:-1} \
    "${KEEP_ARGS[@]}" \
    wandb.project=tinystories-flm \
    wandb.group="${WANDB_GROUP}" \
    +wandb.name="${RUN_NAME}" \
    +wandb.offline=true \
    hydra.run.dir="${OUTPUT_DIR}"
