# baselines_sched_self_corr_finetune_tinygsm

Spec: `setup.md`. Code: `make_pool.py` (pass@k pool), `sweep.py` (GCP jobs), `supervise.sh` (GCP pool placement).

## Question

Does self-correction fine-tuning with schedule sampling (tau) and on hard problems (pass@5 = 0) beat the original
loss (DUO: NELBO; S-FLM+trunc+ada: CE) on TinyGSM, by GSM8K test accuracy?

## Design

- **Schedule sampling** (`training.self_correction_tau`, `SELF_CORRECTION_TAU`): the self-correction rows draw
  their time only in [0, tau] (0 = noise, 1 = data; setup.md: "draw t in [0, tau]"): their t is rescaled into that
  range, the data rows keep theirs, gamma stays the share of self-correction rows. tau = 1 = the earlier `sc`.
- **Hard problems**: pool = the first 204,800 rows of the TinyGSM train split (user, Nov 25; all 11.8M would take
  ~10^4 GPU-hours), 198,515 of them with a scorable reference program (`make_pool.py`). The released init of each
  method samples each problem K = 5 times (e2 sampler, 180 steps); hard = right in none of the 5. The hard set of a
  method becomes the train split of its own cache (validation unchanged).
  Deviation (user, Nov 25 20:45 EST, to start d-hard ~5 h sooner): each hard set comes from the chunks with pass@5
  results at that moment (~88 % of DUO's pool, ~75-80 % of S-FLM's), a random subsample of the full hard set shared
  by every arm of the method; `hard.json` lists the chunks and the pool size used (`HARD_PARTIAL` in `sweep.py`).

| run `d-<data>_m-<method>_a-<arm>` | data | arms | runs |
|---|---|---|---|
| `d-hard` | the method's hard set | `ctrl`, `sc-g<gamma>-t<tau>`: gamma {1, 0.9, 0.5, 0.1} x tau {0.2, 0.5, 0.8, 1} | 2 x 17 |
| `d-all` | all training data | `sc-g<gamma>-t<tau>`, tau {0.2, 0.5, 0.8} | 2 x 12 |
| reused | all training data | `ctrl` and tau 1 (`sc`, `sc-g0.9/0.5/0.1`) = `baselines_self_corr_pretrain_tinygsm` (same recipe) | 2 x 5 |

All: release checkpoint, LR 1e-4 constant after 2.5k warmup, 30k steps, global batch 512, seq 512, bf16, EMA 0.9999,
seed 1, `scripts/train/tinygsm/*.sh` defaults; self-correction target argmax, ramp [0, 0].

## Metric

GSM8K test (1319), EMA weights at 10k / 20k / 30k (step 0 = the release, already evaluated), sampling steps 180
first, then 4 ... 128 and 1024; e1 = S-FLM full-vocabulary exact velocity / DUO T 1, e2 = top-1 velocity / DUO
T 1e-3, greedy last step.

## Predictions

- tau: the TinyGSM collapse of `sc` (both methods, every gamma; earlier experiment) needs the late, near-data
  self-correction states, where the state shows a whole wrong answer that says nothing about its label
  (`self_corr_collapse_diag`, H1 / H4). Small tau removes those states: `sc` at tau 0.2 stays at or above `ctrl`;
  the loss to `ctrl` grows with tau.
- Hard data: 15.4M training sequences over a hard set of an expected 50-90k problems (~200 epochs) memorize it;
  `d-hard ctrl` falls below `d-all ctrl` on GSM8K. The comparison of interest is `sc` against `ctrl` within a data set.

## Compute (GCP, A100 80 GB)

- pass@5: ~2M samples (2 methods x 198,515 x 5) in 250 chunks of 1,600 problems x 5. Three sites, each skipping a
  chunk whose results exist: GCP A100 jobs of 4 chunks (batch 96; us-east5 and 1-GPU VMs, us-central1's spot quota
  left to training), GCP L4 jobs of 1 chunk (batch 32) from the last chunk backwards, desa (batch 32) the last 16 of
  each method. Measured: DUO ~1 h per chunk on an A100 (45 s per batch of 96), S-FLM ~1.8 h.
- Training: all 58 runs on GCP, each on one 4 / 8-GPU A100 VM. `DESA_RUNS = []`: the 4 runs planned for desa failed at
  once on Nov 25 (an A5000 out of memory, an A6000 that "requires reset"). Multi-node DDP over 1-GPU VMs was tried on
  Nov 25 and dropped: both 4-node jobs that started were NODE_FAILed minutes into training. 80 GB: per-GPU batch 64
  (47-67 GB used), 1.6-2.1 steps/s on 8 GPUs; 40 GB: per-GPU batch 32 with accumulation, 0.5-0.75 steps/s on 4 GPUs.
  Checkpoints stay on the VM's disk (`<run>/checkpoints` is a link) and go to `gs://slurm-mlslurmhyp84824/bssc/<run>/`
  every 5 minutes; a requeued (spot) job resumes from the `last*.ckpt` there, losing up to 1,000 steps. A resume on
  another GPU layout fast-forwards the epoch's data order to a shifted position (negligible for d-hard: ~100 steps an
  epoch). Failed starts: "CUDA error: unspecified launch failure" on one rank (40 GB VMs, ~30 % of starts there) or an
  NCCL all-gather timeout right after a resume (30 min); the tick resubmits the run. One bad VM
  (`mlslurmhyp-a10080gx8nodes-0`: every job on it failed) is excluded.
- Evals: 58 runs x 3 checkpoints x 2 samplers x 8 step counts, one 1-GPU job per checkpoint and sampler (180 sampling
  steps first); S-FLM e1 on A100s only (float64 over the vocabulary), the other 180-step evals on 40 GB A100s, then
  L4s; the other step counts (`_more` jobs) on L4s, from Nov 26 on 40 GB A100s first (at most 16 there, so the
  training VMs keep the on-demand 40 GB quota).
- Orchestration: `tick.sh` (CPU job every 15 min: migrate, every stage, report) on desa, and from Nov 26 also on
  default_partition, after root drained desa's two GPU nodes (GPU_Error_Detected); `supervise.sh` on the GCP controller
  moves pending jobs through their pools (spot stockouts).
- Wall clock: planned ~2.5 days, bound by GCP's 8-GPU A100 capacity (5-7 VMs on Nov 25 morning). Actual: 3 days 3.5 h,
  from Nov 25 01:00 EST to the last eval at 04:28 EST Nov 28. GCP ran until its credit ran out at ~20:15 EST Nov 26
  (50 of the 58 runs at 30k). Unicorn finished the other 8 runs and the 71 missing 180-step evals, at 180 sampling
  steps only (user, Nov 26), on ch2263's 2 free A100s and idle GPUs of the shared `gpu` partition; desa ran the
  orchestration. Not counted: the 3 ada_ce runs added on Nov 28. They trained from 02:31 EST Nov 28, and their last
  eval finished at 20:57 EST Nov 28.

## Added Nov 28 (user): ada_ce for DUO on the hard set

User (Nov 28 00:30 EST): "Refer to the implementation of loss_type=ada_ce in unicorn/s-flm-dev2_dagger, use ce with
adaptive-log-linear as noise scheduler for DUO, finetune on hard subset of tinygsm, with (g1.0,t1.0), (g0.9,t0.2),
copy the implementation of loss_type=ada_ce from unicorn/s-flm-dev2_dagger".

- **Loss** `algo.loss_type=ada_ce`, copied from the s-flm_dagger worktree: the plain CE -log p_theta(x0 | xt) of every
  answer token, no time weight, in the place of DUO's NELBO, on every row (data and self-correction rows). It needs an
  adaptive schedule: `noise=log-linear-adaptive` (noise_schedules.AdaptiveSchedule over log-linear = the repo's
  InfoNoise) with the S-FLM TinyGSM script's settings (refit every 50 steps, buffer 50 x 512 pairs, EMA 0.9, uniform
  mix 1e-3, default warm-up 1,000 steps). The release checkpoint has no schedule buffers: `on_load_checkpoint` gives
  it the base schedule's, so it loads strictly. Code: algo.py (DUO's `nll_per_token`; EFLM accepts ada_ce),
  trainer/trainer_base.py (the check, `on_load_checkpoint`), configs/algo/*.yaml (comments),
  scripts/{train,sample}/tinygsm/duo.sh (`LOSS_TYPE`, `ADA_UNIFORM_MIX`); tests/test_ada_ce.py.
- **Runs** (`desa.ADA`): `d-hard_m-duo_a-adace-sc-g1.0-t1.0` on ch2263 (2 A100, after the d-all run's jobs there) and
  `d-hard_m-duo_a-adace-sc-g0.9-t0.2` on desa's `gpu` partition (2 fast GPUs); the grid's recipe and DUO hard set.
  Evals 10k / 20k / 30k x e1 / e2 at 180 steps, sampled on the schedule each checkpoint learned (`LOSS_TYPE=ada_ce`).
  Code: frozen copy `{SFM_HOME}/bssc_code_ada` = `bssc_code` + the files above (on ch2263: `R/code_ada`); the grid's
  jobs keep `bssc_code`. The tick trains them only once `bssc_code_ada/.tested` exists (tests + a smoke run passed).
- **My choices, not asked:** (1) the schedule records every row with its drawn time, so at tau < 1 it fits the
  loss profile of the data rows and the self-correction rows together (the existing `_loss` path); (2) tau acts on
  the clock time before the adaptive remap: the self-correction rows sit in the noisiest tau share of the learned
  clock (= the first tau share of the sampler's steps), not at a fixed alpha range; (3) no ctrl arm with ada_ce: the
  comparison with `d-hard ctrl` (NELBO) mixes the loss change and the self-correction rows. On Sudoku
  (baselines_self_corr_sslm_finetune_sudoku) DUO's ada_ce on the data bridge alone lost 4-12 points to its NELBO ctrl.
  The user kept (3) on Nov 28 (~10:00 EST: no ctrl arm).
- **Third run** (user, Nov 28 ~10:00 EST: keep the g0.9 t0.2 run and also run the fix):
  `d-hard_m-duo_a-adace-sc-g0.9-t0.2-fitdata`, g0.9 t0.2 with `training.self_correction_fit_schedule=False`, so only the
  data rows' (t, loss) pairs fit the adaptive schedule.
  - Why: in the g0.9 t0.2 run, choice (1) let the self-correction rows put a jump at clock 0.8 into the fitted loss
    profile. Those rows all sit at clock [0.8, 1] and score ~7x the data rows' loss at the same alpha. The fit then
    mapped 65 % of the clock to alpha 0.20-0.27 (its step-2,000 checkpoint).
  - Everything else is unchanged: the same buffer (25,600 pairs, now ~533 steps of data rows) and the other
    settings, on the `gpu` partition (2 fast GPUs). The first g0.9 t0.2 run continues as it is.
  - Code: `{SFM_HOME}/bssc_code_ada2` = `bssc_code_ada` + the option (trainer/trainer_base.py `_loss`,
    configs/config.yaml, scripts/train/tinygsm/duo.sh `SELF_CORRECTION_FIT_SCHEDULE`, tests/test_ada_ce.py).

```
python experiments/baselines_sched_self_corr_finetune_tinygsm/make_pool.py --k 5   # desa compute node, CPU
python experiments/baselines_sched_self_corr_finetune_tinygsm/sweep.py --sync-code
python experiments/baselines_sched_self_corr_finetune_tinygsm/sweep.py --stage {passk,train}
```

## Added Dec 1: six runs trained again with 5k checkpoints (user)

- **Request** (user, Dec 1 ~13:50 EST): train DUO all ctrl / hard ctrl / hard ada_ce g1.0 t1.0 and S-FLM all ctrl /
  hard ctrl / hard g1.0 t1.0 again, with a step checkpoint every 5k to 30k. Evaluate them at 5k / 10k / 20k / 30k
  (e1 / e2, 180 steps). Then: "replace the old checkpoint and folder directly" and "upload to the wandb online".
- **Old folders deleted** (Dec 1 14:12 EST). Asked about the two all-ctrl folders, which belong to
  baselines_self_corr_pretrain_tinygsm; the user chose "Replace the old folders".
  - The four hard runs: `{OUT_DESA}/d-hard_m-duo_a-ctrl`, `d-hard_m-duo_a-adace-sc-g1.0-t1.0`, `d-hard_m-sfm_a-ctrl`
    and `d-hard_m-sfm_a-sc-g1.0-t1.0`.
  - The two all-ctrl runs: `{PREV}/m-duo_arm-ctrl` and `m-sfm_arm-ctrl`.
  - Gone with them: their 10k / 20k / 30k checkpoints and every eval, including the 4-1024-step evals, which are not
    rerun.
  - Every number of these six runs written in RESULTS.md's text before Dec 1 is from the deleted runs. The tables
    between the report markers show the new runs.
- **Same recipe** as before: seed 1, from the release, LR 1e-4, global batch 512, 30k steps; ada_ce from
  `bssc_code_ada`, the rest from `bssc_code`. GPUs and accumulation differ, so the runs are not bit-identical to the
  deleted ones.
- **Code** (frozen copies, default behaviour unchanged): two knobs in `scripts/train/tinygsm/{duo,sfm_sphere_dit_truncated_adaptive_no_renorm}.sh`
  of `bssc_code` and `bssc_code_ada`.
  - `CKPT_EVERY` (default 10_000): `callbacks.checkpoint_every_n_steps.every_n_train_steps`.
  - `WANDB_PROJECT` (default debug): `wandb.project`.
- **desa.py**: `RETRAIN`, `RETRAIN_STEPS` = (5k,) + STEPS, `out(run)` (the all-ctrl folders are in PREV), and
  `TRAIN` entries with 4 GPUs of `b200|h200|h100|a100|6000ada|a6000`.
  - Each job runs with `CKPT_EVERY=5000 WANDB_MODE=online WANDB_PROJECT=baselines_sched_self_corr_finetune_tinygsm`.
    The wandb run name is the run; one wandb run id per run (`<run>-ck5k`, '.' -> 'p') across requeues.
  - Evals stay wandb offline.
  - The two hard runs that ch2263 trained left `CH2263`.
  - `ch2263.py` pull() skips `RETRAIN`, so ch2263's results and checkpoints of the old runs never come back.
- **report.py**: a 5k column, filled only for these runs.
- **Runs, Dec 1:**
  - **NCCL hang on A6000s.** On portal-compute-01 and nikola-compute-18 (4 x RTX A6000), every rank hung in the first
    NCCL all-reduce until the 30-min timeout (100 % CPU and GPU, < 0.5 GB per GPU).
    - A 4-rank all-reduce test on nikola-compute-18: with P2P it aborts at its timeout; with `NCCL_P2P_DISABLE=1` it
      takes 0.9 s. badfellow's A6000s train with P2P.
    - The same hang on dean-compute-02 (4 x RTX 6000 Ada), twice.
    - desa.py's training jobs now keep P2P only between NVLink-connected GPUs (`nvidia-smi topo -m` shows `NV<n>`);
      otherwise they set `NCCL_P2P_DISABLE=1`. portal-compute-01 is in EXCLUDE.
    - The pending jobs submitted before this fix were moved off A6000s (`scontrol update Features`).
  - **Preemption.** The `gpu` partition preempted both first jobs after ~30 min, one of them before step 1000.
    RETRAIN jobs now refresh last.ckpt every 500 steps.

## Added Dec 1: DUO's NELBO on the adaptive log-linear schedule (user)

- **Request** (user, Dec 1 ~19:30 EST): how DUO's NELBO at g1.0 t1.0 does on the TinyGSM hard subset with a VDM-style
  learned noise schedule.
  - VDM's schedule gradient goes through the reparameterised Gaussian sample, so it is zero for DUO's discrete x_t.
    I proposed a learned-density variant. The user asked to use the adaptive log-linear schedule instead.
  - Asked what the schedule fits; the user chose the NELBO values it records (not the CE).
- **Run** `d-hard_m-duo_a-adaelbo-sc-g1.0-t1.0` (`desa.ADA`, trained like `RETRAIN`):
  - `algo.loss_type=elbo` with the ada_ce run's adaptive settings: refit every 50 steps, buffer 25,600, EMA 0.9,
    uniform mix 1e-3, warm-up 1,000.
  - DUO hard subset, from the release, seed 1, LR 1e-4, global batch 512, 30k steps.
  - Step checkpoints every 5k, wandb online. Evals at 5k / 10k / 20k / 30k x e1 / e2 (180 steps, GSM8K test), sampled
    on the learned schedule (`ADAPTIVE=True`).
- **Comparisons:**
  - NELBO g1.0 t1.0 on log-linear (`d-hard_m-duo_a-sc-g1.0-t1.0`): 0.0 at 10k / 20k / 30k; it has no 5k checkpoint.
  - ada_ce g1.0 t1.0 (CE on the same adaptive schedule).
- **What it can and cannot show:**
  - A schedule only reparameterises time, so it does not change the expected NELBO gradient. It changes which noise
    levels training draws and where the sampler's steps go.
  - The refit gives clock to where the recorded loss rises fastest with t. That rule was made for the CE; on the
    NELBO, noise levels where the recorded value falls with t get only the 1e-3 uniform share.
  - `AdaptiveSchedule._refit` does not compose (see the ada_ce section); not changed.
- **Code:** `bssc_code_ada` scripts/{train,sample}/tinygsm/duo.sh got `ADAPTIVE` (default False = unchanged): True puts
  any `LOSS_TYPE` on the adaptive schedule.
- **Smoke** (jobs 416376 / 416528, kuleshov-compute-02):
  - 8 steps with refits forced early (warm-up 0, refit every 2, buffer 1,024).
  - The checkpoint holds `loss_type=elbo`, `has_schedule` True, 48 refits, alpha monotone from 1.0 to 0.001 (0.42 at
    mid-clock, against 0.50 for log-linear).
  - The 16-step e2 eval sampled on the learned schedule: 22.7 %.
  - The smoke's first eval failed on a buffer-size mismatch (smoke 1,024 against the script's 25,600). This is a
    smoke-only artifact; the real run uses 25,600 in training and eval.
- **Result: diverged (job 416799, Dec 2 00:18 EST).** No 5k checkpoint, no eval.
  - At ~3.5k steps the model's outputs turned NaN, the refit's spline fit got NaN losses (`Input y contains NaN`), and
    the job failed. desa.py `PAUSED` keeps the tick from resubmitting it.
  - The loss (wandb): 2.2-3.0 per token on log-linear (warm-up to 1k); 1.4-2.4 once the adaptive schedule started;
    then a climb from ~2k steps to 11.6 at 3.4k, with the per-sample std reaching 164.
  - The saved checkpoints are finite: last.ckpt is at step 3500, best / last-v1 at 2512.
  - The NELBO-fit schedule degenerated, worse with every refit:

    | learned schedule | step 2,512 | step 3,500 | log-linear |
    |---|---|---|---|
    | alpha at clock 0.25 / 0.5 / 0.75 | 0.992 / 0.964 / 0.646 | 0.995 / 0.986 / 0.875 | 0.75 / 0.5 / 0.25 |
    | share of the clock with \|dalpha/dt\| < 0.05 | 32 % | 53 % | 0 % |
    | max \|dalpha/dt\| | 22.6 | 27.9 | 1.0 |

  - The recorded NELBO by clock decile at 3.5k: 96 in the cleanest decile, against 2.7-14 elsewhere.
  - So half of the clock (and of the sampling steps) sat at alpha >= 0.986, and the rest of the noise range was squeezed
    into steep stretches where the NELBO's dalpha/dt weight is up to 28x log-linear's.
  - The NELBO g1.0 t1.0 run on log-linear never went NaN (it lost its accuracy instead), so the divergence goes with
    this schedule fit.

## Added Dec 2: a decoder and a lower-variance NELBO for DUO's self-correction (user)

- **Request** (user, Dec 2 ~00:40 EST, after the NELBO-fit adaptive run diverged): "I want a NELBO loss with lower
  variance to enable DUO self correction works on tinygsm, surpassing ada_ce and ctrl. You might figure out some way to
  make adaptive scheduler based on adaptive-log-linear, VDM, or InfoNoise. Stop the issue and design new way to reduce
  the variance". The diverged run stays stopped (`desa.PAUSED`).

### What was found first

- **The variance is real.** Per-row loss spread over the logged loss (wandb, `trainer/loss_std` / `trainer/loss`):

  | run | loss | per-row std | std / loss |
  |---|---:|---:|---:|
  | hard ctrl (NELBO, data rows), steps 100-5k | 0.17 | 0.22 | 1.3 |
  | NELBO sc g1.0 t1.0, log-linear (the diverged run's first 1k steps) | 2.6 | 47 | 18 |
  | ada_ce sc g1.0 t1.0 (CE), steps 1.1k-5k | 0.72 | 0.47 | 0.7 |

  - The logged loss is one micro-batch's (a slice of the times), the std pools the whole batch: the ratio compares
    runs, it is not an exact coefficient of variation.
  - Where it comes from: on a self-correction row a wrong word stays on display at every time, and the NELBO weighs
    such a word by about 1 / t. Measured on the model in the first 15 steps (smoke job 426796):
    sqrt E[(t loss)^2] is flat in log t (5.5 at the clean end, 3.4 at the noisy end), so loss ∝ 1 / t down to
    t = 0.001. On a data row a wrong word is on display with probability ∝ t, which cancels the weight.
- **But the 0 % of the NELBO sc runs is a decoding error, not (only) a training failure.**
  - DUO's reverse step is q(x_s | x_t, x_0 = x_theta) = sum_k p(k) q(x_s | x_t, k) with
    p(k) ∝ x_theta(k) q(x_t | k). So the model's posterior of x_0 is p, and x_theta is p with the evidence of the word
    on display removed: its odds divided by b / a = (V alpha + 1 - alpha) / (1 - alpha).
  - The NELBO reaches x_theta only through that step, so it trains p. Its optimum on any state is the true posterior
    of x_0 given the state (E0 of self_corr_collapse_diag: `q = mu w / sum(mu w)` is this statement).
  - On a data row the display's evidence is b / a, and x_theta = the prediction from the rest of the state. On a
    self-correction row the display is the model's own guess and says nothing: p = the prediction from the rest, and
    x_theta = that with the displayed word's odds divided by b / a (H4 of Nov 24, "the word on display is wrong").
  - e1 and e2 decode from x_theta: the greedy last step is argmax x_theta, and T 1e-3 sharpens x_theta at every step.
    For a model trained on data rows that is the prediction from the rest of the state. For a model trained on
    self-correction rows it can never be the word on display: every step moves every word (E1 of Nov 24: the last
    step changes 98 to 100 % of the body words).
  - So H4's mechanism stands, and its reading changes: the trained x_theta is the right one for DUO's step; the
    decoders read it as a posterior, which it is not.
  - First check (smoke job 426796, 16 sampling steps, e2): the old NELBO sc g1.0 t1.0 10k checkpoint gives 0.08 % as
    before and 18.4 % with the posterior decode below; a model at the release gives 22.7 % and 19.3 %.

### Design

1. **Posterior decode** (`sampler.posterior_decode`, `samplers.uniform_posterior_x0`; evals `e1p` / `e2p`).
   - The temperature and the greedy last step act on p: log p = log x_theta + log(b / a) at the word on display.
     The step then takes the tempered p with the evidence removed again, so at T 1 nothing changes but the last step.
   - e2p: every step moves toward argmax p (T 1e-3), last step argmax p. e1p: T 1, last step argmax p.
   - Expected by kind of model: trained on data rows, p trusts the display (b / a), so e2p revises less than e2;
     trained on self-correction rows, p ≈ the prediction from the rest, so e2p does what e2 does for ctrl.
2. **Least-variance time density** (`training.time_density=min_variance`, `time_density.py`).
   - The NELBO is E_{t ~ U}[l(t)]. Draw t from p and weigh by u / p: same expectation, least variance for
     p ∝ sqrt(E[l^2 | t]). This is the objective VDM learns the inside of its schedule by. VDM's gradient goes
     through the Gaussian sample and is zero for DUO's discrete state, so p is set to the optimum in closed form
     from running second moments, the way the adaptive (InfoNoise) schedule refits from recorded losses.
   - p is piecewise log-uniform: 64 bins of equal width in log t, refit every 50 steps after a 500-step warm-up,
     running moments with decay 0.99, 10 % of the uniform density mixed in (no weight above ~10).
   - alpha_t stays log-linear. Only where training rows fall changes: the model's clock and the sampler's steps are
     untouched, so there is no degenerate schedule as in the diverged run, and `AdaptiveSchedule._refit` is not used.
   - It keeps the stratified (antithetic) draw: the quantiles are mapped through p's inverse CDF. Every rank
     records all ranks' losses, so the ranks share one density; it changes only between optimizer steps.
   - The density is in the checkpoint (`time_density`, outside the state dict: a checkpoint loads with or without).
   - Expected gain on self-correction rows: the 1 / t part of the second moment, about 21x (std 4.6x). The spread
     across rows at one t stays.

3. **Endpoint coupled to the data, made at the row's own time** (`training.self_correction_origin_t=-1`,
   `training.self_correction_posterior=true`; added Dec 2 ~02:00 EST, after P1 held at 10k).
   - Row: draw z' on the data bridge at the row's time t; endpoint = argmax of the posterior p(. | z') (not of
     x_theta); the row's state is the bridge toward that endpoint at t, drawn anew; the loss is DUO's NELBO against
     the data.
   - Why coupled: at g1.0 the endpoint from pure noise says nothing about the label (below). An endpoint predicted
     from a noised copy of the data is a draft with near-miss errors.
   - Why at the row's own time: the sampler's state at time t is made of what the model predicted from states of
     about that noise level. So late rows show few wrong words and early rows many, as in sampling.
   - What it does to the variance: the NELBO's 1 / t weight on a displayed wrong word meets an error rate that falls
     toward the clean end, as on the data bridge. The time density is kept on (it returns to uniform on a flat loss).
   - Why the posterior for the endpoint: once self-correction rows train the model, argmax x_theta drops every
     displayed word of z', the endpoint gets worse and the rows with it (Nov 24, `anch0.5`: endpoint right on 0.48
     of the cells after training, from 0.997). With argmax p the worst case is the prediction from the rest of z'.
   - gamma 1 has no data rows; origin time 0 would be the data bridge itself.

### Runs and evals

- **No training needed for the first answer:** e1p / e2p on the old NELBO checkpoints, `desa.POSTERIOR`:
  hard sc g1.0 / g0.9 / g0.5 / g0.1 at t1.0 (10k / 20k / 30k), and hard ctrl and all ctrl (their new checkpoints) as
  the reference for a model trained on data rows. The other tau arms follow if these hold.
- **New run** `d-hard_m-duo_a-sc-g1.0-t1.0-mv` (`desa.LV`, trained like `RETRAIN`): DUO's NELBO, g1.0 t1.0, hard set,
  `TIME_DENSITY=min_variance`; otherwise the recipe of `d-hard_m-duo_a-sc-g1.0-t1.0` (seed 1, from the release, LR
  1e-4, batch 512, 30k). Step checkpoints every 5k, wandb online. Evals e1 / e2 / e1p / e2p at 5k / 10k / 20k / 30k.
  - It differs from the old g1.0 t1.0 run in the time density only: same expected gradient.
  - Its own first 500 steps (uniform density) give the per-row std before, the steps after give it with the density.
- **New run** `d-hard_m-duo_a-sc-g1.0-t1.0-orow-mv` (`desa.LV`): design 3 with the time density, otherwise as `-mv`.
  Evals e1 / e2 / e1p / e2p at 5k / 10k / 20k / 30k; e2p is its decoder.
  - Not predicted: its level against ctrl. Registered: its per-row std before step 500 is several times below the
    `-mv` run's (the error rate falls with t), and its e2p does not fall after 10k the way g1.0 t1.0 does.
  - If the density stays near uniform in its checkpoints, the density did nothing there and the coupling alone is
    what the run tests.
- **Registered before the 180-step evals** (known then: the 16-step smoke numbers above):
  - P1: under e2p the NELBO sc t1.0 arms are far above their e2; g1.0 t1.0 at 10k at least 20 (e2: 0.0).
  - P2: ctrl under e2p is at or below its e2.
  - P3: in the `-mv` run the per-row std (`trainer/loss_std`, pooled over the batch) falls several-fold after step
    500; under e2p it is at or above the old g1.0 t1.0 run at the same step; under e2 both are near 0.
    - The logged `trainer/loss` is not comparable across step 500: it is one micro-batch's slice of the quantiles.
      Before 500 that slice leaves out the lowest times (where the loss is largest), after 500 every slice carries
      the same weighted loss. So the logged loss rises at 500 although the expected loss is the same.
  - Not predicted: whether any of them passes hard ctrl's e2 (32) or ada_ce (36.6 at 10k).
- **What neither part fixes:** at g1.0 the endpoint comes from pure noise and says nothing about the label, so the
  optimum of any consistent loss is the prediction from the prompt alone (Nov 24, H1 / H3; S-FLM and ada_ce both
  fall after 10k). A lower variance reaches that optimum sooner. If P1 holds, the next arms are gamma < 1 and an
  endpoint coupled to the data (`self_correction_origin_t` < 1, the endpoint taken as argmax p).

### First measurements of the two new runs (wandb, 02:50 EST Dec 2)

| run | steps | logged loss | per-row std |
|---|---|---:|---:|
| `-mv`, uniform times (before the first refit) | 99-399 | 6.0 -> 3.1 | 61-82 |
| `-mv`, least-variance density | 599-999 | 5.8-7.3 | 4.4-4.8 |
| `-orow-mv` | 99-899 | 0.49 -> 0.21 | 0.63 -> 0.22 |
| hard ctrl (reference) | 100-5k | 0.17 | 0.22 |

- **The time density works:** the per-row std of `-mv` falls 14.5x at the first refit (medians 65 -> 4.5), more than
  the 4.6x expected from the 1 / t part alone. The logged loss rises there, as said under P3 (a slice effect).
- **The coupled endpoint removes the variance at its source:** `-orow-mv` trains at hard ctrl's loss level and spread
  from the first steps, more than 100x below the uncoupled run before its refit. Registered statement 1 for
  `-orow-mv` holds.
- `-mv` was preempted at about step 1,035 (portal-compute-02) and resumes from its step-1,000 last.ckpt, which
  carries the density.

### Code (frozen copy `{SFM_HOME}/bssc_code_lv` = `bssc_code` + the options below; defaults unchanged)

- samplers.py (`uniform_posterior_x0`, `AncestralSampler.posterior_decode`), configs/sampler/ancestral.yaml,
  scripts/sample/tinygsm/duo.sh (`POSTERIOR_DECODE`).
- time_density.py (new), trainer/trainer_base.py (`TrainingContext.time_drawn` / `time_weight`, `Diffusion.nll`,
  `_loss`, checkpoint hooks), configs/config.yaml (`training.time_density*`), scripts/train/tinygsm/duo.sh
  (`TIME_DENSITY`).
- Design 3: trainer/trainer_base.py (`predict_from_origin`, `_self_correction_target`, `_self_correction_start`,
  `Diffusion.nll`), configs/config.yaml (`training.self_correction_posterior`, `self_correction_origin_t` < 0),
  scripts/train/tinygsm/duo.sh (`SELF_CORRECTION_ORIGIN_T`, `SELF_CORRECTION_POSTERIOR`); 2 more tests (26 passed
  with the DUO tests, job 429882). No separate smoke run: the first minutes of job 430069 were the smoke.
- tests/test_low_variance.py: 12 tests (the step = the mixture under p; T 1 hands x_theta back; a displayed word
  that x_theta rejects is kept when it is the likeliest; the weighted loss keeps the expectation; a 1 / t loss gives
  p ∝ 1 / t; a flat loss keeps the uniform density; the state survives a checkpoint; DUO weighs its rows). With the
  DUO tests of test_self_correction_models.py: 24 passed (job 426693).
- Smoke job 426796: 12 steps, resumed to 16 (density restored, refits 4 -> 6), then the four 16-step evals above.
- desa.py: `LV_CODE_DIR`, `LV`, `POSTERIOR`; report.py: the `-mv` row and the e1p / e2p tables.
- Not in the dev2 repo: these files are in the frozen copy only, like ada_ce. Porting them is a separate step.

## Added Dec 2 (2): the self-correction target as context only

Written 09:45 EST Dec 2, before any eval of the runs below.

### Where designs 1 to 3 stand (10k, hard set; RESULTS.md "Dec 2: the two new NELBO runs")

- The variance is solved: `-mv` trains at 14.5x less per-row std, `-orow-mv` at ctrl's level.
- At T 1 both pass ctrl and ada_ce (17.7 / 18.2 under e1p against 14.7 and 15.5 under e1).
- At T 1e-3 neither does: 30.6 / 29.6 under e2p against ctrl's e2 32.6 and ada_ce's 36.6.
- The gap at T 1e-3 is the decoder's. ctrl loses 4.8 +- 1.2 when it is decoded from the posterior (32.6 -> 27.8), and
  a model trained with the NELBO on self-correction rows can only be decoded from the posterior. No temperature
  between 1 and 1e-3 closes it (`decode_sweep.py`: the best NELBO sc cell is 32.3 at T 0.1).
- Reading of that gap (not tested): argmax x_theta predicts every word again from the rest of the state at every
  step, so a wrong word goes when its context disagrees. The posterior adds log(b / a) = 6 to 15 nats to the word on
  display, so its argmax keeps almost any word, right or wrong.

### What the rows of designs 1 to 3 contain (`row_kinds.py`, job 450437: release weights, 512 hard-set rows)

| time t (1 = noise) | endpoint from the row's own time: body words right | from pure noise |
|---|---:|---:|
| below 0.5 | 99.0-99.7 % | 50-57 % |
| 0.5-0.7 | 98.0 % | 57 % |
| 0.7-0.9 | 92.2 % | 54 % |
| 0.9-1.0 | 69.0 % | 55 % |

- The model's own mistakes are made at the noisy end. Given the data at the row's own time it has almost nothing to
  correct, so `-orow-mv`'s rows are data rows with a wrong word on display at about 0.5 % of the positions. That is
  why it trains and scores like ctrl. Those few words still take x_theta's argmax away (e2 10.0 at 10k).
- The endpoint from pure noise is a draft with 46 % of its body words wrong: the rows of the old arms and of ada_ce.

### Design 4: context only (`training.self_correction_context=rate`)

- Row: the endpoint e as before (argmax x_theta from pure noise, the prompt pinned). Each position, independently:
  with probability `rate` it displays e's bridge and takes no loss; otherwise it displays the data's bridge and takes
  DUO's NELBO against the data. Implemented as a bridge toward `where(context position, e, x_0)` and a loss mask.
- Why:
  1. At a scored position the word on display comes from the label through q(x_t | x_0). The evidence that DUO's
     step multiplies in is then right, so the optimum of x_theta there is the prediction of the label from the rest
     of the state. It is exact: which positions are scored is drawn independently of everything else. So x_theta
     stays what e1 and e2 decode, and the standard decode stays the model's decoder.
  2. The rest of the state now holds words of the model's draft, some of them wrong. The prediction is trained under
     the context the sampler shows it, not under a context whose every clean word is right.
  3. The terms that make the plain row's variance, and that take x_theta's argmax away, are the 1 / t terms of
     displayed wrong words. They are never in the loss.
- What it gives up: the model is never asked to change a wrong word at that word's own position. Under the standard
  decode it does not have to: argmax x_theta does not use the word on display.
- Why the noised context positions are not scored too: a right word would then be on display and scored with
  probability (1 - rate) alpha, noise always. The optimum x_theta of the displayed word is scaled by 1 - rate: a bias
  against keeping it.
- Measured on the release (same 512 rows; per-row NELBO, mean / std over rows):

  | row | mean | std |
  |---|---:|---:|
  | data | 0.09 | 0.22 |
  | plain sc, endpoint from pure noise | 33.5 | 278 |
  | context only (rate 0.5), endpoint from pure noise | 1.0 | 3.4 |
  | plain sc, endpoint from the row's own time | 0.52 | 2.1 |
  | context only (rate 0.5), endpoint from the row's own time | 0.11 | 0.28 |

  - The context-only row has 82x less spread than the plain row. It is above a data row because the release
    mispredicts noised words when half of the clean context is a draft: that is the error the rows train.
  - Its mean rises toward the clean end (9.0 below t 0.02, 0.7-1.0 elsewhere): there a quarter of the body positions
    display a wrong draft word, more than a sampler's late state does.
- Runs (`desa.CTX`, code `bssc_code_ctx`; trained like `RETRAIN`: from the release, seed 1, LR 1e-4, batch 512, 30k,
  step checkpoints every 5k, wandb online). Hard set, rate 0.5, endpoint from pure noise, uniform times (no time
  density):
  - `d-hard_m-duo_a-sc-g1.0-t1.0-ctx`: every row, every time. These are ada_ce's rows; it differs from ada_ce in the
    loss (NELBO on the scored half against CE on every position) and the schedule (log-linear against adaptive).
  - `d-hard_m-duo_a-sc-g0.9-t0.5-ctx`: the context rows only in the noisy half of the times (t 0.5 to 1), where a
    sampler's state is such a draft; a tenth of the rows are data rows at every time.
  - Not run: the endpoint from the row's own time (the table above: it would be ctrl).
- Evals: e1 / e2 (its decoders) and e1p / e2p at 5k / 10k / 20k / 30k.
- Submitted 09:47 EST Dec 2 (jobs 451787 g1.0 t1.0, 451788 g0.9 t0.5; 4 x RTX A6000 each, ~0.38 steps/s).
  - 451787 landed on rush-compute-02 and hung in the first NCCL collective. That node's GPU0-GPU1 are NVLink-connected
    and its other pairs are PCIe, so the "any NVLink" test of Dec 1 left P2P on. Not cancelled: the job fails by itself
    at NCCL's 30-minute watchdog, and the tick submits it again. desa.py's test now asks for NVLink between every pair.
- **Registered** (before any eval):
  - C1: under e2 neither run falls the way the plain NELBO arms do. Both stay within 3 points of hard ctrl's e2 at
    the same step, at 10k, 20k and 30k (plain arms at 10k: 0.0 at g1.0 t1.0, 29.5 -> 8.6 -> 2.6 at g0.9 t0.5).
  - C2: for both, e2p is at or below e2, as for ctrl.
  - C3: `trainer/loss_std` of the g1.0 t1.0 context run stays below 10 after step 500 (the plain g1.0 t1.0 run:
    61-82 on uniform times).
  - Not predicted: whether either passes hard ctrl's e2 (32.6 at 10k, 33.7 at 20k) or ada_ce's 36.6. My guess
    before the data: about 2 in 5 that one of them passes ctrl by more than one paired SE at 10k or 20k, about 1 in
    6 that one reaches ada_ce's 36.6.
- **Result (11:29 EST Dec 3; both runs complete, 32 evals; RESULTS.md "Dec 2: the context-only runs"):**
  - C1 holds at every checkpoint: e2 minus hard ctrl's e2 is +2.3 / +1.8 / +0.2 (g1.0 t1.0) and +3.0 / +2.5 / +0.8
    (g0.9 t0.5) at 10k / 20k / 30k.
  - C2 holds at every checkpoint: e2p is 5.5 to 14.6 points below e2.
  - C3 holds: after step 500 the spread is at most 0.39 (g1.0 t1.0; g0.9 t0.5: 0.45).
  - The guesses: "one of them passes ctrl by more than one paired SE at 10k or 20k": yes, both do at both steps
    (+2.3 +- 1.2 and +1.8 +- 1.3; +3.0 +- 1.2 and +2.5 +- 1.4). "One reaches ada_ce's 36.6": no (best 36.2 at 20k).
  - Not foreseen: the g1.0 t1.0 run falls below ctrl at T 1 from 20k on (e1 11.6 and 13.1 against 14.3 and 15.5);
    the g0.9 t0.5 run does not (15.3 and 17.7). At 30k neither leads ctrl under e2 any more (+0.2 and
    +0.8 +- 1.4).

### Decode check: the weight of the displayed word's evidence (`sampler.posterior_evidence`, `decode_sweep.py`)

- The standard and the posterior decode at T ~0 are the two ends of one family: argmax of
  log x_theta + w log(b / a) [word on display], w = 0 and w = 1.
- 16 evals at T 1e-3, 180 steps: hard ctrl 10k at w 0.05 / 0.1 / 0.2 / 0.4; `-mv` 10k, `-orow-mv` 10k and the old
  g1.0 t0.5 10k at w 0.6 / 0.8 / 0.9 / 1.1.
- Question: does any model have a better decoder between the ends (ctrl with a little stickiness, a NELBO sc model
  with a little less)? No prediction. A w picked from these evals is picked on the test set: a gain of one SE at
  the best w is not a result.

### Calibrating the weight on training rows, no test data (`evidence_share.py`, job 468012; added 13:55 EST Dec 2)

- Why: the first sweeps (RESULTS.md "the weight of the displayed word's evidence") show a single-peaked curve in w for
  every NELBO sc checkpoint, with the peak at a different w per checkpoint (0.3 to 1.0). Picking the peak uses the
  test set.
- Rule: on hard-set training rows on the data bridge, take the clean body positions (they display their own label).
  kept(w) = the share of them where argmax_k [log x_theta(k) + w log(b / a) [k = displayed]] is the displayed word.
  **w\* = the smallest w at which kept(w) reaches the release's kept(0)** (98.6 %: how often the standard decode of
  the pre-trained model keeps a right word). ctrl gets w\* = 0 by this rule (kept(0) 98.7 to 98.9 %).
- Measured (512 rows, 44,570 positions), next to the weight that was best in the sweep:

  | checkpoint | kept(0) | kept(1) | w\* | best swept w (acc.) |
  |---|---:|---:|---:|---|
  | g0.9 t0.5 10k / 20k / 30k | 97.1 / 93.9 / 90.5 | 100 / 99.9 / 99.8 | 0.20 / 0.40 / 0.55 | 0.4 (37.9) / 0.6 (35.3) / 0.6 (32.4) |
  | g0.9 t0.8 10k / 20k / 30k | 97.0 / 93.4 / 89.8 | 100 / 99.9 / 99.8 | 0.20 / 0.40 / 0.50 | 0.4 (35.6) / 0.4 (35.7) / 0.6 (33.7) |
  | g1.0 t0.5 10k / 20k | 93.1 / 63.2 | 99.9 / 98.1 | 0.45 / 1.05 | 0.5 (37.4) / 0.8 (33.4) |
  | g1.0 t0.8 10k | 91.5 | 99.9 | 0.50 | 0.6 (36.0) |
  | g1.0 t1.0 `-mv` 10k / 20k | 89.7 / 56.3 | 99.9 / 94.8 | 0.50 / 1.25 | 0.6 (34.6) / 1.0 (27.5) |
  | g1.0 t1.0 `-orow-mv` 10k | 91.8 | 100 | 0.40 | 0.3 (37.1) |

  - w\* and the best swept weight rise together over the 12 checkpoints (the 10k rows of g0.9 were not swept below
    0.4).
  - The drop of the displayed word's log x_theta is small on average (0.06 to 3.3 nats, 1 to 28 % of log(b / a)):
    most right words keep their lead, a tail loses it. So the earlier reading "a share c of log(b / a) everywhere"
    is too simple; the weight has to be large enough to bring back that tail.
  - w\* rises with the noise level inside a checkpoint (g0.9 t0.5 30k: 0.25 below t 0.1, 0.80 above t 0.9).
- **Registered** (before the 8 evals at w\* that the sweep lacks; 4 exist: 34.9, 35.7, 33.7, 36.5 against their
  rows' best 35.3, 35.7, 34.6, 37.1): at w\* each of the 12 checkpoints is within 1.5 points of its best swept
  weight. If that holds, w\* is the decode weight to report, with no choice made on the test set.

### Code (frozen copy `{SFM_HOME}/bssc_code_ctx` = `bssc_code_lv` + the options below; defaults unchanged)

- trainer/trainer_base.py (`TrainingContext.unscored`, `Diffusion.nll`, `_loss`), configs/config.yaml
  (`training.self_correction_context`), scripts/train/tinygsm/duo.sh (`SELF_CORRECTION_CONTEXT`).
- samplers.py (`uniform_posterior_x0(weight=)`, `AncestralSampler.posterior_evidence`),
  configs/sampler/ancestral.yaml, scripts/sample/tinygsm/duo.sh (`POSTERIOR_EVIDENCE`).
- tests/test_context_sc.py: 5 tests (the weight scales the evidence before the temperature; a context row shows the
  target only where it takes no loss, and the loss is the scored positions' NELBO; rate 0 and validation are the
  plain rows; the loss trains with the origin at the rows' own times; the sampler takes the weight). With the earlier
  DUO tests: 31 passed (job 449516).
- Smoke job 450437: `row_kinds.py`, two 12-step trainings (both origins), three 16-step evals.
- desa.py: `CTX_CODE_DIR`, `CTX`, `own_code`; report.py: the context rows; decode_sweep.py: `CKPTS_W`;
  row_kinds.py (new).

## Added Dec 2 (3): the coupled run at 20k / 30k under the calibrated weight; a check of the context-only design (19:55 EST)

Decode and measurement only, no training. Reason: the coupled run (`-orow-mv`) is the first g1.0 t1.0 run that does
not fall at 30k (e1p 17.2 / 18.2 / 19.2 / 20.4 at 5k / 10k / 20k / 30k), and its 10k checkpoint reaches 36.5 at its
calibrated weight (w\* 0.40). Its 20k and 30k checkpoints have no weight evals yet. The context-only design claims
that x_theta stays the prediction from the rest of the state; `evidence_share.py` can test that on the trained
checkpoints.

- `evidence_share.py` on the release (reference), `-orow-mv` 20k and 30k, and the two context-only 10k checkpoints.
- `decode_sweep.py`: `-orow-mv` 20k and 30k at w 0.4 / 0.6 / 0.8 and at their w\* (T 1e-3, 180 steps).

Registered before the job:
- **K1 (context-only keeps the standard decode right):** both context-only 10k checkpoints keep a right displayed
  word under the standard decode within 0.5 points of the release (kept(0) >= 98.1 %), so their w\* is <= 0.05. If
  not, the design's claim fails in the trained model and e2 is not its right decode.
- **K2 (coupled run):** w\* of `-orow-mv` is <= 0.55 at 20k and at 30k, and at w\* its accuracy is within 1.0 point
  of its best swept weight.
- Guess, not a criterion: at w\* `-orow-mv` is above ctrl's e2 at 20k (33.7) with probability about 1 / 2 and at 30k
  (33.4) with about 2 / 5; above by more than 1 SE with about 1 / 3 and 1 / 4.

Result (21:00 EST, all six evals; RESULTS.md "the weight of the displayed word's evidence"):
- K1 holds (job 492012): both context-only 10k checkpoints keep a right displayed word at 98.6 %, w\* 0.00.
- K2: the first half fails (w\* 0.60 at 20k and at 30k, not <= 0.55); the second holds (w\* is the best of the
  swept weights at both steps: 33.5 / **37.6** / 29.7 and 28.1 / **34.4** / 31.6 at w 0.4 / 0.6 / 0.8).
- The guess: at w\* `-orow-mv` is above ctrl's e2 at 20k (37.6 against 33.7, +3.9 +- 1.4, more than 1 SE) and at
  30k (34.4 against 33.4, +1.1 +- 1.4, less than 1 SE).
- Not planned: the 20k w 0.6 eval ran twice on the same node (a failed job resubmitted while w 0.6 was both a sweep
  point and the calibrated weight; `decode_sweep.py` now skips the second). Both copies returned 496 of 1,319.

## Added Dec 2 (4): is ada_ce helped by the evidence weight; the coupled run's 5k cell (21:10 EST)

Decode and measurement only, no training. Reason: at its calibrated weight the coupled run scores 36.5 / 37.6 / 34.4
at 10k / 20k / 30k against ada_ce's 36.6 / 33.4 / 18.9 on the unchanged sampler. ada_ce has never been decoded with a
weight (its code copy has no such option), so one arm has a decode the other has not had. The ctx code copy can build
ada_ce's model: `noise_schedules.py` is the same file, and an ada_ce checkpoint carries its fitted schedule.

- `scripts/sample/tinygsm/duo.sh` of the ctx copy takes `ADAPTIVE=True` (the ada copy's noise settings); without it
  the command is unchanged.
- Control: ada_ce 10k, standard decode, T 1e-3, from the ctx copy (`step10000_x-T0.001`).
- `evidence_share.py` on the release (reference), ada_ce 5k / 10k / 20k / 30k, hard ctrl 5k / 20k, `-orow-mv` 5k.
- Then, only if the control holds: ada_ce 10k / 20k / 30k at w 0.2 and 0.4 and at every w\* > 0; `-orow-mv` 5k at
  its w\*.

Registered before the jobs:
- **A0 (control):** the ctx copy's standard decode of ada_ce 10k returns the stored e2 exactly (483 of 1,319). If the
  count differs, the ada copy's own eval is rerun on the same node type and the two copies must agree problem by
  problem there. If they do not, no ada_ce weight eval is run and the comparison keeps its caveat.
- **A1 (rule):** every arm is compared at its own w\* (no test data). Where ada_ce's w\* is 0, its e2 is that cell.
- Guesses: ada_ce's w\* is 0 at 5k, 10k and 20k with probability about 3 / 4 (CE on rows that display a draft does
  not divide x_theta of the displayed word by b / a), and at 30k with about 3 / 5. At w 0.2 / 0.4 ada_ce is not above
  its e2 by more than 1 SE at 10k or 20k (about 3 / 4); at 30k, where its e2 has fallen to 18.9: 1 / 2, no basis.
- `-orow-mv` 5k: w\* between 0.1 and 0.35; at w\* above ctrl's e2 (31.8) with probability about 0.7 and above
  ada_ce's (34.0) with about 0.3.
- What would change the conclusion: if ada_ce at some weight reaches the coupled run's level at 20k or 30k, the
  coupled run's lead there belongs to the decode, not to the training.

Status (21:55 EST):
- Calibration (job 494776, `logs/evidence_share_494776.log`; right displayed word kept under the standard decode,
  release 98.6 %): ada_ce 98.4 / 98.3 / 93.2 / 91.8 % at 5k / 10k / 20k / 30k, w\* 0.05 / 0.05 / 0.30 / 0.25. The
  guess (w\* 0 through 20k) was wrong: ada_ce drops right displayed words too, from 20k on. hard ctrl 98.6 / 98.9 %
  at 5k / 20k, w\* 0.05 / 0 (0 at 10k and 30k before). `-orow-mv` 5k 96.7 %, w\* 0.20 (inside the range given).
- A0, first part fails: the ctx copy's standard decode of ada_ce 10k (job 494677, RTX A6000) returns 471 of 1,319,
  the stored e2 (job 419742, RTX 6000 Ada) 483. 1,071 of the 1,319 responses are identical, the others are spread
  over every batch (21 to 31 identical of 32); right only in the stored eval 26, only in the control 14. The two
  config trees differ in the new keys, `algo.loss_type` and nothing else. Second part running: the ada copy's own
  eval on an RTX A6000 (job 496208, `step10000_ctl-ada`). No ada_ce weight eval is submitted until it agrees with
  the control problem by problem.

Status (23:15 EST):
- A0, second part holds: the ada copy's own eval on an RTX A6000 (job 496208, luxlab-compute-01) and the ctx copy's
  control (job 494677, barcheck-compute-01, RTX A6000) agree on all 1,319 responses and all 1,319 `correct` flags
  (471 each). The 12 problems between them and the stored e2 are the GPU type (RTX 6000 Ada against RTX A6000), not
  the code copy. The ada_ce weight evals may run.
- What this says about every eval here: an eval is a fixed function of the checkpoint and the settings on one GPU
  type only (also seen before: the same eval twice on the B200 node, 496 both times). Between two types 248 of the
  1,319 responses and 40 `correct` flags changed. The stored evals ran on B200, H200, RTX A6000 and RTX 6000 Ada
  nodes (first line of each eval log). The paired SE over problems counts this as sampling noise of each problem, so
  the paired tests stay valid; a difference of about a point between two evals of different GPU types is inside it.
- `-orow-mv` 5k at its w\* 0.2 (job 494899): 33.4 (440 of 1,319). Against hard ctrl's e2 31.8: +1.5 +- 1.1 (p 0.18),
  above as guessed (0.7), not significant. Against ada_ce's e2 34.0: -0.7 +- 1.3, not above (guess 0.3).
- hard ctrl 5k at its w\* 0.05 (job 494900, RTX A6000): 30.9 (408) against its e2 31.8 (420, B200): -0.9 +- 0.8,
  108 problems changed sides. The weight and the GPU type are confounded in this pair. Under rule A1 the coupled run
  leads ctrl at 5k by +2.4 +- 1.1 (p 0.026); against ctrl's e2 by +1.5 +- 1.1.

Amendment, registered before any ada_ce weight eval is submitted (23:15 EST). Reason: the GPU type moves an eval by
about as much as a small weight could.
- ada_ce's weight evals run on RTX A6000 nodes only (`--constraint=a6000`) and are compared with the standard decode
  on the same GPU type: 10k the control (471); 30k the stored e2 (249, elor-compute-01, RTX A6000); 5k and 20k new
  controls `x-T0.001` from the ctx copy (their stored e2 ran on RTX 6000 Ada: 449, 441). One more control: hard ctrl
  5k `x-T0.001` on an RTX A6000, to separate its weight 0.05 from the GPU type.
- Cells: 5k w 0.05 (w\*); 10k w 0.05 (w\*), 0.2, 0.4; 20k w 0.2, 0.3 (w\*), 0.4; 30k w 0.2, 0.25 (w\*), 0.4.
- Comparisons between runs still mix GPU types; they use the paired SE as before.
- Guesses, replacing the ones above that assumed w\* 0 for ada_ce:
  - 5k and 10k at w\* 0.05: within 1 SE of the standard decode on the same GPU type (0.85).
  - 20k at w\* 0.30: above its standard decode by more than 1 SE (0.6); within 1 SE of the coupled run's 37.6 or above
    it (0.45). Basis: its kept share fell to 93.2 %, and the coupled run at a kept share of 91.8 % (10k) went from
    10.0 to 36.5 with the weight.
  - 30k at w\* 0.25: above its e2 18.9 by more than 1 SE (0.8); within 1 SE of the coupled run's 34.4 or above it
    (0.25). Its e1 fell as well (16.3 to 11.0), which the weight at T 1e-3 does not explain.
  - hard ctrl 5k: the standard decode on an RTX A6000 differs from the w 0.05 eval by less than 1 SE (0.8).

Result (00:40 EST Dec 3; 13 evals, jobs 498747-498760, every one on an RTX A6000; RESULTS.md "the weight of the
displayed word's evidence"):
- **ada_ce is not helped by the weight.** Accuracy at w 0 (standard decode, same GPU type) and with a weight:
  5k 34.5, w 0.05 33.5 (-1.0 +- 0.8); 10k 35.7, w 0.05 / 0.2 / 0.4 37.0 / 36.2 / 32.2 (+1.3 +- 0.8, +0.5 +- 1.1,
  -3.5 +- 1.1); 20k 33.5, w 0.2 / 0.3 / 0.4 25.4 / 22.0 / 19.6 (-8.1, -11.5, -13.9, each +- 1.0 to 1.1); 30k 18.9,
  w 0.2 / 0.25 / 0.4 14.6 / 13.5 / 11.0 (-4.3, -5.4, -7.9, each +- 0.7 to 0.8).
- **What would have changed the conclusion did not happen:** at no weight does ada_ce reach the coupled run at 20k
  or 30k. Against ada_ce's best cell at each step (chosen on the test set, in its favour) the coupled run at its w\*
  is -1.1 +- 1.3 (5k), -0.5 +- 1.3 (10k), +4.1 +- 1.4 (20k, p 0.0037), +15.5 +- 1.4 (30k); pooled over 10k / 20k /
  30k +6.4 +- 0.9. Best checkpoint against best checkpoint: 37.6 against 37.0, +0.6 +- 1.4.
- **Rule A1 is not a fair rule for ada_ce.** At its own w\* ada_ce scores 33.5 / 37.0 / 22.0 / 13.5; at 20k and 30k
  that is 11.5 and 5.4 below its standard decode. The calibration rule is a rule for models trained with the NELBO
  on self-correction rows. Reading (not tested): ada_ce's lower kept share from 20k on is what the CE taught it about
  a display that is a draft, not the NELBO's division by b / a, so the weight makes it keep wrong words.
- Guesses:
  - First registration, "at w 0.2 / 0.4 ada_ce is not above its e2 by more than 1 SE at 10k or 20k": holds. Its
    reason (the CE does not divide x_theta of the displayed word by b / a) fits the result; the w\* it predicted (0)
    is not what the rule returned.
  - Amendment, 5k and 10k at w 0.05 within 1 SE of the standard decode: fails at both (-1.0 +- 0.8, +1.3 +- 0.8),
    opposite signs, neither significant.
  - Amendment, 20k at w\* above its standard decode (0.6) and 30k above its e2 (0.8): both wrong, by 11.5 and 5.4
    points. I took the kept share to mean for ada_ce what it means for the NELBO runs.
  - Amendment, hard ctrl 5k: holds. Standard decode on an RTX A6000 31.5 (415), its w 0.05 eval 30.9: -0.5 +- 0.7.
    Against that standard decode the coupled run's 5k cell leads by +1.9 +- 1.1 (p 0.085).
- GPU type, four pairs of one eval on two types: ada_ce 5k / 10k / 20k from RTX 6000 Ada to RTX A6000 +0.5 / -0.9 /
  +0.1 (28 / 40 / 47 outcomes change), ctrl 5k from B200 to RTX A6000 -0.4 (29). No direction.

## Added Dec 3: ada_ce under the full posterior decode, e1p / e2p (user question, 16:20 EST)

Decode only, no training. The user asked whether ada_ce was tested with e1p and e2p. It was not: ada_ce g1.0 t1.0 has
e1 / e2 and, at T 1e-3, the evidence weights 0.05 to 0.4 ("Added Dec 2 (4)"). That leaves two gaps.
- T 1e-3: the weight 1 cell (e2p) is missing; the weights tried only point at it.
- T 1: no posterior-decode cell at all. The verdict's "design 3 is ahead of both at T 1 at every checkpoint" sets the
  coupled run's e1p against ada_ce's e1, while ctrl gains 1.5 to 1.8 points from e1 to e1p at every checkpoint. For
  ctrl the verdict gives both differences (+4.1 +- 0.6 against its e1, +2.4 +- 0.6 against its e1p); for ada_ce only
  the first (+4.7 +- 0.7).

What e1p changes (`samplers.py`): at T 1 and weight 1 the posterior decode takes the standard decode's reverse steps
(`uniform_posterior_x0` hands x_theta back to the step); only the last step differs, the argmax of the posterior
x_theta(k) q(x_t | k) against the argmax of x_theta. At T 1e-3 every step differs.

Cells (`decode_sweep.py`, `POSTERIOR_ADA`; the ctx code copy with ADAPTIVE=True on RTX A6000 nodes only, as in
"Added Dec 2 (4)"): ada_ce g1.0 t1.0 at 5k / 10k / 20k / 30k, 180 steps, greedy last step:
- `e1p` (POSTERIOR_DECODE=True, T 1) and `e2p` (POSTERIOR_DECODE=True, T 1e-3);
- control `x-T1.0`: the standard decode at T 1 from the same copy on the same GPU type (the stored e1 ran on RTX 6000
  Ada, B200, RTX 6000 Ada and RTX A6000 nodes). At T 1e-3 the controls exist (`x-T0.001`; 30k: the stored e2).
12 evals. Not in: the two other ada_ce runs (g0.9 t0.2 and its `-fitdata` twin), which are below hard ctrl from 20k
on and in no verdict table.

Registered before the jobs:
- e2p: below the standard decode of the same GPU type by more than 2 SE at every checkpoint (5k 0.85, 10k 0.9, 20k
  and 30k 0.95). Basis: w 0.4 already costs 3.5 / 13.9 / 7.9 at 10k / 20k / 30k, and ctrl loses about 5 from e2 to
  e2p.
- e1p against the control `x-T1.0`: no confident sign. ctrl gains 1.5 to 1.8 and a NELBO self-correction run gains
  far more. ada_ce's x_theta is trained with the CE to give the label from a state that shows a draft, so its last
  step is a correction step, which the posterior's argmax leaves out. Guess: pooled over the four checkpoints e1p is
  below the control (0.6).
- The verdict's T 1 statement: the coupled run's e1p minus ada_ce's e1p is above 0 at every checkpoint (0.8) and above
  +2 pooled over the four (0.75). (Coupled e1p 17.2 / 18.2 / 19.2 / 20.4; ada_ce e1 13.3 / 15.5 / 16.3 / 11.0.)
- What would change the verdict: if ada_ce's e1p comes within one paired SE of the coupled run's e1p at a checkpoint,
  the T 1 lead over ada_ce there belongs to the decoder. RESULTS.md then gives the smaller of the two differences,
  as it does for ctrl.
- Check of the code copies at T 1: 30k `x-T1.0` (ctx copy) against the stored e1 (ada copy), both on an RTX A6000,
  should agree problem by problem if control A0 carries over to T 1. If they do not, the stored e1 stays the table's
  cell and the control is what e1p is compared with.

Result (all 12 evals in at 17:31 EST Dec 3, 71 minutes after submission, no resubmission; every cell on an RTX
A6000; tables and tests `logs/analysis/ada_p.py` -> `ada_p.out`, word-level comparison `ada_p_last.py` ->
`ada_p_last.out`; RESULTS.md "Dec 3: verdict", bullet "ada_ce under the posterior decode"). The stored configs
of the 12 cells show the intended decode (posterior_decode, temperature, the adaptive schedule).

| ada_ce g1.0 t1.0 | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|
| T 1, standard (`x-T1.0`) | 13.6 | 15.2 | 16.5 | 11.0 |
| T 1, posterior (e1p) | 15.0 | 12.7 | 5.2 | 3.4 |
| T 1e-3, standard (`x-T0.001`; 30k: the stored e2) | 34.5 | 35.7 | 33.5 | 18.9 |
| T 1e-3, posterior (e2p) | 29.0 | 24.0 | 9.6 | 5.8 |

- e2p, guess "below the standard decode by more than 2 SE at every checkpoint": holds. -5.5 +- 1.1 / -11.7 +- 1.1 /
  -23.9 +- 1.2 / -13.1 +- 0.9 (z -5.2 / -10.2 / -19.7 / -13.9); over the four -13.6 +- 0.6.
- e1p against the control, guess "no confident sign, pooled below (0.6)": the pooled sign holds, -5.0 +- 0.4, and
  from 10k on the sign was clearer than I said: +1.4 +- 0.7 (5k, p 0.047) / -2.5 +- 0.6 / -11.3 +- 0.9 /
  -7.6 +- 0.7. The 5k cell is the one place where the posterior decode is above ada_ce's standard decode: one of
  eight comparisons at p 0.047, not a finding by itself. (The evaluated weights at 5k are still about 61 % the
  release's, a NELBO model; not tested as the cause.)
- The verdict's T 1 statement, guess "the coupled run's e1p minus ada_ce's e1p above 0 at every checkpoint (0.8),
  above +2 pooled (0.75)": holds. +2.2 +- 1.2 (p 0.077) / +5.5 +- 1.2 / +13.9 +- 1.1 / +17.0 +- 1.1; pooled
  +9.7 +- 0.7.
- What would change the verdict did not happen: at no checkpoint is ada_ce's e1p within one paired SE of the coupled
  run's e1p (closest: 5k, 1.8 SE). RESULTS.md gives the smaller difference all the same: against the highest of
  ada_ce's T 1 cells at each step (stored e1, control, e1p; chosen on the test set in its favour) +2.2 +- 1.2 /
  +2.7 +- 1.2 / +2.7 +- 1.3 / +9.4 +- 1.2, over the four +4.2 +- 0.7 (z 6.3), where the verdict had +4.7 +- 0.7
  against e1. At 5k alone the lead over ada_ce is not clear.
- Check of the code copies at T 1: holds. 30k `x-T1.0` (ctx copy) and the stored e1 (ada copy), both on an RTX
  A6000: the same answer on 1,319 of 1,319 problems. On two GPU types (5k / 10k / 20k) 980 / 858 / 697 answers are
  the same and the accuracy differs by +0.3 / -0.4 / +0.2 (each +- 0.3).
- Post hoc, descriptive (static check of the answers): the posterior decode's loss is in the share of answers that
  pass (T 1e-3: 79.8 -> 70.6 / 72.0 -> 46.6 / 54.3 -> 12.7 / 30.2 -> 6.7 %; T 1: 33.4 -> 41.9 / 28.0 -> 24.0 /
  22.3 -> 6.7 / 15.3 -> 4.5 %), not in the accuracy among them (T 1e-3: 43.2 -> 41.0 / 49.6 -> 51.5 / 61.7 -> 76.0 /
  62.6 -> 85.4 %). At T 1 the two decodes share every reverse step but the last (same seed and GPU type): their
  answers differ in 5.7 / 9.6 / 15.0 / 14.6 % of the words, and at 20k 207 answers pass only under the standard
  last step, 2 only under the posterior's.
- Reading (not tested): the registered reason fits. ada_ce's x_theta is trained with the CE to give the label from a
  state that displays a draft, so it already holds what the display says and its last step corrects the display.
  The posterior decode counts the display a second time and leaves that correction out. For a NELBO run x_theta
  leaves the display out and the posterior decode puts it back (e1 -> e1p over the four: hard ctrl +1.7 +- 0.4, the
  coupled run +12.5 +- 0.6).
- Not run: e1p / e2p of the two other ada_ce runs (g0.9 t0.2, `-fitdata`).

## Added Dec 3 (2): the TODO rows of RESULTS_human.md and the best config (user, 17:46 EST)

Written 18:14 EST Dec 3, before any job below. The user rewrote `RESULTS_human.md`: "Follow the setup.md, finish todo
tags, I want to know which is the best config. You don't need to fill every column, the goal is to figure out the best
config and score." Its tables: the decode weight w by checkpoint, at T 1e-3 ("e2 (w=0) -> e2p (w=1)") and at T 1
("e1 (w=0) -> e1p (w=1)"), once for the plain NELBO arms and once for `training.self_correction_context=0.5`
("Random Context Ignorance"). Rows: ctrl 10k / 20k, g0.9 t0.5 and g0.9 t0.8 at 10k / 20k / 30k, g1.0 t0.5 at
10k / 20k, g1.0 t0.8 at 10k, ada_ce 10k / 20k, and (first section) `-mv` and `-orow-mv`. Hard set, DUO, 180 steps,
GSM8K test, EMA weights, greedy last step.

### How the tables are read

- **T 1e-3 tables:** the weight is `sampler.posterior_evidence` as in RESULTS.md "Dec 2: the weight of the displayed
  word's evidence". Cells that exist are copied in, with the calibrated-weight cells on the table's columns (0.2 /
  0.5) that the Dec 2 table did not show; cells off the columns (0.05, 0.1, 0.45, 0.55, 1.05, 1.25) go in a note.
- **T 1 tables: a new knob, `sampler.last_step_evidence`.** At T 1, `sampler.posterior_evidence` w does not start at
  e1: it gives the reverse steps x_theta e^(w evidence) as the posterior of x_0, and the standard decode's steps are
  the w 1 member (DUO's own posterior), not the w 0 member. e1 and e1p take the same reverse steps and differ in
  the greedy last step only (argmax of x_theta against argmax of the posterior). The one family with e1 at w 0 and
  e1p at w 1 keeps the standard steps and takes the last step as the argmax of
  log x_theta + w log(b / a) [word on display]. It is also what the "share of the evidence that the temperature
  sharpens" becomes at T 1 when the rest of the evidence stays in the step. Not run: `posterior_evidence` at T 1.
- **Context tables:** the rows are context-only runs of the same gamma / tau. g0.9 t0.5 exists (and g1.0 t1.0, not
  in the user's rows; added as extra rows from stored cells). g0.9 t0.8, g1.0 t0.5 and g1.0 t0.8 are new trainings.
  ctrl and ada_ce are read as the reference rows they are in the first section (the user's context table already
  holds ctrl 10k with the first table's numbers). Not built: ada_ce with context-only rows (no code copy has both;
  flagged to the user).

### Code

`sfm_home/bssc_code_last` = `bssc_code_ctx` plus:
- `sampler.last_step_evidence` w (`samplers.AncestralSampler.step`, standard decode only, T 1): the greedy last step
  is the argmax of log x_theta + w log(b / a) [word on display]; 0 (default) leaves the code path untouched.
  `LAST_STEP_EVIDENCE` in `scripts/sample/tinygsm/duo.sh`.
- `SEED` in that script (hydra `seed`, default 1): the eval's noise draw.
- `tests/test_last_step_evidence.py`. Used once `.tested` exists (tests pass, marked by hand).
Trainings stay on `bssc_code_ctx` (unchanged).

### New trainings (the tick; like the two context runs: `desa.CTX`, 5k checkpoints, wandb online)

`d-hard_m-duo_a-sc-g0.9-t0.8-ctx`, `d-hard_m-duo_a-sc-g1.0-t0.5-ctx`, `d-hard_m-duo_a-sc-g1.0-t0.8-ctx`: context
rate 0.5, target from pure noise, seed 1, 30k steps. The user's rows ask g1.0 t0.5 to 20k and g1.0 t0.8 to 10k; all
three run to 30k (both earlier context runs peaked at 20k, and a stop needs a cancel). The tick evaluates e1 / e2 /
e1p / e2p at 5k / 10k / 20k / 30k.

### Eval cells (`decode_sweep.py`; RTX A6000 nodes only, so that the cells of a row share a GPU type)

- T 1e-3, `p-W<w>` (ctx copy, as before):
  - ctrl 20k: 0.2, 0.4.
  - context g0.9 t0.5 at 10k / 20k / 30k: 0.1, 0.2, 0.4, and the control `x-T0.001` (standard decode on an A6000).
  - the three new context runs at 10k / 20k / 30k, when the checkpoints exist: the same four cells.
- T 1, `l-W<w>` (`bssc_code_last`, `LAST_STEP_EVIDENCE=w`, standard decode): 0.2, 0.5, 0.8 for
  - ctrl 10k / 20k; g0.9 t0.5 and g0.9 t0.8 at 10k / 20k / 30k; g1.0 t0.5 at 10k / 20k; g1.0 t0.8 at 10k; ada_ce at
    10k / 20k (ADAPTIVE=True); `-mv` at 10k / 20k; `-orow-mv` at 10k / 20k / 30k;
  - context g0.9 t0.5 at 10k / 20k / 30k, and the three new context runs when they exist.
  - Control: `l-W1.0` on ctrl 10k and `-orow-mv` 10k, whose stored e1p ran on an RTX A6000.
- w 0 / w 1 of every row are the stored e1 / e1p (T 1) and e2 / e2p (T 1e-3), from other GPU types in part.

### The best config and its score

One training seed and one test set, and the top cells are within 2 points of each other (paired SE 1.3 to 1.4): the
largest cell of a table is not a score. Protocol, fixed now:
1. Candidates: every hard-set DUO cell at T 1e-3 or T 1 that has an eval (run, checkpoint, decode), ctrl and ada_ce
   among them.
2. Finalists: the 6 cells with the highest seed-1 accuracy, at most 2 per training run, plus the best cell of hard
   ctrl and of ada_ce as references. A cell that enters the top 6 later (new context runs) becomes a finalist then.
3. Each finalist gets 4 more eval draws (SEED 2 to 5; any 48 GB+ GPU type).
4. Winner: the highest mean over seeds 1 to 3. Its score: the mean over seeds 4 and 5, which no selection used.
   Reported with the 5-seed means of every finalist, the paired differences to the two references per seed-pooled
   problem (`pooled.py` style), and the winner's seed-1 cell for comparison.
5. The split-half check of `w_select.py`, extended to every candidate cell (choose the cell on half of the problems,
   score it on the other half), is reported next to it.
What this cannot remove: one training seed per run, and the test set's own sampling error (about 1.3).

### Registered guesses

- Context runs under a weight at T 1e-3 (g0.9 t0.5 at 10k / 20k / 30k, against the control of the same GPU type):
  no weight is above the standard decode by more than 2 SE at any checkpoint (0.85); w 0.4 is below it at every
  checkpoint (0.8); pooled over the three, w 0.2 is below it (0.65). Basis: K1 (these runs keep a right displayed
  word at the release's rate, w* 0) and ctrl 10k (flat to 0.1, -0.8 at 0.2, -1.4 at 0.4).
- ctrl 20k: w 0.2 and w 0.4 are both below its e2 (0.75 each).
- T 1, last-step weight:
  - Control: `l-W1.0` gives the stored e1p's answer on at least 99 % of the problems, both checkpoints (0.85). If
    not, the T 1 cells stand as their own evals and RESULTS.md's "share every reverse step but the last" (ada_ce
    bullet of the verdict) is corrected.
  - Plain NELBO arms (the 14 g0.9 / g1.0 / `-mv` / `-orow-mv` rows): the best of 0.2 / 0.5 / 0.8 is above both ends
    (e1 and e1p) by more than 1 paired SE in at least 7 rows (0.6).
  - ctrl: the best of the three is at or above e1p at both checkpoints (0.6), by less than 1.5 points.
  - ada_ce 20k: the accuracy falls as w grows, 0.2 > 0.5 > 0.8 (0.8).
  - No T 1 cell of any row reaches 30 (0.9): the best config is a T 1e-3 cell.
- New context runs, standard decode e2:
  - g0.9 t0.8: its best checkpoint is within 2 points of g0.9 t0.5 context's 36.2 (0.7); above 36.2 (0.35).
  - g1.0 t0.8: its 10k is 33.5 to 36 (0.7); its best checkpoint is above 36.2 (0.25).
  - g1.0 t0.5 (no row below t 0.5 trains anything): its best checkpoint is below g0.9 t0.5 context's best (0.7).
  - None of the three has a cell above 37.9 (0.85).
- The best config: the winner is a plain NELBO arm with a decode weight, one of g1.0 t0.5 10k, g0.9 t0.5 10k,
  g0.9 t0.8 10k, `-orow-mv` 20k (0.7); a context run (0.2); ada_ce (0.1). Its score on seeds 4 and 5 is between
  35.5 and 38 (0.8) and below its seed-1 cell (0.7). It is at least 2 points above hard ctrl's best cell on those
  seeds (0.75).

Submitted 18:17 EST Dec 3: the three trainings (jobs 532752 / 532754 / 532755, all started by 18:19 on
elor-compute-01, jjs533-compute-02, portal-compute-02) and 79 evals (`python decode_sweep.py`; tests of
`bssc_code_last`: job 532730, 36 passed). `tick.sh` now also runs `decode_sweep.py` and `human_tables.py`.

Amendment, 18:24 EST Dec 3, before any of the extra eval draws ran (`best_config.py`, `decode_sweep.FINALISTS`):
- The finalists by the rule, from the cells that existed at 18:23 (seed-1 accuracy): g1.0 t0.5 10k w 0.45 (38.0),
  g0.9 t0.5 10k w 0.4 (37.9), g0.9 t0.8 10k w 0.2 (37.6), `-orow-mv` 20k w 0.6 (37.6), g1.0 t0.5 10k w 0.5 (37.4),
  `-orow-mv` 10k w 0.3 (37.1); references: hard ctrl 20k e2 (33.7), ada_ce 10k w 0.05 (37.0).
- Two more references outside the rule: ada_ce 10k e2 (36.6; its plain decode, the cell of every earlier
  comparison) and context g0.9 t0.5 20k e2 (36.2; the best cell on the unchanged sampler).
- Every cell with the five draws is eligible: if a reference has the highest mean over seeds 1 to 3, it is the
  winner.
- 40 evals (SEED 2 to 5, result names `s<k>-<name>`), submitted 18:24. The cells of milestone 1 (context weights)
  and of the new context runs join by the rule when they enter the top 6.
- Split-half check on the 381 cells that exist now: the cell chosen on one half of the problems scores 36.2 on the
  other half, where the largest full-test cell is 38.0. So about 1.8 points of the largest cell are selection.

Amendment 2, 19:24 EST Dec 3 (user, 19:21: "I've added several new rows into the table, fill them up"), before their
jobs. The user renamed the sections ("DUO ...") and the rows ("g0.9 t0.5 NELBO 10k", "g1.0 t1.0 ada_ce 10k",
"g1.0 t1.0 NELBO `-mv` 10k"; `human_tables.py` reads both forms now) and added three rows to both tables of the
first section: g1.0 t0.8 NELBO 20k, g1.0 t1.0 NELBO 10k and 20k (the old plain runs
`d-hard_m-duo_a-sc-g1.0-t0.8` and `d-hard_m-duo_a-sc-g1.0-t1.0`). Stored: e1 / e1p / e2 / e2p only
(0.0 / 21.6 / 0.0 / 27.6; 0.0 / 11.5 / 0.0 / 26.3; 0.0 / 4.0 / 0.0 / 13.8).
- Cells: `p-W` 0.4 / 0.6 / 0.8 at T 1e-3 (any 48 GB+ GPU type, as for the other old arms) and `l-W` 0.2 / 0.5 / 0.8
  at T 1 (RTX A6000) for each: 18 evals.
- Guesses: g1.0 t0.8 20k has its best T 1e-3 cell at w 0.8, between 29 and 35 (0.7; g1.0 t0.5 20k: 33.4 at 0.8).
  g1.0 t1.0 10k has its best at 0.6 or 0.8, between 27 and 34 (0.7; `-mv` 10k: 34.6 at 0.6, with an e2p 4.3 higher).
  g1.0 t1.0 20k: no weight below 1 passes its e2p 13.8 (0.7; `-mv` 20k: 19.1 at 0.8 against 27.5 at w 1). None of
  the three rows has a cell at 36 or more (0.9), so none becomes a finalist.

### Result, part 1 (20:49 EST Dec 3): the cells of the existing checkpoints and the finalists' draws

136 of the 137 evals are in (79 + 18 + 40; the last, g1.0 t1.0 NELBO 10k at w 0.6, is running). Two evals failed at
start-up with the known InductorError (Errno 39) and ran on resubmission. Numbers: `m1.py` (scratchpad
`ctx/human`, copied to `logs/analysis/m1.py` / `m1.out`), `best_config.py`.

- **Control of the new knob: holds.** `l-W1.0` against the stored e1p on the same GPU type: the same answer on
  1,319 of 1,319 problems (ctrl 10k) and on 1,317 of 1,319 (`-orow-mv` 10k). So e1 and e1p do share every reverse
  step but the last, and RESULTS.md's statement stands.
- **Context run under a weight at T 1e-3: all three guesses hold.** g0.9 t0.5 context against the standard decode of
  the same GPU type (35.4 / 36.8 / 34.0 at 10k / 20k / 30k on an RTX A6000; the stored e2 are 35.6 / 36.2 / 34.1):

  | w | 10k | 20k | 30k | pooled, minus standard |
  |---|---:|---:|---:|---:|
  | 0.1 | 34.5 | 36.9 | 34.1 | -0.2 +- 0.6 |
  | 0.2 | 33.5 | 35.6 | 32.1 | -1.6 +- 0.6 |
  | 0.4 | 31.5 | 32.4 | 29.6 | -4.2 +- 0.7 |

  No weight is above the standard decode by more than 2 SE (largest: +0.2 +- 1.0); w 0.4 is below at every
  checkpoint (-3.9 / -4.4 / -4.4, each +- 1.1). The context run's decode is the standard one, as K1 said.
- **ctrl 20k: holds.** 31.9 at w 0.2 and 30.1 at w 0.4 against its e2 33.7 (-1.8 +- 1.1, -3.6 +- 1.1).
- **T 1, last-step weight** (w 0 = e1, w 1 = e1p, stored; 0.2 / 0.5 / 0.8 on RTX A6000):
  - Plain NELBO arms: the best of the three is above both ends by more than 1 paired SE in 12 of the 14 rows (guess:
    at least 7, 0.6: holds). The gain over e1p is small, +0.8 to +1.8; the best weight is 0.5 in 9 rows, 0.8 in 5.
    Not above both: g1.0 t0.8 10k (+0.4 +- 0.4 over e1p) and `-mv` 20k (14.9 at 0.8 against e1p 19.9).
  - ctrl: 17.0 at both checkpoints (w 0.2 / 0.5) against e1p 16.5 and 16.1: holds (at or above e1p, by less than 1.5).
  - ada_ce 20k: 13.1 / 8.3 / 5.6 at 0.2 / 0.5 / 0.8, falling with w, all below its e1 16.3: holds. At 10k w 0.2
    gives 17.4 against e1 15.5 (+1.8 +- 0.6).
  - Context g0.9 t0.5: w 0.2 is its best T 1 cell at every checkpoint (17.7 / 18.0 / 19.9; +2.0 to +2.7 over e1).
  - The largest T 1 cell of any row is 25.8 (g0.9 t0.8 NELBO 30k, w 0.5): no T 1 cell reaches 30, holds. The best
    config is a T 1e-3 cell.
- **The user's three rows (amendment 2), T 1e-3 at w 0 / 0.4 / 0.6 / 0.8 / 1:**
  - g1.0 t0.8 20k: 0.0 / 0.5 / 8.7 / 26.8 / 27.6. Guess "best at 0.8, 29 to 35": fails, the best is e2p.
  - g1.0 t1.0 10k: 0.0 / 24.3 / (running) / 27.4 / 26.3.
  - g1.0 t1.0 20k: 0.0 / 0.0 / 0.0 / 2.8 / 13.8. Guess "no weight below 1 passes e2p": holds.
  - No cell at 36 or more: holds. T 1: 18.9 (0.8) against e1p 21.6; 11.3 (0.8) against 11.5; 2.0 (0.8) against 4.0.
- **Finalists, five eval draws each** (accuracy by SEED 1 to 5; the mean of 1 to 3 picks, the mean of 4 and 5 scores):

  | cell | 1 | 2 | 3 | 4 | 5 | 1-3 | 4-5 | all 5 |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | g1.0 t0.5 10k, w 0.45 | 38.0 | 38.0 | 39.0 | 41.2 | 39.2 | **38.31** | **40.22** | 39.08 |
  | g1.0 t0.5 10k, w 0.5 | 37.4 | 37.9 | 38.8 | 40.3 | 38.4 | 38.03 | 39.31 | 38.54 |
  | context g0.9 t0.5 20k, e2 | 36.2 | 37.4 | 39.3 | 38.4 | 37.9 | 37.65 | 38.17 | 37.86 |
  | ada_ce 10k, e2 | 36.6 | 38.2 | 38.8 | 37.2 | 38.1 | 37.88 | 37.68 | 37.80 |
  | ada_ce 10k, w 0.05 | 37.0 | 38.2 | 38.3 | 38.5 | 37.0 | 37.83 | 37.76 | 37.80 |
  | `-orow-mv` 20k, w 0.6 | 37.6 | 37.4 | 37.5 | 38.5 | 36.2 | 37.48 | 37.34 | 37.42 |
  | g0.9 t0.5 10k, w 0.4 | 37.9 | 37.2 | 37.4 | 36.9 | 37.4 | 37.50 | 37.15 | 37.36 |
  | `-orow-mv` 10k, w 0.3 | 37.1 | 37.1 | 38.5 | 37.2 | 36.2 | 37.60 | 36.69 | 37.24 |
  | g0.9 t0.8 10k, w 0.2 | 37.6 | 34.9 | 37.3 | 35.2 | 35.6 | 36.59 | 35.41 | 36.12 |
  | hard ctrl 20k, e2 | 33.7 | 34.7 | 35.0 | 34.8 | 34.0 | 34.47 | 34.38 | 34.44 |

  - **Winner so far, by the rule: g1.0 t0.5 NELBO at 10k, w 0.45** (0.45 is also its weight calibrated on training
    rows, `decode_sweep.CALIBRATED`). Score on the two draws no selection used: **40.2**; over the five: 39.1.
  - Winner minus the others, paired per problem (seeds 4-5 | all five): ctrl +5.84 +- 0.97 | +4.64 +- 0.65; ada_ce e2
    +2.54 +- 0.94 | +1.27 +- 0.65; context g0.9 t0.5 20k +2.05 +- 0.95 | +1.21 +- 0.64; `-orow-mv` 20k
    +2.88 +- 0.94 | +1.65 +- 0.64; g0.9 t0.5 10k +3.07 +- 0.87 | +1.71 +- 0.56; its own w 0.5 +0.91 +- 0.63 |
    +0.53 +- 0.39.
  - Guesses: the winner is one of the four named plain arms: holds so far. Its score on seeds 4 and 5 between 35.5
    and 38 and below its seed-1 cell: both fail, it scored 41.2 and 39.2. At least 2 points above hard ctrl's best
    cell on those seeds: holds (+5.8).
  - Behind the winner the field is level: six cells between 37.2 and 37.9 over five draws (corrected Dec 4: first
    written as seven), ada_ce and the context
    run among them, all about 3 points above ctrl.
  - Observation, not tested: the four reference cells (not picked for a high seed-1 value) score 0.9 to 2.1 higher
    on seeds 2 to 5 than on seed 1 (mean +1.4). Every seed-1 eval starts from the same noise draw, so a seed is a
    draw shared by all cells; the tables of seed-1 cells may sit about a point low as a whole.
  - Not final: the cells of the three new context runs join by the rule when they exist.

### Amendment 3 and result, part 2 (03:25 EST Dec 4): the new context runs at 5k and 10k

State: g1.0 t0.5 context is at step ~17.6k (checkpoints 5k / 10k / 15k, never preempted), g1.0 t0.8 context at ~11.2k
(job 532755: preempted 4 times, each resumed from a last.ckpt at most 500 steps old), g0.9 t0.8 context at ~11.5k
(preempted twice; its 10k cells but e2 are running). One eval failed at start-up with the known InductorError
(Errno 39) and ran on resubmission.

- **Standard decode at T 1e-3 (e2), seed 1:**

  | context run | 5k | 10k | 20k | 30k |
  |---|---:|---:|---:|---:|
  | g0.9 t0.5 (earlier) | 33.5 | 35.6 | 36.2 | 34.1 |
  | g1.0 t1.0 (earlier) | 33.5 | 34.9 | 35.6 | 33.5 |
  | g0.9 t0.8 | 33.7 | 34.0 | | |
  | g1.0 t0.5 | 33.9 | 35.9 | | |
  | g1.0 t0.8 | 33.1 | 36.8 | | |
  | hard ctrl | 31.8 | 32.6 | 33.7 | 33.4 |

- **Weights at 10k** (control = the standard decode on an RTX A6000): g1.0 t0.5 35.0 control, 35.6 / 33.6 / 31.5 at
  w 0.1 / 0.2 / 0.4, e2p 27.0; g1.0 t0.8 36.6 control, 36.3 / 34.9 / 32.7, e2p 28.3. As for g0.9 t0.5 context, the
  accuracy falls from w 0.2 on: the standard decode is these runs' decode. T 1: w 0.2 in the last step is the best
  cell of both (18.3 and 17.2, against e1 15.4 and 15.4; e1p 16.5 and 14.3).
- **Guesses so far:** g1.0 t0.8 "10k between 33.5 and 36" (0.7): fails, 36.8; "its best checkpoint above 36.2"
  (0.25): holds. g1.0 t0.5 and g0.9 t0.8: open (35.9 and 34.0 at 10k). "No cell of the three above 37.9": holds so
  far.
- **Top six unchanged** (`best_config.py`, 522 cells): the largest new cell is g1.0 t0.8 context 10k e2, 36.8, the
  11th of the seed-1 list; the sixth is 37.1. Winner and score as in part 1 (38.31 over draws 1 to 3, 40.22 over
  draws 4 and 5).
- **Amendment 3, before its jobs.** The context reference of amendment 1 was "the best context-only cell on the
  unchanged sampler" (g0.9 t0.5 context 20k e2, 36.2 at seed 1). g1.0 t0.8 context 10k e2 is above it at seed 1
  (36.8), so it gets the four draws too (`decode_sweep.FINALISTS`): a reference outside the top-six rule, eligible
  like every five-draw cell. A later e2 cell of a new context run joins the same way only if its seed-1 accuracy is
  above that of every five-draw context cell (36.8 now).
  - Why: without it the final answer would compare the winner's five draws with one draw of the best context cell,
    and one draw is within 2 points of the winner.
  - Guess: its mean over the five draws is between 36.8 and 38.8 (0.75); its mean over draws 1 to 3 is below the
    winner's 38.31 (0.85). Basis: the four reference cells scored 0.9 to 2.1 higher on draws 2 to 5 than on draw 1.

### Amendment 4 and result, part 3 (05:15 EST Dec 4): two cells on the log-linear schedule enter the top six

- **The context reference of amendment 3 is complete:** g1.0 t0.8 context 10k e2 on draws 1 to 5: 36.8 / 36.2 / 38.4 /
  35.6 / 37.6; mean of 1 to 3 37.15, of 4 and 5 36.58, of all five 36.92. Both guesses hold (five-draw mean between
  36.8 and 38.8; below the winner's 38.31 on draws 1 to 3). The winner minus it: +3.6 +- 0.9 on draws 4 and 5,
  +2.2 +- 0.6 over the five.
- **New candidates** ("Added Dec 3 (3)", amendment of 04:24: the adaptive runs sampled on the plain log-linear
  schedule, cells `n-<name>`). Seed 1, standard decode at T 1e-3:

  | ada_ce, 10k | learned schedule (e2) | log-linear (n-e2) |
  |---|---:|---:|
  | g1.0 t0.5 | 22.7 | **38.5** |
  | g1.0 t1.0 | 36.6 | **38.4** |
  | g0.9 t0.5 | 32.4 | 35.6 |
  | g0.9 t0.8 | 34.9 | 35.0 |

  g1.0 t1.0 at 20k: 33.4 and 35.5; at 30k: 18.9 and 19.4.
- **By the rule** (a cell that enters the top six becomes a finalist then) the two cells above 38 are the first and
  second of the seed-1 list (559 cells; the earlier maximum was 38.0) and get the four draws, `s<k>-n-e2`, on RTX
  A6000 nodes (`decode_sweep.FINALISTS`). The ada_ce reference of the rule, the best cell of the ada_ce runs, is now
  one of them. Registered before the draws:
  - at least one of the two has a mean over draws 1 to 3 above 38.31 and becomes the winner (0.55);
  - the winner's score on draws 4 and 5, whichever cell wins, is 38 or more (0.7);
  - ada_ce g1.0 t1.0 10k on log-linear has a five-draw mean above the 37.80 of its learned-schedule cell (0.75).
- Split-half check on the 559 seed-1 cells: the cell chosen on one half scores 36.6 on the other (largest full-test
  cell 38.5).

### Amendment 5 and result, part 4 (07:21 EST Dec 4): the winner changes by the rule; a third log-linear cell enters

- **The eight draws of amendment 4 are complete** (jobs 549573 to 549578, 549586, 549588; RTX A6000 nodes). 10k,
  standard decode at T 1e-3, sampled on the plain log-linear schedule:

  | cell | draws 1 to 5 | 1-3 | 4-5 | all 5 |
  |---|---|---:|---:|---:|
  | ada_ce g1.0 t0.5 | 38.5 / 37.8 / 39.8 / 39.1 / 38.6 | 38.72 | 38.86 | 38.77 |
  | ada_ce g1.0 t1.0 | 38.4 / 38.1 / 37.9 / 38.7 / 38.1 | 38.13 | 38.40 | 38.24 |
  | g1.0 t0.5 NELBO, w 0.45 (the winner until now) | 38.0 / 38.0 / 39.0 / 41.2 / 39.2 | 38.31 | 40.22 | 39.08 |

- **By the rule the winner is now ada_ce g1.0 t0.5, 10k, standard decode at T 1e-3, sampled on the plain log-linear
  schedule:** the highest mean over draws 1 to 3 (38.72 against 38.31). **Its score, the mean of draws 4 and 5:
  38.86.**
  - **It is a tie with the earlier winner.** ada_ce minus NELBO w 0.45: -1.36 +- 0.92 on draws 4 and 5, -0.30 +-
    0.60 over the five draws. The NELBO cell has the higher five-draw mean (39.08 against 38.77) and the higher
    mean on draws 4 and 5 (40.22 against 38.86); ada_ce leads on draws 1 to 3, the draws the rule picks on, by 0.41.
    These draws do not separate the two cells.
  - The winner minus hard ctrl 20k: +4.47 +- 0.99 on draws 4 and 5, +4.34 +- 0.68 over the five. Minus ada_ce g1.0
    t1.0 10k on log-linear: +0.45 +- 0.82 and +0.53 +- 0.53. Minus the context cells: +0.68 +- 0.94 and +0.91 +-
    0.65 (g0.9 t0.5 20k), +2.27 +- 0.98 and +1.85 +- 0.63 (g1.0 t0.8 10k).
  - The same checkpoint sampled on its learned schedule: 22.7 (one draw). The winning config needs the plain
    schedule in the sampler: `python unsched.py <code dir> <checkpoint> <copy>`, then the sample script on the copy.
  - Guesses of amendment 4: all three hold (a log-linear cell has a mean above 38.31 on draws 1 to 3 and wins; the
    winner's score on draws 4 and 5 is 38 or more; ada_ce g1.0 t1.0 10k on log-linear is at 38.24 over five draws,
    above the 37.80 of its learned-schedule cell). The guess of 04:24 EST "the best config stays g1.0 t0.5 NELBO 10k
    at w 0.45 (0.7)" fails.
- **New candidate (seed 1):** ada_ce g1.0 t0.8 10k on log-linear, `n-e2` = 38.74 (511 of 1,319; 32.83 on its learned
  schedule), the first of the seed-1 list (604 cells). By the rule it is a finalist and gets the four draws
  (`decode_sweep.FINALISTS`, RTX A6000 nodes). Registered before the draws:
  - its mean over draws 1 to 3 is 38.72 or less, so the winner stays ada_ce g1.0 t0.5 (0.7: its first draw is the
    largest of 604 and falls back on a redraw);
  - its five-draw mean is between 37.8 and 39.0, level with the two other ada_ce g1.0 cells on log-linear (0.75);
  - whichever cell wins after these draws, its score on draws 4 and 5 is 38 or more (0.9).
- **A bad node, found here:** the context g1.0 t0.5 20k e2 failed three times on awang-compute-01 (jobs 549320,
  549460, 549687: "CUDA error: CUDA-capable device(s) is/are busy or unavailable" at the checkpoint load; 8 of 11
  one-GPU evals failed there between 04:49 and 05:21 EST), and `desa.MAX_FAILS` then stopped its retries for 6
  hours. The node is now in `desa.EXCLUDE` (failures on an excluded node do not count), so the next tick submits
  the cell again. Its RTX A6000 control (`x-T0.001`) is 37.0.

### Result of amendment 5, and amendment 6 (08:11 EST Dec 4): the winner stays; one more context reference

- **The four draws of ada_ce g1.0 t0.8 10k on log-linear are complete** (jobs 551727 to 551730, RTX A6000 nodes):
  38.7 / 38.4 / 38.6 / 39.2 / 37.7; mean of draws 1 to 3 38.56, of 4 and 5 38.44, of all five 38.51.
- **The winner stays ada_ce g1.0 t0.5, 10k, standard decode at T 1e-3, sampled on the plain log-linear schedule:
  38.72 on draws 1 to 3, score 38.86 on draws 4 and 5, 38.77 over the five.** All three guesses of amendment 5
  hold (38.56 is not above 38.72; the five-draw mean 38.51 is between 37.8 and 39.0; the winner's score is 38 or
  more).
- The cells at the top, five draws each (1-3 | 4-5 | all 5):

  | cell (hard set, 10k, T 1e-3) | 1-3 | 4-5 | all 5 | the winner minus it, all 5 |
  |---|---:|---:|---:|---:|
  | ada_ce g1.0 t0.5, log-linear, standard decode (the winner) | 38.72 | 38.86 | 38.77 | |
  | ada_ce g1.0 t0.8, log-linear, standard decode | 38.56 | 38.44 | 38.51 | +0.26 +- 0.51 |
  | ada_ce g1.0 t1.0, log-linear, standard decode | 38.13 | 38.40 | 38.24 | +0.53 +- 0.53 |
  | g1.0 t0.5 NELBO, w 0.45 | 38.31 | 40.22 | 39.08 | -0.30 +- 0.60 |
  | g1.0 t0.5 NELBO, w 0.5 | 38.03 | 39.31 | 38.54 | +0.23 +- 0.60 |

  These five cells are within one paired SE of the winner: the draws do not order them. The next cells are context
  g0.9 t0.5 20k (37.86, +0.91 +- 0.65) and ada_ce g1.0 t1.0 10k on its learned schedule (37.80, +0.97 +- 0.60);
  hard ctrl 20k is at 34.44 (+4.34 +- 0.68).
- Split-half check on the 614 seed-1 cells: the cell chosen on one half scores 36.8 on the other (largest full-test
  cell 38.7); the three ada_ce g1.0 cells on log-linear are the choice in 60 % of the halves.
- **The context g1.0 t0.5 20k e2 is in** (job 551782 on cdses-compute-01, after the node exclusion): 36.85 (486 of
  1,319); its RTX A6000 control 37.0; w 0.1 / 0.2 / 0.4 36.2 / 33.0 / 30.6; e2p 22.7.
- **Amendment 6, before its jobs.** By the sentence of amendment 3 ("a later e2 cell of a new context run joins
  only if its seed-1 accuracy is above that of every five-draw context cell") this cell joins: 486 right against
  485 (g1.0 t0.8 context 10k) and 478 (g0.9 t0.5 context 20k). The margin is one problem; the sentence is applied
  as written. It gets the four draws as a context reference (`decode_sweep.FINALISTS`).
  - Guesses: its five-draw mean is between 36.6 and 38.2 (0.8); its mean over draws 1 to 3 is below the winner's
    38.72 (0.93).
  - **Result (08:39 EST Dec 4; jobs 552117 to 552120):** 36.8 / 39.1 / 38.7 / 37.8 / 36.8; mean of draws 1 to 3
    38.24, of 4 and 5 37.30, of all five 37.86. Both guesses hold; the winner stays. The winner minus it: +1.55 +-
    0.97 on draws 4 and 5, +0.91 +- 0.65 over the five. The two best context cells (g0.9 t0.5 20k, g1.0 t0.5 20k)
    are both at 37.86 over five draws, 3.4 points above hard ctrl 20k (34.44) on the unchanged sampler.

### Amendment 7 and result, part 5 (11:35 EST Dec 4): the context runs at 20k and 30k; a context cell enters the top six

State: g1.0 t0.5 context has finished (30k checkpoint); g1.0 t0.8 context is at step ~26.6k, g0.9 t0.8 context at
~22.8k.

- **Standard decode at T 1e-3 (e2), seed 1:**

  | context run | 5k | 10k | 20k | 30k |
  |---|---:|---:|---:|---:|
  | g0.9 t0.5 (earlier) | 33.5 | 35.6 | 36.2 | 34.1 |
  | g1.0 t1.0 (earlier) | 33.5 | 34.9 | 35.6 | 33.5 |
  | g0.9 t0.8 | 33.7 | 34.0 | 37.4 | |
  | g1.0 t0.5 | 33.9 | 35.9 | 36.8 | 35.0 |
  | g1.0 t0.8 | 33.1 | 36.8 | 37.8 | |
  | hard ctrl | 31.8 | 32.6 | 33.7 | 33.4 |

- **Weights** (control = the standard decode on an RTX A6000 | w 0.1 | w 0.2 | w 0.4 | e2p):
  g1.0 t0.8 20k 37.9 | 38.2 | 35.5 | 31.4 | 23.3; g0.9 t0.8 20k 37.2 | 36.0 | running | 32.0 | 26.5; g1.0 t0.5 30k
  35.1 | 32.9 | running | 27.8 | 18.9. T 1 (e1 | last-step weight 0.2 | 0.5 | 0.8 | e1p): g1.0 t0.8 20k 13.6 | 15.9
  | 13.7 | 11.5 | 10.8; g0.9 t0.8 20k 14.6 | 16.2 | 14.6 | 12.2 | 11.4; g1.0 t0.5 30k 16.5 | 18.0 | 15.1 | 11.4 |
  10.5.
- **Guesses of the design (new context runs, e2 at seed 1):**
  - g1.0 t0.5 "its best checkpoint is below g0.9 t0.5 context's best (0.7)": fails at seed 1 (36.8 at 20k against
    36.2). Over five draws the two 20k cells are equal (37.86 both).
  - g1.0 t0.8 "its best checkpoint is above 36.2 (0.25)": holds (37.8 at 20k; its 30k is open).
  - g0.9 t0.8 "its best checkpoint is within 2 points of 36.2 (0.7)" and "above 36.2 (0.35)": both hold so far
    (37.4 at 20k; its 30k is open).
  - "None of the three has a cell above 37.9 (0.85)": fails. g1.0 t0.8 context 20k at w 0.1 has 38.2 (504 of
    1,319).
- **Amendment 7, before its jobs.** Two cells of g1.0 t0.8 context at 20k get the four draws
  (`decode_sweep.FINALISTS`):
  - w 0.1 (504 right, 38.21): the 4th of the 682 seed-1 cells, so a finalist by rule 2 (`best_config.py`: the
    other five of the top six have their draws).
  - the standard decode e2 (499 right, 37.83; written 08:41): by the sentence of amendment 3 it joins as a context
    reference, 499 against 486 (the best five-draw context cell at seed 1).
  - g0.9 t0.8 context 20k e2 (493 right, 37.38; written 10:13) does not join: the sentence is applied in the order
    in which the cells arrived, and 493 is below 499. It is the 11th of the seed-1 list.
  - Guesses: neither cell has a mean over draws 1 to 3 above the winner's 38.72 (0.88). Both five-draw means are
    between 36.9 and 38.6 (0.7). w 0.1 minus the standard decode, paired over the five draws, is within +- 0.8
    (0.7). Basis: the two five-draw context cells at 20k are at 37.86; at seed 1 w 0.1 minus e2 is +0.7, -0.6, -1.4
    and +0.4 on the four context runs at 20k.
  - **Result (12:41 EST Dec 4).** Draw jobs: w 0.1 seeds 2 to 5 = 555065 (thickstun-compute-01), 555066
    (genai-large-01), 555067 (dean-compute-02), 555084 (rush-compute-02); e2 seeds 2 to 5 = 555088
    (thickstun-compute-01), 555089 (dean-compute-02), 555090 and 555092 (cdses-compute-01).

    | g1.0 t0.8 context, 20k | draws 1 to 5 | 1-3 | 4-5 | all 5 |
    |---|---|---:|---:|---:|
    | standard decode (e2) | 37.8 / 38.5 / 38.9 / 38.0 / 38.9 | 38.41 | 38.44 | 38.42 |
    | w 0.1 | 38.2 / 38.2 / 38.4 / 39.0 / 36.9 | 38.26 | 37.98 | 38.15 |

    - All three guesses hold: neither mean over draws 1 to 3 is above 38.72; both five-draw means are between 36.9
      and 38.6; w 0.1 minus the standard decode is -0.27 +- 0.45 over the five draws (the +0.4 of seed 1 was noise).
    - **The winner stays** ada_ce g1.0 t0.5 10k on log-linear (38.72 | 38.86 | 38.77). The winner minus this run's
      standard decode: +0.42 +- 0.98 on draws 4 and 5, +0.35 +- 0.66 over the five. So this cell is inside the tie
      at the top, and it is the only one there that samples with the unchanged sample script (standard decode, no
      evidence weight, no schedule switch). Its training needs the context option, which is in `bssc_code_ctx` and
      not in the repo.
    - Context g1.0 t0.8 20k e2 minus other cells, paired over the five draws: hard ctrl 20k +3.99 +- 0.65; its own
      10k +1.50 +- 0.63; context g0.9 t0.5 20k +0.56 +- 0.58; context g1.0 t0.5 20k +0.56 +- 0.60; g1.0 t0.5 NELBO
      10k w 0.45 -0.65 +- 0.65.
    - The seed-1 list (692 cells at 12:43) has no new cell in its top six; the six all have five draws. The rest of
      the 20k / 30k context cells: g0.9 t0.8 20k w 0.2 35.3; g1.0 t0.5 30k w 0.2 30.7.
    - **Under the other answer to open question 2** (the adaptive rows must sample on the learned schedule, so
      the `n-` cells are no candidates): the top six of the seed-1 list without `n-` cells are context g1.0 t0.8
      20k w 0.1 (38.2), g1.0 t0.5 NELBO 10k w 0.45 (38.0), g0.9 t0.5 NELBO 10k w 0.4 (37.9), context g1.0 t0.8 20k
      e2 (37.8), g0.9 t0.8 NELBO 10k w 0.2 (37.6) and `-orow-mv` 20k w 0.6 (37.6); all have five draws. The highest
      mean over draws 1 to 3 among them is context g1.0 t0.8 20k e2 (38.41; NELBO w 0.45: 38.31), so the rule's
      winner would be that cell, score 38.44. Before this result that conditional winner was the NELBO config
      (score 40.22). The two differ by 0.10 on draws 1 to 3 and by -0.65 +- 0.65 over the five (context minus
      NELBO): the draws do not order them either.

## Added Dec 3 (3): ada_ce and ada_elbo at four more arms, run from the repo's staged code (user, 20:20 EST)

Written 20:56 EST Dec 3, before any job below.

- **Request.** The user added a section to `RESULTS_human.md`, "DUO Variance Reduction `adaptive-log-linear` and
  CE/ELBO loss Sweep" (ada_ce: adaptive log-linear noise, cross entropy; ada_elbo: adaptive log-linear noise, ELBO),
  with rows g0.9 t0.5, g0.9 t0.8, g1.0 t0.5, g1.0 t0.8 (and ada_ce g1.0 t1.0) at 10k / 20k / 30k, and to the goal:
  "Also, train ada_ce and ada_elbo models in [that section]. Skip if the training loss got NaN or Inf during
  training". Then (20:20): can the staged changes of the dev2 repo finish these training jobs?
- **What the staged changes can do** (index exported with `git checkout-index --prefix`, the repo untouched; scratchpad
  `staged_check`; jobs 535060 / 535311 / 535345):
  - Staged python and configs are `bssc_code_ada2`'s byte for byte (109 files), but for `trainer/trainer_base.py`,
    which has 49 more lines: two unused stubs (`q_xt_self_corr`, `nll_ada_ce_self_corr_loss`).
  - Tests on a GPU node against that python: the staged tests pass (19), the repo's unstaged ada_ce tests pass (20).
  - 8-step trainings from it, with the launch scripts that ran the earlier jobs and refits forced from step 2: ada_ce
    g1.0 t1.0 and the NELBO on the adaptive schedule both train, fit the schedule (monotone, finite), save and
    resume; an eval samples on the learned schedule.
  - Not staged: `scripts/{train,sample}/tinygsm/duo.sh` (the staged ones read no knob: no loss type, no fine-tune
    path, no self-correction), `tests/test_ada_ce.py`, `tests/test_self_correction_models.py`. In no repo file:
    `ADAPTIVE` (ada_elbo), `CKPT_EVERY`, `WANDB_PROJECT`; they are in `bssc_code_ada`'s two scripts.
- **Code of the new runs:** `sfm_home/bssc_code_staged` = the staged tree of 20:22 EST Dec 3 (python and configs as
  staged) + `bssc_code_ada`'s two launch scripts with the working tree's `SELF_CORRECTION_FIT_SCHEDULE` knob + the
  repo's two unstaged test files. So the jobs run the staged python.
- **Runs** (`desa.STAGED`, trained like `RETRAIN`: hard set, from the release, seed 1, LR 1e-4, 30k steps, 5k
  checkpoints, wandb online): `d-hard_m-duo_a-adace-sc-g<g>-t<t>` (`LOSS_TYPE=ada_ce`) and
  `d-hard_m-duo_a-adaelbo-sc-g<g>-t<t>` (`LOSS_TYPE=elbo ADAPTIVE=True`) for (g, t) in (0.9, 0.5), (0.9, 0.8),
  (1.0, 0.5), (1.0, 0.8). The adaptive settings of the earlier runs: refit every 50 steps, buffer 25,600, EMA 0.9,
  uniform mix 1e-3, warm-up 1,000; `self_correction_fit_schedule` True (the default: every row's (t, loss) pair
  enters the fit, as in ada_ce g1.0 t1.0 and the first g0.9 t0.2 run).
- **Skip rule (user):** a run whose training meets a NaN / Inf loss is not resubmitted (`desa.diverged`: the refit's
  "Input y contains NaN / infinity" in its newest training log). Its checkpoints saved before that are still
  evaluated; its later rows say "skipped".
- **Evals:** the tick's e1 / e2 on the learned schedule at 5k / 10k / 20k / 30k. `decode_sweep.py` (ctx / last copy
  with ADAPTIVE=True, RTX A6000) at 10k / 20k / 30k: e1p, e2p; `p-W` 0.2 / 0.4 (ada_ce, as its g1.0 t1.0 run) or
  0.4 / 0.6 / 0.8 (ada_elbo, a NELBO run); `l-W` 0.5 at T 1. The best-config rule of "Added Dec 3 (2)" applies: a
  cell that enters the top six gets the four extra draws.
- **What is not well defined here, known before the runs:**
  - At g1.0 with tau < 1 no row has a clock below 1 - tau, so the schedule's fit there is the spline's extrapolation,
    and the sampler's steps below that clock follow it.
  - At g0.9 the self-correction rows (clock above 1 - tau) and the data rows (every clock) have different losses at
    one clock, so the fitted profile has a step at 1 - tau (the g0.9 t0.2 run: 65 % of the clock went to one narrow
    alpha band). `-fitdata` is not run for the new arms (not asked).
  - `AdaptiveSchedule._refit` does not compose (ada_ce section); not changed.
  - The NELBO on this schedule diverged at g1.0 t1.0 (~3.5k steps, "Added Dec 1").
- **Guesses:**
  - ada_elbo: at least one of the four runs meets a NaN / Inf loss before 30k (0.8); at least one reaches its 10k
    checkpoint (0.75). By run, P(NaN / Inf before 30k): g1.0 t0.8 0.6, g1.0 t0.5 0.5, g0.9 t0.8 0.45, g0.9 t0.5 0.4
    (the rows of tau < 1 lack the clean end, where the plain row's 1 / t terms are largest).
  - ada_ce: none of the four meets a NaN (0.85). At least one has a 10k e2 of 34 or more (0.6). At 30k each is below
    hard ctrl's e2 33.4 (0.7 each; the three earlier ada_ce runs all were).
  - No cell of the eight runs enters the top six of seed-1 cells (37.1 now) (0.8), and the best config stays g1.0
    t0.5 NELBO 10k at w 0.45 (0.75).

### Result, part 1 (22:02 EST Dec 3): all eight runs started; ada_elbo g0.9 t0.8 is skipped

- All eight jobs (535362 to 535369) were running by 21:25 EST. Optimizer step = progress-bar count / 4
  (`accumulate_grad_batches` 4); speeds 0.38 to 0.52 steps / s, so 30k steps take 16 to 22 hours.
- **ada_elbo g0.9 t0.8 (job 535367): NaN, skipped.** The model output is NaN from optimizer step 1,053 on. Pairs are
  recorded from step 1,000 (adaptive warm-up) and the buffer (25,600 = 50 steps) is full at step 1,049, so the
  schedule's first refit is at step 1,050: the NaN came three steps after it. The refit at step 1,100 then raised
  "Input y contains NaN" and the job ended. No checkpoint was saved (the first is at 5k), so all its rows say
  "skipped" and nothing of it is evaluated. `desa.diverged` keeps the tick from resubmitting it.
  - Timing only: I did not look at the fitted schedule of that refit. The earlier NaN (ada_elbo g1.0 t1.0, job 416799)
    came at step ~3,485, long after its first refit.
  - The other three ada_elbo runs are past their first refits without a NaN (steps ~2,030 / 1,320 / 1,260 at 22:00).
  - Logged training loss (wandb history, mean / std over the rows of a batch, every 100 steps; read 22:10 EST with
    `scratchpad/ctx/human/wandb_hist.py`):

    | run | step 1,000 | step 1,100 | later |
    |---|---|---|---|
    | ada_elbo g0.9 t0.8 | 1.47 / 1.75 | NaN | (ended) |
    | ada_elbo g0.9 t0.5 | 1.11 / 0.99 | 4.59 / 26.61 | 0.05 / 0.35 at 1,500; 1.46 / 3.26 at 2,200 |
    | ada_elbo g1.0 t0.5 | 1.24 / 0.95 | 1.05 / 2.24 | 0.05 / 0.09 at 1,400 |
    | ada_elbo g1.0 t0.8 | 1.54 / 1.74 | 8.75 / 30.67 | 1.40 / 6.14 at 1,300 |
    | ada_ce g0.9 t0.5 | 0.85 / 0.64 | 0.83 / 0.60 | 0.75 / 0.55 at 1,700 |
    | ada_ce g1.0 t0.5 | 0.90 / 0.61 | 0.91 / 0.58 | 0.82 / 0.56 at 1,800 |

    So in every ada_elbo run the NELBO's spread over rows jumps when the schedule is first refitted (steps 1,050 to
    1,100), and in the runs that survive the mean then swings between 0.05 and 1.5. The CE of the ada_ce runs does
    not move at the refit. Observation only: which part of the fitted schedule makes the NELBO jump was not looked
    at, and what it does to accuracy is what the evals will show.
- Guesses so far: "at least one ada_elbo run meets a NaN / Inf before 30k" (0.8) holds; g0.9 t0.8 was the run I gave
  0.45, the second lowest of the four.

### Result, part 2 (03:25 EST Dec 4): the 5k cells

- State: ada_ce g0.9 t0.8 saved its 10k checkpoint at 03:17; ada_ce g0.9 t0.5 and g1.0 t0.5 are at ~9.8k and ~9.9k;
  ada_elbo g1.0 t0.8 at ~8.5k, g1.0 t0.5 at ~7.3k. Two jobs wait in the queue after a preemption: ada_ce g1.0 t0.8
  (at ~6.6k since 01:02, preempted twice) and ada_elbo g0.9 t0.5 (at ~8.8k since 01:23); Slurm expects both to
  start about 05:30. No further NaN.
- **5k, GSM8K test, sampled on each run's learned schedule** (e1 = T 1, e2 = T 1e-3):

  | run | e1 | e2 |
  |---|---:|---:|
  | ada_ce g0.9 t0.5 | 14.8 | 33.0 |
  | ada_ce g0.9 t0.8 | 13.4 | 33.1 |
  | ada_ce g1.0 t0.5 | 2.7 | 14.9 |
  | ada_ce g1.0 t0.8 | 3.7 | 19.5 |
  | ada_elbo g0.9 t0.5 | 9.8 | 29.0 |
  | ada_elbo g1.0 t0.5 | 4.4 | 15.8 |
  | ada_elbo g1.0 t0.8 | 3.0 | 14.3 |
  | ada_ce g1.0 t1.0 (earlier) | 13.3 | 34.0 |
  | hard ctrl | 14.1 | 31.8 |
  | release (step 0) | 16.0 | 32.4 |

  - The two g0.9 ada_ce runs are at the level of ctrl and of ada_ce g1.0 t1.0. Every g1.0 run with tau < 1 is at
    14 to 20 already at 5k, with the CE as with the NELBO, where ada_ce g1.0 t1.0 was at 34.0.
  - This is the case named before the runs: at g1.0 with tau < 1 no training row has a clock below 1 - tau, so
    the schedule's fit there is an extrapolation and the sampler's steps there follow it; the model also gets no
    row there. Which of the two lowers the accuracy was not tested (an eval of these checkpoints on the plain
    log-linear schedule would separate them; not run, not asked).
  - ada_elbo g0.9 t0.5 is 3 to 4 points below ctrl at 5k (29.0 against 31.8).
- Guesses so far: "at least one ada_elbo run meets a NaN / Inf" holds (part 1); "no ada_ce run meets a NaN" holds so
  far; the others need the 10k and 30k checkpoints.
- **Check registered 03:28 EST Dec 4, before its job** (one CPU job, no model run: `scratchpad/ada_sched_detail.py`
  reads the schedule and the recorded (t, loss) buffer stored in the 5k checkpoints of the seven runs, in the 10k of
  ada_ce g0.9 t0.8 and in the 5k of ada_ce g1.0 t1.0): what the learned schedule of the low g1.0 runs looks like.
  - Guess: in each g1.0 run with tau < 1, fewer than 10 of the 181 points of a 180-step sampler's clock have alpha
    above 0.5 (0.6), so the sampler crosses the clean half in a few steps; in the g0.9 runs and in ada_ce g1.0 t1.0
    every alpha band of width 0.1 holds at least 5 of the 181 points (0.6).
  - This describes the schedule. It does not show which of the two, the schedule or the missing rows, lowers the
    accuracy.
  - **Result (job 546663, 03:29 EST Dec 4; log `scratchpad/ctx/human/sched5k_546663.log`).** The learned schedule
    of each 5k checkpoint, and where the 181 points of a 180-step sampler's clock fall (log-linear: 36 | 91 | 54):

    | run, 5k | alpha at clock 0.05 / 0.25 / 0.5 / 0.75 / 0.95 | points at alpha < 0.2 | 0.2 to 0.7 | > 0.7 | e2 |
    |---|---|---:|---:|---:|---:|
    | ada_ce g1.0 t1.0 (earlier) | 0.975 / 0.775 / 0.386 / 0.101 / 0.029 | 66 | 61 | 54 | 34.0 |
    | ada_ce g0.9 t0.5 | 0.705 / 0.553 / 0.526 / 0.494 / 0.050 | 18 | 153 | 10 | 33.0 |
    | ada_ce g0.9 t0.8 | 0.927 / 0.829 / 0.809 / 0.772 / 0.056 | 22 | 16 | 143 | 33.1 |
    | ada_elbo g0.9 t0.5 | 0.646 / 0.507 / 0.421 / 0.247 / 0.064 | 40 | 135 | 6 | 29.0 |
    | ada_ce g1.0 t0.5 | 0.672 / 0.527 / 0.429 / 0.318 / 0.259 | 1 | 179 | 1 | 14.9 |
    | ada_ce g1.0 t0.8 | 0.896 / 0.768 / 0.603 / 0.530 / 0.456 | 2 | 119 | 60 | 19.5 |
    | ada_elbo g1.0 t0.5 | 0.476 / 0.422 / 0.355 / 0.312 / 0.192 | 12 | 168 | 1 | 15.8 |
    | ada_elbo g1.0 t0.8 | 0.901 / 0.873 / 0.784 / 0.633 / 0.215 | 7 | 55 | 119 | 14.3 |

    - In the g1.0 runs with tau < 1 the recorded pairs cover only the clock above 1 - tau (none below, by
      construction), and the fitted schedule jumps at both ends of that range: ada_ce g1.0 t0.5 goes from alpha 1.0
      to 0.67 within the first 5 % of the clock and from 0.26 to 0 within the last 5 %. A 180-step sampler on it
      crosses alpha 0 to 0.2 in one step and alpha 0.7 to 1 in one step. ada_ce g1.0 t0.8 has 2 points below alpha
      0.2 (6 below 0.4); ada_elbo g1.0 t0.5 has 1 above 0.7 (6 above 0.5); ada_elbo g1.0 t0.8 has 7 below 0.2.
    - The training rows move with it: at g1.0 t0.5 (ada_ce) the rows of clock 0.5 to 0.95 sit at alpha 0.43 to
      0.26 and the last 5 % of the clock holds everything below 0.26; at g1.0 t0.8 the rows of clock 0.2 to 0.95
      sit at alpha 0.80 to 0.46.
    - The g0.9 runs have the step at 1 - tau that was expected (105 of 181 points at alpha 0.5 to 0.6 for ada_ce
      g0.9 t0.5; 97 at 0.8 to 0.9 for g0.9 t0.8) but keep 18 to 40 points below alpha 0.2.
    - Guesses: "fewer than 10 points above alpha 0.5 in each g1.0 run with tau < 1" fails: it holds only for
      ada_elbo g1.0 t0.5 (6); the starved range is the noisy end in three of the four runs. "Every band of width
      0.1 holds at least 5 points in the g0.9 runs and in ada_ce g1.0 t1.0" fails for the three g0.9 runs (bands
      with 1 to 4 points) and holds for ada_ce g1.0 t1.0 (11 or more).
- **Eval registered 03:33 EST Dec 4, before its jobs: the same 5k weights sampled on the plain log-linear
  schedule.** It separates the sampler's schedule from the weights, for the best-config question (g1.0 t0.5 is the
  winning arm with the plain NELBO).
  - How: a copy of the checkpoint with `noise.has_schedule` set to False (`scratchpad/ctx/human/unsched.py`, made
    inside the job, deleted with its TMPDIR): `AdaptiveSchedule.alpha_t` then returns its base schedule. The eval
    command is the tick's e2 (`LOSS_TYPE=ada_ce`, T 1e-3, greedy last step, 180 steps, seed 1, `bssc_code_staged`).
    The network's time input is -log alpha_t, so it sees the same noise levels on either schedule.
  - Checkpoints: ada_ce g1.0 t0.5 5k (14.9 on its schedule), ada_ce g1.0 t0.8 5k (19.5), and as a control ada_ce
    g0.9 t0.5 5k (33.0). Results stay in the scratchpad (`ctx/human/loglin/`): the user's tables hold the evals on
    the learned schedule.
  - Guesses: ada_ce g1.0 t0.5 reaches 25 or more (0.5); ada_ce g1.0 t0.8 reaches 25 or more (0.55); the control is
    within 2 points of 33.0 (0.6).
  - **Result (jobs 547198 / 547199 / 547201, 04:19 EST Dec 4): the sampler's schedule lowers the accuracy, not the
    weights.**

    | 5k weights, e2 | on the learned schedule | on log-linear |
    |---|---:|---:|
    | ada_ce g1.0 t0.5 | 14.9 | 34.5 |
    | ada_ce g1.0 t0.8 | 19.5 | 34.9 |
    | ada_ce g0.9 t0.5 (control) | 33.0 | 35.0 |

    - On log-linear the two g1.0 runs are at the level of ada_ce g1.0 t1.0's 5k (34.0) and above hard ctrl's (31.8).
    - Guesses: both "25 or more" hold. "The control within 2 points of 33.0" fails by one problem (462 against 435
      right, +2.05).
    - One draw each, on an RTX 6000 Ada (g1.0 t0.5) and RTX A6000s: the control's +2 is within what a draw and a
      GPU type move, the +15 and +20 are not.
    - So the cells of the g1.0 adaptive rows that sample on the learned schedule measure that schedule's ends.
- **Amendment (04:24 EST Dec 4), before its jobs: cells on the plain log-linear schedule, `n-<name>`.** The decode
  of `<name>`, sampled from a copy of the checkpoint with `noise.has_schedule` False that the job makes
  (`unsched.py`, now in the experiment folder). They are decode cells of their runs, so they are candidates of the
  best-config rule like any other cell (`best_config.NAME`).
  - ada_ce, the four new arms and the earlier g1.0 t1.0, at 10k / 20k / 30k: `n-e2` (15 evals).
  - ada_elbo, three arms, at 10k / 20k / 30k: `n-e2`, `n-p-W0.4`, `n-p-W0.6`, `n-p-W0.8`, `n-e2p` (45 evals). A
    NELBO run needs the evidence weight (the plain NELBO arms: best weight 0.4 to 0.6 at 10k).
  - RTX A6000 nodes, like the other decode cells of the adaptive runs.
  - The cells on the learned schedule stay as registered. The user's rows were specified with the scripts' sampler,
    and which sampler fills them is the user's choice (asked); the `n-` cells go into the notes under the tables.
  - Guesses: at 10k every ada_ce `n-e2` is 33 or more (0.75), the best of the five is 36 or more (0.6), and at
    least one enters the top six, 37.1 or more (0.3). ada_ce g1.0 t1.0 10k `n-e2` is within 1.5 points of its 36.6
    (0.7: its learned schedule is smooth). Each ada_elbo run has an `n-` cell at 10k above its best
    learned-schedule cell (0.8); the best ada_elbo `n-` cell at 10k is 34 or more (0.5). The best config stays g1.0
    t0.5 NELBO 10k at w 0.45 (0.7).

### Result, part 3 (07:24 EST Dec 4): the 10k cells on both schedules

Seed 1, 180 steps. e2 / w / e2p at T 1e-3 on the run's learned schedule; `n-` on the plain log-linear schedule.

| ada_ce, 10k | e1 | e2 (w 0) | w 0.2 | w 0.4 | e2p (w 1) | n-e2 |
|---|---:|---:|---:|---:|---:|---:|
| g0.9 t0.5 | 15.9 | 32.4 | 32.3 | 29.9 | 26.0 | 35.6 |
| g0.9 t0.8 | 15.4 | 34.9 | 33.3 | 30.4 | 25.5 | 35.0 |
| g1.0 t0.5 | 3.7 | 22.7 | 24.7 | 22.1 | 7.5 | **38.5** |
| g1.0 t0.8 | 9.7 | 32.8 | 32.3 | 27.7 | 17.5 | **38.7** |
| g1.0 t1.0 (the earlier run) | 15.5 | 36.6 | 36.2 | 32.2 | 24.0 | **38.4** |
| hard ctrl | 14.7 | 32.6 | 31.8 | 31.2 | 27.8 | |

| ada_elbo, 10k | schedule | w 0 | w 0.4 | w 0.6 | w 0.8 | w 1 |
|---|---|---:|---:|---:|---:|---:|
| g0.9 t0.5 | learned | 18.3 | **33.1** | 32.4 | 30.9 | 28.6 |
| g0.9 t0.5 | log-linear | 24.3 | **34.6** | 31.1 | 30.0 | 28.0 |
| g1.0 t0.8 | learned | 1.1 | 20.8 | **23.9** | 23.9 | 20.5 |
| g1.0 t0.8 | log-linear | 0.5 | 30.3 | **32.0** | 31.5 | 28.0 |
| g1.0 t0.5 | learned | 0.9 | running | running | running | running |

- At T 1 on the learned schedule (e1 | last-step weight 0.5 | e1p): ada_elbo g0.9 t0.5 9.3 | 15.2 | 15.0; g1.0 t0.8
  0.8 | 8.3 | 8.8; g1.0 t0.5 0.5 | 5.8 | running.
- **ada_ce on log-linear:** the three g1.0 runs are level at 10k (38.4 to 38.7) whatever tau is; the two g0.9 runs
  are about 3 points lower (35.0, 35.6). On the learned schedule the g1.0 runs with tau < 1 lose 5.9 (t0.8) and 15.8
  (t0.5) points at 10k, g1.0 t1.0 loses 1.8, the g0.9 runs 0.1 and 3.2.
- **ada_elbo:** at its best weight on log-linear a run is 3.3 (g0.9 t0.5) and 4.0 (g1.0 t0.8) points below the plain
  NELBO run of the same arm at 10k (37.9 at w 0.4; 36.0 at w 0.6). The best weight is the plain run's (0.4, 0.6).
  One draw per cell and one training seed per run.
- Guesses of the design:
  - "ada_ce: none of the four meets a NaN (0.85)": holds so far (all four are past 15k).
  - "At least one has a 10k e2 of 34 or more (0.6)": holds (g0.9 t0.8, 34.9).
  - "No cell of the eight runs enters the top six of seed-1 cells (0.8)": fails. No cell on the learned schedule
    does (best 34.9); two `n-e2` cells of the new runs do (38.7, 38.5).
  - "The best config stays g1.0 t0.5 NELBO 10k at w 0.45 (0.75)": fails by the rule ("Added Dec 3 (2)", amendment
    5); the two cells are a tie (-0.3 +- 0.6 over five draws).
  - "ada_elbo: at least one reaches its 10k checkpoint (0.75)": holds (the three runs that did not diverge).
- Guesses of the amendment of 04:24:
  - "at 10k every ada_ce `n-e2` is 33 or more (0.75)": holds (35.0 to 38.7);
  - "the best of the five is 36 or more (0.6)": holds (38.7);
  - "at least one enters the top six (0.3)": holds (three);
  - "ada_ce g1.0 t1.0 10k `n-e2` is within 1.5 points of its 36.6 (0.7)": fails (38.4, +1.8);
  - "each ada_elbo run has an `n-` cell at 10k above its best learned-schedule cell (0.8)": holds for the two runs
    with cells (34.6 against 33.1; 32.0 against 23.9); g1.0 t0.5 is running;
  - "the best ada_elbo `n-` cell at 10k is 34 or more (0.5)": holds (34.6);
  - "the best config stays g1.0 t0.5 NELBO 10k at w 0.45 (0.7)": fails by the rule, as above.

### Result, part 4 (12:46 EST Dec 4): the 20k cells; ada_elbo g1.0 t0.5 at 10k

Seed 1, 180 steps, as part 3. The last column repeats the 10k `n-e2` of part 3.

| ada_ce, 20k | e1 | e2 (w 0) | w 0.2 | w 0.4 | e2p (w 1) | n-e2 | n-e2 at 10k |
|---|---:|---:|---:|---:|---:|---:|---:|
| g0.9 t0.5 | 18.5 | 34.7 | 30.6 | 29.0 | 19.0 | 36.4 | 35.6 |
| g0.9 t0.8 | 18.0 | 33.8 | 29.8 | 26.6 | 15.8 | 35.0 | 35.0 |
| g1.0 t0.5 | 8.5 | 15.5 | 12.6 | 9.9 | 4.7 | 28.9 | 38.5 |
| g1.0 t0.8 | 12.9 | 26.6 | 21.5 | 16.4 | 5.8 | 33.2 | 38.7 |
| g1.0 t1.0 (the earlier run) | 16.3 | 33.4 | 25.4 | 19.6 | 9.6 | 35.5 | 38.4 |
| hard ctrl | 14.3 | 33.7 | 31.9 | 30.1 | 27.1 | | |

| ada_elbo | schedule | w 0 | w 0.4 | w 0.6 | w 0.8 | w 1 |
|---|---|---:|---:|---:|---:|---:|
| g1.0 t0.5, 10k | learned | 0.9 | 17.1 | 22.7 | **23.7** | 22.2 |
| g1.0 t0.5, 10k | log-linear | 0.8 | 28.6 | **33.4** | 30.0 | 26.6 |
| g0.9 t0.5, 20k | learned | 4.0 | 24.3 | 24.3 | **27.1** | 23.7 |
| g0.9 t0.5, 20k | log-linear | 6.3 | 26.5 | **28.7** | 28.0 | 23.9 |
| g1.0 t0.8, 20k | learned | 0.0 | queued | queued | queued | queued |

- At T 1 on the learned schedule (e1 | last-step weight 0.5 | e1p): ada_ce 20k g0.9 t0.5 18.5 | 16.1 | 13.3; g0.9
  t0.8 18.0 | 13.9 | 10.8; g1.0 t0.5 8.5 | 5.4 | 3.0; g1.0 t0.8 12.9 | 6.7 | 3.2. ada_elbo g1.0 t0.5 10k 0.5 | 5.8 |
  6.8; g0.9 t0.5 20k 4.4 | 13.4 | 13.3; g1.0 t0.8 20k e1 0.0.
- **ada_ce at 20k on log-linear:** the three g1.0 runs fall from their 10k (t0.5 -9.6, t0.8 -5.5, t1.0 -2.9); the
  two g0.9 runs hold (+0.8, 0.0). No 20k cell is near the 10k winner: the best is g0.9 t0.5 at 36.4. The learned
  schedule costs 13.4 (g1.0 t0.5) and 6.6 (g1.0 t0.8) points at 20k, 2.1 on g1.0 t1.0, 1.7 and 1.1 on the g0.9
  runs.
- **ada_elbo:** g1.0 t0.5 at 10k on log-linear is 3.9 points below the plain NELBO run of the same arm at the same
  three weights (33.4 against 37.3 at w 0.4). g0.9 t0.5 at 20k is below its own 10k (28.7 against 34.6, best weight
  on log-linear) and 6.6 below the plain run at 20k (35.3 at w 0.6). The plain g1.0 runs at 20k have 33.4 (t0.5, w
  0.8) and 27.6 (t0.8, w 1).
- Guesses:
  - "each ada_elbo run has an `n-` cell at 10k above its best learned-schedule cell (0.8)": holds for all three
    (g1.0 t0.5: 33.4 against 23.7).
  - "ada_ce: none of the four meets a NaN (0.85)": holds so far (the four are at 24.1k to 28.6k at 12:45).
  - ada_elbo NaN / Inf: g0.9 t0.8 diverged at step 1,053 (part 1); the other three are at 24.2k (g0.9 t0.5), 21.3k
    (g1.0 t0.8) and 18.7k (g1.0 t0.5) without one. Scored at 30k.
- Two trainings failed at start-up on awang-compute-01 after a preemption (CUDA "busy or unavailable"): ada_ce g1.0
  t0.8 (job 535365, 11:17 to 11:19) and ada_ce g0.9 t0.8 (job 535363, 11:31 to 11:32). They were submitted before
  that node joined `desa.EXCLUDE`, and a requeued job keeps its old exclusion list. The tick resubmitted them (554892 on
  yosemite, 555391 on jjs533-compute-02) and they resumed from `last.ckpt`. For the seven older jobs a loop (scratchpad `fix_exclude.sh`) adds the node to the exclusion list while a requeued job is
  pending (`scontrol update ... ExcNodeList`; a running job refuses the change). It did so for 535366 (ada_elbo
  g0.9 t0.5, preempted 11:42, running on acadia since 12:10).

## Added Dec 4: the user's new definition lines for ada_elbo and ada_elbo_linear (found 03:08 EST Dec 4)

No job and no code change here: a question to the user.

- **What changed in `RESULTS_human.md`** between 22:00 EST Dec 3 (my last read of the old lines) and 03:08 EST Dec 4;
  no message came with it. The section "DUO Variance Reduction `adaptive-log-linear` and CE/ELBO loss Sweep" now
  defines:
  - "ada_elbo: noise: ``adaptive-log-linear``, loss: elbo, use USDM noise scheduler as original paper describe"
    (the old line ended at "loss: elbo");
  - "ada_elbo_linear: noise ``adaptive-log-linear``, loss: elbo, use original \alpha_t as noise scheduler, but not
    USDM noise scheduler described in the paper" (a new line).

  The tables have no `ada_elbo_linear` row, and the goal still names ada_ce and ada_elbo. The user also committed
  the code of these runs that night (bf8f896 at 00:13 and 071b08c at 00:36 EST Dec 4: the python and the launch
  scripts with the `ADAPTIVE` knob, without the 49 stub lines).
- **What the runs in the `ada_elbo` rows do** (`LOSS_TYPE=elbo ADAPTIVE=True`, the code as committed):
  - The base schedule is `log-linear`: alpha_t = 1 - t is the parameter of the discrete (uniform-state) process
    itself, as in the release's training (`algo=duo-base noise=log-linear`).
  - `AdaptiveSchedule` remaps the clock, and `DUO_BASE.nll_per_token` takes both alpha_t and dalpha_t from the
    remapped schedule (`coeff = dalpha_t / (V alpha_t)`): the loss is the NELBO of that schedule.
  - Nothing in DUO's path applies the Duo paper's map from a Gaussian schedule to the discrete one,
    alpha_t = T(alpha~_t) (its eq. 11; Sec. 5: "The Gaussian diffusion parameter alpha~_t is parameterized using a
    linear schedule"). The repo has no `DUO` curriculum class and no "usdm" name; only FLM builds such a table
    (`flm_utils.build_luts`).
- **Two readings of "USDM noise scheduler as original paper describe" that I can see:**
  - (A) The schedule's own alpha_t and alpha_t' enter the NELBO, as in the paper's NELBO; `ada_elbo_linear` would
    keep the log-linear alpha_t and alpha_t' in the NELBO and use the adaptive schedule only to draw the noise
    levels. Then the present runs are `ada_elbo`.
  - (B) The discrete schedule is the paper's alpha_t = T(alpha~_t), with the (adaptive) log-linear schedule as the
    Gaussian's alpha~_t; `ada_elbo_linear` uses the (adaptive) log-linear schedule as alpha_t directly. Then the
    present runs are `ada_elbo_linear`, and `ada_elbo` needs new code (a schedule class for T in training and in the
    sampler) and four new trainings. For this tokenizer (K = 49,152) T(1 - t) is 0.95 at t 0.014, 0.5 at 0.027, 0.05
    at 0.070 and 0.01 at 0.12 (numerical integral of eq. 11): on a uniform clock 93 % of the rows would sit at
    alpha < 0.05 before any adaptation, and the refit, which does not compose, would start from there.

  The words fit (B) better: "USDM" and a schedule made for it are the Duo paper's, and `_linear` names the linear
  alpha_t. I did not act on it: (B) is new code with choices of its own and about 20 hours on 4 GPUs per run.
- **Until the user answers:** the three ada_elbo runs keep training and keep filling the `ada_elbo` rows; the status
  block of `RESULTS_human.md` says what they are and asks.
- **Added 03:33 EST Dec 4: the user's original Duo checkout uses these words** (`workspace/research/duo/algo.py`,
  read only). In Duo's curriculum phase `nll` sets gamma_t = gamma_min + t (gamma_max - gamma_min) with
  [-3.5, -1.75], takes `usdm_alpha_t, usdm_dalpha_t` from the integral cache (T of the Gaussian schedule) and
  passes them to the NELBO; after the curriculum, in validation and in every sampler it uses the plain
  `self.noise(t)`, alpha_t = 1 - t. So "USDM noise scheduler" names `usdm_alpha_t`, and (B) is the likelier
  reading. For K = 49,152 that gamma range gives alpha_t from 0.93 (t = 0) through 0.31 (t = 0.5) to 0.04 (t = 1).
  Still the user's to decide under (B): how the adaptive clock enters (my default: it replaces t in gamma_t);
  whether the sampler follows the learned schedule (default: yes, as for the other adaptive runs; Duo itself
  samples on alpha_t = 1 - t); whether the Gaussian relaxation of the input is wanted (default: no, discrete
  states: the release was trained as `duo-base`, without it).
- **Added 04:28 EST Dec 4:** after the log-linear result of "Added Dec 3 (3)" the sampler default under (B) is both:
  each checkpoint on its learned schedule and on the plain alpha_t = 1 - t (`n-` cells).
