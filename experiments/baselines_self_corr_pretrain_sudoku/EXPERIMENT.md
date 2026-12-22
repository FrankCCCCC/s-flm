# baselines_self_corr_pretrain_sudoku

Spec: `setup.md`. Orchestration: `sweep.py`. Report: `report.py` -> `RESULTS.md`.

## Question

Does self-correction pretraining beat each model's original loss on Sudoku hard, for the three baselines?

| method | script | original loss / noise | knobs |
|---|---|---|---|
| DUO | `scripts/train/sudoku/duo.sh` | NELBO, log-linear | defaults (LR 3e-4) |
| S-FLM+trunc+ada | `scripts/train/sudoku/sfm_truncated_adaptive.sh` | CE, log-linear-adaptive, alpha_max 0.093 | LR 3e-4 |
| EFLM+auto+trunc | `scripts/train/sudoku/eflm_rescale_auto.sh` | SNR-weighted CE, autonomous clock | RHO 5, TAU_MAX 0.25, LR 1e-3, SNR_CE, naive (best of `eflm_rescale_auto_sudoku`, 51.1 +- 3.5) |

## Arms (per method, seeds 1, 2, 3)

- `ctrl`: original loss, 20k steps from scratch, full checkpoint every 5k.
- `cut10000` (main): ctrl of the same seed up to 10k (its 10k checkpoint copied to `last.ckpt`: weights, EMA, AdamW,
  LR schedule, data position), then 10k more steps with every board on the self-correction bridge
  (`SELF_CORRECTION_GAMMA 1.0`, `SELF_CORRECTION_RAMP [10000, 10000]`, target = argmax of f_theta at the sampler's
  start state). The loss is each model's own loss, against the data.
- `cut5000`, `cut15000` (optional, same fork rule): each model's best switch step.

S-FLM's adaptive schedule refits on all boards' losses, so after tau its schedule moves too (spec).

Hypothesis: as for HBFM (`hbfm_self_corr_sched_sudoku`: hard switch at 10k = 80.3 vs ctrl 64.2), training on the
bridge toward the model's own mistakes trains it to repair them, so `cut10000` > `ctrl` for every method. Risk: the
gain may be HBFM-specific (its posterior has no time input, so one network serves every point of the contaminated
bridge); the baselines condition on time, and their contaminated bridges at a given t look unlike their data bridges.

## Metric

Board accuracy on the 2000 hard validation boards, EMA weights, step 20k, 180 sampling steps, greedy last step:

- e1: S-FLM / EFLM exact velocity over all words (top_k_v -1); DUO T 1.0.
- e2: S-FLM / EFLM top-1 velocity (top_k_v 1); DUO T 1e-3.

Decision: `cut10000` - `ctrl`, per seed and mean over 3 seeds, per method and sampler.

Few-step evals (2026-11-20, `sweep.py --stage few`): the same two samplers at 4, 8, 16, 32, 64, 128 sampling steps
(`eval/e<i>_s<n>`): does a self-correction arm reach ctrl's accuracy in fewer sampling steps?

## Compute

desa Ampere (A5000 / A6000), 1 GPU, 1 CPU, 24 GB per cell; 2080 Ti excluded so every cell uses the same attention
kernels (`sudoku_reproduce`: 2080 Ti cells scored differently). Batch 256 = 128 x 2 accumulation (spec), bf16.
Measured: ~2.9 steps/s (A5000), so ctrl ~2 h + 2 evals; cut10000 ~1 h + evals; the optional cuts 0.5-1.5 h.
9 ctrl + 9 cut10000 + 18 optional = 36 cells, ~40 GPU-h; ~6 h wall on the 7-8 free desa GPUs.

## Figures (user, 2026-12-01)

`figures/` (`viz.py`, run by `viz_pool.sh` on desa's 2080 Ti GPUs): every cell's 20k checkpoint with each stored
180-step sampler (e1, e2), loaded with that eval's own config (`--eval` of both scripts, via
`visualization/sudoku_eval_cell.py`):
- `acc_diffusion_time/` (`visualization/sudoku_acc_diffusion_time.py`): empty-cell and board accuracy of the argmax
  along the sampler, 2000 validation boards, the eval's seed 1 and batch 64.
- `boards_stages/` (`visualization/sudoku_boards_stages.py`): validation boards 0-5 at steps 0, 10, 25, 50, 75 % and
  the decoded board, coloured by the posterior's max probability (DUO e2 runs at temperature 1e-3, so its colour is
  1.0 everywhere).
- `README.md` (`viz.py --index`): one row per figure, decoded against stored board accuracy. On the 2080 Ti the
  decoded accuracy differs from the stored eval (Ampere) by +0.25 +- 0.81 points (max 2.8), noise of the draw.

## RePlaid (user, 2026-12-19)

setup.md adds a fourth model. `sweep.py` has it as method `replaid` (every stage; `--only replaid` selects it). Its
`ctrl` runs are the init of `../baselines_self_corr_finetune_sudoku`. Its three `ctrl` runs ran 2026-12-19 23:39 EST to
2026-12-20 01:40 EST on RTX 3090s of partition `gpu` (user: small GPUs, the desa A6000s are kept for large models;
3.0 optimizer steps / s, 20k steps in 1 h 50 min); its cut arms are not run (not asked).

| method | script | original loss / noise | knobs |
|---|---|---|---|
| RePlaid | `scripts/train/sudoku/replaid.sh` | VDM NELBO, learned schedule gamma(t) | paper defaults: word embeddings of dimension 16, output prior ramped in over 5k steps, embeddings and schedule at LR 1e-2 (backbone 3e-4), weight decay 0.1 on the schedule's endpoints; no self-conditioning (user) |

- Code: `algo.RePlaid`, `noise_schedules.LearnedGamma`, `samplers.RePlaidSampler`; tests `tests/test_replaid.py`.
  Followed: RePlaid Alg. 1, Eq. 4, Eq. 14, Table 9, App. S, and Plaid's released code for what the papers leave out
  (schedule network, gamma_0 = -3, gamma_1 = 6).
- Aligned to this repo instead of the paper: gamma_t conditions the backbone through its adaLN (the paper adds a
  time embedding at the input); the input projection keeps its bias; batch 256, 20k steps, constant LR after 2.5k
  warmup steps, clip 1.0, EMA as the other models.
- e1 / e2: its default sampler, the DDPM ancestral step, with the predicted embedding averaged over the vocabulary
  (`TOPK_VELOCITY=-1`) / the argmax word's embedding (`TOPK_VELOCITY=1`); argmax readout. `STEPS` counts network
  evaluations as for the other models (STEPS - 1 updates and the readout).
- Self-correction rows (cut arms): the Gaussian bridge toward the predicted word's embedding, the three NELBO terms
  against the data. They train the schedule like data rows (`training.self_correction_fit_schedule`, default True,
  as S-FLM's adaptive schedule).
