# hbfm_self_corr_pretrain_sudoku — Results

Pretraining HBFM from scratch on a mix of the data bridge and the bridge toward the model's own prediction, with
the share $\gamma_t$ of self-correction boards rising along a curve. Design and hypothesis in `EXPERIMENT.md`.
Regenerate the tables with `python report.py`. Accuracy is the share of the 2000 hard validation boards solved
(exact velocity, top_k_v −1, 180 steps, greedy last step). One cell's accuracy has a binomial standard error of
about 1 point.

**Status (2026-11-10 15:15): complete.** All 11 cells are trained and scored every 5k steps; `diag` ran on
all 11 and `viz` on seed 1 of every config.

**Answer: mixing on the `rise` curve helps, and meets the criterion; the `half` curve does not.**

- `sc` on `rise` beats `ctrl` on every seed at step 20k: +8.1, +3.2 and +2.0 points (mean 68.7 against 64.2).
  `scs` on `rise` does too: +3.5, +5.7 and +2.3 (mean 68.1). Each difference is above the noise of one
  evaluation (binomial SE about 1 point per cell).
- `diag.py` agrees: along the sampler the `rise` models fix 6.1–7.3 wrong cells per board against 3.8–4.2 for
  `ctrl`, and break 1.8–2.1 right cells against 1.8–2.3. The net gain per board is 4.3–5.4 cells against
  1.5–2.4. Their first guess at the origin is worse (8.8–10.3 cells wrong against 7.4–7.7); the sampler more
  than makes up for it.
- On seed 1, `sc` and `scs` on `half` end 3.8 and 4.4 points below `ctrl`. So `half23` is not run.
- The `rise` cells lag `ctrl` until the last steps (18–20 against 32 at 5k, 37–41 against 55 at 10k) and gain
  11–14 points between 15k and 20k, while `ctrl` is flat (64.0 → 64.2). The curve may not have finished
  rising at 20k.
- `ctrl` fits its training boards far better than the validation boards (92–97 % of 512 training boards
  solved, under 1 cell wrong at the origin). The self-correction models do not (66–81 % solved, 7.6–9.4 cells
  wrong at the origin, close to their validation numbers). So self-correction narrows the gap between training
  and validation boards, here by fitting the training boards less well.
- This `ctrl` scores higher than the Oct checkpoints of the same recipe on seeds 2 and 3 (62.3 against 51.5, 64.5
  against 59.4; seed 1 is 66.0 against 66.5). The comparison is against this `ctrl`.

**A few self-correction boards carry much of the loss.** From step 2.5k to 5k only 1.7 % of the boards are on
the self-correction bridge (logged `trainer/self_correction_gamma`), yet the mean training loss of `sc`/`rise`
seed 1 is 0.080 against 0.050 for `ctrl`. If the data boards score as in `ctrl`, a self-correction board
carries about 36 times the loss of a data board, and these 1.7 % make up about 38 % of the loss. This likely
explains the lag. $\gamma_t$ sets the share of boards, not the share of the loss value.

**The comparison with `ctrl` is paired.** Before the ramp ($\gamma_t = 0$) every cell logs the same loss as
`ctrl` of its seed to 4 decimals, across nodes. The one exception is `scs`/`rise` seed 1: it drifts from step
200 (1.0648 against 1.0653) and then trains more slowly (0.234 against 0.157 at step 1200). Its share is 0
there, so the drift is GPU nondeterminism, not self-correction.

## Board accuracy

Tables, from `report.py`:

1. One row per cell, scored every 5k steps, next to the Oct pretrained checkpoint of the same seed (the same
   recipe at γ = 0, trained under the parent branch, scored under this code).
2. Means over seeds, only at steps every seed of the cell has reached, and each arm's change against `ctrl`
   at step 20k on the same seed.
3. `diag.py` at step 20k, in cells per board on 512 boards (`net` = fixed − broken; `failed:` columns are
   means over the boards the sampler fails; `train:` columns are on 512 training boards).

<!-- report:begin -->
| arm | γ curve | seed | Oct pretrained | 5k | 10k | 15k | 20k |
|---|---|---|---:|---:|---:|---:|---:|
| ctrl | - | 1 | 66.5 | 33.6 | 56.1 | 66.1 | 66.0 |
| ctrl | - | 2 | 51.5 | 32.1 | 56.6 | 62.8 | 62.3 |
| ctrl | - | 3 | 59.4 | 29.1 | 51.8 | 63.2 | 64.5 |
| sc | half | 1 | 66.5 | 19.9 | 44.8 | 55.4 | 62.2 |
| scs | half | 1 | 66.5 | 21.4 | 46.2 | 56.0 | 61.6 |
| sc | rise | 1 | 66.5 | 18.6 | 43.8 | 63.1 | 74.1 |
| sc | rise | 2 | 51.5 | 18.8 | 37.5 | 53.1 | 65.5 |
| sc | rise | 3 | 59.4 | 21.5 | 41.2 | 56.9 | 66.4 |
| scs | rise | 1 | 66.5 | 14.7 | 33.3 | 53.2 | 69.5 |
| scs | rise | 2 | 51.5 | 18.9 | 36.4 | 53.9 | 68.0 |
| scs | rise | 3 | 59.4 | 19.8 | 42.3 | 56.5 | 66.8 |

| arm | γ curve | seeds | Oct pretrained | 5k | 10k | 15k | 20k | step 20k − ctrl, per seed |
|---|---|---|---:|---:|---:|---:|---:|---|
| ctrl | - | 1,2,3 | 59.1 | 31.6 | 54.9 | 64.0 | 64.2 |  |
| sc | half | 1 | 66.5 | 19.9 | 44.8 | 55.4 | 62.2 | 1: -3.8 |
| scs | half | 1 | 66.5 | 21.4 | 46.2 | 56.0 | 61.6 | 1: -4.4 |
| sc | rise | 1,2,3 | 59.1 | 19.6 | 40.8 | 57.7 | 68.7 | 1: +8.1 / 2: +3.2 / 3: +2.0 |
| scs | rise | 1,2,3 | 59.1 | 17.8 | 37.3 | 54.5 | 68.1 | 1: +3.5 / 2: +5.7 / 3: +2.3 |

| arm | γ curve | seed | solved % | wrong at origin | fixed | broken | net | failed: wrong at origin | failed: fixed | failed: broken | train: wrong at origin | train: solved % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct pretrained | - | 1 | 61.1 | 7.44 | 3.71 | 2.47 | 1.24 | 11.95 | 2.37 | 6.37 | 1.49 | 91.8 |
| Oct pretrained | - | 2 | 51.6 | 9.09 | 5.03 | 2.98 | 2.05 | 12.22 | 3.83 | 6.16 | 3.12 | 79.3 |
| Oct pretrained | - | 3 | 62.1 | 7.98 | 4.25 | 2.52 | 1.72 | 12.48 | 2.62 | 6.66 | 1.05 | 93.8 |
| ctrl | - | 1 | 61.9 | 7.65 | 3.80 | 2.16 | 1.63 | 12.55 | 2.44 | 5.68 | 0.79 | 95.9 |
| ctrl | - | 2 | 65.6 | 7.53 | 4.21 | 1.82 | 2.38 | 12.74 | 3.09 | 5.31 | 0.70 | 96.7 |
| ctrl | - | 3 | 62.3 | 7.43 | 3.77 | 2.27 | 1.50 | 12.16 | 2.45 | 6.02 | 1.02 | 92.0 |
| sc | half | 1 | 61.3 | 9.24 | 5.98 | 2.57 | 3.42 | 11.90 | 3.48 | 6.64 | 8.61 | 66.8 |
| scs | half | 1 | 59.0 | 9.15 | 5.68 | 2.71 | 2.97 | 12.00 | 3.55 | 6.60 | 8.16 | 68.8 |
| sc | rise | 1 | 70.7 | 8.82 | 6.14 | 1.80 | 4.34 | 12.81 | 3.68 | 6.16 | 7.63 | 80.5 |
| sc | rise | 2 | 66.0 | 10.32 | 7.30 | 1.95 | 5.36 | 13.36 | 4.47 | 5.73 | 9.40 | 74.2 |
| sc | rise | 3 | 68.9 | 9.65 | 6.86 | 1.88 | 4.98 | 13.11 | 4.13 | 6.05 | 8.85 | 72.9 |
| scs | rise | 1 | 65.8 | 9.68 | 6.55 | 2.06 | 4.49 | 13.12 | 3.96 | 6.02 | 8.72 | 72.5 |
| scs | rise | 2 | 68.0 | 9.57 | 6.83 | 1.88 | 4.95 | 12.85 | 4.31 | 5.88 | 8.71 | 75.8 |
| scs | rise | 3 | 66.2 | 9.46 | 6.44 | 2.14 | 4.30 | 12.72 | 3.79 | 6.32 | 8.63 | 74.0 |
<!-- report:end -->

## Figures

`figures/`, from `sweep.py --stage viz`: seed 1 of every config and the Oct pretrained seed-1 checkpoint.

- `boards_stages_<cell>.png`: validation boards 0–5 at each stage of the sampler, coloured by the model's
  confidence (the posterior's max probability); red digits differ from the solution.
- `acc_diffusion_time_<cell>.png` (and `.md`, `.json`): the empty-cell and board accuracy of the argmax along
  the sampler, on the 2000 validation boards.

The scripts come from the `s-flm-dev1` checkout (`visualization/`); the copies here load a checkpoint through
`../hbfm_self_corr_sudoku/diag.py: load` (these cells have no `.hydra/overrides.yaml`) and take `--cache`.

**Reference: the Oct pretrained seed-1 checkpoint** (γ = 0). Along the sampler, empty-cell / board accuracy of the
argmax is 85.6 / 12.5 % at the origin, 88.8 / 55.4 at x = 0.1, 89.3 / 64.3 at x = 0.25 and 89.4 / 65.8 decoded
(the official eval: 66.55; the sampler seed differs). The gain is over by x ≈ 0.3: after that the argmax hardly
moves. On boards 0–5 the origin prediction has 40 cells off and t = 1 has 16; the decoded boards have 17, with
boards 1 and 4 failed. Every empty cell is at confidence 1.00 by t = 1, the wrong ones included. On board 4 all
11 cells wrong at the origin are still wrong when decoded, and on board 1 a cell right at t = 3 turns wrong at the
decode step.

**Seed 1 of every config at step 20k.** Board accuracy of the argmax along the sampler (2000 boards; x =
t / t_max), empty-cell accuracy at the origin and decoded, and the wrong cells on boards 0–5 at each stage
(origin, t = 1, t = 3, decoded). "Wrong cells < 0.9" is the share of the cells wrong at t = 1 whose confidence is
below 0.9.

| cell | eval | board % at x = 0 / 0.1 / 0.25 / 0.5 / decoded | 90 % of the gain by x | empty-cell % origin → decoded | wrong cells, boards 0–5 | boards solved | wrong cells < 0.9 at t = 1 |
|---|---:|---|---:|---|---|---:|---:|
| Oct pretrained | 66.5 | 12.5 / 55.4 / 64.3 / 65.5 / 65.8 | 0.14 | 85.6 → 89.4 | 40, 16, 16, 17 | 4 / 6 | 12 % |
| `ctrl` | 66.0 | 11.4 / 53.4 / 61.7 / 63.5 / 63.8 | 0.16 | 85.1 → 89.0 | 32, 4, 0, 0 | 6 / 6 | 25 % |
| `sc` `rise` | 74.1 | 3.1 / 44.1 / 63.9 / 71.0 / 73.0 | 0.29 | 82.5 → 91.9 | 46, 10, 13, 9 | 4 / 6 | 60 % |
| `scs` `rise` | 69.5 | 1.1 / 31.6 / 55.8 / 65.0 / 66.8 | 0.33 | 80.7 → 90.0 | 48, 16, 4, 5 | 5 / 6 | 69 % |
| `sc` `half` | 62.2 | 2.1 / 33.7 / 50.5 / 58.5 / 61.9 | 0.40 | 81.3 → 89.1 | 57, 12, 9, 4 | 4 / 6 | 42 % |
| `scs` `half` | 61.6 | 1.4 / 34.5 / 51.4 / 58.9 / 61.4 | 0.36 | 81.5 → 88.6 | 52, 12, 14, 13 | 4 / 6 | 42 % |

- **The self-correction models guess worse at the origin but gain more along the sampler.** At the origin they
  solve 1–3 % of the boards against 11.4 % for `ctrl`. `sc`/`rise` passes `ctrl` by x = 0.25 and ends 9.2
  points above it. The same pattern held for the fine-tuned models (`../hbfm_self_corr_sudoku/RESULTS.md`).
- **They keep improving later in the sampler.** `ctrl` reaches 90 % of its gain by x = 0.16; the
  self-correction models by x = 0.29–0.40. Between x = 0.5 and decoding, `sc`/`rise` still gains 2.0 points
  and `ctrl` 0.3.
- **Their wrong cells stay uncertain in the middle of the sampler.** At t = 1, 42–69 % of their wrong cells are
  below confidence 0.9 against 25 % for `ctrl` and 12 % for the Oct checkpoint; the right cells are at a median
  of 1.00 in every model. A cell the model is unsure of can still change.
- **Boards 0–5 are too few to rank the models.** `ctrl` solves all 6 and `sc`/`rise` 4, the reverse of their
  2000-board ranking. Boards 1 and 4 fail in 4 of the 6 models; on board 1, `sc`/`rise` has 4 cells wrong at the
  origin and 5 decoded.

**Entropy of right and wrong cells, seed 1** (`../hbfm_self_corr_sudoku/entropy.py`; definitions in
`../hbfm_self_corr_sudoku/RESULTS.md`, "Entropy of right and wrong cells"; files `figures/entropy_*.{npz,json}`).
Mean posterior entropy in nats of the right and the wrong blank cells; confidently wrong = the share of wrong
cells below 0.1 nats; AUROC of entropy for telling wrong cells from right ones.

| cell | x = 0.25: right | wrong | spread | confidently wrong | right cells < 0.1 nats | AUROC | last step: spread | confidently wrong | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl` | 0.008 | 0.088 | 0.080 | 82 % | 98 % | 0.83 | 0.035 | 92 % | 0.64 |
| `sc` `rise` | 0.050 | 0.409 | 0.359 | 25 % | 89 % | 0.93 | 0.168 | 68 % | 0.90 |
| `scs` `rise` | 0.054 | 0.369 | 0.314 | 32 % | 88 % | 0.90 | 0.107 | 78 % | 0.88 |
| `sc` `half` | 0.075 | 0.437 | 0.361 | 20 % | 83 % | 0.90 | 0.218 | 56 % | 0.90 |
| `scs` `half` | 0.065 | 0.399 | 0.334 | 24 % | 86 % | 0.90 | 0.147 | 70 % | 0.88 |

- **Pretraining with self-correction cuts confident errors more than fine-tuning does.** At x = 0.25, 20–32 % of
  the wrong cells are confidently wrong, against 82 % for `ctrl` (53–69 % for the `sc`/`scs` fine-tunes). At
  the last step it is 56–78 % against 92 %. The AUROC stays at 0.88–0.90 at the last step; `ctrl`'s falls to 0.64.
- **The right cells pay for it.** 83–89 % of them are below 0.1 nats at x = 0.25, against 98 % for `ctrl`.
- **A larger spread alone does not make a better solver.** `half` has the largest spread and the fewest
  confident errors, and the lowest board accuracy (61.6–62.2 against 74.1 for `sc`/`rise`).

## Still to do

- [x] Smoke runs.
- [x] `viz` on the Oct pretrained seed-1 checkpoint.
- [x] Stage `1` (seed 1 of every config, jobs 247425–247429), then stage `2` (seeds 2, 3 of `rise` and `ctrl`,
      jobs 247430–247435).
- [x] `diag` (jobs 319770–319780) and `viz` (jobs 319765–319769) on the finished cells.
- [x] Decide on `half23` from seed 1: not run, `half` is 3.8–4.4 points below `ctrl`.
