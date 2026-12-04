# baselines_self_corr_finetune_sudoku -- Results

Design: EXPERIMENT.md. Init = the pretrain experiment's ctrl at 20k (step 0 below); 10k fine-tune steps, LR 3e-4,
1000 warmup, cosine to 1e-6; `ctrl` = original loss, `sc` = self-correction bridge; seeds 1-3.

## Answer

| method | start | ctrl 5k | ctrl 10k | sc 5k | sc 10k | sc - ctrl (5k / 10k), mean of 3 seeds | best sc - best pretrain switch |
|---|---:|---:|---:|---:|---:|---|---|
| DUO e1 | 58.0 | 61.2 | 62.7 | 77.7 | **78.9** | +16.5 / +16.2 | +18.9 (78.9 vs cut12500 60.0) |
| DUO e2 | 63.3 | 65.5 | 66.8 | 78.4 | **80.1** | +12.9 / +13.3 | +36.0 (80.1 vs cut12500 44.1) |
| S-FLM e1 | 39.7 | 38.3 | 37.6 | **45.0** | 42.2 | +6.7 / +4.6 | -7.3 (45.0 vs cut10000 52.3) |
| S-FLM e2 | 38.3 | 37.7 | 36.9 | **44.2** | 41.6 | +6.5 / +4.7 | -7.3 (44.2 vs cut10000 51.5) |
| EFLM e1 | 44.6 | 46.2 | 43.4 | **49.2** | 44.6 | +3.0 / +1.2 | +1.0 (49.2 vs cut15000 48.2) |
| EFLM e2 | 44.7 | 45.6 | 42.9 | **49.0** | 44.2 | +3.4 / +1.4 | +0.2 (49.0 vs cut15000 48.8) |

The last column is not sc vs ctrl. It compares two ways of using the self-correction loss: this experiment's best sc
cell (fine-tuning a finished 20k model) against the best hard-switch arm of the pretraining experiment
(`../baselines_self_corr_pretrain_sudoku/RESULTS.md`, step-20k table), where `cut<tau>` trains on the original loss up to step tau and then
switches to the self-correction loss until step 20k (constant LR). Budgets differ: the switch arms train 20k steps in
total, the fine-tune 25k-30k (20k + 5k-10k).

- **Self-correction fine-tuning helps all three baselines** over the same fine-tune with the original loss, on every
  seed (18 of 18 sc - ctrl differences positive at 5k). 10k more steps of the original loss alone change little (DUO +4, S-FLM -2, EFLM -1).
- **DUO gains most** (+16 / +13 on every seed) and ends at 79-80 %, above HBFM's best fine-tune (72.2,
  `hbfm_self_corr_sudoku`). The same bridge used as a hard switch during pretraining (constant LR 3e-4) hurt DUO;
  here, from a converged model with a decaying LR, it helps on all seeds, including seed 1, which collapsed there.
- **S-FLM gains less than from the pretraining switch** and peaks at fine-tune step 5k, then decays toward ctrl as
  training continues: a shorter schedule (cosine ending at 5k) or a lower LR is the obvious next try.
- **EFLM gains a little** (+3 at 5k on every seed, +1 by 10k), about its best (late) pretraining switch.
- S-FLM and EFLM both peak at fine-tune step 5k and slide back by 10k; DUO holds its gain to 10k.

### Soft mixing (2026-11-18)

`sc-g<gamma>`: a share gamma of each micro-batch's boards on the self-correction bridge, the rest on the data bridge
(`sc` = gamma 1). Mean of 3 seeds, 5k / 10k.

| method | ctrl | gamma 1.0 (`sc`) | gamma 0.9 | gamma 0.5 |
|---|---:|---:|---:|---:|
| DUO e1 | 61.2 / 62.7 | 77.7 / 78.9 | 76.8 / 79.0 | 76.5 / **80.0** |
| DUO e2 | 65.5 / 66.8 | 78.4 / **80.1** | 78.1 / 79.5 | 78.1 / 79.2 |
| S-FLM e1 | 38.3 / 37.6 | **45.0** / 42.2 | 44.9 / 42.1 | 43.4 / 40.8 |
| S-FLM e2 | 37.7 / 36.9 | **44.2** / 41.6 | 43.6 / 41.3 | 42.8 / 40.4 |
| EFLM e1 | 46.2 / 43.4 | **49.2** / 44.6 | 49.0 / 44.7 | 48.5 / 44.8 |
| EFLM e2 | 45.6 / 42.9 | **49.0** / 44.2 | **49.0** / 44.6 | 48.2 / 44.5 |

- **Keeping supervised rows does not improve the fine-tune.** Every gamma beats ctrl on every seed; among the three
  gammas the means differ by at most 1.6 points.
- DUO: no consistent order (gamma 0.5 at 10k is +0.4 / +2.1 / +1.1 over gamma 1 per seed on e1 but -1.0 / -0.6 /
  -1.0 on e2). Unlike the pretraining switch, where gamma 0.5 rescued DUO, the fine-tune is already stable at gamma 1.
- S-FLM: gamma 0.5 is 1.1-2.2 points below gamma 1 on every seed at 5k; gamma 0.9 ties gamma 1.
- EFLM: gamma 0.5 is 0.4-1.2 points below gamma 1 on every seed at 5k; equal by 10k.
- The slide from 5k to 10k (S-FLM, EFLM) is the same at every gamma, so the data rows do not anchor it.

## Board accuracy (%, 2000 hard validation boards)

<!-- report:begin -->
| method | arm | LR | eval | step | seed 1 | seed 2 | seed 3 | mean | std | arm − ctrl, per seed | arm − ctrl, mean |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| duo | init | 3e-4 | e1 | 0k | 47.9 | 59.4 | 66.8 | 58.0 | 9.5 |  |  |
| duo | ctrl | 3e-4 | e1 | 5k | 51.6 | 62.4 | 69.6 | 61.2 | 9.0 |  |  |
| duo | ctrl | 3e-4 | e1 | 10k | 53.4 | 64.2 | 70.3 | 62.7 | 8.6 |  |  |
| duo | sc | 3e-4 | e1 | 5k | 69.8 | 80.0 | 83.3 | 77.7 | 7.0 | 1: +18.1 / 2: +17.6 / 3: +13.7 | +16.5 |
| duo | sc | 3e-4 | e1 | 10k | 72.6 | 79.7 | 84.3 | 78.9 | 5.9 | 1: +19.1 / 2: +15.5 / 3: +14.0 | +16.2 |
| duo | sc-g0.9 | 3e-4 | e1 | 5k | 68.8 | 79.3 | 82.2 | 76.8 | 7.0 | 1: +17.2 / 2: +17.0 / 3: +12.6 | +15.6 |
| duo | sc-g0.9 | 3e-4 | e1 | 10k | 72.0 | 79.9 | 85.0 | 79.0 | 6.6 | 1: +18.6 / 2: +15.7 / 3: +14.7 | +16.3 |
| duo | sc-g0.5 | 3e-4 | e1 | 5k | 68.5 | 78.8 | 82.0 | 76.5 | 7.0 | 1: +16.9 / 2: +16.5 / 3: +12.4 | +15.2 |
| duo | sc-g0.5 | 3e-4 | e1 | 10k | 73.0 | 81.8 | 85.4 | 80.0 | 6.3 | 1: +19.6 / 2: +17.5 / 3: +15.0 | +17.4 |
| duo | init | 3e-4 | e2 | 0k | 53.8 | 65.2 | 70.9 | 63.3 | 8.7 |  |  |
| duo | ctrl | 3e-4 | e2 | 5k | 57.4 | 66.8 | 72.5 | 65.5 | 7.6 |  |  |
| duo | ctrl | 3e-4 | e2 | 10k | 59.5 | 67.0 | 73.9 | 66.8 | 7.2 |  |  |
| duo | sc | 3e-4 | e2 | 5k | 66.6 | 83.3 | 85.2 | 78.4 | 10.2 | 1: +9.2 / 2: +16.5 / 3: +12.8 | +12.9 |
| duo | sc | 3e-4 | e2 | 10k | 70.2 | 83.2 | 86.9 | 80.1 | 8.7 | 1: +10.8 / 2: +16.2 / 3: +13.0 | +13.3 |
| duo | sc-g0.9 | 3e-4 | e2 | 5k | 66.6 | 82.3 | 85.5 | 78.1 | 10.1 | 1: +9.2 / 2: +15.5 / 3: +13.0 | +12.6 |
| duo | sc-g0.9 | 3e-4 | e2 | 10k | 68.9 | 83.3 | 86.4 | 79.5 | 9.3 | 1: +9.4 / 2: +16.2 / 3: +12.5 | +12.7 |
| duo | sc-g0.5 | 3e-4 | e2 | 5k | 68.5 | 80.6 | 85.2 | 78.1 | 8.7 | 1: +11.1 / 2: +13.9 / 3: +12.8 | +12.6 |
| duo | sc-g0.5 | 3e-4 | e2 | 10k | 69.2 | 82.6 | 85.9 | 79.2 | 8.8 | 1: +9.7 / 2: +15.5 / 3: +12.0 | +12.4 |
| sfm | init | 3e-4 | e1 | 0k | 39.5 | 39.5 | 40.2 | 39.7 | 0.4 |  |  |
| sfm | ctrl | 3e-4 | e1 | 5k | 37.9 | 38.9 | 38.2 | 38.3 | 0.5 |  |  |
| sfm | ctrl | 3e-4 | e1 | 10k | 37.0 | 37.5 | 38.1 | 37.6 | 0.6 |  |  |
| sfm | sc | 3e-4 | e1 | 5k | 46.1 | 44.1 | 44.9 | 45.0 | 1.0 | 1: +8.2 / 2: +5.3 / 3: +6.6 | +6.7 |
| sfm | sc | 3e-4 | e1 | 10k | 43.6 | 41.2 | 41.6 | 42.2 | 1.3 | 1: +6.6 / 2: +3.7 / 3: +3.5 | +4.6 |
| sfm | sc-g0.9 | 3e-4 | e1 | 5k | 45.1 | 44.8 | 44.9 | 44.9 | 0.2 | 1: +7.2 / 2: +5.9 / 3: +6.6 | +6.6 |
| sfm | sc-g0.9 | 3e-4 | e1 | 10k | 41.2 | 42.8 | 42.4 | 42.1 | 0.8 | 1: +4.1 / 2: +5.2 / 3: +4.3 | +4.5 |
| sfm | sc-g0.5 | 3e-4 | e1 | 5k | 44.9 | 41.9 | 43.4 | 43.4 | 1.5 | 1: +7.0 / 2: +3.0 / 3: +5.2 | +5.1 |
| sfm | sc-g0.5 | 3e-4 | e1 | 10k | 40.9 | 41.0 | 40.4 | 40.8 | 0.3 | 1: +3.9 / 2: +3.5 / 3: +2.3 | +3.2 |
| sfm | init | 3e-4 | e2 | 0k | 38.0 | 38.4 | 38.6 | 38.3 | 0.3 |  |  |
| sfm | ctrl | 3e-4 | e2 | 5k | 37.4 | 38.0 | 37.7 | 37.7 | 0.3 |  |  |
| sfm | ctrl | 3e-4 | e2 | 10k | 36.4 | 36.6 | 37.7 | 36.9 | 0.7 |  |  |
| sfm | sc | 3e-4 | e2 | 5k | 45.6 | 42.7 | 44.2 | 44.2 | 1.5 | 1: +8.2 / 2: +4.7 / 3: +6.5 | +6.5 |
| sfm | sc | 3e-4 | e2 | 10k | 43.0 | 40.6 | 41.3 | 41.6 | 1.2 | 1: +6.6 / 2: +4.0 / 3: +3.6 | +4.7 |
| sfm | sc-g0.9 | 3e-4 | e2 | 5k | 44.0 | 43.0 | 43.9 | 43.6 | 0.5 | 1: +6.6 / 2: +5.1 / 3: +6.1 | +6.0 |
| sfm | sc-g0.9 | 3e-4 | e2 | 10k | 40.2 | 41.9 | 41.9 | 41.3 | 1.0 | 1: +3.9 / 2: +5.2 / 3: +4.2 | +4.4 |
| sfm | sc-g0.5 | 3e-4 | e2 | 5k | 44.1 | 41.6 | 42.8 | 42.8 | 1.3 | 1: +6.7 / 2: +3.6 / 3: +5.1 | +5.1 |
| sfm | sc-g0.5 | 3e-4 | e2 | 10k | 40.6 | 40.2 | 40.4 | 40.4 | 0.2 | 1: +4.3 / 2: +3.6 / 3: +2.6 | +3.5 |
| eflm | init | 3e-4 | e1 | 0k | 49.0 | 54.6 | 30.1 | 44.6 | 12.8 |  |  |
| eflm | ctrl | 3e-4 | e1 | 5k | 51.5 | 56.1 | 30.8 | 46.2 | 13.5 |  |  |
| eflm | ctrl | 3e-4 | e1 | 10k | 49.5 | 52.3 | 28.4 | 43.4 | 13.1 |  |  |
| eflm | sc | 3e-4 | e1 | 5k | 55.0 | 58.4 | 34.2 | 49.2 | 13.1 | 1: +3.5 / 2: +2.2 / 3: +3.4 | +3.0 |
| eflm | sc | 3e-4 | e1 | 10k | 50.9 | 53.8 | 29.1 | 44.6 | 13.5 | 1: +1.4 / 2: +1.4 / 3: +0.7 | +1.2 |
| eflm | sc-g0.9 | 3e-4 | e1 | 5k | 55.0 | 58.1 | 33.9 | 49.0 | 13.2 | 1: +3.5 / 2: +1.9 / 3: +3.1 | +2.9 |
| eflm | sc-g0.9 | 3e-4 | e1 | 10k | 51.8 | 52.7 | 29.5 | 44.7 | 13.1 | 1: +2.3 / 2: +0.4 / 3: +1.1 | +1.3 |
| eflm | sc-g0.5 | 3e-4 | e1 | 5k | 54.6 | 57.7 | 33.2 | 48.5 | 13.3 | 1: +3.1 / 2: +1.6 / 3: +2.4 | +2.3 |
| eflm | sc-g0.5 | 3e-4 | e1 | 10k | 51.4 | 53.2 | 29.8 | 44.8 | 13.1 | 1: +1.9 / 2: +0.9 / 3: +1.3 | +1.4 |
| eflm | init | 3e-4 | e2 | 0k | 49.9 | 54.0 | 30.2 | 44.7 | 12.7 |  |  |
| eflm | ctrl | 3e-4 | e2 | 5k | 51.3 | 55.5 | 30.1 | 45.6 | 13.6 |  |  |
| eflm | ctrl | 3e-4 | e2 | 10k | 49.0 | 51.9 | 27.7 | 42.9 | 13.3 |  |  |
| eflm | sc | 3e-4 | e2 | 5k | 54.4 | 58.3 | 34.3 | 49.0 | 12.9 | 1: +3.1 / 2: +2.8 / 3: +4.2 | +3.4 |
| eflm | sc | 3e-4 | e2 | 10k | 50.8 | 53.6 | 28.3 | 44.2 | 13.9 | 1: +1.8 / 2: +1.7 / 3: +0.6 | +1.4 |
| eflm | sc-g0.9 | 3e-4 | e2 | 5k | 54.4 | 58.4 | 34.1 | 49.0 | 13.0 | 1: +3.1 / 2: +2.9 / 3: +4.0 | +3.3 |
| eflm | sc-g0.9 | 3e-4 | e2 | 10k | 51.5 | 52.9 | 29.2 | 44.6 | 13.3 | 1: +2.5 / 2: +1.0 / 3: +1.6 | +1.7 |
| eflm | sc-g0.5 | 3e-4 | e2 | 5k | 53.9 | 57.6 | 33.1 | 48.2 | 13.2 | 1: +2.6 / 2: +2.1 / 3: +3.0 | +2.6 |
| eflm | sc-g0.5 | 3e-4 | e2 | 10k | 51.3 | 53.0 | 29.1 | 44.5 | 13.4 | 1: +2.3 / 2: +1.1 / 3: +1.4 | +1.6 |
<!-- report:end -->

## Board accuracy at fine-tune step 10k by sampling steps (%, mean over seeds)

Does `sc` reach ctrl's accuracy in fewer sampling steps (2026-11-20)? Yes: `sc` matches ctrl's 180-step accuracy at
8-32 steps for DUO (per seed 16 / 8 / 8 on e1, 32 / 8 / 8 on e2), 16 for S-FLM (every seed), 32-64 for E-FLM. ctrl
itself saturates by 16-32 steps, so the gain is a higher plateau from 8 steps up, not an earlier saturation. At 4
steps there is no reliable gain (DUO seed 1 loses ~11 points, E-FLM level, S-FLM +1 to +4). gamma 0.9 / 0.5 = gamma 1
within a point.

<!-- few:begin -->
| method | arm | eval | 4 | 8 | 16 | 32 | 64 | 128 | 180 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| duo | ctrl | e1 | 51.8 | 57.8 | 61.5 | 61.3 | 61.7 | 62.9 | 62.7 |
| duo | sc | e1 | 50.5 | 62.9 | 70.8 | 74.8 | 77.0 | 78.8 | 78.9 |
| duo | sc-g0.9 | e1 | 49.8 | 62.7 | 70.8 | 74.7 | 77.5 | 79.5 | 79.0 |
| duo | sc-g0.5 | e1 | 49.4 | 61.6 | 71.2 | 75.3 | 78.0 | 79.2 | 80.0 |
| duo | ctrl | e2 | 53.9 | 59.7 | 63.7 | 64.1 | 65.3 | 65.7 | 66.8 |
| duo | sc | e2 | 51.9 | 63.6 | 70.4 | 74.8 | 77.5 | 79.3 | 80.1 |
| duo | sc-g0.9 | e2 | 51.7 | 62.4 | 70.2 | 74.3 | 77.5 | 78.4 | 79.5 |
| duo | sc-g0.5 | e2 | 52.0 | 62.5 | 70.4 | 74.0 | 77.0 | 78.0 | 79.2 |
| sfm | ctrl | e1 | 24.6 | 31.9 | 35.3 | 36.7 | 37.3 | 37.7 | 37.6 |
| sfm | sc | e1 | 27.2 | 35.8 | 40.0 | 42.0 | 42.9 | 43.1 | 42.2 |
| sfm | sc-g0.9 | e1 | 26.3 | 34.5 | 39.1 | 40.5 | 41.4 | 41.9 | 42.1 |
| sfm | sc-g0.5 | e1 | 26.2 | 35.0 | 38.6 | 40.0 | 40.8 | 41.2 | 40.8 |
| sfm | ctrl | e2 | 24.5 | 31.5 | 34.7 | 36.0 | 36.5 | 37.0 | 36.9 |
| sfm | sc | e2 | 27.0 | 35.4 | 39.5 | 41.1 | 41.9 | 42.3 | 41.6 |
| sfm | sc-g0.9 | e2 | 26.4 | 34.1 | 38.6 | 40.2 | 41.1 | 41.3 | 41.3 |
| sfm | sc-g0.5 | e2 | 26.1 | 34.5 | 38.2 | 39.5 | 40.4 | 40.7 | 40.4 |
| eflm | ctrl | e1 | 32.9 | 38.4 | 40.7 | 41.7 | 42.4 | 42.7 | 43.4 |
| eflm | sc | e1 | 33.1 | 39.1 | 42.0 | 43.5 | 44.2 | 44.3 | 44.6 |
| eflm | sc-g0.9 | e1 | 33.4 | 39.1 | 42.2 | 43.5 | 44.0 | 44.5 | 44.7 |
| eflm | sc-g0.5 | e1 | 33.2 | 39.2 | 42.1 | 43.5 | 44.2 | 44.7 | 44.8 |
| eflm | ctrl | e2 | 33.0 | 37.9 | 40.4 | 41.4 | 41.8 | 42.1 | 42.9 |
| eflm | sc | e2 | 33.3 | 39.3 | 42.0 | 43.3 | 44.0 | 44.2 | 44.2 |
| eflm | sc-g0.9 | e2 | 33.6 | 39.5 | 42.2 | 43.4 | 44.1 | 44.4 | 44.6 |
| eflm | sc-g0.5 | e2 | 33.7 | 39.3 | 42.0 | 43.2 | 44.0 | 44.4 | 44.5 |
<!-- few:end -->

## Board accuracy at fine-tune step 5k by sampling steps (%, mean over seeds)

<!-- few5k:begin -->
| method | arm | eval | 4 | 8 | 16 | 32 | 64 | 128 | 180 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| duo | ctrl | e1 | 52.5 | 58.3 | 61.3 | 60.2 | 61.7 | 60.9 | 61.2 |
| duo | sc | e1 | 44.3 | 59.7 | 69.7 | 73.7 | 75.5 | 77.6 | 77.7 |
| duo | sc-g0.9 | e1 | 45.3 | 60.5 | 69.4 | 72.8 | 75.7 | 77.3 | 76.8 |
| duo | sc-g0.5 | e1 | 46.5 | 60.1 | 69.0 | 72.3 | 74.4 | 75.7 | 76.5 |
| duo | ctrl | e2 | 55.6 | 60.0 | 63.6 | 64.0 | 64.7 | 65.6 | 65.5 |
| duo | sc | e2 | 47.2 | 59.5 | 68.2 | 73.5 | 75.8 | 77.8 | 78.4 |
| duo | sc-g0.9 | e2 | 47.7 | 59.7 | 68.7 | 73.2 | 75.4 | 77.3 | 78.1 |
| duo | sc-g0.5 | e2 | 49.8 | 61.0 | 69.5 | 73.4 | 75.9 | 77.4 | 78.1 |
| sfm | ctrl | e1 | 27.3 | 32.7 | 35.0 | 36.4 | 37.4 | 38.3 | 38.3 |
| sfm | sc | e1 | 30.2 | 38.3 | 41.8 | 43.6 | 44.8 | 45.5 | 45.0 |
| sfm | sc-g0.9 | e1 | 30.7 | 37.7 | 41.9 | 43.4 | 44.5 | 45.0 | 44.9 |
| sfm | sc-g0.5 | e1 | 28.9 | 36.4 | 40.4 | 42.6 | 43.5 | 44.1 | 43.4 |
| sfm | ctrl | e2 | 26.9 | 32.0 | 34.5 | 35.9 | 36.8 | 37.6 | 37.7 |
| sfm | sc | e2 | 30.2 | 37.9 | 41.1 | 42.8 | 44.0 | 45.0 | 44.2 |
| sfm | sc-g0.9 | e2 | 30.5 | 37.0 | 40.6 | 42.4 | 43.5 | 44.1 | 43.6 |
| sfm | sc-g0.5 | e2 | 29.0 | 35.7 | 39.3 | 41.4 | 42.3 | 43.0 | 42.8 |
| eflm | ctrl | e1 | 36.6 | 41.6 | 43.8 | 44.9 | 45.3 | 45.6 | 46.2 |
| eflm | sc | e1 | 37.2 | 43.6 | 46.6 | 48.0 | 48.8 | 48.9 | 49.2 |
| eflm | sc-g0.9 | e1 | 37.3 | 44.0 | 46.8 | 48.0 | 48.6 | 49.0 | 49.0 |
| eflm | sc-g0.5 | e1 | 37.2 | 43.4 | 46.2 | 47.5 | 48.1 | 48.4 | 48.5 |
| eflm | ctrl | e2 | 36.9 | 41.6 | 43.8 | 44.6 | 45.0 | 45.3 | 45.6 |
| eflm | sc | e2 | 37.7 | 43.8 | 46.6 | 47.9 | 48.7 | 49.0 | 49.0 |
| eflm | sc-g0.9 | e2 | 37.9 | 44.3 | 46.8 | 48.0 | 48.6 | 48.8 | 49.0 |
| eflm | sc-g0.5 | e2 | 38.0 | 43.5 | 46.2 | 47.3 | 47.8 | 48.1 | 48.2 |
<!-- few5k:end -->
