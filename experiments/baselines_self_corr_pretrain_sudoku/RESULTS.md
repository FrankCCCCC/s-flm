# baselines_self_corr_pretrain_sudoku -- Results

Question (setup.md): does self-correction pretraining beat each model's original loss on Sudoku hard?
Arms: `ctrl` = original loss for 20k steps; `cut<tau>` = ctrl up to tau, then every board on the bridge toward
argmax f_theta at the sampler's start state (loss still against the data) up to 20k. cut12500 forks ctrl's 10k
checkpoint (no 12.5k checkpoint exists) and trains 2.5k more ctrl steps first (same distribution, not bitwise).
`cut<tau>-g<gamma>` (2026-11-18, at each method's best tau only) = soft mixing: after tau a share gamma of each
micro-batch's boards goes on that bridge and the rest stays on the data bridge; `cut<tau>` is gamma 1.
e1 = full-vocabulary velocity / DUO T 1; e2 = top-1 velocity / DUO T 1e-3; 180 steps, greedy last step, EMA, step 20k.

## Every switch arm (board accuracy %, step 20k)

Bold = best switch arm per eval. Δ vs ctrl = mean over seeds of (arm - ctrl, same seed).

### S-FLM + trunc + ada

| arm | eval | seed 1 | seed 2 | seed 3 | mean ± std | Δ vs ctrl |
|---|---|---:|---:|---:|---:|---:|
| ctrl | e1 | 39.5 | 39.5 | 40.2 | 39.7 ± 0.4 |  |
| ctrl | e2 | 38.0 | 38.4 | 38.6 | 38.3 ± 0.3 |  |
| cut5000 | e1 | 49.9 | 50.4 | 49.5 | 49.9 ± 0.5 | +10.2 |
| cut5000 | e2 | 49.0 | 49.6 | 49.0 | 49.2 ± 0.3 | +10.9 |
| **cut10000** | e1 | 52.0 | 52.6 | 52.2 | **52.3 ± 0.3** | **+12.6** |
| **cut10000** | e2 | 51.2 | 51.8 | 51.4 | **51.5 ± 0.3** | **+13.2** |
| cut12500 | e1 | 51.1 | 51.8 | 52.6 | 51.9 ± 0.8 | +12.1 |
| cut12500 | e2 | 50.6 | 51.1 | 52.2 | 51.3 ± 0.8 | +13.0 |
| cut15000 | e1 | 49.4 | 49.6 | 50.3 | 49.8 ± 0.5 | +10.0 |
| cut15000 | e2 | 49.1 | 48.9 | 49.8 | 49.3 ± 0.4 | +10.9 |
| cut10000-g0.9 | e1 | 50.6 | 52.6 | 51.9 | 51.7 ± 1.0 | +12.0 |
| cut10000-g0.9 | e2 | 50.0 | 51.8 | 51.4 | 51.1 ± 1.0 | +12.7 |
| cut10000-g0.5 | e1 | 49.1 | 50.4 | 48.8 | 49.4 ± 0.9 | +9.7 |
| cut10000-g0.5 | e2 | 48.4 | 49.5 | 49.0 | 49.0 ± 0.6 | +10.6 |

### DUO

| arm | eval | seed 1 | seed 2 | seed 3 | mean ± std | Δ vs ctrl |
|---|---|---:|---:|---:|---:|---:|
| ctrl | e1 | 47.9 | 59.4 | 66.8 | 58.0 ± 9.5 |  |
| ctrl | e2 | 53.8 | 65.2 | 70.9 | 63.3 ± 8.7 |  |
| cut5000 | e1 | 10.4 | 46.0 | 55.1 | 37.2 ± 23.6 | -20.9 |
| cut5000 | e2 | 4.2 | 22.5 | 39.2 | 22.0 ± 17.5 | -41.3 |
| cut10000 | e1 | 24.4 | 71.5 | 79.0 | 58.3 ± 29.6 | +0.3 |
| cut10000 | e2 | 10.4 | 51.8 | 65.2 | 42.5 ± 28.6 | -20.8 |
| cut12500 | e1 | 23.4 | 75.2 | 81.5 | 60.0 ± 31.9 | +2.0 |
| cut12500 | e2 | 10.0 | 55.0 | 67.4 | 44.1 ± 30.2 | -19.1 |
| cut15000 | e1 | 22.3 | 70.7 | 78.6 | 57.2 ± 30.5 | -0.8 |
| cut15000 | e2 | 10.0 | 47.4 | 65.1 | 40.8 ± 28.2 | -22.4 |
| cut12500-g0.9 | e1 | 54.9 | 77.0 | 81.2 | 71.1 ± 14.1 | +13.0 |
| cut12500-g0.9 | e2 | 26.6 | 61.1 | 71.0 | 52.9 ± 23.3 | -10.4 |
| **cut12500-g0.5** | e1 | 64.1 | 73.3 | 78.2 | **71.9 ± 7.2** | **+13.8** |
| **cut12500-g0.5** | e2 | 51.5 | 69.2 | 76.8 | **65.9 ± 13.0** | **+2.6** |

### EFLM + auto + trunc

| arm | eval | seed 1 | seed 2 | seed 3 | mean ± std | Δ vs ctrl |
|---|---|---:|---:|---:|---:|---:|
| ctrl | e1 | 49.0 | 54.6 | 30.1 | 44.6 ± 12.8 |  |
| ctrl | e2 | 49.9 | 54.0 | 30.2 | 44.7 ± 12.7 |  |
| cut5000 | e1 | 36.5 | 37.1 | 16.6 | 30.1 ± 11.7 | -14.5 |
| cut5000 | e2 | 36.7 | 37.4 | 16.7 | 30.2 ± 11.8 | -14.5 |
| cut10000 | e1 | 45.2 | 50.6 | 23.8 | 39.9 ± 14.2 | -4.7 |
| cut10000 | e2 | 45.9 | 50.6 | 24.9 | 40.5 ± 13.7 | -4.2 |
| cut12500 | e1 | 50.2 | 56.1 | 27.1 | 44.5 ± 15.3 | -0.1 |
| cut12500 | e2 | 50.3 | 56.9 | 28.2 | 45.1 ± 15.0 | +0.4 |
| cut15000 | e1 | 53.0 | 60.9 | 30.6 | 48.2 ± 15.7 | +3.6 |
| cut15000 | e2 | 53.8 | 60.7 | 31.8 | 48.8 ± 15.1 | +4.1 |
| cut15000-g0.9 | e1 | 54.9 | 59.7 | 31.4 | 48.7 ± 15.1 | +4.1 |
| cut15000-g0.9 | e2 | 55.1 | 60.0 | 32.1 | 49.1 ± 14.9 | +4.4 |
| **cut15000-g0.5** | e1 | 54.1 | 60.2 | 33.1 | **49.2 ± 14.2** | **+4.6** |
| **cut15000-g0.5** | e2 | 54.6 | 60.8 | 33.2 | **49.5 ± 14.5** | **+4.8** |

## Answer

Hard switch (gamma 1):

| method | best switch | e1 gain over ctrl | e2 gain over ctrl | verdict |
|---|---|---:|---:|---|
| S-FLM+trunc+ada | 10k (12.5k ties) | +12.6 (39.7 -> 52.3) | +13.2 (38.3 -> 51.5) | **yes**, every switch step and every seed (+9 to +14) |
| DUO | 12.5k | +2.0 (seed 1 collapses, seeds 2-3 +15) | -19.1 | **no**: seed-unstable at T 1, worse at T 1e-3 at every switch |
| EFLM+auto+trunc | 15k | +3.6 | +4.1 | late switch only: -14.5 at 5k, -4.5 at 10k, 0 at 12.5k, +4 at 15k |

Soft mixing after the best switch step (gain over ctrl, e1 / e2, mean of 3 seeds):

| method | switch | gamma 1.0 | gamma 0.9 | gamma 0.5 | verdict |
|---|---|---:|---:|---:|---|
| S-FLM+trunc+ada | 10k | **+12.6 / +13.2** | +12.0 / +12.7 | +9.7 / +10.6 | keeping data rows does not help; gamma 0.5 costs 2.2-3.4 points on every seed |
| DUO | 12.5k | +2.0 / -19.1 | +13.0 / -10.4 | **+13.8 / +2.6** | **gamma 0.5 turns DUO's "no" into a yes at T 1** (every seed +11 to +16) and removes the loss at T 1e-3 |
| EFLM+auto+trunc | 15k | +3.6 / +4.1 | +4.1 / +4.4 | **+4.6 / +4.8** | no real effect (means within 1 point; seed 3 +2.5 on e1 at gamma 0.5) |

- S-FLM: the gain is flat in the switch step (5k +10, 10k +12.6, 12.5k +12.1, 15k +10) and the seeds agree to
  within 1 point, so it is far outside the noise (ctrl std 0.4).
- DUO: seed 1 loses 23-49 points at every switch; seeds 2 and 3 gain 11-16 at T 1 but lose 4-18 at T 1e-3. The
  switch makes DUO's T 1 sampler better on 2 of 3 seeds and its near-greedy sampler worse on all of them.
- EFLM: the switch step orders the result monotonically on every seed (seed 3 is the weak ctrl seed, 30 %, in every
  arm). The contaminated bridge needs a converged model to help.
- Soft mixing: DUO's seed-1 collapse (23 % e1, 10 % e2 at gamma 1) shrinks as data rows come back: 54.9 / 26.6 at
  gamma 0.9, 64.1 / 51.5 at gamma 0.5 (its ctrl: 47.9 / 53.8). At T 1e-3 gamma 0.5 is still only about even with
  ctrl (seed 1 -2.2, seeds 2 and 3 +4.0 / +6.0). S-FLM, which never collapsed, prefers the pure bridge.
- Caveat: one LR (each method's pretraining LR, constant after warmup); gamma was tried at each method's best
  switch step only. The fine-tune follow-up (`../baselines_self_corr_finetune_sudoku`, cosine LR from a 20k model)
  reverses DUO's sign even at gamma 1 and ends higher (79-80 %).
- RePlaid (2026-12-20, the fourth model of setup.md): only `ctrl` was run, as the init of the fine-tune experiment:
  50.4 ± 1.5 (e1) / 51.1 ± 1.6 (e2), between DUO (58.0 / 63.3) and EFLM (44.6 / 44.7). Its switch arms were not
  run, so the question above is open for it. The four models are compared in
  `../baselines_self_corr_finetune_sudoku/RESULTS.md`.

## Board accuracy at 20k (%, 2000 hard validation boards)

<!-- report:begin -->
| method | arm | eval | seed 1 | seed 2 | seed 3 | mean | std | − ctrl, per seed | − ctrl, mean |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| duo | ctrl | e1 | 47.9 | 59.4 | 66.8 | 58.0 | 9.5 |  |  |
| duo | ctrl | e2 | 53.8 | 65.2 | 70.9 | 63.3 | 8.7 |  |  |
| duo | cut5000 | e1 | 10.4 | 46.0 | 55.1 | 37.2 | 23.6 | 1: -37.5 / 2: -13.4 / 3: -11.6 | -20.9 |
| duo | cut5000 | e2 | 4.2 | 22.5 | 39.2 | 22.0 | 17.5 | 1: -49.5 / 2: -42.7 / 3: -31.6 | -41.3 |
| duo | cut10000 | e1 | 24.4 | 71.5 | 79.0 | 58.3 | 29.6 | 1: -23.5 / 2: +12.1 / 3: +12.2 | +0.3 |
| duo | cut10000 | e2 | 10.4 | 51.8 | 65.2 | 42.5 | 28.6 | 1: -43.3 / 2: -13.4 / 3: -5.6 | -20.8 |
| duo | cut12500 | e1 | 23.4 | 75.2 | 81.5 | 60.0 | 31.9 | 1: -24.6 / 2: +15.9 / 3: +14.7 | +2.0 |
| duo | cut12500 | e2 | 10.0 | 55.0 | 67.4 | 44.1 | 30.2 | 1: -43.8 / 2: -10.2 / 3: -3.5 | -19.1 |
| duo | cut15000 | e1 | 22.3 | 70.7 | 78.6 | 57.2 | 30.5 | 1: -25.6 / 2: +11.3 / 3: +11.8 | -0.8 |
| duo | cut15000 | e2 | 10.0 | 47.4 | 65.1 | 40.8 | 28.2 | 1: -43.8 / 2: -17.8 / 3: -5.8 | -22.4 |
| duo | cut12500-g0.9 | e1 | 54.9 | 77.0 | 81.2 | 71.1 | 14.1 | 1: +7.0 / 2: +17.6 / 3: +14.5 | +13.0 |
| duo | cut12500-g0.9 | e2 | 26.6 | 61.1 | 71.0 | 52.9 | 23.3 | 1: -27.1 / 2: -4.1 / 3: +0.1 | -10.4 |
| duo | cut12500-g0.5 | e1 | 64.1 | 73.3 | 78.2 | 71.9 | 7.2 | 1: +16.1 / 2: +13.9 / 3: +11.4 | +13.8 |
| duo | cut12500-g0.5 | e2 | 51.5 | 69.2 | 76.8 | 65.9 | 13.0 | 1: -2.2 / 2: +4.0 / 3: +6.0 | +2.6 |
| sfm | ctrl | e1 | 39.5 | 39.5 | 40.2 | 39.7 | 0.4 |  |  |
| sfm | ctrl | e2 | 38.0 | 38.4 | 38.6 | 38.3 | 0.3 |  |  |
| sfm | cut5000 | e1 | 49.9 | 50.4 | 49.5 | 49.9 | 0.5 | 1: +10.4 / 2: +10.9 / 3: +9.2 | +10.2 |
| sfm | cut5000 | e2 | 49.0 | 49.6 | 49.0 | 49.2 | 0.3 | 1: +11.0 / 2: +11.3 / 3: +10.4 | +10.9 |
| sfm | cut10000 | e1 | 52.0 | 52.6 | 52.2 | 52.3 | 0.3 | 1: +12.5 / 2: +13.1 / 3: +12.0 | +12.6 |
| sfm | cut10000 | e2 | 51.2 | 51.8 | 51.4 | 51.5 | 0.3 | 1: +13.2 / 2: +13.5 / 3: +12.8 | +13.2 |
| sfm | cut12500 | e1 | 51.1 | 51.8 | 52.6 | 51.9 | 0.8 | 1: +11.6 / 2: +12.3 / 3: +12.4 | +12.1 |
| sfm | cut12500 | e2 | 50.6 | 51.1 | 52.2 | 51.3 | 0.8 | 1: +12.6 / 2: +12.8 / 3: +13.6 | +13.0 |
| sfm | cut15000 | e1 | 49.4 | 49.6 | 50.3 | 49.8 | 0.5 | 1: +9.9 / 2: +10.1 / 3: +10.1 | +10.0 |
| sfm | cut15000 | e2 | 49.1 | 48.9 | 49.8 | 49.3 | 0.4 | 1: +11.1 / 2: +10.6 / 3: +11.1 | +10.9 |
| sfm | cut10000-g0.9 | e1 | 50.6 | 52.6 | 51.9 | 51.7 | 1.0 | 1: +11.1 / 2: +13.1 / 3: +11.7 | +12.0 |
| sfm | cut10000-g0.9 | e2 | 50.0 | 51.8 | 51.4 | 51.1 | 1.0 | 1: +12.0 / 2: +13.5 / 3: +12.8 | +12.7 |
| sfm | cut10000-g0.5 | e1 | 49.1 | 50.4 | 48.8 | 49.4 | 0.9 | 1: +9.6 / 2: +10.9 / 3: +8.5 | +9.7 |
| sfm | cut10000-g0.5 | e2 | 48.4 | 49.5 | 49.0 | 49.0 | 0.6 | 1: +10.3 / 2: +11.1 / 3: +10.4 | +10.6 |
| eflm | ctrl | e1 | 49.0 | 54.6 | 30.1 | 44.6 | 12.8 |  |  |
| eflm | ctrl | e2 | 49.9 | 54.0 | 30.2 | 44.7 | 12.7 |  |  |
| eflm | cut5000 | e1 | 36.5 | 37.1 | 16.6 | 30.1 | 11.7 | 1: -12.5 / 2: -17.5 / 3: -13.6 | -14.5 |
| eflm | cut5000 | e2 | 36.7 | 37.4 | 16.7 | 30.2 | 11.8 | 1: -13.2 / 2: -16.6 / 3: -13.5 | -14.5 |
| eflm | cut10000 | e1 | 45.2 | 50.6 | 23.8 | 39.9 | 14.2 | 1: -3.8 / 2: -4.0 / 3: -6.3 | -4.7 |
| eflm | cut10000 | e2 | 45.9 | 50.6 | 24.9 | 40.5 | 13.7 | 1: -4.0 / 2: -3.4 / 3: -5.2 | -4.2 |
| eflm | cut12500 | e1 | 50.2 | 56.1 | 27.1 | 44.5 | 15.3 | 1: +1.2 / 2: +1.5 / 3: -3.0 | -0.1 |
| eflm | cut12500 | e2 | 50.3 | 56.9 | 28.2 | 45.1 | 15.0 | 1: +0.4 / 2: +2.8 / 3: -2.0 | +0.4 |
| eflm | cut15000 | e1 | 53.0 | 60.9 | 30.6 | 48.2 | 15.7 | 1: +4.0 / 2: +6.2 / 3: +0.5 | +3.6 |
| eflm | cut15000 | e2 | 53.8 | 60.7 | 31.8 | 48.8 | 15.1 | 1: +3.9 / 2: +6.6 / 3: +1.6 | +4.1 |
| eflm | cut15000-g0.9 | e1 | 54.9 | 59.7 | 31.4 | 48.7 | 15.1 | 1: +5.8 / 2: +5.0 / 3: +1.3 | +4.1 |
| eflm | cut15000-g0.9 | e2 | 55.1 | 60.0 | 32.1 | 49.1 | 14.9 | 1: +5.2 / 2: +5.9 / 3: +1.9 | +4.4 |
| eflm | cut15000-g0.5 | e1 | 54.1 | 60.2 | 33.1 | 49.2 | 14.2 | 1: +5.1 / 2: +5.6 / 3: +3.0 | +4.6 |
| eflm | cut15000-g0.5 | e2 | 54.6 | 60.8 | 33.2 | 49.5 | 14.5 | 1: +4.8 / 2: +6.8 / 3: +3.0 | +4.8 |
| replaid | ctrl | e1 | 48.6 | 51.0 | 51.5 | 50.4 | 1.5 |  |  |
| replaid | ctrl | e2 | 49.5 | 51.3 | 52.6 | 51.1 | 1.6 |  |  |
<!-- report:end -->

## Board accuracy at 20k by sampling steps (%, mean over seeds)

Does a switch arm reach ctrl's accuracy in fewer sampling steps (2026-11-20)? S-FLM: yes, every switch arm beats ctrl
at every step count (cut10000: +9 at 4 steps, ctrl's 180-step accuracy at 8 steps). E-FLM: yes for cut15000 and its
gamma arms (ctrl's 180-step accuracy at 16 steps; g0.5 is above ctrl from 4 steps), no for earlier switches. DUO: no at
gamma 1 (18-21 % vs ctrl 51 % at 4 steps; the arms need 128-180 steps to reach ctrl on e1 and never do on e2);
cut12500-g0.5 passes ctrl's 180-step accuracy at 16 steps (e1) / 64 steps (e2) but is 10-18 points below ctrl at 4-8
steps: a higher ceiling with a slower start.

<!-- few:begin -->
| method | arm | eval | 4 | 8 | 16 | 32 | 64 | 128 | 180 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| duo | ctrl | e1 | 50.8 | 55.1 | 58.3 | 57.9 | 58.5 | 58.5 | 58.0 |
| duo | cut5000 | e1 | 8.5 | 17.5 | 25.0 | 26.9 | 31.3 | 36.0 | 37.2 |
| duo | cut10000 | e1 | 18.6 | 32.8 | 42.0 | 49.2 | 53.5 | 56.9 | 58.3 |
| duo | cut12500 | e1 | 20.6 | 34.0 | 44.7 | 51.4 | 56.4 | 58.7 | 60.0 |
| duo | cut15000 | e1 | 20.0 | 33.0 | 44.8 | 50.6 | 54.4 | 56.3 | 57.2 |
| duo | cut12500-g0.9 | e1 | 24.8 | 40.1 | 52.9 | 60.1 | 65.9 | 69.2 | 71.1 |
| duo | cut12500-g0.5 | e1 | 33.3 | 49.1 | 59.9 | 64.3 | 69.0 | 70.8 | 71.9 |
| duo | ctrl | e2 | 53.4 | 58.6 | 61.3 | 61.9 | 62.3 | 63.3 | 63.3 |
| duo | cut5000 | e2 | 10.3 | 14.8 | 18.7 | 19.4 | 20.3 | 21.6 | 22.0 |
| duo | cut10000 | e2 | 20.1 | 27.9 | 34.1 | 37.6 | 40.1 | 41.3 | 42.5 |
| duo | cut12500 | e2 | 21.9 | 30.2 | 35.7 | 40.1 | 41.5 | 43.4 | 44.1 |
| duo | cut15000 | e2 | 20.6 | 28.0 | 34.7 | 38.1 | 39.8 | 41.2 | 40.8 |
| duo | cut12500-g0.9 | e2 | 26.5 | 37.0 | 43.5 | 47.6 | 50.6 | 52.0 | 52.9 |
| duo | cut12500-g0.5 | e2 | 38.9 | 49.1 | 56.2 | 61.3 | 64.0 | 64.7 | 65.9 |
| sfm | ctrl | e1 | 27.2 | 33.5 | 36.7 | 38.1 | 39.0 | 39.6 | 39.7 |
| sfm | cut5000 | e1 | 32.3 | 40.4 | 45.0 | 47.2 | 48.6 | 49.2 | 49.9 |
| sfm | cut10000 | e1 | 36.0 | 43.7 | 48.2 | 50.2 | 51.4 | 51.7 | 52.3 |
| sfm | cut12500 | e1 | 34.5 | 44.0 | 48.2 | 49.7 | 50.5 | 50.9 | 51.9 |
| sfm | cut15000 | e1 | 35.1 | 43.3 | 46.9 | 48.3 | 49.2 | 49.5 | 49.8 |
| sfm | cut10000-g0.9 | e1 | 35.6 | 43.8 | 47.9 | 49.9 | 51.2 | 51.6 | 51.7 |
| sfm | cut10000-g0.5 | e1 | 34.0 | 41.8 | 45.6 | 47.9 | 48.8 | 49.3 | 49.4 |
| sfm | ctrl | e2 | 27.3 | 33.1 | 35.5 | 36.9 | 37.7 | 38.1 | 38.3 |
| sfm | cut5000 | e2 | 32.5 | 40.5 | 44.9 | 47.3 | 48.4 | 48.9 | 49.2 |
| sfm | cut10000 | e2 | 36.2 | 43.5 | 47.8 | 49.5 | 50.7 | 51.1 | 51.5 |
| sfm | cut12500 | e2 | 34.6 | 43.3 | 47.5 | 49.0 | 49.7 | 50.1 | 51.3 |
| sfm | cut15000 | e2 | 35.4 | 42.5 | 46.0 | 47.5 | 48.0 | 48.3 | 49.3 |
| sfm | cut10000-g0.9 | e2 | 35.6 | 43.6 | 47.4 | 49.3 | 50.5 | 51.0 | 51.1 |
| sfm | cut10000-g0.5 | e2 | 34.1 | 41.3 | 45.2 | 47.2 | 48.2 | 48.8 | 49.0 |
| eflm | ctrl | e1 | 35.8 | 40.7 | 42.8 | 43.6 | 44.0 | 44.2 | 44.6 |
| eflm | cut5000 | e1 | 20.1 | 25.1 | 27.9 | 29.0 | 29.8 | 30.1 | 30.1 |
| eflm | cut10000 | e1 | 28.6 | 34.4 | 37.4 | 38.8 | 39.4 | 39.9 | 39.9 |
| eflm | cut12500 | e1 | 32.6 | 38.6 | 42.0 | 43.5 | 44.4 | 44.7 | 44.5 |
| eflm | cut15000 | e1 | 35.2 | 41.8 | 45.0 | 46.4 | 47.2 | 47.6 | 48.2 |
| eflm | cut15000-g0.9 | e1 | 36.5 | 43.1 | 46.0 | 47.5 | 48.2 | 48.6 | 48.7 |
| eflm | cut15000-g0.5 | e1 | 38.3 | 43.9 | 46.8 | 48.1 | 48.8 | 49.1 | 49.2 |
| eflm | ctrl | e2 | 37.0 | 41.3 | 42.7 | 43.5 | 43.9 | 44.0 | 44.7 |
| eflm | cut5000 | e2 | 20.9 | 25.6 | 27.8 | 29.1 | 29.9 | 30.1 | 30.2 |
| eflm | cut10000 | e2 | 29.7 | 35.1 | 38.0 | 39.4 | 40.1 | 40.4 | 40.5 |
| eflm | cut12500 | e2 | 34.2 | 40.2 | 42.8 | 44.2 | 44.9 | 45.2 | 45.1 |
| eflm | cut15000 | e2 | 36.6 | 43.4 | 45.7 | 47.3 | 48.1 | 48.7 | 48.8 |
| eflm | cut15000-g0.9 | e2 | 38.3 | 44.1 | 46.9 | 48.1 | 48.8 | 49.0 | 49.1 |
| eflm | cut15000-g0.5 | e2 | 39.6 | 44.9 | 47.4 | 48.5 | 49.0 | 49.3 | 49.5 |
| replaid | ctrl | e1 | 46.4 | 48.5 | 49.4 | 50.8 | 50.3 | 51.0 | 50.4 |
| replaid | ctrl | e2 | 47.4 | 49.6 | 50.3 | 51.4 | 51.2 | 51.3 | 51.1 |
<!-- few:end -->
