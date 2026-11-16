# hbfm_self_corr_sched_sudoku — Results

How to split 20k pretraining steps of HBFM on hard Sudoku between CE and self-correction ($\gamma_t$ = share of
self-correction boards at step $t$; target `sc`, the argmax of $f_\theta(z_0)$). Complete, 2026-11-16. Design:
`EXPERIMENT.md`.

## Answer

**Train on CE alone, then switch hard to self-correction alone at 7.5k–10k steps.** The switch at 10k gives
**80.3 ± 1.3 %**, against 68.7 for `rise` and 64.2 for `ctrl`; the 75 % target is met. At the same share of
self-correction steps, every soft schedule is worse than the hard switch, on every seed.

## Board accuracy at step 20k

2000 validation boards, EMA weights, 180 sampler steps, greedy last step; 3 seeds. "SC share" is the mean of
$\gamma_t$ over the 20k steps.

| Schedule | $\gamma_t$ | SC share | Seed 1 | Seed 2 | Seed 3 | Mean ± std |
|---|---|---:|---:|---:|---:|---:|
| `ctrl` | 0 (CE only) | 0 | 66.0 | 62.3 | 64.5 | 64.2 ± 1.8 |
| `rise` | cosine 0 → 1 over 2.5k–20k | 0.44 | 74.1 | 65.5 | 66.4 | 68.7 ± 4.7 |
| `step5000` | 0, then 1 from 5k | 0.75 | 79.3 | 74.2 | 75.0 | 76.2 ± 2.7 |
| `step7500` | 0, then 1 from 7.5k | 0.625 | 81.3 | 78.2 | 79.8 | 79.8 ± 1.5 |
| **`step10000`** | 0, then 1 from 10k | 0.5 | 81.7 | 79.1 | 80.2 | **80.3 ± 1.3** |
| `step12500` | 0, then 1 from 12.5k | 0.375 | 80.2 | 78.5 | 77.9 | 78.9 ± 1.2 |
| `step15000` | 0, then 1 from 15k | 0.25 | 77.3 | 75.8 | 75.4 | 76.2 ± 1.0 |
| `cos7500to12500` | cosine 0 → 1 over 7.5k–12.5k | 0.5 | 79.9 | 77.6 | 79.0 | 78.9 ± 1.1 |
| `cos5000to15000` | cosine 0 → 1 over 5k–15k | 0.5 | 79.0 | 73.4 | 74.4 | 75.6 ± 3.0 |
| `g067from5000` | 0, then 2/3 from 5k | 0.5 | 72.3 | 65.5 | 65.6 | 67.8 ± 3.9 |
| `g075from10000` | 0, then 0.75 from 10k | 0.375 | 76.6 | 74.5 | 74.2 | 75.1 ± 1.3 |
| `g050from5000` | 0, then 0.5 from 5k | 0.375 | 65.8 | 61.6 | 60.4 | 62.6 ± 2.9 |

## Findings

- **The switch step peaks at 7.5k–10k.** 7.5k and 10k tie (10k ahead by 0.4–0.9 per seed, under one cell's
  noise). An earlier switch corrects drafts that are mostly wrong and saturates lower; a later one leaves too
  few self-correction steps (`step15000` is still rising at 20k).
- **Mixing the two losses costs accuracy, more the longer it lasts.** Against the hard switch of the same share:
  the 5k-wide cosine loses 1.2–1.8 points, the 10k-wide cosine 2.7–5.8, the constant mixes 3.6–17.5.
- **The share does not explain it.** `g067from5000` has `step10000`'s share and is 9–15 points lower; `g050from5000`
  ends at `ctrl`'s level. Keeping a quarter of the boards on CE after 10k (`g075from10000`) costs 4.6–6.0 points
  against `step10000`.
- **While $\gamma_t$ is near 0.5 the model is worse than `ctrl`:** at 10k both cosines score 43–48 against `ctrl`'s
  52–57, then recover once $\gamma_t$ reaches 1.
- **Possible cause (untested):** on CE boards the digits in $z_t$ are right, on self-correction boards some are
  the model's own errors; trained on both, the model cannot tell which to trust. A bridge flag as model input
  would test it.

## Caveats

- **No test split.** The dataset has only train (48k) and validation (2k) boards, with no overlap. The schedules
  were compared and chosen on the same 2000 boards, so 80.3 is slightly optimistic for unseen boards. Each
  number is one sampler pass (about ±0.9).
- **Forked runs.** Each cell resumes `ctrl`'s checkpoint of its seed (`../hbfm_self_corr_pretrain_sudoku`) at
  the last 2.5k step before $\gamma_t$ leaves 0. The random state is not restored, so a cell matches `ctrl`
  exactly up to the fork and in distribution after it (checked by the smoke stage). A run from scratch with
  `SELF_CORRECTION_RAMP='[10000,10000]'` is the same procedure.

## Appendix: accuracy at every scored checkpoint (`report.py`)

<!-- report:begin -->
| γ curve | seed | 5k | 10k | 15k | 20k |
|---|---|---:|---:|---:|---:|
| ctrl | 1 | 33.6 | 56.1 | 66.1 | 66.0 |
| ctrl | 2 | 32.1 | 56.6 | 62.8 | 62.3 |
| ctrl | 3 | 29.1 | 51.8 | 63.2 | 64.5 |
| rise | 1 | 18.6 | 43.8 | 63.1 | 74.1 |
| rise | 2 | 18.8 | 37.5 | 53.1 | 65.5 |
| rise | 3 | 21.5 | 41.2 | 56.9 | 66.4 |
| step5000 | 1 | 33.6 | 66.6 | 74.9 | 79.3 |
| step5000 | 2 | 32.1 | 65.1 | 72.0 | 74.2 |
| step5000 | 3 | 29.1 | 64.8 | 70.9 | 75.0 |
| step7500 | 1 |  | 66.1 | 78.3 | 81.3 |
| step7500 | 2 |  | 66.3 | 75.1 | 78.2 |
| step7500 | 3 |  | 65.2 | 76.2 | 79.8 |
| step10000 | 1 |  | 56.1 | 79.0 | 81.7 |
| step10000 | 2 |  | 56.6 | 75.8 | 79.1 |
| step10000 | 3 |  | 51.8 | 76.0 | 80.2 |
| step12500 | 1 |  |  | 72.2 | 80.2 |
| step12500 | 2 |  |  | 70.1 | 78.5 |
| step12500 | 3 |  |  | 70.2 | 77.9 |
| step15000 | 1 |  |  | 66.1 | 77.3 |
| step15000 | 2 |  |  | 62.8 | 75.8 |
| step15000 | 3 |  |  | 63.2 | 75.4 |
| g050from5000 | 1 | 33.6 | 54.2 | 61.7 | 65.8 |
| g050from5000 | 2 | 32.1 | 49.6 | 56.9 | 61.6 |
| g050from5000 | 3 | 29.1 | 51.6 | 56.8 | 60.4 |
| g067from5000 | 1 | 33.6 | 59.2 | 67.4 | 72.3 |
| g067from5000 | 2 | 32.1 | 55.2 | 61.9 | 65.5 |
| g067from5000 | 3 | 29.1 | 57.0 | 62.0 | 65.6 |
| g075from10000 | 1 |  | 56.1 | 74.2 | 76.6 |
| g075from10000 | 2 |  | 56.6 | 70.5 | 74.5 |
| g075from10000 | 3 |  | 51.8 | 71.7 | 74.2 |
| cos5000to15000 | 1 | 33.6 | 47.9 | 72.3 | 79.0 |
| cos5000to15000 | 2 | 32.1 | 44.6 | 67.0 | 73.4 |
| cos5000to15000 | 3 | 29.1 | 45.5 | 65.8 | 74.4 |
| cos7500to12500 | 1 |  | 45.9 | 75.7 | 79.9 |
| cos7500to12500 | 2 |  | 43.0 | 73.0 | 77.6 |
| cos7500to12500 | 3 |  | 45.0 | 75.2 | 79.0 |

| γ curve | seeds at 20k | mean at 20k | std | − ctrl, per seed | − rise, per seed |
|---|---|---:|---:|---|---|
| ctrl | 1,2,3 | 64.2 | 1.8 |  |  |
| rise | 1,2,3 | 68.7 | 4.7 | 1: +8.1 / 2: +3.2 / 3: +2.0 |  |
| step5000 | 1,2,3 | 76.2 | 2.7 | 1: +13.3 / 2: +11.9 / 3: +10.5 | 1: +5.2 / 2: +8.8 / 3: +8.6 |
| step7500 | 1,2,3 | 79.8 | 1.5 | 1: +15.3 / 2: +16.0 / 3: +15.3 | 1: +7.2 / 2: +12.8 / 3: +13.3 |
| step10000 | 1,2,3 | 80.3 | 1.3 | 1: +15.7 / 2: +16.8 / 3: +15.8 | 1: +7.6 / 2: +13.7 / 3: +13.8 |
| step12500 | 1,2,3 | 78.9 | 1.2 | 1: +14.3 / 2: +16.2 / 3: +13.5 | 1: +6.2 / 2: +13.0 / 3: +11.5 |
| step15000 | 1,2,3 | 76.2 | 1.0 | 1: +11.4 / 2: +13.5 / 3: +11.0 | 1: +3.2 / 2: +10.3 / 3: +9.0 |
| g050from5000 | 1,2,3 | 62.6 | 2.9 | 1: -0.1 / 2: -0.7 / 3: -4.1 | 1: -8.2 / 2: -3.9 / 3: -6.0 |
| g067from5000 | 1,2,3 | 67.8 | 3.9 | 1: +6.3 / 2: +3.2 / 3: +1.2 | 1: -1.8 / 2: +0.0 / 3: -0.8 |
| g075from10000 | 1,2,3 | 75.1 | 1.3 | 1: +10.6 / 2: +12.2 / 3: +9.8 | 1: +2.5 / 2: +9.0 / 3: +7.8 |
| cos5000to15000 | 1,2,3 | 75.6 | 3.0 | 1: +13.1 / 2: +11.1 / 3: +9.9 | 1: +5.0 / 2: +8.0 / 3: +8.0 |
| cos7500to12500 | 1,2,3 | 78.9 | 1.1 | 1: +14.0 / 2: +15.3 / 3: +14.6 | 1: +5.8 / 2: +12.2 / 3: +12.6 |
<!-- report:end -->
