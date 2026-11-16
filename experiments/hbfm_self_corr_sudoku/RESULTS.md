# hbfm_self_corr_sudoku — Results

Fine-tuning the 59 % HBFM checkpoint on bridges toward wrong predictions, with the CE still against the
data. Design and hypothesis in `EXPERIMENT.md`. Regenerate the tables with `python report.py`. Accuracy is
the share of the 2000 hard validation boards solved (exact velocity, top_k_v −1, 180 steps, greedy last
step). One cell's accuracy has a binomial standard error of about 1 point, and the seeds differ far more
than that, so compare arms within a seed.

**Status (2026-11-10 01:20): complete. Every cell has finished and been scored at the end of its
schedule, and the fix-versus-break diagnostic has run on every end-of-schedule checkpoint at LR 1e-4 and
3e-4. The hypothesis holds for `sc` and `scs`, the two arms whose bridge runs toward the model's own
current prediction.**

- **Best setting:** `sc` at LR 3e-4 with the cosine ending at step 10k scores 72.2 ± 5.4 %. The
  pre-trained model scores 59.1 ± 7.5, and the control on the same schedule 58.7. The 5k schedule ties
  it (71.7) at half the cost.
- **Board accuracy:** on every seed of every 3e-4 schedule, `sc` and `scs` beat the control by 8.7–19.2
  points and stay 10–13 points above the pre-trained mean. At 1e-4 (20k steps) the margin over the
  control is 4.5–8.5.
- **Cells:** they fix more wrong cells than the control on every seed of every schedule. On the 5k
  schedule they also break fewer. On the longer schedules the control breaks fewer as it memorizes the
  training boards, and `sc` or `scs` break up to 0.16 more per board on some seeds, against 0.6–1.7 more
  fixes.
- **What does not work:** random wrong digits (`scr`) match the control. A fixed 5k-step predictor
  (`sc5k`) helps only on the 5k schedule (67.5). It then collapses, to 61.6 on the 10k schedule and 52.9
  on the 20k one, because the model stops trusting the bridge.
- **Open:** why the gain fades after step 10k, and whether it comes from matching the sampler's states
  or from the loss landing on hard cells.

## Reading

Final scores at LR 1e-4, step 20k, as the mean over three seeds of the share of boards solved. The
pre-trained mean is 59.1.

| arm | the bridge runs toward | step 5k | step 20k (final) | final minus `ctrl`, seeds 1 / 2 / 3 |
|---|---|---:|---:|---|
| `ctrl` | the data | 60.5 | 58.6 | |
| `sc` | argmax of the model at $z_0$ | 69.3 | **64.8** | +5.3 / +8.5 / +4.9 |
| `scs` | softmax-weighted word directions | 68.2 | **64.4** | +4.5 / +7.7 / +5.3 |
| `scr` | a random wrong digit on 15 % of blanks | 61.7 | 58.5 | +0.1 / −1.0 / +0.6 |
| `sc5k` | argmax of the fixed 5k checkpoint | 66.7 | 46.8 | −16.4 / −7.1 / −11.8 |

- **At LR 1e-4, `sc` and `scs` meet the criterion in `EXPERIMENT.md`.**
  - *Board accuracy:* they beat the control on every seed, by 4.5–8.5 points. They are also 5.6 and 5.3
    points above the pre-trained mean.
  - *Cells:* compared with both the control and the pre-trained model, the sampler fixes more wrong cells.
    It breaks fewer right cells than the pre-trained model on every seed. Against the control, `sc` breaks
    fewer on seeds 1 and 2 and 0.12 more per board on seed 3, which is about noise level. `scs` breaks
    within 0.07 of the control on every seed. See
    [Fixes and breaks after fine-tuning](#fixes-and-breaks-after-fine-tuning-lr-1e-4-step-20k).
- **Random wrong digits do nothing.** `scr` ends within 1 point of the control on every seed, and its cell
  counts match the control's.
- **More training on the data bridge does not help.** `ctrl` ends 0.6 below the pre-trained model at 1e-4.
  At 3e-4 with the cosine ending at step 5k it ends 0.8 above.
- **The gain peaks at step 5000–10000, then partly fades.** From step 5k to 20k, `sc` at 1e-4 loses
  4.5 points and the control loses 1.9. Lower LRs end higher: `sc` reaches 66.5 at 3e-5 (3 seeds). On
  seed 1 it reaches 75.3 at 1e-5, against 70.8 at 1e-4.
- **`sc5k` collapses because the model stops trusting the bridge state.** The evidence is below. It ends
  below the pre-trained model on every seed.
- **At LR 3e-4, the 5k schedule already gives the full gain.** These are end-of-schedule scores,
  as 3-seed means, with the cosine ending at step 5k:

  | arm | final | final minus `ctrl`, seeds 1 / 2 / 3 | the 20k run at step 5k |
  |---|---:|---|---:|
  | `ctrl` | 59.9 | | 58.2 |
  | `sc` | **71.7** | +10.6 / +13.6 / +11.1 | 71.2 |
  | `scs` | 70.4 | +8.7 / +11.8 / +11.0 | 71.0 |
  | `sc5k` | 67.5 | +6.0 / +12.1 / +4.7 | – |

  - At the cell level, `sc` beats the control on every seed in all three counts: 0.61–1.37 more fixed,
    0.11–0.93 fewer broken and 0.34–0.46 fewer wrong at the origin. See
    [the 5k-schedule diagnostic](#fixes-and-breaks-lr-3e-4-cosine-ending-at-step-5k).
  - At step 5k, the short schedule scores about the same as the 20k run.
  - `sc5k` does not collapse on the 5k schedule: it ends 8.4 above the pre-trained mean.
- **At LR 3e-4, the schedule length matters little for `sc` and `scs`, and a lot for the others.**
  End-of-schedule scores, as 3-seed means unless marked (pre-trained: 66.5 / 51.5 / 59.4 on seeds
  1 / 2 / 3, mean 59.1):

  | arm | cosine ends at 5k | 10k | 20k | 10k minus `ctrl`, seeds 1 / 2 / 3 | 20k minus `ctrl`, seeds 1 / 2 / 3 |
  |---|---:|---:|---:|---|---|
  | `ctrl` | 59.9 | 58.7 | 55.6 | | |
  | `sc` | 71.7 | **72.2** | 70.5 | +12.2 / +15.0 / +13.3 | +12.4 / +19.2 / +13.1 |
  | `scs` | 70.4 | 71.2 | 69.4 | +11.2 / +15.2 / +11.0 | +12.1 / +17.6 / +11.8 |
  | `sc5k` | 67.5 | 61.6 | 52.9 | +0.6 / +7.1 / +1.0 | −6.4 / +2.7 / −4.2 |
  | `scr` | – | – | 55.0 | | −1.8 / +1.5 / −1.3 |

  - **The 5k and 10k schedules tie.** Going from the 5k to the 10k schedule changes `sc` by 0.0 / +0.5 /
    +1.2 on seeds 1 / 2 / 3 and `scs` by +0.9 / +2.5 / −1.1. The standard error of one such difference
    is about 1.4 points. Both beat the 20k schedule: from 10k to 20k, `sc` changes by −2.2 / −0.3 / −2.9
    and `scs` by −1.5 / −2.1 / −1.9.
  - The control loses more the longer it trains: +0.8, −0.4 and −3.6 against the pre-trained mean.
    `scr` at 20k is no better (−4.1). So the margin of `sc` over the control grows with the schedule
    mostly because the control degrades.
  - Ending the cosine at 10k does not keep the peak of the 20k run: at step 10k the 20k run of `sc`
    scored 79.8 / 69.7 / 72.1 (mean 73.8), against 78.1 / 67.5 / 71.1 (mean 72.2) for the 10k schedule at
    its end.
  - `sc5k` collapses on the 10k schedule: it ends at 61.6, against 67.5 on the 5k schedule, lower by
    4.8–7.0 on every seed. The same runs scored 67.7 at step 5k, so as at 1e-4 the drop comes after
    step 5k. On the 20k schedule it keeps falling: 67.8, 64.9, 59.3 and 52.9 at steps 5k, 10k, 15k and
    20k (3-seed means). It ends 6.2 below the pre-trained mean and 2.7 below the control.
  - At the cell level, `sc` beats the control on every seed of every schedule: fewer wrong at the
    origin, more fixed, fewer wrong at the end. It breaks fewer cells, or at most 0.07 more per board. See
    [Fixes and breaks across schedules](#fixes-and-breaks-across-schedules-lr-3e-4).
  - `sc` at 1e-3 scored 67.1 at step 5k on seed 1, against 78.1 at 3e-4. The user cancelled all 1e-3
    cells on Nov 9, so this single point is the only evidence on 1e-3.

### Mechanism

Before running this, I expected `sc` to do little, because the model makes few errors on training boards.
That prediction was wrong. What the diagnostic shows:

1. **`sc` trains the model to correct bridges that point at its own wrong answers.** On validation boards,
   the bridge runs toward the model's own argmax at the origin, and the bridge score measures the share
   of its wrong cells the model gets right at heat time 2.3.
   - At LR 1e-4, step 20k, the control falls from the pre-trained 0.39–0.41 to 0.33, and `sc` rises to
     0.40–0.46.
   - At LR 3e-4 with the 5k schedule, the control is at 0.36–0.38 and `sc` at 0.48–0.54.

   This is the exposure-bias effect `setup.md` predicts. At the cell level it means 0.4 (1e-4, 20k) to
   1.0 (3e-4, 5k) more cells per board fixed by the sampler than the control fixes.
2. **Random wrong digits are not a substitute.** `scr` sees nearly as many wrong cells per training board
   as `sc5k` (7.65 against 9.14) and far more than `sc`, yet does nothing. So the gain needs wrong answers the model
   itself would give, not just a count of wrong cells. Two explanations remain that this data does not
   separate:
   - The states match what the sampler visits.
   - The loss lands on the cells the model finds hard.
3. **`sc5k` learns to ignore the bridge.** On the data bridge, the bridge points at the right word. Still,
   on cells it got wrong at the origin, `sc5k` answers right in only 39–44 % of them at heat time 0.4,
   against 73–98 % for the other models. At heat time 2.3 it answers right in 80–87 % of them, against
   100 %.
   - This is the "nothing new to learn from the state" risk in `EXPERIMENT.md`. Its training bridges point
     at a fixed set of plausible wrong words, about 9 per training board, so the state is unreliable on
     exactly the hard cells.
   - Its sampler then loses its sequential commitment. It ends with as many wrong cells as the control
     (6.46 per board against 6.57), but they are spread over more boards: 11.7 per failed board against
     about 15. So it fails 55 % of boards.
   - The distrust builds with training. On the 5k schedule at 3e-4, `sc5k` answers right in 65–72 % of
     those cells at heat time 0.4, against 90–95 % for the control, and in all of them at 2.3. It still
     gains 8.4 points there.
4. **The fade comes with fewer training-board errors at both LRs, but the count alone does not explain
   it.**
   All fine-tunes memorize the training boards: by step 20k, their 3-seed means are 0–0.5 wrong cells at
   the origin (at most 1.35 on one seed), against 1.89 before. Over the course of fine-tuning, these are
   the wrong cells per training board at the origin, on seed 1 (pre-trained: 1.49):

   | | step 2.5k | 5k | 10k | 15k | 20k |
   |---|---:|---:|---:|---:|---:|
   | `ctrl` 1e-4 | 0.86 | 0.35 | 0.04 | | 0.00 |
   | `sc` 1e-4 | 1.39 | 1.22 | 0.76 | | 0.11 |
   | `sc` 3e-4 | 2.15 | 2.93 | 2.79 | 1.79 | 1.25 |
   | boards solved, `sc` 3e-4 seed 1 | 74.3 | 78.1 | 79.8 | 78.1 | 75.9 |

   - **At 1e-4:** `sc` peaks on seed 1 at step 5k (76.4) and falls to 70.8 by step 20k. Over the same
     steps its training-board errors fall from 1.22 to 0.11, so in the second half its bridge is mostly
     the data bridge. This fits starvation but does not prove it.
   - **Memorization:** `sc` keeps more training-board errors than the control at every step, so
     self-correction slows memorization at the origin. At 3e-4 it even raises the errors above the
     pre-trained level, which keeps supplying its own wrong cells.
   - **At 3e-4:** seed 1 turns at step 10k, and from there its training-board errors fall from 2.79 to
     1.25 while its score falls from 79.8 to 75.9. So at both LRs the fall comes with fewer wrong cells
     to train on.
   - **But the count does not set the turning point.** At 1e-4, `sc` was at its peak with 1.22 errors per
     training board. At 3e-4 it was already falling with 1.79. So either what matters is the trend rather
     than the count, or something else drives the fall, such as the same slow decline the control shows
     from more fitting of the training boards. These data cannot tell the two apart.
   - These counts come from the EMA weights. The targets come from the online weights, which memorize
     sooner, so the counts are upper bounds.

## Board accuracy

The block below has five tables:

1. One row per cell.
2. Means over seeds, only at steps that all seeds of the cell have scored.
3. The score at the end of each cell's schedule.
4. `diag.py` on the end-of-schedule checkpoints, per seed, in cells per board on 512 boards.
5. Table 4's means over seeds.

Blank means not scored. In tables 4 and 5:

- `net` is fixed minus broken.
- `failed:` columns are means over the boards the sampler fails.
- `train:` columns are on 512 training boards.

<!-- report:begin -->
| arm | LR | schedule | seed | pre-trained | 2.5k | 5k | 7.5k | 10k | 12.5k | 15k | 17.5k | 20k |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl | 1e-4 | cosine | 1 | 66.5 | 68.3 | 67.8 | 67.3 | 66.2 | 65.9 | 65.8 | 65.8 | 65.5 |
| ctrl | 1e-4 | cosine | 2 | 51.5 | 53.6 | 53.6 | 53.6 | 52.8 |  | 52.8 |  | 53.3 |
| ctrl | 1e-4 | cosine | 3 | 59.4 | 60.3 | 60.0 | 58.7 | 58.1 |  | 57.8 |  | 56.9 |
| ctrl | 3e-4 | cosine | 1 | 66.5 | 66.3 | 65.2 | 63.5 | 64.0 |  | 63.3 |  | 63.5 |
| ctrl | 3e-4 | cosine | 2 | 51.5 | 50.7 | 50.7 | 51.0 | 49.9 |  | 48.8 |  | 48.0 |
| ctrl | 3e-4 | cosine | 3 | 59.4 | 58.8 | 58.6 | 56.9 | 56.8 |  | 55.9 |  | 55.1 |
| ctrl | 3e-4 | cosine-10k | 1 | 66.5 | 66.2 | 65.8 |  | 66.0 |  |  |  |  |
| ctrl | 3e-4 | cosine-10k | 2 | 51.5 |  | 51.2 |  | 52.5 |  |  |  |  |
| ctrl | 3e-4 | cosine-10k | 3 | 59.4 |  | 58.6 |  | 57.8 |  |  |  |  |
| ctrl | 3e-4 | cosine-5k | 1 | 66.5 |  | 67.5 |  |  |  |  |  |  |
| ctrl | 3e-4 | cosine-5k | 2 | 51.5 |  | 53.4 |  |  |  |  |  |  |
| ctrl | 3e-4 | cosine-5k | 3 | 59.4 |  | 58.8 |  |  |  |  |  |  |
| sc | 1e-5 | cosine | 1 | 66.5 | 71.5 | 74.6 | 75.6 | 75.9 | 75.8 | 75.7 | 75.4 | 75.3 |
| sc | 3e-5 | cosine | 1 | 66.5 | 72.2 | 74.9 | 75.4 | 74.5 | 73.6 | 73.1 | 72.4 | 72.2 |
| sc | 3e-5 | cosine | 2 | 51.5 | 59.5 | 63.6 | 65.2 | 65.5 | 65.4 | 64.8 |  | 64.6 |
| sc | 3e-5 | cosine | 3 | 59.4 | 63.9 | 65.1 | 64.9 | 64.0 | 64.2 | 63.5 |  | 62.5 |
| sc | 1e-4 | cosine | 1 | 66.5 | 73.7 | 76.4 | 76.3 | 74.8 | 73.8 | 72.4 | 71.2 | 70.8 |
| sc | 1e-4 | cosine | 2 | 51.5 | 60.9 | 64.5 | 65.1 | 65.5 | 64.0 | 62.7 |  | 61.8 |
| sc | 1e-4 | cosine | 3 | 59.4 | 64.8 | 66.9 | 65.8 | 64.8 | 63.3 | 62.9 |  | 61.8 |
| sc | 3e-4 | cosine | 1 | 66.5 | 74.3 | 78.1 | 79.5 | 79.8 | 78.9 | 78.1 | 76.8 | 75.9 |
| sc | 3e-4 | cosine | 2 | 51.5 | 61.6 | 66.3 | 68.2 | 69.7 | 70.3 | 69.1 |  | 67.2 |
| sc | 3e-4 | cosine | 3 | 59.4 | 67.5 | 69.2 | 70.7 | 72.0 | 71.7 | 71.2 |  | 68.2 |
| sc | 3e-4 | cosine-10k | 1 | 66.5 | 74.9 | 78.2 |  | 78.1 |  |  |  |  |
| sc | 3e-4 | cosine-10k | 2 | 51.5 |  | 66.1 |  | 67.5 |  |  |  |  |
| sc | 3e-4 | cosine-10k | 3 | 59.4 |  | 69.7 |  | 71.0 |  |  |  |  |
| sc | 3e-4 | cosine-5k | 1 | 66.5 |  | 78.1 |  |  |  |  |  |  |
| sc | 3e-4 | cosine-5k | 2 | 51.5 |  | 67.0 |  |  |  |  |  |  |
| sc | 3e-4 | cosine-5k | 3 | 59.4 |  | 69.9 |  |  |  |  |  |  |
| sc | 1e-3 | cosine | 1 | 66.5 | 67.2 | 67.1 |  |  |  |  |  |  |
| sc5k | 1e-4 | cosine | 1 | 66.5 | 73.4 | 71.8 | 67.2 | 63.4 | 59.4 | 55.2 |  | 49.1 |
| sc5k | 1e-4 | cosine | 2 | 51.5 | 62.7 | 64.6 | 61.1 | 58.4 | 55.3 | 51.2 |  | 46.2 |
| sc5k | 1e-4 | cosine | 3 | 59.4 | 65.6 | 63.6 | 59.1 | 55.5 | 52.6 | 49.2 |  | 45.1 |
| sc5k | 3e-4 | cosine | 1 | 66.5 |  | 73.9 |  | 70.8 |  | 64.3 |  | 57.1 |
| sc5k | 3e-4 | cosine | 2 | 51.5 |  | 65.2 |  | 62.9 |  | 57.6 |  | 50.7 |
| sc5k | 3e-4 | cosine | 3 | 59.4 |  | 64.3 |  | 61.1 |  | 56.0 |  | 50.9 |
| sc5k | 3e-4 | cosine-10k | 1 | 66.5 |  | 73.9 |  | 66.5 |  |  |  |  |
| sc5k | 3e-4 | cosine-10k | 2 | 51.5 |  | 64.6 |  | 59.6 |  |  |  |  |
| sc5k | 3e-4 | cosine-10k | 3 | 59.4 |  | 64.5 |  | 58.8 |  |  |  |  |
| sc5k | 3e-4 | cosine-5k | 1 | 66.5 |  | 73.5 |  |  |  |  |  |  |
| sc5k | 3e-4 | cosine-5k | 2 | 51.5 |  | 65.5 |  |  |  |  |  |  |
| sc5k | 3e-4 | cosine-5k | 3 | 59.4 |  | 63.5 |  |  |  |  |  |  |
| scr | 1e-4 | cosine | 1 | 66.5 | 69.2 | 68.9 | 68.2 | 67.8 | 67.5 | 67.0 |  | 65.6 |
| scr | 1e-4 | cosine | 2 | 51.5 | 55.1 | 55.0 | 53.9 | 52.8 | 53.8 | 53.1 |  | 52.3 |
| scr | 1e-4 | cosine | 3 | 59.4 | 60.9 | 61.1 | 60.0 | 59.3 | 59.2 | 58.1 |  | 57.5 |
| scr | 3e-4 | cosine | 1 | 66.5 | 67.4 | 67.2 | 66.0 | 66.1 |  | 64.5 |  | 61.7 |
| scr | 3e-4 | cosine | 2 | 51.5 | 52.8 | 52.1 | 52.0 | 51.7 |  | 50.7 |  | 49.5 |
| scr | 3e-4 | cosine | 3 | 59.4 | 60.2 | 59.6 |  | 57.0 |  | 55.1 |  | 53.8 |
| scs | 3e-5 | cosine | 1 | 66.5 | 71.9 | 73.9 | 73.9 | 73.2 | 72.6 | 71.8 |  | 70.6 |
| scs | 3e-5 | cosine | 2 | 51.5 | 58.7 | 62.8 | 64.1 | 63.9 | 63.8 | 63.6 |  | 63.7 |
| scs | 3e-5 | cosine | 3 | 59.4 | 63.2 | 65.0 | 64.8 | 64.2 | 63.4 | 62.7 |  | 62.5 |
| scs | 1e-4 | cosine | 1 | 66.5 | 73.4 | 75.0 | 75.0 | 74.1 | 73.1 | 72.1 |  | 70.0 |
| scs | 1e-4 | cosine | 2 | 51.5 | 59.1 | 63.5 | 64.7 | 64.6 | 64.3 | 63.1 |  | 61.0 |
| scs | 1e-4 | cosine | 3 | 59.4 | 64.5 | 66.0 | 64.4 | 64.3 | 63.3 | 62.8 |  | 62.2 |
| scs | 3e-4 | cosine | 1 | 66.5 | 72.9 | 77.5 | 79.1 | 79.7 |  | 78.0 |  | 75.6 |
| scs | 3e-4 | cosine | 2 | 51.5 | 60.6 | 65.6 | 67.4 | 67.8 |  | 67.0 |  | 65.6 |
| scs | 3e-4 | cosine | 3 | 59.4 | 65.8 | 69.8 |  | 70.9 |  | 69.3 |  | 66.9 |
| scs | 3e-4 | cosine-10k | 1 | 66.5 |  | 77.2 |  | 77.1 |  |  |  |  |
| scs | 3e-4 | cosine-10k | 2 | 51.5 |  | 66.0 |  | 67.7 |  |  |  |  |
| scs | 3e-4 | cosine-10k | 3 | 59.4 |  | 69.6 |  | 68.8 |  |  |  |  |
| scs | 3e-4 | cosine-5k | 1 | 66.5 |  | 76.2 |  |  |  |  |  |  |
| scs | 3e-4 | cosine-5k | 2 | 51.5 |  | 65.2 |  |  |  |  |  |  |
| scs | 3e-4 | cosine-5k | 3 | 59.4 |  | 69.8 |  |  |  |  |  |  |

| arm | LR | schedule | seeds | pre-trained | 2.5k | 5k | 7.5k | 10k | 12.5k | 15k | 17.5k | 20k |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl | 1e-4 | cosine | 1,2,3 | 59.1 | 60.8 | 60.5 | 59.9 | 59.0 |  | 58.8 |  | 58.6 |
| ctrl | 3e-4 | cosine | 1,2,3 | 59.1 | 58.6 | 58.2 | 57.1 | 56.9 |  | 56.0 |  | 55.6 |
| ctrl | 3e-4 | cosine-10k | 1,2,3 | 59.1 |  | 58.5 |  | 58.7 |  |  |  |  |
| ctrl | 3e-4 | cosine-5k | 1,2,3 | 59.1 |  | 59.9 |  |  |  |  |  |  |
| sc | 1e-5 | cosine | 1 | 66.5 | 71.5 | 74.6 | 75.6 | 75.9 | 75.8 | 75.7 | 75.4 | 75.3 |
| sc | 3e-5 | cosine | 1,2,3 | 59.1 | 65.2 | 67.9 | 68.5 | 68.0 | 67.7 | 67.1 |  | 66.5 |
| sc | 1e-4 | cosine | 1,2,3 | 59.1 | 66.5 | 69.3 | 69.1 | 68.4 | 67.0 | 66.0 |  | 64.8 |
| sc | 3e-4 | cosine | 1,2,3 | 59.1 | 67.8 | 71.2 | 72.8 | 73.8 | 73.6 | 72.8 |  | 70.5 |
| sc | 3e-4 | cosine-10k | 1,2,3 | 59.1 |  | 71.3 |  | 72.2 |  |  |  |  |
| sc | 3e-4 | cosine-5k | 1,2,3 | 59.1 |  | 71.7 |  |  |  |  |  |  |
| sc | 1e-3 | cosine | 1 | 66.5 | 67.2 | 67.1 |  |  |  |  |  |  |
| sc5k | 1e-4 | cosine | 1,2,3 | 59.1 | 67.2 | 66.7 | 62.5 | 59.1 | 55.8 | 51.9 |  | 46.8 |
| sc5k | 3e-4 | cosine | 1,2,3 | 59.1 |  | 67.8 |  | 64.9 |  | 59.3 |  | 52.9 |
| sc5k | 3e-4 | cosine-10k | 1,2,3 | 59.1 |  | 67.7 |  | 61.6 |  |  |  |  |
| sc5k | 3e-4 | cosine-5k | 1,2,3 | 59.1 |  | 67.5 |  |  |  |  |  |  |
| scr | 1e-4 | cosine | 1,2,3 | 59.1 | 61.7 | 61.7 | 60.7 | 60.0 | 60.1 | 59.4 |  | 58.5 |
| scr | 3e-4 | cosine | 1,2,3 | 59.1 | 60.1 | 59.6 |  | 58.3 |  | 56.8 |  | 55.0 |
| scs | 3e-5 | cosine | 1,2,3 | 59.1 | 64.6 | 67.2 | 67.6 | 67.1 | 66.6 | 66.0 |  | 65.6 |
| scs | 1e-4 | cosine | 1,2,3 | 59.1 | 65.7 | 68.2 | 68.0 | 67.7 | 66.9 | 66.0 |  | 64.4 |
| scs | 3e-4 | cosine | 1,2,3 | 59.1 | 66.4 | 71.0 |  | 72.8 |  | 71.5 |  | 69.4 |
| scs | 3e-4 | cosine-10k | 1,2,3 | 59.1 |  | 71.0 |  | 71.2 |  |  |  |  |
| scs | 3e-4 | cosine-5k | 1,2,3 | 59.1 |  | 70.4 |  |  |  |  |  |  |

| arm | LR | schedule | seeds | pre-trained (same seeds) | final (end of schedule) | change |
|---|---|---|---|---:|---:|---:|
| ctrl | 1e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 58.6 ± 6.3 | -0.6 |
| ctrl | 3e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 55.6 ± 7.8 | -3.6 |
| ctrl | 3e-4 | cosine-10k | 1,2,3 | 59.1 ± 7.5 | 58.7 ± 6.8 | -0.4 |
| ctrl | 3e-4 | cosine-5k | 1,2,3 | 59.1 ± 7.5 | 59.9 ± 7.1 | +0.8 |
| sc | 1e-5 | cosine | 1 | 66.5 | 75.3 | +8.8 |
| sc | 3e-5 | cosine | 1,2,3 | 59.1 ± 7.5 | 66.5 ± 5.0 | +7.3 |
| sc | 1e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 64.8 ± 5.2 | +5.6 |
| sc | 3e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 70.5 ± 4.8 | +11.3 |
| sc | 3e-4 | cosine-10k | 1,2,3 | 59.1 ± 7.5 | 72.2 ± 5.4 | +13.1 |
| sc | 3e-4 | cosine-5k | 1,2,3 | 59.1 ± 7.5 | 71.7 ± 5.8 | +12.5 |
| sc5k | 1e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 46.8 ± 2.1 | -12.3 |
| sc5k | 3e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 52.9 ± 3.6 | -6.2 |
| sc5k | 3e-4 | cosine-10k | 1,2,3 | 59.1 ± 7.5 | 61.6 ± 4.3 | +2.5 |
| sc5k | 3e-4 | cosine-5k | 1,2,3 | 59.1 ± 7.5 | 67.5 ± 5.3 | +8.4 |
| scr | 1e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 58.5 ± 6.7 | -0.7 |
| scr | 3e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 55.0 ± 6.2 | -4.1 |
| scs | 3e-5 | cosine | 1,2,3 | 59.1 ± 7.5 | 65.6 ± 4.4 | +6.5 |
| scs | 1e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 64.4 ± 4.9 | +5.3 |
| scs | 3e-4 | cosine | 1,2,3 | 59.1 ± 7.5 | 69.4 ± 5.4 | +10.2 |
| scs | 3e-4 | cosine-10k | 1,2,3 | 59.1 ± 7.5 | 71.2 ± 5.2 | +12.1 |
| scs | 3e-4 | cosine-5k | 1,2,3 | 59.1 ± 7.5 | 70.4 ± 5.5 | +11.3 |

| arm | LR | schedule | seed | solved % | wrong at origin | fixed | broken | net | failed: wrong at origin | failed: fixed | failed: broken | train: wrong at origin | train: solved % |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pre-trained | - | - | 1 | 61.1 | 7.44 | 3.71 | 2.47 | 1.24 | 11.95 | 2.37 | 6.37 | 1.49 | 91.8 |
| pre-trained | - | - | 2 | 51.6 | 9.09 | 5.03 | 2.98 | 2.05 | 12.22 | 3.83 | 6.16 | 3.12 | 79.3 |
| pre-trained | - | - | 3 | 62.1 | 7.98 | 4.25 | 2.52 | 1.72 | 12.48 | 2.62 | 6.66 | 1.05 | 93.8 |
| ctrl | 1e-4 | cosine | 1 | 60.5 | 8.72 | 4.25 | 1.45 | 2.80 | 14.31 | 2.99 | 3.68 | 0.00 | 100.0 |
| ctrl | 1e-4 | cosine | 2 | 47.9 | 10.27 | 5.00 | 2.07 | 2.92 | 13.90 | 3.79 | 3.98 | 0.01 | 100.0 |
| ctrl | 1e-4 | cosine | 3 | 58.2 | 9.15 | 4.35 | 1.63 | 2.71 | 14.59 | 3.10 | 3.91 | 0.00 | 100.0 |
| ctrl | 3e-4 | cosine | 1 | 61.7 | 8.62 | 4.14 | 1.24 | 2.90 | 14.46 | 2.75 | 3.24 | 0.00 | 100.0 |
| ctrl | 3e-4 | cosine | 2 | 44.5 | 10.49 | 4.66 | 2.19 | 2.46 | 13.86 | 3.34 | 3.95 | 0.00 | 100.0 |
| ctrl | 3e-4 | cosine | 3 | 56.1 | 9.32 | 4.21 | 1.51 | 2.71 | 14.73 | 3.12 | 3.43 | 0.00 | 100.0 |
| ctrl | 3e-4 | cosine-10k | 1 | 61.7 | 8.60 | 4.18 | 1.51 | 2.67 | 14.26 | 2.71 | 3.93 | 0.01 | 100.0 |
| ctrl | 3e-4 | cosine-10k | 2 | 47.9 | 10.06 | 4.63 | 2.42 | 2.21 | 14.13 | 3.73 | 4.65 | 0.12 | 99.6 |
| ctrl | 3e-4 | cosine-10k | 3 | 58.4 | 9.05 | 4.20 | 1.82 | 2.38 | 14.59 | 2.92 | 4.38 | 0.00 | 100.0 |
| ctrl | 3e-4 | cosine-5k | 1 | 63.3 | 7.94 | 3.98 | 1.75 | 2.23 | 13.39 | 2.59 | 4.76 | 0.35 | 98.8 |
| ctrl | 3e-4 | cosine-5k | 2 | 52.1 | 9.66 | 4.98 | 2.62 | 2.37 | 13.13 | 3.37 | 5.47 | 1.06 | 95.1 |
| ctrl | 3e-4 | cosine-5k | 3 | 60.7 | 8.60 | 4.20 | 2.00 | 2.20 | 14.13 | 2.90 | 5.08 | 0.11 | 100.0 |
| sc | 1e-4 | cosine | 1 | 69.1 | 8.37 | 4.68 | 1.21 | 3.46 | 14.81 | 2.84 | 3.93 | 0.11 | 100.0 |
| sc | 1e-4 | cosine | 2 | 60.9 | 9.75 | 5.65 | 1.93 | 3.72 | 14.20 | 3.69 | 4.93 | 1.35 | 99.0 |
| sc | 1e-4 | cosine | 3 | 61.3 | 9.10 | 4.59 | 1.76 | 2.83 | 14.87 | 3.20 | 4.55 | 0.01 | 100.0 |
| sc | 3e-4 | cosine | 1 | 73.6 | 8.01 | 5.04 | 1.31 | 3.73 | 14.61 | 3.32 | 4.96 | 1.25 | 98.2 |
| sc | 3e-4 | cosine | 2 | 67.2 | 9.42 | 6.11 | 1.75 | 4.35 | 13.97 | 3.88 | 5.35 | 3.10 | 95.9 |
| sc | 3e-4 | cosine | 3 | 68.4 | 8.60 | 4.94 | 1.56 | 3.38 | 14.76 | 3.20 | 4.93 | 0.69 | 99.0 |
| sc | 3e-4 | cosine-10k | 1 | 75.4 | 7.71 | 5.14 | 1.40 | 3.74 | 13.86 | 3.44 | 5.68 | 2.20 | 97.3 |
| sc | 3e-4 | cosine-10k | 2 | 70.1 | 9.34 | 6.23 | 1.63 | 4.60 | 13.88 | 3.48 | 5.46 | 3.97 | 94.1 |
| sc | 3e-4 | cosine-10k | 3 | 69.7 | 8.29 | 4.83 | 1.65 | 3.18 | 14.72 | 3.30 | 5.45 | 1.59 | 98.0 |
| sc | 3e-4 | cosine-5k | 1 | 73.0 | 7.60 | 4.90 | 1.64 | 3.27 | 13.27 | 3.25 | 6.08 | 2.32 | 95.7 |
| sc | 3e-4 | cosine-5k | 2 | 69.9 | 9.27 | 6.35 | 1.69 | 4.66 | 13.69 | 3.99 | 5.60 | 4.21 | 93.2 |
| sc | 3e-4 | cosine-5k | 3 | 69.1 | 8.15 | 4.81 | 1.79 | 3.02 | 13.69 | 2.87 | 5.80 | 1.99 | 97.1 |
| sc5k | 1e-4 | cosine | 1 | 46.7 | 9.04 | 3.92 | 1.04 | 2.88 | 13.23 | 3.63 | 1.94 | 0.28 | 99.8 |
| sc5k | 1e-4 | cosine | 2 | 44.3 | 10.26 | 5.37 | 1.39 | 3.98 | 13.49 | 4.69 | 2.49 | 1.02 | 99.0 |
| sc5k | 1e-4 | cosine | 3 | 43.9 | 9.60 | 3.99 | 1.33 | 2.66 | 13.67 | 3.66 | 2.37 | 0.16 | 100.0 |
| sc5k | 3e-4 | cosine | 1 | 54.1 | 8.73 | 4.38 | 1.07 | 3.31 | 13.56 | 4.09 | 2.34 | 0.70 | 99.4 |
| sc5k | 3e-4 | cosine | 2 | 49.6 | 10.26 | 5.77 | 1.36 | 4.41 | 13.97 | 5.06 | 2.71 | 2.01 | 99.0 |
| sc5k | 3e-4 | cosine | 3 | 54.9 | 9.61 | 4.58 | 1.31 | 3.27 | 14.77 | 3.61 | 2.91 | 0.64 | 99.2 |
| sc5k | 3e-4 | cosine-10k | 1 | 63.3 | 8.59 | 4.90 | 1.12 | 3.77 | 14.26 | 4.19 | 3.06 | 1.38 | 98.8 |
| sc5k | 3e-4 | cosine-10k | 2 | 58.6 | 9.83 | 6.20 | 1.25 | 4.95 | 13.72 | 4.96 | 3.02 | 3.14 | 96.9 |
| sc5k | 3e-4 | cosine-10k | 3 | 62.3 | 9.18 | 4.99 | 1.25 | 3.74 | 14.99 | 3.88 | 3.31 | 1.21 | 99.8 |
| sc5k | 3e-4 | cosine-5k | 1 | 69.7 | 8.29 | 5.04 | 1.15 | 3.89 | 14.26 | 3.52 | 3.81 | 1.69 | 99.2 |
| sc5k | 3e-4 | cosine-5k | 2 | 65.4 | 9.58 | 6.24 | 1.40 | 4.84 | 14.23 | 4.58 | 4.06 | 3.48 | 96.7 |
| sc5k | 3e-4 | cosine-5k | 3 | 65.4 | 8.74 | 4.78 | 1.43 | 3.35 | 14.43 | 2.99 | 4.14 | 1.36 | 99.8 |
| scr | 1e-4 | cosine | 1 | 62.5 | 8.54 | 4.26 | 1.31 | 2.96 | 14.38 | 2.97 | 3.48 | 0.00 | 100.0 |
| scr | 1e-4 | cosine | 2 | 49.2 | 10.14 | 4.91 | 2.00 | 2.91 | 13.75 | 3.43 | 3.93 | 0.12 | 100.0 |
| scr | 1e-4 | cosine | 3 | 58.2 | 9.25 | 4.49 | 1.55 | 2.94 | 14.65 | 3.26 | 3.71 | 0.00 | 100.0 |
| scr | 3e-4 | cosine | 1 | 59.4 | 8.55 | 3.88 | 1.49 | 2.39 | 14.25 | 2.77 | 3.67 | 0.00 | 100.0 |
| scr | 3e-4 | cosine | 2 | 49.0 | 10.32 | 4.86 | 2.11 | 2.75 | 14.32 | 3.61 | 4.15 | 0.06 | 100.0 |
| scr | 3e-4 | cosine | 3 | 55.5 | 9.43 | 4.22 | 1.57 | 2.65 | 14.68 | 3.00 | 3.52 | 0.00 | 100.0 |
| scs | 1e-4 | cosine | 1 | 66.4 | 8.41 | 4.54 | 1.50 | 3.03 | 14.52 | 2.99 | 4.48 | 0.07 | 99.8 |
| scs | 1e-4 | cosine | 2 | 58.8 | 9.86 | 5.50 | 2.01 | 3.50 | 14.12 | 3.55 | 4.87 | 1.07 | 99.0 |
| scs | 1e-4 | cosine | 3 | 63.3 | 9.18 | 4.82 | 1.56 | 3.26 | 14.93 | 3.06 | 4.26 | 0.01 | 100.0 |
| scs | 3e-4 | cosine | 1 | 73.2 | 7.87 | 4.75 | 1.41 | 3.35 | 14.78 | 3.15 | 5.26 | 1.05 | 99.0 |
| scs | 3e-4 | cosine | 2 | 68.0 | 9.34 | 5.98 | 1.73 | 4.25 | 14.01 | 3.54 | 5.41 | 2.90 | 96.3 |
| scs | 3e-4 | cosine | 3 | 68.6 | 8.53 | 4.87 | 1.63 | 3.24 | 14.61 | 2.96 | 5.17 | 0.42 | 99.8 |
| scs | 3e-4 | cosine-10k | 1 | 73.2 | 7.78 | 4.99 | 1.54 | 3.46 | 13.39 | 2.96 | 5.74 | 1.99 | 97.9 |
| scs | 3e-4 | cosine-10k | 2 | 69.5 | 9.30 | 6.36 | 1.72 | 4.64 | 13.60 | 3.94 | 5.65 | 3.98 | 93.8 |
| scs | 3e-4 | cosine-10k | 3 | 72.3 | 8.25 | 5.18 | 1.65 | 3.54 | 14.44 | 3.39 | 5.94 | 1.55 | 99.0 |
| scs | 3e-4 | cosine-5k | 1 | 72.3 | 7.68 | 5.04 | 1.62 | 3.42 | 13.07 | 3.55 | 5.85 | 2.37 | 95.5 |
| scs | 3e-4 | cosine-5k | 2 | 67.0 | 9.22 | 6.05 | 1.88 | 4.17 | 13.35 | 3.72 | 5.69 | 4.07 | 92.2 |
| scs | 3e-4 | cosine-5k | 3 | 69.3 | 8.14 | 4.92 | 1.80 | 3.12 | 13.73 | 3.22 | 5.89 | 1.77 | 97.7 |

| arm | LR | schedule | seeds | solved % | wrong at origin | fixed | broken | net | failed: wrong at origin | failed: fixed | failed: broken | train: wrong at origin | train: solved % |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pre-trained | - | - | 1,2,3 | 58.3 | 8.17 | 4.33 | 2.66 | 1.67 | 12.22 | 2.94 | 6.39 | 1.89 | 88.3 |
| ctrl | 1e-4 | cosine | 1,2,3 | 55.5 | 9.38 | 4.53 | 1.72 | 2.81 | 14.27 | 3.29 | 3.86 | 0.00 | 100.0 |
| ctrl | 3e-4 | cosine | 1,2,3 | 54.1 | 9.48 | 4.34 | 1.65 | 2.69 | 14.35 | 3.07 | 3.54 | 0.00 | 100.0 |
| ctrl | 3e-4 | cosine-10k | 1,2,3 | 56.0 | 9.23 | 4.34 | 1.92 | 2.42 | 14.32 | 3.12 | 4.32 | 0.04 | 99.9 |
| ctrl | 3e-4 | cosine-5k | 1,2,3 | 58.7 | 8.73 | 4.39 | 2.12 | 2.27 | 13.55 | 2.95 | 5.10 | 0.51 | 98.0 |
| sc | 1e-4 | cosine | 1,2,3 | 63.8 | 9.07 | 4.97 | 1.63 | 3.34 | 14.63 | 3.25 | 4.47 | 0.49 | 99.7 |
| sc | 3e-4 | cosine | 1,2,3 | 69.7 | 8.68 | 5.36 | 1.54 | 3.82 | 14.45 | 3.47 | 5.08 | 1.68 | 97.7 |
| sc | 3e-4 | cosine-10k | 1,2,3 | 71.7 | 8.45 | 5.40 | 1.56 | 3.84 | 14.15 | 3.40 | 5.53 | 2.59 | 96.5 |
| sc | 3e-4 | cosine-5k | 1,2,3 | 70.7 | 8.34 | 5.35 | 1.71 | 3.65 | 13.55 | 3.37 | 5.83 | 2.84 | 95.3 |
| sc5k | 1e-4 | cosine | 1,2,3 | 45.0 | 9.63 | 4.42 | 1.25 | 3.17 | 13.46 | 3.99 | 2.27 | 0.49 | 99.6 |
| sc5k | 3e-4 | cosine | 1,2,3 | 52.9 | 9.53 | 4.91 | 1.25 | 3.66 | 14.10 | 4.25 | 2.65 | 1.12 | 99.2 |
| sc5k | 3e-4 | cosine-10k | 1,2,3 | 61.4 | 9.20 | 5.36 | 1.21 | 4.15 | 14.33 | 4.34 | 3.13 | 1.91 | 98.5 |
| sc5k | 3e-4 | cosine-5k | 1,2,3 | 66.9 | 8.87 | 5.36 | 1.33 | 4.03 | 14.31 | 3.70 | 4.00 | 2.18 | 98.6 |
| scr | 1e-4 | cosine | 1,2,3 | 56.6 | 9.31 | 4.55 | 1.62 | 2.93 | 14.26 | 3.22 | 3.71 | 0.04 | 100.0 |
| scr | 3e-4 | cosine | 1,2,3 | 54.6 | 9.43 | 4.32 | 1.72 | 2.60 | 14.42 | 3.13 | 3.78 | 0.02 | 100.0 |
| scs | 1e-4 | cosine | 1,2,3 | 62.8 | 9.15 | 4.95 | 1.69 | 3.26 | 14.52 | 3.20 | 4.53 | 0.38 | 99.6 |
| scs | 3e-4 | cosine | 1,2,3 | 69.9 | 8.58 | 5.20 | 1.59 | 3.61 | 14.47 | 3.22 | 5.28 | 1.46 | 98.4 |
| scs | 3e-4 | cosine-10k | 1,2,3 | 71.7 | 8.45 | 5.51 | 1.63 | 3.88 | 13.81 | 3.43 | 5.78 | 2.51 | 96.9 |
| scs | 3e-4 | cosine-5k | 1,2,3 | 69.5 | 8.35 | 5.34 | 1.77 | 3.57 | 13.38 | 3.50 | 5.81 | 2.74 | 95.1 |
<!-- report:end -->

## The pre-trained model: fixes and breaks

The baseline for the fix-versus-break check, from `diag.py` on 512 boards. Cells per board, seeds 1 / 2 / 3.
The 512-board subset solves 61.1 / 51.6 / 62.1 %, against 66.55 / 51.50 / 59.35 % on all 2000.

| validation boards | seed 1 | seed 2 | seed 3 |
|---|---:|---:|---:|
| wrong at the origin | 7.44 | 9.09 | 7.98 |
| fixed by the sampler | 3.71 | 5.03 | 4.25 |
| right at the origin, broken by the sampler | 2.47 | 2.98 | 2.52 |
| net | +1.24 | +2.05 | +1.72 |
| failed boards: wrong at the origin | 11.95 | 12.22 | 12.48 |
| failed boards: fixed | 2.37 | 3.83 | 2.62 |
| failed boards: broken | 6.37 | 6.16 | 6.66 |
| failed boards: moved to another wrong digit | 1.69 | 1.63 | 1.73 |
| solved boards: wrong at the origin, all fixed | 4.57 | 6.16 | 5.24 |

The sampler breaks more cells than it fixes on the boards it fails, so errors concentrate: about 16 wrong
cells per failed board at the end. On training boards the same model has only 1.49 / 3.12 / 1.05 wrong
cells at the origin and solves 91.8 / 79.3 / 93.8 % of boards, so it is overfit.

## Fixes and breaks after fine-tuning (LR 1e-4, step 20k)

`diag.py` ran on 512 validation boards, with the same boards and sampler seed for every model of a seed.
Values are cells per board, as means over the three seeds; `per failed board` is the wrong cells at the end
divided by the share of boards failed.

| | pre-trained | `ctrl` | `sc` | `scs` | `scr` | `sc5k` |
|---|---:|---:|---:|---:|---:|---:|
| boards solved (512), % | 58.3 | 55.5 | **63.8** | 62.8 | 56.6 | 45.0 |
| wrong at the origin | 8.17 | 9.38 | 9.07 | 9.15 | 9.31 | 9.63 |
| fixed by the sampler | 4.33 | 4.53 | **4.97** | 4.95 | 4.55 | 4.42 |
| broken by the sampler | 2.66 | 1.72 | 1.63 | 1.69 | 1.62 | **1.25** |
| wrong at the end | 6.50 | 6.57 | **5.74** | 5.89 | 6.38 | 6.46 |
| wrong per failed board at the end | 15.7 | 14.8 | 15.9 | 15.9 | 14.8 | 11.7 |
| training boards: wrong at the origin | 1.89 | 0.00 | 0.49 | 0.38 | 0.04 | 0.49 |

The same quantities as differences from the control, per seed (1 / 2 / 3):

| | wrong at the origin | fixed | broken | wrong at the end |
|---|---|---|---|---|
| `sc` | −0.35 / −0.52 / −0.05 | +0.42 / +0.65 / +0.24 | −0.24 / −0.15 / +0.12 | −1.01 / −1.32 / −0.17 |
| `scs` | −0.31 / −0.41 / +0.03 | +0.28 / +0.51 / +0.47 | +0.05 / −0.07 / −0.07 | −0.54 / −0.98 / −0.52 |
| `scr` | −0.18 / −0.12 / +0.10 | +0.01 / −0.09 / +0.14 | −0.15 / −0.08 / −0.08 | −0.34 / −0.11 / −0.13 |
| pre-trained | −1.28 / −1.18 / −1.17 | −0.54 / +0.04 / −0.10 | +1.02 / +0.91 / +0.89 | +0.28 / −0.30 / −0.18 |

- **Every fine-tune, including the control, breaks about one cell per board fewer than the pre-trained
  model.** Every fine-tune also gets about one more cell wrong at the origin, because it memorizes the
  training boards. In the control the two cancel, at 6.57 wrong cells at the end against 6.50, which is why
  the control does not gain. So fewer breaks are not specific to self-correction.
- **What `sc` adds over the control:** 0.44 more cells fixed per board, 0.31 fewer wrong at the origin and
  0.09 fewer broken, so 0.83 fewer wrong cells per board at the end.
  - That is small per cell, but it is worth 8 points of boards solved on these 512 boards. Its failed
    boards still end with about 16 wrong cells, so the errors it removes are mostly on boards it then
    solves completely.
  - On seed 3 the cell-level gain is small (0.17 fewer wrong at the end), while its board accuracy is
    still 4.9 points above the control on all 2000 boards.
- **`scs` behaves like `sc`**, slightly weaker.

Bridge scores on the same boards: the share of the cells wrong at the origin that the model gets right,
with the bridge drawn toward its own wrong argmax (`self`) or toward the data (`data`). Seeds 1 / 2 / 3.

| | `self`, heat time 2.3 | `data`, heat time 0.4 | `data`, heat time 2.3 |
|---|---|---|---|
| pre-trained | 0.39 / 0.41 / 0.39 | 0.98 / 0.96 / 0.96 | 1.00 / 1.00 / 1.00 |
| `ctrl` | 0.33 / 0.33 / 0.33 | 0.91 / 0.91 / 0.86 | 1.00 / 1.00 / 1.00 |
| `sc` | 0.42 / 0.46 / 0.40 | 0.95 / 0.94 / 0.92 | 1.00 / 1.00 / 1.00 |
| `scs` | 0.43 / 0.42 / 0.38 | 0.96 / 0.96 / 0.92 | 1.00 / 1.00 / 1.00 |
| `scr` | 0.38 / 0.38 / 0.36 | 0.83 / 0.86 / 0.73 | 1.00 / 1.00 / 1.00 |
| `sc5k` | 0.31 / 0.37 / 0.30 | 0.44 / 0.43 / 0.39 | 0.80 / 0.87 / 0.80 |

Each model's curvature scale λ at the origin differs (0.54–0.60 pre-trained, 0.57–0.88 fine-tuned). So the
bridge carries a somewhat different amount of signal at the same heat time, and small differences in these
columns should not be read closely. The `sc5k` gap is far larger than that.

## Fixes and breaks (LR 3e-4, cosine ending at step 5k)

These are `diag.py` results on the same 512 boards per seed. Values are cells per board, as means over
the three seeds. On these cells λ barely moved (0.55–0.67), so the bridge columns compare cleanly.

| | pre-trained | `ctrl` | `sc` | `scs` | `sc5k` |
|---|---:|---:|---:|---:|---:|
| boards solved (512), % | 58.3 | 58.7 | **70.7** | 69.5 | 66.9 |
| wrong at the origin | 8.17 | 8.73 | 8.34 | 8.35 | 8.87 |
| fixed by the sampler | 4.33 | 4.39 | 5.35 | 5.34 | **5.36** |
| broken by the sampler | 2.66 | 2.12 | 1.71 | 1.77 | **1.33** |
| wrong at the end | 6.50 | 6.47 | **4.69** | 4.78 | 4.84 |
| training boards: wrong at the origin | 1.89 | 0.51 | 2.84 | 2.74 | 2.18 |
| `self` bridge, heat time 2.3, seeds 1 / 2 / 3 | 0.39 / 0.41 / 0.39 | 0.38 / 0.38 / 0.36 | 0.54 / 0.51 / 0.48 | 0.53 / 0.51 / 0.49 | 0.45 / 0.48 / 0.43 |
| `data` bridge, heat time 0.4, seeds 1 / 2 / 3 | 0.98 / 0.96 / 0.96 | 0.95 / 0.94 / 0.90 | 0.94 / 0.89 / 0.90 | 0.94 / 0.90 / 0.91 | 0.72 / 0.70 / 0.65 |

As differences from the control, per seed (1 / 2 / 3):

| | wrong at the origin | fixed | broken | wrong at the end |
|---|---|---|---|---|
| `sc` | −0.34 / −0.39 / −0.46 | +0.93 / +1.37 / +0.61 | −0.11 / −0.93 / −0.21 | −1.37 / −2.69 / −1.27 |
| `scs` | −0.26 / −0.43 / −0.46 | +1.06 / +1.06 / +0.72 | −0.12 / −0.74 / −0.19 | −1.45 / −2.23 / −1.38 |
| `sc5k` | +0.35 / −0.08 / +0.13 | +1.06 / +1.26 / +0.59 | −0.59 / −1.21 / −0.57 | −1.31 / −2.55 / −1.02 |
| pre-trained | −0.51 / −0.56 / −0.62 | −0.27 / +0.05 / +0.05 | +0.73 / +0.37 / +0.53 | +0.49 / −0.25 / −0.14 |

- **`sc` and `scs` win in every count on every seed.** They start with fewer wrong cells, fix more and
  break fewer than the control. They also fix more and break fewer than the pre-trained model. So they
  end with 1.3–2.7 fewer wrong cells per board than the control. At LR 1e-4, step 20k, `sc` ended with
  0.2–1.3 fewer.
- **`sc5k` fixes and breaks as well as `sc`, but solves fewer boards.** It starts with more wrong cells
  at the origin than `sc` (8.87 against 8.34). Its remaining errors are also spread over more boards:
  14.6 / 13.7 / 15.6 per failed board,
  against 16.1 / 15.3 / 16.6 for `sc`. This is the start of the collapse seen at 1e-4.
- **The cosine-5k schedule stops before memorization.** The control is still at 0.51 training-board
  errors per board, and the self-correction arms are at 2.2–2.8, more than the pre-trained model.

## Fixes and breaks across schedules (LR 3e-4)

`diag.py` on the checkpoint at the end of each schedule. Values are cells per board, as means over three
seeds. The bridge columns give the range over the seeds.

| arm | cosine ends at | solved (512), % | wrong at origin | fixed | broken | wrong at end | train: wrong at origin | `self` bridge, t 2.3 | `data` bridge, t 0.4 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| pre-trained | – | 58.3 | 8.17 | 4.33 | 2.66 | 6.50 | 1.89 | 0.39–0.41 | 0.96–0.98 |
| `ctrl` | 5k | 58.7 | 8.73 | 4.39 | 2.12 | 6.47 | 0.51 | 0.36–0.38 | 0.90–0.95 |
| `ctrl` | 10k | 56.0 | 9.23 | 4.34 | 1.92 | 6.82 | 0.04 | 0.33–0.35 | 0.85–0.92 |
| `ctrl` | 20k | 54.1 | 9.48 | 4.34 | 1.65 | 6.79 | 0.00 | 0.31–0.32 | 0.75–0.86 |
| `sc` | 5k | 70.7 | 8.34 | 5.35 | 1.71 | 4.69 | 2.84 | 0.48–0.54 | 0.89–0.94 |
| `sc` | 10k | 71.7 | 8.45 | 5.40 | 1.56 | 4.60 | 2.59 | 0.49–0.55 | 0.90–0.94 |
| `sc` | 20k | 69.7 | 8.68 | 5.36 | 1.54 | 4.86 | 1.68 | 0.48–0.53 | 0.91–0.95 |
| `scs` | 5k | 69.5 | 8.35 | 5.34 | 1.77 | 4.78 | 2.74 | 0.49–0.53 | 0.90–0.94 |
| `scs` | 10k | 71.7 | 8.45 | 5.51 | 1.63 | 4.57 | 2.51 | 0.49–0.54 | 0.91–0.94 |
| `scs` | 20k | 69.9 | 8.58 | 5.20 | 1.59 | 4.97 | 1.46 | 0.46–0.51 | 0.91–0.95 |
| `sc5k` | 5k | 66.9 | 8.87 | 5.36 | 1.33 | 4.84 | 2.18 | 0.43–0.48 | 0.65–0.72 |
| `sc5k` | 10k | 61.4 | 9.20 | 5.36 | 1.21 | 5.05 | 1.91 | 0.39–0.47 | 0.52–0.58 |
| `sc5k` | 20k | 52.9 | 9.53 | 4.91 | 1.25 | 5.87 | 1.12 | 0.33–0.41 | 0.46–0.52 |
| `scr` | 20k | 54.6 | 9.43 | 4.32 | 1.72 | 6.83 | 0.02 | 0.32–0.36 | 0.66–0.85 |

As differences from the control on the same seed and schedule (seeds 1 / 2 / 3):

| arm | cosine ends at | wrong at origin | fixed | broken | wrong at end |
|---|---|---|---|---|---|
| `sc` | 10k | −0.89 / −0.71 / −0.76 | +0.96 / +1.60 / +0.64 | −0.11 / −0.79 / −0.17 | −1.96 / −3.11 / −1.57 |
| `sc` | 20k | −0.61 / −1.07 / −0.72 | +0.89 / +1.45 / +0.73 | +0.07 / −0.44 / +0.05 | −1.44 / −2.96 / −1.39 |
| `scs` | 10k | −0.81 / −0.75 / −0.80 | +0.81 / +1.73 / +0.99 | +0.03 / −0.70 / −0.17 | −1.60 / −3.18 / −1.96 |
| `scs` | 20k | −0.76 / −1.15 / −0.79 | +0.61 / +1.32 / +0.66 | +0.16 / −0.46 / +0.12 | −1.21 / −2.94 / −1.33 |
| `sc5k` | 10k | −0.00 / −0.23 / +0.13 | +0.72 / +1.56 / +0.79 | −0.38 / −1.17 / −0.57 | −1.10 / −2.97 / −1.23 |
| `sc5k` | 20k | +0.11 / −0.23 / +0.29 | +0.24 / +1.11 / +0.37 | −0.17 / −0.83 / −0.19 | −0.30 / −2.17 / −0.26 |
| `scr` | 20k | −0.08 / −0.17 / +0.11 | −0.26 / +0.20 / +0.01 | +0.25 / −0.08 / +0.06 | +0.43 / −0.45 / +0.16 |

- **`sc` and `scs` keep their advantage on every schedule.** On every seed of every schedule, `sc` has
  0.34–1.07 fewer wrong cells at the origin than the control and fixes 0.61–1.60 more. It ends with
  1.27–3.11 fewer wrong cells.
- **"No more broken than the control" holds strictly only on the 5k schedule.** The control breaks fewer
  cells the longer it trains (2.12, 1.92, 1.65), while `sc` stays at 1.5–1.7. At 20k, `sc` breaks 0.07
  and 0.05 more than the control on seeds 1 and 3, and 0.44 fewer on seed 2. `scs` breaks 0.03 more
  on seed 1 at 10k, and at 20k 0.16 and 0.12 more on seeds 1 and 3. These gaps are small next to the
  0.6–1.7 extra fixes. Every
  fine-tuned arm breaks 0.5–1.5 fewer cells than the pre-trained model.
- **The control memorizes as it trains.** Its training-board errors at the origin go from 0.51 to 0.04 to
  0.00, while its validation errors at the origin rise from 8.73 to 9.23 to 9.48. It breaks fewer cells,
  but it fixes no more (4.34–4.39), so it ends with more wrong cells (6.47, then 6.82 and 6.79). Its
  `self`-bridge score falls from 0.36–0.38 to 0.31–0.32. λ drifts most in the control (to 0.81–0.83 on
  seeds 1 and 2 at 20k), but seed 3 shows the same fall with λ at 0.55–0.59, so λ does not cause it.
- **`sc` slows the memorization.** Its training-board errors stay at 1.7–2.8. From the 5k to the 20k
  schedule its validation errors at the origin rise by only 0.34, and the sampler's net fixes rise by
  0.17, so it ends with 0.17 more wrong cells. Its fixes and `self`-bridge scores stay flat (5.35–5.40 and
  0.48–0.55).
- **`scr` at 20k matches the control.** On every seed, its errors at the origin, fixes and breaks are
  within 0.26 of the control's. Its `data`-bridge score is slightly lower than the control's (0.66–0.85
  against 0.75–0.86), so random wrong digits make the model trust the bridge a little less without
  making it fix more.
- **`sc5k` on the 10k schedule starts the collapse seen at 1e-4.** Its `data`-bridge score at heat time
  0.4 falls from 0.72 / 0.70 / 0.65 on the 5k schedule to 0.56 / 0.58 / 0.52 (seeds 1 / 2 / 3). At heat
  time 2.3 it reaches 0.98–0.99, the first values below 1.00 at 3e-4. Its cell counts barely move (0.33
  more wrong at the origin, the same fixes, 0.12 fewer breaks), yet it solves 61.4 % of boards against
  66.9 %. Its remaining errors are spread over more boards: 13.1 / 11.8 / 14.4 per failed board, against
  14.6 / 13.7 / 15.6.
- **`sc5k` on the 20k schedule goes on collapsing, and here cell counts and board accuracy disagree.**
  Its `data`-bridge score at heat time 0.4 falls further, from 0.56 / 0.58 / 0.53 on the 10k schedule to
  0.51 / 0.52 / 0.46 (seeds 1 / 2 / 3). At heat time 2.3 it falls from 0.98 / 0.99 / 0.98 to
  0.92 / 0.95 / 0.92, against 1.00 for the control. Its `self`-bridge score falls to 0.37 / 0.41 / 0.33.
  Against the control it still fixes more (+0.24 / +1.11 / +0.37), breaks fewer (−0.17 / −0.83 / −0.19)
  and ends with fewer wrong cells (−0.30 / −2.17 / −0.26). Yet on seeds 1 and 3 it solves fewer boards
  than the control: 54.1 and 54.9 % against 61.7 and 56.1 % on the 512 boards, and 57.1 and 50.9 against
  63.5 and 55.1 on the 2000. Its errors are spread thinner: 11.8 / 11.6 / 14.1 per failed board, against
  15.0 / 14.5 / 15.0 for the control. So a better net cell count does not guarantee more solved boards,
  and the criterion needs board accuracy as well as the cell counts.

## Figures (LR 3e-4, seed 1)

Added Nov 10 at the user's request. `figures/` holds `visualization/sudoku_boards_stages.py --color confidence`
(`boards_stages_ft_*.png`: validation boards 0–5 at the origin, t = 1, t = 3 and the decode step,
coloured by the posterior's max probability) and `visualization/sudoku_acc_diffusion_time.py`
(`acc_diffusion_time_ft_*.png/.md/.json`: empty-cell and board accuracy of the argmax along the
sampler, 2000 boards). They cover `ctrl`, `sc`, `scs`, `sc5k` and `scr` at step 20k of the 3e-4 cosine,
and `sc` at step 10k of `cosine-10k`. The pre-trained reference is in
`../hbfm_self_corr_pretrain_sudoku/figures/*pretrained_oct_seed-1*`. The jobs were submitted by hand
(logs: `logs/viz_ft_*`). The sampler seed is 3, so decoded accuracy differs from the eval by up to 1.2.

| checkpoint | eval | decoded board / empty-cell | board % at x = 0 / 0.1 / 0.25 / 0.5 | wrong cells, boards 0–5: origin → t = 1 → t = 3 → decoded | origin-wrong with conf < 0.9 |
|---|---:|---|---|---|---:|
| pre-trained | 66.55 | 65.8 / 89.4 | 12.5 / 55.4 / 64.3 / 65.5 | 40 → 16 → 16 → 17 | 78 % |
| `ctrl` 20k | 63.5 | 64.5 / 89.3 | 11.7 / 49.4 / 60.2 / 63.8 | 43 → 30 → 30 → 30 | 23 % |
| `sc` 20k | 75.9 | 77.1 / 92.5 | 11.1 / 56.4 / 70.7 / 75.4 | 35 → 9 → 5 → 2 | 54 % |
| `sc` cosine-10k, 10k | 78.1 | 77.0 / 92.4 | 10.0 / 56.4 / 70.7 / 75.3 | 41 → 14 → 14 → 12 | 71 % |
| `scs` 20k | 75.6 | 74.8 / 91.8 | 11.1 / 57.2 / 69.9 / 73.8 | 38 → 9 → 9 → 9 | 53 % |
| `sc5k` 20k | 57.1 | 56.5 / 89.5 | 9.9 / 27.7 / 40.6 / 50.8 | 45 → 31 → 24 → 17 | 53 % |
| `scr` 20k | 61.7 | 61.0 / 88.6 | 11.7 / 40.2 / 53.2 / 58.8 | 55 → 30 → 24 → 27 | 29 % |

- **The gain is made along the sampler.** At the origin every checkpoint solves 10–12.5 % of boards. From
  x = 0.25 to the decoded board, `sc` gains 6.4 points, `ctrl` 4.3 and the pre-trained model 1.5.
- **Self-correction keeps the model unsure of its wrong first guesses.** On boards 0–5, 53–71 % of the
  origin's wrong cells are below confidence 0.9 for `sc` and `scs`, and 78 % for the pre-trained model.
  For `ctrl` it is 23 %: more training on the data bridge made it sure of its mistakes. The control's
  wrong cells are locked in by t = 1 (30 at t = 1, t = 3 and decoded), while `sc` at 20k keeps fixing
  cells after t = 3 (9 → 5 → 2).
- Board 4 fails in every checkpoint. `sc` at 20k comes closest, 2 cells off.
- These counts come from 6 boards, so they are illustrations; the accuracies come from 2000 boards.

### Entropy of right and wrong cells (LR 3e-4, seed 1)

`entropy.py` runs the sampler as `sudoku_acc_diffusion_time.py` does (2000 validation boards, sampler seed 3)
and at every step splits the blank cells into right and wrong by the posterior's argmax. Per group it records
the mean entropy $-\sum p \log p$ (nats; ln 9 = 2.20 is uniform) and a histogram of log10 entropy.
Spread = wrong − right. Confidently wrong = the share of wrong cells below 0.1 nats (about 98 % or more on one
digit). AUROC = the chance that a random wrong cell has higher entropy than a random right cell, from the
histograms (0.1-decade bins, ties count half); unlike the spread, it does not depend on the overall level of
confidence. Files: `figures/entropy_*.{npz,json}`.

| checkpoint | x = 0.25: right | wrong | spread | confidently wrong | AUROC | last step: spread | confidently wrong | AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct pretrained | 0.007 | 0.087 | 0.080 | 83 % | 0.82 | 0.028 | 94 % | 0.60 |
| `ctrl` 20k | 0.004 | 0.051 | 0.047 | 89 % | 0.73 | 0.019 | 96 % | 0.61 |
| `sc` 20k | 0.013 | 0.174 | 0.161 | 64 % | 0.93 | 0.109 | 77 % | 0.91 |
| `sc` cosine-10k | 0.020 | 0.231 | 0.211 | 53 % | 0.93 | 0.130 | 73 % | 0.92 |
| `scs` 20k | 0.012 | 0.150 | 0.138 | 69 % | 0.93 | 0.080 | 83 % | 0.86 |
| `sc5k` 20k | 0.035 | 0.239 | 0.204 | 52 % | 0.87 | 0.132 | 70 % | 0.84 |
| `scr` 20k | 0.006 | 0.059 | 0.053 | 87 % | 0.75 | 0.032 | 93 % | 0.64 |

- **Self-correction mitigates high-confidence errors but does not remove them.** At x = 0.25 the wrong cells
  of `sc` and `scs` have 3–4.5 times the control's entropy, while their right cells stay near 0. 53–69 % of
  their wrong cells are confidently wrong, against 89 % for `ctrl`; at the last step 73–83 % against 96 %.
- **It is not only lower confidence overall.** The AUROC of `sc` and `scs` rises along the sampler (0.87 at
  the origin to 0.93–0.94 at x = 0.5) and ends at 0.86–0.92. Those of `ctrl`, `scr` and the pre-trained model fall
  to 0.60–0.64 at the last step: late in sampling their entropy hardly tells a wrong cell from a right one.
- **Training on the data bridge makes errors more confident.** At the origin the wrong cells of `ctrl` and
  `scr` have mean entropy 0.24, against 0.55 for the pre-trained model; 51 % are confidently wrong, against 9 %.
- **`sc5k` is unsure everywhere.** Its spread is large, but only 92 % of its right cells are below 0.1 nats at
  x = 0.25 (96–99 % for the others), and its AUROC is lower (0.87).

## Still to do

- [x] Finish training and scoring at LR 3e-4 on the `cosine-5k` and `cosine-10k` schedules.
- [x] Seed 3 of `scs` on the 3e-4 20k schedule (66.9 at step 20k).
- [x] `sc5k` on the 3e-4 20k schedule (57.1 / 50.7 / 50.9).
- [ ] Compare arms at the end of each schedule at the same LR, as 3-seed means, not at each arm's best step.
- [x] `diag.py` on the final LR 1e-4 checkpoints, on validation and training boards.
- [x] `diag.py` on the cosine-5k cells.
- [x] `diag.py` on the cosine-10k cells and the finished 3e-4 20k cells.
- [x] `diag.py` on seed 3 of `scs` on the 20k schedule.
- [x] `diag.py` on `sc5k` on the 20k schedule.
- [x] Training-board errors over fine-tuning steps for `sc` and `ctrl` at 1e-4 and `sc` at 3e-4, seed 1
      (Mechanism, point 4).
- [ ] Separate the two remaining explanations for the gain: the states match what the sampler visits, or
      the loss lands on hard cells.

## Caveats

- The LR is picked on the same 2000 boards that are scored, because the setup has no separate test split.
  For the same reason a cell's best step is not its result: picking it would inflate the score.
- The constant schedule was dropped: every cell uses cosine with warmup 1000.
- `sc5k` is my addition, not in `setup.md`. It runs at LR 1e-4 and 3e-4.
- `scr` is left out of the shorter schedules, because at 3e-4 it stays close to the control.
- Scores come from the EMA weights at decay 0.9999, in which the pre-trained weights still count for 61 %
  after 5k steps, 37 % after 10k and 14 % after 20k. So the schedules also differ in how far the scored
  weights have moved, and a fall in the scores lags the online model.
- The model's adaptive curvature is frozen in the self-correction arms, and fine-tuning starts from the
  checkpoint's EMA weights (see `EXPERIMENT.md`).
  - "Frozen" means the loss's gradient into λ is zero. λ is read from the shared backbone, so it still
    drifts as the backbone trains: from 0.54–0.60 to 0.57–0.74 at the origin. In `ctrl`, where λ trains, it
    reaches 0.73–0.88.
- `diag.py` scores the EMA weights, like the board scores. The targets of `sc` come from the online
  weights, which memorize the training boards sooner. So its training-board error counts are an upper
  bound on the wrong cells `sc` was trained on.
- `diag.py` uses 512 of the 2000 boards, so its solved shares differ from the board-accuracy tables by
  a few points.
