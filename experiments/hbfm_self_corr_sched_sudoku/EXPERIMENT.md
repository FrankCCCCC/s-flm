# hbfm_self_corr_sched_sudoku — Experiment design

Results: `RESULTS.md`. Orchestration: `sweep.py`. Follows `../hbfm_self_corr_pretrain_sudoku`, where pretraining
HBFM with the share $\gamma_t$ of self-correction boards rising from 0 to 1 (`rise`) beat CE alone at step 20k
(68.7 against 64.2 %, 3 seeds).

## Question (user, Nov 15)

Keep the `rise` setting: pretraining from scratch, 20k steps. Which schedule of $\gamma_t$, the ratio of the
self-correction loss to the CE loss, gives the best final accuracy at step 20k? Try different schedules and raise
HBFM's hard-Sudoku board accuracy at 20k steps to **75 %** (mean over seeds 1, 2, 3; 2000 validation boards,
the sampler unchanged).

Reference: Zhang, Neubig and Yue, arXiv 2512.07783, Section 5. Split a fixed budget between mid-training and RL.
Light RL wins on tasks at the edge of what the model can do, and RL helps only after mid-training has built the
priors it exploits. Here CE on the data bridge plays mid-training and self-correction plays RL.

## Hypothesis

Self-correction pays only once the model's one-shot draft is mostly right. Before that, its bridge runs toward
near-random wrong digits, which taught nothing in the fine-tuning (`scr`). Mixing the two bridges is also costly:
the model cannot tell whether $z_t$ points at the data or at its own draft, so it hedges. Evidence from
`../hbfm_self_corr_pretrain_sudoku`:

- `ctrl` (CE only) is flat after 15k: 64.0 at 15k, 64.2 at 20k.
- `rise` trails `ctrl` until 15k (57.7 against 64.0) and gains 11 points in the last 5k, as $\gamma_t$ goes from
  0.81 to 1.
- `half` ($\gamma = 0.5$ from 5k) ends 3.8 points below `ctrl` on seed 1.
- From step 2.5k to 5k only 1.7 % of the boards are on the self-correction bridge, yet they carry about 38 % of the
  loss.

So CE until the model is competent, then self-correction alone, should beat a smooth rise. The switch step $s$
trades CE steps for self-correction steps. Too early wastes self-correction on bad drafts; too late leaves too few
self-correction steps, and the EMA (0.9999) dilutes them further. The EMA weight on the last 2.5k / 5k / 10k steps
is 22 / 39 / 63 %.

**Confirmed if** some schedule reaches a mean of 75 % at step 20k over seeds 1–3. The comparison is also within
seed against `rise` (74.1 / 65.5 / 66.4) and `ctrl` (66.0 / 62.3 / 64.5). One cell's binomial SE is about 1 point;
seeds of this recipe differ by up to 15 points.

## Method

$\gamma_t$ is `training.self_correction_gamma` $\gamma$ with `training.self_correction_ramp` $[s_0, s_1]$:
0 before $s_0$, $\gamma \cdot \tfrac12 (1 - \cos(\pi \tfrac{t - s_0}{s_1 - s_0}))$ between, $\gamma$ after
$s_1$; $s_0 = s_1$ is a step. A share $\gamma_t$ of each micro-batch's boards runs on the bridge toward the
argmax of $f_\theta(z_0)$ (`sc`), the rest on the data bridge; the CE is against the data on every board. So the
batch loss is $(1 - \gamma_t)\,\mathrm{CE}_{\text{data}} + \gamma_t\,\mathrm{CE}_{\text{sc}}$. No code change.

**Forks.** Each curve is 0 up to $s_0$, so up to there a cell is the `ctrl` run of its seed. Each cell copies
`ctrl`'s full checkpoint at the last multiple of 2500 at or before $s_0$: weights, EMA, AdamW state, LR schedule
and data position. It then trains only the remaining steps. This saves compute and pairs every cell with `ctrl`
up to the fork. The `smoke` stage checks the fork: resumed with $\gamma = 0$, it must log `ctrl`'s loss. The `ctrl`
checkpoint directories are write-protected (`chmod a-w`).

## Stages (`sweep.py --stage`)

| stage | cells | purpose |
|---|---|---|
| `smoke` | seed 1, fork at 17.5k: $\gamma = 0$ for 300 steps; step at 15k for 100 steps | the fork reproduces `ctrl`; $\gamma_t = 1$ from the first step |
| `1` | seeds 1–3: step at $s$ = 5k, 7.5k, 10k, 12.5k, 15k | the best switch step (15 cells, 50k steps per seed) |
| `2` | seeds 1–3: five soft schedules (below) | soft mixing against the hard step of the same budget (15 cells, 67.5k steps per seed) |

### Stage 2: soft $\gamma_t$ at a matched budget (user, Nov 15)

The user asked how to allocate the 20k-step budget, with $\gamma_t$ a soft mix at each training step. The
budget is the mean of $\gamma_t$ over the 20k steps: the share of the training spent on self-correction. Stage 1's
step at $s$ spends $(20k - s) / 20k$. In stage 1 the steps at 12.5k and 10k (budgets 0.375 and 0.5) beat `rise`
(budget 0.44) by 10–12 points, so the shape matters at least as much as the budget. Stage 2 holds the budget
fixed and varies the shape:

| curve | $\gamma$ | $[s_0, s_1]$ | budget | same budget as | tests |
|---|---:|---|---:|---|---|
| `cos7500to12500` | 1 | [7.5k, 12.5k] | 0.5 | `step10000` | a soft switch, 5k wide, centered at 10k |
| `cos5000to15000` | 1 | [5k, 15k] | 0.5 | `step10000` | the same, 10k wide |
| `g067from5000` | 2/3 | [5k, 5k] | 0.5 | `step10000` | a constant mix from 5k |
| `g075from10000` | 0.75 | [10k, 10k] | 0.375 | `step12500` | an earlier switch to a partial mix |
| `g050from5000` | 0.5 | [5k, 5k] | 0.375 | `step12500` | an even mix from 5k (`half` held 0.5 from 5k, after a 2.5k ramp) |

The half-cosine rise is symmetric about its center, so a rise over $[c - w/2, c + w/2]$ spends what a step at
$c$ spends.

**Prediction.** The hard step wins at each budget. During a mix the model cannot tell which bridge a state
belongs to, so it hedges between trusting the state (data bridge) and correcting it (self-correction bridge).
`half` (62.2 on seed 1) and `rise` already point that way. If a soft schedule wins instead, the best allocation
is a mix, and stage 3 will search its share and timing.

## Fixed (the recipe of `../hbfm_self_corr_pretrain_sudoku`)

Hard Sudoku 48k / 2k, tiny hyperbolic DiT with $(H^3)^3$ at $K = -0.5$, horosphere readout, adaptive curvature
bound 4, exp proposal rate 3, 20k steps, batch 256 (128 × 2 accumulation on a 2080 Ti), AdamW (no weight decay)
at LR 3e-4 constant after 2500 linear warmup steps, bf16, EMA 0.9999, gradient clip 1.0, log-linear noise. Eval:
exact velocity, top_k_v −1, $t_{\max} = 6$, 180 steps, greedy last step, 2000 boards, every 5k steps after the
fork.

## Compute

About 2 s per step on a 2080 Ti, plus about 13 minutes per scored checkpoint. Stage 1 is 150k steps, about 85
GPU-hours over 15 jobs; the longest cell (step at 5k) takes about 9 hours.
