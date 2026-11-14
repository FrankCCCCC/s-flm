# hbfm_elbo_tinystories_256 — experiment design

HBFM (16 H³ factors, `EMBED_DIM=48`, small DiT 768/12/12, naive float32 readout) on TinyStories
(seq 256), trained on the NELBO (`LOSS_TYPE=elbo`) with the path-KL rate's sum over words estimated by
Monte Carlo (`ELBO_NUM_WORDS`). Spec and grid rationale: `setup.md`. Global batch 512, LR 3e-4, 30k
steps, bf16, EMA 0.9999, seed 1. Ranked by the exact NELBO (nats/token) on the full validation set.

## Questions (setup.md GOAL)

1. Which hyperparameters give the lowest validation NELBO: curvature K, `CURV_BOUND`, `PROPOSAL_RATE`,
   `TIME_CONVERSION_MODE` / `TIME_RANGE_UPPER_BOUND`, `ELBO_NUM_WORDS`, and (added 2026-10-30) the
   word-embedding init (GPT-2 XL vs BERT-large-uncased)?
2. Does `TIME_RANGE_UPPER_BOUND` (ub) change the expectation and the variance of the NELBO, and which
   is better for the final validation NELBO: `trunc_exp` (horizon ub) or `exp` (horizon
   T = ln(1/ε)/rate = 2.30 at rate 3)?

## Hypotheses

- H1 (horizon, expectation). The bound is tight at the Bayes posterior for every horizon, but the
  model's posterior is factorized over positions, and the reconstruction CE at the horizon pays for
  that. A shorter horizon (`trunc_exp`, ub < T) gives a higher NELBO for the same model
  (`elbo_tune_tinystories_256`: +0.43 nats at ub 1, λ = 1/4, CE-trained). The adaptive clock can
  stretch the horizon to λ·ub ≤ 4·ub, which may close part of the gap.
- H2 (horizon, variance). The importance weight of `trunc_exp` is at most (1 − e^{−r·ub}) e^{r·ub}/r:
  1.5 at ub 0.5 and 6.4 at ub 1, vs 1/(rε) = 333 for `exp` at rate 3. A shorter horizon gives a
  lower-variance estimate and gradient; whether that buys a lower final NELBO than `exp`'s tighter
  bound is the open question.
- H3 (words). The S-word MC rate is unbiased, so S changes only variance. S = 4 adds noise; S = 64
  removes most of the MC part. If the t-sampling variance dominates, S does not matter.
- H4 (embedding). BERT-large-uncased is mapped onto GPT-2's vocabulary (a word's row = the mean of
  its WordPiece embeddings, `utils.load_pretrained_word_embedding`). The mapping merges case and the
  leading space: 27,148 of 50,257 GPT-2 words share their row with another word (" the" = "The" =
  "the"), and 394 whitespace words (incl. "\n") get [UNK]'s row. The embedding is trainable, so
  merged rows can separate. Expect a slower start than GPT-2 XL.

## Cells

Wave 1 (running since 2026-10-29/30, run to 30k):

| cell | rate | K | arm | site |
|---|---:|---:|---|---|
| r3_K0.5 (anchor) | 3 | −0.5 | ada, fix | ada: 1× A100 (ch2263); fix: 4× A5000 (desa) |
| r1.5_K0.5 | 1.5 | −0.5 | ada | 1× A100 |
| r5_K0.5 | 5 | −0.5 | ada | 1× A100 |
| r6_K1 | 6 | −1 | ada | 4× A5000 |

Wave 2 (ada, `CURV_BOUND=4`): each cell changes one knob of the anchor (rate 3, K −0.5, `exp`, S = 16,
GPT-2 XL). All run on desa, 4 GPUs × micro-batch 16.

| cell | change | horizon (λ = 1) | question |
|---|---|---:|---|
| r3_K0.5_ub0.5 | `trunc_exp`, ub 0.5, `T_MAX` 0.5 | 0.5 | 2 |
| r3_K0.5_ub1 | `trunc_exp`, ub 1, `T_MAX` 1 | 1.0 | 2 |
| r3_K0.5_S4 | `ELBO_NUM_WORDS=4` | 2.30 | 1 |
| r3_K0.5_S64 | `ELBO_NUM_WORDS=64` | 2.30 | 1 |
| r3_K0.5_bert | `PRETRAINED_EMBED=google-bert/bert-large-uncased` | 2.30 | 1 |

The anchor itself (`exp`, ub = T) is the third point of the ub axis.

Changes made on 2026-10-30 at 20:40, from the first 10%-validation scores at 10k:
- The fix arm led both ada cells by 4.2%: 2.457 vs 2.561 (r3_K0.5 ada, A100) and 2.562 (r6_K1 ada,
  desa). The two ada cells have the same unit proposal and different hardware, and they agree to
  0.001, so the gap is the curvature, not the site. Every wave-2 cell above is ada, so the cell
  **r3_K0.5_ub1 / fix** (`trunc_exp` ub 1, λ = 1) was added. It answers the trunc_exp-vs-exp
  question on the arm that leads.
- `nelbo_variance.py` on the fix model at 20k: the S-word MC adds about 7% to the estimator
  variance at S = 16 (std 0.314 vs 0.303 exact) and about 14% at S = 4, and leaves the mean unchanged.
  The S4 and S64 cells were given `nice=500`, so they run only after bert and the fix ub1 cell.

## Early stopping (set before any wave-2 result)

Wave-2 cells train in stages: `sweep.py --steps 6000` (1/5), then `--steps 10000` (1/3), then to
30000. Each stage resumes from `last.ckpt`; the LR schedule (constant after 2.5k warmup) does not
depend on `max_steps`. After a stage the job scores the exact NELBO on 10% of the validation set
(`LIMIT_VAL_BATCHES=0.1`, `SEED=1`, `EVAL_BS=16`: the validation loader is shuffled with the seed,
so every cell sees the same random 10% and the same t draws) → `eval/nelbo_{steps}.json`. A cell goes on only if it clears the user's bar
(setup.md, added 2026-10-30 19:37) and is close to the best cell (`gate.py`):

- at 6k: NELBO < 3.0, and within 2% of the best wave-2 cell at 6k;
- at 10k: NELBO < 2.6, and within 1% of the best cell at 10k, wave 1 included. Wave-1 cells are
  scored on their `keep-10000.ckpt` with the same protocol.

The bars alone would continue almost every cell. Both wave-1 desa cells are below 2.6 at 10k, yet
r6_K1 is already 4.3% behind the fix arm. The relative margin is what saves compute; it is safe only
if rankings settle by 1/5, which the wave-1 trajectories (5k / 10k / 15k / 20k scored the same way)
check. Scores arrive one cell at a time, so the gate is applied to the scores already in: a cell
that passes against the best so far is continued, and a better score that arrives later tightens
the next gate.

The training loss is not used for the decision. `trainer/loss` is the last micro-batch, a fixed
t stratum, and the per-step `trainer/loss_std` is a spread, not a mean.

### Changes made on 2026-10-31 at 01:00 (user: final NELBO 1.7, a stricter rule, cancel what fails)

- **Target.** The fix anchor's 10%-validation scores fit 1.736 + 1.150 (step/5000)^−0.673 (5k, 10k
  and 20k fitted; 15k predicted 2.285, measured 2.286). That curve gives 2.08 at 30k and levels off at
  1.74. The listed knobs have moved the score by at most 5%, so 1.7 needs a cell well below the anchor
  curve, not one near it.
- **Stricter gate** (`gate.py`): at 6k, NELBO < 2.77 (the anchor curve's 2.753 + 0.5%) and within 1%
  of the best staged cell; at 10k, NELBO < 2.46 (the anchor's own 2.457) and within 0.5% of the best.
  At their 10k scores every ada cell fails it: r3 2.561, r6_K1 2.562, r5 2.570, r1.5 2.728.
- **Cancelled** (they fail the 1/3 rule, about 2/3 trained, on preempted A100s): r1.5_K0.5 ada (795774,
  stopped near 19k) and r5_K0.5 ada (795775, near 20k). Their 10k scores stand as their result.
  r3_K0.5 ada and r6_K1 ada also fail but were left to finish (over 85% done): their full-validation
  NELBO and GenPPL at 30k are the ada arm's answer.
- **Wave 3**, fix arm (CURV_BOUND 1, the leading arm), staged under the stricter gate:
  `r3_K0.5_lr6e-4` and `r3_K0.5_lr1e-3` (A100; LR is outside setup.md's knob list, but the target is
  out of reach of the listed knobs), `r5_K0.5`, `r3_K0.5_S64`, `r3_K0.5_bert` (desa). With the fix ub1
  cell already queued, the fix arm now covers rate, ub, S, embedding and LR. The ada bert cell
  went to `nice=500`, behind them (S4 and S64 ada were already there).
- **Not a measurement error.** `nelbo_variance.py` gave 1.93 on the fix model at 20k vs 2.19 from
  the stage score. Job 853558: the backbone in fp32 and under bf16 autocast give the same NELBO
  (1.912 / 1.930 for two draws), and the official eval gives 2.160 on its first 256 sequences.
  `nelbo_variance.py` takes the first 256 validation sequences, a contiguous and easier block, while
  the official loader shuffles. Its paired Δ's stand; its absolute level is that block's.

### 2026-10-31 01:45: the first 1/5 scores, and wave 4

| cell | arm | NELBO @ 6k | val/loss_std | gate |
|---|---|---:|---:|---|
| r3_K0.5_ub0.5 (trunc_exp, horizon 0.5) | ada | **2.1255** | 0.83 | continued to 10k (853909) |
| r3_K0.5_ub1 (trunc_exp, horizon 1) | ada | 2.1809 | — | stopped (+2.6%) |
| r3_K0.5 (exp, horizon 2.30), fitted curve | fix | 2.753 | ~1.1 | reference |

The finite horizon trains far faster. It is a bound on the process that stops at ub, so this is
not an evaluation artifact. On the exp-trained fix model, cutting the horizon to 0.5 at
evaluation raised its bound by 0.077 (nelbo_variance), so the gain comes from training at ub 0.5.
The exp cells of wave 3 now need ≤ 2.147 at 6k (1% of the best) and will most likely stop there.
Wave 4 explores the ub axis around 0.5: ub 0.25 ada (desa), 0.35 and 0.7 ada (A100), and ub 0.5 on
the fix arm (desa); the fix ub1 cell is already running. The exp cells of wave 3 still queued on
desa (S64, bert) went to nice 400, behind wave 4.

### 2026-10-31 03:50: wave 5, the proposal rate under trunc_exp

Under `trunc_exp` the rate no longer sets the horizon. It only shapes the t-proposal on [0, ub], so
it acts on the variance alone. On the fix model at 20k, the path-KL accumulated by ub 0.25 / 0.5 / 1
is 1.456 / 1.715 / 1.859 (nelbo_variance). That is a rate of 5.8 per unit time on [0, 0.25] and 1.04
on [0.25, 0.5], a fall of about 5.6× that a rate-6 to 7 proposal follows better than rate 3 does.
Cell **r6_K0.5_ub0.5** (ada, rate 6, ub 0.5) went to the A100 queue (856940). It starts when a wave-3
LR cell stops at 6k.

04:50: the fix anchor finished at **2.064** (full validation, 30k) vs 2.175 for the ada anchor. With
fix ahead under `exp` at every step, ub0.5 fix (853911) was moved ahead of ub0.25 ada (853910, nice 50)
for the next desa slot. `nelbo_variance.py` on the fix model's keep-30000 is queued (857397).

07:10: r6_K1 ada finished at 2.162. The 1/5 gate stopped fix ub1 (2.187, +2.9%) and r5 fix (exp,
2.756, +29.7%), both of which ended at 6k as staged jobs do. At ub 1, fix and ada tie, unlike under
`exp`. The freed desa slots went to ub0.25 ada and ub0.5 fix. The exp cells still queued (S64 / bert
on fix and ada, S4 ada) would most likely fail at 6k as r5 fix did. Wave 6 tests the setup.md knobs
on the best base instead: **r3_K0.5_ub0.5_bert** (ada, 859788, nice 0, ahead of them).
`sweep.py --pull` now writes into this account's outputs (the repo's `outputs/` link is not writable
by sc3379) and skips ch2263's stale stubs of the two desa wave-1 cells.

07:55: LR 6e-4 fix scored 2.735 at 6k, 0.6% under the anchor's curve (2.753): LR is not the lever.
It stopped at 6k, and r6_K0.5_ub0.5 took its A100. **r3_K0.5_ub0.5_S64** (ada, 860090) is queued
on the A100s for the next free one (the LR 1e-3 cell's, ~08:15).
08:15: LR 1e-3 fix scored 2.722 at 6k (−1.1% vs the anchor curve) and stopped; S64 ub0.5 took its A100.

08:40: **ub0.5 ada scored 2.008 at 10k** (6k: 2.126) and passed the 1/3 gate (bar 2.46; the next
best at 10k is the fix anchor, 2.457, +22%). It went to 30k as 860505, which is first in the desa queue.
Its slot had already gone to the queued exp cell S64 fix (853620) when the stage ended at 08:39,
because a stage's continuation is only submitted after its score. Through 6k and 10k with the
anchor's exponent (0.673), ub0.5 ada projects to 1.86 at 30k and an asymptote of 1.72.

09:10: with the user's approval, the five exp-mode cells were **cancelled**: S64 fix (853620, 27 min in),
plus bert fix, bert / S64 / S4 ada, still queued (853621, 849445/6/7). Every exp cell scored
2.72–2.76 at 6k against 2.126 for ub0.5, so they could not pass the 1/5 gate. Their knobs (S, BERT) are
tested on the ub 0.5 base instead (r3_K0.5_ub0.5_S64, r3_K0.5_ub0.5_bert). The ub0.5 ada run to 30k
(860505) started at once. The user also said cancelling this experiment's jobs needs no approval
from now on.

09:15: ub0.35 ada scored 2.152 at 6k (+1.25%) and stopped. The horizon has an optimum near 0.5 (0.35:
2.152, 0.5: 2.126, 1: 2.181; 0.7 and 0.25 are training). For the freed A100: **r3_K0.5_unif0.5**
(ada, 860761), `TIME_CONVERSION_MODE=unif` on [0, 0.5]. It is the setup.md mode not yet tried, the
flat (rate → 0) end of the proposal family that rate 6 brackets from the steep side. `sweep.py`
cells now take an optional `mode` (default trunc_exp when ub is set).

10:40: ub0.7 ada scored 2.132 at 6k (+0.31%) and went to 10k (861620, A100). With ub 0.35 / 0.5 / 0.7 / 1
at 2.152 / 2.126 / 2.132 / 2.181, the optimum is broad, between 0.5 and 0.7. Wave 7: **r6_K1_ub0.25**
(ada, 861621, desa, pending), K −1 with rate 6 and ub 0.25. The unit rate (6) and unit horizon (0.25)
are ub 0.5's, so only the state scale R changes (1.41 → 1), as r6_K1 did under `exp`.
`curvature_ts.py` now skips the `keep-N-v1` re-saves of resumed stages, which crashed it.

12:35: **ub0.5 fix scored 2.081 at 6k**, 2.2% under ub0.5 ada (2.126). Fix beats ada at ub 0.5 as it did
under `exp` (at ub 1 they tied). The pending K −1 ada cell (861621) had just taken the freed desa slot.
It was cancelled 2 minutes in, and ub0.5 fix went to 10k there (864309, ~16:10). Its 30k stage is
queued behind it with `--dependency=afterok` (864328, new `sweep.py --after`), so the slot can't be lost
between the stage end and the gate. If the 10k score fails the 1/3 gate, cancel 864328. Wave 7 moves
to fix: **r6_K1_ub0.25 fix** (864330) and **r3_K0.5_ub0.35 fix** (864331), pending for the slots ub0.25
and bert ada free at ~13:00. The ada knob cells already running (bert, S64, rate 6, unif) go on to 6k.
Their effect against the ada base (2.126) carries over to fix, but they won't pass the gate against
the fix leader.

13:00: ub0.25 ada scored 2.164 at 6k (+4.0%) and stopped. Ada's ub curve at 6k: 0.25 / 0.35 / 0.5 / 0.7 / 1 →
2.164 / 2.152 / 2.126 / 2.132 / 2.181. r6_K1_ub0.25 fix (864330) took its slot.
13:02: ub0.5_bert ada scored 2.123 at 6k, against 2.126 for GPT-2 XL on the same base (−0.1%, a tie).
It stopped (+2.1% vs the fix leader). r3_K0.5_ub0.35 fix (864331) took its slot.
15:10: r6_K0.5_ub0.5 ada scored 2.135 at 6k (+0.45% vs rate 3 on the same base) and stopped: the rate is
not a lever under trunc_exp. **r3_K0.5_ub0.7 fix** (867046, A100, running since 15:12) took its A100. It
brackets the fix arm's horizon from above, with ub 0.35 fix (864331) below.
15:40: **ub0.7 ada scored 2.007 at 10k**, a tie with ub0.5 ada (2.008). It was 0.31% behind at 6k, so the
longer horizon catches up with training. It passed the 1/3 gate and went to 30k (867339, A100). ub0.5
fix's 10k score arrives at ~16:10. If fix leads it by more than the 0.5% margin, 867339 is cancelled and
its A100 goes to a fix cell.
16:12: **ub0.5 fix scored 1.959 at 10k** (6k: 2.081), 2.5% under both ada cells. Its 30k stage 864328
started in the freed slot at once (`afterok`). With the anchor's exponent through 6k and 10k:
1.80 at 30k, asymptote 1.66. ub0.7 ada (867339) now fails the 0.5% margin. It keeps its A100 until the
`unif` / S64 ada scores (~16:30 / ~17:00) decide which fix cell replaces it.
16:28: r3_K0.5_unif0.5 ada scored 2.207 at 6k (+3.8% vs trunc_exp rate 3 on the same base) and stopped.
Inside [0, ub] the proposal shape now reads unif 2.207, rate 3 2.126, rate 6 2.135, so rate 3 stays.
Wave 8 on its A100: **r3_K0.5_ub0.5_lr1e-3 fix** (868664). Under exp, LR 1e-3 gained 1.1% at 6k. The lower
gradient variance of trunc_exp might tolerate a higher LR better.
16:50: r3_K0.5_ub0.5_S64 ada scored 2.117 at 6k (−0.39% vs S = 16) but trains 13% slower (1.60 vs ~1.84 it/s on
the same A100 node); per GPU-hour S = 16 is ahead (it gains ~0.024 in 13% more steps here). S = 16 stays.
S64 stopped. Its A100 went to **r3_K0.5_ub0.5_S4 ada** (869152): S = 4 / 16 / 64 on one base, for the MC word
count setup.md asks to choose. **ub0.7 ada (867339) is kept to 30k after all.** It is the exact ub pair of
ub0.5 ada (860505), both ada and both at 30k. At 10k the two tie and ub 0.7 is still catching up, so this
pair answers whether the best horizon grows with training. The fix arm's ub comparison (ub0.7 fix,
867046) gets to 30k a day later, if at all.
18:26: r3_K0.5_ub0.35 fix scored 2.109 at 6k (+1.36%) and stopped; on ada ub 0.35 was +1.2% too.
**r6_K1_ub0.25 fix scored 2.097** (+0.77%), inside the 1% margin, so it passed the 1/5 gate and went to 10k
(870629, desa, ~22:30). Under `exp`, K −1 tied K −0.5 at 10k and finished 0.6% ahead at 30k, so the
gap may close. Wave 9 in the second freed desa slot: **r1.5_K0.25_ub1 fix** (870630). It is K −0.25
with ub 0.5's unit proposal (unit rate 1.5/0.25 = 6, unit horizon 0.25 × 1 = 0.25), so the state
scale R grows to 2 on the other side of the anchor's 1.41.
22:05: r3_K0.5_ub0.7 fix scored 2.110 at 6k (+1.43%) and stopped. On fix, ub 0.35 / 0.5 / 0.7 →
2.109 / 2.081 / 2.110, a sharper optimum at 0.5 than ada's (where 0.7 was only +0.31%). LR 1e-3 on
ub 0.5 fix (868664) was cancelled at step 4.6k on its logged train loss (flat at ~4.28 from step 1000,
against 2.64 for the LR 3e-4 cell on desa). **That cancel was a mistake (23:35).** Wave 10 on the two free
A100s: **r3_K0.5_ub0.5_lr6e-4 fix** (874030), the middle LR, and **r3_K0.5_ub0.5 on a new arm `ada2`**
(874031, CURV_BOUND 2, λ ∈ [1/2, 2]), the middle of the bound axis (fix 1, ada 4).
23:20: **r6_K1_ub0.25 fix scored 1.966 at 10k**, +0.36% vs ub 0.5 fix (1.959), down from +0.77% at 6k. It
passed the 1/3 gate (0.5% margin) and went to 30k (874737, desa; ~Nov 1 17:30 plus evals). Its stage
ended at 22:05, two minutes before the watcher was re-armed, so the event was missed and the slot sat
idle for 70 minutes. The watcher now keeps its last state in ~/tmp/hbfm_elbo_event.snap and starts from it.
23:35: **The A100 site's logged train loss is not usable to judge a run, even as a trend.** The logged
value is the last micro-batch only, at fixed antithetic time bands. The A100 runs 1 GPU × micro-batch
64 and desa 4 GPUs × 16, so the two log different time bands. On the A100, every fix cell's logged
loss is flat or rising from step ~1000: ub 0.7 fix 4.24 → 4.39 over steps 2000–6000 (val 2.110 at 6k),
and under `exp` LR 1e-3 fix 4.46 → 4.63 (val 2.721, the best `exp` cell at 6k). LR 1e-3 on ub 0.5 fix
looked the same (4.28 flat), so it was cancelled on an artifact. It was resubmitted (874787, pending
for the next free A100) and resumes from last.ckpt (step 4500, on the node's /scratch). The S = 4 "stall"
of 22:05 was the same artifact: on the A100, S = 4 (3.35 at steps 5200–6000) sits between S = 64 (3.22)
and ub 0.35 ada (3.49). No train-loss kill rule: runs are judged only on the stage NELBOs.
23:55: **r1.5_K0.25_ub1 fix scored 2.077 at 6k**, the best 6k score (−0.16% vs ub 0.5 fix at K −0.5). At the
same unit proposal K −1 / −0.5 / −0.25 → 2.097 / 2.081 / 2.077, so a larger state scale R helps a little at
6k. The K −1 gap halved by 10k, so the ordering may not hold to 30k. It went to 10k (875137, desa, ~03:40).
00:10: r3_K0.5_ub0.5_S4 ada scored 2.193 at 6k (+3.2% vs S = 16) and stopped. On one base S = 4 / 16 / 64 →
2.193 / 2.126 / 2.117, with S = 4 no faster than S = 16 on the A100. **S = 16 is the MC word count.** LR 1e-3 fix
(874787) took its A100 and restored last.ckpt (step 4500); its 6k score is due ~02:15.
01:27: **LR 1e-3 on ub 0.5 fix scored 2.002 at 6k, −3.8% vs LR 3e-4 (2.081)**, by far the largest gain
since trunc_exp itself (under `exp` the same LR step gained only 1.1%). The schedule is constant after a
2500-step warmup, so a larger LR is not cut back later. It goes to 10k on the A100 (876308). K −1 fix to 30k
(874737, ~13k) was cancelled: it tied ub 0.5 fix at 10k (+0.36%), and at LR 3e-4 its 30k score cannot
change the choice. Its slot runs LR 2e-3 on ub 0.5 fix (wave 11, 876316), to see whether the LR gain
continues before LR 1e-3 is carried to 30k. If the 3.8% ratio held to 30k, LR 1e-3 would reach ~1.73.
03:10: K −0.25 fix scored 1.955 at 10k: K −1 / −0.5 / −0.25 → 1.966 / 1.959 / 1.955, the same order as at 6k.
It passes the 1/3 gate, but at LR 3e-4 it would lose to the LR 1e-3 cells by ~3%, so its 30k run is not the
best use of a slot. Instead K −0.25 is retrained at LR 1e-3 (wave 12, 877057, desa) to see whether the two
gains add up. Its LR 3e-4 checkpoints are kept, so it can still go to 30k if a slot is idle.
03:51: LR 6e-4 on ub 0.5 fix scored 2.026 at 6k, so LR 3e-4 / 6e-4 / 1e-3 → 2.081 / 2.026 / 2.002. The gain
shrinks per LR step; LR 2e-3 (07:00) shows whether 1e-3 is near the top. LR 6e-4 stopped (+1.2%). Wave 13: ub
0.7 at LR 1e-3 (877382, A100). At LR 3e-4, ub 0.7 closed its 6k gap to ub 0.5 by 10k on ada. A higher LR is
like more training, so the best horizon may move up.
04:21: **ub 0.5 ada finished: NELBO 1.828 at 30k on the full validation set** (GenPPL 10.45, entropy 3.99). That
is −16% vs `exp` ada (2.175) and below its two-point projection (1.86). Through 6k / 10k / 30k its curve is
1.534 + 0.640 (step/5000)^−0.435. That exponent is flatter than the `exp` anchor's 0.673, so late training
gains more. With it, ub 0.5 fix (LR 3e-4) projects to ≈1.77 and LR 1e-3 (at its 6k ratio) to ≈1.70. The
cosine LR schedule (configs/lr_scheduler/cosine_decay_warmup.yaml) could add more. It would need a
schedule knob in scripts/train/tinystories/hbfm.sh, and that script must not be edited while jobs are
running, so it is left as a follow-up.
04:24: **CURV_BOUND 2 (ada2) scored 2.129 at 6k**, level with bound 4 (2.126) and 2.3% behind fix (2.081). ada's λ
at 6k is 0.66, inside [1/2, 2], so bound 2 does not bind. What costs is learning λ, not the range. ub 0.5 ada's
λ: 0.87 / 0.66 / 0.61 / 0.555 at 2k / 6k / 10k / 24k. Wave 14 uses the freed slots. ada at LR 1e-3 (A100) checks
fix > ada at the chosen LR. S = 64 at LR 1e-3 (desa) asks whether S = 64's per-step gain (−0.39% at 6k, LR 3e-4)
stacks: the target is the NELBO at 30k steps, not per GPU-hour.
06:04: **LR 1e-3 scored 1.907 at 10k, −2.65% vs LR 3e-4** (−3.8% at 6k). With the ub 0.5 ada exponent (0.435),
the two-point fits give 1.762 (LR 1e-3) vs 1.772 (LR 3e-4) at 30k, with asymptotes 1.525 vs 1.468. A constant
higher LR learns faster early but plateaus higher: the usual sign that it should decay. It goes to 30k
(878861) as the constant-LR reference. A cosine schedule (2500-step warmup as now, then cosine to 1e-6 at 30k)
keeps the early gain and removes the late noise floor. It is the most likely way to 1.7. Implementation:
`LR_SCHED` / `LR_DECAY_STEPS` in the launcher (opt-in, default unchanged), `sched` in sweep.py's cells. Its
peak LR is chosen at 07:00 from LR 2e-3's 6k score. At 6k a cosine run is still at 96% of its peak LR, so
its stage scores track the constant run's. The schedule pays off late, so it trains to 30k without being gated
on its 6k score.
07:20: **LR 2e-3 scored 1.994 at 6k**, −0.36% vs LR 1e-3 (2.002). The constant-LR gain nearly stops at 2e-3, so
2e-3 is the cosine peak. The cosine run (r3_K0.5_ub0.5_lr2e-3_cos, 879486) starts from LR 2e-3's 6k checkpoint
instead of step 0. The schedule is then warmup 2500, constant 2e-3 to 6k, and cosine to 1e-6 at 30k. At 6k a
from-scratch cosine run would be at 96% of its peak LR, so the two schedules differ little, and the resume
saves ~5 h on desa. Its 10k score (from keep-10000.ckpt) is the 1/3 check against LR 1e-3's 1.907.
09:12: K −0.25 at LR 1e-3 scored 2.008 at 6k, +0.31% vs K −0.5 (at LR 3e-4 it was −0.16%), so K is a ±0.3% knob
and is closed at K −0.5. Not continued, although inside the 1% gate: it differs from a better cell only in K.
Its desa slot goes to wave 16, a twin of the cosine run with S = 64 (same checkpoint, same schedule). At LR 3e-4,
S 64 gained 0.39% at 6k. Estimator variance should cost most late in training, while the LR decays, so the
twin pairs S with the schedule where it should count most. It runs ~13% slower per step.
10:17: **ub 0.5 fix (LR 3e-4) finished at 1.759** (full validation), below its projection (1.772) and 3.7% below
ub 0.5 ada (1.828). Its three points fit c = 0.349 (ada: 0.435). With it, constant LR 1e-3 projects to 1.752 at
30k, so a constant LR leaves ~3% to the target. The remaining levers are the LR decay (the two cosine runs) and
the horizon: at LR 3e-4, ub 0.7 ada closed its 6k gap to ub 0.5 by 10k (2.007 vs 2.008), so the best ub may
grow with training. ub 0.7 ada's 30k final (~17:00) and ub 0.7 fix's 6k at LR 1e-3 (~10:50) decide that.
10:30: ub 0.7 at LR 1e-3 is +1.2% at 6k (fix, LR 3e-4: +1.4%), so the horizon optimum does not move with the
LR, and ub 0.7 with cosine is dropped. S = 64 at LR 1e-3 is −0.58% at 6k (LR 3e-4: −0.39%). The remaining
levers are the schedule, the peak LR and S, so the free slots go to cosine runs that differ in the peak:
1e-3 (from S64 LR 1e-3's 6k checkpoint), 2e-3 (waves 15–16) and 3e-3 (from step 0). The A100 slot runs a
seed-2 copy of ub 0.5 LR 1e-3 to 6k. Several conclusions rest on 0.3–0.6% gaps between single seeds
(K, rate, S), and seed noise had not been measured.
12:21: **the cosine run (peak 2e-3) scored 1.893 at 10k**, −0.74% vs constant LR 1e-3 (1.907). Through 10k its LR
has fallen only 7%, so this is mostly the higher peak: at 6k, constant 2e-3 led 1e-3 by 0.36%. With c = 0.349,
its two points give 1.727 at 30k as a constant-LR curve, and the decay acts after that. Constant LR 1e-3 (878861)
fails the 1/3 margin against it (+0.75%) but stays as the constant reference (status.md).
13:13: **its S = 64 twin scored 1.885 at 10k**, −0.42% vs the S = 16 run (same 6k checkpoint, same schedule).
That is a clean S comparison over 4k steps at high LR, and the gain is at least as large as at constant LR
(−0.39% / −0.58% at 6k). S = 64 is the MC rate; both cosine runs pass the 1/3 gate.
14:32: the S = 64 cosine run from peak 1e-3 scored 1.893 at 10k: +0.45% vs peak 2e-3 at S = 64, inside the
0.5% margin, so it continues. Peak 2e-3 beats 1e-3 under the same S and schedule; peak 3e-3 (882038) decides
whether the optimum is higher.
15:03: ub 0.7 ada finished at 1.815 on the full validation set, −0.71% vs ub 0.5 ada (1.828), after +0.3% at 6k
and a tie at 10k. Its λ fell to 0.447 (ub 0.5: 0.545), so the mean clock horizon λ·ub is 0.31 vs 0.27, both
below fix's 0.5. The ada swing is consistent with a fixed optimum near 0.5 that ada approaches from below. Fix's
6k deficit at ub 0.7 (1.2–1.4%) exceeds ada's 1.0% swing, so ub 0.5 stays for the 30k runs. Wave 19, ub 0.6 fix
at LR 1e-3 to 6k (A100), maps the fix side between 0.5 and 0.7, with ub 0.5's seeds 1–3 as the noise yardstick.
16:22: peak 3e-3 (S = 64, cosine from step 0) scored 1.995 at 6k, +0.24% vs S = 64 at 1e-3 (1.990). At 6k it is
past the optimum; it passes the 1/5 gate, and its 10k score against peak 2e-3 (1.885) decides the peak.
17:21: seed 2 of ub 0.5 fix at LR 1e-3 scored 2.004 at 6k vs 2.002 for seed 1 (+0.10%; eval seed and val subset
fixed, so this is training-seed noise). Wave 20 hedges the horizon at 30k: the best recipe (S 64, cosine from 2e-3)
at ub 0.6 on the A100, gated at 6k and by wave 19.
18:27: seed 3 scored 2.010: seeds 1–3 give 2.005 ± 0.0045 (0.22%), so two single-seed runs differ by ~0.32% (1σ)
from the seed alone. The variance measurement is repeated on the trunc_exp-trained ub 0.5 fix 30k model (ub 0.25 /
0.35 / 0.5 and S 4 / 16 / 64 at ub 0.5), the setting the final recipe uses.
20:07: peak 3e-3 scored 1.9005 at 10k, +0.84% vs peak 2e-3 (1.885); cosine peaks 1e-3 / 2e-3 / 3e-3 at S 64 give
1.893 / 1.885 / 1.900, so 2e-3 is the peak, and 3e-3 was cancelled. Its slot (wave 21) trains the chosen recipe from
step 0 with S 64 throughout, the clean version of wave 16 (whose first 6k ran at S 16).
21:44: ub 0.6 fix at LR 1e-3 scored 2.009 at 6k (ub 0.5: 2.005 ± 0.0045 over three seeds; ub 0.7: 2.025). The fix
horizon curve is flat from 0.5 to 0.6, so the ub 0.6 hedge at 30k stays, and ub 0.6 continues to 10k to see whether
the longer horizon gains with training on fix as it did on ada.

### 2026-11-06: closed

On 2026-11-05 the user stopped new waves after wave 40 and let the running ones finish (waves 39, 41–45); the last
finished on 2026-11-06 at 16:08. Waves later than the entries above are logged in `status.md`, and the outcome is in
`RESULTS.md`.

## Variance measurement (question 2, H2, H3)

`nelbo_variance.py` scores 256 validation sequences × 4 independent draws on a fixed trained
checkpoint, with the same seeds in every setting. Settings: `exp`; `trunc_exp` at ub 0.25 / 0.5 / 1 /
2; and the S = 4 / 16 / 64 MC rate. For each it reports the mean NELBO split into the reconstruction
and path-KL terms, the paired shift from `exp`, the estimator std (within a sequence, across draws)
and the between-sequence std. Run it on the fix arm (λ = 1) and on the ada cells. The training side
is `trainer/loss_std` in the wave-2 runs. It was added to `trainer_base.py` on 2026-10-30, so wave-1
runs don't log it.

## Compute and wall clock

- desa (sc3379): 4× A5000/A6000 per cell, ~3.3 s/step. To 6k: ~5.5 h; 6k → 10k: ~3.7 h;
  10k → 30k: ~18 h. A stage-end NELBO on 10% of validation takes ~10 min on one GPU.
- Wave-1 eval per cell after 30k (val PPL, 64 samples, full exact NELBO, λ): ~0.5–1 h on an A100
  and 1–2 h on desa (estimate).
- Slots: wave-1's desa jobs free 8 A5000s around Oct 31 07:00–09:00. Wave 2 queues behind them.
  Stage 1 (5 cells × ~22 GPU-h) then takes roughly a day on two slots. The 10k and 30k stages need
  ~15 GPU-h per cell and ~73 GPU-h per cell.
- Logging: wandb offline, synced afterwards to project `hbfm_elbo_tinystories_256` (entity
  `syctw`), one wandb run per cell. Later offline dirs (stages, preemption restarts) are appended
  with `wandb sync --id <cell> --append`.

---

# GOAL 2 (setup.md, started 2026-11-09): beat MDLM's validation NELBO

Target: the exact validation NELBO at 30k below **MDLM's 1.5821** (`naive_ar_tinystories_s256`: 30k steps,
global batch 512, LR 1e-3, 3-seed mean of `val/nll`; seeds 1.5744 / 1.5889 / 1.5830). GOAL 1's best HBFM is
**B** = `r3_K0.5_ub0.6_S64_lr2e-3_wsd20k_do0` fix (trunc_exp ub 0.6, K −0.5, rate 3, S 64, GPT-2 XL, dropout 0,
peak LR 2e-3 held to 20k, cosine to 0 at 30k): 1.956 / 1.862 / 1.788 at 6k / 10k / 16k (10% of validation)
and **1.6832** at 30k. The target needs **−6.0%** vs B. Over GOAL 1, no single knob after the horizon
(−16%) gave more than −3.8% at 6k or −1.5% at 30k.

`LOSS_TYPE=elbo` is read as setup.md's "discrete-time NELBO", the loss GOAL 1 trained (the bound is
continuous in heat time, and only the sum over words is sampled, `ELBO_NUM_WORDS`).

## Questions

1. Number of H³ factors M (`EMBED_DIM = 3M`): more or fewer?
2. `FORWARD_TYPE=horosphere` (the DiT's logits become a residual on the exact per-position Busemann
   log-densities) vs `naive`?
3. The random-feature input map `RANDOM_FEATURE_TYPE=sphere` (closed-form harmonics, degree 4, exp_decay
   radial) vs the Poincaré coordinates?
4. For each: does it change the NELBO's expectation and its variance (estimator std, between-sequence std)?
5. Then, around the winner: K, CURV_BOUND, ub, rate, mode, S, embedding.

## Hypotheses

- H1 (M). Each factor adds independent evidence about the word, so the information at heat time t grows
  roughly with M·t. M changes where the horizon should end: the matched point is ub ∝ 1/M, with the rate
  ∝ M so the proposal's shape over [0, ub] stays the same (rate·ub = 1.8). At the matched horizon the
  question is the code itself: 16 directions on S² per word (now) vs 32 (more PCA variance kept,
  better-separated words) vs 8. dev2 found (H³)³ ≈ (H³)¹⁶ at their own horizons (1.988 vs 1.987).
- H2 (horosphere). At ub 0.6 (unit time 0.3) the context-free evidence is weak: its CE is above
  1.2 nats for τ < 0.38. Near the origin the Busemann term is about linear in z, which the naive
  readout can already represent. Expect a tie at ub 0.6 (as under the CE, 2026-09-21), at 2.4× compute.
  If it helps, it helps at a longer horizon, where the evidence is sharp and non-linear in z.
- H3 (sphere). dev2 (H³)¹⁶ ub 0.5, LR 3e-4: closed-form sphere 1.971 ± 0.001 vs coordinates 1.987 ± 0.005
  (−0.8%, every seed better). Expect −0.5 to −1%.
- None of these is likely to be worth −6% alone. If wave A shows no cell ≥ 2% ahead of B at 6k, the
  target is out of reach of setup.md's knobs. That will be reported, not hidden.

## Wave A (desa, this checkout via `sweep.py --site desa`, staged, seed 1)

| cell | change vs B | M | ub | rate | question |
|---|---|---:|---:|---:|---|
| g2_M32_ub0.6 | 32 factors | 32 | 0.6 | 3 | 1 (same horizon) |
| g2_M32_ub0.3_r6 | 32 factors, matched horizon | 32 | 0.3 | 6 | 1 |
| g2_M8_ub1.2_r1.5 | 8 factors, matched horizon | 8 | 1.2 | 1.5 | 1 |
| g2_M16_sphere | sphere map, degree 4 | 16 | 0.6 | 3 | 3 |
| g2_M16_horo | horosphere readout | 16 | 0.6 | 3 | 2 |

1-GPU smoke first (job 194641: 40 steps at batch 16 + a 4-batch NELBO for each config; wave A waits on it).

### Wave A results (stage NELBO on 10% of validation; Δ vs B at the same step)

| cell | 6k | Δ vs B 6k (1.956) | val/loss_std 6k | 10k | Δ vs B 10k (1.862) | gate |
|---|---:|---:|---:|---:|---:|---|
| g2_M16_sphere | 1.9402 | −0.81% | 1.244 | 1.8508 | −0.60% | 10k pass (best GOAL 2 10k) → 30k (GCP job 9) |
| g2_M8_ub1.2_r1.5 | 1.9606 | +0.24% (tie) | 1.221 | 1.8561 | −0.32% | 10k pass → **30k 1.6706 (full val., −0.75% vs B's 1.6832)** |
| g2_M16_horo | 1.9679 | +0.61% | 1.266 | 1.8693 | +0.39% | 10k: +0.71% vs M 8 ub 1.2 (past 0.5%) → cancelled |
| g2_M4_ub2.4_r0.75 (wave B) | 1.9916 | +1.82% | 1.144 | | | 6k fail (stopped) |
| g2_M8_ub1_r1.8 (wave B) | 1.9541 | −0.10% | 1.080 | 1.8611 | −0.05% | 10k pass (+0.27% vs M 8 ub 1.2's 1.8561, within 0.5%) → **30k 1.6785 (full val., −0.28% vs B; M 8 ub 1.2: 1.6706)** |
| g2_M32_ub0.3_r6 | 1.9892 | +1.70% | 1.273 | | | 6k fail (stopped) |
| g2_M32_ub0.6 | 2.0794 | +6.31% | 2.094 | | | 6k fail (stopped) |

M (question 1): the horizon must scale as 1/M (M 32 at B's ub 0.6 is 6.3% behind, with a 1.7× noisier loss; at
ub 0.3 / rate 6 it is 1.7% behind), and at a matched horizon fewer factors do better, with a shrinking step:
M 32 → 16 −1.7%, 16 → 8 +0.24% at 6k and −0.32% at 10k (a tie at the seed noise).
With M 4 at the matched horizon (+1.82% at 6k), the curve is a U: 4 / 8 / 16 / 32 = +1.82% / +0.24% / 0 / +1.70%.
The optimum is at M 8–16. Its val/loss_std (1.144) is the lowest so far: fewer factors give a less spread NELBO.
M 8 at a shorter horizon (ub 1.0, rate 1.8; 6k 1.9541) is 0.33% ahead of M 8 at ub 1.2 (a tie at the difference
noise) and 0.10% ahead of B, with the lowest val/loss_std yet (1.080).

Random feature (question 3): the sphere map (degree 4, exp_decay radial) is 0.81% ahead of B's coordinates at
6k, past the 0.32% difference noise. It is the first knob clearly ahead at 6k.

forward_type (question 2): the horosphere readout is 0.61% behind B at 6k (1.42% behind the sphere map) for ~3×
the compute per step. Under the CE in GOAL 1 it started behind and caught up, so it went on to 10k. At 10k it is
0.39% behind B (1.8693 vs 1.862): the gap narrowed by a third, but it is 0.71% behind the best GOAL 2 10k, so it was
cancelled. The horosphere readout does not help the NELBO at B's horizon, as H2 expected.

## Wave B (desa, 22:00 Nov 9; `--steps 6000,10000,30000 --variance 6000`: one job per cell, in-job bars)

| cell | change vs B | M | ub | rate | why |
|---|---|---:|---:|---:|---|
| g2_M4_ub2.4_r0.75 | 4 factors, matched horizon | 4 | 2.4 | 0.75 | the M trend one step on |
| g2_M8_ub1_r1.8 | 8 factors, shorter horizon | 8 | 1.0 | 1.8 | M 8's recon. CE at ub 1.2 (0.275) is below B's (0.318): its clock runs longer than B's, and in GOAL 1 a horizon past the best one cost |

## Wave C (GCP job 10, 01:15 Nov 10; `--steps 6000,10000,30000`: 6k → 30k in one job, in-job bars)

| cell | change vs B | M | ub | rate | why |
|---|---|---:|---:|---:|---|
| g2_M8_ub1.2_r1.5_sphere | 8 factors, matched horizon, sphere map | 8 | 1.2 | 1.5 | the two knobs ahead (sphere −0.81% at 6k, M 8 −0.32% at 10k) together |
| g2_M16_sphere_phase (job 11) | sphere map, boundary-phase radial channels | 16 | 0.6 | 3 | the input map is the lever (horosphere +0.61% at 6k); phase beat the tanh channels on (H³)³ in Oct (1.989 vs 2.009) |
| g2_M16_sphere_L6 (job 12) | sphere map, degree 6 | 16 | 0.6 | 3 | more harmonic features per factor (49 + 6 vs 25 + 6) |

| g2_M8_ub1_r1.8_sphere (desa 250935) | 8 factors, ub 1.0, sphere map | 8 | 1.0 | 1.8 | the best-guess recipe: M 8 at its better horizon (6k 1.9541) with the sphere map; on the 4 A5000s M 4 freed |
| g2_M16_sphere seed 2 (desa 290790) | the sphere cell, training seed 2 (eval seed 1 as always) | 16 | 0.6 | 3 | is the sphere's −0.81% real? (it vanished at M 8) |

g2_M8_ub1_r1.8_sphere 6k (07:28 Nov 10) = 1.9592: +0.16% vs B, +0.26% vs M 8 ub 1.0 with the coordinates (a tie),
+0.98% vs g2_M16_sphere. So the sphere map gains nothing at M 8, and the chain was cancelled by the sphere-variant
rule. Either the sphere's gain depends on M (at M 8 the coordinates already carry 3 × 8 inputs per token
against the sphere's 31 × 8), or the M 16 result was partly seed luck. The seed-2 sphere run tells which.

The in-job 6k bar is B's (1.976). A sphere variant more than 0.5% behind g2_M16_sphere (1.9402) at 6k is cancelled by hand.

Wave C 6k (read 13:30 Nov 10, after the GCP re-login; all three cancelled by the sphere-variant rule, bar 1.9499):

| cell | 6k | Δ vs B | Δ vs g2_M16_sphere | Δ vs the same cell without the sphere map |
|---|---:|---:|---:|---:|
| g2_M8_ub1.2_r1.5_sphere (job 10) | 1.9571 | +0.06% | +0.87% | −0.18% (M 8 ub 1.2: 1.9606), a tie |
| g2_M16_sphere_L6 (job 12) | 1.9510 | −0.26% | +0.56% | |
| g2_M16_sphere_phase (job 11) | 1.9606 | +0.23% | +1.05% | |

The sphere map gains nothing at M 8 at either horizon (−0.18%, +0.26%). At M 16 neither a higher degree (L 6) nor the
boundary-phase radial channels beats the default (degree 4, exp_decay). The M 16 sphere cell itself scores 1.8508 at 10k
(−0.60% vs B, −0.29% vs M 8 ub 1.2), the best 10k so far. Seed 2 (desa 290790) tests whether that lead is real.
Seed 2's 6k (13:35 Nov 10) = 1.9462 (seed 1: 1.9402), mean 1.9432 = −0.65% vs B: the sphere's gain at M 16 is real
(both seeds ahead of B by more than the 0.32% difference noise). Seed 2 goes on to 10k.
Seed 2's 10k (17:45 Nov 10) = 1.8510 (seed 1: 1.8508), mean 1.8509 = −0.60% vs B and −0.28% vs M 8 ub 1.2 (1.8561).
The two seeds agree to 0.01%: the sphere map's lead at M 16 holds at 10k. Seed 2 goes on to 30k in the same job; seed 1
resumes from its migrated 13k checkpoint (desa 329721, 19:40 Nov 10).

## Wave D (GCP jobs 13, 14, 02:45 Nov 10; `--steps 6000,10000,30000 --variance 6000`)

| cell | M | ub | rate | why |
|---|---:|---:|---:|---|
| g2_M4_ub1.7_r1.06 (job 13) | 4 | 1.7 | 1.06 | M 4 at the recon.-matched horizon (ub 2.4 ran its clock too long: recon. CE 0.205) |
| g2_M32_ub0.36_r5 (job 14) | 32 | 0.36 | 5 | M 32 at the recon.-matched horizon (ub 0.3 ran its clock too short: recon. CE 0.369) |

g2_M4_ub1.7_r1.06 6k = **1.9453 (−0.55% vs B)**, val/loss_std 0.935 (B 1.24); its recon. CE at the horizon is B's
(0.320 vs 0.318), so the horizon law worked. On to 10k. At 6k and recon.-matched clocks, M 16 / 8 / 4 score
1.956 / 1.954 / 1.945: fewer factors are better, and the step grows (−0.10%, −0.45%). M 32 (job 14) runs 1.84 it/s on
the A100 and reaches 6k at ~17:30.
Resumed on desa from its migrated 9k checkpoint (329719) and cancelled at 14k (00:50 Nov 11) on a 10k score of 1.8705
that turned out to be the **9k model's** (02:20 Nov 11): a checkpoint migrated from GCP stores GCP's dirpath, so on desa
Lightning did not take the old last.ckpt as its own and saved every new "last" as last-v1.ckpt. Training resumed
correctly (main.py picks the last* file with the highest global step), but the stage score reads last.ckpt by name.
The wrong JSONs are kept as `nelbo_<step>_WRONG-gcp-*-model.json`; keep-10000.ckpt is re-scored (344521). The same
happened to g2_M32_ub0.36_r5 (its "6k" 2.0375 = the 5k model; keep-6000 re-scored, 344522). The GCP last.ckpt of
the three migrated cells is now `last-gcp.ckpt`, so g2_M16_sphere seed 1 (329721) writes a true last.ckpt.
Re-scored keep-10000 (02:20 Nov 11): **g2_M4_ub1.7_r1.06 10k = 1.8529** (val/loss_std 0.960): +0.11% vs the best AdamW 10k
(sphere 1.8508), −0.49% vs B, −0.20% vs M 4 ub 2.0 (1.8566, a tie). Within 0.5% of the best 10k at the time (bar 1.8601), so
the cancellation was wrong: it resumes from its 14k checkpoint to 30k (on GCP, leave-one-out).
g2_M32_ub0.36_r5 re-scored keep-6000 (02:23 Nov 11): **6k = 1.9985** (val/loss_std 1.447): +2.17% vs B, +0.47% vs M 32 ub 0.3
r 6 (1.9892, a tie), past the 6k bar (1.976): stays stopped. It is the pair of the M 32 rate / curvature cells (GCP 8, 9).

## Wave E (desa 318925, 13:45 Nov 10; `--steps 6000,10000,30000 --variance 6000`)

| cell | M | ub | rate | why |
|---|---:|---:|---:|---|
| g2_M2_ub2.8_r0.64 | 2 | 2.8 | 0.64 | the M trend one step further at the recon.-matched horizon (0.6 · 8^0.74); EMBED_DIM 6 |
| g2_M4_ub2_r0.9 (319128) | 4 | 2.0 | 0.9 | M 4 at 1.2× its matched horizon, as M 8 ub 1.2 is to ub 1.0 |

The first GOAL 2 30k (13:35 Nov 10): **g2_M8_ub1.2_r1.5 = 1.6706** on the full validation set (std 1.263), −0.75% vs B
(1.6832, std 1.299). GenPPL 9.04 at entropy 3.90 (B: 13.21 at 3.77; 64 samples, 180 steps). Its lead over B grew
with training: +0.24% / −0.32% / −0.75% at 6k / 10k / 30k. In GOAL 1 the longer horizon also gained with training
(ub 0.6 vs 0.5: +0.42% / −0.37% / −0.70%). So at 30k the best horizon is longer than the recon.-matched one: ub 1.2
for M 8 has a recon. CE of 0.275 (B 0.318). M 4 at ub 2.0 tests the same ratio. MDLM (1.5821) is still 5.6% below.

Wave E 6k (17:30 Nov 10; Δ vs B 1.956 and vs M 4 ub 1.7, 1.9453):

| cell | 6k | Δ vs B | Δ vs M 4 ub 1.7 | val/loss_std | gate |
|---|---:|---:|---:|---:|---|
| g2_M2_ub2.8_r0.64 | 2.0187 | +3.21% | +3.77% | 0.727 | 6k fail (stopped by the in-job bar 1.976) |
| g2_M4_ub2_r0.9 | 1.9585 | +0.13% | +0.68% | 1.046 | 6k pass → 10k (319128) |

M at the recon.-matched horizon is now a U with its bottom at M 4: 2 / 4 / 8 / 16 = 2.019 / 1.945 / 1.954 / 1.956 (6k).
M 2 has by far the lowest val/loss_std (0.727 vs 0.93–1.24), but its expectation is 3.8% worse than M 4's: two
factors (EMBED_DIM 6) are too few. M 4 at 1.2× its matched horizon (ub 2.0) is 0.68% behind ub 1.7 at 6k; M 8's longer
horizon was also behind at 6k (+0.33%) and ahead from 10k, so it goes on.
g2_M4_ub2_r0.9 10k (20:40 Nov 10) = 1.8566: +0.31% vs the best 10k (1.8508), −0.29% vs B, and 0.75% ahead of M 4 at ub 1.7
(1.8705): the longer horizon overtook it between 6k and 10k, as for M 8. Within 0.5% → on to 30k (319128).
M 8 ub 1.0 at 30k (21:13 Nov 10) = 1.6785 (full val., std 1.124), GenPPL 9.99 at entropy 3.93: 0.47% behind M 8 ub 1.2
(1.6706, GenPPL 9.04 at 3.90). At M 8 the longer horizon wins at 30k (ub 1.2 vs 1.0: +0.33% / −0.27% / −0.47% at 6k / 10k /
30k), as ub 0.6 vs 0.5 did in GOAL 1.
M 4 ub 2.0 at 30k (10:40 Nov 11) = **1.6723** (full val., std 1.096), GenPPL 9.74 at entropy 3.94: +0.10% vs M 8 ub 1.2
(1.6706, std 1.263), a tie (seed noise 0.32%), −0.65% vs B. M 4 and M 8 at 1.2× their matched horizons tie at 6k, 10k
and 30k (1.9585 / 1.8566 / 1.6723 vs 1.9606 / 1.8561 / 1.6706). M 4 has a 13% lower between-sequence std at the same
NELBO. The M question is settled at 30k: M 4-8 beat M 16 (B) by ~0.7%, and M 2 / M 32 are worse at 6k.
g2_M4_ub1.7_r1.06 at 30k (23:38 Nov 11, GCP 10) = **1.6811** (full val., std 0.984), GenPPL 9.59 at entropy 3.88: +0.53%
vs M 4 ub 2.0 (1.6723), +0.63% vs M 8 ub 1.2 (1.6706), −0.12% vs B. It led ub 2.0 at 6k and 10k (1.9453 / 1.8529 vs
1.9585 / 1.8566) and is behind at 30k. So at M 4 too, 1.2× the recon.-matched horizon wins at 30k (M 8: −0.47%, M 4:
−0.52%), and the horizon order at 6k / 10k is not the order at 30k. The shorter horizon keeps a lower between-sequence
std (0.984 vs 1.096).
g2_M16_sphere seed 2 at 30k (14:15 Nov 11) = **1.6857** (full val., std 1.289), GenPPL 10.53 at entropy 3.92: +0.15% vs
B (1.6832, a tie), +0.90% vs M 8 ub 1.2 (1.6706). Its 10k lead over B (−0.59%: 1.8510 vs 1.862) is gone at 30k. The sphere
map speeds up early training but does not lower the final NELBO at M 16. As the EMA test showed, a 6k / 10k gain at peak LR can
vanish under the decay. Seed 1 (13k → 30k, desa 409649, started 14:19, ~17 h) gives the second 30k seed.
g2_M16_sphere seed 1 at 30k (07:50 Nov 12) = **1.6765** (full val., std 1.288), GenPPL 10.53 at entropy 3.81. Two seeds:
1.6765 / 1.6857, mean 1.6811 (spread 0.55%): −0.12% vs B (1.6832), a tie; +0.63% vs M 8 ub 1.2 (1.6706). At M 16 the
sphere map's 10k gain (−0.6%, both seeds) does not survive to 30k.

## Wave F (user, 13:40 Nov 10: "tune the time horizon, curv, and time_exp to fit the growing M")

So far only the horizon followed M (ub ∝ M^−0.74, recon.-matched), with rate · ub = 1.8 (B's proposal shape) and
K −0.5 kept for every M. In unit time (τ = |K| t, hbfm.sh) the three knobs are: the unit horizon |K| ub (the clock),
the proposal shape rate · ub (how fast the trunc_exp density falls over [0, ub]: e^{rate · ub} = 6×), and, at a
fixed unit clock, the state scale R = 1/√|K| (GOAL 1, M 16: K −1 / −0.5 / −0.25 within ±0.3%).

1. Proposal shape per M, measured first. GOAL 1 set rate 3 at M 16 because the proposal then falls about as fast
   as the path-KL rate does (4.5× vs 5.6× over [0, 0.5]). More factors make the evidence arrive faster, so the
   path-KL rate should fall faster at large M and slower at small M. `nelbo_variance.py --ubs` at 0.1–1× the
   recon.-matched ub, on keep-6000 of M 4 (ub 2.4), M 8 (ub 1.2), B (M 16) and M 32 (ub 0.6), gives the
   cumulative path-KL P(t) of each, and so the fall of dP/dt over [0, ub] (desa 319281–319284, 1 GPU each,
   `--n 256 --draws 4`, `keep-6000-prof.ckpt` symlinks so the variance JSONs are not overwritten). The matched rate
   per M then sets the next cells.
2. Curvature at the large-M end: g2_M32_K0.25_ub0.72_r2.5 (desa 319290, queued) has the same unit clock as
   g2_M32_ub0.36_r5 (|K| ub 0.18, unit rate 10), so the pair isolates R (1.41 → 2) at M 32.
3. Horizon: the recon.-matched law, plus 1.2× of it for 30k (M 4 ub 2.0 running).

Profiles (14:15 Nov 10; 256 sequences × 4 draws, the same sequences for every M; cumulative path-KL P(t)). The fitted
rate minimises the time-sampling variance ∫ f² / q_r − (∫ f)² of the trunc_exp proposal q_r on [0, ub] for the measured
f = dP/dt (piecewise constant; per-t noise ignored; scratchpad `rate_fit.py`).

| keep-6000 of | matched ub | P(0.1 ub) / P(ub) | f falls over [0, ub] | fitted rate | fitted rate · ub | used rate · ub | t-variance at the used rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| g2_M4_ub2.4_r0.75 | 1.7 | 0.533 / 1.478 (36%) | 16× | 2.1 | 3.6 | 1.8 | 5.4× |
| g2_M8_ub1.2_r1.5 | 1.0 (1.2) | 0.619 / 1.442 (43%) | 24× (38×) | 4.3 (4.0) | 4.3 (4.8) | 1.8 | 5.7× (6.3×) |
| B (M 16) | 0.6 | 0.706 / 1.436 (49%) | 38× | 8.4 | 5.0 | 1.8 | 6.7× |
| g2_M32_ub0.6 | 0.36 | 0.785 / 1.602 (49%) | 37× | 13.7 | 4.9 | 1.8 | 6.4× |

The path-KL gets more front-loaded as M grows (the first 10% of the horizon holds 36% → 49% of it) up to M 16, and
the fitted shape rises with it (3.6 → 5.0) and then flattens. Every cell so far ran rate · ub = 1.8. In GOAL 1 at M 16, rate
4 (2.4) tied rate 3 in expectation (+0.3%) with a lower val/loss_std (1.07 vs 1.29), so the rate may buy variance more
than expectation. Cells at the fitted rate, each paired with the same cell at 1.8 (`--steps 6000,10000,30000 --variance 6000`):

| cell | site | pair (rate · ub 1.8) |
|---|---|---|
| g2_M8_ub1.2_r4 (4.8) | GCP job 15 | g2_M8_ub1.2_r1.5: 1.9606 / 1.8561 / 30k 1.6706 |
| g2_M4_ub1.7_r2.1 (3.6) | GCP job 16 | g2_M4_ub1.7_r1.06: 6k 1.9453 |
| g2_M32_ub0.36_r14 (5.0) | desa 319639 (queued) | g2_M32_ub0.36_r5 (GCP job 14) |
| g2_M32_K0.25_ub0.72_r7 | desa 319640 (queued) | g2_M32_ub0.36_r14: same unit clock (0.18) and unit rate (28); K −0.25 (R 2 vs 1.41) |

g2_M32_K0.25_ub0.72_r2.5 (319290, the R test at the old shape) was cancelled before it started and replaced by the r7 cell.

**Fitted-rate 6k (GCP, 1 A100 each, ~11:30 Nov 11): the fitted shape loses badly at M 4 and M 8.**

| cell | rate · ub | 6k | vs its rate · ub 1.8 pair | val/loss_std (pair) | gate |
|---|---:|---:|---:|---:|---|
| g2_M8_ub1.2_r4 (GCP 6) | 4.8 | 2.1130 | +7.77% (1.9606) | 0.754 (1.221) | past 1.976: stopped |
| g2_M4_ub1.7_r2.1 (GCP 7) | 3.6 | 2.0032 | +2.98% (1.9453) | 0.531 (0.935) | past 1.976: stopped |
| g2_M32_ub0.36_r14 (GCP 8, 17:50) | 5.0 | 2.1552 | +7.84% (r5: 1.9985) | 0.658 (1.447) | past 1.976: stopped |
| g2_M32_K0.25_ub0.72_r7 (GCP 9, 17:58) | 5.0 | 2.1544 | +7.80% (r5); −0.04% vs r14 | 0.636 | past 1.976: stopped |

At M 32 the fitted shape loses as at M 4 / 8. K −0.25 (R 2) vs K −0.5 (R 1.41) at the same unit clock and unit rate:
2.1544 vs 2.1552, a tie. The state scale R does not matter once the unit clock is fixed (GOAL 1's rate / |K|
equivalence, now at M 32).

The higher rate puts the training mass early in the clock. The per-batch spread falls by 38-43%, but the expectation
rises 3-8%. Matching the proposal to the path-KL's front-loading is not the lever. The NELBO wants training spread over
the late, recon.-relevant part of the horizon: rate · ub = 1.8 stays. GOAL 1's rate 4 vs 3 at M 16 (+0.3%, lower spread)
was the mild end of the same trade. The two M 32 cells (GCP 8, 9: rate · ub 5.0) are the same test at M 32. Their 6k
scores are due ~18:00; they stop by themselves past the bar.

## Wave G (user, 14:25 Nov 10: "you might also try MUON optimizer")

Code (additive; AdamW stays the default, so every other cell is unchanged): `trainer_base.MuonAdamW` and
`configs/config.yaml` `optim.name: ${oc.env:OPTIM_NAME,adamw}` (an env var, because `hbfm.sh` has no pass-through and
must not be edited while jobs run it; sweep.py cell key `opt`). Muon (Jordan et al. 2024): Nesterov momentum 0.95,
orthogonalized by 5 quintic Newton–Schulz steps (bf16), on the 2D weights inside the DiT blocks (attention qkv /
out, MLP, adaLN). AdamW on the rest: the word embedding, `in_proj`, the time embedding, the output layer, norms,
biases. The Muon update is scaled by 0.2 √max(fan_out, fan_in) so its RMS matches AdamW's (Liu et al. 2025,
"Muon is Scalable for LLM Training"), so the cell keeps B's LR schedule (peak 2e-3, held to 17.5k, then to 0).
Unit checks (CPU, scratchpad `muon_unit.py`): the AdamW group equals `torch.optim.AdamW` to 6e-8 over 5 steps; the
Muon update's singular values lie in [0.68, 1.12] after the scale, RMS 0.18; the state_dict round-trips. GPU smoke
(319726, 1 A5000, through `hbfm.sh`): Muon on 60 matrices (12 blocks × qkv, out, 2 MLP, adaLN), AdamW on 72 other
tensors; the resume from last.ckpt restores the optimizer state; 1.41 it/s vs 1.40 for AdamW (no measurable cost); the
NELBO eval runs (at step 60 both read ~22: the EMA weights are still ≈ the initialization).

| cell | site | pair |
|---|---|---|
| g2_M8_ub1.2_r1.5_muon | desa 320235 (GCP job 17 stopped at 16 min, 15:00 Nov 10) | g2_M8_ub1.2_r1.5 (AdamW): 1.9606 / 1.8561 / 30k 1.6706 |

15:00 Nov 10 (user): every GCP job stopped; checkpoints and results migrated to desa (status.md). The fitted-rate cells
g2_M8_ub1.2_r4 and g2_M4_ub1.7_r2.1 restart from 0 on desa (320236, 320238).

**Muon 6k (22:11 Nov 10) = 1.9233: −1.90% vs the same cell under AdamW (1.9606) and −1.67% vs B (1.956)**, the best 6k
of GOAL 2 by far (the sphere's 1.9402 was the best before) and the first knob past 1%. val/loss_std 1.225 (AdamW 1.221).
On keep-6000 (512 sequences × 8 draws, table below): NELBO 1.8140 vs 1.8490 (−1.89%). Both terms fall (recon. CE
0.254 vs 0.275, path-KL 1.560 vs 1.574); the estimator std (0.236 vs 0.230) and the between-sequence std (1.210 vs
1.212) do not move. Muon lowers the expectation, not the variance. The cell goes on to 10k and 30k in 320235 (whether
the lead holds once AdamW catches up is the open question: optimizers often converge late).
Muon 10k (01:25 Nov 11) = **1.8247: −1.69% vs AdamW (1.8561), −1.41% vs the best AdamW 10k (sphere 1.8508), −2.00% vs
B (1.862)**. The lead shrank by only 0.2 points from 6k to 10k, so it is not an early-training effect only. On to 30k.
The best 10k is now 1.8247 (10k rule bar 1.8338). The AdamW 30k runs that passed under the old bar (sphere seed 2,
M 4 ub 2.0) keep running: they answer the M and random-feature questions at 30k.
**Muon 30k (17:18 Nov 11, full val.) = 1.6513: −1.16% vs AdamW (1.6706), the best GOAL 2 score, +4.37% vs MDLM
(1.5821).** GenPPL 10.80 @ entropy 3.99 (AdamW 30k: val/nll on the training objective 1.3700 → 1.3504). The lead fell
from −1.90% (6k) and −1.69% (10k) to −1.16%: AdamW caught up during the decay, but only partly (3.6× the 0.32% noise of
a difference). nelbo_variance of keep-30000 for both (413479 / 413480 on desa) gives the term split at 30k.
Muon on the two other leading cells (00:50 Nov 11), at the head of the desa queue:

| cell | site | pair (AdamW) |
|---|---|---|
| g2_M16_sphere_muon | desa 339447 | g2_M16_sphere: 1.9402 / 1.8508 (seed 2: 1.9462 / 1.8510) |
| g2_M4_ub2_r0.9_muon | desa 339448 | g2_M4_ub2_r0.9: 1.9585 / 1.8566 |

g2_M16_sphere_muon 6k (08:05 Nov 11) = **1.9312** (val/loss_std 1.246): −0.62% vs its AdamW pair (mean of 2 seeds
1.9432; −0.46% vs seed 1), −1.27% vs B, +0.41% vs Muon M 8 ub 1.2 (1.9233). Past the 6k bar (1.976): on to 10k.
Muon helps the sphere cell a third as much as the coordinate cell (−1.90%) at 6k; the gap to seed noise (0.32%) is small.
Its variance (512 × 8, keep-6000): NELBO 1.8210, −1.12% vs the AdamW sphere 2-seed mean (1.8416), all in the recon.
CE at the horizon (0.3166 → 0.2909); the path-KL is flat (1.5251 → 1.5301). The estimator std (0.2354) and the
between-sequence std (1.248) do not move. Under Muon the sphere cell gains only recon. CE; the coordinate cell gained
in both terms (−0.021 recon., −0.015 path-KL).
g2_M16_sphere_muon 10k (12:30 Nov 11) = **1.8333** (val/loss_std 1.264): −0.95% vs AdamW sphere (2-seed mean 1.8509), up
from −0.62% at 6k (the coordinate cell's Muon gain shrank slightly, −1.90% → −1.69%). +0.47% vs Muon M 8 ub 1.2 (1.8247):
just inside the 10k rule (bar 1.8338). 339447 goes on to 30k.
g2_M16_sphere_muon 30k (09:10 Nov 12) = **1.6672** (full val., std 1.283), GenPPL 10.94 at entropy 3.99: −0.83% vs the AdamW
sphere (2-seed mean 1.6811; −0.55% vs seed 1), −0.95% vs B, +0.96% vs Muon M 8 (1.6513). Muon keeps 87% of its 10k gain
here (−0.62% / −0.95% / −0.83% at 6k / 10k / 30k), but the sphere cell at M 16 stays behind the coordinate cells at M 4-8
under Muon as under AdamW.
g2_M4_ub2_r0.9_muon 6k (14:55 Nov 11) = **1.9200** (val/loss_std 1.037): −1.97% vs its AdamW pair (1.9585), the same gain as
at M 8 (−1.90%), and a tie with Muon M 8 ub 1.2 (1.9233, −0.17%) at a 15% lower val/loss_std. On the coordinate cells Muon
gives a steady ~−1.9% at 6k. 339448 goes on (variance at 6k, then 10k, 30k).
Its variance (keep-6000, 512 × 8): NELBO 1.8112, −1.35% vs AdamW M 4 (1.8360), all in the recon. CE (0.2658 → 0.2408), path-KL
flat (1.5702 → 1.5705), estimator std 0.223 (0.219), between-seq std 1.020 (1.031). Under Muon the M 4 and sphere cells gain only
at the horizon; M 8 coordinates gained in both terms.
Muon M 4 10k (17:50 Nov 11) = **1.8147: −2.25% vs AdamW M 4 (1.8566), −0.55% vs Muon M 8 (1.8247), the best GOAL 2
10k** (val/loss_std 1.075; AdamW 1.082). Muon's lead grew from 6k (−1.97%) at M 4, while it shrank at M 8 (−1.90% →
−1.69%). 339448 goes on to 30k (~08:00 Nov 12). If 30k keeps ~2/3 of the 10k gain, as at M 8 (−1.16% of −1.69%),
Muon M 4 lands near 1.672 × (1 − 0.015) ≈ 1.647, a tie with Muon M 8's 1.6513.
Muon M 4 30k (08:05 Nov 12) = **1.6514** (full val., std 1.090), GenPPL 9.94 at entropy 3.91: −1.25% vs AdamW M 4 (1.6723),
+0.01% vs Muon M 8 (1.6513), an exact tie. Its 10k lead over Muon M 8 (−0.55%) is gone, and Muon keeps 56% of its 10k gain
at M 4 (−1.25% of −2.25%), 69% at M 8. M 4 and M 8 tie at 30k under both optimizers (AdamW +0.10%, Muon +0.01%); M 4
has the lower between-sequence std (1.090 vs Muon M 8's 1.252). 30k variance of Muon M 4 and AdamW M 4: 446953 / 446955.

Muon peak LR at 6k (GCP, ~11:30 Nov 11): **lr 4e-3 = 1.9167** (−0.34% vs lr 2e-3's 1.9233, a tie; val/loss_std 1.234),
lr 1e-3 = 1.9562 (+1.71%; std 1.198). The Muon optimum is at 2e-3 or above, as for AdamW in GOAL 1 (1e-3 → 2e-3:
−0.36% at 6k). lr 1e-3 was cancelled at 6k (12:05, GCP 12): it passes the bar but cannot be within 0.5% of the best 10k.
lr 4e-3 goes on to 10k / 30k (GCP 11). Its variance (keep-6000, 512 × 8): NELBO 1.8155 vs lr 2e-3's 1.8140, recon. CE
0.2611 / path-KL 1.5543 (lr 2e-3: 0.2543 / 1.5597), estimator std 0.2368, between-seq std 1.229.
lr 4e-3 10k (17:10 Nov 11) = **1.8346** (+0.54% vs lr 2e-3's 1.8247; val/loss_std 1.260): above the hand bar
(1.8338), cancelled at 10k (GCP 11, 17:15). Muon's peak LR stays 2e-3; the 6k tie did not carry to 10k.

### AdamW knobs (wave H, 09:58 Nov 11)

User (~09:45): "You might also try tune adamw paprameter, it seems optimizer helps a lot" and "Also refer to
https://arxiv.org/pdf/2312.02696" (EDM2, Karras et al., "Analyzing and Improving the Training Dynamics of Diffusion
Models"; saved as `papers/Analyzing and Improving the Training Dynamics of Diffusion Models.pdf`). GOAL 1 tuned only the
LR and its schedule; β1 0.9, β2 0.999, eps 1e-8 and weight decay 0 are the config defaults. What EDM2 says about them:
- β2 0.999 → 0.99 (their config B): "significantly reduce Adam's response time to changes in gradient magnitudes".
  The largest effect was early in training, with some help at the end.
- Weight growth makes the effective LR drift unevenly across layers. Their fix is forced weight normalization
  (config E, FID 3.75 → 3.02) plus inverse-sqrt LR decay. In a standard network, weight decay is the classical control
  (Kosson et al. 2305.17212, "rotational equilibrium"). Muon's per-matrix update normalization is a related control,
  so this may be part of Muon's gain.
- Post-hoc EMA: the EMA length matters a lot, and tuned after training it makes the LR-decay setting matter less.

Code (additive, defaults unchanged): `configs/config.yaml` reads optim.weight_decay / beta1 / beta2 / eps from
OPTIM_WD / OPTIM_BETA1 / OPTIM_BETA2 / OPTIM_EPS, and eval.disable_ema from EVAL_DISABLE_EMA (true = evaluate the
raw weights). `trainer_base.configure_optimizers`: with weight decay > 0, AdamW decays only the blocks' 2D weights
(Muon's set). The embeddings, in / out layers, time embedding, norms, biases and noise schedule are not decayed. With
weight decay 0 there is still a single param group, so earlier runs' optimizer states load. sweep.py cell keys `b2`, `wd`.

| cell | change vs g2_M8_ub1.2_r1.5 (AdamW 1.9606 / 1.8561 / 30k 1.6706 full val) | site |
|---|---|---|
| g2_M8_ub1.2_r1.5_b2-0.99 | β2 0.99 (EDM2 config B) | GCP 16 (moved from desa 401759, 12:00) |
| g2_M8_ub1.2_r1.5_b2-0.95 | β2 0.95 (brackets it) | GCP 13 (moved from desa 401760, 11:50) |
| g2_M8_ub1.2_r1.5_wd0.1 | weight decay 0.1 on the blocks' matrices (lr·wd = 2e-4/step, an equilibrium time of ~5k steps) | GCP 14 (moved from desa 401761, 11:50) |
| g2_M8_ub1.2_r1.5_muon_wd0.1 | Muon + weight decay 0.1 on the hidden matrices (Liu et al. 2025's Muon recipe; pair: Muon 1.9233 / 1.8247) | GCP 15 (12:05) |

Each runs 0 → 6k → 10k → 30k in one job with the in-job bars, plus a variance check at 6k. They queue after Muon M 4 ub 2
(339448); sphere seed 1 (329721, 13k → 30k) is on hold behind them.

EMA test, no new training (401718, with a GPU smoke test of the new knobs): the 10%-val stage score of
g2_M8_ub1.2_r1.5's keep-30000 with EMA vs raw weights, and keep-10000 raw vs its EMA stage score (1.8561). The EMA is
min(0.9999, (1+n)/(10+n)) per optimizer step: a window of ~1k steps at 10k and ~3k at 30k. A raw-EMA gap would make
the EMA length a free lever: keep-*.ckpt every 2k steps allow a post-hoc average.

Smoke (401718, 10:15): default = one AdamW group (β2 0.999, weight decay 0), and a checkpoint resumes. OPTIM_WD 0.1 +
OPTIM_BETA2 0.95 = 60 block matrices with weight decay 0.1 and 72 other tensors with 0 (Muon's 60 / 72 split), both
groups at β2 0.95, and a checkpoint resumes. An existing run's keep-30000 holds one group, as before.
MuonAdamW now also decays only the hidden matrices (its AdamW group gets weight decay 0; every earlier Muon cell ran
weight decay 0, so none changes). CPU check (407570): with zero gradient a Muon matrix shrinks by lr · wd and an
AdamW tensor does not.

EMA vs raw weights, g2_M8_ub1.2_r1.5 (stage protocol: the same 10% of validation and t draws, so the pairs differ only
by the weights):

| checkpoint | EMA | raw | raw vs EMA |
|---|---:|---:|---:|
| keep-10000 (peak LR 2e-3, EMA window ~1k steps) | 1.8561 | 1.9516 | +5.1% |
| keep-30000 (end of the WSD decay, LR → 0) | 1.6907 | 1.6881 | −0.16% |

At the peak LR the iterate is noisy and the EMA is worth 5%. At 30k the LR decay has already averaged, and the EMA,
which still weights the higher-LR steps of the last ~3k, is slightly worse. So EMA length is not a lever for the 30k
NELBO (about 0.16% at most, from raw weights). It does mean the 6k / 10k stage scores measure EMA-averaged
iterates at peak LR. A knob that lowers the noise at peak LR (Muon, β2) can gain at 6k / 10k more than it keeps at 30k:
the 30k scores decide.

**Wave H 6k (GCP, ~19:30-20:05 Nov 11), pair AdamW 1.9606:**

| cell | 6k | vs AdamW | val/loss_std | keep-6000 variance (NELBO / recon. / path-KL / est. std) |
|---|---:|---:|---:|---|
| g2_M8_ub1.2_r1.5_b2-0.95 | **1.9418** | −0.96% | 1.217 | 1.8335 / 0.2691 / 1.5644 / 0.232 (AdamW: 1.8490 / 0.2748 / 1.5742 / 0.230) |
| g2_M8_ub1.2_r1.5_b2-0.99 | 1.9524 | −0.42% | 1.224 | 1.8409 / 0.2716 / 1.5693 / 0.237; cancelled after 6k (GCP 16, 20:20): b2 0.95 carries the β2 question |
| g2_M8_ub1.2_r1.5_wd0.1 | 1.9759 | +0.78% | 1.223 | cancelled at 6k (GCP 14, 20:15): under the 1.976 bar, but its pair's 10k is 2.3% behind the best |
| g2_M8_ub1.2_r1.5_muon_wd0.1 | 1.9341 | +0.56% vs Muon 1.9233 | 1.225 | 1.8290 / 0.2584 / 1.5706 / 0.237 (Muon: 1.8140 / 0.2543 / 1.5597 / 0.236); cancelled (GCP 15, 20:20) |

β2 0.95 gets half of Muon's 6k gain (−1.90%), in both NELBO terms, with the estimator std unchanged: like Muon, it
lowers the expectation. Weight decay 0.1 on the blocks' matrices hurts, under AdamW (+0.78%) and under Muon (+0.56%,
mostly in the path-KL): over 30k steps the weight norms need no control here. The β2 trend is monotone in 1 − β2 (0.001 / 0.01 / 0.05 → 0 / −0.42 / −0.96%). Both go on
to 10k in their jobs. Muon's AdamW group (embeddings, readout, norms, biases) reads the same OPTIM_BETA2, so the
combination is a single knob: **g2_M8_ub1.2_r1.5_muon_b2-0.95** (desa 419888, 20:10; 6k → variance → 10k → 30k, pair
Muon 1.9233 / 1.8247 / 30k 1.6513; on the 4 desa GPUs that Muon M 8 freed).
Muon + β2 0.95 6k (01:00 Nov 12) = 1.9256 (val/loss_std 1.208): +0.11% vs Muon (1.9233), a tie (seed noise 0.32%).
Under Muon, β2 0.95 reaches only the AdamW group (embeddings, readout, norms), and that does not move the NELBO; under
AdamW the −0.96% came with the blocks' matrices, which Muon already handles. It passes the 6k bar and goes on to 10k
(variance of keep-6000 in-job); the hand rule at 10k (within 0.5% of the best 10k, 1.8147) decides 30k.
Its keep-6000 variance: 1.8136 / 0.2665 / 1.5471 / est. std 0.233 (Muon: 1.8140 / 0.2543 / 1.5597 / 0.236): the same
NELBO, with 0.012 moved from the path-KL to the recon. CE, and the same estimator std.
AdamW β2 0.95 10k (01:40 Nov 12, GCP 13) = 1.8421 (val/loss_std 1.243): −0.75% vs AdamW (1.8561), +1.51% vs the best 10k
(Muon M 4, 1.8147), so past the 0.5% hand rule (1.8238): cancelled (GCP 13, 01:45). Its gain shrinks with training
(−0.96% / −0.75% at 6k / 10k), as Muon's did (−1.90% / −1.69% / −1.16% at 6k / 10k / 30k); at Muon's ratio it would
keep ~−0.5% at 30k (~1.662), behind Muon M 8 (1.6513).
Muon + β2 0.95 10k (04:15 Nov 12, desa 419888) = 1.8336 (val/loss_std 1.234): +0.49% vs Muon (1.8247), +1.04% vs the best
10k (Muon M 4, 1.8147): past the hand rule, cancelled (04:20). β2 0.95 on Muon's AdamW group ties at 6k and hurts at 10k.

## Gate (set before any result)

All stage scores are the exact NELBO on the same random 10% of validation (`SEED=1`, `EVAL_BS=16`). The
peak LR is held to 20k, so a cell's 6k and 10k scores compare directly with B's.
- 6k (1/5): NELBO < 3.0 (user) and ≤ 1.976 (B's 1.956 + 1%). Horosphere gets +2% (≤ 1.995): under the CE it
  started far behind and then caught up.
- 10k (1/3): NELBO < 2.6 (user) and ≤ 0.5% above the better of B (1.862) and the best GOAL 2 cell.
- A cell that passes 10k trains to 30k (full evals: NELBO, val PPL, 64 samples at T_MAX = ub).
- The next stage is queued `afterok` behind the running one (`--after`) so the slot is not lost. It is
  cancelled if the score fails the gate (this experiment's jobs may be cancelled without asking, user,
  2026-10-31). Since 2026-11-09 17:05 the 10k and 30k stages are one job (`--steps 10000,30000`, sweep.py
  `chain`) that exits by itself past the 6k bar or B's 10k bar (sweep.py `GATE`); the cross-cell 10k rule is by hand.
- Seed noise (GOAL 1): 0.22% per run, 0.32% for a difference. Gaps under ~0.5% are ties.

## Variance (question 4)

`nelbo_variance.py` on each wave-A cell's keep-6000.ckpt and on B's: 512 sequences × 8 draws at the
cell's own ub. It gives the NELBO split into recon. CE + path-KL, the estimator std and the between-sequence
std. Same protocol as GOAL 1's table "Each model at its own horizon".

| keep-6000 of | NELBO | recon. CE | path-KL | estimator std | between-seq std | total std |
|---|---:|---:|---:|---:|---:|---:|
| B (M 16, ub 0.6, rate 3) | 1.8497 | 0.3184 | 1.5313 | 0.2333 | 1.2581 | 1.2758 |
| g2_M8_ub1.2_r1.5 | 1.8490 | 0.2748 | 1.5742 | 0.2298 | 1.2120 | 1.2299 |
| g2_M32_ub0.3_r6 | 1.8854 | 0.3692 | 1.5163 | 0.2271 | 1.2735 | 1.2900 |
| g2_M32_ub0.6 | 1.9734 | 0.2014 | 1.7721 | 0.3693 | 2.0432 | 2.0705 |
| g2_M16_horo | 1.8647 | 0.2976 | 1.5671 | 0.2386 | 1.2622 | 1.2807 |
| g2_M4_ub2.4_r0.75 | 1.8732 | 0.2055 | 1.6677 | 0.2348 | 1.1333 | 1.1534 |
| g2_M8_ub1_r1.8 | 1.8412 | 0.3213 | 1.5198 | 0.2108 | 1.0685 | 1.0857 |
| g2_M4_ub1.7_r1.06 | 1.8335 | 0.3197 | 1.5138 | 0.2089 | 0.9246 | 0.9443 |
| g2_M4_ub2_r0.9 | 1.8360 | 0.2658 | 1.5702 | 0.2192 | 1.0314 | 1.0507 |
| g2_M8_ub1.2_r1.5_muon | 1.8140 | 0.2543 | 1.5597 | 0.2359 | 1.2097 | 1.2287 |
| g2_M16_sphere seed 2 | 1.8466 | 0.3170 | 1.5296 | 0.2307 | 1.2487 | 1.2662 |
| g2_M16_sphere | 1.8366 | 0.3161 | 1.5205 | 0.2351 | 1.2454 | 1.2636 |
| g2_M16_sphere_muon | 1.8210 | 0.2909 | 1.5301 | 0.2354 | 1.2476 | 1.2659 |
| g2_M4_ub2_r0.9_muon | 1.8112 | 0.2408 | 1.5705 | 0.2228 | 1.0204 | 1.0406 |

The same protocol on keep-30000 (17:25 Nov 11; the first 512 sequences are an easier block, ~0.08-0.11 below the
full-validation score: 1.5842 here vs 1.6706 full, 1.5684 vs 1.6513):

| keep-30000 of | NELBO | recon. CE | path-KL | estimator std | between-seq std | total std |
|---|---:|---:|---:|---:|---:|---:|
| g2_M8_ub1.2_r1.5 (AdamW) | 1.5842 | 0.2111 | 1.3731 | 0.2326 | 1.2510 | 1.2688 |
| g2_M8_ub1.2_r1.5_muon | 1.5684 | 0.1972 | 1.3712 | 0.2307 | 1.2507 | 1.2681 |
| g2_M4_ub2_r0.9 (AdamW; 08:10 Nov 12) | 1.5832 | 0.2008 | 1.3824 | 0.2151 | 1.0860 | 1.1035 |
| g2_M4_ub2_r0.9_muon (08:10 Nov 12) | 1.5636 | 0.1911 | 1.3726 | 0.2149 | 1.0792 | 1.0968 |

At 30k Muon's whole gain (−0.0158, −1.00%) is in the recon. CE at the horizon (−0.0139); the path-KL is flat (−0.0019,
−0.13%), and both stds are unchanged. At 6k Muon lowered both terms (path-KL −0.0145): AdamW's decay caught up on the
path-KL but not at the horizon. The path-KL is 87% of the NELBO at 30k (1.37 of 1.57), and it fell 13% from 6k
(1.574 → 1.373) while the recon. CE fell 23% (0.275 → 0.211).
At M 4 Muon's 30k gain (−0.0196, −1.24%) splits evenly: recon. CE −0.0097, path-KL −0.0098 (−0.71%); the stds do not
move. M 4 vs M 8 at 30k (same optimizer): the same NELBO, with less recon. CE (0.201 vs 0.211) and more path-KL (1.382 vs
1.373) under AdamW, and a lower estimator std (0.215 vs 0.233, −8%) and between-sequence std (1.086 vs 1.251, −13%).
So at 30k smaller M lowers both variance terms, which at 6k it did not (estimator std flat in M there).

Across M at the matched horizon (M 8 / 16 / 32): the estimator std stays at 0.227–0.233, so M moves the
expectation, not the estimator variance (the between-sequence spread does fall with M; see the M 4 row below). The gap is the recon. CE at the horizon (0.275 / 0.318 / 0.369); the path-KL
barely moves (1.574 / 1.531 / 1.516). ub ∝ 1/M therefore under-matches the clock of a larger M.
M 32 at B's ub 0.6 (a clock twice as long): the recon. CE falls to 0.201 but the path-KL rises by 0.256 (+6.7%),
and the estimator std (+58%) and the between-sequence std (+62%) both grow. So M moves the variance only
through the clock length M·ub. At a matched clock it does not.

M 8 at the matched horizon: the same expectation (−0.04%) and estimator std (−1.5%); the NELBO moves from the
recon. CE at the horizon (−0.044) into the path-KL (+0.043). The between-sequence std is 3.7% lower.

With M 4 (02:15 Nov 10) the full matched-horizon row, M 4 / 8 / 16 / 32:

| | M 4 | M 8 | M 16 (B) | M 32 |
|---|---:|---:|---:|---:|
| NELBO | 1.8732 | 1.8490 | 1.8497 | 1.8854 |
| recon. CE at ub | 0.2055 | 0.2748 | 0.3184 | 0.3692 |
| path-KL | 1.6677 | 1.5742 | 1.5313 | 1.5163 |
| estimator std | 0.2348 | 0.2298 | 0.2333 | 0.2271 |
| between-seq std | 1.1333 | 1.2120 | 1.2581 | 1.2735 |

- The estimator std (one sequence's MC noise over draws) is flat in M (0.227–0.235).
- The between-sequence std falls with fewer factors (1.274 → 1.133, −11% from M 32 to M 4). This is the spread
  of the NELBO itself over the data, not estimator noise.
- The expectation is a U with its floor at M 8–16. Fewer factors trade recon. CE at the horizon for path-KL.
  Under ub ∝ 1/M, M 4's clock runs too long (recon. CE 0.205, path-KL +0.136 vs B) and M 32's too short.

M 8 at ub 1.0 (02:40 Nov 10) has B's recon. CE (0.321 vs 0.318), so its clock is matched to B's in the sense
that matters, and there it wins on both moments:

| keep-6000 | B (M 16, ub 0.6) | M 8, ub 1.0 | Δ |
|---|---:|---:|---:|
| NELBO | 1.8497 | 1.8412 | −0.46% |
| path-KL | 1.5313 | 1.5198 | −0.75% |
| estimator std | 0.2333 | 0.2108 | −9.6% |
| between-seq std | 1.2581 | 1.0685 | −15.1% |

So, corrected: at a clock matched by recon. CE, fewer factors lower the expectation and both the estimator
and the between-sequence std. The flat estimator std above came from ub ∝ 1/M, which does not match the
clocks. Fit to M 8, the recon.-matched horizon is ub ≈ 0.6 (M / 16)^−0.74: M 4 → 1.7, M 32 → 0.36. Both are
queued on GCP (wave D below).

M 4 at ub 1.7 (13:30 Nov 10) lands on B's recon. CE (0.320), so the law holds two halvings out. At recon.-matched clocks:

| keep-6000 | M 16 (B, ub 0.6) | M 8 (ub 1.0) | M 4 (ub 1.7) |
|---|---:|---:|---:|
| NELBO | 1.8497 | 1.8412 (−0.46%) | 1.8335 (−0.88%) |
| recon. CE at ub | 0.3184 | 0.3213 | 0.3197 |
| path-KL | 1.5313 | 1.5198 | 1.5138 |
| estimator std | 0.2333 | 0.2108 (−9.6%) | 0.2089 (−10.5%) |
| between-seq std | 1.2581 | 1.0685 (−15.1%) | 0.9246 (−26.5%) |

So question 4 for M: at a matched clock, fewer factors lower the expectation (all of it in the path-KL), the estimator
std (mostly from 16 to 8) and the between-sequence std (steadily, −27% at M 4).

Horosphere readout (same M, ub, rate as B): +0.81% in expectation. Its readout at the horizon is better (recon. CE
−0.021), but the path-KL is worse by more (+0.036). The variance barely moves (estimator std +2.3%, between-sequence
std +0.3%). So forward_type moves the expectation, not the variance.

Sphere map (same M, ub, rate as B): −0.71% in expectation, all of it in the path-KL (−0.0108). The recon. CE at
the horizon is unchanged (0.316 vs 0.318), so the clock is the same and the model denoises better along the path.
The variance does not move (estimator std +0.8%, between-sequence std −1.0%). So the random feature moves the
expectation, not the variance. Of the three knobs, only M (at a matched clock) lowers the variance.

## Compute and logging

- desa only (A6000 / A5000, 4 GPUs × micro-batch 16 per cell; GOAL 1: ~3.3 s/step at S 16, ~13% slower at
  S 64, so ~6 h to 6k, ~4 h more to 10k, ~20 h more to 30k). Horosphere ~2.4× that. All 20 desa
  A6000/A5000 GPUs were in use by other users at submission, so the start depends on the queue.
- GCP (setup.md approves it; the user, 2026-11-09: "Don't use ch2263 for this experiment, use GCP instead"):
  `sweep.py --site gcp`, one A100 40 GB VM at a time (A2_CPUS = 12), 1 GPU × micro-batch 32 (accumulation 16).
  It runs the naive cells: their DiT is bf16 tensor-core work, where the A100 is fastest. The horosphere readout is
  FP32 without tensor cores (TF32 pinned off), where an A100 (19.5 TFLOPS) is slower than desa's A6000 / A5000
  (39 / 28), so horosphere stays on desa. g2_M16_sphere moved there (GCP job 2; the desa job 194646 was cancelled
  before it ran). Its partitions power a VM down as soon as its job ends (PowerDownOnIdle), and A100s are hard to
  get, so a GCP cell runs its remaining stages as one job (`--steps 10000,30000`, sweep.py `chain`), which stops by
  itself past a GATE bar; it is queued afterok behind the running stage.
- Measured speed: g2_M32_ub0.6 on 4× A5000 runs 1.77 micro-batch/s (accumulation 8), 4.5 s/step, ~7.5 h to 6k.
  Smoke (1 A5000, micro-batch 16): naive 1.0–1.5 it/s, horosphere 0.33 it/s (peak 19.8 GB), so horosphere is ~3.3×.
- W&B: the train script logs offline (it hard-codes `+wandb.offline=true` and `wandb.project=tinystories-flm`).
  `sweep.py --site desa --wandb-sync` uploads each cell as one run of project `hbfm_elbo_tinystories_256`,
  with its stage NELBOs and finals in the summary.
