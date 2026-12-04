## Goal

Follow the setup.md, finish todo tags, I want to know which is the best config. You don't need to fill every column, the goal is to figure out the best config and score.

Also, train ada_ce and ada_elbo models in DUO Variance Reduction ``adaptive-log-linear`` and CE/ELBO loss Sweep. Skip if the training loss got NaN or Inf during training



<!-- claude:status:begin -->
## Status and best config so far (Claude, 12:52 EST Dec 4; this block is rewritten as results land)

**Best config so far (not final): three configs tie at 38.4 to 39.1 on GSM8K test. Hard ctrl: 34.4.**

| config (hard set, T 1e-3, 180 steps) | draws 1-3 | draws 4-5 | all 5 |
|---|---:|---:|---:|
| **ada_ce g1.0 t0.5**, 10k, standard decode, sampled on the plain log-linear schedule | **38.7** | **38.9** | 38.8 |
| **NELBO g1.0 t0.5**, 10k, evidence weight w 0.45 | 38.3 | 40.2 | 39.1 |
| **context g1.0 t0.8** (NELBO), 20k, standard decode | 38.4 | 38.4 | 38.4 |

- **By the rule the winner is ada_ce g1.0 t0.5, score 38.9.** The rule, registered before the draws: the winner is
  the best mean over eval draws 1 to 3, and its score is its mean over draws 4 and 5, which no selection used.
  Until 07:16 EST Dec 4 the rule picked the NELBO config (score 40.2).
- **The three are not separated:** over the five draws ada_ce minus NELBO is -0.3 +- 0.6 and ada_ce minus context
  is +0.4 +- 0.7. Each is 4.0 to 4.6 points above hard ctrl (+4.3 +- 0.7, +4.6 +- 0.7 and +4.0 +- 0.7).
- **The context config is new (five draws complete at 12:41 EST Dec 4).** It is the only one of the three that
  samples with the unchanged sample script: standard decode, no evidence weight, no schedule switch. It is the run
  with `training.self_correction_context=0.5` at g1.0 t0.8, taken at 20k steps. That training option exists only
  in my code copy (`bssc_code_ctx`), not in the repo.
- **No effect of tau shows for ada_ce at g1.0:** on the log-linear schedule t0.8 scores 38.5 and t1.0 scores 38.2
  over five draws. t0.5 minus them: +0.3 +- 0.5 and +0.5 +- 0.5.
- **ada_ce needs the log-linear schedule in the sampler.** Sampled on its learned schedule, as the sample script
  does, the same checkpoint scores 22.7 (question 2 below). To run it: `python unsched.py <repo> <checkpoint>
  <copy>` (in this folder; it switches the learned schedule off in a copy of the checkpoint), then the sample
  script on the copy with `ADAPTIVE=True TEMPERATURE=1e-3 NOISE_REMOVAL=greedy STEPS=180`. **If the ada rows must
  sample on the learned schedule, the rule's winner is the context config, score 38.4.** (Until 12:41 that was
  the NELBO config: it has 38.3 on draws 1 to 3 against the context config's 38.4.)
- The NELBO config decodes with `POSTERIOR_DECODE=True POSTERIOR_EVIDENCE=0.45 TEMPERATURE=1e-3
  NOISE_REMOVAL=greedy`. These two options exist only in my code copy (`bssc_code_last`), not in the repo.
- **What can still change it:** the checkpoints still to come, 30k of nine runs and 20k of two ada_elbo runs.
  - The one to watch is context g1.0 t0.8 at 30k (checkpoint about 14:05, cells about 16:30). The three context
    runs that have a 30k cell are about 2 points lower there than at 20k.
  - The 20k checkpoints of the adaptive runs do not threaten a 10k winner: on log-linear ada_ce g1.0 t0.5 falls
    from 38.5 to 28.9 and g1.0 t0.8 from 38.7 to 33.2.

**Two questions for you.**

**1. Which runs are `ada_elbo`?** You added "use USDM noise scheduler as original paper describe" to the ada_elbo line
of the first section and a new `ada_elbo_linear` line. The three runs that fill the `ada_elbo` rows
(`LOSS_TYPE=elbo ADAPTIVE=True`, the python of your commit) use the log-linear alpha_t = 1 - t as the discrete
process's own schedule, remapped by the adaptive schedule; the NELBO takes alpha_t and its slope from the remapped
schedule. Nothing in the repo's DUO path computes Duo's `usdm_alpha_t` = T(alpha~_t).
- If `ada_elbo` means the NELBO with Duo's `usdm_alpha_t` (my reading of your lines): the present runs are your
  `ada_elbo_linear`, and `ada_elbo` needs new code and four new trainings of about 20 hours each. I have not started
  them; my defaults for it are in EXPERIMENT.md "Added Dec 4". Say go, or change them.
- If the present runs are what you call `ada_elbo`: nothing changes.

**2. Which sampler fills the ada_ce / ada_elbo rows?** The rows hold the evals on each run's learned schedule, as
the sample script samples. That schedule costs up to 16 points at 10k (table under "New" below); the weights are
fine. The cells on the plain log-linear schedule stand in the note under each table, and the rule's winner is one
of them. Say if they should replace the cells of the rows.

**The cells with five eval draws.** The tables below hold one draw per cell (seed 1). Seventeen cells have five
(seeds 1 to 5):

| config | checkpoint | decode | draws 1-3 | draws 4-5 | all 5 |
|---|---|---|---:|---:|---:|
| g1.0 t0.5 NELBO | 10k | w 0.45 | 38.3 | 40.2 | 39.1 |
| g1.0 t0.5 ada_ce, log-linear | 10k | standard (w 0) | **38.7** | **38.9** | 38.8 |
| g1.0 t0.5 NELBO | 10k | w 0.5 | 38.0 | 39.3 | 38.5 |
| g1.0 t0.8 ada_ce, log-linear | 10k | standard (w 0) | 38.6 | 38.4 | 38.5 |
| context g1.0 t0.8 | 20k | standard (w 0) | 38.4 | 38.4 | 38.4 |
| g1.0 t1.0 ada_ce, log-linear | 10k | standard (w 0) | 38.1 | 38.4 | 38.2 |
| context g1.0 t0.8 | 20k | w 0.1 | 38.3 | 38.0 | 38.2 |
| context g0.9 t0.5 | 20k | standard (w 0) | 37.7 | 38.2 | 37.9 |
| context g1.0 t0.5 | 20k | standard (w 0) | 38.2 | 37.3 | 37.9 |
| g1.0 t1.0 ada_ce | 10k | standard (w 0) | 37.9 | 37.7 | 37.8 |
| g1.0 t1.0 ada_ce | 10k | w 0.05 | 37.8 | 37.8 | 37.8 |
| g1.0 t1.0 NELBO `-orow-mv` | 20k | w 0.6 | 37.5 | 37.3 | 37.4 |
| g0.9 t0.5 NELBO | 10k | w 0.4 | 37.5 | 37.2 | 37.4 |
| g1.0 t1.0 NELBO `-orow-mv` | 10k | w 0.3 | 37.6 | 36.7 | 37.2 |
| context g1.0 t0.8 | 10k | standard (w 0) | 37.2 | 36.6 | 36.9 |
| g0.9 t0.8 NELBO | 10k | w 0.2 | 36.6 | 35.4 | 36.1 |
| hard ctrl | 20k | standard (w 0) | 34.5 | 34.4 | 34.4 |

- "log-linear" marks an adaptive run sampled on the plain log-linear schedule; the other ada_ce cells sample on the
  learned schedule.
- The other six of the first seven rows are within about one standard error of the rule's winner (second row): the
  draws do not order them. The winner minus the next cells, paired over the five draws: context g0.9 t0.5 and
  g1.0 t0.5 at 20k +0.9 +- 0.7 each; ada_ce g1.0 t1.0 on its learned schedule +1.0 +- 0.6; context g1.0 t0.8 at
  10k +1.9 +- 0.6.
- w 0.45 is the weight calibrated on training rows for that checkpoint, so no test data chose it.
- Each top config is the best checkpoint of its run (one draw per other checkpoint). The NELBO run is at 33.4 at
  20k (w 0.8). On log-linear the ada_ce g1.0 runs fall after 10k: t0.5 to 28.9 at 20k, t0.8 to 33.2, t1.0 to 35.5
  (19.4 at 30k). Context g1.0 t0.8 has 36.8 at 10k; its 30k is still training.
- T 1 cannot win: its best cell is 25.8 (g0.9 t0.8 NELBO 30k, last-step weight 0.5).
- Limits: one training seed per run; the checkpoint (10k or 20k) was chosen on the test set. No ada_ce run without
  self-correction rows exists (your choice of Nov 28), so ada_ce minus hard ctrl mixes the loss change and the
  self-correction rows.

New (one draw each, T 1e-3):
- **Adaptive runs: the learned schedule hurts the sampler, the weights are fine.** At g1.0 with tau < 1 no training
  row has a clock below 1 - tau, and the schedule fitted on the rest is steep at its ends: on ada_ce g1.0 t0.5 a
  180-step sampler crosses alpha 0 to 0.2 in one step and alpha 0.7 to 1 in one step (log-linear: 36 and 54 steps).
  The same weights on the two schedules, standard decode (learned schedule -> log-linear):

  | ada_ce | 10k | 20k | 30k |
  |---|---:|---:|---:|
  | g1.0 t0.8 | 32.8 -> **38.7** | 26.6 -> 33.2 | |
  | g1.0 t0.5 | 22.7 -> **38.5** | 15.5 -> 28.9 | |
  | g1.0 t1.0 | 36.6 -> **38.4** | 33.4 -> 35.5 | 18.9 -> 19.4 |
  | g0.9 t0.5 | 32.4 -> 35.6 | 34.7 -> 36.4 | |
  | g0.9 t0.8 | 34.9 -> 35.0 | 33.8 -> 35.0 | |

  On log-linear the three g1.0 runs are level at 10k (38.4 to 38.7) and fall by 20k. The two g0.9 runs are about
  3 points lower at 10k and hold at 20k.
- **ada_elbo at 10k**, the best of w 0.4 / 0.6 / 0.8 on each schedule, next to the NELBO run of the same arm without
  the adaptive schedule:

  | ada_elbo, 10k | learned schedule | log-linear | plain NELBO |
  |---|---:|---:|---:|
  | g0.9 t0.5 | 33.1 (w 0.4) | 34.6 (w 0.4) | 37.9 (w 0.4) |
  | g1.0 t0.8 | 23.9 (w 0.6) | 32.0 (w 0.6) | 36.0 (w 0.6) |
  | g1.0 t0.5 | 23.7 (w 0.8) | 33.4 (w 0.6) | 37.3 (w 0.4) |

  On log-linear each ada_elbo run is 3 to 4 points below the plain NELBO run. With the standard decode (w 0) on the
  learned schedule the ada_elbo runs score 18.3, 1.1 and 0.9: a NELBO run needs the evidence weight. At 20k
  ada_elbo g0.9 t0.5 is below its 10k: its best cell is 28.7 (log-linear, w 0.6) against 34.6, and the plain NELBO
  run has 35.3 at 20k. The 20k cells of ada_elbo g1.0 t0.8 are queued (standard decode: 0.0).
- **Context runs**, standard decode, first draw:

  | context run | 10k | 20k | 30k |
  |---|---:|---:|---:|
  | g1.0 t0.8 | 36.8 | **37.8** | |
  | g0.9 t0.8 | 34.0 | 37.4 | |
  | g1.0 t0.5 | 35.9 | 36.8 | 35.0 |
  | g0.9 t0.5 | 35.6 | 36.2 | 34.1 |
  | g1.0 t1.0 | 34.9 | 35.6 | 33.5 |
  | hard ctrl | 32.6 | 33.7 | 33.4 |

  The three context runs with a 30k cell peak at 20k. Over five draws the 20k cells score 38.4 (g1.0 t0.8), 37.9
  (g0.9 t0.5) and 37.9 (g1.0 t0.5): 4.0, 3.4 and 3.4 points above hard ctrl on the unchanged sampler. g1.0 t0.8
  minus each of the other two: +0.6 +- 0.6. A weight of 0.1 does not help: on g1.0 t0.8 at 20k it is -0.3 +- 0.5
  against the standard decode over five draws (the first draw alone said +0.4).

Still running (state at 12:45 EST Dec 4; all nine trainings run; the times assume no further preemption):
- Context: g1.0 t0.5 is done (30k: 35.0 with the standard decode); g1.0 t0.8 is at 28.2k (30k about 14:05); g0.9
  t0.8 at 24.5k (30k about 16:45).
- ada_ce: g1.0 t0.8 is at 28.6k (30k about 13:20); g0.9 t0.8 at 24.1k (about 14:55); g1.0 t0.5 at 25.7k (about
  15:20); g0.9 t0.5 at 24.2k (about 16:35).
- ada_elbo: g0.9 t0.5 is at 24.2k (30k about 15:30); g1.0 t0.8 at 21.3k (about 19:05; its 20k cells are queued);
  g1.0 t0.5 at 18.7k (20k about 13:50, 30k about 22:05).
- The cells of a checkpoint have landed 2 to 2.5 hours after its save, so the last cells are due between midnight
  and 01:00.
- Two ada_ce trainings (g1.0 t0.8 at 11:17, g0.9 t0.8 at 11:31) restarted on the node with the broken GPU
  (awang-compute-01) after a preemption and failed at start-up. The tick resubmitted both without that node, and
  both train again. A requeued job keeps its old exclusion list, so a loop of mine now adds the node to it while
  the job waits.
- **Skipped: ada_elbo g0.9 t0.8.** Its model output turned NaN at step 1,053, three steps after the adaptive
  schedule's first refit (step 1,050). No checkpoint exists, so its rows say "skipped". It is not resubmitted;
  the same rule applies to the other runs.

Two readings I had to choose (tell me if you meant otherwise):
- **T 1 tables:** e1 and e1p take the same sampling steps and differ only in the greedy last step, so the weight
  acts there (`sampler.last_step_evidence`, new). `sampler.posterior_evidence` at T 1 does not give e1 at w 0.
- **ada_ce in the context tables** is the reference row of the first section. ada_ce with context-only rows exists
  in no code copy; I did not build it.

Details: EXPERIMENT.md "Added Dec 3 (2)", "Added Dec 3 (3)" and "Added Dec 4"; scripts `human_tables.py` (these
tables), `best_config.py` (the winner).
<!-- claude:status:end -->

## Evaluations

- Evaluation 1 (e1): GSM8K test accuracy, `mode=gsm8k_eval data=gsm8k-test`, sampling steps: {180}, EMA weights, at step 0, 10k, 20k, 30k
  - S-FLM: Exact-velocity, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - DUO
    - TEMPERATURE: 1.0
    - NOISE_REMOVAL: greedy

- Evaluation 2 (e2): GSM8K test accuracy, `mode=gsm8k_eval data=gsm8k-test`, sampling steps: {180}, EMA weights, at step 0, 10k, 20k, 30k, top-1
  - S-FLM: Exact-velocity, top_k_v = 1 (top 1), greedy decoding for last sampling step
  - DUO
    - TEMPERATURE: 1e-3
    - NOISE_REMOVAL: greedy

## DUO Variance Reduction ``adaptive-log-linear`` and CE/ELBO loss Sweep

- ada_ce: noise: ``adaptive-log-linear``, loss: cross entropy
- ada_elbo: noise: ``adaptive-log-linear``, loss: elbo, use USDM noise scheduler as original paper describe
- ada_elbo_linear: noise ``adaptive-log-linear``, loss: elbo, use original \alpha_t as noise scheduler, but not USDM noise scheduler described in the paper

### e2 (w=0) -> e2p (w=1)

| checkpoint | w 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | w 1 | 1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl 10k | 32.6 | 31.8 | | 31.2 | | | | | 27.8 | |
| ctrl 20k | 33.7 | 31.9 | | 30.1 | | | | | 27.1 | |
| g0.9 t0.5 ada_ce 10k | 32.4 | 32.3 | | 29.9 | | | | | 26.0 | |
| g0.9 t0.5 ada_ce 20k | 34.7 | 30.6 | | 29.0 | | | | | 19.0 | |
| g0.9 t0.5 ada_ce 30k | 25.9 | | | | | | | | | |
| g0.9 t0.8 ada_ce 10k | 34.9 | 33.3 | | 30.4 | | | | | 25.5 | |
| g0.9 t0.8 ada_ce 20k | 33.8 | 29.8 | | 26.6 | | | | | 15.8 | |
| g0.9 t0.8 ada_ce 30k | 27.7 | 22.4 | | 17.5 | | | | | 7.7 | |
| g1.0 t0.5 ada_ce 10k | 22.7 | **24.7** | | 22.1 | | | | | 7.5 | |
| g1.0 t0.5 ada_ce 20k | 15.5 | 12.6 | | 9.9 | | | | | 4.7 | |
| g1.0 t0.5 ada_ce 30k | 6.4 | 4.6 | | 3.0 | | | | | 0.5 | |
| g1.0 t0.8 ada_ce 10k | 32.8 | 32.3 | | 27.7 | | | | | 17.5 | |
| g1.0 t0.8 ada_ce 20k | 26.6 | 21.5 | | 16.4 | | | | | 5.8 | |
| g1.0 t0.8 ada_ce 30k | 14.1 | 10.5 | | 8.0 | | | | | 3.1 | |
| g1.0 t1.0 ada_ce 10k | 36.6 | 36.2 | | 32.2 | | | | | 24.0 | |
| g1.0 t1.0 ada_ce 20k | 33.4 | 25.4 | 22.0 | 19.6 | | | | | 9.6 | |
| g1.0 t1.0 ada_ce 30k | 18.9 | 14.6 | | 11.0 | | | | | 5.8 | |
| g0.9 t0.5 ada_elbo 10k | 18.3 | | | **33.1** | | 32.4 | 30.9 | | 28.6 | |
| g0.9 t0.5 ada_elbo 20k | 4.0 | | | 24.3 | | 24.3 | **27.1** | | 23.7 | |
| g0.9 t0.5 ada_elbo 30k | 1.7 | | | | | 20.7 | | | | |
| g0.9 t0.8 ada_elbo 10k | skipped: the training loss turned NaN / Inf (latest checkpoint: none)
| g0.9 t0.8 ada_elbo 20k | skipped: the training loss turned NaN / Inf (latest checkpoint: none)
| g0.9 t0.8 ada_elbo 30k | skipped: the training loss turned NaN / Inf (latest checkpoint: none)
| g1.0 t0.5 ada_elbo 10k | 0.9 | | | 17.1 | | 22.7 | **23.7** | | 22.2 | |
| g1.0 t0.5 ada_elbo 20k | 0.0 | | | 0.0 | | | 5.3 | | **7.9** | |
| g1.0 t0.5 ada_elbo 30k | #TODO: in training (latest checkpoint: 20k)
| g1.0 t0.8 ada_elbo 10k | 1.1 | | | 20.8 | | **23.9** | 23.9 | | 20.5 | |
| g1.0 t0.8 ada_elbo 20k | 0.0 | | | 0.0 | | 1.2 | | | **13.1** | |
| g1.0 t0.8 ada_elbo 30k | #TODO: in training (latest checkpoint: 25k)

Note (filled by Claude from the stored evals, 17:44 EST Dec 4; EXPERIMENT.md "Added Dec 3 (2)"): 6 cells still running or queued. The weight cells ran on RTX A6000 nodes; the standard decode (w 0) on that GPU type gives g1.0 t1.0 ada_ce 10k 35.7, g1.0 t1.0 ada_ce 20k 33.5. The ada rows above sample on each run's learned schedule. The same weights sampled on the plain log-linear schedule give g0.9 t0.5 ada_ce 10k 35.6 at w 0; g0.9 t0.5 ada_ce 20k 36.4 at w 0; g0.9 t0.5 ada_ce 30k 28.8 at w 0; g0.9 t0.8 ada_ce 10k 35.0 at w 0; g0.9 t0.8 ada_ce 20k 35.0 at w 0; g0.9 t0.8 ada_ce 30k 28.4 at w 0; g1.0 t0.5 ada_ce 10k 38.5 at w 0; g1.0 t0.5 ada_ce 20k 28.9 at w 0; g1.0 t0.5 ada_ce 30k 9.4 at w 0; g1.0 t0.8 ada_ce 10k 38.7 at w 0; g1.0 t0.8 ada_ce 20k 33.2 at w 0; g1.0 t0.8 ada_ce 30k 15.8 at w 0; g1.0 t1.0 ada_ce 10k 38.4 at w 0; g1.0 t1.0 ada_ce 20k 35.5 at w 0; g1.0 t1.0 ada_ce 30k 19.4 at w 0; g0.9 t0.5 ada_elbo 10k 24.3 / 34.6 / 31.1 / 30.0 / 28.0 at w 0 / 0.4 / 0.6 / 0.8 / 1; g0.9 t0.5 ada_elbo 20k 6.3 / 26.5 / 28.7 / 28.0 / 23.9 at w 0 / 0.4 / 0.6 / 0.8 / 1; g0.9 t0.5 ada_elbo 30k 4.4 at w 0; g1.0 t0.5 ada_elbo 10k 0.8 / 28.6 / 33.4 / 30.0 / 26.6 at w 0 / 0.4 / 0.6 / 0.8 / 1; g1.0 t0.5 ada_elbo 20k 0.0 / 0.0 / 0.2 / 8.5 / 11.2 at w 0 / 0.4 / 0.6 / 0.8 / 1; g1.0 t0.8 ada_elbo 10k 0.5 / 30.3 / 32.0 / 31.5 / 28.0 at w 0 / 0.4 / 0.6 / 0.8 / 1; g1.0 t0.8 ada_elbo 20k 0.0 / 0.0 / 14.3 / 17.2 at w 0 / 0.4 / 0.8 / 1. Cells off the columns: ctrl 10k 33.3 / 32.3 at w 0.05 / 0.1; g1.0 t1.0 ada_ce 10k 37.0 at w 0.05; g1.0 t1.0 ada_ce 30k 13.5 at w 0.25.

### e1 (w=0) -> e1p (w=1)

| checkpoint | w 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | w 1 | 1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl 10k | 14.7 | **17.0** | | | 17.0 | | 16.5 | | 16.5 | |
| ctrl 20k | 14.3 | 16.3 | | | **17.0** | | 16.1 | | 16.1 | |
| g0.9 t0.5 ada_ce 10k | 15.9 | | | | **16.7** | | | | 15.2 | |
| g0.9 t0.5 ada_ce 20k | 18.5 | | | | 16.1 | | | | 13.3 | |
| g0.9 t0.5 ada_ce 30k | 13.0 | | | | 10.4 | | | | 7.7 | |
| g0.9 t0.8 ada_ce 10k | 15.4 | | | | 15.2 | | | | 14.5 | |
| g0.9 t0.8 ada_ce 20k | 18.0 | | | | 13.9 | | | | 10.8 | |
| g0.9 t0.8 ada_ce 30k | 12.4 | | | | 7.7 | | | | 5.2 | |
| g1.0 t0.5 ada_ce 10k | 3.7 | | | | **4.9** | | | | 2.5 | |
| g1.0 t0.5 ada_ce 20k | 8.5 | | | | 5.4 | | | | 3.0 | |
| g1.0 t0.5 ada_ce 30k | 3.3 | | | | 1.3 | | | | 0.6 | |
| g1.0 t0.8 ada_ce 10k | 9.7 | | | | **11.2** | | | | 7.6 | |
| g1.0 t0.8 ada_ce 20k | 12.9 | | | | 6.7 | | | | 3.2 | |
| g1.0 t0.8 ada_ce 30k | 7.7 | | | | 3.6 | | | | 2.1 | |
| g1.0 t1.0 ada_ce 10k | 15.5 | **17.4** | | | 16.1 | | 13.4 | | 12.7 | |
| g1.0 t1.0 ada_ce 20k | 16.3 | 13.1 | | | 8.3 | | 5.6 | | 5.2 | |
| g1.0 t1.0 ada_ce 30k | 11.0 | | | | | | | | 3.4 | |
| g0.9 t0.5 ada_elbo 10k | 9.3 | | | | **15.2** | | | | 15.0 | |
| g0.9 t0.5 ada_elbo 20k | 4.4 | | | | **13.4** | | | | 13.3 | |
| g0.9 t0.5 ada_elbo 30k | 4.2 | | | | 10.8 | | | | | |
| g0.9 t0.8 ada_elbo 10k | skipped: the training loss turned NaN / Inf (latest checkpoint: none)
| g0.9 t0.8 ada_elbo 20k | skipped: the training loss turned NaN / Inf (latest checkpoint: none)
| g0.9 t0.8 ada_elbo 30k | skipped: the training loss turned NaN / Inf (latest checkpoint: none)
| g1.0 t0.5 ada_elbo 10k | 0.5 | | | | 5.8 | | | | **6.7** | |
| g1.0 t0.5 ada_elbo 20k | 0.0 | | | | 0.0 | | | | **1.6** | |
| g1.0 t0.5 ada_elbo 30k | #TODO: in training (latest checkpoint: 20k)
| g1.0 t0.8 ada_elbo 10k | 0.8 | | | | 8.3 | | | | **8.8** | |
| g1.0 t0.8 ada_elbo 20k | 0.0 | | | | 0.0 | | | | **4.3** | |
| g1.0 t0.8 ada_elbo 30k | #TODO: in training (latest checkpoint: 25k)

Note (filled by Claude from the stored evals, 17:44 EST Dec 4; EXPERIMENT.md "Added Dec 3 (2)"): no cell pending. At T 1 the weight acts in the greedy last step only (`sampler.last_step_evidence`): e1 and e1p take the same reverse steps. The weight cells ran on RTX A6000 nodes; the standard decode (w 0) on that GPU type gives g1.0 t1.0 ada_ce 10k 15.2, g1.0 t1.0 ada_ce 20k 16.5.

## DUO Posterior Decoding Sweep

`sampler.posterior_evidence` = w: at T 1e-3 every step moves toward the argmax of
log x_theta + w log(b / a) [word on display]. w 0 is the standard decode (e2), w 1 the posterior decode (e2p).
EXPERIMENT.md "Added Dec 2 (2)" registered the question without a prediction. Hard set, 180 steps:

### e2 (w=0) -> e2p (w=1)

| checkpoint | w 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | w 1 | 1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl 10k | 32.6 | 31.8 | | 31.2 | | | | | 27.8 | |
| ctrl 20k | 33.7 | 31.9 | | 30.1 | | | | | 27.1 | |
| g0.9 t0.5 NELBO 10k | 29.5 | 37.0 | | **37.9** | | 34.3 | 31.2 | | 28.9 | |
| g0.9 t0.5 NELBO 20k | 8.6 | | | 34.9 | | **35.3** | 31.8 | | 29.2 | |
| g0.9 t0.5 NELBO 30k | 2.6 | | | 29.9 | | **32.4** | 30.1 | | 26.6 | |
| g0.9 t0.8 NELBO 10k | 27.1 | **37.6** | | 35.6 | | 33.2 | 30.8 | | 28.8 | |
| g0.9 t0.8 NELBO 20k | 5.4 | | | **35.7** | | 34.1 | 32.3 | | 29.9 | |
| g0.9 t0.8 NELBO 30k | 1.0 | | | 29.9 | 33.6 | **33.7** | 31.2 | | 27.5 | |
| g1.0 t0.5 NELBO 10k | 16.1 | 33.7 | 35.6 | 37.3 | **37.4** | 36.0 | 34.4 | 32.9 | 31.1 | 30.3 |
| g1.0 t0.5 NELBO 20k | 0.0 | | | 7.5 | | 26.5 | **33.4** | | 24.7 | |
| g1.0 t0.8 NELBO 10k | 8.5 | | | 35.6 | 35.3 | **36.0** | 34.0 | | 30.5 | |
| g1.0 t0.8 NELBO 20k | 0.0 | | | 0.5 | | 8.7 | 26.8 | | **27.6** | |
| g1.0 t1.0 NELBO 10k | 0.0 | | | 24.3 | | **30.5** | 27.4 | | 26.3 | |
| g1.0 t1.0 NELBO 20k | 0.0 | | | 0.0 | | 0.0 | 2.8 | | **13.8** | |
| g1.0 t1.0 ada_ce 10k | 36.6 | 36.2 | | 32.2 | | | | | 24.0 | |
| g1.0 t1.0 ada_ce 20k | 33.4 | 25.4 | 22.0 | 19.6 | | | | | 9.6 | |
| g1.0 t1.0 NELBO `-mv` 10k | 2.9 | 21.6 | 28.4 | 31.5 | 33.7 | **34.6** | 32.7 | 31.6 | 30.6 | 28.7 |
| g1.0 t1.0 NELBO `-mv` 20k | 0.0 | | | 0.8 | | 6.4 | 19.1 | | **27.5** | |
| g1.0 t1.0 NELBO `-orow-mv` 10k | 10.0 | 31.1 | **37.1** | 36.5 | 35.7 | 34.0 | 31.7 | 30.6 | 29.6 | 28.8 |
| g1.0 t1.0 NELBO `-orow-mv` 20k | 1.1 | | | 33.5 | | **37.6** | 29.7 | | 26.8 | |
| g1.0 t1.0 NELBO `-orow-mv` 30k | 1.0 | | | 28.1 | | **34.4** | 31.6 | | 25.8 | |

Note (filled by Claude from the stored evals, 17:44 EST Dec 4; EXPERIMENT.md "Added Dec 3 (2)"): no cell pending. The weight cells ran on RTX A6000 nodes; the standard decode (w 0) on that GPU type gives g1.0 t1.0 ada_ce 10k 35.7, g1.0 t1.0 ada_ce 20k 33.5. The ada rows above sample on each run's learned schedule. The same weights sampled on the plain log-linear schedule give g1.0 t1.0 ada_ce 10k 38.4 at w 0; g1.0 t1.0 ada_ce 20k 35.5 at w 0. Cells off the columns: ctrl 10k 33.3 / 32.3 at w 0.05 / 0.1; g0.9 t0.5 NELBO 30k 31.4 at w 0.55; g1.0 t0.5 NELBO 10k 38.0 at w 0.45; g1.0 t0.5 NELBO 20k 23.7 at w 1.05; g1.0 t1.0 ada_ce 10k 37.0 at w 0.05; g1.0 t1.0 NELBO `-mv` 20k 20.2 at w 1.25.

### e1 (w=0) -> e1p (w=1)

| checkpoint | w 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | w 1 | 1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl 10k | 14.7 | **17.0** | | | 17.0 | | 16.5 | | 16.5 | |
| ctrl 20k | 14.3 | 16.3 | | | **17.0** | | 16.1 | | 16.1 | |
| g0.9 t0.5 NELBO 10k | 14.6 | 19.0 | | | **20.7** | | 20.1 | | 19.6 | |
| g0.9 t0.5 NELBO 20k | 10.5 | 20.6 | | | **24.0** | | 23.0 | | 22.9 | |
| g0.9 t0.5 NELBO 30k | 7.7 | 22.7 | | | **25.5** | | 24.3 | | 23.7 | |
| g0.9 t0.8 NELBO 10k | 12.5 | 17.9 | | | **20.5** | | 19.9 | | 19.6 | |
| g0.9 t0.8 NELBO 20k | 5.5 | 18.9 | | | **24.9** | | 24.2 | | 23.4 | |
| g0.9 t0.8 NELBO 30k | 3.0 | 18.4 | | | **25.8** | | 24.7 | | 24.2 | |
| g1.0 t0.5 NELBO 10k | 11.0 | 18.9 | | | **23.7** | | 23.0 | | 22.4 | |
| g1.0 t0.5 NELBO 20k | 0.0 | 0.6 | | | 13.8 | | **24.3** | | 22.7 | |
| g1.0 t0.8 NELBO 10k | 4.5 | 15.6 | | | 22.9 | | **23.3** | | 22.9 | |
| g1.0 t0.8 NELBO 20k | 0.0 | 0.0 | | | 2.7 | | 18.9 | | **21.6** | |
| g1.0 t1.0 NELBO 10k | 0.0 | 2.4 | | | 10.3 | | 11.3 | | **11.5** | |
| g1.0 t1.0 NELBO 20k | 0.0 | 0.0 | | | 0.0 | | 2.0 | | **4.0** | |
| g1.0 t1.0 ada_ce 10k | 15.5 | **17.4** | | | 16.1 | | 13.4 | | 12.7 | |
| g1.0 t1.0 ada_ce 20k | 16.3 | 13.1 | | | 8.3 | | 5.6 | | 5.2 | |
| g1.0 t1.0 NELBO `-mv` 10k | 1.4 | 10.7 | | | 18.1 | | **18.9** | | 17.7 | |
| g1.0 t1.0 NELBO `-mv` 20k | 0.0 | 0.0 | | | 1.4 | | 14.9 | | **19.9** | |
| g1.0 t1.0 NELBO `-orow-mv` 10k | 6.6 | 14.6 | | | **19.3** | | 18.3 | | 18.2 | |
| g1.0 t1.0 NELBO `-orow-mv` 20k | 2.6 | 8.9 | | | **20.0** | | 19.3 | | 19.2 | |
| g1.0 t1.0 NELBO `-orow-mv` 30k | 3.0 | 9.6 | | | 21.2 | | **21.4** | | 20.4 | |

Note (filled by Claude from the stored evals, 17:44 EST Dec 4; EXPERIMENT.md "Added Dec 3 (2)"): no cell pending. At T 1 the weight acts in the greedy last step only (`sampler.last_step_evidence`): e1 and e1p take the same reverse steps. The weight cells ran on RTX A6000 nodes; the standard decode (w 0) on that GPU type gives g1.0 t1.0 ada_ce 10k 15.2, g1.0 t1.0 ada_ce 20k 16.5.


## DUO Random Context Ignorance

`training.self_correction_context=0.5`

### e2 (w=0) -> e2p (w=1)

| checkpoint | w 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | w 1 | 1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl 10k | 32.6 | 31.8 | | 31.2 | | | | | 27.8 | |
| ctrl 20k | 33.7 | 31.9 | | 30.1 | | | | | 27.1 | |
| g0.9 t0.5 NELBO 10k | 35.6 | 33.5 | | 31.5 | | | | | 28.1 | |
| g0.9 t0.5 NELBO 20k | 36.2 | 35.6 | | 32.4 | | | | | 27.1 | |
| g0.9 t0.5 NELBO 30k | 34.1 | 32.1 | | 29.6 | | | | | 22.8 | |
| g0.9 t0.8 NELBO 10k | 34.0 | 33.4 | | 31.7 | | | | | 27.5 | |
| g0.9 t0.8 NELBO 20k | 37.4 | 35.3 | | 32.0 | | | | | 26.5 | |
| g0.9 t0.8 NELBO 30k | 35.7 | | | | | | | | 22.5 | |
| g1.0 t0.5 NELBO 10k | 35.9 | 33.6 | | 31.5 | | | | | 27.0 | |
| g1.0 t0.5 NELBO 20k | 36.8 | 33.0 | | 30.6 | | | | | 22.7 | |
| g1.0 t0.5 NELBO 30k | 35.0 | 30.7 | | 27.8 | | | | | 18.9 | |
| g1.0 t0.8 NELBO 10k | 36.8 | 34.9 | | 32.7 | | | | | 28.3 | |
| g1.0 t0.8 NELBO 20k | 37.8 | 35.5 | | 31.4 | | | | | 23.3 | |
| g1.0 t0.8 NELBO 30k | 34.3 | | | 29.9 | | | | | 20.2 | |
| g1.0 t1.0 NELBO 10k | 34.9 | | | | | | | | 27.9 | |
| g1.0 t1.0 NELBO 20k | 35.6 | | | | | | | | 23.4 | |
| g1.0 t1.0 NELBO 30k | 33.5 | | | | | | | | 18.9 | |
| g1.0 t1.0 ada_ce 10k | 36.6 | 36.2 | | 32.2 | | | | | 24.0 | |
| g1.0 t1.0 ada_ce 20k | 33.4 | 25.4 | 22.0 | 19.6 | | | | | 9.6 | |

Note (filled by Claude from the stored evals, 17:44 EST Dec 4; EXPERIMENT.md "Added Dec 3 (2)"): 4 cells still running or queued. The g / t rows are the context-only runs; ctrl and ada_ce are the reference rows of the first section. The weight cells ran on RTX A6000 nodes; the standard decode (w 0) on that GPU type gives g0.9 t0.5 NELBO 10k 35.4, g0.9 t0.5 NELBO 20k 36.8, g0.9 t0.5 NELBO 30k 34.0, g0.9 t0.8 NELBO 10k 33.7, g0.9 t0.8 NELBO 20k 37.2, g1.0 t0.5 NELBO 10k 35.0, g1.0 t0.5 NELBO 20k 37.0, g1.0 t0.5 NELBO 30k 35.1, g1.0 t0.8 NELBO 10k 36.6, g1.0 t0.8 NELBO 20k 37.9, g1.0 t0.8 NELBO 30k 34.7, g1.0 t1.0 ada_ce 10k 35.7, g1.0 t1.0 ada_ce 20k 33.5. The ada rows above sample on each run's learned schedule. The same weights sampled on the plain log-linear schedule give g1.0 t1.0 ada_ce 10k 38.4 at w 0; g1.0 t1.0 ada_ce 20k 35.5 at w 0. Cells off the columns: ctrl 10k 33.3 / 32.3 at w 0.05 / 0.1; g0.9 t0.5 NELBO 10k 34.5 at w 0.1; g0.9 t0.5 NELBO 20k 36.9 at w 0.1; g0.9 t0.5 NELBO 30k 34.1 at w 0.1; g0.9 t0.8 NELBO 10k 34.6 at w 0.1; g0.9 t0.8 NELBO 20k 36.0 at w 0.1; g1.0 t0.5 NELBO 10k 35.6 at w 0.1; g1.0 t0.5 NELBO 20k 36.2 at w 0.1; g1.0 t0.5 NELBO 30k 32.9 at w 0.1; g1.0 t0.8 NELBO 10k 36.3 at w 0.1; g1.0 t0.8 NELBO 20k 38.2 at w 0.1; g1.0 t0.8 NELBO 30k 34.3 at w 0.1; g1.0 t1.0 ada_ce 10k 37.0 at w 0.05.

### e1 (w=0) -> e1p (w=1)

| checkpoint | w 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | w 1 | 1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl 10k | 14.7 | **17.0** | | | 17.0 | | 16.5 | | 16.5 | |
| ctrl 20k | 14.3 | 16.3 | | | **17.0** | | 16.1 | | 16.1 | |
| g0.9 t0.5 NELBO 10k | 15.8 | **17.7** | | | 17.7 | | 16.1 | | 15.8 | |
| g0.9 t0.5 NELBO 20k | 15.3 | **18.0** | | | 16.1 | | 14.3 | | 13.7 | |
| g0.9 t0.5 NELBO 30k | 17.7 | **19.9** | | | 18.0 | | 15.5 | | 15.0 | |
| g0.9 t0.8 NELBO 10k | 14.4 | 16.2 | | | **16.7** | | 14.9 | | 14.6 | |
| g0.9 t0.8 NELBO 20k | 14.6 | **16.1** | | | 14.6 | | 12.2 | | 11.4 | |
| g0.9 t0.8 NELBO 30k | 14.4 | **17.2** | | | 14.6 | | | | 11.6 | |
| g1.0 t0.5 NELBO 10k | 15.4 | **18.3** | | | 18.2 | | 16.7 | | 16.5 | |
| g1.0 t0.5 NELBO 20k | 14.8 | **16.1** | | | 14.4 | | 11.8 | | 11.4 | |
| g1.0 t0.5 NELBO 30k | 16.5 | **18.0** | | | 15.1 | | 11.4 | | 10.5 | |
| g1.0 t0.8 NELBO 10k | 15.4 | **17.2** | | | 16.3 | | 14.5 | | 14.3 | |
| g1.0 t0.8 NELBO 20k | 13.6 | **15.9** | | | 13.6 | | 11.5 | | 10.8 | |
| g1.0 t0.8 NELBO 30k | 14.7 | **16.1** | | | 12.9 | | 9.8 | | 9.2 | |
| g1.0 t1.0 NELBO 10k | 13.9 | | | | | | | | 14.6 | |
| g1.0 t1.0 NELBO 20k | 11.6 | | | | | | | | 10.2 | |
| g1.0 t1.0 NELBO 30k | 13.1 | | | | | | | | 9.0 | |
| g1.0 t1.0 ada_ce 10k | 15.5 | **17.4** | | | 16.1 | | 13.4 | | 12.7 | |
| g1.0 t1.0 ada_ce 20k | 16.3 | 13.1 | | | 8.3 | | 5.6 | | 5.2 | |

Note (filled by Claude from the stored evals, 17:44 EST Dec 4; EXPERIMENT.md "Added Dec 3 (2)"): 1 cells still running or queued. At T 1 the weight acts in the greedy last step only (`sampler.last_step_evidence`): e1 and e1p take the same reverse steps. The g / t rows are the context-only runs; ctrl and ada_ce are the reference rows of the first section. The weight cells ran on RTX A6000 nodes; the standard decode (w 0) on that GPU type gives g1.0 t1.0 ada_ce 10k 15.2, g1.0 t1.0 ada_ce 20k 16.5.

## Self-Correction Fine-Tuning Old Results

### Best sc arm vs ctrl of the same data (180 steps)

Each best arm is the best of 16, except DUO all data at 30k: 15, since the reused gamma 1 tau 1 arm has no 30k eval.

| method, data | step | ctrl | best arm | arm - ctrl |
|---|---|---:|---|---:|
| DUO all e2 | 10k | 32.6 | g0.1 t0.2 31.8 | -0.8 +- 1.3 |
| DUO all e2 | 20k | 33.7 | g0.1 t0.2 25.1 | -8.6 +- 1.4* |
| DUO all e2 | 30k | 34.9 | g0.1 t0.2 19.8 | -15.1 +- 1.3* |
| DUO hard e2 | 10k | 32.1 | g0.1 t0.2 32.1 | -0.1 +- 1.3 |
| DUO hard e2 | 20k | 32.6 | g0.1 t0.2 25.5 | -7.1 +- 1.4* |
| DUO hard e2 | 30k | 32.1 | g0.1 t0.2 19.8 | -12.3 +- 1.4* |
| S-FLM all e2 | 10k | 17.9 | g1.0 t1.0 23.8 | +5.9 +- 1.1* |
| S-FLM all e2 | 20k | 16.6 | g0.1 t0.8 18.6 | +2.0 +- 0.8. |
| S-FLM all e2 | 30k | 18.7 | g0.1 t0.5 17.1 | -1.6 +- 0.9 |
| S-FLM hard e2 | 10k | 17.4 | g1.0 t1.0 26.4 | +9.0 +- 1.1* |
| S-FLM hard e2 | 20k | 16.5 | g0.9 t0.8 20.5 | +3.9 +- 1.1* |
| S-FLM hard e2 | 30k | 14.3 | g0.1 t0.5 14.6 | +0.3 +- 1.1 |
| DUO all e1 | 30k | 15.9 | g0.1 t0.2 12.2 | -3.7 +- 1.1* |
| DUO hard e1 | 30k | 15.9 | g0.5 t0.2 13.1 | -2.8 +- 1.2. |
| S-FLM all e1 | 10k | 11.0 | g1.0 t1.0 15.0 | +4.0 +- 1.0* |
| S-FLM all e1 | 30k | 11.8 | g0.1 t0.8 11.7 | -0.2 +- 0.8 |
| S-FLM hard e1 | 10k | 12.3 | g1.0 t1.0 21.1 | +8.8 +- 1.1* |
| S-FLM hard e1 | 20k | 14.6 | g0.9 t0.8 18.3 | +3.8 +- 1.1* |
| S-FLM hard e1 | 30k | 13.4 | g0.5 t0.5 13.9 | +0.5 +- 1.0 |

### tau 0.2 - tau 1.0, same gamma (180 steps, e2)

| method, data, gamma | 10k | 20k | 30k |
|---|---:|---:|---:|
| DUO all g0.9 | +22.1 +- 1.2* | +8.1 +- 0.8* | +4.9 +- 0.6* |
| DUO all g0.5 | +18.3 +- 1.3* | +18.7 +- 1.1* | +15.6 +- 1.0* |
| DUO all g0.1 | +14.9 +- 1.3* | +24.2 +- 1.2* | +19.0 +- 1.1* |
| DUO hard g0.9 | +18.6 +- 1.3* | +19.5 +- 1.1* | +13.3 +- 0.9* |
| DUO hard g0.5 | +12.4 +- 1.3* | +23.6 +- 1.2* | +17.4 +- 1.0* |
| DUO hard g0.1 | +7.9 +- 1.3* | +22.3 +- 1.3* | +18.3 +- 1.1* |
| S-FLM all g1.0 | -3.5 +- 0.9* | -1.6 +- 0.4* | -0.2 +- 0.2 |
| S-FLM all g0.9 | -3.0 +- 0.9* | +1.4 +- 0.8 | +3.4 +- 0.7* |
| S-FLM all g0.5 | -0.2 +- 0.8 | +0.0 +- 0.8 | +0.9 +- 0.8 |
| S-FLM all g0.1 | +0.5 +- 0.6 | -0.8 +- 0.8 | -0.5 +- 0.8 |
| S-FLM hard g1.0 | -3.0 +- 1.0. | -4.0 +- 1.0* | -2.8 +- 0.8* |
| S-FLM hard g0.9 | -1.4 +- 1.0 | -3.3 +- 1.1* | -4.3 +- 0.9* |
| S-FLM hard g0.5 | +0.6 +- 0.9 | -2.3 +- 1.1 | -4.4 +- 1.0* |
| S-FLM hard g0.1 | -0.3 +- 0.8 | -0.9 +- 1.0 | -2.0 +- 1.1 |

DUO gamma 1 is at 0.0-0.3 at every tau: from 10k on with all data, and from 20k on with hard data.

<!-- report:begin -->
GSM8K test accuracy (%, 1319 problems, one sample each). Rows: data (all / hard = pass@5 = 0 of the pool) and arm (g = gamma, t = tau); all ctrl and t 1.0 = baselines_self_corr_pretrain_tinygsm.

DUO hard set: 49897 of 179315 pool problems (27.8 %) have pass@5 = 0.

S-FLM hard set: 57040 of 147315 pool problems (38.7 %) have pass@5 = 0.

### DUO e1, 180 sampling steps, by training step

| data, arm | 0k | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|---:|
| all ctrl | 16.0 | 15.2 | 14.3 | 15.7 | 15.8 |
| all g1.0 t0.2 | 16.0 |  | 2.2 | 0.0 | 0.0 |
| all g1.0 t0.5 | 16.0 |  | 0.0 | 0.0 | 0.0 |
| all g1.0 t0.8 | 16.0 |  | 0.0 | 0.0 | 0.0 |
| all g1.0 t1.0 | 16.0 |  | 0.0 | 0.0 |  |
| all g0.9 t0.2 | 16.0 |  | 11.8 | 3.5 | 2.3 |
| all g0.9 t0.5 | 16.0 |  | 11.0 | 4.8 | 2.9 |
| all g0.9 t0.8 | 16.0 |  | 9.7 | 2.1 | 0.9 |
| all g0.9 t1.0 | 16.0 |  | 1.1 | 0.0 | 0.0 |
| all g0.5 t0.2 | 16.0 |  | 11.4 | 9.3 | 7.4 |
| all g0.5 t0.5 | 16.0 |  | 11.5 | 6.7 | 5.8 |
| all g0.5 t0.8 | 16.0 |  | 11.2 | 6.1 | 3.1 |
| all g0.5 t1.0 | 16.0 |  | 4.8 | 0.0 | 0.2 |
| all g0.1 t0.2 | 16.0 |  | 12.7 | 12.5 | 12.2 |
| all g0.1 t0.5 | 16.0 |  | 13.9 | 11.7 | 9.8 |
| all g0.1 t0.8 | 16.0 |  | 13.0 | 11.0 | 9.7 |
| all g0.1 t1.0 | 16.0 |  | 6.4 | 0.3 | 0.5 |
| hard ctrl | 16.0 | 14.1 | 14.7 | 14.3 | 15.5 |
| hard g1.0 t0.2 | 16.0 |  | 11.8 | 0.0 | 0.0 |
| hard g1.0 t0.5 | 16.0 |  | 11.0 | 0.0 | 0.0 |
| hard g1.0 t0.8 | 16.0 |  | 4.5 | 0.0 | 0.0 |
| hard g1.0 t1.0 | 16.0 |  | 0.0 | 0.0 | 0.0 |
| hard g0.9 t0.2 | 16.0 |  | 15.1 | 13.3 | 9.2 |
| hard g0.9 t0.5 | 16.0 |  | 14.6 | 10.5 | 7.7 |
| hard g0.9 t0.8 | 16.0 |  | 12.5 | 5.5 | 3.0 |
| hard g0.9 t1.0 | 16.0 |  | 4.9 | 0.1 | 0.0 |
| hard g0.5 t0.2 | 16.0 |  | 14.5 | 13.9 | 13.1 |
| hard g0.5 t0.5 | 16.0 |  | 13.0 | 11.2 | 11.4 |
| hard g0.5 t0.8 | 16.0 |  | 11.8 | 6.9 | 5.1 |
| hard g0.5 t1.0 | 16.0 |  | 6.9 | 0.2 | 0.1 |
| hard g0.1 t0.2 | 16.0 |  | 13.8 | 12.0 | 12.0 |
| hard g0.1 t0.5 | 16.0 |  | 12.7 | 12.2 | 10.3 |
| hard g0.1 t0.8 | 16.0 |  | 12.8 | 10.0 | 8.2 |
| hard g0.1 t1.0 | 16.0 |  | 8.8 | 1.3 | 0.7 |
| hard ada_ce g1.0 t1.0 | 16.0 | 13.3 | 15.5 | 16.3 | 11.0 |
| hard ada_ce g0.9 t0.2 | 16.0 |  | 16.2 | 6.6 | 9.4 |
| hard ada_ce g0.9 t0.2 fitdata | 16.0 |  | 15.8 | 13.6 | 8.9 |
| hard NELBO adaptive g1.0 t1.0 | 16.0 |  |  |  |  |
| hard g1.0 t1.0 min var | 16.0 | 12.3 | 1.4 | 0.0 | 0.0 |
| hard g1.0 t1.0 own time origin min var | 16.0 | 12.9 | 6.6 | 2.6 | 3.0 |
| hard g1.0 t1.0 context | 16.0 | 14.1 | 13.9 | 11.6 | 13.1 |
| hard g0.9 t0.5 context | 16.0 | 14.7 | 15.8 | 15.3 | 17.7 |

### S-FLM e1, 180 sampling steps, by training step

| data, arm | 0k | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|---:|
| all ctrl | 12.0 | 10.8 | 10.6 | 12.2 | 12.2 |
| all g1.0 t0.2 | 12.0 |  | 11.1 | 1.3 | 1.0 |
| all g1.0 t0.5 | 12.0 |  | 11.5 | 1.1 | 0.8 |
| all g1.0 t0.8 | 12.0 |  | 13.6 | 1.5 | 0.8 |
| all g1.0 t1.0 | 12.0 |  | 15.0 | 1.4 | 0.8 |
| all g0.9 t0.2 | 12.0 |  | 8.6 | 6.4 | 6.6 |
| all g0.9 t0.5 | 12.0 |  | 13.0 | 7.7 | 6.7 |
| all g0.9 t0.8 | 12.0 |  | 12.3 | 5.8 | 3.3 |
| all g0.9 t1.0 | 12.0 |  | 11.4 | 6.9 | 4.5 |
| all g0.5 t0.2 | 12.0 |  | 8.7 | 8.9 | 8.5 |
| all g0.5 t0.5 | 12.0 |  | 11.2 | 8.9 | 8.2 |
| all g0.5 t0.8 | 12.0 |  | 11.8 | 9.5 | 7.8 |
| all g0.5 t1.0 | 12.0 |  | 11.3 | 10.2 | 8.9 |
| all g0.1 t0.2 | 12.0 |  | 10.5 | 10.8 | 10.7 |
| all g0.1 t0.5 | 12.0 |  | 11.9 | 11.1 | 11.3 |
| all g0.1 t0.8 | 12.0 |  | 11.1 | 11.4 | 11.7 |
| all g0.1 t1.0 | 12.0 |  | 11.3 | 12.0 | 11.4 |
| hard ctrl | 12.0 | 9.9 | 11.2 | 12.9 | 11.2 |
| hard g1.0 t0.2 | 12.0 |  | 16.2 | 9.7 | 6.1 |
| hard g1.0 t0.5 | 12.0 |  | 18.6 | 10.1 | 5.8 |
| hard g1.0 t0.8 | 12.0 |  | 19.8 | 14.8 | 8.1 |
| hard g1.0 t1.0 | 12.0 | 18.0 | 20.0 | 14.3 | 9.9 |
| hard g0.9 t0.2 | 12.0 |  | 12.9 | 12.4 | 7.8 |
| hard g0.9 t0.5 | 12.0 |  | 18.6 | 17.9 | 13.3 |
| hard g0.9 t0.8 | 12.0 |  | 17.9 | 18.3 | 13.4 |
| hard g0.9 t1.0 | 12.0 |  | 16.4 | 16.7 | 11.4 |
| hard g0.5 t0.2 | 12.0 |  | 11.8 | 13.4 | 10.2 |
| hard g0.5 t0.5 | 12.0 |  | 11.4 | 14.4 | 13.9 |
| hard g0.5 t0.8 | 12.0 |  | 13.0 | 16.6 | 13.4 |
| hard g0.5 t1.0 | 12.0 |  | 13.0 | 14.9 | 13.8 |
| hard g0.1 t0.2 | 12.0 |  | 12.5 | 13.9 | 11.6 |
| hard g0.1 t0.5 | 12.0 |  | 11.7 | 13.2 | 12.1 |
| hard g0.1 t0.8 | 12.0 |  | 12.1 | 13.6 | 10.5 |
| hard g0.1 t1.0 | 12.0 |  | 12.4 | 14.0 | 12.4 |

### DUO e2, 180 sampling steps, by training step

| data, arm | 0k | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|---:|
| all ctrl | 32.4 | 31.9 | 32.7 | 33.9 | 34.0 |
| all g1.0 t0.2 | 32.4 |  | 0.3 | 0.0 | 0.0 |
| all g1.0 t0.5 | 32.4 |  | 0.0 | 0.0 | 0.0 |
| all g1.0 t0.8 | 32.4 |  | 0.0 | 0.0 | 0.0 |
| all g1.0 t1.0 | 32.4 |  | 0.0 | 0.0 |  |
| all g0.9 t0.2 | 32.4 |  | 25.2 | 8.1 | 4.9 |
| all g0.9 t0.5 | 32.4 |  | 22.3 | 3.2 | 1.2 |
| all g0.9 t0.8 | 32.4 |  | 21.7 | 1.3 | 0.4 |
| all g0.9 t1.0 | 32.4 |  | 3.0 | 0.0 | 0.0 |
| all g0.5 t0.2 | 32.4 |  | 28.7 | 18.8 | 15.8 |
| all g0.5 t0.5 | 32.4 |  | 27.4 | 7.7 | 3.6 |
| all g0.5 t0.8 | 32.4 |  | 26.8 | 6.0 | 1.7 |
| all g0.5 t1.0 | 32.4 |  | 10.3 | 0.1 | 0.2 |
| all g0.1 t0.2 | 32.4 |  | 31.8 | 25.1 | 19.8 |
| all g0.1 t0.5 | 32.4 |  | 31.6 | 16.7 | 10.9 |
| all g0.1 t0.8 | 32.4 |  | 30.3 | 14.9 | 9.9 |
| all g0.1 t1.0 | 32.4 |  | 17.0 | 0.9 | 0.8 |
| hard ctrl | 32.4 | 31.8 | 32.6 | 33.7 | 33.4 |
| hard g1.0 t0.2 | 32.4 |  | 20.9 | 0.0 | 0.0 |
| hard g1.0 t0.5 | 32.4 |  | 16.1 | 0.0 | 0.0 |
| hard g1.0 t0.8 | 32.4 |  | 8.5 | 0.0 | 0.0 |
| hard g1.0 t1.0 | 32.4 |  | 0.0 | 0.0 | 0.0 |
| hard g0.9 t0.2 | 32.4 |  | 29.9 | 19.6 | 13.3 |
| hard g0.9 t0.5 | 32.4 |  | 29.5 | 8.6 | 2.6 |
| hard g0.9 t0.8 | 32.4 |  | 27.1 | 5.4 | 1.0 |
| hard g0.9 t1.0 | 32.4 |  | 11.3 | 0.2 | 0.0 |
| hard g0.5 t0.2 | 32.4 |  | 29.9 | 24.2 | 17.4 |
| hard g0.5 t0.5 | 32.4 |  | 29.7 | 15.5 | 5.5 |
| hard g0.5 t0.8 | 32.4 |  | 28.1 | 11.2 | 2.5 |
| hard g0.5 t1.0 | 32.4 |  | 17.5 | 0.6 | 0.0 |
| hard g0.1 t0.2 | 32.4 |  | 32.1 | 25.5 | 19.8 |
| hard g0.1 t0.5 | 32.4 |  | 30.8 | 21.7 | 13.9 |
| hard g0.1 t0.8 | 32.4 |  | 31.8 | 19.8 | 10.6 |
| hard g0.1 t1.0 | 32.4 |  | 24.2 | 3.3 | 1.5 |
| hard ada_ce g1.0 t1.0 | 32.4 | 34.0 | 36.6 | 33.4 | 18.9 |
| hard ada_ce g0.9 t0.2 | 32.4 |  | 32.8 | 11.3 | 17.2 |
| hard ada_ce g0.9 t0.2 fitdata | 32.4 |  | 31.2 | 22.5 | 14.0 |
| hard NELBO adaptive g1.0 t1.0 | 32.4 |  |  |  |  |
| hard g1.0 t1.0 min var | 32.4 | 29.0 | 2.9 | 0.0 | 0.0 |
| hard g1.0 t1.0 own time origin min var | 32.4 | 30.1 | 10.0 | 1.1 | 1.0 |
| hard g1.0 t1.0 context | 32.4 | 33.5 | 34.9 | 35.6 | 33.5 |
| hard g0.9 t0.5 context | 32.4 | 33.5 | 35.6 | 36.2 | 34.1 |

### S-FLM e2, 180 sampling steps, by training step

| data, arm | 0k | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|---:|
| all ctrl | 17.9 | 16.5 | 17.1 | 18.3 | 18.5 |
| all g1.0 t0.2 | 17.9 |  | 20.3 | 3.9 | 2.0 |
| all g1.0 t0.5 | 17.9 |  | 19.2 | 3.9 | 1.9 |
| all g1.0 t0.8 | 17.9 |  | 21.6 | 5.0 | 2.4 |
| all g1.0 t1.0 | 17.9 |  | 23.8 | 5.5 | 2.1 |
| all g0.9 t0.2 | 17.9 |  | 16.9 | 11.0 | 10.2 |
| all g0.9 t0.5 | 17.9 |  | 19.9 | 11.8 | 8.5 |
| all g0.9 t0.8 | 17.9 |  | 20.5 | 9.6 | 6.5 |
| all g0.9 t1.0 | 17.9 |  | 19.9 | 9.6 | 6.7 |
| all g0.5 t0.2 | 17.9 |  | 17.4 | 14.1 | 12.4 |
| all g0.5 t0.5 | 17.9 |  | 18.2 | 13.3 | 10.7 |
| all g0.5 t0.8 | 17.9 |  | 19.0 | 14.4 | 11.5 |
| all g0.5 t1.0 | 17.9 |  | 17.5 | 14.1 | 11.5 |
| all g0.1 t0.2 | 17.9 |  | 17.5 | 16.8 | 16.5 |
| all g0.1 t0.5 | 17.9 |  | 17.7 | 16.4 | 17.1 |
| all g0.1 t0.8 | 17.9 |  | 17.7 | 18.6 | 16.5 |
| all g0.1 t1.0 | 17.9 |  | 17.0 | 17.6 | 17.1 |
| hard ctrl | 17.9 | 17.5 | 16.0 | 16.6 | 13.2 |
| hard g1.0 t0.2 | 17.9 |  | 23.4 | 12.7 | 6.4 |
| hard g1.0 t0.5 | 17.9 |  | 20.7 | 12.2 | 5.4 |
| hard g1.0 t0.8 | 17.9 |  | 25.0 | 17.2 | 9.4 |
| hard g1.0 t1.0 | 17.9 | 22.4 | 25.0 | 17.9 | 9.3 |
| hard g0.9 t0.2 | 17.9 |  | 20.2 | 14.2 | 8.3 |
| hard g0.9 t0.5 | 17.9 |  | 22.7 | 20.0 | 13.9 |
| hard g0.9 t0.8 | 17.9 |  | 22.9 | 20.5 | 14.0 |
| hard g0.9 t1.0 | 17.9 |  | 21.6 | 17.5 | 12.6 |
| hard g0.5 t0.2 | 17.9 |  | 19.3 | 14.5 | 9.7 |
| hard g0.5 t0.5 | 17.9 |  | 19.0 | 17.7 | 14.3 |
| hard g0.5 t0.8 | 17.9 |  | 18.9 | 17.8 | 14.2 |
| hard g0.5 t1.0 | 17.9 |  | 18.7 | 16.8 | 14.1 |
| hard g0.1 t0.2 | 17.9 |  | 18.3 | 16.6 | 12.2 |
| hard g0.1 t0.5 | 17.9 |  | 18.0 | 17.2 | 14.6 |
| hard g0.1 t0.8 | 17.9 |  | 17.4 | 15.5 | 13.9 |
| hard g0.1 t1.0 | 17.9 |  | 18.7 | 17.5 | 14.3 |

### DUO e1p, 180 sampling steps, by training step

e1 with the posterior decode: the temperature and the greedy last step act on the posterior of x_0, x_theta(k) q(x_t | k), not on x_theta.

| data, arm | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|
| all ctrl | 17.4 | 15.8 | 16.6 | 17.3 |
| hard ctrl | 15.6 | 16.5 | 16.1 | 17.3 |
| hard g1.0 t0.2 |  | 20.8 | 13.2 | 6.4 |
| hard g1.0 t0.5 |  | 22.4 | 22.7 | 15.6 |
| hard g1.0 t0.8 |  | 22.9 | 21.6 | 12.7 |
| hard g1.0 t1.0 |  | 11.5 | 4.0 | 1.3 |
| hard g0.9 t0.2 |  | 19.6 | 19.1 | 14.6 |
| hard g0.9 t0.5 |  | 19.6 | 22.9 | 23.7 |
| hard g0.9 t0.8 |  | 19.6 | 23.4 | 24.2 |
| hard g0.9 t1.0 |  | 14.4 | 13.8 | 12.7 |
| hard g0.5 t0.2 |  | 18.5 | 16.9 | 17.7 |
| hard g0.5 t0.5 |  | 16.6 | 18.4 | 19.4 |
| hard g0.5 t0.8 |  | 15.7 | 17.1 | 20.1 |
| hard g0.5 t1.0 |  | 14.4 | 12.4 | 10.7 |
| hard g0.1 t0.2 |  | 16.0 | 15.3 | 14.1 |
| hard g0.1 t0.5 |  | 15.0 | 14.3 | 15.2 |
| hard g0.1 t0.8 |  | 15.6 | 14.9 | 14.6 |
| hard g0.1 t1.0 |  | 13.9 | 12.7 | 12.1 |
| hard g1.0 t1.0 min var | 16.5 | 17.7 | 19.9 | 12.8 |
| hard g1.0 t1.0 own time origin min var | 17.2 | 18.2 | 19.2 | 20.4 |
| hard g1.0 t1.0 context | 17.1 | 14.6 | 10.2 | 9.0 |
| hard g0.9 t0.5 context | 16.3 | 15.8 | 13.7 | 15.0 |

### DUO e2p, 180 sampling steps, by training step

e2 with the posterior decode: the temperature and the greedy last step act on the posterior of x_0, x_theta(k) q(x_t | k), not on x_theta.

| data, arm | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|
| all ctrl | 28.1 | 29.0 | 29.7 | 29.1 |
| hard ctrl | 26.7 | 27.8 | 27.1 | 25.9 |
| hard g1.0 t0.2 |  | 29.9 | 19.9 | 10.4 |
| hard g1.0 t0.5 |  | 31.1 | 24.7 | 17.0 |
| hard g1.0 t0.8 |  | 30.5 | 27.6 | 17.1 |
| hard g1.0 t1.0 |  | 26.3 | 13.8 | 4.5 |
| hard g0.9 t0.2 |  | 28.3 | 24.6 | 17.3 |
| hard g0.9 t0.5 |  | 28.9 | 29.2 | 26.6 |
| hard g0.9 t0.8 |  | 28.8 | 29.9 | 27.5 |
| hard g0.9 t1.0 |  | 28.0 | 24.0 | 21.5 |
| hard g0.5 t0.2 |  | 27.8 | 23.8 | 21.2 |
| hard g0.5 t0.5 |  | 28.0 | 24.9 | 26.8 |
| hard g0.5 t0.8 |  | 28.1 | 26.4 | 26.7 |
| hard g0.5 t1.0 |  | 26.7 | 22.9 | 18.0 |
| hard g0.1 t0.2 |  | 28.2 | 23.7 | 21.5 |
| hard g0.1 t0.5 |  | 28.0 | 25.4 | 22.7 |
| hard g0.1 t0.8 |  | 29.0 | 25.5 | 22.6 |
| hard g0.1 t1.0 |  | 25.9 | 24.8 | 21.2 |
| hard g1.0 t1.0 min var | 30.0 | 30.6 | 27.5 | 17.6 |
| hard g1.0 t1.0 own time origin min var | 27.0 | 29.6 | 26.8 | 25.8 |
| hard g1.0 t1.0 context | 28.1 | 27.9 | 23.4 | 18.9 |
| hard g0.9 t0.5 context | 27.5 | 28.1 | 27.1 | 22.8 |

### DUO e1, 30k checkpoint, by sampling steps

| data, arm | 4 | 8 | 16 | 32 | 64 | 128 | 180 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all ctrl |  |  |  |  |  |  | 15.8 |  |
| all g1.0 t0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all g1.0 t0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all g1.0 t0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all g1.0 t1.0 |  |  |  |  |  |  |  |  |
| all g0.9 t0.2 |  |  |  |  |  |  | 2.3 |  |
| all g0.9 t0.5 | 0.0 | 0.2 | 0.6 | 1.9 | 2.2 | 3.0 | 2.9 | 3.0 |
| all g0.9 t0.8 | 0.0 | 0.0 | 0.3 | 0.6 | 1.3 | 0.8 | 0.9 | 0.7 |
| all g0.9 t1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all g0.5 t0.2 | 0.8 | 2.0 | 3.3 | 5.7 | 7.1 | 8.1 | 7.4 | 9.2 |
| all g0.5 t0.5 | 0.0 | 0.3 | 1.7 | 4.6 | 5.1 | 7.0 | 5.8 | 6.8 |
| all g0.5 t0.8 | 0.0 | 0.2 | 1.2 | 3.3 | 3.2 | 4.7 | 3.1 | 3.3 |
| all g0.5 t1.0 | 0.0 | 0.0 | 0.2 | 0.2 | 0.1 | 0.1 | 0.2 | 0.2 |
| all g0.1 t0.2 | 0.2 | 2.1 | 5.5 | 7.3 | 10.7 | 12.1 | 12.2 | 11.5 |
| all g0.1 t0.5 | 0.0 | 1.0 | 3.4 | 5.9 | 8.5 | 11.5 | 9.8 | 12.4 |
| all g0.1 t0.8 | 0.0 | 0.2 | 3.6 | 7.5 | 8.3 | 9.7 | 9.7 |  |
| all g0.1 t1.0 | 0.0 | 0.2 | 0.5 | 1.1 | 0.4 | 0.7 | 0.5 | 0.5 |
| hard ctrl |  |  |  |  |  |  | 15.5 |  |
| hard g1.0 t0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| hard g1.0 t0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| hard g1.0 t0.8 |  |  |  |  |  |  | 0.0 |  |
| hard g1.0 t1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |  |
| hard g0.9 t0.2 | 1.7 | 3.5 | 6.1 | 7.4 | 8.5 | 9.6 | 9.2 | 9.6 |
| hard g0.9 t0.5 |  |  |  |  |  |  | 7.7 |  |
| hard g0.9 t0.8 | 0.0 | 0.2 | 1.3 | 2.9 | 3.2 | 2.7 | 3.0 |  |
| hard g0.9 t1.0 | 0.1 | 0.1 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 |  |
| hard g0.5 t0.2 | 1.9 | 5.0 | 6.7 | 9.4 | 12.3 | 12.0 | 13.1 | 13.9 |
| hard g0.5 t0.5 | 0.2 | 1.8 | 5.2 | 8.1 | 8.0 | 9.4 | 11.4 | 10.0 |
| hard g0.5 t0.8 |  |  |  |  |  |  | 5.1 |  |
| hard g0.5 t1.0 | 0.1 | 0.0 | 0.1 | 0.2 | 0.4 | 0.2 | 0.1 | 0.0 |
| hard g0.1 t0.2 | 0.2 | 2.7 | 5.0 | 8.3 | 10.8 | 11.8 | 12.0 |  |
| hard g0.1 t0.5 |  |  |  |  |  |  | 10.3 |  |
| hard g0.1 t0.8 |  |  |  |  |  |  | 8.2 |  |
| hard g0.1 t1.0 |  |  |  |  |  |  | 0.7 |  |
| hard ada_ce g1.0 t1.0 |  |  |  |  |  |  | 11.0 |  |
| hard ada_ce g0.9 t0.2 |  |  |  |  |  |  | 9.4 |  |
| hard ada_ce g0.9 t0.2 fitdata |  |  |  |  |  |  | 8.9 |  |
| hard NELBO adaptive g1.0 t1.0 |  |  |  |  |  |  |  |  |
| hard g1.0 t1.0 min var |  |  |  |  |  |  | 0.0 |  |
| hard g1.0 t1.0 own time origin min var |  |  |  |  |  |  | 3.0 |  |
| hard g1.0 t1.0 context |  |  |  |  |  |  | 13.1 |  |
| hard g0.9 t0.5 context |  |  |  |  |  |  | 17.7 |  |

### S-FLM e1, 30k checkpoint, by sampling steps

| data, arm | 4 | 8 | 16 | 32 | 64 | 128 | 180 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all ctrl |  |  |  |  |  |  | 12.2 |  |
| all g1.0 t0.2 | 0.9 | 0.9 | 1.0 | 1.0 | 1.0 | 0.9 | 1.0 | 0.5 |
| all g1.0 t0.5 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 |
| all g1.0 t0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 |
| all g1.0 t1.0 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 | 0.8 |
| all g0.9 t0.2 | 1.6 | 2.2 | 3.9 | 5.0 | 6.3 | 6.9 | 6.6 | 7.1 |
| all g0.9 t0.5 | 1.1 | 1.7 | 2.9 | 3.9 | 4.5 | 6.2 | 6.7 | 7.0 |
| all g0.9 t0.8 |  |  |  |  |  |  | 3.3 |  |
| all g0.9 t1.0 | 1.6 | 2.8 | 4.0 | 4.7 | 4.5 | 4.3 | 4.5 | 4.9 |
| all g0.5 t0.2 | 2.2 | 4.4 | 6.3 | 7.7 | 8.3 | 8.6 | 8.5 | 8.8 |
| all g0.5 t0.5 | 1.4 | 2.7 | 4.3 | 5.2 | 6.5 | 7.9 | 8.2 | 8.9 |
| all g0.5 t0.8 | 2.1 | 3.5 | 4.9 | 6.7 | 7.3 | 7.6 | 7.8 | 7.9 |
| all g0.5 t1.0 | 2.8 | 5.0 | 7.1 | 8.6 | 8.9 | 9.0 | 8.9 | 8.9 |
| all g0.1 t0.2 | 3.3 | 6.3 | 8.8 | 10.1 | 10.2 | 10.5 | 10.7 | 11.0 |
| all g0.1 t0.5 | 3.9 | 6.2 | 7.8 | 9.9 | 10.5 | 11.3 | 11.3 | 11.5 |
| all g0.1 t0.8 | 3.5 | 7.0 | 9.5 | 10.0 | 10.9 | 11.8 | 11.7 | 11.6 |
| all g0.1 t1.0 | 3.9 | 7.7 | 9.7 | 10.3 | 11.0 | 11.3 | 11.4 | 11.5 |
| hard ctrl |  |  |  |  |  |  | 11.2 |  |
| hard g1.0 t0.2 | 3.4 | 4.4 | 5.0 | 5.4 | 5.9 | 6.2 | 6.1 | 6.8 |
| hard g1.0 t0.5 |  |  |  |  |  |  | 5.8 |  |
| hard g1.0 t0.8 |  |  |  |  |  |  | 8.1 |  |
| hard g1.0 t1.0 |  |  |  |  |  |  | 9.9 |  |
| hard g0.9 t0.2 | 4.1 | 6.1 | 6.5 | 7.4 | 7.8 | 7.7 | 7.8 |  |
| hard g0.9 t0.5 | 4.7 | 6.7 | 9.4 | 10.8 | 12.4 | 12.9 | 13.3 | 13.9 |
| hard g0.9 t0.8 | 6.1 | 7.2 | 10.2 | 12.3 | 13.2 | 13.7 | 13.4 |  |
| hard g0.9 t1.0 |  |  |  |  |  |  | 11.4 |  |
| hard g0.5 t0.2 |  |  |  |  |  |  | 10.2 |  |
| hard g0.5 t0.5 | 5.5 | 7.4 | 8.8 | 9.8 | 11.4 | 13.8 | 13.9 | 14.2 |
| hard g0.5 t0.8 | 6.3 | 7.7 | 10.5 | 12.4 | 13.1 | 13.6 | 13.4 |  |
| hard g0.5 t1.0 | 4.8 | 8.7 | 11.4 | 13.1 | 13.5 | 13.9 | 13.8 | 13.9 |
| hard g0.1 t0.2 |  |  |  |  |  |  | 11.6 |  |
| hard g0.1 t0.5 | 5.3 | 8.1 | 9.9 | 10.6 | 10.8 | 11.5 | 12.1 | 13.1 |
| hard g0.1 t0.8 |  |  |  |  |  |  | 10.5 |  |
| hard g0.1 t1.0 | 4.6 | 8.0 | 10.2 | 11.9 | 12.6 | 12.7 | 12.4 | 12.3 |

### DUO e2, 30k checkpoint, by sampling steps

| data, arm | 4 | 8 | 16 | 32 | 64 | 128 | 180 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all ctrl |  |  |  |  |  |  | 34.0 |  |
| all g1.0 t0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all g1.0 t0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all g1.0 t0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all g1.0 t1.0 |  |  |  |  |  |  |  |  |
| all g0.9 t0.2 |  |  |  |  |  |  | 4.9 |  |
| all g0.9 t0.5 | 0.0 | 0.0 | 0.1 | 0.5 | 0.9 | 1.0 | 1.2 | 2.4 |
| all g0.9 t0.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 0.0 | 0.4 | 0.4 |
| all g0.9 t1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all g0.5 t0.2 | 2.0 | 4.2 | 7.7 | 11.0 | 13.7 | 14.6 | 15.8 | 17.7 |
| all g0.5 t0.5 | 0.0 | 0.1 | 0.4 | 1.1 | 2.7 | 2.9 | 3.6 | 4.5 |
| all g0.5 t0.8 | 0.0 | 0.0 | 0.0 | 0.7 | 1.7 | 1.5 | 1.7 | 2.3 |
| all g0.5 t1.0 | 0.0 | 0.1 | 0.1 | 0.2 | 0.2 | 0.3 | 0.2 | 0.1 |
| all g0.1 t0.2 | 0.8 | 2.7 | 6.6 | 12.5 | 17.2 | 17.7 | 19.8 | 21.1 |
| all g0.1 t0.5 | 0.0 | 0.1 | 1.5 | 6.5 | 9.3 | 11.7 | 10.9 | 13.0 |
| all g0.1 t0.8 | 0.0 | 0.0 | 1.4 | 4.2 | 9.5 | 8.9 | 9.9 |  |
| all g0.1 t1.0 | 0.0 | 0.1 | 0.2 | 0.5 | 0.6 | 0.5 | 0.8 | 1.4 |
| hard ctrl |  |  |  |  |  |  | 33.4 |  |
| hard g1.0 t0.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| hard g1.0 t0.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| hard g1.0 t0.8 |  |  |  |  |  |  | 0.0 |  |
| hard g1.0 t1.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| hard g0.9 t0.2 | 1.1 | 3.9 | 6.1 | 9.9 | 11.9 | 12.6 | 13.3 |  |
| hard g0.9 t0.5 |  |  |  |  |  |  | 2.6 |  |
| hard g0.9 t0.8 | 0.0 | 0.0 | 0.0 | 0.2 | 0.2 | 0.9 | 1.0 |  |
| hard g0.9 t1.0 | 0.0 | 0.1 | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 |  |
| hard g0.5 t0.2 | 0.9 | 3.3 | 8.2 | 13.0 | 15.2 | 18.1 | 17.4 | 21.9 |
| hard g0.5 t0.5 | 0.0 | 0.2 | 1.1 | 2.9 | 5.2 | 6.8 | 5.5 |  |
| hard g0.5 t0.8 |  |  |  |  |  |  | 2.5 |  |
| hard g0.5 t1.0 | 0.1 | 0.0 | 0.2 | 0.5 | 0.2 | 0.1 | 0.0 | 0.0 |
| hard g0.1 t0.2 | 0.3 | 2.0 | 6.8 | 13.9 | 15.2 | 20.1 | 19.8 |  |
| hard g0.1 t0.5 |  |  |  |  |  |  | 13.9 |  |
| hard g0.1 t0.8 |  |  |  |  |  |  | 10.6 |  |
| hard g0.1 t1.0 |  |  |  |  |  |  | 1.5 |  |
| hard ada_ce g1.0 t1.0 |  |  |  |  |  |  | 18.9 |  |
| hard ada_ce g0.9 t0.2 |  |  |  |  |  |  | 17.2 |  |
| hard ada_ce g0.9 t0.2 fitdata |  |  |  |  |  |  | 14.0 |  |
| hard NELBO adaptive g1.0 t1.0 |  |  |  |  |  |  |  |  |
| hard g1.0 t1.0 min var |  |  |  |  |  |  | 0.0 |  |
| hard g1.0 t1.0 own time origin min var |  |  |  |  |  |  | 1.0 |  |
| hard g1.0 t1.0 context |  |  |  |  |  |  | 33.5 |  |
| hard g0.9 t0.5 context |  |  |  |  |  |  | 34.1 |  |

### S-FLM e2, 30k checkpoint, by sampling steps

| data, arm | 4 | 8 | 16 | 32 | 64 | 128 | 180 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all ctrl |  |  |  |  |  |  | 18.5 |  |
| all g1.0 t0.2 | 1.7 | 1.8 | 1.9 | 1.8 | 1.8 | 1.9 | 2.0 | 1.4 |
| all g1.0 t0.5 | 1.4 | 1.7 | 1.8 | 1.9 | 1.8 | 1.9 | 1.9 | 2.0 |
| all g1.0 t0.8 | 2.0 | 2.0 | 2.1 | 2.2 | 2.3 | 2.4 | 2.4 | 2.4 |
| all g1.0 t1.0 | 1.8 | 1.9 | 2.0 | 2.0 | 2.2 | 2.1 | 2.1 | 2.2 |
| all g0.9 t0.2 | 5.8 | 7.9 | 9.9 | 10.5 | 10.5 | 11.0 | 10.2 | 10.8 |
| all g0.9 t0.5 | 2.3 | 3.4 | 5.8 | 6.7 | 8.0 | 8.5 | 8.5 | 9.6 |
| all g0.9 t0.8 |  |  |  |  |  |  | 6.5 |  |
| all g0.9 t1.0 | 3.3 | 4.3 | 5.2 | 5.9 | 6.4 | 6.7 | 6.7 | 6.9 |
| all g0.5 t0.2 | 6.4 | 9.4 | 11.1 | 12.2 | 12.6 | 12.7 | 12.4 | 12.7 |
| all g0.5 t0.5 | 3.0 | 5.1 | 7.7 | 8.3 | 9.9 | 10.2 | 10.7 | 10.2 |
| all g0.5 t0.8 | 3.4 | 5.4 | 8.6 | 9.3 | 9.8 | 10.2 | 11.5 | 10.4 |
| all g0.5 t1.0 | 4.8 | 8.2 | 10.7 | 11.1 | 11.2 | 11.2 | 11.5 | 11.3 |
| all g0.1 t0.2 | 7.7 | 11.8 | 13.9 | 15.1 | 16.8 | 17.4 | 16.5 | 17.8 |
| all g0.1 t0.5 | 6.7 | 11.5 | 13.1 | 15.1 | 15.8 | 16.0 | 17.1 | 16.1 |
| all g0.1 t0.8 | 7.4 | 11.8 | 13.7 | 15.1 | 15.5 | 15.9 | 16.5 | 16.0 |
| all g0.1 t1.0 | 7.0 | 11.8 | 14.6 | 15.0 | 15.6 | 16.5 | 17.1 | 17.3 |
| hard ctrl |  |  |  |  |  |  | 13.2 |  |
| hard g1.0 t0.2 | 3.7 | 4.6 | 5.2 | 6.0 | 6.1 | 6.1 | 6.4 | 7.3 |
| hard g1.0 t0.5 |  |  |  |  |  |  | 5.4 |  |
| hard g1.0 t0.8 |  |  |  |  |  |  | 9.4 |  |
| hard g1.0 t1.0 |  |  |  |  |  |  | 9.3 |  |
| hard g0.9 t0.2 |  |  |  |  |  |  | 8.3 |  |
| hard g0.9 t0.5 | 5.5 | 7.7 | 10.4 | 12.8 | 13.6 | 13.9 | 13.9 | 14.0 |
| hard g0.9 t0.8 | 6.2 | 9.5 | 11.6 |  |  |  | 14.0 |  |
| hard g0.9 t1.0 |  |  |  |  |  |  | 12.6 |  |
| hard g0.5 t0.2 |  |  |  |  |  |  | 9.7 |  |
| hard g0.5 t0.5 | 6.7 | 8.4 | 10.1 | 11.3 | 13.3 | 13.6 | 14.3 | 14.2 |
| hard g0.5 t0.8 |  |  |  |  |  |  | 14.2 |  |
| hard g0.5 t1.0 | 7.0 | 10.8 | 14.1 | 14.1 | 14.6 | 14.3 | 14.1 |  |
| hard g0.1 t0.2 | 6.2 | 10.2 | 12.1 | 13.2 |  |  | 12.2 |  |
| hard g0.1 t0.5 | 9.1 | 10.7 | 12.1 | 13.8 | 13.9 | 15.3 | 14.6 |  |
| hard g0.1 t0.8 |  |  |  |  |  |  | 13.9 |  |
| hard g0.1 t1.0 | 8.0 | 11.3 | 13.0 | 13.6 | 15.0 | 14.7 | 14.3 | 14.6 |
<!-- report:end -->
