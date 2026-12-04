# baselines_sched_self_corr_finetune_tinygsm: results

## Status: complete (Nov 28, 04:28 EST)

> **Dec 1 (user): six runs trained again, in place, with 5k checkpoints** (EXPERIMENT.md "Added Dec 1"): DUO all
> ctrl, hard ctrl, hard ada_ce g1.0 t1.0; S-FLM all ctrl, hard ctrl, hard g1.0 t1.0. Their old folders are deleted.
> Every number of these runs in the text below is from the deleted runs; the tables between the report markers
> show the new runs, and they fill in as the new evals land.

> **Dec 2: the 0 % of DUO's NELBO self-correction runs is a decoding error** (EXPERIMENT.md "Added Dec 2"; section
> "Dec 2: posterior decode" below). DUO's x_theta is its posterior of x_0 with the evidence of the word on display
> removed. e1 / e2 take the argmax of x_theta, which after training on self-correction rows never keeps a displayed
> word. Decoded from the posterior (e1p / e2p), the same old checkpoints score 4 to 31 % where e2 gave 0 to 32 %.
> Every statement below that a NELBO sc arm "collapses" or "is at 0" describes e1 / e2 only.

> **Dec 3: the Dec 2 request is answered** (next section). Two NELBO designs pass hard ctrl by 2 to 4 points at 10k
> and 20k at T 1e-3, one with a calibrated decode weight (37.6 at 20k) and one on the unchanged sampler (36.2). They
> tie ada_ce's best checkpoint (36.6) and hold where ada_ce falls. One training seed per run.

> **Dec 3, 17:31 EST (user question): ada_ce under the posterior decode, e1p / e2p** (next section, bullet "ada_ce
> under the posterior decode"). It lowers ada_ce at every checkpoint but e1p at 5k (e2p -5.5 to -23.9 points), so
> ada_ce's decode stays the standard one and the verdict stands.

> **Dec 3, 22:04 EST (user request, in flight): the best config** (next section). So far: DUO NELBO self-correction
> g1.0 t0.5, hard set, 10k steps, T 1e-3 with evidence weight 0.45: 40.2 on two eval draws that no selection used,
> 39.1 over five draws; hard ctrl 34.4. Ten more runs are training; one (ada_elbo g0.9 t0.8) met a NaN and is skipped.
> Dec 4, 03:25 EST: the winner is unchanged; the best new context cell is g1.0 t0.8 at 10k, 36.8 on one draw; an open
> question to the user on the new definition of ada_elbo (end of the next section).
> **Dec 4, 07:27 EST: by the rule the winner is now ada_ce g1.0 t0.5 at 10k, standard decode at T 1e-3, sampled on
> the plain log-linear schedule: 38.9 on the two unused draws, 38.8 over five.** It ties the NELBO config above (ada_ce
> minus NELBO: -0.3 +- 0.6 over five draws). On its learned schedule the same checkpoint scores 22.7. Ten runs are
> still training. 08:14 EST: the third ada_ce cell on log-linear (g1.0 t0.8 10k) scores 38.5 over five draws; the
> winner stays.

## Dec 3 (2): the best config and the decode-weight tables of RESULTS_human.md (interim, 22:04 EST Dec 3)

The request (user, 17:46 and 20:20 EST Dec 3, `RESULTS_human.md`): fill the TODO rows of three table sections, name
the best config and its score, and train ada_ce and ada_elbo at four more arms (skip a run whose loss turns NaN /
Inf). Design, guesses and every number: EXPERIMENT.md "Added Dec 3 (2)" and "Added Dec 3 (3)". DUO, hard set, GSM8K
test (1,319 problems), 180 steps, EMA weights, one training seed per run. `human_tables.py` fills the user's tables;
`best_config.py` picks the winner.

**How the best config is picked.** Candidates: every stored cell (run, checkpoint, decode) at T 1e-3 or T 1. The six
cells with the highest seed-1 accuracy (at most two per run), the best cell of hard ctrl and of ada_ce, and two
reference cells each got four more eval draws (SEED 2 to 5). The winner has the highest mean over draws 1 to 3; its
score is its mean over draws 4 and 5, which no selection used.

| cell | draws 1-3 | draws 4-5 | all 5 |
|---|---:|---:|---:|
| g1.0 t0.5 NELBO 10k, w 0.45 | **38.3** | **40.2** | 39.1 |
| g1.0 t0.5 NELBO 10k, w 0.5 | 38.0 | 39.3 | 38.5 |
| context g0.9 t0.5 20k, standard | 37.7 | 38.2 | 37.9 |
| ada_ce g1.0 t1.0 10k, standard | 37.9 | 37.7 | 37.8 |
| ada_ce g1.0 t1.0 10k, w 0.05 | 37.8 | 37.8 | 37.8 |
| `-orow-mv` 20k, w 0.6 | 37.5 | 37.3 | 37.4 |
| g0.9 t0.5 NELBO 10k, w 0.4 | 37.5 | 37.2 | 37.4 |
| `-orow-mv` 10k, w 0.3 | 37.6 | 36.7 | 37.2 |
| g0.9 t0.8 NELBO 10k, w 0.2 | 36.6 | 35.4 | 36.1 |
| hard ctrl 20k, standard | 34.5 | 34.4 | 34.4 |

- **Winner so far: NELBO self-correction g1.0 t0.5 at 10k, T 1e-3, evidence weight 0.45.** 40.2 on the two unused
  draws, 39.1 over five. 0.45 is also the weight calibrated on training rows for that checkpoint.
- Winner minus the others, paired per problem over the five draws: hard ctrl +4.6 +- 0.7, ada_ce +1.3 +- 0.7, the
  context run +1.2 +- 0.6, `-orow-mv` 20k +1.7 +- 0.6. On draws 4 and 5 alone: +5.8 +- 1.0, +2.5 +- 0.9,
  +2.1 +- 1.0, +2.9 +- 0.9.
- Behind the winner six cells are level, 37.2 to 37.9 over five draws, about 3 points above ctrl (corrected Dec 4:
  first written as seven).
- The winning run does not hold: at 20k its best cell is 33.4 (w 0.8, one draw). 10k is the earliest checkpoint this
  run saved.
- Split-half check on the seed-1 cells: the cell chosen on one half of the problems scores 36.2 on the other half,
  against 38.0 for the largest full-test cell. So a seed-1 maximum overstates by about 2 points; the five draws
  replace it.
- Limits: one training seed per run; the checkpoint and the config were chosen on the test set (the unused draws
  remove the eval-draw part of that selection, not the problem part).
- Observation, not tested: the four cells not picked for a high seed-1 value score 0.9 to 2.1 higher on seeds 2 to
  5 than on seed 1 (mean +1.4). Every seed-1 eval starts from the same noise, so the seed-1 tables may sit about a
  point low as a whole.

**What the new table cells show** (one draw each; weight cells on RTX A6000 nodes):

- **T 1 tables.** e1 and e1p take the same reverse steps and differ in the greedy last step only (`l-W1.0`
  reproduces the stored e1p on 1,319 of 1,319 and 1,317 of 1,319 answers). So the weight of these tables acts in
  the last step (`sampler.last_step_evidence`, new in `bssc_code_last`). On the plain NELBO runs the best of w 0.2 /
  0.5 / 0.8 is above both ends by more than one paired SE in 12 of 14 rows, by +0.8 to +1.8 over e1p. The largest
  T 1 cell is 25.8 (g0.9 t0.8 NELBO 30k, w 0.5), so the best config is a T 1e-3 cell.
- **Context run under a weight (T 1e-3).** No gain: g0.9 t0.5 context minus its standard decode, pooled over three
  checkpoints, is -0.2 +- 0.6 at w 0.1, -1.6 +- 0.6 at w 0.2, -4.2 +- 0.7 at w 0.4. Its decode stays the standard
  one. hard ctrl 20k falls too (31.9 / 30.1 at w 0.2 / 0.4 against 33.7).
- **ada_ce at T 1.** 10k: 17.4 at w 0.2 against e1 15.5 (+1.8 +- 0.6). 20k: every weight is below e1 (13.1 / 8.3 /
  5.6 against 16.3).
- **Rows the user added, T 1e-3 at w 0 / 0.4 / 0.6 / 0.8 / 1:** g1.0 t0.8 NELBO 20k 0.0 / 0.5 / 8.7 / 26.8 / 27.6;
  g1.0 t1.0 NELBO 10k 0.0 / 24.3 / 30.5 / 27.4 / 26.3; g1.0 t1.0 NELBO 20k 0.0 / 0.0 / 0.0 / 2.8 / 13.8.

**Since then (03:25 EST Dec 4; one draw each):**

- **New context runs, standard decode at T 1e-3, 5k / 10k:** g1.0 t0.8 33.1 / 36.8; g1.0 t0.5 33.9 / 35.9; g0.9 t0.8
  33.7 / 34.0 (g0.9 t0.5 context: 33.5 / 35.6; hard ctrl: 31.8 / 32.6). Their weight cells fall from w 0.2 on, as
  for g0.9 t0.5 context. The top six is unchanged. g1.0 t0.8 context 10k is now the best context cell at seed 1 and
  gets the four extra draws as a reference (EXPERIMENT.md "Added Dec 3 (2)", amendment 3).
- **Adaptive runs at 5k, sampled on their learned schedule (T 1e-3):** ada_ce g0.9 t0.5 33.0, g0.9 t0.8 33.1; ada_ce
  g1.0 t0.5 14.9, g1.0 t0.8 19.5; ada_elbo g0.9 t0.5 29.0, g1.0 t0.5 15.8, g1.0 t0.8 14.3 (ada_ce g1.0 t1.0: 34.0;
  hard ctrl: 31.8). Every g1.0 run with tau < 1 on the adaptive schedule is low already at 5k.
- **That is the sampler's schedule, not the weights (04:19 EST Dec 4).** At g1.0 with tau < 1 no training row has a
  clock below 1 - tau, and the schedule fitted on the rest is steep at its ends: on ada_ce g1.0 t0.5 a 180-step
  sampler has 1 of its 181 clock points at alpha below 0.2 and 1 above 0.7 (log-linear: 36 and 54). The same 5k
  weights sampled on the plain log-linear schedule (a checkpoint copy with `noise.has_schedule` False): ada_ce g1.0
  t0.5 34.5 against 14.9, ada_ce g1.0 t0.8 34.9 against 19.5, and the control ada_ce g0.9 t0.5 35.0 against 33.0. So
  every adaptive checkpoint at 10k / 20k / 30k now also has cells on the log-linear schedule (`n-<name>`,
  `decode_sweep.LOGLIN`); they are candidates of the best-config rule. Which sampler fills the user's adaptive rows
  is asked.
- **Open question to the user.** `RESULTS_human.md` now defines ada_elbo with "use USDM noise scheduler as original
  paper describe" and adds an `ada_elbo_linear` line. The ada_elbo runs here take the log-linear alpha_t, remapped by
  the adaptive schedule, as the discrete process's schedule; nothing computes the Duo paper's alpha_t = T(alpha~_t)
  (EXPERIMENT.md "Added Dec 4"). No new run before the user's answer.

**Since then (07:27 EST Dec 4): the winner changes by the rule, and it is a tie**

- **The adaptive runs on the plain log-linear schedule, 10k, standard decode at T 1e-3, one draw** (learned schedule
  -> log-linear): ada_ce g1.0 t0.8 32.8 -> 38.7; g1.0 t0.5 22.7 -> 38.5; g1.0 t1.0 36.6 -> 38.4; g0.9 t0.5 32.4 ->
  35.6; g0.9 t0.8 34.9 -> 35.0. ada_ce g1.0 t1.0 at 20k: 33.4 -> 35.5; at 30k: 18.9 -> 19.4. The earlier seed-1
  maximum was 38.0, so by the rule the three cells above 38 are finalists (EXPERIMENT.md "Added Dec 3 (2)",
  amendments 4 and 5).
- **Five draws of the first two:**

  | cell (10k, T 1e-3) | draws 1-3 | draws 4-5 | all 5 |
  |---|---:|---:|---:|
  | ada_ce g1.0 t0.5, standard decode, log-linear schedule | **38.7** | **38.9** | 38.8 |
  | ada_ce g1.0 t0.8, standard decode, log-linear schedule (added 08:11 EST) | 38.6 | 38.4 | 38.5 |
  | ada_ce g1.0 t1.0, standard decode, log-linear schedule | 38.1 | 38.4 | 38.2 |
  | g1.0 t0.5 NELBO, w 0.45 (the winner until now) | 38.3 | 40.2 | 39.1 |

- **By the rule the winner is ada_ce g1.0 t0.5 at 10k on the log-linear schedule (38.72 against 38.31 on draws 1 to
  3); its score on draws 4 and 5 is 38.9.** It is a tie with the NELBO config: ada_ce minus NELBO is -1.4 +- 0.9 on
  draws 4 and 5 and -0.3 +- 0.6 over the five; the NELBO cell has the higher five-draw mean. Minus hard ctrl:
  +4.3 +- 0.7 over the five (the NELBO config: +4.6 +- 0.7).
- The ada_ce config runs with the repo's committed scripts and `unsched.py` (a checkpoint copy with
  `noise.has_schedule` False, then `ADAPTIVE=True` in the sample script). The NELBO config needs
  `sampler.posterior_evidence`, which exists only in `bssc_code_last`.
- ada_ce g1.0 t0.8 10k on log-linear (38.7, the first of 604 seed-1 cells) got its four draws (08:11 EST): 38.56 on
  draws 1 to 3, below the winner's 38.72, so the winner stays. The winner minus it: +0.3 +- 0.5 over the five
  draws; minus ada_ce g1.0 t1.0 on log-linear: +0.5 +- 0.5. No effect of tau shows for ada_ce at g1.0 on the
  log-linear schedule. The three ada_ce g1.0 cells and the two NELBO g1.0 t0.5 cells (w 0.45, w 0.5) are within
  about one paired SE of the winner.
- **ada_elbo at 10k, best weight (learned schedule | log-linear | the plain NELBO run of the arm):** g0.9 t0.5 33.1 |
  34.6 | 37.9 (all at w 0.4); g1.0 t0.8 23.9 | 32.0 | 36.0 (all at w 0.6); g1.0 t0.5 23.7 (w 0.8) | 33.4 (w 0.6; w 0.8
  pending) | 37.3 (w 0.4; the best of w 0.4 / 0.6 / 0.8 in each column). With the standard decode on the learned
  schedule: 18.3, 1.1, 0.9.
- Context g1.0 t0.5 at 20k: 36.2 at w 0.1, 33.0 at w 0.2. Its standard decode failed three times on
  awang-compute-01 ("CUDA-capable device(s) is/are busy or unavailable"); the node is now in `desa.EXCLUDE`. On
  another node the cell scores 36.8 (486 of 1,319), one problem above the best five-draw context cell at seed 1,
  so by the sentence of amendment 3 it gets the four draws as a context reference (amendment 6). Result (08:39
  EST): 38.2 on draws 1 to 3, 37.3 on draws 4 and 5, 37.9 over the five; the winner stays (the winner minus it:
  +0.9 +- 0.7 over the five). The two best context cells (g0.9 t0.5 20k and g1.0 t0.5 20k) are both at 37.9 over
  five draws, 3.4 points above hard ctrl 20k, on the unchanged sampler.

**Since then (12:51 EST Dec 4): the 20k checkpoints; a context config joins the tie**

- **Context runs, standard decode at T 1e-3, one draw (10k | 20k | 30k):** g1.0 t0.8 36.8 | 37.8 | training; g0.9
  t0.8 34.0 | 37.4 | training; g1.0 t0.5 35.9 | 36.8 | 35.0 (g0.9 t0.5 context: 35.6 | 36.2 | 34.1; hard ctrl: 32.6 |
  33.7 | 33.4). g1.0 t0.8 context at 20k with w 0.1 scored 38.2 on its first draw, the 4th of 682 seed-1 cells, so
  it and the run's standard decode at 20k got the four extra draws (EXPERIMENT.md "Added Dec 3 (2)", amendment 7).
- **Five draws (12:41 EST):**

  | context g1.0 t0.8, 20k | draws 1-3 | draws 4-5 | all 5 |
  |---|---:|---:|---:|
  | standard decode | 38.4 | 38.4 | 38.4 |
  | w 0.1 | 38.3 | 38.0 | 38.2 |

  The winner stays ada_ce g1.0 t0.5 at 10k on the log-linear schedule (38.72 on draws 1 to 3 against 38.41 and
  38.26). The winner minus the context run's standard decode: +0.4 +- 1.0 on draws 4 and 5, +0.4 +- 0.7 over the
  five. So three configs tie at the top: ada_ce g1.0 t0.5 10k on log-linear (38.8 over five draws), g1.0 t0.5 NELBO
  10k at w 0.45 (39.1), context g1.0 t0.8 20k with the standard decode (38.4). The context config is the only one of
  the three that samples with the unchanged sample script. Context g1.0 t0.8 20k minus hard ctrl 20k: +4.0 +- 0.7;
  minus its own 10k: +1.5 +- 0.6; minus each of the other two context cells at 20k: +0.6 +- 0.6. w 0.1 minus the
  standard decode on it: -0.3 +- 0.5 over the five draws.
- **If the adaptive rows must sample on the learned schedule** (the open question 2), the `n-` cells leave the
  candidates and the rule's winner is context g1.0 t0.8 at 20k with the standard decode: 38.41 on draws 1 to 3
  (g1.0 t0.5 NELBO 10k w 0.45: 38.31), score 38.44 on draws 4 and 5. Before 12:41 that conditional winner was the
  NELBO config (score 40.2).
- **ada_ce at 20k, standard decode, one draw (learned schedule -> log-linear):** g0.9 t0.5 34.7 -> 36.4; g0.9 t0.8
  33.8 -> 35.0; g1.0 t0.5 15.5 -> 28.9; g1.0 t0.8 26.6 -> 33.2; g1.0 t1.0 33.4 -> 35.5. On log-linear the g1.0 runs
  fall from their 10k by 9.6, 5.5 and 2.9 points; the g0.9 runs hold (+0.8, 0.0). No 20k cell is near the 10k
  winner.
- **ada_elbo:** g1.0 t0.5 at 10k, best weight: 23.7 (w 0.8) on the learned schedule, 33.4 (w 0.6) on log-linear;
  the plain NELBO run has 37.3 (w 0.4). g0.9 t0.5 at 20k: 27.1 (w 0.8) on the learned schedule, 28.7 (w 0.6) on
  log-linear, below its 10k (34.6) and below the plain NELBO run at 20k (35.3 at w 0.6). g1.0 t0.8 at 20k: standard
  decode 0.0; its weight cells are queued.
- Two ada_ce trainings restarted on awang-compute-01 after a preemption and failed at start-up (g1.0 t0.8 at 11:17,
  g0.9 t0.8 at 11:31): a requeued job keeps the exclusion list it was submitted with. The tick resubmitted both;
  they resumed from `last.ckpt`. A loop (scratchpad `fix_exclude.sh`) now adds the node to the list of a requeued
  job while it is pending.

**In flight (22:04 EST Dec 3):**

- Three context trainings (g0.9 t0.8, g1.0 t0.5, g1.0 t0.8; `desa.CTX`), 30k steps each.
- Seven adaptive-schedule trainings from the repo's staged python (`sfm_home/bssc_code_staged`, `desa.STAGED`):
  ada_ce at g0.9 t0.5, g0.9 t0.8, g1.0 t0.5, g1.0 t0.8; ada_elbo at g0.9 t0.5, g1.0 t0.5, g1.0 t0.8.
- **Skipped: ada_elbo g0.9 t0.8.** Its model output is NaN from optimizer step 1,053, three steps after the adaptive
  schedule's first refit (step 1,050); no checkpoint exists.
- A cell of these runs that enters the top six seed-1 cells (37.1 now) gets the same four extra draws, and the
  winner is picked again by the same rule.

## Dec 3: verdict on the Dec 2 request (complete, 11:45 EST Dec 3)

The request (user, Dec 2): a NELBO with lower variance under which DUO's self-correction works on TinyGSM and passes
ada_ce and ctrl. Three training designs and one decode came out of it (EXPERIMENT.md "Added Dec 2" to "Added Dec 2
(4)"; details in the Dec 2 / Dec 3 sections below). Hard set, GSM8K test (1,319 problems), 180 steps, ancestral
sampler, EMA weights, one training seed per run, one sample per problem.

- design 2, `-mv`: plain self-correction rows; the times are drawn from the least-variance density.
- design 3, `-orow-mv`: design 2 with the draft made from the row's own noisy state (coupled to the data). Decoded
  with a weight on the displayed word's evidence, calibrated on training rows (0.2 / 0.4 / 0.6 / 0.6).
- design 4, context only: the draft's words are displayed and never scored; unchanged sampler. g1.0 t1.0 = every
  row; g0.9 t0.5 = context rows in the noisy half of the times, a tenth of the rows data rows.

**T 1e-3** (each run under the decode it is reported with):

| | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|
| hard ctrl, e2 | 31.8 | 32.6 | 33.7 | 33.4 |
| all-data ctrl, e2 | 31.9 | 32.7 | 33.9 | 34.0 |
| ada_ce g1.0 t1.0, e2 | 34.0 | 36.6 | 33.4 | 18.9 |
| design 2 (`-mv`), e2p | 30.0 | 30.6 | 27.5 | 17.6 |
| design 3 (`-orow-mv`), calibrated weight | 33.4 | 36.5 | **37.6** | 34.4 |
| design 4, g1.0 t1.0, e2 | 33.5 | 34.9 | 35.6 | 33.5 |
| design 4, g0.9 t0.5, e2 | 33.5 | 35.6 | **36.2** | 34.1 |

**T 1:**

| | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|
| hard ctrl, e1 | 14.1 | 14.7 | 14.3 | 15.5 |
| all-data ctrl, e1 | 15.2 | 14.3 | 15.7 | 15.8 |
| ada_ce g1.0 t1.0, e1 | 13.3 | 15.5 | 16.3 | 11.0 |
| design 2 (`-mv`), e1p | 16.5 | 17.7 | 19.9 | 12.8 |
| design 3 (`-orow-mv`), e1p | 17.2 | 18.2 | 19.2 | **20.4** |
| design 4, g1.0 t1.0, e1 | 14.1 | 13.9 | 11.6 | 13.1 |
| design 4, g0.9 t0.5, e1 | 14.7 | 15.8 | 15.3 | 17.7 |

- **Lower variance alone does not do it.** Design 2 trains with a 14.5 times smaller per-row spread and the same
  expected gradient as the old g1.0 t1.0 run. It delays that run's fall by about 10k steps (e2p +4.3 +- 1.1 at 10k,
  +13.7 +- 1.2 at 20k) and still falls by 30k. On the unchanged sampler it scores 0 from 20k on.
- **Two more things had to change: the decode and what the rows show.**
  - The decode. DUO's x_theta is its posterior of x_0 with the displayed word's evidence removed. After the NELBO on
    rows that display a draft, argmax x_theta drops right displayed words: the "0 %" of every earlier NELBO
    self-correction run. Design 3 keeps such rows and decodes with a weight on that evidence. Design 4 never scores
    a displayed draft word, so the unchanged sampler stays its decoder (K1 holds: 98.6 % of right displayed words
    kept, the release's rate).
  - The rows. A draft from pure noise differs from the label in 46 % of the body words. Design 3 makes the draft
    from the row's own state (99.5 % of the words right below t 0.5). Design 4 shows the noise draft as context.
  - Both train about as quietly as ctrl: the per-sequence loss spread is 0.22-0.38 (design 3) and 0.26-0.45
    (design 4) against ctrl's 0.19-0.22, design 2's 2.9-4.0 and the old run's 61-82.
- **Against ctrl at T 1e-3: ahead by 2 to 4 points at 10k and 20k; at 30k no lead is left.** Minus hard ctrl's e2:

  | | 5k | 10k | 20k | 30k | over the four |
  |---|---:|---:|---:|---:|---:|
  | design 3 | +1.5 +- 1.1 | +3.9 +- 1.2 | +3.9 +- 1.4 | +1.1 +- 1.4 | **+2.6 +- 0.7** (z 3.64) |
  | design 4, g0.9 t0.5 | +1.7 +- 1.0 | +3.0 +- 1.2 | +2.5 +- 1.4 | +0.8 +- 1.4 | **+2.0 +- 0.7** (z 2.85) |
  | design 4, g1.0 t1.0 | +1.7 +- 1.0 | +2.3 +- 1.2 | +1.8 +- 1.3 | +0.2 +- 1.4 | +1.5 +- 0.7 (z 2.12) |

  Against all-data ctrl over the four: +2.4 +- 0.8 (design 3), +1.7 +- 0.8 and +1.3 +- 0.8 (design 4). Best
  checkpoint against best checkpoint: design 3's 37.6 is +3.9 +- 1.4 over hard ctrl's 33.7 (p 0.006) and
  +3.6 +- 1.3 over all-data ctrl's 34.0; design 4's 36.2 is +2.5 +- 1.4 (p 0.073) and +2.3 +- 1.4.
- **Against ada_ce at T 1e-3: a tie at its best checkpoint, ahead once it falls.** Minus ada_ce's e2:

  | | 5k | 10k | 20k | 30k |
  |---|---:|---:|---:|---:|
  | design 3 | -0.7 +- 1.3 | -0.1 +- 1.4 | +4.2 +- 1.4 | +15.5 +- 1.4 |
  | design 4, g0.9 t0.5 | -0.5 +- 1.4 | -1.1 +- 1.4 | +2.8 +- 1.4 | +15.2 +- 1.3 |
  | design 4, g1.0 t1.0 | -0.5 +- 1.4 | -1.7 +- 1.4 | +2.1 +- 1.4 | +14.6 +- 1.4 |

  Best against best: design 3's 37.6 (20k) against ada_ce's 36.6 (10k): +1.0 +- 1.4; against ada_ce at its best
  decode weight (37.0): +0.6 +- 1.4. Design 4's 36.2 (20k): -0.4 +- 1.4 and -0.8 +- 1.4. No design passes ada_ce's
  peak; all three hold where ada_ce falls to 18.9.
- **At T 1 design 3 is ahead of both at every checkpoint.** Its e1p minus hard ctrl's e1: +4.1 +- 0.6 over the four
  (z 6.38; each +3.1 / +3.5 / +4.9 / +4.9); minus ctrl's e1p +2.4 +- 0.6; minus ada_ce's e1 +4.7 +- 0.7; minus
  the highest of ada_ce's T 1 cells at each step, e1p among them, +4.2 +- 0.7 (each +2.2 / +2.7 / +2.7 / +9.4; next
  bullet); minus all-data ctrl's e1 +3.5 +- 0.7. Design 4 at g0.9 t0.5 is +1.2 +- 0.6 over hard ctrl (z 2.17;
  +2.2 +- 1.2 at 30k); at g1.0 t1.0 it is -1.5 +- 0.6, below ctrl from 20k on.
- **ada_ce under the posterior decode (added 17:31 EST Dec 3, user question; EXPERIMENT.md "Added Dec 3").** The
  posterior decode is not ada_ce's decode: it lowers ada_ce at every checkpoint but e1p at 5k. ada_ce g1.0 t1.0,
  every cell on an RTX A6000 (standard = the control of that GPU type; the stored e1 / e2 of the tables above ran
  on other types at 5k / 10k / 20k):

  | ada_ce g1.0 t1.0 | 5k | 10k | 20k | 30k |
  |---|---:|---:|---:|---:|
  | T 1, standard | 13.6 | 15.2 | 16.5 | 11.0 |
  | T 1, posterior (e1p) | 15.0 | 12.7 | 5.2 | 3.4 |
  | e1p minus standard | +1.4 +- 0.7 | -2.5 +- 0.6 | -11.3 +- 0.9 | -7.6 +- 0.7 |
  | T 1e-3, standard | 34.5 | 35.7 | 33.5 | 18.9 |
  | T 1e-3, posterior (e2p) | 29.0 | 24.0 | 9.6 | 5.8 |
  | e2p minus standard | -5.5 +- 1.1 | -11.7 +- 1.1 | -23.9 +- 1.2 | -13.1 +- 0.9 |

  - Over the four checkpoints: e1p -5.0 +- 0.4, e2p -13.6 +- 0.6. e2p continues the weights 0.2 to 0.4 ("Dec 2: the
    weight of the displayed word's evidence"): at 20k 33.5 / 25.4 / 22.0 / 19.6 / 9.6 at w 0 / 0.2 / 0.3 / 0.4 / 1.
    The one cell above the standard decode, e1p at 5k, is one of eight comparisons at p 0.047.
  - **The T 1e-3 comparisons do not change:** ada_ce's cell stays its e2 (peak 36.6 at 10k).
  - **The T 1 lead of design 3 over ada_ce holds with ada_ce on either decode.** Design 3's e1p minus ada_ce's
    e1p: +2.2 +- 1.2 (p 0.077) / +5.5 +- 1.2 / +13.9 +- 1.1 / +17.0 +- 1.1. Minus the highest of ada_ce's T 1 cells
    at each step (stored e1, the control, e1p: e1p at 5k, a standard decode from 10k on; chosen on the test set in
    ada_ce's favour): +2.2 +- 1.2 / +2.7 +- 1.2 / +2.7 +- 1.3 / +9.4 +- 1.2, over the four +4.2 +- 0.7 (z 6.3).
    At 5k alone the lead over ada_ce is not clear.
  - What the loss consists of (static check, post hoc): answers that pass. Share passing, standard -> posterior, at
    5k / 10k / 20k / 30k: T 1e-3 79.8 -> 70.6 / 72.0 -> 46.6 / 54.3 -> 12.7 / 30.2 -> 6.7 %; T 1 33.4 -> 41.9 /
    28.0 -> 24.0 / 22.3 -> 6.7 / 15.3 -> 4.5 %. The accuracy among the answers that pass does not fall (T 1e-3
    43.2 -> 41.0 / 49.6 -> 51.5 / 61.7 -> 76.0 / 62.6 -> 85.4 %).
  - At T 1 the two decodes share every reverse step but the last (`samplers.py`; same seed and GPU type), so the
    difference is the last step, the argmax of x_theta against the argmax of the posterior. Their answers differ
    in 5.7 / 9.6 / 15.0 / 14.6 % of the words; at 20k 207 answers pass only under the standard last step, 2 only
    under the posterior's.
  - Reading (not tested): ada_ce's CE teaches x_theta the label from a state that displays a draft, so x_theta
    already holds what the display says and its last step corrects the display. The posterior decode counts the
    display a second time and leaves that correction out. The NELBO runs are the opposite case: their x_theta
    leaves the display out and the posterior decode puts it back (e1 -> e1p over the four: hard ctrl +1.7 +- 0.4,
    design 3 +12.5 +- 0.6).
  - Check of the code copies at T 1: at 30k the control (ctx copy) and the stored e1 (ada copy), both on an RTX
    A6000, give the same answer on 1,319 of 1,319 problems.
  - Not run: e1p / e2p of the two other ada_ce runs (g0.9 t0.2 and its `-fitdata` twin).
- **What the gains consist of** (static check, "Dec 3: what each gain consists of"; post hoc). Design 3 with its
  weight makes more answers pass than ctrl (+4.2 +- 0.7 over the four at T 1e-3, +12.7 +- 0.9 at T 1), at ctrl's
  accuracy among them or above. Design 4 has ctrl's share at 5k and 10k and is right more often among the answers
  that pass; from 20k on its share is below ctrl's (-2.2 +- 1.1 and -2.1 +- 1.1 over 20k + 30k). That is the start
  of ada_ce's trade: ada_ce's share falls from 80 to 30 %.
- **At 30k every hard-set run has lost passing answers** (ctrl 82.5 -> 78.6 %, design 3 87.5 -> 82.6 %, design 4
  81.7 -> 75.1 % and 80.3 -> 76.6 %; all-data ctrl 85.1 -> 83.9 %). The designs peak at 20k, a step read off the
  test set.
- **Design 3 against design 4:** not separated at T 1e-3 (design 3 minus g0.9 t0.5 +0.6 +- 0.7 over the four, minus
  both context runs +0.9 +- 0.6); at T 1 design 3 leads the better context run by +2.9 +- 0.6 (z 4.69). Design 3
  needs the sampler to take one number; design 4 runs on the sampler as released.
- **What this does not show.**
  - One training seed per run: every SE is the test set's sampling error and the eval draw's, not the spread over
    trainings. Evals on two GPU types differ by about 0.5 with no direction; the paired SE covers it.
  - The tests over four checkpoints, the static check and the choice of 20k were made after results were seen.
  - The registered criteria C1-C3 and K1 hold. K2 fails in its first half (the weight is 0.60, not <= 0.55). The
    calibration rule fails where it returns a weight above 1 (2 of 12 checkpoints) and for ada_ce.
  - ada_ce is one run at g1.0 t1.0; the better design 4 run uses g0.9 t0.5.
  - Not tested: why design 4 at g1.0 t1.0 falls at T 1, why every hard-set run loses passing answers by 30k, the
    TinyGSM hard set as a test set, a second training seed.

## Dec 1 retrain: complete (all 48 evals, 15:55 EST Dec 2)

The six runs trained again with 5k checkpoints (user, Dec 1), unchanged samplers, e1 / e2. Releases: DUO 16.0 / 32.4,
S-FLM 12.0 / 17.9.

| run | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|
| DUO all ctrl | 15.2 / 31.9 | 14.3 / 32.7 | 15.7 / 33.9 | 15.8 / 34.0 |
| DUO hard ctrl | 14.1 / 31.8 | 14.7 / 32.6 | 14.3 / 33.7 | 15.5 / 33.4 |
| DUO hard ada_ce g1.0 t1.0 | 13.3 / 34.0 | 15.5 / 36.6 | 16.3 / 33.4 | 11.0 / 18.9 |
| S-FLM all ctrl | 10.8 / 16.5 | 10.6 / 17.1 | 12.2 / 18.3 | 12.2 / 18.5 |
| S-FLM hard ctrl | 9.9 / 17.5 | 11.2 / 16.0 | 12.9 / 16.6 | 11.2 / 13.2 |
| S-FLM hard g1.0 t1.0 | 18.0 / 22.4 | 20.0 / 25.0 | 14.3 / 17.9 | 9.9 / 9.3 |

- Both self-correction runs at g1.0 t1.0 peak at 10k and are below their ctrl at 30k (DUO ada_ce 18.9 against 33.4;
  S-FLM 9.3 against 13.2 under e2).
- The two DUO ctrl runs gain 1 to 2 points over the release under e2 and stay there; S-FLM hard ctrl ends below the
  release (13.2 against 17.9).

## Dec 2: posterior decode of the old NELBO self-correction checkpoints (hard set; all 96 evals, 04:06 EST)

No training: the 16 hard NELBO sc arms' 10k / 20k / 30k checkpoints, decoded again. e1p = e1 (T 1) with the last step
taken from the posterior; e2p = e2 (T 1e-3) with the temperature and the last step on the posterior. Full tables:
"DUO e1p" / "DUO e2p" between the report markers. Paired difference +- SE, exact McNemar p (`paired.py`).

**T 1e-3 (e2 -> e2p):**

| arm | 10k | 20k | 30k |
|---|---|---|---|
| hard ctrl | 32.6 -> 27.8 | | |
| all ctrl | 32.7 -> 29.0 | 33.9 -> 29.7 | |
| g1.0 t1.0 | 0.0 -> 26.3 | 0.0 -> 13.8 | 0.0 -> 4.5 |
| g0.9 t1.0 | 11.3 -> 28.0 | 0.2 -> 24.0 | 0.0 -> 21.5 |
| g1.0 t0.8 | 8.5 -> 30.5 | 0.0 -> 27.6 | 0.0 -> 17.1 |
| g0.9 t0.8 | 27.1 -> 28.8 | 5.4 -> 29.9 | 1.0 -> 27.5 |
| g1.0 t0.5 | 16.1 -> 31.1 | 0.0 -> 24.7 | 0.0 -> 17.0 |
| g0.9 t0.5 | 29.5 -> 28.9 | 8.6 -> 29.2 | 2.6 -> 26.6 |
| g0.5 t0.5 | 29.7 -> 28.0 | 15.5 -> 24.9 | 5.5 -> 26.8 |

**T 1 (e1 -> e1p):**

| arm | 10k | 20k | 30k |
|---|---|---|---|
| hard ctrl | 14.7 -> 16.5 | | |
| all ctrl | 14.3 -> 15.8 | 15.7 -> 16.6 | |
| g1.0 t1.0 | 0.0 -> 11.5 | 0.0 -> 4.0 | 0.0 -> 1.3 |
| g1.0 t0.8 | 4.5 -> 22.9 | 0.0 -> 21.6 | 0.0 -> 12.7 |
| g0.9 t0.8 | 12.5 -> 19.6 | 5.5 -> 23.4 | 3.0 -> 24.2 |
| g1.0 t0.5 | 11.0 -> 22.4 | 0.0 -> 22.7 | 0.0 -> 15.6 |
| g0.9 t0.5 | 14.6 -> 19.6 | 10.5 -> 22.9 | 7.7 -> 23.7 |
| g0.5 t0.8 | 11.8 -> 15.7 | 6.9 -> 17.1 | 5.1 -> 20.1 |

- **The registered P1 and P2 hold.** Under e2p every arm that e2 had at 0 is a working model (g1.0 t1.0 at 10k: 26.3).
  For a model trained on data rows the standard decode is the better one (hard ctrl 10k: -4.8 +- 1.2, p 7e-5).
- **Under the model's own sampler (T 1) self-correction with schedule sampling beats ctrl, and the gain grows with
  training at gamma 0.9.** Against hard ctrl 10k e1p (16.5): g1.0 t0.8 10k +6.4 +- 1.2 (p 4e-7), g1.0 t0.5 10k
  +5.8 +- 1.2 (p 3e-6), g0.9 t0.8 30k +7.7 +- 1.3 (p 4e-9), g0.9 t0.5 30k +7.2 +- 1.3 (p 2e-8). The 30k rows compare
  with ctrl's 10k checkpoint (its 30k is still training; all ctrl is 16.6 at 20k).
- **At T 1e-3 no old arm passes hard ctrl's e2 (32.6) or ada_ce (36.6 at 10k; +4.0 +- 1.4 over ctrl, p 0.005).** The
  best are level with ctrl: g1.0 t0.5 10k 31.1 (-1.5 +- 1.3, p 0.28), g1.0 t0.8 10k 30.5 (-2.1 +- 1.3, p 0.11).
  Decoder for decoder (e2p against e2p) g1.0 t0.5 10k is +3.3 +- 1.3 over ctrl (p 0.018).
- **gamma 1.0 falls after 10k to 20k at every tau; gamma 0.9 and 0.5 with tau 0.5 or 0.8 hold or rise.** With no
  data rows the model loses the low-noise denoiser (Nov 24, H3); a tenth of data rows keeps it.
- **tau 1.0 is the weakest column.** There the self-correction rows reach the clean end, where the endpoint from pure
  noise says nothing about the label and the NELBO's weight is largest.
- **No temperature between T 1 and T 1e-3 changes this** (`decode_sweep.py`, 24 evals, all done):

  | checkpoint, decode | T 1 | 0.7 | 0.5 | 0.3 | 0.1 | 1e-3 |
  |---|---:|---:|---:|---:|---:|---:|
  | hard ctrl 10k, standard | 14.7 | 19.9 | 24.9 | 31.0 | 31.8 | 32.6 |
  | hard ctrl 10k, posterior | 16.5 | 20.3 | 23.3 | 27.2 | 27.8 | 27.8 |
  | g1.0 t0.8 10k, posterior | 22.9 | 27.1 | 28.0 | 29.6 | 32.3 | 30.5 |
  | g1.0 t0.5 10k, posterior | 22.4 | 26.2 | 28.1 | 30.5 | 31.5 | 31.1 |
  | g0.9 t0.8 30k, posterior | 24.2 | 24.5 | 27.2 | 28.1 | 28.5 | 27.5 |
  | g0.9 t0.5 30k, posterior | 23.7 | 24.5 | 24.9 | 25.9 | 25.5 | 26.6 |

  - Every row rises as T falls; none has a best temperature inside the range by more than one SE (1.3).
  - The NELBO sc arms lead ctrl's standard decode at T >= 0.5 (by 3 to 8 points) and meet it at T <= 0.3. Their best
    cell, g1.0 t0.8 10k at T 0.1 (32.3), is level with ctrl's best (32.6).
- One training seed, one sample per problem.

## Dec 2: the two new NELBO runs (hard set, g1.0 t1.0; both complete, 19:46 EST)

`-mv` = the least-variance time density; `-orow-mv` = that plus the endpoint coupled to the data at the row's own
time. Old = `d-hard_m-duo_a-sc-g1.0-t1.0` (same recipe as `-mv` but for the time density). ada_ce's e1p / e2p cells:
added 17:31 EST Dec 3 (RTX A6000 nodes).

| run | step | e1 | e1p | e2 | e2p |
|---|---|---:|---:|---:|---:|
| old | 10k | 0.0 | 11.5 | 0.0 | 26.3 |
| old | 20k | 0.0 | 4.0 | 0.0 | 13.8 |
| old | 30k | 0.0 | 1.3 | 0.0 | 4.5 |
| `-mv` | 5k | 12.3 | 16.5 | 29.0 | 30.0 |
| `-mv` | 10k | 1.4 | 17.7 | 2.9 | 30.6 |
| `-mv` | 20k | 0.0 | 19.9 | 0.0 | 27.5 |
| `-mv` | 30k | 0.0 | 12.8 | 0.0 | 17.6 |
| `-orow-mv` | 5k | 12.9 | 17.2 | 30.1 | 27.0 |
| `-orow-mv` | 10k | 6.6 | 18.2 | 10.0 | 29.6 |
| `-orow-mv` | 20k | 2.6 | 19.2 | 1.1 | 26.8 |
| `-orow-mv` | 30k | 3.0 | **20.4** | 1.0 | 25.8 |
| hard ctrl | 5k | 14.1 | 15.6 | 31.8 | 26.7 |
| hard ctrl | 10k | 14.7 | 16.5 | 32.6 | 27.8 |
| hard ctrl | 20k | 14.3 | 16.1 | 33.7 | 27.1 |
| hard ctrl | 30k | 15.5 | 17.3 | 33.4 | 25.9 |
| ada_ce g1.0 t1.0 | 5k | 13.3 | 15.0 | 34.0 | 29.0 |
| ada_ce g1.0 t1.0 | 10k | 15.5 | 12.7 | 36.6 | 24.0 |
| ada_ce g1.0 t1.0 | 20k | 16.3 | 5.2 | 33.4 | 9.6 |
| ada_ce g1.0 t1.0 | 30k | 11.0 | 3.4 | 18.9 | 5.8 |

- **Lower variance alone helps (P3 holds), and it delays the fall of g1.0 t1.0 by about 10k steps.** Same expected gradient
  as the old run. At 10k `-mv` is +4.3 +- 1.1 on e2p (p 1.5e-4) and +6.1 +- 1.0 on e1p (p 5e-9); at 20k +13.7 +- 1.2
  and +15.9 +- 1.1. The old run fell from 26.3 to 13.8 (e2p) and from 11.5 to 4.0 (e1p); `-mv` goes from 30.6 to 27.5
  (-3.1 +- 1.3, p 0.022) and from 17.7 to 19.9 (+2.3 +- 1.2, p 0.068). Its per-row loss std fell 14.5x at the first
  refit.
  - This goes against what EXPERIMENT.md expected ("a lower variance reaches that optimum sooner", the prompt-only
    optimum of g1.0): most of the old run's fall between 10k and 20k was the noise of its gradient.
  - **It still falls by 30k:** e2p 27.5 -> 17.6 (-9.9 +- 1.2), e1p 19.9 -> 12.8 (-7.1 +- 1.0); the old run is at 4.5
    and 1.3 there (+13.1 and +11.5 for `-mv`). ada_ce at g1.0 t1.0 falls the same way, 33.4 -> 18.9 (-14.6 +- 1.2):
    with every row a self-correction row from pure noise, neither loss holds to 30k. At 30k the two are level
    (`-mv` e1p 12.8 against ada_ce's e1 11.0, +1.8 +- 1.0; e2p 17.6 against its e2 18.9, -1.3 +- 1.2).
- **At T 1 the 20k checkpoint of `-mv` passes ctrl and ada_ce clearly.** e1p 19.9 against ctrl's e1 14.3
  (+5.7 +- 1.3, p 8e-6), ctrl's e1p 16.1 (+3.9 +- 1.2, p 0.002) and ada_ce's e1 16.3 (+3.6 +- 1.1, p 0.002).
- **At T 1e-3 it is further below them at 20k:** e2p 27.5 against ctrl's e2 33.7 (-6.2 +- 1.4) and ada_ce's 33.4
  (-5.9 +- 1.3); level with ctrl's e2p 27.1 (+0.4 +- 1.4). ada_ce's own lead over ctrl is gone at 20k (-0.3 +- 1.4).
- **At T 1 both new runs pass ctrl and ada_ce at 10k, by 2 to 3.5 points.** Each model under its own decode (the
  NELBO sc runs e1p, ctrl and ada_ce e1): `-orow-mv` 18.2 against ctrl 14.7 (+3.5 +- 1.1, p 0.0014) and ada_ce 15.5
  (+2.7 +- 1.2, p 0.038); `-mv` 17.7 against ctrl (+3.0 +- 1.1, p 0.012) and ada_ce (+2.1 +- 1.2, p 0.088).
  Against ctrl under the same decode (e1p 16.5) the lead is +1.7 +- 1.0 and +1.1 +- 1.2: not separable.
- **At T 1e-3 neither passes ctrl or ada_ce.** e2p against hard ctrl's e2 (32.6): `-mv` -2.0 +- 1.3 (p 0.14),
  `-orow-mv` -3.0 +- 1.2 (p 0.018); against ada_ce's 36.6: -7.0 +- 1.4 for `-orow-mv`. Decoder for decoder (e2p
  against ctrl's e2p 27.8) they lead by +2.8 +- 1.3 and +1.8 +- 1.0.
- **The two runs do not differ at 10k** (e2p -1.0 +- 1.3, e1p +0.5 +- 1.2). The coupled endpoint slows the fall of e2
  (10.0 against 2.9) and does not stop it.
- **Why the coupled run is close to ctrl** (measured on the release, `row_kinds.py`, job 450437; 512 hard-set rows):
  from the data bridge at the row's own time the model has 99.5 % of the body words right below t 0.5, 98 % at
  0.5-0.7, 92 % at 0.7-0.9 and 69 % above 0.9. Its rows are data rows with a wrong word on display at about 0.5 % of
  the positions. From pure noise (the old arms and ada_ce) the endpoint has 54 % of the body words right.
- ada_ce falls from 36.6 at 10k to 33.4 at 20k, as its deleted run did (33.7), and to 18.9 at 30k.
- `-orow-mv` at 20k follows `-mv`: e1p 19.2 (+4.9 +- 1.2 over ctrl's e1, p 8e-5; +3.1 +- 1.2 over ctrl's e1p), e2p
  26.8 (-6.9 +- 1.3 under ctrl's e2). hard ctrl is flat from 20k to 30k (e2 33.7 -> 33.4).
- **The coupled run does not fall at 30k (19:46 EST), the only g1.0 t1.0 run that holds.** e1p 17.2 / 18.2 / 19.2 /
  20.4 at 5k / 10k / 20k / 30k; `-mv` is at 12.8 and ada_ce's e1 at 11.0 there. At 30k against ctrl's e1 15.5:
  +4.9 +- 1.3 (p 1.5e-4); against ctrl's e1p 17.3: +3.1 +- 1.2 (p 0.015); against ada_ce's e1: +9.4 +- 1.2; against
  `-mv`'s e1p: +7.6 +- 1.2. 20k -> 30k: +1.2 +- 1.2.
  - Over its four checkpoints (`pooled.py`; test-set error only, one seed, one ctrl run): e1p - ctrl's e1
    **+4.1 +- 0.6** (each +3.1, +3.5, +4.9, +4.9), e1p - ctrl's e1p +2.4 +- 0.6 (each +1.6, +1.7, +3.1, +3.1),
    e1p - ada_ce's e1 +4.7 +- 0.7.
  - At T 1e-3 it stays where ctrl's posterior decode is: e2p 25.8 against ctrl's e2p 25.9 (-0.2 +- 1.3) and
    ctrl's e2 33.4 (-7.6 +- 1.4); +6.9 +- 1.3 over ada_ce's e2 18.9 and +8.2 +- 1.3 over `-mv`'s e2p.
  - So the data rows that the durable arms need (g0.9, tau < 1) can be replaced by coupling the draft to the
    data: the draft made from the row's own state is right at most positions, and the run keeps what it has.
  - **At its calibrated evidence weight (T 1e-3, weight set on training rows) it scores 36.5 / 37.6 / 34.4 at
    10k / 20k / 30k** against hard ctrl's e2 32.6 / 33.7 / 33.4 and ada_ce's 36.6 / 33.4 / 18.9 (21:00 EST; section
    "the weight of the displayed word's evidence" below).

## Dec 2: the context-only runs (design 4; both runs complete, all 32 evals, 11:29 EST Dec 3)

`training.self_correction_context=0.5` (EXPERIMENT.md "Added Dec 2 (2)"): half of a self-correction row's positions
display the draft and take no loss, the others display the data and take the NELBO. Hard set; evaluated with the
unchanged sampler (e1 / e2); e1p / e2p for reference (ada_ce's two: added 17:31 EST Dec 3, RTX A6000 nodes;
"Dec 3: verdict", bullet "ada_ce under the posterior decode").

| run | step | e1 | e1p | e2 | e2p |
|---|---|---:|---:|---:|---:|
| g1.0 t1.0 context | 5k | 14.1 | 17.1 | 33.5 | 28.1 |
| g0.9 t0.5 context | 5k | 14.7 | 16.3 | 33.5 | 27.5 |
| hard ctrl | 5k | 14.1 | 15.6 | 31.8 | 26.7 |
| ada_ce g1.0 t1.0 | 5k | 13.3 | 15.0 | 34.0 | 29.0 |
| g1.0 t1.0 `-mv` (plain NELBO rows) | 5k | 12.3 | 16.5 | 29.0 | 30.0 |
| g1.0 t1.0 context | 10k | 13.9 | 14.6 | **34.9** | 27.9 |
| g0.9 t0.5 context | 10k | 15.8 | 15.8 | **35.6** | 28.1 |
| hard ctrl | 10k | 14.7 | 16.5 | 32.6 | 27.8 |
| ada_ce g1.0 t1.0 | 10k | 15.5 | 12.7 | 36.6 | 24.0 |
| g1.0 t1.0 `-mv` (plain NELBO rows) | 10k | 1.4 | 17.7 | 2.9 | 30.6 |
| g1.0 t1.0 context | 20k | 11.6 | 10.2 | **35.6** | 23.4 |
| g0.9 t0.5 context | 20k | 15.3 | 13.7 | **36.2** | 27.1 |
| hard ctrl | 20k | 14.3 | 16.1 | 33.7 | 27.1 |
| ada_ce g1.0 t1.0 | 20k | 16.3 | 5.2 | 33.4 | 9.6 |
| g1.0 t1.0 `-mv` (plain NELBO rows) | 20k | 0.0 | 19.9 | 0.0 | 27.5 |
| g1.0 t1.0 context | 30k | 13.1 | 9.0 | 33.5 | 18.9 |
| g0.9 t0.5 context | 30k | 17.7 | 15.0 | 34.1 | 22.8 |
| hard ctrl | 30k | 15.5 | 17.3 | 33.4 | 25.9 |
| ada_ce g1.0 t1.0 | 30k | 11.0 | 3.4 | 18.9 | 5.8 |
| g1.0 t1.0 `-mv` (plain NELBO rows) | 30k | 0.0 | 12.8 | 0.0 | 17.6 |

- **5k, both runs:** e2 33.5 on the unchanged sampler: +1.7 +- 1.0 over ctrl (p 0.12 and 0.13), -0.5 +- 1.4 against
  ada_ce. Not separable from either; the evaluated weights are still 61 % the release at 5k. The two runs answer
  nearly the same problems (46 / 46 discordant), so they are one observation, not two. e1 is at ctrl's level
  (+0.0 and +0.6 +- 0.8).
- **10k, g1.0 t1.0 context (18:50 EST):** e2 34.9 on the unchanged sampler, where the plain NELBO rows are at 2.9.
  +2.3 +- 1.2 over ctrl (p 0.068, 141 / 111 discordant), -1.7 +- 1.4 against ada_ce (p 0.24). C1 holds at 10k.
  The registered guess "one of them passes ctrl by more than 1 SE at 10k or 20k" (about 2 in 5) came true; 36.6
  was not reached. e1 13.9 is at ctrl's level (-0.8 +- 1.0); e1p 14.6 is 2.0 +- 1.0 below ctrl's e1p.
- **10k, g0.9 t0.5 context (19:34 EST):** e2 35.6: +3.0 +- 1.2 over ctrl (p 0.017, 147 / 108 discordant),
  -1.1 +- 1.4 against ada_ce (p 0.49), +0.7 +- 1.0 against the other context run (99 / 90 discordant: at 10k the
  two runs are no longer one observation). e1 15.8: +1.1 +- 1.0 over ctrl, +0.2 +- 1.2 against ada_ce. C1 holds.
- **20k, g1.0 t1.0 context (02:24 EST Dec 3):** e2 35.6 (469 of 1,319) on the unchanged sampler, its highest so
  far (+0.7 +- 1.3 from its 10k). +1.8 +- 1.3 over hard ctrl (p 0.20, 146 / 170 discordant; both evals ran on an
  RTX A6000), +1.7 +- 1.4 over all-data ctrl (33.9), +2.1 +- 1.4 over ada_ce (p 0.15; +2.0 +- 1.4 against ada_ce's
  standard decode on an RTX A6000), 2.0 +- 1.4 below the coupled run at its calibrated weight (37.6; p 0.15).
  None of these is significant alone. C1 holds at 20k. Against the best cells of the baselines: +1.6 +- 1.4 over
  all-data ctrl's 34.0 (30k), -1.1 +- 1.4 against ada_ce's stored 36.6 (10k), -1.4 +- 1.4 against ada_ce's 37.0
  (10k, w 0.05).
  - **It loses at T 1:** e1 11.6: -2.7 +- 1.1 against hard ctrl (p 0.017), -4.7 +- 1.1 against ada_ce (p 4e-5),
    -4.1 +- 1.1 against all-data ctrl, and -2.4 +- 1.0 from its own 10k (p 0.027). e1p 10.2 and e2p 23.4 fall with
    it (14.6 and 27.9 at 10k; 5.9 +- 1.1 and 3.8 +- 1.2 below ctrl's). So between 10k and 20k this run got worse
    under every decode but the one it is evaluated with. The g0.9 t0.5 context run (data rows in the clean half of
    the times and in a tenth of the rows) does not fall at T 1 (next bullet), so the fall goes with having no data
    row. Why is not tested.
- **20k, g0.9 t0.5 context (03:02 EST Dec 3):** e2 36.2 (478 of 1,319) on the unchanged sampler, the highest e2 of
  a NELBO self-correction run on that sampler. +2.5 +- 1.4 over hard ctrl (p 0.073, 143 / 176 discordant),
  +2.4 +- 1.4 over all-data ctrl, +2.8 +- 1.4 over ada_ce (p 0.049; +2.7 +- 1.4 against ada_ce's standard decode on
  an RTX A6000), +0.7 +- 1.3 over the other context run and over its own 10k, 1.4 +- 1.4 below the coupled run at
  its calibrated weight (p 0.36). C1 holds. Against the best cells of the baselines: +2.3 +- 1.4 over all-data
  ctrl's 34.0 (30k; p 0.11), -0.4 +- 1.4 against ada_ce's stored 36.6 (10k), -0.8 +- 1.4 against ada_ce's 37.0
  (10k, w 0.05). The registered "one of them reaches ada_ce's 36.6" (about 1 in 6) has not happened.
  - **It holds at T 1:** e1 15.3: +1.1 +- 1.1 against hard ctrl, -1.0 +- 1.2 against ada_ce, -0.5 +- 1.2 from its
    own 10k, +3.7 +- 1.0 over the g1.0 t1.0 context run (p 0.0005). e2p 27.1 is ctrl's (27.1); e1p 13.7 is
    2.4 +- 1.2 below ctrl's (p 0.049).
  - Its evals ran on H100 NVL / H200 NVL nodes, hard ctrl's 20k e2 on an RTX A6000. Between GPU types an eval moves
    by about 0.5 with no direction (the evidence-weight section), which the paired SE covers.
- **30k, g1.0 t1.0 context (09:49 EST Dec 3; the run is complete):** e2 33.5 (442 of 1,319) on the unchanged
  sampler: back at ctrl's level. +0.2 +- 1.4 against hard ctrl (p 0.96, 168 / 170 discordant), -0.5 +- 1.4 against
  all-data ctrl (34.0), +14.6 +- 1.4 over ada_ce (18.9), 0.9 +- 1.4 below the coupled run at its calibrated weight
  (34.4; p 0.55), and 2.0 +- 1.3 below its own 20k (p 0.13). C1 holds at 30k. Its peak is 35.6 at 20k; no
  checkpoint reached ada_ce's 36.6. So the run does not collapse (the plain NELBO rows are at 0.0 here and ada_ce
  at 18.9), and it does not keep its lead: over the four checkpoints it is +1.5 +- 0.7 over ctrl (z 2.12), each
  +1.7 / +2.3 / +1.8 / +0.2.
  - **T 1 stays below ctrl:** e1 13.1: -2.4 +- 1.1 against hard ctrl (p 0.04), -2.7 +- 1.2 against all-data ctrl,
    +2.1 +- 1.0 over ada_ce (11.0), +1.5 +- 1.0 from its own 20k (p 0.15). Over 10k / 20k / 30k: -1.9 +- 0.7
    against hard ctrl. e1p 9.0 and e2p 18.9 are 8.3 +- 1.1 and 7.1 +- 1.3 below ctrl's; e2p fell 4.5 +- 1.2 from
    its 20k.
  - Its e2 ran on an RTX 6000 Ada, hard ctrl's 30k e2 on an RTX A6000 (the GPU-type note above applies).
- **30k, g0.9 t0.5 context (11:29 EST Dec 3; the run is complete):** e2 34.1 (450 of 1,319) on the unchanged
  sampler. +0.8 +- 1.4 against hard ctrl (p 0.63, 167 / 177 discordant), +0.2 +- 1.4 against all-data ctrl (34.0),
  +15.2 +- 1.3 over ada_ce (18.9), 0.3 +- 1.4 below the coupled run at its calibrated weight (34.4), +0.6 +- 1.3
  over the other context run, and 2.1 +- 1.3 below its own 20k (p 0.12). C1 holds at 30k. Its peak is 36.2 at
  20k. Like the other context run it neither collapses nor keeps its lead: over the four checkpoints it is
  +2.0 +- 0.7 over ctrl (z 2.85), each +1.7 / +3.0 / +2.5 / +0.8.
  - **At T 1 it is at its highest:** e1 17.7 (234): +2.2 +- 1.2 over hard ctrl (p 0.071), +1.9 +- 1.2 over all-data
    ctrl, +6.7 +- 1.1 over ada_ce (11.0), +2.4 +- 1.1 over its own 20k (p 0.033), +4.6 +- 1.1 over the g1.0 t1.0
    context run (p 4e-5), 2.7 +- 1.2 below the coupled run's e1p (20.4; p 0.035). Over the four checkpoints
    +1.2 +- 0.6 over hard ctrl (z 2.17; each +0.6 / +1.1 / +1.1 / +2.2). No criterion was registered for T 1.
  - e1p 15.0 and e2p 22.8 are 2.3 +- 1.2 and 3.1 +- 1.3 below ctrl's; e2p fell 4.3 +- 1.3 from its 20k.
  - Its e1 / e2 ran on a B200 node, hard ctrl's on an RTX A6000 (the GPU-type note above applies).
- **Pooled** (`pooled.py`: per problem the differences are averaged first; test-set error only, one training
  seed per run and ONE ctrl run in every pair; the pooling was chosen after the 5k results were seen), e2:

  | pairs | context - ctrl | context - ada_ce |
  |---|---:|---:|
  | g1.0 t1.0, 5k + 10k | +2.0 +- 0.8 | -1.1 +- 1.1 |
  | g0.9 t0.5, 5k + 10k | +2.3 +- 0.8 | -0.8 +- 1.1 |
  | both runs, 10k | **+2.6 +- 1.1** | -1.4 +- 1.3 |
  | both runs, 5k + 10k | +2.1 +- 0.8 | -1.0 +- 1.0 |
  | g1.0 t1.0, 10k + 20k | +2.0 +- 1.0 | +0.2 +- 1.1 |
  | g1.0 t1.0, 5k + 10k + 20k | **+1.9 +- 0.8** (z 2.55) | -0.1 +- 0.9 |
  | g0.9 t0.5, 10k + 20k | +2.7 +- 0.9 (z 2.95) | +0.9 +- 1.0 |
  | g0.9 t0.5, 5k + 10k + 20k | **+2.4 +- 0.7** (z 3.19) | +0.4 +- 0.9 |
  | both runs, 20k | +2.2 +- 1.2 | +2.5 +- 1.3 |
  | both runs, 10k + 20k | +2.4 +- 0.8 (z 2.83) | +0.5 +- 1.0 |
  | both runs, 5k + 10k + 20k | **+2.1 +- 0.7** (z 3.13) | +0.2 +- 0.9 |
  | g1.0 t1.0, 10k + 20k + 30k | +1.4 +- 0.8 (z 1.69) | +5.0 +- 0.9 |
  | g1.0 t1.0, 5k + 10k + 20k + 30k | **+1.5 +- 0.7** (z 2.12) | +3.6 +- 0.8 |
  | g0.9 t0.5, 10k + 20k + 30k | +2.1 +- 0.8 (z 2.49) | +5.7 +- 0.8 |
  | g0.9 t0.5, 5k + 10k + 20k + 30k | **+2.0 +- 0.7** (z 2.85) | +4.1 +- 0.8 |
  | both runs, 30k | +0.5 +- 1.2 | +14.9 +- 1.2 |
  | both runs, 10k + 20k + 30k | +1.7 +- 0.8 (z 2.31) | +5.3 +- 0.8 |
  | both runs, 5k + 10k + 20k + 30k | **+1.7 +- 0.6** (z 2.72) | +3.9 +- 0.7 |

  ada_ce - ctrl over 5k + 10k: +3.1 +- 1.1. e1, both runs, 5k + 10k: context - ctrl +0.2 +- 0.6 (no gain at T 1).
  g1.0 t1.0 context over 5k + 10k + 20k: against all-data ctrl +1.8 +- 0.8 (e2); e1 -1.1 +- 0.6 against hard ctrl,
  -1.8 +- 0.7 against ada_ce. The coupled run at its calibrated weight minus g1.0 t1.0 context (e2): -0.2 / +1.7 /
  +2.0 at 5k / 10k / 20k, +1.2 +- 0.8 over the three (z 1.54), +1.9 +- 1.0 over 10k + 20k: the two designs are
  not separated. Minus g0.9 t0.5 context: -0.2 / +1.0 / +1.4, +0.7 +- 0.8 over the three, +1.2 +- 1.0 over
  10k + 20k. Minus both context runs: +1.7 +- 1.2 at 20k, +1.5 +- 0.9 over 10k + 20k (z 1.73). g0.9 t0.5
  context: against all-data ctrl over 10k + 20k +2.6 +- 1.0 (e2); e1 over 5k + 10k + 20k +0.9 +- 0.6 against hard
  ctrl, +0.2 +- 0.7 against ada_ce.
  g1.0 t1.0 context over its four checkpoints: against all-data ctrl +1.3 +- 0.8 (e2); e1 -1.5 +- 0.6 against hard
  ctrl (z -2.57), -0.9 +- 0.6 against ada_ce, -2.1 +- 0.7 against all-data ctrl. The coupled run at its calibrated
  weight minus g1.0 t1.0 context (e2): +0.9 at 30k, +1.1 +- 0.7 over the four (z 1.59), +1.5 +- 0.8 over
  10k + 20k + 30k (z 1.87): still not separated. At T 1 the coupled run's e1p minus this run's e1: +5.6 +- 0.6
  over the four (each +3.1 / +4.2 / +7.6 / +7.3).
  g0.9 t0.5 context over its four checkpoints: against all-data ctrl +1.7 +- 0.8 (e2; z 2.17); e1 +1.2 +- 0.6
  against hard ctrl, +1.8 +- 0.6 against ada_ce, +0.6 +- 0.7 against all-data ctrl. Both runs over the four:
  against all-data ctrl +1.5 +- 0.7 (e2; z 2.01); e1 -0.1 +- 0.5 against hard ctrl. The coupled run at its
  calibrated weight minus g0.9 t0.5 context (e2): +0.3 at 30k, +0.6 +- 0.7 over the four; minus both context runs:
  +0.6 +- 1.2 at 30k, +0.9 +- 0.6 over the four (z 1.36), +1.2 +- 0.7 over 10k + 20k + 30k (z 1.63): the designs
  are not separated at T 1e-3. At T 1 the coupled run's e1p minus g0.9 t0.5 context's e1: +2.9 +- 0.6 over the
  four (z 4.69). g0.9 t0.5 context minus g1.0 t1.0 context over the four: e2 +0.5 +- 0.6, e1 +2.7 +- 0.5 (z 5.46;
  each +0.6 / +1.8 / +3.7 / +4.6).
- **C2 holds at 30k:** e2p is 14.6 +- 1.3 (g1.0 t1.0) and 11.3 +- 1.2 (g0.9 t0.5) below e2.
- **C2 holds at 20k:** e2p is 12.2 +- 1.2 (g1.0 t1.0) and 9.1 +- 1.2 (g0.9 t0.5) below e2.
- **C2 holds at 10k:** e2p is 7.0 +- 1.2 (g1.0 t1.0) and 7.4 +- 1.2 (g0.9 t0.5) below e2 (p 1e-8, 7e-10).
- **C2 holds at 5k:** e2p is 5.5 +- 1.1 and 6.0 +- 1.2 below e2 (p 3e-6, 5e-7), as for ctrl (5.1). The plain rows
  had already turned this around at 5k (`-mv`: e2p above e2).
- g0.9 t0.5 context was preempted at 4.8k and then hung at start-up on a partial-NVLink node (EXPERIMENT.md); it
  resumed at 14:00 EST.
- **C3 holds for the whole g1.0 t1.0 context run (wandb, 08:25 EST Dec 3):** after step 500 the spread never
  exceeds 0.39 (20k to 30k: 0.26, max 0.34). g0.9 t0.5 context, whole run (10:40 EST): at most 0.45 (20k to 30k:
  0.29, max 0.41).
- **C3 holds through 21.9k / 19.9k (wandb, 02:30 EST Dec 3):** from 10k on 0.27-0.29 (max 0.39) for g1.0 t1.0
  context and 0.33 (max 0.42) for g0.9 t0.5 context; no logged step at or above 10.
- **C3 holds through 9.9k (wandb `trainer/loss_std`, 17:40 EST):** after step 500 the spread of the
  per-sequence loss within an optimizer step is 0.29-0.33 (max 0.38) for g1.0 t1.0 context and 0.35-0.39
  (max 0.45) for g0.9 t0.5 context. Hard ctrl: 0.19-0.22. `-mv` (plain NELBO rows with the least-variance time
  density): 2.9-4.0 over the same steps, 65 before step 500. So the context-only loss is about 10 times quieter
  than the quietest plain-row loss and 1.5 to 2 times ctrl's. Registered bound: below 10.
- **How much of the g0.9 t0.5 run's lower spread is the context mask (post hoc, 15:52 EST Dec 3;
  `row_kinds.py --tau 0.5 --gamma 0.9`, job 528642, `logs/analysis/row_spread_528642.log`; 512 hard-set training
  rows, EMA weights):** std of the per-row NELBO over a batch drawn as the run draws it (0.9 self-correction rows at
  t 0.5 to 1, 0.1 data rows at every t). Plain rows are those of the old `sc-g0.9-t0.5` run (same g and t, no mask).

  | weights | plain rows | context-only rows |
  |---|---:|---:|
  | release (step 0), both row kinds | 2.79 | 0.85 |
  | each run's own 10k | 1.90 | 0.44 |
  | each run's own 30k | 0.46 | 0.31 |

  - The mask lowers the spread 3.3x at the start and 4.3x at 10k. The 82x of EXPERIMENT.md's table is over every
    time: there a plain row's spread is 278, and tau 0.5 alone brings it to 2.7 (the clean times hold the largest
    terms).
  - Check of the measure: the context run's 30k value (0.31) against its logged 0.29 over 20k to 30k; the release's
    data rows (0.22) against hard ctrl's logged 0.22. The every-time table of Dec 2 comes out unchanged.
  - By 30k the plain run is nearly as quiet because it has fitted the displayed draft words: its plain-row loss falls
    3.24 -> 1.96 -> 0.48 (release, 10k, 30k). That fit is what takes the standard decode away (e2 29.5 / 8.6 / 2.6
    at 10k / 20k / 30k). The context run never fits them: its loss on plain rows stays 3.20 at 10k and 2.25 at 30k,
    and its e2 is 35.6 / 36.2 / 34.1.
  - Reading: at these times the variance is not what failed the plain run. Under one decoder (e2p) it is at ctrl's
    level or above (28.9 / 29.2 / 26.6 against 27.8 / 27.1 / 25.9). The mask matters for what x_theta learns; the
    lower variance is the smaller part.
  - Limits: one draw of 512 rows per cell; EMA weights in eval mode, where the trainer logs the raw weights in train
    mode.
- **K1 holds (EXPERIMENT.md "Added Dec 2 (3)"; `evidence_share.py`, job 492012, hard-set training rows):** both
  context-only 10k checkpoints keep a right displayed word under the standard decode at 98.6 % of the clean body
  positions, the release's own rate (98.6 %), in every time bin within 1.4 points (0.9-1.0: 76.3 / 77.0 against
  77.7); log x_theta of the displayed right word moved by 0.00 nats on average; w\* 0.00. The plain NELBO arms
  are at 89.7-97.1 % at 10k and the coupled run at 83 % at 20k / 30k. So the trained models do what the design
  says: x_theta stays the prediction from the rest of the state, and e2 is their decode. (ctrl 30k: 99.1 %.)
- **Registered outcome (EXPERIMENT.md "Added Dec 2 (2)"):** C1, C2 and C3 hold at every checkpoint of both runs.
  The guess "one of them passes ctrl by more than one paired SE at 10k or 20k" (about 2 in 5) came true for both
  runs at both steps. The guess "one reaches ada_ce's 36.6" (about 1 in 6) did not: the best cell is 36.2.

## Dec 2: the weight of the displayed word's evidence (decode only; 81 evals and 5 controls, 00:40 EST Dec 3)

`sampler.posterior_evidence` = w: at T 1e-3 every step moves toward the argmax of
log x_theta + w log(b / a) [word on display]. w 0 is the standard decode (e2), w 1 the posterior decode (e2p).
EXPERIMENT.md "Added Dec 2 (2)" registered the question without a prediction. Hard set, 180 steps:

| checkpoint | w 0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.8 | 0.9 | w 1 | 1.1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ctrl 10k (also 33.3 / 32.3 at 0.05 / 0.1) | 32.6 | 31.8 | | 31.2 | | | | | 27.8 | |
| g0.9 t0.5 10k | 29.5 | | | **37.9** | | 34.3 | 31.2 | | 28.9 | |
| g0.9 t0.5 20k | 8.6 | | | 34.9 | | **35.3** | 31.8 | | 29.2 | |
| g0.9 t0.5 30k | 2.6 | | | 29.9 | | **32.4** | 30.1 | | 26.6 | |
| g0.9 t0.8 10k | 27.1 | | | **35.6** | | 33.2 | 30.8 | | 28.8 | |
| g0.9 t0.8 20k | 5.4 | | | **35.7** | | 34.1 | 32.3 | | 29.9 | |
| g0.9 t0.8 30k | 1.0 | | | 29.9 | | **33.7** | 31.2 | | 27.5 | |
| g1.0 t0.5 10k | 16.1 | 33.7 | 35.6 | 37.3 | **37.4** | 36.0 | 34.4 | 32.9 | 31.1 | 30.3 |
| g1.0 t0.5 20k | 0.0 | | | 7.5 | | 26.5 | **33.4** | | 24.7 | |
| g1.0 t0.8 10k | 8.5 | | | 35.6 | | **36.0** | 34.0 | | 30.5 | |
| g1.0 t1.0 `-mv` 10k | 2.9 | 21.6 | 28.4 | 31.5 | 33.7 | **34.6** | 32.7 | 31.6 | 30.6 | 28.7 |
| g1.0 t1.0 `-mv` 20k | 0.0 | | | 0.8 | | 6.4 | 19.1 | | **27.5** | |
| g1.0 t1.0 `-orow-mv` 10k | 10.0 | 31.1 | **37.1** | 36.5 | 35.7 | 34.0 | 31.7 | 30.6 | 29.6 | 28.8 |
| g1.0 t1.0 `-orow-mv` 20k | 1.1 | | | 33.5 | | **37.6** | 29.7 | | 26.8 | |
| g1.0 t1.0 `-orow-mv` 30k | 1.0 | | | 28.1 | | **34.4** | 31.6 | | 25.8 | |

References on the unchanged sampler (e2): hard ctrl 32.6 / 33.7 / 33.4 at 10k / 20k / 30k; ada_ce g1.0 t1.0
36.6 / 33.4 / 18.9.

- **Every NELBO sc checkpoint has one best weight, and it is not 0 or 1 except where training went furthest.** Each
  row rises to a single peak and falls: the peak is at 0.3 to 0.6 at 10k, at 0.4 to 0.8 at 20k for the arms with
  schedule sampling, and at 1 for g1.0 t1.0 `-mv` at 20k. The coupled run (`-orow-mv`) peaks at 0.6 at 20k and at
  30k. From w 1 to the peak the gain is 4 to 11 points.
- **With the weight chosen on a held-out half of the test set (`w_select.py`, 4,000 halves), the NELBO sc arms pass
  ctrl at 10k and are level with ada_ce.** Held-out accuracy, difference to hard ctrl of the same step (its own
  weight chosen the same way; paired SE 1.3 to 1.4), difference to ada_ce g1.0 t1.0's e2 of the same step:

  | checkpoint | held-out | vs ctrl | vs ada_ce |
  |---|---:|---:|---:|
  | g0.9 t0.5 10k | 37.9 | +5.2 | +1.3 |
  | g1.0 t0.5 10k | 36.7 | +4.1 | +0.1 |
  | g1.0 t1.0 `-orow-mv` 10k | 36.4 | +3.7 | -0.2 |
  | g0.9 t0.8 10k | 35.5 | +2.8 | -1.1 |
  | g1.0 t0.8 10k | 35.4 | +2.7 | -1.2 |
  | g1.0 t1.0 `-mv` 10k | 34.1 | +1.4 | -2.5 |
  | g0.9 t0.8 20k | 35.5 | +1.7 | +2.0 |
  | g0.9 t0.5 20k | 34.7 | +1.0 | +1.3 |
  | g1.0 t0.5 20k | 33.4 | -0.3 | 0.0 |
  | g1.0 t1.0 `-mv` 20k | 27.5 | -6.2 | -5.9 |
  | g1.0 t1.0 `-orow-mv` 20k | 37.6 | +3.9 | +4.2 |
  | g0.9 t0.8 30k | 33.6 | +0.2 | +14.7 |
  | g0.9 t0.5 30k | 32.3 | -1.1 | +13.4 |
  | g1.0 t1.0 `-orow-mv` 30k | 34.3 | +1.0 | +15.5 |

  - Choosing on a half costs 0 to 0.7 points against the full-test best: the peaks are wide.
  - At the full-test best weight, paired: g0.9 t0.5 10k 37.9 against ctrl 32.6 +5.3 +- 1.4 (p 1.4e-4) and ada_ce
    36.6 +1.3 +- 1.3; g1.0 t0.5 10k +4.8 +- 1.4 (p 6e-4) and +0.8 +- 1.4; `-orow-mv` 10k +4.5 +- 1.3 (p 8e-4) and
    +0.5 +- 1.4; g0.9 t0.8 20k against ctrl 33.7 +2.0 +- 1.4 and ada_ce 33.4 +2.3 +- 1.3; g0.9 t0.8 30k against
    hard ctrl 33.4 +0.3 +- 1.4 and ada_ce 18.9 +14.8 +- 1.3; g0.9 t0.5 30k against hard ctrl -1.0 +- 1.4.
  - The 30k rows' "vs ctrl" is the held-out accuracy minus hard ctrl's e2 (33.4; its evals came after the table).
- **So at T 1e-3: above ctrl at 10k (by 3 to 5 points for four arms); at 20k the coupled run leads by 3.9 (the
  g0.9 arms by 1 to 2, inside the noise); level at 30k. Level with ada_ce at 10k, ahead of it at 20k (the coupled
  run by 4.2, the g0.9 arms by 1 to 2) and far ahead at 30k, where ada_ce has fallen.** The arms that hold to 30k
  are the ones with data rows (g0.9) and the coupled run, whose draft is right at most positions.
- **ctrl has nothing to gain from the weight:** flat from w 0 to 0.1 (+0.7 +- 0.8 at 0.05), then down.
- **ada_ce has nothing to gain from it either, and loses much from 20k on** (EXPERIMENT.md "Added Dec 2 (4)";
  00:40 EST Dec 3). ada_ce g1.0 t1.0 decoded from the ctx code copy on its own adaptive schedule; every cell on an
  RTX A6000, w 0 = the standard decode on that GPU type (the stored e2 at 30k, a control at 5k / 10k / 20k):

  | ada_ce g1.0 t1.0 | w 0 | 0.05 | 0.2 | 0.25 | 0.3 | 0.4 | w 1 (e2p) | calibrated w* |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|
  | 5k | **34.5** | 33.5 | | | | | 29.0 | 0.05 |
  | 10k | 35.7 | **37.0** | 36.2 | | | 32.2 | 24.0 | 0.05 |
  | 20k | **33.5** | | 25.4 | | 22.0 | 19.6 | 9.6 | 0.30 |
  | 30k | **18.9** | | 14.6 | 13.5 | | 11.0 | 5.8 | 0.25 |

  - Paired against w 0: 5k -1.0 +- 0.8; 10k +1.3 +- 0.8 (p 0.11), +0.5 +- 1.1, -3.5 +- 1.1 (p 0.002); 20k
    -8.1 +- 1.0, -11.5 +- 1.0, -13.9 +- 1.1; 30k -4.3 +- 0.7, -5.4 +- 0.7, -7.9 +- 0.8.
  - w 1 (e2p; added 17:31 EST Dec 3, user question, EXPERIMENT.md "Added Dec 3"): -5.5 +- 1.1 / -11.7 +- 1.1 /
    -23.9 +- 1.2 / -13.1 +- 0.9 at 5k / 10k / 20k / 30k. From w 0.2 on the accuracy falls as the weight grows
    (10k / 20k / 30k). At T 1 (e1p): "Dec 3: verdict", bullet "ada_ce under the posterior decode".
  - **The calibration rule does not carry over to ada_ce.** It gives 0.30 and 0.25 at 20k and 30k, and there
    ada_ce scores 11.5 and 5.4 below its standard decode. ada_ce's best decode is the standard one at 5k, 20k
    and 30k, and w 0.05 at 10k (not significant).
  - Reading (not tested): the rule assumes that a model keeps fewer right displayed words because the NELBO
    divided their odds by b / a. ada_ce is trained with the CE on rows whose display is a draft with 46 % of its
    words wrong; its lower kept share from 20k on is what the model learned about the display, and the weight
    makes it keep the wrong words of its own samples.
- **The weight can be set from training rows, with no test data, where the rule gives 0.55 or less; it fails where
  the rule gives more than 1** (`evidence_share.py`; EXPERIMENT.md "Calibrating the weight"): w* = the smallest
  weight at which the model keeps a right displayed word on training rows as often as the release does under the
  standard decode. w* is 0 for ctrl. Accuracy at w* against the row's best swept weight (12 by 15:00 EST, the
  coupled run's 20k / 30k at 21:00 EST):

  | checkpoint | w* | at w* | best swept |
  |---|---:|---:|---:|
  | g1.0 t0.5 10k | 0.45 | 38.0 | 37.4 |
  | g0.9 t0.8 10k | 0.2 | 37.6 | 35.6 |
  | g0.9 t0.5 10k | 0.2 | 37.0 | 37.9 |
  | g1.0 t1.0 `-orow-mv` 10k | 0.4 | 36.5 | 37.1 |
  | g1.0 t0.8 10k | 0.5 | 35.3 | 36.0 |
  | g1.0 t1.0 `-mv` 10k | 0.5 | 33.7 | 34.6 |
  | g0.9 t0.8 20k | 0.4 | 35.7 | 35.7 |
  | g0.9 t0.5 20k | 0.4 | 34.9 | 35.3 |
  | g1.0 t0.5 20k | 1.05 | 23.7 | 33.4 |
  | g1.0 t1.0 `-mv` 20k | 1.25 | 20.2 | 27.5 |
  | g0.9 t0.8 30k | 0.5 | 33.6 | 33.7 |
  | g0.9 t0.5 30k | 0.55 | 31.4 | 32.4 |
  | g1.0 t1.0 `-orow-mv` 20k | 0.6 | 37.6 | 37.6 |
  | g1.0 t1.0 `-orow-mv` 30k | 0.6 | 34.4 | 34.4 |
  | g1.0 t1.0 `-orow-mv` 5k | 0.2 | 33.4 | not swept |

  - The registered prediction (every checkpoint within 1.5 points of its best swept weight) holds for the ten with
    w* <= 0.55 (within 1.0; g0.9 t0.8 10k is 2.0 above, its sweep had not gone below 0.4) and fails for the two g1.0
    checkpoints at 20k, where the rule asks for more than the posterior holds (w* > 1) and lands 7 to 10 points
    under the best. The coupled run's 20k and 30k (EXPERIMENT.md "Added Dec 2 (3)", K2): the rule gives 0.60 at
    both, above the 0.55 registered, and 0.6 is the best of the three weights swept there (0.4 / 0.6 / 0.8).
  - **At the calibrated weight, with nothing chosen on the test set** (paired, against the unchanged sampler's e2
    of the same step):

    | checkpoint | at w* | vs hard ctrl | vs ada_ce g1.0 t1.0 |
    |---|---:|---:|---:|
    | g1.0 t0.5 10k | 38.0 | +5.4 +- 1.4 (p 1.5e-4) | +1.4 +- 1.5 |
    | g0.9 t0.8 10k | 37.6 | +5.0 +- 1.3 (p 1.9e-4) | +1.0 +- 1.4 |
    | g0.9 t0.5 10k | 37.0 | +4.4 +- 1.4 (p 0.0017) | +0.4 +- 1.3 |
    | g0.9 t0.8 20k | 35.7 | +2.0 +- 1.4 | +2.3 +- 1.3 |
    | g0.9 t0.5 20k | 34.9 | +1.1 +- 1.4 | |
    | g0.9 t0.8 30k | 33.6 | +0.2 +- 1.5 | +14.7 +- 1.3 |
    | g0.9 t0.5 30k | 31.4 | -2.0 +- 1.4 | |
    | g1.0 t1.0 `-orow-mv` 5k | 33.4 | +1.5 +- 1.1 | -0.7 +- 1.3 |
    | g1.0 t1.0 `-orow-mv` 10k | 36.5 | +3.9 +- 1.2 (p 0.0013) | -0.1 +- 1.4 |
    | g1.0 t1.0 `-orow-mv` 20k | **37.6** | +3.9 +- 1.4 (p 0.0056) | +4.2 +- 1.4 (p 0.0028) |
    | g1.0 t1.0 `-orow-mv` 30k | 34.4 | +1.1 +- 1.4 | +15.5 +- 1.4 |

  - **The coupled run (`-orow-mv`, g1.0 t1.0) is the only arm above ctrl at 10k and at 20k and not below it at
    30k.** Over 10k / 20k / 30k (`pooled.py`; test-set error only, one seed per run): +3.0 +- 0.8 against hard
    ctrl (each +3.9, +3.9, +1.1), +2.7 +- 0.9 against the all-data ctrl (32.7 / 33.9 / 34.0), +6.5 +- 0.9 against
    ada_ce (each -0.1, +4.2, +15.5).
    - **Against ada_ce at its best decode** (the best cell of the table above at each step, chosen on the test
      set in ada_ce's favour): -1.1 +- 1.3 at 5k, -0.5 +- 1.3 at 10k, +4.1 +- 1.4 at 20k (p 0.0037),
      +15.5 +- 1.4 at 30k; over 10k / 20k / 30k +6.4 +- 0.9. Under the registered rule (ada_ce at its own w*)
      the differences at 20k and 30k are +15.6 and +20.9, which is the rule failing for ada_ce, not a result.
      So the lead over ada_ce at 20k and 30k does not come from giving one arm a tuned decode.
    - Best checkpoint against best checkpoint: 37.6 (20k) against ada_ce's 36.6 (10k) is +1.0 +- 1.4, no
      difference (against ada_ce 10k at w 0.05, 37.0: +0.6 +- 1.4); against the all-data ctrl's 34.0 (30k)
      +3.6 +- 1.3 (p 0.008).
    - Against the g0.9 t0.8 arm at its own w*: +1.9 +- 1.4 at 20k, +0.8 +- 1.4 at 30k.
    - The 20k eval ran twice on one node by mistake and returned 496 of 1,319 both times.
    - 5k (23:05 EST): 33.4 at w* 0.2 against ctrl's e2 31.8 and ada_ce's 34.0. ctrl's own w* at 5k is 0.05 (its
      kept share is below the release's by less than the rounding); there it scores 30.9, so under the rule
      "every arm at its own w*" the lead is +2.4 +- 1.1 (p 0.026). On one GPU type (RTX A6000) ctrl's standard
      decode scores 31.5 and its w 0.05 costs 0.5 +- 0.7; against that standard decode the coupled run leads by
      +1.9 +- 1.1 (p 0.085). Over 5k / 10k / 20k / 30k against hard ctrl's e2: +2.6 +- 0.7.
- **An eval is reproducible on one GPU type only** (EXPERIMENT.md "Added Dec 2 (4)", control A0). ada_ce 10k,
  standard decode, T 1e-3: 483 of 1,319 on an RTX 6000 Ada (the stored e2), 471 on an RTX A6000 from the ada code
  copy and from the ctx copy, on two nodes, identical problem by problem. Between the two GPU types 248 responses
  and 40 right / wrong outcomes change. The evals in this file ran on B200, H200, RTX A6000 and RTX 6000 Ada
  nodes. The paired SE over problems counts this as sampling noise, so the tests above stand; a gap of about a
  point between two single evals is inside it. Four pairs of one eval on two GPU types: ada_ce 5k / 10k / 20k,
  RTX 6000 Ada to RTX A6000, +0.5 / -0.9 / +0.1 (28 / 40 / 47 outcomes change); ctrl 5k, B200 to RTX A6000,
  -0.4 (29 outcomes). No direction.

- Caveats: one seed; one sample per problem; the weighted posterior decode is not the released sampler (with it
  unchanged, w 0, these checkpoints score 0 to 30); ctrl is not helped by any weight tried. ada_ce is not
  helped either (table above), so the comparisons with ada_ce no longer set a tuned decode against an untuned
  one. The calibration rule holds for the NELBO runs where it gives 0.6 or less and fails for ada_ce: it is a rule
  for models trained with the NELBO on self-correction rows, not a general one.

Every 180-step cell of the 58 new runs has an eval (58 runs x 3 checkpoints x 2 samplers). This analysis uses all of
them. The reused runs' cells come from the earlier experiment; its DUO gamma 1 tau 1 arm has no 30k eval.

- GCP, Nov 25 01:30 to Nov 26 ~20:15 EST: most of the pass@5 pool (desa sampled the last 16 chunks of each method),
  50 of the 58 runs to 30k steps, and the evals of most of their checkpoints. Then GCP's credit ran out, which stopped
  every GCP job and closed the bucket.
- Unicorn, from Nov 26 (user: "use desa and ch2263"), d-hard first, 180 sampling steps only:
  - The other 8 runs resumed from their newest step checkpoint. The steps that GCP trained past that checkpoint were
    lost and were trained again.
    - The 5 S-FLM d-hard runs: ctrl on 2 of ch2263's A100s; g1.0 t0.5, g1.0 t0.8, g0.5 t0.2 and g0.1 t0.8 on idle
      GPUs of the shared `gpu` partition.
    - DUO d-all g0.9 t0.2: on ch2263 from 11k (`ch2263.py`). It reached 30k at 02:19 EST Nov 28.
    - DUO d-hard g0.1 t0.5 and g0.1 t0.8: on the `gpu` partition from ~10k (`desa.py`). They reached 30k at 02:45 and
      03:55 EST Nov 28.
  - The evals of the checkpoints that GCP left: 72 on ch2263 between 23:00 EST Nov 26 and 08:00 EST Nov 27. The last
    eval of the grid finished at 04:28 EST Nov 28.
- Added Nov 28 (user): 2 DUO d-hard runs with `algo.loss_type=ada_ce` (the plain CE on the adaptive log-linear
  schedule), at g1.0 t1.0 and g0.9 t0.2. The design is in EXPERIMENT.md "Added Nov 28". These runs are not part of
  the grid above; their rows are `hard ada_ce` in the tables below.
  - Complete with a third run (below): the last of their 18 evals finished at 20:57 EST Nov 28.
  - g1.0 t1.0 trained on 2 of ch2263's A100s from 02:31 EST (~0.45 steps/s) and reached 30k at 20:07 EST Nov 28.
  - g0.9 t0.2 trained on the `gpu` partition from 03:44 EST and reached 30k at 18:47 EST Nov 28.
    - It was preempted at 14:41 EST and resumed at 14:45 from `last.ckpt` at epoch 180 (~17.6k steps; ~300 steps
      lost). The adaptive schedule's state is saved in the checkpoint and restored on resume.
  - The adaptive schedule refits in both runs, but neither fit gets a clean signal. Checked in the g1.0 t1.0
    checkpoint at step 2,512 and the g0.9 t0.2 one at step 2,000: `has_schedule` True, 120 and 76 refits (refit
    steps x 4 accumulation micro-batches), alpha monotone from 1 to 0.001.
    - g1.0 t1.0 (every row a self-correction row): the recorded loss is flat over the clock (0.76-0.80 in every
      decile). The remap follows dL/dt, which is then mostly fit noise. The learned alpha is 0.46 / 0.12 at half /
      three quarters of the clock, against 0.50 / 0.25 for log-linear.
    - g0.9 t0.2: the self-correction rows sit at clock [0.8, 1] and score ~7x the loss of the data rows at the same
      alpha (0.82 against 0.11 near alpha 0.22). The fit reads that jump at clock 0.8 as a noise-level effect and
      maps 65 % of the clock (0.25-0.9) to alpha 0.27-0.20. So 65 % of the data rows train, and 117 of the 180
      sampling steps run, at nearly one noise level. This follows from my choice (1) in EXPERIMENT.md "Added
      Nov 28": the schedule records every row.
  - So a third run was added (user, ~10:00 EST: run both): g0.9 t0.2 with the schedule fit on the data rows only
    (`-fitdata`, EXPERIMENT.md "Third run"). The user chose no ada_ce ctrl arm.
    - It trained on 2 H200 NVL of the `gpu` partition from 10:23 EST and reached 30k at 20:25 EST Nov 28.
    - Its step-2,000 checkpoint shows that the fix works. The buffer holds the data rows only, with times uniform
      over the clock (2,529-2,584 per decile). The recorded loss rises smoothly with t (0.011 to 0.809). The learned
      alpha is 0.65 / 0.37 / 0.18 / 0.10 / 0.03 at 0.1 / 0.25 / 0.5 / 0.75 / 0.9 of the clock, so its
      self-correction rows (clock [0.8, 1]) sit at alpha below ~0.1.
  - 10k results (paired difference +- SE, exact McNemar p; `paired.py`):

    | run, 10k | e2 | minus hard ctrl (32.1) | e1 | minus hard ctrl (15.1) |
    |---|---:|---:|---:|---:|
    | ada_ce g1.0 t1.0 | 36.0 | +3.9 +- 1.4 (p 0.007) | 13.8 | -1.3 +- 1.2 (p 0.3) |
    | ada_ce g0.9 t0.2 | 32.8 | +0.7 +- 1.3 (p 0.64) | 16.2 | +1.1 +- 1.2 (p 0.36) |
    | ada_ce g0.9 t0.2 fitdata | 31.2 | -0.9 +- 1.4 (p 0.55) | 15.8 | +0.7 +- 1.2 (p 0.62) |

    - At the same arm, ada_ce against the NELBO: g1.0 t1.0 is 36.0 against 0.0 (the NELBO arm has collapsed by 10k),
      g0.9 t0.2 is +3.0 +- 1.3 (p 0.03, e2) / +1.1 +- 1.1 (p 0.33, e1), and g0.9 t0.2 fitdata is +1.4 +- 1.4
      (p 0.34, e2) / +0.7 +- 1.1 (p 0.58, e1).
    - Without an ada_ce ctrl, the gain over hard ctrl does not separate the loss change from the sc rows.
    - The g0.9 t0.2 run trains on the degenerate schedule above.
    - At 10k the schedule fix changes no accuracy that this test can see: fitdata minus g0.9 t0.2 is -1.6 +- 1.3
      (p 0.25, e2) / -0.5 +- 1.2 (p 0.76, e1).
    - g1.0 t1.0 stays the best ada_ce run at e2: +4.8 +- 1.3 over fitdata (p 0.0005). At e1, fitdata is +2.0 +- 1.1
      over it (p 0.09).
  - 20k results:

    | run, 20k | e2 | minus hard ctrl (32.6) | e1 | minus hard ctrl (14.3) |
    |---|---:|---:|---:|---:|
    | ada_ce g1.0 t1.0 | 33.7 | +1.1 +- 1.4 (p 0.46) | 15.4 | +1.1 +- 1.2 (p 0.4) |
    | ada_ce g0.9 t0.2 | 11.3 | -21.3 +- 1.3 (p 6e-53) | 6.6 | -7.7 +- 1.1 (p 7e-13) |
    | ada_ce g0.9 t0.2 fitdata | 22.5 | -10.1 +- 1.4 (p 3e-13) | 13.6 | -0.8 +- 1.1 (p 0.55) |

    - ada_ce g1.0 t1.0 does not collapse: its NELBO arm is 0.0 / 0.0 at 20k. From 10k to 20k it moves -2.3 +- 1.4
      (p 0.1, e2) / +1.6 +- 1.1 (p 0.18, e1).
    - Its 10k e2 gain over hard ctrl (+3.9) has shrunk to a tie at 20k.
    - ada_ce g0.9 t0.2 falls from 10k to 20k: -21.5 +- 1.3 (e2) / -9.6 +- 1.1 (e1). It ends below its NELBO arm
      (19.6 / 13.3 at 20k; -8.3 +- 1.2 / -6.7 +- 1.0).
      - Not the resume at ~17.6k: the train loss falls smoothly through it (0.37 at 17k-18k, 0.35 at 19k, 0.33 at
        20k), on the same curve as fitdata's (wandb history).
      - Not a schedule that got worse: of the 181 points of the 180-step sampling grid, 105 sit at alpha 0.2-0.3 at
        10k and 88 at 20k.
      - The outputs keep the program shape (`def` in 100 %, `return` in 89 %), but their tokens break, e.g.
        `white_white = blue_. / 2` and `result = se se + + + + + se se` on problems it solved at 10k.
    - The schedule accounts for part of that fall. fitdata (the same rows, with the schedule fit on the data rows
      only) is +11.2 +- 1.2 (e2) / +7.0 +- 1.0 (e1) over g0.9 t0.2 at 20k (p < 1e-12 both).
    - fitdata still falls at e2: -8.7 +- 1.3 from 10k to 20k (e1: -2.2 +- 1.1, p 0.06).
      - That is about its NELBO arm's fall (29.9 to 19.6). At 20k fitdata is +2.9 +- 1.3 over the NELBO arm (p 0.03,
        e2) and +0.2 +- 1.1 (e1).
      - So at g0.9 t0.2 the CE does not stop DUO's decline. At g1.0 t1.0 it does up to 20k (33.7, against 0.0 for
        the NELBO), but not to 30k (below).
    - A guess, not tested: the degenerate schedule trains 65 % of the data rows at alpha 0.20-0.27. That leaves few
      rows at low noise, where the last sampling steps settle single tokens. The release's skill there would then
      wear off over training, which fits a run that is fine at 10k and breaks tokens at 20k.
  - 30k results:

    | run, 30k | e2 | minus hard ctrl (32.1) | e1 | minus hard ctrl (15.9) |
    |---|---:|---:|---:|---:|
    | ada_ce g1.0 t1.0 | 22.1 | -9.9 +- 1.4 (p 2e-12) | 10.2 | -5.8 +- 1.1 (p 7e-7) |
    | ada_ce g0.9 t0.2 | 17.2 | -14.9 +- 1.4 (p 3e-26) | 9.4 | -6.5 +- 1.1 (p 7e-9) |
    | ada_ce g0.9 t0.2 fitdata | 14.0 | -18.0 +- 1.4 (p 4e-36) | 8.9 | -7.1 +- 1.1 (p 3e-10) |

    - All three ada_ce runs end below hard ctrl under both samplers.
    - ada_ce g1.0 t1.0 falls too: -11.6 +- 1.2 (e2) / -5.2 +- 1.0 (e1) from 20k to 30k, and -13.9 +- 1.4 /
      -3.6 +- 1.0 from 10k (p < 0.001 all).
      - It stays far above its NELBO arm, which is 0.0 / 0.0: +22.1 +- 1.1 / +10.2 +- 0.8. So the CE stops the
        collapse to zero but not the decline.
      - The schedule does not drift one way. At alpha below 0.1 there are 29 / 50 / 39 of the 181 grid points at 10k
        / 20k / 30k.
      - It is the best ada_ce run at 30k e2: +4.9 +- 1.2 over g0.9 t0.2 (p 6e-5) and +8.1 +- 1.2 over fitdata
        (p 6e-11). At e1 the three runs tie (8.9-10.2; every pair p >= 0.19).
    - ada_ce g0.9 t0.2 gets back part of its 20k fall: +5.9 +- 1.1 (p 4e-8, e2) / +2.8 +- 0.8 (p 0.001, e1) from 20k
      to 30k. It stays far below its 10k: -15.6 +- 1.3 / -6.8 +- 1.1.
      - The LR is constant after the 2,500 warm-up steps, so the recovery is not LR decay. The train loss keeps
        falling (0.47 at 10k, 0.33 at 20k, 0.22 at 29k; wandb history).
      - The schedule spreads out a little. At alpha 0.2-0.3 there are 105 / 88 / 69 of the 181 grid points at 10k /
        20k / 30k. But it does not line up with accuracy. 20k has more points at alpha 0.5-0.9 than 10k (26 against
        19) and is still the worst checkpoint. Why the run recovers is not tested.
      - Its NELBO arm keeps falling over the same steps: 19.6 to 13.3 (-6.4 +- 1.2, e2), 13.3 to 9.2 (-4.1 +- 1.0,
        e1). So at 30k ada_ce is +3.9 +- 1.2 over it (p 0.001, e2) and ties it at e1 (+0.2 +- 0.9, p 0.94).
    - fitdata keeps falling: -8.5 +- 1.2 (e2) / -4.7 +- 0.9 (e1) from 20k to 30k, and -17.2 +- 1.3 / -6.9 +- 1.1
      from 10k (p < 1e-6 all).
      - It ends level with its NELBO arm: +0.8 +- 1.1 (p 0.55, e2) / -0.4 +- 0.9 (p 0.74, e1).
      - The schedule fix's 20k gain is gone. At 30k fitdata is 3.2 +- 1.1 below g0.9 t0.2 (p 0.006, e2) and ties it
        at e1 (-0.5 +- 0.9, p 0.61).
    - The program shape, e2. The programs are parsed with `ast`, not run (scratchpad `prog_shape.py`). The second
      share is of the programs that parse:

      | e2, 10k / 20k / 30k | parses | reads a name it never assigns |
      |---|---:|---:|
      | hard ctrl | 90 / 90 / 89 % | 7 / 9 / 13 % |
      | ada_ce g1.0 t1.0 | 85 / 67 / 52 % | 15 / 20 / 37 % |
      | ada_ce g0.9 t0.2 | 90 / 36 / 84 % | 14 / 53 / 39 % |
      | ada_ce g0.9 t0.2 fitdata | 94 / 93 / 88 % | 16 / 29 / 36 % |
      | NELBO g0.9 t0.2 | 79 / 61 / 56 % | 14 / 27 / 33 % |

      - Undefined names grow in every run, hard ctrl included (whose accuracy stays flat). The sc runs start at about
        twice ctrl's share and grow faster, under the NELBO as under ada_ce. So that part goes with the sc rows, not
        with ada_ce.
      - Parsing differs by run. g0.9 t0.2 mostly fails to parse at 20k and parses again at 30k. g1.0 t1.0 parses less
        at each checkpoint. fitdata keeps parsing; what grows there is the undefined names.
      - e.g. at 30k g0.9 t0.2 writes `market_eggs = total_sold_egg - friends_muffins` with no `total_sold_egg`.
  - Side finding on the adaptive schedule, `AdaptiveSchedule._refit` in noise_schedules.py. It is the same code in
    all three checkouts, and every `noise.adaptive` run uses it, including the S-FLM training script.
    - The refit maps the base schedule through the CDF of the loss profile, but training measures that profile on
      the clock of the current schedule. So successive refits do not compose.
    - Toy check (scratchpad `ada_refit_toy.py`, the real class, loss `(1 - alpha)^4`) of the base time at clock 0.5.
      Log-linear gives 0.500, and the target (equal loss per unit of clock) gives 0.841.
      - Without EMA, the refits flip between 0.840 and 0.500.
      - With EMA 0.9, they settle at 0.706: the functional square root of the target, about half the adaptation.
      - Remapping the current schedule instead converges to the target (0.839).
    - Not changed: it would change every adaptive run, so it is the user's call.

## Dec 3: what each gain consists of (static check of the answers; post hoc, descriptive; all cells in, 11:35 EST)

`static_check.py`: an answer passes when it parses and every name its function reads was assigned or imported on an
earlier line. The answers are not run. In every eval below no right answer fails the check, so
accuracy = share passing x accuracy among passing, and "passes" stands in for "the program runs" (it misses run-time
errors and time-outs). The check was chosen after the results were seen and nothing was registered. DUO, hard set,
T 1e-3; each cell is share passing / accuracy among passing, in %.

| | 5k | 10k | 20k | 30k |
|---|---:|---:|---:|---:|
| hard ctrl, e2 | 83.5 / 38.1 | 84.8 / 38.4 | 82.5 / 40.9 | 78.6 / 42.4 |
| all-data ctrl, e2 | 83.4 / 38.3 | 83.7 / 39.0 | 85.1 / 39.8 | 83.9 / 40.5 |
| ada_ce g1.0 t1.0, e2 | 79.5 / 42.8 | 72.5 / 50.5 | 54.0 / 61.9 | 30.2 / 62.6 |
| coupled (`-orow-mv`), calibrated weight | 87.0 / 38.4 | 89.2 / 41.0 | 87.5 / 43.0 | 82.6 / 41.7 |
| context g1.0 t1.0, e2 | 85.6 / 39.1 | 85.0 / 41.0 | 81.7 / 43.5 | 75.1 / 44.6 |
| context g0.9 t0.5, e2 | 84.8 / 39.5 | 84.2 / 42.2 | 80.3 / 45.1 | 76.6 / 44.6 |
| plain g0.9 t0.8, calibrated weight | | 81.4 / 46.2 | 77.4 / 46.1 | 68.8 / 48.8 |
| coupled, e2 (standard decode) | 68.2 / 44.1 | 20.4 / 49.1 | 2.1 / 50.0 | 1.3 / 76.5 |
| coupled, e2p (posterior decode) | 77.9 / 34.7 | 77.7 / 38.1 | 73.4 / 36.6 | 66.0 / 39.0 |

Against hard ctrl's e2 of the same step, paired over the 1,319 problems (5k / 10k / 20k / 30k):

| | share passing | accuracy where both answers pass |
|---|---|---|
| ada_ce, e2 | -3.9 +- 1.4 / -12.4 +- 1.5 / -28.5 +- 1.6 / -48.4 +- 1.6 | +2.6 +- 1.6 / +9.5 +- 1.7 / +8.4 +- 2.1 / +5.1 +- 2.8 |
| coupled, calibrated weight | +3.5 +- 1.1 / +4.4 +- 1.1 / +5.0 +- 1.3 / +3.9 +- 1.4 | -0.4 +- 1.2 / +2.2 +- 1.3 / +3.8 +- 1.6 / +1.2 +- 1.7 |
| context g1.0 t1.0, e2 | +2.1 +- 1.1 / +0.2 +- 1.2 / -0.8 +- 1.4 / -3.6 +- 1.5 | +0.3 +- 1.0 / +3.4 +- 1.3 / +2.2 +- 1.6 / +2.4 +- 1.7 |
| context g0.9 t0.5, e2 | +1.3 +- 1.1 / -0.6 +- 1.2 / -2.2 +- 1.4 / -2.0 +- 1.5 | +0.8 +- 1.1 / +2.8 +- 1.3 / +4.1 +- 1.6 / +1.1 +- 1.8 |

- **The three gains are of three kinds.**
  - **ada_ce trades answers for accuracy.** Fewer of its answers pass at every checkpoint (80 -> 30 %), and the ones
    that pass are right far more often, also on the very problems where ctrl's answer passes too (+9.5 +- 1.7 at
    10k). The product peaks at 10k and is gone by 30k. This is the trade seen for the S-FLM self-correction runs.
  - **The coupled run with the calibrated weight makes more answers pass than ctrl** at every checkpoint (pooled
    over the four: +4.2 +- 0.7) and they are right as often or more often. It is the only arm that gains answers.
    Under the standard decode the same checkpoints lose nearly all of them (20 % pass at 10k, 2 % at 20k), and under
    the full posterior fewer pass than ctrl's (66-78 %).
  - **The context-only runs keep ctrl's share** (pooled over 5k / 10k / 20k +0.5 +- 0.7 and -0.5 +- 0.8) **and are
    right more often** from 10k on (+2.2 to +4.1 where both pass). The share drifts down with training (+2.1 /
    +0.2 / -0.8 and +1.3 / -0.6 / -2.2 against ctrl): a slow start of ada_ce's trade.
    - At 30k the g1.0 t1.0 context run has gone further along it (09:49 EST Dec 3): 75.1 % of its answers pass
      (-3.6 +- 1.5 against ctrl's 78.6 %; ctrl's own share falls too, from 82.5 % at 20k) and they are right at
      44.6 % (+2.4 +- 1.7 where both pass). The product is back at ctrl's: 33.5 against 33.4. Over its four
      checkpoints the share is -0.5 +- 0.7 against ctrl, over 20k + 30k -2.2 +- 1.1.
    - The g0.9 t0.5 context run at 30k (11:29 EST Dec 3): 76.6 % pass (-2.0 +- 1.5 against ctrl), right at 44.6 %
      (+1.1 +- 1.8 where both pass). Over its four checkpoints the share is -0.9 +- 0.7 against ctrl, over
      20k + 30k -2.1 +- 1.1.
    - Every hard-set run loses passing answers between 20k and 30k (ctrl 82.5 -> 78.6 %, the coupled run 87.5 ->
      82.6 %, the context runs 81.7 -> 75.1 % and 80.3 -> 76.6 %); all-data ctrl does not (85.1 -> 83.9 %).
  - The plain NELBO rows at their calibrated weight sit between ada_ce and the others: fewer answers pass than
    ctrl's (81 -> 69 %), right more often (46-49 %).
- **T 1** (accuracy | share passing | accuracy among passing):

  | | 5k | 10k | 20k | 30k |
  |---|---:|---:|---:|---:|
  | hard ctrl, e1 | 14.1 / 47.2 / 29.9 | 14.7 / 45.6 / 32.2 | 14.3 / 45.3 / 31.4 | 15.5 / 44.6 / 34.9 |
  | ada_ce g1.0 t1.0, e1 | 13.3 / 32.8 / 40.7 | 15.5 / 28.5 / 54.5 | 16.3 / 21.8 / 74.7 | 11.0 / 15.3 / 71.8 |
  | coupled, e1p | 17.2 / 59.6 / 28.9 | 18.2 / 58.8 / 31.0 | 19.2 / 57.4 / 33.4 | 20.4 / 58.0 / 35.2 |
  | context g1.0 t1.0, e1 | 14.1 / 44.9 / 31.4 | 13.9 / 42.8 / 32.6 | 11.6 / 32.4 / 35.7 | 13.1 / 29.4 / 44.6 |
  | context g0.9 t0.5, e1 | 14.7 / 47.2 / 31.2 | 15.8 / 44.2 / 35.7 | 15.3 / 38.7 / 39.5 | 17.7 / 38.8 / 45.7 |

  - The coupled run's T 1 gain is answers that pass (57-60 % against ctrl's 45-47 %), at ctrl's accuracy among them.
  - The context g1.0 t1.0 run's fall at T 1 at 20k is all in the share passing (42.8 -> 32.4 %; -12.9 +- 1.7
    against ctrl); among the answers that pass it is still right more often than at 10k. At 30k the share is
    29.4 % (-15.2 +- 1.7 against ctrl) and the answers that pass are right at 44.6 % (+6.5 +- 3.8 where both
    pass): e1 13.1, still below ctrl's 15.5.
  - At T 1 the context g0.9 t0.5 run makes the same trade at 20k, in balance: fewer answers pass (38.7 %,
    -6.6 +- 1.7 against ctrl) and they are right more often (+11.1 +- 3.2 where both pass), so e1 holds. At 30k
    the share stays (38.8 %, -5.8 +- 1.7 against ctrl) and the answers that pass are right at 45.7 % (+6.3 +- 3.2
    where both pass): e1 17.7. Against ctrl's e1 the coupled run's e1p has +12.7 +- 0.9 more passing answers over
    the four checkpoints.
- Reading (not tested): the coupled rows train the model to mark a wrong word on display, and the weight lets the
  sampler act on that mark without dropping right words. Answers that would not run get repaired, which is what
  self-correction was meant to do. A draft from pure noise (ada_ce, the plain rows) differs from the label in about
  half of its words, and a model trained toward the label from such a state mixes two programs, so fewer answers
  run.

## Verdict

(The Nov 28 grid, read under e1 / e2. The Dec 2-3 designs: "Dec 3: verdict on the Dec 2 request" at the top.)

For DUO, no. At 10k the best self-correction (sc) arm ties the original loss (ctrl) on GSM8K test: -0.1 +- 1.3 on
hard data and -0.8 +- 1.3 on all data (e2). From 20k on, every sc arm is below ctrl. For S-FLM, hard data keeps sc's
gain longer, but not to 30k. The best hard arm is +3.9 +- 1.1 over hard ctrl at 20k, where the best all-data arm is
+2.0 +- 0.8 and not significant. At 30k it is +0.3 +- 1.1.

- schedule sampling (tau): sc rows only at t in [0, tau];
- hard data: the problems the release never solves in 5 samples.

- DUO (NELBO):
  - tau 0.2 slows the collapse at gamma < 1 but does not stop it.
    - From 20k on, tau 0.2 is +4.9 to +24.2 points over tau 1 at the same gamma (e2).
    - Accuracy falls as tau grows in 17 of the 18 series (gamma < 1 x data x step). The exception is hard g0.1 at
      10k: 30.8 at t0.5 against 31.8 at t0.8.
  - Even so, every sc arm falls below ctrl from 20k on. The best arm, g0.1 t0.2, is:
    - on all data, -8.6 +- 1.4 at 20k and -15.1 +- 1.3 at 30k;
    - on hard data, -7.1 +- 1.4 and -12.3 +- 1.4 (e2).
  - At 30k this holds at every sampling-step count from 4 to 1024.
  - Hard data delays the collapse too, but no hard arm reaches hard ctrl (e2):
    - gamma 1, tau < 1: at 10k, 8.5-20.9 on hard data against 0.0-0.3 on all data; from 20k on, 0.0 on both.
    - At 20k, hard minus all is +4.1 to +11.5 for 8 of the 9 arms with gamma < 1 and tau < 1 (g0.1 t0.2: +0.5).
    - The best hard arm at 20k is 25.5, against hard ctrl's 32.6.
    - Hard ctrl against all ctrl: -0.5 +- 1.1, -1.1 +- 1.3 and -2.8 +- 1.4 at 10k / 20k / 30k (p 0.05 at 30k).
- DUO with ada_ce (the CE on the adaptive schedule; added Nov 28, 3 hard runs, no ada_ce ctrl):
  - It stops the NELBO's collapse to zero at g1.0 t1.0: 22.1 against 0.0 at 30k (e2). But no run holds hard ctrl's
    level.
  - The one gain is g1.0 t1.0 at 10k: +3.9 +- 1.4 (e2, p 0.007). It does not pass a Bonferroni correction over the
    18 ada_ce comparisons with hard ctrl, and it is gone by 20k (+1.1 +- 1.4).
  - At 30k all three runs are below hard ctrl: -9.9 to -18.0 (e2) and -5.8 to -7.1 (e1).
  - Fitting the schedule on the data rows only (fitdata) helps at 20k (+11.2 +- 1.2, e2) but not at 30k
    (-3.2 +- 1.1).
- S-FLM (CE), all data:
  - The one gain is the 10k gain that the earlier experiment found at tau 1. At gamma 1, tau 1, accuracy is 23.8
    against ctrl's 17.9 (e2), a gain of +5.9 +- 1.1. The gain holds at every sampling-step count from 4 to 1024 (+4.5
    to +6.6).
  - tau < 1 shrinks it: g1 t0.2 minus g1 t1 is -3.5 +- 0.9.
  - At 20k the best arm (g0.1 t0.8) is +2.0 +- 0.8. That is p < 0.05, but not after the Bonferroni correction.
  - At 30k no arm beats ctrl. The best is -1.6 +- 0.9.
- S-FLM, hard data, against hard ctrl:
  - 10k: +9.0 +- 1.1 (g1 t1: 26.4 against 17.4, e2); e1 +8.8 +- 1.1 (21.1 against 12.3).
  - 20k: +3.9 +- 1.1 (g0.9 t0.8: 20.5 against 16.5, e2); e1 +3.8 +- 1.1. Both samplers pass the Bonferroni correction.
  - 30k: no gain. The best of the 16 hard arms is +0.3 +- 1.1 (g0.1 t0.5: 14.6 against 14.3, e2, p 0.84); e1
    +0.5 +- 1.0 (g0.5 t0.5: 13.9 against 13.4, p 0.71).
  - Hard ctrl against all ctrl, the effect of the data alone:
    - e2: -0.5 +- 0.8, -0.1 +- 1.0 and -4.3 +- 1.1 at 10k / 20k / 30k (p 7e-5 at 30k);
    - e1: +1.3 +- 0.8, +3.0 +- 1.0 and +1.6 +- 1.0 (p 0.003 at 20k, 0.14 at 30k).
    - So at 10k and 20k the gain over hard ctrl comes from sc on hard data, not from the data alone.
    - At 30k under e2, every hard run, ctrl included, is below all ctrl (best 14.6 against 18.7).
  - The same arm declines more slowly on hard data than on all data. Hard minus all is +8.0 to +12.2 at 20k and +3.5
    to +7.5 at 30k, for the gamma 1 arms and for g0.9 t0.5, t0.8 and t1. Every one of them is still at or below hard
    ctrl at 30k.
  - tau < 1 does not help on hard data either. tau 0.2 minus tau 1 at 20k / 30k is -4.0 / -2.8 at gamma 1,
    -3.3 / -4.3 at gamma 0.9 and -2.3 / -4.4 at gamma 0.5 (e2; all but -2.3 pass Bonferroni).

## Predictions vs results

| prediction (EXPERIMENT.md) | result (e2, 180 steps) | verdict |
|---|---|---|
| sc at tau 0.2 stays at or above ctrl | DUO: best tau 0.2 arm -8.6 / -15.1 at 20k / 30k; S-FLM: g1 t0.2 falls to 3.9 / 2.0 | refuted |
| the loss to ctrl grows with tau | DUO yes: at gamma < 1, accuracy falls as tau grows in 17 of 18 series, and tau 0.2 - tau 1 = +4.9 to +24.2 from 20k on; S-FLM no (10k gain largest at tau 1) | DUO only |
| d-hard ctrl below d-all ctrl | DUO -0.5 +- 1.1 / -1.1 +- 1.3 / -2.8 +- 1.4 at 10k / 20k / 30k (p 0.05 at 30k); S-FLM -0.5 +- 0.8 / -0.1 +- 1.0 / -4.3 +- 1.1 (p 7e-5 at 30k; e1 +1.3 / +3.0 / +1.6) | 30k only: S-FLM under e2 (not e1), DUO small |

## Reading (not tested here)

- DUO: in self_corr_collapse_diag, the NELBO collapse comes from every model-made endpoint, not only near-data ones.
  tau 0.2 keeps those endpoints but moves them to near-noise states. The collapse slows (tau 0.2 >> tau 1) but does
  not stop (20k / 30k below ctrl). That fits this account.
- S-FLM: tau 0.2 removes most of the 10k gain, so the gain needs the late sc states: the states that show a whole
  wrong answer. self_corr_collapse_diag E3 found that the gain is fewer answers that run, but far more of them right.
  Which states produce that trade is still open.
- S-FLM hard: the sc rows help for longer on hard data than on all data. On hard data every sc row starts from the
  model's own prediction for a problem the release fails, which may be why. Not tested here.
  - The g0.1 arms (90 % original loss) end 2.4-4.3 below the same arms on all data at 30k, as the memorization
    prediction says. Hard ctrl falls the same way (-4.3 +- 1.1 against all ctrl at 30k, e2), and the best hard arms
    end at hard ctrl's level.
  - By 30k steps a d-hard run has seen each hard problem ~270 times (S-FLM: 57,040 problems, ~111 steps per epoch). A
    d-all run makes ~1.3 passes over TinyGSM. That would explain why every hard run declines after 20k.
- Hard data, both methods: the sc arms decline more slowly on hard data than on all data, under DUO's NELBO as under
  S-FLM's CE (Verdict). Two readings, neither tested:
  - every sc row starts from the model's own prediction for a problem the release fails (above);
  - the hard set is small enough (~270 passes) that the model's predictions on it soon match the labels, so its sc
    rows come close to plain data rows.

## Deviations from setup.md and caveats

- GCP's credit ran out with 8 runs short of 30k and 71 of the 408 cells at 180 sampling steps without an eval. Those
  finished on Unicorn (see Status) with the same recipe and global batch, the same code (a frozen copy: `desa.py`
  CODE_DIR, md5-identical to what ch2263 ran) and the same environment versions.
- Other sampling-step counts (4-128 and 1024, which setup.md lists after 180): Unicorn ran 180 steps only (user,
  Nov 26). At 30k, all 14 of these cells (7 counts x 2 samplers) exist for 30 of the 58 new runs, the ones GCP
  evaluated. The other 28 runs have some or none, so the tables by sampling steps below are incomplete.
- Hard set from part of the pass@5 pool (user, Nov 25 20:45 EST, to start d-hard ~5 h sooner):
  - DUO's hard set comes from 113 of the 125 pool chunks: 179,315 problems, 49,897 of them hard (27.8 %).
  - S-FLM's comes from 93 chunks: 147,315 problems, 57,040 hard (38.7 %).
  - The missing chunks (DUO 12, S-FLM 32) were still being sampled. They are spread over the pool, so each hard set
    is a subsample of the full one, not chosen by difficulty. Every arm of a method shares its hard set.
  - `hard.json` lists the chunks used.
  - `check_hard.py` (Nov 27) checked both hard sets:
    - every group of 5 pass@5 records is one pool problem;
    - the pool prompt tokens are the TinyGSM training row's prompt tokens (300 of 300 random problems);
    - the hard train split's rows are the TinyGSM rows that `hard.json` lists (300 of 300);
    - the stored `correct` flags agree with a rescoring (400 of 400 records).
    S-FLM's hard list recomputes exactly from its records.
  - DUO's hard list does not recompute exactly. Duplicate pass@5 jobs sampled 3 DUO chunks (c076, c078, c098) again
    during or after the build and overwrote their results. Against today's records, 25 of DUO's hard problems have a
    right sample and 21 problems outside the set have none: 46 of 179,315 problems, 0.05 % of the hard set. The set
    is still pass@5 = 0 under the samples it was built from, and every DUO d-hard arm trained on the same set.
  - The 5 samples differ: all 5 are identical for 5.4 % of DUO's problems and 1.3 % of S-FLM's, and all 5 are
    distinct for 67 % and 81 %.
  - "Right" means matching what TinyGSM's synthetic reference program returns. Some reference programs answer a
    different question than the one asked, so a few hard problems cannot be matched by a correct solution. Example:
    two walkers meet, "how far are they from each other when they meet?", gold -12.65.
- Pool: the first 204,800 rows of TinyGSM's train split (user, Nov 25), not all 11.8M rows. 198,515 of them have a
  reference program that can be scored.
- Reused runs: d-all ctrl and the four tau 1 arms (`sc`, `sc-g0.9/0.5/0.1`) come from
  `baselines_self_corr_pretrain_tinygsm` (same init and recipe). They were not retrained.
  - Its DUO gamma 1 tau 1 arm has evals at 10k and 20k only (0.0 at both), so there is no 30k cell.
  - Its eval records lack the per-problem `correct` field, so the paired statistics rescore them with the same
    scorer (`sandbox_gsm8k.py`). For every reused eval, the rescored count equals the stored `num_correct` (checked
    by an assert).
- Hardware:
  - 50 runs trained to 30k on GCP, each on one 4- or 8-GPU A100 VM at a time.
  - The 8 unfinished runs did their first steps there and finish on Unicorn:
    - S-FLM hard ctrl, and DUO d-all g0.9 t0.2 from 11k, on 2 of ch2263's A100 80 GB;
    - the rest on idle GPUs of the shared `gpu` partition: B200, H200 NVL, H100 NVL, A100 80 GB PCIe,
      RTX 6000 Ada, A100 40 GB PCIe and RTX A6000.
  - Global batch 512 = per-GPU batch x GPUs x accumulation. Per-GPU batch is 64 on GPUs of 80 GB or more and 32 on
    40-48 GB GPUs; accumulation fills up to 512.
  - desa's own GPUs failed: on Nov 25 an A5000 ran out of memory and an A6000 needed a reset; at 08:26 EST on Nov 26
    root drained both GPU nodes. desa ran pass@5 (the last 16 chunks of each method), the orchestration and the
    analysis.
- Resumes: after a spot preemption or a failed start, a run restarts from its newest checkpoint in the bucket.
  - In the logs copied by 19:22 EST Nov 26, 38 of the 58 runs resumed at least once (48 resumes).
  - A resume redoes up to 1,000 steps, so a run's 30k steps include some repeated batches.
  - A resume on another GPU layout picks up the epoch at a shifted position. On d-hard an epoch is ~100 steps, so this
    only reorders data.
- Failed starts and stops: none changed a result, but they cost time. Each run was resubmitted and then trained
  normally.
  - 9 jobs: "CUDA error: unspecified launch failure" on one rank at start-up, all on 40 GB VMs.
  - 10 jobs: an NCCL collective timeout, all on 80 GB VMs. 3 were on `mlslurmhyp-a10080gx8nodes-0`, which was then
    excluded, and 3 on a spot VM that was then re-created.
  - 1 job (S-FLM hard g1 t0.8, 40 GB VM): the model output was NaN from the first step after a resume. Every
    checkpoint of the run in the bucket was finite, so the run was resubmitted as is.
  - Unicorn, Nov 27: `bhattacharjee-compute-02` (4 x RTX 6000 Ada) killed 16 of 16 starts of DUO d-all g0.9 t0.2.
    Each time rank 3 hit "CUDA error: an illegal memory access" right after the checkpoint restore. The node was
    excluded and the run trains elsewhere. One job hit an NCCL timeout at the first collective and was resubmitted.
  - Other groups' jobs preempted DUO d-all g0.9 t0.2 four times on the shared partition, so it went from 10k to only
    11k there. With the user's OK it moved to ch2263 at 11k (Nov 27, 13:20 EST).
- Orchestration gaps: these changed timing only.
  - gcloud auth expired from 12:25 to 16:50 EST Nov 26.
  - From 18:18 to 20:33 EST, a lock left by a crashed tick blocked training and eval submissions. The tick had crashed
    with SIGILL on an old CPU node.
- Statistics:
  - One training seed and one sample per problem (S-FLM: one noise draw).
  - Cells show the paired difference +- paired SE, tested with an exact McNemar test.
  - The best arm is picked after the fact from up to 16 arms. `*` = p < 0.05 / 16 (Bonferroni over the 16 arms),
    `.` = p < 0.05 only.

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
| hard ada_ce g0.9 t0.5 | 16.0 | 14.8 | 15.9 | 18.5 | 13.0 |
| hard ada_ce g0.9 t0.8 | 16.0 | 13.4 | 15.4 | 18.0 | 12.4 |
| hard ada_ce g1.0 t0.5 | 16.0 | 2.7 | 3.7 | 8.5 | 3.3 |
| hard ada_ce g1.0 t0.8 | 16.0 | 3.7 | 9.7 | 12.9 | 7.7 |
| hard NELBO adaptive g0.9 t0.5 | 16.0 | 9.8 | 9.3 | 4.4 | 4.2 |
| hard NELBO adaptive g0.9 t0.8 | 16.0 |  |  |  |  |
| hard NELBO adaptive g1.0 t0.5 | 16.0 | 4.4 | 0.5 | 0.0 |  |
| hard NELBO adaptive g1.0 t0.8 | 16.0 | 3.0 | 0.8 | 0.0 |  |
| hard g1.0 t1.0 min var | 16.0 | 12.3 | 1.4 | 0.0 | 0.0 |
| hard g1.0 t1.0 own time origin min var | 16.0 | 12.9 | 6.6 | 2.6 | 3.0 |
| hard g1.0 t1.0 context | 16.0 | 14.1 | 13.9 | 11.6 | 13.1 |
| hard g0.9 t0.5 context | 16.0 | 14.7 | 15.8 | 15.3 | 17.7 |
| hard g0.9 t0.8 context | 16.0 | 14.7 | 14.4 | 14.6 | 14.4 |
| hard g1.0 t0.5 context | 16.0 | 13.9 | 15.4 | 14.8 | 16.5 |
| hard g1.0 t0.8 context | 16.0 | 14.0 | 15.4 | 13.6 | 14.7 |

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
| hard ada_ce g0.9 t0.5 | 32.4 | 33.0 | 32.4 | 34.7 | 25.9 |
| hard ada_ce g0.9 t0.8 | 32.4 | 33.1 | 34.9 | 33.8 | 27.7 |
| hard ada_ce g1.0 t0.5 | 32.4 | 14.9 | 22.7 | 15.5 | 6.4 |
| hard ada_ce g1.0 t0.8 | 32.4 | 19.5 | 32.8 | 26.6 | 14.1 |
| hard NELBO adaptive g0.9 t0.5 | 32.4 | 29.0 | 18.3 | 4.0 | 1.7 |
| hard NELBO adaptive g0.9 t0.8 | 32.4 |  |  |  |  |
| hard NELBO adaptive g1.0 t0.5 | 32.4 | 15.8 | 0.9 | 0.0 |  |
| hard NELBO adaptive g1.0 t0.8 | 32.4 | 14.3 | 1.1 | 0.0 |  |
| hard g1.0 t1.0 min var | 32.4 | 29.0 | 2.9 | 0.0 | 0.0 |
| hard g1.0 t1.0 own time origin min var | 32.4 | 30.1 | 10.0 | 1.1 | 1.0 |
| hard g1.0 t1.0 context | 32.4 | 33.5 | 34.9 | 35.6 | 33.5 |
| hard g0.9 t0.5 context | 32.4 | 33.5 | 35.6 | 36.2 | 34.1 |
| hard g0.9 t0.8 context | 32.4 | 33.7 | 34.0 | 37.4 | 35.7 |
| hard g1.0 t0.5 context | 32.4 | 33.9 | 35.9 | 36.8 | 35.0 |
| hard g1.0 t0.8 context | 32.4 | 33.1 | 36.8 | 37.8 | 34.3 |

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
| hard ada_ce g1.0 t1.0 | 15.0 | 12.7 | 5.2 | 3.4 |
| hard ada_ce g0.9 t0.5 |  | 15.2 | 13.3 | 7.7 |
| hard ada_ce g0.9 t0.8 |  | 14.5 | 10.8 | 5.2 |
| hard ada_ce g1.0 t0.5 |  | 2.5 | 3.0 | 0.6 |
| hard ada_ce g1.0 t0.8 |  | 7.6 | 3.2 | 2.1 |
| hard NELBO adaptive g0.9 t0.5 |  | 15.0 | 13.3 |  |
| hard NELBO adaptive g1.0 t0.5 |  | 6.7 | 1.6 |  |
| hard NELBO adaptive g1.0 t0.8 |  | 8.8 | 4.3 |  |
| hard g1.0 t1.0 min var | 16.5 | 17.7 | 19.9 | 12.8 |
| hard g1.0 t1.0 own time origin min var | 17.2 | 18.2 | 19.2 | 20.4 |
| hard g1.0 t1.0 context | 17.1 | 14.6 | 10.2 | 9.0 |
| hard g0.9 t0.5 context | 16.3 | 15.8 | 13.7 | 15.0 |
| hard g0.9 t0.8 context | 16.8 | 14.6 | 11.4 | 11.6 |
| hard g1.0 t0.5 context | 16.2 | 16.5 | 11.4 | 10.5 |
| hard g1.0 t0.8 context | 17.0 | 14.3 | 10.8 | 9.2 |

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
| hard ada_ce g1.0 t1.0 | 29.0 | 24.0 | 9.6 | 5.8 |
| hard ada_ce g0.9 t0.5 |  | 26.0 | 19.0 |  |
| hard ada_ce g0.9 t0.8 |  | 25.5 | 15.8 | 7.7 |
| hard ada_ce g1.0 t0.5 |  | 7.5 | 4.7 | 0.5 |
| hard ada_ce g1.0 t0.8 |  | 17.5 | 5.8 | 3.1 |
| hard NELBO adaptive g0.9 t0.5 |  | 28.6 | 23.7 |  |
| hard NELBO adaptive g1.0 t0.5 |  | 22.2 | 7.9 |  |
| hard NELBO adaptive g1.0 t0.8 |  | 20.5 | 13.1 |  |
| hard g1.0 t1.0 min var | 30.0 | 30.6 | 27.5 | 17.6 |
| hard g1.0 t1.0 own time origin min var | 27.0 | 29.6 | 26.8 | 25.8 |
| hard g1.0 t1.0 context | 28.1 | 27.9 | 23.4 | 18.9 |
| hard g0.9 t0.5 context | 27.5 | 28.1 | 27.1 | 22.8 |
| hard g0.9 t0.8 context | 27.4 | 27.5 | 26.5 | 22.5 |
| hard g1.0 t0.5 context | 27.9 | 27.0 | 22.7 | 18.9 |
| hard g1.0 t0.8 context | 27.3 | 28.3 | 23.3 | 20.2 |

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
| hard ada_ce g0.9 t0.5 |  |  |  |  |  |  | 13.0 |  |
| hard ada_ce g0.9 t0.8 |  |  |  |  |  |  | 12.4 |  |
| hard ada_ce g1.0 t0.5 |  |  |  |  |  |  | 3.3 |  |
| hard ada_ce g1.0 t0.8 |  |  |  |  |  |  | 7.7 |  |
| hard NELBO adaptive g0.9 t0.5 |  |  |  |  |  |  | 4.2 |  |
| hard NELBO adaptive g0.9 t0.8 |  |  |  |  |  |  |  |  |
| hard NELBO adaptive g1.0 t0.5 |  |  |  |  |  |  |  |  |
| hard NELBO adaptive g1.0 t0.8 |  |  |  |  |  |  |  |  |
| hard g1.0 t1.0 min var |  |  |  |  |  |  | 0.0 |  |
| hard g1.0 t1.0 own time origin min var |  |  |  |  |  |  | 3.0 |  |
| hard g1.0 t1.0 context |  |  |  |  |  |  | 13.1 |  |
| hard g0.9 t0.5 context |  |  |  |  |  |  | 17.7 |  |
| hard g0.9 t0.8 context |  |  |  |  |  |  | 14.4 |  |
| hard g1.0 t0.5 context |  |  |  |  |  |  | 16.5 |  |
| hard g1.0 t0.8 context |  |  |  |  |  |  | 14.7 |  |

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
| hard ada_ce g0.9 t0.5 |  |  |  |  |  |  | 25.9 |  |
| hard ada_ce g0.9 t0.8 |  |  |  |  |  |  | 27.7 |  |
| hard ada_ce g1.0 t0.5 |  |  |  |  |  |  | 6.4 |  |
| hard ada_ce g1.0 t0.8 |  |  |  |  |  |  | 14.1 |  |
| hard NELBO adaptive g0.9 t0.5 |  |  |  |  |  |  | 1.7 |  |
| hard NELBO adaptive g0.9 t0.8 |  |  |  |  |  |  |  |  |
| hard NELBO adaptive g1.0 t0.5 |  |  |  |  |  |  |  |  |
| hard NELBO adaptive g1.0 t0.8 |  |  |  |  |  |  |  |  |
| hard g1.0 t1.0 min var |  |  |  |  |  |  | 0.0 |  |
| hard g1.0 t1.0 own time origin min var |  |  |  |  |  |  | 1.0 |  |
| hard g1.0 t1.0 context |  |  |  |  |  |  | 33.5 |  |
| hard g0.9 t0.5 context |  |  |  |  |  |  | 34.1 |  |
| hard g0.9 t0.8 context |  |  |  |  |  |  | 35.7 |  |
| hard g1.0 t0.5 context |  |  |  |  |  |  | 35.0 |  |
| hard g1.0 t0.8 context |  |  |  |  |  |  | 34.3 |  |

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
