# tinygsm_self_corr_finetune_opencode — Results

Self-correction fine-tuning (`sc`, argmax target, gamma 0.9, schedule sampling tau 0.5 / 0.8) against a plain SFT
continuation (`ctrl`) of DUO and S-FLM, 30k steps on each method's pass@5 = 0 hard subset of OpenCoder, from the
converged OpenCoder SFT checkpoint (`init`; DUO step 151,875, S-FLM step 101,250). Design and decisions in
`EXPERIMENT.md` (seed 1 only, the hard subset only: user, 2026-12-14). pass@1 is on the 1,000 held-out OpenCoder
problems and on HumanEval (164), 256 sampling steps, EMA weights, one sample per problem. Regenerate the tables with
`python experiments/tinygsm_self_corr_finetune_opencode/report.py`.

**Status (2026-12-19 05:05 EST): complete. 304 evaluations: 2 inits, then 6 runs x 4 checkpoints (5k / 10k / 20k /
30k), DUO with 10 samplers, S-FLM with 2, each on both test sets. S-FLM `sc` tau 0.8 has only 5k and 10k: the user
stopped its 20k / 30k evaluations (2026-12-19).**

- **Every run gets worse with more steps, `ctrl` included.** 30k steps is ~435 epochs of the DUO hard subset (35,225
  rows) and ~270 of the S-FLM one (56,843 rows). On held-out, DUO `ctrl` is -1.8 to +0.4 points against the init at
  5k and -11 to -13 at 30k; S-FLM `ctrl` is -1.5 at 5k and -10 at 30k. The best checkpoint of every run is 5k
  or 10k. Whether the fall comes from the hard subset alone cannot be told here: the `all` data arm was not run.
- **S-FLM: `sc` beats `ctrl`, and ties its init once both run on the same GPU setup.**
  - `sc` minus `ctrl` is +1.0 to +6.1 points in every checkpoint x sampler cell. Averaged over 5k / 10k it is +3.9 /
    +4.5 (e1) and +5.0 / +4.5 (e2) for tau 0.5 / 0.8, SE about 0.9. The `sc` cells ran on an A6000 and `ctrl` on
    an A5000; the hardware check puts that setup difference at +1.2 (SE 1.1), so `sc` stays ahead without it.
  - Against the init on the same setup (A6000, batch 16; hardware check, e2 only), `sc` is +1.7 / +1.6 at 5k (SE
    0.7) and +0.4 / -0.5 at 10k; averaged over 5k / 10k +1.1 / +0.5 (SE 0.8). Against the stored A5000 init cell
    the lead looked larger (e2 +2.2 / +1.8, e1 +0.9 / +1.5); about 1 point of that is the setup. So `sc` holds the
    init's level through 10k, with at most a small lead at 5k, while `ctrl` falls. One seed.
  - From 20k on `sc` tau 0.5 also falls below the init (-3 at 20k, -9 at 30k) but stays above `ctrl` (+5 to +6 at 20k, +1 to +2 at 30k).
- **DUO: `sc` collapses under the standard decode and recovers with either evidence weight, but not above the init.**
  - Standard decode (w 0): `sc` falls behind `ctrl` from 10k (e2 -3.6 / -7.4) and collapses at 20k-30k (e2 2.5-7.3
    %, against `ctrl` 30-36). Only 9-16 % of its held-out completions still parse as Python (init 75 %).
  - With `sampler.last_step_evidence` or `sampler.posterior_decode_weight` at 0.4-0.5 the same checkpoints are back
    to 26-41 %, and `sc` beats `ctrl` at every checkpoint: averaged over the 4 checkpoints, +4.2 / +5.2 (e1 w 0.45)
    and +2.9 / +3.7 (e2 w 0.45) for tau 0.5 / 0.8, SE 0.7. The weight repairs only the final decode, as on TinyGSM.
  - Most of that gap is `ctrl` falling, not `sc` rising. Against the same sampler on the init, `sc` at w 0.4-0.5 is
    +1.0 to +2.4 at 5k and +0.1 to +2.2 at 10k (SE 1.2); later it is below. The best DUO cell, `sc` tau 0.8 at 5k, e2 w 0.4, 43.7,
    is +1.3 over the init's best setting (e2 w 0, 42.4).
- **Evidence weights on the runs that do not collapse (init, `ctrl`):** `last_step_evidence` 0.4-0.5 adds 0.2-1.6
  points under e1; `posterior_decode_weight` costs 0.3-2.7 at 0.4-0.5 and 2.3-4.0 at 1.0 under e2. As on Countdown,
  posterior decoding helps only a model that collapses.
- **HumanEval does not separate the arms.** DUO: init 9.8 / 11.6 (e1 w 0 / e2 w 0); every run declines with steps;
  `sc` at w 0.45 ties `ctrl` (within 0.6 points, SE 0.7-1.0, 4-checkpoint mean). S-FLM solves 0-4 of the 164
  problems in every cell.

## Noise

- **One cell is one noise draw** of the sampler. Its binomial SE is 1.3-1.6 points on held-out (1,000 problems, pass@1 20-45 %) and
  1-2.5 on HumanEval (164; one problem is 0.6 points).
- **Paired SE** of a difference on the same problems is in parentheses. Two cells share noise draws only when they
  ran on the same GPU type at the same eval batch (see the last section).
  - S-FLM `ctrl` vs init (both A5000, batch 8): 0.5-1.2.
  - S-FLM `sc` vs `ctrl` or init (A6000 batch 16 vs A5000 batch 8): 1.0-1.2.
  - **Hardware check** (2026-12-19, job 256424): the S-FLM init e2 held-out cell re-run on an A6000 at batch 16
    scored 24.5, against 23.3 on the A5000 at batch 8: paired +1.2 (SE 1.1), the same outcome on 88.6 % of
    problems, 153 / 1,000 identical completions. Not significant, but as large as the S-FLM `sc` lead over the
    init, so that lead is also given against the A6000 init (above, and printed by report.py).
  - DUO `sc` vs `ctrl` (both A6000, batch 16): 0.8-1.5 per cell, 0.7-0.9 in the 4-checkpoint mean. DUO run vs init
    (A6000 vs A5000): 1.1-1.5.
- **Checkpoints share a run:** the checkpoints of one run are correlated; one seed throughout.

## Summary: held-out, mean over checkpoints

Points. The paired SE is in parentheses, over the per-problem mean across the checkpoints. DUO: all 4 checkpoints;
S-FLM: 5k / 10k (all three arms), then 5k-30k for the two arms that have them. S-FLM `minus init` is against the
A5000 init cell; against the A6000 init (same setup as `sc`), e2, 5k / 10k: +1.1 / +0.5 (SE 0.8).

| method | sampler | checkpoints | arm | pass@1 | minus init | minus ctrl |
|---|---|---|---|---:|---:|---:|
| DUO | e1 (T 1), w 0 | 5k-30k | init | 34.0 | | |
| | | | ctrl | 26.8 | -7.2 (1.2) | |
| | | | sc tau 0.5 | 19.6 | -14.4 (1.1) | -7.2 (0.7) |
| | | | sc tau 0.8 | 16.9 | -17.1 (1.1) | -9.9 (0.8) |
| DUO | e1 (T 1), w 0.45 | 5k-30k | init | 34.4 | | |
| | | | ctrl | 27.8 | -6.6 (1.1) | |
| | | | sc tau 0.5 | 32.0 | -2.4 (1.0) | +4.2 (0.7) |
| | | | sc tau 0.8 | 33.1 | -1.3 (1.0) | +5.2 (0.7) |
| DUO | e2 (T 1e-3), w 0 | 5k-30k | init | 42.4 | | |
| | | | ctrl | 37.1 | -5.3 (1.1) | |
| | | | sc tau 0.5 | 22.8 | -19.6 (1.1) | -14.3 (0.8) |
| | | | sc tau 0.8 | 20.7 | -21.7 (1.1) | -16.4 (0.9) |
| DUO | e2 (T 1e-3), w 0.45 | 5k-30k | init | 41.1 | | |
| | | | ctrl | 35.7 | -5.4 (1.1) | |
| | | | sc tau 0.5 | 38.6 | -2.5 (1.0) | +2.9 (0.7) |
| | | | sc tau 0.8 | 39.4 | -1.8 (1.1) | +3.7 (0.7) |
| S-FLM | e1 (top_k_v -1) | 5k / 10k | init | 22.7 | | |
| | | | ctrl | 19.8 | -2.9 (0.6) | |
| | | | sc tau 0.5 | 23.6 | +0.9 (1.0) | +3.9 (0.9) |
| | | | sc tau 0.8 | 24.2 | +1.5 (1.0) | +4.5 (0.9) |
| S-FLM | e2 (top_k_v 1) | 5k / 10k | init | 23.3 | | |
| | | | ctrl | 20.6 | -2.7 (0.6) | |
| | | | sc tau 0.5 | 25.6 | +2.2 (1.0) | +5.0 (1.0) |
| | | | sc tau 0.8 | 25.1 | +1.8 (1.0) | +4.5 (0.9) |
| S-FLM | e1 (top_k_v -1) | 5k-30k | ctrl | 16.4 | -6.3 (0.7) | |
| | | | sc tau 0.5 | 20.4 | -2.3 (1.0) | +4.0 (0.8) |
| S-FLM | e2 (top_k_v 1) | 5k-30k | ctrl | 17.4 | -5.9 (0.7) | |
| | | | sc tau 0.5 | 21.4 | -1.9 (0.9) | +4.0 (0.7) |

## DUO

Held-out pass@1 (%). The e1 columns are T 1.0 with greedy noise removal and `sampler.last_step_evidence` w. The e2
columns are T 1e-3 with greedy noise removal and `sampler.posterior_decode_weight` w (`posterior_decode=True`; w 0 is
the standard decode).

| run | step | e1 w 0 | e1 0.4 | e1 0.45 | e1 0.5 | e1 1.0 | e2 w 0 | e2 0.4 | e2 0.45 | e2 0.5 | e2 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| init | 0 | 34.0 | 34.4 | 34.4 | 34.2 | 33.8 | 42.4 | 41.3 | 41.1 | 40.7 | 38.5 |
| ctrl | 5000 | 32.2 | 33.7 | 33.8 | 33.7 | 33.0 | 41.9 | 40.9 | 41.0 | 40.6 | 38.9 |
| ctrl | 10000 | 29.6 | 30.3 | 30.3 | 30.2 | 29.6 | 40.2 | 39.8 | 39.9 | 39.5 | 37.9 |
| ctrl | 20000 | 24.4 | 25.5 | 25.3 | 25.2 | 25.3 | 36.1 | 34.3 | 33.8 | 33.4 | 32.1 |
| ctrl | 30000 | 21.0 | 22.1 | 21.9 | 22.0 | 21.5 | 30.1 | 28.8 | 28.0 | 27.8 | 27.2 |
| sc tau 0.5 | 5000 | 33.4 | 36.5 | 36.2 | 36.3 | 35.8 | 40.7 | 43.3 | 42.6 | 42.4 | 39.4 |
| sc tau 0.5 | 10000 | 28.9 | 34.6 | 34.7 | 34.9 | 33.7 | 36.6 | 42.2 | 41.9 | 41.5 | 37.2 |
| sc tau 0.5 | 20000 | 7.9 | 29.8 | 31.0 | 31.2 | 30.7 | 6.5 | 36.4 | 39.0 | 37.6 | 31.8 |
| sc tau 0.5 | 30000 | 8.1 | 26.3 | 26.0 | 26.1 | 25.0 | 7.3 | 31.4 | 31.0 | 32.0 | 26.3 |
| sc tau 0.8 | 5000 | 32.4 | 35.6 | 35.4 | 35.4 | 34.8 | 41.3 | 43.7 | 43.2 | 42.5 | 39.7 |
| sc tau 0.8 | 10000 | 26.1 | 34.5 | 34.9 | 34.9 | 33.5 | 32.8 | 43.2 | 42.6 | 42.9 | 38.9 |
| sc tau 0.8 | 20000 | 6.4 | 32.4 | 32.7 | 32.6 | 32.0 | 6.1 | 40.2 | 40.5 | 40.3 | 35.0 |
| sc tau 0.8 | 30000 | 2.6 | 28.9 | 29.3 | 29.9 | 28.2 | 2.5 | 30.5 | 31.1 | 32.8 | 28.7 |

`sc` minus `ctrl`, held-out (points; paired SE):

| arm | step | e1 w 0 | e1 0.4 | e1 0.45 | e1 0.5 | e1 1.0 | e2 w 0 | e2 0.4 | e2 0.45 | e2 0.5 | e2 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sc tau 0.5 | 5000 | +1.2 (0.9) | +2.8 (0.9) | +2.4 (0.9) | +2.6 (0.9) | +2.8 (0.9) | -1.2 (1.1) | +2.4 (1.0) | +1.6 (0.9) | +1.8 (0.9) | +0.5 (0.8) |
| sc tau 0.5 | 10000 | -0.7 (1.2) | +4.3 (1.1) | +4.4 (1.1) | +4.7 (1.1) | +4.1 (1.1) | -3.6 (1.3) | +2.4 (1.2) | +2.0 (1.2) | +2.0 (1.2) | -0.7 (1.1) |
| sc tau 0.5 | 20000 | -16.5 (1.2) | +4.3 (1.2) | +5.7 (1.2) | +6.0 (1.2) | +5.4 (1.2) | -29.6 (1.5) | +2.1 (1.3) | +5.2 (1.3) | +4.2 (1.3) | -0.3 (1.3) |
| sc tau 0.5 | 30000 | -12.9 (1.2) | +4.2 (1.2) | +4.1 (1.2) | +4.1 (1.2) | +3.5 (1.2) | -22.8 (1.4) | +2.6 (1.4) | +3.0 (1.4) | +4.2 (1.4) | -0.9 (1.3) |
| sc tau 0.8 | 5000 | +0.2 (1.0) | +1.9 (1.0) | +1.6 (1.0) | +1.7 (1.0) | +1.8 (0.9) | -0.6 (1.2) | +2.8 (1.0) | +2.2 (1.0) | +1.9 (1.0) | +0.8 (0.8) |
| sc tau 0.8 | 10000 | -3.5 (1.2) | +4.2 (1.2) | +4.6 (1.2) | +4.7 (1.1) | +3.9 (1.1) | -7.4 (1.4) | +3.4 (1.2) | +2.7 (1.2) | +3.4 (1.2) | +1.0 (1.2) |
| sc tau 0.8 | 20000 | -18.0 (1.3) | +6.9 (1.2) | +7.4 (1.2) | +7.4 (1.2) | +6.7 (1.2) | -30.0 (1.5) | +5.9 (1.4) | +6.7 (1.3) | +6.9 (1.3) | +2.9 (1.3) |
| sc tau 0.8 | 30000 | -18.4 (1.3) | +6.8 (1.3) | +7.4 (1.3) | +7.9 (1.3) | +6.7 (1.3) | -27.6 (1.4) | +1.7 (1.4) | +3.1 (1.3) | +5.0 (1.4) | +1.5 (1.3) |

The `run - init` table is in report.py's output.

Held-out completions that parse as Python (%; `ast.parse` of the generated function body). The collapsed cells
generate scrambled tokens (e.g. `max maxdpdpi],], dp[]]`), and the evidence weight restores the syntax:

| run | step | e1 w 0 | e1 w 0.45 | e2 w 0 | e2 w 0.45 |
|---|---|---|---|---|---|
| init | 0 | 59.3 | 65.6 | 75.0 | 75.7 |
| ctrl | 5000 | 56.2 | 67.5 | 76.5 | 77.0 |
| ctrl | 10000 | 55.7 | 64.5 | 74.3 | 76.5 |
| ctrl | 20000 | 51.7 | 59.1 | 71.5 | 73.2 |
| ctrl | 30000 | 49.3 | 53.8 | 67.5 | 68.7 |
| sc tau 0.5 | 5000 | 49.9 | 63.7 | 64.4 | 77.5 |
| sc tau 0.5 | 10000 | 43.7 | 61.8 | 50.5 | 75.0 |
| sc tau 0.5 | 20000 | 21.2 | 53.9 | 13.8 | 64.4 |
| sc tau 0.5 | 30000 | 22.9 | 58.1 | 16.3 | 65.2 |
| sc tau 0.8 | 5000 | 47.9 | 61.2 | 62.8 | 76.2 |
| sc tau 0.8 | 10000 | 40.6 | 60.0 | 44.9 | 73.9 |
| sc tau 0.8 | 20000 | 23.2 | 58.7 | 14.3 | 67.0 |
| sc tau 0.8 | 30000 | 14.6 | 54.4 | 9.3 | 56.8 |

## S-FLM

Held-out pass@1 (%). Both columns use the exact velocity and a greedy last step: e1 has top_k_v -1 (the average over
the vocabulary), e2 has top_k_v 1. `-` = not evaluated (user, 2026-12-19).

| run | step | e1 | e2 |
|---|---|---|---|
| init | 0 | 22.7 | 23.3 |
| ctrl | 5000 | 21.2 | 21.9 |
| ctrl | 10000 | 18.3 | 19.3 |
| ctrl | 20000 | 13.9 | 15.3 |
| ctrl | 30000 | 12.2 | 13.2 |
| sc tau 0.5 | 5000 | 23.6 | 26.2 |
| sc tau 0.5 | 10000 | 23.7 | 24.9 |
| sc tau 0.5 | 20000 | 20.0 | 20.2 |
| sc tau 0.5 | 30000 | 14.4 | 14.2 |
| sc tau 0.8 | 5000 | 24.8 | 26.1 |
| sc tau 0.8 | 10000 | 23.6 | 24.0 |
| sc tau 0.8 | 20000 | - | - |
| sc tau 0.8 | 30000 | - | - |

Differences, held-out (points; paired SE):

| arm | step | minus ctrl, e1 | minus ctrl, e2 | minus init, e1 | minus init, e2 |
|---|---|---|---|---|---|
| ctrl | 5000 | | | -1.5 (0.5) | -1.4 (0.5) |
| ctrl | 10000 | | | -4.4 (0.8) | -4.0 (0.7) |
| ctrl | 20000 | | | -8.8 (1.1) | -8.0 (1.0) |
| ctrl | 30000 | | | -10.5 (1.1) | -10.1 (1.2) |
| sc tau 0.5 | 5000 | +2.4 (1.1) | +4.3 (1.1) | +0.9 (1.1) | +2.9 (1.1) |
| sc tau 0.5 | 10000 | +5.4 (1.1) | +5.6 (1.0) | +1.0 (1.1) | +1.6 (1.0) |
| sc tau 0.5 | 20000 | +6.1 (1.1) | +4.9 (1.1) | -2.7 (1.2) | -3.1 (1.2) |
| sc tau 0.5 | 30000 | +2.2 (1.0) | +1.0 (1.0) | -8.3 (1.2) | -9.1 (1.2) |
| sc tau 0.8 | 5000 | +3.6 (1.1) | +4.2 (1.1) | +2.1 (1.1) | +2.8 (1.1) |
| sc tau 0.8 | 10000 | +5.3 (1.1) | +4.7 (1.0) | +0.9 (1.1) | +0.7 (1.0) |

The `minus init` columns use the A5000 init cell (the same setup as `ctrl`). For `sc` (A6000), e2 minus the A6000
init is +1.7 / +1.6 at 5k (SE 0.7) and +0.4 / -0.5 at 10k for tau 0.5 / 0.8.

S-FLM completions parse less often than DUO's at every step (init 39-40 %, `ctrl` 27-38 %, `sc` 30-42 %); through 10k
`sc` parses as often as the init (39.7-41.8 %). No S-FLM run collapses.

## HumanEval

pass@1 (%), 164 problems.

| run | step | DUO e1 w 0 | DUO e1 0.45 | DUO e2 w 0 | DUO e2 0.45 | S-FLM e1 | S-FLM e2 |
|---|---|---|---|---|---|---|---|
| init | 0 | 9.8 | 9.1 | 11.6 | 11.6 | 2.4 | 1.8 |
| ctrl | 5000 | 7.3 | 7.9 | 12.8 | 10.4 | 1.8 | 2.4 |
| ctrl | 10000 | 6.7 | 6.7 | 12.2 | 9.8 | 1.8 | 1.2 |
| ctrl | 20000 | 6.7 | 6.1 | 7.3 | 7.3 | 1.2 | 1.2 |
| ctrl | 30000 | 4.3 | 4.3 | 6.1 | 4.9 | 0.6 | 0.0 |
| sc tau 0.5 | 5000 | 7.9 | 8.5 | 11.0 | 9.8 | 1.2 | 0.6 |
| sc tau 0.5 | 10000 | 5.5 | 6.7 | 7.3 | 9.8 | 1.2 | 1.2 |
| sc tau 0.5 | 20000 | 1.8 | 5.5 | 1.2 | 6.7 | 0.6 | 1.2 |
| sc tau 0.5 | 30000 | 1.2 | 2.4 | 1.2 | 4.3 | 0.6 | 0.0 |
| sc tau 0.8 | 5000 | 7.3 | 8.5 | 9.8 | 9.8 | 1.2 | 1.8 |
| sc tau 0.8 | 10000 | 3.7 | 6.1 | 5.5 | 8.5 | 1.2 | 1.2 |
| sc tau 0.8 | 20000 | 0.6 | 7.3 | 0.6 | 7.3 | - | - |
| sc tau 0.8 | 30000 | 0.6 | 4.9 | 0.0 | 4.3 | - | - |

All DUO columns and the 4-checkpoint means are in report.py's output.

## Where each cell ran

| cells | hardware | eval batch |
|---|---|---|
| DUO init, S-FLM init, S-FLM `ctrl` | desa A5000 (kuleshov-compute-03) | 8 |
| hardware check: S-FLM init e2 held-out (`outputs/<NAME>/hw_check/`) | desa A6000 (kuleshov-compute-02) | 16 |
| DUO `ctrl`, `sc` tau 0.5, `sc` tau 0.8; S-FLM `sc` tau 0.5, `sc` tau 0.8 | desa A6000 (kuleshov-compute-02) | 16 |

All 6 trainings ran on 2 desa A6000s (kuleshov-compute-02) at per-GPU batch 32, accumulation 8, global batch 512.
The settings each cell actually used were spot-checked from its results.json: sampler dict, checkpoint and step, 1,000
held-out problems.

Not evaluated: S-FLM `sc` tau 0.8 at 20k and 30k (all 4 cells each; user, 2026-12-19). The checkpoints exist;
`sweep.py --stage eval` would submit them (~25 h on one A6000, mostly the two e1 held-out cells).
