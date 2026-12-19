# tinygsm_self_corr_finetune_countdown — Results

Self-correction fine-tuning (`sc`, argmax target, gamma 0.9, schedule sampling tau 0.5 / 0.8) against a plain SFT
continuation (`ctrl`) of DUO and S-FLM, 1.5k steps on each method's pass@5 = 0 hard subset of Countdown, from the
converged Countdown SFT checkpoint (`init`; DUO step 67.5k, S-FLM step 45k). Design and decisions in `EXPERIMENT.md`
(seed 1 only, the hard subset only: user, 2026-12-14). Accuracy is the share of a fixed 1,000-problem subset of the
Countdown test set solved (488 with 3 numbers, 512 with 4), 256 sampling steps, EMA weights. Regenerate the tables with
`python experiments/tinygsm_self_corr_finetune_countdown/report.py`.

**Status (2026-12-15 07:15 EST): complete. 120 evaluations: 2 inits, then 6 runs x 3 checkpoints (500 / 1k / 1.5k);
DUO with 10 samplers, S-FLM with 2. Neither method gains from fine-tuning on its hard subset, with either loss. No
run beats its init beyond noise, and `sc` does not beat `ctrl` for DUO.**

- **DUO:** `sc` ties `ctrl`. Averaged over the 3 checkpoints, `sc` minus `ctrl` is -0.5 / +0.6 points under
  Evaluation 1 (T 1, w 0) and -0.1 / -0.7 under Evaluation 2 (T 1e-3, w 0), for tau 0.5 / 0.8. Each is under 1 SE. Under
  Evaluation 1, every fine-tuned DUO run averages 1.7-2.9 points below the init (37.4). Under Evaluation 2 they stay
  at the init's level (39.6).
- **S-FLM:** `sc` sits slightly above `ctrl`. It is higher in all 12 checkpoint x sampler cells, by +0.1 to +1.2
  points. Averaged over the checkpoints the gap is +0.7 (SE 0.4) under Evaluation 1 for both taus, and +0.4 / +0.6
  (SE 0.5) under Evaluation 2. The gain is not over the init. `ctrl` loses 1.3 / 0.8 points against the init and
  `sc` 0.2-0.6, so `sc` forgets less rather than improving. One seed; under 2 SE.
- **DUO evidence weights:**
  - `sampler.last_step_evidence` (Evaluation 1) moves accuracy by at most 0.6 points in any row. It only changes
    the last step.
  - `sampler.posterior_decode_weight` (Evaluation 2) never helps. The standard decode (w 0) scores best in all 10
    rows. w 0.4-0.5 costs 0.4-3.9 points and w 1 costs 1.2-3.7; the largest drop is `sc` tau 0.5 at 1k (40.7 at w 0,
    36.8-37.3 at w 0.4-0.5).
  - Unlike the TinyGSM `sc` runs, no DUO `sc` run here collapses (gamma 0.9, 1.5k steps), so there is nothing for
    posterior decoding to repair.
- **Best cell:** DUO `sc` tau 0.5 at 1k, Evaluation 2 w 0: 40.7, against the init's 39.6 (+1.1, SE 1.2). This is
  one draw and within noise.
- **Hardware check:** the DUO evals ran on two setups. The init and `sc` tau 0.8 used a G3 B200 at batch 32; `ctrl`
  and `sc` tau 0.5 used desa A5000s at batch 8, after G3 filled up.
  - The init's Evaluation 2 w 0 cell scored 39.6 on the B200 and 39.1 on an A5000 (paired -0.5, SE 1.3).
  - Only 6 of 1,000 responses are identical, and 84 % of problems have the same outcome.
  - So the setup changes the sampler's noise draws, and its effect equals one more independent draw.

## Noise

- **One cell is one noise draw** of the sampler. Its binomial SE is about 1.5 points.
- **Paired SE depends on the draws:** the SE of a difference between two cells on the same 1,000 problems is in
  parentheses in the tables. Per cell it is 0.5-1.2 points when both cells share hardware and batch size, which is
  the same draws. That covers S-FLM throughout, DUO `ctrl` vs `sc` tau 0.5, and DUO init vs `sc` tau 0.8. Otherwise
  it is 1.2-1.5. In the checkpoint-averaged summary the two ranges are 0.4-0.8 and 1.0-1.4. Per-cell differences
  under about 2-3 points are therefore not resolved with one seed.
- **Checkpoints share a run:** the 3 checkpoints of a run are correlated, so their agreement is weaker evidence than
  3 seeds would be.

## Summary: mean over the 3 checkpoints

Points. The paired SE is in parentheses, over the per-problem mean across the 3 checkpoints.

| method | sampler | arm | accuracy | minus init | minus ctrl |
|---|---|---|---:|---:|---:|
| DUO | e1 (T 1), w 0 | init | 37.4 | | |
| | | ctrl | 35.1 | -2.3 (1.4) | |
| | | sc tau 0.5 | 34.5 | -2.9 (1.3) | -0.5 (0.7) |
| | | sc tau 0.8 | 35.7 | -1.7 (0.8) | +0.6 (1.2) |
| DUO | e2 (T 1e-3), w 0 | init | 39.6 | | |
| | | ctrl | 39.8 | +0.2 (1.2) | |
| | | sc tau 0.5 | 39.7 | +0.1 (1.1) | -0.1 (0.7) |
| | | sc tau 0.8 | 39.2 | -0.4 (0.8) | -0.7 (1.0) |
| DUO | e2 (T 1e-3), w 0.45 | init | 38.6 | | |
| | | ctrl | 38.4 | -0.2 (1.2) | |
| | | sc tau 0.5 | 37.4 | -1.2 (1.1) | -1.0 (0.6) |
| | | sc tau 0.8 | 38.1 | -0.5 (0.7) | -0.3 (1.1) |
| S-FLM | e1 (top_k_v -1) | init | 34.4 | | |
| | | ctrl | 33.1 | -1.3 (0.6) | |
| | | sc tau 0.5 | 33.8 | -0.6 (0.7) | +0.7 (0.4) |
| | | sc tau 0.8 | 33.8 | -0.6 (0.7) | +0.7 (0.4) |
| S-FLM | e2 (top_k_v 1) | init | 33.9 | | |
| | | ctrl | 33.1 | -0.8 (0.6) | |
| | | sc tau 0.5 | 33.5 | -0.4 (0.7) | +0.4 (0.5) |
| | | sc tau 0.8 | 33.7 | -0.2 (0.7) | +0.6 (0.5) |

## DUO

Accuracy (%). The e1 columns are T 1.0 with greedy noise removal and `sampler.last_step_evidence` w. The e2 columns
are T 1e-3 with greedy noise removal and `sampler.posterior_decode_weight` w (`posterior_decode=True`; w 0 is the
standard decode).

| run | step | e1 w 0 | e1 0.4 | e1 0.45 | e1 0.5 | e1 1.0 | e2 w 0 | e2 0.4 | e2 0.45 | e2 0.5 | e2 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| init | 0 | 37.4 | 37.6 | 37.6 | 37.7 | 37.4 | 39.6 | 39.2 | 38.6 | 38.2 | 37.3 |
| ctrl | 500 | 35.0 | 35.5 | 35.5 | 35.5 | 35.5 | 40.0 | 38.6 | 38.5 | 38.9 | 37.3 |
| ctrl | 1000 | 35.5 | 35.9 | 35.9 | 35.9 | 35.7 | 40.1 | 38.3 | 38.2 | 38.6 | 37.3 |
| ctrl | 1500 | 34.7 | 35.2 | 35.2 | 35.2 | 35.2 | 39.4 | 38.7 | 38.5 | 39.0 | 37.0 |
| sc tau 0.5 | 500 | 34.8 | 35.1 | 35.1 | 35.1 | 35.1 | 39.4 | 38.1 | 38.1 | 38.2 | 37.0 |
| sc tau 0.5 | 1000 | 33.5 | 33.8 | 33.8 | 33.8 | 33.8 | 40.7 | 36.8 | 36.9 | 37.3 | 37.0 |
| sc tau 0.5 | 1500 | 35.3 | 35.5 | 35.5 | 35.6 | 35.7 | 39.0 | 36.6 | 37.1 | 36.7 | 37.8 |
| sc tau 0.8 | 500 | 36.9 | 37.1 | 36.9 | 37.0 | 36.6 | 39.1 | 38.2 | 38.1 | 38.1 | 37.1 |
| sc tau 0.8 | 1000 | 35.9 | 35.9 | 35.7 | 35.6 | 35.3 | 38.6 | 37.6 | 37.5 | 37.1 | 36.2 |
| sc tau 0.8 | 1500 | 34.2 | 34.8 | 34.8 | 34.6 | 34.5 | 39.8 | 38.3 | 38.6 | 38.1 | 38.2 |

`sc` minus `ctrl` (points; paired SE):

| arm | step | e1 w 0 | e1 0.4 | e1 0.45 | e1 0.5 | e1 1.0 | e2 w 0 | e2 0.4 | e2 0.45 | e2 0.5 | e2 1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sc tau 0.5 | 500 | -0.2 (0.8) | -0.4 (0.8) | -0.4 (0.8) | -0.4 (0.8) | -0.4 (0.8) | -0.6 (0.9) | -0.5 (0.6) | -0.4 (0.6) | -0.7 (0.6) | -0.3 (0.6) |
| sc tau 0.5 | 1000 | -2.0 (1.1) | -2.1 (1.1) | -2.1 (1.1) | -2.1 (1.1) | -1.9 (1.0) | +0.6 (1.1) | -1.5 (0.8) | -1.3 (0.8) | -1.3 (0.8) | -0.3 (0.9) |
| sc tau 0.5 | 1500 | +0.6 (1.2) | +0.3 (1.2) | +0.3 (1.2) | +0.4 (1.2) | +0.5 (1.2) | -0.4 (1.1) | -2.1 (1.1) | -1.4 (1.0) | -2.3 (1.0) | +0.8 (1.0) |
| sc tau 0.8 | 500 | +1.9 (1.4) | +1.6 (1.4) | +1.4 (1.4) | +1.5 (1.4) | +1.1 (1.4) | -0.9 (1.2) | -0.4 (1.3) | -0.4 (1.3) | -0.8 (1.3) | -0.2 (1.3) |
| sc tau 0.8 | 1000 | +0.4 (1.4) | +0.0 (1.5) | -0.2 (1.5) | -0.3 (1.5) | -0.4 (1.5) | -1.5 (1.2) | -0.7 (1.3) | -0.7 (1.3) | -1.5 (1.3) | -1.1 (1.3) |
| sc tau 0.8 | 1500 | -0.5 (1.5) | -0.4 (1.5) | -0.4 (1.5) | -0.6 (1.5) | -0.7 (1.5) | +0.4 (1.3) | -0.4 (1.3) | +0.1 (1.3) | -0.9 (1.3) | +1.2 (1.2) |

3 / 4 numbers (%), e2 w 0: init 67.4 / 13.1; `ctrl` 67.2-67.8 / 12.7-14.1; `sc` tau 0.5 66.0-67.8 / 13.3-14.8;
`sc` tau 0.8 65.8-68.6 / 12.3-13.5. No arm moves the 4-number problems, which are the hard ones.

## S-FLM

Accuracy (%). Both columns use the exact velocity and a greedy last step: e1 has top_k_v -1 (the average over the
vocabulary), e2 has top_k_v 1.

| run | step | e1 | e2 |
|---|---|---|---|
| init | 0 | 34.4 | 33.9 |
| ctrl | 500 | 33.6 | 33.1 |
| ctrl | 1000 | 33.0 | 33.2 |
| ctrl | 1500 | 32.6 | 33.1 |
| sc tau 0.5 | 500 | 34.3 | 33.8 |
| sc tau 0.5 | 1000 | 33.3 | 33.5 |
| sc tau 0.5 | 1500 | 33.7 | 33.2 |
| sc tau 0.8 | 500 | 34.0 | 34.0 |
| sc tau 0.8 | 1000 | 34.2 | 33.3 |
| sc tau 0.8 | 1500 | 33.1 | 33.8 |

`sc` minus `ctrl` (points; paired SE):

| arm | step | e1 | e2 |
|---|---|---|---|
| sc tau 0.5 | 500 | +0.7 (0.6) | +0.7 (0.6) |
| sc tau 0.5 | 1000 | +0.3 (0.6) | +0.3 (0.7) |
| sc tau 0.5 | 1500 | +1.1 (0.8) | +0.1 (0.8) |
| sc tau 0.8 | 500 | +0.4 (0.5) | +0.9 (0.7) |
| sc tau 0.8 | 1000 | +1.2 (0.6) | +0.1 (0.8) |
| sc tau 0.8 | 1500 | +0.5 (0.9) | +0.7 (0.9) |

3 / 4 numbers (%), e2: init 62.3 / 6.8; `ctrl` 60.5-60.9 / 6.8-7.0; `sc` tau 0.5 61.5-61.7 / 6.1-7.4; `sc` tau 0.8
60.2-62.7 / 6.6-7.6.

## Where each cell ran

| cells | hardware | eval batch |
|---|---|---|
| DUO init, `sc` tau 0.8; all S-FLM | ch2263 G3 B200 (g3-compute-17) | 32 |
| DUO `ctrl`, `sc` tau 0.5 | desa A5000 (kuleshov-compute-03), one job per cell | 8 |
| hardware check: DUO init e2 w 0 (`outputs/<NAME>/hw_check/`) | desa A5000 | 8 |

The trainings ran as follows: DUO `ctrl` and `sc` tau 0.5 on 2 desa A6000s at per-GPU batch 32; DUO `sc` tau 0.8 and
all S-FLM runs on 1 B200 at batch 64. All used accumulation 8 and global batch 512. The settings each cell actually
used were spot-checked from its results.json: sampler dict, checkpoint and step.
