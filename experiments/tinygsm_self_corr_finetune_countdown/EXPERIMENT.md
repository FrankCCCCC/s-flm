# tinygsm_self_corr_finetune_countdown

**Question** (setup.md). Starting from the TinyGSM release already fine-tuned on Countdown, how much does self-correction
fine-tuning (sc) improve Countdown accuracy over a plain SFT continuation (ctrl), on all of Countdown and on the
model's own pass@5 = 0 hard subset? How do the DUO evidence weights `sampler.last_step_evidence` (Evaluation 1) and
`sampler.posterior_decode_weight` (Evaluation 2) change the result?

**Hypothesis.** sc gains over ctrl on the hard subset and gains less, or nothing, on all of Countdown. The TinyGSM
analogue found S-FLM sc gains and DUO collapses at gamma 1, with posterior decoding (w ~ 0.45) rescuing DUO's NELBO runs.

## Design

| | |
|---|---|
| methods | DUO, S-FLM (sphere-DiT, truncated adaptive schedule). MDLM and AR have no Countdown SFT checkpoint, so they are not run (user, 2026-12-14) |
| init (`INIT_CKPT` = `training.finetune_path`) | seed 1 of `experiments/tinygsm_countdown_finetune` (s-flm checkout), latest converged checkpoint = the hard subset's: DUO `duo_seed1/.../ep1609_step67500_val0.3577.ckpt`, S-FLM `sfm_seed1/.../ep1073_step45000_val1.1651.ckpt`, read from the desa backup `/share/desa/nfs02/sc3379/sfm_home/outputs/tinygsm_countdown_finetune/` (not on HF) |
| data | `all`: `data=countdown` (21,191 train rows, the SFT cache); `hard`: HF `FrankCCCCC/self_corr_data_cache` `tinygsm_pretrained/countdown_finetune/hard_k5/<m>` (DUO 1,578 rows, S-FLM 955), downloaded to `/share/desa/nfs02/sc3379/sfm_home/self_corr_data_cache` |
| arms | `ctrl`; `sc_g-<gamma>_t-<tau>`: `training.self_correction=True`, target argmax, ramp [0, 0], gamma {1.0, 0.9} x tau {0.5, 0.8, 1.0} |
| seeds | {1, 2, 3}, all from the same seed-1 init |
| recipe | 1.5k steps, LR 1e-4 constant after a 125-step warmup (user, 2026-12-14: 2.5k would never finish), AdamW 0.9 / 0.999, wd 0, batch 512, seq 512, SmolLM-135M tokenizer, bf16, EMA 0.9999 continued from the init (num_updates = its SFT steps, 67.5k / 45k), checkpoints at 500 / 1k / 1.5k |
| runs | launched: 2 methods x 2 data x 7 arms x 3 seeds = 84; **running since 2026-12-14 15:50 (user): 6** = DUO, S-FLM x {ctrl, sc_g-0.9_t-0.5, sc_g-0.9_t-0.8}, hard subset, seed 1 |

Evaluation (user, 2026-12-14): Countdown accuracy (`mode=countdown_eval`) on a fixed 1,000-problem test subset stratified
by the number of given numbers (`data=countdown-test data.test_size=1000`, seed 42), 256 sampling steps only, EMA
weights, at step 0 (the init) and 500 / 1k / 1.5k:

| sampler | S-FLM | DUO |
|---|---|---|
| e1 | exact velocity, top_k_v = -1, greedy last step | T 1.0, greedy noise removal, `sampler.last_step_evidence` w |
| e2 | exact velocity, top_k_v = 1, greedy last step | T 1e-3, greedy noise removal, `sampler.posterior_decode_weight` w (`posterior_decode=True`; w 0 = False) |

w in {0, 0.4, 0.45, 0.5, 1.0}. Cells: DUO 10 samplers, S-FLM 2, per checkpoint; 43 x 3 + 1 checkpoints per method.

## Code

`sweep.py` (orchestration only): `--stage train` submits one 2-GPU job per run (`scripts/train/countdown/<m>.sh`
unchanged; the sc and checkpoint settings are Hydra overrides through the script's `"$@"`, as in the SFT sweep);
`--stage eval` submits one 1-GPU job per run that evaluates every checkpoint x sampler of it
(`scripts/sample/countdown/<m>.sh`, sampler settings as overrides), with `--dependency=afterany:<training job>` while the
training job is queued. Outputs: `outputs/tinygsm_self_corr_finetune_countdown/<run>/{checkpoints, eval/c-<step>/<sampler>/results.json}`.

Notes:
- This worktree's `noise_schedules.py` lacks the s-flm checkout's uncommitted `_last_refit_step` guard, so S-FLM's
  adaptive schedule refits once per micro-batch on a refit step (accumulate_grad_batches times). So every training
  job runs on 2 A6000s with per-GPU batch 32 (accumulation 8; kuleshov-compute-03's A5000s are excluded from training)
  and the arms stay comparable; the SFT that made the init refit once per step.
- The training script validates every epoch; an epoch of the hard subsets is 2-3 optimizer steps.

## Commands (from the repo root, sfm env, login node)

```bash
python experiments/tinygsm_self_corr_finetune_countdown/sweep.py --stage train   # 84 training jobs
python experiments/tinygsm_self_corr_finetune_countdown/sweep.py --stage eval    # 84 + 2 eval jobs (after their training)
```

Rerunning either stage submits only what is neither queued nor done.

## GPU allocation and wall clock

desa partition (kuleshov-compute-02, 10x A6000 48 GB; kuleshov-compute-03, 10x A5000 24 GB; desa-compute-01 excluded).

Measured on A6000s (smoke test and the first runs):

| | speed | per run / per eval job |
|---|---|---|
| training, 2 GPUs, per-GPU batch 32, accumulation 8 | ctrl 1.8 micro-batches/s (4.5 s/step); sc 1.4 (DUO) - 1.8 (S-FLM) (4.4-5.8 s/step) | Countdown 1.5k steps: ~2-2.5 h, on the hard subsets + ~1 h (an epoch is 2-4 steps; validation + best.ckpt save ~6 s each); OpenCoder 30k steps: ~37-49 h |
| eval, 1 GPU, batch 16 | DUO 0.33 s per sampling step per batch; S-FLM e2 ~0.23, e1 (float64 full-vocabulary velocity) 1.6 | Countdown (1,000 problems, 256 steps): DUO ~1.5 h per sampler, S-FLM e1 ~7 h, e2 ~1 h per checkpoint; OpenCoder (1,164 problems): DUO ~1.7 h per sampler, S-FLM e1 ~8 h |

Totals (A6000-hours): Countdown training ~0.4k, evals ~3k (DUO eval job ~45 h: 3 checkpoints x 10 samplers; S-FLM ~25 h);
OpenCoder training ~6.7k, evals ~4.6k (DUO eval job ~68 h: 4 x 10 x 2 test sets; S-FLM ~38 h). Training uses only
kuleshov-compute-02 (5 runs at a time): Countdown ~2 days, OpenCoder ~4 weeks after it; evals also use
kuleshov-compute-03. With both nodes to ourselves, everything ends in roughly 5 weeks; the nodes are shared.

Priority (`nice`, set by hand after submission, not by sweep.py): the OpenCoder training jobs have `nice=500`, so the
Countdown runs and every eval job (both experiments) start before them.

## Log

Smoke test (2026-12-14, desa job 979147, 2x A6000; few steps, outputs in the session scratchpad): for both tasks and
both methods, sc on the hard subset and ctrl on all data from the four inits load, train and save step checkpoints;
the EMA counter continues the init's (67,500 -> 67,504; 45,000 -> 45,030; 151,875 -> 151,879; 101,250 -> 101,254);
the resolved config has the sc settings, 125-step warmup (Countdown), accumulation 8. Evals of the smoke checkpoints
at 4 sampling steps ran for every sampler type (DUO e1 w 0.45 -> `last_step_evidence=0.45`, e2 w 0.45 ->
`posterior_decode=True, posterior_decode_weight=0.45`; S-FLM top-1 and full-vocabulary velocity) on the Countdown
1,000-problem subset (built here: `countdown_test1000_HuggingFaceTB__SmolLM-135M`, 488 / 512 problems with 3 / 4
numbers) and on HumanEval (cache `humaneval_HuggingFaceTB__SmolLM-135M` built here) / the OpenCoder held-out set.

2026-12-14 15:24 (user /goal: launch): `--stage train` of both experiments (84 + 84 jobs; Countdown 979623-979708,
OpenCoder 979709-979794), then `nice=500` on the OpenCoder training jobs; 15:26 `--stage eval` of both (86 + 86 jobs,
each run's after its training job; the two init jobs per experiment start at once). Submission logs: `logs/submit_*.txt`.

2026-12-14 15:38: the smoke test finished (all checks passed). The four init eval jobs run on kuleshov-compute-03
(A5000, batch 8, 256 steps): DUO 22.6 s per batch on Countdown (~47 min per sampler on the 1,000 problems: the smoke
test's 4-step timing overstated DUO's per-step cost), S-FLM e1 360 s per batch (~12.5 h per 1,000 problems). The first
training run (Countdown DUO ctrl all, seed 1) trains at 1.8 micro-batches/s on kuleshov-compute-02.

2026-12-14 ~15:45-15:50 (user: "only seed 1, (gamma 0.9, tau 0.5), (gamma 0.9, tau 0.8) and the corresponding ctrl for DUO
and S-FLM, 6 runs, cancel the other training jobs"; data = the hard subset, both experiments: AskUserQuestion):
scancel of the other runs' training jobs and of their eval jobs (which could only fail without checkpoints): 288 jobs
(seeds 2-3, gamma 1.0, tau 1.0; one was running: Countdown DUO all sc_g-1.0_t-0.5, ~10 min in), then 24 (the `all`
runs; 2 running: Countdown DUO all ctrl and sc_g-0.9_t-0.5).
Kept: 6 trainings + 6 eval jobs here, and the init eval jobs. sweep.py now defines only these 6 runs (SEEDS, DATA,
GAMMAS, TAUS), so a rerun does not resubmit the cancelled ones; setup.md is unchanged. The OpenCoder trainings' nice
was reset to 0 (with 6 runs it is the critical path). Partial outputs of the cancelled `d-all` runs are left in
`outputs/<NAME>/` (last.ckpt + best.ckpt, no step checkpoint).

2026-12-14 ~16:00 (user: "you can use both desa and ch2263 on unicorn and g3"; "prioritize countdown training and eval
first"): the OpenCoder trainings' nice is back at 500. nlplarge (8x A100) and G3's B200 node were fully allocated;
ch2263's QoS claire gives the group one B200 at a time and preempts QoS g3 jobs. On a B200 S-FLM e1 takes ~13 min per
checkpoint (desa A5000 ~12.5 h) and DUO ~5 min per sampler (~47 min), so the Countdown evals move to G3 (user OK, after
a test job there passes: cancel the 8 desa Countdown eval jobs, incl. the 2 running init ones). `sweep.py --site g3`:
`--stage sync` copies the code (CODE) and the test cache to `/home/ch2263/syc_workspace/s-flm-sctask` (ch2263 cannot
read desa); `--stage eval --site g3` pushes a run's checkpoints, once its training on desa is done, to g3-compute-17's
`/scratch/ch2263/syc_workspace/sctask/<NAME>/<run>/` (rsync through a CPU srun step on the node; ch2263's /home has a
quota that broke multi-GB writes on 2026-12-07) and submits the run's eval job there (QoS claire, 1 B200, batch 32,
--requeue; each cell skips itself if its results.json exists); `--stage pull` copies the results.json files back to
`outputs/<NAME>/`. Env: desa's sfm env (conda-pack) at `/scratch/ch2263/envs/sfm` on the node, HF cache
`s-flm-tgsft_hf` (offline), both from tinygsm_countdown_finetune.
16:05: the G3 test job (236906, B200: DUO e2 w 0.45 and S-FLM e1 on the two inits, 4 sampling steps, 1,000 problems)
passed (36 s per cell). The 8 desa Countdown eval jobs were cancelled (2 running init jobs, no cell finished; 6
pending) and the init evals resubmitted on G3 (236918 DUO, 236921 S-FLM). 4 of the 6 trainings could not start on desa
(kuleshov-compute-02: GPUs free, all 64 CPUs held by other users' jobs; no start estimate), so (user OK) they were
cancelled there and submitted on G3 with `--stage train --site g3` (236948 DUO sc t0.8, 236949 S-FLM ctrl, 236950 S-FLM
sc t0.5, 236951 S-FLM sc t0.8): 1 B200, per-GPU batch 64, accumulation 8 (as the A6000 runs), checkpoints on the
node's /scratch, the run's eval cells in the same job after training. So the three S-FLM arms share one hardware
setup; DUO's ctrl and sc t0.5 train on desa A6000s (2 x 32), DUO sc t0.8 on a B200 (1 x 64): same batch, steps and
accumulation, other data order and numerics. The two desa DUO runs are evaluated on G3 (`--stage eval --site g3`) once
their training ends.

2026-12-14 17:07 / 17:28: the G3 init evals finished (DUO 59 min for 10 cells, S-FLM 20 min for e1 + e2). ~18:35: DUO sc
t0.8 (236948, started 17:28) finished training on the B200 in ~1.1 h (4.1 it/s); its evals run in the same job at ~5.3 min per cell.
19:12 / 19:29: desa DUO ctrl (979631, 3 h 23 min) and sc t0.5 (979635, 3 h 40 min) reached step 1,500 (~70 min per
500 steps on the A6000s). 20:10: `--stage eval --site g3` pushed their 6 checkpoints to the G3 node's /scratch and
submitted their eval jobs (237391 ctrl, 237399 sc t0.5; 30 cells each, ~2.7 h each). G3 runs one job at a time, so what
is left (the rest of 236948, the 3 S-FLM trainings with their evals, these 2 eval jobs) is ~14 h of serial work.

2026-12-14 21:33: 236948 finished (DUO sc t0.8: all 30 cells, pulled). After it, every B200 on g3-compute-17 (and every
G3 GPU) was held by jobs that QoS claire cannot preempt; Slurm's start estimate for the next job: Dec 15 21:47.
~22:40 (user, AskUserQuestion: move the DUO evals to desa): the G3 eval jobs 237391 / 237399 were cancelled, and the 60
DUO cells of ctrl and sc t0.5 submitted as one 1-GPU job per cell on kuleshov-compute-03's A5000s (batch 8;
`--stage eval --per-cell`, jobs 990553-990618; ~30-45 s per batch, 1-1.5 h per cell, 8 at a time at first).
sweep.py: `--per-cell`; eval jobs exclude kuleshov-compute-02 (A6000; its CPUs are full) so every desa cell runs on an
A5000; a run trained in a G3 job is no longer given a desa eval job (it used to get one with a G3 job id as dependency).
So the DUO evals mix hardware: init and sc t0.8 on a B200 (batch 32), ctrl and sc t0.5 on A5000s (batch 8).
Hardware check (990620): DUO init e2 w 0 again on an A5000 at batch 8 (outputs/<NAME>/hw_check/), to compare with the
B200 cell (39.6). The 3 S-FLM trainings (+ their evals) stay queued on G3, so all S-FLM arms share one hardware setup.

2026-12-14 22:58 - 2026-12-15 06:35: the G3 node freed up early (its start estimate had been Dec 15 21:47); the three
S-FLM runs trained and evaluated in turn (236949 / 236950 / 236951, ~2.5 h each). The 60 desa cells ended 07:10
(e1 ~48 min, e2 w 0 ~55 min, e2 w > 0 ~1.4 h per cell on an A5000); the hardware check gave 39.1 (B200: 39.6).
2026-12-15 07:15: complete (120 cells), RESULTS.md written (tables: `report.py`), hourly cron deleted. Verdict: no gain
from fine-tuning on the hard subset with either loss; DUO sc ties ctrl; S-FLM sc above ctrl by +0.4 to +0.7 on
average (it forgets less), under 2 SE; posterior decoding (w > 0) never beats w 0.

2026-12-19 (user yes): deleted the leftover folders of the 3 cancelled `d-all` runs (DUO ctrl, sc_g-0.9_t-0.5,
sc_g-1.0_t-0.5; last.ckpt + best.ckpt + logs, ~7.6 GB; the g0.9 one had logs only).
