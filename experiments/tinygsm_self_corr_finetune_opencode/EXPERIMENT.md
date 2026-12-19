# tinygsm_self_corr_finetune_opencode

**Question** (setup.md). Starting from the TinyGSM release already fine-tuned on OpenCoder, how much does
self-correction fine-tuning (sc) improve pass@1 on HumanEval and on the 1,000 held-out OpenCoder problems over a plain
SFT continuation (ctrl), on all of OpenCoder and on the model's own pass@5 = 0 hard subset? How do the DUO evidence
weights `sampler.last_step_evidence` (Evaluation 1) and `sampler.posterior_decode_weight` (Evaluation 2) change the result?

**Hypothesis.** As in ../tinygsm_self_corr_finetune_countdown/EXPERIMENT.md: sc gains over ctrl mainly on the hard
subset; DUO sc at gamma 1 may collapse under the standard decode and recover under posterior decoding.

## Design

| | |
|---|---|
| methods | DUO, S-FLM (sphere-DiT, truncated adaptive schedule). MDLM and AR have no OpenCoder SFT checkpoint, so they are not run (user, 2026-12-14) |
| init (`INIT_CKPT` = `training.finetune_path`) | seed 1 of `experiments/tinygsm_opencode_finetune` (s-flm checkout), latest converged checkpoint = the hard subset's: DUO `duo_seed1/.../ep677_step151875_val0.1047.ckpt`, S-FLM `sfm_seed1/.../ep454_step101250_val0.4174.ckpt`, read from the desa backup `/share/desa/nfs02/sc3379/sfm_home/outputs/tinygsm_opencode_finetune/` (not on HF) |
| data | `all`: `data=opencoder data.heldout_size=1000` (the SFT cache); `hard`: HF `FrankCCCCC/self_corr_data_cache` `tinygsm_pretrained/opencode_finetune/hard_k5/<m>` (DUO 35,225 rows, S-FLM 56,843), downloaded to `/share/desa/nfs02/sc3379/sfm_home/self_corr_data_cache` |
| arms | `ctrl`; `sc_g-<gamma>_t-<tau>`: `training.self_correction=True`, target argmax, ramp [0, 0], gamma {1.0, 0.9} x tau {0.5, 0.8, 1.0} |
| seeds | {1, 2, 3}, all from the same seed-1 init |
| recipe | 30k steps, LR 1e-4 constant after a 2.5k-step warmup, AdamW 0.9 / 0.999, wd 0, batch 512, seq 512, SmolLM-135M tokenizer, bf16, EMA 0.9999 continued from the init (num_updates = its SFT steps), a checkpoint every 5k steps |
| runs | launched: 2 methods x 2 data x 7 arms x 3 seeds = 84; **running since 2026-12-14 15:50 (user): 6** = DUO, S-FLM x {ctrl, sc_g-0.9_t-0.5, sc_g-0.9_t-0.8}, hard subset, seed 1 |

Evaluation (user, 2026-12-14: 256 sampling steps only): pass@1 (`mode=code_eval`) on HumanEval (`data=humaneval`, 164
problems) and on the held-out OpenCoder problems (`data=opencoder-heldout data.heldout_size=1000`), EMA weights, at step 0
(the init) and 5k / 10k / 20k / 30k:

| sampler | S-FLM | DUO |
|---|---|---|
| e1 | exact velocity, top_k_v = -1, greedy last step | T 1.0, greedy noise removal, `sampler.last_step_evidence` w |
| e2 | exact velocity, top_k_v = 1, greedy last step | T 1e-3, greedy noise removal, `sampler.posterior_decode_weight` w (`posterior_decode=True`; w 0 = False) |

w in {0, 0.4, 0.45, 0.5, 1.0}.

## Code

`sweep.py` (orchestration only), as for Countdown: `--stage train` submits one 2-GPU job per run
(`scripts/train/code/<m>.sh`, sc and checkpoint settings as Hydra overrides); `--stage eval` submits one 1-GPU job per
run that evaluates every checkpoint x sampler x test set (`scripts/sample/code/<m>.sh`), waiting for the run's training
job while it is queued. Outputs: `outputs/tinygsm_self_corr_finetune_opencode/<run>/{checkpoints,
eval/c-<step>/<sampler>_<humaneval|heldout>/results.json}`.

Notes: this worktree lacks the s-flm checkout's `_last_refit_step` guard (see the Countdown EXPERIMENT.md).

## Commands (from the repo root, sfm env, login node)

```bash
python experiments/tinygsm_self_corr_finetune_opencode/sweep.py --stage train   # 84 training jobs
python experiments/tinygsm_self_corr_finetune_opencode/sweep.py --stage eval    # 84 + 2 eval jobs (after their training)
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

2026-12-16 - 2026-12-18: trainings done (30k steps each): S-FLM ctrl Dec 16 09:38, DUO ctrl 12:34, DUO sc t0.5 21:03,
S-FLM sc t0.5 22:47, DUO sc t0.8 Dec 17 03:19, S-FLM sc t0.8 Dec 18 04:20 (all on kuleshov-compute-02). Eval jobs
finished: DUO ctrl Dec 18 08:14, DUO sc t0.5 16:21, DUO sc t0.8 22:56, S-FLM sc t0.5 23:41, S-FLM ctrl Dec 19 01:08.
S-FLM e1 on an A6000 (batch 16): ~9.6 min per batch, ~10 h per held-out cell (A5000, batch 8: ~13 h).

2026-12-19 ~01:15 (user: prioritize OpenCoder held-out, deprioritize all other jobs): 744746 (held, another
experiment) set to nice 1000; nothing else of the user's was queued. 01:30 (user: "stop pending evaluations for >= 10k
training steps checkpoints"; then: "eval for checkpoints <= 10k training steps, it means eval 5k and 10k"): the only
eval left was S-FLM sc t0.8 (979918), mid c-10000 e1_heldout; watcher job 247372 (replacing 247276, which would have
stopped it before the 10k e2 cells) scancels 979918 once c-10000 e2_heldout's results.json exists (or a c-20000 cell
starts). Not evaluated, by the user's choice: S-FLM sc t0.8 c-20000 and c-30000 (all 4 cells each). A rerun of
`sweep.py --stage eval` would resubmit them.

2026-12-19 05:05: watcher 247372 scancelled 979918 right after S-FLM sc t0.8 c-10000 e2_heldout was written (all
8 cells of 5k / 10k present, no c-20000 started). **Complete: 304 evaluations** (both inits, every checkpoint of the
other 5 runs, S-FLM sc t0.8 at 5k / 10k). RESULTS.md + report.py written (report.py run on a compute node:
`srun -p default_partition --constraint=avx2`).

2026-12-19 ~05:30 (user): 744746 nice back to 0; no S-FLM sc t0.8 20k / 30k evals; no tau 1.0 runs. Hardware check
submitted (sbatch 256424, kuleshov-compute-02): S-FLM init e2 held-out on an A6000 at batch 16 (stored cell: A5000,
batch 8, 23.3), output `outputs/<NAME>/hw_check/m-sfm_init_c-0_e2_heldout_a6000/`, to see whether the S-FLM sc (A6000)
vs init / ctrl (A5000) gap carries a hardware offset.
2026-12-19 10:15: hardware check done (256424, 09:36-10:15, 37 min): A6000 batch 16 24.5 vs A5000 batch 8 23.3
(paired +1.2, SE 1.1; 88.6 % same outcome). Against this A6000 init, S-FLM sc e2 is +1.7 / +1.6 at 5k (SE 0.7),
+0.4 / -0.5 at 10k: sc ties the init (RESULTS.md revised: no longer "above init"); sc > ctrl unchanged.
