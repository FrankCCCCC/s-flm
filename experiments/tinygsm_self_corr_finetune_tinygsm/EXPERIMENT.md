# tinygsm_self_corr_finetune_tinygsm

Spec: `setup.md`. Orchestration: `sweep.py` (EPFL Run:AI, project `lidiap-alignai-yctang`). Report: `report.py` ->
`RESULTS.md`.

## Question

How much does self-correction fine-tuning add over SFT (the original loss) when the released TinyGSM checkpoints are
fine-tuned on TinyGSM and on its pass@5 = 0 hard subset, measured by GSM8K test accuracy (mean over 3 seeds)? And how
do `sampler.last_step_evidence` and `sampler.posterior_decode_weight` change DUO's accuracy?

## Runs: `m-<method>_d-<data>_a-<arm>_s-<seed>`, seeds 1, 2, 3

| data | methods | arm | cells |
|---|---|---|---:|
| all (TinyGSM) | DUO, S-FLM, MDLM, AR | `ctrl` (original loss) | 4 |
| hard (pass@5 = 0) | DUO, S-FLM | `ctrl` | 2 |
| all, hard | DUO, S-FLM | `sc_g-<gamma>_t-<tau>`, gamma {1.0, 0.9, 0.5} x tau {0.5, 0.8, 1.0} | 36 |

42 cells x 3 seeds = 126 runs. Each: `FINETUNE_PATH` = the released checkpoint (its EMA weights, EMA num_updates
continued), LR 1e-4, 30k steps, global batch 512, seq 512, bf16, EMA 0.9999, checkpoint every 5k. `sc`:
SELF_CORRECTION True, target argmax, ramp [0, 0]. MDLM and AR have no hard subset in
`FrankCCCCC/self_corr_data_cache`: all data only.

## Metric

GSM8K test (1319), EMA weights, at checkpoint steps 0 (the release, run `m-<method>_init`, one eval shared by the
seeds), 5k, 10k, 20k, 30k; sampling steps 4, 8, 16, 32, 64, 128, 180, 1024 (AR: none). Results:
`<run>/eval/c-<step>/<sampler>_n-<sampling steps>/results.json`.

- `e1`: S-FLM exact velocity over all words; DUO / MDLM T 1.0, greedy noise removal; AR T 1.0.
  DUO: `e1_w-<w>`, `sampler.last_step_evidence` w in {0, 0.4, 0.45, 0.5, 1.0}.
- `e2`: S-FLM top-1 velocity; DUO / MDLM T 1e-3, greedy noise removal; AR T 1e-3, greedy.
  DUO: `e2_w-<w>`, `sampler.posterior_decode_weight` w (`sampler.posterior_decode` off at w = 0).

## Compute

- Env: `prep_env.sh` (conda `sfm` on scratch: torch 2.7.0+cu128, flash_attn 2.8.3.post1). Data: `prep_data.sh`.
- One Run:AI job per run, 1 A100 80 GB: per-GPU batch 32 x accumulation 16 (global batch 512). The job also
  evaluates its checkpoints on the same GPU as they are saved (180 sampling steps of each checkpoint first, the other
  step counts after the last checkpoint), because the Run:AI login lasts 1 h and nothing can be submitted later.
- Measured Dec 8 (training alone, micro-batches of 32): AR 6.25 it/s, S-FLM 4.8, DUO 4.0 -> 30k steps in ~21 / 28 /
  33 h; 13 jobs ran at once (the project has 3 deserved GPUs, the rest is over quota and preemptible).
- `trainer.val_check_interval=10_000` counts micro-batches here: a validation (500 batches) every 625 steps.
- Disk: a checkpoint is 2.7 GB; a run keeps its 6 step checkpoints, `best` and `last.ckpt`.

## Log

- Dec 8: the 126 run jobs were submitted (00:25 CET) under the names `tgsc-d-<data>-m-<method>-a-<arm>-s-<seed>` with
  an earlier job script; the login expired before they could be resubmitted, so their scripts (`jobs/`) were
  rewritten in place for the runs above while the jobs waited for the prep (`sweep.py`'s `job_name` keeps those
  names). The prep ran inside the job `tgsc-init-m-ar-k0-e2`.
- Dec 8: the first attempt of the jobs that started before 02:13 CET failed at import (no `flash_attn`); they restarted
  on the fixed env. The four step-0 jobs (`tgsc-init-m-<method>-k0-e1`) ran before the fix and have no results:
  `python sweep.py --stage eval` resubmits them (needs a login).
- Dec 17: on request, only the 180-step evaluations are still run (`TODO_STEPS` in `sweep.py`); the results of the
  other step counts obtained before stay in `RESULTS.md`, so those tables are partial.
- Dec 17 (22:21 CET): the jobs became workers (`worker.sh`): each runs the first task of `jobs/tasks.txt` that has work
  left and that no other job runs, in the order S-FLM hard, DUO hard, S-FLM full. Replacing the job scripts on NFS for
  this killed the running jobs once ("Stale file handle", one of their two retries).
- Dec 17-18: 31 of the 62 jobs then queued failed three times on node gpu010 (lost GPU) and were not replaced; the 29
  others finished all runs.
- Dec 18 (15:25 CET): the `checkpoints/` folders of the 45 runs that had finished before Dec 17 (all controls, DUO sc on
  full data) were removed from scratch, not by `backup.py` (its log has no upload); their results are kept.
- Dec 19 (16:34 CET): all runs done: every run has its 180-step results at 5k, 10k, 20k, 30k, 3 seeds per cell; the 81
  other runs (S-FLM sc, DUO sc on hard) still have their checkpoints.
