# tinygsm_self_corr_finetune_tinygsm_sampling_steps

/goal (user, 2026-12-20): GSM8K test accuracy against the number of sampling steps {4, 8, 16, 32, 64, 128, 180,
1024}, samplers e1 and e2, mean over 3 seeds, for 8 checkpoints of `../tinygsm_self_corr_finetune_tinygsm`; one
paper figure per (model, sampler), in the notation of `writeups/icml_2027_self_corr_dlm`. Figures:
`visualization/tinygsm_acc_vs_sampling_steps.py` (user: visualization scripts go in `visualization/`).

## Configurations (`sweep.py` CONFIGS)

10k fine-tuning steps from the TinyGSM release; Full = TinyGSM, Hard = the model's pass@5 = 0 subset; SC = self-correction
training with gamma 1.0, schedule-sampling tau 0.5 (DUO) / 1.0 (S-FLM), as in the paper's Table `tab:tinygsm_acc` (the
/goal asked tau 0.5 for S-FLM too; user, Dec 20: "tau=1.0 for S-FLM SC, follow the paper"); w = posterior decoding
weight (DUO e1: `sampler.last_step_evidence`, e2: `sampler.posterior_decode_weight`, as in that Table).

| # | model | configuration (legend) | runs | w |
|---|---|---|---|---|
| 1 | DUO | Pre-trained | `m-duo_init` (the release, one evaluation) | 0 |
| 2 | DUO | SC, Hard subset | `m-duo_d-hard_a-sc_g-1.0_t-0.5_s-{1,2,3}` | 0.5 |
| 3 | DUO | SFT, Hard subset | `m-duo_d-hard_a-ctrl_s-{1,2,3}` | 0 |
| 4 | DUO | SFT, Full data | `m-duo_d-all_a-ctrl_s-{1,2,3}` | 0 |
| 5 | S-FLM | Pre-trained | `m-sfm_init` (the release, one evaluation) | - |
| 6 | S-FLM | SFT, Full data | `m-sfm_d-all_a-ctrl_s-{1,2,3}` | - |
| 7 | S-FLM | SFT, Hard subset | `m-sfm_d-hard_a-ctrl_s-{1,2,3}` | - |
| 8 | S-FLM | SC, Hard subset | `m-sfm_d-hard_a-sc_g-1.0_t-1.0_s-{1,2,3}` | - |

"3 seeds" = the 3 fine-tuning seeds (every evaluation samples with seed 1); the pre-trained checkpoint has one
evaluation, as in the source experiment. Samplers: setup.md of the source experiment (e1: S-FLM exact velocity over
all words, DUO T 1; e2: S-FLM top-1 velocity, DUO T 1e-3; greedy last step).

## Where the numbers come from

- EPFL (Run:AI, A100 / H100), copied by the user to
  `/share/desa/nfs01/sc3379/workspace/research/sfm_output/tinygsm_self_corr_finetune_tinygsm` (`sweep.SRC`):
  every cell of 1-7; the 180-step cells of 8. `sweep.result` reads EPFL's first.
- Here (`sweep.py`, unicorn `gpu` partition, `outputs/<this name>/`): the 42 other cells of 8 (3 seeds x 2 samplers x
  7 step counts), each as soon as its checkpoint is copied; also all of 5, evaluated before EPFL's copy arrived (not
  plotted since EPFL's did: e1 within 1.1 points, e2 up to 1.0 lower here).
- Pipeline check (`sweep.py --check`, `outputs/<this name>/check/`): 4 stored EPFL cells re-run here.

## Compute

One 1-GPU job per cell, `gpu` partition (preemptible, `--requeue`), batch 32 as on EPFL. S-FLM e1 computes the
velocity over the 49k words in float64: ~20x slower on an RTX A6000 than an A100 (memory
`sflm-e1-tinygsm-slow-on-a6000`), so its 128- and 1024-step cells need an A100 / H100 / H200 / B200 (1024 steps:
~2.5 h on EPFL's GPUs, ~57 h on an A6000); the rest runs on any 48 GB GPU (longest: S-FLM e2 1024 steps, ~4 h on an
A6000). A tick job (`tick.sh`: `sweep.py` every 10 min) submits cells as checkpoints arrive, then draws the
figures (`visualization/tinygsm_acc_vs_sampling_steps.py` -> `figs/`).

## Log

- Dec 20 15:30 EST: the copy (8 rsync streams of ~2 MB/s, one run each, alphabetical) is at the S-FLM hard sc
  gamma 0.5 runs; the gamma 1.0 runs and `m-sfm_init` come later.
- Dec 20 ~15:50 EST: user "evaluate them if they're missed": S-FLM pre-trained (5) evaluated here on the release
  checkpoint (16 cells) instead of waiting for EPFL's copy; tick job started.
- Dec 20 ~16:00 EST: user: S-FLM SC (8) = tau 1.0 (the paper's), not 0.5; its checkpoints are ~16 runs back in the
  copy (~01:00-03:00 EST Dec 21). Nothing had been submitted for tau 0.5.
- Dec 20 16:20 EST: the tau 1.0 runs arrive early (copied ahead, several streams), with partial files under final
  names (e.g. `135-15000.ckpt`, 476 MB of 2.69 GB) beside rsync temp files: `sweep.copied` now requires no temp file
  and at least the release checkpoint's size before a cell is submitted.
- Checks (SFT hard seed 1, RTX 6000 Ada here; per prompt vs EPFL): S-FLM e1 16 steps 9.78 vs 9.78 % but 152
  correctness flips (76 / 76) and 1302 / 1319 responses differ; e2 180 steps 16.15 vs 17.29 % (243 flips): S-FLM's
  sampler draws differently on another GPU type, same accuracy within noise (~1 point). DUO e2 128 / 180 steps
  34.65 / 32.30 vs 34.95 / 32.98 % (27-32 flips): the dip at 180 sampling steps is reproduced, not an artifact.
- Dec 20 17:30 EST: S-FLM pre-trained complete (16 cells); the tau 1.0 checkpoints all copied, their cells submitted.
- Dec 20 18:30 EST: snavely-compute-02 (feature a100) also has RTX A6000s: the fp64 cell s-3 e1 128 steps (308832)
  landed on an A6000 (~6.3 h); FP64 jobs now exclude that node; 308832 cancelled on the user's yes, resubmitted (310654).
  Several `gpu` jobs were preempted and restarted from batch 0.
- Dec 20 21:14 EST: S-FLM SC seed 1 e1 1024 steps done (21.53 %); EPFL's S-FLM pre-trained copy complete: the figures
  take it (same site as the SFT runs it is compared with) instead of this sweep's (`sweep.result` order SRC, OUT; only
  `m-sfm_init` has both). Left: seed 3 e1 1024 steps (311219, preempted once, restarted on an H200 NVL).
- Dec 20 22:09 EST: COMPLETE. Seed 3 e1 1024 steps 20.09 % (H200 NVL); 320 / 320 cells; the tick job drew the four
  figures and exited. RESULTS.md written.
