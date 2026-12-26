# baselines_self_corr_scr_finetune_sudoku

Goal (user, 2026-12-22, `setup.md`): does self-correction fine-tuning toward RANDOM wrong digits (`scr`) beat the
original loss (`ctrl`) and the argmax target (`sc`) on Sudoku hard, for DUO, S-FLM+trunc+ada, RePlaid and
EFLM+auto+trunc? Orchestration: `sweep.py`; tables: `report.py` -> `RESULTS.md`; resubmission: `tick.sh`.

## Design

- **What changes.** The noisy training state is drawn from the bridge toward a corrupted board; the loss stays against
  the data. `sc` corrupts with the model's own argmax prediction from the sampler's start state. `scr` replaces each
  blank cell, independently with probability w, by a uniformly random wrong digit; clues and separators keep their
  words. So `scr` needs no extra forward pass, but its errors are not the model's errors.
- **Grid.** 4 models x w {0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50} x gamma {1.0, 0.9, 0.5} (share of the boards on
  that bridge, from step 0) x seeds {1, 2, 3} = 252 runs. Arm names: `scr-g<gamma>-w<w>`.
- **Added 2026-12-24 (user).** w {0.60, 0.70, 0.80, 0.90, 1.0} on the same gammas, seeds and models = 180 more runs. At
  w 1.0 no blank cell keeps its right digit.
- **Same recipe as the reference** (`../baselines_self_corr_finetune_sudoku`, whose sweep is imported): init = the same
  method's and seed's `ctrl` 20k checkpoint of the pretrain experiment; 10k steps, batch 256, LR 3e-4 cosine, EMA
  0.9999, bf16.
- **Metric.** Board accuracy on the 2000 hard validation boards at steps 5k and 10k, EMA weights, 180 sampling steps;
  e1 / e2 = full / top-1 velocity (DUO: temperature 1 / 1e-3).
- **Copied cells.** init, `ctrl`, `sc`, `sc-g0.9`, `sc-g0.5` come from the reference experiment, read in place.
- **Check of the copies.** The DUO, S-FLM and E-FLM references were trained on 2026-11-17 and the code has changed
  since. Stage `check` retrains their `sc` seed 1 with today's code (3 runs). The hydra configs agree in every shared
  key. RePlaid's references are from 2026-12-20.

## Reading the comparison

`scr` has 36 arms (21 before the added rates) and `sc` has 3, all scored on the same boards, so the best `scr` mean is inflated by the choice.
`RESULTS.md` therefore also gives the accuracy of the arm picked on the other two seeds, for both targets. The boards
are the same for all seeds, so this removes the seed part of the bias only.

## Code change

`scripts/train/sudoku/{duo,sfm_truncated_adaptive,replaid,eflm_rescale_auto}.sh`: new knob `SELF_CORRECTION_WRONG_RATE`
(default 0.15, the config's default) passed as `training.self_correction_wrong_rate`. The trainer already had the
`random` target. `tests/test_self_correction{,_models}.py`: 69 passed on 2026-12-22.

## Compute

One GPU per run (3090 / A5000 / A40) in Unicorn's preemptible `gpu` partition, about 1.2 h each (training + 4 evals),
so about 300 GPU-hours. desa's own Ampere GPUs are reached through the same partition when free. G3 is only reachable
through ch2263's single GPU and is not used. Checkpoints: 1.7 GB per run, about 430 GB. Launched 2026-12-22 01:07 EST,
complete by 10:23 EST the same day (252 + 3 runs). The 180 added runs: 2026-12-24, 10:18-14:08 EST, on more GPU
types (24 GB or more), another ~310 GB of checkpoints.
The GPU type differs between cells, which redraws E-FLM's sampled boards (~1 point of noise).
