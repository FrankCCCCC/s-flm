# baselines_self_corr_scwr_finetune_sudoku

Goal (user, 2026-12-22, `setup.md`): does self-correction fine-tuning toward random wrong digits on the cells the model
itself gets wrong (`wrong_random`, `scwr`) beat the original loss (`ctrl`), random wrong digits on any blank cell
(`random`, `scr`) and the model's own prediction (`argmax`, `sc`) on Sudoku hard, for DUO, S-FLM+trunc+ada, RePlaid
and EFLM+auto+trunc? Orchestration: `sweep.py`; tables: `report.py` -> `RESULTS.md`; resubmission: `tick.sh`.

## Design

- **What changes.** The noisy training state is drawn from the bridge toward a corrupted board; the loss stays against
  the data. `scwr` predicts f_theta(z_0) with the current weights, and replaces each blank cell the prediction gets
  wrong, independently with probability w, by a uniformly random wrong digit. All other cells keep the data.

  | target | which cells are wrong | wrong digit |
  |---|---|---|
  | argmax | every cell the model gets wrong | the model's |
  | wrong_random, w | a share w of the cells the model gets wrong | random |
  | random, w | a share w of all blank cells | random |

  So w 1.0 against argmax isolates the digit, and wrong_random against random isolates the place (and the number).
- **Grid.** 4 models x w {0.20, 0.30, 0.50, 0.70, 1.0} x gamma {1.0, 0.9, 0.5} x seeds {1, 2, 3} = 180 runs. Arm names:
  `scwr-g<gamma>-w<w>`.
- **Same recipe as the references** (`../baselines_self_corr_finetune_sudoku`, whose sweep is imported): init = the
  same method's and seed's `ctrl` 20k checkpoint of the pretrain experiment; 10k steps, batch 256, LR 3e-4 cosine, EMA
  0.9999, bf16.
- **Metric.** Board accuracy on the 2000 hard validation boards at steps 5k and 10k, EMA weights, 180 sampling steps;
  e1 / e2 = full / top-1 velocity (DUO: temperature 1 / 1e-3).
- **Copied cells, read in place.** init, `ctrl`, `sc*` from `../baselines_self_corr_finetune_sudoku`; `scr*` from
  `../baselines_self_corr_scr_finetune_sudoku`. The latter retrained `sc` seed 1 with today's code: within 0.8 points.

## Expectation (measured before the launch)

The models have nearly memorized the training boards, so few cells are wrong at z_0. Wrong cells per training board (of
51 blanks; raw weights; init mean of 3 seeds -> `ctrl` / `sc` seed 1 at 10k): DUO 5.5 -> 1.2 / 5.4, S-FLM 0.4 -> 0.0 /
0.0, E-FLM 4.3 -> 0.04 / 0.03, RePlaid 6.5 -> 1.2 / 1.0. `scwr` therefore corrupts at most ~6 cells, fading as training
goes on; for S-FLM it should be close to `ctrl`. (Outcome: wrong for S-FLM, which gains 3 points; see `RESULTS.md`.)

## Reading the comparison

`scwr` has 15 arms, `scr` 21 and `sc` 3, all scored on the same boards, so a best mean is inflated by the choice.
`RESULTS.md` compares the arm (and checkpoint) picked on the other two seeds. The boards are the same for all seeds, so
this removes the seed part of the bias only.

## Code change

`trainer/trainer_base.py`: `wrong_random_wrong_target`, target `wrong_random`; tests in
`tests/test_self_correction_models.py`.

## Compute

One GPU per run (24 GB or more: 3090, A5000, A5500, A40, A6000, 6000 Ada, L40S, A100, H100) in Unicorn's `desa` and
preemptible `gpu` partitions, about 1.4 h each (training + 4 evals), so about 250 GPU-hours; ran 2026-12-22, about
16:00-22:07 EST. desa's A6000 node is left out (kept for large models). G3: sc3379 has no account there. Checkpoints: 1.7 GB per run, about 310 GB. The GPU type differs between cells, which redraws E-FLM's
sampled boards (~1 point of noise).
