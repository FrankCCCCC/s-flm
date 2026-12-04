# baselines_self_corr_finetune_sudoku

Goal (user, 2026-11-17): "try self correction fine tuning for sudoku" -- for the three baselines of
`../baselines_self_corr_pretrain_sudoku`. Orchestration: `sweep.py`; table: `report.py` -> `RESULTS.md`.

## Question

Does self-correction fine-tuning of a trained model raise Sudoku hard board accuracy for DUO, S-FLM+trunc+ada and
EFLM+auto+trunc, as it did for HBFM (`hbfm_self_corr_sudoku`: `sc` at LR 3e-4, cosine ending at 10k = 72.2 over 3
seeds vs `ctrl` 55-60, init 59.1)?

## Design

- Init: the 20k checkpoint of the same method's and seed's `ctrl` run of the pretrain experiment (original loss
  only), its EMA weights, fresh AdamW, step 0 (`FINETUNE_PATH`). Its scores there are this experiment's step 0.
- Recipe: HBFM's best fine-tune, unchanged: LR 3e-4, 1000 warmup steps, cosine decay to 1e-6 at 10k steps, batch 256
  (128 x 2), EMA 0.9999, the method's other settings as in pretraining (EFLM: RHO 5, TAU_MAX 0.25, SNR_CE, naive;
  pretrained at LR 1e-3).
- Arms, seeds 1-3: `ctrl` = the same schedule with the original loss (what 10k more steps do by themselves);
  `sc` = every board on the bridge toward argmax f_theta at the sampler's start state, loss against the data.
- Metric: board accuracy on the 2000 validation boards at fine-tune steps 5k and 10k, EMA weights, 180 steps, greedy
  last step; e1 / e2 = full / top-1 velocity (DUO: T 1 / 1e-3), as in the pretrain experiment. Few-step evals
  (2026-11-20, `sweep.py --stage few`): the 5k and 10k checkpoints at 4, 8, 16, 32, 64, 128 sampling steps
  (`eval/step-<N>_e<i>_s<n>`): does `sc` reach ctrl's accuracy in fewer sampling steps?

Prediction, from the pretrain switch: S-FLM gains (+10-13 there at every switch step), DUO loses at T 1e-3 and is
seed-unstable at T 1, EFLM gains little. Fine-tuning differs from the switch in its LR schedule (cosine from 3e-4
instead of a constant LR) and its start (a converged 20k model, EMA weights), so the sizes may differ.

## Compute

desa Ampere (A5000 / A6000), 1 GPU per cell, 18 cells; ~1 h of training (sc ~1.2 h) + 4 evals each, ~3 h wall on
the free desa GPUs (started 2026-11-17 06:00Z behind the pretrain experiment's cut12500 cells).

## Figures (user, 2026-12-01)

`figures/` (`viz.py`, run by `../baselines_self_corr_pretrain_sudoku/viz_pool.sh` on desa's 2080 Ti GPUs): every
cell's 5k and 10k checkpoints with each stored 180-step sampler (`step-<N>_e1`, `step-<N>_e2`), loaded with that
eval's own config (`--eval` of both scripts, via `visualization/sudoku_eval_cell.py`):
- `acc_diffusion_time/` (`visualization/sudoku_acc_diffusion_time.py`): empty-cell and board accuracy of the argmax
  along the sampler, 2000 validation boards, the eval's seed 1 and batch 64.
- `boards_stages/` (`visualization/sudoku_boards_stages.py`): validation boards 0-5 at steps 0, 10, 25, 50, 75 % and
  the decoded board, coloured by the posterior's max probability (DUO e2 runs at temperature 1e-3, so its colour is
  1.0 everywhere).
- `README.md` (`viz.py --index`): one row per figure, decoded against stored board accuracy.
- `acc_diffusion_time_mean_<method>_step-<N>.png` (`plot_acc_mean.py`): mean of seeds per arm, with the init dashed
  (DUO 5k and 10k drawn, user 2026-12-01).
The init of every cell (step 0) is the pretrain experiment's `ctrl` 20k checkpoint: its figures are in
`../baselines_self_corr_pretrain_sudoku/figures/`.
