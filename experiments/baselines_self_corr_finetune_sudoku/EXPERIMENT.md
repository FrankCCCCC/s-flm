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

## RePlaid and the Psi-sampler (user, 2026-12-19)

setup.md adds RePlaid as a fourth model and Evaluations 3 / 4, the Psi-sampler on top of samplers 1 / 2. The user's
decisions: Psi for every model (an extension for the continuous ones), kappa swept, RePlaid without
self-conditioning, every RePlaid parameter group at the fine-tune LR 3e-4, no new test split, no fixed reporting
step. Launched 2026-12-19 23:39 EST (user: compare the accuracy across the four models, same architecture and size);
complete 2026-12-20 05:51 EST (every cell and eval of setup.md; answer in RESULTS.md).

- **Same network and size** (`param_count.py`, the init checkpoints): the 8 blocks, the time embedding and the output
  layer have the same tensors in all four models. DUO, S-FLM and E-FLM hold 28,559,148 values each (a 12 x 512 word
  table at the input). RePlaid holds 8,896 more in the network (a 12 x 16 word table, its 16 -> 512 projection and
  the 12 x 512 table of the clues, in place of the 12 x 512 word table) and 3,074 in its learned noise schedule:
  +0.04 %, the input layer of its paper. Every sampler spends `STEPS` network evaluations per board.
- **Same budget**: 20k pretraining steps and 10k fine-tune steps at batch 256, EMA 0.9999, the fine-tune schedule of
  the Design section for every model and parameter group; 2000 validation boards, eval seed 1, batch 64.
- **Compute** (user: small GPUs, the desa A6000s are kept for large models): partition `gpu`, RTX 3090 / A5000
  (24 GB Ampere; the earlier cells ran on desa's A5000 / A6000), 1 GPU per job, preemptible. Measured: a RePlaid
  fine-tune takes 57 min (`ctrl`, 3.0 optimizer steps / s) or 70 min (sc arms) plus 10 min of evals; a Psi cell (112
  evals, DUO 140) takes 2-2.5 h (DUO 3 h). The 2080 Ti is 5 times slower per sampler step and is not used. Each
  job's log names its node and GPU in the first line. Unicorn only: G3 (partition ch2263) could not be reached, the
  Slurm database refused connections from 2026-12-19 to the end of the run ("only local cluster communication is
  available").
- **Orchestration**: `tick.sh` (a CPU job) reran every stage of both sweeps each 10 minutes, so each stage started
  when its checkpoints existed, and ran both reports at the end. 9 of the first 36 Psi jobs ended without a result
  (jobs sent to yu-compute-01, which cannot read /share/desa/nfs02; two of them after a preemption); the node is
  now excluded and the 9 cells were resubmitted (a resubmitted job skips the evals it finds).

- **RePlaid** (`METHODS['replaid']`, `EMBED_LR=3e-4`): see `../baselines_self_corr_pretrain_sudoku/EXPERIMENT.md`.
  Its cells start once that experiment's `--stage ctrl --only replaid` runs exist (cells without an init are
  skipped). The fine-tune script sets the output prior's ramp to 0 steps: the pretrained model already has it.
- **Psi-sampler** (`samplers.Psi`, `samplers.psi_redraw`; tests `tests/test_psi_sampler.py`). Per token and step:
  with probability kappa_t the sampler's own step; otherwise the state is drawn afresh from the forward marginal
  q_s(. | x_hat) around a word x_hat drawn from the model's posterior of the clean word.
  - DUO: Eq. 12 of the paper; x_hat ~ q(x_0 | z_t, x_theta), the posterior given the word on display.
  - S-FLM, E-FLM, RePlaid: our extension. x_hat ~ x_theta over the words the velocity averages over (the top
    `TOPK_VELOCITY` words; 1 = the argmax word), then the model's own `q_xt` at the next noise level. Each of their
    steps carries q_t(. | x) to q_s(. | x) when given the true word, so the paper's proof that the marginals are
    kept (Suppl. A.2) applies; the tests check it.
  - The last step is the greedy readout of Evaluations 1 / 2, without Psi. DUO's temperature acts on x_theta.
- **kappa_t** (`PSI`, `PSI_DUO`): a constant kappa on every step, 0.99 / 0.95 / 0.9 / 0.8, for every model; for DUO
  also the paper's rescale schedule at eta 0.05 (its text recommendation; kappa_t between 0.90 and 0.95). The sweep
  is read on the 2000 validation boards (no other split, user), so the whole kappa table is reported, not only its
  best entry.
- **Stage `psi`** (eval only): per cell, both checkpoints x e3 / e4 x every setting x 4-180 sampling steps into
  `eval/step-<N>_e<3|4>_<setting>[_s<n>]`: 112 evals per cell (140 for DUO), 5712 over the 48 cells.

## Entropy of right and wrong cells: AUROC, with RePlaid (user, 2026-12-20)

The entropy question of the s-flm checkout (its EXPERIMENT.md, 2026-12-09), with RePlaid as the fourth model: does
`sc` (gamma 1) make the model less sure of the empty cells it gets wrong than of those it gets right, against `ctrl`
at the same fine-tune step? `entropy.py` is that checkout's script, unchanged but for RePlaid: one task = one cell x
one stored 180-step eval ({ctrl, sc} x seeds 1-3 x {5k, 10k} x {e1, e2}); the eval's sampler on the 2000 validation
boards, seed 1, batch 64; at every step the model's distribution over the 12 tokens at every empty cell, its argmax
right or wrong; per step and class the count, the mean entropy, an entropy and a top-probability histogram. Reported
at t = step / 180 = 0, 0.2, 0.4, 0.6, 0.8 (0 = noise), means of 3 seeds: the entropy gap wrong - right, the AUROC of
the entropy (P(a wrong cell has more entropy than a right one)), the confident errors (share of the wrong cells with
top probability >= 0.9), ECE over 20 top-probability bins.

- RePlaid's distribution is x_theta = softmax(logits + output prior), the output of its forward pass: its logits are
  a residual on the prior. For the other three it is the softmax of the logits.
- DUO, S-FLM, E-FLM: the 72 npz of 2026-12-09, copied from the s-flm checkout's `entropy/` (2080 Ti / A5000); the
  report reproduces that checkout's rows exactly.
- RePlaid: 24 tasks, `entropy.py --submit` (4 GPU jobs, one per eval, then the report on a CPU node), 2026-12-20
  19:48-20:14 EST on RTX A5000 / 3090 of partition `gpu`, 3 min per task. In every task the last step's argmax has
  the decoded output's cell errors, and the decoded board accuracy is within 0.7 points of the stored eval.
- Paper figures (user, 2026-12-20): `plot_auroc.py` -> `figures/auroc_diffusion_time_<model>.{pdf,png}`. One figure
  per model, a panel per fine-tune step (5k, 10k), the AUROC at every sampling step (mean of 3 seeds) for {standard
  training = `ctrl`, self-correction training = `sc`} x {sampler e1, e2}; x = step / 180 from noise (0) to data (1),
  y from 0.5 (chance) to 1 (user). Names as in the paper draft `writeups/icml_2027_self_corr_dlm`; 6.75 in wide (ICML text
  width), fonts embedded as TrueType.
