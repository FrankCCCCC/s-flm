# baselines_self_corr_finetune_sudoku -- Results

Design: EXPERIMENT.md. Init = the pretrain experiment's ctrl at 20k (step 0 below); 10k fine-tune steps, LR 3e-4,
1000 warmup, cosine to 1e-6; `ctrl` = original loss, `sc` = self-correction bridge; seeds 1-3.

## Answer

| method | start | ctrl 5k | ctrl 10k | sc 5k | sc 10k | sc - ctrl (5k / 10k), mean of 3 seeds | best sc - best pretrain switch |
|---|---:|---:|---:|---:|---:|---|---|
| DUO e1 | 58.0 | 61.2 | 62.7 | 77.7 | **78.9** | +16.5 / +16.2 | +18.9 (78.9 vs cut12500 60.0) |
| DUO e2 | 63.3 | 65.5 | 66.8 | 78.4 | **80.1** | +12.9 / +13.3 | +36.0 (80.1 vs cut12500 44.1) |
| S-FLM e1 | 39.7 | 38.3 | 37.6 | **45.0** | 42.2 | +6.7 / +4.6 | -7.3 (45.0 vs cut10000 52.3) |
| S-FLM e2 | 38.3 | 37.7 | 36.9 | **44.2** | 41.6 | +6.5 / +4.7 | -7.3 (44.2 vs cut10000 51.5) |
| EFLM e1 | 44.6 | 46.2 | 43.4 | **49.2** | 44.6 | +3.0 / +1.2 | +1.0 (49.2 vs cut15000 48.2) |
| EFLM e2 | 44.7 | 45.6 | 42.9 | **49.0** | 44.2 | +3.4 / +1.4 | +0.2 (49.0 vs cut15000 48.8) |
| RePlaid e1 | 50.4 | 53.7 | 53.5 | **61.4** | 58.5 | +7.7 / +5.0 | no switch arm run |
| RePlaid e2 | 51.1 | 53.6 | 53.1 | **61.9** | 58.7 | +8.3 / +5.6 | no switch arm run |

RePlaid (2026-12-20), the Psi-sampler and the comparison of the four models: the last section of this Answer.

The last column is not sc vs ctrl. It compares two ways of using the self-correction loss: this experiment's best sc
cell (fine-tuning a finished 20k model) against the best hard-switch arm of the pretraining experiment
(`../baselines_self_corr_pretrain_sudoku/RESULTS.md`, step-20k table), where `cut<tau>` trains on the original loss up to step tau and then
switches to the self-correction loss until step 20k (constant LR). Budgets differ: the switch arms train 20k steps in
total, the fine-tune 25k-30k (20k + 5k-10k).

- **Self-correction fine-tuning helps all four models** over the same fine-tune with the original loss, on every
  seed (24 of 24 sc - ctrl differences positive at 5k). 10k more steps of the original loss alone change little (DUO +4, S-FLM -2, EFLM -1, RePlaid +3).
- **DUO gains most** (+16 / +13 on every seed) and ends at 79-80 %, above HBFM's best fine-tune (72.2,
  `hbfm_self_corr_sudoku`). The same bridge used as a hard switch during pretraining (constant LR 3e-4) hurt DUO;
  here, from a converged model with a decaying LR, it helps on all seeds, including seed 1, which collapsed there.
- **S-FLM gains less than from the pretraining switch** and peaks at fine-tune step 5k, then decays toward ctrl as
  training continues: a shorter schedule (cosine ending at 5k) or a lower LR is the obvious next try.
- **EFLM gains a little** (+3 at 5k on every seed, +1 by 10k), about its best (late) pretraining switch.
- **RePlaid gains second most** (+8 at 5k, +5 at 10k, every seed), from a tight start (std 1.5 over seeds).
- S-FLM, EFLM and RePlaid peak at fine-tune step 5k and slide back by 10k; DUO holds its gain to 10k.

### Soft mixing (2026-11-18)

`sc-g<gamma>`: a share gamma of each micro-batch's boards on the self-correction bridge, the rest on the data bridge
(`sc` = gamma 1). Mean of 3 seeds, 5k / 10k.

| method | ctrl | gamma 1.0 (`sc`) | gamma 0.9 | gamma 0.5 |
|---|---:|---:|---:|---:|
| DUO e1 | 61.2 / 62.7 | 77.7 / 78.9 | 76.8 / 79.0 | 76.5 / **80.0** |
| DUO e2 | 65.5 / 66.8 | 78.4 / **80.1** | 78.1 / 79.5 | 78.1 / 79.2 |
| S-FLM e1 | 38.3 / 37.6 | **45.0** / 42.2 | 44.9 / 42.1 | 43.4 / 40.8 |
| S-FLM e2 | 37.7 / 36.9 | **44.2** / 41.6 | 43.6 / 41.3 | 42.8 / 40.4 |
| EFLM e1 | 46.2 / 43.4 | **49.2** / 44.6 | 49.0 / 44.7 | 48.5 / 44.8 |
| EFLM e2 | 45.6 / 42.9 | **49.0** / 44.2 | **49.0** / 44.6 | 48.2 / 44.5 |
| RePlaid e1 | 53.7 / 53.5 | **61.4** / 58.5 | 60.6 / 58.4 | 59.5 / 58.8 |
| RePlaid e2 | 53.6 / 53.1 | **61.9** / 58.7 | 61.7 / 58.6 | 60.3 / 59.2 |

- **Keeping supervised rows does not improve the fine-tune.** Every gamma beats ctrl on every seed; among the three
  gammas the means differ by at most 1.9 points.
- DUO: no consistent order (gamma 0.5 at 10k is +0.4 / +2.1 / +1.1 over gamma 1 per seed on e1 but -1.0 / -0.6 /
  -1.0 on e2). Unlike the pretraining switch, where gamma 0.5 rescued DUO, the fine-tune is already stable at gamma 1.
- S-FLM: gamma 0.5 is 1.1-2.2 points below gamma 1 on every seed at 5k; gamma 0.9 ties gamma 1.
- EFLM: gamma 0.5 is 0.4-1.2 points below gamma 1 on every seed at 5k; equal by 10k.
- The slide from 5k to 10k (S-FLM, EFLM) is the same at every gamma, so the data rows do not anchor it.
- RePlaid (2026-12-20): gamma 0.5 is 1.1-2.6 points below gamma 1 on every seed at 5k and level with it at 10k (it
  slides -0.7 / -1.1 from 5k to 10k, gamma 1 slides -2.9 / -3.2); gamma 0.9 ties gamma 1.

### The four models, RePlaid and the Psi-sampler (2026-12-20)

Question (user): compare the accuracy of the four diffusion language models, with the same network and size.
Board accuracy (%) on the 2000 hard validation boards (the experiment has no other split), 180 sampling steps, mean
of 3 seeds, fine-tune step 5k / 10k. Sampler 1 / 2 = Evaluations 1 / 2 of setup.md (e1 / e2). `+ Psi` = the
Psi-sampler on top of that sampler (Evaluations 3 / 4, e3 / e4) at kappa 0.8, the best kappa for every model. Bold =
the model's best cell. Std and the gamma arms: the two "four models" tables below.

| model | sampler | ctrl | sc | ctrl + Psi | sc + Psi |
|---|---|---:|---:|---:|---:|
| DUO | 1 | 61.2 / 62.7 | 77.7 / 78.9 | 80.8 / 78.5 | 88.7 / 88.8 |
| DUO | 2 | 65.5 / 66.8 | 78.4 / 80.1 | 82.5 / 80.7 | 90.4 / **90.8** |
| RePlaid | 1 | 53.7 / 53.5 | 61.4 / 58.5 | 74.1 / 71.3 | **82.6** / 79.6 |
| RePlaid | 2 | 53.6 / 53.1 | 61.9 / 58.7 | 73.9 / 71.4 | 82.5 / 79.8 |
| E-FLM | 1 | 46.2 / 43.4 | 49.2 / 44.6 | 74.9 / 68.6 | 76.3 / 69.8 |
| E-FLM | 2 | 45.6 / 42.9 | 49.0 / 44.2 | 74.9 / 68.7 | **76.6** / 70.1 |
| S-FLM | 1 | 38.3 / 37.6 | 45.0 / 42.2 | 61.6 / 55.4 | **66.8** / 60.6 |
| S-FLM | 2 | 37.7 / 36.9 | 44.2 / 41.6 | 61.2 / 55.2 | 66.1 / 60.2 |

- **Order of the models: DUO > RePlaid > E-FLM > S-FLM**, the same with the original loss or self-correction, with
  or without Psi, at 5k or 10k. One exception: with the original loss and Psi at 5k, E-FLM ties RePlaid (74.9 vs 74.1).
  - DUO vs RePlaid at 10k: with the original loss and no Psi DUO's weakest seed is level with RePlaid (53.4 vs
    52.6-55.2); in the other three columns DUO's weakest seed is above RePlaid's best. At 5k the two ranges touch
    under Psi (sampler 1: DUO's weakest seed 76.1 / 84.2 vs RePlaid's best 77.2 / 84.4, ctrl / sc).
  - RePlaid vs E-FLM under Psi depends on E-FLM's weak seed 3 (start 30 %): E-FLM's seeds 1-2 are level with or above
    RePlaid's with the original loss (72.6 / 75.0 vs 69.7-72.5 at 10k); with self-correction at 10k RePlaid leads on
    every seed (78.5-81.5 vs 57.4-77.2).
  - Seed spread (std): DUO 4-10, E-FLM 8-14, RePlaid and S-FLM below 3.5.
- **The Psi-sampler raises every model, arm, checkpoint and seed** at 180 steps. Gain of kappa 0.8 over the same
  sampler without Psi, mean of seeds: DUO +14 to +20 (ctrl) and +9 to +14 (sc arms), RePlaid +18 to +24, S-FLM +18
  to +24, E-FLM +25 to +29; the smallest gain of a single run is +7.5.
- **Self-correction and Psi add up.** sc - ctrl under Psi at 10k (sampler 1 / 2): DUO +10.3 / +10.1 (without Psi
  +16.2 / +13.3), RePlaid +8.3 / +8.4 (+5.0 / +5.6), S-FLM +5.2 / +5.0 (+4.6 / +4.7), E-FLM +1.1 / +1.4 (+1.2 /
  +1.4). Positive on every seed for DUO, RePlaid and S-FLM at every gamma; E-FLM's seed 3 is -0.2 (5k) and -1.0 (10k)
  on sampler 1 at gamma 1.
- Best cell per model over all arms: DUO 91.9 (`sc-g0.5`, e4, 5k; 91.8 at 10k), RePlaid 83.0 (`sc-g0.5`, e3, 5k),
  E-FLM 77.3 (`sc-g0.5`, e3, 5k), S-FLM 67.1 (`sc-g0.9`, e3, 5k).

Psi by kappa: fine-tune step 10k, sampler 1, 180 sampling steps, ctrl / sc.

| model | no Psi | kappa 0.99 | 0.95 | 0.9 | 0.8 | rescale, eta 0.05 |
|---|---:|---:|---:|---:|---:|---:|
| DUO | 62.7 / 78.9 | 65.3 / 80.4 | 70.5 / 84.0 | 74.5 / 86.3 | **78.5 / 88.8** | 72.6 / 84.8 |
| RePlaid | 53.5 / 58.5 | 57.6 / 63.4 | 63.2 / 72.7 | 67.3 / 75.9 | **71.3 / 79.6** | |
| E-FLM | 43.4 / 44.6 | 48.6 / 50.7 | 58.2 / 60.4 | 63.5 / 65.2 | **68.6 / 69.8** | |
| S-FLM | 37.6 / 42.2 | 40.8 / 46.0 | 47.7 / 52.5 | 51.6 / 56.8 | **55.4 / 60.6** | |

Gain of kappa 0.8 over no Psi by sampling steps (mean over the 4 arms, both samplers, both checkpoints, 3 seeds):

| model | 4 | 8 | 16 | 32 | 64 | 128 | 180 |
|---|---:|---:|---:|---:|---:|---:|---:|
| DUO | +0.5 | +3.0 | +3.9 | +6.4 | +8.3 | +11.4 | +12.7 |
| RePlaid | +0.3 | +2.6 | +6.3 | +9.7 | +14.9 | +19.5 | +21.0 |
| E-FLM | +1.4 | +4.4 | +8.6 | +13.8 | +19.4 | +24.9 | +26.8 |
| S-FLM | +0.9 | +2.5 | +5.5 | +9.0 | +13.6 | +17.7 | +20.5 |

- **A lower kappa is better in every run**: at 180 steps 0.8 > 0.9 > 0.95 > 0.99 in all 192 runs (model x arm x
  checkpoint x sampler x seed), and 0.99 beats no Psi in 186. The best kappa is the lowest one of setup.md, so the
  optimum may lie below 0.8 (not run).
- **Psi needs sampling steps**: no gain at 4 steps, a gain that grows with the step count and still grows at 180.
  With kappa 0.8, 16 steps reach the accuracy of 180 steps without Psi (8 to 32 over the models and arms).
- DUO's rescale schedule (the paper's, eta 0.05) lies between the constant kappa 0.95 and 0.9, below 0.8.
- **Under Psi the 5k checkpoint is better than the 10k one** for the three continuous models, for ctrl and sc on
  every seed: S-FLM -6, E-FLM -6, RePlaid -3 from 5k to 10k (without Psi ctrl moves -0.1 to -2.8). DUO: ctrl -2,
  sc 0.
- Samplers 1 and 2 differ by less than 1 point for RePlaid, S-FLM and E-FLM (the table above); DUO's sampler 2
  (T 1e-3) is 1 to 4 points above its sampler 1.

Is the comparison fair?

- Same network: the 8 blocks, the time embedding and the output layer are the same tensors in all four models
  (`param_count.py`). DUO, S-FLM and E-FLM hold 28,559,148 values each; RePlaid holds 28,571,118 (+0.04 %): its
  input layer (16-dimensional word embeddings, their projection, a table for the clues) and its learned noise
  schedule, as setup.md asks.
- Same budget and protocol: data, 20k pretraining + 10k fine-tune steps at batch 256, the fine-tune LR schedule, EMA,
  seeds, the 2000 boards, eval seed and batch; every sampler spends one network evaluation per sampling step, with
  or without Psi.
- Each model keeps its own loss, noise schedule and pretraining LR (setup.md), so the order above is of the
  methods as specified, not of one changed factor.
- kappa was read on the same 2000 boards the table reports. The same kappa wins for every model and every run, so
  no model gains from the choice.
- Psi for S-FLM, E-FLM and RePlaid is our extension (EXPERIMENT.md); the paper defines it for DUO only.
- GPU: the Evaluation 1 / 2 runs of DUO, S-FLM and E-FLM date from November (desa A5000 / A6000); all Psi runs and
  all RePlaid runs ran on RTX 3090 / A5000. Another GPU type changes the random draws (about 1 point per run), far
  below the effects above.

## Entropy of right and wrong cells along the sampler: AUROC, with RePlaid (user, 2026-12-20)

Design: EXPERIMENT.md "Entropy of right and wrong cells: AUROC, with RePlaid"; `entropy.py --report` writes the
tables below. The method is that of the s-flm checkout's RESULTS.md (2026-12-09): 180 sampling steps; t = step / 180
(0 = pure noise, the first step), so t = 0.2 ... 0.8 = steps 36 / 72 / 108 / 144; the 2000 validation boards;
entropy of the model's distribution over the 12 tokens (temperature 1) at the empty cells; AUROC = P(a wrong cell
has more entropy than a right one). The DUO, S-FLM and E-FLM rows are that checkout's stored statistics (its rows
are reproduced exactly); the RePlaid rows are new. RePlaid's distribution is x_theta = softmax(logits + output
prior), the output of its forward pass. Figures: `figures/entropy_step-5000.png`, `figures/entropy_step-10000.png`
(all 180 steps, four models). Paper figures of the AUROC along the sampler (`plot_auroc.py`):
`figures/auroc_diffusion_time_{duo,sfm,eflm,replaid}.pdf` and `.png`, one per model, panels = fine-tune step 5k /
10k, curves = {standard, self-correction training} x {sampler e1, e2}, mean of 3 seeds.

**Answer: self-correction (gamma 1) raises RePlaid's AUROC late in the sampler, on every seed and both samplers: at
t = 0.8 from 0.69 to 0.79 at fine-tune step 5k and from 0.68 to 0.73 at 10k (e1).** Its gain is the second largest
after DUO's (at 10k level with E-FLM's). AUROC at t = 0.8, e1, ctrl -> sc, mean of 3 seeds:

| model | step 5k | step 10k |
|---|---:|---:|
| DUO | 0.646 -> **0.876** | 0.640 -> **0.879** |
| RePlaid | 0.688 -> 0.789 | 0.684 -> 0.727 |
| E-FLM | 0.659 -> 0.743 | 0.648 -> 0.687 |
| S-FLM | 0.597 -> 0.652 | 0.575 -> 0.605 |

- **With the original loss RePlaid separates wrong from right cells best of the four**, at all five t, both
  checkpoints and both samplers (t = 0.8: the table's ctrl values). By the last step it falls below DUO and E-FLM
  (e1, 5k / 10k: 0.591 / 0.588 against DUO 0.643 / 0.644, E-FLM 0.622 / 0.612, S-FLM 0.575 / 0.561).
- With `sc` RePlaid is second after DUO at t = 0.8 and at the last step (e1, 5k / 10k: 0.735 / 0.695; DUO 0.915 /
  0.913, E-FLM 0.719 / 0.662, S-FLM 0.656 / 0.614).
- **The gain builds up along the sampler.** At 5k `sc` is above ctrl on every seed at t = 0.2 to 0.8: +0.01 at t =
  0.2, +0.02 at 0.4, +0.05 at 0.6, +0.10 at 0.8; the mean gain at the last step is +0.14. At t = 0 the two arms
  are level (0.864 -> 0.862).
- **At 10k the gain comes later and is smaller** (+0.04 at t = 0.8, +0.11 at the last step), like RePlaid's
  board-accuracy gain (+7.7 at 5k, +5.0 at 10k). Up to t = 0.6 `sc` is not above ctrl: level at t = 0 (0.845 ->
  0.842) and t = 0.6 (0.754 -> 0.754), below on every seed at t = 0.4 (0.802 -> 0.788). There `sc` is more
  confident than ctrl, on its wrong cells too (confident errors at t = 0.4: 58 -> 64 %, every seed), although it
  makes fewer errors (15.9 -> 13.9 %).
- The other metrics agree at t = 0.8, on every seed and both samplers. e1: entropy gap 0.15 -> 0.24 nats at 5k
  (0.14 -> 0.17 at 10k), confident errors 80 -> 67 % (81 -> 77 %), ECE 12.6 -> 8.9 % (12.4 -> 10.1 %).
- e1 and e2 give the same picture (e2 at t = 0.8: 0.678 -> 0.777 at 5k, 0.674 -> 0.717 at 10k).
- Caveat: `sc`'s wrong cells are fewer (RePlaid 11.4 vs 14.3 % at 5k, t = 0.8), so its mean wrong-cell entropy is
  over a smaller set; AUROC and ECE compare the arms on equal footing.
- Checks: in all 24 RePlaid runs the argmax of the stored distribution at the last step has exactly the decoded
  output's cell errors, and the decoded board accuracy is within 0.7 points of the stored eval (another draw).
  Hardware: RePlaid on RTX A5000 / 3090; the other three on 2080 Ti / A5000 (2026-12-09).

<!-- entropy:begin -->
### Fine-tune step 5k, e1

Mean entropy (nats) of the right / wrong empty cells, and the error rate of the argmax (%), mean of 3 seeds.

| method | arm | t = 0 | t = 0.2 | t = 0.4 | t = 0.6 | t = 0.8 |
|---|---|---:|---:|---:|---:|---:|
| DUO | ctrl | 0.193 / 0.655 (16.8) | 0.096 / 0.423 (15.5) | 0.036 / 0.219 (14.2) | 0.019 / 0.156 (13.6) | 0.015 / 0.148 (13.3) |
| DUO | sc | 0.263 / 0.774 (17.0) | 0.217 / 0.701 (15.3) | 0.169 / 0.619 (13.6) | 0.124 / 0.551 (11.6) | 0.087 / 0.508 (9.8) |
| S-FLM | ctrl | 0.076 / 0.318 (19.7) | 0.061 / 0.271 (19.3) | 0.040 / 0.200 (18.5) | 0.020 / 0.120 (17.5) | 0.012 / 0.078 (17.0) |
| S-FLM | sc | 0.075 / 0.314 (19.7) | 0.066 / 0.286 (19.2) | 0.045 / 0.220 (18.0) | 0.029 / 0.161 (16.9) | 0.020 / 0.128 (15.9) |
| E-FLM | ctrl | 0.111 / 0.458 (16.8) | 0.095 / 0.412 (16.4) | 0.062 / 0.309 (15.6) | 0.034 / 0.200 (14.9) | 0.019 / 0.128 (14.4) |
| E-FLM | sc | 0.105 / 0.439 (16.8) | 0.095 / 0.412 (16.3) | 0.072 / 0.347 (15.3) | 0.049 / 0.271 (14.2) | 0.033 / 0.213 (13.4) |
| RePlaid | ctrl | 0.218 / 0.725 (16.6) | 0.151 / 0.569 (16.2) | 0.097 / 0.421 (15.9) | 0.055 / 0.288 (15.1) | 0.026 / 0.174 (14.3) |
| RePlaid | sc | 0.188 / 0.649 (16.6) | 0.135 / 0.537 (14.8) | 0.089 / 0.426 (13.5) | 0.059 / 0.339 (12.3) | 0.040 / 0.275 (11.4) |

Separation and calibration, ctrl -> sc (mean of 3 seeds; [n/3] = seeds on which sc is above ctrl). gap = wrong - right entropy; AUROC = P(a wrong cell has more entropy than a right one); conf. err = share of the wrong cells with top probability >= 0.9; ECE in %.

| method | metric | t = 0 | t = 0.2 | t = 0.4 | t = 0.6 | t = 0.8 |
|---|---|---:|---:|---:|---:|---:|
| DUO | gap (nats) | 0.462 -> 0.510 [3/3] | 0.327 -> 0.484 [3/3] | 0.184 -> 0.450 [3/3] | 0.138 -> 0.427 [3/3] | 0.133 -> 0.421 [3/3] |
| DUO | AUROC | 0.859 -> 0.860 [2/3] | 0.821 -> 0.860 [3/3] | 0.722 -> 0.854 [3/3] | 0.664 -> 0.858 [3/3] | 0.646 -> 0.876 [3/3] |
| DUO | conf. err (%) | 24.6 -> 13.7 [0/3] | 50.7 -> 20.9 [0/3] | 74.8 -> 30.3 [0/3] | 82.3 -> 38.2 [0/3] | 83.5 -> 43.8 [0/3] |
| DUO | ECE (%) | 6.7 -> 3.9 [0/3] | 10.1 -> 4.6 [0/3] | 11.9 -> 5.4 [0/3] | 12.2 -> 5.5 [0/3] | 12.0 -> 5.4 [0/3] |
| S-FLM | gap (nats) | 0.242 -> 0.239 [1/3] | 0.210 -> 0.220 [2/3] | 0.160 -> 0.175 [3/3] | 0.100 -> 0.133 [3/3] | 0.067 -> 0.109 [3/3] |
| S-FLM | AUROC | 0.784 -> 0.782 [0/3] | 0.762 -> 0.769 [2/3] | 0.716 -> 0.731 [3/3] | 0.645 -> 0.685 [3/3] | 0.597 -> 0.652 [3/3] |
| S-FLM | conf. err (%) | 59.1 -> 59.7 [2/3] | 65.5 -> 63.6 [1/3] | 74.9 -> 72.5 [0/3] | 85.1 -> 80.1 [0/3] | 90.6 -> 84.6 [0/3] |
| S-FLM | ECE (%) | 14.7 -> 14.7 [1/3] | 15.2 -> 14.8 [1/3] | 15.7 -> 15.0 [0/3] | 16.0 -> 14.8 [0/3] | 16.1 -> 14.5 [0/3] |
| E-FLM | gap (nats) | 0.347 -> 0.334 [0/3] | 0.317 -> 0.317 [2/3] | 0.247 -> 0.275 [3/3] | 0.166 -> 0.222 [3/3] | 0.109 -> 0.180 [3/3] |
| E-FLM | AUROC | 0.846 -> 0.841 [0/3] | 0.833 -> 0.834 [2/3] | 0.792 -> 0.811 [3/3] | 0.725 -> 0.778 [3/3] | 0.659 -> 0.743 [3/3] |
| E-FLM | conf. err (%) | 40.3 -> 43.2 [3/3] | 46.6 -> 46.7 [1/3] | 60.6 -> 55.6 [0/3] | 74.9 -> 65.8 [0/3] | 84.2 -> 73.6 [0/3] |
| E-FLM | ECE (%) | 9.9 -> 10.2 [3/3] | 10.4 -> 10.3 [0/3] | 11.6 -> 10.7 [0/3] | 12.5 -> 11.0 [0/3] | 13.0 -> 11.1 [0/3] |
| RePlaid | gap (nats) | 0.506 -> 0.462 [0/3] | 0.417 -> 0.402 [0/3] | 0.324 -> 0.337 [3/3] | 0.233 -> 0.279 [3/3] | 0.147 -> 0.235 [3/3] |
| RePlaid | AUROC | 0.864 -> 0.862 [1/3] | 0.849 -> 0.856 [3/3] | 0.820 -> 0.841 [3/3] | 0.766 -> 0.817 [3/3] | 0.688 -> 0.789 [3/3] |
| RePlaid | conf. err (%) | 19.7 -> 24.5 [3/3] | 35.1 -> 35.9 [2/3] | 51.5 -> 49.0 [0/3] | 66.8 -> 59.4 [0/3] | 80.1 -> 67.1 [0/3] |
| RePlaid | ECE (%) | 5.6 -> 6.7 [3/3] | 8.3 -> 7.6 [0/3] | 10.5 -> 8.5 [0/3] | 11.8 -> 8.8 [0/3] | 12.6 -> 8.9 [0/3] |

### Fine-tune step 5k, e2

Mean entropy (nats) of the right / wrong empty cells, and the error rate of the argmax (%), mean of 3 seeds.

| method | arm | t = 0 | t = 0.2 | t = 0.4 | t = 0.6 | t = 0.8 |
|---|---|---:|---:|---:|---:|---:|
| DUO | ctrl | 0.193 / 0.655 (16.8) | 0.091 / 0.407 (15.1) | 0.032 / 0.203 (13.6) | 0.017 / 0.148 (12.8) | 0.013 / 0.137 (12.4) |
| DUO | sc | 0.263 / 0.774 (17.0) | 0.215 / 0.697 (14.8) | 0.164 / 0.612 (12.9) | 0.121 / 0.546 (10.8) | 0.084 / 0.501 (9.0) |
| S-FLM | ctrl | 0.076 / 0.318 (19.8) | 0.059 / 0.265 (19.3) | 0.037 / 0.188 (18.5) | 0.019 / 0.113 (17.7) | 0.011 / 0.076 (17.2) |
| S-FLM | sc | 0.075 / 0.314 (19.7) | 0.065 / 0.282 (19.2) | 0.042 / 0.213 (18.1) | 0.027 / 0.154 (16.9) | 0.019 / 0.126 (16.1) |
| E-FLM | ctrl | 0.111 / 0.457 (16.8) | 0.093 / 0.406 (16.4) | 0.058 / 0.295 (15.7) | 0.030 / 0.184 (14.9) | 0.017 / 0.116 (14.4) |
| E-FLM | sc | 0.105 / 0.440 (16.8) | 0.094 / 0.408 (16.2) | 0.069 / 0.338 (15.2) | 0.045 / 0.259 (14.2) | 0.030 / 0.201 (13.4) |
| RePlaid | ctrl | 0.218 / 0.725 (16.6) | 0.146 / 0.552 (16.0) | 0.089 / 0.396 (15.5) | 0.049 / 0.263 (14.7) | 0.024 / 0.160 (14.0) |
| RePlaid | sc | 0.188 / 0.649 (16.6) | 0.129 / 0.520 (14.6) | 0.081 / 0.396 (13.1) | 0.052 / 0.307 (12.0) | 0.034 / 0.245 (11.3) |

Separation and calibration, ctrl -> sc (mean of 3 seeds; [n/3] = seeds on which sc is above ctrl). gap = wrong - right entropy; AUROC = P(a wrong cell has more entropy than a right one); conf. err = share of the wrong cells with top probability >= 0.9; ECE in %.

| method | metric | t = 0 | t = 0.2 | t = 0.4 | t = 0.6 | t = 0.8 |
|---|---|---:|---:|---:|---:|---:|
| DUO | gap (nats) | 0.462 -> 0.510 [3/3] | 0.316 -> 0.482 [3/3] | 0.171 -> 0.448 [3/3] | 0.131 -> 0.425 [3/3] | 0.124 -> 0.417 [3/3] |
| DUO | AUROC | 0.859 -> 0.860 [2/3] | 0.816 -> 0.859 [3/3] | 0.713 -> 0.853 [3/3] | 0.658 -> 0.860 [3/3] | 0.640 -> 0.878 [3/3] |
| DUO | conf. err (%) | 24.6 -> 13.7 [0/3] | 52.8 -> 21.6 [0/3] | 77.0 -> 31.3 [0/3] | 83.2 -> 38.6 [0/3] | 84.6 -> 45.1 [0/3] |
| DUO | ECE (%) | 6.7 -> 3.9 [0/3] | 10.1 -> 4.3 [0/3] | 11.6 -> 5.0 [0/3] | 11.6 -> 5.1 [0/3] | 11.3 -> 5.0 [0/3] |
| S-FLM | gap (nats) | 0.242 -> 0.239 [1/3] | 0.206 -> 0.217 [2/3] | 0.151 -> 0.171 [3/3] | 0.094 -> 0.127 [3/3] | 0.065 -> 0.107 [3/3] |
| S-FLM | AUROC | 0.785 -> 0.782 [0/3] | 0.761 -> 0.769 [2/3] | 0.711 -> 0.729 [3/3] | 0.640 -> 0.682 [3/3] | 0.596 -> 0.650 [3/3] |
| S-FLM | conf. err (%) | 59.1 -> 59.7 [2/3] | 66.1 -> 64.0 [1/3] | 76.6 -> 73.4 [0/3] | 86.1 -> 81.2 [0/3] | 90.9 -> 85.0 [0/3] |
| S-FLM | ECE (%) | 14.8 -> 14.7 [1/3] | 15.4 -> 14.9 [0/3] | 16.0 -> 15.2 [0/3] | 16.3 -> 15.1 [0/3] | 16.3 -> 14.7 [0/3] |
| E-FLM | gap (nats) | 0.346 -> 0.334 [0/3] | 0.314 -> 0.314 [2/3] | 0.238 -> 0.269 [3/3] | 0.154 -> 0.214 [3/3] | 0.099 -> 0.171 [3/3] |
| E-FLM | AUROC | 0.845 -> 0.841 [0/3] | 0.833 -> 0.833 [2/3] | 0.792 -> 0.811 [3/3] | 0.720 -> 0.776 [3/3] | 0.651 -> 0.738 [3/3] |
| E-FLM | conf. err (%) | 40.5 -> 42.9 [3/3] | 47.1 -> 47.1 [1/3] | 62.3 -> 56.7 [0/3] | 77.1 -> 67.5 [0/3] | 85.9 -> 75.1 [0/3] |
| E-FLM | ECE (%) | 9.8 -> 10.2 [3/3] | 10.6 -> 10.4 [0/3] | 11.9 -> 10.9 [0/3] | 12.9 -> 11.2 [0/3] | 13.2 -> 11.4 [0/3] |
| RePlaid | gap (nats) | 0.506 -> 0.462 [0/3] | 0.407 -> 0.391 [0/3] | 0.307 -> 0.316 [2/3] | 0.214 -> 0.255 [3/3] | 0.137 -> 0.211 [3/3] |
| RePlaid | AUROC | 0.864 -> 0.862 [1/3] | 0.848 -> 0.854 [3/3] | 0.814 -> 0.835 [3/3] | 0.755 -> 0.807 [3/3] | 0.678 -> 0.777 [3/3] |
| RePlaid | conf. err (%) | 19.7 -> 24.5 [3/3] | 37.1 -> 38.1 [2/3] | 54.9 -> 53.0 [1/3] | 70.1 -> 63.8 [0/3] | 81.7 -> 71.4 [0/3] |
| RePlaid | ECE (%) | 5.6 -> 6.7 [3/3] | 8.5 -> 7.8 [0/3] | 10.7 -> 8.7 [0/3] | 11.8 -> 9.1 [0/3] | 12.5 -> 9.1 [0/3] |

### Fine-tune step 10k, e1

Mean entropy (nats) of the right / wrong empty cells, and the error rate of the argmax (%), mean of 3 seeds.

| method | arm | t = 0 | t = 0.2 | t = 0.4 | t = 0.6 | t = 0.8 |
|---|---|---:|---:|---:|---:|---:|
| DUO | ctrl | 0.121 / 0.481 (17.5) | 0.073 / 0.348 (15.8) | 0.032 / 0.196 (14.1) | 0.016 / 0.136 (13.2) | 0.014 / 0.133 (12.8) |
| DUO | sc | 0.202 / 0.662 (17.0) | 0.161 / 0.588 (15.1) | 0.113 / 0.504 (12.9) | 0.078 / 0.452 (10.7) | 0.060 / 0.462 (9.2) |
| S-FLM | ctrl | 0.049 / 0.221 (20.1) | 0.043 / 0.203 (19.8) | 0.029 / 0.150 (18.9) | 0.016 / 0.097 (18.0) | 0.008 / 0.058 (17.1) |
| S-FLM | sc | 0.049 / 0.220 (20.0) | 0.044 / 0.203 (19.7) | 0.032 / 0.165 (18.9) | 0.020 / 0.116 (17.6) | 0.013 / 0.086 (16.4) |
| E-FLM | ctrl | 0.075 / 0.341 (17.4) | 0.066 / 0.310 (17.0) | 0.047 / 0.247 (16.2) | 0.029 / 0.174 (15.3) | 0.017 / 0.115 (14.6) |
| E-FLM | sc | 0.068 / 0.312 (17.5) | 0.062 / 0.299 (17.0) | 0.048 / 0.250 (16.1) | 0.033 / 0.196 (15.0) | 0.022 / 0.153 (14.2) |
| RePlaid | ctrl | 0.136 / 0.522 (17.2) | 0.104 / 0.439 (16.6) | 0.074 / 0.348 (15.9) | 0.047 / 0.257 (15.0) | 0.024 / 0.162 (14.1) |
| RePlaid | sc | 0.120 / 0.480 (17.3) | 0.083 / 0.386 (15.4) | 0.052 / 0.293 (13.9) | 0.034 / 0.233 (12.6) | 0.025 / 0.193 (11.8) |

Separation and calibration, ctrl -> sc (mean of 3 seeds; [n/3] = seeds on which sc is above ctrl). gap = wrong - right entropy; AUROC = P(a wrong cell has more entropy than a right one); conf. err = share of the wrong cells with top probability >= 0.9; ECE in %.

| method | metric | t = 0 | t = 0.2 | t = 0.4 | t = 0.6 | t = 0.8 |
|---|---|---:|---:|---:|---:|---:|
| DUO | gap (nats) | 0.359 -> 0.460 [3/3] | 0.276 -> 0.426 [3/3] | 0.165 -> 0.391 [3/3] | 0.120 -> 0.374 [3/3] | 0.120 -> 0.402 [3/3] |
| DUO | AUROC | 0.839 -> 0.858 [3/3] | 0.801 -> 0.853 [3/3] | 0.711 -> 0.845 [3/3] | 0.653 -> 0.851 [3/3] | 0.640 -> 0.879 [3/3] |
| DUO | conf. err (%) | 41.3 -> 22.6 [0/3] | 57.5 -> 31.0 [0/3] | 76.6 -> 41.4 [0/3] | 84.0 -> 47.9 [0/3] | 84.5 -> 47.4 [0/3] |
| DUO | ECE (%) | 10.3 -> 6.2 [0/3] | 11.4 -> 6.6 [0/3] | 12.0 -> 6.9 [0/3] | 11.9 -> 6.4 [0/3] | 11.7 -> 5.7 [0/3] |
| S-FLM | gap (nats) | 0.172 -> 0.170 [0/3] | 0.160 -> 0.160 [1/3] | 0.121 -> 0.132 [3/3] | 0.081 -> 0.096 [3/3] | 0.049 -> 0.073 [3/3] |
| S-FLM | AUROC | 0.726 -> 0.724 [1/3] | 0.714 -> 0.714 [2/3] | 0.673 -> 0.687 [3/3] | 0.621 -> 0.642 [3/3] | 0.575 -> 0.605 [3/3] |
| S-FLM | conf. err (%) | 71.3 -> 71.4 [2/3] | 73.9 -> 73.8 [1/3] | 81.0 -> 79.1 [0/3] | 87.9 -> 85.4 [0/3] | 92.9 -> 89.4 [0/3] |
| S-FLM | ECE (%) | 16.7 -> 16.6 [1/3] | 16.8 -> 16.7 [1/3] | 16.8 -> 16.6 [0/3] | 16.8 -> 16.1 [0/3] | 16.5 -> 15.4 [0/3] |
| E-FLM | gap (nats) | 0.265 -> 0.244 [0/3] | 0.245 -> 0.236 [0/3] | 0.200 -> 0.202 [2/3] | 0.145 -> 0.163 [3/3] | 0.098 -> 0.131 [3/3] |
| E-FLM | AUROC | 0.804 -> 0.790 [0/3] | 0.791 -> 0.784 [0/3] | 0.757 -> 0.759 [2/3] | 0.705 -> 0.722 [3/3] | 0.648 -> 0.687 [3/3] |
| E-FLM | conf. err (%) | 55.3 -> 59.3 [3/3] | 59.5 -> 60.9 [3/3] | 68.1 -> 67.8 [1/3] | 77.7 -> 74.9 [0/3] | 85.6 -> 80.7 [0/3] |
| E-FLM | ECE (%) | 12.4 -> 13.0 [3/3] | 12.6 -> 12.8 [2/3] | 13.0 -> 12.9 [1/3] | 13.2 -> 12.7 [0/3] | 13.3 -> 12.5 [0/3] |
| RePlaid | gap (nats) | 0.387 -> 0.359 [0/3] | 0.336 -> 0.303 [0/3] | 0.274 -> 0.242 [0/3] | 0.210 -> 0.199 [1/3] | 0.138 -> 0.168 [3/3] |
| RePlaid | AUROC | 0.845 -> 0.842 [1/3] | 0.830 -> 0.824 [1/3] | 0.802 -> 0.788 [0/3] | 0.754 -> 0.754 [1/3] | 0.684 -> 0.727 [3/3] |
| RePlaid | conf. err (%) | 37.8 -> 41.6 [3/3] | 47.1 -> 52.6 [3/3] | 57.8 -> 64.0 [3/3] | 68.8 -> 71.4 [2/3] | 80.7 -> 76.6 [0/3] |
| RePlaid | ECE (%) | 9.6 -> 10.3 [3/3] | 10.5 -> 10.4 [2/3] | 11.4 -> 10.6 [0/3] | 12.0 -> 10.4 [0/3] | 12.4 -> 10.1 [0/3] |

### Fine-tune step 10k, e2

Mean entropy (nats) of the right / wrong empty cells, and the error rate of the argmax (%), mean of 3 seeds.

| method | arm | t = 0 | t = 0.2 | t = 0.4 | t = 0.6 | t = 0.8 |
|---|---|---:|---:|---:|---:|---:|
| DUO | ctrl | 0.121 / 0.481 (17.5) | 0.070 / 0.340 (15.7) | 0.029 / 0.190 (13.9) | 0.015 / 0.132 (12.7) | 0.012 / 0.123 (12.1) |
| DUO | sc | 0.202 / 0.662 (17.0) | 0.158 / 0.587 (14.8) | 0.109 / 0.494 (12.5) | 0.074 / 0.444 (10.4) | 0.056 / 0.438 (8.6) |
| S-FLM | ctrl | 0.049 / 0.221 (20.1) | 0.042 / 0.201 (19.9) | 0.028 / 0.146 (19.0) | 0.016 / 0.094 (18.0) | 0.008 / 0.057 (17.1) |
| S-FLM | sc | 0.049 / 0.220 (20.1) | 0.043 / 0.200 (19.7) | 0.031 / 0.161 (18.9) | 0.019 / 0.115 (17.7) | 0.013 / 0.086 (16.4) |
| E-FLM | ctrl | 0.075 / 0.341 (17.4) | 0.065 / 0.307 (17.0) | 0.045 / 0.238 (16.2) | 0.027 / 0.164 (15.3) | 0.015 / 0.108 (14.7) |
| E-FLM | sc | 0.068 / 0.312 (17.5) | 0.062 / 0.296 (17.0) | 0.046 / 0.243 (16.2) | 0.031 / 0.189 (15.1) | 0.021 / 0.144 (14.2) |
| RePlaid | ctrl | 0.136 / 0.523 (17.2) | 0.101 / 0.430 (16.5) | 0.070 / 0.334 (15.8) | 0.044 / 0.241 (15.0) | 0.022 / 0.150 (14.1) |
| RePlaid | sc | 0.120 / 0.479 (17.2) | 0.080 / 0.376 (15.3) | 0.048 / 0.278 (13.8) | 0.031 / 0.217 (12.6) | 0.023 / 0.179 (11.9) |

Separation and calibration, ctrl -> sc (mean of 3 seeds; [n/3] = seeds on which sc is above ctrl). gap = wrong - right entropy; AUROC = P(a wrong cell has more entropy than a right one); conf. err = share of the wrong cells with top probability >= 0.9; ECE in %.

| method | metric | t = 0 | t = 0.2 | t = 0.4 | t = 0.6 | t = 0.8 |
|---|---|---:|---:|---:|---:|---:|
| DUO | gap (nats) | 0.359 -> 0.460 [3/3] | 0.270 -> 0.428 [3/3] | 0.161 -> 0.385 [3/3] | 0.117 -> 0.370 [3/3] | 0.111 -> 0.382 [3/3] |
| DUO | AUROC | 0.839 -> 0.858 [3/3] | 0.798 -> 0.853 [3/3] | 0.706 -> 0.842 [3/3] | 0.648 -> 0.853 [3/3] | 0.632 -> 0.875 [3/3] |
| DUO | conf. err (%) | 41.3 -> 22.6 [0/3] | 58.6 -> 31.5 [0/3] | 77.4 -> 42.6 [0/3] | 84.6 -> 49.1 [0/3] | 86.0 -> 50.6 [0/3] |
| DUO | ECE (%) | 10.3 -> 6.2 [0/3] | 11.4 -> 6.4 [0/3] | 11.9 -> 6.7 [0/3] | 11.5 -> 6.3 [0/3] | 11.1 -> 5.4 [0/3] |
| S-FLM | gap (nats) | 0.173 -> 0.171 [2/3] | 0.158 -> 0.157 [0/3] | 0.118 -> 0.130 [3/3] | 0.079 -> 0.096 [3/3] | 0.049 -> 0.074 [3/3] |
| S-FLM | AUROC | 0.726 -> 0.724 [1/3] | 0.714 -> 0.714 [1/3] | 0.673 -> 0.687 [3/3] | 0.620 -> 0.643 [3/3] | 0.574 -> 0.607 [3/3] |
| S-FLM | conf. err (%) | 71.3 -> 71.5 [1/3] | 74.1 -> 74.1 [2/3] | 81.4 -> 79.6 [0/3] | 88.2 -> 85.5 [0/3] | 93.0 -> 89.4 [0/3] |
| S-FLM | ECE (%) | 16.7 -> 16.7 [1/3] | 16.9 -> 16.7 [1/3] | 17.0 -> 16.8 [1/3] | 16.8 -> 16.2 [0/3] | 16.5 -> 15.4 [0/3] |
| E-FLM | gap (nats) | 0.265 -> 0.244 [0/3] | 0.242 -> 0.235 [0/3] | 0.193 -> 0.197 [3/3] | 0.137 -> 0.159 [3/3] | 0.092 -> 0.124 [3/3] |
| E-FLM | AUROC | 0.804 -> 0.790 [0/3] | 0.791 -> 0.784 [0/3] | 0.755 -> 0.758 [2/3] | 0.699 -> 0.720 [3/3] | 0.642 -> 0.683 [3/3] |
| E-FLM | conf. err (%) | 55.3 -> 59.3 [3/3] | 60.1 -> 61.2 [2/3] | 69.4 -> 68.5 [0/3] | 79.3 -> 75.9 [0/3] | 86.6 -> 81.8 [0/3] |
| E-FLM | ECE (%) | 12.4 -> 13.0 [3/3] | 12.7 -> 12.9 [3/3] | 13.2 -> 13.0 [0/3] | 13.5 -> 13.0 [0/3] | 13.5 -> 12.7 [0/3] |
| RePlaid | gap (nats) | 0.387 -> 0.358 [0/3] | 0.329 -> 0.296 [0/3] | 0.263 -> 0.229 [0/3] | 0.198 -> 0.186 [1/3] | 0.127 -> 0.156 [3/3] |
| RePlaid | AUROC | 0.845 -> 0.842 [1/3] | 0.829 -> 0.822 [1/3] | 0.797 -> 0.781 [0/3] | 0.748 -> 0.746 [1/3] | 0.674 -> 0.717 [3/3] |
| RePlaid | conf. err (%) | 37.7 -> 41.7 [3/3] | 48.2 -> 53.9 [3/3] | 60.0 -> 66.3 [3/3] | 71.1 -> 73.7 [2/3] | 82.3 -> 78.5 [0/3] |
| RePlaid | ECE (%) | 9.6 -> 10.2 [3/3] | 10.7 -> 10.5 [2/3] | 11.6 -> 10.8 [0/3] | 12.2 -> 10.5 [0/3] | 12.6 -> 10.3 [0/3] |
<!-- entropy:end -->

## Board accuracy (%, 2000 hard validation boards)

<!-- report:begin -->
| method | arm | LR | eval | step | seed 1 | seed 2 | seed 3 | mean | std | arm − ctrl, per seed | arm − ctrl, mean |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| duo | init | 3e-4 | e1 | 0k | 47.9 | 59.4 | 66.8 | 58.0 | 9.5 |  |  |
| duo | ctrl | 3e-4 | e1 | 5k | 51.6 | 62.4 | 69.6 | 61.2 | 9.0 |  |  |
| duo | ctrl | 3e-4 | e1 | 10k | 53.4 | 64.2 | 70.3 | 62.7 | 8.6 |  |  |
| duo | sc | 3e-4 | e1 | 5k | 69.8 | 80.0 | 83.3 | 77.7 | 7.0 | 1: +18.1 / 2: +17.6 / 3: +13.7 | +16.5 |
| duo | sc | 3e-4 | e1 | 10k | 72.6 | 79.7 | 84.3 | 78.9 | 5.9 | 1: +19.1 / 2: +15.5 / 3: +14.0 | +16.2 |
| duo | sc-g0.9 | 3e-4 | e1 | 5k | 68.8 | 79.3 | 82.2 | 76.8 | 7.0 | 1: +17.2 / 2: +17.0 / 3: +12.6 | +15.6 |
| duo | sc-g0.9 | 3e-4 | e1 | 10k | 72.0 | 79.9 | 85.0 | 79.0 | 6.6 | 1: +18.6 / 2: +15.7 / 3: +14.7 | +16.3 |
| duo | sc-g0.5 | 3e-4 | e1 | 5k | 68.5 | 78.8 | 82.0 | 76.5 | 7.0 | 1: +16.9 / 2: +16.5 / 3: +12.4 | +15.2 |
| duo | sc-g0.5 | 3e-4 | e1 | 10k | 73.0 | 81.8 | 85.4 | 80.0 | 6.3 | 1: +19.6 / 2: +17.5 / 3: +15.0 | +17.4 |
| duo | init | 3e-4 | e2 | 0k | 53.8 | 65.2 | 70.9 | 63.3 | 8.7 |  |  |
| duo | ctrl | 3e-4 | e2 | 5k | 57.4 | 66.8 | 72.5 | 65.5 | 7.6 |  |  |
| duo | ctrl | 3e-4 | e2 | 10k | 59.5 | 67.0 | 73.9 | 66.8 | 7.2 |  |  |
| duo | sc | 3e-4 | e2 | 5k | 66.6 | 83.3 | 85.2 | 78.4 | 10.2 | 1: +9.2 / 2: +16.5 / 3: +12.8 | +12.9 |
| duo | sc | 3e-4 | e2 | 10k | 70.2 | 83.2 | 86.9 | 80.1 | 8.7 | 1: +10.8 / 2: +16.2 / 3: +13.0 | +13.3 |
| duo | sc-g0.9 | 3e-4 | e2 | 5k | 66.6 | 82.3 | 85.5 | 78.1 | 10.1 | 1: +9.2 / 2: +15.5 / 3: +13.0 | +12.6 |
| duo | sc-g0.9 | 3e-4 | e2 | 10k | 68.9 | 83.3 | 86.4 | 79.5 | 9.3 | 1: +9.4 / 2: +16.2 / 3: +12.5 | +12.7 |
| duo | sc-g0.5 | 3e-4 | e2 | 5k | 68.5 | 80.6 | 85.2 | 78.1 | 8.7 | 1: +11.1 / 2: +13.9 / 3: +12.8 | +12.6 |
| duo | sc-g0.5 | 3e-4 | e2 | 10k | 69.2 | 82.6 | 85.9 | 79.2 | 8.8 | 1: +9.7 / 2: +15.5 / 3: +12.0 | +12.4 |
| sfm | init | 3e-4 | e1 | 0k | 39.5 | 39.5 | 40.2 | 39.7 | 0.4 |  |  |
| sfm | ctrl | 3e-4 | e1 | 5k | 37.9 | 38.9 | 38.2 | 38.3 | 0.5 |  |  |
| sfm | ctrl | 3e-4 | e1 | 10k | 37.0 | 37.5 | 38.1 | 37.6 | 0.6 |  |  |
| sfm | sc | 3e-4 | e1 | 5k | 46.1 | 44.1 | 44.9 | 45.0 | 1.0 | 1: +8.2 / 2: +5.3 / 3: +6.6 | +6.7 |
| sfm | sc | 3e-4 | e1 | 10k | 43.6 | 41.2 | 41.6 | 42.2 | 1.3 | 1: +6.6 / 2: +3.7 / 3: +3.5 | +4.6 |
| sfm | sc-g0.9 | 3e-4 | e1 | 5k | 45.1 | 44.8 | 44.9 | 44.9 | 0.2 | 1: +7.2 / 2: +5.9 / 3: +6.6 | +6.6 |
| sfm | sc-g0.9 | 3e-4 | e1 | 10k | 41.2 | 42.8 | 42.4 | 42.1 | 0.8 | 1: +4.1 / 2: +5.2 / 3: +4.3 | +4.5 |
| sfm | sc-g0.5 | 3e-4 | e1 | 5k | 44.9 | 41.9 | 43.4 | 43.4 | 1.5 | 1: +7.0 / 2: +3.0 / 3: +5.2 | +5.1 |
| sfm | sc-g0.5 | 3e-4 | e1 | 10k | 40.9 | 41.0 | 40.4 | 40.8 | 0.3 | 1: +3.9 / 2: +3.5 / 3: +2.3 | +3.2 |
| sfm | init | 3e-4 | e2 | 0k | 38.0 | 38.4 | 38.6 | 38.3 | 0.3 |  |  |
| sfm | ctrl | 3e-4 | e2 | 5k | 37.4 | 38.0 | 37.7 | 37.7 | 0.3 |  |  |
| sfm | ctrl | 3e-4 | e2 | 10k | 36.4 | 36.6 | 37.7 | 36.9 | 0.7 |  |  |
| sfm | sc | 3e-4 | e2 | 5k | 45.6 | 42.7 | 44.2 | 44.2 | 1.5 | 1: +8.2 / 2: +4.7 / 3: +6.5 | +6.5 |
| sfm | sc | 3e-4 | e2 | 10k | 43.0 | 40.6 | 41.3 | 41.6 | 1.2 | 1: +6.6 / 2: +4.0 / 3: +3.6 | +4.7 |
| sfm | sc-g0.9 | 3e-4 | e2 | 5k | 44.0 | 43.0 | 43.9 | 43.6 | 0.5 | 1: +6.6 / 2: +5.1 / 3: +6.1 | +6.0 |
| sfm | sc-g0.9 | 3e-4 | e2 | 10k | 40.2 | 41.9 | 41.9 | 41.3 | 1.0 | 1: +3.9 / 2: +5.2 / 3: +4.2 | +4.4 |
| sfm | sc-g0.5 | 3e-4 | e2 | 5k | 44.1 | 41.6 | 42.8 | 42.8 | 1.3 | 1: +6.7 / 2: +3.6 / 3: +5.1 | +5.1 |
| sfm | sc-g0.5 | 3e-4 | e2 | 10k | 40.6 | 40.2 | 40.4 | 40.4 | 0.2 | 1: +4.3 / 2: +3.6 / 3: +2.6 | +3.5 |
| eflm | init | 3e-4 | e1 | 0k | 49.0 | 54.6 | 30.1 | 44.6 | 12.8 |  |  |
| eflm | ctrl | 3e-4 | e1 | 5k | 51.5 | 56.1 | 30.8 | 46.2 | 13.5 |  |  |
| eflm | ctrl | 3e-4 | e1 | 10k | 49.5 | 52.3 | 28.4 | 43.4 | 13.1 |  |  |
| eflm | sc | 3e-4 | e1 | 5k | 55.0 | 58.4 | 34.2 | 49.2 | 13.1 | 1: +3.5 / 2: +2.2 / 3: +3.4 | +3.0 |
| eflm | sc | 3e-4 | e1 | 10k | 50.9 | 53.8 | 29.1 | 44.6 | 13.5 | 1: +1.4 / 2: +1.4 / 3: +0.7 | +1.2 |
| eflm | sc-g0.9 | 3e-4 | e1 | 5k | 55.0 | 58.1 | 33.9 | 49.0 | 13.2 | 1: +3.5 / 2: +1.9 / 3: +3.1 | +2.9 |
| eflm | sc-g0.9 | 3e-4 | e1 | 10k | 51.8 | 52.7 | 29.5 | 44.7 | 13.1 | 1: +2.3 / 2: +0.4 / 3: +1.1 | +1.3 |
| eflm | sc-g0.5 | 3e-4 | e1 | 5k | 54.6 | 57.7 | 33.2 | 48.5 | 13.3 | 1: +3.1 / 2: +1.6 / 3: +2.4 | +2.3 |
| eflm | sc-g0.5 | 3e-4 | e1 | 10k | 51.4 | 53.2 | 29.8 | 44.8 | 13.1 | 1: +1.9 / 2: +0.9 / 3: +1.3 | +1.4 |
| eflm | init | 3e-4 | e2 | 0k | 49.9 | 54.0 | 30.2 | 44.7 | 12.7 |  |  |
| eflm | ctrl | 3e-4 | e2 | 5k | 51.3 | 55.5 | 30.1 | 45.6 | 13.6 |  |  |
| eflm | ctrl | 3e-4 | e2 | 10k | 49.0 | 51.9 | 27.7 | 42.9 | 13.3 |  |  |
| eflm | sc | 3e-4 | e2 | 5k | 54.4 | 58.3 | 34.3 | 49.0 | 12.9 | 1: +3.1 / 2: +2.8 / 3: +4.2 | +3.4 |
| eflm | sc | 3e-4 | e2 | 10k | 50.8 | 53.6 | 28.3 | 44.2 | 13.9 | 1: +1.8 / 2: +1.7 / 3: +0.6 | +1.4 |
| eflm | sc-g0.9 | 3e-4 | e2 | 5k | 54.4 | 58.4 | 34.1 | 49.0 | 13.0 | 1: +3.1 / 2: +2.9 / 3: +4.0 | +3.3 |
| eflm | sc-g0.9 | 3e-4 | e2 | 10k | 51.5 | 52.9 | 29.2 | 44.6 | 13.3 | 1: +2.5 / 2: +1.0 / 3: +1.6 | +1.7 |
| eflm | sc-g0.5 | 3e-4 | e2 | 5k | 53.9 | 57.6 | 33.1 | 48.2 | 13.2 | 1: +2.6 / 2: +2.1 / 3: +3.0 | +2.6 |
| eflm | sc-g0.5 | 3e-4 | e2 | 10k | 51.3 | 53.0 | 29.1 | 44.5 | 13.4 | 1: +2.3 / 2: +1.1 / 3: +1.4 | +1.6 |
| replaid | init | 3e-4 | e1 | 0k | 48.6 | 51.0 | 51.5 | 50.4 | 1.5 |  |  |
| replaid | ctrl | 3e-4 | e1 | 5k | 52.8 | 53.1 | 55.1 | 53.7 | 1.3 |  |  |
| replaid | ctrl | 3e-4 | e1 | 10k | 52.7 | 52.6 | 55.2 | 53.5 | 1.5 |  |  |
| replaid | sc | 3e-4 | e1 | 5k | 58.6 | 60.4 | 65.2 | 61.4 | 3.4 | 1: +5.8 / 2: +7.2 / 3: +10.1 | +7.7 |
| replaid | sc | 3e-4 | e1 | 10k | 56.1 | 58.1 | 61.3 | 58.5 | 2.6 | 1: +3.4 / 2: +5.5 / 3: +6.0 | +5.0 |
| replaid | sc-g0.9 | 3e-4 | e1 | 5k | 58.9 | 59.8 | 63.2 | 60.6 | 2.3 | 1: +6.1 / 2: +6.6 / 3: +8.1 | +6.9 |
| replaid | sc-g0.9 | 3e-4 | e1 | 10k | 56.8 | 58.0 | 60.3 | 58.4 | 1.8 | 1: +4.1 / 2: +5.4 / 3: +5.0 | +4.8 |
| replaid | sc-g0.5 | 3e-4 | e1 | 5k | 57.0 | 59.0 | 62.6 | 59.5 | 2.8 | 1: +4.2 / 2: +5.8 / 3: +7.5 | +5.8 |
| replaid | sc-g0.5 | 3e-4 | e1 | 10k | 57.3 | 57.9 | 61.4 | 58.8 | 2.2 | 1: +4.6 / 2: +5.2 / 3: +6.1 | +5.3 |
| replaid | init | 3e-4 | e2 | 0k | 49.5 | 51.3 | 52.6 | 51.1 | 1.6 |  |  |
| replaid | ctrl | 3e-4 | e2 | 5k | 52.5 | 53.2 | 55.2 | 53.6 | 1.4 |  |  |
| replaid | ctrl | 3e-4 | e2 | 10k | 51.8 | 52.3 | 55.1 | 53.1 | 1.8 |  |  |
| replaid | sc | 3e-4 | e2 | 5k | 59.5 | 61.1 | 65.1 | 61.9 | 2.9 | 1: +7.0 / 2: +7.9 / 3: +9.9 | +8.3 |
| replaid | sc | 3e-4 | e2 | 10k | 56.4 | 58.5 | 61.3 | 58.7 | 2.4 | 1: +4.5 / 2: +6.1 / 3: +6.2 | +5.6 |
| replaid | sc-g0.9 | 3e-4 | e2 | 5k | 59.6 | 61.0 | 64.7 | 61.7 | 2.7 | 1: +7.1 / 2: +7.7 / 3: +9.5 | +8.1 |
| replaid | sc-g0.9 | 3e-4 | e2 | 10k | 57.5 | 58.1 | 60.3 | 58.6 | 1.5 | 1: +5.6 / 2: +5.8 / 3: +5.2 | +5.5 |
| replaid | sc-g0.5 | 3e-4 | e2 | 5k | 58.1 | 60.0 | 62.7 | 60.3 | 2.3 | 1: +5.6 / 2: +6.8 / 3: +7.5 | +6.6 |
| replaid | sc-g0.5 | 3e-4 | e2 | 10k | 57.2 | 58.5 | 62.0 | 59.2 | 2.5 | 1: +5.4 / 2: +6.2 / 3: +6.9 | +6.1 |
<!-- report:end -->

## Board accuracy at fine-tune step 10k by sampling steps (%, mean over seeds)

Does `sc` reach ctrl's accuracy in fewer sampling steps (2026-11-20)? Yes: `sc` matches ctrl's 180-step accuracy at
8-32 steps for DUO (per seed 16 / 8 / 8 on e1, 32 / 8 / 8 on e2), 16 for S-FLM (every seed), 32-64 for E-FLM. ctrl
itself saturates by 16-32 steps, so the gain is a higher plateau from 8 steps up, not an earlier saturation. At 4
steps there is no reliable gain (DUO seed 1 loses ~11 points, E-FLM level, S-FLM +1 to +4). gamma 0.9 / 0.5 = gamma 1
within a point. RePlaid (2026-12-20): `sc` passes ctrl's 180-step accuracy at 8 / 4 steps (e1 / e2, mean of seeds)
and gains at every step count, also at 4 (+5.7 / +6.6).

<!-- few:begin -->
| method | arm | eval | 4 | 8 | 16 | 32 | 64 | 128 | 180 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| duo | ctrl | e1 | 51.8 | 57.8 | 61.5 | 61.3 | 61.7 | 62.9 | 62.7 |
| duo | sc | e1 | 50.5 | 62.9 | 70.8 | 74.8 | 77.0 | 78.8 | 78.9 |
| duo | sc-g0.9 | e1 | 49.8 | 62.7 | 70.8 | 74.7 | 77.5 | 79.5 | 79.0 |
| duo | sc-g0.5 | e1 | 49.4 | 61.6 | 71.2 | 75.3 | 78.0 | 79.2 | 80.0 |
| duo | ctrl | e2 | 53.9 | 59.7 | 63.7 | 64.1 | 65.3 | 65.7 | 66.8 |
| duo | sc | e2 | 51.9 | 63.6 | 70.4 | 74.8 | 77.5 | 79.3 | 80.1 |
| duo | sc-g0.9 | e2 | 51.7 | 62.4 | 70.2 | 74.3 | 77.5 | 78.4 | 79.5 |
| duo | sc-g0.5 | e2 | 52.0 | 62.5 | 70.4 | 74.0 | 77.0 | 78.0 | 79.2 |
| sfm | ctrl | e1 | 24.6 | 31.9 | 35.3 | 36.7 | 37.3 | 37.7 | 37.6 |
| sfm | sc | e1 | 27.2 | 35.8 | 40.0 | 42.0 | 42.9 | 43.1 | 42.2 |
| sfm | sc-g0.9 | e1 | 26.3 | 34.5 | 39.1 | 40.5 | 41.4 | 41.9 | 42.1 |
| sfm | sc-g0.5 | e1 | 26.2 | 35.0 | 38.6 | 40.0 | 40.8 | 41.2 | 40.8 |
| sfm | ctrl | e2 | 24.5 | 31.5 | 34.7 | 36.0 | 36.5 | 37.0 | 36.9 |
| sfm | sc | e2 | 27.0 | 35.4 | 39.5 | 41.1 | 41.9 | 42.3 | 41.6 |
| sfm | sc-g0.9 | e2 | 26.4 | 34.1 | 38.6 | 40.2 | 41.1 | 41.3 | 41.3 |
| sfm | sc-g0.5 | e2 | 26.1 | 34.5 | 38.2 | 39.5 | 40.4 | 40.7 | 40.4 |
| eflm | ctrl | e1 | 32.9 | 38.4 | 40.7 | 41.7 | 42.4 | 42.7 | 43.4 |
| eflm | sc | e1 | 33.1 | 39.1 | 42.0 | 43.5 | 44.2 | 44.3 | 44.6 |
| eflm | sc-g0.9 | e1 | 33.4 | 39.1 | 42.2 | 43.5 | 44.0 | 44.5 | 44.7 |
| eflm | sc-g0.5 | e1 | 33.2 | 39.2 | 42.1 | 43.5 | 44.2 | 44.7 | 44.8 |
| eflm | ctrl | e2 | 33.0 | 37.9 | 40.4 | 41.4 | 41.8 | 42.1 | 42.9 |
| eflm | sc | e2 | 33.3 | 39.3 | 42.0 | 43.3 | 44.0 | 44.2 | 44.2 |
| eflm | sc-g0.9 | e2 | 33.6 | 39.5 | 42.2 | 43.4 | 44.1 | 44.4 | 44.6 |
| eflm | sc-g0.5 | e2 | 33.7 | 39.3 | 42.0 | 43.2 | 44.0 | 44.4 | 44.5 |
| replaid | ctrl | e1 | 47.5 | 50.1 | 52.4 | 52.6 | 53.0 | 53.6 | 53.5 |
| replaid | sc | e1 | 53.2 | 56.0 | 57.3 | 58.6 | 58.4 | 58.3 | 58.5 |
| replaid | sc-g0.9 | e1 | 53.6 | 56.3 | 57.5 | 59.2 | 58.3 | 58.2 | 58.4 |
| replaid | sc-g0.5 | e1 | 53.7 | 56.6 | 57.9 | 59.2 | 59.1 | 58.5 | 58.8 |
| replaid | ctrl | e2 | 46.9 | 50.4 | 52.0 | 52.3 | 53.0 | 53.3 | 53.1 |
| replaid | sc | e2 | 53.5 | 56.2 | 57.3 | 58.6 | 58.7 | 58.5 | 58.7 |
| replaid | sc-g0.9 | e2 | 53.9 | 56.5 | 57.7 | 59.1 | 58.6 | 58.8 | 58.6 |
| replaid | sc-g0.5 | e2 | 54.5 | 56.7 | 58.3 | 59.7 | 59.1 | 58.6 | 59.2 |
<!-- few:end -->

## Board accuracy at fine-tune step 5k by sampling steps (%, mean over seeds)

<!-- few5k:begin -->
| method | arm | eval | 4 | 8 | 16 | 32 | 64 | 128 | 180 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| duo | ctrl | e1 | 52.5 | 58.3 | 61.3 | 60.2 | 61.7 | 60.9 | 61.2 |
| duo | sc | e1 | 44.3 | 59.7 | 69.7 | 73.7 | 75.5 | 77.6 | 77.7 |
| duo | sc-g0.9 | e1 | 45.3 | 60.5 | 69.4 | 72.8 | 75.7 | 77.3 | 76.8 |
| duo | sc-g0.5 | e1 | 46.5 | 60.1 | 69.0 | 72.3 | 74.4 | 75.7 | 76.5 |
| duo | ctrl | e2 | 55.6 | 60.0 | 63.6 | 64.0 | 64.7 | 65.6 | 65.5 |
| duo | sc | e2 | 47.2 | 59.5 | 68.2 | 73.5 | 75.8 | 77.8 | 78.4 |
| duo | sc-g0.9 | e2 | 47.7 | 59.7 | 68.7 | 73.2 | 75.4 | 77.3 | 78.1 |
| duo | sc-g0.5 | e2 | 49.8 | 61.0 | 69.5 | 73.4 | 75.9 | 77.4 | 78.1 |
| sfm | ctrl | e1 | 27.3 | 32.7 | 35.0 | 36.4 | 37.4 | 38.3 | 38.3 |
| sfm | sc | e1 | 30.2 | 38.3 | 41.8 | 43.6 | 44.8 | 45.5 | 45.0 |
| sfm | sc-g0.9 | e1 | 30.7 | 37.7 | 41.9 | 43.4 | 44.5 | 45.0 | 44.9 |
| sfm | sc-g0.5 | e1 | 28.9 | 36.4 | 40.4 | 42.6 | 43.5 | 44.1 | 43.4 |
| sfm | ctrl | e2 | 26.9 | 32.0 | 34.5 | 35.9 | 36.8 | 37.6 | 37.7 |
| sfm | sc | e2 | 30.2 | 37.9 | 41.1 | 42.8 | 44.0 | 45.0 | 44.2 |
| sfm | sc-g0.9 | e2 | 30.5 | 37.0 | 40.6 | 42.4 | 43.5 | 44.1 | 43.6 |
| sfm | sc-g0.5 | e2 | 29.0 | 35.7 | 39.3 | 41.4 | 42.3 | 43.0 | 42.8 |
| eflm | ctrl | e1 | 36.6 | 41.6 | 43.8 | 44.9 | 45.3 | 45.6 | 46.2 |
| eflm | sc | e1 | 37.2 | 43.6 | 46.6 | 48.0 | 48.8 | 48.9 | 49.2 |
| eflm | sc-g0.9 | e1 | 37.3 | 44.0 | 46.8 | 48.0 | 48.6 | 49.0 | 49.0 |
| eflm | sc-g0.5 | e1 | 37.2 | 43.4 | 46.2 | 47.5 | 48.1 | 48.4 | 48.5 |
| eflm | ctrl | e2 | 36.9 | 41.6 | 43.8 | 44.6 | 45.0 | 45.3 | 45.6 |
| eflm | sc | e2 | 37.7 | 43.8 | 46.6 | 47.9 | 48.7 | 49.0 | 49.0 |
| eflm | sc-g0.9 | e2 | 37.9 | 44.3 | 46.8 | 48.0 | 48.6 | 48.8 | 49.0 |
| eflm | sc-g0.5 | e2 | 38.0 | 43.5 | 46.2 | 47.3 | 47.8 | 48.1 | 48.2 |
| replaid | ctrl | e1 | 48.0 | 51.1 | 51.7 | 52.7 | 52.9 | 53.4 | 53.7 |
| replaid | sc | e1 | 55.3 | 58.6 | 60.0 | 61.2 | 60.8 | 61.0 | 61.4 |
| replaid | sc-g0.9 | e1 | 55.9 | 58.8 | 59.8 | 60.7 | 61.0 | 61.1 | 60.6 |
| replaid | sc-g0.5 | e1 | 54.8 | 57.6 | 58.8 | 60.1 | 60.0 | 59.5 | 59.5 |
| replaid | ctrl | e2 | 48.0 | 51.6 | 52.5 | 52.9 | 53.9 | 53.7 | 53.6 |
| replaid | sc | e2 | 56.5 | 59.4 | 60.7 | 61.5 | 61.4 | 61.5 | 61.9 |
| replaid | sc-g0.9 | e2 | 56.5 | 59.4 | 60.4 | 61.3 | 61.6 | 61.8 | 61.7 |
| replaid | sc-g0.5 | e2 | 56.4 | 58.6 | 59.7 | 60.7 | 61.2 | 60.5 | 60.3 |
<!-- few5k:end -->

## The four models at fine-tune step 10k, 180 sampling steps (board accuracy %, mean ± std over seeds)

<!-- models:begin -->
| arm | eval | duo | sfm | eflm | replaid |
|---|---|---:|---:|---:|---:|
| ctrl | e1 | 62.7 ± 8.6 | 37.6 ± 0.6 | 43.4 ± 13.1 | 53.5 ± 1.5 |
| ctrl | e3, best kappa_t | 78.5 ± 5.4 (k0.8) | 55.4 ± 0.7 (k0.8) | 68.6 ± 9.0 (k0.8) | 71.3 ± 1.4 (k0.8) |
| ctrl | e2 | 66.8 ± 7.2 | 36.9 ± 0.7 | 42.9 ± 13.3 | 53.1 ± 1.8 |
| ctrl | e4, best kappa_t | 80.7 ± 4.8 (k0.8) | 55.2 ± 0.7 (k0.8) | 68.7 ± 9.7 (k0.8) | 71.4 ± 1.0 (k0.8) |
| sc | e1 | 78.9 ± 5.9 | 42.2 ± 1.3 | 44.6 ± 13.5 | 58.5 ± 2.6 |
| sc | e3, best kappa_t | 88.8 ± 4.3 (k0.8) | 60.6 ± 1.9 (k0.8) | 69.8 ± 10.8 (k0.8) | 79.6 ± 1.7 (k0.8) |
| sc | e2 | 80.1 ± 8.7 | 41.6 ± 1.2 | 44.2 ± 13.9 | 58.7 ± 2.4 |
| sc | e4, best kappa_t | 90.8 ± 4.8 (k0.8) | 60.2 ± 1.2 (k0.8) | 70.1 ± 10.1 (k0.8) | 79.8 ± 2.1 (k0.8) |
| sc-g0.9 | e1 | 79.0 ± 6.6 | 42.1 ± 0.8 | 44.7 ± 13.1 | 58.4 ± 1.8 |
| sc-g0.9 | e3, best kappa_t | 88.4 ± 4.2 (k0.8) | 60.8 ± 1.2 (k0.8) | 70.1 ± 9.9 (k0.8) | 79.5 ± 1.8 (k0.8) |
| sc-g0.9 | e2 | 79.5 ± 9.3 | 41.3 ± 1.0 | 44.6 ± 13.3 | 58.6 ± 1.5 |
| sc-g0.9 | e4, best kappa_t | 90.7 ± 5.1 (k0.8) | 60.4 ± 0.6 (k0.8) | 69.6 ± 9.7 (k0.8) | 79.7 ± 1.4 (k0.8) |
| sc-g0.5 | e1 | 80.0 ± 6.3 | 40.8 ± 0.3 | 44.8 ± 13.1 | 58.8 ± 2.2 |
| sc-g0.5 | e3, best kappa_t | 90.3 ± 3.7 (k0.8) | 59.9 ± 1.4 (k0.8) | 70.0 ± 9.1 (k0.8) | 81.5 ± 1.4 (k0.8) |
| sc-g0.5 | e2 | 79.2 ± 8.8 | 40.4 ± 0.2 | 44.5 ± 13.4 | 59.2 ± 2.5 |
| sc-g0.5 | e4, best kappa_t | 91.8 ± 4.3 (k0.8) | 59.4 ± 1.2 (k0.8) | 70.0 ± 9.3 (k0.8) | 81.1 ± 1.7 (k0.8) |
<!-- models:end -->

## Psi-sampler at fine-tune step 10k by sampling steps (board accuracy %, mean over seeds)

<!-- psi:begin -->
| method | arm | eval | kappa_t | 4 | 8 | 16 | 32 | 64 | 128 | 180 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| duo | ctrl | e1 | 1 (no Psi) | 51.8 | 57.8 | 61.5 | 61.3 | 61.7 | 62.9 | 62.7 |
| duo | ctrl | e3 | k0.99 | 52.1 | 58.1 | 61.7 | 61.5 | 63.1 | 63.6 | 65.3 |
| duo | ctrl | e3 | k0.95 | 52.2 | 58.3 | 62.7 | 63.9 | 66.0 | 68.2 | 70.5 |
| duo | ctrl | e3 | k0.9 | 52.3 | 58.9 | 62.7 | 65.7 | 68.7 | 72.2 | 74.5 |
| duo | ctrl | e3 | k0.8 | 52.2 | 59.6 | 64.0 | 67.9 | 71.2 | 77.1 | 78.5 |
| duo | ctrl | e3 | eta0.05 | 52.5 | 58.4 | 63.2 | 64.3 | 67.7 | 71.3 | 72.6 |
| duo | sc | e1 | 1 (no Psi) | 50.5 | 62.9 | 70.8 | 74.8 | 77.0 | 78.8 | 78.9 |
| duo | sc | e3 | k0.99 | 49.7 | 64.2 | 71.3 | 74.7 | 78.3 | 78.4 | 80.4 |
| duo | sc | e3 | k0.95 | 50.0 | 64.0 | 72.7 | 76.9 | 79.8 | 82.3 | 84.0 |
| duo | sc | e3 | k0.9 | 50.2 | 64.9 | 73.6 | 78.4 | 81.5 | 84.3 | 86.3 |
| duo | sc | e3 | k0.8 | 50.7 | 65.8 | 75.7 | 80.7 | 83.7 | 87.2 | 88.8 |
| duo | sc | e3 | eta0.05 | 50.1 | 64.3 | 73.2 | 77.8 | 80.6 | 83.7 | 84.8 |
| duo | sc-g0.9 | e1 | 1 (no Psi) | 49.8 | 62.7 | 70.8 | 74.7 | 77.5 | 79.5 | 79.0 |
| duo | sc-g0.9 | e3 | k0.99 | 49.4 | 63.7 | 71.0 | 74.7 | 78.0 | 78.7 | 80.4 |
| duo | sc-g0.9 | e3 | k0.95 | 48.8 | 63.5 | 72.7 | 76.7 | 80.0 | 82.1 | 83.6 |
| duo | sc-g0.9 | e3 | k0.9 | 49.1 | 63.9 | 73.7 | 78.7 | 82.0 | 84.6 | 86.5 |
| duo | sc-g0.9 | e3 | k0.8 | 50.0 | 66.0 | 74.8 | 80.5 | 84.0 | 87.2 | 88.4 |
| duo | sc-g0.9 | e3 | eta0.05 | 49.0 | 64.1 | 72.9 | 78.0 | 81.5 | 83.5 | 85.1 |
| duo | sc-g0.5 | e1 | 1 (no Psi) | 49.4 | 61.6 | 71.2 | 75.3 | 78.0 | 79.2 | 80.0 |
| duo | sc-g0.5 | e3 | k0.99 | 48.2 | 63.6 | 71.3 | 75.0 | 78.6 | 79.1 | 81.3 |
| duo | sc-g0.5 | e3 | k0.95 | 48.0 | 63.6 | 72.8 | 77.0 | 81.0 | 83.3 | 84.6 |
| duo | sc-g0.5 | e3 | k0.9 | 48.0 | 63.9 | 73.9 | 78.8 | 82.6 | 85.7 | 87.8 |
| duo | sc-g0.5 | e3 | k0.8 | 49.2 | 65.5 | 75.1 | 81.6 | 85.6 | 88.8 | 90.3 |
| duo | sc-g0.5 | e3 | eta0.05 | 48.1 | 63.9 | 73.3 | 78.3 | 82.1 | 84.5 | 86.4 |
| duo | ctrl | e2 | 1 (no Psi) | 53.9 | 59.7 | 63.7 | 64.1 | 65.3 | 65.7 | 66.8 |
| duo | ctrl | e4 | k0.99 | 53.7 | 60.4 | 63.9 | 64.9 | 66.0 | 66.5 | 68.0 |
| duo | ctrl | e4 | k0.95 | 53.7 | 60.7 | 64.7 | 66.8 | 68.5 | 70.5 | 73.9 |
| duo | ctrl | e4 | k0.9 | 53.8 | 61.3 | 65.6 | 68.0 | 71.2 | 75.0 | 77.0 |
| duo | ctrl | e4 | k0.8 | 54.4 | 62.0 | 66.0 | 70.3 | 73.5 | 78.7 | 80.7 |
| duo | ctrl | e4 | eta0.05 | 54.2 | 60.7 | 65.1 | 67.0 | 70.4 | 73.6 | 75.0 |
| duo | sc | e2 | 1 (no Psi) | 51.9 | 63.6 | 70.4 | 74.8 | 77.5 | 79.3 | 80.1 |
| duo | sc | e4 | k0.99 | 51.7 | 64.0 | 71.0 | 75.3 | 78.6 | 79.8 | 81.1 |
| duo | sc | e4 | k0.95 | 51.9 | 64.2 | 72.1 | 76.8 | 80.9 | 84.0 | 85.6 |
| duo | sc | e4 | k0.9 | 52.1 | 65.3 | 73.2 | 78.2 | 82.5 | 86.5 | 88.6 |
| duo | sc | e4 | k0.8 | 52.2 | 66.2 | 74.9 | 81.0 | 85.0 | 89.2 | 90.8 |
| duo | sc | e4 | eta0.05 | 52.2 | 64.9 | 72.8 | 77.7 | 81.8 | 85.4 | 87.2 |
| duo | sc-g0.9 | e2 | 1 (no Psi) | 51.7 | 62.4 | 70.2 | 74.3 | 77.5 | 78.4 | 79.5 |
| duo | sc-g0.9 | e4 | k0.99 | 51.5 | 64.1 | 70.9 | 74.8 | 78.2 | 79.7 | 81.3 |
| duo | sc-g0.9 | e4 | k0.95 | 51.3 | 64.2 | 71.8 | 76.2 | 81.0 | 83.4 | 85.7 |
| duo | sc-g0.9 | e4 | k0.9 | 51.8 | 64.4 | 73.1 | 77.9 | 82.9 | 86.4 | 88.6 |
| duo | sc-g0.9 | e4 | k0.8 | 52.5 | 65.1 | 74.0 | 79.7 | 85.0 | 88.8 | 90.7 |
| duo | sc-g0.9 | e4 | eta0.05 | 51.8 | 64.6 | 72.5 | 77.5 | 82.2 | 84.8 | 86.4 |
| duo | sc-g0.5 | e2 | 1 (no Psi) | 52.0 | 62.5 | 70.4 | 74.0 | 77.0 | 78.0 | 79.2 |
| duo | sc-g0.5 | e4 | k0.99 | 51.3 | 63.9 | 71.3 | 74.5 | 78.0 | 79.3 | 80.7 |
| duo | sc-g0.5 | e4 | k0.95 | 51.6 | 64.5 | 72.3 | 77.0 | 80.7 | 83.9 | 85.7 |
| duo | sc-g0.5 | e4 | k0.9 | 51.9 | 64.8 | 73.3 | 78.2 | 83.1 | 87.4 | 89.5 |
| duo | sc-g0.5 | e4 | k0.8 | 52.4 | 66.0 | 74.6 | 80.8 | 86.2 | 89.9 | 91.8 |
| duo | sc-g0.5 | e4 | eta0.05 | 51.8 | 64.4 | 73.3 | 78.1 | 82.5 | 85.7 | 88.0 |
| sfm | ctrl | e1 | 1 (no Psi) | 24.6 | 31.9 | 35.3 | 36.7 | 37.3 | 37.7 | 37.6 |
| sfm | ctrl | e3 | k0.99 | 24.3 | 32.0 | 35.7 | 37.0 | 39.1 | 39.4 | 40.8 |
| sfm | ctrl | e3 | k0.95 | 24.8 | 32.8 | 37.1 | 39.5 | 42.7 | 46.2 | 47.7 |
| sfm | ctrl | e3 | k0.9 | 24.5 | 32.5 | 38.3 | 41.8 | 45.8 | 49.1 | 51.6 |
| sfm | ctrl | e3 | k0.8 | 24.7 | 34.0 | 39.9 | 44.0 | 49.3 | 53.6 | 55.4 |
| sfm | sc | e1 | 1 (no Psi) | 27.2 | 35.8 | 40.0 | 42.0 | 42.9 | 43.1 | 42.2 |
| sfm | sc | e3 | k0.99 | 27.0 | 35.3 | 40.0 | 41.8 | 43.6 | 45.0 | 46.0 |
| sfm | sc | e3 | k0.95 | 27.0 | 36.0 | 41.3 | 44.9 | 47.9 | 51.3 | 52.5 |
| sfm | sc | e3 | k0.9 | 27.2 | 36.4 | 42.2 | 46.4 | 50.4 | 54.6 | 56.8 |
| sfm | sc | e3 | k0.8 | 28.0 | 37.6 | 44.7 | 49.2 | 53.9 | 58.7 | 60.6 |
| sfm | sc-g0.9 | e1 | 1 (no Psi) | 26.3 | 34.5 | 39.1 | 40.5 | 41.4 | 41.9 | 42.1 |
| sfm | sc-g0.9 | e3 | k0.99 | 26.6 | 35.2 | 40.3 | 41.9 | 42.9 | 44.4 | 45.7 |
| sfm | sc-g0.9 | e3 | k0.95 | 27.3 | 35.7 | 40.6 | 44.4 | 47.1 | 50.5 | 52.6 |
| sfm | sc-g0.9 | e3 | k0.9 | 27.2 | 35.8 | 41.7 | 45.9 | 49.5 | 54.5 | 57.4 |
| sfm | sc-g0.9 | e3 | k0.8 | 27.6 | 36.7 | 44.1 | 49.2 | 53.8 | 58.2 | 60.8 |
| sfm | sc-g0.5 | e1 | 1 (no Psi) | 26.2 | 35.0 | 38.6 | 40.0 | 40.8 | 41.2 | 40.8 |
| sfm | sc-g0.5 | e3 | k0.99 | 26.7 | 34.4 | 39.2 | 41.2 | 43.4 | 44.0 | 44.4 |
| sfm | sc-g0.5 | e3 | k0.95 | 27.0 | 35.4 | 40.5 | 43.7 | 47.4 | 50.5 | 52.7 |
| sfm | sc-g0.5 | e3 | k0.9 | 27.1 | 35.7 | 41.7 | 45.2 | 49.7 | 53.8 | 56.2 |
| sfm | sc-g0.5 | e3 | k0.8 | 27.6 | 36.8 | 43.5 | 48.8 | 53.6 | 57.4 | 59.9 |
| sfm | ctrl | e2 | 1 (no Psi) | 24.5 | 31.5 | 34.7 | 36.0 | 36.5 | 37.0 | 36.9 |
| sfm | ctrl | e4 | k0.99 | 24.4 | 31.3 | 35.2 | 36.4 | 38.7 | 38.8 | 40.0 |
| sfm | ctrl | e4 | k0.95 | 24.7 | 32.5 | 36.4 | 39.1 | 42.5 | 45.7 | 46.9 |
| sfm | ctrl | e4 | k0.9 | 24.5 | 32.2 | 37.9 | 41.1 | 45.3 | 48.5 | 51.2 |
| sfm | ctrl | e4 | k0.8 | 25.0 | 33.4 | 39.6 | 43.7 | 48.9 | 52.9 | 55.2 |
| sfm | sc | e2 | 1 (no Psi) | 27.0 | 35.4 | 39.5 | 41.1 | 41.9 | 42.3 | 41.6 |
| sfm | sc | e4 | k0.99 | 27.1 | 35.1 | 39.4 | 41.0 | 43.0 | 44.8 | 45.2 |
| sfm | sc | e4 | k0.95 | 27.1 | 35.8 | 40.6 | 44.2 | 47.4 | 50.7 | 52.1 |
| sfm | sc | e4 | k0.9 | 27.2 | 36.3 | 41.9 | 45.9 | 49.8 | 54.0 | 56.2 |
| sfm | sc | e4 | k0.8 | 27.7 | 37.6 | 44.3 | 48.7 | 53.5 | 57.5 | 60.2 |
| sfm | sc-g0.9 | e2 | 1 (no Psi) | 26.4 | 34.1 | 38.6 | 40.2 | 41.1 | 41.3 | 41.3 |
| sfm | sc-g0.9 | e4 | k0.99 | 26.5 | 34.8 | 39.5 | 41.1 | 42.7 | 44.0 | 45.4 |
| sfm | sc-g0.9 | e4 | k0.95 | 26.9 | 35.5 | 40.1 | 43.8 | 46.4 | 50.1 | 52.7 |
| sfm | sc-g0.9 | e4 | k0.9 | 26.9 | 35.4 | 41.1 | 45.6 | 48.8 | 54.1 | 56.2 |
| sfm | sc-g0.9 | e4 | k0.8 | 27.2 | 36.2 | 43.7 | 49.0 | 53.0 | 57.4 | 60.4 |
| sfm | sc-g0.5 | e2 | 1 (no Psi) | 26.1 | 34.5 | 38.2 | 39.5 | 40.4 | 40.7 | 40.4 |
| sfm | sc-g0.5 | e4 | k0.99 | 26.7 | 34.1 | 38.4 | 40.5 | 42.9 | 43.4 | 43.8 |
| sfm | sc-g0.5 | e4 | k0.95 | 27.2 | 35.0 | 39.8 | 43.6 | 46.7 | 49.7 | 51.8 |
| sfm | sc-g0.5 | e4 | k0.9 | 27.4 | 35.5 | 41.1 | 45.3 | 49.2 | 53.1 | 55.8 |
| sfm | sc-g0.5 | e4 | k0.8 | 27.6 | 36.6 | 43.0 | 48.2 | 53.1 | 56.9 | 59.4 |
| eflm | ctrl | e1 | 1 (no Psi) | 32.9 | 38.4 | 40.7 | 41.7 | 42.4 | 42.7 | 43.4 |
| eflm | ctrl | e3 | k0.99 | 32.5 | 38.9 | 42.3 | 43.6 | 45.8 | 47.4 | 48.6 |
| eflm | ctrl | e3 | k0.95 | 33.0 | 39.3 | 43.5 | 46.8 | 51.4 | 56.0 | 58.2 |
| eflm | ctrl | e3 | k0.9 | 33.3 | 40.3 | 45.1 | 50.0 | 55.9 | 61.0 | 63.5 |
| eflm | ctrl | e3 | k0.8 | 33.4 | 42.2 | 48.4 | 54.7 | 60.1 | 66.2 | 68.6 |
| eflm | sc | e1 | 1 (no Psi) | 33.1 | 39.1 | 42.0 | 43.5 | 44.2 | 44.3 | 44.6 |
| eflm | sc | e3 | k0.99 | 32.9 | 39.3 | 43.9 | 45.4 | 47.2 | 49.7 | 50.7 |
| eflm | sc | e3 | k0.95 | 33.5 | 40.0 | 45.6 | 48.4 | 53.6 | 57.9 | 60.4 |
| eflm | sc | e3 | k0.9 | 33.4 | 41.2 | 46.9 | 52.4 | 57.6 | 62.7 | 65.2 |
| eflm | sc | e3 | k0.8 | 34.2 | 42.8 | 50.0 | 56.1 | 61.6 | 68.1 | 69.8 |
| eflm | sc-g0.9 | e1 | 1 (no Psi) | 33.4 | 39.1 | 42.2 | 43.5 | 44.0 | 44.5 | 44.7 |
| eflm | sc-g0.9 | e3 | k0.99 | 33.6 | 39.4 | 43.6 | 45.5 | 47.0 | 49.4 | 50.4 |
| eflm | sc-g0.9 | e3 | k0.95 | 33.3 | 39.6 | 45.1 | 49.0 | 52.7 | 57.5 | 60.8 |
| eflm | sc-g0.9 | e3 | k0.9 | 34.0 | 41.0 | 46.8 | 52.1 | 57.3 | 62.5 | 65.2 |
| eflm | sc-g0.9 | e3 | k0.8 | 34.5 | 43.2 | 49.8 | 56.0 | 62.8 | 67.6 | 70.1 |
| eflm | sc-g0.5 | e1 | 1 (no Psi) | 33.2 | 39.2 | 42.1 | 43.5 | 44.2 | 44.7 | 44.8 |
| eflm | sc-g0.5 | e3 | k0.99 | 33.5 | 39.2 | 43.5 | 45.5 | 46.6 | 49.1 | 50.1 |
| eflm | sc-g0.5 | e3 | k0.95 | 33.5 | 39.7 | 45.3 | 48.6 | 52.8 | 57.9 | 60.1 |
| eflm | sc-g0.5 | e3 | k0.9 | 33.8 | 41.0 | 47.2 | 52.2 | 57.8 | 62.5 | 65.2 |
| eflm | sc-g0.5 | e3 | k0.8 | 34.6 | 43.0 | 49.8 | 56.2 | 62.2 | 68.3 | 70.0 |
| eflm | ctrl | e2 | 1 (no Psi) | 33.0 | 37.9 | 40.4 | 41.4 | 41.8 | 42.1 | 42.9 |
| eflm | ctrl | e4 | k0.99 | 33.0 | 38.9 | 41.6 | 43.2 | 45.3 | 47.4 | 48.4 |
| eflm | ctrl | e4 | k0.95 | 33.5 | 39.6 | 43.6 | 46.9 | 51.0 | 55.7 | 58.7 |
| eflm | ctrl | e4 | k0.9 | 33.3 | 40.6 | 45.2 | 50.1 | 55.8 | 61.2 | 63.8 |
| eflm | ctrl | e4 | k0.8 | 33.8 | 42.4 | 48.4 | 54.2 | 60.7 | 65.9 | 68.7 |
| eflm | sc | e2 | 1 (no Psi) | 33.3 | 39.3 | 42.0 | 43.3 | 44.0 | 44.2 | 44.2 |
| eflm | sc | e4 | k0.99 | 33.6 | 39.5 | 43.8 | 45.3 | 47.1 | 49.4 | 50.8 |
| eflm | sc | e4 | k0.95 | 33.4 | 40.1 | 45.5 | 48.3 | 53.4 | 57.8 | 60.1 |
| eflm | sc | e4 | k0.9 | 33.6 | 41.3 | 47.1 | 52.5 | 57.2 | 62.9 | 64.6 |
| eflm | sc | e4 | k0.8 | 34.7 | 43.6 | 50.2 | 55.9 | 61.8 | 68.2 | 70.1 |
| eflm | sc-g0.9 | e2 | 1 (no Psi) | 33.6 | 39.5 | 42.2 | 43.4 | 44.1 | 44.4 | 44.6 |
| eflm | sc-g0.9 | e4 | k0.99 | 33.8 | 39.7 | 43.3 | 45.2 | 46.5 | 49.1 | 50.3 |
| eflm | sc-g0.9 | e4 | k0.95 | 33.8 | 39.9 | 45.2 | 48.5 | 53.0 | 57.7 | 60.3 |
| eflm | sc-g0.9 | e4 | k0.9 | 34.3 | 41.0 | 47.1 | 52.0 | 57.5 | 62.4 | 65.0 |
| eflm | sc-g0.9 | e4 | k0.8 | 34.9 | 43.4 | 50.0 | 56.3 | 62.2 | 67.9 | 69.6 |
| eflm | sc-g0.5 | e2 | 1 (no Psi) | 33.7 | 39.3 | 42.0 | 43.2 | 44.0 | 44.4 | 44.5 |
| eflm | sc-g0.5 | e4 | k0.99 | 33.9 | 39.4 | 43.4 | 45.2 | 46.2 | 48.9 | 50.1 |
| eflm | sc-g0.5 | e4 | k0.95 | 33.6 | 40.0 | 45.2 | 48.8 | 52.6 | 58.0 | 60.1 |
| eflm | sc-g0.5 | e4 | k0.9 | 33.9 | 41.1 | 47.4 | 51.7 | 57.4 | 62.3 | 65.1 |
| eflm | sc-g0.5 | e4 | k0.8 | 35.0 | 42.9 | 50.1 | 56.4 | 62.2 | 67.6 | 70.0 |
| replaid | ctrl | e1 | 1 (no Psi) | 47.5 | 50.1 | 52.4 | 52.6 | 53.0 | 53.6 | 53.5 |
| replaid | ctrl | e3 | k0.99 | 46.6 | 49.8 | 52.3 | 52.6 | 54.5 | 56.6 | 57.6 |
| replaid | ctrl | e3 | k0.95 | 46.9 | 50.6 | 53.3 | 54.7 | 57.7 | 60.9 | 63.2 |
| replaid | ctrl | e3 | k0.9 | 47.2 | 50.8 | 54.1 | 56.9 | 60.9 | 64.5 | 67.3 |
| replaid | ctrl | e3 | k0.8 | 47.4 | 51.5 | 55.7 | 59.5 | 64.6 | 69.4 | 71.3 |
| replaid | sc | e1 | 1 (no Psi) | 53.2 | 56.0 | 57.3 | 58.6 | 58.4 | 58.3 | 58.5 |
| replaid | sc | e3 | k0.99 | 52.9 | 56.1 | 57.9 | 59.3 | 60.4 | 62.2 | 63.4 |
| replaid | sc | e3 | k0.95 | 53.4 | 56.8 | 59.3 | 61.7 | 65.6 | 69.7 | 72.7 |
| replaid | sc | e3 | k0.9 | 53.4 | 57.2 | 61.8 | 65.5 | 69.8 | 74.2 | 75.9 |
| replaid | sc | e3 | k0.8 | 54.0 | 58.8 | 64.3 | 68.7 | 73.2 | 78.0 | 79.6 |
| replaid | sc-g0.9 | e1 | 1 (no Psi) | 53.6 | 56.3 | 57.5 | 59.2 | 58.3 | 58.2 | 58.4 |
| replaid | sc-g0.9 | e3 | k0.99 | 52.9 | 56.1 | 57.6 | 58.5 | 61.1 | 62.4 | 63.4 |
| replaid | sc-g0.9 | e3 | k0.95 | 53.7 | 56.9 | 59.2 | 61.4 | 65.5 | 69.7 | 72.7 |
| replaid | sc-g0.9 | e3 | k0.9 | 53.7 | 58.2 | 61.7 | 64.9 | 69.8 | 73.9 | 76.0 |
| replaid | sc-g0.9 | e3 | k0.8 | 54.1 | 59.1 | 64.2 | 69.1 | 74.5 | 78.6 | 79.5 |
| replaid | sc-g0.5 | e1 | 1 (no Psi) | 53.7 | 56.6 | 57.9 | 59.2 | 59.1 | 58.5 | 58.8 |
| replaid | sc-g0.5 | e3 | k0.99 | 53.2 | 57.0 | 59.1 | 59.1 | 60.9 | 63.0 | 64.0 |
| replaid | sc-g0.5 | e3 | k0.95 | 53.9 | 58.0 | 60.1 | 62.3 | 66.7 | 70.6 | 73.5 |
| replaid | sc-g0.5 | e3 | k0.9 | 54.3 | 59.1 | 62.0 | 65.8 | 70.5 | 75.6 | 76.9 |
| replaid | sc-g0.5 | e3 | k0.8 | 54.8 | 60.5 | 65.8 | 69.8 | 75.6 | 79.8 | 81.5 |
| replaid | ctrl | e2 | 1 (no Psi) | 46.9 | 50.4 | 52.0 | 52.3 | 53.0 | 53.3 | 53.1 |
| replaid | ctrl | e4 | k0.99 | 46.2 | 49.6 | 51.8 | 52.2 | 54.6 | 56.5 | 58.0 |
| replaid | ctrl | e4 | k0.95 | 46.8 | 50.2 | 52.7 | 54.8 | 57.7 | 61.1 | 63.2 |
| replaid | ctrl | e4 | k0.9 | 46.9 | 50.9 | 53.9 | 56.6 | 61.0 | 65.1 | 66.9 |
| replaid | ctrl | e4 | k0.8 | 46.4 | 51.6 | 55.6 | 59.4 | 64.6 | 69.1 | 71.4 |
| replaid | sc | e2 | 1 (no Psi) | 53.5 | 56.2 | 57.3 | 58.6 | 58.7 | 58.5 | 58.7 |
| replaid | sc | e4 | k0.99 | 53.4 | 56.0 | 58.3 | 59.2 | 60.9 | 62.1 | 63.4 |
| replaid | sc | e4 | k0.95 | 53.4 | 57.2 | 59.6 | 62.0 | 65.1 | 69.7 | 72.4 |
| replaid | sc | e4 | k0.9 | 53.9 | 57.9 | 61.6 | 65.1 | 69.8 | 74.3 | 75.5 |
| replaid | sc | e4 | k0.8 | 54.6 | 59.2 | 64.3 | 68.6 | 73.4 | 77.7 | 79.8 |
| replaid | sc-g0.9 | e2 | 1 (no Psi) | 53.9 | 56.5 | 57.7 | 59.1 | 58.6 | 58.8 | 58.6 |
| replaid | sc-g0.9 | e4 | k0.99 | 53.5 | 56.3 | 57.9 | 58.8 | 60.9 | 62.6 | 63.8 |
| replaid | sc-g0.9 | e4 | k0.95 | 54.0 | 57.6 | 59.2 | 61.8 | 65.3 | 70.0 | 72.5 |
| replaid | sc-g0.9 | e4 | k0.9 | 54.4 | 58.8 | 61.4 | 65.0 | 69.2 | 74.2 | 75.7 |
| replaid | sc-g0.9 | e4 | k0.8 | 54.7 | 59.7 | 64.3 | 68.8 | 74.1 | 78.2 | 79.7 |
| replaid | sc-g0.5 | e2 | 1 (no Psi) | 54.5 | 56.7 | 58.3 | 59.7 | 59.1 | 58.6 | 59.2 |
| replaid | sc-g0.5 | e4 | k0.99 | 54.0 | 58.0 | 59.5 | 59.2 | 61.5 | 63.3 | 64.4 |
| replaid | sc-g0.5 | e4 | k0.95 | 54.5 | 58.8 | 60.6 | 62.1 | 66.6 | 71.0 | 73.6 |
| replaid | sc-g0.5 | e4 | k0.9 | 54.8 | 59.4 | 62.4 | 65.9 | 70.4 | 75.5 | 77.2 |
| replaid | sc-g0.5 | e4 | k0.8 | 55.2 | 61.1 | 65.6 | 70.1 | 74.8 | 79.6 | 81.1 |
<!-- psi:end -->

## The four models at fine-tune step 5k, 180 sampling steps (board accuracy %, mean ± std over seeds)

<!-- models5k:begin -->
| arm | eval | duo | sfm | eflm | replaid |
|---|---|---:|---:|---:|---:|
| ctrl | e1 | 61.2 ± 9.0 | 38.3 ± 0.5 | 46.2 ± 13.5 | 53.7 ± 1.3 |
| ctrl | e3, best kappa_t | 80.8 ± 4.9 (k0.8) | 61.6 ± 0.8 (k0.8) | 74.9 ± 8.4 (k0.8) | 74.1 ± 3.1 (k0.8) |
| ctrl | e2 | 65.5 ± 7.6 | 37.7 ± 0.3 | 45.6 ± 13.6 | 53.6 ± 1.4 |
| ctrl | e4, best kappa_t | 82.5 ± 3.8 (k0.8) | 61.2 ± 0.6 (k0.8) | 74.9 ± 8.6 (k0.8) | 73.9 ± 2.8 (k0.8) |
| sc | e1 | 77.7 ± 7.0 | 45.0 ± 1.0 | 49.2 ± 13.1 | 61.4 ± 3.4 |
| sc | e3, best kappa_t | 88.7 ± 4.5 (k0.8) | 66.8 ± 0.5 (k0.8) | 76.3 ± 9.8 (k0.8) | 82.6 ± 1.6 (k0.8) |
| sc | e2 | 78.4 ± 10.2 | 44.2 ± 1.5 | 49.0 ± 12.9 | 61.9 ± 2.9 |
| sc | e4, best kappa_t | 90.4 ± 5.4 (k0.8) | 66.1 ± 1.0 (k0.8) | 76.6 ± 9.0 (k0.8) | 82.5 ± 1.5 (k0.8) |
| sc-g0.9 | e1 | 76.8 ± 7.0 | 44.9 ± 0.2 | 49.0 ± 13.2 | 60.6 ± 2.3 |
| sc-g0.9 | e3, best kappa_t | 88.4 ± 3.9 (k0.8) | 67.1 ± 1.0 (k0.8) | 76.5 ± 9.2 (k0.8) | 82.6 ± 1.3 (k0.8) |
| sc-g0.9 | e2 | 78.1 ± 10.1 | 43.6 ± 0.5 | 49.0 ± 13.0 | 61.7 ± 2.7 |
| sc-g0.9 | e4, best kappa_t | 90.7 ± 5.6 (k0.8) | 66.0 ± 1.1 (k0.8) | 77.0 ± 8.8 (k0.8) | 82.6 ± 1.6 (k0.8) |
| sc-g0.5 | e1 | 76.5 ± 7.0 | 43.4 ± 1.5 | 48.5 ± 13.3 | 59.5 ± 2.8 |
| sc-g0.5 | e3, best kappa_t | 88.2 ± 4.2 (k0.8) | 65.5 ± 2.0 (k0.8) | 77.3 ± 8.3 (k0.8) | 83.0 ± 0.8 (k0.8) |
| sc-g0.5 | e2 | 78.1 ± 8.7 | 42.8 ± 1.3 | 48.2 ± 13.2 | 60.3 ± 2.3 |
| sc-g0.5 | e4, best kappa_t | 91.9 ± 3.6 (k0.8) | 64.3 ± 2.0 (k0.8) | 77.0 ± 8.6 (k0.8) | 82.8 ± 1.6 (k0.8) |
<!-- models5k:end -->

## Psi-sampler at fine-tune step 5k by sampling steps (board accuracy %, mean over seeds)

<!-- psi5k:begin -->
| method | arm | eval | kappa_t | 4 | 8 | 16 | 32 | 64 | 128 | 180 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| duo | ctrl | e1 | 1 (no Psi) | 52.5 | 58.3 | 61.3 | 60.2 | 61.7 | 60.9 | 61.2 |
| duo | ctrl | e3 | k0.99 | 53.1 | 58.3 | 61.1 | 61.4 | 62.5 | 62.3 | 64.4 |
| duo | ctrl | e3 | k0.95 | 53.0 | 58.9 | 61.5 | 62.8 | 65.8 | 67.4 | 71.0 |
| duo | ctrl | e3 | k0.9 | 53.0 | 59.2 | 62.5 | 65.3 | 69.0 | 72.8 | 75.8 |
| duo | ctrl | e3 | k0.8 | 53.3 | 60.4 | 65.1 | 68.3 | 72.1 | 79.0 | 80.8 |
| duo | ctrl | e3 | eta0.05 | 53.0 | 58.5 | 62.5 | 64.5 | 67.8 | 70.9 | 73.0 |
| duo | sc | e1 | 1 (no Psi) | 44.3 | 59.7 | 69.7 | 73.7 | 75.5 | 77.6 | 77.7 |
| duo | sc | e3 | k0.99 | 44.2 | 61.3 | 69.6 | 74.1 | 76.3 | 77.3 | 78.7 |
| duo | sc | e3 | k0.95 | 44.4 | 61.5 | 71.4 | 76.2 | 78.4 | 81.5 | 82.9 |
| duo | sc | e3 | k0.9 | 44.4 | 62.1 | 72.1 | 77.3 | 80.6 | 83.8 | 85.4 |
| duo | sc | e3 | k0.8 | 45.2 | 63.4 | 74.0 | 79.8 | 83.1 | 87.0 | 88.7 |
| duo | sc | e3 | eta0.05 | 44.0 | 62.0 | 71.5 | 77.0 | 80.1 | 82.3 | 84.0 |
| duo | sc-g0.9 | e1 | 1 (no Psi) | 45.3 | 60.5 | 69.4 | 72.8 | 75.7 | 77.3 | 76.8 |
| duo | sc-g0.9 | e3 | k0.99 | 44.8 | 60.9 | 68.8 | 73.1 | 76.7 | 76.8 | 78.4 |
| duo | sc-g0.9 | e3 | k0.95 | 45.0 | 61.2 | 71.3 | 75.8 | 78.3 | 81.2 | 82.5 |
| duo | sc-g0.9 | e3 | k0.9 | 44.8 | 61.6 | 71.9 | 76.8 | 80.6 | 83.8 | 85.2 |
| duo | sc-g0.9 | e3 | k0.8 | 45.5 | 63.4 | 73.6 | 79.8 | 82.8 | 86.6 | 88.4 |
| duo | sc-g0.9 | e3 | eta0.05 | 44.8 | 61.8 | 71.8 | 75.8 | 80.2 | 82.2 | 83.4 |
| duo | sc-g0.5 | e1 | 1 (no Psi) | 46.5 | 60.1 | 69.0 | 72.3 | 74.4 | 75.7 | 76.5 |
| duo | sc-g0.5 | e3 | k0.99 | 45.6 | 61.4 | 68.6 | 72.3 | 75.5 | 75.2 | 78.0 |
| duo | sc-g0.5 | e3 | k0.95 | 45.5 | 61.8 | 70.2 | 74.5 | 77.8 | 80.4 | 81.9 |
| duo | sc-g0.5 | e3 | k0.9 | 45.8 | 61.4 | 71.0 | 76.3 | 79.8 | 83.2 | 85.2 |
| duo | sc-g0.5 | e3 | k0.8 | 46.9 | 63.2 | 73.2 | 78.8 | 82.5 | 87.1 | 88.2 |
| duo | sc-g0.5 | e3 | eta0.05 | 45.3 | 61.9 | 70.5 | 75.6 | 79.3 | 81.9 | 83.5 |
| duo | ctrl | e2 | 1 (no Psi) | 55.6 | 60.0 | 63.6 | 64.0 | 64.7 | 65.6 | 65.5 |
| duo | ctrl | e4 | k0.99 | 55.3 | 61.1 | 64.3 | 64.9 | 66.2 | 65.5 | 68.5 |
| duo | ctrl | e4 | k0.95 | 55.0 | 61.4 | 64.2 | 66.2 | 69.6 | 70.6 | 74.3 |
| duo | ctrl | e4 | k0.9 | 54.9 | 61.3 | 65.3 | 67.9 | 72.0 | 76.0 | 78.3 |
| duo | ctrl | e4 | k0.8 | 55.5 | 63.1 | 67.0 | 70.9 | 75.0 | 80.8 | 82.5 |
| duo | ctrl | e4 | eta0.05 | 55.4 | 61.3 | 65.3 | 67.3 | 70.9 | 74.0 | 75.5 |
| duo | sc | e2 | 1 (no Psi) | 47.2 | 59.5 | 68.2 | 73.5 | 75.8 | 77.8 | 78.4 |
| duo | sc | e4 | k0.99 | 47.3 | 60.4 | 69.1 | 72.9 | 77.0 | 78.9 | 80.1 |
| duo | sc | e4 | k0.95 | 47.4 | 61.0 | 69.9 | 75.2 | 79.2 | 82.9 | 84.8 |
| duo | sc | e4 | k0.9 | 48.0 | 62.0 | 71.2 | 76.1 | 81.9 | 86.0 | 87.7 |
| duo | sc | e4 | k0.8 | 48.0 | 62.7 | 72.6 | 79.4 | 84.8 | 88.0 | 90.4 |
| duo | sc | e4 | eta0.05 | 48.0 | 61.6 | 70.9 | 75.8 | 80.3 | 84.3 | 85.0 |
| duo | sc-g0.9 | e2 | 1 (no Psi) | 47.7 | 59.7 | 68.7 | 73.2 | 75.4 | 77.3 | 78.1 |
| duo | sc-g0.9 | e4 | k0.99 | 48.3 | 61.3 | 68.6 | 73.3 | 76.6 | 77.9 | 79.5 |
| duo | sc-g0.9 | e4 | k0.95 | 48.3 | 62.0 | 70.0 | 75.0 | 80.0 | 82.0 | 84.6 |
| duo | sc-g0.9 | e4 | k0.9 | 48.1 | 62.3 | 71.2 | 76.0 | 82.2 | 86.1 | 88.0 |
| duo | sc-g0.9 | e4 | k0.8 | 48.8 | 63.4 | 72.3 | 79.1 | 84.0 | 88.3 | 90.7 |
| duo | sc-g0.9 | e4 | eta0.05 | 48.4 | 62.9 | 70.8 | 75.8 | 80.4 | 84.2 | 85.3 |
| duo | sc-g0.5 | e2 | 1 (no Psi) | 49.8 | 61.0 | 69.5 | 73.4 | 75.9 | 77.4 | 78.1 |
| duo | sc-g0.5 | e4 | k0.99 | 49.7 | 63.1 | 70.0 | 74.0 | 76.8 | 78.2 | 79.5 |
| duo | sc-g0.5 | e4 | k0.95 | 49.8 | 63.9 | 70.5 | 75.7 | 80.1 | 83.0 | 85.4 |
| duo | sc-g0.5 | e4 | k0.9 | 50.3 | 64.2 | 72.1 | 77.3 | 82.4 | 86.8 | 88.4 |
| duo | sc-g0.5 | e4 | k0.8 | 50.6 | 64.7 | 73.8 | 80.1 | 84.9 | 89.9 | 91.9 |
| duo | sc-g0.5 | e4 | eta0.05 | 50.3 | 64.0 | 72.0 | 77.0 | 81.2 | 85.0 | 86.8 |
| sfm | ctrl | e1 | 1 (no Psi) | 27.3 | 32.7 | 35.0 | 36.4 | 37.4 | 38.3 | 38.3 |
| sfm | ctrl | e3 | k0.99 | 26.9 | 32.4 | 35.7 | 37.2 | 39.9 | 42.2 | 42.6 |
| sfm | ctrl | e3 | k0.95 | 27.0 | 33.1 | 37.7 | 40.7 | 44.6 | 49.3 | 51.5 |
| sfm | ctrl | e3 | k0.9 | 27.4 | 33.8 | 39.5 | 43.9 | 48.3 | 53.8 | 56.7 |
| sfm | ctrl | e3 | k0.8 | 27.4 | 35.8 | 41.9 | 46.4 | 53.7 | 59.2 | 61.6 |
| sfm | sc | e1 | 1 (no Psi) | 30.2 | 38.3 | 41.8 | 43.6 | 44.8 | 45.5 | 45.0 |
| sfm | sc | e3 | k0.99 | 30.2 | 37.6 | 41.6 | 43.7 | 46.3 | 48.3 | 49.2 |
| sfm | sc | e3 | k0.95 | 30.5 | 38.7 | 43.7 | 46.8 | 50.7 | 55.3 | 57.1 |
| sfm | sc | e3 | k0.9 | 30.6 | 39.5 | 44.8 | 49.8 | 54.1 | 59.2 | 61.2 |
| sfm | sc | e3 | k0.8 | 31.8 | 41.4 | 48.1 | 53.7 | 59.1 | 64.8 | 66.8 |
| sfm | sc-g0.9 | e1 | 1 (no Psi) | 30.7 | 37.7 | 41.9 | 43.4 | 44.5 | 45.0 | 44.9 |
| sfm | sc-g0.9 | e3 | k0.99 | 30.2 | 37.4 | 41.7 | 43.7 | 45.3 | 47.6 | 48.3 |
| sfm | sc-g0.9 | e3 | k0.95 | 30.6 | 37.8 | 42.7 | 46.3 | 50.3 | 54.8 | 57.0 |
| sfm | sc-g0.9 | e3 | k0.9 | 31.3 | 38.8 | 44.2 | 49.2 | 53.9 | 59.5 | 61.7 |
| sfm | sc-g0.9 | e3 | k0.8 | 31.3 | 40.1 | 47.2 | 52.9 | 59.1 | 63.8 | 67.1 |
| sfm | sc-g0.5 | e1 | 1 (no Psi) | 28.9 | 36.4 | 40.4 | 42.6 | 43.5 | 44.1 | 43.4 |
| sfm | sc-g0.5 | e3 | k0.99 | 28.9 | 35.7 | 40.9 | 43.7 | 44.7 | 47.1 | 46.5 |
| sfm | sc-g0.5 | e3 | k0.95 | 29.5 | 36.6 | 42.1 | 45.9 | 50.2 | 53.7 | 55.6 |
| sfm | sc-g0.5 | e3 | k0.9 | 29.5 | 37.8 | 43.1 | 48.2 | 53.0 | 58.8 | 60.6 |
| sfm | sc-g0.5 | e3 | k0.8 | 30.0 | 38.9 | 46.1 | 51.7 | 58.0 | 62.9 | 65.5 |
| sfm | ctrl | e2 | 1 (no Psi) | 26.9 | 32.0 | 34.5 | 35.9 | 36.8 | 37.6 | 37.7 |
| sfm | ctrl | e4 | k0.99 | 26.7 | 32.2 | 35.2 | 36.5 | 39.3 | 41.0 | 41.8 |
| sfm | ctrl | e4 | k0.95 | 27.1 | 32.7 | 36.9 | 40.3 | 44.4 | 49.0 | 50.9 |
| sfm | ctrl | e4 | k0.9 | 27.3 | 33.7 | 38.7 | 43.0 | 48.3 | 53.3 | 56.2 |
| sfm | ctrl | e4 | k0.8 | 27.6 | 35.5 | 41.7 | 46.0 | 53.2 | 58.5 | 61.2 |
| sfm | sc | e2 | 1 (no Psi) | 30.2 | 37.9 | 41.1 | 42.8 | 44.0 | 45.0 | 44.2 |
| sfm | sc | e4 | k0.99 | 29.9 | 37.1 | 40.9 | 43.3 | 45.3 | 48.0 | 48.4 |
| sfm | sc | e4 | k0.95 | 30.5 | 38.1 | 43.0 | 46.4 | 50.0 | 54.5 | 56.9 |
| sfm | sc | e4 | k0.9 | 30.8 | 38.8 | 44.2 | 49.1 | 53.6 | 59.0 | 60.1 |
| sfm | sc | e4 | k0.8 | 31.8 | 40.5 | 47.2 | 53.1 | 58.5 | 63.7 | 66.1 |
| sfm | sc-g0.9 | e2 | 1 (no Psi) | 30.5 | 37.0 | 40.6 | 42.4 | 43.5 | 44.1 | 43.6 |
| sfm | sc-g0.9 | e4 | k0.99 | 29.9 | 36.7 | 40.7 | 43.0 | 44.8 | 47.0 | 48.0 |
| sfm | sc-g0.9 | e4 | k0.95 | 30.6 | 37.3 | 42.0 | 45.5 | 49.6 | 54.1 | 56.4 |
| sfm | sc-g0.9 | e4 | k0.9 | 30.9 | 38.1 | 43.3 | 48.6 | 53.6 | 58.9 | 60.7 |
| sfm | sc-g0.9 | e4 | k0.8 | 31.3 | 39.9 | 46.5 | 52.3 | 57.9 | 63.2 | 66.0 |
| sfm | sc-g0.5 | e2 | 1 (no Psi) | 29.0 | 35.7 | 39.3 | 41.4 | 42.3 | 43.0 | 42.8 |
| sfm | sc-g0.5 | e4 | k0.99 | 29.2 | 35.5 | 40.0 | 42.1 | 44.0 | 46.7 | 46.0 |
| sfm | sc-g0.5 | e4 | k0.95 | 29.6 | 36.1 | 41.4 | 45.0 | 48.8 | 53.6 | 56.0 |
| sfm | sc-g0.5 | e4 | k0.9 | 30.2 | 37.5 | 42.6 | 47.2 | 52.5 | 57.6 | 60.1 |
| sfm | sc-g0.5 | e4 | k0.8 | 30.2 | 38.6 | 45.3 | 51.2 | 57.6 | 62.8 | 64.3 |
| eflm | ctrl | e1 | 1 (no Psi) | 36.6 | 41.6 | 43.8 | 44.9 | 45.3 | 45.6 | 46.2 |
| eflm | ctrl | e3 | k0.99 | 36.8 | 42.3 | 45.7 | 46.7 | 48.7 | 51.1 | 51.9 |
| eflm | ctrl | e3 | k0.95 | 36.8 | 43.0 | 47.4 | 50.0 | 55.4 | 60.6 | 63.7 |
| eflm | ctrl | e3 | k0.9 | 37.1 | 44.3 | 48.8 | 54.4 | 59.9 | 67.1 | 68.8 |
| eflm | ctrl | e3 | k0.8 | 37.9 | 46.3 | 52.5 | 59.5 | 66.0 | 72.6 | 74.9 |
| eflm | sc | e1 | 1 (no Psi) | 37.2 | 43.6 | 46.6 | 48.0 | 48.8 | 48.9 | 49.2 |
| eflm | sc | e3 | k0.99 | 37.5 | 44.2 | 48.9 | 49.6 | 52.0 | 54.2 | 55.7 |
| eflm | sc | e3 | k0.95 | 37.7 | 44.7 | 50.5 | 53.5 | 59.0 | 63.8 | 66.8 |
| eflm | sc | e3 | k0.9 | 37.9 | 46.5 | 52.3 | 58.1 | 63.1 | 69.0 | 71.6 |
| eflm | sc | e3 | k0.8 | 39.0 | 48.5 | 56.0 | 62.9 | 68.5 | 74.8 | 76.3 |
| eflm | sc-g0.9 | e1 | 1 (no Psi) | 37.3 | 44.0 | 46.8 | 48.0 | 48.6 | 49.0 | 49.0 |
| eflm | sc-g0.9 | e3 | k0.99 | 37.8 | 44.3 | 48.0 | 49.9 | 51.2 | 54.0 | 55.4 |
| eflm | sc-g0.9 | e3 | k0.95 | 37.8 | 44.6 | 50.0 | 53.9 | 58.6 | 63.3 | 66.8 |
| eflm | sc-g0.9 | e3 | k0.9 | 38.3 | 46.3 | 52.6 | 58.0 | 63.7 | 68.8 | 71.5 |
| eflm | sc-g0.9 | e3 | k0.8 | 38.9 | 48.2 | 55.4 | 62.5 | 69.7 | 74.6 | 76.5 |
| eflm | sc-g0.5 | e1 | 1 (no Psi) | 37.2 | 43.4 | 46.2 | 47.5 | 48.1 | 48.4 | 48.5 |
| eflm | sc-g0.5 | e3 | k0.99 | 37.7 | 43.8 | 47.4 | 49.2 | 50.7 | 53.5 | 55.2 |
| eflm | sc-g0.5 | e3 | k0.95 | 38.0 | 44.7 | 49.8 | 53.5 | 57.6 | 63.2 | 66.5 |
| eflm | sc-g0.5 | e3 | k0.9 | 37.5 | 45.8 | 51.7 | 57.6 | 63.8 | 68.9 | 72.2 |
| eflm | sc-g0.5 | e3 | k0.8 | 38.5 | 48.2 | 55.6 | 62.1 | 69.5 | 74.7 | 77.3 |
| eflm | ctrl | e2 | 1 (no Psi) | 36.9 | 41.6 | 43.8 | 44.6 | 45.0 | 45.3 | 45.6 |
| eflm | ctrl | e4 | k0.99 | 37.4 | 42.3 | 45.4 | 46.3 | 48.3 | 50.8 | 52.1 |
| eflm | ctrl | e4 | k0.95 | 37.8 | 43.1 | 47.0 | 49.4 | 55.9 | 60.8 | 63.5 |
| eflm | ctrl | e4 | k0.9 | 37.7 | 44.7 | 48.8 | 55.2 | 59.8 | 66.9 | 68.8 |
| eflm | ctrl | e4 | k0.8 | 38.5 | 46.2 | 52.8 | 59.7 | 66.0 | 72.4 | 74.9 |
| eflm | sc | e2 | 1 (no Psi) | 37.7 | 43.8 | 46.6 | 47.9 | 48.7 | 49.0 | 49.0 |
| eflm | sc | e4 | k0.99 | 38.1 | 44.5 | 49.4 | 49.6 | 51.9 | 54.6 | 55.6 |
| eflm | sc | e4 | k0.95 | 38.2 | 45.7 | 50.8 | 53.8 | 59.2 | 64.3 | 66.8 |
| eflm | sc | e4 | k0.9 | 39.0 | 47.1 | 52.5 | 58.2 | 63.0 | 69.2 | 72.5 |
| eflm | sc | e4 | k0.8 | 40.1 | 49.3 | 55.9 | 62.5 | 68.6 | 74.9 | 76.6 |
| eflm | sc-g0.9 | e2 | 1 (no Psi) | 37.9 | 44.3 | 46.8 | 48.0 | 48.6 | 48.8 | 49.0 |
| eflm | sc-g0.9 | e4 | k0.99 | 38.6 | 44.4 | 48.0 | 49.9 | 51.6 | 54.6 | 55.5 |
| eflm | sc-g0.9 | e4 | k0.95 | 38.8 | 45.5 | 50.3 | 53.7 | 59.0 | 63.7 | 66.7 |
| eflm | sc-g0.9 | e4 | k0.9 | 39.4 | 46.9 | 52.5 | 57.9 | 63.5 | 68.8 | 71.8 |
| eflm | sc-g0.9 | e4 | k0.8 | 40.1 | 48.9 | 56.5 | 62.7 | 69.4 | 74.9 | 77.0 |
| eflm | sc-g0.5 | e2 | 1 (no Psi) | 38.0 | 43.5 | 46.2 | 47.3 | 47.8 | 48.1 | 48.2 |
| eflm | sc-g0.5 | e4 | k0.99 | 38.3 | 44.2 | 47.7 | 49.4 | 51.0 | 53.9 | 55.0 |
| eflm | sc-g0.5 | e4 | k0.95 | 38.7 | 45.3 | 49.8 | 53.4 | 57.9 | 63.3 | 66.7 |
| eflm | sc-g0.5 | e4 | k0.9 | 38.8 | 46.3 | 52.1 | 57.5 | 62.9 | 68.5 | 72.1 |
| eflm | sc-g0.5 | e4 | k0.8 | 39.9 | 48.9 | 55.9 | 62.3 | 69.2 | 74.5 | 77.0 |
| replaid | ctrl | e1 | 1 (no Psi) | 48.0 | 51.1 | 51.7 | 52.7 | 52.9 | 53.4 | 53.7 |
| replaid | ctrl | e3 | k0.99 | 47.3 | 50.1 | 52.7 | 52.8 | 54.1 | 56.1 | 57.0 |
| replaid | ctrl | e3 | k0.95 | 47.7 | 50.7 | 53.7 | 54.7 | 58.8 | 62.1 | 64.7 |
| replaid | ctrl | e3 | k0.9 | 47.8 | 51.2 | 54.9 | 57.0 | 61.8 | 66.5 | 69.1 |
| replaid | ctrl | e3 | k0.8 | 47.7 | 51.6 | 57.2 | 61.3 | 66.5 | 71.8 | 74.1 |
| replaid | sc | e1 | 1 (no Psi) | 55.3 | 58.6 | 60.0 | 61.2 | 60.8 | 61.0 | 61.4 |
| replaid | sc | e3 | k0.99 | 54.4 | 58.2 | 60.9 | 61.2 | 63.2 | 65.0 | 65.8 |
| replaid | sc | e3 | k0.95 | 54.9 | 59.0 | 61.9 | 64.1 | 67.9 | 71.4 | 75.0 |
| replaid | sc | e3 | k0.9 | 55.2 | 59.6 | 63.6 | 67.2 | 71.9 | 76.8 | 78.5 |
| replaid | sc | e3 | k0.8 | 55.2 | 61.2 | 66.2 | 70.9 | 76.7 | 81.3 | 82.6 |
| replaid | sc-g0.9 | e1 | 1 (no Psi) | 55.9 | 58.8 | 59.8 | 60.7 | 61.0 | 61.1 | 60.6 |
| replaid | sc-g0.9 | e3 | k0.99 | 54.6 | 58.5 | 60.8 | 61.2 | 62.9 | 64.8 | 66.0 |
| replaid | sc-g0.9 | e3 | k0.95 | 55.1 | 58.8 | 61.6 | 64.3 | 68.2 | 71.3 | 75.3 |
| replaid | sc-g0.9 | e3 | k0.9 | 55.4 | 59.6 | 63.7 | 66.9 | 72.0 | 76.3 | 79.3 |
| replaid | sc-g0.9 | e3 | k0.8 | 55.9 | 61.4 | 66.0 | 71.4 | 76.8 | 81.2 | 82.6 |
| replaid | sc-g0.5 | e1 | 1 (no Psi) | 54.8 | 57.6 | 58.8 | 60.1 | 60.0 | 59.5 | 59.5 |
| replaid | sc-g0.5 | e3 | k0.99 | 54.0 | 57.4 | 60.1 | 59.8 | 61.8 | 63.9 | 65.1 |
| replaid | sc-g0.5 | e3 | k0.95 | 54.2 | 58.5 | 61.0 | 63.1 | 67.5 | 71.6 | 75.0 |
| replaid | sc-g0.5 | e3 | k0.9 | 54.3 | 59.0 | 63.1 | 66.6 | 71.7 | 76.5 | 78.7 |
| replaid | sc-g0.5 | e3 | k0.8 | 54.3 | 60.5 | 65.8 | 71.1 | 77.0 | 81.7 | 83.0 |
| replaid | ctrl | e2 | 1 (no Psi) | 48.0 | 51.6 | 52.5 | 52.9 | 53.9 | 53.7 | 53.6 |
| replaid | ctrl | e4 | k0.99 | 47.8 | 50.3 | 53.1 | 53.1 | 54.9 | 56.5 | 58.2 |
| replaid | ctrl | e4 | k0.95 | 48.0 | 50.9 | 54.2 | 55.4 | 58.6 | 62.8 | 65.4 |
| replaid | ctrl | e4 | k0.9 | 48.3 | 52.1 | 55.3 | 57.3 | 62.4 | 67.1 | 68.9 |
| replaid | ctrl | e4 | k0.8 | 48.6 | 52.8 | 57.6 | 61.7 | 66.9 | 71.9 | 73.9 |
| replaid | sc | e2 | 1 (no Psi) | 56.5 | 59.4 | 60.7 | 61.5 | 61.4 | 61.5 | 61.9 |
| replaid | sc | e4 | k0.99 | 55.7 | 59.3 | 61.5 | 61.7 | 64.0 | 65.4 | 66.3 |
| replaid | sc | e4 | k0.95 | 56.0 | 60.1 | 62.8 | 64.7 | 68.1 | 71.9 | 75.1 |
| replaid | sc | e4 | k0.9 | 56.7 | 60.7 | 64.5 | 67.7 | 72.5 | 77.4 | 78.7 |
| replaid | sc | e4 | k0.8 | 56.6 | 61.8 | 67.0 | 71.8 | 77.0 | 81.1 | 82.5 |
| replaid | sc-g0.9 | e2 | 1 (no Psi) | 56.5 | 59.4 | 60.4 | 61.3 | 61.6 | 61.8 | 61.7 |
| replaid | sc-g0.9 | e4 | k0.99 | 56.4 | 59.9 | 61.3 | 61.7 | 63.5 | 65.1 | 66.8 |
| replaid | sc-g0.9 | e4 | k0.95 | 56.9 | 59.9 | 62.7 | 64.8 | 68.7 | 72.5 | 75.4 |
| replaid | sc-g0.9 | e4 | k0.9 | 56.9 | 60.6 | 64.1 | 67.8 | 72.3 | 76.9 | 79.0 |
| replaid | sc-g0.9 | e4 | k0.8 | 57.1 | 62.1 | 67.3 | 72.0 | 77.2 | 81.0 | 82.6 |
| replaid | sc-g0.5 | e2 | 1 (no Psi) | 56.4 | 58.6 | 59.7 | 60.7 | 61.2 | 60.5 | 60.3 |
| replaid | sc-g0.5 | e4 | k0.99 | 55.1 | 59.1 | 60.6 | 60.4 | 62.2 | 64.7 | 65.8 |
| replaid | sc-g0.5 | e4 | k0.95 | 56.0 | 59.5 | 61.8 | 63.7 | 67.9 | 72.4 | 75.2 |
| replaid | sc-g0.5 | e4 | k0.9 | 55.7 | 60.7 | 63.6 | 67.0 | 72.2 | 77.4 | 79.0 |
| replaid | sc-g0.5 | e4 | k0.8 | 55.9 | 61.9 | 67.1 | 71.8 | 76.9 | 81.4 | 82.8 |
<!-- psi5k:end -->
