# Results: GSM8K test accuracy against the number of sampling steps

Setup: EXPERIMENT.md (8 configurations, 10k fine-tuning steps, samplers e1 / e2, sampling steps {4, 8, 16, 32, 64,
128, 180, 1024}). Mean over the 3 fine-tuning seeds (± = std); Pre-trained = one evaluation of the release checkpoint.
GSM8K test set, 1319 problems, pass@1, %.

## Figures

`figs/{duo,sfm}_{e1,e2}.{pdf,png}` (`visualization/tinygsm_acc_vs_sampling_steps.py`): one line per configuration,
same color in every figure; band = min-max over the 3 seeds; log2 x-axis.

| | e1 | e2 |
|---|---|---|
| DUO | `figs/duo_e1.pdf` | `figs/duo_e2.pdf` |
| S-FLM | `figs/sfm_e1.pdf` | `figs/sfm_e2.pdf` |

## Answer

- **SC on the hard subset is the best configuration at every number of sampling steps, for both models and both
  samplers.** Margin over the best other configuration: DUO e1 +2.2 (4 steps) to +8.8 (180), DUO e2 +3.1 (1024) to +7.8
  (8), S-FLM e1 +6.2 (4) to +8.8 (16), S-FLM e2 +5.7 (4) to +7.9 (64).
- **SC needs far fewer steps for the same accuracy:** S-FLM SC at 8 steps (e1 14.9, e2 20.6) beats every other
  configuration at 1024 steps (12.5, 18.2); DUO SC does at 32 steps with e1 (19.5 vs 16.8) and 64 steps with e2 (37.3
  vs 36.0).
- **SFT does not move the curve:** on either Full data or the Hard subset, SFT stays within ~2 points of the pre-trained
  checkpoint at every step count (the paper's 180-step claim holds along the whole axis).
- Accuracy saturates early: S-FLM is nearly flat from 32 steps on; DUO keeps gaining slowly to 1024 steps.

## Tables

DUO, sampler e1:

| configuration | 4 | 8 | 16 | 32 | 64 | 128 | 180 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 1.1 | 3.6 | 8.3 | 12.4 | 14.6 | 15.3 | 15.6 | 16.8 |
| SFT, Full data | 1.2 ± 0.3 | 3.5 ± 0.1 | 7.8 ± 0.4 | 12.2 ± 0.1 | 14.2 ± 0.9 | 15.8 ± 0.4 | 14.4 ± 0.4 | 16.7 ± 0.5 |
| SFT, Hard subset | 0.6 ± 0.0 | 2.8 ± 0.3 | 7.6 ± 0.1 | 10.6 ± 0.5 | 12.5 ± 0.0 | 13.7 ± 0.7 | 15.1 ± 0.2 | 15.8 ± 0.3 |
| SC, Hard subset (w = 0.5) | 3.4 ± 0.2 | 7.9 ± 0.6 | 13.7 ± 0.2 | 19.5 ± 0.4 | 21.0 ± 0.1 | 22.1 ± 0.9 | 24.4 ± 0.4 | 24.7 ± 0.1 |

DUO, sampler e2:

| configuration | 4 | 8 | 16 | 32 | 64 | 128 | 180 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 4.1 | 12.7 | 22.8 | 29.1 | 31.1 | 34.3 | 32.6 | 35.3 |
| SFT, Full data | 4.1 ± 0.1 | 12.5 ± 0.5 | 22.7 ± 0.9 | 29.3 ± 1.2 | 31.9 ± 0.3 | 34.8 ± 1.1 | 33.2 ± 0.2 | 35.9 ± 0.9 |
| SFT, Hard subset | 3.1 ± 0.2 | 11.6 ± 0.6 | 22.4 ± 0.8 | 27.0 ± 0.1 | 31.7 ± 0.1 | 35.2 ± 0.4 | 32.1 ± 0.7 | 36.0 ± 0.5 |
| SC, Hard subset (w = 0.5) | 8.7 ± 0.3 | 20.5 ± 0.7 | 30.1 ± 0.3 | 34.3 ± 0.4 | 37.3 ± 0.4 | 38.5 ± 0.2 | 38.2 ± 0.5 | 39.1 ± 0.6 |

S-FLM, sampler e1:

| configuration | 4 | 8 | 16 | 32 | 64 | 128 | 180 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 4.2 | 6.6 | 8.2 | 9.0 | 10.6 | 10.8 | 11.0 | 11.0 |
| SFT, Full data | 3.8 ± 0.5 | 6.2 ± 0.3 | 9.1 ± 0.4 | 10.3 ± 0.4 | 10.8 ± 0.4 | 11.0 ± 0.4 | 11.0 ± 0.4 | 11.2 ± 0.2 |
| SFT, Hard subset | 4.5 ± 0.3 | 6.9 ± 1.3 | 9.3 ± 0.4 | 10.9 ± 0.2 | 11.8 ± 0.4 | 12.3 ± 0.3 | 12.5 ± 0.4 | 12.5 ± 0.3 |
| SC, Hard subset | 10.7 ± 1.5 | 14.9 ± 0.9 | 18.1 ± 0.7 | 18.8 ± 0.8 | 19.2 ± 0.7 | 20.2 ± 1.3 | 20.2 ± 1.4 | 20.7 ± 0.7 |

S-FLM, sampler e2:

| configuration | 4 | 8 | 16 | 32 | 64 | 128 | 180 | 1024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 9.9 | 13.6 | 15.7 | 17.1 | 17.1 | 17.7 | 17.6 | 18.2 |
| SFT, Full data | 8.5 ± 0.3 | 12.5 ± 0.9 | 14.9 ± 0.6 | 15.9 ± 0.8 | 16.2 ± 0.4 | 16.9 ± 0.6 | 16.9 ± 0.6 | 17.7 ± 0.9 |
| SFT, Hard subset | 8.9 ± 0.2 | 12.4 ± 0.6 | 14.4 ± 0.9 | 15.5 ± 0.4 | 16.0 ± 0.4 | 16.6 ± 0.3 | 17.0 ± 0.3 | 17.1 ± 0.5 |
| SC, Hard subset | 15.6 ± 1.2 | 20.6 ± 0.8 | 23.3 ± 0.7 | 24.6 ± 0.9 | 25.0 ± 0.9 | 25.4 ± 0.2 | 24.8 ± 1.1 | 25.9 ± 0.4 |

The 180-step column equals the paper's Table `tab:tinygsm_acc` (DUO w = 0 rows and SC w = 0.5; S-FLM rows) and its
text (DUO e2 pre-trained 32.6).

## Caveats

- **Where each number was computed.** EPFL (A100 / H100, the source experiment): every cell of DUO, S-FLM
  Pre-trained, both S-FLM SFT, and S-FLM SC at 180 steps. Unicorn (this sweep): S-FLM SC at the other 7 step counts
  (mostly RTX 6000 Ada / RTX A6000; e1 from 128 steps on always A100 / H100 / H200).
  S-FLM's sampler gives a different draw on a different GPU type (pipeline check: 1302 of 1319 responses differ,
  accuracy within ~1 point); DUO is nearly identical across sites. S-FLM Pre-trained evaluated on both sites differs by
  at most 1.1 points (e1) and is up to 1.0 lower on Unicorn (e2): the SC margins (6-9 points) are well above that.
- **DUO SC is decoded with w = 0.5, the other DUO lines with w = 0** (as in the paper's table). w = 0.5 alone does not
  explain the gap: on SFT it gives +1.7 to +2.5 with e1 and -1.4 to -1.5 with e2 at 180 steps (paper's table).
- **DUO at 180 steps is off-trend and real:** with e2, Pre-trained and both SFT lines are 1.6-3.1 points lower at 180
  than at 128 and 1024 steps (every seed); with e1, SC jumps +2.3 from 128 to 180. Re-evaluated on Unicorn with this
  checkout (SFT Hard seed 1, e2: 34.65 / 32.30 % at 128 / 180 vs EPFL's 34.95 / 32.98 %), so it is not a pipeline
  artifact; its cause was not investigated.
- S-FLM SC's 180-step points come from EPFL, its other points from Unicorn: the e2 point at 180 sits 0.6 below the one
  at 128 steps, inside the seed range (min-max band).

## Suggested caption (paper notation)

```latex
\caption{GSM8K test accuracy against the number of sampling steps of DUO (top) and S-FLM (bottom) with samplers e1
(left) and e2 (right). Pre-trained is the released checkpoint; the other lines are after 10k fine-tuning steps with
standard fine-tuning (SFT) on the full TinyGSM training set (Full data) or its hard subset (Hard subset), or with
self-correction training (SC) on the hard subset, with $\gamma=1.0$ and scheduled-sampling ratio $\tau=0.5$ for DUO and
$\tau=1.0$ for S-FLM. DUO SC decodes with posterior decoding weight $w=0.5$ (\cref{eq:posterior_decoding}), the other
DUO lines with $w=0$. Lines are the mean over 3 fine-tuning seeds and bands show the min--max range. SC gives the
highest accuracy at every number of sampling steps, while SFT stays at the level of the pre-trained checkpoint.}
```
