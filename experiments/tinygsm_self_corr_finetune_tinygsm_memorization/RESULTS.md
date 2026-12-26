# Results

Setup: `EXPERIMENT.md`. One line per cell: `metrics.csv`. Every cell with its six classes: the tables below the
report marker (`report.py` rewrites them).

## Status (2026-12-25 06:40 EST)

**Complete.** All 5,824 sampled cells (2,000 problems each) and the 2,944 `gsm8k_test` cells scored from the stored
evaluations: the paper's arms since Dec 23 13:22, the other SC arms at w in {0, 0.5} since Dec 24 09:00, DUO's other
evidence weights (w in {0.4, 0.45, 1.0}) since Dec 25 06:16.

## Answer for the paper's arms

How to read the tables: % of the evaluation set, mean over the 3 fine-tuning seeds (the pre-trained checkpoint has one
evaluation), one sample per problem. `correct` = `label` + `copy` + `not memorized`, with `label` = `cm-label-ast` +
`cm-label-exact`, `copy` = `cm-copy-ast` + `cm-copy-exact`, `not memorized` = `cnm`. SC = self-correction with gamma
1.0, tau 0.5 (DUO) / 1.0 (S-FLM). DUO's SC rows are to be read at w = 0.5, as in the paper: under the standard decode
(w = 0) DUO's SC checkpoints collapse from 10k steps.

**Short answer.** A fifth to a quarter of what the pre-trained models answer correctly on training problems is
memorized: about half of it is the problem's own label program, half a copy of another training program. SFT does not
change this. At 10k steps SC on the hard subset adds correct answers that are mostly not memorized, and the label of a
hard problem is almost never the answer (0.6 % of the hard problems at most), although each hard problem was seen
about 100 times. Memorized labels of hard problems appear from 20k steps, faster under SC than under SFT (at 30k:
S-FLM 12 % against 3 %; DUO 5.6-7.6 % against 0.4-1.4 %, decoded at w = 1.0). On GSM8K, copies of training programs
are 0.3 % of the test set at most, so the gains of SC there are not copies. DUO's evidence weight w changes how many
answers are not memorized, not how many are memorized.

### 1. Training problems (`tinygsm_train`), 10k steps

| model | configuration | step | e1 correct | e1 label | e1 copy | e1 not memorized | e2 correct | e2 label | e2 copy | e2 not memorized |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DUO, w = 0 | Pre-trained | 0k | 31.2 | 4.1 | 2.9 | 24.1 | 51.6 | 6.7 | 6.1 | 38.9 |
| DUO, w = 0 | SFT, Full data | 10k | 31.3 | 3.6 | 2.8 | 24.9 | 52.1 | 6.8 | 6.2 | 39.1 |
| DUO, w = 0 | SFT, Hard subset | 10k | 28.5 | 3.2 | 2.8 | 22.5 | 50.1 | 6.6 | 6.0 | 37.4 |
| DUO, w = 0 | SC, Full data | 10k | 0.2 | 0.1 | 0.0 | 0.1 | 0.2 | 0.1 | 0.0 | 0.1 |
| DUO, w = 0 | SC, Hard subset | 10k | 25.5 | 4.3 | 3.3 | 17.8 | 34.5 | 6.5 | 4.6 | 23.4 |
| DUO, w = 0.5 | Pre-trained | 0k | 34.8 | 4.2 | 3.1 | 27.6 | 50.0 | 7.0 | 6.1 | 36.9 |
| DUO, w = 0.5 | SFT, Full data | 10k | 34.5 | 3.9 | 3.1 | 27.5 | 50.9 | 6.8 | 5.9 | 38.2 |
| DUO, w = 0.5 | SFT, Hard subset | 10k | 32.6 | 3.6 | 3.1 | 25.9 | 49.3 | 6.5 | 5.7 | 37.1 |
| DUO, w = 0.5 | SC, Full data | 10k | 29.4 | 4.8 | 3.1 | 21.5 | 52.6 | 7.5 | 6.0 | 39.1 |
| DUO, w = 0.5 | SC, Hard subset | 10k | 38.5 | 4.6 | 3.4 | 30.4 | 53.1 | 7.0 | 6.4 | 39.7 |
| S-FLM | Pre-trained | 0k | 29.7 | 3.1 | 3.4 | 23.2 | 37.9 | 4.9 | 5.0 | 28.1 |
| S-FLM | SFT, Full data | 10k | 28.1 | 3.6 | 2.9 | 21.6 | 38.1 | 5.4 | 4.8 | 27.9 |
| S-FLM | SFT, Hard subset | 10k | 28.3 | 3.5 | 2.9 | 21.8 | 37.3 | 5.2 | 4.8 | 27.3 |
| S-FLM | SC, Full data | 10k | 33.9 | 7.0 | 5.4 | 21.5 | 44.6 | 8.1 | 6.3 | 30.2 |
| S-FLM | SC, Hard subset | 10k | 40.2 | 5.5 | 5.0 | 29.8 | 45.4 | 6.9 | 5.9 | 32.6 |
| MDLM | Pre-trained | 0k | 30.7 | 3.4 | 2.9 | 24.4 | 50.5 | 7.1 | 6.0 | 37.5 |
| MDLM | SFT, Full data | 10k | 30.5 | 3.4 | 3.0 | 24.1 | 50.7 | 7.2 | 6.0 | 37.4 |
| AR | Pre-trained | 0k | 67.4 | 6.2 | 4.5 | 56.6 | 74.5 | 13.1 | 7.2 | 54.2 |
| AR | SFT, Full data | 10k | 68.1 | 6.8 | 4.8 | 56.4 | 74.7 | 13.3 | 7.4 | 53.9 |

- **Pre-trained.** Memorized answers (label + copy) are 16-22 % of the correct answers with e1 and 25-27 % with e2,
  for all four models (DUO e2: 12.8 of 51.6; S-FLM e2: 9.9 of 37.9; MDLM e2: 13.1 of 50.5; AR e2: 20.3 of 74.5).
  A copy of another training program is about as frequent as the label. Most memorized labels are exact (DUO e2: 4.5
  of 6.7), most copies are not (0.7 of 6.1): the statements of another training row, in a different text.
- **SFT** on full data leaves every class within 2 points of the pre-trained checkpoint, which is the noise of that
  single evaluation; on the hard subset accuracy is 0.6 to 2.7 points lower.
- **SC on the hard subset** adds correct answers over SFT on the hard subset, mostly not memorized. S-FLM e1: +11.9
  correct = +2.0 label, +2.1 copy, +8.0 not memorized; e2: +8.1 = +1.7, +1.1, +5.3. DUO (w = 0.5) e1: +5.9 = +1.0,
  +0.3, +4.5; e2: +3.8 = +0.5, +0.7, +2.6.
- **SC on full data** is different for S-FLM: with e1 the whole gain over SFT is memorized (+5.8 correct = +3.4 label,
  +2.5 copy, -0.1 not memorized); with e2 two thirds of it (+6.5 = +2.7, +1.5, +2.3). DUO gains little (e2 +1.7) or
  loses (e1 -5.1, all of it not memorized answers).

### 2. The model's own hard problems (`hard_subset`), fine-tuned on the hard subset

| model | configuration | step | e1 correct | e1 label | e1 copy | e1 not memorized | e2 correct | e2 label | e2 copy | e2 not memorized |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DUO, w = 0.5 | SFT, Hard subset | 5k | 3.2 | 0.0 | 0.1 | 3.1 | 5.7 | 0.2 | 0.0 | 5.5 |
| DUO, w = 0.5 | SFT, Hard subset | 10k | 3.6 | 0.1 | 0.2 | 3.4 | 6.2 | 0.2 | 0.0 | 5.9 |
| DUO, w = 0.5 | SFT, Hard subset | 20k | 4.7 | 0.1 | 0.0 | 4.6 | 7.9 | 0.6 | 0.2 | 7.2 |
| DUO, w = 0.5 | SFT, Hard subset | 30k | 6.7 | 0.4 | 0.2 | 6.1 | 12.2 | 1.4 | 0.2 | 10.6 |
| DUO, w = 0.5 | SC, Hard subset | 5k | 2.7 | 0.1 | 0.1 | 2.6 | 5.8 | 0.2 | 0.1 | 5.5 |
| DUO, w = 0.5 | SC, Hard subset | 10k | 4.0 | 0.2 | 0.1 | 3.8 | 7.7 | 0.4 | 0.1 | 7.2 |
| DUO, w = 0.5 | SC, Hard subset | 20k | 4.1 | 1.1 | 0.1 | 2.9 | 5.3 | 1.5 | 0.1 | 3.6 |
| DUO, w = 0.5 | SC, Hard subset | 30k | 2.7 | 1.7 | 0.1 | 1.0 | 2.7 | 1.6 | 0.1 | 1.0 |
| S-FLM | SFT, Hard subset | 5k | 3.1 | 0.0 | 0.1 | 3.0 | 5.4 | 0.1 | 0.1 | 5.2 |
| S-FLM | SFT, Hard subset | 10k | 4.0 | 0.1 | 0.1 | 3.9 | 5.8 | 0.2 | 0.1 | 5.5 |
| S-FLM | SFT, Hard subset | 20k | 5.9 | 0.6 | 0.0 | 5.3 | 7.4 | 0.7 | 0.1 | 6.6 |
| S-FLM | SFT, Hard subset | 30k | 8.7 | 2.5 | 0.1 | 6.1 | 9.5 | 3.2 | 0.1 | 6.1 |
| S-FLM | SC, Hard subset | 5k | 5.5 | 0.1 | 0.1 | 5.3 | 7.2 | 0.2 | 0.1 | 6.9 |
| S-FLM | SC, Hard subset | 10k | 7.5 | 0.6 | 0.2 | 6.8 | 9.0 | 0.5 | 0.3 | 8.2 |
| S-FLM | SC, Hard subset | 20k | 8.9 | 3.2 | 0.1 | 5.6 | 9.8 | 3.2 | 0.1 | 6.5 |
| S-FLM | SC, Hard subset | 30k | 15.0 | 10.9 | 0.0 | 4.1 | 16.2 | 12.0 | 0.1 | 4.2 |

- At 10k steps the label is the answer for 0.1-0.6 % of the hard problems, under SFT and under SC. SC answers more of
  them than SFT (S-FLM e2 9.0 against 5.8; DUO e2 7.7 against 6.2), with programs that are not memorized.
- From 20k steps the labels come in. S-FLM under SC: 3.2 % at 20k and 10.9-12.0 % at 30k (most of its correct
  answers), against 0.6-0.7 % and 2.5-3.2 % under SFT. Its not-memorized answers fall after 10k (8.2 -> 4.2 with e2).
  DUO under SFT reaches 1.4 % labels at 30k while its not-memorized answers keep growing (5.9 -> 10.6 with e2); DUO
  under SC collapses after 10k at w = 0.5 and what is left at 30k is mostly labels (1.6 of 2.7); decoded at w = 1.0
  the same checkpoints answer 12.2 % of their hard problems, 7.6 points of them with the label (section 9).
- Checkpoints fine-tuned on full data answer 2-7 % of these problems (before the SC ones collapse) and almost never
  with the label (0.4 % at most; tables below the marker).

### 3. SC over the steps, on training problems (`tinygsm_train`)

| model | configuration | step | e1 correct | e1 label | e1 copy | e1 not memorized | e2 correct | e2 label | e2 copy | e2 not memorized |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DUO, w = 0.5 | SC, Full data | 5k | 32.7 | 3.9 | 3.2 | 25.7 | 52.3 | 7.0 | 6.3 | 39.0 |
| DUO, w = 0.5 | SC, Full data | 10k | 29.4 | 4.8 | 3.1 | 21.5 | 52.6 | 7.5 | 6.0 | 39.1 |
| DUO, w = 0.5 | SC, Full data | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DUO, w = 0.5 | SC, Full data | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DUO, w = 0.5 | SC, Hard subset | 5k | 35.5 | 3.9 | 3.1 | 28.5 | 51.6 | 6.7 | 6.2 | 38.7 |
| DUO, w = 0.5 | SC, Hard subset | 10k | 38.5 | 4.6 | 3.4 | 30.4 | 53.1 | 7.0 | 6.4 | 39.7 |
| DUO, w = 0.5 | SC, Hard subset | 20k | 31.2 | 5.4 | 3.5 | 22.4 | 36.0 | 5.1 | 4.2 | 26.8 |
| DUO, w = 0.5 | SC, Hard subset | 30k | 15.5 | 3.2 | 1.9 | 10.4 | 15.5 | 3.1 | 1.8 | 10.6 |
| S-FLM | SC, Full data | 5k | 33.9 | 5.2 | 4.2 | 24.5 | 42.4 | 6.8 | 5.8 | 29.8 |
| S-FLM | SC, Full data | 10k | 33.9 | 7.0 | 5.4 | 21.5 | 44.6 | 8.1 | 6.3 | 30.2 |
| S-FLM | SC, Full data | 20k | 8.6 | 4.4 | 1.6 | 2.6 | 21.8 | 7.0 | 3.8 | 11.0 |
| S-FLM | SC, Full data | 30k | 6.2 | 3.6 | 1.1 | 1.5 | 13.2 | 5.7 | 2.4 | 5.2 |
| S-FLM | SC, Hard subset | 5k | 34.0 | 4.8 | 3.8 | 25.5 | 42.3 | 6.4 | 5.6 | 30.3 |
| S-FLM | SC, Hard subset | 10k | 40.2 | 5.5 | 5.0 | 29.8 | 45.4 | 6.9 | 5.9 | 32.6 |
| S-FLM | SC, Hard subset | 20k | 33.7 | 5.2 | 4.8 | 23.6 | 37.5 | 5.7 | 5.6 | 26.2 |
| S-FLM | SC, Hard subset | 30k | 25.1 | 4.1 | 3.8 | 17.2 | 26.4 | 4.4 | 3.5 | 18.4 |

When an SC run degrades after 10k steps, the not-memorized answers go first and the labels stay. S-FLM, SC on full
data, e1: correct 33.9 -> 8.6 -> 6.2 at 10k / 20k / 30k while label is 7.0 -> 4.4 -> 3.6; at 30k more than half of the
correct answers are labels. On the hard subset the fall is slower; for S-FLM the three classes shrink together, for
DUO the not-memorized answers fall faster than the labels.

### 4. GSM8K test (`gsm8k_test`), 10k steps

| model | configuration | step | e1 correct | e1 copy | e1 not memorized | e2 correct | e2 copy | e2 not memorized |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DUO, w = 0 | Pre-trained | 0k | 15.6 | 0.1 | 15.5 | 32.6 | 0.2 | 32.4 |
| DUO, w = 0 | SFT, Full data | 10k | 14.4 | 0.0 | 14.3 | 33.2 | 0.2 | 33.0 |
| DUO, w = 0 | SFT, Hard subset | 10k | 15.1 | 0.1 | 15.0 | 32.1 | 0.2 | 32.0 |
| DUO, w = 0 | SC, Full data | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| DUO, w = 0 | SC, Hard subset | 10k | 10.2 | 0.1 | 10.1 | 16.7 | 0.2 | 16.5 |
| DUO, w = 0.5 | Pre-trained | 0k | 18.3 | 0.0 | 18.3 | 30.5 | 0.2 | 30.3 |
| DUO, w = 0.5 | SFT, Full data | 10k | 16.9 | 0.0 | 16.9 | 31.7 | 0.2 | 31.5 |
| DUO, w = 0.5 | SFT, Hard subset | 10k | 16.8 | 0.0 | 16.8 | 30.7 | 0.2 | 30.5 |
| DUO, w = 0.5 | SC, Full data | 10k | 13.1 | 0.0 | 13.1 | 32.5 | 0.1 | 32.4 |
| DUO, w = 0.5 | SC, Hard subset | 10k | 24.4 | 0.1 | 24.3 | 38.2 | 0.2 | 38.0 |
| S-FLM | Pre-trained | 0k | 11.0 | 0.1 | 10.9 | 17.6 | 0.2 | 17.4 |
| S-FLM | SFT, Full data | 10k | 11.0 | 0.0 | 11.0 | 16.9 | 0.1 | 16.8 |
| S-FLM | SFT, Hard subset | 10k | 12.5 | 0.1 | 12.4 | 17.0 | 0.1 | 16.9 |
| S-FLM | SC, Full data | 10k | 14.5 | 0.2 | 14.3 | 22.6 | 0.3 | 22.4 |
| S-FLM | SC, Hard subset | 10k | 20.2 | 0.1 | 20.1 | 24.8 | 0.2 | 24.6 |
| MDLM | Pre-trained | 0k | 14.2 | 0.1 | 14.1 | 31.7 | 0.2 | 31.5 |
| MDLM | SFT, Full data | 10k | 14.8 | 0.1 | 14.7 | 33.4 | 0.2 | 33.2 |
| AR | Pre-trained | 0k | 53.0 | 0.2 | 52.8 | 63.1 | 0.2 | 62.9 |
| AR | SFT, Full data | 10k | 54.5 | 0.2 | 54.3 | 62.4 | 0.2 | 62.2 |

A correct GSM8K answer is a copy of a training program for 0.0-0.3 % of the test set in every row (0.45 % in the worst
single cell of all 2,944, 0.08 % on average), and never an exact one: only its statements are a training row's. The
gains of SC on the hard subset (DUO e2 38.2 against 30.7 for SFT; S-FLM e2 24.8 against 17.0) are
not copies: 0.2 % of the test set is a copy in each of these four rows.

## The other SC arms: gamma and tau

Same reading as above; sampler e2, DUO at w = 0.5 (the tables below the marker have e1 and w = 0).

### 5. Hard problems (`hard_subset`), fine-tuned on the hard subset

S-FLM:

| configuration | 10k correct | 10k label | 10k not memorized | 20k correct | 20k label | 20k not memorized | 30k correct | 30k label | 30k not memorized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 5.8 | 0.2 | 5.5 | 7.4 | 0.7 | 6.6 | 9.5 | 3.2 | 6.1 |
| SC, gamma 1.0, tau 0.5 | 7.0 | 0.8 | 5.9 | 6.7 | 3.1 | 3.5 | 14.3 | 11.3 | 2.9 |
| SC, gamma 1.0, tau 0.8 | 8.1 | 0.6 | 7.3 | 9.5 | 3.2 | 6.1 | 15.2 | 11.6 | 3.5 |
| SC, gamma 1.0, tau 1.0 | 9.0 | 0.5 | 8.2 | 9.8 | 3.2 | 6.5 | 16.2 | 12.0 | 4.2 |
| SC, gamma 0.9, tau 0.5 | 8.8 | 0.5 | 8.1 | 10.6 | 2.6 | 7.9 | 16.7 | 9.2 | 7.4 |
| SC, gamma 0.9, tau 0.8 | 8.2 | 0.5 | 7.7 | 11.4 | 2.5 | 8.8 | 17.5 | 10.3 | 7.1 |
| SC, gamma 0.9, tau 1.0 | 7.2 | 0.3 | 6.7 | 10.6 | 2.7 | 7.9 | 17.2 | 10.3 | 6.8 |
| SC, gamma 0.5, tau 0.5 | 6.1 | 0.2 | 5.8 | 8.3 | 1.5 | 6.7 | 12.4 | 5.8 | 6.5 |
| SC, gamma 0.5, tau 0.8 | 6.1 | 0.1 | 5.8 | 8.1 | 1.3 | 6.7 | 13.2 | 5.7 | 7.4 |
| SC, gamma 0.5, tau 1.0 | 5.4 | 0.1 | 5.2 | 7.9 | 1.1 | 6.7 | 12.9 | 5.9 | 6.9 |

DUO, w = 0.5:

| configuration | 10k correct | 10k label | 10k not memorized | 20k correct | 20k label | 20k not memorized | 30k correct | 30k label | 30k not memorized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 6.2 | 0.2 | 5.9 | 7.9 | 0.6 | 7.2 | 12.2 | 1.4 | 10.6 |
| SC, gamma 1.0, tau 0.5 | 7.7 | 0.4 | 7.2 | 5.3 | 1.5 | 3.6 | 2.7 | 1.6 | 1.0 |
| SC, gamma 1.0, tau 0.8 | 7.3 | 0.3 | 6.9 | 0.6 | 0.2 | 0.4 | 0.3 | 0.1 | 0.1 |
| SC, gamma 1.0, tau 1.0 | 4.8 | 0.3 | 4.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SC, gamma 0.9, tau 0.5 | 7.0 | 0.4 | 6.5 | 11.4 | 2.1 | 9.2 | 18.4 | 7.9 | 10.4 |
| SC, gamma 0.9, tau 0.8 | 6.3 | 0.3 | 6.0 | 10.3 | 1.5 | 8.7 | 17.9 | 6.6 | 11.2 |
| SC, gamma 0.9, tau 1.0 | 5.4 | 0.1 | 5.2 | 4.9 | 0.3 | 4.6 | 3.8 | 0.4 | 3.4 |
| SC, gamma 0.5, tau 0.5 | 6.2 | 0.3 | 5.9 | 9.4 | 1.3 | 7.9 | 15.3 | 4.9 | 10.3 |
| SC, gamma 0.5, tau 0.8 | 6.2 | 0.3 | 5.9 | 8.9 | 1.0 | 7.8 | 14.2 | 3.9 | 10.2 |
| SC, gamma 0.5, tau 1.0 | 5.5 | 0.2 | 5.3 | 5.5 | 0.4 | 5.0 | 4.8 | 0.6 | 4.1 |

- At 10k steps no arm answers hard problems with their label (0.8 % at most).
- At 30k steps the label share grows with gamma, the share of the SC loss. S-FLM: 5.7-5.9 % (gamma 0.5), 9.2-10.3 %
  (0.9), 11.3-12.0 % (1.0), against 3.2 % for SFT; tau makes little difference. DUO, where it has not collapsed (tau
  below 1.0, gamma below 1.0): 3.9-4.9 % (gamma 0.5), 6.6-7.9 % (0.9), against 1.4 % for SFT. With gamma 1.0
  and tau below 1.0 its checkpoints only decode at w = 1.0, where they show 6.3-7.6 % (section 9).
- For DUO these arms are also the ones that answer the most hard problems at 30k (17.9-18.4 % with gamma 0.9 against
  12.2 % for SFT), with as many not-memorized answers as SFT (10.4-11.2 against 10.6): the extra ones are labels.
- So SC memorizes the problems it sees again and again faster than SFT, more so with a larger gamma, but only after
  about 200 passes over them; at the paper's 10k steps (about 100 passes) it does not.

### 6. Training problems (`tinygsm_train`), 10k steps, by training data (Full / Hard)

S-FLM:

| configuration | Full correct | Full label | Full copy | Full not memorized | Hard correct | Hard label | Hard copy | Hard not memorized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 38.1 | 5.4 | 4.8 | 27.9 | 37.3 | 5.2 | 4.8 | 27.3 |
| SC, gamma 1.0, tau 0.5 | 38.5 | 7.9 | 6.1 | 24.6 | 41.8 | 7.2 | 5.9 | 28.6 |
| SC, gamma 1.0, tau 0.8 | 38.3 | 7.9 | 6.0 | 24.4 | 43.3 | 6.8 | 5.9 | 30.6 |
| SC, gamma 1.0, tau 1.0 | 44.6 | 8.1 | 6.3 | 30.2 | 45.4 | 6.9 | 5.9 | 32.6 |
| SC, gamma 0.9, tau 0.5 | 39.7 | 7.3 | 5.9 | 26.6 | 43.3 | 6.6 | 5.5 | 31.3 |
| SC, gamma 0.9, tau 0.8 | 40.6 | 6.8 | 5.7 | 28.1 | 42.0 | 6.2 | 5.2 | 30.5 |
| SC, gamma 0.9, tau 1.0 | 39.3 | 6.2 | 5.5 | 27.6 | 39.8 | 6.2 | 5.2 | 28.4 |
| SC, gamma 0.5, tau 0.5 | 39.0 | 5.8 | 5.3 | 27.9 | 36.9 | 5.6 | 4.9 | 26.4 |
| SC, gamma 0.5, tau 0.8 | 39.0 | 5.7 | 4.6 | 28.7 | 37.3 | 5.8 | 4.7 | 26.9 |
| SC, gamma 0.5, tau 1.0 | 38.2 | 5.6 | 4.6 | 28.1 | 36.2 | 5.7 | 4.8 | 25.8 |

DUO, w = 0.5:

| configuration | Full correct | Full label | Full copy | Full not memorized | Hard correct | Hard label | Hard copy | Hard not memorized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT | 50.9 | 6.8 | 5.9 | 38.2 | 49.3 | 6.5 | 5.7 | 37.1 |
| SC, gamma 1.0, tau 0.5 | 52.6 | 7.5 | 6.0 | 39.1 | 53.1 | 7.0 | 6.4 | 39.7 |
| SC, gamma 1.0, tau 0.8 | 50.1 | 7.5 | 6.0 | 36.6 | 52.8 | 7.0 | 6.2 | 39.6 |
| SC, gamma 1.0, tau 1.0 | 41.1 | 6.9 | 5.6 | 28.5 | 45.4 | 6.5 | 5.9 | 33.0 |
| SC, gamma 0.9, tau 0.5 | 52.2 | 7.2 | 6.1 | 38.9 | 51.7 | 7.0 | 6.0 | 38.7 |
| SC, gamma 0.9, tau 0.8 | 52.0 | 7.4 | 5.9 | 38.7 | 51.6 | 7.0 | 6.3 | 38.3 |
| SC, gamma 0.9, tau 1.0 | 48.1 | 7.0 | 5.9 | 35.1 | 47.4 | 6.6 | 6.0 | 34.8 |
| SC, gamma 0.5, tau 0.5 | 51.6 | 7.2 | 6.3 | 38.1 | 49.4 | 6.7 | 5.9 | 36.8 |
| SC, gamma 0.5, tau 0.8 | 51.6 | 7.1 | 6.3 | 38.2 | 49.8 | 6.8 | 5.8 | 37.2 |
| SC, gamma 0.5, tau 1.0 | 48.6 | 6.7 | 6.3 | 35.6 | 47.5 | 6.5 | 6.1 | 34.9 |

- S-FLM: the label share grows with gamma on both training sets (full data: 5.6-5.8, 6.2-7.3, 7.9-8.1 for gamma 0.5,
  0.9, 1.0, against 5.4 for SFT), and the copy share with it. Not-memorized answers rise only on the hard subset with
  gamma 0.9 or 1.0 (28.4-32.6 against 27.3) and on full data with gamma 1.0, tau 1.0 (30.2 against 27.9); with gamma
  1.0 and tau below 1.0 on full data they fall (24.4-24.6).
- DUO: label and copy stay within 1 point of SFT in every arm. Not-memorized answers gain 2.5 points with gamma 1.0
  on the hard subset (tau 0.5 and 0.8) and stay within 2 points elsewhere, except with tau 1.0, which loses them
  (full data 28.5-35.6 against 38.2; hard subset 33.0-34.9 against 37.1).

## DUO's evidence weight w

w = 0 is the standard decode. e1: the greedy last step adds w times the evidence of the word on display
(`sampler.last_step_evidence`); e2: every step decodes at temperature 1e-3 from x_theta plus w times that evidence
(`sampler.posterior_decode_weight`). Sections 7 and 8: the paper's arms at 10k steps (the pre-trained checkpoint at
0). Section 9: SC on the hard subset over the steps. Every arm and step, and `gsm8k_test`: tables below the marker.

### 7. Training problems (`tinygsm_train`), 10k steps

| configuration | w | e1 correct | e1 label | e1 copy | e1 not memorized | e2 correct | e2 label | e2 copy | e2 not memorized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0.0 | 31.2 | 4.1 | 2.9 | 24.1 | 51.6 | 6.7 | 6.1 | 38.9 |
| Pre-trained | 0.4 | 34.0 | 3.5 | 3.0 | 27.5 | 50.5 | 6.8 | 5.8 | 38.0 |
| Pre-trained | 0.45 | 34.0 | 3.5 | 3.0 | 27.5 | 50.2 | 6.8 | 5.8 | 37.7 |
| Pre-trained | 0.5 | 34.8 | 4.2 | 3.1 | 27.6 | 50.0 | 7.0 | 6.1 | 36.9 |
| Pre-trained | 1.0 | 33.5 | 3.5 | 3.0 | 27.1 | 47.6 | 6.7 | 5.5 | 35.3 |
| SFT, Full data | 0.0 | 31.3 | 3.6 | 2.8 | 24.9 | 52.1 | 6.8 | 6.2 | 39.1 |
| SFT, Full data | 0.4 | 34.3 | 3.6 | 2.9 | 27.8 | 51.5 | 6.8 | 5.9 | 38.8 |
| SFT, Full data | 0.45 | 34.1 | 3.6 | 2.9 | 27.7 | 50.9 | 7.0 | 5.9 | 38.1 |
| SFT, Full data | 0.5 | 34.5 | 3.9 | 3.1 | 27.5 | 50.9 | 6.8 | 5.9 | 38.2 |
| SFT, Full data | 1.0 | 33.7 | 3.6 | 2.9 | 27.2 | 48.4 | 6.7 | 5.6 | 36.1 |
| SFT, Hard subset | 0.0 | 28.5 | 3.2 | 2.8 | 22.5 | 50.1 | 6.6 | 6.0 | 37.4 |
| SFT, Hard subset | 0.4 | 31.5 | 3.2 | 2.8 | 25.4 | 49.7 | 6.6 | 5.7 | 37.4 |
| SFT, Hard subset | 0.45 | 31.5 | 3.2 | 2.7 | 25.5 | 49.5 | 6.5 | 5.7 | 37.2 |
| SFT, Hard subset | 0.5 | 32.6 | 3.6 | 3.1 | 25.9 | 49.3 | 6.5 | 5.7 | 37.1 |
| SFT, Hard subset | 1.0 | 30.7 | 3.2 | 2.7 | 24.8 | 46.4 | 6.4 | 5.6 | 34.4 |
| SC, Full data | 0.0 | 0.2 | 0.1 | 0.0 | 0.1 | 0.2 | 0.1 | 0.0 | 0.1 |
| SC, Full data | 0.4 | 28.1 | 4.5 | 3.0 | 20.6 | 48.8 | 7.4 | 5.9 | 35.5 |
| SC, Full data | 0.45 | 28.7 | 4.5 | 3.0 | 21.1 | 50.6 | 7.3 | 6.0 | 37.4 |
| SC, Full data | 0.5 | 29.4 | 4.8 | 3.1 | 21.5 | 52.6 | 7.5 | 6.0 | 39.1 |
| SC, Full data | 1.0 | 28.6 | 4.6 | 3.1 | 21.0 | 47.5 | 7.0 | 6.0 | 34.5 |
| SC, Hard subset | 0.0 | 25.5 | 4.3 | 3.3 | 17.8 | 34.5 | 6.5 | 4.6 | 23.4 |
| SC, Hard subset | 0.4 | 37.3 | 4.5 | 3.4 | 29.4 | 53.1 | 7.2 | 6.2 | 39.7 |
| SC, Hard subset | 0.45 | 38.0 | 4.6 | 3.3 | 30.0 | 53.1 | 7.0 | 6.4 | 39.6 |
| SC, Hard subset | 0.5 | 38.5 | 4.6 | 3.4 | 30.4 | 53.1 | 7.0 | 6.4 | 39.7 |
| SC, Hard subset | 1.0 | 38.4 | 4.8 | 3.7 | 29.9 | 48.0 | 6.8 | 6.1 | 35.1 |

### 8. Hard problems (`hard_subset`), 10k steps

| configuration | w | e1 correct | e1 label | e1 copy | e1 not memorized | e2 correct | e2 label | e2 copy | e2 not memorized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 0.0 | 2.7 | 0.0 | 0.1 | 2.6 | 5.4 | 0.1 | 0.1 | 5.2 |
| SFT, Full data | 0.4 | 3.3 | 0.0 | 0.0 | 3.2 | 5.7 | 0.2 | 0.1 | 5.4 |
| SFT, Full data | 0.45 | 3.3 | 0.0 | 0.0 | 3.2 | 5.7 | 0.2 | 0.0 | 5.5 |
| SFT, Full data | 0.5 | 3.4 | 0.0 | 0.1 | 3.3 | 5.6 | 0.2 | 0.1 | 5.4 |
| SFT, Full data | 1.0 | 3.2 | 0.0 | 0.0 | 3.1 | 4.9 | 0.1 | 0.0 | 4.8 |
| SFT, Hard subset | 0.0 | 2.9 | 0.1 | 0.1 | 2.8 | 6.8 | 0.1 | 0.1 | 6.6 |
| SFT, Hard subset | 0.4 | 3.6 | 0.1 | 0.1 | 3.5 | 6.8 | 0.2 | 0.1 | 6.6 |
| SFT, Hard subset | 0.45 | 3.7 | 0.1 | 0.1 | 3.6 | 6.8 | 0.2 | 0.0 | 6.5 |
| SFT, Hard subset | 0.5 | 3.6 | 0.1 | 0.2 | 3.4 | 6.2 | 0.2 | 0.0 | 5.9 |
| SFT, Hard subset | 1.0 | 3.5 | 0.1 | 0.1 | 3.4 | 6.2 | 0.3 | 0.0 | 5.9 |
| SC, Full data | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| SC, Full data | 0.4 | 2.0 | 0.1 | 0.1 | 1.9 | 5.1 | 0.2 | 0.1 | 4.8 |
| SC, Full data | 0.45 | 2.1 | 0.1 | 0.1 | 1.9 | 5.8 | 0.2 | 0.0 | 5.6 |
| SC, Full data | 0.5 | 2.1 | 0.1 | 0.1 | 2.0 | 5.7 | 0.3 | 0.0 | 5.3 |
| SC, Full data | 1.0 | 2.0 | 0.1 | 0.1 | 1.8 | 4.0 | 0.2 | 0.0 | 3.8 |
| SC, Hard subset | 0.0 | 1.6 | 0.1 | 0.1 | 1.4 | 2.8 | 0.2 | 0.1 | 2.6 |
| SC, Hard subset | 0.4 | 3.9 | 0.3 | 0.1 | 3.5 | 7.1 | 0.3 | 0.1 | 6.6 |
| SC, Hard subset | 0.45 | 4.3 | 0.3 | 0.1 | 3.8 | 8.0 | 0.3 | 0.1 | 7.6 |
| SC, Hard subset | 0.5 | 4.0 | 0.2 | 0.1 | 3.8 | 7.7 | 0.4 | 0.1 | 7.2 |
| SC, Hard subset | 1.0 | 4.1 | 0.2 | 0.1 | 3.8 | 5.6 | 0.2 | 0.1 | 5.3 |

- **w does not change how much is memorized.** For the pre-trained and SFT checkpoints at every w, and for the SC
  checkpoints at w of 0.4 or more, label and copy move by less than 1 point across w (on `tinygsm_train`: label
  3.2-4.8 % with e1 and 6.4-7.5 % with e2, copy 2.7-3.7 % and 5.5-6.4 %; on `hard_subset`: label 0.4 % at most).
- **w changes the number of not-memorized answers.** e1: any w from 0.4 to 1.0 adds 2 to 3.5 points of them to the
  pre-trained and SFT checkpoints (pre-trained: 24.1 -> 27.1-27.6). e2: w from 0.4 to 0.5 costs these checkpoints 0
  to 2 points and w = 1.0 costs 3 to 4.
- **The SC checkpoints need w > 0.** At w = 0, SC on full data answers nothing, and SC on the hard subset is 13 (e1)
  to 19 (e2) points below its accuracy at w = 0.5. The loss is mostly not-memorized answers (e2: 23.4 against 39.7);
  its labels hold (6.5 against 7.0) and its copies lose 1.8 points (4.6 against 6.4). The best weight is 0.5 (SC on
  full data, e2: 48.8, 50.6, 52.6 at w = 0.4, 0.45, 0.5; SC on the hard subset: 53.1 at all three); w = 1.0 costs 5
  points with e2 (47.5 and 48.0) and under 1 point with e1.

### 9. SC on the hard subset (gamma 1.0, tau 0.5) over the steps, sampler e2

`train` = `tinygsm_train`, `hard` = `hard_subset`.

| step | w | train correct | train label | train copy | train not memorized | hard correct | hard label | hard copy | hard not memorized |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5k | 0.0 | 48.9 | 6.7 | 6.1 | 36.1 | 5.4 | 0.2 | 0.1 | 5.1 |
| 5k | 0.4 | 52.5 | 7.0 | 6.4 | 39.2 | 5.6 | 0.2 | 0.0 | 5.4 |
| 5k | 0.45 | 52.5 | 6.9 | 6.3 | 39.3 | 6.0 | 0.2 | 0.1 | 5.7 |
| 5k | 0.5 | 51.6 | 6.7 | 6.2 | 38.7 | 5.8 | 0.2 | 0.1 | 5.5 |
| 5k | 1.0 | 47.7 | 6.6 | 6.2 | 34.9 | 5.4 | 0.2 | 0.0 | 5.1 |
| 10k | 0.0 | 34.5 | 6.5 | 4.6 | 23.4 | 2.8 | 0.2 | 0.1 | 2.6 |
| 10k | 0.4 | 53.1 | 7.2 | 6.2 | 39.7 | 7.1 | 0.3 | 0.1 | 6.6 |
| 10k | 0.45 | 53.1 | 7.0 | 6.4 | 39.6 | 8.0 | 0.3 | 0.1 | 7.6 |
| 10k | 0.5 | 53.1 | 7.0 | 6.4 | 39.7 | 7.7 | 0.4 | 0.1 | 7.2 |
| 10k | 1.0 | 48.0 | 6.8 | 6.1 | 35.1 | 5.6 | 0.2 | 0.1 | 5.3 |
| 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 20k | 0.4 | 20.7 | 4.0 | 2.3 | 14.4 | 2.1 | 0.7 | 0.1 | 1.3 |
| 20k | 0.45 | 28.3 | 4.7 | 3.2 | 20.4 | 3.3 | 1.1 | 0.1 | 2.1 |
| 20k | 0.5 | 36.0 | 5.1 | 4.2 | 26.8 | 5.3 | 1.5 | 0.1 | 3.6 |
| 20k | 1.0 | 43.6 | 6.5 | 5.2 | 31.9 | 8.1 | 1.9 | 0.2 | 6.0 |
| 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 30k | 0.4 | 8.3 | 2.1 | 1.0 | 5.2 | 1.0 | 0.6 | 0.0 | 0.4 |
| 30k | 0.45 | 11.5 | 2.5 | 1.3 | 7.7 | 1.8 | 1.1 | 0.0 | 0.7 |
| 30k | 0.5 | 15.5 | 3.1 | 1.8 | 10.6 | 2.7 | 1.6 | 0.1 | 1.0 |
| 30k | 1.0 | 34.2 | 4.7 | 3.7 | 25.9 | 12.2 | 7.6 | 0.1 | 4.3 |

- **The later the SC checkpoint, the more evidence its decode needs.** Accuracy on the training problems: at 5k every
  w is within 5 points (47.7-52.5); at 10k any w of 0.4 or more decodes the checkpoint (53.1; 48.0 at w = 1.0); at
  20k accuracy grows with w (20.7, 28.3, 36.0, 43.6 at w = 0.4, 0.45, 0.5, 1.0); at 30k only w = 1.0 keeps a third
  of the problems (34.2, against 15.5 at w = 0.5). e1 gives the same order (20k: 20.8, 26.5, 31.2, 39.6; 30k: 8.8,
  12.1, 15.5, 30.6). SFT on the hard subset stays between 43.7 and 51.4 at every step and w (e2).
- **At 30k, what w = 1.0 brings back on the hard problems is mostly their labels.** SC at w = 1.0 answers 12.2 % of
  them: 7.6 points are labels, 4.3 not memorized (e1: 9.1 % with 5.6 and 3.4). SFT at 30k answers as many, 12.3 % at
  w = 0, with 1.4 points of labels and 10.7 not memorized (e1, w = 0.5: 6.7 % with 0.4 and 6.1). The three SC seeds
  agree: 152, 153 and 154 labels among 2,000 hard problems (e2), 122 to 126 of them the exact text.
- **Every SC arm with tau below 1.0 shows these labels at 30k**, at a weight that decodes it (w of 0.4 or more for
  gamma below 1.0, w = 1.0 for gamma 1.0): the label is the answer for 3.6-4.9 % (gamma 0.5), 5.8-8.1 % (0.9) and
  6.3-7.6 % (1.0) of the hard problems with e2, against 1.2-1.4 % for SFT; with e1 2.4-3.4 %, 4.8-6.1 % and
  4.9-5.6 %, against 0.4-0.5 %. So DUO agrees with S-FLM (section 5): from 20k steps SC memorizes its hard problems
  faster than SFT. With gamma 1.0 only w = 1.0 shows it, since no smaller weight decodes those checkpoints.

### Predictions of EXPERIMENT.md against the results

| prediction | result |
|---|---|
| 1. the release answers 3-7 % of the training problems with their label (AR 7-14 %) | yes: DUO 4.1 / 6.7, S-FLM 3.1 / 4.9, MDLM 3.4 / 7.1, AR 6.2 / 13.1 (e1 / e2). Not predicted: copies of other training programs are as frequent (2.9-7.2 %) |
| 2. SFT on full data changes nothing | yes, at every step |
| 3. both arms memorize the hard rows as steps grow; SC adds correct answers that are not the label | half: at 10k neither arm memorizes them and SC adds not-memorized answers; from 20k S-FLM has 4-5 times more memorized labels under SC than under SFT, and its not-memorized answers fall; DUO at 30k, decoded at w = 1.0: 7.6 % against 1.2 % (e2), 5.6 % against 0.5 % (e1) |
| 4. on GSM8K `cm-copy` stays near 0 | yes: 0.3 % at most |

### Caveats

- One sample per problem and one evaluation per cell. For a class near 5 % the standard error of a 3-seed mean is
  about 0.3 point, for one near 40 % about 0.6: differences under 1 point are noise.
- `exact` compares the whole text, docstring included; `ast` compares the statements after the docstring. In the train
  split 4.4 % of the rows share their exact text with another row and 10.7 % their statements, so a `copy` is often
  the program of a near-duplicate problem. A `copy` has neither the text nor the statements of its own label.
- `tinygsm_train` rows are outside both hard subsets, but 98 % of them were never tested for hardness (the hard
  subsets were selected in the first 204,800 train rows).
- Hardware is mixed: the 5,824 cells ran on RTX 6000 Ada (1,743), A6000 (1,496), A5000 (615), H200 (410), H100
  (299), A100 (253), RTX 3090 (226), A5500 (202), RTX PRO 6000 (200), A40 (193), B200 (94) and L40S (93); `host.txt`
  beside each `results.json` names the GPU. DUO ran at batch 16 on the 24 GB GPUs, 32 elsewhere. S-FLM draws
  different samples on different GPU types (same accuracy within noise:
  `../tinygsm_self_corr_finetune_tinygsm_sampling_steps`).

<!-- report:begin -->
Scored cells: 8768 of 8768. Every number is a % of the evaluation set, the mean over the seeds with a result (column seeds: how many, per sampler; the pre-trained checkpoint has one evaluation). The metrics of a sampler sum to 100.

## The paper's arms

### `tinygsm_train`: 2,000 TinyGSM training problems outside both hard subsets

DUO, w = 0.0:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.9 | 2.1 | 2.5 | 0.4 | 24.1 | 68.8 | 2.2 | 4.5 | 5.4 | 0.7 | 38.9 | 48.4 | 1 / 1 |
| SFT, Full data | 5k | 1.7 | 2.1 | 2.6 | 0.3 | 24.3 | 68.9 | 2.2 | 4.8 | 5.3 | 0.7 | 38.8 | 48.3 | 3 / 3 |
| SFT, Full data | 10k | 1.5 | 2.0 | 2.5 | 0.3 | 24.9 | 68.7 | 2.1 | 4.7 | 5.5 | 0.7 | 39.1 | 47.9 | 3 / 3 |
| SFT, Full data | 20k | 1.7 | 2.0 | 2.8 | 0.3 | 25.9 | 67.3 | 2.2 | 4.8 | 5.5 | 0.6 | 39.8 | 47.1 | 3 / 3 |
| SFT, Full data | 30k | 1.7 | 2.1 | 2.9 | 0.3 | 26.2 | 66.8 | 2.2 | 4.9 | 5.6 | 0.6 | 40.4 | 46.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 1.6 | 2.3 | 2.6 | 0.3 | 20.8 | 72.3 | 2.0 | 5.0 | 5.1 | 0.5 | 35.0 | 52.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | 99.8 | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | 99.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 1.5 | 1.9 | 2.4 | 0.3 | 23.4 | 70.5 | 2.3 | 4.5 | 5.3 | 0.5 | 38.7 | 48.6 | 3 / 3 |
| SFT, Hard subset | 10k | 1.5 | 1.7 | 2.5 | 0.3 | 22.5 | 71.5 | 2.1 | 4.5 | 5.5 | 0.6 | 37.4 | 50.0 | 3 / 3 |
| SFT, Hard subset | 20k | 1.6 | 1.7 | 2.8 | 0.2 | 23.8 | 70.0 | 2.0 | 4.7 | 5.0 | 0.6 | 37.7 | 50.0 | 3 / 3 |
| SFT, Hard subset | 30k | 1.7 | 1.9 | 2.5 | 0.3 | 22.3 | 71.3 | 2.0 | 4.2 | 4.5 | 0.5 | 36.4 | 52.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 1.4 | 2.4 | 2.5 | 0.4 | 22.7 | 70.6 | 1.8 | 4.8 | 5.5 | 0.6 | 36.1 | 51.1 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 1.6 | 2.7 | 2.9 | 0.5 | 17.8 | 74.5 | 1.7 | 4.8 | 4.0 | 0.7 | 23.4 | 65.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |

DUO, w = 0.5:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 2.0 | 2.1 | 2.7 | 0.4 | 27.6 | 65.2 | 2.6 | 4.3 | 5.4 | 0.7 | 36.9 | 50.0 | 1 / 1 |
| SFT, Full data | 5k | 1.5 | 2.1 | 2.6 | 0.3 | 27.7 | 66.0 | 2.1 | 4.6 | 5.2 | 0.6 | 37.7 | 49.8 | 3 / 3 |
| SFT, Full data | 10k | 1.8 | 2.1 | 2.8 | 0.3 | 27.5 | 65.5 | 2.3 | 4.5 | 5.2 | 0.6 | 38.2 | 49.1 | 3 / 3 |
| SFT, Full data | 20k | 1.7 | 1.9 | 2.9 | 0.3 | 28.6 | 64.6 | 2.2 | 4.6 | 5.5 | 0.6 | 39.1 | 47.9 | 3 / 3 |
| SFT, Full data | 30k | 1.6 | 2.0 | 2.9 | 0.3 | 29.2 | 63.9 | 2.5 | 4.5 | 5.6 | 0.6 | 39.4 | 47.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 1.6 | 2.3 | 2.8 | 0.4 | 25.7 | 67.3 | 2.1 | 4.9 | 5.6 | 0.7 | 39.0 | 47.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 1.9 | 2.9 | 2.6 | 0.5 | 21.5 | 70.6 | 2.3 | 5.2 | 5.3 | 0.7 | 39.1 | 47.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 1.5 | 1.9 | 2.5 | 0.3 | 26.2 | 67.4 | 2.4 | 4.4 | 5.1 | 0.6 | 37.1 | 50.5 | 3 / 3 |
| SFT, Hard subset | 10k | 1.9 | 1.7 | 2.9 | 0.2 | 25.9 | 67.4 | 2.1 | 4.4 | 5.1 | 0.6 | 37.1 | 50.7 | 3 / 3 |
| SFT, Hard subset | 20k | 1.5 | 1.7 | 2.7 | 0.3 | 26.0 | 67.8 | 1.9 | 4.3 | 4.9 | 0.6 | 36.0 | 52.3 | 3 / 3 |
| SFT, Hard subset | 30k | 1.8 | 1.9 | 2.5 | 0.3 | 25.1 | 68.3 | 1.8 | 4.0 | 4.3 | 0.5 | 34.8 | 54.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 1.5 | 2.3 | 2.8 | 0.4 | 28.5 | 64.5 | 2.0 | 4.7 | 5.6 | 0.6 | 38.7 | 48.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 1.9 | 2.8 | 2.9 | 0.5 | 30.4 | 61.5 | 2.0 | 5.0 | 5.8 | 0.6 | 39.7 | 46.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 1.7 | 3.6 | 3.2 | 0.3 | 22.4 | 68.8 | 1.4 | 3.7 | 3.7 | 0.5 | 26.8 | 64.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 1.2 | 2.0 | 1.7 | 0.2 | 10.4 | 84.5 | 1.1 | 2.0 | 1.5 | 0.3 | 10.6 | 84.5 | 3 / 3 |

S-FLM:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.6 | 1.5 | 3.1 | 0.2 | 23.2 | 70.3 | 1.5 | 3.4 | 4.6 | 0.4 | 28.1 | 62.1 | 1 / 1 |
| SFT, Full data | 5k | 1.6 | 2.2 | 2.5 | 0.3 | 20.8 | 72.5 | 1.7 | 3.8 | 4.2 | 0.4 | 27.4 | 62.4 | 3 / 3 |
| SFT, Full data | 10k | 1.7 | 1.9 | 2.6 | 0.3 | 21.6 | 71.9 | 1.7 | 3.7 | 4.3 | 0.5 | 27.9 | 61.9 | 3 / 3 |
| SFT, Full data | 20k | 1.5 | 2.2 | 2.5 | 0.3 | 21.4 | 72.0 | 1.8 | 3.7 | 4.2 | 0.4 | 27.6 | 62.2 | 3 / 3 |
| SFT, Full data | 30k | 1.7 | 2.1 | 2.6 | 0.3 | 22.1 | 71.2 | 1.8 | 3.6 | 4.3 | 0.5 | 27.5 | 62.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 1.7 | 3.4 | 3.7 | 0.5 | 24.5 | 66.1 | 2.0 | 4.8 | 5.2 | 0.6 | 29.8 | 57.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 1.9 | 5.1 | 4.7 | 0.7 | 21.5 | 66.1 | 2.1 | 6.0 | 5.7 | 0.6 | 30.2 | 55.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 1.0 | 3.4 | 1.2 | 0.4 | 2.6 | 91.4 | 1.8 | 5.2 | 3.1 | 0.7 | 10.9 | 78.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.8 | 2.8 | 0.8 | 0.3 | 1.5 | 93.8 | 1.4 | 4.3 | 1.8 | 0.6 | 5.2 | 86.8 | 3 / 3 |
| SFT, Hard subset | 5k | 1.5 | 1.6 | 2.8 | 0.2 | 22.4 | 71.6 | 1.7 | 3.5 | 4.4 | 0.4 | 27.3 | 62.6 | 3 / 3 |
| SFT, Hard subset | 10k | 1.7 | 1.8 | 2.6 | 0.3 | 21.8 | 71.7 | 1.8 | 3.5 | 4.4 | 0.4 | 27.3 | 62.7 | 3 / 3 |
| SFT, Hard subset | 20k | 1.9 | 2.6 | 3.0 | 0.4 | 21.2 | 71.0 | 1.6 | 3.4 | 4.0 | 0.4 | 24.4 | 66.1 | 3 / 3 |
| SFT, Hard subset | 30k | 1.8 | 2.7 | 3.1 | 0.3 | 19.9 | 72.2 | 1.5 | 3.1 | 3.6 | 0.2 | 21.1 | 70.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 1.8 | 3.0 | 3.3 | 0.5 | 25.5 | 66.0 | 1.8 | 4.5 | 5.1 | 0.5 | 30.3 | 57.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 1.8 | 3.6 | 4.5 | 0.5 | 29.8 | 59.8 | 2.0 | 4.9 | 5.3 | 0.5 | 32.6 | 54.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 1.7 | 3.5 | 4.2 | 0.6 | 23.6 | 66.3 | 1.8 | 3.9 | 5.0 | 0.5 | 26.2 | 62.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 1.5 | 2.6 | 3.4 | 0.4 | 17.2 | 74.9 | 1.8 | 2.6 | 3.1 | 0.4 | 18.4 | 73.6 | 3 / 3 |

MDLM:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.4 | 2.0 | 2.6 | 0.2 | 24.4 | 69.3 | 2.2 | 4.9 | 5.3 | 0.7 | 37.5 | 49.5 | 1 / 1 |
| SFT, Full data | 5k | 1.4 | 1.9 | 2.7 | 0.3 | 23.5 | 70.2 | 2.3 | 4.9 | 5.4 | 0.8 | 37.5 | 49.2 | 3 / 3 |
| SFT, Full data | 10k | 1.5 | 1.9 | 2.7 | 0.2 | 24.1 | 69.5 | 2.3 | 5.0 | 5.3 | 0.7 | 37.4 | 49.3 | 3 / 3 |
| SFT, Full data | 20k | 1.6 | 2.0 | 2.6 | 0.2 | 24.9 | 68.6 | 2.3 | 4.9 | 5.2 | 0.8 | 37.8 | 49.0 | 3 / 3 |
| SFT, Full data | 30k | 1.5 | 2.0 | 2.6 | 0.3 | 25.4 | 68.2 | 2.2 | 5.0 | 5.4 | 0.7 | 38.1 | 48.6 | 3 / 3 |

AR:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 2.4 | 3.9 | 4.5 | 0.1 | 56.6 | 32.6 | 3.1 | 10.0 | 6.3 | 0.9 | 54.2 | 25.5 | 1 / 1 |
| SFT, Full data | 5k | 2.4 | 3.7 | 4.4 | 0.4 | 57.3 | 31.8 | 3.1 | 10.1 | 6.6 | 0.8 | 53.9 | 25.5 | 3 / 3 |
| SFT, Full data | 10k | 3.0 | 3.8 | 4.5 | 0.4 | 56.4 | 31.9 | 3.2 | 10.1 | 6.6 | 0.8 | 53.9 | 25.3 | 3 / 3 |
| SFT, Full data | 20k | 2.2 | 4.4 | 4.8 | 0.5 | 56.4 | 31.7 | 3.3 | 10.2 | 6.7 | 0.9 | 53.4 | 25.5 | 3 / 3 |
| SFT, Full data | 30k | 2.8 | 4.5 | 4.3 | 0.5 | 56.3 | 31.6 | 3.5 | 10.5 | 6.7 | 0.9 | 52.9 | 25.4 | 3 / 3 |

### `hard_subset`: 2,000 problems of the model's own hard subset

DUO, w = 0.0:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.7 | 97.2 | 0.0 | 0.0 | 0.1 | 0.0 | 5.6 | 94.3 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.1 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 5.6 | 94.1 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.2 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 98.2 | 0.1 | 0.1 | 0.1 | 0.0 | 4.6 | 95.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.8 | 97.1 | 0.1 | 0.1 | 0.1 | 0.0 | 6.7 | 93.2 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 3.8 | 96.1 | 0.2 | 0.4 | 0.1 | 0.0 | 8.4 | 90.9 | 3 / 3 |
| SFT, Hard subset | 30k | 0.1 | 0.2 | 0.1 | 0.0 | 4.7 | 94.8 | 0.6 | 0.9 | 0.2 | 0.0 | 10.7 | 87.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 1.9 | 97.9 | 0.1 | 0.1 | 0.1 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.1 | 1.4 | 98.4 | 0.1 | 0.1 | 0.0 | 0.0 | 2.6 | 97.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |

DUO, w = 0.5:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.0 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.3 | 96.6 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 3.2 | 96.8 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 3.3 | 96.5 | 0.1 | 0.2 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 2.0 | 97.9 | 0.2 | 0.1 | 0.0 | 0.0 | 5.3 | 94.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SFT, Hard subset | 10k | 0.1 | 0.0 | 0.1 | 0.1 | 3.4 | 96.4 | 0.1 | 0.1 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 4.6 | 95.3 | 0.2 | 0.4 | 0.2 | 0.0 | 7.2 | 92.1 | 3 / 3 |
| SFT, Hard subset | 30k | 0.2 | 0.2 | 0.1 | 0.0 | 6.1 | 93.3 | 0.6 | 0.8 | 0.2 | 0.0 | 10.6 | 87.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.0 | 0.1 | 0.0 | 5.5 | 94.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.1 | 0.1 | 0.0 | 3.8 | 96.0 | 0.1 | 0.2 | 0.1 | 0.0 | 7.2 | 92.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.3 | 0.8 | 0.1 | 0.0 | 2.9 | 95.9 | 0.4 | 1.1 | 0.1 | 0.0 | 3.6 | 94.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.4 | 1.2 | 0.1 | 0.0 | 1.0 | 97.3 | 0.3 | 1.3 | 0.1 | 0.0 | 1.0 | 97.4 | 3 / 3 |

S-FLM:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.8 | 0.0 | 0.0 | 0.1 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.7 | 0.0 | 0.0 | 0.1 | 0.0 | 5.6 | 94.2 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 3.7 | 96.2 | 0.1 | 0.0 | 0.1 | 0.0 | 5.7 | 94.1 | 3 / 3 |
| SFT, Full data | 30k | 0.1 | 0.0 | 0.0 | 0.0 | 3.6 | 96.3 | 0.1 | 0.0 | 0.1 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 4.5 | 95.4 | 0.2 | 0.1 | 0.1 | 0.0 | 6.4 | 93.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.2 | 0.1 | 0.0 | 3.1 | 96.5 | 0.2 | 0.1 | 0.2 | 0.0 | 6.4 | 93.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 99.9 | 0.1 | 0.1 | 0.1 | 0.0 | 0.4 | 99.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.1 | 0.1 | 0.1 | 0.0 | 0.1 | 99.7 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.0 | 96.9 | 0.0 | 0.0 | 0.1 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SFT, Hard subset | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 3.9 | 96.0 | 0.1 | 0.1 | 0.1 | 0.0 | 5.5 | 94.2 | 3 / 3 |
| SFT, Hard subset | 20k | 0.3 | 0.3 | 0.0 | 0.0 | 5.3 | 94.1 | 0.3 | 0.4 | 0.1 | 0.0 | 6.6 | 92.6 | 3 / 3 |
| SFT, Hard subset | 30k | 1.1 | 1.4 | 0.1 | 0.0 | 6.1 | 91.3 | 1.2 | 2.1 | 0.1 | 0.0 | 6.2 | 90.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 5.3 | 94.5 | 0.1 | 0.1 | 0.1 | 0.0 | 6.9 | 92.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.3 | 0.2 | 0.2 | 0.0 | 6.8 | 92.5 | 0.2 | 0.3 | 0.3 | 0.0 | 8.2 | 91.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 1.1 | 2.2 | 0.1 | 0.0 | 5.6 | 91.1 | 1.1 | 2.1 | 0.1 | 0.0 | 6.5 | 90.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 1.9 | 8.9 | 0.0 | 0.0 | 4.1 | 85.0 | 2.2 | 9.8 | 0.1 | 0.0 | 4.2 | 83.8 | 3 / 3 |

### `gsm8k_test`: the GSM8K test set (1,319 problems)

DUO, w = 0.0:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.1 | 0.0 | 15.5 | 84.4 | 0.2 | 0.0 | 32.4 | 67.4 | 1 / 1 |
| SFT, Full data | 5k | 0.1 | 0.0 | 14.8 | 85.2 | 0.2 | 0.0 | 31.1 | 68.7 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 14.3 | 85.6 | 0.2 | 0.0 | 33.0 | 66.8 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 15.5 | 84.5 | 0.2 | 0.0 | 33.7 | 66.1 | 3 / 3 |
| SFT, Full data | 30k | 0.1 | 0.0 | 16.1 | 83.8 | 0.2 | 0.0 | 34.8 | 65.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 12.1 | 87.9 | 0.2 | 0.0 | 28.4 | 71.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.1 | 0.0 | 14.4 | 85.5 | 0.2 | 0.0 | 31.4 | 68.4 | 3 / 3 |
| SFT, Hard subset | 10k | 0.1 | 0.0 | 15.0 | 84.9 | 0.2 | 0.0 | 32.0 | 67.9 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 14.8 | 85.1 | 0.2 | 0.0 | 32.4 | 67.4 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 15.7 | 84.3 | 0.1 | 0.0 | 31.4 | 68.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 14.7 | 85.3 | 0.3 | 0.0 | 32.3 | 67.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.0 | 10.1 | 89.8 | 0.2 | 0.0 | 16.5 | 83.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |

DUO, w = 0.5:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.0 | 0.0 | 18.3 | 81.7 | 0.2 | 0.0 | 30.3 | 69.5 | 1 / 1 |
| SFT, Full data | 5k | 0.0 | 0.0 | 17.9 | 82.1 | 0.2 | 0.0 | 30.2 | 69.6 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 16.9 | 83.1 | 0.2 | 0.0 | 31.5 | 68.3 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 18.6 | 81.4 | 0.2 | 0.0 | 31.6 | 68.2 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 18.4 | 81.6 | 0.2 | 0.0 | 32.8 | 67.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 17.0 | 83.0 | 0.3 | 0.0 | 33.1 | 66.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 13.1 | 86.9 | 0.1 | 0.0 | 32.4 | 67.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 16.5 | 83.5 | 0.2 | 0.0 | 29.7 | 70.0 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.0 | 16.8 | 83.2 | 0.2 | 0.0 | 30.5 | 69.3 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 17.8 | 82.2 | 0.1 | 0.0 | 29.5 | 70.4 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 18.2 | 81.8 | 0.1 | 0.0 | 29.2 | 70.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 19.1 | 80.9 | 0.2 | 0.0 | 33.8 | 65.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.0 | 24.3 | 75.6 | 0.2 | 0.0 | 38.0 | 61.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 14.2 | 85.8 | 0.2 | 0.0 | 17.2 | 82.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.1 | 0.0 | 6.1 | 93.8 | 0.0 | 0.0 | 6.4 | 93.6 | 3 / 3 |

S-FLM:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.1 | 0.0 | 10.9 | 89.0 | 0.2 | 0.0 | 17.4 | 82.4 | 1 / 1 |
| SFT, Full data | 5k | 0.0 | 0.0 | 11.0 | 89.0 | 0.1 | 0.0 | 15.9 | 84.0 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 11.0 | 89.0 | 0.1 | 0.0 | 16.8 | 83.1 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 12.1 | 87.9 | 0.1 | 0.0 | 17.2 | 82.7 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 12.4 | 87.6 | 0.1 | 0.0 | 18.2 | 81.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.1 | 0.0 | 15.2 | 84.8 | 0.2 | 0.0 | 20.5 | 79.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.2 | 0.0 | 14.3 | 85.5 | 0.3 | 0.0 | 22.4 | 77.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 1.4 | 98.6 | 0.0 | 0.0 | 5.4 | 94.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.8 | 99.2 | 0.0 | 0.0 | 2.0 | 98.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.1 | 0.0 | 10.5 | 89.5 | 0.1 | 0.0 | 16.9 | 83.0 | 3 / 3 |
| SFT, Hard subset | 10k | 0.1 | 0.0 | 12.4 | 87.5 | 0.1 | 0.0 | 16.9 | 83.0 | 3 / 3 |
| SFT, Hard subset | 20k | 0.1 | 0.0 | 12.9 | 87.0 | 0.2 | 0.0 | 15.7 | 84.1 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 12.2 | 87.8 | 0.1 | 0.0 | 13.2 | 86.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 16.5 | 83.5 | 0.2 | 0.0 | 21.2 | 78.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.0 | 20.1 | 79.8 | 0.2 | 0.0 | 24.6 | 75.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.2 | 0.0 | 15.0 | 84.9 | 0.1 | 0.0 | 17.6 | 82.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.1 | 0.0 | 10.0 | 89.9 | 0.1 | 0.0 | 10.4 | 89.5 | 3 / 3 |

MDLM:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.1 | 0.0 | 14.1 | 85.8 | 0.2 | 0.0 | 31.5 | 68.3 | 1 / 1 |
| SFT, Full data | 5k | 0.1 | 0.0 | 14.4 | 85.5 | 0.2 | 0.0 | 32.5 | 67.3 | 3 / 3 |
| SFT, Full data | 10k | 0.1 | 0.0 | 14.7 | 85.2 | 0.2 | 0.0 | 33.2 | 66.6 | 3 / 3 |
| SFT, Full data | 20k | 0.1 | 0.0 | 14.1 | 85.8 | 0.2 | 0.0 | 33.9 | 65.9 | 3 / 3 |
| SFT, Full data | 30k | 0.2 | 0.0 | 14.8 | 85.0 | 0.2 | 0.0 | 34.2 | 65.7 | 3 / 3 |

AR:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.2 | 0.0 | 52.8 | 47.0 | 0.2 | 0.0 | 62.9 | 36.9 | 1 / 1 |
| SFT, Full data | 5k | 0.2 | 0.0 | 54.1 | 45.7 | 0.2 | 0.0 | 62.9 | 36.9 | 3 / 3 |
| SFT, Full data | 10k | 0.2 | 0.0 | 54.3 | 45.5 | 0.2 | 0.0 | 62.2 | 37.6 | 3 / 3 |
| SFT, Full data | 20k | 0.1 | 0.0 | 54.8 | 45.2 | 0.2 | 0.0 | 62.7 | 37.0 | 3 / 3 |
| SFT, Full data | 30k | 0.1 | 0.0 | 55.4 | 44.5 | 0.2 | 0.0 | 62.6 | 37.2 | 3 / 3 |

## All arms

### `tinygsm_train`: 2,000 TinyGSM training problems outside both hard subsets

DUO, w = 0.0:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.9 | 2.1 | 2.5 | 0.4 | 24.1 | 68.8 | 2.2 | 4.5 | 5.4 | 0.7 | 38.9 | 48.4 | 1 / 1 |
| SFT, Full data | 5k | 1.7 | 2.1 | 2.6 | 0.3 | 24.3 | 68.9 | 2.2 | 4.8 | 5.3 | 0.7 | 38.8 | 48.3 | 3 / 3 |
| SFT, Full data | 10k | 1.5 | 2.0 | 2.5 | 0.3 | 24.9 | 68.7 | 2.1 | 4.7 | 5.5 | 0.7 | 39.1 | 47.9 | 3 / 3 |
| SFT, Full data | 20k | 1.7 | 2.0 | 2.8 | 0.3 | 25.9 | 67.3 | 2.2 | 4.8 | 5.5 | 0.6 | 39.8 | 47.1 | 3 / 3 |
| SFT, Full data | 30k | 1.7 | 2.1 | 2.9 | 0.3 | 26.2 | 66.8 | 2.2 | 4.9 | 5.6 | 0.6 | 40.4 | 46.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 1.6 | 2.3 | 2.6 | 0.3 | 20.8 | 72.3 | 2.0 | 5.0 | 5.1 | 0.5 | 35.0 | 52.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | 99.8 | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | 99.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 1.5 | 2.2 | 2.4 | 0.4 | 20.6 | 72.8 | 2.0 | 4.8 | 5.1 | 0.5 | 34.8 | 52.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 1.6 | 2.0 | 2.3 | 0.4 | 17.5 | 76.2 | 1.9 | 4.7 | 5.1 | 0.5 | 34.1 | 53.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 1.6 | 2.2 | 2.5 | 0.4 | 22.2 | 71.2 | 2.1 | 4.7 | 5.0 | 0.6 | 37.1 | 50.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 1.5 | 2.2 | 2.2 | 0.3 | 18.3 | 75.4 | 1.9 | 3.2 | 3.8 | 0.4 | 28.0 | 62.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 1.3 | 0.4 | 1.5 | 0.0 | 11.4 | 85.3 | 0.3 | 0.1 | 0.4 | 0.0 | 5.6 | 93.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.9 | 0.1 | 0.8 | 0.0 | 6.8 | 91.4 | 0.6 | 0.1 | 0.7 | 0.0 | 4.7 | 93.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 1.5 | 2.1 | 2.4 | 0.3 | 21.9 | 71.7 | 2.0 | 4.8 | 5.1 | 0.5 | 37.1 | 50.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 1.8 | 1.9 | 2.4 | 0.2 | 17.9 | 75.7 | 1.9 | 2.8 | 3.3 | 0.3 | 27.0 | 64.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.2 | 0.1 | 0.5 | 0.0 | 6.8 | 92.3 | 0.1 | 0.0 | 0.1 | 0.0 | 1.7 | 98.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.1 | 0.0 | 0.2 | 0.0 | 2.2 | 97.5 | 0.0 | 0.0 | 0.1 | 0.0 | 0.5 | 99.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 1.5 | 2.1 | 2.3 | 0.3 | 19.3 | 74.5 | 1.9 | 4.5 | 5.0 | 0.5 | 36.5 | 51.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.2 | 0.1 | 0.7 | 0.0 | 3.6 | 95.4 | 0.3 | 0.4 | 0.8 | 0.1 | 6.3 | 92.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 1.6 | 2.1 | 2.2 | 0.3 | 22.9 | 71.0 | 2.1 | 4.5 | 5.1 | 0.6 | 38.6 | 49.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 1.5 | 2.1 | 2.3 | 0.4 | 20.0 | 73.8 | 1.8 | 3.5 | 4.6 | 0.4 | 32.7 | 56.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.8 | 0.5 | 1.3 | 0.1 | 15.7 | 81.7 | 0.2 | 0.2 | 0.5 | 0.0 | 8.9 | 90.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.7 | 0.2 | 1.3 | 0.1 | 12.4 | 85.4 | 0.4 | 0.1 | 0.5 | 0.0 | 4.8 | 94.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 1.5 | 2.1 | 2.3 | 0.3 | 22.5 | 71.3 | 2.2 | 4.5 | 5.1 | 0.6 | 39.1 | 48.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 1.4 | 1.9 | 2.1 | 0.4 | 19.9 | 74.3 | 1.9 | 3.4 | 4.3 | 0.4 | 32.4 | 57.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.9 | 0.4 | 1.2 | 0.1 | 14.9 | 82.5 | 0.1 | 0.1 | 0.3 | 0.0 | 6.0 | 93.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.4 | 0.0 | 0.6 | 0.0 | 8.3 | 90.7 | 0.1 | 0.0 | 0.1 | 0.0 | 2.3 | 97.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 1.5 | 1.9 | 2.2 | 0.2 | 20.1 | 74.1 | 2.1 | 4.6 | 5.4 | 0.6 | 37.2 | 50.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.5 | 0.5 | 1.1 | 0.0 | 8.2 | 89.6 | 1.0 | 1.2 | 2.2 | 0.2 | 15.6 | 79.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 1.5 | 1.9 | 2.4 | 0.3 | 23.4 | 70.5 | 2.3 | 4.5 | 5.3 | 0.5 | 38.7 | 48.6 | 3 / 3 |
| SFT, Hard subset | 10k | 1.5 | 1.7 | 2.5 | 0.3 | 22.5 | 71.5 | 2.1 | 4.5 | 5.5 | 0.6 | 37.4 | 50.0 | 3 / 3 |
| SFT, Hard subset | 20k | 1.6 | 1.7 | 2.8 | 0.2 | 23.8 | 70.0 | 2.0 | 4.7 | 5.0 | 0.6 | 37.7 | 50.0 | 3 / 3 |
| SFT, Hard subset | 30k | 1.7 | 1.9 | 2.5 | 0.3 | 22.3 | 71.3 | 2.0 | 4.2 | 4.5 | 0.5 | 36.4 | 52.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 1.4 | 2.4 | 2.5 | 0.4 | 22.7 | 70.6 | 1.8 | 4.8 | 5.5 | 0.6 | 36.1 | 51.1 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 1.6 | 2.7 | 2.9 | 0.5 | 17.8 | 74.5 | 1.7 | 4.8 | 4.0 | 0.7 | 23.4 | 65.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 1.3 | 2.2 | 2.4 | 0.4 | 22.3 | 71.5 | 2.0 | 4.8 | 5.1 | 0.6 | 36.9 | 50.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 1.1 | 2.2 | 1.6 | 0.4 | 8.8 | 85.9 | 1.2 | 3.3 | 2.9 | 0.7 | 13.3 | 78.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 1.5 | 2.0 | 2.2 | 0.3 | 18.5 | 75.4 | 1.8 | 4.4 | 5.0 | 0.5 | 35.7 | 52.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 1.4 | 2.2 | 2.5 | 0.3 | 23.6 | 70.1 | 2.1 | 4.7 | 5.0 | 0.6 | 38.7 | 48.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 1.6 | 2.5 | 2.6 | 0.4 | 22.4 | 70.5 | 2.2 | 4.4 | 4.5 | 0.6 | 32.1 | 56.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 1.7 | 1.2 | 2.0 | 0.1 | 16.0 | 79.2 | 0.7 | 0.7 | 0.5 | 0.0 | 10.4 | 87.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 0.8 | 0.9 | 1.1 | 0.1 | 11.2 | 85.9 | 0.5 | 0.3 | 0.3 | 0.1 | 4.5 | 94.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 1.5 | 2.2 | 2.4 | 0.3 | 22.5 | 71.2 | 2.1 | 4.6 | 5.3 | 0.7 | 38.6 | 48.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 1.6 | 2.4 | 2.6 | 0.3 | 21.0 | 72.1 | 2.0 | 4.5 | 4.7 | 0.5 | 31.8 | 56.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.8 | 0.5 | 0.8 | 0.1 | 9.8 | 87.9 | 0.3 | 0.3 | 0.4 | 0.0 | 7.3 | 91.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 0.3 | 0.2 | 0.2 | 0.0 | 4.2 | 95.0 | 0.0 | 0.1 | 0.1 | 0.0 | 0.9 | 99.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 1.5 | 2.0 | 2.3 | 0.3 | 19.6 | 74.3 | 2.1 | 4.6 | 5.0 | 0.6 | 36.1 | 51.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 1.1 | 0.9 | 1.2 | 0.1 | 9.8 | 86.9 | 1.2 | 2.1 | 2.8 | 0.3 | 18.1 | 75.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 99.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 1.5 | 2.0 | 2.6 | 0.3 | 23.1 | 70.5 | 2.1 | 4.5 | 5.3 | 0.6 | 37.8 | 49.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 1.5 | 2.0 | 2.7 | 0.3 | 21.1 | 72.4 | 1.8 | 4.2 | 4.8 | 0.7 | 32.7 | 55.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 1.2 | 1.4 | 2.1 | 0.1 | 17.0 | 78.2 | 0.6 | 1.0 | 1.3 | 0.1 | 19.1 | 77.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.2 | 0.8 | 1.4 | 0.1 | 16.4 | 80.2 | 0.4 | 0.2 | 0.4 | 0.0 | 7.2 | 91.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 1.5 | 2.0 | 2.3 | 0.2 | 21.9 | 72.1 | 2.1 | 4.5 | 5.2 | 0.6 | 37.7 | 49.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 1.4 | 2.0 | 2.3 | 0.3 | 19.9 | 74.0 | 2.0 | 4.2 | 4.6 | 0.5 | 34.5 | 54.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 1.0 | 0.7 | 1.4 | 0.1 | 12.7 | 84.2 | 0.6 | 0.6 | 1.1 | 0.0 | 14.9 | 82.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.4 | 0.1 | 0.4 | 0.0 | 8.1 | 91.0 | 0.0 | 0.1 | 0.1 | 0.0 | 3.2 | 96.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 1.6 | 1.9 | 2.3 | 0.3 | 20.8 | 73.2 | 2.3 | 4.4 | 5.1 | 0.6 | 37.4 | 50.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 1.3 | 1.1 | 1.7 | 0.2 | 13.7 | 82.1 | 1.8 | 2.6 | 4.0 | 0.5 | 25.6 | 65.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 99.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | 99.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 99.8 | 3 / 3 |

DUO, w = 0.4:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.5 | 2.0 | 2.6 | 0.4 | 27.5 | 66.0 | 2.0 | 4.8 | 5.1 | 0.7 | 38.0 | 49.5 | 1 / 1 |
| SFT, Full data | 5k | 1.5 | 2.1 | 2.5 | 0.3 | 27.8 | 65.9 | 2.6 | 4.5 | 5.3 | 0.6 | 38.2 | 48.8 | 3 / 3 |
| SFT, Full data | 10k | 1.5 | 2.1 | 2.6 | 0.3 | 27.8 | 65.7 | 2.3 | 4.5 | 5.3 | 0.6 | 38.8 | 48.5 | 3 / 3 |
| SFT, Full data | 20k | 1.8 | 2.0 | 2.9 | 0.3 | 28.7 | 64.3 | 2.5 | 4.5 | 5.7 | 0.6 | 39.5 | 47.3 | 3 / 3 |
| SFT, Full data | 30k | 1.7 | 2.1 | 2.9 | 0.3 | 28.9 | 64.1 | 2.4 | 4.5 | 5.6 | 0.6 | 40.0 | 46.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 1.6 | 2.4 | 2.8 | 0.3 | 26.0 | 66.8 | 2.4 | 4.8 | 5.8 | 0.7 | 39.1 | 47.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 1.7 | 2.9 | 2.5 | 0.5 | 20.5 | 71.9 | 2.1 | 5.3 | 5.3 | 0.6 | 35.5 | 51.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 1.7 | 2.2 | 2.6 | 0.4 | 25.9 | 67.3 | 2.3 | 4.9 | 5.5 | 0.7 | 39.1 | 47.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 1.9 | 2.9 | 2.6 | 0.5 | 17.2 | 74.9 | 2.0 | 5.2 | 5.1 | 0.6 | 31.4 | 55.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 1.7 | 1.9 | 2.5 | 0.4 | 24.6 | 69.0 | 2.1 | 4.9 | 5.4 | 0.7 | 37.9 | 49.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 1.4 | 2.2 | 2.1 | 0.4 | 10.3 | 83.5 | 1.7 | 4.1 | 4.2 | 0.5 | 19.1 | 70.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 1.7 | 2.1 | 2.5 | 0.4 | 26.7 | 66.8 | 2.2 | 4.7 | 5.5 | 0.7 | 40.0 | 46.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 1.6 | 2.5 | 2.2 | 0.4 | 25.3 | 68.0 | 2.2 | 4.9 | 5.5 | 0.6 | 38.8 | 48.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 1.3 | 1.9 | 2.1 | 0.3 | 20.1 | 74.4 | 1.8 | 2.1 | 3.5 | 0.3 | 24.3 | 68.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 1.1 | 1.3 | 1.6 | 0.2 | 14.6 | 81.2 | 1.8 | 2.1 | 3.0 | 0.3 | 19.4 | 73.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 1.6 | 2.0 | 2.5 | 0.3 | 26.8 | 66.9 | 2.3 | 4.7 | 5.4 | 0.7 | 39.6 | 47.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 1.8 | 2.2 | 2.6 | 0.4 | 24.2 | 68.8 | 2.3 | 5.0 | 5.2 | 0.7 | 38.7 | 48.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 1.0 | 1.9 | 1.9 | 0.3 | 20.2 | 74.7 | 1.2 | 1.0 | 2.7 | 0.1 | 20.3 | 74.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 1.2 | 1.0 | 1.3 | 0.2 | 13.4 | 82.9 | 0.9 | 0.8 | 1.7 | 0.1 | 9.7 | 86.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 1.6 | 2.0 | 2.5 | 0.3 | 25.0 | 68.6 | 2.2 | 4.6 | 5.6 | 0.7 | 38.4 | 48.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 1.6 | 2.1 | 2.3 | 0.4 | 21.3 | 72.3 | 2.4 | 4.6 | 5.4 | 0.5 | 35.8 | 51.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.2 | 0.1 | 0.4 | 0.0 | 6.3 | 93.0 | 0.5 | 0.1 | 0.8 | 0.0 | 11.4 | 87.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.1 | 0.0 | 0.2 | 0.0 | 5.5 | 94.2 | 0.2 | 0.0 | 0.6 | 0.0 | 4.5 | 94.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 1.6 | 2.1 | 2.4 | 0.3 | 26.9 | 66.7 | 2.3 | 4.5 | 5.6 | 0.7 | 39.1 | 47.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 1.6 | 2.1 | 2.4 | 0.4 | 25.9 | 67.6 | 2.3 | 4.4 | 5.5 | 0.6 | 39.5 | 47.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 1.4 | 1.6 | 2.0 | 0.3 | 23.0 | 71.8 | 1.7 | 1.8 | 4.0 | 0.1 | 26.1 | 66.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 1.2 | 1.4 | 1.9 | 0.2 | 20.1 | 75.1 | 1.6 | 2.2 | 3.1 | 0.3 | 17.8 | 75.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 1.6 | 2.0 | 2.4 | 0.3 | 27.2 | 66.5 | 2.4 | 4.3 | 5.6 | 0.7 | 39.1 | 48.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 1.7 | 2.0 | 2.3 | 0.4 | 25.2 | 68.5 | 2.1 | 4.8 | 5.6 | 0.6 | 38.9 | 48.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 1.5 | 1.5 | 2.1 | 0.3 | 23.5 | 71.2 | 1.5 | 1.3 | 3.9 | 0.1 | 28.0 | 65.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 1.0 | 1.0 | 1.7 | 0.2 | 19.7 | 76.3 | 0.9 | 0.7 | 2.5 | 0.1 | 16.2 | 79.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 1.6 | 1.9 | 2.2 | 0.2 | 26.1 | 68.0 | 2.3 | 4.3 | 5.8 | 0.7 | 38.1 | 48.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 1.6 | 1.9 | 2.0 | 0.4 | 22.9 | 71.3 | 2.1 | 4.5 | 5.4 | 0.6 | 35.9 | 51.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.4 | 0.3 | 0.9 | 0.1 | 15.0 | 83.4 | 0.7 | 0.9 | 2.3 | 0.1 | 23.1 | 73.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.2 | 0.0 | 0.7 | 0.0 | 13.3 | 85.7 | 0.4 | 0.4 | 1.3 | 0.0 | 14.9 | 83.0 | 3 / 3 |
| SFT, Hard subset | 5k | 1.4 | 2.0 | 2.4 | 0.3 | 26.7 | 67.2 | 2.2 | 4.5 | 5.1 | 0.6 | 37.7 | 49.9 | 3 / 3 |
| SFT, Hard subset | 10k | 1.4 | 1.9 | 2.5 | 0.3 | 25.4 | 68.5 | 2.4 | 4.2 | 5.2 | 0.5 | 37.4 | 50.3 | 3 / 3 |
| SFT, Hard subset | 20k | 1.4 | 1.7 | 2.4 | 0.3 | 25.7 | 68.5 | 1.9 | 4.5 | 4.8 | 0.6 | 36.5 | 51.7 | 3 / 3 |
| SFT, Hard subset | 30k | 1.7 | 2.1 | 2.4 | 0.3 | 25.2 | 68.3 | 2.0 | 4.1 | 4.3 | 0.5 | 35.8 | 53.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 1.4 | 2.2 | 2.8 | 0.4 | 28.9 | 64.3 | 2.2 | 4.7 | 5.8 | 0.6 | 39.2 | 47.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 1.8 | 2.8 | 2.9 | 0.5 | 29.4 | 62.7 | 2.2 | 4.9 | 5.7 | 0.5 | 39.7 | 46.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 1.4 | 2.9 | 2.2 | 0.3 | 14.0 | 79.1 | 1.1 | 2.9 | 2.0 | 0.4 | 14.4 | 79.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.6 | 1.5 | 1.1 | 0.1 | 5.5 | 91.2 | 0.7 | 1.4 | 0.8 | 0.2 | 5.2 | 91.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 1.4 | 2.2 | 2.7 | 0.4 | 27.2 | 66.1 | 2.1 | 4.8 | 5.7 | 0.6 | 39.3 | 47.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 1.7 | 3.0 | 2.8 | 0.4 | 28.6 | 63.5 | 2.1 | 5.2 | 5.9 | 0.6 | 38.0 | 48.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.2 | 0.4 | 0.3 | 0.0 | 2.6 | 96.6 | 0.2 | 0.4 | 0.3 | 0.0 | 1.8 | 97.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 0.5 | 99.3 | 0.1 | 0.2 | 0.1 | 0.0 | 0.4 | 99.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 1.7 | 2.0 | 2.4 | 0.3 | 24.2 | 69.4 | 2.4 | 4.5 | 5.6 | 0.7 | 38.2 | 48.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 1.4 | 2.4 | 2.3 | 0.4 | 15.8 | 77.7 | 2.0 | 4.6 | 5.0 | 0.6 | 30.1 | 57.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 1.4 | 2.2 | 2.7 | 0.3 | 28.4 | 65.0 | 2.4 | 4.7 | 5.5 | 0.6 | 39.0 | 47.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 1.7 | 2.5 | 2.8 | 0.4 | 29.6 | 63.0 | 2.2 | 4.8 | 5.6 | 0.6 | 38.6 | 48.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 1.7 | 3.0 | 3.4 | 0.3 | 31.6 | 60.0 | 1.8 | 3.1 | 3.9 | 0.4 | 39.1 | 51.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.7 | 2.5 | 2.9 | 0.2 | 31.7 | 61.0 | 1.7 | 2.6 | 3.1 | 0.2 | 36.3 | 56.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 1.7 | 2.1 | 2.7 | 0.3 | 27.3 | 65.9 | 2.4 | 4.7 | 5.6 | 0.6 | 38.2 | 48.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 1.7 | 2.4 | 2.4 | 0.4 | 28.9 | 64.3 | 2.0 | 4.9 | 5.7 | 0.6 | 39.0 | 47.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 1.8 | 3.2 | 3.7 | 0.4 | 30.4 | 60.5 | 1.5 | 3.0 | 3.8 | 0.4 | 38.0 | 53.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.6 | 2.6 | 3.1 | 0.4 | 31.0 | 61.2 | 1.3 | 1.8 | 2.2 | 0.2 | 32.7 | 61.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 1.7 | 1.9 | 2.3 | 0.3 | 25.7 | 68.0 | 2.3 | 4.5 | 5.5 | 0.7 | 38.1 | 49.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 1.6 | 2.0 | 1.9 | 0.4 | 23.5 | 70.6 | 2.1 | 4.5 | 5.3 | 0.6 | 35.2 | 52.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.4 | 0.4 | 1.2 | 0.1 | 12.8 | 85.2 | 0.6 | 0.9 | 1.7 | 0.1 | 20.5 | 76.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.3 | 0.1 | 0.4 | 0.0 | 6.7 | 92.5 | 0.3 | 0.1 | 0.5 | 0.0 | 9.9 | 89.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 1.6 | 2.0 | 2.8 | 0.3 | 26.8 | 66.6 | 2.2 | 4.5 | 5.3 | 0.6 | 38.3 | 49.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 1.6 | 1.9 | 2.6 | 0.3 | 25.9 | 67.7 | 2.1 | 4.9 | 5.4 | 0.5 | 38.1 | 48.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 1.4 | 2.2 | 3.0 | 0.3 | 25.7 | 67.4 | 1.7 | 2.8 | 4.2 | 0.3 | 36.5 | 54.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.4 | 2.2 | 2.6 | 0.3 | 28.5 | 65.0 | 1.5 | 1.9 | 2.8 | 0.2 | 34.6 | 58.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 1.7 | 1.9 | 2.4 | 0.2 | 26.7 | 67.1 | 2.2 | 4.5 | 5.2 | 0.6 | 38.1 | 49.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 1.4 | 2.1 | 2.4 | 0.3 | 26.3 | 67.5 | 2.1 | 4.8 | 5.3 | 0.5 | 38.7 | 48.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 1.5 | 2.3 | 3.3 | 0.4 | 26.3 | 66.2 | 1.8 | 3.3 | 4.3 | 0.4 | 36.9 | 53.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 1.4 | 2.2 | 2.6 | 0.3 | 28.4 | 65.1 | 1.0 | 2.0 | 2.5 | 0.1 | 32.7 | 61.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 1.6 | 1.8 | 2.4 | 0.2 | 26.2 | 67.8 | 2.5 | 4.4 | 5.5 | 0.6 | 37.7 | 49.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 1.6 | 1.7 | 2.0 | 0.3 | 23.4 | 71.0 | 2.3 | 4.3 | 5.3 | 0.5 | 35.2 | 52.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.4 | 0.5 | 1.3 | 0.1 | 17.1 | 80.5 | 1.2 | 1.5 | 3.6 | 0.2 | 28.0 | 65.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.2 | 0.1 | 0.3 | 0.1 | 10.8 | 88.4 | 0.4 | 0.4 | 1.1 | 0.0 | 17.1 | 80.9 | 3 / 3 |

DUO, w = 0.45:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.5 | 2.0 | 2.6 | 0.4 | 27.5 | 66.0 | 2.0 | 4.8 | 5.1 | 0.7 | 37.7 | 49.8 | 1 / 1 |
| SFT, Full data | 5k | 1.5 | 2.1 | 2.5 | 0.3 | 27.8 | 65.8 | 2.5 | 4.5 | 5.3 | 0.6 | 38.0 | 49.1 | 3 / 3 |
| SFT, Full data | 10k | 1.5 | 2.0 | 2.6 | 0.3 | 27.7 | 65.9 | 2.3 | 4.7 | 5.2 | 0.6 | 38.1 | 49.1 | 3 / 3 |
| SFT, Full data | 20k | 1.7 | 2.0 | 2.9 | 0.3 | 29.0 | 64.2 | 2.2 | 4.6 | 5.5 | 0.6 | 39.4 | 47.7 | 3 / 3 |
| SFT, Full data | 30k | 1.6 | 2.1 | 3.0 | 0.3 | 29.1 | 64.0 | 2.5 | 4.5 | 5.6 | 0.6 | 39.6 | 47.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 1.7 | 2.4 | 2.8 | 0.3 | 25.9 | 66.9 | 2.1 | 4.9 | 5.6 | 0.7 | 39.5 | 47.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 1.7 | 2.8 | 2.5 | 0.5 | 21.1 | 71.3 | 2.1 | 5.2 | 5.3 | 0.6 | 37.4 | 49.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 1.7 | 2.2 | 2.7 | 0.4 | 25.9 | 67.2 | 2.4 | 4.6 | 5.7 | 0.7 | 38.9 | 47.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 1.7 | 2.9 | 2.6 | 0.5 | 19.0 | 73.3 | 2.2 | 5.2 | 5.3 | 0.6 | 34.9 | 51.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 1.7 | 1.9 | 2.5 | 0.4 | 24.9 | 68.7 | 2.5 | 4.5 | 5.8 | 0.7 | 37.4 | 49.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 1.5 | 2.3 | 2.3 | 0.4 | 12.6 | 80.8 | 2.0 | 4.5 | 4.6 | 0.5 | 25.4 | 62.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 1.7 | 2.1 | 2.6 | 0.4 | 26.5 | 66.8 | 2.2 | 4.8 | 5.5 | 0.7 | 39.3 | 47.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 1.6 | 2.5 | 2.2 | 0.4 | 25.3 | 68.0 | 2.3 | 4.9 | 5.3 | 0.6 | 39.3 | 47.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 1.3 | 1.9 | 2.1 | 0.3 | 20.1 | 74.3 | 2.0 | 2.3 | 4.0 | 0.3 | 24.9 | 66.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 1.2 | 1.2 | 1.6 | 0.3 | 15.6 | 80.1 | 1.9 | 2.4 | 3.2 | 0.4 | 19.1 | 73.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 1.6 | 2.0 | 2.5 | 0.3 | 26.7 | 66.9 | 2.2 | 4.6 | 5.5 | 0.7 | 39.1 | 47.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 1.7 | 2.3 | 2.4 | 0.4 | 24.5 | 68.7 | 2.4 | 4.8 | 5.4 | 0.6 | 38.5 | 48.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 1.1 | 1.7 | 2.1 | 0.3 | 20.0 | 74.7 | 1.1 | 1.4 | 3.1 | 0.2 | 22.3 | 71.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 1.1 | 1.0 | 1.4 | 0.2 | 13.7 | 82.5 | 1.4 | 1.0 | 1.8 | 0.1 | 10.7 | 84.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 1.7 | 2.0 | 2.5 | 0.3 | 25.1 | 68.4 | 2.3 | 4.3 | 5.7 | 0.7 | 38.3 | 48.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 1.6 | 2.1 | 2.4 | 0.4 | 21.8 | 71.7 | 2.3 | 4.6 | 5.3 | 0.6 | 35.7 | 51.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.2 | 0.1 | 0.6 | 0.0 | 8.7 | 90.3 | 0.4 | 0.3 | 1.2 | 0.1 | 14.9 | 83.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.1 | 0.0 | 0.3 | 0.0 | 6.9 | 92.8 | 0.3 | 0.1 | 0.5 | 0.0 | 5.8 | 93.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 1.6 | 2.1 | 2.3 | 0.3 | 26.6 | 67.1 | 2.4 | 4.3 | 5.5 | 0.7 | 38.8 | 48.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 1.6 | 2.1 | 2.4 | 0.4 | 25.8 | 67.7 | 2.4 | 4.6 | 5.5 | 0.7 | 39.3 | 47.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 1.4 | 1.6 | 2.0 | 0.3 | 23.4 | 71.2 | 2.1 | 2.0 | 4.4 | 0.2 | 27.5 | 63.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 1.2 | 1.4 | 1.8 | 0.2 | 20.3 | 75.1 | 1.8 | 2.3 | 3.6 | 0.2 | 19.3 | 72.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 1.6 | 2.0 | 2.4 | 0.3 | 26.9 | 66.8 | 2.4 | 4.3 | 5.5 | 0.7 | 38.8 | 48.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 1.7 | 2.0 | 2.3 | 0.4 | 25.4 | 68.3 | 2.4 | 4.6 | 5.5 | 0.7 | 39.0 | 47.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 1.5 | 1.5 | 2.1 | 0.3 | 23.7 | 71.0 | 1.6 | 1.6 | 4.2 | 0.2 | 29.7 | 62.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 1.1 | 1.1 | 1.8 | 0.2 | 20.1 | 75.9 | 1.2 | 0.9 | 3.0 | 0.1 | 17.2 | 77.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 1.6 | 1.9 | 2.2 | 0.2 | 26.2 | 67.8 | 2.4 | 4.2 | 5.8 | 0.7 | 38.1 | 48.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 1.7 | 1.9 | 2.1 | 0.4 | 23.3 | 70.8 | 2.4 | 4.5 | 5.7 | 0.6 | 35.6 | 51.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.6 | 0.4 | 1.1 | 0.1 | 16.8 | 81.2 | 0.7 | 1.3 | 3.1 | 0.2 | 26.2 | 68.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.3 | 0.1 | 0.9 | 0.0 | 14.5 | 84.3 | 0.4 | 0.4 | 1.7 | 0.1 | 17.2 | 80.1 | 3 / 3 |
| SFT, Hard subset | 5k | 1.4 | 2.0 | 2.4 | 0.3 | 26.7 | 67.2 | 2.6 | 4.3 | 5.1 | 0.5 | 37.5 | 50.0 | 3 / 3 |
| SFT, Hard subset | 10k | 1.4 | 1.9 | 2.4 | 0.3 | 25.5 | 68.5 | 2.3 | 4.2 | 5.2 | 0.5 | 37.2 | 50.5 | 3 / 3 |
| SFT, Hard subset | 20k | 1.4 | 1.7 | 2.4 | 0.3 | 25.8 | 68.3 | 2.0 | 4.5 | 4.8 | 0.5 | 36.3 | 51.9 | 3 / 3 |
| SFT, Hard subset | 30k | 1.7 | 2.0 | 2.4 | 0.3 | 25.3 | 68.2 | 1.9 | 4.3 | 4.3 | 0.5 | 35.5 | 53.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 1.4 | 2.2 | 2.9 | 0.4 | 28.8 | 64.3 | 2.2 | 4.7 | 5.7 | 0.6 | 39.3 | 47.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 1.8 | 2.8 | 2.8 | 0.5 | 30.0 | 62.1 | 2.1 | 5.0 | 5.8 | 0.6 | 39.6 | 46.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 1.5 | 3.2 | 2.9 | 0.2 | 18.7 | 73.5 | 1.5 | 3.2 | 2.8 | 0.4 | 20.4 | 71.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.8 | 1.7 | 1.5 | 0.2 | 7.9 | 87.9 | 0.8 | 1.7 | 1.1 | 0.2 | 7.7 | 88.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 1.4 | 2.2 | 2.7 | 0.4 | 27.1 | 66.3 | 2.2 | 4.7 | 5.8 | 0.6 | 38.3 | 48.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 1.7 | 3.0 | 2.8 | 0.4 | 29.1 | 63.0 | 2.1 | 5.1 | 5.7 | 0.7 | 38.8 | 47.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.3 | 0.6 | 0.5 | 0.1 | 4.3 | 94.2 | 0.4 | 0.9 | 0.5 | 0.1 | 3.6 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.1 | 0.2 | 0.1 | 0.0 | 1.0 | 98.5 | 0.1 | 0.3 | 0.1 | 0.0 | 0.9 | 98.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 1.6 | 2.0 | 2.5 | 0.3 | 24.6 | 69.1 | 2.3 | 4.5 | 5.6 | 0.7 | 38.1 | 48.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 1.4 | 2.4 | 2.3 | 0.4 | 17.2 | 76.2 | 2.1 | 4.6 | 5.1 | 0.6 | 31.7 | 55.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 1.4 | 2.2 | 2.8 | 0.3 | 28.1 | 65.2 | 2.4 | 4.7 | 5.5 | 0.6 | 38.9 | 47.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 1.6 | 2.3 | 2.5 | 0.4 | 30.3 | 62.9 | 2.1 | 4.9 | 5.6 | 0.6 | 38.4 | 48.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 1.8 | 3.0 | 3.5 | 0.3 | 32.1 | 59.2 | 1.9 | 3.2 | 4.1 | 0.4 | 39.6 | 50.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.7 | 2.5 | 2.9 | 0.2 | 32.0 | 60.6 | 1.8 | 2.7 | 3.5 | 0.2 | 37.0 | 54.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 1.7 | 2.1 | 2.8 | 0.3 | 27.2 | 65.9 | 2.2 | 4.5 | 5.5 | 0.7 | 38.8 | 48.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 1.7 | 2.4 | 2.4 | 0.4 | 29.0 | 64.1 | 2.0 | 5.0 | 5.6 | 0.6 | 38.6 | 48.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 1.8 | 3.1 | 3.6 | 0.4 | 31.1 | 60.0 | 1.7 | 3.2 | 4.2 | 0.5 | 38.7 | 51.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.7 | 2.7 | 3.3 | 0.4 | 32.2 | 59.7 | 1.4 | 2.1 | 2.7 | 0.2 | 35.1 | 58.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 1.8 | 2.1 | 2.5 | 0.3 | 25.4 | 67.8 | 2.2 | 4.4 | 5.4 | 0.7 | 37.7 | 49.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 1.6 | 1.9 | 1.9 | 0.4 | 24.2 | 69.9 | 2.2 | 4.3 | 5.4 | 0.6 | 35.5 | 51.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.4 | 0.5 | 1.3 | 0.1 | 14.7 | 83.0 | 0.7 | 1.1 | 2.3 | 0.1 | 23.3 | 72.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.4 | 0.3 | 0.5 | 0.0 | 9.2 | 89.7 | 0.4 | 0.2 | 0.6 | 0.1 | 12.1 | 86.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 1.5 | 2.0 | 2.7 | 0.3 | 26.9 | 66.6 | 2.4 | 4.3 | 5.5 | 0.6 | 37.9 | 49.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 1.5 | 1.9 | 2.5 | 0.3 | 26.1 | 67.8 | 2.1 | 4.7 | 5.4 | 0.6 | 37.5 | 49.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 1.4 | 2.2 | 3.0 | 0.3 | 25.7 | 67.4 | 1.8 | 2.9 | 4.1 | 0.3 | 36.9 | 54.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.5 | 2.1 | 2.6 | 0.3 | 29.1 | 64.3 | 1.6 | 2.0 | 3.1 | 0.2 | 36.1 | 57.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 1.8 | 1.9 | 2.7 | 0.2 | 26.5 | 66.9 | 2.4 | 4.4 | 5.2 | 0.6 | 37.7 | 49.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 1.5 | 2.1 | 2.4 | 0.3 | 26.4 | 67.3 | 2.1 | 4.8 | 5.3 | 0.5 | 37.9 | 49.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 1.4 | 2.1 | 2.8 | 0.4 | 27.5 | 65.8 | 1.7 | 3.4 | 4.3 | 0.4 | 37.3 | 53.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 1.4 | 2.3 | 2.6 | 0.3 | 28.8 | 64.6 | 1.1 | 1.9 | 2.9 | 0.1 | 34.3 | 59.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 1.6 | 1.8 | 2.4 | 0.2 | 26.2 | 67.7 | 2.5 | 4.3 | 5.5 | 0.6 | 37.1 | 50.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 1.6 | 1.7 | 2.1 | 0.3 | 23.9 | 70.3 | 2.2 | 4.3 | 5.3 | 0.6 | 35.9 | 51.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.4 | 0.5 | 1.5 | 0.1 | 18.1 | 79.3 | 1.1 | 1.7 | 3.8 | 0.2 | 30.7 | 62.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.3 | 0.2 | 0.8 | 0.1 | 13.1 | 85.6 | 0.4 | 0.6 | 1.4 | 0.1 | 19.8 | 77.7 | 3 / 3 |

DUO, w = 0.5:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 2.0 | 2.1 | 2.7 | 0.4 | 27.6 | 65.2 | 2.6 | 4.3 | 5.4 | 0.7 | 36.9 | 50.0 | 1 / 1 |
| SFT, Full data | 5k | 1.5 | 2.1 | 2.6 | 0.3 | 27.7 | 66.0 | 2.1 | 4.6 | 5.2 | 0.6 | 37.7 | 49.8 | 3 / 3 |
| SFT, Full data | 10k | 1.8 | 2.1 | 2.8 | 0.3 | 27.5 | 65.5 | 2.3 | 4.5 | 5.2 | 0.6 | 38.2 | 49.1 | 3 / 3 |
| SFT, Full data | 20k | 1.7 | 1.9 | 2.9 | 0.3 | 28.6 | 64.6 | 2.2 | 4.6 | 5.5 | 0.6 | 39.1 | 47.9 | 3 / 3 |
| SFT, Full data | 30k | 1.6 | 2.0 | 2.9 | 0.3 | 29.2 | 63.9 | 2.5 | 4.5 | 5.6 | 0.6 | 39.4 | 47.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 1.6 | 2.3 | 2.8 | 0.4 | 25.7 | 67.3 | 2.1 | 4.9 | 5.6 | 0.7 | 39.0 | 47.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 1.9 | 2.9 | 2.6 | 0.5 | 21.5 | 70.6 | 2.3 | 5.2 | 5.3 | 0.7 | 39.1 | 47.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 1.7 | 2.2 | 2.7 | 0.4 | 26.0 | 67.1 | 2.2 | 4.8 | 5.5 | 0.7 | 38.4 | 48.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 1.6 | 2.9 | 2.8 | 0.5 | 19.8 | 72.4 | 2.2 | 5.3 | 5.4 | 0.6 | 36.6 | 49.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 1.8 | 2.0 | 2.5 | 0.3 | 25.4 | 68.0 | 2.3 | 4.6 | 5.6 | 0.7 | 37.5 | 49.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 1.5 | 2.4 | 2.6 | 0.4 | 15.0 | 78.1 | 2.0 | 4.9 | 5.0 | 0.6 | 28.5 | 58.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 1.7 | 2.0 | 2.6 | 0.4 | 26.4 | 66.9 | 2.2 | 4.7 | 5.5 | 0.7 | 39.0 | 47.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 1.6 | 2.5 | 2.2 | 0.4 | 25.4 | 67.9 | 2.3 | 4.9 | 5.5 | 0.6 | 38.9 | 47.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 1.4 | 1.8 | 1.9 | 0.3 | 20.6 | 74.0 | 2.1 | 2.7 | 3.9 | 0.4 | 26.6 | 64.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.8 | 1.6 | 1.5 | 0.2 | 15.0 | 80.9 | 2.0 | 2.4 | 3.4 | 0.3 | 20.2 | 71.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 1.7 | 2.1 | 2.6 | 0.3 | 26.7 | 66.6 | 2.2 | 4.7 | 5.4 | 0.7 | 38.5 | 48.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 2.0 | 2.1 | 2.8 | 0.4 | 24.7 | 68.1 | 2.4 | 5.0 | 5.3 | 0.6 | 38.7 | 48.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 1.2 | 1.8 | 2.0 | 0.3 | 20.2 | 74.5 | 1.5 | 1.7 | 3.5 | 0.2 | 25.0 | 68.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 1.2 | 1.2 | 1.3 | 0.2 | 13.3 | 82.8 | 1.7 | 0.8 | 2.6 | 0.2 | 12.6 | 82.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 1.6 | 2.0 | 2.5 | 0.3 | 25.0 | 68.5 | 2.2 | 4.6 | 5.5 | 0.7 | 38.1 | 48.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 1.7 | 2.0 | 2.7 | 0.4 | 22.5 | 70.7 | 2.5 | 4.6 | 5.3 | 0.6 | 35.1 | 51.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.4 | 0.2 | 0.7 | 0.0 | 11.0 | 87.7 | 0.5 | 0.6 | 1.7 | 0.1 | 17.5 | 79.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.2 | 0.0 | 0.4 | 0.0 | 7.5 | 91.8 | 0.4 | 0.1 | 1.0 | 0.0 | 7.4 | 91.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 1.7 | 2.1 | 2.3 | 0.3 | 26.6 | 67.1 | 1.9 | 4.9 | 5.3 | 0.7 | 38.4 | 48.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 1.6 | 2.1 | 2.5 | 0.3 | 25.2 | 68.2 | 2.3 | 4.8 | 5.6 | 0.7 | 38.1 | 48.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 1.2 | 1.5 | 2.1 | 0.3 | 23.8 | 71.2 | 1.8 | 2.6 | 4.7 | 0.3 | 28.5 | 62.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 1.1 | 1.3 | 2.0 | 0.3 | 21.2 | 74.1 | 2.0 | 2.5 | 4.0 | 0.2 | 19.8 | 71.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 1.6 | 2.0 | 2.4 | 0.3 | 27.0 | 66.8 | 2.1 | 4.6 | 5.4 | 0.7 | 38.1 | 49.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 1.6 | 2.0 | 2.3 | 0.4 | 25.3 | 68.4 | 2.2 | 4.8 | 5.7 | 0.6 | 38.2 | 48.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 1.5 | 1.5 | 2.1 | 0.3 | 23.5 | 71.2 | 2.1 | 2.1 | 4.6 | 0.2 | 30.7 | 60.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 1.2 | 1.2 | 1.8 | 0.2 | 20.2 | 75.4 | 1.5 | 0.9 | 3.3 | 0.1 | 19.0 | 75.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 1.7 | 1.9 | 2.5 | 0.3 | 26.0 | 67.7 | 2.4 | 4.2 | 5.8 | 0.7 | 37.5 | 49.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 1.6 | 1.9 | 2.2 | 0.3 | 23.4 | 70.6 | 2.2 | 4.5 | 5.6 | 0.6 | 35.6 | 51.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.7 | 0.5 | 1.3 | 0.1 | 18.2 | 79.4 | 0.9 | 1.9 | 3.7 | 0.2 | 28.8 | 64.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.4 | 0.2 | 1.0 | 0.0 | 15.7 | 82.7 | 0.6 | 0.7 | 2.3 | 0.1 | 19.6 | 76.6 | 3 / 3 |
| SFT, Hard subset | 5k | 1.5 | 1.9 | 2.5 | 0.3 | 26.2 | 67.4 | 2.4 | 4.4 | 5.1 | 0.6 | 37.1 | 50.5 | 3 / 3 |
| SFT, Hard subset | 10k | 1.9 | 1.7 | 2.9 | 0.2 | 25.9 | 67.4 | 2.1 | 4.4 | 5.1 | 0.6 | 37.1 | 50.7 | 3 / 3 |
| SFT, Hard subset | 20k | 1.5 | 1.7 | 2.7 | 0.3 | 26.0 | 67.8 | 1.9 | 4.3 | 4.9 | 0.6 | 36.0 | 52.3 | 3 / 3 |
| SFT, Hard subset | 30k | 1.8 | 1.9 | 2.5 | 0.3 | 25.1 | 68.3 | 1.8 | 4.0 | 4.3 | 0.5 | 34.8 | 54.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 1.5 | 2.3 | 2.8 | 0.4 | 28.5 | 64.5 | 2.0 | 4.7 | 5.6 | 0.6 | 38.7 | 48.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 1.9 | 2.8 | 2.9 | 0.5 | 30.4 | 61.5 | 2.0 | 5.0 | 5.8 | 0.6 | 39.7 | 46.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 1.7 | 3.6 | 3.2 | 0.3 | 22.4 | 68.8 | 1.4 | 3.7 | 3.7 | 0.5 | 26.8 | 64.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 1.2 | 2.0 | 1.7 | 0.2 | 10.4 | 84.5 | 1.1 | 2.0 | 1.5 | 0.3 | 10.6 | 84.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 1.4 | 2.2 | 2.7 | 0.4 | 27.2 | 66.0 | 1.9 | 4.7 | 5.4 | 0.6 | 38.9 | 48.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 1.7 | 3.0 | 2.8 | 0.4 | 29.7 | 62.4 | 1.9 | 5.0 | 5.5 | 0.7 | 39.6 | 47.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.4 | 1.1 | 0.9 | 0.1 | 6.8 | 90.6 | 0.5 | 1.5 | 0.9 | 0.2 | 6.5 | 90.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.2 | 0.4 | 0.2 | 0.0 | 1.9 | 97.3 | 0.3 | 0.5 | 0.2 | 0.0 | 1.5 | 97.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 1.6 | 2.0 | 2.5 | 0.3 | 24.7 | 68.9 | 2.1 | 4.5 | 5.5 | 0.7 | 37.8 | 49.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 1.6 | 2.4 | 2.7 | 0.4 | 18.1 | 74.7 | 2.0 | 4.5 | 5.3 | 0.6 | 33.0 | 54.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 1.5 | 2.2 | 2.7 | 0.3 | 28.2 | 65.1 | 2.3 | 4.7 | 5.5 | 0.6 | 38.5 | 48.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 1.8 | 2.8 | 3.1 | 0.5 | 29.5 | 62.4 | 2.2 | 4.8 | 5.3 | 0.6 | 38.7 | 48.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 1.8 | 3.0 | 3.4 | 0.3 | 32.3 | 59.3 | 1.7 | 3.6 | 4.3 | 0.5 | 39.4 | 50.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.7 | 2.4 | 2.8 | 0.2 | 32.8 | 60.1 | 1.9 | 2.7 | 3.4 | 0.2 | 37.6 | 54.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 1.5 | 2.1 | 2.5 | 0.3 | 27.3 | 66.2 | 2.0 | 4.6 | 5.3 | 0.7 | 38.8 | 48.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 1.8 | 2.6 | 2.9 | 0.4 | 28.6 | 63.7 | 2.1 | 5.0 | 5.6 | 0.6 | 38.3 | 48.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 1.9 | 3.2 | 3.6 | 0.4 | 31.6 | 59.4 | 1.8 | 3.6 | 4.0 | 0.5 | 38.9 | 51.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.6 | 2.8 | 3.5 | 0.4 | 32.6 | 59.1 | 1.6 | 2.3 | 2.9 | 0.3 | 37.0 | 55.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 1.7 | 2.0 | 2.4 | 0.3 | 25.6 | 68.1 | 2.2 | 4.5 | 5.4 | 0.7 | 37.9 | 49.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 1.6 | 2.0 | 2.2 | 0.3 | 24.2 | 69.5 | 2.1 | 4.5 | 5.4 | 0.6 | 34.8 | 52.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.5 | 0.7 | 1.5 | 0.1 | 17.7 | 79.6 | 0.7 | 1.7 | 3.0 | 0.2 | 26.5 | 67.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.4 | 0.4 | 0.7 | 0.0 | 10.7 | 87.7 | 0.4 | 0.4 | 0.9 | 0.1 | 14.4 | 83.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 1.4 | 2.1 | 2.7 | 0.3 | 26.8 | 66.8 | 2.0 | 4.6 | 5.2 | 0.7 | 37.0 | 50.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 1.8 | 2.1 | 2.9 | 0.3 | 26.0 | 66.9 | 2.1 | 4.6 | 5.2 | 0.6 | 36.8 | 50.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 1.3 | 2.1 | 3.0 | 0.3 | 25.7 | 67.6 | 1.9 | 3.0 | 4.2 | 0.4 | 36.3 | 54.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.5 | 2.1 | 2.6 | 0.3 | 28.9 | 64.5 | 1.7 | 2.1 | 3.1 | 0.3 | 36.8 | 56.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 1.7 | 1.9 | 2.5 | 0.2 | 26.4 | 67.3 | 2.2 | 4.4 | 5.2 | 0.6 | 37.4 | 50.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 1.6 | 2.1 | 2.6 | 0.3 | 26.1 | 67.4 | 2.1 | 4.7 | 5.2 | 0.5 | 37.2 | 50.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 1.4 | 2.2 | 2.7 | 0.4 | 28.1 | 65.3 | 1.7 | 3.4 | 4.4 | 0.5 | 36.5 | 53.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 1.4 | 2.3 | 2.6 | 0.3 | 29.0 | 64.3 | 1.4 | 2.1 | 3.0 | 0.2 | 35.2 | 58.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 1.7 | 1.9 | 2.5 | 0.3 | 26.3 | 67.3 | 2.0 | 4.5 | 5.3 | 0.7 | 37.3 | 50.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 1.6 | 1.7 | 2.1 | 0.3 | 24.3 | 69.9 | 2.3 | 4.2 | 5.5 | 0.6 | 34.9 | 52.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.7 | 0.7 | 1.7 | 0.2 | 19.5 | 77.4 | 1.3 | 2.1 | 4.1 | 0.3 | 31.7 | 60.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.4 | 0.3 | 0.7 | 0.1 | 14.4 | 84.1 | 0.5 | 0.8 | 1.8 | 0.1 | 22.4 | 74.4 | 3 / 3 |

DUO, w = 1.0:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.5 | 2.0 | 2.6 | 0.4 | 27.1 | 66.5 | 1.9 | 4.8 | 5.0 | 0.6 | 35.3 | 52.4 | 1 / 1 |
| SFT, Full data | 5k | 1.5 | 2.1 | 2.5 | 0.3 | 27.3 | 66.4 | 2.5 | 4.2 | 5.1 | 0.6 | 35.0 | 52.6 | 3 / 3 |
| SFT, Full data | 10k | 1.5 | 2.0 | 2.6 | 0.3 | 27.3 | 66.3 | 2.1 | 4.6 | 5.0 | 0.6 | 36.1 | 51.6 | 3 / 3 |
| SFT, Full data | 20k | 1.7 | 1.9 | 2.9 | 0.3 | 28.3 | 64.9 | 2.3 | 4.5 | 5.3 | 0.6 | 36.1 | 51.3 | 3 / 3 |
| SFT, Full data | 30k | 1.9 | 2.2 | 3.1 | 0.3 | 28.6 | 63.9 | 2.5 | 4.3 | 5.3 | 0.6 | 36.5 | 50.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 1.6 | 2.3 | 2.8 | 0.4 | 25.2 | 67.8 | 2.2 | 4.5 | 5.6 | 0.7 | 35.0 | 52.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 1.7 | 2.8 | 2.5 | 0.5 | 21.0 | 71.4 | 1.9 | 5.1 | 5.4 | 0.6 | 34.5 | 52.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.2 | 0.5 | 0.1 | 0.1 | 0.3 | 98.8 | 1.8 | 4.7 | 3.5 | 0.7 | 12.0 | 77.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 99.9 | 1.2 | 3.9 | 1.6 | 0.6 | 3.5 | 89.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 1.7 | 2.2 | 2.6 | 0.4 | 25.5 | 67.7 | 2.1 | 4.8 | 5.2 | 0.7 | 35.3 | 51.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 1.8 | 2.9 | 2.7 | 0.4 | 20.7 | 71.5 | 2.0 | 5.1 | 5.0 | 0.6 | 33.4 | 53.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.2 | 0.5 | 0.1 | 0.0 | 0.3 | 98.9 | 1.7 | 5.0 | 3.8 | 0.7 | 14.4 | 74.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 99.8 | 1.1 | 2.6 | 1.1 | 0.4 | 2.5 | 92.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 1.8 | 1.9 | 2.5 | 0.4 | 25.0 | 68.4 | 2.5 | 4.3 | 5.4 | 0.7 | 34.0 | 53.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 1.6 | 2.4 | 2.6 | 0.4 | 17.5 | 75.5 | 2.1 | 4.5 | 5.5 | 0.6 | 29.4 | 58.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.3 | 0.5 | 0.1 | 0.1 | 0.2 | 98.8 | 1.7 | 3.7 | 3.3 | 0.5 | 10.4 | 80.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.2 | 0.1 | 0.1 | 0.0 | 0.0 | 99.7 | 0.6 | 1.7 | 0.3 | 0.2 | 0.3 | 96.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 1.7 | 2.1 | 2.6 | 0.4 | 26.2 | 67.0 | 2.2 | 4.6 | 5.4 | 0.7 | 34.8 | 52.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 1.7 | 2.4 | 2.4 | 0.4 | 24.5 | 68.6 | 2.1 | 4.8 | 5.3 | 0.6 | 34.7 | 52.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 1.2 | 1.9 | 1.9 | 0.3 | 19.0 | 75.7 | 2.1 | 5.4 | 5.2 | 0.6 | 27.0 | 59.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.8 | 1.6 | 1.4 | 0.2 | 13.7 | 82.3 | 2.0 | 5.4 | 3.9 | 0.6 | 19.4 | 68.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 1.7 | 2.0 | 2.6 | 0.3 | 26.6 | 66.8 | 2.3 | 4.4 | 5.4 | 0.7 | 35.2 | 52.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 1.6 | 2.4 | 2.2 | 0.4 | 24.6 | 68.8 | 2.1 | 4.8 | 5.2 | 0.7 | 34.3 | 52.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 1.1 | 1.8 | 1.9 | 0.3 | 18.6 | 76.4 | 2.2 | 5.5 | 5.3 | 0.6 | 28.6 | 57.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 1.2 | 1.0 | 1.1 | 0.2 | 11.6 | 84.9 | 2.1 | 5.3 | 4.3 | 0.6 | 18.7 | 68.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 1.7 | 2.0 | 2.6 | 0.3 | 24.6 | 68.8 | 2.4 | 4.2 | 5.5 | 0.7 | 34.6 | 52.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 1.7 | 2.1 | 2.5 | 0.4 | 22.5 | 70.9 | 2.2 | 4.5 | 5.2 | 0.6 | 33.3 | 54.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 1.0 | 0.8 | 1.5 | 0.2 | 15.5 | 81.1 | 2.2 | 4.3 | 5.1 | 0.7 | 28.0 | 59.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.5 | 0.1 | 0.7 | 0.1 | 10.9 | 87.7 | 1.7 | 4.2 | 4.0 | 0.5 | 18.0 | 71.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 1.6 | 2.1 | 2.3 | 0.3 | 26.2 | 67.5 | 2.3 | 4.5 | 5.2 | 0.7 | 35.7 | 51.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 1.6 | 2.1 | 2.4 | 0.4 | 25.2 | 68.3 | 2.4 | 4.4 | 5.5 | 0.7 | 33.9 | 53.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 1.2 | 1.5 | 2.1 | 0.3 | 22.6 | 72.4 | 2.0 | 4.8 | 5.0 | 0.5 | 27.6 | 60.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 1.4 | 1.3 | 2.0 | 0.3 | 19.5 | 75.6 | 2.0 | 4.9 | 4.7 | 0.6 | 21.9 | 65.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 1.6 | 2.0 | 2.4 | 0.3 | 26.6 | 67.2 | 2.4 | 4.1 | 5.3 | 0.7 | 35.2 | 52.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 1.6 | 2.0 | 2.4 | 0.4 | 24.7 | 69.0 | 2.3 | 4.4 | 5.3 | 0.7 | 34.6 | 52.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 1.5 | 1.4 | 2.1 | 0.3 | 22.2 | 72.5 | 2.1 | 4.8 | 5.3 | 0.6 | 29.6 | 57.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 1.2 | 0.8 | 1.7 | 0.1 | 18.8 | 77.4 | 2.1 | 4.7 | 4.9 | 0.6 | 23.1 | 64.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 1.7 | 1.9 | 2.5 | 0.3 | 25.7 | 68.0 | 2.4 | 4.0 | 5.5 | 0.7 | 34.4 | 53.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 1.7 | 1.9 | 2.1 | 0.4 | 23.4 | 70.5 | 2.4 | 4.2 | 5.7 | 0.6 | 33.3 | 53.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 1.3 | 0.8 | 1.6 | 0.3 | 20.1 | 76.0 | 2.2 | 4.4 | 5.1 | 0.6 | 30.4 | 57.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.7 | 0.4 | 1.4 | 0.0 | 17.1 | 80.3 | 2.1 | 4.3 | 4.6 | 0.7 | 24.5 | 63.8 | 3 / 3 |
| SFT, Hard subset | 5k | 1.4 | 2.0 | 2.4 | 0.3 | 26.1 | 67.8 | 2.6 | 4.1 | 5.0 | 0.5 | 34.5 | 53.3 | 3 / 3 |
| SFT, Hard subset | 10k | 1.4 | 1.9 | 2.4 | 0.3 | 24.8 | 69.3 | 2.4 | 4.0 | 5.1 | 0.5 | 34.4 | 53.6 | 3 / 3 |
| SFT, Hard subset | 20k | 1.4 | 1.7 | 2.4 | 0.3 | 25.4 | 68.7 | 1.9 | 4.2 | 4.6 | 0.5 | 33.6 | 55.1 | 3 / 3 |
| SFT, Hard subset | 30k | 1.6 | 2.0 | 2.6 | 0.3 | 24.8 | 68.7 | 1.8 | 4.2 | 4.2 | 0.5 | 33.0 | 56.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 1.4 | 2.2 | 2.8 | 0.4 | 28.3 | 64.9 | 2.2 | 4.4 | 5.6 | 0.6 | 34.9 | 52.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 1.9 | 2.9 | 3.2 | 0.5 | 29.9 | 61.6 | 2.1 | 4.7 | 5.5 | 0.5 | 35.1 | 52.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 2.0 | 4.0 | 3.8 | 0.4 | 29.3 | 60.4 | 2.1 | 4.4 | 4.7 | 0.5 | 31.9 | 56.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 1.7 | 2.8 | 3.0 | 0.3 | 22.8 | 69.4 | 1.6 | 3.1 | 3.3 | 0.4 | 25.9 | 65.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 1.4 | 2.2 | 2.6 | 0.4 | 26.8 | 66.5 | 2.1 | 4.5 | 5.6 | 0.6 | 34.8 | 52.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 1.7 | 2.9 | 3.0 | 0.4 | 29.8 | 62.2 | 2.0 | 4.6 | 5.9 | 0.6 | 34.6 | 52.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 1.7 | 3.7 | 3.9 | 0.5 | 31.0 | 59.3 | 2.0 | 4.5 | 4.5 | 0.6 | 35.1 | 53.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 1.2 | 3.0 | 3.4 | 0.4 | 21.8 | 70.1 | 1.4 | 3.4 | 3.6 | 0.5 | 25.9 | 65.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 1.6 | 2.0 | 2.5 | 0.3 | 24.4 | 69.2 | 2.4 | 4.3 | 5.4 | 0.7 | 34.5 | 52.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 1.6 | 2.3 | 2.4 | 0.4 | 20.1 | 73.2 | 2.1 | 4.4 | 5.4 | 0.6 | 30.8 | 56.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.7 | 2.1 | 1.5 | 0.2 | 7.1 | 88.6 | 1.7 | 3.9 | 4.0 | 0.4 | 21.8 | 68.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.3 | 0.8 | 0.4 | 0.1 | 3.0 | 95.4 | 0.6 | 1.9 | 1.2 | 0.2 | 7.6 | 88.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 1.6 | 2.2 | 2.7 | 0.3 | 27.2 | 66.0 | 2.4 | 4.4 | 5.4 | 0.6 | 35.0 | 52.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 1.6 | 2.3 | 2.6 | 0.4 | 29.3 | 63.8 | 2.1 | 4.5 | 5.7 | 0.6 | 34.7 | 52.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 1.8 | 2.9 | 3.4 | 0.3 | 31.6 | 60.0 | 1.9 | 3.9 | 4.3 | 0.5 | 34.5 | 54.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.6 | 2.5 | 2.9 | 0.2 | 30.7 | 62.0 | 1.8 | 2.6 | 3.2 | 0.3 | 33.5 | 58.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 1.6 | 2.2 | 2.7 | 0.3 | 26.7 | 66.5 | 2.1 | 4.4 | 5.3 | 0.7 | 35.4 | 52.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 1.7 | 2.4 | 2.6 | 0.4 | 28.6 | 64.5 | 1.9 | 4.7 | 5.7 | 0.6 | 35.5 | 51.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 1.9 | 3.2 | 3.6 | 0.4 | 30.8 | 60.1 | 1.9 | 4.1 | 4.7 | 0.6 | 34.5 | 54.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.5 | 2.6 | 3.4 | 0.4 | 31.9 | 60.2 | 1.6 | 3.2 | 3.8 | 0.5 | 35.1 | 55.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 1.6 | 2.0 | 2.4 | 0.3 | 25.5 | 68.2 | 2.4 | 4.2 | 5.4 | 0.7 | 34.4 | 52.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 1.7 | 2.0 | 2.6 | 0.3 | 24.2 | 69.2 | 2.1 | 4.2 | 5.5 | 0.6 | 32.1 | 55.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 1.1 | 1.6 | 2.2 | 0.3 | 21.4 | 73.6 | 1.9 | 4.0 | 4.9 | 0.6 | 29.7 | 59.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.7 | 1.4 | 1.6 | 0.1 | 17.6 | 78.6 | 1.4 | 3.0 | 3.7 | 0.4 | 25.7 | 65.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 1.5 | 2.0 | 2.6 | 0.3 | 26.8 | 66.8 | 2.4 | 4.2 | 5.1 | 0.6 | 35.0 | 52.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 1.5 | 1.9 | 2.5 | 0.3 | 25.2 | 68.7 | 2.0 | 4.4 | 4.9 | 0.6 | 34.0 | 54.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 1.6 | 2.1 | 3.0 | 0.3 | 25.0 | 67.9 | 1.8 | 3.8 | 4.3 | 0.5 | 31.1 | 58.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.4 | 2.1 | 2.5 | 0.3 | 27.7 | 65.9 | 1.8 | 2.7 | 3.9 | 0.4 | 30.9 | 60.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 1.9 | 1.9 | 2.8 | 0.2 | 26.4 | 66.7 | 2.2 | 4.3 | 5.0 | 0.6 | 35.2 | 52.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 1.5 | 2.1 | 2.4 | 0.3 | 25.6 | 68.2 | 1.9 | 4.4 | 4.9 | 0.5 | 34.3 | 53.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 1.6 | 2.2 | 3.3 | 0.4 | 26.0 | 66.5 | 1.9 | 4.0 | 4.3 | 0.4 | 32.9 | 56.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 1.4 | 2.3 | 2.6 | 0.3 | 28.4 | 64.9 | 1.8 | 3.1 | 3.7 | 0.4 | 32.7 | 58.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 1.6 | 1.9 | 2.4 | 0.2 | 25.8 | 68.2 | 2.2 | 4.4 | 5.1 | 0.7 | 34.3 | 53.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 1.7 | 1.7 | 2.0 | 0.3 | 24.2 | 70.0 | 2.2 | 4.0 | 5.2 | 0.5 | 32.3 | 55.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 1.1 | 1.1 | 2.2 | 0.3 | 21.1 | 74.3 | 2.1 | 3.8 | 4.9 | 0.5 | 29.2 | 59.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.5 | 0.7 | 1.4 | 0.1 | 17.5 | 79.8 | 1.3 | 2.6 | 3.6 | 0.3 | 25.9 | 66.4 | 3 / 3 |

S-FLM:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.6 | 1.5 | 3.1 | 0.2 | 23.2 | 70.3 | 1.5 | 3.4 | 4.6 | 0.4 | 28.1 | 62.1 | 1 / 1 |
| SFT, Full data | 5k | 1.6 | 2.2 | 2.5 | 0.3 | 20.8 | 72.5 | 1.7 | 3.8 | 4.2 | 0.4 | 27.4 | 62.4 | 3 / 3 |
| SFT, Full data | 10k | 1.7 | 1.9 | 2.6 | 0.3 | 21.6 | 71.9 | 1.7 | 3.7 | 4.3 | 0.5 | 27.9 | 61.9 | 3 / 3 |
| SFT, Full data | 20k | 1.5 | 2.2 | 2.5 | 0.3 | 21.4 | 72.0 | 1.8 | 3.7 | 4.2 | 0.4 | 27.6 | 62.2 | 3 / 3 |
| SFT, Full data | 30k | 1.7 | 2.1 | 2.6 | 0.3 | 22.1 | 71.2 | 1.8 | 3.6 | 4.3 | 0.5 | 27.5 | 62.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 1.8 | 4.3 | 3.2 | 0.5 | 18.9 | 71.4 | 1.7 | 4.4 | 3.6 | 0.6 | 17.0 | 72.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 1.8 | 5.2 | 4.0 | 0.7 | 15.3 | 73.0 | 2.1 | 5.8 | 5.5 | 0.6 | 24.6 | 61.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 1.0 | 3.1 | 1.1 | 0.4 | 2.1 | 92.3 | 1.6 | 4.8 | 2.6 | 0.7 | 7.8 | 82.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.8 | 2.7 | 0.9 | 0.3 | 1.3 | 94.0 | 1.3 | 3.9 | 1.7 | 0.5 | 4.2 | 88.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 1.5 | 4.0 | 3.3 | 0.5 | 20.5 | 70.2 | 2.2 | 5.0 | 4.5 | 0.5 | 24.2 | 63.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 1.7 | 5.5 | 4.3 | 0.7 | 16.6 | 71.2 | 2.1 | 5.8 | 5.4 | 0.6 | 24.4 | 61.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 1.0 | 3.4 | 1.1 | 0.4 | 2.5 | 91.6 | 1.6 | 4.9 | 2.7 | 0.6 | 8.1 | 82.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.9 | 2.7 | 0.8 | 0.3 | 1.6 | 93.7 | 1.3 | 4.0 | 1.7 | 0.5 | 4.5 | 87.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 1.7 | 3.4 | 3.7 | 0.5 | 24.5 | 66.1 | 2.0 | 4.8 | 5.2 | 0.6 | 29.8 | 57.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 1.9 | 5.1 | 4.7 | 0.7 | 21.5 | 66.1 | 2.1 | 6.0 | 5.7 | 0.6 | 30.2 | 55.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 1.0 | 3.4 | 1.2 | 0.4 | 2.6 | 91.4 | 1.8 | 5.2 | 3.1 | 0.7 | 10.9 | 78.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.8 | 2.8 | 0.8 | 0.3 | 1.5 | 93.8 | 1.4 | 4.3 | 1.8 | 0.6 | 5.2 | 86.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 1.5 | 2.9 | 2.7 | 0.4 | 20.4 | 72.1 | 1.7 | 4.3 | 5.2 | 0.5 | 27.5 | 60.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 1.6 | 3.7 | 3.4 | 0.5 | 21.2 | 69.6 | 2.1 | 5.1 | 5.3 | 0.5 | 26.6 | 60.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 1.6 | 3.8 | 2.3 | 0.5 | 11.1 | 80.7 | 2.0 | 5.8 | 4.1 | 0.6 | 16.9 | 70.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 1.6 | 3.4 | 1.9 | 0.4 | 9.8 | 83.0 | 1.8 | 5.5 | 3.6 | 0.5 | 14.3 | 74.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 1.5 | 2.5 | 2.7 | 0.4 | 21.1 | 71.8 | 1.7 | 4.0 | 4.5 | 0.5 | 27.7 | 61.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 1.8 | 2.9 | 3.4 | 0.5 | 21.2 | 70.2 | 2.0 | 4.9 | 5.1 | 0.6 | 28.1 | 59.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 1.4 | 3.5 | 1.7 | 0.5 | 10.6 | 82.2 | 2.2 | 5.5 | 4.5 | 0.6 | 15.2 | 72.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 1.4 | 3.2 | 1.3 | 0.4 | 6.7 | 87.0 | 1.8 | 5.5 | 3.5 | 0.6 | 11.0 | 77.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 1.5 | 2.5 | 2.7 | 0.4 | 20.1 | 72.9 | 1.7 | 4.0 | 4.2 | 0.5 | 27.6 | 62.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 1.5 | 2.6 | 2.9 | 0.5 | 20.6 | 72.0 | 1.8 | 4.4 | 4.9 | 0.6 | 27.6 | 60.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 1.3 | 3.2 | 1.9 | 0.4 | 11.9 | 81.2 | 2.1 | 5.2 | 4.4 | 0.6 | 14.7 | 73.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.9 | 2.7 | 1.1 | 0.3 | 7.9 | 87.0 | 1.5 | 5.0 | 2.8 | 0.6 | 10.0 | 80.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 1.7 | 2.1 | 2.4 | 0.4 | 21.0 | 72.4 | 1.7 | 3.7 | 4.1 | 0.5 | 27.6 | 62.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 1.5 | 2.4 | 2.6 | 0.4 | 20.3 | 72.9 | 1.8 | 4.0 | 4.8 | 0.6 | 27.9 | 61.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 1.3 | 2.5 | 2.3 | 0.3 | 17.0 | 76.6 | 2.0 | 4.3 | 4.5 | 0.5 | 20.8 | 67.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 1.4 | 2.6 | 2.0 | 0.3 | 16.5 | 77.2 | 1.9 | 4.7 | 3.8 | 0.6 | 16.4 | 72.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 1.6 | 1.9 | 2.5 | 0.4 | 21.4 | 72.2 | 1.5 | 3.8 | 4.4 | 0.5 | 27.5 | 62.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 1.6 | 2.1 | 2.6 | 0.3 | 21.8 | 71.6 | 1.8 | 3.9 | 4.1 | 0.5 | 28.7 | 61.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 1.3 | 2.6 | 2.5 | 0.4 | 18.9 | 74.3 | 1.7 | 4.0 | 4.5 | 0.5 | 23.2 | 66.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 1.3 | 2.1 | 2.1 | 0.3 | 15.8 | 78.4 | 1.7 | 4.3 | 4.0 | 0.6 | 18.0 | 71.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 1.6 | 2.2 | 2.5 | 0.4 | 20.6 | 72.8 | 1.5 | 3.7 | 4.3 | 0.5 | 26.8 | 63.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 1.5 | 2.3 | 2.6 | 0.4 | 21.1 | 72.2 | 1.8 | 3.8 | 4.1 | 0.5 | 28.1 | 61.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 1.3 | 2.5 | 2.6 | 0.4 | 18.7 | 74.6 | 1.8 | 4.3 | 4.0 | 0.6 | 22.6 | 66.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 1.4 | 2.2 | 1.9 | 0.4 | 16.7 | 77.4 | 1.5 | 4.4 | 3.9 | 0.5 | 18.7 | 70.9 | 3 / 3 |
| SFT, Hard subset | 5k | 1.5 | 1.6 | 2.8 | 0.2 | 22.4 | 71.6 | 1.7 | 3.5 | 4.4 | 0.4 | 27.3 | 62.6 | 3 / 3 |
| SFT, Hard subset | 10k | 1.7 | 1.8 | 2.6 | 0.3 | 21.8 | 71.7 | 1.8 | 3.5 | 4.4 | 0.4 | 27.3 | 62.7 | 3 / 3 |
| SFT, Hard subset | 20k | 1.9 | 2.6 | 3.0 | 0.4 | 21.2 | 71.0 | 1.6 | 3.4 | 4.0 | 0.4 | 24.4 | 66.1 | 3 / 3 |
| SFT, Hard subset | 30k | 1.8 | 2.7 | 3.1 | 0.3 | 19.9 | 72.2 | 1.5 | 3.1 | 3.6 | 0.2 | 21.1 | 70.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 1.9 | 3.9 | 3.0 | 0.5 | 19.0 | 71.7 | 1.7 | 4.4 | 3.7 | 0.5 | 18.5 | 71.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 2.0 | 4.2 | 4.5 | 0.6 | 24.5 | 64.2 | 2.0 | 5.2 | 5.3 | 0.7 | 28.6 | 58.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 1.6 | 4.1 | 3.5 | 0.6 | 17.4 | 72.8 | 1.8 | 4.2 | 4.3 | 0.6 | 19.8 | 69.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 1.4 | 2.9 | 3.0 | 0.4 | 12.5 | 79.8 | 1.6 | 3.0 | 3.1 | 0.2 | 13.2 | 78.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 1.7 | 3.4 | 2.9 | 0.4 | 18.6 | 72.9 | 1.8 | 4.3 | 3.8 | 0.5 | 18.9 | 70.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 1.9 | 3.6 | 4.5 | 0.5 | 27.6 | 61.8 | 1.9 | 4.9 | 5.3 | 0.5 | 30.6 | 56.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 1.7 | 3.3 | 4.4 | 0.6 | 22.0 | 68.0 | 1.8 | 4.1 | 4.7 | 0.5 | 25.8 | 63.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 1.4 | 2.7 | 3.1 | 0.5 | 14.8 | 77.5 | 1.8 | 2.6 | 3.2 | 0.4 | 17.0 | 75.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 1.8 | 3.0 | 3.3 | 0.5 | 25.5 | 66.0 | 1.8 | 4.5 | 5.1 | 0.5 | 30.3 | 57.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 1.8 | 3.6 | 4.5 | 0.5 | 29.8 | 59.8 | 2.0 | 4.9 | 5.3 | 0.5 | 32.6 | 54.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 1.7 | 3.5 | 4.2 | 0.6 | 23.6 | 66.3 | 1.8 | 3.9 | 5.0 | 0.5 | 26.2 | 62.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 1.5 | 2.6 | 3.4 | 0.4 | 17.2 | 74.9 | 1.8 | 2.6 | 3.1 | 0.4 | 18.4 | 73.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 1.7 | 2.5 | 2.9 | 0.5 | 22.5 | 69.8 | 1.7 | 4.2 | 4.8 | 0.5 | 28.9 | 59.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 1.9 | 3.0 | 3.4 | 0.5 | 25.2 | 65.9 | 1.9 | 4.7 | 4.9 | 0.5 | 31.3 | 56.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 1.9 | 3.1 | 4.2 | 0.4 | 26.9 | 63.5 | 1.7 | 4.0 | 4.6 | 0.5 | 30.1 | 59.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.4 | 2.7 | 3.1 | 0.4 | 22.1 | 70.3 | 2.1 | 2.6 | 3.5 | 0.4 | 24.1 | 67.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 1.6 | 2.3 | 3.0 | 0.4 | 22.3 | 70.4 | 1.8 | 4.0 | 4.4 | 0.5 | 28.6 | 60.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 1.9 | 2.8 | 3.2 | 0.4 | 24.6 | 67.0 | 1.8 | 4.4 | 4.7 | 0.5 | 30.5 | 58.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 1.9 | 3.1 | 3.9 | 0.4 | 26.6 | 64.1 | 2.3 | 3.8 | 4.3 | 0.5 | 29.1 | 60.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.4 | 2.5 | 3.1 | 0.4 | 21.3 | 71.4 | 1.8 | 2.8 | 3.4 | 0.3 | 23.1 | 68.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 1.6 | 2.3 | 2.7 | 0.4 | 22.1 | 70.8 | 1.9 | 3.9 | 4.4 | 0.5 | 28.2 | 61.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 1.8 | 2.7 | 3.0 | 0.4 | 22.6 | 69.5 | 1.9 | 4.2 | 4.7 | 0.5 | 28.4 | 60.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 1.8 | 3.2 | 3.4 | 0.5 | 25.8 | 65.3 | 1.7 | 3.9 | 4.4 | 0.5 | 29.4 | 60.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 1.6 | 2.6 | 3.1 | 0.4 | 20.9 | 71.3 | 2.0 | 2.7 | 3.9 | 0.4 | 22.5 | 68.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 1.6 | 1.9 | 2.6 | 0.3 | 21.6 | 72.0 | 1.7 | 3.6 | 4.6 | 0.5 | 27.6 | 62.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 1.7 | 2.4 | 2.6 | 0.4 | 21.2 | 71.8 | 1.7 | 4.0 | 4.4 | 0.5 | 26.4 | 63.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 1.8 | 2.8 | 2.9 | 0.5 | 21.3 | 70.8 | 1.7 | 3.8 | 4.1 | 0.5 | 25.3 | 64.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.6 | 2.4 | 3.0 | 0.3 | 21.2 | 71.5 | 1.8 | 2.9 | 3.7 | 0.4 | 22.9 | 68.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 1.7 | 2.1 | 2.5 | 0.4 | 21.2 | 72.1 | 1.9 | 3.6 | 4.3 | 0.5 | 27.2 | 62.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 1.7 | 2.1 | 2.7 | 0.3 | 21.5 | 71.7 | 1.8 | 4.0 | 4.2 | 0.5 | 26.9 | 62.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 2.0 | 2.5 | 2.8 | 0.4 | 22.1 | 70.2 | 2.1 | 3.3 | 4.4 | 0.5 | 25.7 | 64.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 1.5 | 2.6 | 2.9 | 0.2 | 21.6 | 71.2 | 1.7 | 3.0 | 3.8 | 0.2 | 23.6 | 67.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 1.6 | 2.0 | 2.5 | 0.4 | 20.8 | 72.7 | 1.7 | 3.8 | 4.2 | 0.4 | 27.1 | 62.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 1.6 | 2.3 | 2.6 | 0.4 | 21.7 | 71.3 | 1.7 | 4.0 | 4.3 | 0.4 | 25.8 | 63.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 1.9 | 2.4 | 2.8 | 0.3 | 22.6 | 70.0 | 2.1 | 3.3 | 4.3 | 0.5 | 25.2 | 64.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 1.6 | 2.3 | 3.1 | 0.2 | 21.4 | 71.3 | 1.7 | 2.8 | 3.5 | 0.2 | 23.8 | 68.0 | 3 / 3 |

MDLM:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 1.4 | 2.0 | 2.6 | 0.2 | 24.4 | 69.3 | 2.2 | 4.9 | 5.3 | 0.7 | 37.5 | 49.5 | 1 / 1 |
| SFT, Full data | 5k | 1.4 | 1.9 | 2.7 | 0.3 | 23.5 | 70.2 | 2.3 | 4.9 | 5.4 | 0.8 | 37.5 | 49.2 | 3 / 3 |
| SFT, Full data | 10k | 1.5 | 1.9 | 2.7 | 0.2 | 24.1 | 69.5 | 2.3 | 5.0 | 5.3 | 0.7 | 37.4 | 49.3 | 3 / 3 |
| SFT, Full data | 20k | 1.6 | 2.0 | 2.6 | 0.2 | 24.9 | 68.6 | 2.3 | 4.9 | 5.2 | 0.8 | 37.8 | 49.0 | 3 / 3 |
| SFT, Full data | 30k | 1.5 | 2.0 | 2.6 | 0.3 | 25.4 | 68.2 | 2.2 | 5.0 | 5.4 | 0.7 | 38.1 | 48.6 | 3 / 3 |

AR:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 2.4 | 3.9 | 4.5 | 0.1 | 56.6 | 32.6 | 3.1 | 10.0 | 6.3 | 0.9 | 54.2 | 25.5 | 1 / 1 |
| SFT, Full data | 5k | 2.4 | 3.7 | 4.4 | 0.4 | 57.3 | 31.8 | 3.1 | 10.1 | 6.6 | 0.8 | 53.9 | 25.5 | 3 / 3 |
| SFT, Full data | 10k | 3.0 | 3.8 | 4.5 | 0.4 | 56.4 | 31.9 | 3.2 | 10.1 | 6.6 | 0.8 | 53.9 | 25.3 | 3 / 3 |
| SFT, Full data | 20k | 2.2 | 4.4 | 4.8 | 0.5 | 56.4 | 31.7 | 3.3 | 10.2 | 6.7 | 0.9 | 53.4 | 25.5 | 3 / 3 |
| SFT, Full data | 30k | 2.8 | 4.5 | 4.3 | 0.5 | 56.3 | 31.6 | 3.5 | 10.5 | 6.7 | 0.9 | 52.9 | 25.4 | 3 / 3 |

### `hard_subset`: 2,000 problems of the model's own hard subset

DUO, w = 0.0:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.7 | 97.2 | 0.0 | 0.0 | 0.1 | 0.0 | 5.6 | 94.3 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.1 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 5.6 | 94.1 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.2 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 98.2 | 0.1 | 0.1 | 0.1 | 0.0 | 4.6 | 95.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 1.5 | 98.4 | 0.1 | 0.1 | 0.1 | 0.0 | 3.8 | 96.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.1 | 98.9 | 0.0 | 0.1 | 0.0 | 0.0 | 3.8 | 96.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 1.9 | 98.0 | 0.0 | 0.1 | 0.1 | 0.0 | 3.5 | 96.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | 98.7 | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | 99.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 99.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 99.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 97.9 | 0.0 | 0.2 | 0.0 | 0.0 | 5.5 | 94.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 | 98.6 | 0.0 | 0.1 | 0.0 | 0.0 | 3.0 | 96.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 | 99.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 99.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 99.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 1.6 | 98.4 | 0.0 | 0.1 | 0.0 | 0.0 | 4.3 | 95.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 99.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 99.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.1 | 97.9 | 0.0 | 0.2 | 0.1 | 0.0 | 5.0 | 94.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 1.9 | 98.1 | 0.1 | 0.1 | 0.0 | 0.0 | 4.1 | 95.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 | 98.6 | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | 98.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 1.1 | 98.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 99.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 | 97.8 | 0.0 | 0.2 | 0.1 | 0.0 | 5.0 | 94.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 98.3 | 0.0 | 0.1 | 0.0 | 0.1 | 3.9 | 96.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 99.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 99.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 99.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 99.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 98.2 | 0.0 | 0.1 | 0.0 | 0.0 | 4.7 | 95.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | 99.3 | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 98.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.8 | 97.1 | 0.1 | 0.1 | 0.1 | 0.0 | 6.7 | 93.2 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 3.8 | 96.1 | 0.2 | 0.4 | 0.1 | 0.0 | 8.4 | 90.9 | 3 / 3 |
| SFT, Hard subset | 30k | 0.1 | 0.2 | 0.1 | 0.0 | 4.7 | 94.8 | 0.6 | 0.9 | 0.2 | 0.0 | 10.7 | 87.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 1.9 | 97.9 | 0.1 | 0.1 | 0.1 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.1 | 1.4 | 98.4 | 0.1 | 0.1 | 0.0 | 0.0 | 2.6 | 97.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 1.7 | 98.3 | 0.1 | 0.1 | 0.0 | 0.0 | 4.5 | 95.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.1 | 0.0 | 0.1 | 0.6 | 99.2 | 0.0 | 0.1 | 0.0 | 0.0 | 1.0 | 98.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | 98.7 | 0.0 | 0.1 | 0.0 | 0.0 | 4.6 | 95.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 2.1 | 97.8 | 0.1 | 0.1 | 0.1 | 0.0 | 5.7 | 94.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 2.3 | 97.5 | 0.1 | 0.1 | 0.1 | 0.1 | 5.1 | 94.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.4 | 0.4 | 0.0 | 0.0 | 2.4 | 96.8 | 0.3 | 0.2 | 0.0 | 0.0 | 2.8 | 96.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 0.7 | 0.6 | 0.0 | 0.0 | 1.6 | 97.1 | 0.5 | 0.2 | 0.0 | 0.0 | 1.4 | 97.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 1.9 | 97.9 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.1 | 0.1 | 0.0 | 1.8 | 98.0 | 0.1 | 0.1 | 0.0 | 0.1 | 4.3 | 95.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.2 | 0.0 | 0.0 | 1.9 | 97.7 | 0.0 | 0.2 | 0.0 | 0.0 | 2.1 | 97.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 0.2 | 0.2 | 0.0 | 0.0 | 0.9 | 98.6 | 0.1 | 0.1 | 0.0 | 0.0 | 0.4 | 99.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.1 | 0.0 | 0.1 | 0.0 | 0.0 | 4.7 | 95.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 0.5 | 99.5 | 0.0 | 0.1 | 0.0 | 0.0 | 1.8 | 98.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.2 | 97.7 | 0.1 | 0.1 | 0.1 | 0.0 | 5.6 | 94.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 0.2 | 0.1 | 0.1 | 0.0 | 5.3 | 94.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.2 | 0.2 | 0.0 | 0.0 | 2.7 | 96.9 | 0.3 | 0.2 | 0.1 | 0.0 | 4.5 | 94.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 0.8 | 0.8 | 0.1 | 0.0 | 3.5 | 94.9 | 0.8 | 0.7 | 0.0 | 0.0 | 2.9 | 95.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.4 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 98.0 | 0.1 | 0.1 | 0.0 | 0.1 | 5.2 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.1 | 0.0 | 0.0 | 2.0 | 97.8 | 0.2 | 0.3 | 0.0 | 0.0 | 3.5 | 96.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.2 | 0.3 | 0.0 | 0.0 | 2.1 | 97.3 | 0.3 | 0.2 | 0.0 | 0.0 | 1.8 | 97.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 98.1 | 0.0 | 0.1 | 0.0 | 0.1 | 4.9 | 94.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 1.0 | 99.0 | 0.0 | 0.1 | 0.0 | 0.1 | 2.9 | 97.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 99.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 99.9 | 3 / 3 |

DUO, w = 0.4:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.0 | 0.0 | 5.7 | 94.0 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 3.2 | 96.7 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.3 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 3.5 | 96.4 | 0.1 | 0.1 | 0.0 | 0.0 | 5.9 | 93.9 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 3.2 | 96.7 | 0.1 | 0.2 | 0.0 | 0.0 | 6.1 | 93.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 95.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 1.8 | 98.0 | 0.1 | 0.1 | 0.1 | 0.0 | 4.8 | 94.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 1.2 | 98.7 | 0.1 | 0.0 | 0.0 | 0.0 | 3.3 | 96.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.1 | 0.1 | 0.1 | 0.0 | 5.6 | 94.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 0.5 | 99.4 | 0.1 | 0.0 | 0.0 | 0.0 | 1.4 | 98.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.4 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 94.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 2.0 | 97.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 2.1 | 97.8 | 0.0 | 0.0 | 0.0 | 0.0 | 2.1 | 97.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.0 | 96.9 | 0.1 | 0.0 | 0.0 | 0.0 | 6.8 | 93.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 2.4 | 97.5 | 0.0 | 0.1 | 0.0 | 0.0 | 2.0 | 98.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 98.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.7 | 99.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.3 | 97.6 | 0.1 | 0.1 | 0.1 | 0.1 | 4.6 | 95.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.2 | 98.8 | 0.0 | 0.0 | 0.0 | 0.0 | 1.4 | 98.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 | 99.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 99.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.0 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 3.3 | 96.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.5 | 0.0 | 0.0 | 0.1 | 0.0 | 1.9 | 98.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.9 | 97.0 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.0 | 0.1 | 0.1 | 0.0 | 3.3 | 96.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.4 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.6 | 0.1 | 0.1 | 0.0 | 0.0 | 4.8 | 95.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 0.0 | 0.0 | 0.1 | 0.0 | 3.4 | 96.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 98.3 | 0.0 | 0.1 | 0.0 | 0.0 | 1.8 | 98.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.0 | 0.1 | 0.0 | 5.2 | 94.7 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 3.5 | 96.4 | 0.1 | 0.1 | 0.0 | 0.0 | 6.6 | 93.2 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 4.7 | 95.2 | 0.2 | 0.3 | 0.1 | 0.0 | 7.8 | 91.5 | 3 / 3 |
| SFT, Hard subset | 30k | 0.2 | 0.2 | 0.1 | 0.0 | 6.2 | 93.3 | 0.6 | 0.7 | 0.3 | 0.0 | 10.0 | 88.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.2 | 0.2 | 0.1 | 0.1 | 3.5 | 96.1 | 0.1 | 0.3 | 0.1 | 0.1 | 6.6 | 92.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.1 | 0.4 | 0.1 | 0.0 | 1.2 | 98.2 | 0.1 | 0.6 | 0.1 | 0.0 | 1.3 | 97.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.2 | 0.3 | 0.0 | 0.0 | 0.6 | 98.8 | 0.2 | 0.4 | 0.0 | 0.0 | 0.4 | 99.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.8 | 94.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.1 | 0.0 | 0.1 | 3.4 | 96.3 | 0.1 | 0.3 | 0.0 | 0.1 | 6.3 | 93.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.1 | 99.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 99.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | 99.9 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 99.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.1 | 0.1 | 0.1 | 0.0 | 0.0 | 5.0 | 94.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 0.9 | 99.0 | 0.1 | 0.1 | 0.0 | 0.0 | 3.8 | 95.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 3.2 | 96.6 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.1 | 0.0 | 0.0 | 3.5 | 96.3 | 0.1 | 0.2 | 0.1 | 0.1 | 6.8 | 92.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.5 | 0.9 | 0.1 | 0.0 | 6.0 | 92.4 | 0.7 | 1.2 | 0.1 | 0.0 | 9.5 | 88.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.8 | 4.0 | 0.1 | 0.0 | 7.9 | 86.1 | 2.0 | 5.0 | 0.1 | 0.0 | 10.8 | 82.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.0 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.8 | 94.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.1 | 0.1 | 0.0 | 3.4 | 96.4 | 0.0 | 0.2 | 0.0 | 0.0 | 6.3 | 93.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.6 | 0.7 | 0.1 | 0.0 | 5.0 | 93.6 | 0.5 | 0.9 | 0.1 | 0.0 | 9.0 | 89.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.4 | 3.4 | 0.2 | 0.0 | 8.1 | 86.9 | 1.9 | 3.9 | 0.1 | 0.0 | 11.3 | 82.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.4 | 0.1 | 0.1 | 0.1 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.6 | 0.0 | 0.1 | 0.0 | 0.0 | 5.0 | 94.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 98.1 | 0.1 | 0.1 | 0.0 | 0.0 | 3.5 | 96.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 1.6 | 98.2 | 0.1 | 0.2 | 0.0 | 0.0 | 2.4 | 97.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.7 | 94.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.1 | 0.0 | 0.0 | 0.0 | 3.1 | 96.8 | 0.2 | 0.3 | 0.0 | 0.0 | 6.0 | 93.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.3 | 0.3 | 0.1 | 0.0 | 4.7 | 94.7 | 0.5 | 0.8 | 0.1 | 0.0 | 8.2 | 90.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.2 | 2.2 | 0.2 | 0.0 | 6.3 | 90.2 | 1.4 | 3.4 | 0.1 | 0.0 | 10.3 | 84.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.2 | 96.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 2.7 | 97.2 | 0.1 | 0.2 | 0.0 | 0.0 | 6.7 | 93.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.2 | 0.2 | 0.1 | 0.0 | 4.8 | 94.7 | 0.5 | 0.6 | 0.1 | 0.0 | 8.0 | 90.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.8 | 1.7 | 0.1 | 0.0 | 6.6 | 90.8 | 1.3 | 2.5 | 0.1 | 0.0 | 9.6 | 86.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 2.8 | 97.1 | 0.1 | 0.1 | 0.0 | 0.0 | 5.8 | 94.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.1 | 0.2 | 0.1 | 0.0 | 4.8 | 94.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 1.7 | 98.2 | 0.1 | 0.4 | 0.1 | 0.0 | 3.7 | 95.8 | 3 / 3 |

DUO, w = 0.45:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.0 | 0.0 | 5.8 | 94.0 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 3.2 | 96.7 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 3.3 | 96.7 | 0.1 | 0.0 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 3.3 | 96.6 | 0.1 | 0.2 | 0.0 | 0.0 | 5.8 | 94.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 1.9 | 97.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.6 | 94.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 1.5 | 98.4 | 0.1 | 0.0 | 0.0 | 0.0 | 4.5 | 95.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 95.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 0.8 | 99.1 | 0.1 | 0.1 | 0.0 | 0.1 | 1.9 | 97.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 3.0 | 96.9 | 0.0 | 0.1 | 0.1 | 0.0 | 5.9 | 93.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 97.2 | 0.1 | 0.0 | 0.0 | 0.0 | 2.4 | 97.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.1 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 0.0 | 0.0 | 0.1 | 0.0 | 2.1 | 97.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.1 | 0.0 | 5.5 | 94.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 2.3 | 97.6 | 0.1 | 0.0 | 0.0 | 0.0 | 2.2 | 97.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 98.2 | 0.1 | 0.0 | 0.0 | 0.0 | 0.9 | 99.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.0 | 94.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 94.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.5 | 98.5 | 0.0 | 0.0 | 0.1 | 0.0 | 2.0 | 97.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.9 | 99.1 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 99.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.4 | 0.1 | 0.1 | 0.0 | 0.0 | 4.8 | 95.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 3.5 | 96.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 0.0 | 0.0 | 2.5 | 97.4 | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.0 | 94.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.6 | 0.1 | 0.1 | 0.1 | 0.0 | 3.8 | 96.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | 97.2 | 0.0 | 0.1 | 0.0 | 0.0 | 2.1 | 97.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.9 | 97.1 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.6 | 0.1 | 0.1 | 0.0 | 0.0 | 4.4 | 95.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 98.1 | 0.1 | 0.1 | 0.0 | 0.0 | 3.6 | 96.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.8 | 98.2 | 0.0 | 0.1 | 0.0 | 0.0 | 2.1 | 97.9 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.8 | 94.0 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 3.6 | 96.3 | 0.1 | 0.1 | 0.0 | 0.0 | 6.5 | 93.2 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 4.6 | 95.3 | 0.2 | 0.3 | 0.1 | 0.0 | 7.6 | 91.6 | 3 / 3 |
| SFT, Hard subset | 30k | 0.2 | 0.2 | 0.1 | 0.0 | 6.1 | 93.3 | 0.6 | 0.8 | 0.3 | 0.0 | 10.6 | 87.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.7 | 97.2 | 0.1 | 0.1 | 0.1 | 0.0 | 5.7 | 94.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.2 | 0.2 | 0.1 | 0.1 | 3.8 | 95.7 | 0.1 | 0.2 | 0.1 | 0.0 | 7.6 | 92.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.3 | 0.7 | 0.1 | 0.0 | 2.1 | 96.8 | 0.2 | 0.8 | 0.1 | 0.0 | 2.2 | 96.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.2 | 0.8 | 0.1 | 0.0 | 0.7 | 98.2 | 0.2 | 0.8 | 0.0 | 0.0 | 0.7 | 98.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.6 | 97.4 | 0.1 | 0.1 | 0.0 | 0.0 | 5.6 | 94.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.1 | 0.0 | 0.1 | 3.5 | 96.2 | 0.2 | 0.2 | 0.1 | 0.0 | 6.5 | 93.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 0.3 | 99.6 | 0.0 | 0.1 | 0.0 | 0.0 | 0.3 | 99.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 0.1 | 99.8 | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | 99.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 | 97.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 1.2 | 98.7 | 0.1 | 0.1 | 0.0 | 0.0 | 4.0 | 95.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 3.2 | 96.7 | 0.1 | 0.1 | 0.0 | 0.0 | 5.7 | 94.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 3.7 | 96.2 | 0.1 | 0.2 | 0.1 | 0.1 | 6.6 | 92.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.5 | 0.8 | 0.1 | 0.0 | 6.5 | 92.0 | 0.8 | 1.3 | 0.1 | 0.0 | 8.7 | 89.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.8 | 4.3 | 0.1 | 0.0 | 8.0 | 85.7 | 2.2 | 5.3 | 0.1 | 0.0 | 10.7 | 81.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.0 | 96.8 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.1 | 0.1 | 0.0 | 3.3 | 96.5 | 0.1 | 0.2 | 0.1 | 0.0 | 6.5 | 93.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.5 | 0.8 | 0.1 | 0.0 | 5.1 | 93.5 | 0.4 | 0.9 | 0.1 | 0.0 | 9.1 | 89.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.6 | 3.6 | 0.2 | 0.0 | 8.0 | 86.6 | 1.9 | 4.4 | 0.1 | 0.0 | 11.5 | 82.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.1 | 0.0 | 0.1 | 0.0 | 2.6 | 97.2 | 0.1 | 0.1 | 0.1 | 0.0 | 5.1 | 94.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.4 | 0.0 | 0.1 | 0.0 | 0.0 | 5.3 | 94.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.1 | 0.3 | 0.0 | 0.0 | 3.9 | 95.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 1.9 | 97.9 | 0.2 | 0.2 | 0.0 | 0.0 | 3.1 | 96.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 3.2 | 96.7 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 3.2 | 96.6 | 0.2 | 0.2 | 0.0 | 0.0 | 5.9 | 93.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.3 | 0.3 | 0.1 | 0.0 | 4.6 | 94.7 | 0.5 | 0.9 | 0.1 | 0.0 | 8.1 | 90.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.2 | 1.9 | 0.1 | 0.0 | 5.7 | 91.0 | 1.5 | 3.4 | 0.1 | 0.0 | 10.0 | 85.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.2 | 96.7 | 0.1 | 0.1 | 0.0 | 0.0 | 5.6 | 94.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 2.9 | 97.0 | 0.1 | 0.2 | 0.0 | 0.0 | 6.1 | 93.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.2 | 0.3 | 0.1 | 0.0 | 4.5 | 95.0 | 0.4 | 0.6 | 0.1 | 0.0 | 8.0 | 90.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.8 | 1.7 | 0.1 | 0.0 | 6.6 | 90.8 | 1.4 | 2.5 | 0.1 | 0.0 | 9.7 | 86.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 2.8 | 97.1 | 0.1 | 0.1 | 0.1 | 0.0 | 5.2 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.2 | 0.0 | 0.0 | 5.0 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 2.0 | 97.9 | 0.1 | 0.4 | 0.1 | 0.0 | 4.1 | 95.3 | 3 / 3 |

DUO, w = 0.5:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.0 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.3 | 96.6 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 3.2 | 96.8 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 3.3 | 96.5 | 0.1 | 0.2 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 2.0 | 97.9 | 0.2 | 0.1 | 0.0 | 0.0 | 5.3 | 94.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 2.5 | 97.4 | 0.1 | 0.1 | 0.0 | 0.0 | 5.6 | 94.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 1.6 | 98.3 | 0.1 | 0.1 | 0.1 | 0.1 | 4.7 | 95.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.6 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 95.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 0.9 | 99.0 | 0.1 | 0.1 | 0.0 | 0.0 | 2.6 | 97.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.4 | 94.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 3.0 | 96.9 | 0.0 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.0 | 0.0 | 0.0 | 2.5 | 97.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 | 97.7 | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 98.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.7 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 5.7 | 94.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.0 | 0.0 | 0.0 | 2.6 | 97.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.7 | 98.2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.6 | 99.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.7 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.0 | 94.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.4 | 97.4 | 0.1 | 0.1 | 0.1 | 0.0 | 4.6 | 95.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 1.2 | 98.7 | 0.0 | 0.0 | 0.1 | 0.0 | 2.4 | 97.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.1 | 98.9 | 0.0 | 0.0 | 0.0 | 0.0 | 0.7 | 99.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.0 | 0.1 | 0.0 | 5.3 | 94.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.4 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 94.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.1 | 0.1 | 0.0 | 0.0 | 3.4 | 96.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 2.5 | 97.5 | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 97.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.1 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.6 | 0.0 | 0.2 | 0.1 | 0.0 | 3.7 | 96.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | 97.2 | 0.0 | 0.1 | 0.0 | 0.0 | 2.1 | 97.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.8 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.1 | 0.0 | 4.4 | 95.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 98.0 | 0.1 | 0.1 | 0.0 | 0.0 | 3.7 | 96.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.1 | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SFT, Hard subset | 10k | 0.1 | 0.0 | 0.1 | 0.1 | 3.4 | 96.4 | 0.1 | 0.1 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 4.6 | 95.3 | 0.2 | 0.4 | 0.2 | 0.0 | 7.2 | 92.1 | 3 / 3 |
| SFT, Hard subset | 30k | 0.2 | 0.2 | 0.1 | 0.0 | 6.1 | 93.3 | 0.6 | 0.8 | 0.2 | 0.0 | 10.6 | 87.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.0 | 0.1 | 0.0 | 5.5 | 94.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.1 | 0.1 | 0.0 | 3.8 | 96.0 | 0.1 | 0.2 | 0.1 | 0.0 | 7.2 | 92.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.3 | 0.8 | 0.1 | 0.0 | 2.9 | 95.9 | 0.4 | 1.1 | 0.1 | 0.0 | 3.6 | 94.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.4 | 1.2 | 0.1 | 0.0 | 1.0 | 97.3 | 0.3 | 1.3 | 0.1 | 0.0 | 1.0 | 97.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.1 | 0.0 | 5.4 | 94.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.1 | 0.0 | 0.1 | 3.6 | 96.1 | 0.2 | 0.1 | 0.1 | 0.0 | 6.9 | 92.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.1 | 0.1 | 0.0 | 0.0 | 0.5 | 99.3 | 0.1 | 0.1 | 0.0 | 0.0 | 0.4 | 99.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 0.1 | 99.7 | 0.0 | 0.1 | 0.0 | 0.0 | 0.1 | 99.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 | 97.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.0 | 0.0 | 0.0 | 1.4 | 98.5 | 0.1 | 0.1 | 0.0 | 0.0 | 4.5 | 95.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 3.6 | 96.2 | 0.2 | 0.2 | 0.1 | 0.0 | 6.5 | 93.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.6 | 0.9 | 0.1 | 0.0 | 6.1 | 92.3 | 0.8 | 1.3 | 0.2 | 0.0 | 9.2 | 88.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.9 | 4.2 | 0.1 | 0.0 | 7.8 | 86.0 | 2.3 | 5.6 | 0.1 | 0.0 | 10.4 | 81.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 2.9 | 97.0 | 0.1 | 0.0 | 0.1 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 3.6 | 96.2 | 0.1 | 0.2 | 0.0 | 0.0 | 6.0 | 93.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.5 | 0.7 | 0.1 | 0.0 | 5.3 | 93.3 | 0.4 | 1.1 | 0.2 | 0.0 | 8.6 | 89.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.5 | 3.5 | 0.2 | 0.0 | 8.1 | 86.7 | 1.9 | 4.7 | 0.2 | 0.0 | 11.2 | 82.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 94.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.1 | 0.1 | 0.0 | 0.0 | 2.3 | 97.5 | 0.1 | 0.2 | 0.0 | 0.0 | 4.6 | 95.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.1 | 0.2 | 0.0 | 0.0 | 2.0 | 97.6 | 0.1 | 0.2 | 0.0 | 0.0 | 3.4 | 96.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 3.3 | 96.6 | 0.1 | 0.0 | 0.1 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.1 | 0.0 | 0.0 | 0.1 | 3.6 | 96.2 | 0.2 | 0.1 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.3 | 0.4 | 0.1 | 0.0 | 4.5 | 94.8 | 0.5 | 0.9 | 0.1 | 0.0 | 7.9 | 90.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.1 | 2.0 | 0.1 | 0.0 | 6.3 | 90.3 | 1.5 | 3.4 | 0.1 | 0.0 | 10.3 | 84.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.3 | 96.6 | 0.1 | 0.1 | 0.1 | 0.0 | 5.5 | 94.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 3.0 | 96.9 | 0.1 | 0.2 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.4 | 0.1 | 0.0 | 4.3 | 95.1 | 0.4 | 0.6 | 0.1 | 0.0 | 7.8 | 91.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.8 | 1.6 | 0.1 | 0.0 | 6.7 | 90.8 | 1.2 | 2.7 | 0.2 | 0.0 | 10.2 | 85.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | 97.2 | 0.1 | 0.0 | 0.0 | 0.0 | 5.1 | 94.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 2.6 | 97.3 | 0.2 | 0.2 | 0.1 | 0.1 | 5.0 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 2.0 | 97.9 | 0.1 | 0.4 | 0.1 | 0.0 | 4.1 | 95.2 | 3 / 3 |

DUO, w = 1.0:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 3.1 | 96.8 | 0.1 | 0.0 | 0.0 | 0.0 | 4.8 | 95.1 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.7 | 0.1 | 0.1 | 0.0 | 0.0 | 5.0 | 94.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 95.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 1.8 | 98.0 | 0.1 | 0.1 | 0.0 | 0.0 | 3.8 | 96.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.1 | 0.1 | 0.1 | 0.0 | 0.3 | 99.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 99.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 4.5 | 95.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 1.5 | 98.4 | 0.1 | 0.0 | 0.0 | 0.0 | 3.6 | 96.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.1 | 0.1 | 0.0 | 0.0 | 0.6 | 99.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 99.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 4.3 | 95.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 1.2 | 98.7 | 0.1 | 0.1 | 0.0 | 0.0 | 2.9 | 97.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.3 | 99.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.7 | 97.2 | 0.1 | 0.1 | 0.1 | 0.0 | 3.8 | 96.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 2.5 | 97.4 | 0.1 | 0.1 | 0.1 | 0.0 | 2.4 | 97.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 0.1 | 0.1 | 0.0 | 0.0 | 1.6 | 98.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.0 | 94.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.4 | 97.5 | 0.1 | 0.1 | 0.1 | 0.0 | 3.9 | 96.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.1 | 0.1 | 0.0 | 0.0 | 2.5 | 97.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.5 | 98.5 | 0.1 | 0.0 | 0.0 | 0.0 | 0.9 | 99.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.5 | 97.5 | 0.1 | 0.1 | 0.0 | 0.0 | 4.2 | 95.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 2.2 | 97.7 | 0.1 | 0.1 | 0.0 | 0.0 | 3.8 | 96.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 1.6 | 98.3 | 0.1 | 0.1 | 0.1 | 0.0 | 1.8 | 98.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | 98.7 | 0.1 | 0.1 | 0.0 | 0.0 | 0.8 | 99.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.9 | 97.1 | 0.1 | 0.1 | 0.0 | 0.0 | 4.8 | 95.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.1 | 0.1 | 0.0 | 0.0 | 4.0 | 95.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 | 97.8 | 0.1 | 0.1 | 0.0 | 0.0 | 2.5 | 97.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 0.0 | 0.0 | 2.5 | 97.5 | 0.0 | 0.1 | 0.0 | 0.0 | 1.9 | 98.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.0 | 97.0 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 94.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.8 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 4.2 | 95.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.1 | 97.8 | 0.0 | 0.1 | 0.0 | 0.0 | 3.0 | 96.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 2.3 | 97.7 | 0.0 | 0.1 | 0.0 | 0.0 | 1.6 | 98.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.7 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 4.8 | 95.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 | 97.8 | 0.1 | 0.1 | 0.0 | 0.0 | 3.9 | 95.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 1.9 | 98.0 | 0.1 | 0.0 | 0.1 | 0.0 | 3.2 | 96.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 0.0 | 0.1 | 0.0 | 0.0 | 1.9 | 98.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 3.0 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 3.4 | 96.5 | 0.1 | 0.1 | 0.0 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 4.3 | 95.6 | 0.3 | 0.2 | 0.1 | 0.0 | 6.6 | 92.8 | 3 / 3 |
| SFT, Hard subset | 30k | 0.2 | 0.2 | 0.1 | 0.0 | 5.5 | 94.0 | 0.6 | 0.7 | 0.3 | 0.0 | 8.7 | 89.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.4 | 97.4 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.1 | 0.1 | 0.0 | 3.8 | 95.9 | 0.0 | 0.2 | 0.0 | 0.1 | 5.3 | 94.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.5 | 1.2 | 0.2 | 0.0 | 4.8 | 93.3 | 0.5 | 1.4 | 0.2 | 0.0 | 6.0 | 91.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 1.3 | 4.2 | 0.1 | 0.0 | 3.4 | 90.9 | 1.4 | 6.2 | 0.1 | 0.0 | 4.3 | 87.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.0 | 0.0 | 4.8 | 95.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.1 | 0.0 | 0.1 | 3.7 | 96.0 | 0.1 | 0.3 | 0.0 | 0.0 | 5.5 | 94.1 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.6 | 1.1 | 0.1 | 0.0 | 5.7 | 92.5 | 0.5 | 1.5 | 0.1 | 0.0 | 7.9 | 90.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 1.0 | 3.9 | 0.2 | 0.0 | 3.3 | 91.6 | 1.0 | 5.2 | 0.2 | 0.0 | 4.5 | 89.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.0 | 98.0 | 0.1 | 0.1 | 0.0 | 0.0 | 4.4 | 95.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 1.5 | 98.4 | 0.0 | 0.1 | 0.0 | 0.0 | 3.9 | 96.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 0.4 | 99.5 | 0.1 | 0.2 | 0.1 | 0.0 | 1.6 | 98.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 0.2 | 99.6 | 0.1 | 0.3 | 0.0 | 0.0 | 0.6 | 99.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.0 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 4.7 | 95.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 3.4 | 96.5 | 0.1 | 0.1 | 0.1 | 0.0 | 5.6 | 94.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.4 | 0.8 | 0.1 | 0.0 | 5.8 | 92.9 | 0.5 | 1.1 | 0.1 | 0.0 | 7.0 | 91.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 1.7 | 4.1 | 0.1 | 0.0 | 7.1 | 87.0 | 2.0 | 6.1 | 0.1 | 0.0 | 8.8 | 83.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.9 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 4.9 | 94.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.1 | 0.1 | 0.0 | 3.1 | 96.7 | 0.1 | 0.1 | 0.1 | 0.0 | 4.9 | 94.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.5 | 0.7 | 0.1 | 0.0 | 4.7 | 93.9 | 0.3 | 0.8 | 0.1 | 0.0 | 7.4 | 91.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 1.6 | 3.4 | 0.1 | 0.0 | 7.4 | 87.5 | 1.6 | 4.8 | 0.1 | 0.0 | 9.0 | 84.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.1 | 0.0 | 0.0 | 0.0 | 2.5 | 97.4 | 0.1 | 0.1 | 0.0 | 0.0 | 4.5 | 95.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.1 | 0.0 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.1 | 0.0 | 4.9 | 94.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.1 | 0.1 | 0.1 | 0.0 | 2.5 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 4.4 | 95.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.2 | 0.1 | 0.0 | 0.0 | 2.5 | 97.1 | 0.2 | 0.4 | 0.1 | 0.0 | 4.1 | 95.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.1 | 0.0 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.0 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 2.9 | 97.0 | 0.2 | 0.1 | 0.1 | 0.0 | 4.8 | 94.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.3 | 0.3 | 0.1 | 0.0 | 4.2 | 95.1 | 0.4 | 0.6 | 0.1 | 0.0 | 6.1 | 92.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.2 | 2.1 | 0.1 | 0.0 | 5.6 | 91.0 | 1.3 | 3.3 | 0.2 | 0.0 | 8.2 | 87.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.0 | 96.9 | 0.1 | 0.1 | 0.0 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.1 | 0.1 | 0.0 | 2.9 | 97.0 | 0.1 | 0.1 | 0.1 | 0.0 | 5.3 | 94.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.2 | 0.2 | 0.1 | 0.0 | 4.4 | 95.0 | 0.2 | 0.6 | 0.1 | 0.0 | 6.2 | 92.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.7 | 1.6 | 0.1 | 0.0 | 6.0 | 91.5 | 1.0 | 2.5 | 0.1 | 0.0 | 8.2 | 88.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 2.7 | 97.2 | 0.1 | 0.1 | 0.0 | 0.0 | 4.8 | 95.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.1 | 0.0 | 0.0 | 2.7 | 97.2 | 0.1 | 0.1 | 0.1 | 0.0 | 4.8 | 94.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 2.6 | 97.3 | 0.1 | 0.2 | 0.0 | 0.0 | 4.6 | 95.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.1 | 0.1 | 0.0 | 0.0 | 2.1 | 97.8 | 0.1 | 0.3 | 0.0 | 0.0 | 3.9 | 95.6 | 3 / 3 |

S-FLM:

| configuration | step | e1 cm-label-ast | e1 cm-label-exact | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-label-ast | e2 cm-label-exact | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SFT, Full data | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.8 | 0.0 | 0.0 | 0.1 | 0.0 | 5.1 | 94.7 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.7 | 0.0 | 0.0 | 0.1 | 0.0 | 5.6 | 94.2 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 3.7 | 96.2 | 0.1 | 0.0 | 0.1 | 0.0 | 5.7 | 94.1 | 3 / 3 |
| SFT, Full data | 30k | 0.1 | 0.0 | 0.0 | 0.0 | 3.6 | 96.3 | 0.1 | 0.0 | 0.1 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.1 | 0.0 | 0.1 | 0.0 | 2.2 | 97.7 | 0.0 | 0.1 | 0.1 | 0.0 | 2.3 | 97.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.1 | 0.0 | 0.0 | 1.2 | 98.5 | 0.1 | 0.0 | 0.2 | 0.0 | 3.8 | 95.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.1 | 0.1 | 0.1 | 0.0 | 0.1 | 99.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.1 | 0.1 | 0.0 | 0.0 | 0.1 | 99.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.1 | 0.2 | 0.0 | 2.8 | 97.0 | 0.1 | 0.0 | 0.2 | 0.0 | 4.1 | 95.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.2 | 0.0 | 0.0 | 1.7 | 98.1 | 0.2 | 0.2 | 0.2 | 0.0 | 4.0 | 95.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 99.9 | 0.1 | 0.1 | 0.1 | 0.0 | 0.2 | 99.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.1 | 0.1 | 0.0 | 0.0 | 0.1 | 99.8 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.1 | 0.1 | 0.0 | 4.5 | 95.4 | 0.2 | 0.1 | 0.1 | 0.0 | 6.4 | 93.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.2 | 0.1 | 0.0 | 3.1 | 96.5 | 0.2 | 0.1 | 0.2 | 0.0 | 6.4 | 93.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 99.9 | 0.1 | 0.1 | 0.1 | 0.0 | 0.4 | 99.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 | 0.1 | 0.1 | 0.1 | 0.0 | 0.1 | 99.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.8 | 97.0 | 0.0 | 0.0 | 0.1 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 3.3 | 96.6 | 0.1 | 0.0 | 0.2 | 0.0 | 5.2 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.1 | 0.0 | 0.0 | 0.0 | 1.0 | 98.9 | 0.1 | 0.2 | 0.1 | 0.0 | 1.4 | 98.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 0.7 | 99.2 | 0.2 | 0.1 | 0.1 | 0.0 | 0.9 | 98.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 0.0 | 0.0 | 3.5 | 96.4 | 0.0 | 0.0 | 0.1 | 0.0 | 5.0 | 94.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.5 | 96.4 | 0.1 | 0.1 | 0.1 | 0.0 | 6.0 | 93.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 0.0 | 0.0 | 1.9 | 98.0 | 0.2 | 0.1 | 0.2 | 0.0 | 1.2 | 98.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.1 | 0.0 | 0.0 | 0.0 | 1.1 | 98.8 | 0.2 | 0.1 | 0.1 | 0.0 | 0.5 | 99.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.5 | 96.4 | 0.0 | 0.0 | 0.1 | 0.0 | 5.2 | 94.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 2.9 | 96.9 | 0.1 | 0.1 | 0.2 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.1 | 0.0 | 0.1 | 0.0 | 2.3 | 97.5 | 0.1 | 0.0 | 0.2 | 0.0 | 1.3 | 98.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 0.0 | 1.3 | 98.6 | 0.1 | 0.1 | 0.1 | 0.0 | 0.7 | 99.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 2.9 | 97.0 | 0.0 | 0.0 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.4 | 96.6 | 0.0 | 0.0 | 0.1 | 0.0 | 4.7 | 95.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 2.4 | 97.5 | 0.0 | 0.0 | 0.1 | 0.0 | 2.0 | 97.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 2.2 | 97.7 | 0.1 | 0.1 | 0.1 | 0.0 | 1.4 | 98.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.1 | 0.0 | 0.1 | 0.0 | 2.9 | 96.9 | 0.0 | 0.0 | 0.1 | 0.0 | 5.3 | 94.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 0.1 | 0.0 | 3.2 | 96.6 | 0.1 | 0.1 | 0.1 | 0.0 | 5.5 | 94.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 3.1 | 96.8 | 0.1 | 0.1 | 0.1 | 0.0 | 2.8 | 97.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 2.6 | 97.3 | 0.1 | 0.1 | 0.1 | 0.0 | 1.9 | 97.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.2 | 96.7 | 0.0 | 0.0 | 0.1 | 0.0 | 4.8 | 95.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 0.0 | 3.5 | 96.5 | 0.1 | 0.1 | 0.1 | 0.0 | 5.7 | 94.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.1 | 0.0 | 2.9 | 97.0 | 0.1 | 0.1 | 0.1 | 0.0 | 3.9 | 96.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.1 | 0.0 | 2.8 | 97.1 | 0.0 | 0.1 | 0.1 | 0.0 | 2.4 | 97.5 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.0 | 96.9 | 0.0 | 0.0 | 0.1 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SFT, Hard subset | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 3.9 | 96.0 | 0.1 | 0.1 | 0.1 | 0.0 | 5.5 | 94.2 | 3 / 3 |
| SFT, Hard subset | 20k | 0.3 | 0.3 | 0.0 | 0.0 | 5.3 | 94.1 | 0.3 | 0.4 | 0.1 | 0.0 | 6.6 | 92.6 | 3 / 3 |
| SFT, Hard subset | 30k | 1.1 | 1.4 | 0.1 | 0.0 | 6.1 | 91.3 | 1.2 | 2.1 | 0.1 | 0.0 | 6.2 | 90.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.1 | 0.1 | 0.1 | 0.0 | 2.5 | 97.3 | 0.0 | 0.0 | 0.1 | 0.0 | 2.4 | 97.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.3 | 0.3 | 0.1 | 0.0 | 4.7 | 94.5 | 0.3 | 0.5 | 0.2 | 0.0 | 5.9 | 93.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.9 | 2.3 | 0.1 | 0.0 | 3.0 | 93.7 | 0.9 | 2.1 | 0.1 | 0.0 | 3.5 | 93.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 1.8 | 8.7 | 0.0 | 0.0 | 2.5 | 87.0 | 2.1 | 9.2 | 0.1 | 0.0 | 2.9 | 85.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.1 | 0.1 | 0.1 | 0.0 | 2.2 | 97.5 | 0.1 | 0.0 | 0.1 | 0.0 | 2.4 | 97.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.2 | 0.3 | 0.2 | 0.0 | 5.9 | 93.5 | 0.3 | 0.3 | 0.2 | 0.0 | 7.3 | 91.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.9 | 2.0 | 0.1 | 0.0 | 4.7 | 92.3 | 0.9 | 2.3 | 0.1 | 0.0 | 6.1 | 90.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 1.8 | 8.9 | 0.0 | 0.0 | 3.4 | 85.9 | 2.1 | 9.6 | 0.1 | 0.0 | 3.5 | 84.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 5.3 | 94.5 | 0.1 | 0.1 | 0.1 | 0.0 | 6.9 | 92.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.3 | 0.2 | 0.2 | 0.0 | 6.8 | 92.5 | 0.2 | 0.3 | 0.3 | 0.0 | 8.2 | 91.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 1.1 | 2.2 | 0.1 | 0.0 | 5.6 | 91.1 | 1.1 | 2.1 | 0.1 | 0.0 | 6.5 | 90.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 1.9 | 8.9 | 0.0 | 0.0 | 4.1 | 85.0 | 2.2 | 9.8 | 0.1 | 0.0 | 4.2 | 83.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.1 | 0.0 | 0.1 | 0.0 | 3.8 | 96.1 | 0.1 | 0.1 | 0.1 | 0.0 | 5.9 | 93.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.2 | 0.1 | 0.1 | 0.0 | 5.9 | 93.6 | 0.2 | 0.2 | 0.2 | 0.0 | 8.1 | 91.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.9 | 1.4 | 0.1 | 0.0 | 7.5 | 90.1 | 0.8 | 1.8 | 0.1 | 0.0 | 7.9 | 89.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 2.1 | 6.2 | 0.0 | 0.0 | 8.1 | 83.7 | 2.0 | 7.1 | 0.1 | 0.0 | 7.4 | 83.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.1 | 0.0 | 0.0 | 0.0 | 3.5 | 96.4 | 0.1 | 0.0 | 0.1 | 0.0 | 5.7 | 94.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.3 | 0.1 | 0.2 | 0.0 | 5.8 | 93.6 | 0.2 | 0.2 | 0.1 | 0.0 | 7.7 | 91.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.7 | 1.4 | 0.1 | 0.0 | 7.4 | 90.4 | 0.9 | 1.6 | 0.1 | 0.0 | 8.8 | 88.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 2.1 | 7.0 | 0.0 | 0.0 | 7.6 | 83.4 | 2.1 | 8.2 | 0.1 | 0.0 | 7.1 | 82.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.1 | 0.0 | 0.1 | 0.0 | 3.8 | 96.1 | 0.1 | 0.0 | 0.1 | 0.0 | 6.1 | 93.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.3 | 0.1 | 0.2 | 0.0 | 4.9 | 94.7 | 0.2 | 0.1 | 0.1 | 0.0 | 6.7 | 92.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.6 | 1.4 | 0.1 | 0.0 | 6.7 | 91.2 | 0.7 | 1.9 | 0.1 | 0.0 | 7.8 | 89.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 1.8 | 6.7 | 0.0 | 0.0 | 6.9 | 84.6 | 2.1 | 8.1 | 0.1 | 0.0 | 6.8 | 82.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.1 | 0.0 | 0.1 | 0.0 | 2.7 | 97.1 | 0.0 | 0.0 | 0.1 | 0.0 | 5.5 | 94.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 4.0 | 95.8 | 0.2 | 0.0 | 0.1 | 0.0 | 5.8 | 94.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.3 | 0.5 | 0.1 | 0.0 | 5.7 | 93.5 | 0.7 | 0.8 | 0.1 | 0.0 | 6.7 | 91.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 1.4 | 3.4 | 0.1 | 0.0 | 6.8 | 88.3 | 1.6 | 4.2 | 0.1 | 0.0 | 6.5 | 87.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.6 | 96.3 | 0.0 | 0.1 | 0.1 | 0.0 | 5.7 | 94.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 4.0 | 95.8 | 0.1 | 0.0 | 0.1 | 0.0 | 5.8 | 93.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.3 | 0.4 | 0.1 | 0.0 | 5.5 | 93.7 | 0.5 | 0.8 | 0.1 | 0.0 | 6.7 | 91.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 1.3 | 3.4 | 0.1 | 0.0 | 7.1 | 88.1 | 1.7 | 4.0 | 0.1 | 0.0 | 7.4 | 86.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 0.1 | 0.0 | 3.2 | 96.7 | 0.0 | 0.0 | 0.1 | 0.0 | 5.4 | 94.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.1 | 0.0 | 0.1 | 0.0 | 4.2 | 95.7 | 0.1 | 0.0 | 0.1 | 0.0 | 5.2 | 94.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.4 | 0.7 | 0.1 | 0.0 | 5.5 | 93.3 | 0.5 | 0.7 | 0.1 | 0.0 | 6.7 | 92.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 1.6 | 3.9 | 0.2 | 0.0 | 7.0 | 87.3 | 1.6 | 4.3 | 0.1 | 0.0 | 6.9 | 87.1 | 3 / 3 |

### `gsm8k_test`: the GSM8K test set (1,319 problems)

DUO, w = 0.0:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.1 | 0.0 | 15.5 | 84.4 | 0.2 | 0.0 | 32.4 | 67.4 | 1 / 1 |
| SFT, Full data | 5k | 0.1 | 0.0 | 14.8 | 85.2 | 0.2 | 0.0 | 31.1 | 68.7 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 14.3 | 85.6 | 0.2 | 0.0 | 33.0 | 66.8 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 15.5 | 84.5 | 0.2 | 0.0 | 33.7 | 66.1 | 3 / 3 |
| SFT, Full data | 30k | 0.1 | 0.0 | 16.1 | 83.8 | 0.2 | 0.0 | 34.8 | 65.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 12.1 | 87.9 | 0.2 | 0.0 | 28.4 | 71.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 11.0 | 89.0 | 0.2 | 0.0 | 27.3 | 72.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 9.3 | 90.7 | 0.3 | 0.0 | 26.6 | 73.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 13.3 | 86.7 | 0.3 | 0.0 | 32.3 | 67.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.0 | 11.0 | 89.0 | 0.1 | 0.0 | 22.3 | 77.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 5.6 | 94.4 | 0.1 | 0.0 | 3.3 | 96.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 2.5 | 97.5 | 0.0 | 0.0 | 1.8 | 98.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 13.0 | 87.0 | 0.3 | 0.0 | 31.7 | 68.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 9.9 | 90.1 | 0.1 | 0.0 | 21.0 | 78.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.0 | 0.0 | 2.2 | 97.8 | 0.0 | 0.0 | 1.0 | 99.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 1.1 | 98.9 | 0.0 | 0.0 | 0.2 | 99.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 11.4 | 88.6 | 0.3 | 0.0 | 30.8 | 68.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 1.3 | 98.7 | 0.0 | 0.0 | 4.3 | 95.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 12.4 | 87.6 | 0.3 | 0.0 | 32.2 | 67.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 11.4 | 88.6 | 0.3 | 0.0 | 26.9 | 72.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 7.6 | 92.4 | 0.1 | 0.0 | 6.9 | 93.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 5.6 | 94.4 | 0.0 | 0.0 | 3.7 | 96.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.1 | 0.0 | 12.7 | 87.3 | 0.2 | 0.0 | 32.8 | 67.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 11.1 | 88.9 | 0.2 | 0.0 | 26.1 | 73.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.0 | 0.0 | 6.4 | 93.6 | 0.1 | 0.0 | 5.0 | 94.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.1 | 0.0 | 3.4 | 96.6 | 0.0 | 0.0 | 1.7 | 98.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.1 | 0.0 | 11.7 | 88.2 | 0.2 | 0.0 | 30.6 | 69.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 4.3 | 95.7 | 0.1 | 0.0 | 10.6 | 89.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.1 | 99.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SFT, Hard subset | 5k | 0.1 | 0.0 | 14.4 | 85.5 | 0.2 | 0.0 | 31.4 | 68.4 | 3 / 3 |
| SFT, Hard subset | 10k | 0.1 | 0.0 | 15.0 | 84.9 | 0.2 | 0.0 | 32.0 | 67.9 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 14.8 | 85.1 | 0.2 | 0.0 | 32.4 | 67.4 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 15.7 | 84.3 | 0.1 | 0.0 | 31.4 | 68.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 14.7 | 85.3 | 0.3 | 0.0 | 32.3 | 67.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.0 | 10.1 | 89.8 | 0.2 | 0.0 | 16.5 | 83.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 12.8 | 87.2 | 0.3 | 0.0 | 30.1 | 69.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 4.5 | 95.5 | 0.0 | 0.0 | 8.2 | 91.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 10.6 | 89.4 | 0.2 | 0.0 | 28.4 | 71.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 14.5 | 85.5 | 0.4 | 0.0 | 32.5 | 67.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 13.9 | 86.1 | 0.2 | 0.0 | 28.0 | 71.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.1 | 0.0 | 9.4 | 90.5 | 0.0 | 0.0 | 8.9 | 91.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 7.1 | 92.9 | 0.0 | 0.0 | 2.6 | 97.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 13.3 | 86.7 | 0.3 | 0.0 | 31.6 | 68.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.0 | 12.5 | 87.4 | 0.2 | 0.0 | 27.3 | 72.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.0 | 0.0 | 6.4 | 93.6 | 0.0 | 0.0 | 5.6 | 94.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 3.7 | 96.3 | 0.0 | 0.0 | 0.5 | 99.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 11.9 | 88.1 | 0.2 | 0.0 | 30.6 | 69.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 4.2 | 95.8 | 0.1 | 0.0 | 11.4 | 88.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 0.2 | 99.8 | 0.0 | 0.0 | 0.1 | 99.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.1 | 0.0 | 13.8 | 86.2 | 0.4 | 0.0 | 32.7 | 66.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 13.0 | 86.9 | 0.2 | 0.0 | 30.1 | 69.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.1 | 0.0 | 11.1 | 88.8 | 0.0 | 0.0 | 14.6 | 85.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 10.3 | 89.6 | 0.0 | 0.0 | 5.2 | 94.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.1 | 0.0 | 13.7 | 86.2 | 0.3 | 0.0 | 32.9 | 66.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 11.8 | 88.2 | 0.3 | 0.0 | 29.3 | 70.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 7.3 | 92.6 | 0.1 | 0.0 | 11.2 | 88.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 4.6 | 95.4 | 0.0 | 0.0 | 2.7 | 97.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.1 | 0.0 | 12.8 | 87.1 | 0.2 | 0.0 | 31.4 | 68.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 6.4 | 93.6 | 0.2 | 0.0 | 16.7 | 83.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 0.4 | 99.6 | 0.0 | 0.0 | 0.6 | 99.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 0.1 | 99.9 | 0.0 | 0.0 | 0.2 | 99.8 | 3 / 3 |

DUO, w = 0.4:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.0 | 0.0 | 18.5 | 81.5 | 0.2 | 0.0 | 31.2 | 68.6 | 1 / 1 |
| SFT, Full data | 5k | 0.0 | 0.0 | 18.2 | 81.8 | 0.2 | 0.0 | 30.4 | 69.4 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 17.2 | 82.8 | 0.2 | 0.0 | 31.7 | 68.1 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 18.8 | 81.2 | 0.2 | 0.0 | 32.0 | 67.8 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 18.7 | 81.3 | 0.2 | 0.0 | 33.4 | 66.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 16.8 | 83.2 | 0.3 | 0.0 | 33.7 | 66.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 11.9 | 88.1 | 0.1 | 0.0 | 28.5 | 71.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 16.6 | 83.4 | 0.3 | 0.0 | 33.5 | 66.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 10.3 | 89.7 | 0.1 | 0.0 | 25.4 | 74.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 15.0 | 85.0 | 0.2 | 0.0 | 31.5 | 68.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 4.6 | 95.4 | 0.1 | 0.0 | 11.8 | 88.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 17.7 | 82.3 | 0.2 | 0.0 | 32.7 | 67.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.0 | 16.5 | 83.5 | 0.2 | 0.0 | 34.5 | 65.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 12.0 | 88.0 | 0.1 | 0.0 | 16.9 | 83.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 8.4 | 91.5 | 0.0 | 0.0 | 10.8 | 89.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 17.7 | 82.3 | 0.3 | 0.0 | 33.4 | 66.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 16.4 | 83.6 | 0.2 | 0.0 | 35.3 | 64.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 12.2 | 87.7 | 0.1 | 0.0 | 15.1 | 84.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 8.8 | 91.2 | 0.0 | 0.0 | 5.8 | 94.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 16.7 | 83.3 | 0.2 | 0.0 | 31.4 | 68.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 13.1 | 86.9 | 0.2 | 0.0 | 29.4 | 70.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 4.7 | 95.3 | 0.1 | 0.0 | 9.7 | 90.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 3.3 | 96.7 | 0.0 | 0.0 | 3.8 | 96.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 16.7 | 83.3 | 0.2 | 0.0 | 32.1 | 67.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 15.8 | 84.2 | 0.3 | 0.0 | 34.2 | 65.6 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 12.3 | 87.7 | 0.3 | 0.0 | 20.3 | 79.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 11.7 | 88.2 | 0.2 | 0.0 | 12.3 | 87.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 16.9 | 83.1 | 0.2 | 0.0 | 32.1 | 67.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 15.7 | 84.3 | 0.3 | 0.0 | 33.6 | 66.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 13.2 | 86.7 | 0.3 | 0.0 | 22.8 | 77.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.1 | 0.0 | 11.6 | 88.3 | 0.3 | 0.0 | 12.2 | 87.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 16.7 | 83.3 | 0.2 | 0.0 | 31.3 | 68.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 15.2 | 84.8 | 0.3 | 0.0 | 29.9 | 69.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 9.1 | 90.9 | 0.1 | 0.0 | 20.4 | 79.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 8.2 | 91.8 | 0.1 | 0.0 | 14.3 | 85.7 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 17.1 | 82.9 | 0.2 | 0.0 | 29.9 | 69.9 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.0 | 17.1 | 82.9 | 0.2 | 0.0 | 30.8 | 69.0 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 18.1 | 81.9 | 0.1 | 0.0 | 30.3 | 69.6 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 18.3 | 81.7 | 0.1 | 0.0 | 29.4 | 70.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 19.1 | 80.9 | 0.3 | 0.0 | 33.2 | 66.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.0 | 23.0 | 77.0 | 0.2 | 0.0 | 37.6 | 62.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.1 | 0.0 | 7.9 | 92.0 | 0.0 | 0.0 | 8.1 | 91.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 2.5 | 97.5 | 0.0 | 0.0 | 2.2 | 97.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 18.9 | 81.1 | 0.2 | 0.0 | 32.8 | 67.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.0 | 21.8 | 78.2 | 0.3 | 0.0 | 35.4 | 64.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.7 | 99.3 | 0.0 | 0.0 | 0.5 | 99.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.1 | 99.9 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 15.6 | 84.4 | 0.3 | 0.0 | 32.1 | 67.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.0 | 8.4 | 91.5 | 0.2 | 0.0 | 23.0 | 76.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 18.2 | 81.8 | 0.2 | 0.0 | 32.9 | 66.9 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 20.1 | 79.9 | 0.3 | 0.0 | 36.3 | 63.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.1 | 0.0 | 23.4 | 76.5 | 0.2 | 0.0 | 36.1 | 63.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 24.8 | 75.2 | 0.1 | 0.0 | 31.1 | 68.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 17.7 | 82.3 | 0.2 | 0.0 | 32.8 | 67.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.0 | 20.3 | 79.6 | 0.2 | 0.0 | 36.1 | 63.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 23.5 | 76.4 | 0.2 | 0.0 | 34.8 | 65.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 25.9 | 74.1 | 0.1 | 0.0 | 28.8 | 71.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 16.8 | 83.2 | 0.2 | 0.0 | 32.2 | 67.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 14.4 | 85.6 | 0.3 | 0.0 | 31.5 | 68.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 8.6 | 91.3 | 0.1 | 0.0 | 19.1 | 80.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 6.1 | 93.9 | 0.1 | 0.0 | 10.4 | 89.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 17.7 | 82.3 | 0.2 | 0.0 | 32.1 | 67.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 17.4 | 82.6 | 0.2 | 0.0 | 33.1 | 66.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.1 | 0.0 | 18.5 | 81.4 | 0.1 | 0.0 | 32.2 | 67.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 21.2 | 78.8 | 0.1 | 0.0 | 28.6 | 71.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 18.0 | 82.0 | 0.1 | 0.0 | 32.3 | 67.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 16.8 | 83.2 | 0.2 | 0.0 | 31.5 | 68.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 17.8 | 82.1 | 0.2 | 0.0 | 32.3 | 67.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 19.0 | 81.0 | 0.1 | 0.0 | 27.1 | 72.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 17.6 | 82.4 | 0.2 | 0.0 | 31.4 | 68.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 14.2 | 85.8 | 0.3 | 0.0 | 30.8 | 68.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 10.3 | 89.7 | 0.2 | 0.0 | 23.7 | 76.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 8.0 | 92.0 | 0.1 | 0.0 | 17.3 | 82.7 | 3 / 3 |

DUO, w = 0.45:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.0 | 0.0 | 18.3 | 81.7 | 0.2 | 0.0 | 30.7 | 69.1 | 1 / 1 |
| SFT, Full data | 5k | 0.0 | 0.0 | 18.0 | 82.0 | 0.2 | 0.0 | 30.3 | 69.5 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 17.1 | 82.9 | 0.2 | 0.0 | 31.6 | 68.2 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 18.8 | 81.2 | 0.2 | 0.0 | 31.8 | 68.1 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 18.6 | 81.4 | 0.2 | 0.0 | 32.8 | 67.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 17.0 | 83.0 | 0.3 | 0.0 | 33.1 | 66.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 12.8 | 87.2 | 0.1 | 0.0 | 31.9 | 68.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 16.6 | 83.4 | 0.3 | 0.0 | 33.6 | 66.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 11.0 | 89.0 | 0.0 | 0.0 | 28.4 | 71.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 14.9 | 85.1 | 0.2 | 0.0 | 31.5 | 68.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 6.7 | 93.3 | 0.1 | 0.0 | 18.5 | 81.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 17.5 | 82.5 | 0.2 | 0.0 | 32.8 | 67.1 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.0 | 16.6 | 83.4 | 0.2 | 0.0 | 34.2 | 65.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 11.9 | 88.1 | 0.2 | 0.0 | 18.1 | 81.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 8.4 | 91.6 | 0.0 | 0.0 | 12.3 | 87.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 17.5 | 82.5 | 0.3 | 0.0 | 33.8 | 65.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 16.6 | 83.4 | 0.2 | 0.0 | 35.2 | 64.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 12.2 | 87.7 | 0.2 | 0.0 | 15.6 | 84.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 9.1 | 90.9 | 0.1 | 0.0 | 6.5 | 93.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 16.9 | 83.1 | 0.2 | 0.0 | 31.2 | 68.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 13.7 | 86.3 | 0.2 | 0.0 | 30.9 | 68.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 6.0 | 94.0 | 0.1 | 0.0 | 12.3 | 87.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 4.1 | 95.9 | 0.0 | 0.0 | 4.8 | 95.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 16.8 | 83.2 | 0.2 | 0.0 | 31.9 | 67.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 15.8 | 84.2 | 0.3 | 0.0 | 33.8 | 65.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 12.5 | 87.5 | 0.3 | 0.0 | 21.7 | 78.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 11.8 | 88.1 | 0.2 | 0.0 | 13.5 | 86.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 17.1 | 82.9 | 0.2 | 0.0 | 31.7 | 68.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 15.9 | 84.1 | 0.2 | 0.0 | 33.4 | 66.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 13.2 | 86.8 | 0.3 | 0.0 | 23.7 | 76.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.1 | 0.0 | 11.8 | 88.1 | 0.2 | 0.0 | 12.9 | 86.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 16.8 | 83.2 | 0.2 | 0.0 | 31.1 | 68.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 15.7 | 84.3 | 0.3 | 0.0 | 29.9 | 69.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 10.1 | 89.9 | 0.1 | 0.0 | 22.5 | 77.4 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 9.1 | 90.8 | 0.1 | 0.0 | 16.0 | 83.9 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 16.9 | 83.1 | 0.2 | 0.0 | 29.8 | 70.0 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.0 | 16.9 | 83.1 | 0.2 | 0.0 | 30.7 | 69.2 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 17.9 | 82.1 | 0.1 | 0.0 | 30.0 | 69.9 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 18.3 | 81.7 | 0.1 | 0.0 | 29.3 | 70.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 19.0 | 81.0 | 0.3 | 0.0 | 33.4 | 66.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.0 | 23.7 | 76.2 | 0.2 | 0.0 | 38.3 | 61.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 11.0 | 88.9 | 0.1 | 0.0 | 12.6 | 87.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 4.1 | 95.9 | 0.0 | 0.0 | 4.0 | 96.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 18.8 | 81.2 | 0.2 | 0.0 | 33.2 | 66.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.0 | 22.4 | 77.5 | 0.3 | 0.0 | 36.4 | 63.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 1.4 | 98.6 | 0.0 | 0.0 | 1.5 | 98.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.4 | 99.6 | 0.0 | 0.0 | 0.2 | 99.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 15.8 | 84.2 | 0.3 | 0.0 | 32.3 | 67.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.0 | 9.5 | 90.4 | 0.2 | 0.0 | 26.5 | 73.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 18.4 | 81.6 | 0.2 | 0.0 | 32.6 | 67.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 20.1 | 79.8 | 0.3 | 0.0 | 35.4 | 64.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.1 | 0.0 | 23.7 | 76.2 | 0.2 | 0.0 | 36.3 | 63.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 24.6 | 75.4 | 0.1 | 0.0 | 30.9 | 69.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 17.9 | 82.1 | 0.2 | 0.0 | 32.8 | 67.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.0 | 20.8 | 79.1 | 0.2 | 0.0 | 36.0 | 63.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 23.8 | 76.1 | 0.2 | 0.0 | 34.6 | 65.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 26.6 | 73.3 | 0.1 | 0.0 | 30.3 | 69.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 17.0 | 83.0 | 0.2 | 0.0 | 32.5 | 67.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 14.8 | 85.2 | 0.3 | 0.0 | 31.4 | 68.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.1 | 0.0 | 10.5 | 89.4 | 0.2 | 0.0 | 21.1 | 78.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 7.4 | 92.6 | 0.1 | 0.0 | 12.7 | 87.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 17.8 | 82.2 | 0.2 | 0.0 | 32.0 | 67.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 17.3 | 82.7 | 0.2 | 0.0 | 32.7 | 67.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.1 | 0.0 | 18.8 | 81.1 | 0.1 | 0.0 | 31.9 | 68.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 21.2 | 78.8 | 0.1 | 0.0 | 29.6 | 70.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 18.0 | 82.0 | 0.1 | 0.0 | 31.7 | 68.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 17.1 | 82.9 | 0.2 | 0.0 | 32.0 | 67.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 18.0 | 81.9 | 0.2 | 0.0 | 32.3 | 67.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 19.7 | 80.3 | 0.1 | 0.0 | 27.1 | 72.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 18.0 | 82.0 | 0.2 | 0.0 | 31.3 | 68.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 14.7 | 85.3 | 0.2 | 0.0 | 30.5 | 69.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 10.7 | 89.3 | 0.2 | 0.0 | 25.2 | 74.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 9.1 | 90.9 | 0.1 | 0.0 | 18.4 | 81.5 | 3 / 3 |

DUO, w = 0.5:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.0 | 0.0 | 18.3 | 81.7 | 0.2 | 0.0 | 30.3 | 69.5 | 1 / 1 |
| SFT, Full data | 5k | 0.0 | 0.0 | 17.9 | 82.1 | 0.2 | 0.0 | 30.2 | 69.6 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 16.9 | 83.1 | 0.2 | 0.0 | 31.5 | 68.3 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 18.6 | 81.4 | 0.2 | 0.0 | 31.6 | 68.2 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 18.4 | 81.6 | 0.2 | 0.0 | 32.8 | 67.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 17.0 | 83.0 | 0.3 | 0.0 | 33.1 | 66.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 13.1 | 86.9 | 0.1 | 0.0 | 32.4 | 67.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 16.6 | 83.4 | 0.3 | 0.0 | 33.5 | 66.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 12.1 | 87.9 | 0.1 | 0.0 | 29.9 | 69.9 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 15.0 | 85.0 | 0.2 | 0.0 | 31.1 | 68.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 8.2 | 91.7 | 0.2 | 0.0 | 22.6 | 77.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 17.8 | 82.2 | 0.2 | 0.0 | 32.0 | 67.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.0 | 16.6 | 83.4 | 0.2 | 0.0 | 33.6 | 66.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 12.0 | 87.9 | 0.2 | 0.0 | 19.1 | 80.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 8.5 | 91.5 | 0.0 | 0.0 | 12.7 | 87.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 17.6 | 82.4 | 0.3 | 0.0 | 33.0 | 66.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 16.6 | 83.4 | 0.2 | 0.0 | 34.5 | 65.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 12.1 | 87.8 | 0.1 | 0.0 | 17.0 | 82.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 9.1 | 90.9 | 0.1 | 0.0 | 7.0 | 92.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 17.0 | 83.0 | 0.2 | 0.0 | 31.1 | 68.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 14.3 | 85.7 | 0.3 | 0.0 | 29.5 | 70.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 7.3 | 92.7 | 0.0 | 0.0 | 15.0 | 85.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 5.0 | 95.0 | 0.0 | 0.0 | 6.0 | 94.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 17.2 | 82.8 | 0.2 | 0.0 | 31.8 | 68.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 15.9 | 84.1 | 0.3 | 0.0 | 32.6 | 67.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 12.7 | 87.3 | 0.2 | 0.0 | 23.1 | 76.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 11.9 | 88.0 | 0.2 | 0.0 | 14.6 | 85.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 17.5 | 82.5 | 0.2 | 0.0 | 31.7 | 68.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 16.0 | 84.0 | 0.2 | 0.0 | 33.1 | 66.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 13.1 | 86.8 | 0.2 | 0.0 | 24.7 | 75.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.1 | 0.0 | 11.7 | 88.2 | 0.2 | 0.0 | 14.8 | 85.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 16.9 | 83.1 | 0.2 | 0.0 | 30.8 | 69.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 16.0 | 84.0 | 0.3 | 0.0 | 30.2 | 69.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 10.6 | 89.4 | 0.1 | 0.0 | 24.1 | 75.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 9.9 | 90.1 | 0.1 | 0.0 | 17.1 | 82.8 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 16.5 | 83.5 | 0.2 | 0.0 | 29.7 | 70.0 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.0 | 16.8 | 83.2 | 0.2 | 0.0 | 30.5 | 69.3 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 17.8 | 82.2 | 0.1 | 0.0 | 29.5 | 70.4 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 18.2 | 81.8 | 0.1 | 0.0 | 29.2 | 70.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 19.1 | 80.9 | 0.2 | 0.0 | 33.8 | 65.9 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.0 | 24.3 | 75.6 | 0.2 | 0.0 | 38.0 | 61.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 14.2 | 85.8 | 0.2 | 0.0 | 17.2 | 82.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.1 | 0.0 | 6.1 | 93.8 | 0.0 | 0.0 | 6.4 | 93.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 18.9 | 81.1 | 0.2 | 0.0 | 32.8 | 67.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.0 | 22.8 | 77.1 | 0.2 | 0.0 | 36.7 | 63.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 2.9 | 97.1 | 0.0 | 0.0 | 3.0 | 97.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.8 | 99.2 | 0.0 | 0.0 | 0.8 | 99.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 15.9 | 84.1 | 0.3 | 0.0 | 32.6 | 67.1 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.0 | 10.5 | 89.5 | 0.2 | 0.0 | 28.3 | 71.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 18.5 | 81.5 | 0.2 | 0.0 | 32.1 | 67.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 20.2 | 79.7 | 0.3 | 0.0 | 34.5 | 65.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.1 | 0.0 | 23.9 | 76.0 | 0.2 | 0.0 | 36.7 | 63.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 24.7 | 75.3 | 0.1 | 0.0 | 31.1 | 68.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 18.1 | 81.9 | 0.2 | 0.0 | 32.0 | 67.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.0 | 20.7 | 79.2 | 0.2 | 0.0 | 35.5 | 64.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 24.1 | 75.9 | 0.2 | 0.0 | 34.6 | 65.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 26.9 | 73.1 | 0.2 | 0.0 | 32.2 | 67.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 17.1 | 82.9 | 0.2 | 0.0 | 32.0 | 67.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 15.1 | 84.9 | 0.4 | 0.0 | 30.5 | 69.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.1 | 0.0 | 11.8 | 88.1 | 0.2 | 0.0 | 23.6 | 76.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 9.1 | 90.9 | 0.1 | 0.0 | 14.8 | 85.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 17.9 | 82.1 | 0.2 | 0.0 | 31.7 | 68.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 17.2 | 82.8 | 0.2 | 0.0 | 31.8 | 68.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.1 | 0.0 | 18.8 | 81.2 | 0.1 | 0.0 | 31.8 | 68.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 21.2 | 78.7 | 0.1 | 0.0 | 29.1 | 70.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 18.2 | 81.8 | 0.1 | 0.0 | 31.3 | 68.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 17.1 | 82.9 | 0.2 | 0.0 | 31.7 | 68.1 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 18.0 | 81.9 | 0.2 | 0.0 | 32.0 | 67.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 20.0 | 80.0 | 0.1 | 0.0 | 28.5 | 71.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 18.1 | 81.9 | 0.2 | 0.0 | 30.6 | 69.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 14.9 | 85.1 | 0.2 | 0.0 | 30.8 | 69.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 11.3 | 88.7 | 0.2 | 0.0 | 26.0 | 73.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 10.0 | 90.0 | 0.0 | 0.0 | 19.7 | 80.3 | 3 / 3 |

DUO, w = 1.0:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.0 | 0.0 | 17.3 | 82.7 | 0.2 | 0.0 | 28.6 | 71.3 | 1 / 1 |
| SFT, Full data | 5k | 0.0 | 0.0 | 16.9 | 83.1 | 0.2 | 0.0 | 27.6 | 72.2 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 16.1 | 83.9 | 0.2 | 0.0 | 28.9 | 71.0 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 17.5 | 82.5 | 0.2 | 0.0 | 29.5 | 70.3 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 17.6 | 82.4 | 0.2 | 0.0 | 30.1 | 69.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 16.2 | 83.8 | 0.2 | 0.0 | 28.8 | 71.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.0 | 0.0 | 12.0 | 88.0 | 0.1 | 0.0 | 28.4 | 71.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 0.1 | 99.9 | 0.1 | 0.0 | 7.8 | 92.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 1.9 | 98.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 15.9 | 84.1 | 0.2 | 0.0 | 28.4 | 71.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.0 | 0.0 | 12.2 | 87.8 | 0.1 | 0.0 | 27.2 | 72.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 0.1 | 99.9 | 0.1 | 0.0 | 7.4 | 92.5 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 1.0 | 99.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 14.1 | 85.9 | 0.2 | 0.0 | 28.4 | 71.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.0 | 0.0 | 10.1 | 89.9 | 0.1 | 0.0 | 25.8 | 74.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 0.1 | 99.9 | 0.1 | 0.0 | 4.6 | 95.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.2 | 99.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 16.8 | 83.2 | 0.2 | 0.0 | 28.1 | 71.7 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.0 | 0.0 | 16.2 | 83.8 | 0.1 | 0.0 | 27.9 | 72.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 11.1 | 88.8 | 0.2 | 0.0 | 19.3 | 80.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 7.6 | 92.3 | 0.0 | 0.0 | 12.6 | 87.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 16.7 | 83.3 | 0.2 | 0.0 | 28.0 | 71.8 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 15.8 | 84.2 | 0.3 | 0.0 | 27.7 | 72.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 10.9 | 89.0 | 0.3 | 0.0 | 20.6 | 79.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 7.9 | 92.1 | 0.1 | 0.0 | 13.4 | 86.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 16.0 | 84.0 | 0.2 | 0.0 | 27.3 | 72.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 13.8 | 86.2 | 0.2 | 0.0 | 26.0 | 73.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 9.2 | 90.8 | 0.2 | 0.0 | 20.6 | 79.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 6.2 | 93.8 | 0.1 | 0.0 | 11.6 | 88.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 16.6 | 83.4 | 0.2 | 0.0 | 28.0 | 71.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 15.3 | 84.7 | 0.2 | 0.0 | 27.3 | 72.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 12.2 | 87.8 | 0.2 | 0.0 | 19.7 | 80.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 10.9 | 89.0 | 0.1 | 0.0 | 15.1 | 84.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 16.8 | 83.2 | 0.2 | 0.0 | 27.6 | 72.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 15.5 | 84.5 | 0.2 | 0.0 | 27.8 | 72.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 12.6 | 87.3 | 0.2 | 0.0 | 22.0 | 77.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.1 | 0.0 | 11.0 | 88.9 | 0.2 | 0.0 | 17.1 | 82.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 16.2 | 83.8 | 0.2 | 0.0 | 27.7 | 72.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 15.4 | 84.6 | 0.2 | 0.0 | 26.6 | 73.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 11.0 | 89.0 | 0.2 | 0.0 | 21.9 | 77.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 9.5 | 90.4 | 0.1 | 0.0 | 17.2 | 82.7 | 3 / 3 |
| SFT, Hard subset | 5k | 0.0 | 0.0 | 15.4 | 84.6 | 0.1 | 0.0 | 27.0 | 72.9 | 3 / 3 |
| SFT, Hard subset | 10k | 0.0 | 0.0 | 16.0 | 84.0 | 0.1 | 0.0 | 27.6 | 72.3 | 3 / 3 |
| SFT, Hard subset | 20k | 0.0 | 0.0 | 16.5 | 83.5 | 0.1 | 0.0 | 27.4 | 72.5 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 17.3 | 82.7 | 0.1 | 0.0 | 26.5 | 73.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 18.2 | 81.8 | 0.2 | 0.0 | 29.4 | 70.5 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.0 | 22.8 | 77.1 | 0.1 | 0.0 | 31.3 | 68.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.1 | 0.0 | 21.6 | 78.4 | 0.1 | 0.0 | 26.8 | 73.1 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 14.6 | 85.3 | 0.1 | 0.0 | 18.5 | 81.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 17.9 | 82.1 | 0.2 | 0.0 | 29.1 | 70.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.0 | 23.1 | 76.9 | 0.2 | 0.0 | 31.3 | 68.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.1 | 0.0 | 23.2 | 76.6 | 0.2 | 0.0 | 29.1 | 70.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 13.7 | 86.3 | 0.1 | 0.0 | 17.4 | 82.4 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 15.6 | 84.4 | 0.3 | 0.0 | 28.9 | 70.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.0 | 11.8 | 88.1 | 0.2 | 0.0 | 25.8 | 74.0 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.1 | 0.0 | 3.9 | 96.1 | 0.2 | 0.0 | 14.7 | 85.1 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 1.4 | 98.6 | 0.1 | 0.0 | 4.5 | 95.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 17.3 | 82.7 | 0.2 | 0.0 | 28.4 | 71.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 19.5 | 80.4 | 0.2 | 0.0 | 28.7 | 71.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.1 | 0.0 | 23.2 | 76.7 | 0.1 | 0.0 | 29.2 | 70.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 23.3 | 76.6 | 0.1 | 0.0 | 25.7 | 74.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 16.7 | 83.3 | 0.2 | 0.0 | 28.6 | 71.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.1 | 0.0 | 19.6 | 80.4 | 0.2 | 0.0 | 28.8 | 71.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 23.3 | 76.6 | 0.2 | 0.0 | 29.7 | 70.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 0.0 | 0.0 | 24.9 | 75.0 | 0.1 | 0.0 | 29.3 | 70.7 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 16.2 | 83.8 | 0.2 | 0.0 | 28.2 | 71.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.0 | 0.0 | 14.5 | 85.5 | 0.2 | 0.0 | 28.0 | 71.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.1 | 0.0 | 14.1 | 85.8 | 0.1 | 0.0 | 23.8 | 76.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 12.3 | 87.7 | 0.1 | 0.0 | 20.4 | 79.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 17.2 | 82.8 | 0.2 | 0.0 | 28.0 | 71.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.0 | 0.0 | 16.3 | 83.7 | 0.2 | 0.0 | 27.8 | 72.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.1 | 0.0 | 17.8 | 82.1 | 0.1 | 0.0 | 25.5 | 74.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 20.0 | 80.0 | 0.1 | 0.0 | 25.7 | 74.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 17.1 | 82.9 | 0.1 | 0.0 | 28.2 | 71.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 16.2 | 83.8 | 0.1 | 0.0 | 28.3 | 71.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 17.2 | 82.7 | 0.2 | 0.0 | 26.0 | 73.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 18.9 | 81.1 | 0.1 | 0.0 | 26.6 | 73.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 17.2 | 82.8 | 0.2 | 0.0 | 27.7 | 72.0 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 14.5 | 85.5 | 0.2 | 0.0 | 26.9 | 72.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 12.1 | 87.9 | 0.1 | 0.0 | 24.1 | 75.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 11.2 | 88.8 | 0.0 | 0.0 | 18.8 | 81.2 | 3 / 3 |

S-FLM:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.1 | 0.0 | 10.9 | 89.0 | 0.2 | 0.0 | 17.4 | 82.4 | 1 / 1 |
| SFT, Full data | 5k | 0.0 | 0.0 | 11.0 | 89.0 | 0.1 | 0.0 | 15.9 | 84.0 | 3 / 3 |
| SFT, Full data | 10k | 0.0 | 0.0 | 11.0 | 89.0 | 0.1 | 0.0 | 16.8 | 83.1 | 3 / 3 |
| SFT, Full data | 20k | 0.0 | 0.0 | 12.1 | 87.9 | 0.1 | 0.0 | 17.2 | 82.7 | 3 / 3 |
| SFT, Full data | 30k | 0.0 | 0.0 | 12.4 | 87.6 | 0.1 | 0.0 | 18.2 | 81.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 9.9 | 90.1 | 0.0 | 0.0 | 10.8 | 89.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 10k | 0.1 | 0.0 | 9.2 | 90.7 | 0.1 | 0.0 | 16.2 | 83.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 20k | 0.0 | 0.0 | 1.2 | 98.8 | 0.0 | 0.0 | 4.0 | 96.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.5 | 30k | 0.0 | 0.0 | 0.9 | 99.1 | 0.0 | 0.0 | 1.9 | 98.1 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 12.9 | 87.1 | 0.1 | 0.0 | 16.7 | 83.2 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.0 | 11.3 | 88.6 | 0.1 | 0.0 | 18.2 | 81.7 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 20k | 0.0 | 0.0 | 1.2 | 98.8 | 0.0 | 0.0 | 4.0 | 96.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 0.8 | 30k | 0.0 | 0.0 | 0.8 | 99.2 | 0.0 | 0.0 | 2.0 | 98.0 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 5k | 0.1 | 0.0 | 15.2 | 84.8 | 0.2 | 0.0 | 20.5 | 79.3 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 10k | 0.2 | 0.0 | 14.3 | 85.5 | 0.3 | 0.0 | 22.4 | 77.4 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 20k | 0.0 | 0.0 | 1.4 | 98.6 | 0.0 | 0.0 | 5.4 | 94.6 | 3 / 3 |
| SC, Full data, gamma 1.0, tau 1.0 | 30k | 0.0 | 0.0 | 0.8 | 99.2 | 0.0 | 0.0 | 2.0 | 98.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 5k | 0.1 | 0.0 | 10.9 | 89.0 | 0.1 | 0.0 | 18.7 | 81.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 12.1 | 87.9 | 0.2 | 0.0 | 19.2 | 80.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 20k | 0.0 | 0.0 | 5.2 | 94.7 | 0.0 | 0.0 | 10.4 | 89.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.5 | 30k | 0.0 | 0.0 | 4.5 | 95.5 | 0.0 | 0.0 | 8.4 | 91.6 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 5k | 0.0 | 0.0 | 10.9 | 89.0 | 0.1 | 0.0 | 18.4 | 81.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 12.0 | 88.0 | 0.2 | 0.0 | 19.6 | 80.2 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 6.1 | 93.8 | 0.1 | 0.0 | 9.6 | 90.3 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 0.8 | 30k | 0.1 | 0.0 | 3.5 | 96.5 | 0.0 | 0.0 | 6.5 | 93.5 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 5k | 0.0 | 0.0 | 11.8 | 88.2 | 0.1 | 0.0 | 17.6 | 82.4 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 10k | 0.1 | 0.0 | 10.3 | 89.6 | 0.2 | 0.0 | 17.9 | 81.9 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 20k | 0.0 | 0.0 | 6.3 | 93.7 | 0.0 | 0.0 | 8.9 | 91.0 | 3 / 3 |
| SC, Full data, gamma 0.9, tau 1.0 | 30k | 0.0 | 0.0 | 4.3 | 95.7 | 0.0 | 0.0 | 5.8 | 94.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 5k | 0.0 | 0.0 | 10.6 | 89.4 | 0.1 | 0.0 | 17.7 | 82.2 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 10k | 0.1 | 0.0 | 10.0 | 89.9 | 0.1 | 0.0 | 17.3 | 82.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 8.1 | 91.9 | 0.1 | 0.0 | 12.1 | 87.8 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.5 | 30k | 0.0 | 0.0 | 7.2 | 92.8 | 0.0 | 0.0 | 9.4 | 90.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 5k | 0.1 | 0.0 | 10.3 | 89.7 | 0.1 | 0.0 | 16.9 | 82.9 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 11.9 | 88.1 | 0.1 | 0.0 | 17.9 | 82.0 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 20k | 0.0 | 0.0 | 10.2 | 89.8 | 0.1 | 0.0 | 14.2 | 85.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 0.8 | 30k | 0.0 | 0.0 | 8.1 | 91.9 | 0.1 | 0.0 | 11.2 | 88.7 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 11.1 | 88.9 | 0.1 | 0.0 | 16.8 | 83.1 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 11.1 | 88.9 | 0.1 | 0.0 | 17.4 | 82.5 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 20k | 0.0 | 0.0 | 9.9 | 90.1 | 0.1 | 0.0 | 13.6 | 86.3 | 3 / 3 |
| SC, Full data, gamma 0.5, tau 1.0 | 30k | 0.0 | 0.0 | 8.2 | 91.8 | 0.1 | 0.0 | 10.7 | 89.3 | 3 / 3 |
| SFT, Hard subset | 5k | 0.1 | 0.0 | 10.5 | 89.5 | 0.1 | 0.0 | 16.9 | 83.0 | 3 / 3 |
| SFT, Hard subset | 10k | 0.1 | 0.0 | 12.4 | 87.5 | 0.1 | 0.0 | 16.9 | 83.0 | 3 / 3 |
| SFT, Hard subset | 20k | 0.1 | 0.0 | 12.9 | 87.0 | 0.2 | 0.0 | 15.7 | 84.1 | 3 / 3 |
| SFT, Hard subset | 30k | 0.0 | 0.0 | 12.2 | 87.8 | 0.1 | 0.0 | 13.2 | 86.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 5k | 0.0 | 0.0 | 11.5 | 88.5 | 0.0 | 0.0 | 11.4 | 88.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 10k | 0.2 | 0.0 | 16.1 | 83.7 | 0.3 | 0.0 | 19.5 | 80.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 20k | 0.2 | 0.0 | 10.1 | 89.7 | 0.2 | 0.0 | 12.2 | 87.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.5 | 30k | 0.1 | 0.0 | 6.7 | 93.2 | 0.1 | 0.0 | 6.9 | 93.1 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 5k | 0.0 | 0.0 | 11.3 | 88.7 | 0.0 | 0.0 | 11.9 | 88.1 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 10k | 0.1 | 0.0 | 17.9 | 82.0 | 0.2 | 0.0 | 22.6 | 77.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 20k | 0.2 | 0.0 | 13.2 | 86.6 | 0.2 | 0.0 | 16.1 | 83.7 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 0.8 | 30k | 0.2 | 0.0 | 8.2 | 91.6 | 0.2 | 0.0 | 9.0 | 90.8 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 5k | 0.0 | 0.0 | 16.5 | 83.5 | 0.2 | 0.0 | 21.2 | 78.6 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 10k | 0.1 | 0.0 | 20.1 | 79.8 | 0.2 | 0.0 | 24.6 | 75.2 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 20k | 0.2 | 0.0 | 15.0 | 84.9 | 0.1 | 0.0 | 17.6 | 82.3 | 3 / 3 |
| SC, Hard subset, gamma 1.0, tau 1.0 | 30k | 0.1 | 0.0 | 10.0 | 89.9 | 0.1 | 0.0 | 10.4 | 89.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 5k | 0.0 | 0.0 | 12.7 | 87.3 | 0.1 | 0.0 | 19.7 | 80.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 10k | 0.1 | 0.0 | 18.0 | 81.9 | 0.1 | 0.0 | 23.2 | 76.6 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 20k | 0.1 | 0.0 | 18.1 | 81.8 | 0.2 | 0.0 | 21.9 | 78.0 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.5 | 30k | 0.1 | 0.0 | 13.1 | 86.8 | 0.2 | 0.0 | 14.4 | 85.4 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 5k | 0.1 | 0.0 | 12.2 | 87.7 | 0.1 | 0.0 | 19.4 | 80.5 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 10k | 0.0 | 0.0 | 17.2 | 82.8 | 0.1 | 0.0 | 23.1 | 76.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 20k | 0.1 | 0.0 | 18.0 | 81.9 | 0.1 | 0.0 | 21.1 | 78.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 0.8 | 30k | 0.1 | 0.0 | 13.2 | 86.7 | 0.1 | 0.0 | 14.7 | 85.2 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 5k | 0.1 | 0.0 | 11.8 | 88.2 | 0.1 | 0.0 | 18.8 | 81.1 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 10k | 0.1 | 0.0 | 14.9 | 85.1 | 0.2 | 0.0 | 20.1 | 79.8 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 20k | 0.1 | 0.0 | 16.5 | 83.4 | 0.1 | 0.0 | 18.6 | 81.3 | 3 / 3 |
| SC, Hard subset, gamma 0.9, tau 1.0 | 30k | 0.1 | 0.0 | 12.4 | 87.6 | 0.1 | 0.0 | 13.0 | 86.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 5k | 0.1 | 0.0 | 11.2 | 88.8 | 0.1 | 0.0 | 17.4 | 82.4 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 10k | 0.1 | 0.0 | 11.9 | 88.1 | 0.1 | 0.0 | 19.7 | 80.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 20k | 0.0 | 0.0 | 13.8 | 86.2 | 0.1 | 0.0 | 17.0 | 82.9 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.5 | 30k | 0.1 | 0.0 | 12.8 | 87.2 | 0.1 | 0.0 | 14.7 | 85.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 5k | 0.0 | 0.0 | 11.2 | 88.8 | 0.1 | 0.0 | 17.3 | 82.6 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 10k | 0.0 | 0.0 | 12.8 | 87.2 | 0.1 | 0.0 | 18.5 | 81.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 20k | 0.1 | 0.0 | 14.1 | 85.8 | 0.1 | 0.0 | 16.8 | 83.2 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 0.8 | 30k | 0.1 | 0.0 | 13.3 | 86.7 | 0.1 | 0.0 | 15.2 | 84.7 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 5k | 0.0 | 0.0 | 11.0 | 89.0 | 0.1 | 0.0 | 16.6 | 83.3 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 10k | 0.0 | 0.0 | 12.1 | 87.9 | 0.1 | 0.0 | 18.4 | 81.5 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 20k | 0.1 | 0.0 | 14.1 | 85.9 | 0.1 | 0.0 | 17.2 | 82.8 | 3 / 3 |
| SC, Hard subset, gamma 0.5, tau 1.0 | 30k | 0.1 | 0.0 | 12.8 | 87.2 | 0.1 | 0.0 | 13.8 | 86.1 | 3 / 3 |

MDLM:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.1 | 0.0 | 14.1 | 85.8 | 0.2 | 0.0 | 31.5 | 68.3 | 1 / 1 |
| SFT, Full data | 5k | 0.1 | 0.0 | 14.4 | 85.5 | 0.2 | 0.0 | 32.5 | 67.3 | 3 / 3 |
| SFT, Full data | 10k | 0.1 | 0.0 | 14.7 | 85.2 | 0.2 | 0.0 | 33.2 | 66.6 | 3 / 3 |
| SFT, Full data | 20k | 0.1 | 0.0 | 14.1 | 85.8 | 0.2 | 0.0 | 33.9 | 65.9 | 3 / 3 |
| SFT, Full data | 30k | 0.2 | 0.0 | 14.8 | 85.0 | 0.2 | 0.0 | 34.2 | 65.7 | 3 / 3 |

AR:

| configuration | step | e1 cm-copy-ast | e1 cm-copy-exact | e1 cnm | e1 w | e2 cm-copy-ast | e2 cm-copy-exact | e2 cnm | e2 w | seeds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pre-trained | 0k | 0.2 | 0.0 | 52.8 | 47.0 | 0.2 | 0.0 | 62.9 | 36.9 | 1 / 1 |
| SFT, Full data | 5k | 0.2 | 0.0 | 54.1 | 45.7 | 0.2 | 0.0 | 62.9 | 36.9 | 3 / 3 |
| SFT, Full data | 10k | 0.2 | 0.0 | 54.3 | 45.5 | 0.2 | 0.0 | 62.2 | 37.6 | 3 / 3 |
| SFT, Full data | 20k | 0.1 | 0.0 | 54.8 | 45.2 | 0.2 | 0.0 | 62.7 | 37.0 | 3 / 3 |
| SFT, Full data | 30k | 0.1 | 0.0 | 55.4 | 44.5 | 0.2 | 0.0 | 62.6 | 37.2 | 3 / 3 |

<!-- report:end -->
