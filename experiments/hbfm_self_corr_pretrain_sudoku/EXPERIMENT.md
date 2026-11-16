# hbfm_self_corr_pretrain_sudoku — Experiment design

Results: `RESULTS.md`. Orchestration: `sweep.py`, tables: `report.py`. Follows `../hbfm_self_corr_sudoku`, where
fine-tuning the pre-trained HBFM on the self-correction bridge raised hard-Sudoku accuracy from 59.1 to 72.2 %
(3 seeds).

## Question (user, Nov 10)

Pretrain with CE on the data bridge and the self-correction bridge mixed, with $\gamma_t$ the share of the
self-correction loss in the whole training loss and $1 - \gamma_t$ the share of the CE on the data bridge, along a
curve over training steps. Does such mixing with `sc` (argmax) and `scs` (softmax) bring an improvement?

## Hypothesis

The model trained only on the data bridge never sees a state that points at a wrong word (exposure bias). Mixing
in bridges toward its own prediction $f_\theta(z_0)$ from the start lets it learn to correct its own errors while
it learns to solve. So a mixed pretraining reaches a higher board accuracy than the same pretraining on the data
bridge alone, within the same 20k steps.

**Confirmed if** a mixed arm beats the `ctrl` arm (same recipe, $\gamma = 0$) on mean board accuracy at step 20k
over 3 seeds, by more than the seed noise, with `diag.py` showing more wrong cells fixed and no more right cells
broken. Seeds of this recipe differ by up to 15 points (51.5–66.5), so the comparison is within seed. A reference,
not the criterion: pretraining then fine-tuning with `sc` reached 72.2 after 30k steps in total.

## Method

Per micro-batch of $B$ boards, in `trainer/trainer_base.py: _self_correction_target`:

1. $n = \mathrm{round}(\gamma_t B)$ boards are drawn at random. Their bridge runs toward $\hat x = f_\theta(z_0)$
   (`predict_from_origin`: the posterior at the sampler's first state, online weights, no gradient, no
   dropout), computed on those boards only. For `sc` it is the argmax word, for `scs` the softmax-weighted sum of
   the normalized word embeddings per factor.
2. The other $B - n$ boards stay on the data bridge, unchanged: their words for `sc`, their embedding rows for
   `scs`, which the bridge normalizes into the same bridge as the words.
3. The loss is the unchanged importance-weighted CE against the data $v$ on every board. Every board has the
   same number of scored cells, so the batch loss is exactly $(1 - \gamma_t)\,\mathrm{CE}_{\text{data}} +
   \gamma_t\,\mathrm{CE}_{\text{sc}}$ over its two subsets, an unbiased estimate of that mix over the data at
   the cost of one bridge per board. Mixing per board rather than computing both losses on every board saves
   the second forward and backward pass.

The adaptive curvature trains on the data-bridge boards only (`algo.py`, the variance hook): its objective
assumes the curvature leaves the mean loss unchanged, which only holds on the data bridge. In the fine-tuning
experiment every board was off the data bridge, so the curvature was frozen; here it learns from the
$1 - \gamma_t$ share.

### $\gamma_t$ curves (`training.self_correction_gamma` $\gamma$, `training.self_correction_ramp` $[s_0, s_1]$)

$\gamma_t = 0$ before step $s_0$, $\gamma \cdot \tfrac12 (1 - \cos(\pi \tfrac{t - s_0}{s_1 - s_0}))$ between,
$\gamma$ after $s_1$.

| curve | $\gamma$ | $[s_0, s_1]$ | why |
|---|---:|---|---|
| `rise` | 1.0 | [2500, 20000] | At step 0 the prediction is noise, a random bridge, and random wrong digits taught nothing in the fine-tuning (`scr`). So the share stays 0 through the LR warmup, then rises as the model's errors become the plausible wrong answers self-correction needs. It ends on self-correction alone, the fine-tuning that worked, reached smoothly instead of in a second run. The mean share is 0.44: 0.19 at step 7.5k, 0.5 at 11.25k, 0.81 at 15k, so the data bridge and the curvature are learned first. |
| `half` | 0.5 | [2500, 5000] | An even mix held from step 5k: tests whether a constant share of data-bridge boards, which also keeps training the curvature and keeps the bridge trustworthy (the `sc5k` collapse came from distrusting it), does better than ending on self-correction alone. |

The user asked for a curve; `rise` is the main one (3 seeds), `half` the alternative (seed 1 first, seeds 2 and
3 if it is competitive).

## Arms and stages (`sweep.py --stage`)

| stage | cells | purpose |
|---|---|---|
| `smoke` | `sc`, `scs`, $\gamma = 0.5$ from step 100, 300 steps | the mixing runs end to end: target, curvature hook, speed |
| `1` | seed 1: `ctrl`, `sc` and `scs` on `rise` and on `half` | the first answer, and the checkpoints for the figures |
| `2` | seeds 2, 3: `sc` and `scs` on `rise`, `ctrl` | the comparison over 3 seeds |
| `half23` | seeds 2, 3: `sc` and `scs` on `half` | only if `half` is competitive on seed 1 |
| `diag` | every finished cell | `../hbfm_self_corr_sudoku/diag.py` at step 20k: wrong cells at the origin, fixed and broken by the sampler, bridge scores, on 512 validation and 512 training boards |
| `viz` | seed 1 of every config, and the Oct pretrained seed-1 checkpoint | `visualization/sudoku_boards_stages.py --color confidence` (boards 0–5 at each stage of the sampler, coloured by the posterior's max probability) and `visualization/sudoku_acc_diffusion_time.py` (empty-cell and board accuracy of the argmax along the sampler, 2000 validation boards) |

`ctrl` is the Oct pretraining recipe rerun under this code. The Oct checkpoints (66.55 / 51.50 / 59.35) are the
same recipe under the parent branch; the rerun shows how much a same-seed rerun moves, which bounds what a
within-seed difference can mean.

## Fixed (the Oct recipe, `hbfm_rlf_ada_curv` cell cb-4_mode-exp_rate-3_k-0.5_ub-na_tm-6_fwd-horo_lr-3e-4)

Hard Sudoku 48k / 2k, tiny hyperbolic DiT with $(H^3)^3$ at $K = -0.5$, horosphere readout, adaptive curvature
bound 4, exp proposal rate 3, from scratch, 20k steps, batch 256 (128 × 2 accumulation on 11 GB), AdamW (no
weight decay) at LR 3e-4 constant after 2500 linear warmup steps, bf16, EMA 0.9999, grad clip 1.0, log-linear
noise. Eval: exact velocity, top_k_v −1, $t_{\max} = 6$, 180 steps, greedy last step, 2000 boards, at steps 5k,
10k, 15k and 20k.

## Compute

Any free RTX 2080 Ti (`desa` first, then the shared `gpu` partition), 1 GPU, 1 CPU, 14 GB per cell. About 1.9 s
per step on the data bridge and 2.35 s with self-correction on every board, so 10.5–13 h per cell plus 11 min per
scored checkpoint. Most 2080 Ti nodes have free GPUs but no free CPUs, which limits how many cells run at once.
