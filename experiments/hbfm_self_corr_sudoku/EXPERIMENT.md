# hbfm_self_corr_sudoku — Experiment design

Spec: `setup.md`. Results: `RESULTS.md`. Orchestration: `sweep.py`, table: `report.py`, correction
diagnostic: `diag.py`.

## Hypothesis

HBFM suffers from exposure bias: training only sees bridges toward the right answer,
$q(z_t \mid z_s, x=v)$, while inference follows bridges toward the model's own prediction,
$q(z_t \mid z_s, x=f_\theta(z_s))$. So the model has never seen a state that points at a wrong word
and cannot correct one. Fine-tuning on the bridge toward the prediction at the first timestep,
$q(z_t \mid z_0, x=f_\theta(z_0))$, with the CE still against $v$, should teach it to correct wrong
predictions and raise board accuracy.

**Confirmed if** a self-correction arm beats both the pre-trained checkpoint and the `ctrl` arm on mean
board accuracy over 3 seeds, by more than the seed noise, and `diag.py` shows a better net effect on cells:
more wrong cells fixed **and** no more right cells broken. Fix rate alone is not the target, because the
pre-trained SDE fixes 3.7–5.0 cells per board but also breaks 2.5–3.0.

## Pre-trained checkpoint

`hbfm_rlf_ada_curv/cb-4_mode-exp_rate-3_k-0.5_ub-na_tm-6_fwd-horo_lr-3e-4_seed-{1,2,3}/checkpoints/last.ckpt`
under `/share/desa/nfs02/sc3379/workspace/research/s-flm/outputs`: (H³)³ at K = −0.5, adaptive
curvature bound 4, horosphere readout, Poincaré-Cartesian input (no HyLa). Boards: 66.55 / 51.50 / 59.35,
mean 59.1 ± 7.5 %, the setup's "59 % over 3 seeds".

## Method (`training.self_correction=True`)

Per micro-batch, in `trainer/trainer_base.py: _loss` (training only):

1. `predict_from_origin` (`algo.py`): $\hat x = \arg\max p_\theta(\cdot \mid z_0)$ at the sampler's first state
   (every bridge at the origin, the prompt pinned clean), no gradient, no dropout, online weights;
   prompt cells keep their words.
2. `nll` draws $z_t \sim q(z_t \mid z_0, \hat x)$ instead of $q(z_t \mid z_0, v)$.
3. The loss is the unchanged importance-weighted CE, $-\log p_\theta(v \mid z_t)$.

The point is that the model sees bridges toward wrong predictions and learns to correct them;
$f_\theta(z_0)$ is the cheapest source of wrong predictions. Four sources are tested, each against the
`ctrl` arm (the same fine-tune on the data bridge, the control for what 20k more steps do by themselves):

| arm | the bridge runs toward | wrong cells per board on training boards |
|---|---|---|
| `sc` | $\arg\max f_\theta(z_0)$ | 1.05–3.12 |
| `scs` | $\sum_v p_\theta(v \mid z_0)\, e_v / \lVert e_v \rVert$ per factor, normalized by the bridge (`training.self_correction_target=soft`) | soft target, no word count |
| `scr` | a uniformly random wrong digit on each blank cell with probability 0.15, no forward pass (`training.self_correction_target=random`) | 7.65 ± 2.5 |
| `sc5k` | $\arg\max$ of the same run's fixed 5k-step checkpoint (`training.self_correction_predictor`; added because `sc` is starved of wrong cells) | 9.14 (seed 1) |

For reference, the pre-trained model has 7.44–9.09 wrong cells per board at the origin on validation boards.

Decisions the setup leaves open:

| decision | choice | why |
|---|---|---|
| starting weights | the checkpoint's EMA | the 59 % was scored on them, not on the online weights |
| optimizer / data order | fresh | a new run, not a continuation (`main.py`) |
| adaptive curvature | frozen (zero gradient) | it is trained on the variance of the loss assuming it leaves the mean unchanged, which only holds on the data bridge; off it, the variance gradient would just slow the clock |

### Expected risks

- **Loss scale.** The weight turns the CE into $\int \mathrm{CE}(t)\,dt$. On the data bridge it decays
  (0.02 nats per token). On a wrong cell the horosphere evidence for the wrong word grows linearly in
  t: about 6 t nats per wrong cell here, so 16 nats per wrong cell over the trained range. The late,
  wrong cells may dominate the gradient, which is the likely route to catastrophic forgetting.
- **Nothing new to learn from the state.** $\hat x$ is a function of the prompt, so $z_t$ carries no
  information about $v$ beyond the prompt. The Bayes-optimal model under this objective ignores $z_t$
  and solves from the prompt in one shot, whereas the sampler's gain comes from sequential commitment.
  Any benefit has to come from limited capacity, as a refinement pass on a noisy draft.
- **Embedding collapse.** Moving the boundary points together lowers the wrong-cell CE without
  correcting anything; `diag.py` tracks their cosines.

## Stages (`sweep.py --stage`)

| stage | cells | purpose |
|---|---|---|
| `base` | 3 seeds | re-score the checkpoints under this code, diagnostic before fine-tuning |
| `noop` | LR 0, 1 step | the fine-tune path must return the checkpoint's accuracy |
| `smoke` | LR 1e-4, 1000 steps, scored every 250 | runs, speed, how fast accuracy moves |
| `1` | seed 1: `sc` at LR {1e-5, 3e-5, 1e-4, 3e-4}, `ctrl` at 1e-4, cosine, warmup 1000 | LR by the accuracy curve |
| `2` | `sc` at LR {3e-5, 1e-4} and `ctrl` at 1e-4 on seeds 2, 3; `scs` at LR {3e-5, 1e-4}, `sc5k` and `scr` at 1e-4 on seeds 1, 2, 3 | the comparison |
| `2` (added at step 5000–7500) | `sc` at 3e-4 on seeds 2, 3; `ctrl`, `scs`, `scr` at 3e-4 on seeds 1, 2, 3; `sc` at 1e-3 on seed 1 | 3e-4 led on seed 1 at the top of the range: bracket the LR from above, and give the control and the arms the user asked for the same LR |
| `2` (added at the user's request, Nov 9) | the full grid: `sc`, `scs`, `sc5k`, `scr`, `ctrl` at LR {3e-4, 1e-3} on seeds 1, 2, 3 (17 cells were missing) | every arm compared at the same two LRs. The user cancelled all 1e-3 cells 15 minutes later: `sc` at 1e-3 was 67.1 at step 5000 on seed 1, against 78.1 at 3e-4 |
| `diag --only SUBSTR` | every finished cell matching SUBSTR, run on the checkpoint at the end of its schedule | `diag.py` on 512 validation and 512 training boards: wrong cells at the origin, and what the sampler fixes and breaks (the second half of the criterion) |
| `2 --steps {5000,10000}` (user's request, Nov 9) | `sc`, `scs`, `sc5k`, `ctrl` at 3e-4 on seeds 1, 2, 3, with the cosine ending at step 5k or 10k | self-correction peaks before step 20k and then falls, so can a schedule that ends sooner hold the gain. Each is scored at the end of its own schedule. `scr` is left out: at 3e-4 it stays close to the control |

The user asked for the result as soon as possible, so stage 2 runs in parallel with stage 1 instead of after
it; the LR is still picked on seed 1. The constant schedule was dropped: the cosine ends on small steps, the
protection against forgetting the setup asks for.

Fixed (setup.md): hard Sudoku, 48k / 2k, tiny DiT, 20k steps, batch 256 (128 × 2 accumulation on 11 GB),
bf16, EMA 0.9999, grad clip 1.0, AdamW without weight decay, log-linear noise. Eval: exact velocity,
top_k_v −1, 180 steps, greedy last step, 2000 boards, every 2500 steps.

## Compute

Any free RTX 2080 Ti (11 GB): `desa-compute-01` first, the shared `gpu` partition otherwise, 1 GPU per cell,
14 GB. Measured 2.35 s per step with self-correction, 1.9 s without, so 11–13 h per cell plus 11 min per scored
checkpoint. On `gpu` a preempted job requeues and resumes from `last.ckpt` (saved every 2500 steps).

Paths: `/share/thickstun` is not readable, so the repo's `outputs/` and `data_cache/` links are dead;
outputs go to `/share/desa/nfs02/sc3379/sfm_home/outputs/hbfm_self_corr_sudoku`, the data comes from
`/share/desa/nfs02/sc3379/workspace/research/s-flm/data_cache`.
