## GOAL 1

Read Agent.md, train HBFM on tinystories with ada curv and discrete-time ELBO loss. Since computing ELBO is time exhausted, implement MC on words to compute ELBO to accelerate it. Choose a proper MC sample count for the MC ELBO. 

For training, I want to find a best hyperparameter for HBFM trained on NELBO loss+ada curv to achieve lowest valid NELBO ASAP, tune curvature, CURV_BOUND, TIME_RANGE_UPPER_BOUND, PROPOSAL_RATE, time_conversion_mode, ELBO_NUM_WORDS, pretrained word embedding . I guess all of them above affact variance. Do early stopping at 1/3 (NELBO should < 2.6) and 1/5 (NELBO should < 3.0) when training NELBO is not good to speed up the sweep. Or you can figure out a better early stop strategy

In the meantime, I wonder if tuning the TIME_RANGE_UPPER_BOUND vary the variance and expectation of the NLEBO? which is better (lower final valid NELBO)? tunc_exp (finite time horizon) or exp (infinite time horizon)? Pick a proper hyperparameter then show it

Use WandB API key in .wandb.env to upload the metric to WandB, project name: hbfm_elbo_tinystories_256

## GOAL 2

Read Agent.md, train HBFM on tinystories with discrete-time NELBO loss to achieve lower valid NELBO than MDLM.

For training, I want to find a best hyperparameter for HBFM trained on NELBO loss to achieve lowest valid NELBO, surpassing MDLM ASAP, tune number of component of product manifold and forwar_type and random feature, accordinly, tune curvature, CURV_BOUND, TIME_RANGE_UPPER_BOUND, PROPOSAL_RATE, time_conversion_mode, ELBO_NUM_WORDS, pretrained word embedding for lowest valid NELBO. I guess all of them above affact variance. Do early stopping at 1/3 (NELBO should < 2.6) and 1/5 (NELBO should < 3.0) when training NELBO is not good to speed up the sweep. Or you can figure out a better early stop strategy

In the meantime, I wonder if tuning the number of component of product manifold, forward_type and random feature vary the variance and expectation of the NLEBO? which is better (lower final valid NELBO)? More or less component of product manifold? Does forward_type=horosphere help? Does a proper random feature brings better valid NELBO?

Use WandB API key in .wandb.env to upload the metric to WandB, project name: hbfm_elbo_tinystories_256 . Enable the wandb for this experiment

Conduct experiments on desa partition and GCP (in project hyper-dlm with sc3379@cornell.edu account), use desa first, since GCP is costly. Don't use ch2263 for this experiment, use GCP instead. Copy the results from GCP to outputs/hbfm_elbo_tinystories_256 periodically. The A100 on GCP is hard to get, you might queue the job in advance to avoid long waiting on GPU claiming

## Common Hyperparameters

Shared by both bases
- Model: DiT (768 hidden, 12 layers, 12 heads), naive readout (`FORWARD_TYPE=naive`), readout in float32 (`READOUT_PRECISION=float32`)
- Product Manifold: `FACTOR_DIM=3`, `EMBED_DIM` = 3xM (M = number of components,  M = 16 -> `EMBED_DIM=48`)
- Training: LR 3e-4, 30k steps (`MAX_STEPS=30000`), global batch 512, sequence length 256, bf16, EMA 0.9999, `ce` loss
- Word Embedding: GPT-2 XL or google-bert/bert-large-uncased embedding reduced by PCA, trainable
- Time proposal: `TIME_CONVERSION_MODE=exp`, (`PROPOSAL_RATE`, `GAUSS_CURV`) from the grid below (anchor: 3, -0.5)

### Time proposal and curvature under the ELBO (`exp`)

**Grid** (16 H³ factors, `EMBED_DIM=48`). Rationale from past results:
- CE sweep (`claude_test_hbfm_tinystories_256/RESULTS.md`): rate 3 at K −0.5 (unit rate 6) was the
  best point. Rates 1.5–5 were within 5–8% (one seed each, not resolved). Rates 10–20 lost 13–24%.
  K −0.25 and K −1 at rate 3 lost 10–14%, and that loss was mostly the unit rate changing
  (rate/|K| equivalence held to ~6%).
- Adaptive curvature with `exp` rate 20 left λ at its guard 1/4 and broke the model, GenPPL 24–210
  (`hbfm_rlf_ada_curv_tinystories_256/RESULTS.md`). Rate ≥ 10 is out.
- Under the ELBO, λ on (H³)³ rose to 1.7–2.6, stretching the range from [0, 2.30] toward [0, 6].
  The bound seems to want more heat time than the CE did, so the grid leans toward the low-rate side.

| cell | `PROPOSAL_RATE` | `GAUSS_CURV` | unit rate | R = 1/√\|K\| | T = `T_MAX` | unit horizon (λ ∈ [¼, 4]) | slack (λ = 1) | role |
|---|---:|---:|---:|---:|---:|---|---:|---|
| r3_K0.5 | 3 | −0.5 | 6 | 1.41 | 2.30 | 1.15 (0.29–4.6) | 0.021 | anchor: the CE optimum |
| r1.5_K0.5 | 1.5 | −0.5 | 3 | 1.41 | 4.61 | 2.30 (0.58–9.2) | 0.043 | longer horizon, smaller reconstruction term |
| r5_K0.5 | 5 | −0.5 | 10 | 1.41 | 1.38 | 0.69 (0.17–2.8) | 0.013 | high side of the CE basin |
| r6_K1 | 6 | −1.0 | 6 | 1.00 | 1.15 | 1.15 (0.29–4.6) | 0.021 | same unit proposal as the anchor; isolates the state scale R |

Run the ada arm (`CURV_BOUND=4`) on all four cells. Run the fixed arm (`CURV_BOUND=1`) on the anchor
only, so the curvature's effect is read at the anchor. Rank cells by the exact NELBO; report GenPPL
at `T_MAX` = T alongside it.

- `ELBO_NUM_WORDS=16` (`algo.elbo_num_words`) replaces the path-KL rate's sum over all V = 50257
  words with a Monte-Carlo estimate over 16 words drawn from p_theta per token
  (`numeric/loss.py: Loss.bridge_loss_elbo_mc`). The estimate is unbiased in value and gradient: a
  U-statistic over pairs of samples, with p_theta(v)/sg(p_theta(v)) factors carrying the gradient.
  At V = 50257 and 16 H³ factors, forward + backward costs 0.11 s vs 12.6 s for the exact rate
  (CPU, 128 tokens). Checked by `tests/test_elbo_loss.py::test_hbfm_path_kl_monte_carlo_is_unbiased`.
  The continuous-time path-KL ELBO itself is unchanged; only the sum over words is sampled.
- Evaluation uses the exact NELBO: the sample script leaves `elbo_num_words` at null.

## Results

### GOALA 1

`RESULTS.md`: best validation NELBO **1.6832** at 30k (target 1.7), the final recipe, the answers, the stage and
final NELBO tables, and the ub mean/variance study. Design and early-stopping rule: `EXPERIMENT.md`. Jobs: `status.md`.

### GOAL 2

`RESULTS.md` (GOAL 2 section): **not reached**. Best validation NELBO **1.6513** at 30k ((H³)⁸, ub 1.2, rate 1.5, Muon;
tied by Muon at (H³)⁴, 1.6514), 4.4% above MDLM's 1.5821. The section has the recipe, the answers on M / forward_type /
random feature (expectation vs variance), the stage and 30k tables, and why the gap stays. Design and early-stopping
rule: `EXPERIMENT.md`. Jobs: `status.md`.

---

## Following are reference config in other experiment

| | `ada` | `fix` |
|---|---|---|
| Curvature | learned scale $\lambda = 4^{\tanh(h)}$, between 1/4 and 4; curvature in use is $\lambda K$ | fixed at $K$ ($\lambda$ = 1) |
| `CURV_BOUND` | 4 | 1 |
| `TIME_RANGE_UPPER_BOUND` (ub, where the time proposal is cut off) | 1 | 0.5 |
| `T_MAX` (sampler start time) | 1 | 0.5 |
| Extra step after eval | $\lambda$ read per keep checkpoint | none |

Exact training call (M = 16, default rate 3, K = -0.5)

`ada` arm, seed 1, 4 GPUs (`fix`: `CURV_BOUND=1 TIME_RANGE_UPPER_BOUND=0.5 T_MAX=0.5`):


- `TIME_CONVERSION_MODE=exp`: `TIME_RANGE_UPPER_BOUND` only applies under
  `trunc_exp` / `unif`
- Eval: validation PPL plus 64 samples with 180 steps and `TOPK_VELOCITY=1`. NELBO is a separate pass over the full validation set with `LOSS_TYPE=elbo SEED=1 EVAL_BS=16`

Note here is laptop, just implement the code and wirte down the sweep, not submit jobs