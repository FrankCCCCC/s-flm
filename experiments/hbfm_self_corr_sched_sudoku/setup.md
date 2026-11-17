## HBFM, Sudoku Exp: Setting Up

- Data: Sudoku, **48k train / 2k val** per difficulty (seed 42)
  - Difficulties: {hard 30}
- Model (hyperbolic DiT, *tiny*): Width **512**, Depth **8**, Heads **8**, Dropout 0.1 (~28.6M)
- Algo: HBFM
  - Manifold $(H^3)^3$ (dim 9), $K = -0.5$, adaptive curvature bound 4
  - Horosphere readout, no time conditioning, heat-time proposal: exp, rate 3

---

## HBFM, Sudoku Exp: Setting Up

- Training
  - Training Steps: **20k**, Batch Size: **256** (128 × 2 accumulation), Max Seq Len: **180**, bf16, EMA 0.9999
  - Optimizer: AdamW
    - LR: 3e-4, constant after 2.5k linear warmup steps
    - Weight Decay: 0.0, Betas: (0.9, 0.999), eps: 1e-8, Gradient Clip: 1.0
  - noise scheduler: {log-linear}
  - All use cross entropy loss
  - 3 random seeds: {1, 2, 3}, take average
  - SELF_CORRECTION: True
  - SELF_CORRECTION_TARGET: {argmax}
  - $\gamma_t$ schedule (share of boards on the self-correction bridge at step $t$)
    - `ctrl` (baseline): {SELF_CORRECTION: False}
    - ``Cut off``: before $\tau$, $\gamma_t=0$; after $\tau$, $\gamma_t=1$
      - $\tau=5000$: {SELF_CORRECTION_GAMMA: 1.0, SELF_CORRECTION_RAMP: [5000, 5000]}
      - $\tau=7500$: {SELF_CORRECTION_GAMMA: 1.0, SELF_CORRECTION_RAMP: [7500, 7500]}
      - $\tau=10000$: {SELF_CORRECTION_GAMMA: 1.0, SELF_CORRECTION_RAMP: [10000, 10000]}
      - $\tau=12500$: {SELF_CORRECTION_GAMMA: 1.0, SELF_CORRECTION_RAMP: [12500, 12500]}
      - $\tau=15000$: {SELF_CORRECTION_GAMMA: 1.0, SELF_CORRECTION_RAMP: [15000, 15000]}
    - ``Soft Mixin``
      - `g067from5000`: {SELF_CORRECTION_GAMMA: 2/3, SELF_CORRECTION_RAMP: [5000, 5000]}
      - `g075from10000`: {SELF_CORRECTION_GAMMA: 0.75, SELF_CORRECTION_RAMP: [10000, 10000]}
      - `g050from5000`: {SELF_CORRECTION_GAMMA: 0.5, SELF_CORRECTION_RAMP: [5000, 5000]}
    - Cosine: $\gamma_t$ rises from 0 to GAMMA by a half-cosine over RAMP
      - `cos7500to12500`: {SELF_CORRECTION_GAMMA: 1.0, SELF_CORRECTION_RAMP: [7500, 12500]}
      - `cos5000to15000`: {SELF_CORRECTION_GAMMA: 1.0, SELF_CORRECTION_RAMP: [5000, 15000]}
      - `rise`: {SELF_CORRECTION_GAMMA: 1.0, SELF_CORRECTION_RAMP: [2500, 20000]}
  - `ctrl` and `rise` come from `hbfm_self_corr_pretrain_sudoku`; every other run resumes `ctrl`'s checkpoint of its seed at the last multiple of 2.5k before $\gamma_t$ leaves 0

---

## HBFM, Sudoku Exp: Setting Up

- Evaluation: board accuracy on the 2k val boards, EMA weights, at step 20k
  - Exact-velocity, top_k_v = -1 (avg across vocab), $t_{\max} = 6$, 180 sampling steps
  - Greedy decoding for last sampling step
