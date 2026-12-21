## GOAL

Read Agent.md, I want to know if the self-correction pre-training perform better than original loss CE / NELBO for DUO, S-FLM+trunc+ada, and EFLM+auto+trunc on sudoku hard.

## Baselines, Sudoku Exp: Setting Up

- Data: Sudoku, **48k train / 2k val** per difficulty (seed 42)
  - Difficulties: {hard 30}
- Model (*tiny*): Width **512**, Depth **8**, Heads **8**, Dropout 0.1
  - DUO: DiT (`model=tiny`); S-FLM, E-FLM, RePlaid: sphere-DiT (`model=tiny-sphere-dit`)
- Algo: 
  - DUO (`scripts/train/sudoku/duo.sh`, use default ssetting in the paper, papers/Language Modeling with Hyperspherical Flows.pdf)
  - S-FLM+trunc+ada (`scripts/train/sudoku/sfm_truncated_adaptive.sh`, use default ssetting in the paper, papers/Language Modeling with Hyperspherical Flows.pdf)
  - RePlaid (`scripts/train/sudoku/replaid.sh`, use default ssetting in the paper, papers/Continuous Diffusion Scales Competitively with Discrete Diffusion for Language.pdf)
    - {EMBED_DIM: 16, SELF_COND: false, output prior, separate prompt embedding table}
  - EFLM+auto+trunc (`scripts/train/sudoku/eflm_rescale_auto.sh`): best config of `experiments/eflm_rescale_auto_sudoku`, 51.1 ± 3.5 % on hard
    - {RHO: 5.0, TAU_MAX: 0.25, LR: {1e-3, 3e-4}, SNR_CE: true, FORWARD_TYPE: naive}

---

## Baselines, Sudoku Exp: Setting Up

- Training
  - Training Steps: **20k**, Batch Size: **256** (128 × 2 accumulation, 2080 Ti), Max Seq Len: **180**, bf16, EMA 0.9999
  - Optimizer: AdamW
    - LR: 3e-4 (E-FLM: {1e-3, 3e-4}; RePlaid: 1e-2 for the token embeddings and the noise schedule), constant after 2.5k linear warmup steps
    - Weight Decay: 0.0 (RePlaid: 0.1 on the noise schedule endpoints), Betas: (0.9, 0.999), eps: 1e-8, Gradient Clip: 1.0
  - Original loss and noise schedule
    - DUO: NELBO (`loss_type: elbo`), {log-linear}
    - S-FLM: CE, {log-linear-adaptive}, truncated at alpha_max 0.093
    - RePlaid: NELBO (`loss_type: elbo`), {learned}
    - E-FLM: SNR-weighted CE, {autonomous}, TAU_MAX 0.25
  - 3 random seeds: {1, 2, 3}, take average
  - SELF_CORRECTION: True, SELF_CORRECTION_TARGET: {argmax}
  - $\gamma_t$ schedule (share of boards on the self-correction bridge at step $t$)
    - `ctrl` (original loss): {SELF_CORRECTION: False}
    - ``Cut off``: before $\tau$, $\gamma_t=0$; after $\tau$, $\gamma_t=1$
      - $\tau \in$ {5000, 10000, 12500, 15000}
    - Soft mixing after the switch, before $\tau$, $\gamma_t=0$; after $\tau$, $\gamma_t=\gamma$
      - $\gamma \in$  {1.0, 0.9, 0.5}
  - Saving
    - saving full checkpoints every 5k steps
  - S-FLM's adaptive schedule refits on every board's loss, self-correction boards included, so after $\tau$ its noise schedule changes too

---

## Baselines, Sudoku Exp: Setting Up

- Evaluation 1: board accuracy on the 2k val boards, EMA weights, at step 20k, sampling steps: {4, 8, 16, 32, 64, 128, 180}
  - S-FLM, E-FLM: exact velocity, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - RePlaid: DDPM ancestral sampler, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - DUO: {TEMPERATURE: 1.0, NOISE_REMOVAL: greedy}

- Evaluation 2: board accuracy on the 2k val boards, EMA weights, at step 20k, sampling steps: {4, 8, 16, 32, 64, 128, 180}
  - S-FLM, E-FLM: top-1 greedy decoding, top_k_v = 1, greedy decoding for last sampling step
  - RePlaid: DDPM ancestral sampler, top_k_v = 1, greedy decoding for last sampling step
  - DUO: {TEMPERATURE: 1e-3, NOISE_REMOVAL: greedy}; the prediction sits on its top word, the analog of top_k_v = 1

