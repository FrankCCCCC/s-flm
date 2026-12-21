## GOAL

Read Agent.md, I want to know if the self-correction fine-tuning perform better than original loss CE / NELBO for DUO, S-FLM+trunc+ada, and EFLM+auto+trunc on sudoku hard.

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
    - {RHO: 5.0, TAU_MAX: 0.25, SNR_CE: true, FORWARD_TYPE: naive}
- Init (`FINETUNE_PATH`): the 20k checkpoint of the same method's and seed's `ctrl` run of `experiments/baselines_self_corr_pretrain_sudoku`
  - Its EMA weights become the parameters, the EMA continues from the checkpoint's EMA, fresh AdamW, step restarts at 0

---

## Baselines, Sudoku Exp: Setting Up

- Training
  - Fine-tune Steps: **10k**, Batch Size: **256** (128 × 2 accumulation, desa A5000 / A6000), Max Seq Len: **180**, bf16, EMA 0.9999
  - Optimizer: AdamW
    - LR: 3e-4 (E-FLM too; RePlaid too, every parameter group), linear warmup from 1e-6 over 1k steps, then cosine decay to 1e-6 at 10k
    - Weight Decay: 0.0 (RePlaid: 0.1 on the noise schedule endpoints, as in its pretraining), Betas: (0.9, 0.999), eps: 1e-8, Gradient Clip: 1.0
  - Original loss and noise schedule
    - DUO: NELBO (`loss_type: elbo`), {log-linear}
    - S-FLM: CE, {log-linear-adaptive}, truncated at alpha_max 0.093
    - RePlaid: NELBO (`loss_type: elbo`), {learned}
    - E-FLM: SNR-weighted CE, {autonomous}, TAU_MAX 0.25
  - 3 random seeds: {1, 2, 3}, take average
  - SELF_CORRECTION: True, SELF_CORRECTION_TARGET: {argmax}
  - $\gamma_t$ schedule (share of boards on the self-correction bridge at step $t$)
    - `ctrl` (original loss): {SELF_CORRECTION: False}
    - Soft mixing from fine-tune step 0, $\gamma_t=\gamma$
      - $\gamma \in$  {1.0, 0.9, 0.5}
  - Saving
    - saving full checkpoints every 5k steps

---

## Baselines, Sudoku Exp: Setting Up

- Evaluation 1: board accuracy on the 2k val boards, EMA weights, at fine-tune steps 5k and 10k, sampling steps: {4, 8, 16, 32, 64, 128, 180}
  - S-FLM, E-FLM: exact velocity, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - RePlaid: DDPM ancestral sampler, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - DUO: {TEMPERATURE: 1.0, NOISE_REMOVAL: greedy}

- Evaluation 2: board accuracy on the 2k val boards, EMA weights, at fine-tune steps 5k and 10k, sampling steps: {4, 8, 16, 32, 64, 128, 180}
  - S-FLM, E-FLM: top-1 greedy decoding, top_k_v = 1, greedy decoding for last sampling step
  - RePlaid: DDPM ancestral sampler, top_k_v = 1, greedy decoding for last sampling step
  - DUO: {TEMPERATURE: 1e-3, NOISE_REMOVAL: greedy}

- Evaluation 3: \Psi Sampler, board accuracy on the 2k val boards, EMA weights, at fine-tune steps 5k and 10k, sampling steps: {4, 8, 16, 32, 64, 128, 180}
  - S-FLM, E-FLM, RePlaid, DUO: the sampler of Evaluation 1
  - \Psi step, per token: with probability $\kappa_t$ the sampler's own step, else a fresh draw from the forward marginal $q_s(\cdot | \hat{x})$, $\hat{x}$ drawn from the model's posterior of the clean word (DUO: Eq. 12 of the paper; S-FLM, E-FLM, RePlaid: our extension)
  - $\kappa_t = \kappa$ on every step but the last, $\kappa \in$ {0.99, 0.95, 0.9, 0.8}; DUO also the paper's rescale schedule, $\eta$ = 0.05

- Evaluation 4: \Psi Sampler, board accuracy on the 2k val boards, EMA weights, at fine-tune steps 5k and 10k, sampling steps: {4, 8, 16, 32, 64, 128, 180}
  - S-FLM, E-FLM, RePlaid, DUO: the sampler of Evaluation 2
  - \Psi step and $\kappa_t$: as in Evaluation 3

