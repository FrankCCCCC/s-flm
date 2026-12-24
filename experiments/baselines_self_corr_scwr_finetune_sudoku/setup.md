## GOAL

Read Agent.md, I want to know if the self-correction fine-tuning with `SELF_CORRECTION_TARGET=wrong_random` (aka `scwr`) perform better than original loss CE / NELBO, `SELF_CORRECTION_TARGET=random`, and `SELF_CORRECTION_TARGET=argmax` for DUO, S-FLM+trunc+ada, RePlaid, and EFLM+auto+trunc on sudoku hard. 

You might copy the ctrl and `SELF_CORRECTION_TARGET=argmax` results from experiments/baselines_self_corr_finetune_sudoku and experiments/baselines_self_corr_pretrain_sudoku, and the `SELF_CORRECTION_TARGET=random` results from experiments/baselines_self_corr_scr_finetune_sudoku

Refer to experiments/baselines_self_corr_finetune_sudoku and experiments/baselines_self_corr_pretrain_sudoku to make sure it's a fair comparison

`SELF_CORRECTION_TARGET=wrong_random` represents that given a DLM $f_{\theta}$ and initial state $z_0$, use DLM to predict $f_{\theta}(z_0)$ and pick the cells $S$ that have wrong prediction. then for each wrong-predicted cells $S$, use `SELF_CORRECTION_TARGET=random` to pick a wrong target randomly for the data bridge. `SELF_CORRECTION_WRONG_RATE=0.3` means the probability of using a randomly wrong target, which is 30%; in contrast, 70% of wrong-predicted cells use correct ground-truth label. Modify `def wrong_random_wrong_target` in trainer/trainer_base.py to achieve this goal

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
  - Self Correction Config
    - SELF_CORRECTION: True
    - SELF_CORRECTION_TARGET: {wrong_random}
    - SELF_CORRECTION_WRONG_RATE (only for `SELF_CORRECTION_TARGET=random` / `wrong_random`): {0.20, 0.30, 0.50, 0.70, 1.0}
  - $\gamma_t$ schedule (share of boards on the self-correction bridge at step $t$)
    - `ctrl` (original loss): {SELF_CORRECTION: False}
    - Soft mixing from fine-tune step 0, $\gamma_t=\gamma$
      - $\gamma \in$  {1.0, 0.9, 0.5}
  - Saving
    - saving full checkpoints every 5k steps

---

## Baselines, Sudoku Exp: Setting Up

- Evaluation 1: board accuracy on the 2k val boards, EMA weights, at fine-tune steps 5k and 10k, sampling steps: {180}
  - S-FLM, E-FLM: exact velocity, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - RePlaid: DDPM ancestral sampler, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - DUO: {TEMPERATURE: 1.0, NOISE_REMOVAL: greedy}

- Evaluation 2: board accuracy on the 2k val boards, EMA weights, at fine-tune steps 5k and 10k, sampling steps: {180}
  - S-FLM, E-FLM: top-1 greedy decoding, top_k_v = 1, greedy decoding for last sampling step
  - RePlaid: DDPM ancestral sampler, top_k_v = 1, greedy decoding for last sampling step
  - DUO: {TEMPERATURE: 1e-3, NOISE_REMOVAL: greedy}
