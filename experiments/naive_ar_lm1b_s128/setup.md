## Naive Baselines, LM1B Exp: Setting Up

- Data: LM1B, repo default config ``data=lm1b-wrap``
  - Tokenizer ``bert-base-uncased`` (|V| = 30,522), LM1B detokenizer, BOS/EOS inserted
  - Sequence packing (concatenate + wrap) to **128** tokens, same pipeline for every method
  - Train on the ``train`` split; evaluate on the **``test``** split (the loader maps valid → test for LM1B)
  - Override ``data.cache_dir=data_cache`` (the config's ``/share/kuleshov/ssahoo/...`` is not readable as sc3379)
- Model (DiT, *small*): Width **768**, Depth **12**, Heads **12**, cond dim 128, dropout 0.1, RoPE, AdaLN, untied input/output embeddings, ``model.length=128``

- Methods (hydra overrides; everything else is shared)
  - AR: ``model=small algo=ar sampler=ar``
  - MDLM: ``model=small algo=mdlm noise=log-linear sampler=ancestral``
  - DUO: ``model=small algo=duo-base noise=log-linear sampler=ancestral``
    - No curriculum / DCD in this repo, so compare with DUO's "w/o CL" ablation
  - FLM: ``model=small-flm algo=flm algo.cap_value=30.0 noise=log-linear sampler=flm_euler``
    - Decoding-error-rate time reparameterization is built into ``FLMBase``
    - The FLM paper also softcaps attention logits but gives no value; keep ``model.softcap=0.0``
  - S-FLM + Trunc + Ada: ``model=small-sphere-dit model.init=ngpt algo=sfm algo.invert_time_convention=false algo.renormalize_weights=False noise=log-linear-adaptive noise.alpha_max=0.119 sampler=sfm``
    - ``alpha_max = 0.119`` = α*(δ = 0.1) for |V| = 30,522, d = 768 (S-FLM Table 4 formula; 0.121 is the |V| ≈ 50K value used on OWT / TinyStories)
    - Adaptive refit as on OWT: ``adaptive_refit_every=50``, ``adaptive_buffer_size=25600``, ``adaptive_ema=0.9``, ``adaptive_uniform_mix=1e-3``
- Seed: {1, 2, 3}
---

## Naive Baselines, LM1B Exp: Setting Up

- Training (identical for all methods = the LM1B recipe of MDLM, DUO and FLM)
  - Training Steps: **1M**, Batch Size: **512**, Max Seq Len: **128**, bf16, EMA 0.9999 (65.5B tokens per run)
  - Optimizer: AdamW (= Adam at weight decay 0, as in FLM)
    - LR: {3e-4, 1e-3, 5e-3} (sweep LR to see the results), Weight Decay: 0.0
    - Betas: (0.9, 0.999), eps: 1e-8, Gradient Clip: 1.0
    - Schedule: linear warmup 0 → LR (full LR, eg, if use LR=1e-3, then linear warmup 0 → 1e-3) over **2,500** steps, then constant (``lr_scheduler=constant_warmup``)
  - Time sampling: low-discrepancy (antithetic) t, ``training.sampling_eps=1e-3``
  - All of the above are the defaults in ``configs/config.yaml``; only ``data``, ``model.length``, the method overrides and ``seed`` change
  - AR also trains 1M steps (FLM protocol: every baseline gets the same 1M iterations; MDLM instead gave AR 0.5M steps to match tokens seen)

---

## Naive Baselines, LM1B Exp: Setting Up

- Default Evaluation (paper protocol)
  - Likelihood (``mode=ppl_eval``, LM1B test split)
    - AR: exact PPL; MDLM / DUO: NELBO bound (one Monte Carlo t per sequence, low-discrepancy)
    - FLM / S-FLM: ``ppl.json`` holds the denoising-CE flow bound, not comparable with the MDLM / DUO bound (FLM reports no PPL)
  - Generation (``mode=sample_eval``): **1024** samples × 128 tokens, float64 sampling, T = 1.0, **1024 sampling steps** (FLM Table 10)
    - GenPPL under GPT-2 Large + mean per-sample unigram entropy (LM1B data entropy: 4.31)
    - MDLM, DUO: ancestral sampler, ``noise_removal=ancestral`` (FLM: "ancestral sampler with temperature 1.0" for all discrete baselines)
    - FLM: Euler; argmax on the last step (built in)
    - AR: ``p_nucleus=1.0``, no greedy
    - S-FLM + Trunc + Ada: exact velocity, top_k_v = 1 (top-1), greedy decoding for the last step (TinyStories convention; the S-FLM paper has no LM1B setting)

---

## Naive Baselines, LM1B Exp: Setting Up

- Paper Targets (packed LM1B, L = 128, 1M steps)

| Method | Test PPL ↓ | GenPPL ↓ (entropy), 1024 steps, T = 1.0 |
|---|---|---|
| AR | 22.8 (DUO Tab. 1, from Arriola et al. 2025) | — |
| MDLM | ≤ 31.8 (DUO Tab. 1, from Arriola et al. 2025) | 109.21 (4.32) (FLM Tab. 10) |
| DUO | ≤ 33.7 with CL; **≤ 35.0 w/o CL** (DUO Tab. 1, Tab. 3) | 98.14 (4.31) (FLM Tab. 10) |
| FLM | not reported | 96.91 (4.29) (FLM Tab. 10) |
| S-FLM + Trunc + Ada | no LM1B result in the paper | no LM1B result in the paper |

  - GenPPL vs sampling steps (8 – 1024): FLM Fig. 11 = the T = 1.0 column of the frontier below
  - Unpacked numbers (pad / truncate to 128) are **not** targets here: AR 22.32 (0.5M steps), MDLM ≤ 27.04, DUO ≤ 29.9
  - FLM does not say whether its retrained DUO used the curriculum; our ``duo-base`` has none, so DUO's GenPPL may differ

---

## Naive Baselines, LM1B Exp: Setting Up

- GenPPL & Entropy Frontier Evaluation
  - Refer to ``/home/sc3379/workspace/research/s-flm-dev/s-flm/papers/Language Modeling with Hyperspherical Flows.pdf``, Figure 10, draw the GenPPL (Y axis) vs Entropy (X axis) frontier line for each NFE 
  - Cells:
    - For each method: {MDLM, DUO, FLM}, evaluate on the seed-varying = {1, 2, 3} pretrained models
      - NFE: {1, 4, 8, 16, 32, 64, 128, 256, 512, 1024} (512 and 1024 added to cover FLM Fig. 11 / Table 10)
      - T: {0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20}
  - Draw 512 samples for each cell
  - Draw the GenPPL (Y axis) vs Entropy (X axis) frontier line for each NFE, output in ``experiments/naive_ar_lm1b_s128``
  - Report the mean and std across 3 seeds as solid line and the shadow of the frontier

## Wandb and GPU Usage

Use WandB API key in .wandb.env to upload the metric to WandB, project name: hbfm_elbo_tinystories_256 . Enable the wandb for this experiment

Conduct experiments on desa partition and GCP (in project hyper-dlm with sc3379@cornell.edu account), use desa first, since GCP is costly. Don't use ch2263 for this experiment, use GCP instead. Copy the results from GCP to outputs/hbfm_elbo_tinystories_256 periodically. Your working directory on GCP is ~/workspace/research/s-flm_lm1b