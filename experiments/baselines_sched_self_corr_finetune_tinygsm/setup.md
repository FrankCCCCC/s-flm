## GOAL

Read Agent.md, I want to know if self-correction fine-tuning with schedule sampleing and prioritize hard problems performs better than the original loss CE / NELBO for DUO and S-FLM+trunc+ada on TinyGSM.

- Schedule Sampling: For init state z_0, model f_{\theta}, sample bridge z_t \sim q( \cdot | z_0, x=f_{\theta}(z_0)), but during training, we only sample bad bridge z_t till \tau (which mean draw t \in [0, \tau]), \tau < T, T is terminal time at data distribution. Add an option to let user choose \tau. \tau in [0, 1], 0 is at noise and 1 is at data.
- Prioritize Hard Problems: Before fine tuning, evaluate the training set with pass@k with 180 sampling steps. Only choose pass@k=0 subset to fine tune. Add an option to let user choose k. S-FLM: Exact-velocity, top_k_v = 1 (top 1), greedy decoding for last sampling step. DUO: TEMPERATURE: 1e-3, NOISE_REMOVAL: greedy

## Baselines, TinyGSM Exp: Setting Up

- Training
    - Init from https://huggingface.co/jdeschena/s-flm/tree/main/tinygsm (`FINETUNE_PATH`)
        - DUO: `tinygsm/duo.ckpt`
        - S-FLM+trunc+ada: `tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt`
    - AdamW: LR: 1e-4, constant after 2.5k warmup, β 0.9 / 0.999 on every parameter; weight decay 0.
    - Training Steps: **30k**, Batch Size: **512**, Max Seq Len: **512**, bf16, EMA 0.9999
    - 1 random seed: {1}
    - All other config remain default, same as papers/Language Modeling with Hyperspherical Flows.pdf (`scripts/train/tinygsm/{duo,sfm_sphere_dit_truncated_adaptive_no_renorm}.sh`)

---

## Baselines, TinyGSM Exp: Setting Up

- `ctrl` (original loss)
  - SELF_CORRECTION: False
- `sc`
  - SELF_CORRECTION: True
  - SELF_CORRECTION_TARGET: argmax
  - SELF_CORRECTION_GAMMA: 1.0
  - SELF_CORRECTION_RAMP: [0, 0]
  - soft mixing: {1.0, 0.9, 0.5, 0.1}
- pass@k: {5, None (no Prioritize Hard Problems)}
- Schedule Sampling \tau: {0.2, 0.5, 0.8, 1.0}

---

## Baselines, TinyGSM Exp: Setting Up

- Evaluation 1: GSM8K test accuracy, `mode=gsm8k_eval data=gsm8k-test`, sampling steps: {180}, EMA weights, at step 0, 10k, 20k, 30k
  - S-FLM: Exact-velocity, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - DUO
    - TEMPERATURE: 1.0
    - NOISE_REMOVAL: greedy

- Evaluation 2: GSM8K test accuracy, `mode=gsm8k_eval data=gsm8k-test`, sampling steps: {180}, EMA weights, at step 0, 10k, 20k, 30k, top-1
  - S-FLM: Exact-velocity, top_k_v = 1 (top 1), greedy decoding for last sampling step
  - DUO
    - TEMPERATURE: 1e-3
    - NOISE_REMOVAL: greedy
