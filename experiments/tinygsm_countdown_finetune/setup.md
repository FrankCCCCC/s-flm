## GOAL

Load the released TinyGSM checkpoints of DUO, S-FLM, MDLM and AR (https://huggingface.co/jdeschena/s-flm/tree/main/tinygsm)
and fine-tune (SFT) all four on Countdown (HuggingFaceTB/Countdown-Task-GOLD)
with hyperparameters set from related work for a fair comparison. Evaluate on Countdown test subset (HuggingFaceTB/Countdown-Task-GOLD)

## Baselines, TinyGSM Pretrained Exp: Setting Up

- Training
    - Init from https://huggingface.co/jdeschena/s-flm/tree/main/tinygsm (`FINETUNE_PATH`)
        - DUO: `tinygsm/duo.ckpt`
        - S-FLM+trunc+ada: `tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt`
        - MDLM: `tinygsm/mdlm.ckpt`
        - AR: `tinygsm/ar.ckpt`
    - Data: `data=countdown`; training and evaluation with `data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M model.length=512`
    - AdamW: LR: 1e-4, constant after 2.5k warmup, β 0.9 / 0.999 on every parameter; weight decay 0.
    - Training Steps: **30k**, Batch Size: **512**, Max Seq Len: **512**, bf16, EMA 0.9999 (restarted at the init: EMA num_updates 0)
    - Convergence: score each on `data=countdown-heldout data.heldout_size=500` (Evaluation 2 settings); if the best score still rose >= 2 points over the last 25 % of steps, train 50 % more steps and check again; also evaluate the best held-out checkpoint below
    - 3 random seed: {1, 2, 3}
    - All other config remain default, same as papers/Language Modeling with Hyperspherical Flows.pdf (`scripts/train/countdown/{duo,sfm,mdlm,ar}.sh`)
    - Checkpoint every 5k steps

---

## Baselines, CountDown Exp: Setting Up

- `ctrl` (original loss)
  - SELF_CORRECTION: False

---

## Baselines, CountDown Exp: Setting Up

- Evaluation 1: Countdown test accuracy, `mode=countdown_eval data=countdown-test`, sampling steps: {256}, EMA weights, at step 0, 10k, 20k, 30k
  - S-FLM: Exact-velocity, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - DUO
    - TEMPERATURE: 1.0
    - NOISE_REMOVAL: greedy
  - MDLM
    - TEMPERATURE: 1.0
    - NOISE_REMOVAL: greedy
  - AR: TEMPERATURE: 1.0

- Evaluation 2: Countdown test accuracy, `mode=countdown_eval data=countdown-test`, sampling steps: {256}, EMA weights, at step 0, 10k, 20k, 30k, top-1
  - S-FLM: Exact-velocity, top_k_v = 1 (top 1), greedy decoding for last sampling step
  - DUO
    - TEMPERATURE: 1e-3
    - NOISE_REMOVAL: greedy
  - MDLM
    - TEMPERATURE: 1e-3
    - NOISE_REMOVAL: greedy
  - AR: greedy
