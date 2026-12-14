## GOAL

Load the released pre-trained checkpoints of DUO, S-FLM, MDLM and AR (pre-trained on TinyGSM, the fine-tuned on Countdown, https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetune)
. Fine-tune (SFT) all four and self-correct DUO and S-FLM on Countdown and Countdown pass@k=0 hard subset and evaluate on Countdown test set with hyperparameters set from related work for a fair comparison. I want to know how much improvement does the self correction fine-tuning bring in comparison to SFT fine-tuning; also test how `sampler.posterior_evidence` affects the results.

- Countdown: Use dataloader.py to prepare it
- Countdown pass@k=0 hard subset: Let k=5, Download the pass@5=0 hard subset for TinyGSM from https://huggingface.co/datasets/FrankCCCCC/self_corr_data_cache/tree/main. Let DUO: `tinygsm_pretrained_countdown_finetune/hard_k5/duo` and S-FLM: `tinygsm_pretrained_countdown_finetune/hard_k5/sfm`.

## TinyGSM Fine Tune Exp: Setting Up

- Training
    - Init from https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetune (`FINETUNE_PATH`)
        - DUO: `tinygsm/duo.ckpt`
        - S-FLM+trunc+ada: `tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt`
        - MDLM: `tinygsm/mdlm.ckpt`
        - AR: `tinygsm/ar.ckpt`
    - Data: 
        - `data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M model.length=512`
        - Training:
            - Full: `data=tiny-gsm`
            - pass@5=0 Hard Subset: Download from https://huggingface.co/datasets/FrankCCCCC/self_corr_data_cache/tree/main, 
                - DUO: `tinygsm_pretrained/hard_k5/duo`
                - S-FLM: `tinygsm_pretrained/hard_k5/sfm`
        - Evaluation:
            - GSM8K test set: `data=gsm8k-test`
    - AdamW: LR: 1e-4, constant after 2.5k warmup, β 0.9 / 0.999 on every parameter; weight decay 0.
    - Training Steps: **30k**, Batch Size: **512**, Max Seq Len: **512**, bf16, EMA 0.9999 (continued from the release: EMA num_updates 250k)
    - 3 random seed: {1, 2, 3}
    - All other config remain default, same as papers/Language Modeling with Hyperspherical Flows.pdf (`scripts/train/tinygsm/{duo,sfm_sphere_dit_truncated_adaptive_no_renorm,mdlm,ar}.sh`)
    - Checkpoint every 5k steps

---

## TinyGSM Fine Tune Exp: Setting Up

- Arms:
    - `ctrl` (original loss) control group: Fine tune 4 models with original SFT loss as control group baseline
        - SELF_CORRECTION: False
    - `sc`: Self-Correction fine tuning group: Fine tune S-FLM and DUO with self correction loss.
        - SELF_CORRECTION: True
        - SELF_CORRECTION_TARGET: argmax
        - SELF_CORRECTION_GAMMA: 1.0
        - SELF_CORRECTION_RAMP: [0, 0]
        - soft mixing: {1.0, 0.9, 0.5}
        - Schedule Sampling \tau: {0.5, 0.8, 1.0}

---

## TinyGSM Fine Tune Exp: Setting Up

- Evaluation 1: pass@1 on GSM8K test set (`mode=gsm8k_eval, data=gsm8k-test`), sampling steps: {4, 8, 16, 32, 64, 128, 180, 1024}, EMA weights, at step 0, 5k, 10k, 20k, 30k
    - S-FLM: 
        - Exact-velocity, top_k_v = -1 (avg across vocab)
        - Greedy decoding for last sampling step
    - DUO
        - TEMPERATURE: 1.0
        - NOISE_REMOVAL: greedy
        - `sampler.last_step_evidence`: {0, 0.4, 0.45, 0.5, 1.0}
    - MDLM
        - TEMPERATURE: 1.0
        - NOISE_REMOVAL: greedy
    - AR: 
        - TEMPERATURE: 1.0

- Evaluation 2: pass@1 on GSM8K test set (`mode=gsm8k_eval, data=gsm8k-test`), sampling steps: {4, 8, 16, 32, 64, 128, 180, 1024}, EMA weights, at step 0, 5k, 10k, 20k, 30k, top-1
    - S-FLM: 
        - Exact-velocity, top_k_v = 1 (top 1)
        - Greedy decoding for last sampling step
    - DUO
        - TEMPERATURE: 1e-3
        - NOISE_REMOVAL: greedy
        - `sampler.posterior_decode_weight` (`sampler.posterior_decode=True`; w 0 = `False`): {0, 0.4, 0.45, 0.5, 1.0}
    - MDLM
        - TEMPERATURE: 1e-3
        - NOISE_REMOVAL: greedy
    - AR: 
        - TEMPERATURE: 1e-3
        - Greedy
