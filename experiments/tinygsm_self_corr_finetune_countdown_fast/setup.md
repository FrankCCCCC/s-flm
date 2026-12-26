## GOAL

Load the released pre-trained checkpoints of DUO, S-FLM, MDLM and AR (pre-trained on TinyGSM, then fine-tuned on Countdown, https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetune)
. Fine-tune (SFT) all four and self-correct DUO and S-FLM on Countdown and Countdown pass@k=0 hard subset and evaluate on Countdown test set with hyperparameters set from related work for a fair comparison. I want to know how much improvement does the self correction fine-tuning bring in comparison to SFT fine-tuning; also test how `sampler.last_step_evidence` and `sampler.posterior_decode_weight` affect the results.

- Countdown: Use dataloader.py to prepare it
- Countdown pass@k=0 hard subset: Let k=5, generate the pass@5=0 hard subset for Countdown for each seed of DUO and S-FLM with that seed's init checkpoint below: 5 answers per problem of the full training split, Evaluation 2 sampler, 256 sampling steps, EMA weights, sampling seed {1,2,3} respectively (DUO: ancestral, temperature 1e-3, greedy noise removal, standard decode (w 0); S-FLM: exact velocity, top_k_v = 1, temperature 1.0, greedy last step), same as the previous `tinygsm_pretrained/countdown_finetune/hard_k5`; if all 5 answers are wrong, include the problem. Save under `self_corr_data_cache/`. Let DUO: `tinygsm_pretrained/countdown_finetune/hard_k5_seed{seed}/duo` and S-FLM: `tinygsm_pretrained/countdown_finetune/hard_k5_seed{seed}/sfm`.

## Countdown Fine Tune Exp: Setting Up

<!-- The checkpoint is decided by Dec 26, 2026, might not be up to latest status -->

- Training
     - Init from Huggingface: https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetune (directory: tinygsm_countdown_finetune; `INIT_CKPT`; not `/share/desa/nfs02/sc3379/sfm_home/outputs/tinygsm_countdown_finetune`, an older seed-1 run): the CountDown SFT of the TinyGSM release, `experiments/tinygsm_countdown_finetune`, seed {1,2,3}, latest (final-step) checkpoint of each seed, used for both the hard subset and the init
        - DUO: `tinygsm_countdown_finetune/duo_seed{seed}/checkpoints/`: seed 1 `ep2501_step105000_val0.4450.ckpt`, seed 2 `ep3693_step155000_val0.6372.ckpt`, seed 3 `ep1667_step70000_val0.3619.ckpt`
        - S-FLM+trunc+ada: `tinygsm_countdown_finetune/sfm_seed{seed}/checkpoints/`: seed 1 `ep1071_step45000_val1.1290.ckpt`, seed 2 `ep1071_step45000_val1.1466.ckpt`, seed 3 `ep1071_step45000_val1.1460.ckpt`
        - MDLM: `tinygsm_countdown_finetune/mdlm_seed{seed}/checkpoints/`: seed 1 `ep1071_step45000_val0.3206.ckpt`, seed 2 `ep2501_step105000_val0.4488.ckpt`, seed 3 `ep1667_step70000_val0.3724.ckpt`
        - AR: `tinygsm_countdown_finetune/ar_seed{seed}/checkpoints/`: seed 1 `ep714_step30000_val0.9122.ckpt`, seed 2 `ep714_step30000_val0.9141.ckpt`, seed 3 `ep714_step30000_val0.9147.ckpt`
    - Data: 
        - `data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M model.length=512`
        - Training:
            - Full: `data=countdown`
            - pass@5=0 Hard Subset: DUO and S-FLM only (MDLM and AR: Full only), generated as above
                - DUO: `tinygsm_pretrained/countdown_finetune/hard_k5_seed{seed}/duo`
                - S-FLM: `tinygsm_pretrained/countdown_finetune/hard_k5_seed{seed}/sfm`
        - Evaluation:
            - Countdown test set: `data=countdown-test data.test_size=1000` (a fixed 1,000-problem subset)
    - AdamW: LR: 1e-4, constant after 125-step warmup, β 0.9 / 0.999 on every parameter; weight decay 0.
    - Training Steps: **1k**, Batch Size: **512**, Max Seq Len: **512**, bf16, EMA 0.9999 (continued from the init: EMA num_updates = its SFT steps)
    - 3 random seed: {1, 2, 3}
    - All other config remain default, same as papers/Language Modeling with Hyperspherical Flows.pdf (`scripts/train/countdown/{duo,sfm,mdlm,ar}.sh`)
    - Checkpoint every 100 steps

---

## Countdown Fine Tune Exp: Setting Up

- Arms:
    - `ctrl` (original loss) control group: Fine tune 4 models with original SFT loss as control group baseline
        - SELF_CORRECTION: False
    - `sc`: Self-Correction fine tuning group: Fine tune S-FLM and DUO with self correction loss.
        - SELF_CORRECTION: True
        - SELF_CORRECTION_TARGET: argmax
        - SELF_CORRECTION_GAMMA: {1.0, 0.9}
        - SELF_CORRECTION_RAMP: [0, 0]
        - Schedule Sampling \tau: {0.5, 0.8, 1.0}

---

## Countdown Fine Tune Exp: Setting Up

- Evaluation 1: Countdown test accuracy (`mode=countdown_eval, data=countdown-test data.test_size=1000`), sampling steps: {256}, EMA weights, at step 0, 500, 1k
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

- Evaluation 2: Countdown test accuracy (`mode=countdown_eval, data=countdown-test data.test_size=1000`), sampling steps: {256}, EMA weights, at step 0, 500, 1k, top-1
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
