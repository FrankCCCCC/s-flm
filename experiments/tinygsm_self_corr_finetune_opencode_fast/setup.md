## GOAL

Load the released pre-trained checkpoints of DUO, S-FLM, MDLM and AR (pre-trained on TinyGSM, then fine-tuned on OpenCoder, https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetune, directory: tinygsm_opencode_finetune)
. Fine-tune (SFT) all four and self-correct DUO and S-FLM on OpenCoder and OpenCoder pass@k=0 hard subset and evaluate on HumanEval and the OpenCoder held-out problems with hyperparameters set from related work for a fair comparison. I want to know how much improvement does the self correction fine-tuning bring in comparison to SFT fine-tuning; also test how `sampler.last_step_evidence` and `sampler.posterior_decode_weight` affect the results.

- OpenCoder: Use dataloader.py to prepare it (OpenCoder-LLM/opc-sft-stage2, 1000 problems held out: `data.heldout_size=1000`)
- OpenCoder pass@k=0 hard subset: Let k=5, Download the pass@5=0 hard subset for OpenCoder from https://huggingface.co/datasets/FrankCCCCC/self_corr_data_cache/tree/main. Let DUO: `tinygsm_pretrained/opencode_finetune/hard_k5_seed{seed}/duo` and S-FLM: `tinygsm_pretrained/opencode_finetune/hard_k5_seed{seed}/sfm`.

## OpenCoder Fine Tune Exp: Setting Up

<!-- Check the checkpoint and hard subset generation -->

- Training
    - Init from `/share/desa/nfs02/sc3379/sfm_home/outputs/` (or from Huggingface: https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetun; direcotry: owt_countdown_finetune; `FINETUNE_PATH`): the OpenCoder SFT of the TinyGSM release, `experiments/tinygsm_opencode_finetune`, seed {1,2,3}, latest converged checkpoint respectively
        - DUO: `tinygsm_opencode_finetune/duo_seed{seed}/checkpoints/{pick the best checkpoint with lowest valid loss}`
        - S-FLM+trunc+ada: `tinygsm_opencode_finetune/sfm_seed{seed}/checkpoints/{pick the best checkpoint with lowest valid loss}`
        - MDLM: (no SFT checkpoint yet)
        - AR: (no SFT checkpoint yet)
    - Data: 
        - `data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M model.length=512`
        - Training:
            - Full: `data=opencoder data.heldout_size=1000`
            - pass@5=0 Hard Subset: Download from https://huggingface.co/datasets/FrankCCCCC/self_corr_data_cache/tree/main, 
                - DUO: `tinygsm_pretrained/opencode_finetune/hard_k5_seed{seed}/duo`
                - S-FLM: `tinygsm_pretrained/opencode_finetune/hard_k5_seed{seed}/sfm`
        - Evaluation:
            - HumanEval: `data=humaneval`
            - OpenCoder held-out problems: `data=opencoder-heldout data.heldout_size=1000`
    - AdamW: LR: 1e-4, constant after 500-step warmup, β 0.9 / 0.999 on every parameter; weight decay 0.
    - Training Steps: **6k**, Batch Size: **512**, Max Seq Len: **512**, bf16, EMA 0.9999 (continued from the init: EMA num_updates = its SFT steps)
    - 3 random seed: {1, 2, 3}
    - All other config remain default, same as papers/Language Modeling with Hyperspherical Flows.pdf (`scripts/train/code/{duo,sfm,mdlm,ar}.sh`)
    - Checkpoint every 1k steps

---

## OpenCoder Fine Tune Exp: Setting Up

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

## OpenCoder Fine Tune Exp: Setting Up

- Evaluation 1: pass@1 on HumanEval (`mode=code_eval, data=humaneval`) and on the OpenCoder held-out problems (`mode=code_eval, data=opencoder-heldout data.heldout_size=1000`), sampling steps: {256}, EMA weights, at step 0, 1k, 2k, 3k, 4k, 5k, 6k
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

- Evaluation 2: pass@1 on HumanEval (`mode=code_eval, data=humaneval`) and on the OpenCoder held-out problems (`mode=code_eval, data=opencoder-heldout data.heldout_size=1000`), sampling steps: {256}, EMA weights, at step 0, 1k, 2k, 3k, 4k, 5k, 6k, top-1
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
