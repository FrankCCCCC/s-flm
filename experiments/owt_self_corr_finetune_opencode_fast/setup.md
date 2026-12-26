## GOAL

Load the released pre-trained checkpoints of DUO, S-FLM, MDLM and AR (pre-trained on OWT, then fine-tuned on OpenCoder, https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetune, directory: owt_opencode_finetune)
. Fine-tune (SFT) all four and self-correct DUO and S-FLM on OpenCoder and OpenCoder pass@k=0 hard subset and evaluate on HumanEval and the OpenCoder held-out problems with hyperparameters set from related work for a fair comparison. I want to know how much improvement does the self correction fine-tuning bring in comparison to SFT fine-tuning; also test how `sampler.last_step_evidence` and `sampler.posterior_decode_weight` affect the results.

- OpenCoder: Use dataloader.py to prepare it (OpenCoder-LLM/opc-sft-stage2, 1000 problems held out: `data.heldout_size=1000`)
- OpenCoder pass@k=0 hard subset: Let k=5, generate the pass@5=0 hard subset for OpenCoder for each seed of DUO and S-FLM with that seed's init checkpoint from huggingface (https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetune) below: 5 answers per problem of the full training split (without the problems whose reference solution fails its own tests), Evaluation 2 sampler, 256 sampling steps, EMA weights, sampling seed {1,2,3} respectively (DUO: ancestral, temperature 1e-3, greedy noise removal, standard decode (w 0); S-FLM: exact velocity, top_k_v = 1, temperature 1.0, greedy last step), same as the previous `tinygsm_pretrained/opencode_finetune/hard_k5`; if all 5 answers are wrong, include the problem. Save under `self_corr_data_cache/`. Let DUO: `owt_pretrained/opencode_finetune/hard_k5_seed{seed}/duo` and S-FLM: `owt_pretrained/opencode_finetune/hard_k5_seed{seed}/sfm`.

## OpenCoder Fine Tune Exp: Setting Up

<!-- Check the checkpoint and hard subset generation for S-FLM, vlaid loss are not consistent across seeds -->

- Training
    - Init from Huggingface: https://huggingface.co/FrankCCCCC/owt_tinygsm_code_countdown_finetune (directory: owt_opencode_finetune; `INIT_CKPT`): the OpenCoder SFT of the OWT release, `experiments/owt_opencode_finetune`, seed {1,2,3}, latest (final-step) checkpoint of each seed, used for both the hard subset and the init
        - DUO: `owt_opencode_finetune/duo_seed{seed}/checkpoints/`: seed 1 `ep156_step70000_val0.0628.ckpt`, seed 2 `ep156_step70000_val0.0720.ckpt`, seed 3 `ep156_step70000_val0.0678.ckpt`
        - S-FLM+trunc+ada: `owt_opencode_finetune/sfm_seed{seed}/checkpoints/`: seed 1 `ep156_step70000_val0.3208.ckpt`, seed 2 `ep156_step70000_val0.3332.ckpt`, seed 3 `ep156_step70000_val0.1666.ckpt`
        - MDLM: `owt_opencode_finetune/mdlm_seed{seed}/checkpoints/`: seed 1 `ep233_step105000_val0.1510.ckpt`, seed 2 `ep156_step70000_val0.0558.ckpt`, seed 3 `ep233_step105000_val0.1585.ckpt`
        - AR: `owt_opencode_finetune/ar_seed{seed}/checkpoints/`: seed 1 `ep66_step30000_val0.0707.ckpt`, seed 2 `ep66_step30000_val0.0704.ckpt`, seed 3 `ep66_step30000_val0.0706.ckpt`
    - Data: 
        - `data.tokenizer_name_or_path=gpt2 model.length=1024`
        - Training:
            - Full: `data=opencoder data.heldout_size=1000`
            - pass@5=0 Hard Subset: DUO and S-FLM only (MDLM and AR: Full only), generated as above
                - DUO: `owt_pretrained/opencode_finetune/hard_k5_seed{seed}/duo`
                - S-FLM: `owt_pretrained/opencode_finetune/hard_k5_seed{seed}/sfm`
        - Evaluation:
            - HumanEval: `data=humaneval`
            - OpenCoder held-out problems: `data=opencoder-heldout data.heldout_size=1000`
    - AdamW: LR: 1e-4, constant after 500-step warmup, β 0.9 / 0.999 on every parameter; weight decay 0.
    - Training Steps: **6k**, Batch Size: **512**, Max Seq Len: **1024**, bf16, EMA 0.9999 (continued from the init: EMA num_updates = its SFT steps)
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
