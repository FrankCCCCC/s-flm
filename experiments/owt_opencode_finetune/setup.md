## GOAL

Load the released OWT checkpoints of DUO, S-FLM, MDLM and AR (https://huggingface.co/jdeschena/s-flm/tree/main/owt)
and fine-tune (SFT) all four on OpenCoder (OpenCoder-LLM/opc-sft-stage2) and evaluate on HumanEval (openai/openai_humaneval) and OpenCoder (OpenCoder-LLM/opc-sft-stage2, its 1000 held-out problems)
with hyperparameters set from related work for a fair comparison


## Baselines, OWT Pretrained Exp: Setting Up

- Training
    - Init from https://huggingface.co/jdeschena/s-flm/tree/main/owt (`INIT_CKPT`)
        - DUO: `owt/duo.ckpt`
        - S-FLM+trunc+ada: `owt/sfm.ckpt`
        - MDLM: `owt/mdlm.ckpt`
        - AR: `owt/ar.ckpt`
    - Data: `data=opencoder data.heldout_size=1000`
    - AdamW: LR: 3e-3, constant after 100 warmup, β 0.9 / 0.999 on every parameter; weight decay 0.
    - Training Steps: **30k**, Batch Size: **256**, Max Seq Len: **1024**, bf16, EMA 0.9999 (restarted at the init: `trainer/prep_init.py`)
    - Convergence: score each on `data=opencoder-heldout data.heldout_size=1000` (pass@1, Evaluation 2 settings); if the best score still rose >= 2 points over the last 25 % of steps, train 50 % more steps and check again; also evaluate the best held-out checkpoint below
    - 3 random seed: {1, 2, 3}
    - All other config remain default, same as papers/Language Modeling with Hyperspherical Flows.pdf (`scripts/train/code/{duo,sfm,mdlm,ar}.sh`)
    - Checkpoint every 5k steps

---

## Baselines, OpenCoder Exp: Setting Up

- `ctrl` (original loss)
  - SELF_CORRECTION: False

---

## Baselines, OpenCoder Exp: Setting Up

- Evaluation 1: pass@1 on HumanEval (`mode=code_eval data=humaneval`) and on the OpenCoder held-out problems (`mode=code_eval data=opencoder-heldout data.heldout_size=1000`), sampling steps: {256}, EMA weights, at step 0, 10k, 20k, 30k
  - S-FLM: Exact-velocity, top_k_v = -1 (avg across vocab), greedy decoding for last sampling step
  - DUO
    - TEMPERATURE: 1.0
    - NOISE_REMOVAL: greedy
  - MDLM
    - TEMPERATURE: 1.0
    - NOISE_REMOVAL: greedy
  - AR: TEMPERATURE: 1.0

- Evaluation 2: pass@1 on HumanEval (`mode=code_eval data=humaneval`) and on the OpenCoder held-out problems (`mode=code_eval data=opencoder-heldout data.heldout_size=1000`), sampling steps: {256}, EMA weights, at step 0, 10k, 20k, 30k, top-1
  - S-FLM: Exact-velocity, top_k_v = 1 (top 1), greedy decoding for last sampling step
  - DUO
    - TEMPERATURE: 1e-3
    - NOISE_REMOVAL: greedy
  - MDLM
    - TEMPERATURE: 1e-3
    - NOISE_REMOVAL: greedy
  - AR: greedy
