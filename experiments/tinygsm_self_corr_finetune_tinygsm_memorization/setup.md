## GOAL

Load the released/SFT/SC TinyGSM checkpoints of DUO, S-FLM, MDLM and AR from https://huggingface.co/jdeschena/s-flm/tree/main/tinygsm and `experiments/tinygsm_self_corr_finetune_tinygsm` (no new training). I want to know how many problems have been memorized by the model after pre-training/SFT/SC fine-tuning. 

- TinyGSM: Use dataloader.py to prepare it
- TinyGSM pass@k=0 hard subset: Let k=5, Download the pass@5=0 hard subset for TinyGSM from https://huggingface.co/datasets/FrankCCCCC/self_corr_data_cache/tree/main. Let DUO: `tinygsm_pretrained/hard_k5/duo` and S-FLM: `tinygsm_pretrained/hard_k5/sfm`.

Quantify the memorized correct answer for init, ctrl, and sc fine-tuned models with 5k, 10K, 20K, and 30K steps for 180 sampling steps, e1 and e2 respectively. For each config, report the accuracy (divided by the size of dataset) listed for each evaluation dataset below

1. `cm`: correct prediction and memorized, in 2 dimensions (decide (1) first, then (2) against that source)
    (1) Where does it come from?
        (A) `copy`: identical to the program in TinyGSM training dataset, exclude `label`
        (B) `label`: identical to the label solution (TinyGSM sets only; GSM8K labels are natural language, not code; if one sample belong to `copy` and `label` in the mean time, count into `label`).  
    (2) How similar?
        (A) `ast`: Exclude exact, but has same statements after the docstring (parsed by `ast`, formatting and comments ignored).
        (B) `exact`: Exactly identical to one of program in TinyGSM or the label solution; if one sample belong to `ast` and `exact` in the mean time, count into `exact`
2. `cnm`: correct prediction but not memorized
3. `w`: wrong prediction, 

The metrics of each dataset should have sum = 1.0 .

For the evaluation dataset, evaluate the model with both training subset and GSM8K test set as following

1. `init` (Pre-trained) AR, MDLM, S-FLM, and DUO: 
    (1) Pre-trained on All: {
        `tinygsm_train`: {
            def: subsample 2000 sample from TinyGSM training dataset, 
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        }, 
        `gsm8k_test`: {
            def: GSM8K test dataset,
            metric: {`cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        }}
2. `ctrl` (SFT) AR, MDLM (AR and MDLM are All only), S-FLM, and DUO: 
    (1) SFT Fine-Tuned on All: {
        `tinygsm_train`: {
            def: subsample 2000 sample from TinyGSM training dataset,
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        },
        `gsm8k_test`: {
            def: GSM8K test dataset,
            metric: {`cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        },
        `hard_subset` (S-FLM and DUO only): {
            def: subsample 2000 sample from TinyGSM training hard dataset for each model,
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        }}
    (2) SFT Fine-Tuned on Hard subset (S-FLM and DUO only): {
        `tinygsm_train`: {
            def: subsample 2000 sample from TinyGSM training dataset,
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        },
        `gsm8k_test`: {
            def: GSM8K test dataset,
            metric: {`cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        },
        `hard_subset` (S-FLM and DUO only): {
            def: subsample 2000 sample from TinyGSM training hard dataset for each model,
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        }}
3. `SC` (Self Correction) S-FLM, and DUO: 
    (1) SC Fine-Tuned on All: {
        `tinygsm_train`: {
            def: subsample 2000 sample from TinyGSM training dataset,
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        },
        `gsm8k_test`: {
            def: GSM8K test dataset,
            metric: {`cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        },
        `hard_subset` (S-FLM and DUO only): {
            def: subsample 2000 sample from TinyGSM training hard dataset for each model,
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        }}
    (2) SC Fine-Tuned on Hard subset: {
        `tinygsm_train`: {
            def: subsample 2000 sample from TinyGSM training dataset,
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        },
        `gsm8k_test`: {
            def: GSM8K test dataset,
            metric: {`cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        },
        `hard_subset` (S-FLM and DUO only): {
            def: subsample 2000 sample from TinyGSM training hard dataset for each model,
            metric: {`cm-label-ast`, `cm-label-exact`, `cm-copy-ast`, `cm-copy-exact`, `cnm`, `w`}
        }}

For `hard_subset`, evaluate every fine-tuned DUO / S-FLM model (All and Hard subset) on the 2000 subsample from its own hard subset, that is to say, evaluate DUO on 2000 subsample from DUO's own hard subset and evaluate S-FLM on 2000 subsample from S-FLM's own hard subset. Use one fixed 2000 subsample per dataset (TinyGSM training, DUO hard, S-FLM hard), shared by every model, checkpoint and seed. Meanwhile, draw `tinygsm_train` from the rows outside both hard subsets (so the subsample of TinyGSM training set is not overlapping the hard subset of DUO and S-FLM). Here is a bullet point list for the data preparation

1. `tinygsm_train`: Exclude every row of the DUO and S-FLM hard subsets (not only the 2000 drawn), draw 2000 scorable samples (label program returns a number) from the TinyGSM training dataset
2. `gsm8k_test`: Same as GSM8K test dataset
3. `hard_subset`: draw 2000 samples from the hard TinyGSM training dataset, build `hard_subset_duo` for DUO and `hard_subset_sflm` for S-FLM

The relation between the evaluation dataset, metric, and dictionary cache can be listed as following (partialy)

| evaluation set | `cm-label-{ast,exact}` | `cm-copy-{ast,exact}` |
|---|---|---|
| `tinygsm_train` | `tinygsm_train_dict` | `tinygsm_train_dict` |
| `hard_subset` (DUO) | `hard_subset_duo_dict` | `tinygsm_train_dict` |
| `hard_subset` (S-FLM) | `hard_subset_sflm_dict` | `tinygsm_train_dict` |
| `gsm8k_test` | not reported | `tinygsm_train_dict` |

Average the acc over 3 seeds except for init (pre-trained) checkpoint since there's only one. Run the paper's arms first (ctrl; sc \gamma=1.0, \tau=0.5 DUO / \tau=1.0 S-FLM; DUO w \in {0, 0.5}), then the rest.

Implement the subsample and metric in databench/tinygsm. Make sure the codebase is simple, concise, human-readable, well-organized, avoid weird abbrivation. Make sure it's easy to understand and mainteinable. Also, to speed up the matching, build a dictionary cache for TinyGSM training dataset (`tinygsm_train_dict`: every row of the training split, not only the 2000 of `tinygsm_train`), hard subset (`hard_subset_duo_dict` and `hard_subset_sflm_dict`) with answer (the program: one hashed key for `exact`, one for `ast`) as key.

Put the generated dataset under `self_corr_data_cache/tinygsm_subsample` with
1. `tinygsm_train`: `self_corr_data_cache/tinygsm_subsample/tinygsm_train`
2. `hard_subset`: 
    (1) `self_corr_data_cache/tinygsm_subsample/hard_subset_duo`
    (2) `self_corr_data_cache/tinygsm_subsample/hard_subset_sflm`
3. Dictionary
    (1) `self_corr_data_cache/tinygsm_subsample/dict/tinygsm_train_dict`
    (2) `self_corr_data_cache/tinygsm_subsample/dict/hard_subset_duo_dict`
    (3) `self_corr_data_cache/tinygsm_subsample/dict/hard_subset_sflm_dict`

Upload to huggingface `https://huggingface.co/datasets/FrankCCCCC/self_corr_data_cache/tree/main` after the dataset built.

## TinyGSM Fine Tune Exp: Setting Up

- Training
    - Init from https://huggingface.co/jdeschena/s-flm/tree/main/tinygsm (`FINETUNE_PATH`)
        - DUO: `tinygsm/duo.ckpt`
        - S-FLM+trunc+ada: `tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt`
        - MDLM: `tinygsm/mdlm.ckpt`
        - AR: `tinygsm/ar.ckpt`
    - Data: 
        - `data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M model.length=512`
        - Training:
            - Full: `data=tiny-gsm`
            - pass@5=0 Hard Subset (DUO and S-FLM only): Download from https://huggingface.co/datasets/FrankCCCCC/self_corr_data_cache/tree/main, 
                - DUO: `tinygsm_pretrained/hard_k5/duo`
                - S-FLM: `tinygsm_pretrained/hard_k5/sfm`
        - Evaluation:
            - GSM8K test set: `data=gsm8k-test`
    <!-- - AdamW: LR: 1e-4, constant after 2.5k warmup, β 0.9 / 0.999 on every parameter; weight decay 0.
    - Training Steps: **30k**, Batch Size: **512**, Max Seq Len: **512**, bf16, EMA 0.9999 (continued from the release: EMA num_updates 250k) (No training needed) -->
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
        - SELF_CORRECTION_GAMMA: {1.0, 0.9, 0.5}
        - SELF_CORRECTION_RAMP: [0, 0]
        - Schedule Sampling \tau: {0.5, 0.8, 1.0}

---

## TinyGSM Fine Tune Exp: Setting Up

- Evaluation 1: pass@1 on GSM8K test set (`mode=gsm8k_eval, data=gsm8k-test`), sampling steps: {180}, EMA weights, at step 0, 5k, 10k, 20k, 30k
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

- Evaluation 2: pass@1 on GSM8K test set (`mode=gsm8k_eval, data=gsm8k-test`), sampling steps: {180}, EMA weights, at step 0, 5k, 10k, 20k, 30k, top-1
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
