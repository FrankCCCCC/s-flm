#!/bin/bash
# Released TinyGSM checkpoints, the pass@5 = 0 hard subsets, and the TinyGSM / GSM8K test caches (setup.md).
# Run by `sweep.py --stage prep` inside a Run:AI CPU pod (its header sets PATH, HF_HOME and the working directory).
set -euo pipefail
SFM_HOME=/mnt/lidiap-alignai/scratch/yctang/syc_workspace/sfm_home

until grep -q ENV_OK "$(dirname "$0")/logs/prep_env.log"; do sleep 30; done   # prep_env.sh (the env build job)
[ -f ${SFM_HOME}/s-flm_release/tinygsm/ar.ckpt ] || huggingface-cli download jdeschena/s-flm tinygsm/duo.ckpt \
  tinygsm/mdlm.ckpt tinygsm/ar.ckpt tinygsm/sfm/sphere_dit_truncated_adaptive_no_renorm.ckpt \
  --local-dir ${SFM_HOME}/s-flm_release
[ -d ${SFM_HOME}/self_corr_data_cache/tinygsm_pretrained ] || huggingface-cli download FrankCCCCC/self_corr_data_cache \
  --repo-type dataset --local-dir ${SFM_HOME}/self_corr_data_cache

# the data args of scripts/{train,sample}/tinygsm/*.sh; gsm8k-test's data_path default is another cluster's
python - <<'EOF'
import hydra
import dataloader
D = ['data.cache_dir=data_cache', 'data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M', 'model.length=512']
with hydra.initialize_config_dir(config_dir=f'{__import__("os").getcwd()}/configs', version_base=None):
  tgsm = hydra.compose(config_name='config', overrides=D + [
    'data=tiny-gsm', 'data.wrap=False', 'data.train_on_prompt=False', 'data.train_on_pad=True',
    'data.filter_too_long=True', 'loader.num_workers=8'])
  gsm8k = hydra.compose(config_name='config', overrides=D + ['data=gsm8k-test', 'data.data_path=data/gsm8k_test.json'])
tok = dataloader.get_tokenizer(tgsm)
print(dataloader.get_tiny_gsm_dataset(tgsm, tok))
print(dataloader.get_gsm8k_test_dataset(gsm8k, tok))
EOF
echo PREP_DONE
