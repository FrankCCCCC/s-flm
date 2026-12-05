#!/usr/bin/env python
"""Build the OpenCoder data caches of loader.py ahead of training, so parallel SFT jobs do not build the same cache at
once: the SFT train / validation cache (data=opencoder) and the held-out problems (data=opencoder-heldout), for one
tokenizer, sequence length and held-out size. A cache that already exists is loaded, not rebuilt.

Usage (on a compute node): python databench/opencoder/prep_data.py [--tokenizer gpt2] [--length 1024] [--heldout_size 1000]
"""
import argparse
import os
import sys

import hydra

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
import dataloader  # noqa: E402
from databench.opencoder.loader import get_code_heldout_dataset, get_code_sft_dataset  # noqa: E402


def compose(data, a):
  with hydra.initialize_config_dir(config_dir=f'{REPO}/configs', version_base=None):
    return hydra.compose(config_name='config', overrides=[
      f'data={data}', f'data.cache_dir={a.cache_dir}', f'data.tokenizer_name_or_path={a.tokenizer}',
      f'data.heldout_size={a.heldout_size}', f'model.length={a.length}'])


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('--tokenizer', default='gpt2')
  ap.add_argument('--length', type=int, default=1024)
  ap.add_argument('--heldout_size', type=int, default=1000)
  ap.add_argument('--cache_dir', default=f'{REPO}/data_cache')
  a = ap.parse_args()
  cfg = compose('opencoder', a)
  sft = get_code_sft_dataset(cfg, dataloader.get_tokenizer(cfg))
  cfg = compose('opencoder-heldout', a)
  heldout = get_code_heldout_dataset(cfg, dataloader.get_tokenizer(cfg))
  print(f'OpenCoder {a.tokenizer} length {a.length}: SFT train {len(sft["train"])}, validation '
        f'{len(sft["validation"])}; held-out {len(heldout)}', flush=True)
