#!/usr/bin/env python
"""Build the Countdown data caches of loader.py ahead of training, so parallel jobs do not build the same cache at once:
the SFT train / validation cache (data=countdown) and the test subset (data=countdown-test), for one tokenizer, sequence
length and test size. A cache that already exists is loaded, not rebuilt.

Usage (on a compute node): python databench/countdown/prep_data.py [--tokenizer gpt2] [--length 1024] [--test_size 1000]
"""
import argparse
import os
import sys

import hydra

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
import dataloader  # noqa: E402
from databench.countdown.loader import get_countdown_dataset, get_countdown_test_dataset  # noqa: E402


def compose(data, a, *overrides):
  with hydra.initialize_config_dir(config_dir=f'{REPO}/configs', version_base=None):
    return hydra.compose(config_name='config', overrides=[
      f'data={data}', f'data.cache_dir={a.cache_dir}', f'data.tokenizer_name_or_path={a.tokenizer}',
      f'model.length={a.length}', *overrides])


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('--tokenizer', default='gpt2')
  ap.add_argument('--length', type=int, default=1024)
  ap.add_argument('--test_size', type=int, default=1000)
  ap.add_argument('--cache_dir', default=f'{REPO}/data_cache')
  a = ap.parse_args()
  cfg = compose('countdown', a)
  sft = get_countdown_dataset(cfg, dataloader.get_tokenizer(cfg))
  cfg = compose('countdown-test', a, f'data.test_size={a.test_size}')
  test = get_countdown_test_dataset(cfg, dataloader.get_tokenizer(cfg))
  print(f'Countdown {a.tokenizer} length {a.length}: SFT train {len(sft["train"])}, validation '
        f'{len(sft["validation"])}; test {len(test)}', flush=True)
