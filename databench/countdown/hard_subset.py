#!/usr/bin/env python
"""The pass@k = 0 hard subset of the Countdown SFT data (setup.md of experiments/{owt,tinygsm}_self_corr_finetune_countdown_fast).

pool: lay out the train split of the SFT cache as data=countdown-test eval data, <pool>/c<i>/<test cache>: CHUNK problems
      per chunk, each K times in a row, with its train_index; <pool>/pool.json counts them (every problem has a verified
      teacher solution, so none is dropped). Then mode=countdown_eval with data.cache_dir=<pool>/c<i> writes
      <passk>/c<i>/results.json.
hard: <out>/<SFT cache>, whose train split is the problems right in none of their K samples, and <out>/hard.json.

Usage (on a compute node; an existing pool or subset is kept):
  python databench/countdown/hard_subset.py pool --pool DIR --cache_dir DIR [--tokenizer gpt2] [--length 1024]
  python databench/countdown/hard_subset.py hard --pool DIR --cache_dir DIR --passk DIR --out DIR [--tokenizer ...]
"""
import argparse
import json
import os
import shutil
import sys

import datasets
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
import dataloader  # noqa: E402
from databench.countdown.loader import _countdown_key  # noqa: E402
from databench.countdown.prep_data import compose  # noqa: E402

K, CHUNK = 5, 1_600


def build_pool(a, sft_cache, test_cache):
  if os.path.exists(f'{a.pool}/pool.json'):
    return print('pool exists:', a.pool)
  cfg = compose('countdown', a)
  tok = dataloader.get_tokenizer(cfg)
  bos, eos = tok.bos_token_id, tok.eos_token_id
  sep = tok(cfg.data.separator, add_special_tokens=False).input_ids

  def load(subset, split):
    return datasets.load_dataset('HuggingFaceTB/Countdown-Task-GOLD', subset, split=split, cache_dir=a.cache_dir)

  test = set(map(_countdown_key, load('test', 'test')))
  rows, examples = [], []   # get_countdown_dataset's rows before its train / validation split, with their problems
  for x in load(cfg.data.subset, 'train'):
    if _countdown_key(x) in test:
      continue
    question = x['messages'][-2]['content'].strip()
    p = [bos] + tok(question, add_special_tokens=False).input_ids + sep
    ids = p + tok(x['messages'][-1]['content'].strip(), add_special_tokens=False).input_ids + [eos]
    if len(ids) <= a.length:
      rows.append(np.array(ids + [eos] * (a.length - len(ids))))
      examples.append({'nums': x['nums'], 'target': x['target'], 'question': question, 'input_ids': p})
  order = datasets.Dataset.from_dict({'i': list(range(len(rows)))}).train_test_split(
    test_size=cfg.data.val_ratio, seed=cfg.data.val_seed)['train']['i']
  cache = np.asarray(datasets.load_from_disk(sft_cache)['train'].with_format('numpy')['input_ids'])
  assert (cache == np.stack([rows[i] for i in order])).all(), 'rebuilt rows != SFT cache'
  examples = [{**examples[i], 'train_index': t} for t, i in enumerate(order)]
  chunks = [examples[i:i + CHUNK] for i in range(0, len(examples), CHUNK)]
  tmp = f'{a.pool}.tmp'
  shutil.rmtree(tmp, ignore_errors=True)
  for c, part in enumerate(chunks):
    datasets.Dataset.from_list([x for x in part for _ in range(K)]).save_to_disk(f'{tmp}/c{c:03d}/{test_cache}')
  with open(f'{tmp}/pool.json', 'w') as f:
    json.dump({'k': K, 'train_rows': len(examples), 'pool_problems': len(examples), 'chunks': len(chunks),
               'dropped': []}, f)
  os.rename(tmp, a.pool)
  print(f'{len(examples)} train problems in {len(chunks)} chunks of up to {CHUNK} x {K}: {a.pool}')


def build_hard(a, sft_cache, test_cache):
  if os.path.exists(f'{a.out}/hard.json'):
    return print('hard subset exists:', a.out)
  pool = json.load(open(f'{a.pool}/pool.json'))
  hard, right, ckpts = [], 0, set()
  for c in range(pool['chunks']):
    r = json.load(open(f'{a.passk}/c{c:03d}/results.json'))
    index = np.array(datasets.load_from_disk(f'{a.pool}/c{c:03d}/{test_cache}')['train_index']).reshape(-1, K)
    assert [x['index'] for x in r['records']] == list(range(index.size)) and (index == index[:, :1]).all(), c
    ok = np.array([x['correct'] for x in r['records']]).reshape(-1, K)
    hard += index[~ok.any(1), 0].tolist()
    right += int(ok.sum())
    ckpts.add('/'.join(r['checkpoint'].split('/')[-3:]))   # <run>/checkpoints/<file>
  assert len(ckpts) == 1, ckpts
  sft = datasets.load_from_disk(sft_cache)
  datasets.DatasetDict({'train': sft['train'].select(hard), 'validation': sft['validation']}).save_to_disk(
    f'{a.out}/{os.path.basename(sft_cache)}')
  with open(f'{a.out}/hard.json', 'w') as f:   # last: marks the subset as complete
    json.dump({'k': K, 'pool_problems': pool['pool_problems'], 'train_index': hard, 'checkpoint': ckpts.pop()}, f)
  n = pool['pool_problems']
  print(f'{len(hard)} of {n} problems with pass@{K} = 0 ({100 * len(hard) / n:.1f} %), per-sample accuracy '
        f'{100 * right / (K * n):.1f} %: {a.out}')


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('stage', choices=('pool', 'hard'))
  ap.add_argument('--pool', required=True)
  ap.add_argument('--cache_dir', required=True, help='the data caches of prep_data.py')
  ap.add_argument('--passk', help='hard: <passk>/c<i>/results.json')
  ap.add_argument('--out')
  ap.add_argument('--tokenizer', default='gpt2')
  ap.add_argument('--length', type=int, default=1024)
  a = ap.parse_args()
  tag = a.tokenizer.replace('/', '__')
  {'pool': build_pool, 'hard': build_hard}[a.stage](
    a, f'{a.cache_dir}/countdown_verified_Qwen2.5-7B-Instruct_bs{a.length}_answer_only_filtered_train_on_pad_{tag}',
    f'countdown_test_{tag}')
