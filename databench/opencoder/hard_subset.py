#!/usr/bin/env python
"""The pass@k = 0 hard subset of the OpenCoder SFT data (setup.md of experiments/{owt,tinygsm}_self_corr_finetune_opencode_fast).

pool: lay out the train split of the SFT cache as data=opencoder-heldout eval data, <pool>/c<i>/<held-out cache>: CHUNK
      problems per chunk, each K times in a row, with its train_index, minus the problems whose reference completion
      fails its own tests; <pool>/pool.json counts them. Then mode=code_eval with data.cache_dir=<pool>/c<i> writes
      <passk>/c<i>/results.json.
hard: <out>/<SFT cache>, whose train split is the problems right in none of their K samples, and <out>/hard.json.

Usage (on a compute node; an existing pool or subset is kept):
  python databench/opencoder/hard_subset.py pool --pool DIR --cache_dir DIR [--tokenizer gpt2] [--length 1024]
  python databench/opencoder/hard_subset.py hard --pool DIR --cache_dir DIR --passk DIR --out DIR [--tokenizer ...]
"""
import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import datasets
import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)
import dataloader  # noqa: E402
from databench.opencoder.loader import _opencoder_problems  # noqa: E402
from databench.opencoder.prep_data import compose  # noqa: E402
from databench.opencoder.verifier import CODE_STOP, passes  # noqa: E402

K, CHUNK = 5, 1_600


def solvable(x):
  """Whether the reference completion passes, scored as code_eval scores a completion; a failure is retried once (a
  few tests are flaky)."""
  c = x['completion']
  program = x['prompt'] + c[:min([c.find(t) for t in CODE_STOP if t in c], default=len(c))] + '\n' + x['test_program']
  return passes(program) or passes(program)


def build_pool(a, sft_cache, heldout_cache):
  if os.path.exists(f'{a.pool}/pool.json'):
    return print('pool exists:', a.pool)
  cfg = compose('opencoder', a)
  tok = dataloader.get_tokenizer(cfg)
  bos, eos = tok.bos_token_id, tok.eos_token_id
  rows, examples = [], []   # get_code_sft_dataset's rows before its train / validation split, with their problems
  for x in _opencoder_problems(cfg)[0]:
    p = tok(x['prompt'], add_special_tokens=False).input_ids
    ids = [bos] + p + tok(x['completion'], add_special_tokens=False).input_ids + [eos]
    if len(ids) <= a.length:
      rows.append(np.array(ids + [eos] * (a.length - len(ids))))
      examples.append({**x, 'input_ids': [bos] + p})
  order = datasets.Dataset.from_dict({'i': list(range(len(rows)))}).train_test_split(
    test_size=cfg.data.val_ratio, seed=cfg.data.val_seed)['train']['i']
  cache = np.asarray(datasets.load_from_disk(sft_cache)['train'].with_format('numpy')['input_ids'])
  assert (cache == np.stack([rows[i] for i in order])).all(), 'rebuilt rows != SFT cache'
  examples = [examples[i] for i in order]
  with ThreadPoolExecutor(len(os.sched_getaffinity(0))) as ex:
    ok = list(ex.map(solvable, examples))
  keep = [t for t, o in enumerate(ok) if o]
  chunks = [keep[i:i + CHUNK] for i in range(0, len(keep), CHUNK)]
  tmp = f'{a.pool}.tmp'
  shutil.rmtree(tmp, ignore_errors=True)
  for c, part in enumerate(chunks):
    datasets.Dataset.from_list([{**examples[t], 'train_index': t} for t in part for _ in range(K)]).save_to_disk(
      f'{tmp}/c{c:03d}/{heldout_cache}')
  with open(f'{tmp}/pool.json', 'w') as f:
    json.dump({'k': K, 'train_rows': len(examples), 'pool_problems': len(keep), 'chunks': len(chunks),
               'dropped': [t for t, o in enumerate(ok) if not o]}, f)
  os.rename(tmp, a.pool)
  print(f'{len(keep)} of {len(examples)} train problems in {len(chunks)} chunks of up to {CHUNK} x {K}: {a.pool}')


def build_hard(a, sft_cache, heldout_cache):
  if os.path.exists(f'{a.out}/hard.json'):
    return print('hard subset exists:', a.out)
  pool = json.load(open(f'{a.pool}/pool.json'))
  hard, right, ckpts = [], 0, set()
  for c in range(pool['chunks']):
    r = json.load(open(f'{a.passk}/c{c:03d}/results.json'))
    index = np.array(datasets.load_from_disk(f'{a.pool}/c{c:03d}/{heldout_cache}')['train_index']).reshape(-1, K)
    assert [x['index'] for x in r['records']] == list(range(index.size)) and (index == index[:, :1]).all(), c
    ok = np.array([x['passed'] for x in r['records']]).reshape(-1, K)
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
  ap.add_argument('--heldout_size', type=int, default=1000)
  a = ap.parse_args()
  base, tag = f'opencoder_educational_instruct_heldout{a.heldout_size}', a.tokenizer.replace('/', '__')
  {'pool': build_pool, 'hard': build_hard}[a.stage](
    a, f'{a.cache_dir}/{base}_bs{a.length}_filtered_train_on_pad_{tag}', f'{base}_{tag}')
