#!/usr/bin/env python
"""Checks of the evaluation sets and dictionaries that databench/tinygsm builds (sweep.py --stage prep runs this
after them); prints the counts that EXPERIMENT.md quotes. CPU only: compute node.

Usage (repo root):  python experiments/tinygsm_self_corr_finetune_tinygsm_memorization/check_data.py
"""
import sys

import datasets
import numpy as np

from sweep import DATA, REPO, SETS, TINYGSM

sys.path.insert(0, REPO)
import sandbox_gsm8k  # noqa: E402
from databench.tinygsm import loader  # noqa: E402
from databench.tinygsm.dict_builder import SIMILARITIES, ProgramDictionary  # noqa: E402
from databench.tinygsm.mem_metrics import classify  # noqa: E402


def check_problems(name, train, tokenizer, label_dictionary, copy_dictionary):
  """An evaluation set: SUBSAMPLE_SIZE distinct train rows, each with its prompt and a gold answer that its label
  program scores; the label program as an answer is `cm-label-exact`. Returns its train rows."""
  problems = datasets.load_from_disk(loader.evaluation_set_path(f'{SETS}/{name}'))
  rows = problems['train_index']
  assert len(problems) == len(set(rows)) == loader.SUBSAMPLE_SIZE
  for problem in problems:
    row = train[problem['train_index']]
    assert problem['input_ids'] == row['input_ids'][:row['prompt_len']]
    assert problem['program'] == loader.label_program(row['input_ids'], row['prompt_len'], tokenizer)
    assert sandbox_gsm8k.evaluate_samples(problem['program'], problem['response_ground_truth'], loader.TIMEOUT)
    assert classify(problem['program'], True, problem['train_index'], label_dictionary,
                    copy_dictionary) == 'cm-label-exact'
  print(f'{name}: {len(problems)} problems OK', flush=True)
  return set(rows)


def main():
  tokenizer, train = loader.load_tinygsm_train(TINYGSM)
  train_dictionary = ProgramDictionary(f'{SETS}/dict/tinygsm_train_dict')
  for similarity in SIMILARITIES:
    keys = train_dictionary.tables[similarity]['key']
    _, counts = np.unique(keys, return_counts=True)
    print(f'tinygsm_train_dict {similarity}: {len(keys)} of {len(train)} train rows have a key, {len(counts)} '
          f'distinct; {int(counts[counts > 1].sum())} rows share theirs with another row', flush=True)
  assert len(train_dictionary.tables['exact']['key']) == len(train)

  hard_rows = set()
  for name in loader.HARD_SUBSETS:
    _, _, train_index = loader.load_hard_subset(DATA, name)
    hard_dictionary = ProgramDictionary(f'{SETS}/dict/hard_subset_{name}_dict')
    for similarity in SIMILARITIES:   # the hard rows, each under the key that the train dictionary gives it
      table = hard_dictionary.tables[similarity]
      assert set(table['train_index'].tolist()) <= set(train_index)
      assert all(row in train_dictionary.rows(similarity, key)
                 for key, row in zip(table['key'].tolist(), table['train_index'].tolist()))
    assert sorted(hard_dictionary.tables['exact']['train_index'].tolist()) == sorted(train_index)
    print(f'hard_subset_{name}_dict: {len(train_index)} hard rows OK', flush=True)
    rows = check_problems(f'hard_subset_{name}', train, tokenizer, hard_dictionary, train_dictionary)
    assert rows <= set(train_index)
    hard_rows.update(train_index)

  rows = check_problems('tinygsm_train', train, tokenizer, train_dictionary, train_dictionary)
  assert not rows & hard_rows
  print(f'tinygsm_train: outside the {len(hard_rows)} rows of the two hard subsets')
  print('DATA_OK')


if __name__ == '__main__':
  main()
