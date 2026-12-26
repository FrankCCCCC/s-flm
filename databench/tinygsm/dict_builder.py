"""Dictionary caches of TinyGSM programs: is a sampled program one of the training programs?

A program has one hashed key per similarity:
  exact  its text (docstring, formatting and comments included)
  ast    its statements after the docstring, parsed by `ast` (formatting and comments ignored)
A dictionary is a folder with one table per similarity: a row (train_index, key) per program, sorted by key, where
train_index is the program's row in the TinyGSM train split. The rows of a key are every training row with that program.

Usage (compute node, repo root):
  python -m databench.tinygsm.dict_builder --self_corr_data_cache <dir> [--tinygsm_cache_dir <dir>] [--num_workers 16]
builds <self_corr_data_cache>/tinygsm_subsample/dict/{tinygsm_train_dict, hard_subset_duo_dict, hard_subset_sflm_dict}.
"""
import argparse
import ast
import hashlib
import warnings

import datasets
import numpy as np

from databench.tinygsm import loader

SIMILARITIES = ('exact', 'ast')   # in the order they are checked: a program that is both counts as exact


def statements_after_docstring(program):
  """The statements of the program's function after its docstring (then any statement after the function) as an
  `ast` dump: formatting and comments are gone. None if the program is not a function that parses."""
  try:
    with warnings.catch_warnings():
      warnings.simplefilter('ignore', SyntaxWarning)
      tree = ast.parse(program[max(program.find('def '), 0):].strip())
    if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
      return None
    function, *after = tree.body
    body = function.body[1:] if ast.get_docstring(function, clean=False) is not None else function.body
    return '\n'.join(ast.dump(statement) for statement in body + after)
  except (SyntaxError, ValueError, RecursionError, MemoryError):
    return None


def hashed(text):
  """A 64-bit hash of the text, the same in every process (unlike the built-in `hash`)."""
  return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), 'big', signed=True)


def program_keys(program):
  """{similarity: hashed key of the program}; the `ast` key is None if the program does not parse."""
  statements = statements_after_docstring(program)
  return {'exact': hashed(program.strip()), 'ast': None if statements is None else hashed(statements)}


def build_dictionary(rows, train_index, tokenizer, folder, num_workers):
  """Save the dictionary of the label programs of `rows`, whose row i is row train_index[i] of the full train split."""
  def keys_of(batch, indices):
    keys = [program_keys(loader.label_program(input_ids, prompt_length, tokenizer))
            for input_ids, prompt_length in zip(batch['input_ids'], batch['prompt_len'])]
    return {'train_index': [train_index[i] for i in indices],
            **{similarity: [key[similarity] for key in keys] for similarity in SIMILARITIES}}

  features = datasets.Features({name: datasets.Value('int64') for name in ('train_index',) + SIMILARITIES})
  keys = rows.map(keys_of, batched=True, with_indices=True, num_proc=num_workers, remove_columns=rows.column_names,
                  features=features, keep_in_memory=True, desc=f'Keys of {folder}').with_format('arrow')[:]
  for similarity in SIMILARITIES:   # a program without a key (it does not parse) has no row
    table = keys.select(['train_index', similarity]).drop_null().sort_by(similarity)
    datasets.Dataset(table.rename_columns(['train_index', 'key'])).save_to_disk(f'{folder}/{similarity}')
    print(f'{folder}/{similarity}: {len(table)} programs', flush=True)


class ProgramDictionary:
  """A saved dictionary: `rows(similarity, key)` are the train_index of its programs with that key."""

  def __init__(self, folder):
    self.tables = {similarity: datasets.load_from_disk(f'{folder}/{similarity}').with_format('numpy')[:]
                   for similarity in SIMILARITIES}

  def rows(self, similarity, key):
    table = self.tables[similarity]
    if key is None:
      return table['train_index'][:0]
    first, last = (np.searchsorted(table['key'], key, side) for side in ('left', 'right'))
    return table['train_index'][first:last]


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--self_corr_data_cache', required=True, help='local copy of HF FrankCCCCC/self_corr_data_cache')
  parser.add_argument('--tinygsm_cache_dir', default=f'{loader.REPO}/data_cache', help='data.cache_dir of TinyGSM')
  parser.add_argument('--num_workers', type=int, default=16)
  args = parser.parse_args()
  folder = f'{args.self_corr_data_cache}/tinygsm_subsample/dict'
  tokenizer, train = loader.load_tinygsm_train(args.tinygsm_cache_dir)
  build_dictionary(train, range(len(train)), tokenizer, f'{folder}/tinygsm_train_dict', args.num_workers)
  for name in loader.HARD_SUBSETS:
    tokenizer, hard, train_index = loader.load_hard_subset(args.self_corr_data_cache, name)
    build_dictionary(hard, train_index, tokenizer, f'{folder}/hard_subset_{name}_dict', args.num_workers)


if __name__ == '__main__':
  main()
