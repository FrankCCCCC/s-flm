"""TinyGSM training problems as evaluation sets.

TinyGSM is prepared by dataloader.py; a row is [BOS] question sep program [EOS] [PAD] ... An evaluation set holds
problems of the train split, laid out as the GSM8K test cache, so the sample scripts (scripts/sample/tinygsm/*.sh)
evaluate it unchanged with CACHE_DIR=<its folder>."""
import contextlib
import io
import json
import os

import datasets
import hydra
import numpy as np

import dataloader
import sandbox_gsm8k

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
TOKENIZER = 'HuggingFaceTB/SmolLM-135M'
HARD_SUBSETS = {'duo': 'duo', 'sflm': 'sfm'}   # name of a hard subset: its folder under tinygsm_pretrained/hard_k5
SUBSAMPLE_SIZE = 2000
SUBSAMPLE_SEED = 42
TIMEOUT = 5.0   # seconds per program, as gsm8k.timeout


def load_tinygsm_train(cache_dir):
  """The tokenizer and the train split of TinyGSM, as dataloader.py prepares it for scripts/train/tinygsm/*.sh. With
  the folder of a hard subset as `cache_dir`, the train split is that hard subset."""
  with hydra.initialize_config_dir(config_dir=f'{REPO}/configs', version_base=None):
    config = hydra.compose(config_name='config', overrides=[
      'data=tiny-gsm', f'data.cache_dir={cache_dir}', f'data.tokenizer_name_or_path={TOKENIZER}',
      'model.length=512', 'data.wrap=False', 'data.train_on_prompt=False', 'data.train_on_pad=True',
      'data.filter_too_long=True'])
  tokenizer = dataloader.get_tokenizer(config)
  return tokenizer, dataloader.get_tiny_gsm_dataset(config, tokenizer)['train']


def load_hard_subset(self_corr_data_cache, name):
  """The tokenizer, the rows and the train_index of the pass@5 = 0 hard subset `name` (HF
  FrankCCCCC/self_corr_data_cache): row i is row train_index[i] of the full train split."""
  folder = f'{self_corr_data_cache}/tinygsm_pretrained/hard_k5/{HARD_SUBSETS[name]}'
  with open(f'{folder}/hard.json') as f:
    train_index = json.load(f)['train_index']
  tokenizer, rows = load_tinygsm_train(folder)
  assert len(rows) == len(train_index)
  return tokenizer, rows, train_index


def label_program(input_ids, prompt_length, tokenizer):
  """The label program of a row, decoded as the sampled answers are (main.py)."""
  end = input_ids.index(tokenizer.eos_token_id, prompt_length)
  return tokenizer.decode(input_ids[prompt_length:end], skip_special_tokens=True)


def gold_answer(program):
  """`#### <number>` for the number the program returns, or None if the scorer (sandbox_gsm8k) gets no number out of
  it: the problem is then not scorable."""
  try:
    with contextlib.redirect_stdout(io.StringIO()), sandbox_gsm8k._time_limit(TIMEOUT):
      code = sandbox_gsm8k._extract_code(program)
      result = sandbox_gsm8k._safe_exec_no_timer(code)['simple_math_problem']()
  except (sandbox_gsm8k._Timeout, Exception):
    return None
  result = sandbox_gsm8k._to_number(result)
  if result is None:
    return None
  gold = f'#### {result:.6f}' if isinstance(result, float) else f'#### {result}'
  with contextlib.redirect_stdout(io.StringIO()):
    return gold if sandbox_gsm8k.evaluate_samples(program, gold, TIMEOUT) else None


def draw_problems(rows, train_index, tokenizer, excluded=frozenset()):
  """SUBSAMPLE_SIZE scorable problems drawn at random (SUBSAMPLE_SEED) from `rows`, whose row i is row train_index[i]
  of the full train split; none of the `excluded` train rows. Sorted by train_index."""
  problems = []
  for i in np.random.default_rng(SUBSAMPLE_SEED).permutation(len(rows)):
    i = int(i)
    if train_index[i] in excluded:
      continue
    row = rows[i]
    input_ids, prompt_length = row['input_ids'], row['prompt_len']
    program = label_program(input_ids, prompt_length, tokenizer)
    gold = gold_answer(program)
    if gold is not None:
      problems.append({'prompt': tokenizer.decode(input_ids[1:prompt_length]).strip(),
                       'response_ground_truth': gold, 'input_ids': input_ids[:prompt_length],
                       'train_index': train_index[i], 'program': program})
    if len(problems) == SUBSAMPLE_SIZE:
      break
  assert len(problems) == SUBSAMPLE_SIZE
  return sorted(problems, key=lambda problem: problem['train_index'])


def evaluation_set_path(folder):
  """Where dataloader.get_gsm8k_test_dataset looks for its cache under data.cache_dir=`folder`."""
  return f'{folder}/gsm8k_test_{TOKENIZER.replace("/", "__")}_with_text'


def save_evaluation_set(problems, folder):
  datasets.Dataset.from_list(problems).save_to_disk(evaluation_set_path(folder))
  print(f'{folder}: {len(problems)} problems', flush=True)
