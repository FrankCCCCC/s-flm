"""Countdown-Task-GOLD (HuggingFaceTB): the SFT data and the test / held-out problems."""
import datasets
import numpy as np

import utils

LOGGER = utils.get_logger(__name__)


def _countdown_key(example):
  return (tuple(sorted(example['nums'])), example['target'])


def get_countdown_dataset(config, tokenizer):
  """Tokenize and split the teacher completions of Countdown-Task-GOLD.

  Format per example: [BOS] user prompt sep assistant answer [EOS],
  padded to block_size with EOS (the [PAD] id added to gpt2 equals
  MDLM's mask index). Problems whose (numbers, target) also appear in
  the 'test' config are dropped.
  """
  mask_tag = 'full' if config.data.train_on_prompt else 'answer_only'
  filter_tag = '_filtered' if config.data.filter_too_long else ''
  train_on_pad = '_train_on_pad' if config.data.train_on_pad else ''
  tokenizer_tag = config.data.tokenizer_name_or_path.replace('/', '__')
  save_dir = (f'{config.data.cache_dir}/countdown_{config.data.subset}'
              f'_bs{config.model.length}_{mask_tag}{filter_tag}'
              f'{train_on_pad}_{tokenizer_tag}')
  if utils.fsspec_exists(save_dir):
    LOGGER.info(f'Loading Countdown from cache: {save_dir}')
    return datasets.load_from_disk(save_dir)

  test = datasets.load_dataset(
    'HuggingFaceTB/Countdown-Task-GOLD', 'test', split='test',
    cache_dir=config.data.cache_dir)
  test_keys = set(map(_countdown_key, test))
  ds = datasets.load_dataset(
    'HuggingFaceTB/Countdown-Task-GOLD', config.data.subset,
    split='train', cache_dir=config.data.cache_dir)
  ds = ds.filter(lambda x: _countdown_key(x) not in test_keys)

  BOS = tokenizer.bos_token_id
  EOS = tokenizer.eos_token_id
  sep_ids = tokenizer(config.data.separator,
                      add_special_tokens=False).input_ids
  block_size = config.model.length

  def tokenize_qa(example):
    q_ids = tokenizer(example['messages'][-2]['content'].strip(),
                      add_special_tokens=False).input_ids
    a_ids = tokenizer(example['messages'][-1]['content'].strip(),
                      add_special_tokens=False).input_ids
    return {'input_ids': [BOS] + q_ids + sep_ids + a_ids + [EOS],
            'prompt_len': 1 + len(q_ids) + len(sep_ids)}

  tokenized = ds.map(tokenize_qa, remove_columns=ds.column_names,
                     desc='Tokenizing Countdown')
  if config.data.filter_too_long:
    tokenized = tokenized.filter(
      lambda x: len(x['input_ids']) <= block_size)

  def pad_and_mask(example):
    ids = example['input_ids']
    n = len(ids)
    if n >= block_size:
      ids = ids[:block_size - 1] + [EOS]
    else:
      ids = ids + [EOS] * (block_size - n)
    start = (0 if config.data.train_on_prompt
             else min(example['prompt_len'], block_size))
    end = block_size if config.data.train_on_pad else min(n, block_size)
    mask = ([0] * start + [1] * (end - start)
            + [0] * (block_size - end))
    return {'input_ids': ids, 'attention_mask': mask}

  tokenized = tokenized.map(pad_and_mask, remove_columns=['prompt_len'],
                            desc='Padding Countdown')
  tmp = tokenized.train_test_split(test_size=config.data.val_ratio,
                                   seed=config.data.val_seed)
  dataset = datasets.DatasetDict({'train': tmp['train'],
                                  'validation': tmp['test']})
  dataset.save_to_disk(save_dir)
  return dataset


def get_countdown_test_dataset(config, tokenizer, heldout=False):
  """The 10k problems of the Countdown-Task-GOLD 'test' config (with
  `config.data.test_size`, a fixed subset of that many, stratified by the
  number of given numbers) or, with `heldout`, a validation set:
  `config.data.heldout_size` problems of the 'all' config whose (numbers,
  target) are in neither 'test' nor the SFT subset `config.data.subset`,
  half with 3 numbers and half with 4.

  input_ids = [BOS] user prompt sep; nums and target are kept for
  scoring the generated equation.
  """
  tokenizer_tag = config.data.tokenizer_name_or_path.replace('/', '__')
  test_size = None if heldout else config.data.get('test_size')
  if heldout:
    name = f'countdown_heldout{config.data.heldout_size}_{config.data.subset}'
  else:
    name = f'countdown_test{test_size or ""}'
  save_dir = f'{config.data.cache_dir}/{name}_{tokenizer_tag}'
  if utils.fsspec_exists(save_dir):
    LOGGER.info(f'Loading {name} from cache: {save_dir}')
    return datasets.load_from_disk(save_dir)

  def load(subset, split):
    return datasets.load_dataset(
      'HuggingFaceTB/Countdown-Task-GOLD', subset, split=split,
      cache_dir=config.data.cache_dir)

  ds = load('test', 'test')
  if heldout:
    seen = set(map(_countdown_key, ds)) | set(
      map(_countdown_key, load(config.data.subset, 'train')))
    pool = load('all', 'train')
    half = config.data.heldout_size // 2
    picked = {3: [], 4: []}
    rng = np.random.default_rng(config.data.heldout_seed)
    for i in rng.permutation(len(pool)).tolist():
      key = _countdown_key(pool[i])
      if key in seen or len(picked[len(key[0])]) == half:
        continue
      seen.add(key)  # also drops repeated problems of 'all'
      picked[len(key[0])].append(i)
      if len(picked[3]) == len(picked[4]) == half:
        break
    ds = pool.select(picked[3] + picked[4])
  elif test_size:
    rng = np.random.default_rng(config.data.test_seed)
    picked = []
    for n in (3, 4):
      pool = [i for i, nums in enumerate(ds['nums']) if len(nums) == n]
      picked += rng.choice(pool, round(test_size * len(pool) / len(ds)),
                           replace=False).tolist()
    ds = ds.select(sorted(picked))
  BOS = tokenizer.bos_token_id
  sep_ids = tokenizer(config.data.separator,
                      add_special_tokens=False).input_ids

  def tokenize_example(example):
    question = example['prompt'][-1]['content'].strip()
    q_ids = tokenizer(question, add_special_tokens=False).input_ids
    return {'question': question,
            'input_ids': [BOS] + q_ids + sep_ids}

  dataset = ds.map(tokenize_example, remove_columns=['prompt'],
                   desc='Tokenizing Countdown test')
  dataset.save_to_disk(save_dir)
  return dataset