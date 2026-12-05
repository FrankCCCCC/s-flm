"""OpenCoder-LLM/opc-sft-stage2 as HumanEval-style problems: the code SFT data and the held-out problems."""
import datasets

import utils
from databench.human_eval.loader import _humaneval_style

LOGGER = utils.get_logger(__name__)


def _opencoder_problems(config):
  """The `config.data.subset` config of OpenCoder-LLM/opc-sft-stage2 as
  HumanEval-style problems (prompt, completion, test_program), minus those
  whose entry point is a HumanEval one; split into SFT problems and the
  `config.data.heldout_size` held-out ones (seeded)."""
  humaneval = set(datasets.load_dataset(
    'openai/openai_humaneval', split='test',
    cache_dir=config.data.cache_dir)['entry_point'])
  ds = datasets.load_dataset('OpenCoder-LLM/opc-sft-stage2',
                             config.data.subset, split='train',
                             cache_dir=config.data.cache_dir)
  ds = ds.filter(lambda x: x['entry_point'] not in humaneval)

  def convert(x):
    pair = _humaneval_style(x['code'], x['entry_point'],
                            x['instruction'], x['testcase'])
    prompt, completion = pair if pair is not None else ('', '')
    return {'prompt': prompt, 'completion': completion,
            'test_program': '\n'.join(x['testcase']) + '\n'}

  ds = ds.map(convert, remove_columns=ds.column_names,
              desc='HumanEval-style OpenCoder')
  ds = ds.filter(lambda x: x['prompt'] != '')
  split = ds.train_test_split(test_size=config.data.heldout_size,
                              seed=config.data.heldout_seed)
  return split['train'], split['test']


def get_code_sft_dataset(config, tokenizer):
  """[BOS] prompt completion [EOS] of the SFT problems of
  _opencoder_problems, padded to block_size with EOS; the prompt is
  outside the loss, as in get_countdown_dataset."""
  filter_tag = '_filtered' if config.data.filter_too_long else ''
  train_on_pad = '_train_on_pad' if config.data.train_on_pad else ''
  tokenizer_tag = config.data.tokenizer_name_or_path.replace('/', '__')
  save_dir = (f'{config.data.cache_dir}/opencoder_{config.data.subset}'
              f'_heldout{config.data.heldout_size}_bs{config.model.length}'
              f'{filter_tag}{train_on_pad}_{tokenizer_tag}')
  if utils.fsspec_exists(save_dir):
    LOGGER.info(f'Loading OpenCoder SFT from cache: {save_dir}')
    return datasets.load_from_disk(save_dir)

  sft, _ = _opencoder_problems(config)
  BOS = tokenizer.bos_token_id
  EOS = tokenizer.eos_token_id
  block_size = config.model.length

  def tokenize(x):
    p_ids = tokenizer(x['prompt'], add_special_tokens=False).input_ids
    c_ids = tokenizer(x['completion'], add_special_tokens=False).input_ids
    return {'input_ids': [BOS] + p_ids + c_ids + [EOS],
            'prompt_len': 1 + len(p_ids)}

  tokenized = sft.map(tokenize, remove_columns=sft.column_names,
                      desc='Tokenizing OpenCoder')
  if config.data.filter_too_long:
    tokenized = tokenized.filter(
      lambda x: len(x['input_ids']) <= block_size)

  def pad_and_mask(x):
    ids, n = x['input_ids'], len(x['input_ids'])
    ids = (ids[:block_size - 1] + [EOS] if n >= block_size
           else ids + [EOS] * (block_size - n))
    start = min(x['prompt_len'], block_size)
    end = block_size if config.data.train_on_pad else min(n, block_size)
    return {'input_ids': ids, 'attention_mask': (
      [0] * start + [1] * (end - start) + [0] * (block_size - end))}

  tokenized = tokenized.map(pad_and_mask, remove_columns=['prompt_len'],
                            desc='Padding OpenCoder')
  tmp = tokenized.train_test_split(test_size=config.data.val_ratio,
                                   seed=config.data.val_seed)
  dataset = datasets.DatasetDict({'train': tmp['train'],
                                  'validation': tmp['test']})
  dataset.save_to_disk(save_dir)
  return dataset


def get_code_heldout_dataset(config, tokenizer):
  """The held-out problems of _opencoder_problems for pass@1 on
  validation: input_ids = [BOS] prompt; test_program = their asserts."""
  tokenizer_tag = config.data.tokenizer_name_or_path.replace('/', '__')
  save_dir = (f'{config.data.cache_dir}/opencoder_{config.data.subset}'
              f'_heldout{config.data.heldout_size}_{tokenizer_tag}')
  if utils.fsspec_exists(save_dir):
    LOGGER.info(f'Loading OpenCoder held-out from cache: {save_dir}')
    return datasets.load_from_disk(save_dir)
  _, heldout = _opencoder_problems(config)
  BOS = tokenizer.bos_token_id
  dataset = heldout.map(
    lambda x: {'input_ids': [BOS] + tokenizer(
      x['prompt'], add_special_tokens=False).input_ids},
    desc='Tokenizing OpenCoder held-out')
  dataset.save_to_disk(save_dir)
  return dataset