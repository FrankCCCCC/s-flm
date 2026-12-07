"""Countdown answer check, as in countdown_eval.py of HuggingFaceTB/Countdown-Task-GOLD.

The first <answer>...</answer> of the completion, cut at its first '=', must use exactly the given numbers
(as a multiset), contain only digits, + - * / ( ) and whitespace, and evaluate to the target within 1e-5.
One deviation: '**' is rejected, since the task allows only + - * / and eval of a power tower can hang.
"""
import json
import os
import re

import numpy as np
import omegaconf
import torch

from databench.utils import _sample_answers


def is_correct(completion, nums, target):
  match = re.search(r'<answer>(.*?)</answer>', completion, re.DOTALL)
  if match is None:
    return False
  equation = match.group(1).strip().split('=')[0].strip()
  if sorted(int(n) for n in re.findall(r'\d+', equation)) != sorted(nums):
    return False
  if not re.match(r'^[\d+\-*/().\s]+$', equation) or '**' in equation:
    return False
  try:
    return abs(float(eval(equation, {'__builtins__': None}, {})) - float(target)) < 1e-5
  except Exception:   # e.g. ZeroDivisionError, SyntaxError
    return False


@torch.no_grad()
def _countdown_eval(diffusion_model, config, logger, tokenizer):
  """Countdown accuracy (is_correct) of one answer per problem of the data config (countdown-heldout,
  countdown-test) -> results.json: accuracy overall and by the number of given numbers."""
  logger.info('Starting Countdown eval.')
  out_dir = config.countdown.output_dir
  records = _sample_answers(
    diffusion_model, config, logger, tokenizer, out_dir,
    lambda example, answer: {
      'nums': example['nums'], 'target': example['target'],
      'response': answer,
      'correct': is_correct(
        answer, example['nums'], example['target'])})
  if records is None:
    return
  results = {'accuracy': float(np.mean([rec['correct'] for rec in records]))}
  for n in (3, 4):
    correct = [rec['correct'] for rec in records if len(rec['nums']) == n]
    results[f'accuracy_{n}nums'] = float(np.mean(correct)) if correct else None
  results.update(
    num_correct=int(sum(rec['correct'] for rec in records)),
    num_total=len(records),
    checkpoint=config.eval.checkpoint_path,
    sampler=omegaconf.OmegaConf.to_container(config.sampler, resolve=True),
    records=records)
  with open(os.path.join(out_dir, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)
  logger.info(
    f"Countdown accuracy: {100 * results['accuracy']:.2f}% "
    f"({results['num_correct']}/{len(records)}); 3 numbers "
    f"{results['accuracy_3nums']}, 4 numbers {results['accuracy_4nums']}. "
    f'Saved to {out_dir}/results.json')