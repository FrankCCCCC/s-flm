#!/usr/bin/env python
"""Board accuracy (%) of the baselines_self_corr_finetune_sudoku cells (sweep.py) per seed at fine-tune steps 0 (the
pretrain experiment's ctrl at 20k, the shared init), 5k and 10k, and each arm's mean over seeds with the per-seed gain
of sc over ctrl at the same step. Rewrites the marker block of RESULTS.md.

Usage: python report.py
"""
import json
import os
import statistics

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = '/share/desa/nfs02/sc3379/sfm_home/outputs/baselines_self_corr_finetune_sudoku'
BASE = '/share/desa/nfs02/sc3379/sfm_home/outputs/baselines_self_corr_pretrain_sudoku'
RESULTS = f'{REPO}/experiments/baselines_self_corr_finetune_sudoku/RESULTS.md'
METHODS = ['duo', 'sfm', 'eflm']
ARMS = ['ctrl', 'sc', 'sc-g0.9', 'sc-g0.5']
LRS = ['3e-4']
STEPS = [0, 5000, 10000]
SEEDS = '123'
SAMPLING = (4, 8, 16, 32, 64, 128, 180)   # few-step evals (sweep.py --stage few) + the main 180


def few_table(path_of, arms):
  """Mean board accuracy over the seeds with a result (n of them when not all 3), per sampling-step count."""
  lines = ['| method | arm | eval | ' + ' | '.join(map(str, SAMPLING)) + ' |', '|---|---|---|' + '---:|' * len(SAMPLING)]
  for method in METHODS:
    for e in ('e1', 'e2'):
      for arm in arms:
        cells = []
        for n in SAMPLING:
          paths = [p for s in '123' if os.path.exists(p := path_of(method, arm, s, e if n == 180 else f'{e}_s{n}'))]
          vals = [100.0 * json.load(open(p))['accuracy'] for p in paths]
          cells.append('' if not vals else f'{statistics.mean(vals):.1f}' + f' (n={len(vals)})' * (len(vals) < 3))
        if any(cells[:-1]):
          lines.append(f'| {method} | {arm} | {e} | ' + ' | '.join(cells) + ' |')
  return '\n'.join(lines)


def write_block(text, name, title, table):
  begin, end = f'<!-- {name}:begin -->', f'<!-- {name}:end -->'
  if begin in text:
    return text[:text.index(begin)] + f'{begin}\n{table}\n{end}' + text[text.index(end) + len(end):]
  return text + f'\n## {title}\n\n{begin}\n{table}\n{end}\n'


def acc(method, arm, lr, seed, step, e):
  path = (f'{BASE}/m-{method}_arm-ctrl_s-{seed}/eval/{e}/results.json' if step == 0 else
          f'{OUT}/m-{method}_arm-{arm}_lr-{lr}_s-{seed}/eval/step-{step}_{e}/results.json')
  if not os.path.exists(path):
    return None
  with open(path) as f:
    return 100.0 * json.load(f)['accuracy']


def main():
  lines = ['| method | arm | LR | eval | step | seed 1 | seed 2 | seed 3 | mean | std | arm − ctrl, per seed | arm − ctrl, mean |',
           '|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|']
  for method in METHODS:
    for lr in LRS:
      for e in ('e1', 'e2'):
        for arm in ARMS:
          for step in STEPS:
            vals = {s: acc(method, arm, lr, s, step, e) for s in SEEDS}
            have = [v for v in vals.values() if v is not None]
            if not have or (step == 0 and arm != 'ctrl'):
              continue
            gains = {}
            if arm != 'ctrl':
              gains = {s: vals[s] - c for s in SEEDS
                       if vals[s] is not None and (c := acc(method, 'ctrl', lr, s, step, e)) is not None}
            row = ' | '.join('' if vals[s] is None else f'{vals[s]:.1f}' for s in SEEDS)
            std = f'{statistics.stdev(have):.1f}' if len(have) > 1 else ''
            label = 'init' if step == 0 else arm
            lines.append(f'| {method} | {label} | {lr} | {e} | {step // 1000}k | {row} | {statistics.mean(have):.1f} | '
                         f'{std} | {" / ".join(f"{s}: {g:+.1f}" for s, g in gains.items())} | '
                         f'{f"{statistics.mean(gains.values()):+.1f}" if gains else ""} |')

  table = '\n'.join(lines)
  text = open(RESULTS).read() if os.path.exists(RESULTS) else '# Results\n'
  text = write_block(text, 'report', 'Board accuracy (%, 2000 hard validation boards)', table)
  few = ''
  for step, name in ((10000, 'few'), (5000, 'few5k')):
    t = few_table(lambda m, a, s, e: f'{OUT}/m-{m}_arm-{a}_lr-3e-4_s-{s}/eval/step-{step}_{e}/results.json', ARMS)
    text = write_block(text, name, f'Board accuracy at fine-tune step {step // 1000}k by sampling steps (%, mean over seeds)', t)
    few += f'step {step}\n{t}\n'
  with open(RESULTS, 'w') as f:
    f.write(text)
  print(table)
  print(few)


if __name__ == '__main__':
  main()
