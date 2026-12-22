#!/usr/bin/env python
"""Board accuracy (%) at step 20k of every baselines_self_corr_pretrain_sudoku cell (sweep.py), per seed and as the
mean over seeds with each arm's per-seed gain over ctrl. Rewrites the marker block of RESULTS.md.

Usage: python report.py
"""
import glob
import json
import os
import re
import statistics

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = '/share/desa/nfs02/sc3379/sfm_home/outputs/baselines_self_corr_pretrain_sudoku'
RESULTS = f'{REPO}/experiments/baselines_self_corr_pretrain_sudoku/RESULTS.md'
METHODS = ['duo', 'sfm', 'eflm', 'replaid']
ARMS = ['ctrl', 'cut5000', 'cut10000', 'cut12500', 'cut15000'] + [
  f'cut{tau}-g{g}' for tau in (10000, 12500, 15000) for g in (0.9, 0.5)]
TAG = re.compile(r'm-(\w+)_arm-([\w.-]+)_s-(\d)$')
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


def main():
  acc = {}   # (method, arm, seed, e) -> %
  for tdir in glob.glob(f'{OUT}/m-*'):
    m = TAG.match(os.path.basename(tdir))
    for e in ('e1', 'e2'):
      path = f'{tdir}/eval/{e}/results.json'
      if m and os.path.exists(path):
        with open(path) as f:
          acc[m.groups() + (e,)] = 100.0 * json.load(f)['accuracy']

  lines = ['| method | arm | eval | seed 1 | seed 2 | seed 3 | mean | std | − ctrl, per seed | − ctrl, mean |',
           '|---|---|---|---:|---:|---:|---:|---:|---|---:|']
  for method in METHODS:
    for arm in ARMS:
      for e in ('e1', 'e2'):
        vals = {s: acc.get((method, arm, s, e)) for s in '123'}
        have = [v for v in vals.values() if v is not None]
        if not have:
          continue
        gains = {s: vals[s] - acc[(method, 'ctrl', s, e)] for s in '123'
                 if vals[s] is not None and (method, 'ctrl', s, e) in acc}
        row = ' | '.join('' if vals[s] is None else f'{vals[s]:.1f}' for s in '123')
        std = f'{statistics.stdev(have):.1f}' if len(have) > 1 else ''
        gain = '' if arm == 'ctrl' else ' / '.join(f'{s}: {g:+.1f}' for s, g in gains.items())
        mgain = '' if arm == 'ctrl' or not gains else f'{statistics.mean(gains.values()):+.1f}'
        lines.append(f'| {method} | {arm} | {e} | {row} | {statistics.mean(have):.1f} | {std} | {gain} | {mgain} |')

  table = '\n'.join(lines)
  text = open(RESULTS).read() if os.path.exists(RESULTS) else '# Results\n'
  text = write_block(text, 'report', 'Board accuracy at 20k (%, 2000 hard validation boards)', table)
  few = few_table(lambda m, a, s, e: f'{OUT}/m-{m}_arm-{a}_s-{s}/eval/{e}/results.json', ARMS)
  text = write_block(text, 'few', 'Board accuracy at 20k by sampling steps (%, mean over seeds)', few)
  with open(RESULTS, 'w') as f:
    f.write(text)
  print(table)
  print(few)


if __name__ == '__main__':
  main()
