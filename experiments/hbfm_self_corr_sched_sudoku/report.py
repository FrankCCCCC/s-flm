#!/usr/bin/env python
"""Board accuracy of the hbfm_self_corr_sched_sudoku cells (sweep.py) per training step, next to `ctrl` and
`rise` of ../hbfm_self_corr_pretrain_sudoku, and each curve's mean over seeds at step 20k.

Rewrites the marker block in RESULTS.md. Usage: python report.py
"""
import glob
import json
import os
import re
import statistics

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = '/share/desa/nfs02/sc3379/sfm_home/outputs/hbfm_self_corr_sched_sudoku'
BASE = '/share/desa/nfs02/sc3379/sfm_home/outputs/hbfm_self_corr_pretrain_sudoku'
RESULTS = f'{REPO}/experiments/hbfm_self_corr_sched_sudoku/RESULTS.md'
STEPS = [5000, 10000, 15000, 20000]
REFS = {'ctrl': 'arm-ctrl_seed-{seed}', 'rise': 'arm-sc_curve-rise_seed-{seed}'}
TAG = re.compile(r'curve-(\w+?)_seed-(\d)$')


def scores(tdir):
  out = {}
  for s in STEPS:
    path = f'{tdir}/eval/step-{s}/results.json'
    if os.path.exists(path):
      with open(path) as f:
        out[s] = 100.0 * json.load(f)['accuracy']
  return out


def main():
  cells = {}
  for name, pattern in REFS.items():
    for seed in '123':
      cells[(name, seed)] = scores(f'{BASE}/{pattern.format(seed=seed)}')
  for tdir in glob.glob(f'{OUT}/curve-*_seed-[0-9]'):
    m = TAG.match(os.path.basename(tdir))
    if m and (c := scores(tdir)):
      cells[m.groups()] = c

  def order(curve):
    return (curve not in REFS, list(REFS).index(curve) if curve in REFS else 0,
            int(re.sub(r'\D', '', curve) or 0))

  header = ' | '.join(f'{s // 1000}k' for s in STEPS)
  lines = [f'| γ curve | seed | {header} |', '|---|---|' + '---:|' * len(STEPS)]
  for (curve, seed), c in sorted(cells.items(), key=lambda kv: (order(kv[0][0]), kv[0][1])):
    lines.append(f'| {curve} | {seed} | ' + ' | '.join(f'{c[s]:.1f}' if s in c else '' for s in STEPS) + ' |')

  lines += ['', '| γ curve | seeds at 20k | mean at 20k | std | − ctrl, per seed | − rise, per seed |',
            '|---|---|---:|---:|---|---|']
  for curve in sorted({k[0] for k in cells}, key=order):
    seeds = [s for s in '123' if 20000 in cells.get((curve, s), {})]
    if not seeds:
      continue
    acc = [cells[(curve, s)][20000] for s in seeds]
    delta = lambda ref: ' / '.join(f'{s}: {cells[(curve, s)][20000] - cells[(ref, s)][20000]:+.1f}'
                                   for s in seeds if 20000 in cells.get((ref, s), {}))
    std = f'{statistics.stdev(acc):.1f}' if len(acc) > 1 else ''
    lines.append(f'| {curve} | {",".join(seeds)} | {statistics.mean(acc):.1f} | {std} | '
                 f'{delta("ctrl") if curve != "ctrl" else ""} | {delta("rise") if curve not in REFS else ""} |')

  table = '\n'.join(lines)
  with open(RESULTS) as f:
    text = f.read()
  begin, end = '<!-- report:begin -->', '<!-- report:end -->'
  if begin in text:
    text = text[:text.index(begin)] + f'{begin}\n{table}\n{end}' + text[text.index(end) + len(end):]
  else:
    text += f'\n## Board accuracy\n\n{begin}\n{table}\n{end}\n'
  with open(RESULTS, 'w') as f:
    f.write(text)
  print(table)


if __name__ == '__main__':
  main()
