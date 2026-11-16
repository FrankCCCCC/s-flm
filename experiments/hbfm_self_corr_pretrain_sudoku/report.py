#!/usr/bin/env python
"""Board accuracy of the hbfm_self_corr_pretrain_sudoku cells (sweep.py) per training step, the mean over the
seeds, and diag.py's fix / break counts at step 20k, next to the Oct pretrained checkpoint of the same seed.

Rewrites the marker block in RESULTS.md. Usage: python report.py
"""
import glob
import json
import os
import re
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'hbfm_self_corr_sudoku'))
from report import DIAG_HEADER, diag_row  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = '/share/desa/nfs02/sc3379/sfm_home/outputs/hbfm_self_corr_pretrain_sudoku'
OCT = '/share/desa/nfs02/sc3379/sfm_home/outputs/hbfm_self_corr_sudoku/base_seed-{seed}'   # the Oct checkpoints, scored under this code
RESULTS = f'{REPO}/experiments/hbfm_self_corr_pretrain_sudoku/RESULTS.md'
TAG = re.compile(r'arm-(\w+?)(?:_curve-(\w+))?_seed-(\d)$')
STEPS = [5000, 10000, 15000, 20000]


def accuracy(path):
  with open(path) as f:
    return 100.0 * json.load(f)['accuracy']


def main():
  oct_ = {s: accuracy(f'{OCT.format(seed=s)}/eval/results.json') for s in '123'
          if os.path.exists(f'{OCT.format(seed=s)}/eval/results.json')}
  curves, diags = {}, {}
  for tdir in glob.glob(f'{OUT}/arm-*'):
    m = TAG.match(os.path.basename(tdir))
    if not m:
      continue
    arm, curve, seed = m.groups()
    key = (arm, curve or '-', seed)
    curve_ = {s: accuracy(f'{tdir}/eval/step-{s}/results.json') for s in STEPS
              if os.path.exists(f'{tdir}/eval/step-{s}/results.json')}
    if curve_:
      curves[key] = curve_
    if (row := diag_row(tdir)):
      diags[key] = row
  for s in oct_:
    if (row := diag_row(OCT.format(seed=s), 'diag.json')):
      diags[('Oct pretrained', '-', s)] = row

  order = lambda k: (k[0] != 'ctrl', k[1], k[0])
  header = ' | '.join(f'{s // 1000}k' for s in STEPS) + ' |'
  lines = ['| arm | γ curve | seed | Oct pretrained | ' + header, '|---|---|---|---:|' + '---:|' * len(STEPS)]
  for (arm, curve, seed), c in sorted(curves.items(), key=lambda kv: (order(kv[0]), kv[0][2])):
    lines.append(f'| {arm} | {curve} | {seed} | {oct_.get(seed, float("nan")):.1f} | '
                 + ' | '.join(f'{c[s]:.1f}' if s in c else '' for s in STEPS) + ' |')

  # Means over the seeds at steps every seed of the cell has reached; the change against ctrl is within seed.
  lines += ['', '| arm | γ curve | seeds | Oct pretrained | ' + header + ' step 20k − ctrl, per seed |',
            '|---|---|---|---:|' + '---:|' * len(STEPS) + '---|']
  for cell in sorted({k[:2] for k in curves}, key=lambda c: order(c)):
    seeds = sorted(k[2] for k in curves if k[:2] == cell)
    rows = [curves[cell + (s,)] for s in seeds]
    means = [f'{statistics.mean(r[s] for r in rows):.1f}' if all(s in r for r in rows) else '' for s in STEPS]
    ref = f'{statistics.mean(oct_[s] for s in seeds):.1f}' if all(s in oct_ for s in seeds) else '-'
    vs = ' / '.join(f'{s}: {curves[cell + (s,)][20000] - curves[("ctrl", "-", s)][20000]:+.1f}' for s in seeds
                    if cell[0] != 'ctrl' and 20000 in curves[cell + (s,)] and 20000 in curves.get(('ctrl', '-', s), {}))
    lines.append(f'| {cell[0]} | {cell[1]} | {",".join(seeds)} | {ref} | ' + ' | '.join(means) + f' | {vs} |')

  rule = '|---|---|---|' + '---:|' * 10
  fmt = lambda row: ' | '.join(f'{x:.1f}' if i in (0, 9) else f'{x:.2f}' for i, x in enumerate(row))
  head = DIAG_HEADER.replace('| arm | LR | schedule | seed |', '| arm | γ curve | seed |')
  lines += ['', head, rule]
  lines += [f'| {" | ".join(k)} | {fmt(r)} |' for k, r in sorted(diags.items(), key=lambda kv: (kv[0][0] != 'Oct pretrained', order(kv[0]), kv[0][2]))]

  table = '\n'.join(lines)
  print(table)
  if os.path.exists(RESULTS):
    with open(RESULTS) as f:
      doc = f.read()
    block = f'<!-- report:begin -->\n{table}\n<!-- report:end -->'
    doc = re.sub(r'<!-- report:begin -->.*<!-- report:end -->', lambda _: block, doc, flags=re.S)
    with open(RESULTS, 'w') as f:
      f.write(doc)


if __name__ == '__main__':
  main()
