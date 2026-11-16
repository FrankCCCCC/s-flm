#!/usr/bin/env python
"""Board accuracy of the hbfm_self_corr_sudoku cells (sweep.py) per fine-tuning step, and the final
step's mean +- std over seeds, next to the pre-trained checkpoint of the same seed.

Rewrites the marker block in RESULTS.md. Usage: python report.py
"""
import glob
import json
import os
import re
import statistics

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = '/share/desa/nfs02/sc3379/sfm_home/outputs/hbfm_self_corr_sudoku'
RESULTS = f'{REPO}/experiments/hbfm_self_corr_sudoku/RESULTS.md'
TAG = re.compile(r'arm-(\w+)_lr-([\d.e-]+)_sched-(\w+)_seed-(\d+)(?:_steps-(5000|10000))?$')
STEPS = [2500, 5000, 7500, 10000, 12500, 15000, 17500, 20000]


def accuracy(path):
  with open(path) as f:
    return 100.0 * json.load(f)['accuracy']


DIAG_HEADER = ('| arm | LR | schedule | seed | solved % | wrong at origin | fixed | broken | net | failed: wrong at origin '
               '| failed: fixed | failed: broken | train: wrong at origin | train: solved % |')


def diag_row(tdir, valid='diag_valid.json'):
  """Cells per board from diag.py (512 boards): what the sampler fixes and breaks on validation boards, with the
  same split on the boards it fails, and the errors at the origin on training boards."""
  if not os.path.exists(f'{tdir}/diag_train.json'):
    return None
  with open(f'{tdir}/{valid}') as f, open(f'{tdir}/diag_train.json') as g:
    v, t = json.load(f), json.load(g)
  s, groups = v['sampler'], v['sampler']['by_final_board']
  fixed, broken = (sum(x['boards'] * x[k] for x in groups.values()) / s['boards'] for k in ('fixed', 'broken'))
  failed = groups['failed']
  return [100 * s['board_acc'], v['origin']['wrong_cells_per_board'], fixed, broken, fixed - broken,
          failed['wrong_at_origin'], failed['fixed'], failed['broken'],
          t['origin']['wrong_cells_per_board'], 100 * t['sampler']['board_acc']]


def main():
  base = {m.group(1): accuracy(p) for p in glob.glob(f'{OUT}/base_seed-*/eval/results.json')
          for m in [re.search(r'base_seed-(\d+)', p)]}
  diags = {('pre-trained', '-', '-', s): diag_row(f'{OUT}/base_seed-{s}', 'diag.json') for s in base}
  curves = {}
  for tdir in glob.glob(f'{OUT}/arm-*'):
    m = TAG.match(os.path.basename(tdir))
    if m:
      arm, lr, sched, seed, steps = m.groups()
      key = (arm, lr, f'{sched}-{int(steps) // 1000}k' if steps else sched, seed)
      curve = {s: accuracy(f'{tdir}/eval/step-{s}/results.json') for s in STEPS
               if os.path.exists(f'{tdir}/eval/step-{s}/results.json')}
      if curve:  # no row for a cell without a score, such as a cancelled one
        curves[key] = curve
      if (row := diag_row(tdir)):
        diags[key] = row

  header = ' | '.join(f'{s / 1000:g}k' for s in STEPS) + ' |'
  lines = ['| arm | LR | schedule | seed | pre-trained | ' + header,
           '|---|---|---|---|---:|' + '---:|' * len(STEPS)]
  for (arm, lr, sched, seed), curve in sorted(curves.items(), key=lambda kv: (kv[0][0], float(kv[0][1]), kv[0][2], kv[0][3])):
    b = f'{base[seed]:.1f}' if seed in base else '-'
    lines.append(f'| {arm} | {lr} | {sched} | {seed} | {b} | '
                 + ' | '.join(f'{curve[s]:.1f}' if s in curve else '' for s in STEPS) + ' |')

  # Means over the seeds, only at steps every seed of the cell has reached, so that no mean mixes seed sets.
  cells = sorted({k[:3] for k in curves}, key=lambda k: (k[0], float(k[1]), k[2]))
  lines += ['', '| arm | LR | schedule | seeds | pre-trained | ' + header, '|---|---|---|---|---:|' + '---:|' * len(STEPS)]
  for arm, lr, sched in cells:
    seeds = sorted(k[3] for k in curves if k[:3] == (arm, lr, sched))
    rows = [curves[(arm, lr, sched, s)] for s in seeds]
    means = [f'{statistics.mean(r[s] for r in rows):.1f}' if all(s in r for r in rows) else '' for s in STEPS]
    ref = f'{statistics.mean(base[s] for s in seeds):.1f}' if all(s in base for s in seeds) else '-'
    lines.append(f'| {arm} | {lr} | {sched} | {",".join(seeds)} | {ref} | ' + ' | '.join(means) + ' |')

  lines += ['', '| arm | LR | schedule | seeds | pre-trained (same seeds) | final (end of schedule) | change |', '|---|---|---|---|---:|---:|---:|']
  for arm, lr, sched in cells:
    end = 1000 * int(sched.split('-')[1][:-1]) if '-' in sched else STEPS[-1]  # cosine-5k ends at step 5000
    final = {k[3]: v[end] for k, v in curves.items() if k[:3] == (arm, lr, sched) and end in v}
    if not final:
      continue
    seeds = sorted(final)
    vals, refs = [final[s] for s in seeds], [base[s] for s in seeds if s in base]
    spread = (lambda v: f'{statistics.mean(v):.1f} ± {statistics.stdev(v):.1f}' if len(v) > 1 else f'{v[0]:.1f}')
    change = f'{statistics.mean(vals) - statistics.mean(refs):+.1f}' if len(refs) == len(vals) else '-'
    lines.append(f'| {arm} | {lr} | {sched} | {",".join(seeds)} | {spread(refs) if refs else "-"} | {spread(vals)} | {change} |')

  # diag.py on the end-of-schedule checkpoints, per seed and then the mean over the seeds of each cell.
  order = lambda k: (k[0] != 'pre-trained', k[0], float(k[1]) if k[1] != '-' else 0., k[2], k[3])
  rule = '|---|---|---|---|' + '---:|' * 10
  fmt = lambda row: ' | '.join(f'{x:.1f}' if i in (0, 9) else f'{x:.2f}' for i, x in enumerate(row))
  lines += ['', DIAG_HEADER, rule]
  lines += [f'| {" | ".join(k)} | {fmt(row)} |' for k, row in sorted(((k, r) for k, r in diags.items() if r), key=lambda kv: order(kv[0]))]
  lines += ['', DIAG_HEADER.replace('| seed |', '| seeds |'), rule]
  for cell in sorted({k[:3] for k, r in diags.items() if r}, key=lambda c: order(c + ('',))):
    rows = {k[3]: r for k, r in diags.items() if r and k[:3] == cell}
    mean = [statistics.mean(col) for col in zip(*rows.values())]
    lines.append(f'| {" | ".join(cell)} | {",".join(sorted(rows))} | {fmt(mean)} |')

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
