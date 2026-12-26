#!/usr/bin/env python
"""Board accuracy (%, 2000 hard validation boards, 180 sampling steps) of the wrong_random cells (sweep.py) beside the
copied init / ctrl / argmax cells of ../baselines_self_corr_finetune_sudoku and the random-target cells of
../baselines_self_corr_scr_finetune_sudoku, whose report.py is imported. Rewrites the marker blocks of RESULTS.md.

Usage: python report.py
"""
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'baselines_self_corr_scr_finetune_sudoku'))
import report as scr  # noqa: E402

OUT = f'{scr.SFM_OUT}/baselines_self_corr_scwr_finetune_sudoku'
RESULTS = os.path.join(HERE, 'RESULTS.md')
RATES = ['0.20', '0.30', '0.50', '0.70', '1.0']
SCWR = [f'scwr-g{g}-w{w}' for g in scr.SC for w in RATES]
TARGETS = {'argmax': list(scr.SC.values()), 'random': scr.SCR, 'wrong_random': SCWR}
METHODS = {'duo': 'DUO', 'sfm': 'S-FLM', 'replaid': 'RePlaid', 'eflm': 'E-FLM'}
CELLS, STEPS, show, gain = scr.CELLS, scr.STEPS, scr.show, scr.gain
SEEDS = range(len(scr.SEEDS))


def accs(method, arm, step, e):
  return scr.accs(method, arm, step, e, OUT if arm.startswith('scwr') else None)


def picks(arms, m, e, steps):
  """Each seed's accuracy at the (arm, step) with the highest mean over the OTHER two seeds; None until every cell of
  the grid is scored."""
  cells = {(a, s): accs(m, a, s, e) for a in arms for s in steps}
  if any(None in v for v in cells.values()):
    return [None] * len(SEEDS)
  return [max(cells.values(), key=lambda v: statistics.mean(v[j] for j in SEEDS if j != i))[i] for i in SEEDS]


def comparison(cells):
  lines = ['| model | eval | step | ctrl | ' + ' | '.join(TARGETS) + ' | wrong_random − ctrl | '
           'wrong_random − argmax | wrong_random − random |', '|---|---|---|' + '---:|' * 7]
  for m, e, steps in cells:
    v = {'ctrl': picks(['ctrl'], m, e, steps), **{t: picks(arms, m, e, steps) for t, arms in TARGETS.items()}}
    lines.append(f'| {METHODS[m]} | {e} | {" / ".join(f"{s // 1000}k" for s in steps)} | '
                 + ' | '.join(show(x) for x in v.values()) + ' | '
                 + ' | '.join(show(gain(v['wrong_random'], v[t]), '+') for t in ('ctrl', 'argmax', 'random')) + ' |')
  return '\n'.join(lines)


def grid_table():
  lines = ['| model | eval | step | gamma | init | ctrl | argmax | random, best rate | '
           + ' | '.join(f'wrong_random {w}' for w in RATES) + ' |', '|---|---|---:|---:|' + '---:|' * (4 + len(RATES))]
  for m, e, step in CELLS:
    for g, sc in scr.SC.items():
      best = scr.best_arm([f'scr-g{g}-w{w}' for w in scr.RATES], m, e, step, SEEDS)
      row = ([show(accs(m, a, step, e)) for a in ('init', 'ctrl', sc)]
             + [f'{show(accs(m, best, step, e))} (w {best.split("-w")[1]})']
             + [show(accs(m, f'scwr-g{g}-w{w}', step, e)) for w in RATES])
      lines.append(f'| {METHODS[m]} | {e} | {step // 1000}k | {g} | ' + ' | '.join(row) + ' |')
  return '\n'.join(lines)


def paired_table():
  """Per-seed values of every arm, its gain over ctrl, over argmax and over random at the same gamma (and rate)."""
  lines = ['| model | eval | step | arm | seed 1 | seed 2 | seed 3 | mean ± std | − ctrl | − argmax, same gamma | '
           '− random, same gamma and rate |', '|---|---|---:|---|' + '---:|' * 7]
  for m, e, step in CELLS:
    for a in SCWR:
      v = accs(m, a, step, e)
      if any(x is not None for x in v):
        refs = ('ctrl', scr.SC[a.split('-')[1][1:]], a.replace('scwr', 'scr'))
        lines.append(f'| {METHODS[m]} | {e} | {step // 1000}k | {a} | '
                     + ' | '.join('' if x is None else f'{x:.1f}' for x in v) + f' | {show(v)} | '
                     + ' | '.join(show(gain(v, accs(m, r, step, e)), '+') for r in refs) + ' |')
  return '\n'.join(lines)


def main():
  text = open(RESULTS).read() if os.path.exists(RESULTS) else '# baselines_self_corr_scwr_finetune_sudoku: results\n'
  for name, title, table in (
      ('compare', 'Arm and checkpoint of each target picked on the other two seeds',
       comparison([(m, e, STEPS) for m in METHODS for e in ('e1', 'e2')])),
      ('steps', 'The same, 5k and 10k apart (only the arm is picked)', comparison([(m, e, [s]) for m, e, s in CELLS])),
      ('grid', 'Every wrong rate and gamma (mean ± std over seeds)', grid_table()),
      ('paired', 'Per-seed values and gains', paired_table())):
    begin, end = f'<!-- {name}:begin -->', f'<!-- {name}:end -->'
    if begin in text:
      text = text[:text.index(begin)] + f'{begin}\n{table}\n{end}' + text[text.index(end) + len(end):]
    else:
      text += f'\n## {title}\n\n{begin}\n{table}\n{end}\n'
  with open(RESULTS, 'w') as f:
    f.write(text)
  n = sum(None not in accs(m, a, 10000, 'e2') for m in METHODS for a in SCWR)
  print(f'report: {n} / {len(METHODS) * len(SCWR)} arms with all seeds')


if __name__ == '__main__':
  main()
