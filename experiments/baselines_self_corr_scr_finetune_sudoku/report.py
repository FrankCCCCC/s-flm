#!/usr/bin/env python
"""Board accuracy (%, 2000 hard validation boards, 180 sampling steps) of the random-target cells (sweep.py) beside the
copied init / ctrl / argmax cells of ../baselines_self_corr_finetune_sudoku. Rewrites the marker blocks of RESULTS.md.

Usage: python report.py
"""
import json
import os
import statistics

SFM_OUT = '/share/desa/nfs02/sc3379/sfm_home/outputs'
OUT = f'{SFM_OUT}/baselines_self_corr_scr_finetune_sudoku'
REF = f'{SFM_OUT}/baselines_self_corr_finetune_sudoku'
BASE = f'{SFM_OUT}/baselines_self_corr_pretrain_sudoku'
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'RESULTS.md')
METHODS = ['duo', 'sfm', 'replaid', 'eflm']
RATES = ['0.05', '0.10', '0.15', '0.20', '0.30', '0.40', '0.50', '0.60', '0.70', '0.80', '0.90', '1.0']
SC = {'1.0': 'sc', '0.9': 'sc-g0.9', '0.5': 'sc-g0.5'}   # gamma -> argmax arm of the reference experiment
SCR = [f'scr-g{g}-w{w}' for g in SC for w in RATES]
STEPS = [5000, 10000]
SEEDS = '123'
CELLS = [(m, e, step) for m in METHODS for e in ('e1', 'e2') for step in STEPS]


def load(path):
  if not os.path.exists(path):
    return None
  with open(path) as f:
    return 100.0 * json.load(f)['accuracy']


def accs(method, arm, step, e, root=None):
  """Board accuracy per seed (None where the eval is missing)."""
  if arm == 'init':
    return [load(f'{BASE}/m-{method}_arm-ctrl_s-{s}/eval/{e}/results.json') for s in SEEDS]
  root = root or (OUT if arm.startswith('scr') else REF)
  return [load(f'{root}/m-{method}_arm-{arm}_lr-3e-4_s-{s}/eval/step-{step}_{e}/results.json') for s in SEEDS]


def show(vals, sign=''):
  have = [v for v in vals if v is not None]
  if not have:
    return ''
  std = f' ± {statistics.stdev(have):.1f}' if len(have) > 1 else ''
  return f'{statistics.mean(have):{sign}.1f}{std}' + f' (n={len(have)})' * (len(have) < len(SEEDS))


def gain(a, b):
  return [None if x is None or y is None else x - y for x, y in zip(a, b)]


def grid_table():
  lines = ['| method | eval | step | gamma | init | ctrl | argmax | ' + ' | '.join(f'random {w}' for w in RATES) + ' |',
           '|---|---|---:|---:|' + '---:|' * (3 + len(RATES))]
  for m, e, step in CELLS:
    for g, sc in SC.items():
      row = [show(accs(m, a, step, e)) for a in ['init', 'ctrl', sc] + [f'scr-g{g}-w{w}' for w in RATES]]
      lines.append(f'| {m} | {e} | {step // 1000}k | {g} | ' + ' | '.join(row) + ' |')
  return '\n'.join(lines)


def best_arm(arms, m, e, step, seeds):
  """The arm with the highest mean over the seed indices `seeds`, among those with every seed scored."""
  full = {a: v for a in arms if None not in (v := accs(m, a, step, e))}
  return max(full, key=lambda a: statistics.mean(full[a][i] for i in seeds), default=None)


def held_out(arms, m, e, step):
  """Each seed's accuracy of the arm picked on the OTHER two seeds: the best-of-36 pick without its selection bias."""
  out = []
  for i in range(len(SEEDS)):
    a = best_arm(arms, m, e, step, [j for j in range(len(SEEDS)) if j != i])
    out.append(accs(m, a, step, e)[i] if a else None)
  return out


def best_table():
  lines = ['| method | eval | step | ctrl | best argmax | best random | random, picked on the other seeds | '
           '− ctrl | − argmax, picked the same way | scored random arms |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
  for m, e, step in CELLS:
    ctrl, sc, scr = accs(m, 'ctrl', step, e), held_out(SC.values(), m, e, step), held_out(SCR, m, e, step)
    tops = [best_arm(arms, m, e, step, range(3)) for arms in (SC.values(), SCR)]
    row = [f'{show(accs(m, a, step, e))} ({a})' if a else '' for a in tops]
    n = sum(None not in accs(m, a, step, e) for a in SCR)
    lines.append(f'| {m} | {e} | {step // 1000}k | {show(ctrl)} | {row[0]} | {row[1]} | {show(scr)} | '
                 f'{show(gain(scr, ctrl), "+")} | {show(gain(scr, sc), "+")} | {n} / {len(SCR)} |')
  return '\n'.join(lines)


def paired_table():
  """Per-seed gains of every random arm over ctrl and over the argmax arm of the same gamma."""
  lines = ['| method | eval | step | arm | seed 1 | seed 2 | seed 3 | mean ± std | − ctrl | − argmax, same gamma |',
           '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
  for m, e, step in CELLS:
    for a in SCR:
      v = accs(m, a, step, e)
      if any(x is not None for x in v):
        sc = SC[a.split('-')[1][1:]]
        lines.append(f'| {m} | {e} | {step // 1000}k | {a} | ' + ' | '.join('' if x is None else f'{x:.1f}' for x in v)
                     + f' | {show(v)} | {show(gain(v, accs(m, "ctrl", step, e)), "+")} | '
                     f'{show(gain(v, accs(m, sc, step, e)), "+")} |')
  return '\n'.join(lines)


def check_table():
  lines = ['| method | eval | step | argmax seed 1, stored (Nov) | argmax seed 1, retrained (Dec) |', '|---|---|---:|---:|---:|']
  for m, e, step in CELLS:
    if m != 'replaid':   # trained with today's code already
      a, b = accs(m, 'sc', step, e)[0], accs(m, 'sc', step, e, OUT)[0]
      lines.append(f'| {m} | {e} | {step // 1000}k | {a:.1f} | {"" if b is None else f"{b:.1f}"} |')
  return '\n'.join(lines)


def main():
  text = open(RESULTS).read() if os.path.exists(RESULTS) else '# baselines_self_corr_scr_finetune_sudoku: results\n'
  for name, title, table in (
      ('best', 'Best random-target arm against ctrl and argmax', best_table()),
      ('grid', 'Every wrong rate and gamma (mean ± std over seeds)', grid_table()),
      ('check', 'Do the copied results hold with today\'s code?', check_table()),
      ('paired', 'Per-seed values and gains', paired_table())):
    begin, end = f'<!-- {name}:begin -->', f'<!-- {name}:end -->'
    if begin in text:
      text = text[:text.index(begin)] + f'{begin}\n{table}\n{end}' + text[text.index(end) + len(end):]
    else:
      text += f'\n## {title}\n\n{begin}\n{table}\n{end}\n'
  with open(RESULTS, 'w') as f:
    f.write(text)


if __name__ == '__main__':
  main()
