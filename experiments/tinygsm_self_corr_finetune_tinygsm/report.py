#!/usr/bin/env python
"""tinygsm_self_corr_finetune_tinygsm -- GSM8K test accuracy tables, mean +- std over the seeds with results.
Rewrites the block between the report markers of RESULTS.md (creates the file if missing).

Usage:  python report.py
"""
import json
import os
import statistics

from sweep import CKPTS, EXP, FIRST, METHODS, OUT, SAMPLING_STEPS, SEEDS, W, runs

RESULTS = f'{EXP}/RESULTS.md'
BEGIN, END = '<!-- report:begin -->', '<!-- report:end -->'


def acc(run, step, name):
  p = f'{OUT}/{run}/eval/c-{step}/{name}/results.json'
  if not os.path.exists(p):
    return None
  with open(p) as f:
    return 100 * json.load(f)['accuracy']


def cell(c, m, step, name):
  """mean +- std (seeds) of cell `c` at a checkpoint step; step 0 = the release, one eval"""
  if step == 0:
    a = acc(f'm-{m}_init', 0, name)
    return '' if a is None else f'{a:.1f}'
  a = [x for s in SEEDS if (x := acc(f'{c}_s-{s}', step, name)) is not None]
  if not a:
    return ''
  return f'{statistics.mean(a):.1f} +- {statistics.stdev(a) if len(a) > 1 else 0:.1f} ({len(a)})'


def mean(c, step, name):
  """(mean, number of seeds) of cell `c` at a checkpoint step, or None"""
  a = [x for s in SEEDS if (x := acc(f'{c}_s-{s}', step, name)) is not None]
  return (statistics.mean(a), len(a)) if a else None


def short(c, m, e, best):
  """summary entry of cell `c` at each checkpoint: the mean, with the number of seeds if not all; for DUO with
  `best`, w=0 -> the best w (that w)"""
  out = []
  for step in CKPTS:
    if m == 'duo':
      v = {w: mean(c, step, f'{e}_w-{w}_n-{FIRST}') for w in W}
      v = {w: x for w, x in v.items() if x and x[1] == max(y[1] for y in v.values() if y)}
      x = v.get(W[0])
      if best and x:
        w = max(v, key=lambda w: v[w][0])
        out.append(f'{x[0]:.1f} -> {v[w][0]:.1f} ({w:g})' + ('' if x[1] == len(SEEDS) else f' [{x[1]}]'))
        continue
    else:
      x = mean(c, step, e if m == 'ar' else f'{e}_n-{FIRST}')
    out.append('' if not x else f'{x[0]:.1f}' + ('' if x[1] == len(SEEDS) else f' [{x[1]}]'))
  return out


def summary(cells):
  """the short tables: {FIRST} sampling steps, means only"""
  head = ['| ' + ' | '.join(f'{s // 1000}k' for s in CKPTS) + ' |', '|' + '---:|' * len(CKPTS)]
  both = lambda c, m, best=False: [f'{a} / {b}' if a or b else ''
                                   for a, b in zip(short(c, m, 'e1', best), short(c, m, 'e2', best))]
  label = lambda c: 'control' if c.endswith('ctrl') else c.split('_g-')[1].replace('_t-', ', ')
  text = [f'## Summary: {FIRST} sampling steps, mean over the {len(SEEDS)} seeds ([n] = fewer seeds)\n',
          'Controls (original loss), e1 / e2 (DUO: w = 0):\n', '| model, data ' + head[0], '|---' + head[1]]
  text += [f"| {m}, {c.split('_d-')[1].split('_')[0]} | " + ' | '.join(both(c, m)) + ' |'
           for c, m in cells.items() if c.endswith('ctrl')]
  for m in METHODS:
    for d in ('hard', 'all'):
      rows = sorted((c for c, cm in cells.items() if cm == m and f'_d-{d}_a-sc' in c), key=label)
      ctrl = [c for c in cells if c == f'm-{m}_d-{d}_a-ctrl']
      if not rows:
        continue
      for e in ('e1', 'e2') if m == 'duo' else ('',):
        text.append(f'\n{m} with self-correction, {d}' + (f', {e}: w = 0 -> best w (that w, chosen on the test '
                    f'set)' if e else ', e1 / e2') + ':\n')
        text += ['| gamma, tau ' + head[0], '|---' + head[1]]
        text += [f'| {label(c)} | ' + ' | '.join(short(c, m, e, True) if e else both(c, m)) + ' |' for c in ctrl + rows]
  return text + ['\n## All results\n']


def main():
  cells = {}   # run name without the seed -> method
  for run, (m, *_) in runs().items():
    cells.setdefault(run.rsplit('_s-', 1)[0], m)
  text = summary(cells) + ['GSM8K test accuracy (%, 1319 problems): mean +- std over the seeds with a result (their number); 0k = the '
          'release (one eval). Samplers e1 / e2 and w: setup.md.']
  for m, (_, _, samplers) in METHODS.items():
    for suffix in [''] if m == 'ar' else [f'_n-{n}' for n in SAMPLING_STEPS]:
      rows = [(c, e, [cell(c, m, s, e + suffix) for s in (0,) + CKPTS])
              for c, cm in cells.items() if cm == m for e in samplers]
      rows = [r for r in rows if any(r[2][1:])]
      if not rows:
        continue
      text.append(f'\n{m}' + (f', {suffix[3:]} sampling steps' if suffix else '') + ':\n')
      text.append('| run | sampler | 0k | ' + ' | '.join(f'{s // 1000}k' for s in CKPTS) + ' |')
      text.append('|---|---|' + '---:|' * (1 + len(CKPTS)))
      text += [f'| {c} | {e} | ' + ' | '.join(v) + ' |' for c, e, v in rows]
  block = f'{BEGIN}\n' + '\n'.join(text) + f'\n{END}'
  old = open(RESULTS).read() if os.path.exists(RESULTS) else f'# Results\n\nSetup: EXPERIMENT.md.\n\n{BEGIN}\n{END}\n'
  head, rest = old.split(BEGIN)
  with open(RESULTS, 'w') as f:
    f.write(head + block + rest.split(END)[1])


if __name__ == '__main__':
  main()
