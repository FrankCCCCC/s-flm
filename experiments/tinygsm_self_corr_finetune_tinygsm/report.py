#!/usr/bin/env python
"""tinygsm_self_corr_finetune_tinygsm -- GSM8K test accuracy tables, mean +- std over the seeds with results.
Rewrites the block between the report markers of RESULTS.md (creates the file if missing).

Usage:  python report.py
"""
import json
import os
import statistics

from sweep import CKPTS, EXP, METHODS, OUT, SAMPLING_STEPS, SEEDS, runs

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


def main():
  cells = {}   # run name without the seed -> method
  for run, (m, *_) in runs().items():
    cells.setdefault(run.rsplit('_s-', 1)[0], m)
  text = ['GSM8K test accuracy (%, 1319 problems): mean +- std over the seeds with a result (their number); 0k = the '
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
