"""The tables of RESULTS.md, from the results.json files in outputs/tinygsm_self_corr_finetune_countdown.

Usage (sfm env, repo root): python experiments/tinygsm_self_corr_finetune_countdown/report.py
"""
import json
import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'outputs',
                   'tinygsm_self_corr_finetune_countdown')
W = ('0.0', '0.4', '0.45', '0.5', '1.0')
SAMPLERS = {'duo': [f'e1_w-{w}' for w in W] + [f'e2_w-{w}' for w in W], 'sfm': ['e1', 'e2']}
ARMS = ('ctrl', 'sc_g-0.9_t-0.5', 'sc_g-0.9_t-0.8')
STEPS = (500, 1000, 1500)


def load(m, arm, step, s):
  run = f'm-{m}_init' if arm == 'init' else f'm-{m}_d-hard_a-{arm}_s-1'
  p = f'{OUT}/{run}/eval/c-{step}/{s}/results.json'
  if not os.path.exists(p):
    return None
  r = json.load(open(p))
  return r


def correct(r):
  return np.array([x['correct'] for x in sorted(r['records'], key=lambda x: x['index'])], dtype=float)


missing = []
print('### Summary: mean over the 3 checkpoints (500 / 1k / 1.5k), points; paired SE over the problems\n')
print('| method | sampler | arm | accuracy | minus init | minus ctrl |')
print('|---|---|---|---|---|---|')
for m, s in [('duo', 'e1_w-0.0'), ('duo', 'e2_w-0.0'), ('duo', 'e2_w-0.45'), ('sfm', 'e1'), ('sfm', 'e2')]:
  init = correct(load(m, 'init', 0, s))
  runs = {a: [load(m, a, k, s) for k in STEPS] for a in ARMS}
  if any(r is None for rs in runs.values() for r in rs):
    continue
  acc = {a: np.mean([correct(r) for r in rs], 0) for a, rs in runs.items()}   # per problem, mean over checkpoints
  print(f'| {m} | {s} | init | {100 * init.mean():.1f} | | |')
  for a in ARMS:
    d0, d1 = acc[a] - init, acc[a] - acc['ctrl']
    se = lambda d: 100 * d.std(ddof=1) / np.sqrt(len(d))
    print(f'| {m} | {s} | {a} | {100 * acc[a].mean():.1f} | {100 * d0.mean():+.1f} ({se(d0):.1f}) | '
          + ('' if a == 'ctrl' else f'{100 * d1.mean():+.1f} ({se(d1):.1f})') + ' |')
for m in SAMPLERS:
  print(f'\n### {m}: accuracy (%) on the 1,000 test problems\n')
  print('| run | step | ' + ' | '.join(SAMPLERS[m]) + ' |')
  print('|---|---|' + '---|' * len(SAMPLERS[m]))
  for arm, steps in [('init', (0,))] + [(a, STEPS) for a in ARMS]:
    for step in steps:
      row = []
      for s in SAMPLERS[m]:
        r = load(m, arm, step, s)
        if r is None:
          missing.append((m, arm, step, s))
        row.append('-' if r is None else f"{100 * r['accuracy']:.1f}")
      print(f'| {arm} | {step} | ' + ' | '.join(row) + ' |')

  print(f'\n### {m}: sc - ctrl (points; paired SE over the same 1,000 problems)\n')
  print('| arm | step | ' + ' | '.join(SAMPLERS[m]) + ' |')
  print('|---|---|' + '---|' * len(SAMPLERS[m]))
  for arm in ARMS[1:]:
    for step in STEPS:
      row = []
      for s in SAMPLERS[m]:
        a, b = load(m, arm, step, s), load(m, 'ctrl', step, s)
        if a is None or b is None:
          row.append('-')
          continue
        d = correct(a) - correct(b)
        row.append(f'{100 * d.mean():+.1f} ({100 * d.std(ddof=1) / np.sqrt(len(d)):.1f})')
      print(f'| {arm} | {step} | ' + ' | '.join(row) + ' |')

  print(f'\n### {m}: run - init (points; paired SE)\n')
  print('| arm | step | ' + ' | '.join(SAMPLERS[m]) + ' |')
  print('|---|---|' + '---|' * len(SAMPLERS[m]))
  for arm in ARMS:
    for step in STEPS:
      row = []
      for s in SAMPLERS[m]:
        a, b = load(m, arm, step, s), load(m, 'init', 0, s)
        if a is None or b is None:
          row.append('-')
          continue
        d = correct(a) - correct(b)
        row.append(f'{100 * d.mean():+.1f} ({100 * d.std(ddof=1) / np.sqrt(len(d)):.1f})')
      print(f'| {arm} | {step} | ' + ' | '.join(row) + ' |')

  print(f'\n### {m}: 3 / 4 numbers (%), sampler e2' + ('_w-0.0' if m == 'duo' else '') + '\n')
  s = 'e2_w-0.0' if m == 'duo' else 'e2'
  print('| run | step | 3 numbers | 4 numbers |')
  print('|---|---|---|---|')
  for arm, steps in [('init', (0,))] + [(a, STEPS) for a in ARMS]:
    for step in steps:
      r = load(m, arm, step, s)
      if r is not None:
        print(f"| {arm} | {step} | {100 * r['accuracy_3nums']:.1f} | {100 * r['accuracy_4nums']:.1f} |")

# hardware check: the same DUO init cell (e2 w 0) on a B200 (batch 32) and an A5000 (batch 8)
b = load('duo', 'init', 0, 'e2_w-0.0')
hp = f'{OUT}/hw_check/m-duo_init_c-0_e2_w-0.0_a5000/results.json'
if os.path.exists(hp):
  h = json.load(open(hp))
  cb, ch = correct(b), correct(h)
  print(f"\nhw check: B200 {100 * b['accuracy']:.1f}, A5000 {100 * h['accuracy']:.1f}; same outcome on "
        f"{100 * (cb == ch).mean():.1f} % of problems; paired diff {100 * (ch - cb).mean():+.1f} "
        f"(SE {100 * (ch - cb).std(ddof=1) / np.sqrt(len(cb)):.1f})")
  same = sum(x['response'] == y['response'] for x, y in zip(sorted(b['records'], key=lambda x: x['index']),
                                                           sorted(h['records'], key=lambda x: x['index'])))
  print(f'identical responses: {same} / {len(cb)}')

# sampler settings actually used (spot check)
for m, arm, step, s in [('duo', 'ctrl', 1500, 'e1_w-0.45'), ('duo', 'ctrl', 1500, 'e2_w-0.45'),
                        ('duo', 'ctrl', 1500, 'e2_w-0.0'), ('sfm', 'ctrl', 1500, 'e1'), ('sfm', 'ctrl', 1500, 'e2')]:
  r = load(m, arm, step, s)
  if r is not None:
    print(m, arm, step, s, r['sampler'], os.path.basename(r['checkpoint']))
print('\nmissing:', missing)
