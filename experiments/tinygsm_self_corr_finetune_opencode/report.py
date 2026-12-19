"""The tables of RESULTS.md, from the results.json files in outputs/tinygsm_self_corr_finetune_opencode.

Usage (sfm env, repo root): python experiments/tinygsm_self_corr_finetune_opencode/report.py
"""
import ast
import json
import os
import warnings

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'outputs',
                   'tinygsm_self_corr_finetune_opencode')
W = ('0.0', '0.4', '0.45', '0.5', '1.0')
SAMPLERS = {'duo': [f'e1_w-{w}' for w in W] + [f'e2_w-{w}' for w in W], 'sfm': ['e1', 'e2']}
ARMS = ('ctrl', 'sc_g-0.9_t-0.5', 'sc_g-0.9_t-0.8')
STEPS = (5000, 10000, 20000, 30000)
TESTS = ('heldout', 'humaneval')


def load(m, arm, step, s, t):
  run = f'm-{m}_init' if arm == 'init' else f'm-{m}_d-hard_a-{arm}_s-1'
  p = f'{OUT}/{run}/eval/c-{step}/{s}_{t}/results.json'
  return json.load(open(p)) if os.path.exists(p) else None


def passed(r):
  return np.array([x['passed'] for x in sorted(r['records'], key=lambda x: x['index'])], dtype=float)


def parses(r):
  """Share of completions (function bodies) that parse as Python."""
  ok = 0
  warnings.filterwarnings('ignore', category=SyntaxWarning)   # invalid escapes in generated code
  for x in r['records']:
    try:
      ast.parse('def f():\n' + x['completion'])
      ok += 1
    except (SyntaxError, ValueError):
      pass
  return ok / len(r['records'])


se = lambda d: 100 * d.std(ddof=1) / np.sqrt(len(d))
pm = lambda d: f'{100 * d.mean():+.1f} ({se(d):.1f})'

for t in TESTS:
  print(f'### Summary, {t}: mean over checkpoints, points; paired SE over the problems\n')
  print('| method | sampler | checkpoints | arm | pass@1 | minus init | minus ctrl |')
  print('|---|---|---|---|---|---|---|')
  for m, s, arms, ks in [('duo', 'e1_w-0.0', ARMS, STEPS), ('duo', 'e1_w-0.45', ARMS, STEPS),
                         ('duo', 'e2_w-0.0', ARMS, STEPS), ('duo', 'e2_w-0.45', ARMS, STEPS),
                         ('sfm', 'e1', ARMS, STEPS[:2]), ('sfm', 'e2', ARMS, STEPS[:2]),
                         ('sfm', 'e1', ARMS[:2], STEPS), ('sfm', 'e2', ARMS[:2], STEPS)]:
    runs = {a: [load(m, a, k, s, t) for k in ks] for a in arms}
    init = load(m, 'init', 0, s, t)
    if init is None or any(r is None for rs in runs.values() for r in rs):
      continue
    acc = {a: np.mean([passed(r) for r in rs], 0) for a, rs in runs.items()}   # per problem, mean over checkpoints
    i, kk = passed(init), '/'.join(f'{k // 1000}k' for k in ks)
    print(f'| {m} | {s} | {kk} | init | {100 * i.mean():.1f} | | |')
    for a in arms:
      print(f'| {m} | {s} | {kk} | {a} | {100 * acc[a].mean():.1f} | {pm(acc[a] - i)} | '
            + ('' if a == 'ctrl' else pm(acc[a] - acc['ctrl'])) + ' |')
  print()

missing = []
for m in SAMPLERS:
  for t in TESTS:
    print(f'\n### {m} {t}: pass@1 (%)\n')
    print('| run | step | ' + ' | '.join(SAMPLERS[m]) + ' |')
    print('|---|---|' + '---|' * len(SAMPLERS[m]))
    for arm, steps in [('init', (0,))] + [(a, STEPS) for a in ARMS]:
      for step in steps:
        row = []
        for s in SAMPLERS[m]:
          r = load(m, arm, step, s, t)
          if r is None:
            missing.append((m, arm, step, s, t))
          row.append('-' if r is None else f"{100 * r['pass@1']:.1f}")
        print(f'| {arm} | {step} | ' + ' | '.join(row) + ' |')

  for name, ref in [('sc - ctrl', 'ctrl'), ('run - init', 'init')]:
    print(f'\n### {m} heldout: {name} (points; paired SE over the same 1,000 problems)\n')
    print('| arm | step | ' + ' | '.join(SAMPLERS[m]) + ' |')
    print('|---|---|' + '---|' * len(SAMPLERS[m]))
    for arm in (ARMS[1:] if ref == 'ctrl' else ARMS):
      for step in STEPS:
        row = []
        for s in SAMPLERS[m]:
          a, b = load(m, arm, step, s, 'heldout'), load(m, ref, 0 if ref == 'init' else step, s, 'heldout')
          row.append('-' if a is None or b is None else pm(passed(a) - passed(b)))
        print(f'| {arm} | {step} | ' + ' | '.join(row) + ' |')

  ss = ['e1_w-0.0', 'e1_w-0.45', 'e2_w-0.0', 'e2_w-0.45'] if m == 'duo' else SAMPLERS[m]
  print(f'\n### {m} heldout: completions that parse as Python (%)\n')
  print('| run | step | ' + ' | '.join(ss) + ' |')
  print('|---|---|' + '---|' * len(ss))
  for arm, steps in [('init', (0,))] + [(a, STEPS) for a in ARMS]:
    for step in steps:
      rs = [load(m, arm, step, s, 'heldout') for s in ss]
      if all(r is None for r in rs):
        continue
      print(f'| {arm} | {step} | ' + ' | '.join('-' if r is None else f'{100 * parses(r):.1f}' for r in rs) + ' |')

# hardware check: the S-FLM init e2 held-out cell on an A5000 (batch 8, stored) and an A6000 (batch 16)
b = load('sfm', 'init', 0, 'e2', 'heldout')
hp = f'{OUT}/hw_check/m-sfm_init_c-0_e2_heldout_a6000/results.json'
if os.path.exists(hp):
  h = json.load(open(hp))
  cb, ch = passed(b), passed(h)
  print(f"\nhw check: A5000 {100 * b['pass@1']:.1f}, A6000 {100 * h['pass@1']:.1f}; same outcome on "
        f'{100 * (cb == ch).mean():.1f} % of problems; paired diff {pm(ch - cb)}')
  same = sum(x['completion'] == y['completion'] for x, y in zip(sorted(b['records'], key=lambda x: x['index']),
                                                               sorted(h['records'], key=lambda x: x['index'])))
  print(f'identical completions: {same} / {len(cb)}')
  for a in ARMS[1:]:   # S-FLM sc (A6000, batch 16) minus the init on the same setup
    xs = [passed(load('sfm', a, k, 'e2', 'heldout')) for k in STEPS[:2]]
    print(f'sfm {a} e2 minus the A6000 init: 5k {pm(xs[0] - ch)}, 10k {pm(xs[1] - ch)}, mean {pm(np.mean(xs, 0) - ch)}')

# sampler settings actually used (spot check)
print()
for m, arm, step, s in [('duo', 'ctrl', 30000, 'e1_w-0.45'), ('duo', 'ctrl', 30000, 'e2_w-0.45'),
                        ('duo', 'ctrl', 30000, 'e2_w-0.0'), ('sfm', 'ctrl', 30000, 'e1'),
                        ('sfm', 'sc_g-0.9_t-0.8', 10000, 'e2')]:
  r = load(m, arm, step, s, 'heldout')
  if r is not None:
    print(m, arm, step, s, r['num_total'], r['sampler'], os.path.basename(r['checkpoint']))
print('\nmissing:', missing)
