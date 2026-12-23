"""The tables of RESULTS.md, from the results.json files in outputs/tinygsm_self_corr_finetune_opencode_fast.

Usage (sfm env, repo root): python experiments/tinygsm_self_corr_finetune_opencode_fast/report.py
"""
import ast
import collections
import functools
import json
import os
import re
import warnings

import numpy as np

NAME = 'tinygsm_self_corr_finetune_opencode_fast'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'outputs', NAME)
W = ('0.0', '0.4', '0.45', '0.5', '1.0')
SAMPLERS = {'duo': [f'e1_w-{w}' for w in W] + [f'e2_w-{w}' for w in W], 'sfm': ['e1', 'e2']}
SC = tuple(f'sc_g-{g}_t-{t}' for g in ('1.0', '0.9') for t in ('0.5', '0.8', '1.0'))
ARMS = ('ctrl',) + SC
DATA = ('all', 'hard')
STEPS = tuple(range(1000, 6001, 1000))
TESTS = ('heldout', 'humaneval')
warnings.filterwarnings('ignore', category=SyntaxWarning)   # invalid escapes in generated code


@functools.lru_cache(None)
def cell(m, data, arm, step, s, t):
  """(passed per problem, share of completions that parse as Python, hardware) of one evaluation, None if missing."""
  run = f'm-{m}_init' if arm == 'init' else f'm-{m}_d-{data}_a-{arm}_s-1'
  d = f'{OUT}/{run}/eval/c-{step}/{s}_{t}'
  if not os.path.exists(f'{d}/results.json'):
    return None
  r = json.load(open(f'{d}/results.json'))
  recs = sorted(r['records'], key=lambda x: x['index'])
  assert len(recs) == {'heldout': 1000, 'humaneval': 164}[t] and r['sampler']['steps'] == 256, d
  assert arm == 'init' or f'step{step}_' in r['checkpoint'], d
  if m == 'duo':
    w, sam = float(s.split('-')[1]), r['sampler']
    assert sam['temperature'] == (1.0 if s[:2] == 'e1' else 1e-3), d
    assert (sam['last_step_evidence'] == w if s[:2] == 'e1' else
            sam['posterior_decode'] == (w != 0) and (w == 0 or sam['posterior_decode_weight'] == w)), d
  ok = 0
  for x in recs:
    try:
      ast.parse('def f():\n' + x['completion'])
      ok += 1
    except (SyntaxError, ValueError):
      pass
  # desa / gpu jobs: eval batch 16 = A6000, 8 = A5000; ch2263's jobs (batch 32) ran on an A100 or G3's B200
  tree = f'{d}/config_tree.txt'
  bs = re.search(r'eval_batch_size: (\d+)', open(tree).read()) if os.path.exists(tree) else None
  hw = 'ch2263 A100 / B200 (batch 32)' if '/ch2263/' in r['checkpoint'] else (
      {'16': 'A6000 (batch 16)', '8': 'A5000 (batch 8)'}.get(bs.group(1), f'batch {bs.group(1)}') if bs else 'unknown')
  return np.array([x['passed'] for x in recs], dtype=float), ok / len(recs), hw


def acc(m, data, arm, step, s, t):
  c = cell(m, data, arm, step, s, t)
  return None if c is None else c[0]


def mean_acc(m, data, arm, s, t, steps=STEPS):
  """Per-problem mean over the checkpoints, None if one is missing."""
  xs = [acc(m, data, arm, k, s, t) for k in steps]
  return None if any(x is None for x in xs) else np.mean(xs, 0)


se = lambda d: 100 * d.std(ddof=1) / np.sqrt(len(d))
pm = lambda a, b: '-' if a is None or b is None else f'{100 * (a - b).mean():+.1f} ({se(a - b):.1f})'
pct = lambda a: '-' if a is None else f'{100 * a.mean():.1f}'


def table(title, head, rows):
  print(f'\n### {title}\n\n| ' + ' | '.join(map(str, head)) + ' |\n|' + '---|' * len(head))
  for r in rows:
    print('| ' + ' | '.join(str(x) for x in r) + ' |')


for t in TESTS:
  for m, ss in SAMPLERS.items():
    for data in DATA:
      init = {s: acc(m, None, 'init', 0, s, t) for s in ss}
      mean = {(a, s): mean_acc(m, data, a, s, t) for a in ARMS for s in ss}
      tag = f'{m} {data} {t}, mean over 1k-6k'
      table(f'{tag}: pass@1 (%)', ['arm', *ss],
            [['init', *(pct(init[s]) for s in ss)]] + [[a, *(pct(mean[a, s]) for s in ss)] for a in ARMS])
      table(f'{tag}: minus ctrl (points; paired SE)', ['arm', *ss],
            [[a, *(pm(mean[a, s], mean['ctrl', s]) for s in ss)] for a in SC])
      table(f'{tag}: minus init (points; paired SE)', ['arm', *ss],
            [[a, *(pm(mean[a, s], init[s]) for s in ss)] for a in ARMS])

for t in TESTS:
  for m, ss in SAMPLERS.items():
    for data in DATA:
      table(f'{m} {data} {t}: pass@1 (%) by checkpoint', ['arm', 'step', *ss],
            [['init', 0, *(pct(acc(m, None, 'init', 0, s, t)) for s in ss)]]
            + [[a, k, *(pct(acc(m, data, a, k, s, t)) for s in ss)] for a in ARMS for k in STEPS])

for m, ss in SAMPLERS.items():
  for data in DATA:
    table(f'{m} {data} heldout: sc minus ctrl by checkpoint (points; paired SE)', ['arm', 'step', *ss],
          [[a, k, *(pm(acc(m, data, a, k, s, 'heldout'), acc(m, data, 'ctrl', k, s, 'heldout')) for s in ss)]
           for a in SC for k in STEPS])

for m, ss in [('duo', ['e1_w-0.0', 'e1_w-0.45', 'e2_w-0.0', 'e2_w-0.45']), ('sfm', SAMPLERS['sfm'])]:
  for data in DATA:
    parse = lambda a, k, s: '-' if (c := cell(m, data, a, k, s, 'heldout')) is None else f'{100 * c[1]:.1f}'
    table(f'{m} {data} heldout: completions that parse as Python (%)', ['arm', 'step', *ss],
          [['init', 0, *(parse('init', 0, s) for s in ss)]]
          + [[a, k, *(parse(a, k, s) for s in ss)] for a in ARMS for k in STEPS])

# the 6 sc runs averaged per problem, so that no best-of-many cell is picked
MAIN = {'duo': ['e1_w-0.0', 'e1_w-0.4', 'e1_w-0.45', 'e2_w-0.0', 'e2_w-0.4', 'e2_w-0.45'], 'sfm': SAMPLERS['sfm']}
for m, ss in MAIN.items():
  for data in DATA:
    pool = lambda k, s: np.mean([acc(m, data, a, k, s, 'heldout') for a in SC], 0)
    rows = [[k, name, *(f(k, s) for s in ss)] for k in STEPS for name, f in (
      ('ctrl - init', lambda k, s: pm(acc(m, data, 'ctrl', k, s, 'heldout'), acc(m, None, 'init', 0, s, 'heldout'))),
      ('sc - ctrl', lambda k, s: pm(pool(k, s), acc(m, data, 'ctrl', k, s, 'heldout'))),
      ('sc - init', lambda k, s: pm(pool(k, s), acc(m, None, 'init', 0, s, 'heldout'))),
      ('sc - init at its best sampler', lambda k, s: pm(pool(k, s), max(
        (acc(m, None, 'init', 0, x, 'heldout') for x in SAMPLERS[m]), key=np.mean))))]
    table(f'{m} {data} heldout: mean of the 6 sc runs (points; paired SE)', ['step', 'difference', *ss], rows)

# DUO sc - ctrl restricted to the (arm, checkpoint) pairs that ran on the same GPU type
rows = []
for data in DATA:
  for same in (True, False):
    row = [data, 'same' if same else 'different']
    for s in MAIN['duo']:
      pairs = [(cell('duo', data, a, k, s, 'heldout'), cell('duo', data, 'ctrl', k, s, 'heldout')) for a in SC for k in STEPS]
      d = [x[0] - y[0] for x, y in pairs if (x[2] == y[2]) == same]
      row.append(f'{100 * np.mean(d):+.1f} ({se(np.mean(d, 0)):.1f}), {len(d)} pairs' if d else '-')
    rows.append(row)
table('duo heldout: sc - ctrl by GPU match (points; paired SE)', ['data', 'GPU type', *MAIN['duo']], rows)

# hardware of every cell
missing, hw = [], collections.defaultdict(collections.Counter)
for m, ss in SAMPLERS.items():
  for data, a, k in [(None, 'init', 0)] + [(d, a, k) for d in DATA for a in ARMS for k in STEPS]:
    for s in ss:
      for t in TESTS:
        c = cell(m, data, a, k, s, t)
        if c is None:
          missing.append((m, data, a, k, s, t))
        else:
          hw[m, data or '', a, s[:2]][c[2]] += 1
table('Hardware (number of cells)', ['method', 'data', 'arm', 'eval', 'cells'],
      [[*key, ', '.join(f'{n} {h}' for h, n in sorted(c.items()))] for key, c in hw.items()])
table('Hardware of each DUO checkpoint', ['data', 'arm', *STEPS],
      [[d, a, *(' + '.join(sorted({c[2].split()[0] for s in SAMPLERS['duo'] for t in TESTS
                                   if (c := cell('duo', d, a, k, s, t))})) for k in STEPS)] for d in DATA for a in ARMS])
print('\nmissing:', len(missing), missing)
