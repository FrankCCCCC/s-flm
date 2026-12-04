#!/usr/bin/env python
"""baselines_sched_self_corr_finetune_tinygsm -- GSM8K accuracy tables (desa copies; run sweep.py --migrate first).
d-all ctrl and tau 1 come from baselines_self_corr_pretrain_tinygsm, step 0 (the release) from its init evals.
Rewrites the block between the report markers of RESULTS.md.

Usage:  python report.py
"""
import json
import os

from desa import ADA, CTX, LV
from sweep import GAMMAS, K, METHODS, NAME, OUT_DESA, PREV, SAMPLING, STEPS, TAUS, tag

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'RESULTS.md')
LABEL = {'duo': 'DUO', 'sfm': 'S-FLM'}
COLS = (5000,) + STEPS   # training steps of the tables; 5k: only desa.RETRAIN's runs (Dec 1)


def rows(m):
  """[(row label, {step: results dir prefix up to `step<N>_`})]"""
  init = {0: f'{PREV}/m-{m}_init/eval/step0_'}
  out = [('all ctrl', {**init, **{s: f'{PREV}/m-{m}_arm-ctrl/eval/step{s}_' for s in COLS}})]
  for g in GAMMAS:
    for t in TAUS:
      run = f'{PREV}/m-{m}_arm-{"sc" if g == 1 else f"sc-g{g}"}' if t == 1 else f'{OUT_DESA}/d-all_m-{m}_a-sc-g{g}-t{t}'
      out.append((f'all g{g} t{t}', {**init, **{s: f'{run}/eval/step{s}_' for s in COLS}}))
  for arm in ['ctrl'] + [f'sc-g{g}-t{t}' for g in GAMMAS for t in TAUS]:
    run = f'{OUT_DESA}/d-hard_m-{m}_a-{arm}'
    out.append((f'hard {arm.replace("sc-", "").replace("-", " ")}', {**init, **{s: f'{run}/eval/step{s}_' for s in COLS}}))
  for run, (rm, _, _) in ADA.items():   # added Nov 28: algo.loss_type=ada_ce; Dec 1: the NELBO on the adaptive schedule
    if rm == m:
      kind, arm = run.split('_a-')[1].split('-sc-')
      label = {'adace': 'ada_ce', 'adaelbo': 'NELBO adaptive'}[kind]
      out.append((f'hard {label} {arm.replace("-", " ")}', {**init, **{s: f'{OUT_DESA}/{run}/eval/step{s}_' for s in COLS}}))
  # added Dec 2: the NELBO with the least-variance time density (LV); the self-correction target only as context (CTX)
  for run, (rm, _, _) in {**LV, **CTX}.items():
    if rm == m:
      arm = run.split('_a-sc-')[1].replace('-mv', ' min-var').replace('-orow', ' own-time origin')
      arm = arm.replace('-ctx', ' context').replace('-', ' ')
      out.append((f'hard {arm}', {**init, **{s: f'{OUT_DESA}/{run}/eval/step{s}_' for s in COLS}}))
  return out


def acc(prefix, name):
  p = f'{prefix}{name}/results.json'
  if not os.path.exists(p):
    return ''
  with open(p) as f:
    return f'{100 * json.load(f)["accuracy"]:.1f}'


def main():
  text = [f'GSM8K test accuracy (%, 1319 problems, one sample each). Rows: data (all / hard = pass@{K} = 0 of the '
          f'pool) and arm (g = gamma, t = tau); all ctrl and t 1.0 = baselines_self_corr_pretrain_tinygsm.']
  for m in METHODS:
    hard = f'{OUT_DESA}/hard_k{K}/{m}/hard.json'
    if os.path.exists(hard):
      with open(hard) as f:
        h = json.load(f)
      text.append(f'\n{LABEL[m]} hard set: {len(h["train_index"])} of {h["pool_problems"]} pool problems '
                  f'({100 * len(h["train_index"]) / h["pool_problems"]:.1f} %) have pass@{K} = 0.')
  for i in (1, 2):
    for m in METHODS:
      text += [f'\n### {LABEL[m]} e{i}, 180 sampling steps, by training step\n',
               '| data, arm | 0k | ' + ' | '.join(f'{s // 1000}k' for s in COLS) + ' |',
               '|---|' + '---:|' * (1 + len(COLS))]
      text += [f'| {label} | ' + ' | '.join(acc(d[s], tag(i, 180)) for s in (0,) + COLS) + ' |'
               for label, d in rows(m)]
  for i in (1, 2):   # added Dec 2: sampler.posterior_decode (desa.POSTERIOR); the rows that have such an eval
    text += [f'\n### DUO e{i}p, 180 sampling steps, by training step\n',
             f'e{i} with the posterior decode: the temperature and the greedy last step act on the posterior of x_0, '
             'x_theta(k) q(x_t | k), not on x_theta.\n',
             '| data, arm | ' + ' | '.join(f'{s // 1000}k' for s in COLS) + ' |', '|---|' + '---:|' * len(COLS)]
    text += [f'| {label} | ' + ' | '.join(acc(d[s], tag(i, 180) + 'p') for s in COLS) + ' |'
             for label, d in rows('duo') if any(acc(d[s], tag(i, 180) + 'p') for s in COLS)]
  for i in (1, 2):
    for m in METHODS:
      text += [f'\n### {LABEL[m]} e{i}, 30k checkpoint, by sampling steps\n',
               '| data, arm | ' + ' | '.join(str(n) for n in sorted(SAMPLING)) + ' |',
               '|---|' + '---:|' * len(SAMPLING)]
      text += [f'| {label} | ' + ' | '.join(acc(d[STEPS[-1]], tag(i, n)) for n in sorted(SAMPLING)) + ' |'
               for label, d in rows(m)]
  table = '\n'.join(text)
  old = open(RESULTS).read() if os.path.exists(RESULTS) else f'# {NAME}: results\n'
  begin, end = '<!-- report:begin -->', '<!-- report:end -->'
  if begin in old:
    new = old[:old.index(begin)] + f'{begin}\n{table}\n{end}' + old[old.index(end) + len(end):]
  else:
    new = old + f'\n{begin}\n{table}\n{end}\n'
  with open(RESULTS, 'w') as f:
    f.write(new)
  print(table)


if __name__ == '__main__':
  main()
