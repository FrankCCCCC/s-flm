#!/usr/bin/env python
"""Board accuracy (%) of the baselines_self_corr_finetune_sudoku cells (sweep.py) per seed at fine-tune steps 0 (the
pretrain experiment's ctrl at 20k, the shared init), 5k and 10k, and each arm's mean over seeds with the per-seed gain
of sc over ctrl at the same step; then the Psi-sampler evals (sweep.py --stage psi: e3 / e4 = e1 / e2 + Psi) and the
four models side by side. Rewrites the marker blocks of RESULTS.md.

Usage: python report.py
"""
import json
import os
import statistics

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
OUT = '/share/desa/nfs02/sc3379/sfm_home/outputs/baselines_self_corr_finetune_sudoku'
BASE = '/share/desa/nfs02/sc3379/sfm_home/outputs/baselines_self_corr_pretrain_sudoku'
RESULTS = f'{REPO}/experiments/baselines_self_corr_finetune_sudoku/RESULTS.md'
METHODS = ['duo', 'sfm', 'eflm', 'replaid']
ARMS = ['ctrl', 'sc', 'sc-g0.9', 'sc-g0.5']
LRS = ['3e-4']
STEPS = [0, 5000, 10000]
SEEDS = '123'
SAMPLING = (4, 8, 16, 32, 64, 128, 180)   # few-step evals (sweep.py --stage few) + the main 180
PSI = ['k0.99', 'k0.95', 'k0.9', 'k0.8', 'eta0.05']   # Psi settings (sweep.py PSI, PSI_DUO): eval-dir suffixes


def few_table(path_of, arms):
  """Mean board accuracy over the seeds with a result (n of them when not all 3), per sampling-step count."""
  lines = ['| method | arm | eval | ' + ' | '.join(map(str, SAMPLING)) + ' |', '|---|---|---|' + '---:|' * len(SAMPLING)]
  for method in METHODS:
    for e in ('e1', 'e2'):
      for arm in arms:
        cells = []
        for n in SAMPLING:
          paths = [p for s in '123' if os.path.exists(p := path_of(method, arm, s, e if n == 180 else f'{e}_s{n}'))]
          vals = [100.0 * json.load(open(p))['accuracy'] for p in paths]
          cells.append('' if not vals else f'{statistics.mean(vals):.1f}' + f' (n={len(vals)})' * (len(vals) < 3))
        if any(cells[:-1]):
          lines.append(f'| {method} | {arm} | {e} | ' + ' | '.join(cells) + ' |')
  return '\n'.join(lines)


def accs(method, arm, step, i, n=180, psi=''):
  """Board accuracy (%) of each seed that has the eval: sampler i (1 / 2), n sampling steps, Psi setting `psi`."""
  e = (f'e{i + 2}_{psi}' if psi else f'e{i}') + ('' if n == 180 else f'_s{n}')
  paths = [f'{OUT}/m-{method}_arm-{arm}_lr-3e-4_s-{s}/eval/step-{step}_{e}/results.json' for s in SEEDS]
  return [100.0 * json.load(open(p))['accuracy'] for p in paths if os.path.exists(p)]


def mean(vals, std=False):
  if not vals:
    return ''
  return (f'{statistics.mean(vals):.1f}' + (f' ± {statistics.stdev(vals):.1f}' if std and len(vals) > 1 else '')
          + f' (n={len(vals)})' * (len(vals) < len(SEEDS)))


def psi_table(step):
  """Mean board accuracy over seeds per sampling-step count: each sampler without Psi (kappa 1) and at each setting."""
  lines = ['| method | arm | eval | kappa_t | ' + ' | '.join(map(str, SAMPLING)) + ' |',
           '|---|---|---|---|' + '---:|' * len(SAMPLING)]
  for method in METHODS:
    for i in (1, 2):
      for arm in ARMS:
        for psi in [''] + PSI:
          cells = [mean(accs(method, arm, step, i, n, psi)) for n in SAMPLING]
          if any(cells):
            lines.append(f'| {method} | {arm} | e{i + 2 if psi else i} | {psi or "1 (no Psi)"} | ' + ' | '.join(cells) + ' |')
  return '\n'.join(lines)


def models_table(step):
  """The four models side by side at 180 sampling steps, mean ± std over seeds: each sampler without Psi and at its
  best Psi setting (by the mean over seeds, on the same boards)."""
  lines = ['| arm | eval | ' + ' | '.join(METHODS) + ' |', '|---|---|' + '---:|' * len(METHODS)]
  for arm in ARMS:
    for i in (1, 2):
      plain, best = [], []
      for method in METHODS:
        plain.append(mean(accs(method, arm, step, i), std=True))
        full = {psi: v for psi in PSI if len(v := accs(method, arm, step, i, psi=psi)) == len(SEEDS)}
        top = max(full, key=lambda psi: statistics.mean(full[psi]), default=None)
        best.append(f'{mean(full[top], std=True)} ({top})' if top else '')
      lines.append(f'| {arm} | e{i} | ' + ' | '.join(plain) + ' |')
      if any(best):
        lines.append(f'| {arm} | e{i + 2}, best kappa_t | ' + ' | '.join(best) + ' |')
  return '\n'.join(lines)


def write_block(text, name, title, table):
  begin, end = f'<!-- {name}:begin -->', f'<!-- {name}:end -->'
  if begin in text:
    return text[:text.index(begin)] + f'{begin}\n{table}\n{end}' + text[text.index(end) + len(end):]
  return text + f'\n## {title}\n\n{begin}\n{table}\n{end}\n'


def acc(method, arm, lr, seed, step, e):
  path = (f'{BASE}/m-{method}_arm-ctrl_s-{seed}/eval/{e}/results.json' if step == 0 else
          f'{OUT}/m-{method}_arm-{arm}_lr-{lr}_s-{seed}/eval/step-{step}_{e}/results.json')
  if not os.path.exists(path):
    return None
  with open(path) as f:
    return 100.0 * json.load(f)['accuracy']


def main():
  lines = ['| method | arm | LR | eval | step | seed 1 | seed 2 | seed 3 | mean | std | arm − ctrl, per seed | arm − ctrl, mean |',
           '|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|']
  for method in METHODS:
    for lr in LRS:
      for e in ('e1', 'e2'):
        for arm in ARMS:
          for step in STEPS:
            vals = {s: acc(method, arm, lr, s, step, e) for s in SEEDS}
            have = [v for v in vals.values() if v is not None]
            if not have or (step == 0 and arm != 'ctrl'):
              continue
            gains = {}
            if arm != 'ctrl':
              gains = {s: vals[s] - c for s in SEEDS
                       if vals[s] is not None and (c := acc(method, 'ctrl', lr, s, step, e)) is not None}
            row = ' | '.join('' if vals[s] is None else f'{vals[s]:.1f}' for s in SEEDS)
            std = f'{statistics.stdev(have):.1f}' if len(have) > 1 else ''
            label = 'init' if step == 0 else arm
            lines.append(f'| {method} | {label} | {lr} | {e} | {step // 1000}k | {row} | {statistics.mean(have):.1f} | '
                         f'{std} | {" / ".join(f"{s}: {g:+.1f}" for s, g in gains.items())} | '
                         f'{f"{statistics.mean(gains.values()):+.1f}" if gains else ""} |')

  table = '\n'.join(lines)
  text = open(RESULTS).read() if os.path.exists(RESULTS) else '# Results\n'
  text = write_block(text, 'report', 'Board accuracy (%, 2000 hard validation boards)', table)
  few = ''
  for step, name in ((10000, 'few'), (5000, 'few5k')):
    t = few_table(lambda m, a, s, e: f'{OUT}/m-{m}_arm-{a}_lr-3e-4_s-{s}/eval/step-{step}_{e}/results.json', ARMS)
    text = write_block(text, name, f'Board accuracy at fine-tune step {step // 1000}k by sampling steps (%, mean over seeds)', t)
    few += f'step {step}\n{t}\n'
  for step, tag in ((10000, ''), (5000, '5k')):
    text = write_block(text, f'models{tag}', f'The four models at fine-tune step {step // 1000}k, 180 sampling steps '
                       '(board accuracy %, mean ± std over seeds)', models_table(step))
    text = write_block(text, f'psi{tag}', f'Psi-sampler at fine-tune step {step // 1000}k by sampling steps '
                       '(board accuracy %, mean over seeds)', psi_table(step))
  with open(RESULTS, 'w') as f:
    f.write(text)
  print(table)
  print(few)


if __name__ == '__main__':
  main()
