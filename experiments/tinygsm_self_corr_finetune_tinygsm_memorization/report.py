#!/usr/bin/env python
"""tinygsm_self_corr_finetune_tinygsm_memorization -- the memorization metrics (databench/tinygsm/mem_metrics.py) of
every evaluated cell, in % of the evaluation set, mean over the seeds with a result.

Scores each cell once (<cell folder>/memorization.json; gsm8k_test = the 180-step evaluations of the source
experiment), then writes metrics.csv (one line per cell) and the tables of RESULTS.md between the report markers.

Usage (CPU compute node: it loads the dictionary of the 11.7M training programs):  python report.py [--workers 16]
"""
import argparse
import csv
import json
import multiprocessing
import os
import statistics
import sys

import datasets

from sweep import EXP, HARD_SUBSET, REPO, SAMPLING_STEPS, SETS, SRC, in_paper, jobs, result, sets, source

sys.path.insert(0, REPO)
from databench.tinygsm import loader  # noqa: E402
from databench.tinygsm.dict_builder import ProgramDictionary  # noqa: E402
from databench.tinygsm.mem_metrics import METRICS, memorization_metrics  # noqa: E402

RESULTS = f'{EXP}/RESULTS.md'
BEGIN, END = '<!-- report:begin -->', '<!-- report:end -->'
EVALUATION_SETS = {   # set: (title, its metrics; GSM8K labels are not programs: no label metrics)
  'tinygsm_train': ('`tinygsm_train`: 2,000 TinyGSM training problems outside both hard subsets', METRICS),
  'hard_subset': ("`hard_subset`: 2,000 problems of the model's own hard subset", METRICS),
  'gsm8k_test': ('`gsm8k_test`: the GSM8K test set (1,319 problems)', METRICS[2:])}
TITLE = {'duo': 'DUO', 'sfm': 'S-FLM', 'mdlm': 'MDLM', 'ar': 'AR'}
DICTIONARY, PROBLEMS = {}, {}   # by evaluation-set folder; loaded once, before the worker processes start


def cells():
  """every (run, method, step, sampler, evaluation set)"""
  return [(*job, evaluation_set) for job in jobs() for evaluation_set in (*sets(job[1], job[2]), 'gsm8k_test')]


def samples_file(cell):
  """results.json with the cell's sampled answers"""
  run, method, step, sampler, evaluation_set = cell
  if evaluation_set != 'gsm8k_test':
    return result(run, step, evaluation_set, sampler)
  return f'{SRC}/{run}/eval/c-{step}/{sampler}{"" if method == "ar" else f"_n-{SAMPLING_STEPS}"}/results.json'


def metrics_file(cell):
  run, _, step, sampler, evaluation_set = cell
  return os.path.join(os.path.dirname(result(run, step, evaluation_set, sampler)), 'memorization.json')


def score(cell):
  """Write the metrics of a cell: its label dictionary is its own evaluation set's, its copy dictionary the whole
  train split's (setup.md)."""
  _, method, step, _, evaluation_set = cell
  with open(samples_file(cell)) as f:
    records = json.load(f)['records']
  if evaluation_set == 'gsm8k_test':
    metrics = memorization_metrics(records, [None] * len(records), None, DICTIONARY['tinygsm_train'])
  else:
    folder = sets(method, step)[evaluation_set]
    assert [record['prompt'] for record in records] == PROBLEMS[folder]['prompt'], samples_file(cell)
    metrics = memorization_metrics(records, PROBLEMS[folder]['train_index'], DICTIONARY[folder],
                                   DICTIONARY['tinygsm_train'])
  os.makedirs(os.path.dirname(metrics_file(cell)), exist_ok=True)
  with open(metrics_file(cell), 'w') as f:
    json.dump(metrics, f)


def config_of(run):
  """(the run without its seed, its label)"""
  if run.endswith('_init'):
    return run, 'Pre-trained'
  config = run.rsplit('_s-', 1)[0]
  data = 'Full data' if '_d-all_' in config else 'Hard subset'
  if config.endswith('ctrl'):
    return config, f'SFT, {data}'
  gamma, tau = config.split('_g-')[1].split('_t-')
  return config, f'SC, {data}, gamma {gamma}, tau {tau}'


def configurations(method):
  """[((config, label), step)] of a method: the release, then each fine-tuning configuration at its checkpoint steps"""
  configs = dict.fromkeys(config_of(run) for run, (m, *_) in source.runs().items() if m == method)
  return [(config_of(f'm-{method}_init'), 0)] + [(config, step) for config in configs for step in source.CKPTS]


def table(rows, samplers, evaluation_set, mean):
  """One line per (config, step) of `rows`; per sampler, the metrics of the evaluation set and the seeds behind them."""
  metrics = EVALUATION_SETS[evaluation_set][1]
  head = '| configuration | step |' + ''.join(
    f' {sampler.split("_")[0]} {metric} |' for sampler in samplers for metric in metrics)
  lines = [head + ' seeds |', '|---|---:|' + '---:|' * (len(samplers) * len(metrics) + 1)]
  for (config, label), step in rows:
    found = [mean.get((config, step, sampler, evaluation_set)) for sampler in samplers]
    if any(found):
      values = [f'{100 * m[metric]:.1f}' if m else '' for m in found for metric in metrics]
      seeds = ' / '.join(str(m['seeds']) if m else '0' for m in found)
      lines.append(f'| {label} | {step // 1000}k | ' + ' | '.join(values) + f' | {seeds} |')
  return lines if len(lines) > 2 else []


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--workers', type=int, default=16)
  args = parser.parse_args()
  todo = [cell for cell in cells() if os.path.exists(samples_file(cell)) and not os.path.exists(metrics_file(cell))]
  if todo:
    for folder in ('tinygsm_train', *HARD_SUBSET.values()):
      DICTIONARY[folder] = ProgramDictionary(f'{SETS}/dict/{folder}_dict')
      PROBLEMS[folder] = datasets.load_from_disk(loader.evaluation_set_path(f'{SETS}/{folder}'))[:]
    with multiprocessing.Pool(args.workers) as pool:
      for done, _ in enumerate(pool.imap_unordered(score, todo, chunksize=4), 1):
        if done % 500 == 0 or done == len(todo):
          print(f'scored {done} of {len(todo)} cells', flush=True)

  by_config = {}   # (config, step, sampler, evaluation set) -> the metrics of its seeds
  with open(f'{EXP}/metrics.csv', 'w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['run', 'method', 'step', 'sampler', 'evaluation_set', *METRICS])
    for cell in cells():
      if os.path.exists(metrics_file(cell)):
        with open(metrics_file(cell)) as g:
          metrics = json.load(g)
        run, method, step, sampler, evaluation_set = cell
        writer.writerow([run, method, step, sampler, evaluation_set, *(metrics[m] for m in METRICS)])
        by_config.setdefault((config_of(run)[0], step, sampler, evaluation_set), []).append(metrics)
  mean = {key: {'seeds': len(seeds), **{m: statistics.mean(s[m] for s in seeds) for m in METRICS}}
          for key, seeds in by_config.items()}

  text = [f'Scored cells: {sum(len(s) for s in by_config.values())} of {len(cells())}. Every number is a % of the '
          'evaluation set, the mean over the seeds with a result (column seeds: how many, per sampler; the '
          'pre-trained checkpoint has one evaluation). The metrics of a sampler sum to 100.', '',
          "## The paper's arms", '']
  for paper in (True, False):
    if not paper:
      text += ['## All arms', '']
    for evaluation_set, (title, _) in EVALUATION_SETS.items():
      tables = []
      for method, (_, _, samplers) in source.METHODS.items():
        keep = [row for row in configurations(method)
                if not paper or in_paper((f'{row[0][0]}_s-1', method, row[1], 'w-0.0'))]
        groups = ([[f'e1_w-{w}', f'e2_w-{w}'] for w in source.W if not paper or in_paper(('', 'duo', 0, f'w-{w}'))]
                  if method == 'duo' else [list(samplers)])
        for group in groups:
          lines = table(keep, group, evaluation_set, mean)
          if lines:
            w = f', w = {group[0].split("w-")[1]}' if method == 'duo' else ''
            tables += [f'{TITLE[method]}{w}:', '', *lines, '']
      if tables:
        text += [f'### {title}', '', *tables]
  block = f'{BEGIN}\n' + '\n'.join(text) + f'\n{END}'
  old = open(RESULTS).read() if os.path.exists(RESULTS) else f'# Results\n\nSetup: EXPERIMENT.md.\n\n{BEGIN}\n{END}\n'
  head, rest = old.split(BEGIN)
  with open(RESULTS, 'w') as f:
    f.write(head + block + rest.split(END)[1])
  print(f'{RESULTS}: {sum(len(s) for s in by_config.values())} cells')


if __name__ == '__main__':
  main()
