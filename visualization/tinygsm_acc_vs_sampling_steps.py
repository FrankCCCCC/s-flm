#!/usr/bin/env python
"""Figures of experiments/tinygsm_self_corr_finetune_tinygsm_sampling_steps: GSM8K test accuracy against the number
of sampling steps, one figure per (model, sampler) -- DUO / S-FLM x e1 / e2 -- one line per configuration of the
experiment's sweep.CONFIGS: the mean over the 3 fine-tuning seeds, band = min-max over the seeds (the pre-trained
checkpoint: one evaluation). Each configuration keeps its color in every figure. Prints the numbers as markdown
tables (RESULTS.md).

Usage (sfm env, a compute node, repo root):  python visualization/tinygsm_acc_vs_sampling_steps.py
  ->  experiments/tinygsm_self_corr_finetune_tinygsm_sampling_steps/figs/<model>_<sampler>.{pdf,png}
"""
import os
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'experiments',
                                'tinygsm_self_corr_finetune_tinygsm_sampling_steps'))
from sweep import CONFIGS, EXP, SAMPLING_STEPS, result   # noqa: E402

MODELS = {'duo': 'DUO', 'sfm': 'S-FLM'}
ROLES = {   # legend label, color (dataviz reference palette: neutral ink + categorical slots 1-3), marker, line style
  'init': ('Pre-trained', '#52514e', 'o', (0, (4, 2))),
  'sft_full': ('SFT, Full data', '#eb6834', 's', '-'),
  'sft_hard': ('SFT, Hard subset', '#1baf7a', '^', '-'),
  'sc_hard': ('SC, Hard subset', '#2a78d6', 'D', '-'),
}
W = {('duo', 'sc_hard'): r' ($w = 0.5$)'}   # posterior decoding weight where it is not 0
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 10.5, 'axes.labelsize': 10, 'xtick.labelsize': 9.5,
                     'ytick.labelsize': 9.5, 'legend.fontsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
# figsize 4.2 x 3.1 in: at ICML column width (3.25 in) the text prints at ~7-8 pt


def curve(m, role, e):
  """[(sampling steps, [accuracy in % of each run])] of a configuration"""
  runs, step, samplers = CONFIGS[(m, role)]
  out = []
  for n in SAMPLING_STEPS:
    acc = [100 * r['accuracy'] for run in runs if (r := result(run, step, samplers[e], n))]
    if len(acc) < len(runs):
      print(f'  {m} {role} {e} n={n}: {len(acc)} of {len(runs)} runs')
    if acc:
      out.append((n, acc))
  return out


def plot(m, e):
  fig, ax = plt.subplots(figsize=(4.2, 3.1))
  top = 0
  for role, (label, color, marker, ls) in ROLES.items():
    pts = curve(m, role, e)
    if not pts:
      continue
    xs = [n for n, _ in pts]
    if any(len(a) > 1 for _, a in pts):
      ax.fill_between(xs, [min(a) for _, a in pts], [max(a) for _, a in pts], color=color, alpha=0.15, lw=0)
    ax.plot(xs, [statistics.mean(a) for _, a in pts], ls=ls, color=color, lw=1.8, marker=marker, ms=5,
            mec='white', mew=0.8, label=label + W.get((m, role), ''))
    top = max(top, max(max(a) for _, a in pts))
  ax.set_xscale('log', base=2)
  ax.set_xticks(SAMPLING_STEPS, [str(n) for n in SAMPLING_STEPS])
  ax.minorticks_off()
  for t in ax.get_xticklabels():   # 128 and 180 are close on a log axis: their labels go apart
    t.set_ha({'128': 'right', '180': 'left'}.get(t.get_text(), 'center'))
  ax.set_xlim(SAMPLING_STEPS[0] / 1.25, SAMPLING_STEPS[-1] * 1.25)
  ax.set_ylim(0, top * 1.08)
  ax.yaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
  ax.set_xlabel('Sampling Steps')
  ax.set_ylabel('GSM8K Test Accuracy (%)')
  ax.set_title(f'{MODELS[m]} {e} GSM8K Test Acc v.s. Sampling Steps')
  ax.grid(True, axis='y', color='#e1e0d9', lw=0.6)
  ax.set_axisbelow(True)
  for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
  for s in ('left', 'bottom'):
    ax.spines[s].set_color('#898781')
  ax.tick_params(colors='#52514e', labelcolor='#0b0b0b')
  ax.legend(loc='lower right', frameon=True, framealpha=0.9, edgecolor='#e1e0d9', fancybox=False, fontsize=8.5,
            labelspacing=0.3, borderpad=0.35, handlelength=1.8, borderaxespad=0.3)
  fig.tight_layout(pad=0.3)
  os.makedirs(f'{EXP}/figs', exist_ok=True)
  for ext in ('pdf', 'png'):
    fig.savefig(f'{EXP}/figs/{m}_{e}.{ext}', dpi=300)
  plt.close(fig)


def table(m, e):
  """markdown table: mean +- std over the runs (the pre-trained checkpoint: one evaluation)"""
  rows = [f'{MODELS[m]}, sampler {e}:\n', '| configuration | ' + ' | '.join(map(str, SAMPLING_STEPS)) + ' |',
          '|---|' + '---:|' * len(SAMPLING_STEPS)]
  for role, (label, *_) in ROLES.items():
    v = dict(curve(m, role, e))
    rows.append(f'| {label}{W.get((m, role), "").replace("$", "")} | ' + ' | '.join(
      '' if n not in v else f'{statistics.mean(v[n]):.1f}' + (f' +- {statistics.stdev(v[n]):.1f}' if len(v[n]) > 1
                                                             else '') for n in SAMPLING_STEPS) + ' |')
  return '\n'.join(rows) + '\n'


def main():
  for m in MODELS:
    for e in ('e1', 'e2'):
      plot(m, e)
      print(table(m, e))


if __name__ == '__main__':
  main()
