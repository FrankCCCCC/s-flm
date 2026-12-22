#!/usr/bin/env python
"""plot_auroc.py -- paper figures of the AUROC along the sampler (user 2026-12-20). One figure per model (DUO, S-FLM,
E-FLM, RePlaid), one panel per fine-tune step (5k, 10k), four curves per panel: {standard training, self-correction
training (gamma 1)} x {sampler e1, sampler e2}, mean of seeds 1-3.

AUROC = P(a wrong empty cell has more entropy than a correct one), at every sampling step, from entropy.py's npz
(entropy.metrics). x = step / 180, the diffusion time from noise (0) to data (1). Terms as in the paper draft
writeups/icml_2027_self_corr_dlm: standard training (the `ctrl` arm), self-correction training (`sc`), samplers
e1 / e2.

  python plot_auroc.py      compute node; writes figures/auroc_diffusion_time_<model>.pdf and .png
Run from this directory.
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from entropy import EXP, SEEDS, STEPS, cell_name, metrics, npz

ALL, TOP1 = 'all tokens', 'top-1 token'   # what the sampler reads of the predicted token distribution
MODELS = {   # method -> name in the paper, what samplers e1 / e2 are
  'duo': ('DUO', ('temperature 1', r'temperature $10^{-3}$')),
  'sfm': ('S-FLM', (ALL, TOP1)),
  'eflm': ('E-FLM', (ALL, TOP1)),
  'replaid': ('RePlaid', (ALL, TOP1)),
}
ARMS = {   # arm -> name in the paper, colour of sampler e1 (solid) / of sampler e2 (dashed, drawn on top)
  'ctrl': ('Standard training', '#2a78d6', '#0d366b'),
  'sc': ('Self-correction training', '#eb6834', '#8a2f0c'),
}
FT_STEPS = (5000, 10000)
INK, SECONDARY, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'


def auroc(m, arm, e):
  """[STEPS] mean over the seeds of the AUROC at every sampling step."""
  cells = [np.load(npz(cell_name(m, arm, s), e)) for s in SEEDS]
  return np.mean([[metrics(d, k)['auroc'] for k in range(STEPS)] for d in cells], 0)


def figure(m):
  name, samplers = MODELS[m]
  plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.linewidth': 0.6})
  fig, axes = plt.subplots(1, 2, figsize=(6.75, 3.3), sharey=True)
  x = np.arange(STEPS) / STEPS
  for ax, step in zip(axes, FT_STEPS):
    ax.text(0.012, 0.507, 'chance', color=MUTED, fontsize=7, ha='left', va='bottom')   # the axis starts at 0.5
    for arm, (label, c1, c2) in ARMS.items():
      for i, (sampler, color, style) in enumerate(zip(samplers, (c1, c2), (dict(lw=2.2), dict(lw=1.1, dashes=(4, 2.2))))):
        ax.plot(x, auroc(m, arm, f'step-{step}_e{i + 1}'), color=color, solid_capstyle='round', zorder=3 + i,
                label=f'{label}, sampler e{i + 1} ({sampler})', **style)
    ax.set_title(f'After {step // 1000}k fine-tuning steps', fontsize=9, color=INK, pad=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0.5, 1)
    ax.set_xticks(np.linspace(0, 1, 6), ['0', '0.2', '0.4', '0.6', '0.8', '1'])
    ax.set_yticks(np.linspace(0.5, 1, 6))
    ax.grid(axis='y', color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color(AXIS)
    ax.tick_params(colors=SECONDARY, length=3, width=0.6)
    for xpos, ha, text, color in ((0, 'left', 'noise', SECONDARY), (0.5, 'center', 'Diffusion time', INK),
                                  (1, 'right', 'data', SECONDARY)):   # the axis label, with what its two ends are
      ax.annotate(text, (xpos, 0), xycoords='axes fraction', xytext=(0, -17), textcoords='offset points', ha=ha,
                  va='top', color=color)
  axes[0].set_ylabel('AUROC (higher is better)', color=INK)
  fig.suptitle(f'{name} on Sudoku hard: how well entropy separates wrong from correct cells', x=0.5, y=0.985,
               fontsize=10, fontweight='bold', color=INK)
  handles, labels = axes[0].get_legend_handles_labels()
  fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.925), ncol=2, frameon=False, fontsize=7.5,
             handlelength=2.8, columnspacing=1.6, labelcolor=INK)
  fig.subplots_adjust(left=0.085, right=0.985, top=0.71, bottom=0.14, wspace=0.09)
  os.makedirs(f'{EXP}/figures', exist_ok=True)
  for ext in ('pdf', 'png'):
    out = f'{EXP}/figures/auroc_diffusion_time_{m}.{ext}'
    fig.savefig(out, dpi=300)
    print(f'wrote {out}')
  plt.close(fig)


if __name__ == '__main__':
  for m in MODELS:
    figure(m)
