#!/usr/bin/env python
"""entropy.py -- setup.md, second question: along the sampler, is the model less sure of the empty cells it gets
wrong than of those it gets right, and does self-correction fine-tuning (gamma 1, arm `sc`) widen that gap against
`ctrl`, i.e. make its confident errors less confident?

One task = one cell x one stored 180-step eval (<cell>/eval/<eval>): the cell is loaded with that eval's config and
sampler (visualization/sudoku_eval_cell.load_eval, EMA) and the sampler is run on the 2000 validation boards with
the stored evals' seed (1) and batch (64), as viz.py's accuracy figures. At every step the model's own distribution
over the 12 tokens at every empty cell is read off the step's forward pass: the softmax of the backbone's logits at
temperature 1 (e2's temperature 1e-3 / top-1 velocity act in the sampler only, and leave the argmax unchanged). Its
argmax is right or wrong against the solution; per step and class the script stores the count, the summed entropy
(nats, at most ln 12 = 2.48), an entropy histogram and a top-probability histogram (count + summed top probability
per bin, for the calibration error).

RePlaid (user 2026-12-20): its logits are a residual on the output prior, so its distribution is x_theta =
softmax(logits + prior), the output of its forward pass (what its sampler averages the embeddings over and reads
out); the rest is unchanged. The npz of DUO, S-FLM and E-FLM are those of 2026-12-09, copied from the s-flm
checkout's entropy/ (same cells and checkpoints).

t = step / 180 = the normalized diffusion time with 0 = noise (the first step; viz.py's figures call it x); the
sampler's time grid is uniform, so the samplers' own time is 1 - t (DUO, S-FLM, E-FLM all run it 1 -> 0 here;
RePlaid's 180 evaluations include t = 0, so its own time is 1 - step / 179).

  python entropy.py CELL EVAL     compute node; writes entropy/<cell>_<eval>.npz
  python entropy.py --tasks       one line `<npz>\t<command>` per missing npz, for
                                  ../baselines_self_corr_pretrain_sudoku/viz_pool.sh
  python entropy.py --submit      the missing npz on sweep.py's GPUs (one job per eval), then --report on a CPU node
  python entropy.py --report      tables (means over seeds 1-3) -> RESULTS.md between the entropy markers, and
                                  figures/entropy_step-<N>.png
Run from this directory.
"""
import argparse
import math
import os
import re
import sys

import numpy as np

from sweep import OUT, PROJECT, REPO

EXP = f'{REPO}/experiments/{PROJECT}'
DIR = f'{EXP}/entropy'
METHODS = ('duo', 'sfm', 'eflm', 'replaid')
ARMS = ('ctrl', 'sc')   # sc = gamma 1
SEEDS = (1, 2, 3)
EVALS = ('step-10000_e1', 'step-10000_e2', 'step-5000_e1', 'step-5000_e2')
STEPS, NB_H, NB_P = 180, 100, 20
H_MAX = math.log(12)
X = (0.0, 0.2, 0.4, 0.6, 0.8)   # the user's timesteps
HIGH = 0.9   # a "high-confidence" prediction: top probability >= HIGH


def npz(cell, e):
  return f'{DIR}/{cell}_{e}.npz'


def collect(cell, e, seed=1, batch=64):
  import torch
  os.chdir(REPO)
  sys.path[:0] = [REPO, f'{REPO}/visualization']
  from sudoku_eval_cell import load_eval
  import dataloader

  cfg, tokenizer, model = load_eval(f'{OUT}/{cell}/eval/{e}')
  # the softmax of the backbone's logits is the model's distribution only without these output corrections
  assert not cfg.algo.get('posterior_model_param_weight', 0) and cfg.algo.get('forward_type', 'naive') == 'naive'
  logits = {}
  if cfg.algo.name == 'replaid':   # the logits are a residual on the output prior: keep forward()'s log x_theta
    process = model._process_model_output

    def keep(**kw):
      logits['z'] = process(**kw)
      return logits['z']
    model._process_model_output = keep
  else:
    model.backbone.register_forward_hook(lambda mod, inp, out: logits.__setitem__('z', out))
  data = dataloader.get_dataset(cfg, tokenizer, mode='valid')
  P = tokenizer.prompt_len
  offs = torch.tensor([r * 10 + c for r in range(9) for c in range(9)], device='cuda')   # the 81 cells
  n = torch.zeros(STEPS, 2, dtype=torch.float64, device='cuda')    # [step, wrong / right]
  hsum = torch.zeros_like(n)
  hhist = torch.zeros(STEPS, 2, NB_H, dtype=torch.float64, device='cuda')
  phist = torch.zeros(STEPS, 2, NB_P, dtype=torch.float64, device='cuda')
  psum = torch.zeros_like(phist)
  dec_cells = dec_boards = n_empty = 0
  torch.manual_seed(seed)
  with torch.no_grad():
    for start in range(0, len(data), batch):
      xb = torch.as_tensor(data.select(range(start, min(len(data), start + batch)))['input_ids']).cuda()
      B = len(xb)
      sol, emp = xb[:, P + offs], xb[:, 1 + offs] == tokenizer.empty_token_id
      state = model.sampler.init_state(model, B, num_steps=STEPS, prefix_tokens=xb[:, :P],
                                       prefix_lengths=torch.full((B,), P, device='cuda'))
      k = 0
      while not state.done:
        state = model.sampler.step(model, state)
        lp = logits['z'][:, P + offs].float().log_softmax(-1)[emp]   # [empty cells, V]
        p = lp.exp()
        h = torch.special.entr(p).sum(-1)
        pmax, arg = p.max(-1)
        ok = (arg == sol[emp]).long()
        ih = (h / H_MAX * NB_H).long().clamp(0, NB_H - 1)
        ip = (pmax * NB_P).long().clamp(0, NB_P - 1)
        n[k] += torch.bincount(ok, minlength=2)
        hsum[k] += torch.bincount(ok, weights=h.double(), minlength=2)
        hhist[k] += torch.bincount(ok * NB_H + ih, minlength=2 * NB_H).view(2, NB_H)
        phist[k] += torch.bincount(ok * NB_P + ip, minlength=2 * NB_P).view(2, NB_P)
        psum[k] += torch.bincount(ok * NB_P + ip, weights=pmax.double(), minlength=2 * NB_P).view(2, NB_P)
        k += 1
      assert k == STEPS, k
      right = state.xt[:, P + offs] == sol   # the decoded output
      dec_cells += right[emp].sum().item()
      dec_boards += right.all(1).sum().item()
      n_empty += emp.sum().item()
      print(f'  {start + B}/{len(data)} boards, decoded board acc so far {dec_boards / (start + B):.3f}', flush=True)
  os.makedirs(DIR, exist_ok=True)
  out = npz(cell, e)
  np.savez(out[:-4] + '.tmp.npz', n=n.cpu().numpy(), hsum=hsum.cpu().numpy(), hhist=hhist.cpu().numpy(),
           phist=phist.cpu().numpy(), psum=psum.cpu().numpy(), decoded_empty_acc=dec_cells / n_empty,
           decoded_board_acc=dec_boards / len(data))
  os.replace(out[:-4] + '.tmp.npz', out)
  print(f'wrote {out}: decoded empty-cell acc {dec_cells / n_empty:.4f}, board acc {dec_boards / len(data):.4f}')


def cell_name(m, arm, s):
  return f'm-{m}_arm-{arm}_lr-3e-4_s-{s}'


def tasks():
  for e in EVALS:
    for m in METHODS:
      for arm in ARMS:
        for s in SEEDS:
          c = cell_name(m, arm, s)
          if not os.path.exists(npz(c, e)):
            print(f'{npz(c, e)}\tcd {EXP} && python entropy.py {c} {e}')


def submit():
  from simple_slurm import Slurm
  from sweep import LOGS, SBATCH, SFM_HOME, header
  ids = []
  for e in EVALS:
    cells = [c for c in (cell_name(m, a, s) for m in METHODS for a in ARMS for s in SEEDS)
             if not os.path.exists(npz(c, e))]
    if cells:   # a requeued job skips the npz it wrote
      text = header(f'entropy {e}') + f'cd {EXP}\n' + ''.join(
        f'[ -f {npz(c, e)} ] || python entropy.py {c} {e}\n' for c in cells)
      ids.append(Slurm(job_name=f'{PROJECT}_entropy_{e}', time='2:00:00', output=f'{LOGS}/entropy_{e}_%j.log',
                       **SBATCH).sbatch(text))
      print(f'  submitted entropy {e}, {len(cells)} cells: job {ids[-1]}')
  after = dict(dependency=dict(afterok=':'.join(map(str, ids))), kill_on_invalid_dep='yes') if ids else {}
  job = Slurm(job_name=f'{PROJECT}_entropy_report', partition='default_partition', cpus_per_task=1, mem='4G',
              time='0:30:00', output=f'{LOGS}/entropy_report_%j.log', **after).sbatch(
    f'export PATH={SFM_HOME}/envs/sfm/bin:$PATH MPLCONFIGDIR={SFM_HOME}/cache/matplotlib\n'
    f'cd {EXP} && python entropy.py --report\n')
  print(f'  submitted the report: job {job}')


def metrics(d, k):
  """The numbers of one cell at step k: mean entropy right / wrong, wrong - right, AUROC of the entropy (P(a wrong
  cell's entropy > a right cell's), ties at half), share of the wrong cells with top probability >= HIGH (the
  confident errors), the expected calibration error (NB_P bins of top probability), the error rate."""
  n, hh, ph, ps = d['n'][k], d['hhist'][k], d['phist'][k], d['psum'][k]
  hw, hr = d['hsum'][k] / n
  below = np.concatenate([[0], np.cumsum(hh[1])[:-1]])   # right cells in the lower entropy bins
  auroc = (hh[0] * (below + 0.5 * hh[1])).sum() / (n[0] * n[1])
  b = int(HIGH * NB_P)
  ece = (np.abs(ph[1] - ps.sum(0))).sum() / n.sum()   # sum_bins |right - summed confidence| / N
  return dict(hr=hr, hw=hw, gap=hw - hr, auroc=auroc, hi_share=ph[0, b:].sum() / n[0], ece=ece,
              err=n[0] / n.sum())


def load(m, arm, e):
  """Per-seed metrics at the X steps: {key: array [seeds, len(X)]}."""
  out = {}
  for s in SEEDS:
    d = np.load(npz(cell_name(m, arm, s), e))
    for i, x in enumerate(X):
      for key, v in metrics(d, round(x * STEPS)).items():
        out.setdefault(key, np.zeros((len(SEEDS), len(X))))[s - 1, i] = v
  return out


def report():
  missing = [npz(cell_name(m, a, s), e) for e in EVALS for m in METHODS for a in ARMS for s in SEEDS
             if not os.path.exists(npz(cell_name(m, a, s), e))]
  assert not missing, f'{len(missing)} npz missing, e.g. {missing[0]}'
  NAME = {'duo': 'DUO', 'sfm': 'S-FLM', 'eflm': 'E-FLM', 'replaid': 'RePlaid'}
  xs = ' | '.join(f't = {x:g}' for x in X)
  lines = []
  for step in ('5000', '10000'):   # user 2026-12-09: 5k first
    for ev in ('e1', 'e2'):
      e = f'step-{step}_{ev}'
      lines += ['', f'### Fine-tune step {int(step) // 1000}k, {ev}', '',
                f'Mean entropy (nats) of the right / wrong empty cells, and the error rate of the argmax (%), mean of 3 seeds.', '',
                f'| method | arm | {xs} |', '|---|---|' + '---:|' * len(X)]
      res = {(m, a): load(m, a, e) for m in METHODS for a in ARMS}
      for m in METHODS:
        for a in ARMS:
          r = res[m, a]
          lines.append(f'| {NAME[m]} | {a} | ' + ' | '.join(
            f'{r["hr"][:, i].mean():.3f} / {r["hw"][:, i].mean():.3f} ({100 * r["err"][:, i].mean():.1f})'
            for i in range(len(X))) + ' |')
      lines += ['', f'Separation and calibration, ctrl -> sc (mean of 3 seeds; [n/3] = seeds on which sc is above '
                f'ctrl). gap = wrong - right entropy; AUROC = P(a wrong cell has more entropy than a right one); '
                f'conf. err = share of the wrong cells with top probability >= {HIGH}; ECE in %.', '',
                f'| method | metric | {xs} |', '|---|---|' + '---:|' * len(X)]
      for m in METHODS:
        c, s = res[m, 'ctrl'], res[m, 'sc']
        for key, label, scale, fmt in (('gap', 'gap (nats)', 1, '.3f'), ('auroc', 'AUROC', 1, '.3f'),
                                       ('hi_share', 'conf. err (%)', 100, '.1f'), ('ece', 'ECE (%)', 100, '.1f')):
          lines.append(f'| {NAME[m]} | {label} | ' + ' | '.join(
            f'{scale * c[key][:, i].mean():{fmt}} -> {scale * s[key][:, i].mean():{fmt}} '
            f'[{int((s[key][:, i] > c[key][:, i]).sum())}/3]' for i in range(len(X))) + ' |')
    plot(step)
  text = '\n'.join(lines[1:]) + '\n'
  path = f'{EXP}/RESULTS.md'
  doc = open(path).read()
  begin, end = '<!-- entropy:begin -->', '<!-- entropy:end -->'
  assert begin in doc and end in doc, f'add {begin} / {end} to {path}'
  doc = re.sub(f'{begin}.*{end}', lambda _: f'{begin}\n{text}{end}', doc, flags=re.S)
  open(path, 'w').write(doc)
  print(text)


def plot(step):
  import matplotlib
  matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  x = np.arange(STEPS) / STEPS
  fig, axes = plt.subplots(2, len(METHODS), figsize=(4.3 * len(METHODS), 7), sharex=True, sharey=True)
  for row, ev in enumerate(('e1', 'e2')):
    for col, m in enumerate(METHODS):
      ax = axes[row, col]
      for a, ls in (('ctrl', '--'), ('sc', '-')):
        d = [np.load(npz(cell_name(m, a, s), f'step-{step}_{ev}')) for s in SEEDS]
        for cls, color, label in ((1, 'C0', 'right'), (0, 'C3', 'wrong')):
          h = np.mean([di['hsum'][:, cls] / np.maximum(di['n'][:, cls], 1) for di in d], 0)
          ax.plot(x, h, color=color, ls=ls, lw=1.5, label=f'{a}, {label}')
      ax.set_title(f'{m.upper()} {ev}', fontsize=10)
      ax.grid(alpha=0.3)
      if row == 1:
        ax.set_xlabel('step fraction t (0 = noise)')
      if col == 0:
        ax.set_ylabel('mean entropy of the empty cells (nats)')
  axes[0, 0].legend(fontsize=8)
  fig.suptitle(f'{PROJECT}: entropy of the right / wrong argmax along the sampler, fine-tune step '
               f'{int(step) // 1000}k, mean of 3 seeds, 2000 validation boards', fontsize=10)
  fig.tight_layout()
  os.makedirs(f'{EXP}/figures', exist_ok=True)
  out = f'{EXP}/figures/entropy_step-{step}.png'
  fig.savefig(out, dpi=130)
  print(f'wrote {out}')


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('cell', nargs='?')
  ap.add_argument('eval', nargs='?')
  ap.add_argument('--tasks', action='store_true')
  ap.add_argument('--submit', action='store_true')
  ap.add_argument('--report', action='store_true')
  args = ap.parse_args()
  if args.tasks:
    tasks()
  elif args.submit:
    submit()
  elif args.report:
    report()
  else:
    collect(args.cell, args.eval)
