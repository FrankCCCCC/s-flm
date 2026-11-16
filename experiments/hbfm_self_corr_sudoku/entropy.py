#!/usr/bin/env python
"""Posterior entropy of the right and the wrong empty cells along the Sudoku sampler: is the model less sure of
the cells it gets wrong?

Runs the sampler as visualization/sudoku_acc_diffusion_time.py does (validation boards, 180 steps, heat time
0 -> t_max, greedy last step, the same sampler seed) and at every step reads the posterior that step uses. An
empty cell is right when the posterior's argmax is its solution digit. Per step it records, for the right and the
wrong cells, the mean entropy -sum p log p of the posterior (nats; ln 9 = 2.20 is uniform over the 9 digits) and
a histogram of log10 entropy.

Usage (compute node, from the repo root):
  python experiments/hbfm_self_corr_sudoku/entropy.py CELL --ckpt 106-20000.ckpt --cache DIR --out PATH.npz
Writes PATH.npz (per step) and PATH.json (at a few diffusion times).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diag import load  # noqa: E402
import dataloader  # noqa: E402

DEVICE = 'cuda'
BINS = np.linspace(-6, 0.5, 66)   # log10 entropy; values outside are clipped into the end bins

ap = argparse.ArgumentParser()
ap.add_argument('cell')
ap.add_argument('--ckpt', default='last.ckpt')
ap.add_argument('--count', type=int, default=2000, help='validation boards')
ap.add_argument('--batch', type=int, default=100)
ap.add_argument('--steps', type=int, default=180)
ap.add_argument('--t-max', type=float, default=6.0)
ap.add_argument('--seed', type=int, default=3, help='sampler seed (the figures use 3)')
ap.add_argument('--cache', default=os.path.abspath('data_cache'))
ap.add_argument('--out', required=True)
args = ap.parse_args()

cfg, tokenizer, model = load(f'{args.cell}/checkpoints/{args.ckpt}', args.cache)
sampler = model.sampler
sampler.t_max = args.t_max
sampler.clock = 'none'
data = dataloader.get_dataset(cfg, tokenizer, mode='valid')
P = tokenizer.prompt_len
offs = torch.tensor([r * 10 + c for r in range(9) for c in range(9)], device=DEVICE)  # the 81 cells of a grid
n_boards = min(args.count, len(data))

cache = {}
_forward = model.forward


def forward(*a, **k):
  cache['log_p'] = log_p = _forward(*a, **k)
  return log_p


model.forward = forward

with torch.no_grad():
  torch.manual_seed(args.seed)
  x, acc = None, None
  for start in range(0, n_boards, args.batch):
    xb = torch.as_tensor(data.select(range(start, min(n_boards, start + args.batch)))['input_ids']).to(DEVICE)
    B = len(xb)
    sol, emp = xb[:, P + offs], xb[:, 1 + offs] == tokenizer.empty_token_id
    state = sampler.init_state(model, B, num_steps=args.steps, prefix_tokens=xb[:, :P],
                               prefix_lengths=torch.full((B,), P, device=DEVICE))
    k = 0
    while not state.done:
      state = sampler.step(model, state)
      log_p = cache['log_p'][:, P + offs].float()
      ent = -(log_p.exp() * log_p.clamp(min=-100)).sum(-1)
      right = log_p.argmax(-1) == sol
      if acc is None:
        acc = {key: np.zeros(args.steps + 1) for key in ('h_right', 'h_wrong', 'n_right', 'n_wrong')}
        acc['hist_right'] = np.zeros((args.steps + 1, len(BINS) - 1))
        acc['hist_wrong'] = np.zeros((args.steps + 1, len(BINS) - 1))
      for tag, mask in (('right', emp & right), ('wrong', emp & ~right)):
        e = ent[mask]
        acc[f'h_{tag}'][k] += e.sum().item()
        acc[f'n_{tag}'][k] += mask.sum().item()
        acc[f'hist_{tag}'][k] += np.histogram(np.clip(np.log10(e.clamp(min=1e-12).cpu().numpy()), BINS[0], BINS[-1]),
                                              BINS)[0]
      k += 1
    if x is None:
      x = (state.t_schedule[:k] / sampler.t_max).cpu().numpy()
    print(f'  {start + B}/{n_boards} boards', flush=True)

K = len(x)
res = dict(x=x, bins=BINS, **{key: v[:K] for key, v in acc.items()})
res['mean_right'] = res['h_right'] / np.maximum(res['n_right'], 1)
res['mean_wrong'] = res['h_wrong'] / np.maximum(res['n_wrong'], 1)
res['spread'] = res['mean_wrong'] - res['mean_right']
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
np.savez(args.out, **res)

marks = {}
for m in (0.0, 0.1, 0.25, 0.5, 1.0):
  i = int(np.abs(x - m).argmin())
  marks[f'{m:g}'] = dict(x=float(x[i]), mean_right=float(res['mean_right'][i]), mean_wrong=float(res['mean_wrong'][i]),
                         spread=float(res['spread'][i]),
                         wrong_share=float(res['n_wrong'][i] / (res['n_wrong'][i] + res['n_right'][i])))
with open(args.out[:-4] + '.json', 'w') as f:
  json.dump(dict(cell=args.cell, ckpt=args.ckpt, boards=n_boards, steps=args.steps, seed=args.seed, at=marks), f,
            indent=1)
for key, v in marks.items():
  print(f'x={key}: H right {v["mean_right"]:.3f}, H wrong {v["mean_wrong"]:.3f}, spread {v["spread"]:+.3f}, '
        f'wrong share {v["wrong_share"]:.3f}')
