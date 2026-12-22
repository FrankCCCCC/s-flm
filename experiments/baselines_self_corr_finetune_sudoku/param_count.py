#!/usr/bin/env python
"""Are the four models the same network and size? Number of values per module in each method's init checkpoint (the
pretrain experiment's ctrl run at 20k): the transformer blocks, then every other tensor by name and shape. Loads
checkpoints (CPU): run on a compute node.

Usage (from the repo root): PYTHONPATH=. python experiments/baselines_self_corr_finetune_sudoku/param_count.py [CKPT ...]
(default: seed 1 of every method)
"""
import collections
import glob
import sys

import torch

BASE = '/share/desa/nfs02/sc3379/sfm_home/outputs/baselines_self_corr_pretrain_sudoku'
paths = sys.argv[1:] or [p for m in ('duo', 'sfm', 'eflm', 'replaid')
                         for p in glob.glob(f'{BASE}/m-{m}_arm-ctrl_s-1/checkpoints/*-20000.ckpt')]
for path in paths:
  state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
  groups = collections.Counter()
  for name, tensor in state.items():
    groups['.'.join(name.split('.')[:2])] += tensor.numel()
  print(f'\n{path}\n  total {sum(groups.values()):,}  backbone {sum(n for g, n in groups.items() if g.startswith("backbone.")):,}')
  for group, n in groups.items():
    print(f'  {group:32s} {n:>12,}')
  for name, tensor in state.items():
    if not name.startswith('backbone.blocks.'):
      print(f'    {name:48s} {tuple(tensor.shape)}')
