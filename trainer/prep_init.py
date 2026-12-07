#!/usr/bin/env python
"""Make the SFT starting checkpoints from the released OWT checkpoints (HF jdeschena/s-flm, owt/).

The released checkpoints carry the pretraining EMA (decay 0.9999 after 1M updates) and the pretraining
loop counters. Loaded as they are through `training.finetune_path`, the EMA would still hold ~79% of the
OWT weights after a 20-epoch SFT (0.9999^2310), and a multi-GPU run would fast-forward its data sampler
by the OWT counters. For each method this writes a copy whose weights are the released EMA weights,
whose EMA restarts at those weights (num_updates 0, so the repo's warm-up min(decay, (1+n)/(10+n))
applies) and whose loop counters are 0. The rest of the state_dict is kept, e.g. S-FLM's fitted
adaptive noise schedule (which `model.pretrained_ckpt_path` would drop). Optimizer and LR-scheduler
states are dropped: finetune_path never reads them.

Usage (on a compute node): python trainer/prep_init.py <src_dir> <dst_dir> [hydra overrides]
  (reads/writes {ar,mdlm,duo,sfm}.ckpt; the TinyGSM checkpoints need
   data.tokenizer_name_or_path=HuggingFaceTB/SmolLM-135M model.length=512)
"""
import os
import sys

import hydra
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)
import algo  # noqa: E402
import dataloader  # noqa: E402

# the model / algo / noise args of scripts/train/countdown/<method>.sh (= those of scripts/train/owt/<method>.sh)
METHODS = {
  'ar': (algo.AR, ['model=small', 'algo=ar', 'sampler=ar']),
  'mdlm': (algo.MDLM, ['model=small', 'algo=mdlm']),
  'duo': (algo.DUO_BASE, ['model=small', 'algo=duo-base']),
  'sfm': (algo.SFM, ['model=small-sphere-dit', 'model.init=ngpt', 'algo=sfm', 'algo.renormalize_weights=False',
                     'algo.invert_time_convention=false', 'noise=log-linear-adaptive', 'noise.alpha_max=0.121',
                     'noise.adaptive_refit_every=50', 'noise.adaptive_buffer_size=25600', 'noise.adaptive_ema=0.9',
                     'noise.adaptive_uniform_mix=1e-3']),
}
EXTRA = []   # hydra overrides from the command line


def load(name, path):
  cls, overrides = METHODS[name]
  with hydra.initialize_config_dir(config_dir=f'{REPO}/configs', version_base=None):
    cfg = hydra.compose(config_name='config', overrides=['data=countdown', 'model.length=1024'] + overrides + EXTRA)
  model = cls.load_from_checkpoint(path, tokenizer=dataloader.get_tokenizer(cfg), config=cfg,
                                   map_location='cpu')   # strict, as training.finetune_path loads it
  return model, [p for p in model._get_parameters() if p.requires_grad]


def convert(name, src, dst):
  model, params = load(name, src)
  released_ema = [s.clone() for s in model.ema.shadow_params]
  model.ema.copy_to(params)   # weights <- released EMA weights
  ckpt = torch.load(src, map_location='cpu', weights_only=False)
  state = model.state_dict()
  old = {k for k in ckpt['state_dict'] if not k.startswith('teacher')}   # DUO drops teacher.* on load
  assert set(state) == old, set(state) ^ old
  ckpt['state_dict'] = state
  ckpt['ema'] = dict(decay=model.ema.decay, num_updates=0, shadow_params=[p.detach().clone() for p in params])
  fit = ckpt['loops']['fit_loop']   # the two counters on_load_checkpoint turns into the sampler fast-forward
  fit['epoch_progress']['current']['completed'] = 0
  fit['epoch_loop.batch_progress']['current']['completed'] = 0
  for key in ('optimizer_states', 'lr_schedulers'):
    ckpt.pop(key, None)
  torch.save(ckpt, dst)

  # check: reloads strictly, weights = released EMA = new EMA, EMA restarts, no fast-forward
  model, params = load(name, dst)
  assert model.ema.num_updates == 0 and model.ema.decay == 0.9999, (model.ema.num_updates, model.ema.decay)
  assert model.fast_forward_epochs == 0 and model.fast_forward_batches == 0
  assert len(params) == len(released_ema) == len(model.ema.shadow_params)
  for p, e, s in zip(params, released_ema, model.ema.shadow_params):
    assert torch.equal(p.data, e) and torch.equal(s, e)
  extra = ''
  if name == 'sfm':
    assert bool(model.noise.has_schedule), 'S-FLM lost its fitted noise schedule'
    extra = f', adaptive schedule kept (refits {int(model.noise.refit_count)})'
  print(f'[{name}] {dst}: {len(params)} tensors = released EMA weights, EMA num_updates 0, '
        f'fast-forward 0/0{extra}', flush=True)


if __name__ == '__main__':
  src_dir, dst_dir = sys.argv[1:3]
  EXTRA.extend(sys.argv[3:])
  os.makedirs(dst_dir, exist_ok=True)
  for name in METHODS:
    convert(name, f'{src_dir}/{name}.ckpt', f'{dst_dir}/{name}.ckpt')
