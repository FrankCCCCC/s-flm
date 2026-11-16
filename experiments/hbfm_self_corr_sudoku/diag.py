#!/usr/bin/env python
"""Can a checkpoint correct a wrong prediction? (analysis only, run on a compute node)

On validation boards, with the EMA weights:

  bridge[t]   -- the posterior on bridge states at heat time t (the position's clock lambda_i t),
                 for the data bridge and for the self-correction bridge toward x_hat = f_theta(z_0),
                 split into cells x_hat gets right and wrong: `fix` is the fraction of the WRONG
                 cells whose argmax is the right word, the direct measure of self-correction.
  sampler     -- the real 180-step SDE: argmax accuracy per step, right <-> wrong flips per board,
                 how many cells x_hat gets wrong the SDE ends up fixing, and, per board that ends
                 solved / failed, the cells wrong at the origin, fixed, broken (right at the origin,
                 wrong at the end) and moved to another wrong digit.

Usage: python diag.py --ckpt <path> --out <json> --cache <data_cache> --seed <s> [--boards 512] [--split valid]
"""
import argparse
import json
import os
import sys

import hydra
import torch

sys.path.insert(0, '.')
import algo  # noqa: E402
import dataloader  # noqa: E402
import main  # noqa: E402,F401  (registers the hydra resolvers)
from numeric.geo_bridge import GeoUtils  # noqa: E402

HEAT_TIMES = [0.01, 0.03, 0.1, 0.2, 0.4, 0.8, 1.6, 2.3]   # physical, the trained range ends at ln(1000) / 3 = 2.3
BATCH = 64


def load(ckpt, cache):
  overrides = ['data=sudoku', f'data.cache_dir={cache}', 'data.difficulty=hard', 'model=tiny-hyperbolic-dit',
               'model.embed_dim=9', 'algo=hbfm', 'algo.prod_factor_dim=[3,3,3]',
               'algo.prod_factor_gaussian_curvature=[-0.5,-0.5,-0.5]', 'algo.curvature_bound=4',
               'algo.time_exp_rate=3', 'algo.forward_type=horosphere', 'sampler=hbfm', 'sampler.t_max=6',
               'sampler.steps=180', 'noise=log-linear', 'loader.global_batch_size=256', 'loader.batch_size=64',
               'loader.eval_batch_size=64', 'trainer.devices=1', 'trainer.num_nodes=1']
  with hydra.initialize(config_path='../../configs', version_base=None):
    cfg = hydra.compose(config_name='config', overrides=overrides)
  tokenizer = dataloader.get_tokenizer(cfg)
  model = algo.HyperbolicBoundaryFM.load_from_checkpoint(
    ckpt, tokenizer=tokenizer, config=cfg, strict=False, map_location='cuda').cuda()
  model._eval_mode()
  return cfg, tokenizer, model


def posterior(model, xt):
  return model.forward(xt=xt, sigma=torch.zeros(xt.shape[0], device=xt.device))


@torch.no_grad()
def bridge_scores(model, batches):
  """Sums over the batches of CE and argmax hits, per heat time, bridge and right / wrong cell."""
  rows = {}
  for x, valid in batches:
    x_hat = model.predict_from_origin(x, valid)
    curvature = model.curvature_scale(model._origin_state(x, valid))
    wrong = (x_hat != x) & valid.bool()
    right = (x_hat == x) & valid.bool()
    for t in HEAT_TIMES:
      alpha = torch.full((x.shape[0], 1), 1 - torch.exp(torch.tensor(-3.0 * t)).item(),
                         dtype=torch.float64, device=x.device)
      for name, target in (('data', x), ('self', x_hat)):
        xt, _ = model.q_xt(target, alpha, False, valid_tokens=valid, curvature=curvature)
        log_p = posterior(model, xt)
        ce, hit = model.ce_loss(log_p, x), log_p.argmax(-1) == x
        row = rows.setdefault((t, name), dict(ce_r=0., ce_w=0., hit_r=0., hit_w=0., n_r=0, n_w=0))
        for s, m in (('r', right), ('w', wrong)):
          row[f'ce_{s}'] += ce[m].sum().item()
          row[f'hit_{s}'] += hit[m].sum().item()
          row[f'n_{s}'] += m.sum().item()
  out = []
  for (t, name), r in sorted(rows.items()):
    n_r, n_w = max(r['n_r'], 1), max(r['n_w'], 1)
    out.append(dict(t=t, bridge=name, ce_right=r['ce_r'] / n_r, ce_wrong=r['ce_w'] / n_w,
                    ce=(r['ce_r'] + r['ce_w']) / (n_r + n_w), acc_right=r['hit_r'] / n_r, fix=r['hit_w'] / n_w,
                    wrong_frac=r['n_w'] / (n_r + n_w)))
  return out


@torch.no_grad()
def origin_scores(model, batches):
  hits, cells, boards, wrong_board, lams = 0, 0, 0, 0, []
  for x, valid in batches:
    wrong = (model.predict_from_origin(x, valid) != x) & valid.bool()
    hits += (~wrong & valid.bool()).sum().item()
    cells += valid.sum().item()
    boards += x.shape[0]
    wrong_board += wrong.any(-1).sum().item()
    lams.append(model.curvature_scale(model._origin_state(x, valid))[valid.bool()].cpu())
  lam = torch.cat(lams)
  return dict(cell_acc=hits / cells, board_acc=1 - wrong_board / boards, wrong_cells_per_board=(cells - hits) / boards,
              lambda_mean=lam.mean().item(), lambda_min=lam.min().item(), lambda_max=lam.max().item())


@torch.no_grad()
def sampler_scores(model, batches, prompt_len):
  """Argmax of every forward of the real sampler, compared with the truth."""
  forward, trace = model.forward, []

  def spy(**kwargs):
    log_p = forward(**kwargs)
    trace.append(log_p.argmax(-1)[:, prompt_len:].cpu())
    return log_p

  model.forward = spy
  acc, w2r, r2w, fixed, broken, n_wrong0, n_right0, solved, boards = None, 0., 0., 0, 0, 0, 0, 0, 0
  groups = {g: dict(boards=0, wrong_at_origin=0, fixed=0, broken=0, wrong_to_other_wrong=0) for g in ('solved', 'failed')}
  flips = None
  for x, _ in batches:
    trace.clear()
    prefix = x[:, :prompt_len]
    samples, _ = model.generate_samples(
      num_samples=x.shape[0], num_steps=model.config.sampler.steps, prefix_tokens=prefix,
      prefix_lengths=torch.full((x.shape[0],), prompt_len, device=x.device))
    truth = x[:, prompt_len:].cpu()
    tokens = torch.stack(trace)                        # [T, B, L]
    hits = tokens == truth
    wrong0, wrong_end = ~hits[0], ~hits[-1]
    is_solved = ~wrong_end.any(-1)
    for g, board in (('solved', is_solved), ('failed', ~is_solved)):
      groups[g]['boards'] += board.sum().item()
      groups[g]['wrong_at_origin'] += wrong0[board].sum().item()
      groups[g]['fixed'] += (wrong0 & ~wrong_end)[board].sum().item()
      groups[g]['broken'] += (~wrong0 & wrong_end)[board].sum().item()
      groups[g]['wrong_to_other_wrong'] += (wrong0 & wrong_end & (tokens[0] != tokens[-1]))[board].sum().item()
    flips = (tokens[1:] != tokens[:-1]).sum((1, 2)).float() + (0 if flips is None else flips)
    acc = hits.float().mean((1, 2)) * x.shape[0] + (0 if acc is None else acc)
    w2r += ((~hits[:-1]) & hits[1:]).sum().item()
    r2w += (hits[:-1] & ~hits[1:]).sum().item()
    fixed += ((~hits[0]) & hits[-1]).sum().item()
    broken += (hits[0] & ~hits[-1]).sum().item()
    n_wrong0 += (~hits[0]).sum().item()
    n_right0 += hits[0].sum().item()
    solved += (samples[:, prompt_len:].cpu() == truth).all(-1).sum().item()
    boards += x.shape[0]
  model.forward = forward
  acc = (acc / boards).tolist()
  flips = (flips / boards).tolist()
  for g in groups.values():
    n = max(g['boards'], 1)
    g.update({k: v / n for k, v in g.items() if k != 'boards'})
  return dict(board_acc=solved / boards, boards=boards, cell_acc_by_step=acc[::10] + acc[-1:], by_final_board=groups,
              flips_per_board_by_10_steps=[sum(flips[i:i + 10]) for i in range(0, len(flips), 10)],
              wrong_to_right_per_board=w2r / boards, right_to_wrong_per_board=r2w / boards,
              origin_wrong_fixed=fixed / max(n_wrong0, 1), origin_right_broken=broken / max(n_right0, 1))


def embedding_scores(model):
  """Mean cosine of different words per factor: a fine-tune that collapses the boundary points
  lowers the horosphere evidence instead of learning to correct."""
  word = model.word_embedding.detach().to(torch.float64)
  cos = []
  for e in word.split(model.prod_factor_dim, dim=-1):
    e = GeoUtils._polar_direction(e)
    g = e @ e.T
    cos.append((g.sum() - g.trace()).item() / (len(e) * (len(e) - 1)))
  return dict(mean_cos_per_factor=cos)


def main_():
  ap = argparse.ArgumentParser()
  ap.add_argument('--ckpt', required=True)
  ap.add_argument('--out', required=True)
  ap.add_argument('--cache', required=True)
  ap.add_argument('--seed', type=int, default=1)
  ap.add_argument('--boards', type=int, default=512)
  ap.add_argument('--split', default='valid', choices=['valid', 'train'])
  args = ap.parse_args()

  cfg, tokenizer, model = load(args.ckpt, args.cache)
  torch.manual_seed(args.seed)
  dataset = dataloader.get_dataset(cfg, tokenizer, mode=args.split)
  batches = []
  for start in range(0, args.boards, BATCH):
    items = [dataset[i] for i in range(start, start + BATCH)]
    batches.append((torch.stack([i['input_ids'] for i in items]).cuda(),
                    torch.stack([i['attention_mask'] for i in items]).cuda()))
  result = dict(ckpt=args.ckpt, origin=origin_scores(model, batches), embedding=embedding_scores(model),
                bridge=bridge_scores(model, batches),
                sampler=sampler_scores(model, batches, tokenizer.prompt_len))
  os.makedirs(os.path.dirname(args.out), exist_ok=True)
  with open(args.out, 'w') as f:
    json.dump(result, f, indent=1)

  print('origin', result['origin'])
  print('embedding', result['embedding'])
  print(f'{"t":>6} {"bridge":>6} {"CE":>9} {"CE right":>9} {"CE wrong":>9} {"acc right":>9} {"fix wrong":>9}')
  for r in result['bridge']:
    print(f'{r["t"]:>6} {r["bridge"]:>6} {r["ce"]:>9.4f} {r["ce_right"]:>9.4f} {r["ce_wrong"]:>9.3f} '
          f'{r["acc_right"]:>9.4f} {r["fix"]:>9.4f}')
  print('sampler', {k: v for k, v in result['sampler'].items() if k != 'cell_acc_by_step'})
  print('cell acc by step', [round(a, 4) for a in result['sampler']['cell_acc_by_step']])


if __name__ == '__main__':
  main_()
