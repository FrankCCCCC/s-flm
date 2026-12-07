"""Sampling of one answer per problem for the databench evals, and the helpers it shares with main.py
(_load_from_checkpoint, _pad_prefix_batch), which main.py imports from here. databench cannot import main: its
OmegaConf resolvers fail on a second import."""
import gc
import json
import os

import lightning as L
from lightning.fabric import Fabric
import torch
from tqdm import tqdm

import dataloader


def _load_from_checkpoint(diffusion_model, config, tokenizer):
  # if 'hf' in config.algo.backbone:
  #   return diffusion_model(
  #     config, tokenizer=tokenizer).to('cuda')
  
  return diffusion_model.load_from_checkpoint(
    config.eval.checkpoint_path,
    tokenizer=tokenizer,
    config=config,
    strict=config.eval.strict_loading)


def _pad_prefix_batch(id_lists, device):
  """Pad a list of 1D tensors into a batch.

  Returns:
    padded: (B, max_len) int64 tensor, zero-padded.
    lengths: (B,) int64 tensor of actual lengths.
  """
  lengths = torch.tensor(
    [len(ids) for ids in id_lists], device=device)
  max_len = int(lengths.max())
  padded = torch.zeros(
    len(id_lists), max_len, dtype=torch.long, device=device)
  for i, ids in enumerate(id_lists):
    padded[i, :len(ids)] = ids.to(device)
  return padded, lengths


def _sample_answers(diffusion_model, config, logger, tokenizer, out_dir,
                    score):
  """One answer per problem of the data config, generated after its input_ids (AR: in batches of equal-length
  prompts, as the AR sampler takes no variable-length prefixes), cut at its first EOS and decoded without clean-up
  (which rewrites spacing, e.g. ' ,'); `score(example, answer)` makes its record. Returns all records, sorted by
  problem, on rank 0 and None on the other ranks."""
  fabric = Fabric(
    accelerator=config.trainer.accelerator,
    devices=config.trainer.devices,
    num_nodes=config.trainer.num_nodes)
  fabric.launch()
  L.seed_everything(config.seed + fabric.global_rank)

  model = _load_from_checkpoint(diffusion_model, config, tokenizer)
  model.to(fabric.device)
  if config.eval.disable_ema:
    logger.info('Disabling EMA.')
    model.ema = None
  model._eval_mode()

  with fabric.rank_zero_first():
    dataset = dataloader.get_dataset(config, tokenizer, mode='valid')

  rank, world_size = fabric.global_rank, fabric.world_size
  batch_size = config.loader.eval_batch_size
  max_len = config.model.length
  ar = config.sampler.predictor == 'ar'
  by_length = {}
  records = []
  skipped = 0
  for i in range(rank, len(dataset), world_size):
    input_len = len(dataset[i]['input_ids'])
    if input_len >= max_len:
      records.append({'index': i, **score(dataset[i], '')})
      skipped += 1
      continue
    by_length.setdefault(input_len if ar else 0, []).append(i)
  if skipped:
    logger.warning(f'Rank {rank}: skipped {skipped} prompt(s) with length >= '
                   f'model.length ({max_len}), scored as empty completion.')
  batches = [indices[k:k + batch_size] for _, indices in sorted(by_length.items())
             for k in range(0, len(indices), batch_size)]
  eos = tokenizer.eos_token_id
  for batch_indices in tqdm(batches, desc=f'Rank {rank} sampling',
                            disable=rank != 0):
    padded, lengths = _pad_prefix_batch(
      [torch.tensor(dataset[i]['input_ids']) for i in batch_indices],
      fabric.device)
    samples, _ = model.generate_samples(
      num_samples=len(batch_indices),
      num_steps=config.sampler.steps,
      prefix_tokens=padded,
      prefix_lengths=lengths)
    for j, i in enumerate(batch_indices):
      ids = samples[j, int(lengths[j]):].tolist()
      if eos in ids:
        ids = ids[:ids.index(eos)]
      answer = tokenizer.decode(ids, skip_special_tokens=True,
                                clean_up_tokenization_spaces=False)
      records.append({'index': i, **score(dataset[i], answer)})
    del samples
    gc.collect()

  os.makedirs(out_dir, exist_ok=True)
  with open(os.path.join(out_dir, f'rank_{rank:04d}.json'), 'w') as f:
    json.dump(records, f)
  fabric.barrier()
  if rank != 0:
    return None
  records = []
  for r in range(world_size):
    with open(os.path.join(out_dir, f'rank_{r:04d}.json')) as f:
      records.extend(json.load(f))
  return sorted(records, key=lambda rec: rec['index'])