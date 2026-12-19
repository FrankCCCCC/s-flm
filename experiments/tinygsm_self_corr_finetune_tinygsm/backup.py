#!/usr/bin/env python
"""tinygsm_self_corr_finetune_tinygsm -- emergency backup: while the scratch has less than LOW GB free, upload the
eval results and checkpoints to the HF model repo REPO and delete the uploaded checkpoints here. Nothing is uploaded
or deleted while there is more space.

A checkpoint is deleted only after its upload is verified (same size in the repo, file unchanged meanwhile), and only
if the runs no longer read it, in this order:
  1. best.ckpt (the val/nll monitor's; no eval or resume reads it; a run writes it again when val/nll improves)
  2. the 15k / 25k step checkpoints (not evaluated)
  3. a step checkpoint whose evals are all done
  4. every checkpoint of a run whose evals are all done
If the space is still short after these, it logs NOTHING_SAFE_LEFT and deletes nothing more: the rest (last.ckpt of a
running run, a step checkpoint with evals to come) would break the runs.

Usage (sfm env python, login node; HF_HOME with the write token):
  nohup python backup.py >> logs/backup.log 2>&1 &
"""
import glob
import os
import shutil
import time

from huggingface_hub import HfApi

from sweep import CKPTS, EXP, OUT, done, runs

REPO = 'FrankCCCCC/tinygsm_self_corr_finetune_tinygsm'
SCRATCH = '/mnt/lidiap-alignai/scratch'
# GB free (user, Dec 8: 100, margin for what cannot be predicted). Measured Dec 8: 39 MB/s per upload (140 GB/h;
# 117 MB/s with 3 at once) against ~32 GB/h written by the runs
LOW = 100
api = HfApi()


def free():
  return shutil.disk_usage(SCRATCH).free / 1e9


def log(*a):
  print(time.strftime('%m-%d %H:%M:%S'), *a, flush=True)


def candidates():
  """checkpoints no run reads any more, in the order of the docstring"""
  out = sorted(glob.glob(f'{OUT}/*/checkpoints/best*.ckpt'))
  out += sorted(glob.glob(f'{OUT}/*/checkpoints/*-15000.ckpt') + glob.glob(f'{OUT}/*/checkpoints/*-25000.ckpt'))
  finished = []
  for run, (m, *_) in runs().items():
    for step in CKPTS:
      if done(run, m, step):
        out += glob.glob(f'{OUT}/{run}/checkpoints/*-{step}.ckpt')
    if all(done(run, m, step) for step in CKPTS):
      finished += sorted(glob.glob(f'{OUT}/{run}/checkpoints/*.ckpt'))
  return list(dict.fromkeys(out + finished))


def backup(path):
  """upload, verify, delete; False if the file changed meanwhile or the upload does not match"""
  rel, before = os.path.relpath(path, OUT), os.stat(path)
  api.upload_file(path_or_fileobj=path, path_in_repo=rel, repo_id=REPO, commit_message=f'backup {rel}')
  after, remote = os.stat(path), api.get_paths_info(REPO, [rel])
  if (before.st_size, before.st_mtime) != (after.st_size, after.st_mtime) or not remote or remote[0].size != after.st_size:
    return False
  os.remove(path)
  return True


def main():
  log(f'watching {SCRATCH}: backup to {REPO} below {LOW} GB free (now {free():.0f})')
  while True:
    if free() < LOW:
      log(f'{free():.0f} GB free: results')
      api.upload_folder(folder_path=OUT, repo_id=REPO, allow_patterns=['*/eval/*/*/results.json'],
                        commit_message='backup eval results')
      api.upload_folder(folder_path=EXP, repo_id=REPO, path_in_repo='experiment',
                        allow_patterns=['*.md', '*.py', '*.sh'], commit_message='backup experiment files')
      for path in candidates():
        if free() >= LOW:
          break
        try:
          t, size = time.time(), os.path.getsize(path) / 1e9
          ok = backup(path)
          log(f'{"deleted" if ok else "kept (changed / mismatch)"} {os.path.relpath(path, OUT)} '
              f'{size:.1f} GB in {time.time() - t:.0f} s; {free():.0f} GB free')
        except Exception as e:   # a file a run just replaced, a network error: next one
          log(f'failed {path}: {type(e).__name__}: {e}')
      if free() < LOW:
        log(f'NOTHING_SAFE_LEFT {free():.0f} GB free')
    time.sleep(120)


if __name__ == '__main__':
  main()
