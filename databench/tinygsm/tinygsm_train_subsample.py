"""Build the evaluation set `tinygsm_train`: 2,000 scorable problems (the label program returns a number) drawn at
random from the TinyGSM train split, outside every row of the DUO and S-FLM hard subsets.

Usage (compute node, repo root):
  python -m databench.tinygsm.tinygsm_train_subsample --self_corr_data_cache <dir> [--tinygsm_cache_dir <dir>]
writes <self_corr_data_cache>/tinygsm_subsample/tinygsm_train (a CACHE_DIR of scripts/sample/tinygsm/*.sh).
"""
import argparse

from databench.tinygsm import loader


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--self_corr_data_cache', required=True, help='local copy of HF FrankCCCCC/self_corr_data_cache')
  parser.add_argument('--tinygsm_cache_dir', default=f'{loader.REPO}/data_cache', help='data.cache_dir of TinyGSM')
  args = parser.parse_args()
  hard_rows = set()
  for name in loader.HARD_SUBSETS:
    hard_rows.update(loader.load_hard_subset(args.self_corr_data_cache, name)[2])
  tokenizer, train = loader.load_tinygsm_train(args.tinygsm_cache_dir)
  problems = loader.draw_problems(train, range(len(train)), tokenizer, excluded=hard_rows)
  loader.save_evaluation_set(problems, f'{args.self_corr_data_cache}/tinygsm_subsample/tinygsm_train')


if __name__ == '__main__':
  main()
