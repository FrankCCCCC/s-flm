"""Build the evaluation sets `hard_subset_duo` and `hard_subset_sflm`: 2,000 problems drawn at random from each
model's TinyGSM hard subset (pass@5 = 0 for the released model; HF FrankCCCCC/self_corr_data_cache).

Usage (compute node, repo root):
  python -m databench.tinygsm.hard_subset_subsample --self_corr_data_cache <dir>
writes <self_corr_data_cache>/tinygsm_subsample/hard_subset_{duo,sflm} (CACHE_DIRs of scripts/sample/tinygsm/*.sh).
"""
import argparse

from databench.tinygsm import loader


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--self_corr_data_cache', required=True, help='local copy of HF FrankCCCCC/self_corr_data_cache')
  args = parser.parse_args()
  for name in loader.HARD_SUBSETS:
    tokenizer, hard, train_index = loader.load_hard_subset(args.self_corr_data_cache, name)
    problems = loader.draw_problems(hard, train_index, tokenizer)
    loader.save_evaluation_set(problems, f'{args.self_corr_data_cache}/tinygsm_subsample/hard_subset_{name}')


if __name__ == '__main__':
  main()
