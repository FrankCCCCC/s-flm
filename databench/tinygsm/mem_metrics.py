"""Memorization metrics of sampled answers to TinyGSM / GSM8K problems.

An answer falls in one class:
  cm-label-exact  correct and memorized: its text is the problem's label program
  cm-label-ast    correct and memorized: its statements after the docstring are the label program's
  cm-copy-exact   correct and memorized: its text is another TinyGSM training program
  cm-copy-ast     correct and memorized: its statements after the docstring are another training program's
  cnm             correct, not memorized
  w               wrong
The source is decided first (label before copy), then the similarity to that source (exact before ast). A metric is
the share of an evaluation set's answers in its class, so the metrics of a set sum to 1.
"""
from databench.tinygsm.dict_builder import SIMILARITIES, program_keys

METRICS = ('cm-label-ast', 'cm-label-exact', 'cm-copy-ast', 'cm-copy-exact', 'cnm', 'w')


def classify(response, correct, train_index, label_dictionary, copy_dictionary):
  """The class of one answer to the problem at row `train_index` of the TinyGSM train split. `label_dictionary` holds
  the problem's label program (None for a GSM8K problem: its label is not a program); `copy_dictionary` holds every
  training program."""
  if not correct:
    return 'w'
  keys = program_keys(response)
  if label_dictionary is not None:
    for similarity in SIMILARITIES:
      if train_index in label_dictionary.rows(similarity, keys[similarity]):
        return f'cm-label-{similarity}'
  for similarity in SIMILARITIES:
    if len(copy_dictionary.rows(similarity, keys[similarity])):
      return f'cm-copy-{similarity}'
  return 'cnm'


def memorization_metrics(records, train_index, label_dictionary, copy_dictionary):
  """{metric: share of the answers in its class}. `records` are those of a results.json (mode=gsm8k_eval); record i
  answers the problem at row train_index[i] of the TinyGSM train split."""
  classes = [classify(record['response'], record['correct'], row, label_dictionary, copy_dictionary)
             for record, row in zip(records, train_index)]
  return {metric: classes.count(metric) / len(classes) for metric in METRICS}
