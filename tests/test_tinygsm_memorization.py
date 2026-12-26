"""databench/tinygsm: program keys, dictionary caches, memorization classes and evaluation-set draws."""
import datasets
import pytest

import conftest  # noqa: F401  (puts the repo root on sys.path)
from databench.tinygsm import loader
from databench.tinygsm.dict_builder import ProgramDictionary, build_dictionary, program_keys
from databench.tinygsm.mem_metrics import METRICS, classify, memorization_metrics

PROGRAM = '''def simple_math_problem() -> int:
    """Tom has 3 apples and buys 4. How many?"""
    apples = 3 + 4  # add
    result = apples
    return result'''
REFORMATTED = '''def simple_math_problem() -> float:
    """Another docstring."""
    apples = 3+4
    result = apples

    return result'''
OTHER = '''def simple_math_problem() -> int:
    """Ann has 5 pens and loses 2. How many?"""
    result = 5 - 2
    return result'''
OTHER_REFORMATTED = OTHER.replace('5 - 2', '5-2')
NOVEL = OTHER.replace('5 - 2', '7 - 4')
NOT_A_NUMBER = '''def simple_math_problem():
    return "no number"'''
BROKEN = 'def simple_math_problem(:\n    return 1'


class CharacterTokenizer:
  """One token per character; 0 is [BOS] and [EOS], as in SmolLM."""
  eos_token_id = 0

  def encode(self, text):
    return [ord(character) + 1 for character in text]

  def decode(self, ids, skip_special_tokens=False):
    return ''.join(chr(i - 1) for i in ids if i > 0)


def tokenized(programs, tokenizer):
  """Rows [BOS] question sep program [EOS] [PAD] ..., as dataloader.get_tiny_gsm_dataset."""
  prompt = [0] + tokenizer.encode('question\\n')
  return datasets.Dataset.from_list([
    {'input_ids': prompt + tokenizer.encode(program) + [0] + [-1] * 3, 'prompt_len': len(prompt)}
    for program in programs])


def test_program_keys():
  keys, reformatted, other = program_keys(PROGRAM), program_keys(REFORMATTED), program_keys(OTHER)
  assert keys == program_keys('\n' + PROGRAM + '\n')
  assert keys['exact'] != reformatted['exact'] and keys['ast'] == reformatted['ast']
  assert keys['ast'] != other['ast']
  assert program_keys(BROKEN)['ast'] is None


@pytest.fixture
def dictionary(tmp_path):
  """Programs at train rows 10 (PROGRAM), 11 (REFORMATTED: the same statements), 12 (OTHER), 13 (BROKEN)."""
  tokenizer = CharacterTokenizer()
  rows = tokenized([PROGRAM, REFORMATTED, OTHER, BROKEN], tokenizer)
  build_dictionary(rows, [10, 11, 12, 13], tokenizer, str(tmp_path), num_workers=1)
  return ProgramDictionary(str(tmp_path))


def test_dictionary_rows(dictionary):
  keys = program_keys(PROGRAM)
  assert dictionary.rows('exact', keys['exact']).tolist() == [10]
  assert sorted(dictionary.rows('ast', keys['ast']).tolist()) == [10, 11]
  assert len(dictionary.rows('exact', program_keys(NOVEL)['exact'])) == 0
  assert len(dictionary.rows('ast', None)) == 0
  assert len(dictionary.tables['exact']['key']) == 4 and len(dictionary.tables['ast']['key']) == 3


@pytest.mark.parametrize('response, correct, expected', [
  (PROGRAM, False, 'w'),
  (PROGRAM, True, 'cm-label-exact'),
  (PROGRAM.replace('3 + 4', '3  +  4'), True, 'cm-label-ast'),
  (REFORMATTED, True, 'cm-label-ast'),   # the label's statements and another row's text: the label comes first
  (OTHER, True, 'cm-copy-exact'),
  (OTHER_REFORMATTED, True, 'cm-copy-ast'),
  (NOVEL, True, 'cnm'),
])
def test_classify_training_problem(dictionary, response, correct, expected):
  assert classify(response, correct, 10, dictionary, dictionary) == expected


@pytest.mark.parametrize('response, expected', [
  (PROGRAM, 'cm-copy-exact'), (OTHER_REFORMATTED, 'cm-copy-ast'), (NOVEL, 'cnm')])
def test_classify_gsm8k_problem(dictionary, response, expected):
  assert classify(response, True, None, None, dictionary) == expected


def test_memorization_metrics_sum_to_one(dictionary):
  records = [{'response': response, 'correct': correct} for response, correct in [
    (PROGRAM, True), (OTHER, True), (NOVEL, True), (NOVEL, False)]]
  metrics = memorization_metrics(records, [10] * 4, dictionary, dictionary)
  assert set(metrics) == set(METRICS) and sum(metrics.values()) == pytest.approx(1.0)
  assert metrics['cm-label-exact'] == metrics['cm-copy-exact'] == metrics['cnm'] == metrics['w'] == 0.25


def test_draw_problems(monkeypatch):
  monkeypatch.setattr(loader, 'SUBSAMPLE_SIZE', 2)
  tokenizer = CharacterTokenizer()
  rows = tokenized([PROGRAM, NOT_A_NUMBER, OTHER, BROKEN, NOVEL], tokenizer)
  problems = loader.draw_problems(rows, [20, 21, 22, 23, 24], tokenizer, excluded={24})
  assert [problem['train_index'] for problem in problems] == [20, 22]   # the scorable rows that are not excluded
  assert [problem['response_ground_truth'] for problem in problems] == ['#### 7', '#### 3']
  assert problems[0]['program'] == PROGRAM and problems[0]['prompt'] == 'question\\n'
  assert problems[0]['input_ids'] == rows[0]['input_ids'][:rows[0]['prompt_len']]
  assert problems == loader.draw_problems(rows, [20, 21, 22, 23, 24], tokenizer, excluded={24})
