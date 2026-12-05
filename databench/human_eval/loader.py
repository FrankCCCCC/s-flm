"""HumanEval (openai/openai_humaneval), and the conversion of a solution into a HumanEval-style problem."""
import ast
import re

import datasets

import utils

LOGGER = utils.get_logger(__name__)


def get_humaneval_dataset(config, tokenizer):
  """HumanEval: 164 problems, the dataset's only split is 'test'.

  input_ids = [BOS] prompt (signature + docstring); task_id, test and
  entry_point are kept to run the unit tests on prompt + completion.
  """
  tokenizer_tag = config.data.tokenizer_name_or_path.replace('/', '__')
  save_dir = f'{config.data.cache_dir}/humaneval_{tokenizer_tag}'
  if utils.fsspec_exists(save_dir):
    LOGGER.info(f'Loading HumanEval from cache: {save_dir}')
    return datasets.load_from_disk(save_dir)

  ds = datasets.load_dataset('openai/openai_humaneval', split='test',
                             cache_dir=config.data.cache_dir)
  BOS = tokenizer.bos_token_id
  dataset = ds.map(
    lambda x: {'input_ids': [BOS] + tokenizer(
      x['prompt'], add_special_tokens=False).input_ids,
               'test_program': f"{x['test']}\n\ncheck({x['entry_point']})\n"},
    desc='Tokenizing HumanEval')
  dataset.save_to_disk(save_dir)
  return dataset


def _humaneval_style(code, entry_point, description, tests):
  """Split a solution into a HumanEval-style (prompt, completion).

  The prompt is what precedes the top-level function `entry_point` in
  `code` (imports, helpers), its signature and a docstring made of
  `description` plus, from the first `assert f(...) == y` of `tests`, a
  >>> example; the completion is the function body (an own docstring is
  dropped). None when `code` does not parse, lacks `entry_point` or
  defines it on one line.
  """
  try:
    tree = ast.parse(code)
  except SyntaxError:
    return None
  fn = next((n for n in tree.body
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
             and n.name == entry_point), None)
  if fn is None or fn.body[0].lineno == fn.lineno:
    return None
  body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
  if not body:
    return None
  lines = code.splitlines()
  first = min([body[0].lineno] + [
    d.lineno for d in getattr(body[0], 'decorator_list', [])]) - 1
  indent = re.match(r'\s*', lines[first]).group(0)
  text = description.strip().replace('\\', '\\\\').replace('"""', "'''")
  doc = [indent + '"""' + text.replace('\n', '\n' + indent)]
  for test in tests[:1]:
    try:
      node = ast.parse(test.strip()).body[0]
    except (SyntaxError, IndexError):
      break
    if (isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)
        and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)):
      doc += [f'{indent}>>> {ast.unparse(node.test.left)}',
              f'{indent}{ast.unparse(node.test.comparators[0])}']
  doc.append(indent + '"""')
  prompt = '\n'.join(lines[:fn.body[0].lineno - 1] + doc) + '\n'
  completion = '\n'.join(lines[first:fn.end_lineno]) + '\n'
  return prompt, completion