"""Pass check of a generated program for HumanEval-style evaluation: the program runs in a fresh interpreter
(`python -I`, empty working directory, its own process group killed at the timeout) after a preamble that caps its
memory and file sizes and disables destructive os / shutil / subprocess calls, as human-eval's reliability_guard
does. It passes when it exits with status 0 (every assert / check() held)."""
import json
import os
import signal
import subprocess
import sys
import tempfile

import numpy as np
import omegaconf
import torch

from databench.utils import _sample_answers

GUARD = '''import builtins, os, resource, shutil, subprocess
resource.setrlimit(resource.RLIMIT_AS, ({mem}, {mem}))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
for _name in ('kill', 'killpg', 'system', 'putenv', 'remove', 'removedirs', 'rmdir', 'unlink', 'rename', 'renames',
              'replace', 'truncate', 'fork', 'forkpty', 'setuid', 'chmod', 'chown', 'fchmod', 'fchown', 'lchown',
              'chroot', 'fchdir', 'chdir', 'execv', 'execve', 'execvp', 'spawnv', 'popen'):
  setattr(os, _name, None)
shutil.rmtree = shutil.move = shutil.chown = None
subprocess.Popen = subprocess.run = subprocess.call = None
builtins.exit = builtins.quit = None
del _name
'''


def passes(program, timeout_s=3.0, memory_bytes=4 << 30):
  """Thread-safe: run several at once from a thread pool."""
  with tempfile.TemporaryDirectory() as cwd:
    proc = subprocess.Popen([sys.executable, '-I', '-c', GUARD.format(mem=memory_bytes) + program], cwd=cwd,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    try:
      return proc.wait(timeout=timeout_s) == 0
    except subprocess.TimeoutExpired:
      os.killpg(proc.pid, signal.SIGKILL)
      proc.wait()
      return False


CODE_STOP = ('\nclass', '\ndef', '\n#', '\nif', '\nprint')  # stop sequences of the Codex paper


@torch.no_grad()
def _code_eval(diffusion_model, config, logger, tokenizer):
  """pass@1 of one completion per problem of the data config (humaneval, opencoder-heldout): the completion, cut at
  the Codex stop sequences, runs between its prompt and the problem's test program in a sandboxed interpreter
  (passes) -> results.json."""
  logger.info('Starting code eval.')

  def score(example, answer):
    cut = min([answer.find(s) for s in CODE_STOP if s in answer],
              default=len(answer))
    completion = answer[:cut]
    program = example['prompt'] + completion + '\n' + example['test_program']
    return {'task_id': example.get('task_id'), 'completion': completion,
            'passed': passes(program, timeout_s=config.code.timeout)}

  out_dir = config.code.output_dir
  records = _sample_answers(diffusion_model, config, logger, tokenizer,
                            out_dir, score)
  if records is None:
    return
  results = {
    'pass@1': float(np.mean([rec['passed'] for rec in records])),
    'num_passed': int(sum(rec['passed'] for rec in records)),
    'num_total': len(records),
    'checkpoint': config.eval.checkpoint_path,
    'sampler': omegaconf.OmegaConf.to_container(config.sampler, resolve=True),
    'records': records}
  with open(os.path.join(out_dir, 'results.json'), 'w') as f:
    json.dump(results, f, indent=2)
  logger.info(f"pass@1: {100 * results['pass@1']:.2f}% "
              f"({results['num_passed']}/{len(records)}). "
              f'Saved to {out_dir}/results.json')