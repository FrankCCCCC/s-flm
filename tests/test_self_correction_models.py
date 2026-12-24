"""Self-correction training of DUO, S-FLM, EFLM and RePlaid (`training.self_correction`):
the bridge runs toward the model's own prediction f_theta(z_0) at the state its
sampler starts from (pure noise at the noisiest trained time, the prompt
pinned), the loss stays against the data. HBFM's tests: `test_self_correction.py`.

  * the start state is pure noise with the prompt pinned; the prediction is
    its argmax without dropout, the prompt keeping its words;
  * the softmax target is a word drawn from the softmax (DUO) or the softmax-
    weighted sum of the words' points (S-FLM, EFLM);
  * `q_xt` runs toward a target (words, or raw embeddings mapped like a
    word's), the prompt pinned to the data; `nll` scores the data;
  * `_loss` predicts only in training with the flag on, and every target trains;
  * `training.self_correction_origin_t` < 1 predicts from the data bridge instead;
  * off Sudoku the random target puts wrong words on the answer positions;
  * the wrong_random target does so only where the prediction is wrong.

They need a GPU (the DiT's flash_attn kernels), like `test_hbfm.py`.
"""
import pytest
import torch

from test_hbfm import DEVICE, _NoMetrics, needs_gpu
from trainer import trainer_base

MODELS = {
  'duo': ('DUO_BASE', ['algo=duo-base', 'model=tiny', 'sampler=ancestral', 'noise=log-linear']),
  'sfm': ('SFM', ['algo=sfm', 'model=tiny-sphere-dit', 'sampler=sfm', 'noise=log-linear']),
  'eflm': ('EFLM', ['algo=eflm', 'model=tiny-sphere-dit', 'sampler=eflm', 'noise=log-linear',
                    'algo.rho_min=1.0', 'algo.rho_max=3.0']),
  'eflm-gaussian': ('EFLM', ['algo=eflm', 'model=tiny-sphere-dit', 'sampler=eflm', 'noise=log-linear',
                             'algo.rho_min=1.0', 'algo.rho_max=3.0',
                             'algo.forward_type=gaussian']),
  'replaid': ('RePlaid', ['algo=replaid', 'model=tiny-sphere-dit', 'sampler=replaid',
                          'noise=learned-gamma', '+model.embed_dim=16',
                          '+model.prompt_embed=true']),
}
COMMON = [
  'data=sudoku', 'training.self_correction=True',
  'model.hidden_size=64', 'model.n_heads=4', 'model.cond_dim=32',
  'model.n_blocks=2', 'model.length=8', 'model.dropout=0.0',
  'loader.global_batch_size=4', 'loader.batch_size=4',
  'trainer.devices=1', 'trainer.num_nodes=1',
]
PROMPT = 3


class _LossStd:
  def update(self, value):
    pass


def _build(monkeypatch, name, overrides=()):
  import algo
  import dataloader
  import hydra
  import main  # noqa: F401  registers the hydra resolvers
  monkeypatch.setattr(trainer_base.metrics, 'Metrics', _NoMetrics)
  cls, model_overrides = MODELS[name]
  with hydra.initialize(config_path='../configs', version_base=None):
    cfg = hydra.compose(config_name='config',
                        overrides=model_overrides + COMMON + list(overrides))
  torch.manual_seed(0)
  model = getattr(algo, cls)(cfg, tokenizer=dataloader.get_tokenizer(cfg)).to(DEVICE)
  with torch.no_grad():  # off the zero-initialized readout: distinct, non-uniform posteriors
    for p in model.backbone.parameters():
      p.add_(0.05 * torch.randn_like(p))
  model.metrics.train_loss_std = model.metrics.valid_loss_std = _LossStd()
  return model


def _tokens(model, B=4):
  return torch.randint(0, model.vocab_size, (B, model.num_tokens), device=DEVICE)


def _valid(x):
  valid = torch.ones_like(x)
  valid[:, :PROMPT] = 0
  return valid


def _clean_alpha(model, B):
  """alpha_t at the clean end of the bridge (0 when alpha_t = 1 is the noisy end)."""
  clean = 0.0 if getattr(model, 'invert_time_convention', False) else 1.0
  return torch.full((B, 1), clean, device=DEVICE)


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_the_start_state_is_pure_noise_with_the_prompt_pinned(monkeypatch, name):
  model = _build(monkeypatch, name)
  x = _tokens(model)
  valid = _valid(x)
  other = x.clone()
  other[:, PROMPT:] = (other[:, PROMPT:] + 1) % model.vocab_size
  torch.manual_seed(1)
  start = model._sampler_start(x, valid)['xt']
  torch.manual_seed(1)
  assert torch.equal(model._sampler_start(other, valid)['xt'], start)   # no trace of the answer
  clean = model.q_xt(x, _clean_alpha(model, len(x)), False, valid_tokens=valid)
  assert torch.equal(start[:, :PROMPT], clean[:, :PROMPT])               # the prompt, clean


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_prediction_is_the_argmax_at_the_start_state_without_dropout(monkeypatch, name):
  model = _build(monkeypatch, name, ['model.dropout=0.5'])
  x = _tokens(model)
  valid = _valid(x)
  model.train()
  torch.manual_seed(2)
  prediction = model.predict_from_origin(x, valid)
  assert model.backbone.training                                          # the mode is restored
  torch.manual_seed(2)
  start = model._sampler_start(x, valid)
  model.eval()
  with torch.no_grad():
    log_p = model.forward(**start)
  assert torch.equal(prediction[:, :PROMPT], x[:, :PROMPT])               # the prompt keeps its words
  assert torch.equal(prediction[:, PROMPT:], log_p.argmax(-1)[:, PROMPT:])


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_softmax_target_is_a_drawn_word_or_the_weighted_sum_of_the_words(monkeypatch, name):
  model = _build(monkeypatch, name)
  x = _tokens(model)
  valid = _valid(x)
  torch.manual_seed(3)
  soft = model.predict_from_origin(x, valid, soft=True)
  torch.manual_seed(3)
  start = model._sampler_start(x, valid)
  with torch.no_grad():
    p = model.forward(**start).exp()
  if name == 'duo':
    assert soft.dtype == x.dtype and soft.shape == x.shape
    probs = torch.softmax(torch.randn(model.vocab_size, device=DEVICE), -1)
    draws = model._soft_target(probs.expand(20000, 1, -1))
    freq = torch.bincount(draws.flatten(), minlength=model.vocab_size) / draws.numel()
    assert (freq - probs).abs().max() < 0.02                              # drawn from the softmax
  else:
    directions = model.word_directions()
    assert not directions.requires_grad
    assert torch.allclose(soft, p.to(directions.dtype) @ directions, atol=1e-5)


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_q_xt_runs_toward_the_target_with_the_prompt_pinned(monkeypatch, name):
  model = _build(monkeypatch, name)
  x = _tokens(model)
  valid = _valid(x)
  target = (x + 1) % model.vocab_size
  clean = _clean_alpha(model, len(x))
  answered = torch.where(valid.bool(), target, x)      # the data with the target's answer
  assert torch.allclose(model.q_xt(x, clean, False, valid_tokens=valid, target=target),
                        model.q_xt(answered, clean, False, valid_tokens=valid), atol=1e-6)
  if name == 'duo':
    return
  # A raw embedding row is mapped like its word: the data rows of a mixed softmax batch.
  for alpha in (clean, torch.full_like(clean, 0.5)):
    torch.manual_seed(4)
    by_word = model.q_xt(x, alpha, False, valid_tokens=valid, target=target)
    torch.manual_seed(4)
    by_row = model.q_xt(x, alpha, False, valid_tokens=valid,
                        target=model.word_embedding[target].detach())
    assert torch.allclose(by_row, by_word, atol=1e-5)


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_nll_noises_toward_the_target_and_scores_the_data(monkeypatch, name):
  model = _build(monkeypatch, name)
  x = _tokens(model)
  target = (x + 1) % model.vocab_size
  seen = {}
  q_xt, nll_per_token = model.q_xt, model.nll_per_token
  monkeypatch.setattr(model, 'q_xt', lambda *a, **k: (
    seen.update(bridged=k['target']), q_xt(*a, **k))[1])
  monkeypatch.setattr(model, 'nll_per_token', lambda **k: (
    seen.update(scored=k['x0']), nll_per_token(**k))[1])
  model.nll(x, None, trainer_base.TrainingContext(bridge_target=target))
  assert torch.equal(seen['bridged'], target) and torch.equal(seen['scored'], x)
  model.nll(x, None, trainer_base.TrainingContext())
  assert seen['bridged'] is None                                          # default: the data bridge


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_only_training_with_the_flag_uses_the_prediction(monkeypatch, name):
  for overrides, train_mode, expected in [([], True, 1), ([], False, 0),
                                          (['training.self_correction=False'], True, 0)]:
    model = _build(monkeypatch, name, overrides)
    calls = []
    predict = model.predict_from_origin
    monkeypatch.setattr(model, 'predict_from_origin',
                        lambda *a, **k: (calls.append(1), predict(*a, **k))[1])
    x = _tokens(model)
    model._loss(x, _valid(x), train_mode=train_mode)
    assert len(calls) == expected


@needs_gpu
@pytest.mark.parametrize('mode', ['argmax', 'softmax', 'random', 'wrong_random'])
@pytest.mark.parametrize('name', MODELS)
def test_every_target_trains_the_model(monkeypatch, name, mode):
  model = _build(monkeypatch, name, [f'training.self_correction_target={mode}'])
  monkeypatch.setattr(model, 'tokenizer', None)   # the text version of the random target
  x = _tokens(model)
  model.train()
  with torch.autocast('cuda', dtype=torch.bfloat16):
    loss = model._loss(x, _valid(x), train_mode=True).loss
  loss.backward()
  assert torch.isfinite(loss)
  grads = [p.grad for p in model.backbone.parameters() if p.grad is not None]
  assert grads and all(torch.isfinite(g).all() for g in grads)
  assert any(g.abs().max() > 0 for g in grads)


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_a_mixed_softmax_batch_keeps_the_data_on_its_rows(monkeypatch, name):
  model = _build(monkeypatch, name, ['training.self_correction_gamma=0.5',
                                     'training.self_correction_target=softmax'])
  x = _tokens(model, B=8)
  target, rows = model._self_correction_target(x, _valid(x))
  assert rows.sum() == 4
  if name == 'duo':
    assert target.dtype == x.dtype and torch.equal(target[~rows], x[~rows])
  else:
    assert torch.equal(target[~rows], model.word_embedding[x[~rows]].to(target.dtype))


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_origin_t_below_one_predicts_from_the_data_bridge(monkeypatch, name):
  model = _build(monkeypatch, name, ['training.self_correction_origin_t=0.25'])
  x = _tokens(model)
  valid = _valid(x)
  other = x.clone()
  other[:, PROMPT:] = (other[:, PROMPT:] + 1) % model.vocab_size
  torch.manual_seed(1)
  start = model._self_correction_start(x, valid)
  torch.manual_seed(1)
  assert not torch.equal(model._self_correction_start(other, valid)['xt'], start['xt'])   # a trace of the answer
  torch.manual_seed(1)
  prediction = model.predict_from_origin(x, valid)
  with torch.no_grad():
    log_p = model.forward(**start)
  assert torch.equal(prediction[:, PROMPT:], log_p.argmax(-1)[:, PROMPT:])


@needs_gpu
@pytest.mark.parametrize('name', ['duo', 'sfm'])
def test_tau_keeps_the_self_correction_rows_at_times_up_to_tau(monkeypatch, name):
  model = _build(monkeypatch, name, ['training.self_correction_tau=0.25'])
  t = torch.linspace(1e-3, 1, 64, device=DEVICE)
  rows = torch.arange(64, device=DEVICE) % 2 == 0
  out = model._self_correction_times(t, trainer_base.TrainingContext(self_correction_rows=rows))
  u = out if getattr(model, 'invert_time_convention', False) else 1 - out   # 0 = noise, 1 = data
  assert (u[rows] <= 0.25 + 1e-6).all() and u[rows].max() > 0.2          # rescaled into [0, tau]
  assert torch.equal(out[~rows], t[~rows])                                # the data rows keep their times
  assert torch.equal(model._self_correction_times(t, trainer_base.TrainingContext()), t)
  calls = []
  times = model._self_correction_times
  monkeypatch.setattr(model, '_self_correction_times', lambda t, c: (calls.append(c), times(t, c))[1])
  x = _tokens(model)
  model.nll(x, None, trainer_base.TrainingContext(bridge_target=x, self_correction_rows=rows[:len(x)]))
  assert len(calls) == 1                                                  # nll draws its times through it


@needs_gpu
def test_random_target_off_sudoku_puts_wrong_words_on_the_answer_only(monkeypatch):
  model = _build(monkeypatch, 'duo', ['training.self_correction_target=random'])
  monkeypatch.setattr(model, 'tokenizer', None)   # not a SudokuTokenizer
  x = _tokens(model, B=4000)
  valid = _valid(x)
  target = model.random_wrong_target(x, valid)
  changed = target != x
  assert not changed[valid == 0].any()                                    # the prompt keeps its words
  rate = model.config.training.self_correction_wrong_rate
  assert abs(changed[valid == 1].float().mean().item() - rate) < 0.01
  replaced = target[changed & (x == 0)]
  counts = torch.bincount(replaced, minlength=model.vocab_size)
  assert counts[0] == 0 and (counts[1:] > 0).all()                        # any other word, never itself


@needs_gpu
@pytest.mark.parametrize('name', MODELS)
def test_wrong_random_target_corrupts_the_wrongly_predicted_blank_cells_only(monkeypatch, name):
  model = _build(monkeypatch, name, ['training.self_correction_target=wrong_random',
                                     'training.self_correction_wrong_rate=0.3'])
  tok = model.tokenizer
  row = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9] * 9)
  grid = torch.cat([torch.cat([row[i:i + 9], torch.tensor([tok.row_separator_id])]) for i in range(0, 81, 9)])[:-1]
  blank_cells = (grid != tok.row_separator_id) & (torch.arange(len(grid)) % 2 == 0)
  puzzle = torch.where(blank_cells, tok.empty_token_id, grid)
  bos = torch.tensor([tok.bos_token_id])
  x = torch.cat([bos, puzzle, bos, grid]).repeat(2000, 1).to(DEVICE)
  blank = torch.zeros_like(x, dtype=torch.bool)
  blank[:, tok.prompt_len:] = blank_cells.to(DEVICE)
  missed = torch.rand(x.shape, device=DEVICE) < 0.5                       # wrong on clues and separators too
  prediction = torch.where(missed, x % 9 + 1, x)
  missed = prediction != x
  monkeypatch.setattr(model, 'predict_from_origin', lambda *a: prediction)
  target, _ = model._self_correction_target(x, torch.ones_like(x))
  changed = target != x
  assert not changed[~(blank & missed)].any()                             # right cells, clues, separators keep the data
  assert abs(changed[blank & missed].float().mean().item() - 0.3) < 0.01
  assert ((target[changed] >= 1) & (target[changed] <= 9)).all()
  assert len(target[changed & (x == 5)].unique()) == 8                    # any wrong digit, not only the predicted one
