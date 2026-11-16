"""Self-correction training of HBFM (`training.self_correction`,
experiments/hbfm_self_corr_sudoku): the bridge runs toward the model's own
prediction f_theta(z_0), the CE stays against the data.

  * the prediction is the argmax at the sampler's t = 0 state, without dropout,
    and the prompt keeps its words;
  * `nll` noises toward `context.bridge_target` and scores the data;
  * only training uses it, and only with the flag on;
  * the trunk still trains after the no-grad prediction pass under bf16
    autocast, and the curvature readout does not.

They need a GPU (the DiT's flash_attn kernels), like `test_hbfm.py`.
"""
import torch

from test_hbfm import DEVICE, _alpha_at_heat_time, _build_model, _tokens, needs_gpu
from trainer import trainer_base

SELF_CORR = ['training.self_correction=True']


class _LossStd:
  def update(self, value):
    pass


def _valid(model, x, prompt_len=3):
  valid = torch.ones_like(x)
  valid[:, :prompt_len] = 0
  return valid


def _train_loss(model, x, valid):
  """`_loss` as Lightning runs it: the training path under bf16 autocast."""
  model.metrics.train_loss_std = _LossStd()
  model.train()
  with torch.autocast('cuda', dtype=torch.bfloat16):
    return model._loss(x, valid, train_mode=True).loss


def _grow_residual(model):
  """A non-zero readout, so that the prediction is not the horosphere term and the loss reaches
  the trunk."""
  torch.nn.init.normal_(model.backbone.output_layer.linear.weight, std=0.1)


@needs_gpu
def test_prediction_is_the_argmax_at_the_origin_without_dropout(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR + ['model.dropout=0.5'])
  _grow_residual(model)
  x = _tokens(model, B=4)
  valid = _valid(model, x)
  model.train()
  first, second = (model.predict_from_origin(x, valid) for _ in range(2))
  assert model.backbone.training                         # the mode is restored
  assert torch.equal(first, second)                      # no dropout
  assert torch.equal(first[:, :3], x[:, :3])             # the prompt keeps its words
  model.eval()
  origin = model._clean_state(x) * (valid == 0).unsqueeze(-1)
  assert (origin[:, 3:] == 0).all() and (origin[:, :3] != 0).any()
  log_p = model.forward(xt=origin, sigma=torch.zeros(4, device=DEVICE))
  assert torch.equal(first[:, 3:], log_p.argmax(-1)[:, 3:])


@needs_gpu
def test_nll_noises_toward_the_target_and_scores_the_data(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR)
  x = _tokens(model, B=4)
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
  assert seen['bridged'] is None                         # default: the data bridge


@needs_gpu
def test_soft_prediction_is_the_softmax_weighted_sum_of_the_normalized_embeddings(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR + ['training.self_correction_target=softmax'])
  _grow_residual(model)
  x = _tokens(model, B=4)
  valid = _valid(model, x)
  directions = model.word_directions()
  assert torch.allclose(directions.split(3, dim=-1)[0].norm(dim=-1),
                        torch.ones(model.vocab_size, dtype=torch.float64, device=DEVICE))
  soft = model.predict_from_origin(x, valid, directions)
  model.eval()
  log_p = model.forward(xt=model._origin_state(x, valid), sigma=torch.zeros(4, device=DEVICE))
  expected = (log_p.exp().double().unsqueeze(-1) * directions).sum(-2)
  assert soft.shape == (4, 8, model.backbone.embed_dim)
  assert torch.allclose(soft, expected, atol=1e-5)


@needs_gpu
def test_a_word_direction_as_soft_target_is_the_bridge_to_that_word(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR)
  x = _tokens(model, B=4)
  word = (x + 1) % model.vocab_size
  valid = _valid(model, x)
  alpha = _alpha_at_heat_time(model, 4, 0.7)
  soft = model.word_directions()[word]
  for curvature in (None, torch.full(x.shape, 0.5, dtype=torch.float64, device=DEVICE)):
    torch.manual_seed(5)
    by_word, _ = model.q_xt(x, alpha, False, valid_tokens=valid, curvature=curvature, target=word)
    torch.manual_seed(5)
    by_direction, _ = model.q_xt(x, alpha, False, valid_tokens=valid, curvature=curvature, target=soft)
    assert torch.allclose(by_direction, by_word, atol=1e-5)
    assert torch.equal(by_direction[:, :3], model._clean_state(x)[:, :3])   # the prompt stays on its words


@needs_gpu
def test_only_training_with_the_flag_uses_the_prediction(monkeypatch):
  calls = []
  for overrides, train_mode, expected in [(SELF_CORR, True, 1), (SELF_CORR, False, 0), ([], True, 0)]:
    model, _ = _build_model(monkeypatch, overrides)
    model.metrics.train_loss_std = model.metrics.valid_loss_std = _LossStd()
    predict = model.predict_from_origin
    monkeypatch.setattr(model, 'predict_from_origin', lambda *a: (calls.append(1), predict(*a))[1])
    x = _tokens(model, B=4)
    calls.clear()
    model._loss(x, _valid(model, x), train_mode=train_mode)
    assert len(calls) == expected


@needs_gpu
def test_trunk_trains_after_the_prediction_pass_and_curvature_does_not(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR + ['algo.curvature_bound=4.0'])
  _grow_residual(model)
  x = _tokens(model, B=4)
  _train_loss(model, x, _valid(model, x)).backward()
  trunk = model.backbone.blocks[0].adaLN_modulation.bias.grad
  assert torch.isfinite(trunk).all() and trunk.abs().max() > 0
  curvature = [p.grad for p in model.backbone.curvature_layer.parameters()]
  assert all(g is not None and (g == 0).all() for g in curvature)    # DDP sees it, Adam does not move it


def test_gamma_rises_along_a_half_cosine_between_the_ramp_steps(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR + ['training.self_correction_gamma=0.8',
                                                     'training.self_correction_ramp=[100,300]'])
  for step, gamma in {0: 0.0, 99: 0.0, 100: 0.0, 200: 0.4, 300: 0.8, 5000: 0.8}.items():
    monkeypatch.setattr(type(model), 'global_step', property(lambda self, s=step: s))
    assert abs(model.self_correction_gamma() - gamma) < 1e-12
  model, _ = _build_model(monkeypatch, SELF_CORR)
  assert model.self_correction_gamma() == 1.0             # default: every sequence, from step 0


@needs_gpu
def test_a_share_gamma_of_the_sequences_runs_toward_the_prediction_the_rest_toward_the_data(monkeypatch):
  for mode in ('argmax', 'softmax'):
    model, _ = _build_model(monkeypatch, SELF_CORR + ['training.self_correction_gamma=0.5',
                                                       f'training.self_correction_target={mode}'])
    _grow_residual(model)
    x = _tokens(model, B=8)
    valid = _valid(model, x)
    model.train()
    target, rows = model._self_correction_target(x, valid)
    assert rows.sum() == 4
    expected = model.predict_from_origin(x, valid, model.word_directions() if mode == 'softmax' else None)
    if mode == 'softmax':
      assert torch.allclose(target[rows], expected[rows], atol=1e-5)
      assert torch.equal(target[~rows], model.word_embedding[x[~rows]].double())
      # an embedding row is the bridge to its word
      alpha = _alpha_at_heat_time(model, 8, 0.7)
      torch.manual_seed(5)
      by_word, _ = model.q_xt(x, alpha, False, valid_tokens=valid, target=x)
      torch.manual_seed(5)
      by_row, _ = model.q_xt(x, alpha, False, valid_tokens=valid, target=model.word_embedding[x].double())
      assert torch.allclose(by_row, by_word, atol=1e-5)
    else:
      assert torch.equal(target[rows], expected[rows]) and torch.equal(target[~rows], x[~rows])


def test_gamma_zero_keeps_the_data_bridge_without_a_prediction_pass(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR + ['training.self_correction_gamma=0.0'])
  monkeypatch.setattr(model, 'predict_from_origin', lambda *a: 1 / 0)
  x = _tokens(model, B=4)
  target, rows = model._self_correction_target(x, _valid(model, x))
  assert target is None and not rows.any()


@needs_gpu
def test_curvature_trains_on_the_data_bridge_sequences_of_a_mixed_batch(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR + ['algo.curvature_bound=4.0', 'training.self_correction_gamma=0.5'])
  _grow_residual(model)
  x = _tokens(model, B=4)
  seen = {}
  hook = torch.Tensor.register_hook
  monkeypatch.setattr(torch.Tensor, 'register_hook',
                      lambda t, fn: hook(t, lambda g: seen.setdefault('grad', fn(g))))
  _train_loss(model, x, _valid(model, x)).backward()
  rows = seen['grad'].abs().sum(-1) > 0
  assert rows.sum() == 2                                  # the two data-bridge sequences
  curvature = [p.grad for p in model.backbone.curvature_layer.parameters()]
  assert any(g.abs().max() > 0 for g in curvature)


def test_random_target_puts_wrong_digits_on_blank_cells_only(monkeypatch):
  model, _ = _build_model(monkeypatch, SELF_CORR + ['training.self_correction_target=random'])
  tok = model.tokenizer
  row = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9] * 9)
  grid = torch.cat([torch.cat([row[i:i + 9], torch.tensor([tok.row_separator_id])]) for i in range(0, 81, 9)])[:-1]
  puzzle = grid.clone()
  blank_cells = (grid != tok.row_separator_id) & (torch.arange(len(grid)) % 2 == 0)
  puzzle[blank_cells] = tok.empty_token_id
  bos = torch.tensor([tok.bos_token_id])
  x = torch.cat([bos, puzzle, bos, grid]).repeat(2000, 1).to(DEVICE)
  target = model.random_wrong_target(x)
  changed = target != x
  blank = torch.zeros_like(x, dtype=torch.bool)
  blank[:, tok.prompt_len:] = blank_cells.to(DEVICE)
  assert not changed[~blank].any()                       # clues, separators and the prompt keep their words
  assert ((target[changed] >= 1) & (target[changed] <= 9)).all()
  assert abs(changed[blank].float().mean().item() - model.config.training.self_correction_wrong_rate) < 0.01
  assert len(target[changed & (x == 5)].unique()) == 8   # uniform over the other digits
  assert 5 not in target[changed & (x == 5)]
