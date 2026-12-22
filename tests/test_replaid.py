"""RePlaid (`algo.RePlaid`, `noise_schedules.LearnedGamma`,
`samplers.RePlaidSampler`): Plaid's variance-preserving Gaussian diffusion on
unit-norm word embeddings, trained on the VDM NELBO with a learned schedule.

  * the schedule's shape runs monotonically from 0 to 1, its slope is its
    derivative, and alpha_t^2 + sigma_t^2 = 1;
  * the forward process and the output prior are the Gaussian ones, and the
    backbone reads the state at unit variance;
  * the NELBO is tight at the Bayes posterior (the three terms, the SNR'
    weight and the batch split together) and loosens away from it;
  * the schedule's shape is trained on the loss's second moment, its endpoints
    on the loss; self-correction rows can be kept out of the schedule;
  * the embeddings and the schedule have their own optimizer groups;
  * the sampler's step is the VDM posterior, it keeps the forward marginals,
    and the prefix is pinned;
  * on a GPU: the prompt reads its own table, and the model trains.

The self-correction contract shared with DUO / S-FLM / EFLM is in
`test_self_correction_models.py`.
"""
import math

import pytest
import torch

from conftest import REPO_ROOT  # noqa: F401  (repo root on sys.path)
import noise_schedules
from trainer import trainer_base
from test_hbfm import DEVICE, _NoMetrics, needs_gpu

OVERRIDES = [
  'algo=replaid', 'model=tiny-sphere-dit', '+model.embed_dim=16',
  '+model.prompt_embed=true', 'noise=learned-gamma', 'sampler=replaid',
  'data=sudoku', 'model.hidden_size=64', 'model.n_heads=4',
  'model.cond_dim=32', 'model.n_blocks=2', 'model.length=8',
  'model.dropout=0.0', 'loader.global_batch_size=4', 'loader.batch_size=4',
  'trainer.devices=1', 'trainer.num_nodes=1',
]


class _LossStd:
  def update(self, value):
    pass


def _build(monkeypatch, overrides=()):
  import algo
  import dataloader
  import hydra
  import main  # noqa: F401  registers the hydra resolvers
  monkeypatch.setattr(trainer_base.metrics, 'Metrics', _NoMetrics)
  with hydra.initialize(config_path='../configs', version_base=None):
    cfg = hydra.compose(config_name='config',
                        overrides=OVERRIDES + list(overrides))
  torch.manual_seed(0)
  model = algo.RePlaid(cfg, tokenizer=dataloader.get_tokenizer(cfg)).to(DEVICE)
  model.metrics.train_loss_std = model.metrics.valid_loss_std = _LossStd()
  return model


def _tokens(model, B=4):
  return torch.randint(0, model.vocab_size, (B, model.num_tokens), device=DEVICE)


def _constant_logits(monkeypatch, model, logits):
  """Replace the trunk by the same logits ([V] or 0) at every position."""
  def forward(x0, xt, sigma, context=None):
    return torch.zeros(*xt.shape[:2], model.vocab_size, device=xt.device) + logits
  monkeypatch.setattr(model.backbone, 'forward', forward)


# ---------------------------------------------------------------------------
# The learned schedule
# ---------------------------------------------------------------------------

def test_schedule_shape_is_monotone_from_zero_to_one_with_its_slope():
  torch.manual_seed(0)
  noise = noise_schedules.LearnedGamma(-3.0, 6.0)
  t = torch.linspace(0, 1, 201, dtype=torch.float64, requires_grad=True)
  shape, slope = noise.shape(t)
  assert shape[0].abs() < 1e-12 and (shape[-1] - 1).abs() < 1e-12
  assert (shape[1:] > shape[:-1]).all() and (slope > 0).all()
  autograd, = torch.autograd.grad(shape.sum(), t)
  assert torch.allclose(slope, autograd, atol=1e-10)


def test_schedule_is_variance_preserving_between_its_endpoints():
  torch.manual_seed(0)
  noise = noise_schedules.LearnedGamma(-3.0, 6.0)
  t = torch.linspace(0, 1, 11, dtype=torch.float64, requires_grad=True)
  gamma, dgamma = noise.gamma(t)
  assert torch.allclose(gamma[[0, -1]].float(), torch.tensor([-3.0, 6.0]))
  dalpha, alpha = noise(t)
  assert torch.allclose(alpha ** 2 + torch.sigmoid(gamma), torch.ones_like(alpha))
  autograd, = torch.autograd.grad(alpha.sum(), t)
  assert torch.allclose(dalpha, autograd, atol=1e-10)
  assert (dalpha < 0).all() and torch.allclose(dgamma, torch.autograd.grad(
    noise.gamma(t)[0].sum(), t)[0], atol=1e-10)


# ---------------------------------------------------------------------------
# Forward process, model input, output prior
# ---------------------------------------------------------------------------

def test_q_xt_is_the_gaussian_around_the_unit_norm_word(monkeypatch):
  model = _build(monkeypatch)
  x = _tokens(model)
  e = model.backbone.get_sphere_embeddings(x)
  assert torch.allclose(e.norm(dim=-1), torch.ones_like(e[..., 0]), atol=1e-6)
  alpha = torch.tensor([[0.9], [0.5], [0.1], [1.0]], device=DEVICE)
  torch.manual_seed(1)
  z = model.q_xt(x, alpha, False)
  torch.manual_seed(1)
  eps = torch.randn_like(e)
  expected = alpha[..., None] * e + (1 - alpha[..., None] ** 2).sqrt() * eps
  assert torch.allclose(z, expected, atol=1e-6)
  assert torch.allclose(z[3], e[3], atol=1e-6)                 # alpha = 1: clean
  torch.manual_seed(1)
  assert torch.equal(model.q_xt(x, alpha, True), eps)          # the prior N(0, I)


def test_the_backbone_reads_the_state_at_unit_variance(monkeypatch):
  model = _build(monkeypatch)
  seen = {}

  def forward(x0, xt, sigma, context=None):
    seen.update(xt=xt, sigma=sigma)
    return torch.zeros(*xt.shape[:2], model.vocab_size, device=xt.device)
  monkeypatch.setattr(model.backbone, 'forward', forward)
  gamma = torch.tensor([-3.0, 0.0, 2.0, 6.0], dtype=torch.float64, device=DEVICE)
  x = torch.randint(0, model.vocab_size, (4, 2048), device=DEVICE)  # many tokens per level
  context = model.context(gamma)
  z = model.q_xt(x, context.alpha, False)
  model.forward(xt=z, sigma=gamma, context=context)
  assert torch.equal(seen['sigma'], gamma)                     # gamma is the time signal
  variance = seen['xt'].square().mean(dim=(1, 2))              # per dimension
  assert torch.allclose(variance, torch.ones_like(variance), atol=0.05)


def test_output_prior_is_the_gaussian_likelihood_of_the_state(monkeypatch):
  model = _build(monkeypatch)
  x = _tokens(model)
  gamma = torch.tensor([-2.0, 0.0, 1.0, 3.0], dtype=torch.float64, device=DEVICE)
  context = model.context(gamma)
  z = model.q_xt(x, context.alpha, False)
  context.z_t = z
  logits = torch.randn(*x.shape, model.vocab_size, device=DEVICE)
  log_p = model._process_model_output(logits, None, None, context)
  E = model.word_directions()
  sq = (z[:, :, None, :] - context.alpha[..., None].float() * E).square().sum(-1)
  expected = (logits - sq / (2 * context.sigma.float() ** 2)).log_softmax(-1)
  assert torch.allclose(log_p, expected, atol=1e-4)
  context.r = 0.0                                              # before the warm-up: the logits alone
  assert torch.allclose(model._process_model_output(logits, None, None, context),
                        logits.log_softmax(-1), atol=1e-6)


def test_output_prior_is_ramped_in_only_while_training(monkeypatch):
  model = _build(monkeypatch, ['algo.output_prior_warmup_steps=5000'])
  seen = []
  context_fn = model.context
  monkeypatch.setattr(model, 'context', lambda *a, **k: (
    seen.append(a[3]), context_fn(*a, **k))[1])
  _constant_logits(monkeypatch, model, 0.0)
  x = _tokens(model)
  model.nll(x, None, trainer_base.TrainingContext(), train_mode=True)
  model.nll(x, None, trainer_base.TrainingContext(), train_mode=False)
  assert seen == [0.0, 1.0]                                    # global_step 0 / validation
  model = _build(monkeypatch, ['algo.output_prior_warmup_steps=0'])
  assert model._prior_ramp() == 1.0                            # fine-tuning


# ---------------------------------------------------------------------------
# The NELBO
# ---------------------------------------------------------------------------

def _sequence_losses(model, x, repeats):
  with torch.no_grad():
    return torch.cat([
      model.nll(x, None, trainer_base.TrainingContext())[0].mean(-1)
      for _ in range(repeats)])


def _summary(losses):
  return losses.mean().item(), losses.std().item() / math.sqrt(len(losses))


def test_nelbo_is_tight_at_the_bayes_posterior(monkeypatch):
  """A unigram over the words: q(v | z_t) is the softmax of log pi_v plus the
  output prior, so constant logits log pi make x_theta the Bayes posterior and
  the NELBO the entropy of pi (up to KL(q(z_1) || N(0, I)) < 1e-2 at gamma_1)."""
  model = _build(monkeypatch)
  torch.manual_seed(1)
  log_prior = torch.randn(model.vocab_size, device=DEVICE).log_softmax(-1)
  entropy = -(log_prior.exp() * log_prior).sum().item()
  B, L = 2048, model.num_tokens
  x = torch.multinomial(log_prior.exp(), B * L, replacement=True).view(B, L)

  _constant_logits(monkeypatch, model, log_prior)
  mean, se = _summary(_sequence_losses(model, x, repeats=8))
  assert abs(mean - entropy) < 4 * se + 0.01 * entropy, (mean, entropy, se)

  # Without the output prior the posterior ignores the state: the bound loosens.
  context_fn = model.context
  monkeypatch.setattr(model, 'context',
                      lambda g, p=None, m=None, r=1.0: context_fn(g, p, m, 0.0))
  worse, se_w = _summary(_sequence_losses(model, x, repeats=8))
  assert worse - entropy > 4 * math.hypot(se, se_w) + 0.05 * entropy, (worse, entropy)


def test_reconstruction_share_follows_the_two_losses_spread(monkeypatch):
  model = _build(monkeypatch)
  assert model._num_reconstruction(64, train_mode=True) == 1   # no statistics yet
  assert model._num_reconstruction(64, train_mode=False) == 8  # validation: 1 in 8
  # reconstruction: mean 1, std 1; diffusion: mean 0, std 3; bias correction 0.5
  model.loss_moments.copy_(torch.tensor([1.0, 2.0, 0.0, 9.0, 1.0]) * 0.5)
  assert model._num_reconstruction(64, train_mode=True) == 16
  model.loss_moments.copy_(torch.tensor([1.0, 100.0, 0.0, 0.0, 1.0]))
  assert model._num_reconstruction(64, train_mode=True) == 63  # one diffusion row at least


def test_training_updates_the_running_moments(monkeypatch):
  model = _build(monkeypatch)
  _constant_logits(monkeypatch, model, 0.0)
  x = _tokens(model, B=8)
  before = model.loss_moments.clone()
  loss, t = model.nll(x, None, trainer_base.TrainingContext(), train_mode=True)
  assert (t == 0).sum() == 1 and loss.dtype == torch.float32   # one reconstruction row
  decay = model.config.algo.split_ema
  assert torch.allclose(model.loss_moments[4], decay * before[4] + 1 - decay)
  assert (model.loss_moments[:4] != before[:4]).all()
  model.nll(x, None, trainer_base.TrainingContext(), train_mode=False)
  after = model.loss_moments.clone()
  model.nll(x, None, trainer_base.TrainingContext(), train_mode=False)
  assert torch.equal(model.loss_moments, after)                # not in validation


def _linear_trunk(monkeypatch, model):
  """A trunk whose logits depend on the state, hence on the schedule."""
  torch.manual_seed(5)
  A = torch.randn(model.backbone.embed_dim, model.vocab_size, device=DEVICE)
  monkeypatch.setattr(model.backbone, 'forward',
                      lambda x0, xt, sigma, context=None: xt @ A)


def _schedule_grads(model, x, context=None):
  for p in model.noise.parameters():
    p.grad = None
  torch.manual_seed(7)
  loss, t = model.nll(x, None, context or trainer_base.TrainingContext())
  return loss, t


def test_shape_minimises_the_variance_and_the_endpoints_the_loss(monkeypatch):
  model = _build(monkeypatch)
  _linear_trunk(monkeypatch, model)
  x = _tokens(model, B=16)
  noise = model.noise
  shape_params, ends = [noise.W1, noise.b1, noise.W2], [noise.gamma_0, noise.gamma_1]

  loss, t = _schedule_grads(model, x)
  loss.mean().backward()
  hooked = [p.grad.clone() for p in shape_params + ends]

  # The same draw without the hooks: the plain gradients of both objectives.
  monkeypatch.setattr(torch.Tensor, 'register_hook', lambda self, fn: None)
  loss, t2 = _schedule_grads(model, x)
  assert torch.equal(t, t2)
  recon = t == 0
  share = torch.where(recon, len(x) / recon.sum(), len(x) / (~recon).sum())
  per_seq = (loss.double().mean(-1) - model.prior_loss()) / share
  second_moment = (per_seq.square() * share).masked_fill(recon, 0.0).mean()
  of_variance = torch.autograd.grad(second_moment, shape_params, retain_graph=True)
  of_loss = torch.autograd.grad(loss.double().mean(), ends)
  for got, want in zip(hooked, list(of_variance) + list(of_loss)):
    assert torch.allclose(got.double(), want.double(), rtol=1e-3, atol=1e-7), (got, want)
  assert all(g.abs().max() > 0 for g in hooked)


def test_self_correction_rows_can_be_kept_out_of_the_schedule(monkeypatch):
  rows = torch.ones(8, dtype=torch.bool, device=DEVICE)
  for fit, trains in ((True, True), (False, False)):
    model = _build(monkeypatch, [f'training.self_correction_fit_schedule={fit}'])
    _linear_trunk(monkeypatch, model)
    x = _tokens(model, B=8)
    context = trainer_base.TrainingContext(
      bridge_target=(x + 1) % model.vocab_size, self_correction_rows=rows)
    loss, _ = _schedule_grads(model, x, context)
    loss.mean().backward()
    grad = model.noise.gamma_0.grad
    assert (grad is not None and grad.abs() > 0) == trains
    assert model.noise.gamma_1.grad.abs() > 0                  # the prior term stays


def test_embeddings_and_schedule_have_their_own_optimizer_groups(monkeypatch):
  model = _build(monkeypatch, ['optim.lr=3e-4', 'algo.embed_lr=1e-2'])
  rest, fast, ends = model._param_groups()
  assert 'lr' not in rest and fast['lr'] == ends['lr'] == 1e-2
  assert fast['weight_decay'] == 0.0 and ends['weight_decay'] == 0.1
  noise = model.noise
  assert {id(p) for p in fast['params']} == {id(p) for p in (
    model.backbone.sphere_embed.weight, noise.W1, noise.b1, noise.W2)}
  assert {id(p) for p in ends['params']} == {id(noise.gamma_0), id(noise.gamma_1)}
  assert any(p is model.backbone.prompt_embed.weight for p in rest['params'])
  grouped = [id(p) for g in (rest, fast, ends) for p in g['params']]
  assert sorted(grouped) == sorted(id(p) for p in model._get_parameters())


# ---------------------------------------------------------------------------
# The sampler
# ---------------------------------------------------------------------------

def _oracle(monkeypatch, model, x):
  """x_theta puts all its mass on the words x."""
  log_p = (50.0 * torch.nn.functional.one_hot(x, model.vocab_size)).log_softmax(-1)
  monkeypatch.setattr(model, 'forward', lambda **kwargs: log_p)


def test_sampler_step_is_the_vdm_posterior(monkeypatch):
  model = _build(monkeypatch)
  x = _tokens(model, B=4)
  _oracle(monkeypatch, model, x)
  e = model.word_directions()[x].double()
  state = model.sampler.init_state(model, len(x), num_steps=5)
  for k in range(3):
    z_t = state.xt.double().clone()
    torch.manual_seed(k)
    state = model.sampler.step(model, state)
    torch.manual_seed(k)
    eps = torch.randn_like(z_t)
    gamma_t, gamma_s = state.gammas[k], state.gammas[k + 1]
    a_t, a_s = torch.sigmoid(-gamma_t).sqrt(), torch.sigmoid(-gamma_s).sqrt()
    v_t, v_s = torch.sigmoid(gamma_t), torch.sigmoid(gamma_s)
    a_ts = a_t / a_s
    v_ts = v_t - a_ts ** 2 * v_s
    # q(z_s | z_t, x) of VDM (App. A.2), RePlaid Eq. 2
    mean = a_ts * v_s / v_t * z_t + a_s * v_ts / v_t * e
    std = (v_ts * v_s / v_t).sqrt()
    assert torch.allclose(state.xt.double(), mean + std * eps, atol=1e-5)
  assert state.nfe == 3


@pytest.mark.parametrize('kappa', [1.0, 0.5])
def test_sampler_keeps_the_forward_marginals(monkeypatch, kappa):
  model = _build(monkeypatch, [f'sampler.psi_kappa={kappa}', 'model.length=64'])
  x = _tokens(model, B=512)
  _oracle(monkeypatch, model, x)
  e = model.word_directions()[x].double()
  torch.manual_seed(3)
  state = model.sampler.init_state(model, len(x), num_steps=9)
  # Start on q_1(. | x) itself (the prior N(0, I) is only close to it).
  state.xt = model.q_xt(x, torch.sigmoid(-state.gammas[0]).sqrt(), False)
  for k in range(1, 8):
    state = model.sampler.step(model, state)
    alpha = torch.sigmoid(-state.gammas[k]).sqrt()
    residual = state.xt.double() - alpha * e                   # sigma_t eps under q_t(. | x)
    assert residual.mean().abs() < 0.01
    assert abs(residual.var().item() / (1 - alpha ** 2).item() - 1) < 0.02, k
    along = (residual * e).sum(-1).mean()                      # no drift along the word
    assert along.abs() < 0.03


def test_sampler_reads_out_the_argmax_and_pins_the_prefix(monkeypatch):
  import samplers
  model = _build(monkeypatch)
  x = _tokens(model, B=4)
  _oracle(monkeypatch, model, x)
  prefix = (x[:, :3] + 1) % model.vocab_size
  lengths = torch.full((4,), 3, device=DEVICE)
  out, meta = samplers.run_sampler(model.sampler, model, 4, num_steps=6,
                                   prefix_tokens=prefix, prefix_lengths=lengths)
  assert torch.equal(out[:, :3], prefix) and torch.equal(out[:, 3:], x[:, 3:])
  assert meta['nfe'] == 6                                      # steps = network evaluations


def test_top_k_velocity_one_moves_toward_the_argmax_word(monkeypatch):
  model = _build(monkeypatch, ['sampler.top_k_velocity=1'])
  x = _tokens(model, B=4)
  torch.manual_seed(2)
  soft = torch.randn(*x.shape, model.vocab_size, device=DEVICE).log_softmax(-1)
  monkeypatch.setattr(model, 'forward', lambda **kwargs: soft)
  state = model.sampler.init_state(model, 4, num_steps=4)
  z_t = state.xt.double().clone()
  torch.manual_seed(0)
  state = model.sampler.step(model, state)
  torch.manual_seed(0)
  eps = torch.randn_like(z_t)
  gamma_t, gamma_s = state.gammas[0], state.gammas[1]
  a_t, a_s = torch.sigmoid(-gamma_t).sqrt(), torch.sigmoid(-gamma_s).sqrt()
  c = -torch.expm1(gamma_s - gamma_t)
  e = model.word_directions()[soft.argmax(-1)].double()
  expected = (1 - c) * a_s / a_t * z_t + c * a_s * e + (c * (1 - a_s ** 2)).sqrt() * eps
  assert torch.allclose(state.xt.double(), expected, atol=1e-5)


# ---------------------------------------------------------------------------
# The real backbone (GPU)
# ---------------------------------------------------------------------------

@needs_gpu
def test_prompt_positions_read_their_own_table(monkeypatch):
  model = _build(monkeypatch)
  with torch.no_grad():
    for p in model.backbone.parameters():
      p.add_(0.05 * torch.randn_like(p))
  model.backbone.eval()
  x = _tokens(model)
  valid = torch.ones_like(x)
  valid[:, :3] = 0
  gamma = torch.zeros(len(x), dtype=torch.float64, device=DEVICE)
  context = model.context(gamma, x, ~valid.bool())
  z = model.q_xt(x, context.alpha, False, valid_tokens=valid)
  with torch.no_grad():
    base = model.forward(xt=z, sigma=gamma, context=context)
    moved = z.clone()
    moved[:, :3] = torch.randn_like(moved[:, :3])              # the state there is not read
    assert torch.allclose(model.forward(xt=moved, sigma=gamma, context=context)[:, 3:],
                          base[:, 3:], atol=1e-4)
    other = model.context(gamma, (x + 1) % model.vocab_size, ~valid.bool())
    assert not torch.allclose(model.forward(xt=z, sigma=gamma, context=other)[:, 3:],
                              base[:, 3:], atol=1e-4)          # the prompt's words are


@needs_gpu
def test_loss_trains_every_part_under_bf16(monkeypatch):
  model = _build(monkeypatch, ['algo.output_prior_warmup_steps=0'])
  with torch.no_grad():
    for p in model.backbone.parameters():
      p.add_(0.05 * torch.randn_like(p))
  x = _tokens(model, B=8)
  valid = torch.ones_like(x)
  valid[:, :3] = 0
  model.train()
  with torch.autocast('cuda', dtype=torch.bfloat16):
    loss = model._loss(x, valid, train_mode=True).loss
  loss.backward()
  assert torch.isfinite(loss)
  for name, p in list(model.backbone.named_parameters()) + list(model.noise.named_parameters()):
    assert p.grad is not None and torch.isfinite(p.grad).all(), name
  for p in (model.backbone.sphere_embed.weight, model.backbone.prompt_embed.weight,
            model.noise.gamma_0, model.noise.gamma_1, model.noise.W1):
    assert p.grad.abs().max() > 0


@needs_gpu
def test_sampler_runs_on_the_real_backbone(monkeypatch):
  import samplers
  model = _build(monkeypatch, ['sampler.psi_kappa=0.9'])
  model.backbone.eval()
  x = _tokens(model)
  lengths = torch.full((len(x),), 3, device=DEVICE)
  with torch.no_grad():
    out, meta = samplers.run_sampler(model.sampler, model, len(x), num_steps=8,
                                     prefix_tokens=x[:, :3], prefix_lengths=lengths)
  assert out.shape == x.shape and out.dtype == torch.long
  assert torch.equal(out[:, :3], x[:, :3]) and meta['nfe'] == 8


# ---------------------------------------------------------------------------
# Closed forms the tightness test is too loose for
# ---------------------------------------------------------------------------

def test_prior_loss_is_the_kl_of_the_noisy_end_to_the_prior(monkeypatch):
  model = _build(monkeypatch, ['noise.gamma_1=1.5'])            # far from pure noise: a KL of order 0.2
  e = model.word_directions()[:1].double()
  gamma_1 = model.noise.gamma_1.double().detach()
  q = torch.distributions.Normal(torch.sigmoid(-gamma_1).sqrt() * e, torch.sigmoid(gamma_1).sqrt())
  kl = torch.distributions.kl_divergence(q, torch.distributions.Normal(torch.zeros_like(e), 1.0)).sum()
  assert kl > 0.1 and torch.allclose(model.prior_loss(), kl, atol=1e-9)


def test_sampler_redraws_around_the_predicted_word_at_kappa_zero(monkeypatch):
  """Psi at kappa 0, top_k_velocity 1: the DDPM step is replaced by a forward
  draw around the argmax word at the next noise level."""
  import samplers
  model = _build(monkeypatch, ['sampler.psi_kappa=0.0', 'sampler.top_k_velocity=1'])
  torch.manual_seed(1)
  soft = torch.randn(4, model.num_tokens, model.vocab_size, device=DEVICE).log_softmax(-1)
  monkeypatch.setattr(model, 'forward', lambda **kwargs: soft)
  state = model.sampler.init_state(model, 4, num_steps=5)
  alpha_s = torch.sigmoid(-state.gammas[1]).sqrt()
  torch.manual_seed(2)
  state = model.sampler.step(model, state)
  torch.manual_seed(2)
  step = torch.randn_like(state.xt, dtype=torch.float64)       # the DDPM step's own noise comes first
  expected = samplers.psi_redraw(model, step, soft.double(), alpha_s, 0.0, top_k=1)
  assert torch.allclose(state.xt.double(), expected, atol=1e-6)
