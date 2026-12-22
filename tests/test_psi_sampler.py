"""Psi-samplers (Sahoo et al., The Diffusion Duality, Chapter II; `samplers.Psi`,
`samplers.psi_redraw`): each token keeps the sampler's own step with
probability kappa_t and is otherwise drawn afresh from the forward marginal
q_s(. | x_hat), x_hat drawn from the model's posterior of the clean word.

  * kappa_t: 1 by default (the plain sampler), a constant, or the paper's
    ReMDM-equivalent rescale schedule;
  * the redraw: kept at kappa 1, the forward marginal around a posterior draw
    (or, with top_k = 1, around the argmax word) at kappa 0;
  * DUO: one step has the distribution of the paper's Eq. 12;
  * DUO, S-FLM, EFLM: with the true word as the prediction, every step keeps
    the forward marginal q_t(. | x), at any kappa (Suppl. A.2; for the two
    flow models this is our extension). RePlaid: `test_replaid.py`.

The denoiser is stubbed, so no test needs a GPU.
"""
import pytest
import torch

from conftest import REPO_ROOT  # noqa: F401  (repo root on sys.path)
import samplers
from trainer import trainer_base
from test_hbfm import DEVICE, _NoMetrics

MODELS = {
  'duo': ('DUO_BASE', ['algo=duo-base', 'model=tiny', 'sampler=ancestral']),
  'sfm': ('SFM', ['algo=sfm', 'model=tiny-sphere-dit', 'sampler=sfm',
                  'algo.invert_time_convention=false']),
  'eflm': ('EFLM', ['algo=eflm', 'model=tiny-sphere-dit', 'sampler=eflm',
                    'algo.invert_time_convention=false',
                    'algo.rho_min=2.0', 'algo.rho_max=2.0']),
}
COMMON = [
  'data=sudoku', 'model.hidden_size=64', 'model.n_heads=4', 'model.cond_dim=32',
  'model.n_blocks=2', 'model.length=8', 'model.dropout=0.0',
  'loader.global_batch_size=4', 'loader.batch_size=4',
  'trainer.devices=1', 'trainer.num_nodes=1',
]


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
  return getattr(algo, cls)(cfg, tokenizer=dataloader.get_tokenizer(cfg)).to(DEVICE)


def _predict(monkeypatch, model, log_p):
  """The denoiser returns log_p ([B, L, V]) at every call."""
  monkeypatch.setattr(model, 'forward', lambda **kwargs: log_p)


def _one_hot_log_p(model, x):
  return (50.0 * torch.nn.functional.one_hot(x, model.vocab_size)).log_softmax(-1)


# ---------------------------------------------------------------------------
# kappa_t and the redraw
# ---------------------------------------------------------------------------

def test_kappa_schedules():
  alpha_t, alpha_s = torch.tensor([[0.4]]), torch.tensor([[0.6]])
  assert samplers.Psi().kappa_t(alpha_t, alpha_s) is None          # the plain step
  assert samplers.Psi(kappa=0.9).kappa_t(alpha_t, alpha_s) == 0.9
  # rescale: sigma_t = eta * min(1, (1 - alpha_s) / alpha_t), kappa_t = 1 - sigma_t / (1 - alpha_s)
  rescale = samplers.Psi(eta=0.05)
  sigma = 0.05 * min(1.0, (1 - 0.6) / 0.4)
  assert torch.allclose(rescale.kappa_t(alpha_t, alpha_s), torch.tensor(1 - sigma / (1 - 0.6)))
  t = torch.linspace(0.99, 0.02, 60)[:, None]                      # log-linear: alpha = 1 - t
  kappa = rescale.kappa_t(1 - t, 1 - t + 0.01)
  assert (kappa >= 1 - 2 * 0.05 - 5e-3).all() and (kappa <= 1 - 0.05 + 1e-6).all()


def test_sampler_configs_default_to_the_plain_sampler(monkeypatch):
  for name in MODELS:
    assert _build(monkeypatch, name).sampler.psi == samplers.Psi()
  psi = _build(monkeypatch, 'duo', ['sampler.psi_kappa=0.9', 'sampler.psi_eta=0.05']).sampler.psi
  assert psi == samplers.Psi(kappa=0.9, eta=0.05)


def test_redraw_keeps_the_step_at_kappa_one_and_replaces_it_at_zero(monkeypatch):
  model = _build(monkeypatch, 'eflm')
  torch.manual_seed(1)
  log_post = torch.randn(4, 8, model.vocab_size, device=DEVICE).log_softmax(-1)
  step = torch.randn(4, 8, model.backbone.embed_dim, device=DEVICE)
  clean = torch.ones(1, 1, device=DEVICE)                           # alpha_s = 1: no noise
  assert torch.equal(samplers.psi_redraw(model, step, log_post, clean, 1.0), step)
  top1 = samplers.psi_redraw(model, step, log_post, clean, 0.0, top_k=1)
  assert torch.allclose(top1, model.q_xt(log_post.argmax(-1), clean, False), atol=1e-6)


def test_redraw_draws_its_word_from_the_posterior(monkeypatch):
  model = _build(monkeypatch, 'duo')
  torch.manual_seed(1)
  probs = torch.randn(model.vocab_size, device=DEVICE).softmax(-1)
  log_post = probs.log().expand(50000, 4, -1)
  step = torch.zeros(50000, 4, dtype=torch.long, device=DEVICE)
  clean = torch.ones(50000, 1, device=DEVICE)                       # q_s(. | x_hat) = x_hat
  words = samplers.psi_redraw(model, step, log_post, clean, 0.0)
  freq = torch.bincount(words.flatten(), minlength=model.vocab_size) / words.numel()
  assert (freq - probs).abs().max() < 0.006
  top2 = samplers.psi_redraw(model, step, log_post, clean, 0.0, top_k=2)
  assert set(top2.unique().tolist()) == set(probs.topk(2).indices.tolist())


# ---------------------------------------------------------------------------
# DUO: the paper's Eq. 12
# ---------------------------------------------------------------------------

def _eq_12(x_theta, shown, alpha_t, alpha_s, kappa):
  """kappa q_{s|t}(. | z_t, x_theta) + (1 - kappa) [alpha_s q_{0|t}(. | z_t,
  x_theta) + (1 - alpha_s) / K], with q_{s|t} of the paper's Eq. 3."""
  K = len(x_theta)
  z = torch.nn.functional.one_hot(torch.tensor(shown), K).double()
  alpha_ts = alpha_t / alpha_s
  q_st = (K * alpha_t * z * x_theta + (alpha_ts - alpha_t) * z
          + (alpha_s - alpha_t) * x_theta + (1 - alpha_ts) * (1 - alpha_s) / K
          ) / (K * alpha_t * x_theta[shown] + 1 - alpha_t)
  q_0t = x_theta * (alpha_t * z + (1 - alpha_t) / K)
  q_0t = q_0t / q_0t.sum()
  return kappa * q_st + (1 - kappa) * (alpha_s * q_0t + (1 - alpha_s) / K)


@pytest.mark.parametrize('psi', [dict(kappa=1.0), dict(kappa=0.6), dict(eta=0.3)])
def test_duo_step_has_the_distribution_of_eq_12(monkeypatch, psi):
  model = _build(monkeypatch, 'duo', [f'sampler.psi_{k}={v}' for k, v in psi.items()])
  K, B, shown = model.vocab_size, 40000, 3
  torch.manual_seed(1)
  x_theta = torch.randn(K, dtype=torch.float64).softmax(-1)
  _predict(monkeypatch, model, x_theta.log().to(DEVICE).expand(B, model.num_tokens, -1))
  state = model.sampler.init_state(model, B, num_steps=5)
  state.xt[:] = shown
  state.step_idx = 2                                                # t = 0.6 -> s = 0.4
  _, alpha_t = model.noise(state.timesteps[2])
  _, alpha_s = model.noise(state.timesteps[3])
  alpha_t, alpha_s = alpha_t.item(), alpha_s.item()
  kappa = samplers.Psi(**psi).kappa_t(torch.tensor(alpha_t), torch.tensor(alpha_s))
  kappa = 1.0 if kappa is None else float(kappa)
  state = model.sampler.step(model, state)
  freq = (torch.bincount(state.xt.flatten(), minlength=K) / state.xt.numel()).cpu()
  expected = _eq_12(x_theta, shown, alpha_t, alpha_s, kappa)
  assert (freq - expected).abs().max() < 0.005, (freq, expected)
  if kappa < 1:                                                     # and not of the ancestral step
    assert (freq - _eq_12(x_theta, shown, alpha_t, alpha_s, 1.0)).abs().max() > 0.02


# ---------------------------------------------------------------------------
# Every step keeps the forward marginal q_t(. | x)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('psi', [dict(kappa=1.0), dict(kappa=0.5), dict(eta=0.3)])
def test_duo_keeps_the_forward_marginals(monkeypatch, psi):
  model = _build(monkeypatch, 'duo', [f'sampler.psi_{k}={v}' for k, v in psi.items()])
  x = torch.randint(0, model.vocab_size, (8192, model.num_tokens), device=DEVICE)
  _predict(monkeypatch, model, _one_hot_log_p(model, x))
  torch.manual_seed(2)
  state = model.sampler.init_state(model, len(x), num_steps=8)
  for k in range(1, 7):
    state = model.sampler.step(model, state)
    _, alpha = model.noise(state.timesteps[k])
    on_the_word = (state.xt == x).double().mean().item()
    expected = alpha.item() + (1 - alpha.item()) / model.vocab_size
    assert abs(on_the_word - expected) < 0.01, (k, on_the_word, expected)


@pytest.mark.parametrize('kappa', [1.0, 0.5])
@pytest.mark.parametrize('name', ['sfm', 'eflm'])
def test_flow_samplers_keep_the_forward_marginals(monkeypatch, name, kappa):
  model = _build(monkeypatch, name, [f'sampler.psi_kappa={kappa}', 'model.length=64'])
  x = torch.randint(0, model.vocab_size, (512, model.num_tokens), device=DEVICE)
  _predict(monkeypatch, model, _one_hot_log_p(model, x))
  e = model.word_directions()[x].double()
  e = e / e.norm(dim=-1, keepdim=True)

  def moments(z):                    # where the state sits along and across its word
    along = (z.double() * e).sum(-1)
    return torch.stack([along.mean(), along.var(), z.double().square().sum(-1).mean()])

  torch.manual_seed(2)
  state = model.sampler.init_state(model, len(x), num_steps=8)
  for k in range(1, 7):
    state = model.sampler.step(model, state)
    _, alpha = model.noise(state.t_schedule[k])
    forward = model.q_xt(x, alpha.reshape(1, 1), False)
    got, want = moments(state.xt), moments(forward)
    assert torch.allclose(got, want, rtol=0.03, atol=0.02), (k, got, want)


# ---------------------------------------------------------------------------
# The samplers call the redraw with their own posterior, noise level and words
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('name', ['sfm', 'eflm'])
def test_flow_samplers_redraw_around_the_predicted_word(monkeypatch, name):
  """kappa 0, top_k_velocity 1: the step is replaced by a forward draw around
  the argmax word at the next noise level, not by the Euler step."""
  model = _build(monkeypatch, name, ['sampler.psi_kappa=0.0', 'sampler.top_k_velocity=1'])
  torch.manual_seed(1)
  soft = torch.randn(4, model.num_tokens, model.vocab_size, device=DEVICE).log_softmax(-1)
  _predict(monkeypatch, model, soft)
  state = model.sampler.init_state(model, 4, num_steps=5)
  _, alpha_s = model.noise(state.t_schedule[1])
  torch.manual_seed(2)
  state = model.sampler.step(model, state)
  torch.manual_seed(2)
  expected = samplers.psi_redraw(model, torch.zeros_like(state.xt, dtype=torch.float64),
                                 soft.double(), alpha_s.reshape(1, 1), 0.0, top_k=1)
  assert torch.allclose(state.xt.double(), expected, atol=1e-6)


def test_duo_last_step_is_the_readout_without_psi(monkeypatch):
  model = _build(monkeypatch, 'duo', ['sampler.psi_kappa=0.0', 'sampler.noise_removal=greedy'])
  torch.manual_seed(1)
  soft = torch.randn(64, model.num_tokens, model.vocab_size, device=DEVICE).log_softmax(-1)
  _predict(monkeypatch, model, soft)
  out, meta = samplers.run_sampler(model.sampler, model, 64, num_steps=4)
  assert torch.equal(out, soft.argmax(-1)) and meta['nfe'] == 4   # a redraw there would sample the words
