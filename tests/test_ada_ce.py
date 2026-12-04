"""`algo.loss_type=ada_ce` (copied from the s-flm_dagger worktree, Nov 28): the plain CE of the prediction at noise
levels drawn by an adaptive (InfoNoise) schedule, here also with the one-step self-correction rows and schedule
sampling (`training.self_correction_tau`) of experiments/baselines_sched_self_corr_finetune_tinygsm.

  * ada_ce needs an adaptive schedule;
  * the loss is the plain CE of the data at the state (DUO in the place of its NELBO; EFLM: its CE);
  * a checkpoint trained on a fixed schedule fine-tunes under ada_ce: its weights load strictly and the schedule
    starts from its base;
  * in a self-correction batch the schedule records every row with the time it was drawn at (the self-correction
    rows at their schedule-sampling times) and its loss, refits, and the rows train the model;
  * with `training.self_correction_fit_schedule=false` it records only the data rows.

They need a GPU (the DiT's flash_attn kernels), like `test_hbfm.py`.
"""
import pytest
import torch

from test_hbfm import DEVICE, needs_gpu
from test_self_correction_models import _build, _tokens, _valid
from trainer import trainer_base

ADAPTIVE = ['noise=log-linear-adaptive', 'noise.adaptive_buffer_size=8', 'noise.adaptive_refit_every=1',
            'noise.adaptive_warmup_steps=0', 'algo.loss_type=ada_ce']


def _adaptive(name):
  """ada_ce's overrides; the flows' adaptive schedules run in the convention where alpha_t = 1 is clean."""
  return ADAPTIVE + ([] if name == 'duo' else ['algo.invert_time_convention=false'])


@needs_gpu
def test_ada_ce_needs_an_adaptive_schedule(monkeypatch):
  with pytest.raises(ValueError, match='ada_ce'):
    _build(monkeypatch, 'duo', ['algo.loss_type=ada_ce'])


@needs_gpu
@pytest.mark.parametrize('name', ['duo', 'eflm'])
def test_ada_ce_is_the_plain_ce_of_the_data(monkeypatch, name):
  model = _build(monkeypatch, name, _adaptive(name))
  x = _tokens(model)
  log_p = torch.randn(*x.shape, model.vocab_size, device=DEVICE).log_softmax(-1)
  xt = (x + 1) % model.vocab_size                   # a state that shows none of the data's words
  alpha_t = torch.full((len(x), 1), 0.5, device=DEVICE)
  loss = model.nll_per_token(log_x_theta=log_p, xt=xt, x0=x, alpha_t=alpha_t, dalpha_t=-torch.ones_like(alpha_t))
  assert torch.equal(loss, -log_p.gather(-1, x[..., None]).squeeze(-1))


@needs_gpu
@pytest.mark.parametrize('name', ['duo', 'eflm'])
def test_ada_ce_fine_tunes_a_checkpoint_trained_on_a_fixed_schedule(monkeypatch, name):
  flow = [] if name == 'duo' else ['algo.invert_time_convention=false']
  fixed = _build(monkeypatch, name, flow)
  with torch.no_grad():
    for p in fixed.backbone.parameters():
      p.add_(0.05 * torch.randn_like(p))
  model = _build(monkeypatch, name, _adaptive(name))
  progress = dict(current=dict(completed=0))
  checkpoint = dict(state_dict=dict(fixed.state_dict()), ema=fixed.ema.state_dict(), loops=dict(fit_loop={
    'epoch_progress': progress, 'epoch_loop.batch_progress': progress}))
  assert not any(key.startswith('noise.') for key in checkpoint['state_dict'])
  model.on_load_checkpoint(checkpoint)
  model.load_state_dict(checkpoint['state_dict'])        # strict: the schedule's buffers start from its base
  assert not bool(model.noise.has_schedule)
  assert all(torch.equal(p, q) for p, q in zip(model.backbone.parameters(), fixed.backbone.parameters()))


def _spy_loss(monkeypatch, model, B):
  """One training `_loss` of a batch of B, at global step 3; returns its output and what the self-correction rows,
  `nll` and the schedule's `record_time_loss_pair` saw."""
  monkeypatch.setattr(type(model), 'global_step', property(lambda self: 3))
  monkeypatch.setattr(model, 'all_gather', lambda data, *a, **k: data)   # one process, no trainer
  seen = {}
  target, nll, record = model._self_correction_target, model.nll, model.noise.record_time_loss_pair

  def spy_target(*a):
    seen['rows'] = (out := target(*a))[1]
    return out

  def spy_nll(*a, **k):
    seen['nll'] = (out := nll(*a, **k))
    return out

  def spy_record(t, loss, step):
    seen.update(t=t, loss=loss, step=step)
    return record(t, loss, step)

  monkeypatch.setattr(model, '_self_correction_target', spy_target)
  monkeypatch.setattr(model, 'nll', spy_nll)
  monkeypatch.setattr(model.noise, 'record_time_loss_pair', spy_record)
  x = _tokens(model, B=B)
  seen['valid'] = valid = _valid(x)
  model.train()
  with torch.autocast('cuda', dtype=torch.bfloat16):
    out = model._loss(x, valid, train_mode=True)
  return out, seen


@needs_gpu
def test_a_self_correction_batch_is_recorded_at_its_times_refits_the_schedule_and_trains(monkeypatch):
  tau = 0.25
  model = _build(monkeypatch, 'duo', _adaptive('duo') + [
    'training.self_correction_gamma=0.5', f'training.self_correction_tau={tau}'])
  out, seen = _spy_loss(monkeypatch, model, B=8)
  out.loss.backward()
  rows, (loss, t), valid = seen['rows'], seen['nll'], seen['valid']
  assert rows.sum() == 4
  assert torch.equal(seen['t'], t.detach()) and seen['step'] == 3
  assert (t[rows] >= 1 - tau - 1e-6).all() and t[~rows].min() < 1 - tau   # DUO: t = 1 is noise
  per_sample = (loss.detach() * valid).sum(-1) / valid.sum(-1)
  assert torch.allclose(seen['loss'], per_sample.to(seen['loss'].dtype))
  assert bool(model.noise.has_schedule)                                    # 8 rows fill the buffer: refit
  alpha = model.noise(torch.linspace(1e-3, 1, 64, device=DEVICE))[1]
  assert (alpha.diff() <= 1e-6).all() and alpha.min() >= 0 and alpha.max() <= 1
  grads = [p.grad for p in model.backbone.parameters() if p.grad is not None]
  assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max() > 0 for g in grads)


@needs_gpu
def test_without_fit_schedule_only_the_data_rows_are_recorded(monkeypatch):
  model = _build(monkeypatch, 'duo', _adaptive('duo') + [
    'training.self_correction_gamma=0.5', 'training.self_correction_tau=0.25',
    'training.self_correction_fit_schedule=false'])
  _, seen = _spy_loss(monkeypatch, model, B=16)
  rows, (loss, t), valid = seen['rows'], seen['nll'], seen['valid']
  assert rows.sum() == 8
  assert torch.equal(seen['t'], t.detach()[~rows])
  per_sample = (loss.detach() * valid).sum(-1) / valid.sum(-1)
  assert torch.allclose(seen['loss'], per_sample[~rows].to(seen['loss'].dtype))
  assert bool(model.noise.has_schedule)                                    # the 8 data rows fill the buffer: refit


@needs_gpu
def test_the_self_correction_rows_score_the_data_with_the_plain_ce(monkeypatch):
  model = _build(monkeypatch, 'duo', _adaptive('duo'))
  x = _tokens(model)
  target = (x + 1) % model.vocab_size
  passes, forward = [], model.forward
  monkeypatch.setattr(model, 'forward', lambda **k: passes.append(forward(**k)) or passes[-1])
  loss, _ = model.nll(x, None, trainer_base.TrainingContext(bridge_target=target), train_mode=True)
  assert torch.equal(loss, -passes[0].gather(-1, x[..., None]).squeeze(-1))
