"""Implementations of the samplers.

Content:
  - Pure implementations of posteriors, and sampling utils
  - Sampler classes. Looping over step, after state init.
  - Dataclasses naming convention / use case:
      - State: sampler data persisted across steps.
      - Context: data passed to the denoising neural network.
      - View: data derived from state and used only within a
              single step to pass variables around.
"""

import abc
import torch
import torch.nn.functional as F
from dataclass_patch import dataclass
import candi_utils
import utils
from numeric.geo_bridge import (
  GeoUtils, HyperbolicHeatKernel, Coordinate, Geometry)
from noise_schedules import GT_Method, get_gscheduler


def sample_categorical(categorical_probs, gumbel_noise=None):
  """Sample from categorical using the Gumbel trick"""
  if gumbel_noise is None:
    gumbel_noise = (
      1e-10
      - (torch.rand_like(categorical_probs) + 1e-10).log()
    )
  return (categorical_probs / gumbel_noise).argmax(dim=-1)


def _normalize_posterior_inputs(x0_probs, xt, alpha_s, 
                                alpha_t, use_float64=False):
  if use_float64:
    x0_probs = x0_probs.to(torch.float64)
  if alpha_s.ndim == 2:
    alpha_s = alpha_s.unsqueeze(-1)
  if alpha_t.ndim == 2:
    alpha_t = alpha_t.unsqueeze(-1)
  return x0_probs, xt, alpha_s, alpha_t


@torch.compile
def absorbing_posterior_probs(x0_probs, xt, alpha_s, alpha_t,
                              mask_index, vocab_size,
                              use_float64=False):
  """Posterior q(x_s | x_t, x_0) for absorbing diffusion"""
  x0_probs, xt, alpha_s, alpha_t = _normalize_posterior_inputs(
    x0_probs, xt, alpha_s, alpha_t, use_float64=use_float64)
  denoise_prob = (alpha_s - alpha_t) / (1 - alpha_t)
  xt_one_hot = F.one_hot(xt, vocab_size).to(x0_probs)
  is_masked = (xt == mask_index).to(x0_probs.dtype).unsqueeze(-1)
  masked_posterior = (
    xt_one_hot * (1 - denoise_prob)
    + x0_probs * denoise_prob)
  return xt_one_hot * (1 - is_masked) + masked_posterior * is_masked


@torch.compile
def sample_absorbing_posterior(x0_probs, xt, alpha_s, alpha_t,
                               mask_index,
                               noise_removal_step=False):
  """Sample from absorbing posterior without materializing it"""
  sampled_x0 = sample_categorical(x0_probs)

  if noise_removal_step:
    should_denoise = torch.ones_like(sampled_x0, dtype=torch.bool)
  else:
    denoise_prob = (alpha_s - alpha_t) / (1 - alpha_t)
    should_denoise = torch.rand_like(
      sampled_x0, dtype=torch.float64) < denoise_prob

  is_masked = (xt == mask_index)
  should_denoise_mask = is_masked & should_denoise
  return torch.where(should_denoise_mask, sampled_x0, xt)


def _expand_alpha_like(alpha, ref):
  """Expand alpha to match the dimension of ref. One of
     (B, 1), (B, L), (B, L, 1). Output should have ndim=2"""
  if alpha.ndim == 3:
    alpha = alpha.squeeze(-1)
  if alpha.ndim != 2:
    raise ValueError(f'Unexpected alpha shape: {alpha.shape}')
  if alpha.shape[1] == 1:
    return alpha.expand_as(ref)
  if alpha.shape[1] != ref.shape[1]:
    raise ValueError(
      f'Alpha shape {alpha.shape} not broadcastable to {ref.shape}')
  return alpha


@torch.compile
def uniform_posterior_probs(x0_probs, xt, alpha_s, alpha_t,
                            vocab_size, use_float64=False):
  """Posterior q(x_s | x_t, x_0) for uniform diffusion."""
  x0_probs, xt, alpha_s, alpha_t = _normalize_posterior_inputs(
    x0_probs, xt, alpha_s, alpha_t, use_float64=use_float64)
  alpha_ts = alpha_t / alpha_s
  d_alpha = alpha_s - alpha_t
  xt_one_hot = F.one_hot(xt, vocab_size).to(x0_probs)
  p_xt = torch.gather(x0_probs, -1, xt[..., None])
  numerator = (
    alpha_t * vocab_size * x0_probs * xt_one_hot
    + (alpha_ts - alpha_t) * xt_one_hot
    + d_alpha * x0_probs
    + (1 - alpha_ts) * (1 - alpha_s) / vocab_size)
  denominator = alpha_t * vocab_size * p_xt + (1 - alpha_t)
  return numerator / denominator


@torch.compile
def sample_uniform_posterior(x0_probs, xt, alpha_s, alpha_t,
  vocab_size, noise_removal_step=False):
  """Sample from uniform posterior without materializing it."""
  p_xt = torch.gather(x0_probs, -1, xt.unsqueeze(-1)).squeeze(-1)
  alpha_t = _expand_alpha_like(alpha_t, p_xt).to(x0_probs.dtype)
  alpha_s = _expand_alpha_like(alpha_s, p_xt).to(x0_probs.dtype)
  denominator = alpha_t * vocab_size * p_xt + (1 - alpha_t)

  sampled_x0 = sample_categorical(x0_probs)
  sample_threshold = torch.rand_like(p_xt)

  if noise_removal_step:
    keep_xt_prob = (
      alpha_t * vocab_size * p_xt / denominator).clamp(0.0, 1.0)
    return torch.where(sample_threshold < keep_xt_prob,
                       xt, sampled_x0)

  alpha_ts = alpha_t / alpha_s
  sample_uniform_prob = (
    (1 - alpha_ts) * (1 - alpha_s) / denominator).clamp(0.0, 1.0)
  keep_xt_prob = (
    (alpha_t * vocab_size * p_xt + alpha_ts - alpha_t)
    / denominator).clamp(0.0, 1.0)
  uniform_samples = torch.randint(0, vocab_size, xt.shape,
                                  device=xt.device)
  # priority: uniform > xt > x0
  keep_or_resample = torch.where(
    (sample_uniform_prob + keep_xt_prob).clamp(max=1.0)
    > sample_threshold,
    xt,
    sampled_x0)
  return torch.where(sample_uniform_prob > sample_threshold,
                     uniform_samples,
                     keep_or_resample)


def sample_posterior(process, x0_probs, xt, alpha_s, alpha_t, *,
  mask_index=None, vocab_size, noise_removal_step=False,
  posterior_sampler='fast', use_float64=False):
  if process == 'absorbing':
    return sample_absorbing_posterior(
      x0_probs=x0_probs, xt=xt,
      alpha_s=alpha_s, alpha_t=alpha_t,
      mask_index=mask_index,
      noise_removal_step=noise_removal_step)
  elif process == 'uniform':
    if posterior_sampler == 'fast':
      return sample_uniform_posterior(
        x0_probs=x0_probs, xt=xt,
        alpha_s=alpha_s, alpha_t=alpha_t,
        vocab_size=vocab_size,
        noise_removal_step=noise_removal_step)
    elif posterior_sampler == 'naive':
      posterior_probs = compute_posterior(
        process, x0_probs, xt, alpha_s, alpha_t,
        mask_index=mask_index,
        vocab_size=vocab_size,
        use_float64=use_float64)
      return sample_categorical(posterior_probs)
    else:
      raise ValueError(posterior_sampler)
  else:
    raise ValueError(process)


def compute_posterior(process, x0_probs, xt, alpha_s, alpha_t, *,
  mask_index=None, vocab_size, use_float64=False):
  if process == 'absorbing':
    return absorbing_posterior_probs(
      x0_probs=x0_probs,
      xt=xt,
      alpha_s=alpha_s,
      alpha_t=alpha_t,
      mask_index=mask_index,
      vocab_size=vocab_size,
      use_float64=use_float64)
  if process == 'uniform':
    return uniform_posterior_probs(
      x0_probs=x0_probs,
      xt=xt,
      alpha_s=alpha_s,
      alpha_t=alpha_t,
      vocab_size=vocab_size,
      use_float64=use_float64)
  raise ValueError(f'Unknown process: {process}')


def _maybe_cast_log_probs(log_probs, use_float64):
  if use_float64:
    return log_probs.to(torch.float64)
  return log_probs


def _model_mask_index(model):
  if model.diffusion_type != 'absorbing':
    return None
  if not hasattr(model, 'mask_index'):
    raise AttributeError(
      'Absorbing diffusion models must define model.mask_index')
  return model.mask_index


def _decode_direct_tokens(log_probs, greedy):
  if greedy:
    return log_probs.argmax(dim=-1)
  return sample_categorical(log_probs.exp())


def _decode_posterior_tokens(
    model, log_probs, current_tokens, alpha_s, alpha_t, *,
    greedy, noise_removal_step, use_float64):
  probs = log_probs.exp()
  mask_index = _model_mask_index(model)
  if greedy:
    posterior = compute_posterior(
      model.diffusion_type, probs, current_tokens,
      alpha_s, alpha_t,
      mask_index=mask_index,
      vocab_size=model.vocab_size,
      use_float64=use_float64)
    return posterior.argmax(dim=-1)
  return sample_posterior(
    model.diffusion_type, probs, current_tokens,
    alpha_s, alpha_t,
    mask_index=mask_index,
    vocab_size=model.vocab_size,
    noise_removal_step=noise_removal_step)


def uniform_posterior_x0(log_x, xt, alpha_t, vocab_size, temperature=1.0,
                         weight=1.0):
  r"""Uniform diffusion: the model's posterior of x_0 at temperature
  `temperature`.

  ## Concept

  The denoiser output x_theta is not that posterior. The reverse step
  $q(x_s | x_t, x_0 = x_theta)$ multiplies $q(x_t | x_0)$ in, so it is
    $p(x_0 = k | x_t) \propto x_theta(k) q(x_t | x_0 = k)$,

  Define $a = \frac{1-\alpha_t}{V}$. Since at time $t$, $q(x_t = k | x_0 = k) = alpha_t + a$, 
  and $q(x_t = j | x_0 = k) = a$ for $j \neq k$,
  thus the summation over all possible $x_t$ is $q(x_t = k | x_0 = k) + (V - 1) * q(x_t = j | x_0 = k)$ 
    = (alpha_t + a) + (V-1) * a
    = alpha_t + V * a
    = alpha_t + V * \frac{1-\alpha_t}{V}
    = 1

  Pseudo Code:
  Given $k \neq j$, we have
  if x_t == k:
    p(x_0 = k | x_t = k) \propto x_theta(k) q(x_t = k | x_0 = k)
  else:
    p(x_0 = k | x_t = j) \propto x_theta(k) q(x_t = j | x_0 = k)

  Therefore, to compute x_theta(k) q(x_t = k | x_0 = k) and x_theta(k) q(x_t = j | x_0 = k),
  we can use the following formula:
  ```
  likelihood = torch.where(k == xt, alpha_t + a, a)
  log_p = (log_x + likelihood.log()).log_softmax(-1)
  ```

  ## Numerical Stability Consideration
  Numerics: log a runs from about -11 to -16 over the sampler's steps (V = 49,152, 180 steps) and goes to minus infinity as alpha_t approaches 1. 
  Adding it to every logit and relying on the softmax to cancel it wastes precision. In bf16, which the training head in algo.py uses, 
  a shift of -16 rounds the logits to steps of up to 0.125 (I measured an error of 0.0625 on a toy example). 
  The sampler works in float64, so there it hardly matters.

  ## How does the code works

  However, the implementation uses the normalized evidence,
  which is the log of the ratio of the evidence to $q(x_t = j | x_0 = k) = a$:
  log_norm_evidence = log( q(x_t = k | x_0 = k) / q(x_t = j | x_0 = k) ) = log(1 + alpha_t / a) = log(1 + V * alpha_t / (1 - alpha_t)).
  The normalization will be cancelled out by the softmax at the end, so we can just use the normalized evidence to compute the log posterior.

  Then, the log posterior $\log p(x_0 = k | x_t)$ of the word on display (k == x_t) is
  log_p = log_x + w * log( q(x_t = k | x_0 = k) / q(x_t = j | x_0 = k) ) = log_x + w * log(1 + alpha_t / a)
  and log_p = log_x for the other words.

  Finally, take log softmax, we will get the log posterior at temperature `temperature`:
  log_p = \log softmax(log_p / temperature)

  Args:
    log_x: [B, L, V] log x_theta at temperature 1.
    xt: [B, L] the words on display.
    alpha_t: [B, 1] or [B, L].
    weight: w, the share of the evidence, log(1 + alpha_t / a), that the temperature
      sharpens with x_theta: 1 = the posterior; 0 = x_theta alone, and at
      temperature ~0 the standard decode (the argmax of x_theta).
  Returns:
    (log_p, log_x_t): the log posterior at `temperature`, and that posterior
    with the evidence removed again (normalized), which is what the reverse
    step takes in the place of log x_theta.
  """
  alpha_t = _expand_alpha_like(alpha_t, xt).to(log_x.dtype)
  # log_norm_evidence = \log( q(x_t = k | x_0 = k) / a ) = \log(1 + alpha_t / a) = \log(1 + V * alpha_t / (1 - alpha_t))
  # Since we will take softmax over the logit at the end, normalizing the evidence $q(x_t | x_0 = k) / a$  will be cancelled out
  log_norm_evidence = torch.log1p(vocab_size * alpha_t / (1 - alpha_t))[..., None]
  index = xt[..., None]
  # log_p = \log p(x_0 = k | x_t) = \log x_theta(k) + w * \log(q(x_t | x_0 = k) / a) = \log x_theta(k) + w * \log(1 + alpha_t / a) for k == x_t
  log_p = log_x.scatter_add(-1, index, weight * log_norm_evidence)
  # Take softmax over the logit to get the posterior at temperature `temperature`, cancel out the normalizing constant a
  log_p = (log_p / temperature).log_softmax(-1)
  # Take softmax over the marginal \log softmax((\log x_theta(k) + w * \log(q(x_t | x_0 = k) / a)) / temperature - \log(q(x_t | x_0 = k) / a))
  log_x_t = log_p.scatter_add(-1, index, -log_norm_evidence).log_softmax(-1)
  return log_p, log_x_t


def _decode_ancestral_update(
    sampler, model, log_probs, current_tokens, alpha_s, alpha_t, *,
    is_last_step):
  """Generic ancestral transition kernel on an arbitrary token window.

  This is the shared black-box update used by the full-sequence ancestral
  sampler and the block samplers. Scheduling and state transitions stay
  outside this function; it only maps:
    current_tokens_t + model log p(x0 | xt) + (alpha_t, alpha_s)
  to:
    next_tokens_s
  """
  if is_last_step and sampler.noise_removal == 'greedy':
    return log_probs.argmax(dim=-1)
  return _decode_posterior_tokens(
    model, log_probs, current_tokens, alpha_s, alpha_t,
    greedy=False,
    noise_removal_step=is_last_step,
    use_float64=sampler.use_float64)


def _early_stop_token(state, xt, idx, tokenizer):
  """Early stopping for token-by-token generation.

  This is useful for tasks where generation should stop at 
  the first EOS. For example, for GSM8K, we only care about 
  generating one answer.

  Called after a single token has been written to xt[:, idx]. 
  Return true when all sequences are done.
  """
  eos_id = tokenizer.eos_token_id
  pad_id = tokenizer.pad_token_id

  newly_finished = (~state.finished) & (xt[:, idx] == eos_id)
  if newly_finished.any():
    xt[newly_finished, idx + 1:] = pad_id
  state.finished = state.finished | newly_finished
  return bool(state.finished.all())


def _early_stop_block(state, block_start, block_end, tokenizer):
  """Early stopping for block-by-block generation.

  This is useful for tasks where generation should stop at 
  the first EOS. For example, for GSM8K, we only care about 
  generating one answer.

  Called after the current block has been finalized. Return 
  true when all sequences are done
  """
  eos_id = tokenizer.eos_token_id
  pad_id = tokenizer.pad_token_id
  xt = state.xt
  # Detect newly-finished sequences (EOS in block, not already done).
  block = xt[:, block_start: block_end]  # [B, block_size]
  eos_mask = block == eos_id  # [B, block_size]
  eos_mask[state.finished] = False  # exclude already-done rows
  newly_done = eos_mask.any(dim=1)  # [B]

  if newly_done.any():
    eos_pos = eos_mask.int().argmax(dim=1)  # first EOS pos per row
    for b in newly_done.nonzero(as_tuple=False).view(-1):
      ep = eos_pos[b].item()
      xt[b, block_start + ep + 1:] = pad_id
    state.finished = state.finished | newly_done
  return bool(state.finished.all())


@dataclass
class Psi:
  """kappa_t of the Psi-samplers (Sahoo et al., The Diffusion Duality,
  Chapter II, Eq. 11-12): the probability that a token keeps the sampler's
  own step. The default is the plain sampler."""
  kappa: float = 1.0  # kappa_t on every step
  eta: float = 0.0    # > 0, discrete diffusion: the ReMDM-equivalent rescale schedule instead (Suppl. A.5), kappa_t = 1 - eta * min(1 / (1 - alpha_s), 1 / alpha_t)

  def kappa_t(self, alpha_t, alpha_s):
    """kappa_t of the step from alpha_t to alpha_s; None = the plain step."""
    if self.eta > 0:
      return 1 - self.eta * torch.minimum(1 / (1 - alpha_s), 1 / alpha_t)
    return self.kappa if self.kappa < 1 else None


def psi_redraw(model, x_next, log_posterior, alpha_s, kappa, top_k=-1):
  """The Psi-sampler's mixture on the tokens of one step.

  Each token of `x_next` ([B, L] words or [B, L, d] states, the sampler's own
  step to the noise level alpha_s) is kept with probability `kappa`. The
  others are drawn afresh from the forward marginal q_s(. | x_hat) around a
  word x_hat drawn from `log_posterior` ([B, L, V], the model's posterior of
  the clean word; top_k > 0: among its top_k words). For discrete diffusion
  this is Eq. 12 of the paper. For the continuous models it is our extension:
  their steps too carry q_t(. | x) to q_s(. | x), which is all the proof that
  the marginals are preserved needs (Suppl. A.2).
  """
  if top_k > 0:
    kth = log_posterior.topk(top_k, dim=-1).values[..., -1:]
    log_posterior = log_posterior.masked_fill(log_posterior < kth, -torch.inf)
  x_hat = sample_categorical(log_posterior.exp())
  fresh = model.q_xt(x_hat, alpha_s, use_pure_noise=False).to(x_next.dtype)
  redraw = torch.rand(x_hat.shape, device=x_hat.device) >= kappa
  if x_next.ndim == 3:
    redraw = redraw.unsqueeze(-1)
  return torch.where(redraw, fresh, x_next)


# ----------------------------------------------------------
# Sampler classes, actually used to generate
# ----------------------------------------------------------
@dataclass(kw_only=True)
class BaseState:
  prefix_tokens: torch.Tensor = None   # (B, max_prefix_len) or (B, max_prefix_len, V)
  prefix_lengths: torch.Tensor = None  # (B,) int64


class Sampler(abc.ABC):
  """API that all samplers must comply with."""

  @abc.abstractmethod
  def init_state(self, model, num_samples, *, num_steps,
                 eps, prefix_tokens, prefix_lengths):
    ...

  @abc.abstractmethod
  def step(self, model, state):
    ...

  def _validate_prefix_args(self, prefix_tokens, prefix_lengths):
    assert (prefix_tokens is None) == (prefix_lengths is None), \
      'prefix_tokens and prefix_lengths must both be set or both be None'

  def _project_prefix(self, xt, prefix_tokens, prefix_lengths):
    if prefix_tokens is None:
      return xt
    P = prefix_tokens.shape[1]
    positions = torch.arange(P, device=xt.device)
    mask = positions[None, :] < prefix_lengths[:, None]  # (B, P)
    if xt.ndim == 3:
      mask = mask.unsqueeze(-1)
    xt[:, :P] = torch.where(mask, prefix_tokens, xt[:, :P])
    return xt

  def metadata(self, state):
    return {'nfe': state.nfe}


@dataclass(kw_only=True)
class AncestralState(BaseState):
  xt: torch.Tensor
  timesteps: torch.Tensor
  ones: torch.Tensor
  start_idx: int
  step_idx: int
  nfe: int
  done: bool


@dataclass
class AncestralContext:
  temperature: float = 1.0
  kv_cache: bool = False


class AncestralSampler(Sampler):
  """Full-sequence ancestral sampler for MDLM & DUO"""

  def __init__(self, use_float64=False,
               noise_removal='ancestral', steps_policy='full',
               temperature=1.0, posterior_decode=False,
               posterior_decode_weight=1.0, last_step_evidence=0.0,
               psi=None):
    self.psi = psi or Psi()
    self.use_float64 = use_float64
    self.noise_removal = noise_removal
    self.steps_policy = steps_policy
    self.temperature = temperature
    # Uniform diffusion: the temperature and the greedy last step act on the
    # posterior of x_0 (`uniform_posterior_x0`), not on x_theta.
    self.posterior_decode = posterior_decode
    self.posterior_decode_weight = posterior_decode_weight
    # Uniform diffusion, standard decode at temperature 1: the greedy last
    # step takes the argmax of log x_theta + w log(1 + V * alpha_t / (1 - alpha_t)) [word on display].
    # 0 = the argmax of x_theta, 1 = the argmax of the posterior of x_0.
    self.last_step_evidence = last_step_evidence
    assert not last_step_evidence or (
      temperature == 1.0 and not posterior_decode)
    assert noise_removal in ('ancestral', 'greedy')
    assert steps_policy in ('full', 'proportional')

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5, prefix_tokens=None,
                 prefix_lengths=None):
    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    xt = model.prior_sample(num_samples, model.num_tokens)
    if prefix_tokens is not None:
      start_idx = int(prefix_lengths.min())
      self._project_prefix(xt, prefix_tokens, prefix_lengths)
    else:
      start_idx = 0

    if num_steps is None:
      num_steps = model.config.sampler.steps
    # Adapt number of sampling steps to the number of tokens
    #  left to sample.
    if self.steps_policy == 'proportional':
      gen_len = model.num_tokens - start_idx
      num_steps = int(round(num_steps * gen_len))

    timesteps = torch.linspace(1, eps, num_steps + 1,
                               device=model.device)
    ones = torch.ones(xt.shape[0], 1, dtype=model.dtype,
                      device=model.device)
    state = AncestralState(
      xt=xt, timesteps=timesteps, ones=ones, start_idx=start_idx,
      step_idx=0, nfe=0, done=False,
      prefix_tokens=prefix_tokens,
      prefix_lengths=prefix_lengths)
    return state

  def step(self, model, state):
    num_steps = len(state.timesteps) - 1
    is_last_step = (state.step_idx == num_steps - 1)
    t = state.timesteps[state.step_idx] * state.ones
    s = state.timesteps[state.step_idx + 1] * state.ones

    _, alpha_t = model.noise(t)
    if is_last_step:
      alpha_s = torch.ones_like(alpha_t)
    else:
      _, alpha_s = model.noise(s)
    sigma_t = model._sigma_from_alphat(alpha_t)

    log_probs = _maybe_cast_log_probs(
      model.forward(xt=state.xt, sigma=sigma_t,
                    context=AncestralContext(
                      temperature=(1.0 if self.posterior_decode
                                   else self.temperature))),
      self.use_float64)

    current_tokens = state.xt[:, state.start_idx:]
    log_probs_window = log_probs[:, state.start_idx:]

    kappa = None if is_last_step else self.psi.kappa_t(alpha_t, alpha_s)
    if kappa is not None:
      # Psi-sampler: q_{0|t}(. | z_t, x_theta), from the words on display
      # before the step moves them.
      assert model.diffusion_type == 'uniform' and not self.posterior_decode
      log_posterior, _ = uniform_posterior_x0(
        log_probs_window, current_tokens, alpha_t, model.vocab_size)

    if self.posterior_decode:
      assert model.diffusion_type == 'uniform'
      log_posterior, log_probs_window = uniform_posterior_x0(
        log_probs_window, current_tokens, alpha_t, model.vocab_size,
        temperature=self.temperature, weight=self.posterior_decode_weight)
      if is_last_step and self.noise_removal == 'greedy':
        current_tokens[:] = log_posterior.argmax(dim=-1)
      else:
        current_tokens[:] = _decode_posterior_tokens(
          model, log_probs_window, current_tokens, alpha_s, alpha_t,
          greedy=False, noise_removal_step=is_last_step,
          use_float64=self.use_float64)
    elif (self.last_step_evidence and is_last_step
          and self.noise_removal == 'greedy'):
      assert model.diffusion_type == 'uniform'
      log_posterior, _ = uniform_posterior_x0(
        log_probs_window, current_tokens, alpha_t, model.vocab_size,
        weight=self.last_step_evidence)
      current_tokens[:] = log_posterior.argmax(dim=-1)
    else:
      current_tokens[:] = _decode_ancestral_update(
        self, model, log_probs_window, current_tokens,
        alpha_s, alpha_t, is_last_step=is_last_step)

    if kappa is not None:
      current_tokens[:] = psi_redraw(
        model, current_tokens, log_posterior, alpha_s, kappa)

    self._project_prefix(state.xt, state.prefix_tokens,
                         state.prefix_lengths)
    state.nfe += 1
    state.step_idx += 1
    if is_last_step:
      state.done = True
    return state

@dataclass(kw_only=True)
class ARState(BaseState):
  xt: torch.Tensor
  ones: torch.Tensor
  zeros: torch.Tensor
  start_idx: int
  token_idx: int
  cached_len: int   # number of tokens committed to the KV cache
  nfe: int
  done: bool
  # Whether each xt has already generated an EOS. Only used 
  #  when early_stopping is True.
  finished: torch.Tensor = None  


@dataclass
class ARContext:
  kv_cache: bool
  temperature: float = 1.0


class ARSampler(Sampler):
  """Autoregressive sampler, generate tokens L2R, feed prefix
     only (suggested to use with causal transformers only)"""

  def __init__(self, use_float64, kv_cache, greedy,
               early_stopping, temperature=1.0, p_nucleus=1.0):
    self.use_float64 = use_float64
    self.kv_cache = kv_cache
    self.greedy = greedy
    self.early_stopping = early_stopping
    self.temperature = temperature
    self.p_nucleus = p_nucleus

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5, prefix_tokens=None,
                 prefix_lengths=None):
    if prefix_lengths is not None and prefix_lengths.unique().numel() > 1:
      raise NotImplementedError(
        'ARSampler does not support variable-length prefixes')
    xt = torch.zeros(num_samples, model.num_tokens,
                     dtype=torch.long, device=model.device)
    if prefix_tokens is not None:
      self._project_prefix(xt, prefix_tokens, prefix_lengths)
      start_idx = int(prefix_lengths.max())
    else:
      xt[:, 0] = model.tokenizer.bos_token_id
      start_idx = 1
    ones = torch.ones(num_samples, 1, dtype=model.dtype,
                      device=model.device)
    zeros = torch.zeros_like(ones)
    if self.kv_cache:
      model.reset_kv_cache()
    if self.early_stopping:
      finished = torch.zeros(num_samples, dtype=torch.bool,
                             device=model.device)
    else:
      finished = None
    state = ARState(xt=xt, ones=ones, zeros=zeros,
      start_idx=start_idx, token_idx=start_idx, cached_len=0,
      nfe=0, done=(start_idx >= xt.shape[1]), finished=finished)
    return state

  def step(self, model, state):
    x = state.xt
    if self.kv_cache:
      start_idx = state.cached_len
    else:
      start_idx = 0
    end_idx = state.token_idx - 1

    x_input = x[:, start_idx: end_idx + 1]
    log_p = model.forward(xt=x_input, sigma=state.zeros,
      context=ARContext(kv_cache=self.kv_cache,
                        temperature=self.temperature))

    log_probs = _maybe_cast_log_probs(log_p[:, -1], self.use_float64)
    if not self.greedy and self.p_nucleus < 1.0:
      log_probs = utils.top_k_top_p_filtering(
        log_probs, top_p=self.p_nucleus).log_softmax(-1)
    new_tok = _decode_direct_tokens(log_probs, greedy=self.greedy)

    x[:, state.token_idx] = new_tok

    if self.early_stopping:
      _early_stop_token(state, x, state.token_idx, model.tokenizer)

    if self.kv_cache:
      state.cached_len = state.token_idx
    state.nfe += 1
    state.token_idx += 1
    state.done = state.token_idx >= x.shape[1]
    if self.early_stopping and bool(state.finished.all()):
      state.done = True
    return state


@dataclass(kw_only=True)
class SFMState(BaseState):
  # [B, L, d] float sphere embeddings during integration;
  # replaced by [B, L] int token ids at the final decoding step.
  xt: torch.Tensor
  t_schedule: torch.Tensor
  start_idx: int
  step_idx: int
  nfe: int
  done: bool
  prefix_lengths: torch.Tensor = None  # [B] per-sample lengths
  prefix_tokens: torch.Tensor = None  # [B, L]
  prefix_embeds: torch.Tensor = None  # [B, P, d] sphere embeddings of prefix
  z_sc: torch.Tensor = None  # [B, L, d] self-cond carry (None when off / at k=0)


@dataclass
class SFMContext:
  temperature: float = 0.0
  z_sc: torch.Tensor | None = None


def flow_self_cond_carry(model, log_p, out_dtype):
  """Next-step self-cond carry: the SOFT full-vocab predicted-clean embedding
  in the model-input space, matching training (algo.SelfConditioning). None
  when the model was trained without self-conditioning."""
  if not getattr(model, 'self_conditioning', False):
    return None
  E = model._sc_embed_table().detach().to(log_p.dtype)
  return torch.einsum('blv,vd->bld', log_p.exp(), E).to(out_dtype)

@torch.compile
def sfm_compute_velocity(x, E, log_p, mode, eps):
  p = log_p.exp()
  if mode == 'exact':
    if E.ndim == 2:  # [V, d]
      ein_fwd = 'bld,vd->blv'
      ein_bwd = 'blv,vd->bld'
    else:           # [B, L, k, d]
      ein_fwd = 'bld,blkd->blk'
      ein_bwd = 'blk,blkd->bld'
    cos_omega = torch.einsum(ein_fwd, x, E)
    cos_omega = cos_omega.clamp(-1 + eps, 1 - eps)
    omega = torch.acos(cos_omega)
    scale = omega / omega.sin().clamp(min=eps)
    p_scale = p * scale
    term1 = torch.einsum(ein_bwd, p_scale, E)
    term2 = x * (p_scale * cos_omega).sum(dim=-1, keepdim=True)
    return term1 - term2
  elif mode == 'sample':
    target_idx = sample_categorical(p)
    if E.ndim == 2:  # [V, d]
      target = E[target_idx]
    else:            # [B, L, k, d]
      B, L = target_idx.shape
      target = E[
        torch.arange(B, device=E.device)[:, None],
        torch.arange(L, device=E.device)[None, :],
        target_idx]
    return utils.log_map(x, target, eps)
  else:
    raise ValueError(f'Unknown velocity mode: {mode}')


def sfm_step_size(alpha_t, alpha_s, invert_time_convention, eps):
  if invert_time_convention:
    # slerp param = alpha_t, decreasing along schedule
    return (alpha_t - alpha_s) / alpha_t.clamp(min=eps)
  else:
    # slerp param = 1 - alpha_t, decreasing along schedule
    return (alpha_s - alpha_t) / (1 - alpha_t).clamp(min=eps)


class SFMSampler(Sampler):
  def __init__(self, noise_removal, velocity, use_float64,
               slerp_float64, eps, temperature, p_nucleus,
               top_k,
               top_k_velocity,
               invert_time_convention, psi=None):
    self.psi = psi or Psi()
    self.noise_removal = noise_removal
    self.velocity = velocity
    self.use_float64 = use_float64
    self.slerp_float64 = slerp_float64
    self.eps = eps
    self.temperature = temperature
    self.p_nucleus = p_nucleus
    self.top_k = top_k
    self.top_k_velocity = top_k_velocity
    self.invert_time_convention = invert_time_convention

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5, prefix_tokens=None,
                 prefix_lengths=None):
    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    xt = torch.randn(num_samples, model.num_tokens,
      model.backbone.embed_dim, device=model.device,
      dtype=torch.float32)
    xt = utils.sphere_normalize(xt)

    prefix_embeds = None
    if prefix_tokens is not None:
      prefix_embeds = model.backbone.get_sphere_embeddings(
        prefix_tokens)
      self._project_prefix(xt, prefix_embeds, prefix_lengths)
      start_idx = int(prefix_lengths.min())
    else:
      start_idx = 0

    if num_steps is None:
      num_steps = model.config.sampler.steps

    if self.invert_time_convention:
      t_schedule = torch.linspace(eps, 1.0, num_steps + 1,
                                  device=model.device)
    else:
      t_schedule = torch.linspace(1.0, eps, num_steps + 1,
                                  device=model.device)
    state = SFMState(xt=xt, t_schedule=t_schedule,
      start_idx=start_idx, step_idx=0, nfe=0, done=False,
      prefix_lengths=prefix_lengths,
      prefix_embeds=prefix_embeds,
      prefix_tokens=prefix_tokens)
    return state

  def _last_step_decode(self, state, log_p):
    if self.noise_removal == 'greedy':
      tokens = log_p.argmax(dim=-1)
    elif self.noise_removal == 'ancestral':
      tokens = sample_categorical(log_p.exp())
    else:
      raise ValueError(self.noise_removal)

    if state.prefix_embeds is not None:
      self._project_prefix(tokens, state.prefix_tokens, 
                           state.prefix_lengths)
    state.xt = tokens  # replace continuous [B,L,d] with int [B,L]
    state.done = True
    return state
  
  def _select_topk(self, log_p, E, k):
    log_p_k, top_idxs = torch.topk(log_p, k, dim=-1)
    return torch.log_softmax(log_p_k, dim=-1), F.embedding(top_idxs, E)

  def _compute_velocity(self, x, E, log_p):
    return sfm_compute_velocity(
      x, E, log_p, mode=self.velocity, eps=self.eps)

  def _get_step_size(self, model, state):
    _, alpha_t = model.noise(state.t_schedule[state.step_idx])
    _, alpha_s = model.noise(state.t_schedule[state.step_idx + 1])
    return sfm_step_size(
      alpha_t, alpha_s, self.invert_time_convention, self.eps)

  def step(self, model, state):
    num_steps = len(state.t_schedule) - 1
    is_last_step = (state.step_idx == num_steps - 1)

    _, alpha_t = model.noise(state.t_schedule[state.step_idx])
    sigma_t = model._sigma_from_alphat(alpha_t).reshape(-1, 1)

    context = SFMContext(temperature=self.temperature, z_sc=state.z_sc)
    log_p = model.forward(xt=state.xt, sigma=sigma_t,
                          context=context)
    if self.use_float64:
      log_p = log_p.to(torch.float64)
    state.nfe += 1

    if self.p_nucleus != 1.0 or self.top_k != -1:
      log_p = utils.top_k_top_p_filtering(log_p, 
        top_k=self.top_k, top_p=self.p_nucleus).log_softmax(-1)

    if is_last_step:
      return self._last_step_decode(state, log_p)
    state.z_sc = flow_self_cond_carry(model, log_p, state.xt.dtype)
    # Arguments to compute the velocity field:
    #  v = sum_k p_k * log_{x}(e_k).
    log_p_window = log_p[:, state.start_idx:]  # [B, L, V]
    E = utils.sphere_normalize(
      model.backbone.sphere_embed.weight.detach())  # [V, d]
    x = state.xt[:, state.start_idx:].to(E)  # [B, L, d]

    if self.slerp_float64:
      E = E.to(torch.float64)
      x = x.to(torch.float64)

    if self.top_k_velocity > 0:
      log_p_v, E = self._select_topk(log_p_window, E, self.top_k_velocity)
    else:
      log_p_v = log_p_window

    vel = self._compute_velocity(x, E, log_p_v)

    dt = self._get_step_size(model, state)
    x_new = utils.exp_map(x, dt * vel, self.eps)
    if self.psi.kappa < 1:
      _, alpha_s = model.noise(state.t_schedule[state.step_idx + 1])
      x_new = psi_redraw(model, x_new, log_p_window, alpha_s.reshape(1, 1),
                         self.psi.kappa, self.top_k_velocity)
    state.xt[:, state.start_idx:] = x_new.to(state.xt.dtype)
    self._project_prefix(
      state.xt, state.prefix_embeds, state.prefix_lengths)
    state.step_idx += 1
    return state

# ════════════════════════════════════════════════════════════════
#  HBFM Sampler
# ════════════════════════════════════════════════════════════════

@dataclass(kw_only=True)
class HBFMState(BaseState):
  # [B, L, E] float64 Poincaré-Cartesian bridge state (per-factor ball points
  # concatenated) during integration; [B, L] int token ids after decoding.
  xt: torch.Tensor
  t_schedule: torch.Tensor  # [N+1] heat times, 0 -> t_max
  boundary: torch.Tensor    # [V, E] per-factor unit boundary directions of the vocabulary
  start_idx: int
  step_idx: int
  nfe: int
  done: bool
  prefix_lengths: torch.Tensor = None  # [B]
  prefix_tokens: torch.Tensor = None   # [B, P]
  prefix_embeds: torch.Tensor = None   # [B, P, E] clean (boundary) states of the prefix
  curvature: torch.Tensor = None       # [B, L] adaptive curvature scale of every position; None = the base curvature


class HBFMSampler(Sampler):
  """Euler-Maruyama sampler of the learned bridge SDE on a product of Poincaré balls.

  Per factor m (curvature K_m = -kappa_m^2; unit-ball coordinates w = z / R_m) the
  Brownian bridge toward the boundary word v has drift (slides/aug26_2026,
  unigram2 model.bridge_drift)

      b_v(w) = kappa^2 [ (d-1)/2 (1-|w|^2)^2 (e_v - w)/|e_v - w|^2 - d/4 (1-|w|^2) w ]

  and diffusion kappa (1-|w|^2)/2 dB. The learned bridge is the posterior mixture
  sum_v p(v | z_t) b_v(w) -- velocity=exact, over the whole vocabulary or the
  top_k_velocity words -- or b_v for one v ~ p(v | z_t) (velocity=sample), with
  p(v | z_t) the model's full log-posterior (horosphere + residual). The state
  starts at the origin and walks the uniform heat-time grid 0, dt, ..., t_max
  (dt = t_max / steps): `steps` forward passes, of which the first steps - 1
  are followed by an Euler-Maruyama update and the last decodes the posterior
  at t_max - dt (argmax / a sample). dt sets the discretization bias of the
  decoded law, so t_max and steps are coupled (see configs/sampler/hbfm.yaml).
  Prompt positions are pinned at the clean boundary state throughout. With
  adaptive curvature (`algo.curvature_bound` > 1) position i runs at curvature
  lambda_i * K, which is the same SDE on its own clock: its step is
  lambda_i * dt, lambda read once at the initial state
  (`model.curvature_scale`, experiments/hbfm_rlf_ada_curv/math.md).
  """
  def __init__(self, noise_removal, velocity, use_float64, temperature,
               p_nucleus, top_k, top_k_velocity, t_max, step_type='em',
               gt_method=GT_Method.LINEAR):
    self.noise_removal = noise_removal
    self.velocity = velocity
    self.use_float64 = use_float64
    self.temperature = temperature
    self.p_nucleus = p_nucleus
    self.top_k = top_k
    self.top_k_velocity = top_k_velocity
    self.t_max = t_max
    self.step_type = step_type
    self.gt_method = gt_method

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5, prefix_tokens=None,
                 prefix_lengths=None):
    del eps  # the heat-time grid starts exactly at the origin, t = 0
    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    xt = torch.zeros(num_samples, model.num_tokens, model.backbone.embed_dim,
                     dtype=torch.float64, device=model.device)
    boundary = torch.cat([
      GeoUtils._polar_direction(e) for e in
      model.word_embedding.detach().to(torch.float64).split(
        model.prod_factor_dim, dim=-1)], dim=-1)

    prefix_embeds = None
    if prefix_tokens is not None:
      prefix_embeds = model._clean_state(prefix_tokens).detach()
      self._project_prefix(xt, prefix_embeds, prefix_lengths)
      start_idx = int(prefix_lengths.min())
    else:
      start_idx = 0
    curvature = None
    if model.curvature_bound > 1:
      curvature = model.curvature_scale(xt)

    if num_steps is None:
      num_steps = model.config.sampler.steps
    t_schedule = torch.linspace(0.0, self.t_max, num_steps + 1,
                                dtype=torch.float64, device=model.device)
    return HBFMState(xt=xt, t_schedule=t_schedule, boundary=boundary,
      start_idx=start_idx, step_idx=0, nfe=0, done=False,
      prefix_lengths=prefix_lengths, prefix_tokens=prefix_tokens,
      prefix_embeds=prefix_embeds, curvature=curvature)

  def _last_step_decode(self, state, log_p):
    if self.noise_removal == 'greedy':
      tokens = log_p.argmax(dim=-1)
    elif self.noise_removal == 'ancestral':
      tokens = sample_categorical(log_p.exp())
    else:
      raise ValueError(self.noise_removal)

    if state.prefix_embeds is not None:
      self._project_prefix(tokens, state.prefix_tokens,
                           state.prefix_lengths)
    state.xt = tokens  # replace continuous [B,L,E] with int [B,L]
    state.done = True
    return state

  @staticmethod
  def get_alpha_t_sigma_t(model, state):
    # The schedule's alpha_t at this heat time (time_conversion inverted), for
    # a time-conditioned backbone; zeroed by _process_sigma otherwise.
    B = state.xt.shape[0]
    t = state.t_schedule[state.step_idx]
    mode = model.config.algo.time_conversion_mode
    rate = model.config.algo.time_exp_rate
    if mode == 'unif':
      u = 1.0 - t / model.config.algo.time_range_upper_bound
    elif mode == 'trunc_exp':
      u = 1.0 - torch.expm1(-rate * t) / torch.expm1(
        t.new_tensor(-rate * model.config.algo.time_range_upper_bound))
    else:
      u = torch.exp(-rate * t)
    alpha_t = u if model.invert_time_convention else 1.0 - u
    sigma_t = model._sigma_from_alphat(alpha_t.clamp_min(1e-12)).expand(B, 1)
    return alpha_t, sigma_t

  @staticmethod
  def euler_maruyama_step(z, endpoints, probs, dt, prod_factor_dim,
                          prod_factor_gaussian_curvature):
    """One Euler-Maruyama step of the bridge SDE on every factor.

    Args:
      z: [..., E] Poincaré-Cartesian state (float64).
      endpoints: unit boundary directions of the candidate words, per factor
        concatenated: [V, E] (posterior over the whole vocabulary), [..., k, E]
        (a per-position candidate set) or [..., E] (one endpoint per position).
      probs: posterior weights matching `endpoints`, [..., V] or [..., k], or
        None for one endpoint per position.
      dt: heat-time step, a scalar or [..., 1] (one clock per position).
    """
    tiny = torch.finfo(z.dtype).tiny
    one_minus_eps = 1.0 - torch.finfo(z.dtype).eps
    out = []
    for z_m, e_m, K in zip(z.split(prod_factor_dim, dim=-1),
                           endpoints.split(prod_factor_dim, dim=-1),
                           prod_factor_gaussian_curvature):
      d = z_m.shape[-1]
      R = GeoUtils._curvature_scale(K)
      kappa = 1.0 / R
      w = z_m / R  # unit ball
      # The difference form |e_v - w|^2 keeps full relative precision as the
      # state closes in on a word (unigram2 numerics.md §2).
      if probs is None:
        diff = e_m - w
        expectation = diff / diff.square().sum(-1, keepdim=True).clamp_min(tiny)
      else:
        diff = e_m - w.unsqueeze(-2)                       # [..., V|k, d]
        sq = diff.square().sum(-1, keepdim=True).clamp_min(tiny)
        expectation = (probs.unsqueeze(-1) * diff / sq).sum(-2)
      g2 = 1.0 - w.square().sum(-1, keepdim=True)
      drift = kappa ** 2 * (
        (d - 1) / 2 * g2.square() * expectation - d / 4 * g2 * w)
      noise = kappa * g2 / 2 * torch.randn_like(w) * dt.sqrt()
      w = w + drift * dt + noise
      # Stay strictly inside the ball, at the forward map's own cap.
      norm = w.norm(dim=-1, keepdim=True)
      w = w * (one_minus_eps / norm).clamp(max=1.0)
      out.append(R * w)
    return torch.cat(out, dim=-1)

  @staticmethod
  def sde_step(z, endpoints, probs, t, dt, gamma, prod_factor_dim,
               prod_factor_gaussian_curvature):
    """One step of the marginal-preserving family of the bridge SDE on every
    factor, its diffusion scaled by gamma.

    With b the bridge drift, D = (kappa g2 / 2)^2 I its diffusion matrix
    (g2 = 1 - |w|^2) and p_t the marginal of the learned bridge, every SDE

        dw = [b - (1 - gamma^2) / 2 (div D + D grad log p_t)] dt + gamma sqrt(D) dW

    has the marginals p_t (the Fokker-Planck argument of
    experiments/eflm_sde/derivation.md sec. 6): gamma = 1 is
    `euler_maruyama_step`, gamma = 0 the probability-flow ODE. The score is
    the posterior pull the drift already carries plus the free heat kernel's,
    grad log p_t = sum_v p(v | z_t) grad log P(., e_v) + grad log p_t^free; on
    H^3 the latter is radial, d/drho log p^free = 1/rho - coth rho - rho/tau
    (tau = kappa^2 t), and singular at the origin, so its -rho/tau piece is
    integrated exactly (rho -> rho (1 + dt/t)^{(1 - gamma^2) / 2}, the sqrt(t)
    expansion of the free kernel) and the rest by Euler.

    Args:
      z, endpoints, probs: as in `euler_maruyama_step`.
      t: heat time of the state, a scalar or [..., 1] (one clock per position).
      dt: heat-time step, the shape of `t`.
      gamma: diffusion scale in [0, 1] (float).
    """
    tiny = torch.finfo(z.dtype).tiny
    one_minus_eps = 1.0 - torch.finfo(z.dtype).eps
    ode_weight = 1.0 - gamma ** 2
    out = []
    for z_m, e_m, K in zip(z.split(prod_factor_dim, dim=-1),
                           endpoints.split(prod_factor_dim, dim=-1),
                           prod_factor_gaussian_curvature):
      d = z_m.shape[-1]
      R = GeoUtils._curvature_scale(K)
      kappa = 1.0 / R
      w = z_m / R  # unit ball
      if ode_weight > 0.0:
        if d != 3:
          raise NotImplementedError(
            f'the free heat-kernel score is closed-form on H^3 only; got H^{d}')
        norm = w.norm(dim=-1, keepdim=True)
        direction = w / norm.clamp_min(tiny)
        rho = 2.0 * torch.atanh(norm) * (1.0 + dt / t.clamp_min(tiny)) ** (ode_weight / 2)
        w = torch.tanh(rho / 2) * direction
      if probs is None:
        diff = e_m - w
        expectation = diff / diff.square().sum(-1, keepdim=True).clamp_min(tiny)
      else:
        diff = e_m - w.unsqueeze(-2)                       # [..., V|k, d]
        sq = diff.square().sum(-1, keepdim=True).clamp_min(tiny)
        expectation = (probs.unsqueeze(-1) * diff / sq).sum(-2)
      g2 = 1.0 - w.square().sum(-1, keepdim=True)
      drift = kappa ** 2 * (
        (d - 1) * (1.0 + gamma ** 2) / 4 * g2.square() * expectation
        - (d - 1 + gamma ** 2) / 4 * g2 * w)
      if ode_weight > 0.0:
        # The regular part of the free score, 1/rho - coth rho = -rho/3 + O(rho^3).
        regular = torch.where(rho < 1e-3, -rho / 3,
                              1.0 / rho.clamp_min(tiny) - 1.0 / torch.tanh(rho))
        drift = drift - kappa ** 2 * ode_weight * g2 / 4 * regular * direction
      w = w + drift * dt
      if gamma > 0.0:
        w = w + gamma * kappa * g2 / 2 * torch.randn_like(w) * dt.sqrt()
      # Stay strictly inside the ball, at the forward map's own cap.
      norm = w.norm(dim=-1, keepdim=True)
      w = w * (one_minus_eps / norm).clamp(max=1.0)
      out.append(R * w)
    return torch.cat(out, dim=-1)

  @staticmethod
  def ode_step(z, endpoints, probs, t, dt, prod_factor_dim,
               prod_factor_gaussian_curvature):
    """One step of the probability-flow ODE of the bridge SDE on every factor:
    `sde_step` at gamma = 0, deterministic with the SDE's marginals."""
    return HBFMSampler.sde_step(z, endpoints, probs, t, dt, 0.0,
                                prod_factor_dim, prod_factor_gaussian_curvature)

  def step(self, model, state):
    num_steps = len(state.t_schedule) - 1
    is_last_step = (state.step_idx == num_steps - 1)
    B = state.xt.shape[0]

    alpha_t, sigma_t = self.get_alpha_t_sigma_t(model, state)

    context = SFMContext(temperature=self.temperature, z_sc=None)
    log_p = model.forward(xt=state.xt, sigma=sigma_t, context=context)
    log_p = log_p.to(torch.float64)
    state.nfe += 1

    if self.p_nucleus != 1.0 or self.top_k != -1:
      log_p = utils.top_k_top_p_filtering(log_p,
        top_k=self.top_k, top_p=self.p_nucleus).log_softmax(-1)

    if is_last_step:
      return self._last_step_decode(state, log_p)

    log_p_window = log_p[:, state.start_idx:]  # [B, Lw, V]
    if self.velocity == 'sample':
      v = sample_categorical(log_p_window.exp())          # [B, Lw]
      endpoints, probs = state.boundary[v], None          # [B, Lw, E]
    elif self.velocity == 'exact':
      if self.top_k_velocity > 0:
        log_p_k, idx = torch.topk(log_p_window, self.top_k_velocity, dim=-1)
        endpoints, probs = state.boundary[idx], log_p_k.softmax(-1)  # [B, Lw, k, E], [B, Lw, k]
      else:
        endpoints, probs = state.boundary, log_p_window.exp()        # [V, E], [B, Lw, V]
    else:
      raise ValueError(self.velocity)

    t = state.t_schedule[state.step_idx]
    dt = state.t_schedule[state.step_idx + 1] - t
    if state.curvature is not None:
      t = t * state.curvature[:, state.start_idx:, None]
      dt = dt * state.curvature[:, state.start_idx:, None]
    args = (state.xt[:, state.start_idx:], endpoints, probs)
    factors = (model.prod_factor_dim, model.prod_factor_gaussian_curvature)
    if self.step_type == 'em' or state.step_idx == 0:
      # The origin is a point mass that only the noise spreads: every step
      # type starts with an Euler-Maruyama step (g(0) = 1 for the sde family).
      z = self.euler_maruyama_step(*args, dt, *factors)
    elif self.step_type == 'ode':
      z = self.ode_step(*args, t, dt, *factors)
    elif self.step_type == 'sde':
      gamma = float(get_gscheduler(self.gt_method).g_t(
        state.t_schedule[state.step_idx] / self.t_max))
      z = self.sde_step(*args, t, dt, gamma, *factors)
    else:
      raise ValueError(self.step_type)
    state.xt[:, state.start_idx:] = z
    self._project_prefix(
      state.xt, state.prefix_embeds, state.prefix_lengths)
    state.step_idx += 1
    return state

# ════════════════════════════════════════════════════════════════
#  EFLM Samplers
# ════════════════════════════════════════════════════════════════

@dataclass(kw_only=True)
class EFLMState(BaseState):
  # [B, L, d] float sphere embeddings during integration;
  # replaced by [B, L] int token ids at the final decoding step.
  xt: torch.Tensor
  t_schedule: torch.Tensor
  start_idx: int
  step_idx: int
  nfe: int
  done: bool
  prefix_lengths: torch.Tensor = None  # [B] per-sample lengths
  prefix_tokens: torch.Tensor = None  # [B, L]
  prefix_embeds: torch.Tensor = None  # [B, P, d] sphere embeddings of prefix
  z_sc: torch.Tensor = None  # [B, L, d] self-cond carry (None when off / at k=0)
  eta: float = 0.0
  gt_method: str = GT_Method.LINEAR

@dataclass
class EFLMContext:
  temperature: float = 0.0
  z_sc: torch.Tensor | None = None
  alpha_t: torch.Tensor | None = None

@torch.compile
def elfm_compute_velocity(x, E, log_p, mode, eps):
  p = log_p.exp()
  if mode == 'exact':
    # Euclidean log-map is plain subtraction: v = sum_k p_k (e_k - x) = p @ E - x.
    ein = 'blv,vd->bld' if E.ndim == 2 else 'blk,blkd->bld'
    return torch.einsum(ein, p, E) - x
  elif mode == 'sample':
    target_idx = sample_categorical(p)
    if E.ndim == 2:  # [V, d]
      target = E[target_idx]
    else:            # [B, L, k, d]
      B, L = target_idx.shape
      target = E[
        torch.arange(B, device=E.device)[:, None],
        torch.arange(L, device=E.device)[None, :],
        target_idx]
    return target - x
  else:
    raise ValueError(f'Unknown velocity mode: {mode}')

def eflm_timestep(alpha_t, invert_time_convention, eps):
  """
  timestep is monotonic increasing [0, 1], 0: noise, 1: target
  """
  if invert_time_convention:
    # alpha_t is the noise fraction, decreasing along schedule
    return (1 - alpha_t).clamp(min=eps)
  else:
    # alpha_t is the signal fraction, increasing along schedule
    return alpha_t.clamp(min=eps)

def eflm_norm_factor(alpha_t, invert_time_convention, eps):
  """
  norm factor = 1 - timestep, the noise fraction: the denominator of
  sfm_step_size, so dt * norm_factor recovers the raw timestep interval
  and velocity / norm_factor the flow-matching velocity.
  """
  if invert_time_convention:
    # alpha_t is the noise fraction, decreasing along schedule
    return alpha_t.clamp(min=eps)
  else:
    # alpha_t is the signal fraction, increasing along schedule
    return (1 - alpha_t).clamp(min=eps)
    
class EFLMSampler(Sampler):
  """Euclidean flow-matching sampler: the straight-line analog of SFMSampler.

  Prior is a Gaussian z ~ N(0, prior_cov * I); each Euler step moves along the
  straight line toward the predicted-clean point x_hat = p @ E, where E are the
  RAW (un-normalized) Euclidean token embeddings.
  """

  def __init__(self, noise_removal, velocity, use_float64,
               lerp_float64, eps, temperature, p_nucleus,
               top_k,
               top_k_velocity,
               invert_time_convention,
               prior_cov, psi=None):
    self.psi = psi or Psi()
    self.noise_removal = noise_removal
    self.velocity = velocity
    self.use_float64 = use_float64
    self.lerp_float64 = lerp_float64
    self.eps = eps
    self.temperature = temperature
    self.p_nucleus = p_nucleus
    self.top_k = top_k
    self.top_k_velocity = top_k_velocity
    self.invert_time_convention = invert_time_convention
    self.prior_cov = prior_cov
  @staticmethod
  def gaussian(shape, mean, cov, dtype, device):
    if dtype is None:
      for _param in (cov, mean):
        if torch.is_tensor(_param):
          dtype = _param.dtype
          break
    eps = torch.randn(tuple(shape), dtype=dtype, device=device)

    cov_t = torch.as_tensor(cov, dtype=eps.dtype, device=eps.device)
    if cov_t.ndim < 2:
      if (cov_t < 0).any():
        raise ValueError(
          "wrapped_normal: scalar/diagonal `cov` is a variance and must be "
          f"non-negative; got min(cov)={float(cov_t.min()):.3g}."
        )
      v = eps * cov_t.sqrt()
    else:
      try:
        L = torch.linalg.cholesky(cov_t)
      except RuntimeError as e:
        raise ValueError(
          "wrapped_normal: matrix `cov` must be symmetric positive-definite "
          f"(Cholesky failed for shape {tuple(cov_t.shape)}): {e}"
        ) from e
      # Sigma broadcasts against the sample batch by standard right-aligned
      # matmul rules: cov_t's leading dims must be broadcastable to shape[:-1].
      v = (L @ eps.unsqueeze(-1)).squeeze(-1)
    # Shift by the tangent-space mean (a vector in T_o H^d), broadcasting over
    # the leading batch axes.
    mean_t = torch.as_tensor(mean, dtype=eps.dtype, device=eps.device)
    v = v + mean_t
    return v

  def init_state(
    self,
    model,
    num_samples: int,
    *,
    num_steps: int = None,
    eps: float = 1e-5,
    prefix_tokens: torch.Tensor = None,
    prefix_lengths: torch.Tensor = None,
    eta: float = None):
    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    xt = EFLMSampler.gaussian(
      (num_samples, model.num_tokens, model.backbone.embed_dim),
      mean=0.0, cov=self.prior_cov,
      dtype=torch.float32, device=model.device)

    prefix_embeds = None
    if prefix_tokens is not None:
      prefix_embeds = model.backbone.get_rescaled_embeddings(
        prefix_tokens, model.rho_min, model.rho_max)
      self._project_prefix(xt, prefix_embeds, prefix_lengths)
      start_idx = int(prefix_lengths.min())
    else:
      start_idx = 0

    if num_steps is None:
      num_steps = model.config.sampler.steps
    if eta is None:
      eta = getattr(model.config.sampler, 'eta', 0.0)
    if eta is None or eta < 0:
      raise ValueError(f'EFLM SDE requires sampler.eta >= 0, got {eta}.')
    gt_method = getattr(model.config.sampler, 'gt_method', GT_Method.LINEAR)

    if self.invert_time_convention:
      t_schedule = torch.linspace(eps, 1.0, num_steps + 1,
                                  device=model.device)
    else:
      t_schedule = torch.linspace(1.0, eps, num_steps + 1,
                                  device=model.device)
    state = EFLMState(xt=xt, t_schedule=t_schedule,
      start_idx=start_idx, step_idx=0, nfe=0, done=False,
      prefix_lengths=prefix_lengths,
      prefix_embeds=prefix_embeds,
      prefix_tokens=prefix_tokens,
      eta=eta,
      gt_method=gt_method)
    return state

  def _last_step_decode(self, state, log_p):
    if self.noise_removal == 'greedy':
      tokens = log_p.argmax(dim=-1)
    elif self.noise_removal == 'ancestral':
      tokens = sample_categorical(log_p.exp())
    else:
      raise ValueError(self.noise_removal)

    if state.prefix_embeds is not None:
      self._project_prefix(tokens, state.prefix_tokens,
                           state.prefix_lengths)
    state.xt = tokens  # replace continuous [B,L,d] with int [B,L]
    state.done = True
    return state

  def _select_topk(self, log_p, E, k):
    log_p_k, top_idxs = torch.topk(log_p, k, dim=-1)
    return torch.log_softmax(log_p_k, dim=-1), F.embedding(top_idxs, E)

  def _compute_velocity(self, x, E, log_p):
    return elfm_compute_velocity(
      x, E, log_p, mode=self.velocity, eps=self.eps)

  def _get_step_size(self, model, state):
    _, alpha_t = model.noise(state.t_schedule[state.step_idx])
    _, alpha_s = model.noise(state.t_schedule[state.step_idx + 1])
    return sfm_step_size(
      alpha_t, alpha_s, self.invert_time_convention, self.eps)

  def _sde_update(
    self,
    timestep: torch.Tensor,
    x: torch.FloatTensor,
    velocity: torch.FloatTensor,
    dt: torch.Tensor,
    norm_factor: torch.Tensor,
    eta: float = 0.0,
    gt_method: str = GT_Method.LINEAR,
  ):
    r"""
    Assume time is monotonic increasing T >= t
    velocity: un-normalized, X_T - X_t
    dt: normalized time interval \frac{\Delta t}{1 - t}
    norm_factor: 1 - t (= the noise fraction), so dt * norm_factor and
    velocity / norm_factor recover the flow-time quantities of the
    Euler--Maruyama step (experiments/eflm_sde/derivation.md secs. 7-8).
    """
    # Calibrate the dt and velocity back to regular definition.
    dt = dt * norm_factor
    velocity = velocity / norm_factor

    gt = get_gscheduler(method=gt_method).g_t(timestep)
    wiener_proc = dt.sqrt() * torch.randn_like(x)
    diffusion = eta ** 0.5 * gt * wiener_proc

    coef = (eta * gt ** 2) / (
      2 * (1 - timestep).clamp(min=self.eps))
    drift = (1 + coef * timestep) * velocity - coef * x

    x_update = x + drift * dt + diffusion
    return x_update

  def step(self, model, state):
    num_steps = len(state.t_schedule) - 1
    is_last_step = (state.step_idx == num_steps - 1)

    _, alpha_t = model.noise(state.t_schedule[state.step_idx])
    sigma_t = model._sigma_from_alphat(alpha_t).reshape(-1, 1)

    context = EFLMContext(temperature=self.temperature, z_sc=state.z_sc,
                          alpha_t=alpha_t.reshape(1, 1))
    log_p = model.forward(xt=state.xt, sigma=sigma_t,
                          context=context)
    if self.use_float64:
      log_p = log_p.to(torch.float64)
    state.nfe += 1

    if self.p_nucleus != 1.0 or self.top_k != -1:
      log_p = utils.top_k_top_p_filtering(log_p, 
        top_k=self.top_k, top_p=self.p_nucleus).log_softmax(-1)

    if is_last_step:
      return self._last_step_decode(state, log_p)
    state.z_sc = flow_self_cond_carry(model, log_p, state.xt.dtype)
    # Arguments to compute the velocity field:
    #  v = sum_k p_k * log_{x}(e_k).
    log_p_window = log_p[:, state.start_idx:]  # [B, Lw, V]
    E = model._sc_embed_table().detach()  # [V, d] (radius-rescaled)
    x = state.xt[:, state.start_idx:].to(E)  # [B, L, d]

    if self.lerp_float64:
      E = E.to(torch.float64)
      x = x.to(torch.float64)

    if self.top_k_velocity > 0:
      log_p_v, E = self._select_topk(log_p_window, E, self.top_k_velocity)
    else:
      log_p_v = log_p_window

    vel = self._compute_velocity(x, E, log_p_v)
    dt = self._get_step_size(model, state)

    if state.eta == 0.0:
      x_new = x + dt * vel
    else:
      timestep_t = eflm_timestep(alpha_t=alpha_t, invert_time_convention=self.invert_time_convention, eps=self.eps)
      norm_factor = eflm_norm_factor(alpha_t=alpha_t, invert_time_convention=self.invert_time_convention, eps=self.eps)
      x_new = self._sde_update(
        timestep=timestep_t,
        x=x,
        velocity=vel,
        dt=dt,
        eta=state.eta,
        norm_factor=norm_factor,
        gt_method=state.gt_method,
      )
    if self.psi.kappa < 1:
      _, alpha_s = model.noise(state.t_schedule[state.step_idx + 1])
      x_new = psi_redraw(model, x_new, log_p_window, alpha_s.reshape(1, 1),
                         self.psi.kappa, self.top_k_velocity)
    state.xt[:, state.start_idx:] = x_new.to(state.xt.dtype)
    self._project_prefix(
      state.xt, state.prefix_embeds, state.prefix_lengths)
    state.step_idx += 1
    return state

# ════════════════════════════════════════════════════════════════
#  HFLM Samplers
# ════════════════════════════════════════════════════════════════

class HFLMSampler(Sampler):
  def __init__(self, noise_removal, velocity, use_float64,
               slerp_float64, eps, temperature, p_nucleus,
               top_k,
               top_k_velocity,
               invert_time_convention,
               prior_cov, rho_max, gaussian_curvature=-1.0):
    self.noise_removal = noise_removal
    self.velocity = velocity
    self.use_float64 = use_float64
    self.slerp_float64 = slerp_float64
    self.eps = eps
    self.temperature = temperature
    self.p_nucleus = p_nucleus
    self.top_k = top_k
    self.top_k_velocity = top_k_velocity
    self.invert_time_convention = invert_time_convention
    self.prior_cov = prior_cov
    self.rho_max = rho_max
    self.gaussian_curvature = gaussian_curvature

  def _rho_clamp(self, rhos):
    return self.rho_max * torch.tanh(rhos / self.rho_max)

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5, prefix_tokens=None,
                 prefix_lengths=None):
    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    d = model.backbone.embed_dim
    rhos, u = GeoUtils.wrapped_normal(
      shape=(num_samples, model.num_tokens, d),
      mean=0.0, cov=self.prior_cov,
      dtype=torch.float32, device=model.device)
    rhos_c = self._rho_clamp(rhos)
    xt = GeoUtils.hyperbolic_polar_to_poincare_cartesian(
      rhos_c, u, gaussian_curvature=self.gaussian_curvature)

    prefix_embeds = None
    if prefix_tokens is not None:
      p_rhos, p_thetas = model.backbone.get_hyperbolic_polar_embeddings(
        prefix_tokens)
      prefix_embeds = GeoUtils.hyperbolic_polar_to_poincare_cartesian(
        self._rho_clamp(p_rhos).squeeze(-1), p_thetas,
        gaussian_curvature=self.gaussian_curvature)
      self._project_prefix(xt, prefix_embeds, prefix_lengths)
      start_idx = int(prefix_lengths.min())
    else:
      start_idx = 0

    if num_steps is None:
      num_steps = model.config.sampler.steps

    if self.invert_time_convention:
      t_schedule = torch.linspace(eps, 1.0, num_steps + 1,
                                  device=model.device)
    else:
      t_schedule = torch.linspace(1.0, eps, num_steps + 1,
                                  device=model.device)
    state = SFMState(xt=xt, t_schedule=t_schedule,
      start_idx=start_idx, step_idx=0, nfe=0, done=False,
      prefix_lengths=prefix_lengths,
      prefix_embeds=prefix_embeds,
      prefix_tokens=prefix_tokens)
    return state

  def _last_step_decode(self, state, log_p):
    if self.noise_removal == 'greedy':
      tokens = log_p.argmax(dim=-1)
    elif self.noise_removal == 'ancestral':
      tokens = sample_categorical(log_p.exp())
    else:
      raise ValueError(self.noise_removal)

    if state.prefix_embeds is not None:
      self._project_prefix(tokens, state.prefix_tokens,
                           state.prefix_lengths)
    state.xt = tokens  # replace continuous [B,L,d] with int [B,L]
    state.done = True
    return state

  def _get_step_size(self, model, state):
    _, alpha_t = model.noise(state.t_schedule[state.step_idx])
    _, alpha_s = model.noise(state.t_schedule[state.step_idx + 1])
    return sfm_step_size(
      alpha_t, alpha_s, self.invert_time_convention, self.eps)

  def step(self, model, state):
    num_steps = len(state.t_schedule) - 1
    is_last_step = (state.step_idx == num_steps - 1)

    _, alpha_t = model.noise(state.t_schedule[state.step_idx])
    sigma_t = model._sigma_from_alphat(alpha_t).reshape(-1, 1)

    context = SFMContext(temperature=self.temperature, z_sc=state.z_sc)
    log_p = model.forward(xt=state.xt, sigma=sigma_t,
                          context=context)
    if self.use_float64:
      log_p = log_p.to(torch.float64)
    state.nfe += 1

    if self.p_nucleus != 1.0 or self.top_k != -1:
      log_p = utils.top_k_top_p_filtering(log_p,
        top_k=self.top_k, top_p=self.p_nucleus).log_softmax(-1)

    if is_last_step:
      return self._last_step_decode(state, log_p)
    state.z_sc = flow_self_cond_carry(model, log_p, state.xt.dtype)

    # Geodesic-step toward the predicted-clean token e_{v*}.
    log_p_window = log_p[:, state.start_idx:]  # [B, Lw, V]
    if self.velocity == 'sample':
      v_star = sample_categorical(log_p_window.exp())  # [B, Lw]
    else:
      v_star = log_p_window.argmax(dim=-1)  # [B, Lw]

    dest_rhos, dest_thetas = (
      model.backbone.get_hyperbolic_polar_embeddings(v_star))
    dest_rhos_c = self._rho_clamp(dest_rhos.detach())
    dest_thetas = dest_thetas.detach()

    x = state.xt[:, state.start_idx:]  # current Poincaré point [B, Lw, d]
    # dt is the fraction of the remaining geodesic distance toward predicted-
    # clean (reused sfm_step_size). The clamp guards against a degenerate
    # (negative or huge) dt from a misconfigured schedule that would otherwise
    # drive xt to the Poincaré boundary; it is a no-op for the real log-linear
    # schedule where dt in (0, 1). It does not make arbitrary schedules safe.
    dt = self._get_step_size(model, state).clamp(0.0, 1.0)
    dt = dt.reshape(-1, 1, 1)

    if self.slerp_float64:
      x = x.to(torch.float64)
      dest_rhos_c = dest_rhos_c.to(torch.float64)
      dest_thetas = dest_thetas.to(torch.float64)
      dt = dt.to(torch.float64)

    x_new = HyperbolicHeatKernel.geodesic(
      t=dt,
      gaussian_curvature=self.gaussian_curvature,
      src_cartesian=x,
      cartesian_model=Geometry.POINCARE,
      dest_radial=dest_rhos_c.squeeze(-1),
      dest_angular=dest_thetas,
      output_coord=Coordinate.CARTESIAN)

    state.xt[:, state.start_idx:] = x_new.to(state.xt.dtype)
    self._project_prefix(
      state.xt, state.prefix_embeds, state.prefix_lengths)
    state.step_idx += 1
    return state

# ════════════════════════════════════════════════════════════════
#  FLM Samplers
# ════════════════════════════════════════════════════════════════

# ── Pure step functions (usable from distillation training) ──
def flm_euler_step(z, x_1_pred_probs, gamma_t, gamma_d):
  """One Euler ODE step for FLM.

  Args:
    z: current state (B, L, V)
    x_1_pred_probs: exp(log_softmax(model_output)) (B, L, V)
    gamma_t: current gamma (B,) or scalar
    gamma_d: step size in gamma space (B,) or scalar
  Returns:
    updated z (B, L, V)
  """
  if not isinstance(gamma_t, (int, float)):
    gamma_t = gamma_t.view(-1, 1, 1)
  if not isinstance(gamma_d, (int, float)):
    gamma_d = gamma_d.view(-1, 1, 1)
  v = (x_1_pred_probs - z) / (1.0 - gamma_t + 1e-5)
  return z + gamma_d * v


@dataclass(kw_only=True)
class FLMState(BaseState):
  xt: torch.Tensor        # (B, L, V) continuous
  t_vals: torch.Tensor    # (num_steps+1,) time grid
  step_idx: int
  nfe: int
  done: bool
  start_idx: int          # prefix length


@dataclass
class FLMContext:
  temperature: float = 1.0


class FLMEulerSampler(Sampler):
  """Euler ODE sampler for base FLM.

  NOTE: unlike the original FLM codebase, we cast to float64 by
  default for consistency with MDLM / DUO samplers.
  """

  def __init__(self, use_float64=False, temperature=1.0):
    self.use_float64 = use_float64
    self.temperature = temperature

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5, prefix_tokens=None,
                 prefix_lengths=None):
    if num_steps is None:
      num_steps = model.config.sampler.steps
    V = model.vocab_size
    L = model.num_tokens
    device = model.device

    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    z = torch.randn(
      num_samples, L, V, device=device, dtype=model.dtype)
    prefix_onehot = None
    if prefix_tokens is not None:
      prefix_onehot = F.one_hot(
        prefix_tokens, V).float().to(device)
      start_idx = int(prefix_lengths.min())
      self._project_prefix(z, prefix_onehot, prefix_lengths)
    else:
      start_idx = 0

    t_vals = torch.linspace(0.0, 1.0, num_steps + 1,
                            device=device)
    state = FLMState(
      xt=z, t_vals=t_vals, step_idx=0,
      nfe=0, done=False, start_idx=start_idx,
      prefix_tokens=prefix_onehot,
      prefix_lengths=prefix_lengths)
    return state

  def step(self, model, state):
    num_steps = len(state.t_vals) - 1
    is_last = state.step_idx == num_steps - 1
    B = state.xt.shape[0]

    t_curr = state.t_vals[state.step_idx]
    t_next = state.t_vals[state.step_idx + 1]
    t_in = t_curr.expand(B)

    gamma_t = model._alpha_t_to_gamma(t_in)
    gamma_next = model._alpha_t_to_gamma(t_next.expand(B))
    gamma_d = gamma_next - gamma_t

    log_p = model.forward(
      xt=state.xt, sigma=t_in.unsqueeze(-1),
      context=FLMContext(temperature=self.temperature))
    state.nfe += 1
    if self.use_float64:
      log_p = log_p.to(torch.float64)
    x_1_pred = log_p.exp()

    if is_last:
      state.xt = log_p.argmax(dim=-1)
      state.done = True
    else:
      state.xt = flm_euler_step(
        state.xt, x_1_pred, gamma_t, gamma_d)
      self._project_prefix(
        state.xt, state.prefix_tokens, state.prefix_lengths)

    state.step_idx += 1
    return state


# ── CANDI sampler ─────────────────────────────────────────────

@dataclass(kw_only=True)
class CANDIState(BaseState):
  xt: torch.Tensor           # (B,L,V) continuous or (B,L) tokens
  clean_mask: torch.Tensor   # (B,L)
  timesteps: torch.Tensor    # (num_steps+1,)
  sigmas: torch.Tensor       # (num_steps+1,)
  dt: float
  step_idx: int
  nfe: int
  done: bool
  mode: str                  # 'nocache', 'cached', 'pure_cont'
  embedding_cache: torch.Tensor = None
  denoised: torch.Tensor = None
  # Precomputed prefix data (None when no prefix)
  prefix_mask: torch.Tensor = None       # (B, L) bool
  prefix_onehot: torch.Tensor = None     # (B, P, V) for nocache/pure_cont
  prefix_embeddings: torch.Tensor = None # (B, P, D) for cached mode


class CANDISampler(Sampler):
  """Sampler for CANDI (hybrid continuous-discrete diffusion).

  Supports three modes (auto-detected from the model config):
    - nocache:   alternates continuous + discrete steps
    - cached:    continuous step in embedding space + optimized discrete
    - pure_cont: only continuous denoising steps
  """

  def __init__(self):
    pass

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5,
                 prefix_tokens=None,
                 prefix_lengths=None):
    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    if num_steps is None:
      num_steps = model.config.sampler.steps

    x = model.prior_sample(num_samples, model.num_tokens)
    timesteps = torch.linspace(
      0.999, eps, num_steps + 1, device=model.device)
    dt = (1 - eps) / num_steps
    embedding_cache = None

    # Determine mode and sigma schedule
    if model.pure_continuous or model.is_embed:
      mode = 'pure_cont'
      sigmas = model.get_continuous_noise_sched_pure_cont(
        timesteps)
      clean_mask = torch.zeros(
        num_samples, model.num_tokens, device=x.device)
    elif model.candi_sampler == 'cached':
      mode = 'cached'
      if model.use_percentile_scheduling:
        sigmas = model.get_continuous_from_discrete_noise(
          timesteps)
      else:
        sigmas = candi_utils.inference_sigmas(
          num_steps + 1, model.sigma_min,
          model.sigma_max).to(model.device)
      embedding_cache = model.backbone.get_embedding(x)
      clean_mask = torch.zeros(
        num_samples, model.num_tokens,
        device=x.device, dtype=torch.bool)
      x = x.argmax(dim=-1)  # convert to token IDs
    else:
      mode = 'nocache'
      if model.use_percentile_scheduling:
        sigmas = model.get_continuous_from_discrete_noise(
          timesteps)
      else:
        sigmas = candi_utils.inference_sigmas(
          num_steps + 1, model.sigma_min,
          model.sigma_max).to(model.device)
      clean_mask = torch.zeros(
        num_samples, model.num_tokens, device=x.device)

    # Precompute prefix data
    prefix_mask_full = None
    prefix_onehot = None
    prefix_embeddings = None
    if prefix_tokens is not None:
      P = prefix_tokens.shape[1]
      L = model.num_tokens
      positions = torch.arange(L, device=x.device)
      prefix_mask_full = (positions[None, :]
                          < prefix_lengths[:, None])  # (B, L)
      if mode == 'cached':
        prefix_embeddings = model.backbone.get_embedding(
          prefix_tokens)  # (B, P, D)
        x[:, :P] = torch.where(
          prefix_mask_full[:, :P],
          prefix_tokens, x[:, :P])
        embedding_cache[:, :P] = torch.where(
          prefix_mask_full[:, :P].unsqueeze(-1),
          prefix_embeddings, embedding_cache[:, :P])
      else:
        V = x.shape[-1]
        prefix_onehot = F.one_hot(
          prefix_tokens, V).float().to(x.device)  # (B, P, V)
        x[:, :P] = torch.where(
          prefix_mask_full[:, :P].unsqueeze(-1),
          prefix_onehot, x[:, :P])
      clean_mask[prefix_mask_full] = True

    state = CANDIState(
      xt=x, clean_mask=clean_mask,
      timesteps=timesteps, sigmas=sigmas, dt=dt,
      step_idx=0, nfe=0, done=False, mode=mode,
      embedding_cache=embedding_cache,
      prefix_tokens=prefix_tokens,
      prefix_lengths=prefix_lengths,
      prefix_mask=prefix_mask_full,
      prefix_onehot=prefix_onehot,
      prefix_embeddings=prefix_embeddings)
    return state

  def step(self, model, state):
    i = state.step_idx
    num_steps = len(state.timesteps) - 1
    t = state.timesteps[i]
    sigma_s = state.sigmas[i]
    sigma_t = state.sigmas[i + 1]

    if state.mode == 'nocache':
      x_cont, p_x0 = model._continuous_step(
        state.xt, t, sigma_s=sigma_s, sigma_t=sigma_t,
        clean_mask=state.clean_mask)
      state.xt, state.clean_mask = model._discrete_step(
        x_cont, p_x0, t, state.dt,
        prev_clean_mask=state.clean_mask)

    elif state.mode == 'cached':
      state.embedding_cache, x0_hat = (
        model._continuous_step_cache(
          state.xt, t, sigma_s=sigma_s, sigma_t=sigma_t,
          clean_mask=state.clean_mask.float(),
          embedding_cache=state.embedding_cache))
      state.xt, state.clean_mask = (
        model._discrete_step_optimized(
          x0_hat, state.xt, t, state.dt,
          prev_clean_mask=state.clean_mask))

    elif state.mode == 'pure_cont':
      state.xt, state.denoised = model._continuous_step(
        state.xt, t, sigma_s=sigma_s, sigma_t=sigma_t,
        clean_mask=state.clean_mask,
        is_embed=model.is_embed)

    # Restore prefix after each step
    if state.prefix_mask is not None:
      P = state.prefix_tokens.shape[1]
      m = state.prefix_mask[:, :P]
      if state.mode == 'cached':
        state.xt[:, :P] = torch.where(
          m, state.prefix_tokens, state.xt[:, :P])
        state.embedding_cache[:, :P] = torch.where(
          m.unsqueeze(-1),
          state.prefix_embeddings,
          state.embedding_cache[:, :P])
      else:
        self._project_prefix(
          state.xt, state.prefix_onehot,
          state.prefix_lengths)
      state.clean_mask[state.prefix_mask] = True

    state.nfe += 1
    state.step_idx += 1
    if state.step_idx >= num_steps:
      # Convert to token IDs
      if state.mode == 'pure_cont' and model.is_embed:
        state.xt = state.denoised.argmax(dim=-1)
      elif state.mode != 'cached':
        # nocache and pure_cont (non-embed) have continuous xt
        state.xt = state.xt.argmax(dim=-1)
      # cached mode: xt is already token IDs
      state.done = True
    return state


def run_sampler(sampler, model, num_samples, *,
               num_steps=None, eps=1e-5, prefix_tokens=None,
               prefix_lengths=None):
  state = sampler.init_state(model, num_samples,
                             num_steps=num_steps, eps=eps,
                             prefix_tokens=prefix_tokens,
                             prefix_lengths=prefix_lengths)
  while not state.done:
    state = sampler.step(model, state)
  return state.xt, sampler.metadata(state)


@dataclass(kw_only=True)
class LangFlowState(BaseState):
  xt: torch.Tensor          # [B, L, d] during integration; [B, L] ids after argmax
  gammas: torch.Tensor      # [N+1]
  alphas: torch.Tensor      # [N+1]
  sigmas: torch.Tensor      # [N+1]
  z_sc: torch.Tensor        # [B, L, d] self-cond carry (zeros at k=0)
  step_idx: int
  nfe: int
  done: bool
  start_idx: int = 0                   # window start: first non-common-prefix position
  prefix_embeds: torch.Tensor = None   # (B, P, d) clean raw embeds, or None
  prefix_tokens: torch.Tensor = None   # (B, P) int64, or None
  prefix_lengths: torch.Tensor = None  # (B,) int64, or None

@torch.compile
def langflow_compute_zhat(x, E, log_p, mode):
  # Predicted-clean point zhat = E^T xhat (paper Alg.2). Unlike the SFM/EFLM
  # velocity target this is the POINT itself (no `- x`): the LangFlow Euler-on-
  # gamma update is affine, not a geodesic/straight-line step. `x` is unused and
  # kept only to mirror the SFM/EFLM *_compute_velocity signature.
  p = log_p.exp()
  if mode == 'exact':
    ein = 'blv,vd->bld' if E.ndim == 2 else 'blk,blkd->bld'
    return torch.einsum(ein, p, E)
  elif mode == 'sample':
    target_idx = sample_categorical(p)
    if E.ndim == 2:  # [V, d]
      return E[target_idx]
    # [B, L, k, d]
    B, L = target_idx.shape
    return E[
      torch.arange(B, device=E.device)[:, None],
      torch.arange(L, device=E.device)[None, :],
      target_idx]
  else:
    raise ValueError(f'Unknown velocity mode: {mode}')

class LangFlowSampler(Sampler):
  """Euler-on-gamma sampler (LangFlow Algorithm 2), always-on self-conditioning.

  Decode knobs mirror SFMSampler so every model decodes identically in the fair
  comparison. For LangFlow the "velocity" target IS the predicted-clean embedding
  zhat = E^T xhat_theta that enters the affine Euler-on-gamma update (no geodesic
  step): velocity='exact' -> sum_k p_k e_k (paper Alg.2); velocity='sample' ->
  sampled-token embedding; top_k_velocity=k>0 restricts zhat to the top-k tokens
  (k=1 => argmax endpoint, the analog of S-FLM top_k_velocity=1); -1 => full vocab.
  noise_removal='greedy' -> final-step argmax (Alg.2); 'ancestral' -> sample.
  Embeddings are RAW (Option A), never sphere-normalized. Defaults (exact / -1 /
  greedy) reproduce paper Algorithm 2 exactly."""

  def __init__(self, noise_removal, velocity, use_float64, temperature,
               p_nucleus, top_k, top_k_velocity):
    self.noise_removal = noise_removal
    self.velocity = velocity
    self.use_float64 = use_float64
    self.temperature = temperature
    self.p_nucleus = p_nucleus
    self.top_k = top_k
    self.top_k_velocity = top_k_velocity

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5, prefix_tokens=None,
                 prefix_lengths=None):
    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    N = num_steps or model.config.sampler.steps
    lo, hi = model.noise._gamma_clip_bounds()
    k = torch.arange(N + 1, device=model.device)
    q = (1 - k / N).clamp(model.noise.q_clip, 1 - model.noise.q_clip)
    gammas = (model.noise.P_mu
              - model.noise.P_beta * torch.log(-torch.log(q))).clamp(lo, hi)
    alphas, sigmas = model.noise.alpha_sigma_from_gamma(gammas)
    xt = torch.randn(num_samples, model.num_tokens,
                     model.backbone.embed_dim, device=model.device,
                     dtype=torch.float32) * sigmas[0]
    # Prefix conditioning (e.g. sudoku clues): clamp prefix positions to the
    # CLEAN raw embeddings at every step — matches LangFlow.q_xt, which keeps
    # valid_tokens=0 positions clean at all noise levels during training.
    prefix_embeds = None
    if prefix_tokens is not None:
      prefix_embeds = model.backbone.get_raw_embeddings(
        prefix_tokens).to(xt.dtype)
      self._project_prefix(xt, prefix_embeds, prefix_lengths)
      # Positions before the shortest prefix are clean for ALL samples, so the
      # Euler update skips them (matches SFMSampler); _project_prefix re-clamps
      # the remaining variable-length prefix positions each step.
      start_idx = int(prefix_lengths.min())
    else:
      start_idx = 0

    if num_steps is None:
      num_steps = model.config.sampler.steps


    z_sc = torch.zeros_like(xt)
    return LangFlowState(xt=xt, gammas=gammas, alphas=alphas,
                         sigmas=sigmas, z_sc=z_sc, step_idx=0,
                         nfe=0, done=False, start_idx=start_idx,
                         prefix_embeds=prefix_embeds,
                         prefix_tokens=prefix_tokens,
                         prefix_lengths=prefix_lengths)

  def _last_step_decode(self, state, log_p):
    if self.noise_removal == 'greedy':
      tokens = log_p.argmax(dim=-1)
    elif self.noise_removal == 'ancestral':
      tokens = sample_categorical(log_p.exp())
    else:
      raise ValueError(self.noise_removal)
    if state.prefix_tokens is not None:
      self._project_prefix(tokens, state.prefix_tokens,
                           state.prefix_lengths)
    state.xt = tokens  # replace continuous [B, L, d] with int [B, L]
    state.done = True
    return state

  def _select_topk(self, log_p, E, k):
    log_p_k, top_idxs = torch.topk(log_p, k, dim=-1)
    return torch.log_softmax(log_p_k, dim=-1), F.embedding(top_idxs, E)

  def _compute_zhat(self, x, E, log_p):
    return langflow_compute_zhat(x, E, log_p, mode=self.velocity)

  def step(self, model, state):
    import algo
    N = len(state.gammas) - 1
    is_last = (state.step_idx == N)
    k = state.step_idx
    B = state.xt.shape[0]
    gamma_k = state.gammas[k].expand(B)
    alpha_k, sigma_k = state.alphas[k], state.sigmas[k]
    ctx = algo.LangFlowContext(
      z_sc=state.z_sc,
      alpha=alpha_k.reshape(1, 1).expand(B, 1),
      sigma=sigma_k.reshape(1, 1).expand(B, 1),
      r=1.0, temperature=self.temperature)
    log_p = model.forward(x0=None, xt=state.xt, sigma=gamma_k, context=ctx)
    if self.use_float64:
      log_p = log_p.to(torch.float64)
    state.nfe += 1

    if self.p_nucleus != 1.0 or self.top_k != -1:
      log_p = utils.top_k_top_p_filtering(
        log_p, top_k=self.top_k, top_p=self.p_nucleus).log_softmax(-1)

    if is_last:
      return self._last_step_decode(state, log_p)

    log_p_window = log_p[:, state.start_idx:]
    # RAW (Option A) embeddings; match log_p dtype so the float64 path is exact.
    E = model.backbone.sphere_embed.weight.detach().to(log_p.dtype)
    # Self-conditioning carry stays the SOFT full-vocab predicted-clean (probs @ E),
    # matching training (algo.LangFlow._self_cond_pass) -- FULL sequence, since the
    # next forward attends over all positions and needs a self-cond signal at each.
    state.z_sc = torch.einsum('blv,vd->bld', log_p.exp(), E).to(state.xt.dtype)

    # The Euler update only touches positions >= start_idx: the common prefix stays
    # clean (it would be overwritten by _project_prefix anyway). Only the update is
    # windowed; the forward and z_sc above are full-sequence.
    x = state.xt[:, state.start_idx:].to(log_p.dtype)
    # Predicted-clean endpoint for the update honors velocity / top_k_velocity.
    if self.top_k_velocity > 0:
      log_p_v, E = self._select_topk(log_p_window, E, self.top_k_velocity)
    else:
      log_p_v = log_p_window
    zhat = self._compute_zhat(x, E, log_p_v)

    a_next, s_next = state.alphas[k + 1], state.sigmas[k + 1]
    state.xt[:, state.start_idx:] = (s_next * (x / sigma_k
                + (a_next / s_next - alpha_k / sigma_k) * zhat)).to(state.xt.dtype)
    self._project_prefix(state.xt, state.prefix_embeds,
                         state.prefix_lengths)
    state.step_idx += 1
    return state

@dataclass(kw_only=True)
class RePlaidState(BaseState):
  # [B, L, d] z_t during sampling; [B, L] word ids after the readout.
  xt: torch.Tensor
  gammas: torch.Tensor                 # [steps] gamma on the uniform t grid 1 -> 0
  start_idx: int
  step_idx: int
  nfe: int
  done: bool
  prefix_embeds: torch.Tensor = None   # [B, P, d] clean embeddings of the prefix
  prompt: torch.Tensor = None          # [B, L] the words the prompt positions read
  prompt_mask: torch.Tensor = None     # [B, L] bool


class RePlaidSampler(Sampler):
  """RePlaid's default sampler (Eq. 14; Plaid sample.py): the ancestral step
  of the VDM posterior p(z_s | z_t) = q(z_s | z_t, e = e_theta) on a uniform t
  grid from 1 to 0, then the readout of the logits at t = 0. `steps` counts
  network evaluations: steps - 1 updates and the readout.

  top_k_velocity = k > 0 restricts e_theta = x_theta E to the k likeliest
  words (1: the argmax word's embedding), the analog of the flow samplers'."""

  def __init__(self, noise_removal, use_float64, top_k_velocity, psi=None):
    self.psi = psi or Psi()
    self.noise_removal = noise_removal
    self.use_float64 = use_float64
    self.top_k_velocity = top_k_velocity

  def init_state(self, model, num_samples, *,
                 num_steps=None, eps=1e-5, prefix_tokens=None,
                 prefix_lengths=None):
    del eps  # the grid ends at t = 0, where gamma = gamma_0 is finite
    self._validate_prefix_args(prefix_tokens, prefix_lengths)
    if num_steps is None:
      num_steps = model.config.sampler.steps
    gammas, _ = model.noise.gamma(
      torch.linspace(1.0, 0.0, num_steps, device=model.device))
    xt = torch.randn(num_samples, model.num_tokens,
                     model.backbone.embed_dim, device=model.device)
    state = RePlaidState(xt=xt, gammas=gammas, start_idx=0, step_idx=0,
                         nfe=0, done=False, prefix_tokens=prefix_tokens,
                         prefix_lengths=prefix_lengths)
    if prefix_tokens is not None:
      state.prefix_embeds = model.backbone.get_sphere_embeddings(prefix_tokens)
      self._project_prefix(xt, state.prefix_embeds, prefix_lengths)
      state.start_idx = int(prefix_lengths.min())
      state.prompt = F.pad(
        prefix_tokens, (0, model.num_tokens - prefix_tokens.shape[1]))
      state.prompt_mask = (torch.arange(model.num_tokens, device=model.device)
                           < prefix_lengths[:, None])
    return state

  def step(self, model, state):
    k = state.step_idx
    gamma_t = state.gammas[k]
    gamma = gamma_t.expand(len(state.xt))
    log_p = model.forward(
      xt=state.xt, sigma=gamma,
      context=model.context(gamma, state.prompt, state.prompt_mask))
    if self.use_float64:
      log_p = log_p.to(torch.float64)
    state.nfe += 1

    if k == len(state.gammas) - 1:
      if self.noise_removal == 'greedy':
        tokens = log_p.argmax(dim=-1)
      else:
        tokens = sample_categorical(log_p.exp())
      if state.prefix_tokens is not None:
        self._project_prefix(tokens, state.prefix_tokens,
                             state.prefix_lengths)
      state.xt = tokens  # replace continuous [B, L, d] with int [B, L]
      state.done = True
      return state

    log_p = log_p[:, state.start_idx:]
    E = model.word_directions().to(log_p.dtype)  # [V, d]
    if self.top_k_velocity > 0:
      top_p, top_idx = torch.topk(log_p, self.top_k_velocity, dim=-1)
      e_theta = torch.einsum(
        'blk,blkd->bld', top_p.softmax(-1), F.embedding(top_idx, E))
    else:
      e_theta = log_p.exp() @ E

    gamma_s = state.gammas[k + 1]
    alpha_t = torch.sigmoid(-gamma_t).sqrt()
    alpha_s = torch.sigmoid(-gamma_s).sqrt()
    c = -torch.expm1(gamma_s - gamma_t)
    z = state.xt[:, state.start_idx:].to(log_p.dtype)
    z = ((1 - c) * alpha_s / alpha_t * z + c * alpha_s * e_theta
         + (c * (1 - alpha_s ** 2)).sqrt() * torch.randn_like(z))
    if self.psi.kappa < 1:
      z = psi_redraw(model, z, log_p, alpha_s, self.psi.kappa,
                     self.top_k_velocity)
    state.xt[:, state.start_idx:] = z.to(state.xt.dtype)
    self._project_prefix(state.xt, state.prefix_embeds, state.prefix_lengths)
    state.step_idx += 1
    return state


def get_sampler(config):
  s = config.sampler
  psi = Psi(kappa=s.get('psi_kappa', 1.0), eta=s.get('psi_eta', 0.0))

  if s.predictor == 'replaid':
    return RePlaidSampler(noise_removal=s.noise_removal,
                          use_float64=s.use_float64,
                          top_k_velocity=s.top_k_velocity, psi=psi)

  if s.predictor == 'langflow':
    return LangFlowSampler(noise_removal=s.noise_removal,
                           velocity=s.velocity,
                           use_float64=s.use_float64,
                           temperature=s.temperature,
                           p_nucleus=s.p_nucleus, top_k=s.top_k,
                           top_k_velocity=s.top_k_velocity)

  if s.predictor == 'ancestral':
    return AncestralSampler(
      use_float64=s.use_float64,
      noise_removal=s.noise_removal,
      steps_policy=s.steps_policy,
      temperature=s.temperature,
      posterior_decode=s.get('posterior_decode', False),
      posterior_decode_weight=s.get('posterior_decode_weight', 1.0),
      last_step_evidence=s.get('last_step_evidence', 0.0), psi=psi)

  if s.predictor == 'ar':
    return ARSampler(
      use_float64=s.use_float64,
      kv_cache=s.use_kv_cache,
      greedy=s.greedy,
      early_stopping=s.early_stopping,
      temperature=s.temperature,
      p_nucleus=s.p_nucleus)

  if s.predictor == 'eflm':
    return EFLMSampler(noise_removal=s.noise_removal,
      velocity=s.velocity, use_float64=s.use_float64,
      lerp_float64=config.algo.slerp_precision=='float64',
      eps=config.algo.eps, temperature=s.temperature,
      p_nucleus=s.p_nucleus, top_k=s.top_k,
      top_k_velocity=s.top_k_velocity,
      invert_time_convention=config.algo.invert_time_convention,
      prior_cov=config.algo.prior_cov, psi=psi)

  if s.predictor == 'sfm':
    return SFMSampler(noise_removal=s.noise_removal,
      velocity=s.velocity, use_float64=s.use_float64,
      slerp_float64=config.algo.slerp_precision=='float64',
      eps=config.algo.eps, temperature=s.temperature,
      p_nucleus=s.p_nucleus, top_k=s.top_k,
      top_k_velocity=s.top_k_velocity,
      invert_time_convention=config.algo.invert_time_convention, psi=psi)

  if s.predictor == 'hflm':
    return HFLMSampler(noise_removal=s.noise_removal,
      velocity=s.velocity, use_float64=s.use_float64,
      slerp_float64=config.algo.slerp_precision=='float64',
      eps=config.algo.eps, temperature=s.temperature,
      p_nucleus=s.p_nucleus, top_k=s.top_k,
      top_k_velocity=s.top_k_velocity,
      invert_time_convention=config.algo.invert_time_convention,
      prior_cov=config.algo.prior_cov, rho_max=config.algo.rho_max,
      gaussian_curvature=config.algo.gaussian_curvature)

  if s.predictor == 'hbfm':
    return HBFMSampler(noise_removal=s.noise_removal,
      velocity=s.velocity, use_float64=s.use_float64,
      temperature=s.temperature, p_nucleus=s.p_nucleus, top_k=s.top_k,
      top_k_velocity=s.top_k_velocity, t_max=s.t_max,
      step_type=s.step_type, gt_method=s.gt_method)

  if s.predictor == 'flm_euler':
    return FLMEulerSampler(
      use_float64=s.use_float64,
      temperature=s.temperature)

  if s.predictor == 'candi':
    return CANDISampler()

  raise ValueError(f'Unknown sampler predictor: {s.predictor}')
