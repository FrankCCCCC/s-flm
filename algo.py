import torch
import collections
from dataclass_patch import dataclass

import samplers
from trainer import trainer_base
from trainer.trainer_base import FLMTrainingContext, CANDITrainingContext
import torch.nn.functional as F
import utils
import flm_utils
import candi_utils
import models.flm_dit
from numeric.hyper_model import HyperbolicModelBase
from numeric.geo_bridge import (
  GeoUtils, HyperbolicHeatKernel, BinaryHyperbolicHeatKernel,
  Coordinate, Geometry)
from numeric.horosphere import HorosphereGeometry
from numeric.loss import HyperBridge, Loss


class AR(trainer_base.TrainerBase):
  def __init__(self, config, tokenizer):
    vocab_size = tokenizer.vocab_size
    if (not hasattr(tokenizer, 'mask_token')
        or tokenizer.mask_token is None):
      self.mask_index = vocab_size
      vocab_size += 1
    else:
      self.mask_index = tokenizer.mask_token_id
    super().__init__(config, tokenizer,
                     vocab_size=vocab_size)
    self.save_hyperparameters()
    self._validate_configuration()

  def _validate_configuration(self):
    super()._validate_configuration()
    assert not self.config.algo.time_conditioning
    assert self.config.prior.type == 'none'

  def _process_model_input(self, x0, valid_tokens):
    input_tokens = x0[:, :-1]
    output_tokens = x0[:, 1:]
    valid_tokens = valid_tokens[:, 1:]
    return input_tokens, output_tokens, valid_tokens

  def _process_model_output(
      self, model_output, xt, sigma, context=None):
    del xt, sigma, context
    model_output[:, :, self.mask_index] = self.neg_infinity
    return torch.log_softmax(model_output, dim=-1)

  def _process_sigma(self, sigma, context=None):
    return None

  def nll(self, input_tokens, output_tokens, context,
          current_accumulation_step, train_mode,
          valid_tokens=None):
    del train_mode, current_accumulation_step, valid_tokens, context

    x0 = input_tokens
    output = self.forward(xt=x0, sigma=None)
    per_token_nll =  - output.gather(
      -1, output_tokens[:, :, None])[:, :, 0]
    return per_token_nll, None


class MDLM(trainer_base.AbsorbingState):
  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self.post_process_mode = config.algo.post_process_mode
    self._validate_configuration()

  def _process_model_output_log_probs(
      self, model_output, xt, sigma):
    del sigma
    model_output[:, :, self.mask_index] += self.neg_infinity

    # Normalize the model_output such that x.exp() is
    # a probability distribution over vocab_size.
    model_output = model_output - torch.logsumexp(
      model_output, dim=-1, keepdim=True)
    # Apply updates directly in the logits matrix.
    # For the logits of the unmasked tokens, set all values
    # to -infinity except for the indices corresponding to
    # the unmasked tokens.
    unmasked_indices = (xt != self.mask_index)
    model_output[unmasked_indices] = self.neg_infinity
    model_output[unmasked_indices, xt[unmasked_indices]] = 0
    return model_output

  def _process_model_output_logits(self, model_output, xt, sigma):
    del sigma
    model_output[..., self.mask_index] = self.neg_infinity
    xt_unsq = xt.unsqueeze(-1)
    unmasked = (xt != self.mask_index)[..., None]
    deterministic = model_output.new_full(
      model_output.shape, self.neg_infinity)
    deterministic.scatter_(-1, xt_unsq, 0.0)
    # For masked positions, return raw logits (unnormalized).
    return torch.where(unmasked, deterministic, model_output)

  def _validate_configuration(self):
    super()._validate_configuration()
    if self.post_process_mode not in {
      'log_probs', 'logits'}:
      raise ValueError(self.post_process_mode)

  def _process_model_output(
      self, model_output, xt, sigma, context=None):
    del context
    if self.post_process_mode == 'log_probs':
      return self._process_model_output_log_probs(
        model_output, xt, sigma)
    elif self.post_process_mode == 'logits':
      return self._process_model_output_logits(
        model_output, xt, sigma)
    else:
      raise ValueError(self.post_process_mode)

  def nll_per_token(self, log_x_theta, xt, x0, alpha_t,
                    dalpha_t, low_var=False, context=None,
                    train_mode=False):
    del context, xt, train_mode
    log_p_theta = torch.gather(
      input=log_x_theta,
      dim=-1,
      index=x0[:, :, None]).squeeze(-1)
    if low_var:
      loss_coefficient = -1
    else:
      loss_coefficient = dalpha_t / (1 - alpha_t)
    return loss_coefficient * log_p_theta

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    if self.post_process_mode == 'logits':
      raise ValueError(
        'post_process_mode=logits is sampling-only. '
        'Use log_probs mode for training or evaluation.')
    return super().nll(
      x0=x0,
      output_tokens=output_tokens,
      context=context,
      current_accumulation_step=current_accumulation_step,
      train_mode=train_mode,
      valid_tokens=valid_tokens)


class DUO_BASE(trainer_base.UniformState):
  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self._validate_configuration()

  def on_save_checkpoint(self, checkpoint):
    checkpoint['state_dict'] = collections.OrderedDict(
      (k, v) for k, v in checkpoint['state_dict'].items()
      if not k.startswith('teacher'))
    super().on_save_checkpoint(checkpoint)

  def on_load_checkpoint(self, checkpoint):
    checkpoint['state_dict'] = collections.OrderedDict(
      (k, v) for k, v in checkpoint['state_dict'].items()
      if not k.startswith('teacher'))
    super().on_load_checkpoint(checkpoint)

  def _process_model_output(
      self, model_output, xt, sigma, context=None):
    r"""
    Posterior parametrization (Bayes: $q(x_0 | x_t) \propto p(x_0) q(x_t | x_0)$): Hold out the model prediction $x_theta(k)$
    and consider the evidence $q(x_t | x_0)$ individually. Compute $p(x_0 = k | x_t) \propto x_theta(k) q(x_t | x_0 = k)$, 
    where $x_theta$ = softmax(logits) is the model's prediction (log_x = log x_theta; model_output = logits / temperature).
    The result log_p is returned; the loss and the sampler use it as log x_theta. w = `algo.posterior_model_param_weight`;
    w = 0 is the regular log softmax(model_output).

    ## Concept
    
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
      p(x_0 = k | x_t = k) \propto x_theta(k) q(x_t = k | x_0 = k) = x_theta(k) (alpha_t + a)
    else:
      p(x_0 = k | x_t = j) \propto x_theta(k) q(x_t = j | x_0 = k) = x_theta(k) a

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

    ## Log Noise Scale $\sigma$

    The log noise scale is $\sigma = -\log \alpha_t$ (time conditioning). `forward` has already divided the
    logits by the temperature; temper the evidence with them.
    """
    w = self.config.algo.posterior_model_param_weight
    if w:
      assert self.time_conditioning
      alpha_t = torch.exp(-sigma.float())[:, None, None]
      evidence = w * torch.log1p(self.vocab_size * alpha_t / (1 - alpha_t))
      if context is not None and 'temperature' in context:
        evidence = evidence / context.temperature
      model_output = model_output.scatter_add(
        -1, xt[..., None], evidence.to(model_output.dtype).expand(*xt.shape, 1))
    return model_output.log_softmax(dim=-1)

  def _soft_target(self, p):
    """A word drawn from p, [B, L]: the bridge toward it is, in distribution,
    the soft bridge Cat(alpha_t p + (1 - alpha_t) / V)."""
    return samplers.sample_categorical(p)

  def nll_per_token(self, log_x_theta, xt, x0, alpha_t,
                    dalpha_t, low_var=False, context=None,
                    train_mode=False):
    del context, train_mode
    assert alpha_t.ndim == 2
    assert x0.ndim == 2
    assert xt.ndim == 2
    assert not torch.is_tensor(dalpha_t) or dalpha_t.ndim == 2
    if self.loss_type == 'ada_ce':
      # The plain CE; the adaptive schedule draws its noise levels.
      return -log_x_theta.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
    x_reconst = log_x_theta.exp()
    x_bar_theta = self.vocab_size * alpha_t[
        :, :, None] * x_reconst + 1 - alpha_t[:, :, None]
    coeff = dalpha_t / (self.vocab_size * alpha_t)
    x_eq_xt = (x0 == xt).float()
    x_neq_xt = 1 - x_eq_xt
    xbar_xt = (1 - alpha_t) + self.vocab_size * alpha_t * x_eq_xt
    xbar_theta_xt = torch.gather(
      x_bar_theta, -1, xt.unsqueeze(-1)).squeeze(-1)
    xbar_theta_x = torch.gather(
      x_bar_theta, -1, x0.unsqueeze(-1)).squeeze(-1)
    if low_var:
      term1 = 0
    else:
      term1 = self.vocab_size * (1 / xbar_xt
                                 - 1 / xbar_theta_xt)

    const = (1 - alpha_t) / (self.vocab_size * alpha_t
                             + 1 - alpha_t)
    term2_coefs = x_eq_xt * const + x_neq_xt
    term2_offset = ((self.vocab_size - 1) * const * x_eq_xt
                    - (1 / const) * x_neq_xt) * const.log()
    term2_theta = - term2_coefs * (
      x_bar_theta.log().sum(-1)
      - self.vocab_size * xbar_theta_xt.log())
    term2_theta = (
      term2_theta
      - self.vocab_size * alpha_t / (1 - alpha_t) * (
        xbar_theta_x.log() - xbar_theta_xt.log()) * x_neq_xt)
    term2 = term2_theta + term2_offset
    diffusion_loss = coeff * (term1 - term2)
    assert diffusion_loss.ndim == 2
    return diffusion_loss


class SelfConditioning:
  """LangFlow-style self-conditioning (LangFlow paper §4.2, Alg. 1).

  With probability p_self_cond at train time (always at eval), a no-grad
  forward first predicts x0 with z_sc=0; its expected embedding in the
  model-input space of xt (`_sc_embed_table`) is then fed to the loss
  forward through the backbone's zero-init W_in/W_sc path via context.z_sc.
  """

  def _init_self_cond(self, config):
    self.self_conditioning = config.algo.self_conditioning
    self.p_self_cond = config.algo.p_self_cond
    if self.self_conditioning:
      assert 0.0 <= self.p_self_cond <= 1.0

  def _sc_embed_table(self):
    """[V, d] vocab embeddings in the same space as the model input xt."""
    raise NotImplementedError

  def _self_cond_pass(self, xt, sigma, context, train_mode):
    """Sets context.z_sc in place; no-op when self-conditioning is off."""
    if not self.self_conditioning:
      return
    context.z_sc = None
    if train_mode and torch.rand(()) >= self.p_self_cond:
      return
    with torch.no_grad():
      log_xhat = self.forward(x0=None, xt=xt, sigma=sigma, context=context)
      context.z_sc = (log_xhat.exp() @ self._sc_embed_table()).detach()


class SFM(SelfConditioning, trainer_base.Diffusion):
  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self.eps = config.algo.eps
    self.renormalize_weights = config.algo.renormalize_weights
    self.invert_time_convention = config.algo.invert_time_convention
    self._init_self_cond(config)
    self._validate_configuration()

  def _validate_configuration(self):
    if self.invert_time_convention and self.config.noise.adaptive:
      raise ValueError('Adaptive noise schedule requires '
                       'invert_time_convention=false '
                       '(MDLM-like convention).')
    backbone_type = self.config.model.type
    if backbone_type == 'sphere-arch' and not self.renormalize_weights:
      raise ValueError('Backbone sphere-arch requires '
                       'algo.renormalize_weights=True.')

  def _process_model_output(self, model_output, xt, sigma,
                            context=None):
    return model_output.float().log_softmax(-1)

  def _sample_prior(self, e_clean):
    e_noisy = torch.randn_like(e_clean)
    return utils.sphere_normalize(e_noisy)

  @property
  def word_embedding(self):
    return self.backbone.sphere_embed.weight

  def word_directions(self):
    """[V, d] the words' points on the sphere, no gradient."""
    return self._sc_embed_table().detach()

  def _embed_target(self, target):
    """A self-correction target on the sphere: words ([B, L] ids) or raw
    embeddings ([B, L, d]), normalized like a word's."""
    if target.is_floating_point():
      return utils.sphere_normalize(target)
    return self.backbone.get_sphere_embeddings(target)

  def q_xt(self, x, alpha_t, use_pure_noise, valid_tokens=None, target=None):
    e_clean = self.backbone.get_sphere_embeddings(x)  # [B, L, d]
    e_noisy = self._sample_prior(e_clean)

    if use_pure_noise:
      x_t = e_noisy
    else:
      slerp_t = alpha_t if self.invert_time_convention else 1 - alpha_t
      x_t = self._slerp(e_clean if target is None else self._embed_target(target),
                        e_noisy, slerp_t)

    if valid_tokens is not None:
      x_t = torch.where(valid_tokens.bool().unsqueeze(-1),
                        x_t, e_clean)
    return x_t

  def optimizer_step(self, *args, **kwargs):
    out = super().optimizer_step(*args, **kwargs)
    if self.renormalize_weights:
      self.backbone.renormalize_weights()
    return out

  def nll_per_token(self, log_x_theta, xt, x0, alpha_t, dalpha_t,
                    low_var=False, context=None, train_mode=False):
    del xt, alpha_t, dalpha_t, low_var, context

    ce_loss = -log_x_theta.gather(
      -1, x0.unsqueeze(-1)).squeeze(-1)

    return ce_loss

  def _slerp(self, clean, noisy, alpha_t):
    # alpha_t = 0 -> clean, alpha_t = 1 -> noisy
    orig_dtype = None
    if self.config.algo.slerp_precision == 'float64':
      orig_dtype = clean.dtype
      alpha_t = alpha_t.to(torch.float64)
      clean = clean.to(torch.float64)
      noisy = noisy.to(torch.float64)
    out = utils.slerp(
      clean=clean,
      noisy=noisy,
      alpha_t=alpha_t,
      eps=self.eps)

    if orig_dtype is not None:
      out = out.to(orig_dtype)
    return out

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    del output_tokens
    t = self._sample_t(x0.shape[0], current_accumulation_step)
    assert t.shape[0] == x0.shape[0]
    t = self._self_correction_times(t, context)
    use_pure_noise = self._use_pure_noise(
      train_mode=train_mode, context=context)
    if use_pure_noise:
      t = torch.ones_like(t)

    dalpha_t, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    dalpha_t = dalpha_t.unsqueeze(-1)

    xt = self.q_xt(
      x0, alpha_t, use_pure_noise=use_pure_noise,
      valid_tokens=valid_tokens, target=context.bridge_target)

    sigma = self._sigma_from_alphat(alpha_t)
    self._self_cond_pass(xt, sigma, context, train_mode)
    log_x_theta = self.forward(
      x0=x0, xt=xt, sigma=sigma, context=context)
    utils.print_nans(log_x_theta, 'model_output')

    loss = self.nll_per_token(
      log_x_theta=log_x_theta, xt=xt, x0=x0,
      alpha_t=alpha_t, dalpha_t=dalpha_t,
      low_var=train_mode and self.loss_type == 'low_var',
      context=context, train_mode=train_mode)

    return loss, t

  def _sc_embed_table(self):
    # Unit-norm embeddings: the sphere xt lives on (cf. get_sphere_embeddings).
    return utils.sphere_normalize(self.backbone.sphere_embed.weight)

def snr_weight(alpha_t, dalpha_t, invert_time_convention, eps):
  """VDM (Kingma et al., 2021) Eq. 16 loss weight -SNR'(t)/2.

  EFLM's interpolant is x_t = (1 - b_t) e + b_t z, z ~ N(0, I) (cf. q_xt), so
  SNR(t) = (1 - b_t)^2 / b_t^2 and

      -SNR'(t)/2 = (1 - b_t) |b_t'| / b_t^3.

  b_t (the noise fraction) is alpha_t under invert_time_convention and
  1 - alpha_t otherwise; |b_t'| = |alpha_t'| either way (the sign only encodes
  which end of [0, 1] the clean data sits at).
  """
  b_t = alpha_t if invert_time_convention else 1.0 - alpha_t
  b_t = b_t.clamp(min=eps)
  return (1.0 - b_t) * dalpha_t.abs() / b_t.pow(3)


class EFLM(SelfConditioning, trainer_base.Diffusion):
  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self.eps = config.algo.eps
    self.renormalize_weights = config.algo.renormalize_weights
    self.invert_time_convention = config.algo.invert_time_convention
    self.rho_min = config.algo.rho_min
    self.rho_max = config.algo.rho_max
    self.snr_weighted_ce = config.algo.snr_weighted_ce
    self.noise_sched_cov_weight = config.algo.noise_sched_cov_weight
    self._init_self_cond(config)
    self._validate_configuration()

  def _validate_configuration(self):
    if self.invert_time_convention and self.config.noise.adaptive:
      raise ValueError('Adaptive noise schedule requires '
                       'invert_time_convention=false '
                       '(MDLM-like convention).')
    if sum([self.snr_weighted_ce, self.noise_sched_cov_weight,
            self.config.noise.adaptive]) > 1:
      raise ValueError('algo.snr_weighted_ce, algo.noise_sched_cov_weight '
                       'and noise.adaptive are mutually exclusive; enable '
                       'at most one.')
    if self.rho_min is not None and self.rho_min < 0.0:
      raise ValueError(f'EFLM requires algo.rho_min >= 0, got '
                       f'{self.rho_min}.')
    if self.rho_max is not None and self.rho_max < 0.0:
      raise ValueError(f'EFLM requires algo.rho_max >= 0, got '
                       f'{self.rho_max}.')
    if (self.rho_min is not None and self.rho_max is not None
        and self.rho_max < self.rho_min):
      raise ValueError(f'EFLM requires algo.rho_max >= algo.rho_min, got '
                       f'{self.rho_max} < {self.rho_min}.')
    backbone_type = self.config.model.type
    if backbone_type == 'sphere-arch' and not self.renormalize_weights:
      raise ValueError('Backbone sphere-arch requires '
                       'algo.renormalize_weights=True.')
    if self.loss_type not in ('ce', 'elbo', 'ada_ce'):
      raise ValueError(f'EFLM requires algo.loss_type in (ce, elbo, ada_ce), '
                       f'got {self.loss_type}.')

  def _process_model_output(self, model_output, xt, sigma,
                            context=None):
    del sigma
    if self.config.algo.forward_type == "naive":
      output = model_output.float()
    elif self.config.algo.forward_type == "gaussian":
      # Bayes readout: the logits are a residual on log q(xt | x = v) =
      # log N(xt; a_t e_v, b_t^2 I), dropping the v-independent
      # -||xt||^2 / (2 b_t^2). Same (a_t, b_t) split as q_xt / _lerp.
      b_t = (context.alpha_t if self.invert_time_convention
             else 1 - context.alpha_t)
      b_t = b_t.float().clamp(min=self.eps).unsqueeze(-1)  # [B, 1, 1]
      a_t = 1.0 - b_t
      E = self._sc_embed_table().float()  # [V, d] radius-rescaled, as q_xt
      gauss = ((a_t / b_t ** 2) * (xt.float() @ E.T)
               - (a_t ** 2 / (2.0 * b_t ** 2)) * (E ** 2).sum(-1))
      # `forward` has already divided the residual by the temperature; scale
      # the geometry too, so it tempers the whole log-posterior.
      if context is not None and 'temperature' in context:
        gauss = gauss / context.temperature
      output = (model_output + gauss).float()
    else:
      raise ValueError(f"Unknown forward_type: {self.config.algo.forward_type}")
    return output.log_softmax(-1)

  def _sample_prior(self, e_clean):
    e_noisy = torch.randn_like(e_clean)
    return e_noisy

  @property
  def word_embedding(self):
    return self.backbone.sphere_embed.weight

  def word_directions(self):
    """[V, d] the words' radius-rescaled embeddings, no gradient."""
    return self._sc_embed_table().detach()

  def _embed_target(self, target):
    """A self-correction target in embedding space: words ([B, L] ids) or raw
    embeddings ([B, L, d]), radius-rescaled like a word's."""
    if target.is_floating_point():
      return self.backbone.rescale_radius(target, self.rho_min, self.rho_max)
    return self.backbone.get_rescaled_embeddings(target, self.rho_min, self.rho_max)

  def q_xt(self, x, alpha_t, use_pure_noise, valid_tokens=None, target=None):
    e_clean = self.backbone.get_rescaled_embeddings(
      x, self.rho_min, self.rho_max)  # [B, L, d] Euclidean, norms rescaled
    e_noisy = self._sample_prior(e_clean)

    if use_pure_noise:
      x_t = e_noisy
    else:
      slerp_t = alpha_t if self.invert_time_convention else 1 - alpha_t
      x_t = self._lerp(e_clean if target is None else self._embed_target(target),
                       e_noisy, slerp_t)

    if valid_tokens is not None:
      x_t = torch.where(valid_tokens.bool().unsqueeze(-1),
                        x_t, e_clean)
    return x_t

  def optimizer_step(self, *args, **kwargs):
    out = super().optimizer_step(*args, **kwargs)
    if self.renormalize_weights:
      self.backbone.renormalize_weights()
    return out

  def nll_per_token(self, log_x_theta, xt, x0, alpha_t, dalpha_t,
                    low_var=False, context=None, train_mode=False,
                    valid_tokens=None):
    del xt, low_var, context, train_mode
    if self.loss_type == 'elbo':
      return self.elbo_loss(log_x_theta, x0, alpha_t, dalpha_t, valid_tokens)
    elif self.loss_type in ('ce', 'ada_ce'):  # ada_ce: the plain CE, on an adaptive schedule
      ce_loss = self.ce_loss(log_x_theta, x0)

      if self.noise_sched_cov_weight:
        # Change of variables: t ~ U(0, 1) estimates int L dt, so |alpha_t'|
        # reweights it onto int L d alpha, the uniform-alpha measure (a no-op
        # on log-linear, where alpha is already affine in t).
        ce_loss = dalpha_t.abs() * ce_loss
        return ce_loss

      if self.snr_weighted_ce:
        # Variational bound: the CE stands in for the ||x - x_hat||^2 of VDM
        # Eq. 16, weighted by -SNR'(t)/2 (t ~ U(0, 1) is the MC estimator).
        ce_loss = snr_weight(alpha_t, dalpha_t, self.invert_time_convention,
                            self.eps) * ce_loss
      return ce_loss
    else:
      raise ValueError(f"Unsupported loss type: {self.loss_type}")

  def diffusion_loss(self, log_x_theta, x0, alpha_t, dalpha_t):
    """Diffusion term of the NELBO per token (VDM Eq. 17, Plaid Eq. 5):
    -SNR'(t)/2 ||e_x0 - x_hat||^2 with Plaid's categorical reparameterization
    x_hat = sum_v p_theta(v | x_t) e_v (Sec. 3.2). The posterior mean is the
    Bayes-optimal denoiser, so p_theta = q(v | x_t) minimizes it and makes the
    bound tight (experiments/elfm_hbfm_ada_curv_elbo_sudoku/math.md)."""
    with torch.autocast('cuda', enabled=False):  # bf16 would swamp the error
      table = self._sc_embed_table().float()
      x_hat = log_x_theta.float().exp() @ table
      sq_err = (table[x0] - x_hat).square().sum(-1)
    return snr_weight(alpha_t, dalpha_t, self.invert_time_convention,
                      self.eps) * sq_err

  def prior_loss(self, x0, alpha_t):
    b = (alpha_t if self.invert_time_convention else 1.0 - alpha_t).unsqueeze(-1)
    e = self.backbone.get_rescaled_embeddings(x0, self.rho_min, self.rho_max)
    ratio = b.square() / self.config.algo.prior_cov
    prior = 0.5 * (e.shape[-1] * (ratio - 1.0 - ratio.log())
                   + (1.0 - b).square() * e.square().sum(-1)
                   / self.config.algo.prior_cov)
    return prior

  @staticmethod
  def ce_loss(log_p, x0):
    return -log_p.gather(-1, x0.unsqueeze(-1)).squeeze(-1)

  def reconstruction_loss(self, x0, alpha_t, valid_tokens):
    xt = self.q_xt(x0, alpha_t, use_pure_noise=False, valid_tokens=valid_tokens)
    log_p = self.forward(x0=x0, xt=xt, sigma=self._sigma_from_alphat(alpha_t),
                         context=trainer_base.TrainingContext(alpha_t=alpha_t))  # the Gaussian readout's a_t / b_t
    return self.ce_loss(log_p, x0)

  def endpoint_losses(self, x0, valid_tokens):
    """The two endpoint terms of the NELBO (VDM Eq. 3, Plaid Eq. 3), [B, L]:
    the reconstruction CE -log p_theta(x0 | x_t) at the clean end of the
    trained time range, read from the same categorical readout (Plaid's
    learned conditional likelihood, Sec. 3.4), and the closed-form prior KL
    of the noisy end, KL(N((1 - b) e_x0, b^2 I) || N(0, prior_cov I))."""
    t_clean, t_noisy = ((1.0, self.sampling_eps) if self.invert_time_convention
                        else (self.sampling_eps, 1.0))
    t = torch.full((x0.shape[0],), t_clean, device=x0.device)
    _, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    reconstruction = self.reconstruction_loss(x0, alpha_t, valid_tokens)

    _, alpha_t = self.noise(torch.full_like(t, t_noisy))
    prior = self.prior_loss(x0, alpha_t)
    return reconstruction + prior

  def elbo_loss(self, log_x_theta, x0, alpha_t, dalpha_t, valid_tokens):
    return (self.diffusion_loss(log_x_theta, x0, alpha_t, dalpha_t)
            + self.endpoint_losses(x0, valid_tokens))

  def _lerp(self, clean, noisy, alpha_t):
    # alpha_t = 0 -> clean, alpha_t = 1 -> noisy
    orig_dtype = None
    if self.config.algo.slerp_precision == 'float64':
      orig_dtype = clean.dtype
      alpha_t = alpha_t.to(torch.float64)
      clean = clean.to(torch.float64)
      noisy = noisy.to(torch.float64)

    # Broadcast alpha_t [B,1] over the [B,L,d] embeddings (cf. utils.slerp).
    alpha_t = alpha_t.reshape(alpha_t.shape[0], *([1] * (clean.ndim - 1)))
    out = (1.0 - alpha_t) * clean + alpha_t * noisy

    if orig_dtype is not None:
      out = out.to(orig_dtype)
    return out

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    del output_tokens
    t = self._sample_t(x0.shape[0], current_accumulation_step)
    assert t.shape[0] == x0.shape[0]
    use_pure_noise = self._use_pure_noise(
      train_mode=train_mode, context=context)
    if use_pure_noise:
      t = torch.ones_like(t)

    dalpha_t, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    dalpha_t = dalpha_t.unsqueeze(-1)
    context.alpha_t = alpha_t  # the Gaussian readout's a_t / b_t

    xt = self.q_xt(
      x0, alpha_t, use_pure_noise=use_pure_noise,
      valid_tokens=valid_tokens, target=context.bridge_target)

    sigma = self._sigma_from_alphat(alpha_t)
    self._self_cond_pass(xt, sigma, context, train_mode)
    log_x_theta = self.forward(
      x0=x0, xt=xt, sigma=sigma, context=context)
    utils.print_nans(log_x_theta, 'model_output')

    loss = self.nll_per_token(
      log_x_theta=log_x_theta, xt=xt, x0=x0,
      alpha_t=alpha_t, dalpha_t=dalpha_t,
      low_var=train_mode and self.loss_type == 'low_var',
      context=context, train_mode=train_mode, valid_tokens=valid_tokens)

    return loss, t

  def _sc_embed_table(self):
    # Radius-rescaled Euclidean embeddings: the space xt lives in (cf. q_xt).
    return self.backbone.rescale_radius(
      self.backbone.sphere_embed.weight, self.rho_min, self.rho_max)

@dataclass
class LangFlowContext:
  z_sc: torch.Tensor | None = None   # [B, L, d] self-cond embeds, None -> zeros
  alpha: torch.Tensor | None = None  # [B, 1]
  sigma: torch.Tensor | None = None  # [B, 1]
  r: float = 0.0                     # logit-bias ramp
  temperature: float = 1.0


class LangFlow(trainer_base.Diffusion):
  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self.self_conditioning = config.algo.self_conditioning
    self.p_self_cond = config.algo.p_self_cond
    self.logit_bias = config.algo.logit_bias
    self.logit_bias_warmup_steps = config.algo.logit_bias_warmup_steps
    self._validate_configuration()

  def _validate_configuration(self):
    assert self.config.noise.type == 'gumbel', \
      'LangFlow requires noise=gumbel.'
    assert self.config.model.type == 'sphere-dit', \
      'LangFlow requires sphere-dit backbone.'
    if self.self_conditioning:
      assert 0.0 <= self.p_self_cond <= 1.0

  def _embed(self, x0):
    return self.backbone.get_raw_embeddings(x0)

  def _x_to_embed(self, probs):
    return probs @ self.backbone.sphere_embed.weight

  def q_xt(self, z, alpha, sigma, valid_tokens=None):
    eps = torch.randn_like(z)
    z_gamma = alpha.unsqueeze(-1) * z + sigma.unsqueeze(-1) * eps
    if valid_tokens is not None:
      z_gamma = torch.where(valid_tokens.bool().unsqueeze(-1),
                            z_gamma, z)
    return z_gamma

  def _process_model_output(self, model_output, xt, sigma, context=None):
    del xt, sigma, context
    return model_output.float().log_softmax(-1)

  def nll_per_token(self, log_x_theta, x0):
    return -log_x_theta.gather(-1, x0.unsqueeze(-1)).squeeze(-1)

  def _logit_bias_r(self):
    if not self.logit_bias:
      return 0.0
    w = self.logit_bias_warmup_steps
    return 1.0 if w <= 0 else min(1.0, self.global_step / w)

  def _shard_like_sample_t(self, gamma_full, B, accum_step):
    if accum_step is None:
      return gamma_full[:B]
    gamma = gamma_full.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
    gamma = gamma.chunk(self.trainer.num_devices)[self.trainer.local_rank]
    gamma = gamma.chunk(self.trainer.accumulate_grad_batches)[accum_step]
    return gamma[:B]

  def _forward_langflow(self, z_gamma, gamma_ce, alpha, sigma_vp, z_sc):
    r = self._logit_bias_r()
    ctx = LangFlowContext(z_sc=z_sc, alpha=alpha, sigma=sigma_vp, r=r)
    return self.forward(x0=None, xt=z_gamma, sigma=gamma_ce, context=ctx)

  def _self_cond_pass(self, z_gamma, gamma_ce, alpha, sigma_vp, train_mode):
    if not self.self_conditioning:
      return None
    if train_mode and torch.rand(()) >= self.p_self_cond:
      return None
    with torch.no_grad():
      log_xhat = self._forward_langflow(
        z_gamma, gamma_ce, alpha, sigma_vp, z_sc=None)
      z_sc = self._x_to_embed(log_xhat.exp())
    return z_sc.detach()

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    del output_tokens, context
    B = x0.shape[0]

    n = (self.config.loader.global_batch_size
         if current_accumulation_step is not None else B)
    gamma_full = self.noise.sample_gamma(
      n, self.device, antithetic=self.antithetic_sampling)
    gamma = self._shard_like_sample_t(
      gamma_full, B, current_accumulation_step)
    gamma_ce = gamma.detach()

    alpha, sigma_vp = self.noise.alpha_sigma_from_gamma(gamma_ce)
    alpha = alpha.unsqueeze(-1)
    sigma_vp = sigma_vp.unsqueeze(-1)

    z = self._embed(x0)
    z_gamma = self.q_xt(z, alpha, sigma_vp, valid_tokens)

    z_sc = self._self_cond_pass(
      z_gamma, gamma_ce, alpha, sigma_vp, train_mode)

    log_x_theta = self._forward_langflow(
      z_gamma, gamma_ce, alpha, sigma_vp, z_sc)
    utils.print_nans(log_x_theta, 'model_output')

    ce = self.nll_per_token(log_x_theta, x0)

    self._last_gamma = gamma_ce.detach()
    if valid_tokens is not None:
      self._last_ce_per_sample = (
        (ce * valid_tokens).sum(-1)
        / valid_tokens.sum(-1).clamp(min=1)).detach()
    else:
      self._last_ce_per_sample = ce.mean(-1).detach()

    return ce, gamma_ce

  def _log_langflow_diagnostics(self, ce_loss, sched_loss, gamma):
    self.log('train/ce_loss', ce_loss.item(),
             on_step=True, on_epoch=False, sync_dist=True)
    self.log('sched/loss', float(sched_loss),
             on_step=True, on_epoch=False, sync_dist=True)
    self.log('sched/P_mu', float(self.noise.P_mu.detach()),
             on_step=True, on_epoch=False, sync_dist=True)
    self.log('sched/P_beta', float(self.noise.P_beta.detach()),
             on_step=True, on_epoch=False, sync_dist=True)
    self.log('sched/H_inf', float(self.noise.H_inf.detach()),
             on_step=True, on_epoch=False, sync_dist=True)
    self.log('diag/gamma_min', float(gamma.min()),
             on_step=True, on_epoch=False, sync_dist=True)
    self.log('diag/gamma_max', float(gamma.max()),
             on_step=True, on_epoch=False, sync_dist=True)
    self.log('diag/logit_bias_r', self._logit_bias_r(),
             on_step=True, on_epoch=False, sync_dist=True)

  def training_step(self, batch, batch_idx):
    accum = batch_idx % self.trainer.accumulate_grad_batches
    losses = self._loss(batch['input_ids'], batch['attention_mask'],
                        current_accumulation_step=accum, train_mode=True)
    ce_loss = losses.loss

    gamma = self._last_gamma
    ce_per_sample = self._last_ce_per_sample
    sched_loss = self.noise.scheduler_loss(gamma, ce_per_sample)

    loss = ce_loss + sched_loss
    self.metrics.update_train(losses.nlls, losses.prior_loss,
                              losses.num_tokens)
    self._log_langflow_diagnostics(ce_loss, sched_loss, gamma)
    self.log('trainer/loss', loss.item(), on_step=True,
             on_epoch=False, sync_dist=True)
    return loss


@dataclass
class RePlaidContext:
  alpha: torch.Tensor                       # [B, 1, 1] of z_t = alpha e + sigma eps
  sigma: torch.Tensor                       # [B, 1, 1]
  prompt: torch.Tensor | None = None        # [B, L] words, read at prompt_mask
  prompt_mask: torch.Tensor | None = None   # [B, L] bool: the positions that are never noised
  r: float = 1.0                            # output-prior ramp
  z_t: torch.Tensor | None = None           # the state before forward() rescales it


class RePlaid(trainer_base.Diffusion):
  """RePlaid (Yang et al., 2026: Plaid, Gulrajani & Hashimoto, 2023, on the
  discrete-diffusion DiT), without self-conditioning.

  Variance-preserving Gaussian diffusion z_t = alpha_t e + sigma_t eps on
  unit-norm word embeddings e of a few dimensions (model.embed_dim), under the
  learned schedule gamma(t) = log(sigma_t^2 / alpha_t^2) (noise=learned-gamma).
  The denoiser x_theta = softmax(logits + output prior) predicts the clean
  embedding as e_theta = x_theta E. It is trained on the NELBO (Eq. 4),

      prior KL + reconstruction CE at t = 0 - SNR'(t)/2 ||e_theta - e||^2,

  each sequence scoring the reconstruction or the diffusion term (Alg. 1).
  The backbone is conditioned on gamma_t through its adaLN; a prompt reads its
  own embedding table (model.prompt_embed, App. S).
  """

  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    # Alg. 1: running first and second moments of the reconstruction and of
    # the diffusion loss, then their bias correction; they set the batch split.
    self.register_buffer(
      'loss_moments', torch.full((5,), 1e-8, dtype=torch.float64))
    self._validate_configuration()

  def _validate_configuration(self):
    super()._validate_configuration()
    assert self.config.noise.type == 'learned-gamma', \
      'RePlaid requires noise=learned-gamma.'
    assert self.config.model.type == 'sphere-dit', \
      'RePlaid requires the sphere-dit backbone.'

  def _param_groups(self):
    # Table 9: the word embeddings and the noise schedule train at their own
    # LR; weight decay only on the schedule's endpoints.
    noise, lr = self.noise, self.config.algo.embed_lr
    fast = [self.backbone.sphere_embed.weight, noise.W1, noise.b1, noise.W2]
    ends = [noise.gamma_0, noise.gamma_1]
    rest = [p for p in self.backbone.parameters()
            if p is not self.backbone.sphere_embed.weight]
    return [{'params': rest},
            {'params': fast, 'lr': lr, 'weight_decay': 0.0},
            {'params': ends, 'lr': lr,
             'weight_decay': self.config.algo.endpoint_weight_decay}]

  def _embed_table(self):
    """[V, d] the words' unit-norm embeddings."""
    return utils.sphere_normalize(self.backbone.sphere_embed.weight)

  @property
  def word_embedding(self):
    return self.backbone.sphere_embed.weight

  def word_directions(self):
    """[V, d] the words' embeddings, no gradient."""
    return self._embed_table().detach()

  def _embed_target(self, target):
    """A self-correction target: words ([B, L] ids) or raw embeddings
    ([B, L, d]), normalized like a word's."""
    if target.is_floating_point():
      return utils.sphere_normalize(target)
    return self.backbone.get_sphere_embeddings(target)

  def context(self, gamma, prompt=None, prompt_mask=None, r=1.0):
    """forward()'s context at the noise levels gamma ([B])."""
    return RePlaidContext(
      alpha=torch.sigmoid(-gamma).sqrt()[:, None, None],
      sigma=torch.sigmoid(gamma).sqrt()[:, None, None],
      prompt=prompt, prompt_mask=prompt_mask, r=r)

  def q_xt(self, x, alpha_t, use_pure_noise, valid_tokens=None, target=None):
    """z_t = alpha_t e + sigma_t eps with sigma_t^2 = 1 - alpha_t^2, or the
    prior's draw N(0, I); e embeds `target` (self-correction) or x. The
    prompt stays clean."""
    e_clean = self.backbone.get_sphere_embeddings(x)
    z = torch.randn_like(e_clean)
    if not use_pure_noise:
      alpha_t = alpha_t.reshape(-1, 1, 1)
      e = e_clean if target is None else self._embed_target(target)
      z = (alpha_t * e + (1 - alpha_t ** 2).sqrt() * z).to(e_clean.dtype)
    if valid_tokens is not None:
      z = torch.where(valid_tokens.bool().unsqueeze(-1), z, e_clean)
    return z

  def forward(self, *, x0=None, xt=None, sigma=None, context=None):
    # Plaid Sec. 3.6: the backbone reads z_t rescaled to unit variance per
    # dimension (the words have norm 1).
    context.z_t = xt
    scale = (context.alpha ** 2 / xt.shape[-1] + context.sigma ** 2).rsqrt()
    return super().forward(x0=x0, xt=(xt * scale).to(xt.dtype), sigma=sigma,
                           context=context)

  def _process_model_output(self, model_output, xt, sigma, context=None):
    """log x_theta. The logits are a residual on the output prior (Plaid
    Sec. 3.3): log q(z_t | x = v) = (alpha_t / sigma_t^2) <z_t, e_v> + const
    for unit-norm words, ramped in by context.r."""
    del xt, sigma
    with torch.autocast('cuda', enabled=False):
      prior = (context.r * context.alpha / context.sigma ** 2).float() * (
        context.z_t.float() @ self._embed_table().float().T)
      return (model_output.float() + prior).log_softmax(-1)

  def _prior_ramp(self):
    w = self.config.algo.output_prior_warmup_steps
    return 1.0 if w <= 0 else min(1.0, self.global_step / w)

  def _state(self, x0, valid_tokens, t, pure_noise):
    """forward()'s inputs for z_t of x0 (pure_noise: the prior's draw), the
    prompt pinned clean."""
    gamma, _ = self.noise.gamma(torch.full((len(x0),), t, device=x0.device))
    context = self.context(gamma, x0, ~valid_tokens.bool(), self._prior_ramp())
    xt = self.q_xt(x0, context.alpha, use_pure_noise=pure_noise,
                   valid_tokens=valid_tokens)
    return dict(xt=xt, sigma=gamma, context=context)

  def _sampler_start(self, x0, valid_tokens):
    return self._state(x0, valid_tokens, 1.0, pure_noise=True)

  def _self_correction_start(self, x0, valid_tokens):
    s = self.config.training.self_correction_origin_t
    return self._state(x0, valid_tokens, min(s, 1.0), pure_noise=s >= 1)

  def _num_reconstruction(self, B, train_mode):
    """Alg. 1: the reconstruction term's share of the batch is its share of
    the two losses' running standard deviations (validation: one sequence in
    eight, as Plaid)."""
    if not train_mode:
      return max(B // 8, 1)
    m_r, q_r, m_d, q_d = (
      self.loss_moments[:4] / self.loss_moments[4]).tolist()
    std_r = max(q_r - m_r ** 2, 0.0) ** 0.5
    std_d = max(q_d - m_d ** 2, 0.0) ** 0.5
    return min(max(round(B * std_r / (1e-8 + std_r + std_d)), 1), B - 1)

  def prior_loss(self):
    """KL(q(z_1 | x) || N(0, I)) per token, for unit-norm words."""
    gamma_1 = self.noise.gamma_1.double()
    sigma_sq = torch.sigmoid(gamma_1)
    return 0.5 * (torch.sigmoid(-gamma_1) + self.backbone.embed_dim * (
      sigma_sq - 1 - sigma_sq.log()))

  def nll_per_token(self, log_x_theta, x0, gamma, dgamma, recon):
    """[B, L]: the reconstruction CE on the `recon` sequences (t = 0), the
    diffusion term -SNR'(t)/2 ||e_theta - e||^2 with SNR = exp(-gamma) on
    the others."""
    with torch.autocast('cuda', enabled=False):
      E = self._embed_table().float()
      sq_err = (E[x0] - log_x_theta.exp() @ E).square().sum(-1).double()
    ce = -log_x_theta.gather(-1, x0.unsqueeze(-1)).squeeze(-1).double()
    diffusion = 0.5 * (dgamma * torch.exp(-gamma)).unsqueeze(-1) * sq_err
    return torch.where(recon.unsqueeze(-1), ce, diffusion)

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    del output_tokens
    B = len(x0)
    n_recon = self._num_reconstruction(B, train_mode)
    recon = torch.zeros(B, dtype=torch.bool, device=x0.device)
    recon[torch.randperm(B, device=x0.device)[:n_recon]] = True
    t = self._sample_t(B, current_accumulation_step).masked_fill(recon, 0.0)

    shape, slope = self.noise.shape(t)
    twice_loss = {}  # per sequence, set once the loss is known
    if shape.requires_grad:
      # The schedule's shape minimises the loss's variance (VDM App. I.2,
      # Plaid train.py): its gradient is that of E[L_t^2], 2 L_t dL_t.
      for tensor in (shape, slope):
        tensor.register_hook(lambda grad: grad * twice_loss['value'])
    gamma_0, gamma_1 = self.noise.gamma_0.double(), self.noise.gamma_1.double()
    gamma = gamma_0 + (gamma_1 - gamma_0) * shape
    dgamma = (gamma_1 - gamma_0) * slope
    rows = context.self_correction_rows
    if (rows is not None
        and not self.config.training.self_correction_fit_schedule):
      gamma = torch.where(rows, gamma.detach(), gamma)
      dgamma = torch.where(rows, dgamma.detach(), dgamma)

    replaid_context = self.context(
      gamma, x0, None if valid_tokens is None else ~valid_tokens.bool(),
      self._prior_ramp() if train_mode else 1.0)
    xt = self.q_xt(x0, replaid_context.alpha, use_pure_noise=False,
                   valid_tokens=valid_tokens, target=context.bridge_target)
    log_x_theta = self.forward(
      x0=x0, xt=xt, sigma=gamma, context=replaid_context)
    utils.print_nans(log_x_theta, 'model_output')
    loss = self.nll_per_token(log_x_theta=log_x_theta, x0=x0, gamma=gamma,
                              dgamma=dgamma, recon=recon)

    valid = (torch.ones_like(loss) if valid_tokens is None
             else valid_tokens.to(loss.dtype))
    per_seq = ((loss * valid).sum(-1) / valid.sum(-1).clamp(min=1)).detach()
    twice_loss['value'] = 2 * per_seq.masked_fill(recon, 0.0)
    if train_mode:
      self.loss_moments.lerp_(torch.stack([
        per_seq[recon].mean(), per_seq[recon].square().mean(),
        per_seq[~recon].mean(), per_seq[~recon].square().mean(),
        per_seq.new_ones(())]), 1 - self.config.algo.split_ema)
      self.log_dict({'trainer/gamma_0': gamma_0, 'trainer/gamma_1': gamma_1,
                     'trainer/reconstruction_share': n_recon / B},
                    on_step=True, on_epoch=False)
    # Each term is a mean over its own sequences; _loss takes one over all.
    share = torch.where(recon, B / n_recon, B / (B - n_recon))
    return (loss * share.unsqueeze(-1) + self.prior_loss()).float(), t


class HFLM(SelfConditioning, trainer_base.Diffusion):
  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self.eps = config.algo.eps
    self.renormalize_weights = config.algo.renormalize_weights
    self.invert_time_convention = config.algo.invert_time_convention
    self.prior_cov = config.algo.prior_cov
    self.rho_max = config.algo.rho_max
    # getattr default keeps checkpoints/configs from before the curvature knob
    # loading with the standard unit hyperboloid (K = -1).
    self.gaussian_curvature = config.algo.gaussian_curvature
    self._init_self_cond(config)
    self._validate_configuration()

  def _validate_configuration(self):
    if self.invert_time_convention and self.config.noise.adaptive:
      raise ValueError('Adaptive noise schedule requires '
                       'invert_time_convention=false '
                       '(MDLM-like convention).')
    if self.prior_cov <= 0 or self.rho_max <= 0:
      raise ValueError('HFLM requires algo.prior_cov > 0 and '
                       'algo.rho_max > 0.')
    if self.gaussian_curvature >= 0:
      raise ValueError('HFLM requires algo.gaussian_curvature < 0 '
                       '(hyperbolic space).')
    backbone_type = self.config.model.type
    if backbone_type == 'hyperbolic-arch':
      raise ValueError('hyperbolic-arch justnorms the radial away; '
                       'use hyperbolic-dit.')

  def _process_model_output(self, model_output, xt, sigma,
                            context=None):
    return model_output.float().log_softmax(-1)

  def _rho_clamp(self, rhos):
    # Soft radial clamp rho_eff = rho_max * tanh(rho / rho_max): caps below the
    # _LORENTZ_RHO_MAX=20 guard with headroom, smoothly (gradient never zero).
    return self.rho_max * torch.tanh(rhos / self.rho_max)

  def _sample_prior(self, e_clean_rhos):
    # Origin wrapped-normal prior on H^d. Returns (rhos[B,L,1], u[B,L,d]).
    B, L = e_clean_rhos.shape[0], e_clean_rhos.shape[1]
    d = self.backbone.embed_dim
    rhos, u = GeoUtils.wrapped_normal(
      shape=(B, L, d), mean=0.0, cov=self.prior_cov,
      dtype=e_clean_rhos.dtype, device=e_clean_rhos.device)
    return rhos.unsqueeze(-1), u

  def q_xt(self, x, alpha_t, use_pure_noise, valid_tokens=None):
    e_clean_rhos, e_clean_thetas = (
      self.backbone.get_hyperbolic_polar_embeddings(x))  # [B,L,1], [B,L,d]
    e_noisy_rhos, e_noisy_thetas = self._sample_prior(e_clean_rhos)

    clean_rhos_c = self._rho_clamp(e_clean_rhos)
    noisy_rhos_c = self._rho_clamp(e_noisy_rhos)

    if use_pure_noise:
      x_t = GeoUtils.hyperbolic_polar_to_poincare_cartesian(
        noisy_rhos_c.squeeze(-1), e_noisy_thetas,
        gaussian_curvature=self.gaussian_curvature)
    else:
      slerp_t = alpha_t if self.invert_time_convention else 1 - alpha_t
      x_t = self._hyperbolic_geodesic(
        clean_rhos=clean_rhos_c,
        clean_thetas=e_clean_thetas,
        noisy_rhos=noisy_rhos_c,
        noisy_thetas=e_noisy_thetas,
        alpha_t=slerp_t)

    if valid_tokens is not None:
      e_clean_cart = GeoUtils.hyperbolic_polar_to_poincare_cartesian(
        clean_rhos_c.squeeze(-1), e_clean_thetas,
        gaussian_curvature=self.gaussian_curvature)
      x_t = torch.where(valid_tokens.bool().unsqueeze(-1),
                        x_t, e_clean_cart)
    return x_t

  def optimizer_step(self, *args, **kwargs):
    out = super().optimizer_step(*args, **kwargs)
    if self.renormalize_weights:
      self.backbone.renormalize_weights()
    return out

  def nll_per_token(self, log_x_theta, xt, x0, alpha_t, dalpha_t,
                    low_var=False, context=None, train_mode=False):
    del xt, alpha_t, dalpha_t, low_var, context

    ce_loss = -log_x_theta.gather(
      -1, x0.unsqueeze(-1)).squeeze(-1)

    return ce_loss

  def _hyperbolic_geodesic(
    self,
    clean_rhos,
    clean_thetas,
    noisy_rhos,
    noisy_thetas,
    alpha_t
  ):
    # slerp convention alpha_t=0 -> clean, alpha_t=1 -> noisy. The geodesic
    # base convention is t=0 -> src, t=1 -> dest; with src=noisy, dest=clean we
    # set geo_t = 1 - alpha_t so t=0 -> noisy, t=1 -> clean (ARCH §4.2).
    orig_dtype = None
    if self.config.algo.slerp_precision == 'float64':
      orig_dtype = clean_thetas.dtype
      alpha_t = alpha_t.to(torch.float64)
      clean_rhos = clean_rhos.to(torch.float64)
      clean_thetas = clean_thetas.to(torch.float64)
      noisy_rhos = noisy_rhos.to(torch.float64)
      noisy_thetas = noisy_thetas.to(torch.float64)

    geo_t = 1 - alpha_t
    # geodesic() multiplies t against the [B, L, d+1] ambient points, so t must
    # broadcast over the seq and embedding axes. alpha_t arrives as [B, 1] (one
    # noise level per sequence), so lift it to [B, 1, 1]; [B] and [B, L] inputs
    # are handled too. A python/0-d scalar passes through unchanged.
    if torch.is_tensor(geo_t):
      while geo_t.dim() < 3:
        geo_t = geo_t.unsqueeze(-1)
    out = HyperbolicHeatKernel.geodesic(
      t=geo_t,
      gaussian_curvature=self.gaussian_curvature,
      src_radial=noisy_rhos.squeeze(-1),
      src_angular=noisy_thetas,
      dest_radial=clean_rhos.squeeze(-1),
      dest_angular=clean_thetas,
      cartesian_model=Geometry.POINCARE,
      output_coord=Coordinate.CARTESIAN)

    if orig_dtype is not None:
      out = out.to(orig_dtype)
    return out

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    del output_tokens
    t = self._sample_t(x0.shape[0], current_accumulation_step)
    assert t.shape[0] == x0.shape[0]
    use_pure_noise = self._use_pure_noise(
      train_mode=train_mode, context=context)
    if use_pure_noise:
      t = torch.ones_like(t)

    dalpha_t, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    dalpha_t = dalpha_t.unsqueeze(-1)

    xt = self.q_xt(
      x0, alpha_t, use_pure_noise=use_pure_noise,
      valid_tokens=valid_tokens)

    sigma = self._sigma_from_alphat(alpha_t)
    self._self_cond_pass(xt, sigma, context, train_mode)
    log_x_theta = self.forward(
      x0=x0, xt=xt, sigma=sigma, context=context)
    utils.print_nans(log_x_theta, 'model_output')

    loss = self.nll_per_token(
      log_x_theta=log_x_theta, xt=xt, x0=x0,
      alpha_t=alpha_t, dalpha_t=dalpha_t,
      low_var=train_mode and self.loss_type == 'low_var',
      context=context, train_mode=train_mode)

    return loss, t

  def _sc_embed_table(self):
    # Poincaré-ball points: the space xt lives in (cf. q_xt's rho-clamped
    # polar -> cartesian map of the clean embeddings).
    w = self.backbone.sphere_embed.weight
    return GeoUtils.hyperbolic_polar_to_poincare_cartesian(
      self._rho_clamp(w.norm(p=2, dim=-1)), utils.sphere_normalize(w),
      gaussian_curvature=self.gaussian_curvature)

class HyperbolicBoundaryFM(trainer_base.Diffusion, HyperbolicModelBase):
  """Hyperbolic bridge DLM: the sequence form of unigram2/main_refactor.py.

  Every token runs a Brownian bridge on a product of Poincaré balls from the
  origin toward its word's boundary point, and the model predicts each word
  from the bridge states of all positions. The heat time t is the noise
  level: `time_conversion` maps the noise schedule's alpha_t to it by -log,
  which under the log-linear schedule is loss.Proposal's exp proposal and
  lets AdaptiveSchedule / TruncatedScheduleWrapper reshape or truncate it.
  `HyperbolicHeatKernel.poincare_bridge_prod` draws the Poincaré-Cartesian
  state z_t the backbone consumes, and its logits are a RESIDUAL that
  `_process_model_output` adds to the horosphere (Busemann) log-densities of
  z_t's polar coordinates, so `forward` returns the full log-posterior
  (Invariant 1). The loss is the importance-weighted heat-time
  integral of the denoising CE (`algo.loss_type=ce`) or of the bridge's
  path-KL rate plus the reconstruction CE at the horizon, the NELBO
  (`algo.loss_type=elbo`, slides/oct07_2026). `self.noise` supplies alpha_t only, and
  since the posterior does not depend on t the backbone is not
  time-conditioned by default (`algo.time_conditioning`).

  Adaptive curvature (`algo.curvature_bound` > 1,
  experiments/hbfm_rlf_ada_curv/math.md): position i runs at curvature
  lambda_i * K, i.e. the same bridge on its own clock lambda_i * t, with
  lambda_i read off the backbone's curvature readout (`curvature_scale`). Its
  CE is weighted by lambda_i, which leaves the mean of the loss unchanged, and
  lambda is trained to minimize the variance of the loss.
  """

  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self.renormalize_weights = config.algo.renormalize_weights
    self.invert_time_convention = config.algo.invert_time_convention
    self.curvature_bound = config.algo.curvature_bound
    self.elbo_num_words = config.algo.elbo_num_words
    self.ce_time_weighted = config.algo.ce_time_weighted
    self.prod_factor_dim, self.prod_factor_gaussian_curvature = (
      self._resolve_prod_factors(config.algo, self.backbone.embed_dim))
    # sample_radial forms the heat-kernel marginal in linear float64, which
    # overflows past _radial_t_max(d) -- stated in UNIT time, so a factor of
    # radius R tolerates R^2 times as much physical time. Clamping t there is
    # a statistical no-op: by then the direction identifies the target to full
    # float64 precision (see HyperBridge.bridge).
    self.max_heat_time = min(
      HyperBridge._radial_t_max(d) * GeoUtils._curvature_scale(k) ** 2
      for d, k in zip(self.prod_factor_dim,
                      self.prod_factor_gaussian_curvature))
    # Precision of the (B, L, V) readout / loss; the bridge state itself stays
    # float64.
    self.readout_dtype = {'float64': torch.float64,
                          'float32': torch.float32}[config.algo.readout_precision]
    self._validate_configuration()

  @staticmethod
  def _resolve_prod_factors(algo_config, embed_dim):
    """`prod_factor_dim` / `prod_factor_gaussian_curvature` as plain lists
    (`GeoUtils.resolve_prod_factors`, shared with the backbone's feature map)."""
    return GeoUtils.resolve_prod_factors(
      algo_config.prod_factor_dim, algo_config.prod_factor_gaussian_curvature,
      embed_dim)

  def _validate_configuration(self):
    super()._validate_configuration()
    if self.invert_time_convention and self.config.noise.adaptive:
      raise ValueError('Adaptive noise schedule requires '
                       'invert_time_convention=false '
                       '(MDLM-like convention).')
    if self.config.model.type == 'hyperbolic-arch':
      raise ValueError('hyperbolic-arch justnorms the radial away; '
                       'use hyperbolic-dit.')
    if self.config.algo.time_exp_rate <= 0:
      raise ValueError('time_exp_rate must be > 0, got '
                       f'{self.config.algo.time_exp_rate}.')
    if self.curvature_bound < 1:
      raise ValueError('curvature_bound must be >= 1 (1 = fixed curvature), '
                       f'got {self.curvature_bound}.')
    if self.loss_type not in ('ce', 'elbo'):
      raise ValueError(f'HBFM requires algo.loss_type in (ce, elbo), got '
                       f'{self.loss_type}.')
    mode = self.config.algo.time_conversion_mode
    if mode in ('unif', 'trunc_exp'):
      upper = self.config.algo.time_range_upper_bound
      if upper <= 0:
        raise ValueError(f'time_conversion_mode={mode} requires '
                         f'time_range_upper_bound > 0, got {upper}.')
      t_max = self.config.sampler.get('t_max')
      if t_max is not None and t_max > upper:
        raise ValueError(f'time_conversion_mode={mode} trains heat times up to '
                         f'time_range_upper_bound={upper}; sampler.t_max={t_max} '
                         'would walk the SDE past it.')

  @property
  def word_embedding(self):
    return self.backbone.sphere_embed.weight

  def model_forward(self, z, t):
    # HyperbolicModelBase's trunk hook.
    return self.backbone(None, z, t, None)

  def curvature_scale(self, xt):
    """Adaptive curvature K_i = lambda_i * K of every position: lambda
    ([B, L], in [1 / curvature_bound, curvature_bound]) from the backbone's
    curvature readout at the t = 0 state `xt` (every bridge at the origin, the
    prompt pinned at the clean end) -- what the forward bridge and the sampler
    both know along the whole path."""
    sigma = torch.zeros(xt.shape[0], device=xt.device)
    with torch.amp.autocast('cuda', dtype=torch.float32):
      raw = self.backbone.curvature(xt, sigma)
    # Read on the scale of one hidden unit (the sum over the D units over
    # sqrt(D)): a plain sum would move log lambda by O(lr * D) per optimizer
    # step and chase the sign of every batch's noisy gradient.
    raw = raw.to(torch.float64) / self.config.model.hidden_size ** 0.5
    return self.curvature_bound ** torch.tanh(raw)

  def _process_model_output(self, model_output, xt, sigma,
                            context=None):
    del sigma
    if self.config.algo.forward_type == "naive":
      output = model_output.to(self.readout_dtype)
    elif self.config.algo.forward_type == "horosphere":
      rhos, thetas = GeoUtils.poincare_cartesian_to_hyperbolic_polar_prod(
        xt, self.prod_factor_dim, self.prod_factor_gaussian_curvature)
      horo = HorosphereGeometry.compute_horosphere(
        theta=thetas,
        radius=rhos,
        word_embedding=self.word_embedding,
        prod_factor_dim=self.prod_factor_dim,
        prod_factor_gaussian_curvature=self.prod_factor_gaussian_curvature,
        readout_dtype=self.readout_dtype,
        forward_chunked=self.config.algo.horosphere_forward_chunked
      )
      # `forward` has already divided the residual by the temperature; scale
      # the geometry too, so it tempers the whole log-posterior.
      if context is not None and 'temperature' in context:
        horo = horo / context.temperature
      output = (model_output + horo).to(self.readout_dtype)
    else:
      raise ValueError(f"Unknown forward_type: {self.config.algo.forward_type}")
    return output.log_softmax(-1)

  @staticmethod
  def time_conversion(
    alpha_t,
    invert_time_convention: bool,
    exp_rate: float = 1.0,
    mode: str = 'exp',
    range_upper_bound: float = 1.0,
    dtype: torch.dtype = torch.float64,
  ):
    """
    alpha_t in [0, 1] -> bridge heat time in [0, inf) and importance weight.
    u = 1 - alpha_t (alpha_t under invert_time_convention) is the noise
    fraction, u = 1 the origin: mode='exp' is t = -log(u) / exp_rate with
    weight 1 / (exp_rate * u); mode='trunc_exp' is the same proposal truncated
    to [0, range_upper_bound], exp(-exp_rate * t) = 1 - (1 - u) * normalizer
    with normalizer = 1 - exp(-exp_rate * range_upper_bound) and weight
    normalizer / (exp_rate * exp(-exp_rate * t)); mode='unif' is
    t = (1 - u) * range_upper_bound with weight range_upper_bound
    (loss.Proposal's exp / truncated_exp / unif proposals and their 1 / q(t),
    whose uniform draw is 1 - u).
    """
    if invert_time_convention:
      u = alpha_t
    else:
      u = 1.0 - alpha_t
    u = u.to(dtype)
    if mode == 'exp':
      # An AdaptiveSchedule refit can return alpha_t == 1 exactly (u = 0) on a
      # band of small t; floor u at 1e-12 to avoid -log(u) = NaN
      u = u.clamp_min(1e-12)
      samples = - torch.log(u) / exp_rate
      weights = 1.0 / (exp_rate * u)
    elif mode == 'trunc_exp':
      u = u.clamp_min(1e-12)  # the exp branch's floor
      normalizer = -torch.expm1(u.new_tensor(-exp_rate * range_upper_bound))
      draw = (1.0 - u) * normalizer
      samples = - torch.log1p(-draw) / exp_rate
      weights = normalizer / (exp_rate * (1.0 - draw))
    elif mode == 'unif':
      samples = (1.0 - u) * range_upper_bound
      weights = torch.full_like(u, range_upper_bound)
    else:
      raise ValueError(f"Unknown time_conversion_mode: {mode}")
    return samples, weights

  def _clean_state(self, x):
    """Clean end of the bridge for word ids `x` ([B, L]), Poincaré-Cartesian:
    each factor's boundary direction (the word's embedding block, normalized
    by the conversion) at the largest radius the bridge emits
    (`HyperBridge.RHO_MAX`, dimensionless, scaled by the factor's radius R)."""
    thetas = self.word_embedding[x].to(torch.float64)
    rhos = thetas.new_tensor([
      HyperBridge.RHO_MAX * GeoUtils._curvature_scale(k)
      for k in self.prod_factor_gaussian_curvature]).expand(*x.shape, -1)
    return GeoUtils.hyperbolic_polar_to_poincare_cartesian_prod(
      rhos, thetas, self.prod_factor_dim, self.prod_factor_gaussian_curvature)

  def _origin_state(self, x0, valid_tokens):
    """The t = 0 state: every bridge at the origin, the prompt pinned clean."""
    prompt = (torch.zeros_like(x0) if valid_tokens is None
              else valid_tokens == 0)
    return self._clean_state(x0) * prompt.unsqueeze(-1)

  def word_directions(self):
    """[V, sum(d_m)] the words' normalized embeddings, per factor."""
    return torch.cat([
      GeoUtils._polar_direction(e) for e in
      self.word_embedding.detach().to(torch.float64).split(
        self.prod_factor_dim, dim=-1)], dim=-1)

  def _sampler_start(self, x0, valid_tokens):
    """The t = 0 state the sampler starts from (`_origin_state`)."""
    return dict(xt=self._origin_state(x0, valid_tokens),
                sigma=torch.zeros(x0.shape[0], device=x0.device))

  def q_xt(self, x, alpha_t, use_pure_noise, valid_tokens=None,
           curvature=None, target=None):
    """Bridge state at the heat time of `alpha_t` ([B, 1], one per sequence)
    and its importance weight: `(xt, weight)` with `xt` the per-factor
    Poincaré-ball points concatenated, [B, L, sum(d_m)] float64 (the
    `Coordinate.CARTESIAN` output of `poincare_bridge_prod`), and the weight
    [B, 1]. Positions with `valid_tokens == 0` (the sudoku prompt) are pinned
    at the clean end of the bridge. With `curvature` ([B, L],
    `curvature_scale`) position i is drawn at its own heat time
    curvature_i * t and the weight is [B, L], weight * curvature_i: the
    importance weight of that clock. `target` is what the unpinned positions run
    toward instead of their words `x`: other words ([B, L] ids) or boundary
    directions ([B, L, sum(d_m)]).
    """
    if use_pure_noise:
      raise NotImplementedError('HyperbolicBoundaryFM does not support pure-noise training.')
    infinite_timestep, weight = HyperbolicBoundaryFM.time_conversion(
      alpha_t=alpha_t,
      mode=self.config.algo.time_conversion_mode,
      invert_time_convention=self.invert_time_convention,
      exp_rate=self.config.algo.time_exp_rate,
      range_upper_bound=self.config.algo.time_range_upper_bound
    )
    targets = x if target is None else target
    words = self.word_embedding
    if targets.is_floating_point():
      # Directions, not words: one table row per position.
      words = targets.reshape(-1, targets.shape[-1])
      targets = torch.arange(len(words), device=x.device).reshape(x.shape)
    if curvature is not None:
      # One heat time per position: [B * L] times of one-token sequences.
      infinite_timestep = infinite_timestep * curvature
      weight = weight * curvature
      targets = targets.reshape(-1, 1)
    xt = HyperbolicHeatKernel.poincare_bridge_prod(
      ts=infinite_timestep.reshape(-1).clamp_max(self.max_heat_time),
      targets=targets,
      word_embedding=words,
      output_coord=Coordinate.CARTESIAN,
      prod_factor_dim=self.prod_factor_dim,
      prod_factor_gaussian_curvature=self.prod_factor_gaussian_curvature,
      exact_d3=curvature is not None,
    ).reshape(*x.shape, -1)

    if valid_tokens is not None:
      xt = torch.where(valid_tokens.bool().unsqueeze(-1),
                       xt, self._clean_state(x))
    return xt, weight

  def optimizer_step(self, *args, **kwargs):
    out = super().optimizer_step(*args, **kwargs)
    if self.renormalize_weights:
      self.backbone.renormalize_weights()
    return out

  def nll_per_token(self, log_x_theta, xt, x0, alpha_t, dalpha_t,
                    weight, low_var=False, context=None, train_mode=False,
                    valid_tokens=None, curvature=None):
    del alpha_t, dalpha_t, low_var, train_mode
    if self.loss_type == 'elbo':
      return self.elbo_loss(log_x_theta=log_x_theta, xt=xt, x0=x0,
                            weight=weight, context=context,
                            valid_tokens=valid_tokens, curvature=curvature)
    elif self.loss_type == 'ce':
      loss = self.ce_loss(log_x_theta=log_x_theta, x0=x0)
      if weight is not None and self.ce_time_weighted:
        return loss * weight
      return loss
    else:
      raise ValueError(f"Unsupported loss type: {self.loss_type}")

  def diffusion_loss(self, log_x_theta, xt, x0):
    """Path-KL rate of the bridge at the state `xt`, the diffusion term of the
    NELBO once weighted by 1 / q(t) (slides/oct07_2026): per factor,
    (d - 1)^2 kappa^2 / 2 ||sum_v (p_theta(v) - 1[v = x0]) w_v||^2 with w_v
    the unit vector toward word v's boundary point seen from xt -- its radial
    and angular components are the slides' l_rad and l_ang
    (`Loss.bridge_loss_elbo_refactor`, cancellation-free float64). The Bayes
    posterior minimizes it and makes the bound tight. `log_x_theta` is the
    full log-posterior, so no horosphere term is added here (Invariant 1).
    With `algo.elbo_num_words` = S the sum over the V words is replaced by its
    unbiased Monte-Carlo estimate over S words drawn from p_theta
    (`Loss.bridge_loss_elbo_mc`)."""
    rhos, thetas = GeoUtils.poincare_cartesian_to_hyperbolic_polar_prod(
      xt, self.prod_factor_dim, self.prod_factor_gaussian_curvature)
    if self.elbo_num_words:
      return Loss.bridge_loss_elbo_mc(
        logits=log_x_theta, targets=x0, rhos=rhos, thetas=thetas,
        word_embedding=self.word_embedding, num_words=self.elbo_num_words,
        prod_factor_dim=self.prod_factor_dim,
        prod_factor_gaussian_curvature=self.prod_factor_gaussian_curvature)
    return Loss.bridge_loss_elbo_refactor(
      logits=log_x_theta, targets=x0, rhos=rhos, thetas=thetas,
      word_embedding=self.word_embedding,
      prod_factor_dim=self.prod_factor_dim,
      prod_factor_gaussian_curvature=self.prod_factor_gaussian_curvature)

  @staticmethod
  def ce_loss(log_x_theta, x0):
    ce_loss = -log_x_theta.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
    return ce_loss

  def reconstruction_loss(self, x0, context, valid_tokens, curvature):
    """-log p_theta(x0 | z_T) at the horizon T of the trained heat-time range
    (the state at the clean end t of `_sample_t`; under the adaptive
    curvature position i sits at lambda_i T), the last term of the NELBO. Its
    prior term is zero: the bridge and the generative SDE both start at the
    origin."""
    t_clean = 1.0 if self.invert_time_convention else self.sampling_eps
    t = torch.full((x0.shape[0],), t_clean, device=x0.device)
    _, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    xt, _ = self.q_xt(x0, alpha_t, use_pure_noise=False,
                      valid_tokens=valid_tokens, curvature=curvature)
    log_p = self.forward(x0=x0, xt=xt, sigma=self._sigma_from_alphat(alpha_t),
                         context=context)
    return self.ce_loss(log_p, x0)

  def elbo_loss(self, log_x_theta, xt, x0, weight, context, valid_tokens,
                curvature):
    """NELBO per token: the importance-weighted path-KL rate at the sampled
    heat time plus the reconstruction CE at the horizon."""
    return (weight * self.diffusion_loss(log_x_theta=log_x_theta, xt=xt, x0=x0)
            + self.reconstruction_loss(x0=x0, context=context,
                                       valid_tokens=valid_tokens,
                                       curvature=curvature))

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    del output_tokens
    t = self._sample_t(x0.shape[0], current_accumulation_step)
    assert t.shape[0] == x0.shape[0]
    use_pure_noise = self._use_pure_noise(
      train_mode=train_mode, context=context)
    if use_pure_noise:
      t = torch.ones_like(t)

    dalpha_t, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    dalpha_t = dalpha_t.unsqueeze(-1)

    curvature = None
    if self.curvature_bound > 1:
      curvature = self.curvature_scale(self._origin_state(x0, valid_tokens))
    bridge_target = getattr(context, 'bridge_target', None)
    xt, weight = self.q_xt(
      x0, alpha_t, use_pure_noise=use_pure_noise,
      valid_tokens=valid_tokens, curvature=curvature, target=bridge_target)
    # Consider t \sim U([0, 1]), p(t) = U([0, 1]), with parametrized time u = - \log t / exp_rate
    # according to change of variable, p(u) = p(t) * |dt/du| = 1 * exp_rate * exp(-exp_rate * u) = exp_rate * t.
    # Furthermore, consider p(t) is not uniform, then, p(u) = p(t) * |dt/du| = p(t) * exp_rate * exp(-exp_rate * u) = p(t) * exp_rate * t.
    # Formally, consider a ada noise scheduler f(t') = t, p(t') = Unif([0, 1]), then p(u) = p(t') * |dt'/du| = p(t') * |dt'/dt dt/du| = p(t') * df(t')/dt' * |dt/du| = p(t') * df(t')/dt' * exp_rate * t.
    # dalpha_t is df(t')/dt', and wieght is |dt/du| = exp_rate * t, so the final weight is dalpha_t * exp_rate * t = dalpha_t * weight.
    weight = weight * dalpha_t.abs().to(weight.dtype)

    sigma = self._sigma_from_alphat(alpha_t)
    log_x_theta = self.forward(
      x0=x0, xt=xt, sigma=sigma, context=context)
    utils.print_nans(log_x_theta, 'model_output')

    loss = self.nll_per_token(
      log_x_theta=log_x_theta, xt=xt, x0=x0,
      alpha_t=alpha_t, dalpha_t=dalpha_t,
      low_var=train_mode and self.loss_type == 'low_var',
      context=context, train_mode=train_mode, weight=weight,
      valid_tokens=valid_tokens, curvature=curvature)
    if curvature is not None and curvature.requires_grad:
      # The curvature leaves the mean of the loss unchanged, so it is trained
      # on the variance (VDM App. I.2): d E[loss_b^2] = E[2 loss_b d loss_b],
      # loss_b the sequence's own token-mean loss. Everything else still
      # receives d loss. The 1 / sqrt(D) keeps this heavy-tailed gradient
      # below the gradient-clip threshold of the rest of the model; the
      # optimizer (Adam) is invariant to its scale.
      valid = (torch.ones_like(loss) if valid_tokens is None
               else valid_tokens)
      seq_loss = ((loss * valid).sum(-1, keepdim=True)
                  / valid.sum(-1, keepdim=True).clamp(min=1)).detach()
      scale = 2 / self.config.model.hidden_size ** 0.5
      # Off the data bridge the curvature does move the mean of the loss, so
      # this premise fails: the curvature trains on the data-bridge sequences
      # only (all-self-correction fine-tuning keeps the pre-trained clock).
      if bridge_target is not None:
        rows = context.self_correction_rows   # None: every sequence is off the data bridge
        scale = 0.0 if rows is None else scale * ~rows.unsqueeze(-1)
      curvature.register_hook(lambda grad: scale * seq_loss * grad)
    return loss, t


# ════════════════════════════════════════════════════════════════
#  FLM (Flow Language Model)
#  https://arxiv.org/abs/2602.16813
# ════════════════════════════════════════════════════════════════
class FLMBase(trainer_base.Diffusion):
  """Base class for Flow Language Model algorithms.

  NOTE: self.noise is inherited from TrainerBase but UNUSED by FLM.
  FLM uses LUT-based gamma/alpha mapping that is a fixed function
  of vocab size K, independent of the noise schedule.
  """

  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self.t_min = config.algo.t_min
    self.t_max = config.algo.t_max
    self.ignore_bos = getattr(config.algo, 'ignore_bos', False)
    # Output-logit softcap (upstream FLM uses 30.0). None ↔ disabled —
    # default for backward-compat with checkpoints trained without it.
    self.cap_value = getattr(config.algo, 'cap_value', None)
    self.lut_a2g, self.lut_g2a = flm_utils.build_luts(K=self.vocab_size)

  def _validate_configuration(self):
    pass  # FLM has no configuration constraints from parent

  def _process_model_output(self, model_output, xt, sigma,
                            context=None):
    del xt, sigma
    if (context is not None
        and getattr(context, 'skip_softmax', False)):
      return model_output
    if self.cap_value is not None:
      model_output = self.cap_value * torch.tanh(
        model_output / self.cap_value)
    return model_output.log_softmax(dim=-1)

  def nll(self, input_tokens, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    # Note: technically, not an NLL, just implemented that way
    #  to plug-in the trainer_base API.
    raise NotImplementedError

  def _sample_t_interval(self, n, accum_step,
                         t_min=None, t_max=None):
    if t_min is None:
      t_min = self.t_min
    if t_max is None:
      t_max = self.t_max
    if accum_step is not None:
      batch_dim = n
      n = self.config.loader.global_batch_size
    _eps_t = torch.rand(n, device=self.device)
    if self.antithetic_sampling:
      offset = torch.arange(n, device=self.device) / n
      _eps_t = (_eps_t / n + offset) % 1
      perm = torch.randperm(n, device=self.device)
      _eps_t = _eps_t[perm]
    t = (t_max - t_min) * _eps_t + t_min
    if accum_step is not None:
      t = t.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
      t = t.chunk(
        self.trainer.num_devices)[self.trainer.local_rank]
      t = t.chunk(
        self.trainer.accumulate_grad_batches)[accum_step]
      t = t[:batch_dim]
    return t

  def _alpha_t_to_gamma(self, alpha_t):
    return flm_utils.alpha_to_gamma(alpha_t, self.lut_a2g)

  def _gamma_to_alphat(self, gamma_t):
    return flm_utils.gamma_to_alpha(gamma_t, self.lut_g2a)

  def corrupt_continuous(self, x0, t, valid_tokens=None):
    """Corrupt data x0 at time t via linear interpolation.

    Prompt positions (valid_tokens=0) stay clean.
    """
    t = t.unsqueeze(-1).unsqueeze(-1)
    target_data = F.one_hot(x0, self.vocab_size).float()
    noise = torch.randn_like(target_data, dtype=torch.float32)
    x_t = (1 - t) * noise + t * target_data
    if valid_tokens is not None:
      mask = valid_tokens.bool().unsqueeze(-1)
      x_t = torch.where(mask, x_t, target_data)
    return x_t, target_data

  def forward_no_softmax(self, xt, t, t_prime=None):
    """Forward through backbone WITHOUT log-softmax.

    Used by distillation for the residual network output.
    """
    ctx = FLMTrainingContext(skip_softmax=True)
    if t_prime is not None:
      sigma_prime = self._process_sigma(t_prime.unsqueeze(-1))
      ctx = FLMTrainingContext(
        sigma_prime=sigma_prime, skip_softmax=True)
    return self.forward(xt=xt, sigma=t.unsqueeze(-1), context=ctx)

  def teacher_forward(self, teacher_model, xt, t):
    """Forward through a teacher model (returns log-probs)."""
    sigma = self._process_sigma(t.unsqueeze(-1))
    with torch.no_grad():
      with torch.amp.autocast('cuda', dtype=torch.float32):
        model_output = teacher_model(None, xt, sigma, None)
    return model_output.log_softmax(dim=-1)

  def teacher_forward_no_softmax(self, teacher_model, xt, t,
                                 t_prime=None):
    """Forward through teacher WITHOUT log-softmax."""
    sigma = self._process_sigma(t.unsqueeze(-1))
    sigma_prime = None
    if t_prime is not None:
      sigma_prime = self._process_sigma(t_prime.unsqueeze(-1))
    ctx = FLMTrainingContext(sigma_prime=sigma_prime)
    with torch.no_grad():
      with torch.amp.autocast('cuda', dtype=torch.float32):
        model_output = teacher_model(None, xt, sigma, ctx)
    return model_output

  # ── checkpoint ────────────────────────────────────────────

  def load_state_dict(self, state_dict, strict=True):
    return super().load_state_dict(state_dict, strict=False)

  def on_save_checkpoint(self, checkpoint):
    checkpoint['state_dict'] = collections.OrderedDict(
      (k, v) for k, v in checkpoint['state_dict'].items()
      if not k.startswith('teacher'))
    super().on_save_checkpoint(checkpoint)

  def _filter_checkpoint_state_dict(self, state_dict):
    new_state_dict = collections.OrderedDict()
    for k, v in state_dict.items():
      if k.startswith('teacher'):
        continue
      new_key = k.replace('._orig_mod.', '.')
      new_state_dict[new_key] = v
    return new_state_dict

  # ── teacher model utilities ───────────────────────────────

  def _extract_ema_state_dict(self, model, checkpoint):
    """Extract EMA parameters from checkpoint."""
    ema_state = checkpoint.get('ema', None)
    if not ema_state:
      print("Warning: No EMA found, using regular state_dict")
      return {
        k.replace('backbone.', '').replace('._orig_mod.', ''): v
        for k, v in checkpoint['state_dict'].items()
        if k.startswith('backbone.')}

    new_sd = collections.OrderedDict()
    shadow_params = ema_state['shadow_params']
    param_names = [n for n, p in model.named_parameters()
                   if p.requires_grad]
    min_len = min(len(shadow_params), len(param_names))
    for name, val in zip(param_names[:min_len],
                         shadow_params[:min_len]):
      new_sd[name] = val
    for k, v in checkpoint['state_dict'].items():
      clean_k = (k.replace('backbone.', '')
                  .replace('._orig_mod.', ''))
      if (clean_k not in new_sd
          and clean_k in dict(model.named_parameters())):
        new_sd[clean_k] = v
    return new_sd

  def _load_teacher_model(self, path, use_plain_config=True):
    """Load a frozen teacher model from checkpoint.

    Uses FLMDIT (not the standard DIT) so that the teacher's
    EmbeddingLayer does NOT apply softmax to continuous input.
    """
    print(f"Loading teacher model from: {path}")
    if use_plain_config:
      saved = (self.config.algo.double_temb,
               self.config.algo.learnable_loss_weighting)
      self.config.algo.double_temb = False
      self.config.algo.learnable_loss_weighting = False

    model = models.flm_dit.FLMDIT(
      self.config, vocab_size=self.vocab_size)

    if use_plain_config:
      (self.config.algo.double_temb,
       self.config.algo.learnable_loss_weighting) = saved

    checkpoint = torch.load(
      path, map_location='cpu', weights_only=False)
    state_dict = self._extract_ema_state_dict(model, checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(self.device).eval()
    for param in model.parameters():
      param.requires_grad = False
    return model

  def _copy_teacher_weights_to_student(self, teacher_dict):
    """Copy teacher weights to student, zero-init sigma_map_prime."""
    with torch.no_grad():
      student_dict = self.backbone.state_dict()
      for name, param in teacher_dict.items():
        if name in student_dict:
          student_dict[name].copy_(param)
      if (hasattr(self.backbone, 'sigma_map_prime')
          and self.backbone.sigma_map_prime is not None):
        for name, param in (
            self.backbone.sigma_map_prime.named_parameters()):
          if 'mlp.2' in name:
            param.zero_()

  @staticmethod
  def _zero_init_module(module):
    for m in module.modules():
      if isinstance(m, torch.nn.Linear):
        m.weight.data.zero_()
        if m.bias is not None:
          m.bias.data.zero_()


class FLM(FLMBase):
  """Flow Language Model — continuous-time flow matching."""

  def on_load_checkpoint(self, checkpoint):
    if 'state_dict' in checkpoint:
      checkpoint['state_dict'] = (
        self._filter_checkpoint_state_dict(
          checkpoint['state_dict']))
    super().on_load_checkpoint(checkpoint)

  def nll(self, x0, output_tokens, context,
           current_accumulation_step=None, train_mode=False,
           valid_tokens=None):
    del output_tokens
    B = x0.shape[0]
    t = self._sample_t_interval(
      B, current_accumulation_step,
      t_min=self.t_min, t_max=self.t_max)
    c_t = self._alpha_t_to_gamma(t)
    x_t, target_data = self.corrupt_continuous(
      x0, c_t, valid_tokens=valid_tokens)
    f = self.forward(xt=x_t, sigma=t.unsqueeze(-1))
    tfm_loss = -(target_data * f).sum(dim=-1)

    if self.config.algo.learnable_loss_weighting:
      loss_weight = self.backbone.learnable_loss_weighting(t)
      loss_weight = loss_weight.unsqueeze(-1)
      tfm_loss = (torch.exp(-loss_weight) * tfm_loss
                  + loss_weight)
    return tfm_loss, None


# ──────────────────────────────────────────────────────────────────
# CANDI: Continuous and Discrete Diffusion
# ──────────────────────────────────────────────────────────────────

class CANDI(trainer_base.Diffusion):
  """Hybrid continuous-discrete diffusion (CANDI).

  Supports three modes via config flags:
    - Hybrid    (pure_continuous=False, is_embed=False)
    - One-hot   (pure_continuous=True,  is_embed=False)
    - Embedding (pure_continuous=True,  is_embed=True)
  """

  def __init__(self, config, tokenizer):
    # Mask token at end of vocab; total vocab = len(tokenizer) + 1
    self.mask_index = len(tokenizer)
    vocab_size = len(tokenizer) + 1
    super().__init__(config, tokenizer, vocab_size=vocab_size)
    self.save_hyperparameters()

    # Config flags
    self.pure_continuous = config.algo.pure_continuous
    self.is_embed = config.algo.is_embed
    self.candi_sampler = config.algo.sampler
    self.step_size = config.algo.step_size
    self.temp = config.algo.temp
    self.sigma_min = config.algo.sigma_min
    self.sigma_max = config.algo.sigma_max
    self.min_percentile = config.algo.min_percentile
    self.max_percentile = config.algo.max_percentile
    self.use_percentile_scheduling = (
      config.algo.use_percentile_scheduling)
    self.ignore_bos = getattr(config.algo, 'ignore_bos', False)

    # Noise-mapping lookup tables (buffers auto-transfer device)
    cont_noise = torch.linspace(0.2, 4.0, 1000)
    disc_noise = candi_utils.expected_rank(
      d=self.vocab_size - 1,
      a=torch.tensor(1.0),
      sigma=cont_noise)
    self.register_buffer('cont_noise_table', cont_noise)
    self.register_buffer('disc_noise_table', disc_noise)

  def _validate_configuration(self):
    assert self.time_conditioning, (
      'CANDI requires time_conditioning=True')

  # ── Post-processing ────────────────────────────────────────────

  def _process_model_output(self, model_output, xt, sigma,
                            context=None):
    reveal_mask = context.reveal_mask if context else None
    # For revealed positions we need original token IDs.
    # In embed mode xt.argmax(-1) is over the embedding dim
    # (wrong), so prefer x0_tokens from context when available.
    if context and context.x0_tokens is not None:
      xt_tokens = context.x0_tokens
    elif xt.ndim == 2:
      xt_tokens = xt
    else:
      xt_tokens = xt.argmax(dim=-1)
    # Temperature + log-softmax
    model_output = model_output / self.temp
    model_output = (model_output
                    - torch.logsumexp(
                        model_output, dim=-1, keepdim=True))
    # Force revealed positions: log_prob=0 at true token
    if reveal_mask is not None:
      rm = reveal_mask.bool()
      model_output[rm] = self.neg_infinity
      model_output[rm, xt_tokens[rm]] = 0
    return model_output

  # ── Noise helpers ──────────────────────────────────────────────

  def get_continuous_from_discrete_noise(self, discrete_noise):
    """Map discrete error rate -> continuous sigma."""
    if self.is_embed:
      return candi_utils.training_sigma_ve(
        discrete_noise, self.sigma_min, self.sigma_max)
    target = (discrete_noise
              * (self.max_percentile - self.min_percentile)
              + self.min_percentile)
    return candi_utils.sigma_from_time_vectorized(
      target, self.cont_noise_table, self.disc_noise_table)

  def get_continuous_noise_sched_pure_cont(self, timesteps):
    """Noise schedule for pure-continuous inference."""
    target = (timesteps
              * (self.max_percentile - self.min_percentile)
              + self.min_percentile)
    return candi_utils.sigma_from_time_vectorized(
      target, self.cont_noise_table, self.disc_noise_table)

  # ── Forward corruption ─────────────────────────────────────────

  def discrete_noising(self, x, alpha_t):
    """Replace tokens with uniform random, prob = 1 - alpha_t."""
    move = torch.rand(*x.shape, device=x.device) < 1 - alpha_t
    uniform = torch.randint(
      0, self.vocab_size, x.shape, device=x.device)
    xt = torch.where(move, uniform, x)
    if self.ignore_bos:
      xt[:, 0] = x[:, 0]
    return xt

  def q_xt(self, x, alpha_t, use_pure_noise=False,
           valid_tokens=None):
    """Hybrid corruption: discrete + continuous noise.

    Args:
      x: (B, L) int token IDs.
      alpha_t: (B, 1) signal level.
      valid_tokens: (B, L) optional. 1=generate (noise this),
          0=prompt (keep clean).

    Returns a dict with keys: xt, reveal_mask,
    discrete_noise, continuous_noise, (is_embed).
    Prompt positions (valid_tokens=0) get no noise and
    reveal_mask=1 (the model sees them as clean/revealed).
    """
    del use_pure_noise  # Not used by CANDI
    disc_xt = self.discrete_noising(x, alpha_t)
    reveal_mask = (disc_xt == x).float()
    discrete_noise = (1 - alpha_t).squeeze()
    continuous_noise = self.get_continuous_from_discrete_noise(
      discrete_noise)
    onehot = F.one_hot(
      x, num_classes=self.vocab_size - 1).float()

    if self.pure_continuous:
      if self.is_embed:
        clean_emb = self.backbone.get_embedding(x)
        noise = (torch.randn_like(clean_emb)
                 * continuous_noise[:, None, None])
        xt = clean_emb + noise
        rm = torch.zeros_like(reveal_mask)
      else:
        noise = (torch.randn_like(onehot)
                 * continuous_noise[:, None, None])
        xt = onehot + noise
        rm = torch.zeros_like(reveal_mask)
      # Keep prompt positions clean
      if valid_tokens is not None:
        prompt = ~valid_tokens.bool()
        clean = (clean_emb if self.is_embed
                 else onehot)
        xt = torch.where(
          prompt.unsqueeze(-1), clean, xt)
        rm = torch.where(prompt, torch.ones_like(rm), rm)
      return {
        'xt': xt, 'reveal_mask': rm,
        'discrete_noise': discrete_noise,
        'continuous_noise': continuous_noise,
        'is_embed': self.is_embed}

    # Hybrid: discrete + continuous
    gauss = (continuous_noise[:, None, None]
             * torch.randn_like(onehot))
    xt_cont = onehot + gauss
    # Keep prompt positions clean (before computing xt)
    if valid_tokens is not None:
      prompt = ~valid_tokens.bool()
      reveal_mask = torch.where(
        prompt, torch.ones_like(reveal_mask), reveal_mask)
    xt = (onehot * reveal_mask.unsqueeze(-1)
          + (1 - reveal_mask).unsqueeze(-1) * xt_cont)
    return {
      'xt': xt,
      'reveal_mask': reveal_mask,
      'discrete_noise': discrete_noise,
      'continuous_noise': continuous_noise}

  # ── Loss ───────────────────────────────────────────────────────

  def nll_per_token(self, model_output, xt, x0, alpha_t,
                    dalpha_t, low_var=False, context=None,
                    train_mode=False, **kwargs):
    # reveal_mask handling is in _process_model_output, not here.
    del xt, low_var, context, train_mode
    log_p = torch.gather(
      model_output, dim=-1,
      index=x0[:, :, None]).squeeze(-1)
    if self.pure_continuous:
      return -log_p
    return log_p * dalpha_t / (1 - alpha_t)

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    del output_tokens, context, train_mode
    t = self._sample_t(x0.shape[0], current_accumulation_step)
    assert t.shape[0] == x0.shape[0]
    dalpha_t, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    dalpha_t = dalpha_t.unsqueeze(-1)
    assert alpha_t.ndim == 2
    assert dalpha_t.ndim == 2
    sigma = self._sigma_from_alphat(alpha_t)

    noisy = self.q_xt(x0, alpha_t, valid_tokens=valid_tokens)
    ctx = CANDITrainingContext(
      reveal_mask=noisy['reveal_mask'],
      continuous_noise=noisy['continuous_noise'],
      is_embed=noisy.get('is_embed', False),
      x0_tokens=x0)
    log_x_theta = self.forward(
      xt=noisy['xt'], sigma=sigma, context=ctx)

    utils.print_nans(log_x_theta, 'model_output')
    loss = self.nll_per_token(
      model_output=log_x_theta,
      xt=noisy['xt'],
      x0=x0,
      alpha_t=alpha_t,
      dalpha_t=dalpha_t,
      reveal_mask=noisy['reveal_mask'])
    return loss, None

  # ── Sampling ───────────────────────────────────────────────────

  def prior_sample(self, *batch_dims):
    """Gaussian prior noise."""
    if self.is_embed:
      dim = self.config.model.hidden_size
      return (torch.randn(*batch_dims, dim,
                           device=self.device)
              * self.sigma_max)
    sigma = self.get_continuous_from_discrete_noise(
      torch.tensor(0.999, device=self.device))
    return (torch.randn(*batch_dims, self.vocab_size - 1,
                         dtype=torch.float32,
                         device=self.device)
            * sigma)

  # ── Sampling sub-steps (called by CANDISampler) ─────────────

  @torch.no_grad()
  def _continuous_step(self, x, time_t, sigma_s, sigma_t,
                       clean_mask=None, is_embed=False):
    """Score-based denoising: x_new = x - dt * (x - x0_hat)/s^2."""
    B = x.shape[0]
    dt_cont = torch.ones(B, device=x.device) * (
      sigma_s - sigma_t).item()
    t_vec = torch.ones(B, device=x.device) * time_t.item()
    sigma_t_vec = torch.ones(
      B, device=x.device) * sigma_t.item()
    if clean_mask is None:
      clean_mask = torch.zeros(
        x.shape[:-1], device=x.device)

    # Time embedding via noise schedule (consistent with training)
    _, alpha_t = self.noise(t_vec)
    sigma_emb = self._sigma_from_alphat(alpha_t.unsqueeze(-1)).squeeze(-1)
    ctx = CANDITrainingContext(
      reveal_mask=clean_mask,
      continuous_noise=sigma_t_vec,
      is_embed=is_embed)
    cond_denoised = self.forward(
      xt=x, sigma=sigma_emb.unsqueeze(-1),
      context=ctx).double()
    denoised = cond_denoised.exp()

    if self.is_embed:
      x0_hat = self.backbone.get_embedding(denoised)
    else:
      x0_hat = denoised
    d = (x - x0_hat) / (sigma_t_vec[:, None, None] ** 2)
    x_cont = x - dt_cont[:, None, None] * d
    return x_cont, denoised

  @torch.no_grad()
  def _continuous_step_cache(self, x, time_t, sigma_s,
                             sigma_t, clean_mask,
                             embedding_cache):
    """Cached denoising in embedding space."""
    B = x.shape[0]
    dt = sigma_s - sigma_t
    t_vec = torch.ones(B, device=x.device) * time_t.item()
    sigma_t_vec = torch.ones(
      B, device=x.device) * sigma_t.item()
    if clean_mask is None:
      clean_mask = torch.zeros(
        x.shape[:-1], device=x.device)

    # Time embedding via noise schedule (consistent with training)
    _, alpha_t = self.noise(t_vec)
    sigma_emb = self._sigma_from_alphat(alpha_t.unsqueeze(-1)).squeeze(-1)
    ctx = CANDITrainingContext(
      reveal_mask=clean_mask,
      continuous_noise=sigma_t_vec,
      is_embed=False,
      embedding_cache=embedding_cache)
    cond_denoised = self.forward(
      xt=x, sigma=sigma_emb.unsqueeze(-1),
      context=ctx).double()

    denoised = cond_denoised.exp()
    x0_hat = candi_utils.sample_categorical(denoised)
    embedding_hat = self.backbone.get_embedding(x0_hat)
    d = (embedding_cache - embedding_hat) / (sigma_t ** 2)
    new_cache = (embedding_cache
                 - dt * d * self.step_size)
    return new_cache, x0_hat

  def _discrete_step(self, x_sigma, p_x0, t, dt,
                     prev_clean_mask,
                     noise_removal_step=False):
    """Categorical discrete unmasking step."""
    s = 0.0 if noise_removal_step else t - dt
    B, L = x_sigma.shape[0], x_sigma.shape[1]
    t_val = t.item() if isinstance(t, torch.Tensor) else t
    s_val = s.item() if isinstance(s, torch.Tensor) else s

    mask_probs = torch.ones(
      B, L, 1, device=x_sigma.device) * s_val
    unmasked_probs = p_x0 * (t_val - s_val)
    q_xs = torch.cat([unmasked_probs, mask_probs], dim=-1)
    _x = candi_utils.sample_categorical(q_xs)
    new_clean = (
      prev_clean_mask.bool() | (_x != self.mask_index)
    ).float()

    old_tokens = x_sigma.argmax(dim=-1)
    sampled_real = torch.where(
      _x != self.mask_index, _x, old_tokens)
    updated = torch.where(
      prev_clean_mask.bool(), old_tokens, sampled_real)
    updated_x = F.one_hot(
      updated,
      num_classes=x_sigma.shape[-1]).float().to(
        x_sigma.device)
    updated_x = (updated_x * new_clean.unsqueeze(-1)
                 + (1 - new_clean).unsqueeze(-1) * x_sigma)
    return updated_x, new_clean

  def _discrete_step_optimized(self, x0_hat, xt, t, dt,
                               prev_clean_mask,
                               noise_removal_step=False):
    """Greedy discrete step for cached sampling.

    Note: mutates xt in-place for efficiency.
    """
    s = 0 if noise_removal_step else t - dt
    unmask = (torch.rand(prev_clean_mask.shape,
                         device=prev_clean_mask.device)
              < (t - s) / t)
    xt[~prev_clean_mask] = x0_hat[~prev_clean_mask]
    new_clean = prev_clean_mask | unmask
    return xt, new_clean
