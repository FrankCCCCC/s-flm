import itertools
import math
import re
import time

from dataclass_patch import dataclass

import hydra.utils
import lightning as L
import torch
import transformers

import dataloader
import metrics
import models
import models.candi_dit
import noise_schedules
import samplers
import utils
from optims.muon_adamw import MuonAdamW

LOGGER = utils.get_logger(__name__)


@dataclass
class Loss:
  loss: torch.FloatTensor
  nlls: torch.FloatTensor
  prior_loss: torch.FloatTensor
  num_tokens: torch.FloatTensor


@dataclass
class TrainingContext:
  kv_cache: bool = False
  z_sc: torch.Tensor | None = None  # [B, L, d] self-cond embeds, None -> zeros
  alpha_t: torch.Tensor | None = None  # [B, 1] signal level of the noised batch
  bridge_target: torch.Tensor | None = None  # what the noising bridge runs toward (self-correction): [B, L] words or [B, L, d] directions, None -> the data
  self_correction_rows: torch.Tensor | None = None  # [B] bool: the sequences whose bridge_target is not their data


@dataclass
class FLMTrainingContext(TrainingContext):
  sigma_prime: torch.Tensor | None = None
  skip_softmax: bool = False


@dataclass
class CANDITrainingContext(TrainingContext):
  reveal_mask: torch.Tensor | None = None
  continuous_noise: torch.Tensor | None = None
  is_embed: bool = False
  embedding_cache: torch.Tensor | None = None
  # Original token IDs — needed by _process_model_output in
  # embed mode where xt.argmax(-1) is over the embedding dim,
  # not the vocabulary.
  x0_tokens: torch.Tensor | None = None


class TrainerBase(L.LightningModule):
  def __init__(
    self,
    config,
    tokenizer: transformers.PreTrainedTokenizer,
    vocab_size=None):
    super().__init__()
    self.save_hyperparameters()
    self.config = config
    if hasattr(self.config.algo, 'loss_type'):
      self.loss_type = config.algo.loss_type
      if self.loss_type == 'ada_ce' and not config.noise.adaptive:
        raise ValueError('algo.loss_type=ada_ce is the plain CE at noise levels drawn by the '
                         'adaptive (InfoNoise) schedule: it needs an adaptive noise config, '
                         'e.g. noise=log-linear-adaptive.')
    self.tokenizer = tokenizer
    if vocab_size is None:
      self.vocab_size = len(self.tokenizer)
    else:
      self.vocab_size = vocab_size
    self.sampler = samplers.get_sampler(self.config)
    self.antithetic_sampling = self.config.training.antithetic_sampling
    self.self_correction_training = self.config.training.self_correction
    self.parameterization = self.config.algo.parameterization
    if self.config.model.type == 'dit':
      self.backbone = models.dit.DIT(
        self.config, vocab_size=self.vocab_size)
    elif self.config.model.type == 'sphere-dit':
      self.backbone = models.sphere_dit.SphereDiT(
        self.config, vocab_size=self.vocab_size)
    elif self.config.model.type == 'sphere-arch':
      self.backbone = models.sphere_arch.SphereArch(
        self.config, vocab_size=self.vocab_size)
    elif self.config.model.type == 'hyperbolic-dit':
      self.backbone = models.hyperbolic_dit.HyperbolicDiT(
        self.config, vocab_size=self.vocab_size)
    elif self.config.model.type == 'hyperbolic-arch':
      self.backbone = models.hyperbolic_arch.HyperbolicArch(
        self.config, vocab_size=self.vocab_size)
    elif self.config.model.type == 'flm-dit':
      self.backbone = models.flm_dit.FLMDIT(
        self.config, vocab_size=self.vocab_size)
    elif self.config.model.type == 'candi-dit':
      self.backbone = models.candi_dit.ContDIT(
        self.config, vocab_size=self.vocab_size)
    else:
      raise ValueError(self.config.model.type)

    self.diffusion_type = config.algo.diffusion_type
    self.T = self.config.algo.T
    self.num_tokens = self.config.model.length
    self.softplus = torch.nn.Softplus()
    self.p_nucleus = self.config.sampler.p_nucleus
    self.noise = noise_schedules.get_noise(config)

    self.metrics = metrics.Metrics(
      gen_ppl_eval_model_name_or_path=\
        self.config.eval.gen_ppl_eval_model_name_or_path,
      eval_ppl_batch_size=\
        self.config.eval.perplexity_batch_size)

    self._prepare_ema()
    self.lr = self.config.optim.lr
    self.sampling_eps = self.config.training.sampling_eps
    self.time_conditioning = self.config.algo.time_conditioning
    if config.neg_infinity_mode == 'large-finite':
      self.neg_infinity = -1000000.0
    elif config.neg_infinity_mode == 'true-inf':
      self.neg_infinity = - float('inf')
    else:
      if config.neg_infinity_mode.startswith('value-'):
        self.neg_infinity = float(
          config.neg_infinity_mode.split('-')[1]) * -1
      else:
        raise ValueError(config.neg_infinity_mode)
    self.fast_forward_epochs = None
    self.fast_forward_batches = None

  def _process_sigma(self, sigma, context=None):
    raise NotImplementedError

  def _process_model_output(
      self,
      model_output,
      xt,
      sigma,
      context=None):
    raise NotImplementedError

  def q_xt(self, x, alpha_t, use_pure_noise,
           valid_tokens=None):
    raise NotImplementedError

  def _process_model_input(self, x0, valid_tokens):
    raise NotImplementedError

  def nll(self, input_tokens, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    raise NotImplementedError

  def _sampler_start(self, x0, valid_tokens):
    """forward()'s inputs at the state the sampler starts from, the prompt
    pinned clean."""
    raise NotImplementedError

  def word_directions(self):
    raise NotImplementedError

  def _soft_target(self, p):
    """The softmax target of the posterior p ([B, L, V]): the p-weighted sum
    of `word_directions`, [B, L, d]."""
    directions = self.word_directions()
    return p.to(directions.dtype) @ directions

  def predict_from_origin(self, x0, valid_tokens, soft=False):
    """Self-correction: what the bridge runs toward, x = f_theta(z_0) from the
    posterior at the state the sampler starts from (`_self_correction_start`;
    no gradient, no dropout). soft: its `_soft_target`; else the argmax word,
    [B, L], the prompt keeping its own."""
    training = self.backbone.training
    self.backbone.eval()
    with torch.no_grad():
      log_p = self.forward(**self._self_correction_start(x0, valid_tokens))
    self.backbone.train(training)
    # The no-grad pass cached detached autocast copies of the weights; the loss
    # forward that follows would reuse them and train nothing (see
    # HyperbolicDiT.curvature).
    torch.clear_autocast_cache()
    if soft:
      return self._soft_target(log_p.exp())
    return torch.where(valid_tokens.bool(), log_p.argmax(-1), x0)

  def self_correction_gamma(self):
    """gamma_t: the share of the sequences on the self-correction bridge at
    this training step (`training.self_correction_gamma` / `_ramp`)."""
    gamma = self.config.training.self_correction_gamma
    start, end = self.config.training.self_correction_ramp
    if self.global_step >= end:
      return gamma
    if self.global_step < start:
      return 0.0
    return gamma * (1 - math.cos(math.pi * (self.global_step - start) / (end - start))) / 2

  def _self_correction_target(self, x0, valid_tokens):
    """What the noising bridge runs toward in self-correction training: the
    self-correction target on round(gamma_t B) sequences drawn at random, the
    data on the others. Returns (target or None = all on the data bridge,
    [B] bool mask of the self-correction sequences)."""
    n = round(self.self_correction_gamma() * len(x0))
    rows = torch.zeros(len(x0), dtype=torch.bool, device=x0.device)
    if n == 0:
      return None, rows
    if n == len(x0):
      rows[:] = True  # no draw: gamma = 1 runs as before the mixing
    else:
      rows[torch.randperm(len(x0), device=x0.device)[:n]] = True
    mode = self.config.training.self_correction_target
    if mode == 'random':
      target = self.random_wrong_target(x0[rows], valid_tokens[rows])
    elif mode == 'wrong_random':
      target = self.wrong_random_wrong_target(x0[rows], valid_tokens[rows])
    elif mode == 'softmax':
      target = self.predict_from_origin(x0[rows], valid_tokens[rows], soft=True)
    elif mode == 'argmax':
      target = self.predict_from_origin(x0[rows], valid_tokens[rows])
    else:
      raise NotImplementedError(
        f'training.self_correction_target={mode!r}: expected random, wrong_random, softmax or argmax')
    if n == len(x0):
      return target, rows
    # The data rows of a direction target take their word's embedding row,
    # which the bridge maps into the same bridge as the word itself.
    full = (self.word_embedding[x0].to(target.dtype) if target.is_floating_point()
            else x0.clone())
    full[rows] = target
    return full, rows

  def random_wrong_target(self, x0, valid_tokens):
    """Each answer position takes a uniformly random wrong word with
    probability `training.self_correction_wrong_rate`. Sudoku: the blank cells
    of the prompt take a wrong digit, the clues and the row separators keep
    their words; other data: the positions of `valid_tokens` take a wrong
    word of the vocabulary."""
    tok = self.tokenizer
    if isinstance(tok, dataloader.SudokuTokenizer):
      answer = torch.zeros_like(x0, dtype=torch.bool)
      answer[:, tok.prompt_len:] = x0[:, 1:1 + tok.seq_len] == tok.empty_token_id
      num_words, first = tok.grid_size, 1   # the digits 1..9
    else:
      answer, num_words, first = valid_tokens.bool(), self.vocab_size, 0
    wrong = answer & (torch.rand(x0.shape, device=x0.device)
                      < self.config.training.self_correction_wrong_rate)
    shift = torch.randint(1, num_words, x0.shape, device=x0.device)
    return torch.where(wrong, (x0 - first + shift) % num_words + first, x0)

  def wrong_random_wrong_target(self, x0, valid_tokens):
    """`random_wrong_target` on the positions the model's own prediction
    (`predict_from_origin`) gets wrong: each takes a uniformly random wrong
    word with probability `training.self_correction_wrong_rate`, every other
    position keeps the data."""
    wrong = self.predict_from_origin(x0, valid_tokens) != x0
    return torch.where(wrong, self.random_wrong_target(x0, valid_tokens), x0)

  @property
  def ctx_cached_len(self) -> int:
    return self.backbone.ctx_cached_len

  def reset_kv_cache(self):
    self.backbone.reset_kv_cache()

  def _prepare_ema(self):
    if self.config.training.ema > 0:
      self.ema = models.ema.ExponentialMovingAverage(
        self._get_parameters(),
        decay=self.config.training.ema)
    else:
      self.ema = None

  def _validate_configuration(self):
    if self.config.algo.parameterization == 'ar':
      assert not self.config.algo.time_conditioning
      assert self.config.prior.type == 'none'

    # if self.parameterization in {'score', 'mean'}:
    #   assert self.time_conditioning
    if self.T > 0:
      assert self.parameterization != 'score'

  def to(self, *args, **kwargs):
    self = super().to(*args, **kwargs) 
    self.metrics.to(*args, **kwargs)
    return self

  def _get_parameters(self):
    return itertools.chain(self.backbone.parameters(),
                           self.noise.parameters())

  def _param_groups(self):
    """AdamW's parameters: one group at optim.lr, unless a model gives some
    of them their own lr / weight_decay (RePlaid)."""
    return self._get_parameters()

  def _eval_mode(self):
    if self.ema:
      self.ema.store(self._get_parameters())
      self.ema.copy_to(self._get_parameters())
    self.backbone.eval()
    self.noise.eval()

  def _train_mode(self):
    if self.ema:
      self.ema.restore(self._get_parameters())
    self.backbone.train()
    self.noise.train()

  def on_load_checkpoint(self, checkpoint):
    if self.config.noise.adaptive:
      # A checkpoint trained on a fixed schedule (fine-tuning it with
      # algo.loss_type=ada_ce) starts the adaptive one from its base.
      for name, value in self.noise.state_dict().items():
        checkpoint['state_dict'].setdefault(f'noise.{name}', value)
    if self.ema:
      self.ema.load_state_dict(checkpoint['ema'])
    # Copied from:
    # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py#L41
    self.fast_forward_epochs = checkpoint['loops'][
      'fit_loop']['epoch_progress']['current']['completed']
    self.fast_forward_batches = checkpoint['loops'][
      'fit_loop']['epoch_loop.batch_progress'][
        'current']['completed']

  def on_save_checkpoint(self, checkpoint):
    # When `compile_backbone` is enabled, `self.backbone` is an
    # `OptimizedModule`, so the auto-collected state_dict has keys like
    # `backbone._orig_mod.<param>`. Strip the infix so the on-disk format
    # is identical regardless of whether compile was on at save time —
    # compiled and uncompiled checkpoints stay interchangeable.
    sd = checkpoint.get('state_dict')
    if sd and any('._orig_mod.' in k for k in sd):
      checkpoint['state_dict'] = {
        k.replace('._orig_mod.', '.'): v for k, v in sd.items()}
    if self.ema:
      checkpoint['ema'] = self.ema.state_dict()
    # Copied from:
    # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/tasks/seq.py
    # ['epoch_loop.batch_progress']['total']['completed']
    # is 1 iteration behind, so we're using the optimizer's progress.
    checkpoint['loops']['fit_loop'][
      'epoch_loop.batch_progress']['total'][
        'completed'] = checkpoint['loops']['fit_loop'][
          'epoch_loop.automatic_optimization.optim_progress'][
            'optimizer']['step']['total'][
              'completed'] * self.trainer.accumulate_grad_batches
    checkpoint['loops']['fit_loop'][
      'epoch_loop.batch_progress']['current'][
        'completed'] = checkpoint['loops']['fit_loop'][
          'epoch_loop.automatic_optimization.optim_progress'][
            'optimizer']['step']['current'][
              'completed'] * self.trainer.accumulate_grad_batches
    # _batches_that_stepped tracks the number of global steps,
    # not the number of local steps, so we don't multiply with
    # self.trainer.accumulate_grad_batches here.
    checkpoint['loops']['fit_loop'][
      'epoch_loop.state_dict'][
        '_batches_that_stepped'] = checkpoint['loops']['fit_loop'][
          'epoch_loop.automatic_optimization.optim_progress'][
            'optimizer']['step']['total']['completed']
    if 'sampler' not in checkpoint.keys():
      checkpoint['sampler'] = {}
    if hasattr(self.trainer.train_dataloader.sampler,
               'state_dict'):
      sampler_state_dict = self.trainer.\
        train_dataloader.sampler.state_dict()
      checkpoint['sampler'][
        'random_state'] = sampler_state_dict.get(
          'random_state', None)
    else:
      checkpoint['sampler']['random_state'] = None

  def on_fit_start(self):
    super().on_fit_start()
    flag = self.config.compile_backbone
    if not flag:
      return
    self.backbone = torch.compile(self.backbone, mode=default)

  def _warmup_dataset_cache(self):
    """Read the train dataset's Arrow files once so training reads them from the page cache.

    Same as `cat <cache_dir>/<dataset>.dat/*.arrow > /dev/null` at job start: on a cold
    network filesystem (e.g. GCP Filestore) the first epoch's random reads are otherwise slow.
    Local rank 0 reads (the page cache is shared per node); the other ranks wait.
    """
    files = sorted({f['filename']
                    for dl in self.trainer.fit_loop._combined_loader.flattened
                    for f in getattr(dl.dataset, 'cache_files', [])})
    if self.trainer.local_rank == 0:
      start, n_bytes, buf = time.time(), 0, bytearray(64 << 20)
      for path in files:
        with open(path, 'rb', buffering=0) as f:
          while n := f.readinto(buf):
            n_bytes += n
      LOGGER.info(f'Warmed {len(files)} dataset files ({n_bytes / 2**30:.2f} GiB) '
                  f'in {time.time() - start:.1f}s')
    self.trainer.strategy.barrier()

  def on_train_start(self):
    if getattr(self.config.loader, 'warmup_cache', False):
      self._warmup_dataset_cache()
    if self.ema:
      self.ema.move_shadow_params_to_device(self.device)
    # Adapted from:
    # https://github.com/Dao-AILab/flash-attention/blob/main/training/src/datamodules/language_modeling_hf.py
    distributed = (
      self.trainer._accelerator_connector.use_distributed_sampler
      and self.trainer._accelerator_connector.is_distributed)
    if distributed:
      sampler_cls = dataloader.FaultTolerantDistributedSampler
    else:
      sampler_cls = dataloader.RandomFaultTolerantSampler
    updated_dls = []
    for dl in self.trainer.fit_loop._combined_loader.flattened:
      if hasattr(dl.sampler, 'shuffle'):
        dl_sampler = sampler_cls(
          dl.dataset, shuffle=dl.sampler.shuffle)
      else:
        dl_sampler = sampler_cls(dl.dataset)
      if (distributed
          and self.fast_forward_epochs is not None
          and self.fast_forward_batches is not None):
        dl_sampler.load_state_dict({
          'epoch': self.fast_forward_epochs,
          'counter': (self.fast_forward_batches
                      * self.config.loader.batch_size)})
      updated_dls.append(
        torch.utils.data.DataLoader(
          dl.dataset,
          batch_size=self.config.loader.batch_size,
          num_workers=self.config.loader.num_workers,
          pin_memory=self.config.loader.pin_memory,
          sampler=dl_sampler,
          shuffle=False,
          persistent_workers=True))
    self.trainer.fit_loop._combined_loader.flattened = updated_dls

  def optimizer_step(self, *args, **kwargs):
    super().optimizer_step(*args, **kwargs)
    if self.ema:
      self.ema.update(self._get_parameters())

  def forward(self, *, x0=None, xt=None, sigma=None, context=None):
    if sigma is not None:
      sigma = self._process_sigma(sigma, context=context)
    with torch.amp.autocast('cuda', dtype=torch.float32):
      model_output = self.backbone(x0, xt, sigma, context)

    if (context is not None 
        and 'temperature' in context 
        and context.temperature != 1.0):
      model_output = model_output / context.temperature

    return self._process_model_output(
      model_output=model_output,
      xt=xt,
      sigma=sigma,
      context=context)

  def on_train_epoch_start(self):
    self.metrics.reset()
    assert self.metrics.train_nlls.nll.mean_value == 0
    assert self.metrics.train_nlls.nll.weight == 0

  def training_step(self, batch, batch_idx):
    current_accumulation_step = (
      batch_idx % self.trainer.accumulate_grad_batches)
    losses = self._loss(batch['input_ids'],
                        batch['attention_mask'],
                        current_accumulation_step=current_accumulation_step,
                        train_mode=True)
    self.metrics.update_train(losses.nlls, losses.prior_loss,
                              losses.num_tokens)
    self.log(name='trainer/loss',
             value=losses.loss.item(),
             on_step=True,
             on_epoch=False,
             sync_dist=True)
    return losses.loss

  def on_train_batch_end(self, outputs, batch, batch_idx):
    # With antithetic sampling each micro-batch / rank holds a
    # t-stratum, so pool all of them and log once per optimizer step.
    if (batch_idx + 1) % self.trainer.accumulate_grad_batches == 0:
      self.log(name='trainer/loss_std',
               value=self.metrics.train_loss_std.compute(),
               on_step=True,
               on_epoch=False)
      self.metrics.train_loss_std.reset()

  def on_train_epoch_end(self):
    for k, v in self.metrics.valid_nlls.items():
      self.log(name=k, value=v.compute(), on_step=False,
               on_epoch=True, sync_dist=True)

  def on_validation_epoch_start(self):
    self.metrics.reset()
    self._eval_mode()
    assert self.metrics.valid_nlls.nll.mean_value == 0
    assert self.metrics.valid_nlls.nll.weight == 0

  def validation_step(self, batch, batch_idx):
    del batch_idx
    losses = self._loss(batch['input_ids'],
                        batch['attention_mask'])
    self.metrics.update_valid(losses.nlls, losses.prior_loss,
                              losses.num_tokens)
    return losses.loss

  def on_validation_epoch_end(self):
    for k, v in self.metrics.valid_nlls.items():
      self.log(name=k,  value=v.compute(), on_step=False,
               on_epoch=True, sync_dist=True)
    self.log(name='val/loss_std',
             value=self.metrics.valid_loss_std.compute(),
             on_step=False, on_epoch=True, sync_dist=True)
    if ((self.config.eval.compute_perplexity_on_sanity
         or not self.trainer.sanity_checking)
         and self.config.eval.generate_samples):
      samples, text_samples = None, None
      for _ in range(
        self.config.sampler.num_sample_batches):
        samples, _ = self.generate_samples(
          num_samples=self.config.loader.eval_batch_size)
        
        self.metrics.record_entropy(samples)
        # Decode the samples to be re-tokenized by eval model
        text_samples = self.tokenizer.batch_decode(samples)
        if self.config.eval.compute_generative_perplexity:
          self.metrics.record_generative_perplexity(
            text_samples, self.num_tokens, self.device)
      if text_samples is not None:
        if self.trainer.global_rank == 0 and hasattr(
          self.trainer.logger, 'log_table'):
          # Log the last generated samples
          text_samples = text_samples[
            : self.config.sampler.num_sample_log]
          self.trainer.logger.log_table(
            key=f'samples@global_step{self.global_step}',
            columns=['Generated Samples'],
            data=[[s] for s in text_samples])
        if self.config.eval.compute_generative_perplexity:
          self.log('val/gen_ppl',
                   self.metrics.gen_ppl.compute(),
                   on_epoch=True,
                   on_step=False,
                   sync_dist=True)
          self.log('val/sample_entropy',
                   self.metrics.sample_entropy.compute(),
                   on_epoch=True,
                   on_step=False,
                   sync_dist=True)
    self._train_mode()

  def configure_optimizers(self):
    # the 2D weights inside the transformer blocks: Muon's set, and AdamW's weight-decay set (the embeddings, the
    # input and output layers, the time embedding, norms, biases and the noise schedule are not decayed)
    hidden = {id(p) for n, p in self.backbone.named_parameters()
              if p.ndim == 2 and re.search(r'(^|\.)blocks\.\d+\.', n)}
    if self.config.optim.name == 'muon':
      # Muon on the hidden matrices; AdamW on the rest
      params = list(self._get_parameters())
      optimizer = MuonAdamW(
        [p for p in params if id(p) in hidden],
        [p for p in params if id(p) not in hidden],
        lr=self.config.optim.lr,
        betas=(self.config.optim.beta1,
               self.config.optim.beta2),
        eps=self.config.optim.eps,
        weight_decay=self.config.optim.weight_decay,
        momentum=self.config.optim.get('muon_momentum', 0.95))
      LOGGER.info(f'Muon on {len(optimizer.param_groups[0]["params"])} matrices, '
                  f'AdamW on {len(optimizer.param_groups[1]["params"])} other tensors')
    elif self.config.optim.name == 'adamw':
      optimizer = torch.optim.AdamW(
      self._param_groups(),
      lr=self.config.optim.lr,
      betas=(self.config.optim.beta1,
             self.config.optim.beta2),
      eps=self.config.optim.eps,
      weight_decay=self.config.optim.weight_decay)
    else:
      raise ValueError(f"{self.config.optim} is not supported.")

    scheduler = hydra.utils.instantiate(
      self.config.lr_scheduler, optimizer=optimizer)
    scheduler_dict = {'scheduler': scheduler,
                      'interval': 'step',
                      'monitor': 'val/loss',
                      'name': 'trainer/lr'}
    return [optimizer], [scheduler_dict]

  @torch.no_grad()
  def generate_samples(self, num_samples, num_steps=None,
                       eps=1e-5, prefix_tokens=None,
                       prefix_lengths=None):
    """Generate samples from the model."""
    return samplers.run_sampler(
      self.sampler, self, num_samples,
      num_steps=num_steps, eps=eps, prefix_tokens=prefix_tokens,
      prefix_lengths=prefix_lengths)

  def restore_model_and_sample(self, num_steps, eps=1e-5):
    """Generate samples from the model."""
    # Lightning auto-casting is not working in this method for some reason
    self._eval_mode()
    samples, metadata = self.generate_samples(
      num_samples=self.config.loader.eval_batch_size,
      num_steps=num_steps,
      eps=eps)
    self._train_mode()
    return samples, metadata

  def _loss(self, x0, valid_tokens,
            context=None,
            current_accumulation_step=None,
            train_mode=False):
    (input_tokens, output_tokens,
     valid_tokens) = self._process_model_input(
       x0, valid_tokens)
    if context is None:
      context = TrainingContext()
    if train_mode and self.self_correction_training:
      context.bridge_target, context.self_correction_rows = self._self_correction_target(
        input_tokens, valid_tokens)
      self.log('trainer/self_correction_gamma', context.self_correction_rows.float().mean(),
               on_step=True, on_epoch=False)
    loss, t = self.nll(input_tokens, output_tokens,
                        context,
                        current_accumulation_step, train_mode,
                        valid_tokens=valid_tokens)
    assert loss.ndim == 2
    
    masked_loss = loss * valid_tokens  # (B, L)
    per_sample_loss_sum = masked_loss.sum(-1)  # (B,)
    per_sample_num_tokens = valid_tokens.sum(-1)  # (B,)

    per_sample_loss = (per_sample_loss_sum
      / per_sample_num_tokens.clamp(min=1))  # (B,)
    total_loss_sum = per_sample_loss_sum.sum()  # scalar
    total_num_tokens = per_sample_num_tokens.sum()  # scalar
    mean_token_loss = (total_loss_sum
      / total_num_tokens.clamp(min=1)) # scalar

    loss_std = (self.metrics.train_loss_std if train_mode
                else self.metrics.valid_loss_std)
    loss_std.update(per_sample_loss.detach())

    if (train_mode and t is not None
        and self.config.noise.adaptive):
      t_all = self.all_gather(t.detach()).reshape(-1)
      loss_all = self.all_gather(
        per_sample_loss.detach()).reshape(-1)
      if (context.self_correction_rows is not None
          and not self.config.training.self_correction_fit_schedule):
        # Only the data rows: a self-correction row's loss also
        # depends on its state, and at tau < 1 their time range would
        # put a jump into the fitted profile.
        data = self.all_gather(
          context.self_correction_rows.to(t.dtype)).reshape(-1) == 0
        t_all, loss_all = t_all[data], loss_all[data]
      self.noise.record_time_loss_pair(
        t_all, loss_all, self.global_step)

    return Loss(loss=mean_token_loss,
                nlls=total_loss_sum,
                prior_loss=0.0,
                num_tokens=total_num_tokens)


class Diffusion(TrainerBase):
  def _validate_configuration(self):
    super()._validate_configuration()
    assert self.config.sampler.noise_removal in {
      'none', 'ancestral', 'greedy'}
    if self.config.sampler.noise_removal == 'greedy':
      assert self.config.sampler.predictor != 'analytic'
      assert self.parameterization in {'mean', 'subs'}

  def _process_model_input(self, x0, valid_tokens):
    return x0, None, valid_tokens

  def _process_sigma(self, sigma, context=None):
    del context
    if sigma.ndim == 1:
      sigma = sigma.unsqueeze(-1)
    assert sigma.ndim == 2
    sigma = sigma.mean(-1).squeeze()
    if sigma.ndim == 0:
      sigma = sigma.unsqueeze(0)
    if not self.time_conditioning:
      sigma = torch.zeros_like(sigma)
    assert sigma.ndim == 1, sigma.shape
    return sigma

  def _sample_t(self, n, accum_step):
    if accum_step is not None:
      # During training
      batch_dim = n
      n = self.config.loader.global_batch_size
    _eps_t = torch.rand(n, device=self.device)
    if self.antithetic_sampling:
      offset = torch.arange(n, device=self.device) / n
      _eps_t = (_eps_t / n + offset) % 1
    t = (1 - self.sampling_eps) * _eps_t + self.sampling_eps
    if accum_step is not None:
      t = t.chunk(self.trainer.num_nodes)[self.trainer.node_rank]
      t = t.chunk(self.trainer.num_devices)[self.trainer.local_rank]
      t = t.chunk(self.trainer.accumulate_grad_batches)[
        accum_step]
      # corner case for the last datapoint
      t = t[:batch_dim]
    if self.T > 0:
      t = (t * self.T).to(torch.int)
      t = t / self.T
      # t \in {1/T, 2/T, ..., 1}
      t += (1 / self.T)
    return t

  def _sigma_from_alphat(self, alpha_t):
    return -torch.log(alpha_t)

  def nll_per_token(self, model_output, xt, x0, alpha_t,
                    dalpha_t, low_var=False, context=None,
                    train_mode=False):
    raise NotImplementedError

  def _use_pure_noise(self, train_mode, context=None):
    del train_mode, context
    return False

  def _sampler_start(self, x0, valid_tokens):
    """Pure noise at the noisiest trained time (t = 1, or sampling_eps when
    alpha_t = 1 is the noisy end), the prompt pinned: where the sampler
    starts."""
    invert = getattr(self, 'invert_time_convention', False)
    t = torch.full((len(x0),), self.sampling_eps if invert else 1.0,
                   device=x0.device)
    _, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    xt = self.q_xt(x0, alpha_t, use_pure_noise=True, valid_tokens=valid_tokens)
    return dict(xt=xt, sigma=self._sigma_from_alphat(alpha_t),
                context=TrainingContext(alpha_t=alpha_t))

  def _self_correction_start(self, x0, valid_tokens):
    """forward()'s inputs at the state the self-correction target is predicted
    from: the sampler's start, or with training.self_correction_origin_t = s
    < 1 the data bridge at noise time s, so the target depends on the data."""
    s = self.config.training.self_correction_origin_t
    if s >= 1:
      return self._sampler_start(x0, valid_tokens)
    invert = getattr(self, 'invert_time_convention', False)
    t = torch.full((len(x0),), 1 - s if invert else s, device=x0.device)
    _, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    xt = self.q_xt(x0, alpha_t, use_pure_noise=False, valid_tokens=valid_tokens)
    return dict(xt=xt, sigma=self._sigma_from_alphat(alpha_t),
                context=TrainingContext(alpha_t=alpha_t))

  def _self_correction_times(self, t, context):
    """Schedule sampling: the self-correction rows only at times up to
    training.self_correction_tau (0 = noise, 1 = data), their t rescaled into
    that range; the other rows keep theirs."""
    tau = self.config.training.self_correction_tau
    rows = getattr(context, 'self_correction_rows', None)
    if rows is None or tau >= 1:
      return t
    invert = getattr(self, 'invert_time_convention', False)
    u = tau * (t if invert else 1 - t)  # 0 = noise, 1 = data
    return torch.where(rows, u if invert else 1 - u, t)

  def nll(self, x0, output_tokens, context,
          current_accumulation_step=None, train_mode=False,
          valid_tokens=None):
    del output_tokens
    t = self._sample_t(x0.shape[0],
                       current_accumulation_step)
    assert t.shape[0] == x0.shape[0]
    t = self._self_correction_times(t, context)
    use_pure_noise = self._use_pure_noise(
      train_mode=train_mode, context=context)
    if use_pure_noise:
      t = torch.ones_like(t)

    dalpha_t, alpha_t = self.noise(t)
    alpha_t = alpha_t.unsqueeze(-1)
    dalpha_t = dalpha_t.unsqueeze(-1)
    assert alpha_t.ndim == 2
    assert dalpha_t.ndim == 2
    sigma = self._sigma_from_alphat(alpha_t)

    xt = self.q_xt(x0, alpha_t, use_pure_noise=use_pure_noise,
                   valid_tokens=valid_tokens, target=context.bridge_target)
    log_x_theta = self.forward(
      x0=x0, xt=xt, sigma=sigma, context=context)
    utils.print_nans(log_x_theta, 'model_output')
    loss = self.nll_per_token(
      log_x_theta=log_x_theta,
      xt=xt,
      x0=x0,
      alpha_t=alpha_t,
      dalpha_t=dalpha_t,
      low_var=train_mode and self.loss_type == 'low_var',
      context=context,
      train_mode=train_mode)
    return loss, t


class AbsorbingState(Diffusion):
  def __init__(self, config, tokenizer):
    # NOTE: Ideally, we should do
    # vocab_size = len(tokenizer), so that we account
    # for the special tokens added in dataloader.py.
    # But we use tokenizer.vocab_size so as to be
    # consistent with the prior checkpoints.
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

  def _validate_configuration(self):
    super()._validate_configuration()
    #if self.parameterization in {'score', 'mean'}:
    #  assert self.time_conditioning
    assert not (self.parameterization == 'mean'
                and self.T == 0)
    if self.T > 0:
      assert self.parameterization in {'mean', 'subs'}

  def q_xt(self, x, alpha_t, use_pure_noise,
           valid_tokens=None, target=None):
    """Computes the noisy sample xt.

    Args:
      x: int torch.Tensor with shape (batch_size,
          diffusion_model_input_length), input.
      alpha_t: float torch.Tensor with shape (batch_size, 1).
      valid_tokens: optional bool/int torch.Tensor with shape
          (batch_size, diffusion_model_input_length). If provided,
          only positions where valid_tokens == 1 are noised;
          prompt positions (valid_tokens == 0) stay clean.
      target: Diffusion.nll passes the self-correction target; the
          absorbing bridge has none.
    """
    assert target is None
    if use_pure_noise:
      xt = torch.full_like(x, self.mask_index)
    else:
      move_indices = torch.rand(
        * x.shape, device=x.device) < 1 - alpha_t
      xt = torch.where(move_indices, self.mask_index, x)
    if valid_tokens is not None:
      xt = torch.where(valid_tokens.bool(), xt, x)
    return xt

  def prior_sample(self, *batch_dims):
    return self.mask_index * torch.ones(
      * batch_dims, dtype=torch.int64, device=self.device)


class UniformState(Diffusion):
  def __init__(self, config, tokenizer):
    super().__init__(config, tokenizer)
    self.save_hyperparameters()

  def _validate_configuration(self):
    super()._validate_configuration()
    # assert self.time_conditioning
    assert self.parameterization == 'mean'
    if self.config.algo.name != 'distillation':
      assert self.T == 0

  def q_xt(self, x, alpha_t, use_pure_noise,
           valid_tokens=None, target=None):
    """Computes the noisy sample xt.

    Args:
      x: int torch.Tensor with shape (batch_size,
          diffusion_model_input_length), input.
      alpha_t: float torch.Tensor with shape
        (batch_size, 1).
      valid_tokens: optional bool/int torch.Tensor with shape
          (batch_size, diffusion_model_input_length). If provided,
          only positions where valid_tokens == 1 are noised;
          prompt positions (valid_tokens == 0) stay clean.
      target: optional int torch.Tensor shaped like x: what the noised
          positions run toward instead of x (self-correction).
    """
    uniform_tensor = torch.randint(
      0, self.vocab_size, x.shape, device=x.device)
    if use_pure_noise:
      xt = uniform_tensor
    else:
      move_indices = torch.rand(
        *x.shape, device=x.device) < 1 - alpha_t
      xt = torch.where(move_indices, uniform_tensor,
                       x if target is None else target)
    if valid_tokens is not None:
      xt = torch.where(valid_tokens.bool(), xt, x)
    return xt

  def prior_sample(self, *batch_dims):
    return torch.randint(
      0, self.vocab_size, batch_dims, dtype=torch.int64,
      device=self.device)
