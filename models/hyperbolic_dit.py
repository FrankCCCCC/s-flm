import math

import huggingface_hub
import omegaconf
import torch
import torch.nn as nn
import torch.nn.functional as F

import utils
from numeric.geo_bridge import Coordinate, GeoUtils
from random_features.feature_factory import RandomFeatureFactory
from .dit import (
  DDiTBlock,
  DDiTFinalLayer,
  TimestepEmbedder,
  Rotary,
)

class HyperbolicDiT(nn.Module, huggingface_hub.PyTorchModelHubMixin):
  def __init__(self, config, vocab_size: int):
    super().__init__()
    if isinstance(config, dict):
      config = omegaconf.OmegaConf.create(config)
    self.config = config
    self.vocab_size = vocab_size
    self.adaLN = config.algo.adaLN
    dim = config.model.hidden_size
    cond_dim = config.model.cond_dim
    # Manifold (embedding) dimension. Defaults to the hidden width, in which
    # case the state is consumed as-is; a narrower embed_dim (an HBFM product
    # manifold smaller than the DiT) is lifted into the residual stream by
    # `in_proj`.
    embed_dim = config.model.get('embed_dim', None) or dim
    self.embed_dim = embed_dim
    self.init_mode = config.model.init
    self.eps = config.model.eps
    self.init_std = config.model.get('init_std', None)

    # Embedding param name kept as `sphere_embed` for checkpoint / sampler
    # compatibility (see ARCH §6); the class is renamed, the param is not.
    self.sphere_embed = nn.Embedding(vocab_size, embed_dim)
    if self.init_mode == 'random':
      nn.init.normal_(self.sphere_embed.weight, std=0.02)
    elif self.init_mode == 'ngpt':
      nn.init.normal_(self.sphere_embed.weight, std=1.0 / math.sqrt(embed_dim))
    elif self.init_mode == 'hyperbolic':
      # std=0.3 -> ‖e_v‖≈0.3·√d≈6.8 at d=512: under rho_max=12 with headroom,
      # same order as E[rho_prior]≈11.3 so clean/noisy radii match at t≈0.
      nn.init.normal_(self.sphere_embed.weight, std=0.3)
    elif self.init_mode == 'unit_var':
      nn.init.normal_(self.sphere_embed.weight, std=1.0)
    elif self.init_mode == 'custom':
      if self.init_std is None:
        raise ValueError(f"init_std is required if init_mode = custom")
      nn.init.normal_(self.sphere_embed.weight, std=float(self.init_std))
    elif self.init_mode == 'pretrained':
      nn.init.zeros_(self.sphere_embed.weight)
    else:
      raise ValueError(self.init_mode)

    # Pretrained HF word embedding, PCA-reduced to embed_dim; overrides the
    # init above on the first V_pretrained rows (extra rows, e.g. a mask
    # token, keep their init).
    pretrained_embed = config.model.get('pretrained_embed', None)
    if pretrained_embed is not None:
      weight = utils.load_pretrained_word_embedding(
        pretrained_embed, low_rank=embed_dim,
        tokenizer_name=config.data.tokenizer_name_or_path)
      if weight.shape[0] > vocab_size:
        raise ValueError(
          f'pretrained vocab {weight.shape[0]} > model vocab {vocab_size}')
      with torch.no_grad():
        self.sphere_embed.weight[:weight.shape[0]].copy_(weight)
    self.sphere_embed.weight.requires_grad_(
      bool(config.model.get('embed_trainable', True)))

    # Input map of the state, `random_feature_type`: `sphere` is the
    # hyperbolic-harmonic basis, which the trunk then consumes instead of the
    # Poincaré coordinates; null keeps the coordinates.
    random_feature_type = config.model.get('random_feature_type', None)
    sphere_degree = config.model.get('sphere_degree', None)
    sphere_mc_samples = config.model.get('sphere_mc_samples', None)
    if sphere_mc_samples is not None and random_feature_type is None:
      raise ValueError('model.sphere_mc_samples needs the sphere map (model.random_feature_type).')
    self.random_feature = None
    if random_feature_type is not None:
      self.prod_factors = GeoUtils.resolve_prod_factors(
        config.algo.prod_factor_dim, config.algo.prod_factor_gaussian_curvature,
        embed_dim)
      self.random_feature = RandomFeatureFactory.create_random_features(
        random_feature_type,
        degree=sphere_degree,
        radial_scales=list(config.model.get('sphere_radial_scales', [1, 2, 4, 8, 16, 32])),
        num_factors=len(self.prod_factors[0]),
        harmonic_mc_samples=sphere_mc_samples,
        harmonic_radial_type=config.model.get('sphere_radial_type', 'exp_decay'))
      in_dim = self.random_feature.num_features
    else:
      in_dim = embed_dim
    self.in_proj = nn.Linear(in_dim, dim) if in_dim != dim else None

    self.self_conditioning = getattr(
      config.algo, 'self_conditioning', False)
    if self.self_conditioning:
      assert self.in_proj is None, (
        'self-conditioning assumes the embedding lives in the hidden space')
      self.W_in = nn.Linear(dim, dim, bias=False)
      self.W_sc = nn.Linear(dim, dim, bias=False)
      self.W_in.weight.data.zero_()
      self.W_sc.weight.data.zero_()

    if self.adaLN:
      self.sigma_map = TimestepEmbedder(cond_dim)

    self.rotary_emb = Rotary(dim // config.model.n_heads)

    self.blocks = nn.ModuleList([
      DDiTBlock(
        dim=dim,
        n_heads=config.model.n_heads,
        cond_dim=cond_dim,
        adaLN=self.adaLN,
        dropout=config.model.dropout)
      for _ in range(config.model.n_blocks)
    ])
    self.out_temperature_scaling = config.model.learn_temperature_scaling
    if self.out_temperature_scaling:
      out_channels = vocab_size + 1
    else:
      out_channels = vocab_size
    self.output_layer = DDiTFinalLayer(
      hidden_size=dim,
      out_channels=out_channels,
      cond_dim=cond_dim,
      adaLN=self.adaLN)
    # HBFM adaptive curvature: a second readout of the trunk, one curvature
    # per position (`curvature`). Zero-init like the logits, so training
    # starts at the base curvature; read at t = 0 only, so not conditioned.
    if config.algo.get('curvature_bound', 1.0) > 1:
      self.curvature_layer = DDiTFinalLayer(
        hidden_size=dim, out_channels=1, cond_dim=cond_dim, adaLN=False)

    # Required by TrainerBase.ctx_cached_len property.
    self.ctx_cached_len = 0

    if config.model.pretrained_ckpt_path is not None:
      self.load_pretrained_from(config.model.pretrained_ckpt_path)

  def load_pretrained_from(self, ckpt_path: str) -> None:
    """Adapt an AR / DUO Lightning checkpoint into this backbone on the fly.

    The source state_dict lives under keys like `backbone.<param>`; we strip
    that prefix so it maps directly onto SphereDiT, and rename the AR / DUO
    embedding parameter to the sphere-embedding name:

        backbone.vocab_embed.embedding  ->  sphere_embed.weight

    DDiTBlock / DDiTBlockCausal / DDiTFinalLayer share parameter names and
    shapes, so block and output-layer weights transfer cleanly. Target-only
    params (e.g. sigma_map and adaLN_modulation when the source is AR) keep
    their fresh-init values. Source-only params (DUO teachers, etc.) and
    shape-mismatched entries are dropped.

    When the source had no adaLN (AR: `algo.adaLN=False`), the target's
    fresh-init block adaLN (zero weight, zero bias) makes gate_msa=gate_mlp=0,
    which silences the attention/MLP outputs at step 0. We patch the bias so
    the modulation starts as an identity: shift=0, scale=0, gate=1 per block
    — matching the non-adaLN forward `x_skip + attn_out(norm1(x))`.
    """
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    src_sd = (ckpt['state_dict']
              if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt)

    # Pull source metadata to decide on adaLN identity-init.
    src_hp = ckpt.get('hyper_parameters', {}) if isinstance(ckpt, dict) else {}
    src_cfg = src_hp.get('config', {}) or {}
    src_algo = src_cfg.get('algo', {}) or {}
    src_algo_name = src_algo.get('name', '<unknown>')
    src_had_adaLN = bool(src_algo.get('adaLN', True))

    own_sd = self.state_dict()
    loaded, sliced, skipped = 0, [], 0
    for k, v in src_sd.items():
      if k.startswith('teacher') or not k.startswith('backbone.'):
        continue
      k = k[len('backbone.'):]
      if k == 'vocab_embed.embedding':
        k = 'sphere_embed.weight'
      if k not in own_sd:
        continue
      tgt = own_sd[k]
      if tgt.shape == v.shape:
        own_sd[k] = v
        loaded += 1
      elif (tgt.ndim == v.ndim and v.ndim >= 1
            and tgt.shape[1:] == v.shape[1:]):
        # Dim-0 mismatch only (e.g., AR trains with an extra mask_index
        # row appended; SFM has no mask). Copy the overlapping prefix;
        # the remainder keeps its fresh init.
        n = min(tgt.shape[0], v.shape[0])
        new_tgt = tgt.clone()
        new_tgt[:n] = v[:n]
        own_sd[k] = new_tgt
        sliced.append((k, tuple(v.shape), tuple(tgt.shape)))
        loaded += 1
      else:
        skipped += 1

    # If the source has no adaLN (AR), patch block adaLN biases so the
    # modulation is an identity at step 0: shift=0, scale=0, gate=1. The
    # DDiTFinalLayer's 2-way chunk (shift, scale) is already an identity
    # from fresh init — no patch needed there.
    adaLN_identity_patched = 0
    if self.adaLN and not src_had_adaLN:
      dim = self.config.model.hidden_size
      for i, block in enumerate(self.blocks):
        if not block.adaLN:
          continue
        k = f'blocks.{i}.adaLN_modulation.bias'
        if k not in own_sd:
          continue
        b = own_sd[k].clone()
        b.zero_()
        b[2 * dim: 3 * dim] = 1.0
        b[5 * dim: 6 * dim] = 1.0
        own_sd[k] = b
        adaLN_identity_patched += 1

    self.load_state_dict(own_sd, strict=True)
    fresh = len(own_sd) - loaded
    print(
      f'[HyperbolicDiT.load_pretrained_from] {ckpt_path}\n'
      f'  source   : algo.name={src_algo_name!r}  adaLN={src_had_adaLN}\n'
      f'  loaded   : {loaded}/{len(own_sd)}\n'
      f'  fresh    : {fresh}\n'
      f'  skipped  : {skipped} (not in target or shape mismatch)')
    for k, s_shape, t_shape in sliced:
      print(f'  sliced   : {k}  src{s_shape} -> tgt{t_shape}')
    if adaLN_identity_patched:
      print(f'  adaLN    : {adaLN_identity_patched} blocks patched to '
            f'identity (shift=0, scale=0, gate=1)')

  def init_sphere_embed_from_pretrained(self, pretrained_weight):
    if pretrained_weight.shape != (self.vocab_size, self.embed_dim):
      raise ValueError(
        f'Expected pretrained_weight shape ({self.vocab_size}, '
        f'{self.embed_dim}), got {tuple(pretrained_weight.shape)}')
    with torch.no_grad():
      self.sphere_embed.weight.copy_(pretrained_weight.float())

  def get_hyperbolic_polar_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
    emb = self.sphere_embed(token_ids)  # [B, L, d]
    rhos = emb.norm(p=2, dim=-1, keepdim=True)
    thetas = utils.sphere_normalize(emb)
    return rhos, thetas

  def reset_kv_cache(self):
    self.ctx_cached_len = 0

  def hidden(self, xt: torch.Tensor, sigma: torch.Tensor, context=None, input_coord: str=Coordinate.CARTESIAN):
    """The trunk: state -> ([B, L, hidden] features, conditioning) of the
    output layers."""
    # [B, L, embed_dim], a Poincaré-ball point consumed as-is (or through its
    # harmonic features); the HBFM bridge state arrives in float64, the trunk
    # runs at the parameters' precision.
    if self.random_feature is not None:
        x = self.random_feature(xt, input_coord, *self.prod_factors)
    else:
      x = xt
    x = x.to(self.sphere_embed.weight.dtype)
    if self.in_proj is not None:
      x = self.in_proj(x)
    lf = context if hasattr(context, 'z_sc') else None

    if self.self_conditioning and lf is not None:
      z_sc = lf.z_sc if lf.z_sc is not None else torch.zeros_like(x)
      x = x + self.W_in(x) + self.W_sc(z_sc)

    if self.adaLN:
      t_cond = F.silu(self.sigma_map(sigma))
    else:
      t_cond = None

    rotary_cos_sin = self.rotary_emb(x)

    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
      for block in self.blocks:
        x = block(x, rotary_cos_sin, c=t_cond)
    return x, t_cond

  def forward(self, x0, xt: torch.Tensor, sigma: torch.Tensor,
              context=None) -> torch.Tensor:
    del x0
    x, t_cond = self.hidden(xt, sigma, context)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
      x = self.output_layer(x, c=t_cond)
      if self.out_temperature_scaling:
        pre_temperature = x[:, :, [-1]]
        x = x[:, :, :-1]
        t = 1 + self.eps + torch.tanh(pre_temperature) * (1 - self.eps) 
        x = x / t
    return x

  def curvature(self, xt: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """HBFM adaptive curvature: one raw curvature per position, [B, L]. The
    trunk is not trained through it: the curvature's gradient is the variance
    of the loss, not the loss (`algo.HyperbolicBoundaryFM.nll`). The trunk is
    read without dropout, so training runs the clock the sampler reads."""
    training = self.training
    self.eval()
    with torch.no_grad():
      x, _ = self.hidden(xt, sigma)
    self.train(training)
    # The no-grad pass cached detached autocast copies of the trunk's weights;
    # drop them, or the loss forward that follows would reuse them and train
    # nothing.
    torch.clear_autocast_cache()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
      return self.curvature_layer(x, c=None)[..., 0]
