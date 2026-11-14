import torch

from ._muon import Muon


class MuonAdamW(torch.optim.Optimizer):
  """torch's Muon (optims/_muon.py = torch.optim.Muon of torch >= 2.9) on the hidden 2D weights and
  torch.optim.AdamW on the rest, stepped as one optimizer so Lightning's single-optimizer loop and one LR
  schedule drive both. adjust_lr_fn='match_rms_adamw' scales Muon's update by 0.2 sqrt(max(fan_out, fan_in)),
  which matches AdamW's update RMS, so AdamW's LR and weight decay carry over (Liu et al. 2025, "Muon is
  Scalable for LLM Training"). Weight decay: the hidden matrices only."""

  def __init__(self, muon_params, adamw_params, lr, betas, eps, weight_decay, momentum=0.95):
    self.muon = Muon(muon_params, lr=lr, weight_decay=weight_decay, momentum=momentum,
                     adjust_lr_fn='match_rms_adamw')
    self.adamw = torch.optim.AdamW(adamw_params, lr=lr, betas=betas, eps=eps, weight_decay=0.)
    super().__init__(self.muon.param_groups + self.adamw.param_groups, {})
    self._share()

  def _share(self):
    # the inner optimizers use this optimizer's group dicts and state, so the LR schedule and checkpoints reach both
    n = len(self.muon.param_groups)
    self.muon.param_groups, self.adamw.param_groups = self.param_groups[:n], self.param_groups[n:]
    self.muon.state = self.adamw.state = self.state

  def load_state_dict(self, state_dict):
    super().load_state_dict(state_dict)   # replaces self.param_groups and self.state
    self._share()

  @torch.no_grad()
  def step(self, closure=None):
    loss = None
    if closure is not None:
      with torch.enable_grad():
        loss = closure()
    self.muon.step()
    self.adamw.step()
    return loss
