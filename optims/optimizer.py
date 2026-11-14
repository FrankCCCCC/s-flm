"""What optims/_muon.py (torch v2.15.0 torch/optim/_muon.py, unmodified) imports from its sibling optimizer.py, for
the env's torch 2.7: torch's own helpers, plus _to_scalar and _functional_api_doc copied from torch v2.15.0
torch/optim/optimizer.py (torch 2.7 lacks them). With torch >= 2.9, use torch.optim.Muon and drop optims/."""
import torch
from torch.optim.optimizer import _disable_dynamo_if_unsupported, _params_doc, Optimizer, ParamsT  # noqa: F401


def _to_scalar(x: torch.Tensor | float) -> torch.Tensor | float:
    r"""This function converts a hyperparameter to a 0-dimension (scalar) tensor
    if it is a nonzero-dimensions 1-element tensor. If it is not a tensor, it is
    kept as is.

    Args:
        x (float or Tensor): A hyperparameter of the optimizer.
            If it is Tensor, it is needed to be 1-element.

    Returns:
        float or Tensor:
            a scalar tensor if x is Tensor otherwise Python scalar (float) value.
    """
    if isinstance(x, torch.Tensor) and x.dim() != 0:
        return x.squeeze()
    else:
        return x


_functional_api_doc = r"""Functional API that performs {optimizer} algorithm computation.

This function updates the provided parameters and optimizer state in place.
The caller must initialize and retain optimizer state. Unless intentionally
constructing a differentiable update with a supported ``differentiable=True``
argument, call this function under :class:`torch.no_grad`.
See :ref:`functional-optimizer-api` for the common functional optimizer
contract and examples, and :class:`~torch.optim.{optimizer}` for algorithm
details."""
