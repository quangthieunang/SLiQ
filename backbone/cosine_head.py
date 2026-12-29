"""Cosine classifier: ``logits = scale * cos(feature, class weight)`` (``use_cosine_head``)."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from backbone.amp_utils import fp32_region

MIN_SCALE = 1.0
_EPS = 1e-8


@fp32_region  # eps=1e-8 underflows to 0 in fp16
def cosine_logits(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    f_norm = F.normalize(x, p=2, dim=-1, eps=_EPS)
    w_norm = F.normalize(weight, p=2, dim=-1, eps=_EPS)
    return scale.clamp(min=MIN_SCALE) * F.linear(f_norm, w_norm)


class CosineHead(nn.Module):
    """Drop-in for the ``nn.Linear`` classifier: returns a logits tensor, has no bias.

    ``init_weight`` starts from given class weights instead of drawing new ones.
    """

    def __init__(self, in_features: int, out_features: int, init_scale: float = 20.0,
                 init_weight: torch.Tensor | None = None):
        super().__init__()
        if float(init_scale) < MIN_SCALE:
            # below the clamp the scale would never receive a gradient
            raise ValueError(f"cosine_head_scale must be >= {MIN_SCALE}, got {init_scale}")
        self.in_features = in_features
        self.out_features = out_features
        if init_weight is None:
            init_weight = nn.Linear(in_features, out_features, bias=False).weight
        if tuple(init_weight.shape) != (out_features, in_features):
            raise ValueError(f"init_weight must have shape {(out_features, in_features)}, "
                             f"got {tuple(init_weight.shape)}")
        self.weight = nn.Parameter(init_weight.detach().clone())
        self.scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return cosine_logits(x, self.weight, self.scale)

    def expanded(self, out_features: int) -> "CosineHead":
        """A larger head that keeps the learned rows and the learned scale."""
        if out_features < self.out_features:
            raise ValueError(f"cannot shrink the head from {self.out_features} to {out_features}")
        new = CosineHead(self.in_features, out_features).to(self.weight)
        with torch.no_grad():
            new.weight[:self.out_features].copy_(self.weight)
            new.scale.copy_(self.scale)
        return new

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"
