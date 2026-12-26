"""INT8 inference with per-channel scales, expanded one layer at a time."""
import torch
from torch import nn
from torch.nn import functional as F


def quantize(weight):
    """Keep a separate FP32 scale for each output channel or embedding row."""
    if weight.is_meta:
        return torch.empty_like(weight, dtype=torch.int8), weight.new_empty((weight.shape[0],) + (1,) * (weight.ndim - 1))
    if weight.ndim < 2 or not torch.isfinite(weight).all():
        raise ValueError("expected finite weight rows")
    peak = weight.abs().amax(dim=tuple(range(1, weight.ndim)), keepdim=True)
    scale = torch.where(peak > 0, peak / 127, torch.ones_like(peak))
    values = (weight / scale).round().clamp(-127, 127).to(torch.int8)
    return values, scale


class Packed(nn.Module):
    """Only the active layer expands its weights for the original float CPU kernel."""

    def __init__(self, layer):
        super().__init__()
        values, scale = quantize(layer.weight.detach())
        self.register_buffer("values", values)
        self.register_buffer("scale", scale)
        bias = getattr(layer, "bias", None)
        self.register_buffer("bias", None if bias is None else bias.detach())
        self.kind = type(layer)
        if self.kind is nn.Conv1d:
            if layer.padding_mode != "zeros":
                raise ValueError("unsupported padding mode")
            self.args = layer.stride, layer.padding, layer.dilation, layer.groups
        elif self.kind is nn.Embedding:
            if layer.max_norm is not None:
                raise ValueError("unsupported embedding normalization")
        elif self.kind is not nn.Linear:
            raise ValueError("unsupported layer")

    def forward(self, x):
        if self.kind is nn.Embedding:
            return F.embedding(x, self.values) * F.embedding(x, self.scale)
        weight = self.values * self.scale
        if self.kind is nn.Linear:
            return F.linear(x, weight, self.bias)
        return F.conv1d(x, weight, self.bias, *self.args)


def pack(model):
    for name, layer in list(model.named_children()):
        if type(layer) in (nn.Linear, nn.Conv1d, nn.Embedding):
            setattr(model, name, Packed(layer))
        else:
            pack(layer)
    return model.eval().requires_grad_(False)
