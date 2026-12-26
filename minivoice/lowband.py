"""Learn the lower part of the spectrum from phones, duration, pitch and voicing."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .network import RATE, ALPHABET, Block, expand
from .signal import BINS, FFT

# Match the listening comparison exactly, including its smooth transition.
SIZE = math.ceil(3250 * FFT / RATE)


def combine(upper, lower):
    if (upper.ndim != 2 or upper.shape[-1] != BINS or lower.shape != (len(upper), SIZE)
            or not torch.isfinite(lower).all()):
        raise ValueError("expected finite, aligned low frequencies")
    freq = torch.arange(SIZE, device=upper.device) * RATE / FFT
    out = upper.clone()
    out[:, :SIZE] = torch.lerp(lower, upper[:, :SIZE], ((freq - 2750) / 500).clamp(0, 1))
    return out


class LowBand(nn.Module):
    """Deterministic conditional mean from the trained lower-band decoder."""

    def __init__(self, width):
        super().__init__()
        self.phone = nn.Embedding(ALPHABET, width, padding_idx=0)
        self.encoder = nn.ModuleList(Block(width, k, .08) for k in (1, 2, 4, 1))
        self.position = nn.Sequential(nn.Linear(15, width), nn.SiLU(), nn.Linear(width, width))
        self.body = nn.ModuleList(Block(width, k, .06) for k in (1, 2, 4, 8, 1))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(),
                                  nn.Linear(2 * width, SIZE + 4 * 40))

    def predict(self, ids, durations, v, lf):
        mask = ids.ne(0).unsqueeze(-1)
        h = self.phone(ids)
        for layer in self.encoder:
            h = layer(h, mask)
        h, offsets, mask = expand(h, durations, v.shape[1])
        rel = (lf - 7) * 3
        controls = torch.stack((v, rel * v, rel), -1)
        h = (h + self.position(torch.cat((offsets, controls), -1))) * mask
        for layer in self.body:
            h = layer(h, mask)
        h = self.norm(h)
        y = self.head(h)
        angle = torch.arange(SIZE, device=h.device) * (2 * math.pi * RATE / FFT)
        angle = angle / lf.exp2().unsqueeze(-1)
        # The sine term allows a peak to be asymmetric. Keep the pitch path fixed.
        basis = torch.stack((angle.cos(), (2 * angle).cos(), (3 * angle).cos(), angle.sin()), -2)
        weights = F.interpolate(y[..., SIZE:].reshape(-1, 4, 40), size=SIZE, mode="linear",
                                align_corners=True).view_as(basis)
        mean = (y[..., :SIZE] + (weights * basis).sum(-2) * v[..., None] + 3.) * mask
        return mean
