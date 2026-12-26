"""Optional correction to upper harmonic patterns."""
import math

import torch
from torch import nn

from .network import RATE
from .signal import BINS, FFT

WIDTH = 48
SAMPLES = 8
LOW, HIGH = 3000, 8400


def basis(cycles):
    angle = cycles * (2 * math.pi)
    return torch.stack((angle.cos(), angle.sin(), (2 * angle).cos()), -1)


def sample_grid(spec, index):
    """Interpolate log magnitude at fixed fractions of each pitch interval."""
    ix = index.clamp(0, BINS - 1).flatten(1)
    left = ix.long().clamp_max(BINS - 2)
    return torch.lerp(spec.gather(1, left), spec.gather(1, left + 1), ix - left).view_as(index)


def neighbors(x):
    """Adjacent frames with endpoint replication. Never wrap the sentence."""
    return torch.cat([x[:1], x[:-1]]), torch.cat([x[1:], x[-1:]])


def features(spec, label):
    hz = label["lf"].exp2()[:, None]
    voiced = label["v"].float()[:, None]
    if (spec.shape != (len(hz), BINS) or voiced.shape != hz.shape or not torch.isfinite(hz).all()
            or not torch.isfinite(spec).all() or (hz < 40).any() or (hz > 600).any()):
        raise ValueError("expected matching finite features and pitch")
    # Place a grid on each harmonic in the band, including one neighbor at each edge.
    count = math.ceil((HIGH - LOW) / float(hz.min())) + 4
    first = (LOW / hz).floor() - 1
    harmonic = first + torch.arange(count, device=spec.device)
    centers = harmonic * hz
    offsets = (torch.arange(SAMPLES, device=spec.device) + .5) / SAMPLES - .5
    grid = (harmonic[..., None] + offsets) * hz[..., None] * (FFT / RATE)
    sampled = sample_grid(spec, grid)
    level = sampled.mean(-1)
    # Three quadrature coefficients capture peak strength, asymmetry and sharpness.
    coeff = sampled @ basis(offsets) * (2 / SAMPLES)
    left, right = neighbors(label["lf"][:, None])
    vl, vr = neighbors(voiced)
    dl = (12 * (label["lf"][:, None] - left)).clamp(-4, 4) * vl
    dr = (12 * (right - label["lf"][:, None])).clamp(-4, 4) * vr
    local = torch.cat((level[..., None] / 3, coeff), -1)
    before = torch.cat((local[:, :1], local[:, :-1]), 1)
    after = torch.cat((local[:, 1:], local[:, -1:]), 1)
    values = torch.stack(torch.broadcast_tensors(
        (centers - 5500) / 3000, harmonic / 50, (hz - 140) / 80,
        dl, dr, dl.abs(), dr.abs(), vl, vr, spec[:, 4:74].amax(1, keepdim=True) / 6), -1)
    return torch.cat((values, before, local, after), -1), grid, centers, coeff, basis(offsets), first


class Detail(nn.Sequential):
    """Shared across all harmonic numbers. Begin with zero correction."""
    def __init__(self):
        super().__init__(nn.Linear(13, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH),
                         nn.SiLU(), nn.Linear(WIDTH, 3))
        nn.init.zeros_(self[-1].weight)
        nn.init.zeros_(self[-1].bias)

    def forward(self, x):
        # Keep local levels and context without the individual peak coefficients.
        stable = torch.cat((x[..., :10], x[..., 10::4]), -1)
        return .40 * torch.tanh(super().forward(stable) / .40)


def apply_shape(model, spec, label):
    """Synthesize only from predicted spectra, pitch and voicing. No reference audio."""
    if model.training:
        raise ValueError("freeze branch for synthesis")
    x, _, _, _, _, first = features(spec, label)
    hz = label["lf"].exp2()[:, None]
    v = label["v"].float()[:, None]
    prev, nxt = neighbors(v)
    gate = v * (.5 + .25 * (prev + nxt))
    coeff = model(x)
    freq = torch.arange(BINS, device=spec.device) * RATE / FFT
    cycles = freq[None] / hz
    index = (cycles - first).clamp(0, coeff.shape[1] - 1)
    lo = index.long().clamp_max(coeff.shape[1] - 2)
    a = lo[..., None].expand(-1, -1, 3)
    weights = torch.lerp(coeff.gather(1, a), coeff.gather(1, a + 1), (index - lo)[..., None])
    raw = (weights * basis(cycles)).sum(-1)
    taper = torch.minimum((freq - LOW) / 350, (HIGH - freq) / 500).clamp(0, 1)
    delta = gate * taper * raw.clamp(-.45, .45)
    return torch.where(delta == 0, spec, (spec + delta).clamp(0, 10))
