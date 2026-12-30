"""Restore fine detail in the RC1 spectrum before it becomes sound."""

import torch
from torch import nn
from torch.nn import functional as F

from . import signal
from .formats import RATE


FORMAT = "voice2-finisher-v1"
ONSET = 800, 1200  # Hz. RC1 is already detailed below this, and changing it there hurt phase recovery.


def source(voiced, relative, *, seed=None, offset=None):
    """Pulses at the requested pitch and noise elsewhere. Return the log spectrum per frame.

    Shapes are batch by frames. A fixed seed makes playback repeatable. Training omits it."""
    if voiced.shape != relative.shape or voiced.ndim != 2 or voiced.shape[1] < 2:
        raise ValueError("expected matching batches of pitch controls")
    count, device = (voiced.shape[1] - 1) * signal.HOP, voiced.device
    time = torch.arange(count, device=device) / signal.HOP
    left = time.long()
    weight = time - left
    pitch = torch.exp2(relative.float() / 3 + 7)
    pitch = torch.lerp(pitch[:, left], pitch[:, left + 1], weight)
    gain = torch.lerp(voiced[:, left].float(), voiced[:, left + 1].float(), weight)
    cycles = pitch.double().cumsum(1) / RATE
    if offset is not None:
        cycles = cycles + offset[:, None]
    distance = (cycles - cycles.round()).float() * RATE / pitch
    generator = None if seed is None else torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(voiced.shape[0], count, device=device, generator=generator)
    wave = torch.exp(-.5 * distance.square()) * gain + (.15 - .143 * gain) * noise
    window = torch.hann_window(signal.FFT, device=device)
    spectrum = torch.stft(wave, signal.FFT, signal.HOP, window=window, pad_mode="constant",
                          return_complex=True).abs().transpose(1, 2)
    level = (spectrum + 1e-3).log()
    return level - level.mean(-1, keepdim=True)


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.first = nn.Conv2d(width, 2 * width, 3, padding=(dilation, 1), dilation=(dilation, 1))
        self.second = nn.Conv2d(width, width, 1)
        self.scale = nn.Parameter(torch.full((1, width, 1, 1), .3))

    def forward(self, x):
        a, b = self.first(F.silu(x)).chunk(2, 1)
        return x + self.scale * self.second(a * b.sigmoid())


class Finisher(nn.Module):
    """Predict a correction only. The initial output is exactly the voice's own spectrum."""

    def __init__(self, hidden=320, widths=(24, 48, 96), use_source=True, onset=ONSET):
        super().__init__()
        self.onset = onset
        a, b, c = widths
        self.use_source = use_source
        self.context = nn.Linear(hidden, 8 * 33)
        self.enter = nn.Conv2d(4 if use_source else 2, a, 3, padding=1)
        self.top = nn.Sequential(Residual(a, 1), Residual(a, 2))
        self.down1 = nn.Conv2d(a, b, (3, 5), (1, 4), (1, 2))
        self.middle = nn.Sequential(Residual(b, 1), Residual(b, 3))
        self.down2 = nn.Conv2d(b, c, (3, 5), (1, 4), (1, 2))
        self.join = nn.Conv2d(c + 8, c, 1)
        self.bottom = nn.Sequential(*(Residual(c, d) for d in (1, 2, 4, 1)))
        self.up2, self.up1 = nn.Conv2d(c, b, 1), nn.Conv2d(b, a, 1)
        self.middle_out = nn.Sequential(Residual(b, 1), Residual(b, 2))
        self.top_out = nn.Sequential(Residual(a, 1), Residual(a, 2), Residual(a, 1))
        self.leave = nn.Conv2d(a, 1, 3, padding=1)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)
        self.register_buffer("mean", torch.zeros(signal.BINS))
        self.register_buffer("scale", torch.ones(signal.BINS))
        self.register_buffer("height", torch.linspace(-1, 1, signal.BINS), persistent=False)
        weight = torch.ones(signal.BINS)
        if onset is not None:
            frequency = torch.arange(signal.BINS) * RATE / signal.FFT
            weight = ((frequency - onset[0]) / (onset[1] - onset[0])).clamp(0, 1)
        self.register_buffer("weight", weight, persistent=False)

    def forward(self, features, hidden, voiced, excitation=None):
        if features.ndim != 3 or features.shape[-1] != signal.BINS or hidden.shape[:2] != features.shape[:2]:
            raise ValueError("expected aligned spectra and speech states")
        if (excitation is None) == self.use_source:
            raise ValueError("source input does not match this finisher")
        x = (features - self.mean) / self.scale
        planes = [x, self.height.expand_as(x)]
        if self.use_source:
            planes += [excitation, voiced.unsqueeze(-1).expand_as(x)]
        top = self.top(self.enter(torch.stack(planes, 1)))
        middle = self.middle(self.down1(F.silu(top)))
        low = self.down2(F.silu(middle))
        context = self.context(hidden).unflatten(-1, (8, 33)).permute(0, 2, 1, 3)
        low = self.bottom(self.join(torch.cat((low, context), 1)))
        middle = middle + F.interpolate(self.up2(low), size=middle.shape[2:], mode="bilinear", align_corners=True)
        middle = self.middle_out(middle)
        top = top + F.interpolate(self.up1(middle), size=top.shape[2:], mode="bilinear", align_corners=True)
        change = self.leave(F.silu(self.top_out(top)))[:, 0].float()
        return torch.lerp(features, features + change * self.scale, self.weight)


@torch.no_grad()
def states(acoustic, ids, context, durations=None, measured=None):
    """Run the frozen decoder once and keep its spectrum, final states, voicing and pitch."""
    kept = {}
    hooks = [acoustic.head.register_forward_pre_hook(lambda m, a: kept.update(hidden=a[0])),
             acoustic.pin.register_forward_pre_hook(lambda m, a: kept.update(pin=a[0]))]
    try:
        output = acoustic(ids[None], context[None], None if durations is None else durations[None],
                          None if measured is None else measured[None])
    finally:
        for hook in hooks:
            hook.remove()
    # Playback predicts soft voicing. The finisher always receives the hard choice used in training.
    return dict(features=output[0][0], durations=output[2][0] if durations is None else durations,
                hidden=kept["hidden"][0], voiced=(kept["pin"][0, :, 0] >= .5).float(),
                relative=kept["pin"][0, :, 2].float())


@torch.no_grad()
def finish(net, state, seed=17):
    voiced, relative = state["voiced"][None], state["relative"][None]
    excitation = source(voiced, relative, seed=seed) if net.use_source else None
    return net(state["features"][None].float(), state["hidden"][None].float(), voiced, excitation)[0]
