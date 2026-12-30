"""The acoustic network that draws a spectrum from sounds and controls."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from .formats import RATE
from .network import ALPHABET, Block, MAX_DURATION, expand
from .signal import BINS, FFT, HOP


def texture(batch, frames, device, training):
    """Use fresh noise during training and a private fixed seed for playback."""
    generator = None if training else torch.Generator(device=device).manual_seed(17)
    x = torch.randn(batch, (frames - 1) * HOP, device=device, generator=generator)
    spectrum = torch.stft(x, FFT, HOP, window=torch.hann_window(FFT, device=device),
                          pad_mode="constant", return_complex=True).abs().transpose(1, 2)
    return ((spectrum + 1e-3).log() - spectrum.square().mean().sqrt().log() + .2886) / .6413


class Acoustic(nn.Module):
    """Learn the spectral envelope, harmonic strengths and breath noise together."""

    def __init__(self, width=192, dropout=.08, auxiliary=False):
        super().__init__()
        w = width
        self.embedding = nn.Embedding(ALPHABET, w, padding_idx=0)
        self.encoder = nn.ModuleList(Block(w, k, dropout) for k in (1, 2, 4, 1))
        self.norm = nn.LayerNorm(w)
        if auxiliary:
            self.timing = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, MAX_DURATION + 1))
        self.offsets = nn.Sequential(nn.Linear(12, w), nn.SiLU(), nn.Linear(w, w))
        self.decoder = nn.ModuleList(Block(w, k, dropout) for k in (1, 2, 4, 8, 1))
        self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.SiLU())
        self.out = nn.Linear(2 * w, BINS)
        self.register_buffer("mean", torch.zeros(BINS))
        self.register_buffer("scale", torch.ones(BINS))
        self.pin = nn.Sequential(nn.Linear(3, w), nn.SiLU(), nn.Linear(w, w))
        if auxiliary:
            self.pdec = nn.ModuleList(Block(w, k, dropout) for k in (1, 2, 4, 8, 1))
            self.pout = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2))
        self.gain = nn.Linear(2 * w, 3 * 65)
        self.breath = nn.Linear(2 * w, 65)

    def forward(self, ids, durations, voiced, log_pitch):
        frames = voiced.shape[1]
        valid = ids.ne(0).unsqueeze(-1)
        x = self.embedding(ids)
        for layer in self.encoder:
            x = layer(x, valid)
        x = self.norm(x)
        timing = self.timing(x) if hasattr(self, "timing") else None
        x, offsets, mask = expand(x, durations, frames)
        x = (x + self.offsets(offsets)) * mask
        auxiliary_pitch = None
        if hasattr(self, "pdec"):
            z = x
            for layer in self.pdec:
                z = layer(z, mask)
            auxiliary_pitch = self.pout(z)
        relative = (log_pitch - 7) * 3
        x = (x + self.pin(torch.stack((voiced, relative * voiced, relative), -1))) * mask
        for layer in self.decoder:
            x = layer(x, mask)
        h = self.head(x)
        y = self.out(h)
        frequency = torch.arange(BINS, device=x.device) * (2 * math.pi * RATE / FFT)
        angle = frequency / torch.exp2(log_pitch).unsqueeze(-1)
        strength = F.interpolate(self.gain(h).view(-1, 3, 65), size=BINS, mode="linear",
                                 align_corners=True).view(*h.shape[:2], 3, BINS)
        harmonics = sum(strength[:, :, k] * torch.cos((k + 1) * angle) for k in range(3))
        y = y + harmonics * voiced.unsqueeze(-1)
        breath = F.interpolate(F.softplus(self.breath(h) - 2), size=BINS, mode="linear",
                               align_corners=True)
        y = y + breath * texture(*h.shape[:2], x.device, self.training)
        return (y * self.scale + self.mean) * mask, timing, auxiliary_pitch
