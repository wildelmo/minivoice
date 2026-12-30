"""Join the readers to the harmonic speech decoder."""

import math
import torch
from torch import nn
from torch.nn import functional as F

from . import network, sentences, signal, speech_pilot
from .formats import RATE
from .phonemes import INVENTORY, PHONE_ID
from .spectrum import Acoustic


def condition(reader, text, words=None, segments=None):
    """Short text contexts, one continuous phone stream and one clip-wide alignment."""
    if segments is None:
        segments = [s.strip() for s in sentences._BREAK.split(text) if s.strip()]
    if not segments or " ".join(" ".join(segments).split()) != " ".join(text.split()):
        raise ValueError("segments must preserve the entire text")
    ids, vectors, readings = [], [], []
    for part in segments:
        i = len(readings)
        labels = None if words is None else words[i:i + len(sentences._words(part))]
        tokens, context, pairs = speech_pilot.condition(reader, part, labels)
        if ids and INVENTORY[ids[-1][-1]] not in ".,?!":
            ids.append(torch.tensor([PHONE_ID[" "]]))
            vectors.append(vectors[-1][-1:])
        ids.append(tokens)
        vectors.append(context)
        readings.extend(pairs)
    if words is not None and readings != words:
        raise ValueError("unconsumed pronunciation labels")
    return torch.cat(ids), torch.cat(vectors), readings


def predicted_controls(controls, valid):
    """Use exactly the playback smoother for fitting and validation as well."""
    voice = controls[..., 0].sigmoid() * valid

    def smooth(a):
        return F.avg_pool1d(a[:, None], 5, 1, 2)[:, 0]

    relative = smooth(voice * controls[..., 1]) / smooth(voice).clamp_min(1.e-5)
    return voice, relative.clamp(-1.7, 4.2)


class Harmonic(Acoustic):
    """Fit a voiced harmonic comb to measured pitch. Predict every control at inference."""

    def __init__(self, width, text_width, arm):
        super().__init__(width, dropout=.08, auxiliary=True)
        del self.breath  # Deterministic mean with explicit harmonics, no sampled noise.
        if arm not in ("context", "phones"):
            raise ValueError("unknown acoustic arm")
        self.arm = arm
        self.word = nn.Sequential(nn.LayerNorm(text_width, elementwise_affine=False),
                                  nn.Linear(text_width, width, bias=False))
        self.timing[-1] = nn.Linear(width, 1)
        nn.init.constant_(self.timing[-1].bias, math.log(5.))
        self.pout[-1] = nn.Linear(width, 3)
        self.energy = nn.Linear(1, width, bias=False)

    def forward(self, ids, context, durations=None, measured=None, *, use_predicted=None,
                pitch_only=False):
        valid = ids.ne(0).unsqueeze(-1)
        # Identical parameter shapes and seed in the control, but no word information.
        word = self.word(context if self.arm == "context" else torch.zeros_like(context))
        x = (self.embedding(ids) + word) * valid
        for layer in self.encoder:
            x = layer(x, valid)
        x = self.norm(x)
        timing = self.timing(x).squeeze(-1).float()
        if durations is None:
            durations = timing.exp().round().clamp(1, network.MAX_DURATION).long() * ids.ne(0)
            frames = int(durations.sum(1).max())
            if not 2 <= frames <= 4096:
                raise ValueError("invalid predicted length, split the text into shorter passages")
        else:
            frames = measured.shape[1]
        x, offsets, mask = network.expand(x, durations, frames)
        x = (x + self.offsets(offsets)) * mask
        z = x
        for layer in self.pdec:
            z = layer(z, mask)
        controls = self.pout(z).float()
        if measured is None:
            voice, relative = predicted_controls(controls, mask.squeeze(-1))
        else:
            voice, relative = measured.unbind(-1)
            if use_predicted is not None:
                if use_predicted.shape != (len(ids),) or use_predicted.dtype != torch.bool:
                    raise ValueError("expected one boolean control choice per utterance")
                # Supervise the pitch head directly. Harmonic phase errors should
                # not teach it to move the fundamental to match a spectral bin.
                v, r = predicted_controls(controls.detach(), mask.squeeze(-1))
                if not pitch_only:
                    voice = torch.where(use_predicted[:, None], v, voice)
                relative = torch.where(use_predicted[:, None], r, relative)
        pitch = torch.stack((voice, voice * relative, relative), dim=-1)
        x = (x + self.pin(pitch) + self.energy(controls[..., 2:])) * mask
        for layer in self.decoder:
            x = layer(x, mask)
        h = self.head(x)
        y = self.out(h).float()
        frequency = torch.arange(signal.BINS, device=x.device) * (2 * math.pi * RATE / signal.FFT)
        angle = frequency / torch.exp2(relative / 3 + 7).unsqueeze(-1)
        gain = F.interpolate(self.gain(h).float().reshape(-1, 3, 65), size=signal.BINS,
                             mode="linear", align_corners=True).view(*h.shape[:2], 3, signal.BINS)
        comb = sum(gain[:, :, i] * torch.cos((i + 1) * angle) for i in range(3))
        features = ((y + comb * voice.unsqueeze(-1)) * self.scale + self.mean) * mask
        if measured is None:
            return features, timing, durations
        return features, timing, controls


class Voice(nn.Module):
    def __init__(self, text, width, arm):
        super().__init__()
        self.text = text.eval().requires_grad_(False)
        self.arm = arm
        self.acoustic = Harmonic(width, text.characters.embedding_dim, arm)
