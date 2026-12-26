"""Predict duration, pitch and voicing before drawing the spectrum."""
import math
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from .network import ALPHABET, Block
from .phonemes import INVENTORY

POINTS = 3


@lru_cache(maxsize=1)
def _openers():
    """Use phoneme prefixes, since the predictor sees the phoneme stream only."""
    from .english3 import phonemes
    groups = ("what where when which why who whose how what's where's who's how's",
              "do does did is are was were can could should would will have has had may isn't don't")
    return {tuple(phonemes(word)): kind for kind, group in enumerate(groups) for word in group.split()}


def context(ids, question_types=False):
    """Encode position in the phrase and the next punctuation mark."""
    symbols = [INVENTORY[int(i)] for i in ids]
    n = len(symbols)
    if not n:
        raise ValueError("expected a nonempty sequence")
    ends = [i for i, symbol in enumerate(symbols) if symbol in ".,!?;:"] or [n - 1]
    previous = -1
    sentence_start = 0
    features = []
    for i in range(n):
        end = next((j for j in ends if j >= i), n - 1)
        mark = symbols[end]
        features.append([i / n, (i - previous) / (end - previous), min(end - i, 30) / 30,
                         min(i - previous, 30) / 30, mark == "?", mark == ",", mark == "!",
                         end == ends[-1]])
        if question_types:
            if i == sentence_start:
                stop = next((j for j in range(i, n) if symbols[j] in " .,!?"), n)
                kind = _openers().get(tuple(symbols[i:stop]), 2)
            # Give the model separate inputs for open questions, yes/no questions
            # and statement-shaped questions. It must learn the shape from speech.
            features[-1].extend(float(mark == "?" and kind == k) for k in range(3))
            if symbols[i] in ".!?":
                sentence_start = i + 1
        if i in ends:
            previous = i
    return torch.tensor(features, dtype=torch.float32)


class Prosody(nn.Module):
    """Share vowels across stress levels. Support the older unshared baseline for comparisons."""

    def __init__(self, width=128, dropout=.25, shared=True, question_types=False):
        super().__init__()
        self.shared = shared
        if not shared:
            self.emb = nn.Embedding(ALPHABET, width, padding_idx=0)
        self.ctx = nn.Linear(8, width)
        if question_types:
            self.questions = nn.Parameter(torch.zeros(3, width))
        self.drop = nn.Dropout(dropout)
        self.body = nn.ModuleList(Block(width, k, dropout) for k in (1, 2, 4, 8, 16, 1))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 7))
        if shared:
            symbols = sorted({s.rstrip("012") for s in INVENTORY})
            base = [symbols.index(s.rstrip("012")) + 1 if i else 0 for i, s in enumerate(INVENTORY)]
            stress = [int(s[-1]) + 1 if s[-1] in "012" else 0 for s in INVENTORY]
            pad = [0] * (ALPHABET - len(INVENTORY))
            self.register_buffer("b", torch.tensor(base + pad))
            self.register_buffer("s", torch.tensor(stress + pad))
            self.base = nn.Embedding(len(symbols) + 1, width)
            self.stress = nn.Embedding(4, width)

    def forward(self, ids, positions):
        mask = ids.ne(0).unsqueeze(-1)
        if self.shared:
            embedding = (self.base(self.b[ids]) + self.stress(self.s[ids])) * mask
        else:
            embedding = self.emb(ids)
        c = self.ctx(positions[..., :8])
        if hasattr(self, "questions"):
            c = c + positions[..., 8:] @ self.questions
        x = self.drop(embedding + c) * mask
        for layer in self.body:
            x = layer(x, mask)
        return self.out(x)


def contour(durations, pitch, voicing):
    """Interpolate a continuous curve and give voiced predictions more weight."""
    edges = np.r_[0, np.cumsum(durations)]
    x = np.concatenate([edges[i] + d * (np.arange(POINTS) + .5) / POINTS - .5
                        for i, d in enumerate(durations)])
    t = np.arange(edges[-1])
    weights = np.interp(t, x, np.clip(voicing.ravel(), .02, 1))
    values = np.interp(t, x, pitch.ravel())
    kernel = np.hanning(9)[1:-1]

    def smooth(v):
        return np.convolve(np.pad(v, 3, "edge"), kernel, "valid")

    return smooth(values * weights) / smooth(weights), np.interp(t, x, voicing.ravel()) > .5


def controls(prediction):
    """Convert one sentence to durations, voicing and Hz, with the prototype's 88 Hz floor."""
    if not torch.isfinite(prediction).all():
        raise ValueError("nonfinite prosody")
    d = prediction[:, 0].exp().round().clamp_min(1)
    if not 2 <= d.sum().item() <= 3000:
        raise ValueError("predicted duration out of range")
    d = d.long().cpu().numpy()
    pitch, voiced = contour(d, prediction[:, 1:4].cpu().numpy() * 4,
                            prediction[:, 4:].sigmoid().cpu().numpy())
    hz = 2 ** (pitch / 12 + 7)
    hz = np.where(hz < 104, 88 + 16 * np.exp((np.minimum(hz, 104) - 104) / 16), hz)
    return d, voiced, hz
