"""Score pronunciations given the spelling."""

from collections import defaultdict
import math
import torch
from torch import nn
from torch.nn import functional as F

from . import beam, ranking
from .model import CHAR_COUNT, PHONES, encode


WEIGHTS = (0., .25, .5, 1., 2.)
BEGIN = len(PHONES)
END = 0
PAD = -100


class Scorer(nn.Module):
    """One spelling per row, with equal letter count across a batch."""

    def __init__(self, width=96):
        super().__init__()
        if width < 2 or width % 2:
            raise ValueError("expected positive even width")
        self.letters = nn.Embedding(CHAR_COUNT, width // 2)
        self.encoder = nn.LSTM(width // 2, width // 2, batch_first=True, bidirectional=True)
        self.phones = nn.Embedding(BEGIN + 1, width // 2)
        self.decoder = nn.LSTM(width // 2, width, batch_first=True)
        self.query = nn.Linear(width, width)
        self.output = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Dropout(.15),
                                    nn.Linear(width, len(PHONES)))

    def forward(self, letters, previous):
        memory = self.encoder(self.letters(letters))[0]
        initial = memory.mean(1).unsqueeze(0)
        hidden = self.decoder(self.phones(previous), (initial, torch.zeros_like(initial)))[0]
        attention = self.query(hidden).bmm(memory.transpose(1, 2)) / math.sqrt(memory.shape[-1])
        # A soft monotonic bias leaves room for silent letters and multiple
        # phones per grapheme. It has no access to the target sequence length.
        delta = 1.15 * torch.arange(hidden.shape[1])[:, None] - torch.arange(memory.shape[1])
        attended = (attention - .25 * delta.square()).softmax(-1).bmm(memory)
        return self.output(torch.cat((hidden, attended), -1))

    def errors(self, letters, targets):
        previous = F.pad(targets[:, :-1].clamp_min(0), (1, 0), value=BEGIN)
        logits = self(letters, previous)
        return F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=PAD,
                               reduction="none").view_as(targets)


def _pack(items):
    """Keep bidirectional letter inputs unpadded. Only causal targets may vary."""
    groups = defaultdict(list)
    for i, (word, ids) in enumerate(items):
        chars = encode(word)
        if not chars or any(p <= 0 or p >= len(PHONES) for p in ids):
            raise ValueError("expected a nonempty spelling and collapsed phone IDs")
        groups[len(chars)].append((i, chars, ids))
    result = []
    for group in groups.values():
        indices, chars, ids = zip(*group)
        n = max(map(len, ids))
        targets = [[*seq, END, *([PAD] * (n - len(seq)))] for seq in ids]
        result.append((torch.tensor(indices), torch.tensor(chars), torch.tensor(targets)))
    return result


@torch.inference_mode()
def score_beams(net, words, beams):
    """Return CTC log mass and eight times mean log likelihood including EOS."""
    if any(not options for options in beams):
        raise ValueError("each spelling needs at least one CTC candidate")
    items = [(word, ids) for word, options in zip(words, beams, strict=True) for ids, _ in options]
    values = torch.empty(len(items))
    net.eval()
    for index, chars, targets in _pack(items):
        for ix, x, y in zip(index.split(256), chars.split(256), targets.split(256), strict=True):
            values[ix] = -8 * net.errors(x, y).sum(1) / y.ne(PAD).sum(1)
    if not torch.isfinite(values).all():
        raise ValueError("nonfinite candidate likelihood")
    scores = iter(values.tolist())
    return [[(ids, mass, next(scores)) for ids, mass in options] for options in beams]


def predictions(options, weight):
    return [beam._render(ranking.choose(candidates, weight, 0)) for candidates in options]
