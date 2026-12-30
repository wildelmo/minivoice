"""Search the readers' CTC output for likely sound sequences."""

import math
import torch

from . import train
from .model import PHONES, encode


WIDTH = 8
CUTOFF = 1e-4
NEG = -math.inf


def _add(a, b):
    """Log of summed probability, including impossible paths."""
    if a == NEG:
        return b
    if b == NEG:
        return a
    return max(a, b) + math.log1p(math.exp(-abs(a - b)))


def prefixes(log_probs, *, width=WIDTH, cutoff=CUTOFF):
    """Rank collapsed labels by log mass. Token zero is the CTC blank.

    Input rows are log probabilities. Always retain blank and discard labels
    below cutoff times the largest probability for that frame. With cutoff=0
    and sufficient width the returned scores include every alignment.
    """
    if width < 1 or not 0 <= cutoff <= 1:
        raise ValueError("invalid beam width or cutoff")
    margin = math.log(cutoff) if cutoff else NEG
    beam = {(): [0., NEG]}  # mass ending in blank, mass ending in a phone
    for row in log_probs:
        best = max(row)
        if not math.isfinite(best):
            raise ValueError("each frame needs a possible label")
        symbols = [(i, p) for i, p in enumerate(row) if i and p != NEG and p >= best + margin]
        candidates = {}
        for prefix, (blank, phone) in beam.items():
            total = _add(blank, phone)
            same = candidates.setdefault(prefix, [NEG, NEG])
            same[0] = total + row[0]
            for symbol, score in symbols:
                before = total
                if prefix and prefix[-1] == symbol:
                    # Without a separating blank, another copy keeps the same
                    # collapsed prefix. Only the blank path can append it.
                    same[1] = _add(same[1], phone + score)
                    before = blank
                if before != NEG:
                    extended = candidates.setdefault(prefix + (symbol,), [NEG, NEG])
                    extended[1] = _add(extended[1], before + score)
        ranked = sorted(candidates, key=lambda k: _add(*candidates[k]), reverse=True)
        beam = {k: candidates[k] for k in ranked[:width] if max(candidates[k]) != NEG}
    return [(k, _add(*v)) for k, v in beam.items()]


def _render(ids):
    return " ".join(PHONES[i] for i in ids)


def _logits(net, rows):
    """Use the same batch composition and contextual input as train.predict."""
    for i in range(0, len(rows), 256):
        batch = rows[i:i + 256]
        starts, lengths = zip(*(train.target_span(row) for row in batch))
        chars = train.padded([encode(r["text"]) for r in batch], "cpu")
        scores, steps, _ = net(chars, torch.tensor(starts), torch.tensor(lengths))
        yield scores, steps


def _search(batches, *, width=WIDTH, cutoff=CUTOFF):
    results = []
    for scores, steps in batches:
        probs = scores.log_softmax(-1)
        for row, n in zip(probs, steps.tolist(), strict=True):
            results.append(prefixes(row[:n].tolist(), width=width, cutoff=cutoff))
    return results
