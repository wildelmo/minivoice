"""Align word vectors with sounds."""

import torch

from . import sentences
from .model import PHONES, decode, encode, encode_occurrence
from .phonemes import INVENTORY, PHONE_ID


def _validate_words(text, words):
    surfaces = [m[0] for m in sentences._words(text)]
    if (not surfaces or len(text) > sentences.MAX_CHARS or not isinstance(words, list)
            or any(not isinstance(pair, list) or len(pair) != 2 for pair in words)
            or [w for w, _ in words] != surfaces):
        raise ValueError(f"expected one reviewed reading per word in {text!r}")
    for word, label in words:
        if (not isinstance(label, str) or not label.split()
                or any(p not in PHONES[1:] for p in label.split())):
            raise ValueError(f"invalid speech label for {word}")


@torch.no_grad()
def condition(reader, text, words=None):
    """Expand each frozen word vector over its phones. Boundaries inherit the left word."""
    spans = sentences._words(text)
    if not spans or len(text) > sentences.MAX_CHARS:
        raise ValueError("expected a short sentence")
    starts = torch.tensor([m.start() for m in spans])
    lengths = torch.tensor([len(m[0]) for m in spans])
    if reader.isolate:
        chars = torch.tensor([encode_occurrence(text, m.start(), len(m[0])) for m in spans])
    else:
        chars = torch.tensor(encode(text)).expand(len(spans), -1)
    scores, steps, context = reader(chars, starts, lengths)
    if words is None and hasattr(reader, "ranker"):
        from .ranked_voice import labels
        surfaces = [m[0] for m in spans]
        readings = labels(reader, surfaces, scores, steps)
        words = [[word, reading] for word, reading in zip(surfaces, readings, strict=True)]
    elif words is None:
        words = [[m[0], " ".join(p)] for m, p in zip(spans, decode(scores, steps), strict=True)]
    _validate_words(text, words)

    ids, owners = [], []
    i = -1
    for token in sentences._TOKEN.finditer(text):
        surface = token[0]
        if sentences._WORD.fullmatch(surface):
            if ids and INVENTORY[ids[-1]] not in ".,?!":
                ids.append(PHONE_ID[" "])
                owners.append(i)
            i += 1
            phones = words[i][1].split()
            ids.extend(PHONE_ID[p] for p in phones)
            owners.extend([i] * len(phones))
        elif surface in ".,?!:;":
            ids.append(PHONE_ID["," if surface in ":;" else surface])
            owners.append(max(i, 0))
        elif surface not in "\"'“”‘’()":
            raise ValueError(f"unsupported speech token {surface!r}")
    return torch.tensor(ids), context[owners], words
