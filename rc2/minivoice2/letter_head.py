"""Predict spoken letter names."""

import string
import torch
from torch import nn

from . import model


SLOTS = 7


def build(width):
    if type(width) is not int or width < 1:
        raise ValueError("expected positive reader width")
    return nn.Sequential(nn.LayerNorm(width, elementwise_affine=False),
                         nn.Linear(width, 32), nn.GELU(),
                         nn.Linear(32, SLOTS * len(model.PHONES)))


def features(reader, letters):
    if not letters or any(c not in string.ascii_uppercase for c in letters):
        raise ValueError("expected uppercase letters")
    embedding = reader.characters
    if embedding.weight.requires_grad or embedding.weight.device.type != "cpu" or embedding.training:
        raise ValueError("expected frozen CPU embeddings")
    return embedding(torch.tensor(model.encode(letters), device="cpu"))


@torch.inference_mode()
def predict(head, reader, letters):
    """An explicit final slot permits names longer than the one-character CTC limit."""
    if head.training or any(p.requires_grad for p in head.parameters()):
        raise ValueError("expected frozen letter head")
    scores = head(features(reader, letters)).view(len(letters), SLOTS, -1)
    if scores.size(2) != len(model.PHONES) or not torch.isfinite(scores).all():
        raise ValueError("invalid letter scores")
    readings = []
    for row in scores.argmax(-1).tolist():
        end = row.index(0) if 0 in row else SLOTS
        if not end or any(row[end:]):
            raise ValueError("empty letter name or noncontiguous padding")
        readings.append(" ".join(model.PHONES[p] for p in row[:end]))
    return readings
