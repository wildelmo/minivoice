"""The network that prefers one of two pronunciations from context."""

import torch
from torch import nn

from . import model, train


LENGTH = 24
OUTPUT = LENGTH * len(model.PHONES)


def features(positive, negative):
    """Unit differences of position-wise phone indicators. Only equal pairs give zero."""
    if (not all(isinstance(side, (list, tuple)) for side in (positive, negative))
            or not positive or len(positive) != len(negative)):
        raise ValueError("expected paired pronunciation lists")

    def indices(labels):
        rows = []
        for label in labels:
            if not isinstance(label, str):
                raise ValueError("expected a pronunciation string")
            phones = label.split()
            if len(phones) > LENGTH or any(not train.PHONE_INDEX.get(p) for p in phones):
                raise ValueError("unknown phone, explicit blank or overlong pronunciation")
            rows.append([train.PHONE_INDEX[p] for p in phones] + [0] * (LENGTH - len(phones)))
        return torch.tensor(rows, dtype=torch.long, device="cpu").unsqueeze(-1)

    # Blank marks missing positions, including an empty candidate at evaluation.
    diff = torch.zeros(len(positive), LENGTH, len(model.PHONES), dtype=torch.float32, device="cpu")
    diff.scatter_(2, indices(positive), 1.)
    diff.scatter_add_(2, indices(negative), -torch.ones_like(diff[:, :, :1]))
    diff = diff.flatten(1)
    return diff / diff.count_nonzero(1).clamp_min(1).float().sqrt()[:, None]


def build(width):
    if type(width) is not int or width < 1:
        raise ValueError("expected positive context width")
    with torch.device("cpu"):
        return nn.Sequential(nn.LayerNorm(width, elementwise_affine=False), nn.Linear(width, 128),
                             nn.GELU(), nn.Dropout(.25), nn.Linear(128, OUTPUT))
