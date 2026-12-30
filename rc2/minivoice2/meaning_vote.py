"""Combine the neighbor preference with the readers' scores."""

import torch


def vote(margin, context):
    if (margin.ndim != 1 or margin.shape != context.shape
            or not torch.isfinite(margin).all() or not torch.isfinite(context).all()):
        raise ValueError("expected paired finite score differences")
    # Equivalent to 2 * sigmoid(margin) + sigmoid(context) - 1.5.
    # Center first to preserve antisymmetry on reversal of the two candidates.
    return 2 * torch.tanh(margin.double() / 2) + torch.tanh(context.double() / 2)
