"""Inputs for the gate that chooses between pronunciation outputs."""

import torch

from . import model, train


BATCH = 256


@torch.no_grad()
def features(net, words, batch_size=BATCH):
    """Read the input of the deployed gate directly. No separate pooling implementation."""
    if net.gate is None or not words or any(m.training for m in net.modules()):
        raise ValueError("expected an evaluation reader with a gate and nonempty inputs")
    device = net.characters.weight.device
    result = []

    def collect(module, args):
        result.append(args[0].detach())

    with net.gate.register_forward_pre_hook(collect):
        for start in range(0, len(words), batch_size):
            part = words[start:start + batch_size]
            chars = train.padded([model.encode(word) for word in part], device)
            lengths = torch.tensor([len(word) for word in part], device=device)
            net(chars, torch.zeros_like(lengths), lengths)
    pooled = torch.cat(result)
    if pooled.shape != (len(words), net.characters.embedding_dim) or not torch.isfinite(pooled).all():
        raise ValueError("missing or invalid gate features")
    return pooled
