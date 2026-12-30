"""Decide when the neighbor preference applies."""

import torch

from . import gate_training


@torch.inference_mode()
def active(readers, gates, words):
    """Preserve disagreement order and require both raw gate logits to be nonnegative."""
    if not words:
        return []
    if len(readers) != 2 or len(gates) != 2 or any(not isinstance(w, str) or not w for w in words):
        raise ValueError("expected two readers, two gates and nonempty spellings")
    votes = []
    for reader, gate in zip(readers, gates, strict=True):
        if reader.characters.weight.device.type != "cpu" or gate.training:
            raise ValueError("expected CPU readers and evaluation gates")
        logits = gate(gate_training.features(reader, words))
        if logits.shape != (len(words), 1) or not torch.isfinite(logits).all():
            raise ValueError("expected one finite ambiguity logit per spelling")
        votes.append(logits[:, 0] >= 0)
    return (votes[0] & votes[1]).tolist()
