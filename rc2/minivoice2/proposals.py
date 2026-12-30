"""CTC likelihood of a sound sequence."""

import torch
from torch.nn import functional as F

from . import train


def likelihood(batches, pools):
    """Sum all CTC alignments. Unrepresentable sequences receive negative infinity."""
    result = []
    for logits, steps in batches:
        subset = pools[len(result):len(result) + len(steps)]
        words = [i for i, options in enumerate(subset) for _ in options]
        targets = [list(seq) for options in subset for seq in options]
        values = -F.ctc_loss(logits.log_softmax(-1)[words].transpose(0, 1),
                             train.padded(targets, "cpu"), steps[words],
                             torch.tensor(list(map(len, targets))), reduction="none")
        scores = iter(values.tolist())
        result.extend([[(seq, next(scores)) for seq in options] for options in subset])
    return result
