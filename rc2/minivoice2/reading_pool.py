"""Pool candidate pronunciations from both readers."""

import math
import torch

from . import proposals


def _validate(batch, options):
    if not isinstance(batch, tuple) or len(batch) != 2:
        raise ValueError("expected a pair of logits and step counts")
    logits, steps = batch
    if (not isinstance(logits, torch.Tensor) or logits.device.type != "cpu"
            or logits.dtype not in (torch.float32, torch.float64) or logits.ndim != 3
            or min(logits.shape) < 1 or logits.shape[2] < 2 or not torch.isfinite(logits).all()):
        raise ValueError("expected finite CPU logits with batch, time and phone dimensions")
    if (not isinstance(steps, torch.Tensor) or steps.device.type != "cpu" or steps.dtype != torch.long
            or steps.shape != (len(logits),) or steps.min() < 1 or steps.max() > logits.shape[1]):
        raise ValueError("invalid CPU CTC step counts")
    if (not isinstance(options, list) or len(options) != len(logits)
            or not all(isinstance(row, list) for row in options)):
        raise ValueError("expected one candidate list per word")


def _union(left, right, steps, phones):
    candidates = set()
    for ids in left + right:
        if not isinstance(ids, tuple) or any(type(p) is not int or not 0 < p < phones for p in ids):
            raise ValueError("expected tuples of nonblank phone IDs")
        # CTC needs an intervening blank for each adjacent repetition.
        if len(ids) + sum(a == b for a, b in zip(ids, ids[1:])) > steps:
            raise ValueError("candidate cannot fit the available CTC steps")
        if ids:
            candidates.add(ids)
    if not candidates:
        raise ValueError("no nonempty pronunciation for a word")
    return sorted(candidates)


@torch.inference_mode()
def pool(first, second, first_options, second_options):
    """Average the two CTC log masses for each sequence before any spelling score."""
    _validate(first, first_options)
    _validate(second, second_options)
    logits, steps = first
    if (logits.shape != second[0].shape or logits.dtype != second[0].dtype
            or not torch.equal(steps, second[1])):
        raise ValueError("readers must have matching shapes, precision and step counts")
    candidates = [_union(a, b, n, logits.shape[2])
                  for a, b, n in zip(first_options, second_options, steps.tolist(), strict=True)]
    left = proposals.likelihood([first], candidates)
    right = proposals.likelihood([second], candidates)
    result = []
    for a, b in zip(left, right, strict=True):
        row = []
        for (ids, x), (other, y) in zip(a, b, strict=True):
            mass = 0.5 * x + 0.5 * y
            if ids != other or not math.isfinite(mass):
                raise ValueError("inconsistent or nonfinite CTC likelihood")
            row.append((ids, mass))
        result.append(row)
    return result
