"""Pad and index sound sequences."""

import re
import torch

from .model import PHONES


PHONE_INDEX = {value: i for i, value in enumerate(PHONES)}


def target_span(row):
    if "offset" in row:
        start = row["offset"]
        end = start + len(row["word"])
        if start < 0 or row["text"][start:end].casefold() != row["word"]:
            raise ValueError(f"target offset does not match {row}")
        return start, end - start
    if row["text"] == row["word"]:
        return 0, len(row["word"])
    matches = list(re.finditer(r"\b" + re.escape(row["word"]) + r"\b", row["text"], re.I))
    if len(matches) != 1:
        raise ValueError(f"expected one target span in {row}")
    return matches[0].start(), len(row["word"])


def padded(values, device):
    width = max(map(len, values))
    return torch.tensor([s + [0] * (width - len(s)) for s in values], dtype=torch.long, device=device)
