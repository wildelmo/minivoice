"""Restore weights stored as signed bytes."""

import re
import torch
from torch import nn


_HASH = re.compile("[0-9a-f]{64}")


def _shape(model):
    """Allow only the architecture settings used by the shared contextual reader."""
    if (not isinstance(model, dict) or set(model) - {"ranker"} != {"arm", "width", "text"}
            or model["arm"] not in ("phones", "context")):
        raise ValueError("unknown acoustic architecture")
    text = model["text"]
    switches = {"contextual", "neighbors", "isolate", "gated", "rotary"}
    if (not isinstance(text, dict) or set(text) - switches != {"width", "layers", "heads", "dropout"}
            or any(type(text.get(k, False)) is not bool for k in switches)
            or not text.get("contextual") or type(text["dropout"]) not in (int, float)
            or not 0 <= text["dropout"] < 1):
        raise ValueError("unknown text architecture")
    for value, limit in ((model["width"], 512), (text["width"], 512),
                         (text["heads"], 32), (text["layers"], 16)):
        if type(value) is not int or not 1 <= value <= limit:
            raise ValueError("unsupported voice dimensions")
    if text["width"] % text["heads"]:
        raise ValueError("incompatible attention dimensions")


def _eligible(net):
    # Keep the small auxiliary scoring head at the precision evaluated on development.
    return {name + ".weight" for name, layer in net.named_modules()
            if type(layer) in (nn.Linear, nn.Embedding, nn.Conv1d) and not name.startswith("text.ranker.")}


def _tensor(value, shape, dtype, name):
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or value.device.type != "cpu" or value.shape != shape or value.dtype != dtype
            or not torch.isfinite(value).all()):
        raise ValueError(f"invalid tensor {name}")
