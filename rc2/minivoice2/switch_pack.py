"""Restore a reader that can choose between two outputs."""

import torch

from . import acoustic_model, model, ranked_voice, switch_reader, acoustic_export as export
from .formats import RATE, digest, encode
from .phonemes import INVENTORY


def _hash(value):
    return isinstance(value, str) and export._HASH.fullmatch(value) is not None


def _build(blob):
    keys = {"source", "checkpoint_sha256", "model", "precision", "weights", "scales",
            "sample_rate", "phones", "inventory", "alphabet"}
    if (not isinstance(blob, dict) or set(blob) != keys or blob["precision"] != "int8"
            or type(blob["sample_rate"]) is not int or blob["sample_rate"] != RATE
            or blob["phones"] != model.PHONES or blob["inventory"] != INVENTORY
            or blob["alphabet"] != model._ALPHABET):
        raise ValueError("incompatible switch voice metadata")
    source = blob["source"]
    if (not isinstance(source, dict) or set(source) != {"joint_sha256", "parent_sha256", "selector_sha256"}
            or not all(map(_hash, source.values())) or source["joint_sha256"] == source["parent_sha256"]
            or blob["checkpoint_sha256"] != digest(encode(source))):
        raise ValueError("invalid switch voice lineage")
    config = blob["model"]
    export._shape(config)
    if (config["arm"] != "context" or not config["text"].get("gated")
            or not config["text"].get("neighbors") or "ranker" not in config):
        raise ValueError("expected a gated context voice and scoring head")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        reader = switch_reader.SwitchReader(**config["text"])
        ranked_voice.configure(reader, config["ranker"])
        net = acoustic_model.Voice(reader, config["width"], config["arm"]).float()
    if reader.rank_scope != "validated" or reader.rank_weight != .5:
        raise ValueError("different scorer settings")

    weights, scales = blob["weights"], blob["scales"]
    state = net.state_dict()
    if (not isinstance(weights, dict) or weights.keys() != state.keys()
            or not isinstance(scales, dict) or scales.keys() != export._eligible(net)):
        raise ValueError("unexpected switch weights or scales")
    for name, target in state.items():
        value = weights[name]
        if name in scales:
            scale = scales[name]
            export._tensor(scale, (target.size(0),) + (1,) * (target.ndim - 1), torch.float32, name)
            export._tensor(value, target.shape, torch.int8, name)
            if (scale <= 0).any() or (value == -128).any():
                raise ValueError(f"invalid quantized rows for {name}")
            value = value * scale
        export._tensor(value, target.shape, torch.float32, name)
        state[name] = value
    if (state["acoustic.scale"] <= 0).any():
        raise ValueError("invalid acoustic normalization")
    net.load_state_dict(state, strict=True)
    return net.requires_grad_(False).eval()
