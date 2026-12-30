"""Restore two readers, a shared spelling scorer and one speech decoder."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
import torch
from torch import nn

from . import acoustic_export, data, meaning_fit, middle_sound, switch_pack
from .formats import digest, encode


MAGIC = b"MiniVoice2-combined-v1\n"
RANKER = "text.ranker."


def _read(path, expected, magic):
    if not switch_pack._hash(expected):
        raise ValueError("expected a trusted voice hash")
    raw = data.verified(Path(path), expected)
    start = len(magic) + 32
    body = raw[start:]
    if not raw.startswith(magic) or digest(body) != raw[len(magic):start].hex():
        raise ValueError("invalid voice header or checksum")
    return torch.load(BytesIO(body), map_location="cpu", weights_only=True)


def _private(name):
    return name.startswith("text.") and not name.startswith(RANKER)


def _reader(voice, extra):
    if not isinstance(extra, dict) or set(extra) != {"source", "checkpoint_sha256", "weights", "scales"}:
        raise ValueError("invalid second reader metadata")
    blob = dict(voice, source=extra["source"], checkpoint_sha256=extra["checkpoint_sha256"])
    for field in ("weights", "scales"):
        expected = {k for k in voice[field] if _private(k)}
        if not isinstance(extra[field], dict) or extra[field].keys() != expected:
            raise ValueError("unexpected second reader tensors")
        blob[field] = voice[field] | extra[field]
    return switch_pack._build(blob).text


def _restore(module, state, expected):
    template = module.state_dict()
    if not isinstance(state, dict) or state.keys() != template.keys():
        raise ValueError("unexpected meaning tensors")
    for name, target in template.items():
        acoustic_export._tensor(state[name], target.shape, torch.float32, name)
    module.load_state_dict(state, strict=True)
    if middle_sound.parameters_sha256(module) != expected:
        raise ValueError("changed meaning parameters")
    return module


def _build(blob):
    keys = {"source", "checkpoint_sha256", "voice", "extra", "gates", "chooser"}
    if not isinstance(blob, dict) or blob.keys() != keys:
        raise ValueError("invalid combined voice metadata")
    source = blob["source"]
    if (not isinstance(source, dict) or source.keys() != {"index", "switch_sha256", "gate_sha256", "chooser_sha256"}
            or type(source["index"]) is not int or source["index"] not in (0, 1)
            or not switch_pack._hash(source["chooser_sha256"])
            or any(not isinstance(source[k], list) or len(source[k]) != 2
                   or not all(map(switch_pack._hash, source[k])) for k in ("switch_sha256", "gate_sha256"))
            or blob["checkpoint_sha256"] != digest(encode(source))
            or not isinstance(blob["gates"], list) or len(blob["gates"]) != 2):
        raise ValueError("invalid combined voice lineage")
    voice = switch_pack._build(blob["voice"])
    other = _reader(blob["voice"], blob["extra"])
    other.ranker = voice.text.ranker
    net = nn.Module()
    net.index = source["index"]
    net.acoustic = voice.acoustic
    net.readers = nn.ModuleList([other, voice.text] if net.index else [voice.text, other])
    net.gates = nn.ModuleList(_restore(deepcopy(reader.gate), state, sha)
                              for reader, state, sha in zip(net.readers, blob["gates"], source["gate_sha256"],
                                                            strict=True))
    with torch.random.fork_rng(devices=[]):
        # Four neighboring words from each of the two readers.
        chooser = meaning_fit.build(8 * voice.text.characters.embedding_dim).float()
    net.chooser = _restore(chooser, blob["chooser"], source["chooser_sha256"])
    return net.requires_grad_(False).eval()
