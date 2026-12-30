"""Restore the packed RC1 voice, including its letter-name head."""

from io import BytesIO
import torch
from torch import nn

from . import combined_pack, switch_pack
from .formats import digest, encode


MAGIC = b"MiniVoice2-letter-v1\n"


def _architecture(head):
    # Include parameterless layers and settings that state_dict does not capture.
    return digest(encode([(name, type(m).__module__, type(m).__qualname__, m.extra_repr())
                          for name, m in head.named_modules()]))


def _parent(packed, expected):
    if (type(packed) is not torch.Tensor or packed.dtype != torch.uint8 or packed.ndim != 1
            or packed.device.type != "cpu" or packed.layout != torch.strided or not packed.is_contiguous()):
        raise ValueError("invalid embedded combined voice")
    raw = memoryview(packed.numpy())
    magic = combined_pack.MAGIC
    start = len(magic) + 32
    if (digest(raw) != expected or raw[:len(magic)] != magic
            or raw[len(magic):start].hex() != digest(raw[start:])):
        raise ValueError("changed parent voice or invalid combined header")
    payload = torch.load(BytesIO(raw[start:]), map_location="cpu", weights_only=True)
    return combined_pack._build(payload)


def _build(blob):
    from .letter_head import build

    if not isinstance(blob, dict) or blob.keys() != {"source", "checkpoint_sha256", "parent", "letter_head"}:
        raise ValueError("invalid letter voice metadata")
    source = blob["source"]
    if (not isinstance(source, dict) or source.keys() != {"parent_sha256", "letter_sha256", "architecture_sha256"}
            or not all(map(switch_pack._hash, source.values()))
            or blob["checkpoint_sha256"] != digest(encode(source))):
        raise ValueError("invalid letter voice lineage")
    voice = _parent(blob["parent"], source["parent_sha256"])
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        head = build(voice.readers[0].characters.embedding_dim).float()
    if type(head) is not nn.Sequential or _architecture(head) != source["architecture_sha256"]:
        raise ValueError("different letter head architecture")
    voice.letter_head = combined_pack._restore(head, blob["letter_head"], source["letter_sha256"])
    return voice.requires_grad_(False).eval()


def load(path, *, expected_sha256):
    """Restore the complete CPU voice without reading any parent or training files."""
    return _build(combined_pack._read(path, expected_sha256, MAGIC))
