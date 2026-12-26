"""Load the CPU models and synthesize an utterance using text alone."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch
from torch import nn

from .acoustic import Acoustic
from .detail import Detail, apply_shape
from .english5 import phone_ids
from .int8 import pack
from .lowband import LowBand, combine
from .prosody import Prosody, context, controls
from .signal import synthesize

MODELS = Path(__file__).resolve().parent.parent / "models"


class Voice(nn.Module):
    def __init__(self, frontend, width, seeds, sound_width=192, shared=True, question_types=False):
        super().__init__()
        if frontend not in ("phones2", "phones3", "phones4") or seeds < 1:
            raise ValueError("unsupported harmonic configuration")
        self.frontend = frontend
        self.question_types = question_types
        self.sound = Acoustic(sound_width)
        self.pitch = nn.ModuleList(Prosody(width, shared=shared, question_types=question_types)
                                   for _ in range(seeds))
        self.timing = nn.ModuleList(Prosody(width, question_types=question_types)
                                    for _ in range(seeds)) if shared else None

    def predict_line(self, ids):
        return self.predict(ids[None], context(ids, self.question_types)[None])[0]

    def predict(self, ids, positions):
        pitch = torch.stack([model(ids, positions) for model in self.pitch]).mean(0)
        if self.timing is None:
            return pitch
        timing = torch.stack([model(ids, positions) for model in self.timing]).mean(0)
        return torch.cat((timing[..., :1], pitch[..., 1:]), dim=-1)


def verified(path):
    """Check the published file size and SHA-256 digest before using an asset."""
    entry = json.loads((MODELS / "manifest.json").read_text(encoding="utf8"))[path.relative_to(MODELS).as_posix()]
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if entry["sha256"] != digest or path.stat().st_size != entry["bytes"]:
        raise ValueError(f"Model asset changed: {path.name}")
    return entry["bytes"]


def load(folder, quantized, detail):
    """Allocate only the requested components. No training state or original audio."""
    with torch.device("meta"):
        nets = [Voice("phones4", 128, 3, 192), LowBand(256)]
        if detail:
            nets.append(Detail())
        if quantized:
            for net in nets:
                pack(net)
    path = folder / "weights.pt"
    verified(path)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    states = [weights["voice"], weights["decoder"]]
    if detail:
        path = folder / "detail.pt"
        verified(path)
        states.append(torch.load(path, map_location="cpu", weights_only=True))
    for net, state in zip(nets, states, strict=True):
        expected = net.state_dict()
        if any(k not in expected or v.dtype != expected[k].dtype for k, v in state.items()):
            raise ValueError("Unexpected weight type")
        net.load_state_dict(state, assign=True)
        net.eval().requires_grad_(False)
    return nets[0], nets[1], nets[2] if detail else None


@torch.inference_mode()
def speak(base, decoder, branch, text):
    ids = torch.tensor(phone_ids(text), dtype=torch.long)
    if not 1 <= len(ids) <= 512:
        raise ValueError("Use a shorter sentence.")
    d, v, hz = controls(base.predict_line(ids))
    durations = torch.from_numpy(d)
    voiced = torch.from_numpy(v)
    lf = torch.tensor(np.log2(hz), dtype=torch.float32)
    args = ids[None], durations[None], voiced.float()[None], lf[None]
    upper = base.sound(*args)[0][0]
    lower = decoder.predict(*args)[0]
    spec = combine(upper, lower)
    if branch is not None:
        spec = apply_shape(branch, spec, dict(ids=ids, d=durations, v=voiced, lf=lf))
    return synthesize(spec)
