"""Load the RC2 voice and read English text aloud."""

from io import BytesIO
import json
from pathlib import Path
import re
import wave

import torch

from . import data, finisher, forms, letter_pack, letter_preview, signal, text as split
from .formats import RATE


LIMIT = 20000
MODELS = Path(__file__).resolve().parents[1] / "models"


def tidy(text):
    """Undo hard-wrapped lines and book typography that is not spoken."""
    text = re.sub(r"\s*(?:—|--+|–(?=\D))\s*", ", ", text.replace("\r", "")).replace("_", "").replace("…", ".")
    text = re.sub(r",\s*([,.!?;:])", r"\1", text)
    blocks = []
    for block in re.split(r"\n\s*\n", text):
        lines = [" ".join(s.split()) for s in block.split("\n") if s.strip()]
        wrapped = len(lines) > 1 and sum(len(s) > 45 for s in lines[:-1]) * 2 > len(lines) - 1
        blocks += [" ".join(lines)] if wrapped else lines
    return [b for b in blocks if re.search("[A-Za-z0-9]", b)]


def plan(text):
    if not isinstance(text, str) or not text.strip() or len(text) > LIMIT:
        raise ValueError(f"Use 1 to {LIMIT:,} characters.")
    items = []
    for block in tidy(text):
        try:
            items += split.passages(block)
        except ValueError as error:
            raise ValueError(f"Cannot read this paragraph: {block[:80]} ({error})") from error
    if not items:
        raise ValueError("No readable English text.")
    return items


def wav_bytes(samples):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", ""))
        output.writeframes(signal.pcm16(samples))
    return buffer.getvalue()


def _finisher(path, sha):
    """Restore one finisher file with a known digest."""
    state = torch.load(BytesIO(data.verified(path, sha)), map_location="cpu", weights_only=True)
    if state["format"] != finisher.FORMAT:
        raise ValueError("incompatible finisher")
    net = finisher.Finisher(state["hidden"], use_source=state["use_source"],
                            onset=state.get("onset", finisher.ONSET))
    net.load_state_dict(state["model"], strict=True)
    return net.requires_grad_(False).eval()


class Speaker:
    def __init__(self, models=MODELS):
        models = Path(models)
        files = json.loads((models / "manifest.json").read_text("utf8"))
        path = lambda name: (models / name, files[name]["sha256"])
        voice, sha = path("voice.bin")
        self.voice = letter_pack.load(voice, expected_sha256=sha)
        self.net = _finisher(*path("finisher.pt"))
        self.forms = forms.unpack(*path("forms.pt"))

    @torch.inference_mode()
    def part(self, passage, letters):
        """Speak one passage and return its samples and readings."""
        voice = self.voice
        words = self.forms.apply(voice, passage.segments, letter_preview.read(voice, passage, letters))
        ids, vectors = split.condition(voice, passage, words)
        return signal.synthesize(finisher.finish(self.net, finisher.states(voice.acoustic, ids, vectors))), words

    def wav(self, text):
        """Return a complete mono 16-bit WAV file as bytes."""
        return render(self, text)[0]


def render(speaker, text, stopped=None):
    """Return the WAV bytes with the start, end and readings of each passage."""
    items, audio, parts, at = plan(text), [], [], 0
    for i, (passage, letters) in enumerate(items):
        if stopped is not None and stopped.is_set():
            raise ValueError("Stopped.")
        samples, words = speaker.part(passage, letters)
        parts.append(dict(start=at / RATE, end=(at + len(samples)) / RATE, text=passage.text, words=words))
        pause = int(passage.pause_ms * RATE / 1000) if i + 1 < len(items) else 0
        audio += [samples, torch.zeros(pause)]
        at += len(samples) + pause
    return wav_bytes(torch.cat(audio)), parts
