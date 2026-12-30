"""Divide text into passages with pauses."""

from dataclasses import dataclass
import re

from . import acoustic_data, normalize, sentences


@dataclass(frozen=True)
class Passage:
    text: str
    segments: tuple[str, ...]
    pause_ms: int


def _spoken(sentence):
    """Keep punctuation and apostrophes. Expand written numbers and symbols."""
    value = acoustic_data._normalize(sentence)
    if not re.fullmatch(r"[A-Za-z ,.!?':;]+", value) or any(
            t in normalize.TERMS or t in normalize.INITIALS for t in re.findall(r"[A-Za-z]+", value)):
        value = re.sub(r" ([,.?!])", r"\1", " ".join(normalize.normalize(sentence)))
    if not sentences._words(value):
        raise ValueError(f"no speakable words in {sentence!r}")
    return value


def passages(text):
    """Separate breath groups from the shorter windows seen by the text encoder."""
    if not text.strip():
        raise ValueError("expected English text")
    paragraphs = [s.strip() for s in text.splitlines() if s.strip()]
    result = []
    for paragraph in paragraphs:
        for raw in sentences._BREAK.split(paragraph):
            if not raw.strip():
                continue
            spoken = _spoken(raw)
            chunks = acoustic_data._segments(spoken)
            # Shorter windows get concatenated inside a single decoder call.
            # Bound the number of acoustic frames needed for long passages.
            for i in range(0, len(chunks), 2):
                group = tuple(chunks[i:i+2])
                result.append(Passage(" ".join(group), group, 110 if i + 2 < len(chunks) else 180))
        if result:
            item = result[-1]
            result[-1] = Passage(item.text, item.segments, 420)
    if not result:
        raise ValueError("no speakable passages")
    return result
