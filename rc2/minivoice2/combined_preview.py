"""Read a passage with both readers."""

import torch

from . import combined_reader, sentences


@torch.inference_mode()
def readings(voice, segments):
    """Keep each occurrence's original spelling and position within its encoder window."""
    if not segments or isinstance(segments, str):
        raise ValueError("expected a sequence of text segments")
    words = []
    for text in segments:
        matches = sentences._words(text)
        if not matches or len(text) > sentences.MAX_CHARS:
            raise ValueError("expected a short segment containing words")
        rows = [dict(word=m[0].lower(), text=text, offset=m.start()) for m in matches]
        phones = combined_reader.predict(voice, rows)
        words.extend([[m[0], p] for m, p in zip(matches, phones, strict=True)])
    return words
