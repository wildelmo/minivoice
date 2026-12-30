"""Read a passage, with letter names at the marked positions."""

import torch

from . import combined_preview, letter_head


@torch.inference_mode()
def read(voice, part, positions):
    words = combined_preview.readings(voice, part.segments)
    if positions:
        letters = [words[i][0].upper() for i in positions]
        if any(len(c) != 1 for c in letters):
            raise ValueError("expected isolated letters")
        labels = letter_head.predict(voice.letter_head, voice.readers[voice.index], "".join(letters))
        for i, label in zip(positions, labels, strict=True):
            words[i][1] = label
    return words
