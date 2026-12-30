"""Divide sentences into windows the text encoders accept."""

import re

from . import annotated


WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*")


def _normalize(spoken):
    # Keep the reviewed reading, including expansions of symbols and numbers.
    table = str.maketrans({"’": "'", "-": " ", "“": "", "”": "", '"': ""})
    return " ".join(spoken.translate(table).split())


def _segments(text):
    """Stay within the text encoder limit without splitting a word or the audio."""
    chunks = []
    for sentence in annotated._BREAK.split(text):
        while len(sentence) > 96:
            pos = max(sentence.rfind(mark, 0, 97) for mark in (", ", "; ", ": "))
            cut = pos + 1 if pos >= 40 else sentence.rfind(" ", 0, 97)
            if cut <= 0:
                raise ValueError("cannot segment a word longer than 96 characters")
            chunks.append(sentence[:cut])
            sentence = sentence[cut + 1:]
        chunks.append(sentence)
    if " ".join(chunks) != text or not all(WORD.search(s) and len(s) <= 96 for s in chunks):
        raise ValueError("incomplete speech segmentation")
    return chunks
