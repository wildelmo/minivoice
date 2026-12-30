"""Speak each sentence in one decoder call."""

import torch

from . import acoustic_data, acoustic_model, letter_text, preview, sentences
from .phonemes import INVENTORY


INSIDE = 110  # preview.passages marks a break inside a sentence with this pause.
LONGEST = 300  # Characters, about 17 seconds. 99% of the training clips are under 18.6 seconds.


def _count(text):
    return len(sentences._words(text))


def _split(text, letters):
    """Divide an overlong sentence after the punctuation or word nearest its middle."""
    if len(text) <= LONGEST:
        return [(text, letters)]
    spaces = [i for i, c in enumerate(text) if c == " " and _count(text[:i]) and _count(text[i:])]
    marks = [i for i in spaces if text[i - 1] in ",;:" and len(text) / 5 < i < len(text) * 4 / 5]
    cut = min(marks or spaces, key=lambda i: abs(i - len(text) / 2))
    left, right, n = text[:cut], text[cut + 1:], _count(text[:cut])
    return _split(left, [k for k in letters if k < n]) + _split(right, [k - n for k in letters if k >= n])


def passages(text):
    """Pair each spoken stretch with the positions of its spelled letters."""
    whole, words, letters = [], [], []
    for part, positions in letter_text.passages(text):
        before = _count(" ".join(words))
        words.append(part.text)
        letters += [before + k for k in positions]
        if part.pause_ms != INSIDE:
            whole.append((" ".join(words), letters, part.pause_ms))
            words, letters = [], []
    result = []
    for text, letters, pause in whole:
        pieces = _split(text, letters)
        for i, (piece, positions) in enumerate(pieces):
            segments = tuple(acoustic_data._segments(piece))
            wait = pause if i + 1 == len(pieces) else INSIDE
            # A lone word such as "oh!" is too short to speak by itself.
            if _count(piece) == 1 and result and result[-1][0].pause_ms not in (INSIDE, 420):
                last, earlier = result[-1]
                if len(last.text) + len(piece) < LONGEST:
                    joined = " ".join((last.text, piece))
                    result[-1] = (preview.Passage(joined, last.segments + segments, wait),
                                  earlier + tuple(_count(last.text) + k for k in positions))
                    continue
            result.append((preview.Passage(piece, segments, wait), tuple(positions)))
    return result


def _starts(ids):
    """First token of every word. Boundary tokens inherit the word on their left."""
    edge = [INVENTORY[i] in " .,!?" for i in ids.tolist()]
    return [i for i, e in enumerate(edge) if not e and (i == 0 or edge[i - 1])]


@torch.inference_mode()
def condition(voice, part, words):
    """Give words beside a 96-character window edge the context on both sides of it."""
    reader = voice.readers[voice.index]
    ids, vectors, _ = acoustic_model.condition(reader, part.text, words, segments=part.segments)
    if len(part.segments) == 1:
        return ids, vectors
    starts = _starts(ids)
    if len(starts) != len(words):
        raise ValueError("words and sounds do not line up")
    vectors, ends = vectors.clone(), [*starts[1:], len(ids)]
    spans, edge = [(m.start(), m.end()) for m in sentences._words(part.text)], 0
    for segment in part.segments[:-1]:
        edge += _count(segment)
        if segment[-1] in ".!?":
            continue
        # Grow one window outward from the edge, keeping both sides about equal.
        a = b = edge
        while True:
            left = a > 0 and spans[b - 1 if b > a else b][1] - spans[a - 1][0] <= sentences.MAX_CHARS - 2
            right = b < len(spans) and spans[b][1] - spans[a if b > a else b][0] <= sentences.MAX_CHARS - 2
            if not (left or right):
                break
            if left and (not right or edge - a <= b - edge):
                a -= 1
            else:
                b += 1
        text = part.text[spans[a][0]:spans[b - 1][1]]
        if sentences._BREAK.search(text):
            continue
        near_ids, near, _ = acoustic_model.condition(reader, text, words[a:b], segments=(text,))
        near = near[_starts(near_ids)]
        for i in range((a + edge) // 2, (edge + b + 1) // 2):
            vectors[starts[i]:ends[i]] = near[i - a]
    return ids, vectors
