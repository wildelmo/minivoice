"""Choose between two readings of words such as "tears" from the sentence around them.

Only the listed spellings can change."""

from io import BytesIO
from pathlib import Path
import torch
from torch import nn

from . import data, meaning_features, sentences


# One reading fits every meaning in ordinary use. RC1 gets these common words wrong.
FIXED = {"says": "S EH1 Z", "wounds": "W UW1 N D Z", "houses": "HH AW1 Z IH0 Z"}
UNCHANGED = {"estimates"}  # RC1 read more of its test sentences correctly.
WIDTH = 64
KEYS = ("sentence", "neighbors")


def features(voice, examples):
    """The target's vectors and those of its two neighbors on each side, from both encoders."""
    parts = meaning_features.features(voice.readers, examples)
    return torch.cat([parts[k] for k in KEYS], 1)


def build(width):
    return nn.Sequential(nn.LayerNorm(width, elementwise_affine=False), nn.Dropout(.3),
                         nn.Linear(width, WIDTH), nn.GELU(), nn.Dropout(.3), nn.Linear(WIDTH, 1))


def score(nets, x):
    return sum(net(x).squeeze(1) for net in nets) / len(nets)


def window(text, spans, i):
    """Use as much of the sentence as the encoder accepts, centered on word i."""
    a, b = i, i + 1
    while True:
        left = a > 0 and spans[b - 1][1] - spans[a - 1][0] < sentences.MAX_CHARS
        right = b < len(spans) and spans[b][1] - spans[a][0] < sentences.MAX_CHARS
        if not (left or right):
            break
        if left and (not right or i - a <= b - 1 - i):
            a -= 1
        else:
            b += 1
    end = spans[b - 1][1]
    if b == len(spans):  # Keep closing punctuation, as in practice.
        end = min(len(text), spans[a][0] + sentences.MAX_CHARS)
    return dict(text=text[spans[a][0]:end], word=text[slice(*spans[i])].lower(), offset=spans[i][0] - spans[a][0])


class Forms:
    def __init__(self, pairs, nets):
        self.pairs, self.nets = pairs, nets

    @torch.inference_mode()
    def apply(self, voice, segments, words):
        """Return the same readings except for listed spellings."""
        words, chosen, first = [list(w) for w in words], [], 0
        # Read whole sentences, not the 96-character pieces they were divided into.
        text = " ".join(segments)
        for sentence in sentences._BREAK.split(text):
            spans = [m.span() for m in sentences._words(sentence)]
            for i, span in enumerate(spans):
                word = sentence[slice(*span)].lower()
                if words[first + i][0].lower() != word:
                    raise ValueError("words and readings do not line up")
                if word in FIXED:
                    words[first + i][1] = FIXED[word]
                elif word in self.pairs and word not in UNCHANGED:
                    chosen.append((first + i, window(sentence, spans, i)))
            first += len(spans)
        if chosen:
            scores = score(self.nets, features(voice, [row for _, row in chosen]))
            for (i, row), value in zip(chosen, scores.tolist(), strict=True):
                words[i][1] = self.pairs[row["word"]][value > 0]
        return words


def unpack(path, sha):
    state = torch.load(BytesIO(data.verified(Path(path), sha)), map_location="cpu", weights_only=True)
    nets = []
    for values in state["nets"]:
        net = build(values["2.weight"].size(1))
        net.load_state_dict(values)
        nets.append(net.requires_grad_(False).eval())
    return Forms(state["pairs"], nets)
