"""Attach the spelling scorer and rank pronunciations."""

import re
import torch

from . import beam, rescore
from .model import decode


def configure(reader, spec):
    if (not isinstance(spec, dict) or set(spec) - {"scope"} != {"width", "weight", "beam", "sha256"}
            or spec.get("scope", "all") not in ("all", "validated")
            or type(spec["width"]) is not int or not 2 <= spec["width"] <= 256
            or spec["width"] % 2 or type(spec["weight"]) is not float
            or spec["weight"] not in rescore.WEIGHTS[1:] or spec["beam"] != beam.WIDTH
            or not isinstance(spec["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", spec["sha256"])):
        raise ValueError("invalid pronunciation head")
    reader.ranker = rescore.Scorer(spec["width"])
    reader.rank_weight = spec["weight"]
    reader.rank_scope = spec.get("scope", "all")


@torch.inference_mode()
def labels(reader, words, scores, steps):
    """Use the learned likelihood only on the unassisted reading path."""
    if reader.rank_scope == "validated":
        # The weight was chosen on single ASCII spellings of 6–22 letters.
        # Keep the sentence reader's choices for short forms and contractions.
        eligible = [i for i, w in enumerate(words) if re.fullmatch("[A-Za-z]{6,22}", w)]
        result = [" ".join(p) for p in decode(scores, steps)]
        if eligible:
            ranked = _rank(reader, [words[i] for i in eligible], scores[eligible], steps[eligible])
            for i, pronunciation in zip(eligible, ranked, strict=True):
                result[i] = pronunciation
        return result
    return _rank(reader, words, scores, steps)


def _rank(reader, words, scores, steps):
    beams = beam._search([(scores, steps)])
    candidates = [[item for item in options if item[0]] for options in beams]
    if not all(candidates):
        raise ValueError("no nonempty pronunciation in the candidate set")
    options = rescore.score_beams(reader.ranker, words, candidates)
    return rescore.predictions(options, reader.rank_weight)
