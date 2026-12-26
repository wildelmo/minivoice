"""Second English frontend. Keep the first pilot's spelling and token IDs intact."""
from functools import lru_cache
from pathlib import Path
import re

from .normalize import normalize as basic
from .phonemes import PHONE_ID, lexicon, pronounce


@lru_cache(maxsize=1)
def extra():
    result = {}
    for line in Path(__file__).with_name("extended.txt").read_text(encoding="utf-8").splitlines():
        word, *sounds = line.split()
        if (word in lexicon() or word in result or not sounds or
                not re.fullmatch(r"[a-z]+(?:'[a-z]+)*", word) or
                not all(p in PHONE_ID and p[0].isalpha() for p in sounds)):
            raise ValueError(f"invalid supplementary pronunciation for {word}")
        result[word] = tuple(sounds)
    return result


def normalize(text):
    text = text.replace("&&", " double ampersand ").replace("../", " dot dot slash ")
    text = re.sub(r"\b(\d+):(\d)\b", r"\1 to \2", text)
    text = re.sub(r"\bNode\.js\b", "Node J S", text, flags=re.I)
    text = re.sub(r"\bport 443\b", "port four forty three", text, flags=re.I)
    text = re.sub(r"\bport is 443\b", "port is four forty three", text, flags=re.I)
    text = re.sub(r"(\b(?:in|since|until|during)|,) 20([1-3]\d)\b", r"\1 twenty \2", text, flags=re.I)
    return basic(text)


def analyze(text):
    words = normalize(text)
    result = []
    for i, word in enumerate(words):
        sounds, source = pronounce(words, i)
        if word == "live" and i > 0 and words[i-1] in {"went", "go", "goes", "going", "streaming"}:
            sounds, source = ("L", "AY1", "V"), "context"
        if source == "spelling" and word in extra():
            sounds, source = extra()[word], "supplement"
        result.append((word, sounds, source))
    return result


def phonemes(text):
    result = []
    for _, phones, source in analyze(text):
        if result and source != "punctuation" and result[-1] not in ".,?!":
            result.append(" ")
        result.extend(phones)
    return result


def phone_ids(text):
    return [PHONE_ID[s] for s in phonemes(text)]
