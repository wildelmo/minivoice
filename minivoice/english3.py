"""Third English frontend. Reuse phones2 readings and keep its dictionaries frozen."""

from functools import lru_cache
from pathlib import Path
import re

from . import expanded
from .phonemes import PHONE_ID, lexicon


@lru_cache(maxsize=1)
def extra():
    """Only the additions to phones2, with no shadowing of earlier entries."""
    result = {}
    for line in Path(__file__).with_name("english3.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if len(fields) < 2:
            raise ValueError("missing English pronunciation")
        word, *sounds = fields
        if (word in lexicon() or word in expanded.extra() or word in result
                or not re.fullmatch(r"[a-z]+(?:'[a-z]+)*", word)
                or not all(p in PHONE_ID and p[0].isalpha() for p in sounds)):
            raise ValueError(f"invalid English pronunciation for {word}")
        result[word] = tuple(sounds)
    return result


def _technical(text):
    # Spaced initialisms beginning with A would otherwise start with an article.
    text = re.sub(r"\bA\s+(?:P\s+I|W\s+S|I)\b", lambda m: "".join(m[0].split()), text)
    text = re.sub(r"\bGraphQL\b", "graph Q L", text, flags=re.I)
    text = re.sub(r"\bOpenID\b", "open I D", text, flags=re.I)
    text = re.sub(r"\bCtrl\b", "control", text, flags=re.I)
    text = re.sub(r"\b(?:ci/cd|npm|pwd|utc|csv|md|png|cd|ci)\b",
                  lambda m: " ".join(m[0].upper().replace("/", "")), text, flags=re.I)
    # These spoken spellings refer to single entries in the pronunciation dictionary.
    text = re.sub(r"\bpost\s+gress\s+Q\s+L\b", "PostgreSQL", text, flags=re.I)
    return re.sub(r"\bengine\s+X\b", "Nginx", text, flags=re.I)


def normalize(text):
    return expanded.normalize(_technical(text))


_VERB_LEFT = {"to", "can", "could", "will", "would", "should", "must", "please",
              "let's", "I", "we", "you", "they", "we'll", "i'll"}
_DETERMINERS = {"a", "an", "the", "my", "our", "your", "its", "this", "that", "their"}
_ALIASES = {"sammul": "saml", "sammel": "saml", "jason": "json", "yammel": "yaml"}


def _context(words, i):
    word = words[i]
    left = words[i - 1] if i else ""
    right = words[i + 1] if i + 1 < len(words) else ""
    if word == "record" and left in _VERB_LEFT:
        return "R IH0 K AO1 R D"
    if word == "read" and left.endswith("'ve"):
        return "R EH1 D"
    if word == "close" and (right in {"enough", "view", "look"}
                            or left in {"get", "stay", "too"}
                            or (left == "that" and right in {"", ".", "?", "!", ","})
                            or (right == "up" and left in _DETERMINERS)):
        return "K L OW1 S"
    if word == "export" and left in _DETERMINERS | {"current", "last", "next"}:
        return "EH1 K S P AO2 R T"
    if word == "estimate" and (left in _VERB_LEFT or right in _DETERMINERS):
        return "EH1 S T AH0 M EY2 T"
    if word == "separate" and (left in _VERB_LEFT or right in _DETERMINERS
                               or (i >= 3 and words[i - 3] in {"as", "when"}
                                   and words[i - 2] in _DETERMINERS)):
        return "S EH1 P ER0 EY2 T"


def analyze(text):
    result = expanded.analyze(_technical(text))
    words = [w for w, _, _ in result]
    for i, (word, _, source) in enumerate(result):
        override = _context(words, i)
        if override:
            result[i] = word, tuple(override.split()), "context"
        elif source == "spelling" and word in _ALIASES:
            result[i] = word, lexicon()[_ALIASES[word]], "alias"
        elif source == "spelling" and word in extra():
            result[i] = word, extra()[word], "supplement"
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
