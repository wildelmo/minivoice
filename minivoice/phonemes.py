"""A project-authored English lexicon and deterministic spelling fallback."""

from functools import lru_cache
from pathlib import Path
import re

from .normalize import normalize

VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split()
CONSONANTS = "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split()
BASE = set(VOWELS + CONSONANTS)
INVENTORY = ["<pad>", " ", ".", ",", "!", "?"] + CONSONANTS + [
    v + s for v in VOWELS for s in "012"]
PHONE_ID = {symbol: i for i, symbol in enumerate(INVENTORY)}
LETTERS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", (
    "EY1", "B IY1", "S IY1", "D IY1", "IY1", "EH1 F", "JH IY1",
    "EY1 CH", "AY1", "JH EY1", "K EY1", "EH1 L", "EH1 M", "EH1 N",
    "OW1", "P IY1", "K Y UW1", "AA1 R", "EH1 S", "T IY1", "Y UW1",
    "V IY1", "D AH1 B AH0 L Y UW0", "EH1 K S", "W AY1", "Z IY1"), strict=True))
DIGRAPHS = dict(pair.split(":") for pair in (
    "tion:SH_AH_N sion:ZH_AH_N tch:CH igh:AY dge:JH ch:CH sh:SH th:TH ng:NG ph:F "
    "ck:K wh:W qu:K_W ee:IY ea:IY oo:UW ai:EY ay:EY oa:OW ow:AW ou:AW oi:OY oy:OY "
    "au:AO aw:AO ar:AA_R or:AO_R er:ER ir:ER ur:ER").split())
SINGLE = dict(zip("abcdefghijklmnopqrstuvwxyz",
                  "AE B K D EH F G HH IH JH K L M N AA P K R S T AH V W K_S Y Z".split(), strict=True))


@lru_cache(maxsize=1)
def lexicon():
    result = {}
    for file in sorted(Path(__file__).parent.glob("lexicon*.txt")):
        for line in file.read_text(encoding="utf8").splitlines():
            word, *phones = line.split()
            if (word in result or not re.fullmatch("[a-z]+(?:'[a-z]+)*", word)
                    or not phones or not all(p in PHONE_ID and p[0].isalpha() for p in phones)):
                raise ValueError(f"invalid or duplicate pronunciation in {file.name} for {word}")
            result[word] = tuple(phones)
    if not result:
        raise ValueError("missing English dictionary")
    return result


def suffix(phones, ending):
    final = phones[-1]
    if ending == "ed":
        return ("IH0", "D") if final in {"T", "D"} else (
            "T" if final in {"P", "K", "F", "S", "SH", "CH", "TH"} else "D",)
    if ending == "ing":
        return ("IH0", "NG")
    if final in {"S", "Z", "SH", "CH", "ZH", "JH"}:
        return ("IH0", "Z")
    return ("S" if final in {"P", "T", "K", "F", "TH"} else "Z",)


def spell(word):
    """Use transparent rescue rules for unknown English spellings. Flag for review."""
    w = word.replace("'", "")
    if w.startswith(("kn", "wr", "gn")):
        w = w[1:]
    if w.endswith("mb"):
        w = w[:-1]
    phones = []
    i = 0
    stressed = False
    while i < len(w):
        c = w[i]
        key = next((k for k in DIGRAPHS if w.startswith(k, i)), None)
        if key:
            value = DIGRAPHS[key]
            i += len(key)
        else:
            if i and i == len(w) - 1 and c == "e" and stressed:
                break
            value = SINGLE[c]
            if c == "c" and w[i+1:i+2] in {"e", "i", "y"}:
                value = "S"
            if c == "y" and i == len(w) - 1:
                value = "IY"
            if i == len(w) - 3 and w.endswith("e") and c in "aeiou" and w[i+1] not in "aeiou":
                value = dict(a="EY", e="IY", i="AY", o="OW", u="UW")[c]
            i += 1
            if i < len(w) and c == w[i] and c not in "aeiou":
                i += 1
        for phone in value.split("_"):
            if phone in VOWELS:
                phone += "0" if stressed else "1"
                stressed = True
            phones.append(phone)
    if not stressed:
        return tuple(p for c in w.upper() for p in LETTERS[c].split())
    return tuple(phones)


def pronounce(words, i):
    token = words[i]
    if token in ".,?!":
        return (token,), "punctuation"
    if len(token) == 1 and token != "a":
        return tuple(LETTERS[token.upper()].split()), "letter"
    left = words[i-1].lower() if i else ""
    right = words[i+1].lower() if i+1 < len(words) else ""
    if token == "read" and (left in {"have", "had", "has", "already"} or
                            "yesterday" in words[i+1:i+6]):
        return ("R", "EH1", "D"), "context"
    if token == "project" and left in {"to", "can", "will", "we'll"}:
        return ("P", "R", "AH0", "JH", "EH1", "K", "T"), "context"
    if token == "record":
        if left in {"to", "will", "we'll", "can", "please", ""}:
            return ("R", "IH0", "K", "AO1", "R", "D"), "context"
        return ("R", "EH1", "K", "ER0", "D"), "context"
    if token == "live":
        return (("L", "AY1", "V") if right in {"demo", "preview", "stream", "show", "video"}
                else ("L", "IH1", "V")), "context"
    if token == "close":
        return (("K", "L", "OW1", "S") if right in {"to", "attention", "call", "friend"}
                else ("K", "L", "OW1", "Z")), "context"
    if token == "use" and left in {"a", "the", "in", "its"}:
        return ("Y", "UW1", "S"), "context"
    if token == "the" and right in lexicon() and lexicon()[right][0][:-1] in VOWELS:
        return ("DH", "IY0"), "context"
    if token in lexicon():
        return lexicon()[token], "dictionary"
    for ending in ("'s", "ing", "ed", "s", "es"):
        if token.endswith(ending):
            stem = token[:-len(ending)]
            options = [stem]
            if ending in {"ed", "ing"}:
                options.append(stem+"e")
                if len(stem) > 1 and stem[-1] == stem[-2]:
                    options.append(stem[:-1])
            for base in options:
                if base in lexicon():
                    pronunciation = lexicon()[base]
                    return pronunciation + suffix(pronunciation, ending), "inflection"
    return spell(token), "spelling"


def analyze(text):
    words = normalize(text)
    return [(word, *pronounce(words, i)) for i, word in enumerate(words)]


def phonemes(text):
    symbols = []
    for _, phones, source in analyze(text):
        if symbols and source != "punctuation" and symbols[-1] not in ".,?!":
            symbols.append(" ")
        symbols.extend(phones)
    return symbols


def phone_ids(text):
    return [PHONE_ID[p] for p in phonemes(text)]
