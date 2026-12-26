"""Pronounce ambiguous words using their sentence context, without a reference recording."""
from functools import lru_cache
from pathlib import Path
import re

from . import english3, expanded
from .phonemes import PHONE_ID, lexicon


@lru_cache(maxsize=1)
def extra():
    entries = {}
    for line in Path(__file__).with_suffix(".txt").read_text(encoding="utf8").splitlines():
        word, *phones = line.split()
        if (word in entries or word in lexicon() or word in expanded.extra() or word in english3.extra()
                or not re.fullmatch(r"[a-z]+(?:'[a-z]+)*", word) or not phones
                or not all(p in PHONE_ID and p[0].isalpha() for p in phones)):
            raise ValueError(f"invalid English pronunciation for {word}")
        entries[word] = tuple(phones)
    return entries


# First reading is nominal, second verbal. Different stress changes the vowel too.
STRESS = {
    "record": ("R EH1 K ER0 D", "R IH0 K AO1 R D"),
    "project": ("P R AA1 JH EH0 K T", "P R AH0 JH EH1 K T"),
    "object": ("AA1 B JH EH0 K T", "AH0 B JH EH1 K T"),
    "present": ("P R EH1 Z AH0 N T", "P R IH0 Z EH1 N T"),
    "permit": ("P ER1 M IH2 T", "P ER0 M IH1 T"),
    "export": ("EH1 K S P AO2 R T", "IH0 K S P AO1 R T"),
    "import": ("IH1 M P AO2 R T", "IH0 M P AO1 R T"),
    "address": ("AE1 D R EH2 S", "AH0 D R EH1 S"),
    "separate": ("S EH1 P ER0 AH0 T", "S EH1 P ER0 EY2 T"),
    "conduct": ("K AA1 N D AH0 K T", "K AH0 N D AH1 K T"),
    "conflict": ("K AA1 N F L IH0 K T", "K AH0 N F L IH1 K T"),
    "console": ("K AA1 N S OW2 L", "K AH0 N S OW1 L"),
    "contract": ("K AA1 N T R AE2 K T", "K AH0 N T R AE1 K T"),
    "increase": ("IH1 N K R IY2 S", "IH0 N K R IY1 S"),
    "decrease": ("D IY1 K R IY2 S", "D IH0 K R IY1 S"),
    "attribute": ("AE1 T R AH0 B Y UW2 T", "AH0 T R IH1 B Y UW0 T"),
    "insert": ("IH1 N S ER2 T", "IH0 N S ER1 T"),
    "estimate": ("EH1 S T AH0 M AH0 T", "EH1 S T AH0 M EY2 T"),
    "duplicate": ("D UW1 P L AH0 K AH0 T", "D UW1 P L AH0 K EY2 T"),
    "alternate": ("AO1 L T ER0 N AH0 T", "AO1 L T ER0 N EY2 T"),
}
SUBJECT = set("i you we they i'll we'll you'll they'll i'd we'd you'd they'd".split())
AUX = SUBJECT | set("let's please can could should might must would will may didn't don't never".split())
DET = set("a an the any each this that these those its my your our their his her every another".split())
START = {"", ".", "!", "?", ","}


def nearby(words, i):
    """Limit the meaning clues to the current phrase."""
    context = set()
    for side in (words[max(i - 6, 0):i][::-1], words[i + 1:i + 7]):
        for word in side:
            if word in START:
                break
            context.add(word)
    return context


def reading(words, i):
    w = words[i]
    left = words[i - 1] if i else ""
    right = words[i + 1] if i + 1 < len(words) else ""
    before = words[max(0, i - 4):i]
    after = words[i + 1:i + 6]
    if w == "bass":
        fish = {"fish", "fishing", "pond", "lake", "caught", "catch", "striped",
                "largemouth", "smallmouth", "sea", "angler"}
        return "B AE1 S" if fish & nearby(words, i) else "B EY1 S"
    if w == "bow":
        tied = {"tie", "tied", "ribbon", "knot", "hair", "arrow", "arrows", "string",
                "violin", "cello", "archery", "gift", "shoelaces", "ties", "lace"}
        return "B OW1" if tied & nearby(words, i) else "B AW1"
    if w == "tear":
        eye = {"eye", "eyes", "cheek", "face", "cry", "crying", "tears", "wiped", "rolling"}
        return "T IY1 R" if eye & nearby(words, i) else "T EH1 R"
    if w == "content":
        happy = (left in {"quite", "perfectly", "felt", "feel", "seem", "i'm", "i'd", "very"}
                 or right in {"to", "with"} and left in {
                     "are", "is", "was", "were", "be", "we're", "she's", "he's", "they're", "you're"})
        return "K AH0 N T EH1 N T" if happy else "K AA1 N T EH0 N T"
    if w == "produce":
        groceries = {"fresh", "local", "organic", "farm", "aisle", "vegetables", "grocery",
                     "market", "fruits", "fruit", "section", "groceries"}
        if left in DET or left not in AUX | {"to"} and groceries & nearby(words, i):
            return "P R OW1 D UW2 S"
        return "P R AH0 D UW1 S"
    if w == "records" and left not in DET and (
            left in {"who", "it", "she", "he", "file", "app", "device", "camera", "system"}
            or right in DET or right in {"exactly", "what", "when", "how"}):
        return "R IH0 K AO1 R D Z"
    if w in STRESS:
        verb = left in AUX or left in {"to", "then", "and", "just", "now"}
        if left in {"often", "usually", "safely", "really", "also"}:
            verb |= len(before) > 1 and (before[-2] in AUX or right in DET)
        if left in {"that", "which", "who"} and right in DET:
            verb = True
        if left == "first" and not DET.intersection(before[:-1]):
            verb = True
        if left not in DET and (left.endswith("s") or left in {"anyone", "people", "someone"}):
            verb |= right in DET or right in {"if", "them", "us", "me"}
        if left in START:
            verb = right in DET | {"me", "it", "us", "them", "what", "how", "yourself", "both"}
            if w in {"import", "export", "record"} and right not in {"of", "for", "button", "name"}:
                verb = True
        if w == "address" and (right in {"bar", "book", "field"} or left in {"email", "street", "ip"}):
            verb = False
        if w in {"increase", "decrease", "contract", "conduct", "conflict", "alternate"}:
            if left not in DET and (left in {"gradually", "slowly", "also", "usually", "often"}
                                    or right in {"as", "when", "with", "between"} and left.endswith("s")):
                verb = True
            if "does" in before and left in {"that", "this", "it"}:
                verb = True
        if w in {"insert", "estimate", "duplicate", "alternate", "attribute"} and left in START:
            verb |= right in {"how", "one", "every", "two", "each", "between", "rows", "lines"}
        if w == "duplicate" and right in {"rows", "lines", "names", "entries", "files", "keys"}:
            verb = left in AUX or left == "to"
        if w == "present" and (left in {"at", "is", "are", "be", "was", "were"} or right == "day"):
            verb = False
        if w == "object" and right in {"to", "if"} and left not in DET:
            verb |= left in {"people", "anyone", "someone", "everyone", "nobody", "don't", "can't"}
        if w in {"export", "import"} and left not in DET and right not in START:
            verb |= "through" in after or "from" in after and "to" in before
        if w == "permit" and left not in DET:
            verb |= right in {"other", "any", "overnight"} or before[-3:-1] == ["time", "and"]
            verb |= bool({"do", "does", "did"}.intersection(before))
        if w == "separate" and {"as", "when"}.intersection(before) and left.endswith("s"):
            return STRESS[w][1]
        if w == "separate" and left not in AUX and left != "to" and right not in DET:
            # Keep the earlier rule for "as the gears separate" and similar constructions.
            return None
        return STRESS[w][int(verb)]
    if w == "read":
        if left in {"to", "can", "will", "please", "did", "didn't", "let's", "could", "should"} or (
                left in START and right in DET):
            return "R IY1 D"
        if (left in {"had", "have", "has", "already", "haven't", "hasn't", "hadn't"}
                or left.endswith("'ve") or (left == "just" and len(before) > 1 and before[-2] in SUBJECT)
                or "yesterday" in before + after or "last night" in " ".join(before + after)
                or (left in SUBJECT and "wrong" in after)
                or (left.endswith("'d") and "by the time" in " ".join(words[max(i - 16, 0):i]))):
            return "R EH1 D"
    if w == "use" and left not in AUX and right in {"of", "for"}:
        return "Y UW1 S"
    if w == "live":
        if left in {"go", "went", "going", "goes", "streaming", "is", "are", "we're", "it's", "now"}:
            return "L AY1 V"
        if left in DET or right in {"show", "music", "sound", "feed", "demo", "stream", "video",
                                   "preview", "session", "event", "camera", "concert", "chat", "broadcast"}:
            return "L AY1 V"
    if w == "close":
        if left in {"so", "too", "pretty", "quite", "very", "how", "stay", "come", "up", "get"}:
            return "K L OW1 S"
        if right in {"by", "together", "enough", "behind", "friends", "look", "view", "range"}:
            return "K L OW1 S"
    if w == "lead":
        metal = {"metal", "paint", "pipes", "pipe", "pencil", "pencils", "battery", "poisoning",
                 "toxic", "heavy", "exposure", "weight", "levels"}
        return "L EH1 D" if metal.intersection(before + after) or left == "of" else "L IY1 D"
    if w == "wind":
        if left in AUX | {"to"} or right in {"up", "down", "around", "back"} and left not in DET:
            return "W AY1 N D"
        if left in START and right in DET:
            return "W AY1 N D"
    if w == "minute" and right in {"change", "changes", "detail", "details", "amount", "difference",
                                   "differences", "adjustment", "adjustments", "particles", "amounts",
                                   "scratches", "speck", "specks"}:
        return "M AY0 N UW1 T"


def analyze(text):
    # In running prose a colon introduces a pause. Preserve times and code tokens.
    text = re.sub(r"(?<=[A-Za-z]):(?=\s)", ",", text)
    text = re.sub(r"\b(?:SSO|SVG)\b", lambda m: " ".join(m[0].upper()), text, flags=re.I)
    result = english3.analyze(text)
    words = [w if source == "letter" and i and result[i - 1][2] == "letter" else w.lower()
             for i, (w, _, source) in enumerate(result)]
    for i, (word, _, source) in enumerate(result):
        phones = reading(words, i)
        if phones:
            result[i] = word, tuple(phones.split()), "context"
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
