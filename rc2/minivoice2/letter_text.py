"""Find initials and letter groups before reading."""

import re
import unicodedata

from . import normalize, preview, sentences


# Recognize dotted groups before sentence boundaries. A spaced dot separator
# requires the next initial to have a period too, to avoid joining a pronoun.
_TOKEN = re.compile(
    r"(?P<dotted>\b(?:(?:[A-Z]\.)+[A-Z]\b\.?|(?:[A-Z]\.[ \t]+)+[A-Z]\.))"
    r"|(?P<spaced>\b[A-Z](?:[ \t]+[A-Z]\b(?!['’+#]|\.[A-Z]|\.[ \t]+[A-Z]\.))+)"
    r"|" + normalize.TOKEN.pattern)


def _leading_article(text, start, group):
    """A spaced run at sentence start can also be an article followed by initials.

    Prefer the article only when the suffix is known and the full run is unknown.
    This can misread deliberate spelling in that position. Dots preserve every letter.
    """
    if group[0] != "A" or group in normalize.INITIALS or group[1:] not in normalize.INITIALS:
        return False
    before = text[:start].rstrip(" \t\"'()“”‘’")
    return not before or before[-1] in ".!?\r\n"


def _prepare(text):
    # Only one-letter words need provenance. Article and pronoun tokens stay
    # separate from adjacent expanded initials even if they later look alike.
    letters = []

    def mark(match):
        token = match[0]
        if match.lastgroup:
            group = "".join(re.findall("[A-Z]", token))
            article = match.lastgroup == "spaced" and _leading_article(text, match.start(), group)
            letters.extend((c, i > 0 or not article) for i, c in enumerate(group))
            if match.lastgroup == "dotted":
                rest = text[match.end():]
                stop = token.endswith(".") and not re.match(r"[ \t]+[a-z]|[,.?!:;]", rest)
                return " ".join(group) + ("." if stop else "")
        elif token in normalize.TERMS:
            letters.extend((c, True) for c in normalize.TERMS[token].split() if len(c) == 1)
        elif token in normalize.INITIALS:
            letters.extend((c, True) for c in token)
        elif len(token) == 1 and token.isascii() and token.isalpha():
            letters.append((token.upper(), False))
        elif re.fullmatch(r"[A-Za-z]{1,3}[0-9]+", token):
            # Keep alignment through the normalizer's other alphanumeric expansions.
            letters.extend((c, False) for c in normalize.normalize(token) if len(c) == 1)
        return token

    original = text
    text = unicodedata.normalize("NFKC", text).replace("’", "'")
    prepared = _TOKEN.sub(mark, text)
    return (original if prepared == text else prepared), letters


def passages(text):
    """Pair each preview passage with zero-based word indices across its segments."""
    prepared, letters = _prepare(text)
    parts = preview.passages(prepared)
    if not any(named for _, named in letters):
        return [(part, ()) for part in parts]
    result = []
    cursor = 0
    for part in parts:
        indices = []
        for i, word in enumerate(sentences._words(part.text)):
            if len(word[0]) != 1:
                continue
            if cursor == len(letters) or letters[cursor][0] != word[0].upper():
                raise ValueError("letter positions changed during normalization")
            if letters[cursor][1]:
                indices.append(i)
            cursor += 1
        result.append((part, tuple(indices)))
    if cursor != len(letters):
        raise ValueError("unconsumed letters after normalization")
    return result
