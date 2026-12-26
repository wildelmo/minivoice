"""Normalize a written English demo script without consulting recording instructions."""

import re
import unicodedata

SMALL = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL = dict(zip(
    "one two three four five six seven eight nine twelve twenty thirty forty fifty sixty seventy eighty ninety".split(),
    "first second third fourth fifth sixth seventh eighth ninth twelfth twentieth thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth".split(),
))
INITIALS = set("AI API AWS CA CD CI CLI CPU CSV DNS GPU HTTP HTTPS IAM IDE IP SDK SQL SSH URL US USB UTF VPC VS XML HTML CSS UI UX IO OS PDF PC TCP UDP TLS SSL CDN ID JS TS ML TTS JSONL RSA".split())
TERMS = {"C++": "C plus plus", "C#": "C sharp", ".NET": "dot net", "S3": "S three",
         "EC2": "E C two", "UTF-8": "U T F eight", "GB": "gigabytes", "MB": "megabytes",
         "KB": "kilobytes", "CI/CD": "C I C D", "isReady": "is ready",
         "kubectl": "kube control", "oneline": "one line", "OAuth": "oh auth",
         "README": "read me", "GovCloud": "gov cloud", "PNG": "P N G",
         "JSON": "json", "SAML": "saml", "YAML": "yaml", "PIN": "pin", "SQL": "S Q L"}
OPERATORS = {"--": "dash dash", "-": "dash", "!=": "is not equal to", "<": "less than",
             ">": "greater than", "==": "equals", "=": "equals", "/": "slash", "\\": "backslash",
             "_": "underscore", "+": "plus", "&": "and", "%": "percent", "@": "at",
             "#": "hash", ":": "colon", "*": "times", "<=": "less than or equal to",
             ">=": "greater than or equal to"}
MONTHS = set("january february march april may june july august september october november december".split())
TOKEN = re.compile(
    r"C\+\+|C#|CI/CD|UTF-8|\.NET|\d{1,2}:\d{2}|\$?\d+(?:\.\d+)?(?:st|nd|rd|th)?"
    r"|[A-Za-z]+(?:'[A-Za-z]+)*\d*|--|!=|==|<=|>=|[^\s]"
)


def cardinal(n):
    if n < 0:
        return "minus " + cardinal(-n)
    if n < 20:
        return SMALL[n]
    for size, label in [(10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")]:
        if n >= size:
            part, rest = divmod(n, size)
            return cardinal(part) + " " + label + (" " + cardinal(rest) if rest else "")
    return TENS[n // 10] + (" " + SMALL[n % 10] if n % 10 else "")


def number(value, previous):
    if len(value) > 32:
        raise ValueError("split unusually long numbers")
    if ":" in value:
        hour, minute = map(int, value.split(":"))
        if minute > 59 or hour > 23:
            raise ValueError("invalid time")
        return cardinal(hour) + (" o'clock" if not minute else (" oh " if minute < 10 else " ") + cardinal(minute))
    if value.startswith("$"):
        amount, _, fraction = value[1:].partition(".")
        if len(fraction) > 2:
            raise ValueError("invalid dollar amount")
        d, c = int(amount), int(fraction.ljust(2, "0"))
        words = cardinal(d) + (" dollar" if d == 1 else " dollars")
        return words + (" and " + cardinal(c) + (" cent" if c == 1 else " cents") if c else "")
    if "." in value:
        integer, fraction = value.split(".")
        return cardinal(int(integer)) + " point " + " ".join(SMALL[int(d)] for d in fraction)
    if value[-1].isalpha() or previous.lower() in MONTHS:
        n = int(re.sub(r"[a-z]+$", "", value))
        pieces = cardinal(n).split()
        pieces[-1] = ORDINAL.get(pieces[-1], pieces[-1] + "th")
        return " ".join(pieces)
    if value == "404":
        return "four oh four"
    if value == "8080":
        return "eighty eighty"
    if (value.startswith("0") and len(value) > 1) or len(value) > 12:
        return " ".join(SMALL[int(c)] for c in value)
    return cardinal(int(value))


def normalize(text):
    """Return words, case-preserving single letters and punctuation marks."""
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans({
        "’": "'", "‘": "'", "“": '"', "”": '"', "—": ",", "–": "-", "−": "-"}))
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", text.replace("UTF-8", "U T F eight"))
    if not text.strip() or len(text) > 1200:
        raise ValueError("expected a short English sentence")
    out = []
    for match in TOKEN.finditer(text):
        word = match.group()
        before, after = text[:match.start()], text[match.end():]
        previous = out[-1] if out else ""
        if word in TERMS:
            expansion = TERMS[word]
        elif word == "." and after and after[0].isalnum():
            expansion = "dot"
        elif word in ".,?!;":
            expansion = "," if word == ";" else word
        elif word in ('"', "'", "(", ")", "[", "]", "\x60"):
            continue
        elif word == "/" and before.endswith(" ") and after.startswith(" "):
            expansion = "divided by"
        elif word == "-" and after[:1].isdigit():
            expansion = "minus"
        elif word in OPERATORS:
            expansion = OPERATORS[word]
        elif word[0].isdigit() or word.startswith("$"):
            expansion = number(word, previous)
        elif word in INITIALS:
            expansion = " ".join(word)
        elif word == "a" and after.lstrip().startswith(("!=", "==", "<", ">")):
            expansion = "A"
        elif word == "A" and previous.lower() not in ("press", "letter", "type", "key", "option"):
            expansion = "a"
        elif re.fullmatch(r"[A-Za-z]+[0-9]+", word):
            prefix = word.rstrip("0123456789")
            expansion = (" ".join(prefix.upper()) if len(prefix) <= 3 else prefix.lower())
            expansion += " " + cardinal(int(word[len(prefix):]))
        elif word.isascii() and word[0].isalpha():
            expansion = word if len(word) == 1 else word.lower()
        else:
            raise ValueError(f"unsupported symbol {word!r}")
        out.extend(expansion.split())
    if not any(w[0].isalpha() for w in out):
        raise ValueError("sentence has no speakable tokens")
    return out
