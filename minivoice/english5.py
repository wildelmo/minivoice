"""Opt-in technical English for experiments. Preserve all previous reader versions."""
from .english4 import analyze as previous
from .phonemes import PHONE_ID

SUPPLEMENT = {
    "schema": "S K IY1 M AH0",
    "schemas": "S K IY1 M AH0 Z",
    "metadata": "M EH1 T AH0 D EY2 T AH0",
    "webhook": "W EH1 B HH UH2 K",
    "webhooks": "W EH1 B HH UH2 K S",
    "endpoints": "EH1 N D P OY2 N T S",
    "repositories": "R IH0 P AA1 Z AH0 T AO2 R IY0 Z",
    "gitlab": "G IH1 T L AE2 B",
    "parameter": "P ER0 AE1 M AH0 T ER0",
    "parameters": "P ER0 AE1 M AH0 T ER0 Z",
    "syntax": "S IH1 N T AE2 K S",
    "plugin": "P L AH1 G IH2 N",
}


def analyze(text):
    result = previous(text)
    for i, (word, phones, source) in enumerate(result):
        if source == "spelling" and word in SUPPLEMENT:
            result[i] = word, tuple(SUPPLEMENT[word].split()), "technical"
    return result


def phone_ids(text):
    symbols = []
    for _, phones, source in analyze(text):
        if symbols and source != "punctuation" and symbols[-1] not in ".,?!":
            symbols.append(" ")
        symbols.extend(phones)
    if not symbols:
        raise ValueError("expected nonempty speech")
    return [PHONE_ID[p] for p in symbols]
