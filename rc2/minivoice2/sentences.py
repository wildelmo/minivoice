"""Word and sentence patterns."""

import re


MAX_CHARS = 96
_BREAK = re.compile(r"""(?<=[.!?])\s+|(?<=[.!?]["'”’])\s+|[\r\n]+""")
_TOKEN = re.compile(r"\w+(?:['’]\w+)*|\r\n|[\r\n]|\S")
_WORD = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)*")


def _words(text):
    return [m for m in _TOKEN.finditer(text) if _WORD.fullmatch(m[0])]
