"""Sentence boundaries."""

import re


_BREAK = re.compile(r"""(?<=[.!?])\s+|(?<=[.!?]["'”’])\s+|[\r\n]+""")
