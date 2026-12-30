"""Shared audio rate and digests."""

import hashlib
import json


RATE = 22_050


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(record):
    return json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")
