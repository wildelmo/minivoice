"""Check a file against its digest."""

from .formats import digest


def verified(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"unexpected hash for {path}")
    return raw
