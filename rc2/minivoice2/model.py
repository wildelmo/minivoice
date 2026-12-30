"""The text encoder that predicts sounds from spelling and context."""

import math
import re
import string
import torch
from torch import nn
from torch.nn import functional as F

from .phonemes import INVENTORY


PHONES = ["<blank>"] + [symbol for symbol in INVENTORY if symbol[0].isalpha()]
MASK_ID = 1
UNKNOWN_ID = 2
_ALPHABET = string.ascii_lowercase + string.digits + string.punctuation + " \t\r\n"
_CHAR_IDS = {c: i for i, c in enumerate(_ALPHABET, start=3)}
CHAR_COUNT = len(_CHAR_IDS) + 3
_PUNCTUATION = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


def encode(text):
    """Preserve character offsets, including paragraph breaks and unknown symbols."""
    return [_CHAR_IDS.get(c.lower(), UNKNOWN_ID) for c in text.translate(_PUNCTUATION)]


def encode_occurrence(text, start, length):
    """Keep surrounding clues but mask other occurrences of the same spelling."""
    chars = encode(text)
    word = text[start:start + length].casefold()
    for match in re.finditer(r"\w+(?:['’]\w+)*", text):
        if match.start() != start and match[0].casefold() == word:
            chars[match.start():match.end()] = [MASK_ID] * len(match[0])
    return chars


def decode(logits, output_lengths):
    """Greedy CTC collapse for evaluation. Blanks separate identical sounds."""
    paths = logits.argmax(dim=-1).tolist()
    results = []
    for row, length in zip(paths, output_lengths.tolist(), strict=True):
        results.append(tuple(PHONES[p] for i, p in enumerate(row[:length])
                             if p and (i == 0 or p != row[i - 1])))
    return results


class EncoderBlock(nn.Module):
    """Pre-normalized, bidirectional attention with padded keys excluded."""

    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width * 3)
        self.mix = nn.Linear(width, width)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width * 5),
            nn.GELU(), nn.Linear(width * 5, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid, rotation=None):
        batch, steps, width = x.shape
        qkv = self.qkv(self.attention_norm(x))
        q, k, v = qkv.view(batch, steps, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)
        if rotation is not None:
            cos, sin = (part.to(q.dtype) for part in rotation)
            q, k = (_rotate(t, cos, sin) for t in (q, k))
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        x = x + self.drop(self.mix(attended.transpose(1, 2).reshape(batch, steps, width)))
        return x + self.drop(self.feed_forward(x))


def _rotate(x, cos, sin):
    """Express attention scores in relative letter positions within each head."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Voice2(nn.Module):
    """One encoder shared by masked text, pronunciation and later speech layers."""

    def __init__(self, width=128, layers=4, heads=4, dropout=0.1, contextual=False,
                 neighbors=False, isolate=False, gated=False, rotary=False):
        super().__init__()
        self.isolate = isolate
        if width <= 0 or heads <= 0 or width % heads or layers < 1:
            raise ValueError("expected positive dimensions and width divisible by heads")
        self.characters = nn.Embedding(CHAR_COUNT, width, padding_idx=0)
        # Preserve local letter order as words shift position in a sentence.
        self.local = nn.Conv1d(width, width, 5, padding=2)
        self.rotary = rotary
        if rotary and (width // heads) % 2:
            raise ValueError("rotary attention requires even head width")
        dimension = width // heads if rotary else width
        frequencies = torch.arange(0, dimension, 2) * (-math.log(10000.) / dimension)
        self.register_buffer("frequencies", frequencies.exp(), persistent=False)
        self.blocks = nn.ModuleList(EncoderBlock(width, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.character_head = nn.Linear(width, CHAR_COUNT)
        self.boundary = nn.Embedding(3, width, padding_idx=0)
        self.phone_head = nn.Sequential(
            nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, 2 * len(PHONES)))
        self.correction = None
        self.neighbors = None
        self.gate = None
        if contextual:
            self.enable_context()
        if neighbors:
            self.enable_neighbors()
        if gated:
            self.enable_gate()

    def enable_gate(self):
        """Predict the need for context from the spelling alone, inside the shared model."""
        if self.correction is None or self.gate is not None:
            raise ValueError("expected an ungated context model")
        width = self.characters.embedding_dim
        self.gate = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, math.log(4.0))
        self.gate.to(self.characters.weight.device)

    def enable_neighbors(self):
        """Expose nearby grammar at offsets relative to this occurrence."""
        if self.correction is None or self.neighbors is not None:
            raise ValueError("expected a context model without the nearby-letter branch")
        width = self.characters.embedding_dim
        self.neighbors = nn.Sequential(nn.Linear(width * 4, width), nn.GELU(), nn.Linear(width, width))
        nn.init.zeros_(self.neighbors[-1].weight)
        nn.init.zeros_(self.neighbors[-1].bias)
        self.neighbors.to(self.characters.weight.device)

    def _surrounding(self, x, valid, start, length):
        # Pool four short windows independently. Never cross into the target.
        offsets = torch.arange(-8, 8, device=x.device)
        indices = start[:, None] + offsets + (offsets >= 0) * length[:, None]
        clipped = indices.clamp(0, x.size(1) - 1)
        keep = (clipped == indices) & valid.gather(1, clipped)
        letters = x.gather(1, clipped.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        windows = (letters * keep.unsqueeze(-1)).reshape(x.size(0), 4, 4, x.size(-1))
        return self.neighbors(windows.mean(2).flatten(1))

    def enable_context(self):
        """Initially reproduce the word-only control exactly with shared weights."""
        if self.correction is not None:
            raise ValueError("context already enabled")
        width = self.characters.embedding_dim
        self.correction = nn.Sequential(
            nn.Linear(3 * width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.correction.to(self.characters.weight.device)

    def _encode(self, chars):
        valid = chars.ne(0)
        x = self.characters(chars)
        x = x + self.local(x.transpose(1, 2)).transpose(1, 2)
        phase = torch.arange(chars.size(1), device=chars.device)[:, None] * self.frequencies
        rotation = None
        if self.rotary:
            rotation = phase.cos(), phase.sin()
        else:
            x = x + torch.cat((phase.sin(), phase.cos()), dim=-1)[:, :x.size(-1)]
        for block in self.blocks:
            x = block(x, valid, rotation)
        return self.norm(x)

    def masked_logits(self, chars):
        """Predict original characters at caller-selected MASK_ID positions."""
        return self.character_head(self._encode(chars))

    def forward(self, chars, start, length, *, return_gate=False):
        """Select one nonempty word span per right-padded sentence.

        The caller provides valid zero-based spans in character units. Use the
        returned CTC lengths to ignore the tail of each fixed-size logit row.
        """
        gate_logit = None
        x = self._encode(chars)
        offsets = torch.arange(-1, chars.size(1) + 1, device=chars.device)
        # Give both boundaries two CTC steps, conditioned on the adjacent
        # letter. This also leaves room for repeated sounds in short words.
        positions = start[:, None] + offsets.clamp_min(0).minimum(length[:, None] - 1)
        letters = x.gather(1, positions.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        roles = (offsets < 0).long() + 2 * (offsets >= length[:, None]).long()
        context = (letters * roles.eq(0).unsqueeze(-1)).sum(1) / length[:, None]
        if self.neighbors is not None:
            context = context + self._surrounding(x, chars.ne(0), start, length)
        if self.correction is not None:
            # The same encoder reads the spelling independently of surrounding words.
            # Fuse the two views while retaining the sentence vector for later speech.
            local_chars = chars.gather(1, positions[:, 1:-1]).masked_fill(roles[:, 1:-1] != 0, 0)
            local = self._encode(local_chars)
            gather = (positions - start[:, None]).unsqueeze(-1).expand_as(letters)
            local = local.gather(1, gather)
            joined = torch.cat((local, letters, context[:, None].expand_as(local)), dim=-1)
            delta = self.correction(joined)
            if self.gate is not None:
                spelling = (local * roles.eq(0).unsqueeze(-1)).sum(1) / length[:, None]
                gate_logit = self.gate(spelling.detach()).squeeze(-1)
                delta = delta * torch.sigmoid(gate_logit)[:, None, None]
            letters = local + delta
        scores = self.phone_head(letters + self.boundary(roles))
        logits = scores.reshape(chars.size(0), -1, len(PHONES))
        result = logits, 2 * (length + 2), context
        return (*result, gate_logit) if return_gate else result
