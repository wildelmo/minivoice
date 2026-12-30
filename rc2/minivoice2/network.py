"""Attention blocks and duration expansion."""

import torch
from torch import nn


# Zero is reserved for padding. Printable ASCII retains case and punctuation.
ALPHABET = 96
MAX_DURATION = 96


class Block(nn.Module):
    def __init__(self, width, dilation, dropout=0.):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.context = nn.Conv1d(width, width * 2, 3, dilation=dilation, padding=dilation)
        self.mix = nn.Linear(width, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        z = (self.norm(x) * mask).transpose(1, 2)
        a, b = self.context(z).transpose(1, 2).chunk(2, dim=-1)
        return (x + self.drop(self.mix(a * b.sigmoid()))) * mask


def expand(tokens, durations, frames):
    """Repeat token representations and supply position within each character."""
    ends = durations.cumsum(1)
    ticks = torch.arange(frames, device=tokens.device)[None].expand(len(tokens), -1).contiguous()
    which = torch.searchsorted(ends, ticks, right=True).clamp_max(tokens.shape[1] - 1)
    size = durations.gather(1, which).clamp_min(1)
    remaining = ends.gather(1, which) - ticks
    position = size - remaining
    offsets = torch.stack(((position + .5) / size, position / 8., remaining / 8.,
                           size.float().log() / 3.), dim=-1)
    offsets = torch.cat((offsets, torch.sin(6.283185 * offsets),
                         torch.cos(6.283185 * offsets)), dim=-1)
    values = tokens.gather(1, which.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
    return values, offsets, (ticks < ends[:, -1:]).unsqueeze(-1)
