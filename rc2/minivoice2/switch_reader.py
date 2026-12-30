"""A reader that chooses between two pronunciation outputs."""

from copy import deepcopy
import math
import torch
from torch import nn

from . import model


def selector(width):
    """Create an independent CPU classifier with the same initialization as Voice2.enable_gate."""
    switch = nn.Sequential(nn.Linear(width, width, device="cpu"), nn.GELU(),
                           nn.Linear(width, 1, device="cpu"))
    nn.init.zeros_(switch[-1].weight)
    nn.init.constant_(switch[-1].bias, math.log(4.))
    return switch


class SwitchReader(model.Voice2):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.gate is None:
            raise ValueError("expected a gated context reader")
        self.sentence_head = deepcopy(self.phone_head)
        self.selector = selector(self.characters.embedding_dim)

    def forward(self, chars, start, length, *, return_gate=False, return_switch=False):
        """Return the original context gate in slot four unless switch logits are requested."""
        # Keep the gated Voice2 computation through the shared boundary embeddings.
        x = self._encode(chars)
        offsets = torch.arange(-1, chars.size(1) + 1, device=chars.device)
        positions = start[:, None] + offsets.clamp_min(0).minimum(length[:, None] - 1)
        letters = x.gather(1, positions.unsqueeze(-1).expand(-1, -1, x.size(-1)))
        roles = (offsets < 0).long() + 2 * (offsets >= length[:, None]).long()
        inside = roles.eq(0).unsqueeze(-1)
        context = (letters * inside).sum(1) / length[:, None]
        if self.neighbors is not None:
            context = context + self._surrounding(x, chars.ne(0), start, length)
        local_chars = chars.gather(1, positions[:, 1:-1]).masked_fill(roles[:, 1:-1] != 0, 0)
        local = self._encode(local_chars)
        local = local.gather(1, (positions - start[:, None]).unsqueeze(-1).expand_as(letters))
        joined = torch.cat((local, letters, context[:, None].expand_as(local)), dim=-1)
        delta = self.correction(joined)
        spelling = ((local * inside).sum(1) / length[:, None]).detach()
        gate_logit = self.gate(spelling).squeeze(-1)
        letters = local + delta * gate_logit.sigmoid()[:, None, None]
        features = letters + self.boundary(roles)

        # Select one whole sequence per spelling. Context still conditions both heads.
        switch_logit = self.selector(spelling).squeeze(-1)
        scores = torch.where(switch_logit.sigmoid()[:, None, None] >= .5,
                             self.sentence_head(features), self.phone_head(features))
        result = scores.reshape(chars.size(0), -1, len(model.PHONES)), 2 * (length + 2), context
        if return_switch:
            return *result, switch_logit
        return (*result, gate_logit) if return_gate else result
