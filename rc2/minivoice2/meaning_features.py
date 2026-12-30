"""Encoder vectors for a word and its neighbors."""

import torch

from . import model, sentences, train


BATCH = 128


def _context(row):
    """Locate the designated occurrence, including repeated targets with offsets."""
    text, word = row["text"], row["word"]
    target = dict(text=text, word=word.casefold())
    if "offset" in row:
        if type(row["offset"]) is not int:
            raise ValueError("expected a character offset")
        target["offset"] = row["offset"]
    start, length = train.target_span(target)
    words = sentences._words(text)
    for i, match in enumerate(words):
        if match.span() == (start, start + length):
            nearby = [words[j][0].casefold() if 0 <= j < len(words) else None
                      for j in (i - 2, i - 1, i + 1, i + 2)]
            return text, start, length, nearby
    raise ValueError("target must be a whole word")


def _vectors(net, examples, vocabulary, indices):
    width = net.characters.embedding_dim
    contexts = torch.empty((len(examples), width), dtype=torch.float32, device="cpu")
    for i in range(0, len(examples), BATCH):
        batch = examples[i:i + BATCH]
        chars = train.padded([model.encode_occurrence(text, start, n) if net.isolate else model.encode(text)
                              for text, start, n, _ in batch], "cpu")
        starts = torch.tensor([row[1] for row in batch], device="cpu")
        lengths = torch.tensor([row[2] for row in batch], device="cpu")
        contexts[i:i + len(batch)] = net(chars, starts, lengths)[2]

    # Index zero is missing context. Keep this cache local to one call and one reader.
    table = contexts.new_zeros((len(vocabulary) + 1, width))
    for i in range(0, len(vocabulary), BATCH):
        batch = vocabulary[i:i + BATCH]
        chars = train.padded([model.encode(word) for word in batch], "cpu")
        keep = chars.ne(0).unsqueeze(-1)
        table[i + 1:i + 1 + len(batch)] = (net._encode(chars) * keep).sum(1) / keep.sum(1)
    return contexts, table[indices].flatten(1)


@torch.inference_mode(False)
@torch.no_grad()
@torch.autocast("cpu", enabled=False)
def features(readers, rows):
    """Concatenate readers in order, with neighbor slots -2, -1, +1, +2 per reader."""
    if (len(readers) != 2 or any(m.training for net in readers for m in net.modules())
            or any(p.requires_grad or p.device.type != "cpu" or p.dtype != torch.float32
                   for net in readers for p in net.parameters())):
        raise ValueError("expected two frozen CPU float32 evaluation readers")
    examples = [_context(row) for row in rows]
    vocabulary = sorted({word for *_, nearby in examples for word in nearby if word is not None})
    ids = {word: i for i, word in enumerate(vocabulary, 1)}
    indices = torch.tensor([[ids.get(w, 0) for w in nearby] for *_, nearby in examples],
                           device="cpu", dtype=torch.long).reshape(-1, 4)
    pairs = [_vectors(net, examples, vocabulary, indices) for net in readers]
    result = {key: torch.cat(parts, dim=1) for key, parts in zip(("sentence", "neighbors"), zip(*pairs))}
    if any(not torch.isfinite(v).all() for v in result.values()):
        raise ValueError("nonfinite meaning features")
    return result
