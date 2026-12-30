"""Decide each pronunciation from the two readers together."""

import re
import torch

from . import beam, meaning_features, meaning_fit, meaning_route, meaning_vote, model, reading_pool, rescore, sentences, train


def _individual(batch, eligible, spellings, scorer):
    logits, steps = batch
    winners = [tuple(train.PHONE_INDEX[p] for p in row) for row in model.decode(logits, steps)]
    candidates = [[ids] for ids in winners]
    if eligible:
        guesses = beam._search([(logits[eligible], steps[eligible])])
        options = [[item for item in group if item[0]] for group in guesses]
        ranked = rescore.score_beams(scorer, spellings, options)
        for i, group in zip(eligible, ranked, strict=True):
            candidates[i] = [ids for ids, _, _ in group]
            winners[i] = max(group, key=lambda x: x[1] + .5 * x[2])[0]
    return winners, candidates


def _decide(voice, rows, first, second, scores):
    pooled = [max(table, key=table.get) for table in scores]
    # A blank greedy guess cannot enter the pool. Keep the pooled choice if
    # the contrast would exceed the learned chooser's positional support.
    options = [i for i, (a, b, winner) in enumerate(zip(first, second, pooled, strict=True))
               if a != b and winner in (a, b) and a and b and max(len(a), len(b)) <= meaning_fit.LENGTH
               and len(sentences._words(rows[i]["text"])) > 1]
    if options:
        flags = meaning_route.active(voice.readers, voice.gates, [rows[i]["word"] for i in options])
        options = [i for i, enabled in zip(options, flags, strict=True) if enabled]
    if options:
        x = meaning_features.features(voice.readers, [rows[i] for i in options])["neighbors"]
        diff = meaning_fit.features([beam._render(first[i]) for i in options],
                                    [beam._render(second[i]) for i in options])
        preference = (voice.chooser(x) * diff).sum(-1)
        gap = torch.tensor([scores[i][first[i]] - scores[i][second[i]] for i in options],
                           dtype=torch.float64, device="cpu")
        for i, value in zip(options, meaning_vote.vote(gap, preference).tolist(), strict=True):
            if value:
                pooled[i] = first[i] if value > 0 else second[i]
    return [beam._render(ids) for ids in pooled]


def _batch(voice, rows, batches):
    scorer = voice.readers[0].ranker
    eligible = [i for i, row in enumerate(rows) if re.fullmatch("[a-z]{6,22}", row["word"])]
    spellings = [rows[i]["word"] for i in eligible]
    (first, left), (second, right) = [_individual(batch, eligible, spellings, scorer) for batch in batches]
    pools = reading_pool.pool(*batches, left, right)
    scores = [dict(group) for group in pools]
    if eligible:
        ranked = rescore.score_beams(scorer, spellings, [pools[i] for i in eligible])
        for i, group in zip(eligible, ranked, strict=True):
            scores[i] = {ids: mass + .5 * prior for ids, mass, prior in group}
    return _decide(voice, rows, first, second, scores)


@torch.inference_mode()
def predict(voice, rows):
    """Read one whole target per row in order. Repeated targets need an explicit offset."""
    modules = (*voice.readers, *voice.gates, voice.chooser)
    if (len(voice.readers) != 2 or len(voice.gates) != 2
            or any(r.isolate or r.rank_scope != "validated" or r.rank_weight != .5 for r in voice.readers)
            or any(m.training for net in modules for m in net.modules())
            or any(p.requires_grad or p.device.type != "cpu" for net in modules for p in net.parameters())):
        raise ValueError("expected frozen CPU readers, gates, validated scorer and chooser")
    queries = []
    for row in rows:
        text, start, _, _ = meaning_features._context(row)
        queries.append(dict(text=text, word=row["word"].casefold(), offset=start))
    result = []
    for batches in zip(*(beam._logits(reader, queries) for reader in voice.readers), strict=True):
        start = len(result)
        result.extend(_batch(voice, queries[start:start + len(batches[0][1])], batches))
    return result
