"""Choose the best scored candidate."""




def choose(candidates, weight, bonus):
    """Rerank precomputed (phone IDs, CTC log mass, prior log mass) tuples."""
    def score(option):
        ids, ctc, prior = option
        return ctc + weight * (prior + bonus * len(ids))

    return max(candidates, key=score)[0]
