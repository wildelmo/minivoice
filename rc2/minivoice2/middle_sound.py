"""Digest a set of parameters."""

from hashlib import sha256


def parameters_sha256(net):
    hasher = sha256()
    for key, value in net.state_dict().items():
        hasher.update(key.encode())
        hasher.update(value.detach().cpu().numpy().tobytes())
    return hasher.hexdigest()
