"""Trainable conditional arm selection with a fixed ordinary terminal head."""

import numpy as np

POLICY_HEAD = "sampling"
N_FEATURES = 5


def initial_weights():
    return {"p": np.zeros(N_FEATURES)}


def validate_weights(weights):
    if set(weights) != {"p"}:
        raise ValueError("An arm-only checkpoint must contain exactly the sampling weight vector 'p'")
    p = np.asarray(weights["p"])
    if p.shape != (N_FEATURES,) or p.dtype.kind != "f" or not np.isfinite(p).all():
        raise ValueError(f"Expected {N_FEATURES} finite floating-point sampling weights")


def actions(weights, arm, continuation, terminal, xp=np):
    """Use the reference controller's mass and choice for every stop action."""
    score = xp.einsum("mif,f->mi", xp.asarray(arm), weights["p"])
    e = xp.exp(score - xp.max(score, axis=-1, keepdims=True))
    sampling = e / e.sum(axis=-1, keepdims=True)
    ordinary = xp.concatenate((continuation[:, None] * sampling, terminal), axis=-1)
    return ordinary, sampling[0]
