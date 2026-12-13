"""Sampling and stopping logits from a stationary joint world belief."""

import numpy as np

METHOD = "stationary_mlp_8x8_z_15x15_v1"
SHAPES = {
    "W_h1": (512, 8), "c_h1": (8,),
    "W_h2": (8, 8), "c_h2": (8,),
    "W_p": (8, 3), "c_p": (3,),
    "W_s": (8, 1), "c_s": (1,),
}


def initial_weights(seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    weights = {name: np.zeros(shape) for name, shape in SHAPES.items()}
    for name in ("W_h1", "W_h2"):
        shape = SHAPES[name]
        limit = np.sqrt(6. / sum(shape))
        weights[name] = rng.uniform(-limit, limit, shape)
    weights["c_s"][0] = np.log(.05 / .95)
    return weights


def validate_weights(weights):
    if weights.keys() != SHAPES.keys():
        raise ValueError("Checkpoint parameters do not match the two-hidden-layer MLP")
    for name, shape in SHAPES.items():
        values = np.asarray(weights[name])
        if values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError(f"Expected finite float64 MLP parameter {name} with shape {shape}")


def probabilities(weights, belief, xp=np):
    """Evaluate one belief row per memory label, including the initial label."""
    h1 = xp.maximum((512. * xp.asarray(belief)) @ weights["W_h1"] + weights["c_h1"], 0.)
    h2 = xp.maximum(h1 @ weights["W_h2"] + weights["c_h2"], 0.)
    score = h2 @ weights["W_p"] + weights["c_p"]
    logit = (h2 @ weights["W_s"] + weights["c_s"])[:, 0]
    e = xp.exp(score - xp.max(score, axis=-1, keepdims=True))
    sampling = e / e.sum(axis=-1, keepdims=True)
    stopping = xp.exp(-xp.logaddexp(0., -logit))
    continuation = xp.exp(-xp.logaddexp(0., logit))
    return sampling, stopping, continuation


def actions(weights, belief, choice, xp=np):
    sampling, stopping, continuation = probabilities(weights, belief, xp)
    ordinary = xp.concatenate((continuation[:, None] * sampling, stopping[:, None] * choice), axis=-1)
    return ordinary, sampling[0]
