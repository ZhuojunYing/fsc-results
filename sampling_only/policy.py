"""Stationary arm selection and stopping over frozen controller features."""

import numpy as np

POLICY_HEAD = "sampling_stopping"
METHOD = "stationary_joint_z_15x15_v1"
WEIGHT_SIZES = {"p": 5, "s": 6}


def initial_weights():
    return {"p": np.zeros(5), "s": np.r_[np.log(.05 / .95), np.zeros(5)]}


def validate_weights(weights):
    if weights.keys() != WEIGHT_SIZES.keys():
        raise ValueError("Expected joint sampling weights 'p' and stopping weights 's'")
    for name, size in WEIGHT_SIZES.items():
        values = np.asarray(weights[name])
        if values.shape != (size,) or values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError(f"Expected {size} finite float64 weights in '{name}'")


def probabilities(weights, arm, stop, xp=np):
    score = xp.einsum("mif,f->mi", xp.asarray(arm), weights["p"])
    e = xp.exp(score - xp.max(score, axis=-1, keepdims=True))
    sampling = e / e.sum(axis=-1, keepdims=True)
    logit = xp.asarray(stop) @ weights["s"]
    stopping = xp.exp(-xp.logaddexp(0., -logit))
    continuation = xp.exp(-xp.logaddexp(0., logit))
    return sampling, stopping, continuation


def actions(weights, arm, stop, choice, xp=np):
    sampling, stopping, continuation = probabilities(weights, arm, stop, xp)
    ordinary = xp.concatenate((continuation[:, None] * sampling, stopping[:, None] * choice), axis=-1)
    return ordinary, sampling[0]
