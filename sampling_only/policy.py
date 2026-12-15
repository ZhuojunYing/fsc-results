"""Arm-equivariant sampling and stopping from joint world beliefs."""

from itertools import permutations

import numpy as np

from model.environment import REWARDS, worlds

NATIVE_CHOICE_METHOD = "time_conditioned_equivariant_mlp_8x8_he_z_v1"
METHOD = "time_conditioned_equivariant_mlp_8x8_he_option_d_z_v1"
TERMINAL_RULE = "stationary_posterior_mean"
BELIEF_TIE_EPS = 16 * np.finfo(np.float64).eps
SHAPES = {
    "W_h1": (512, 8), "c_h1": (8,),
    "W_h2": (8, 8), "c_h2": (8,),
    "W_p": (8, 3), "c_p": (3,),
    "W_s": (8, 1), "c_s": (1,),
}
WORLD_DIGITS = np.searchsorted(REWARDS, worlds())
ARM_MAPS = tuple((np.argsort(WORLD_DIGITS[:, order] @ [64, 8, 1]), np.argsort(order))
                 for order in permutations(range(3)))


def initial_weights(seed):
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    weights = {name: np.zeros(shape) for name, shape in SHAPES.items()}
    for name in ("W_h1", "W_h2"):
        shape = SHAPES[name]
        limit = np.sqrt(6. / shape[0])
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


def network(weights, inputs, xp):
    h1 = xp.maximum(inputs @ weights["W_h1"] + weights["c_h1"], 0.)
    h2 = xp.maximum(h1 @ weights["W_h2"] + weights["c_h2"], 0.)
    return h2 @ weights["W_p"] + weights["c_p"], (h2 @ weights["W_s"] + weights["c_s"])[..., 0]


def logits(weights, belief, xp=np):
    """Average shared-network logits after restoring physical arm order."""
    scaled = 512. * xp.asarray(belief)
    sampling, stopping = [], []
    for world_order, inverse_arms in ARM_MAPS:
        arm, stop = network(weights, scaled[..., world_order], xp)
        sampling.append(arm[..., inverse_arms])
        stopping.append(stop)
    return xp.stack(sampling).mean(0), xp.stack(stopping).mean(0)


def probabilities(weights, belief, xp=np):
    score, logit = logits(weights, belief, xp)
    e = xp.exp(score - xp.max(score, axis=-1, keepdims=True))
    sampling = e / e.sum(axis=-1, keepdims=True)
    stopping = xp.exp(-xp.logaddexp(0., -logit))
    continuation = xp.exp(-xp.logaddexp(0., logit))
    return sampling, stopping, continuation


def analytical_choice(task, belief):
    """Choose the arm with highest posterior mean under the stationary decoder."""
    payoffs = task.payoffs(worlds())
    means = belief @ payoffs
    maximum = means.max(axis=-1, keepdims=True)
    # Scale the tolerance by the payoff magnitude so it also covers cancellation at zero.
    ties = maximum - means <= BELIEF_TIE_EPS * np.abs(payoffs).max()
    choice = ties / ties.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose((choice * means).sum(axis=-1), maximum[:, 0], atol=1e-13, rtol=0)
    return choice


def actions(weights, belief, belief_time, choice, xp=np):
    """Return ordinary actions at depths 1..T-1 and the mandatory first arm."""
    sampling, stopping, continuation = probabilities(weights, belief_time, xp)
    ordinary = xp.concatenate((continuation[..., None] * sampling, stopping[..., None] * choice), axis=-1)
    first = probabilities(weights, belief[0], xp)[0]
    return ordinary, first
