"""Apply learned conditional arm weights to a frozen target controller."""

import numpy as np

from sampling_only import policy


def tables(c, data, weights):
    policy.validate_weights(weights)
    continuation = c.pi[:, :3].sum(axis=-1)
    pi, first = policy.actions(weights, data["arm"], continuation, c.pi[:, 3:])
    if not np.isfinite(pi).all() or abs(pi.sum(axis=-1) - 1).max() > 1e-12:
        raise ValueError("Invalid arm-only action table")
    return c.replace(pi=pi, q_override=c.q), first


def forward(t, c, first, worlds, chunk=64):
    """Forward population and occupancy with an explicit first-arm policy."""
    from model.evaluation import forward as propagate

    result = propagate(t, c, worlds, chunk, first=first, keep_occupancy=True)
    result["population"] = dict(reward=float(result["reward"].mean()),
                                observations=float(result["observations"].mean()),
                                J=float(result["utility"].mean()))
    return result
