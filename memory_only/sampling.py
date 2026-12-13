"""External teachers own all acquisition and stopping decisions."""
import numpy as np
from scipy.special import softmax

from model.environment import REWARD_VALUES as REWARDS


def posterior(counts,sums,sigma=8.):
    return softmax((sums[...,None]*REWARDS-.5*counts[...,None]*REWARDS**2)/sigma**2,-1)


def rank_weights(values, tolerance=1e-12):
    """[episode,arm,rank], averaging tied arms over all of their occupied ranks."""
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise ValueError('Three finite rank values required')
    order = np.argsort(-values, axis=-1, kind='stable')
    sorted_values = np.take_along_axis(values, order, -1)
    # Connected groups of adjacent near-ties form a symmetric equivalence class.
    groups = np.c_[np.ones(len(values), int), np.diff(-sorted_values, axis=-1) > tolerance].cumsum(-1)
    equal = groups[:, :, None] == groups[:, None, :]
    ordered = equal/equal.sum(-1, keepdims=True)
    result = np.zeros_like(ordered, dtype=float)
    result[np.arange(len(values))[:, None], order] = ordered
    return result
