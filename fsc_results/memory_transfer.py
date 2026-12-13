"""Frozen sampling tables for the matched receiver-state experiment."""

import numpy as np

from noisy_fsc_closed_loop.model import Sampling


def sampling_table(donor_policy, first, receiver_belief, donor_given_world, *, same_controller=False):
    """Apply the donor's arm probabilities to a receiver label space.

    For cross-capacity cases, receiver_belief[t, m, w] is the frozen
    reference decoder, and donor_given_world[t, w, m] is the donor's
    memory distribution under forced continuation. The diagonal uses the
    original arm table for the identical reference controller.
    """
    if same_controller:
        if donor_policy.shape[0] != receiver_belief.shape[1]:
            raise ValueError("Identical controllers must have the same number of labels")
        policy = np.broadcast_to(donor_policy, (29, *donor_policy.shape))
    else:
        arm_given_world = donor_given_world @ donor_policy
        policy = receiver_belief @ arm_given_world
        np.testing.assert_allclose(policy.sum(-1), 1., atol=1e-12, rtol=0)
    return Sampling(policy, first)
