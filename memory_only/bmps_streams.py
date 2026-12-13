"""Frozen episode-level BMPS ensembles, continued after their original stop."""
import numpy as np
from memory_only import bmps
from memory_only import sampling as samplers

DELTAS = (0, 3, 6, 9)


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


def scores(policy, counts, sums, ids, ties):
    """Exact producing VOC calculation, including its 1e-10 tie perturbation."""
    one, item, full, _ = bmps.compiled_features(policy.normalizer, policy.sigma)(counts, sums)
    w = policy.weights[policy.policy_ids[np.asarray(ids)]]
    return (w[:, 1, None]*np.asarray(one) + w[:, 2, None]*np.asarray(item)
            + w[:, 3, None]*np.asarray(full)[:, None] - policy.cost - w[:, 0, None]
            + 1e-10*np.asarray(ties))


def generate(data, policy):
    """No learner arguments. Noise is keyed by episode/physical arm/visit number."""
    if not isinstance(policy, bmps.BMPSPolicy) or data['sigma'] != policy.sigma:
        raise ValueError('Matching frozen BMPS policy required')
    worlds = data['worlds']; n = len(worlds); T = data['noise'].shape[-1]
    if T != 30:
        raise ValueError('Primary horizon is T30')
    frozen = policy.weights.tobytes(); policy.reset(n, data['teacher'])
    counts = np.zeros((n, 3), int); sums = np.zeros((n, 3))
    arms = np.zeros((n, T), np.int32); signals = np.zeros((n, T))
    original_N = np.full(n, T, np.int32)
    stopped = np.zeros(n, bool)
    full_reward = np.empty((n, T)); posterior_value = np.empty((n, T)); post_rank = np.empty((n, T, 3))
    true_rank = np.empty_like(post_rank); uncertainty = np.empty((n, T))
    truth = rank_weights(worlds); ids = np.arange(n)
    for depth in range(T):
        post = samplers.posterior(counts, sums, policy.sigma)
        means = post @ samplers.REWARDS
        uncertainty[:, depth] = -np.sum(post*np.log(np.maximum(post, 1e-300)), axis=(1, 2))
        voc = scores(policy, counts, sums, ids, data['teacher_ties'][:, depth])
        if depth:
            stopping = (~stopped) & (voc.max(-1) <= 0)
            original_N[stopping] = depth; stopped |= stopping
        arm = voc.argmax(-1)  # The same conditional rule even when every VOC is negative.
        post_rank[:, depth] = rank_weights(means)[ids, arm]
        true_rank[:, depth] = truth[ids, arm]
        signal = worlds[ids, arm] + policy.sigma*data['noise'][ids, arm, counts[ids, arm]]
        arms[:, depth] = arm; signals[:, depth] = signal
        counts[ids, arm] += 1; sums[ids, arm] += signal
        means = samplers.posterior(counts, sums, policy.sigma) @ samplers.REWARDS
        choice = means.argmax(-1)  # Preserve the producing terminal tie convention.
        full_reward[:, depth] = worlds[ids, choice]/policy.normalizer
        posterior_value[:, depth] = means.max(-1)/policy.normalizer
    if policy.weights.tobytes() != frozen:
        raise ValueError('The ensemble changed')
    return dict(arms=arms, signals=signals, N_B=original_N, worlds=worlds,
                payoffs=worlds/policy.normalizer, full_history_reward=full_reward,
                full_history_posterior_value=posterior_value,
                rank_true=true_rank, rank_posterior=post_rank,
                posterior_entropy=uncertainty, policy_ids=policy.policy_ids.copy(),
                episode=np.arange(n, dtype=np.int64))


def prefix(master, delta):
    if delta not in DELTAS:
        raise ValueError('Unregistered extension')
    return dict(arms=master['arms'], signals=master['signals'], payoffs=master['payoffs'],
                N=np.minimum(master['N_B']+delta, 30).astype(np.int32))


def generate_bank(n, seed, weights, normalizer=2.34375, sigma=4., chunk=512):
    """One master bank; chunking cannot change its registered random streams."""
    data = samplers.bank(n, seed, sigma=sigma); pieces = []
    policy = bmps.BMPSPolicy(weights, normalizer, cost=.01, sigma=sigma)
    for start in range(0, n, chunk):
        stop = min(n, start+chunk)
        part = {k: v[start:stop] if isinstance(v, np.ndarray) else v for k, v in data.items()}
        result = generate(part, policy); result['episode'] += start; pieces.append(result)
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
