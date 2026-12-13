"""FSC task contracts, preserving historical VQ descriptors and normalization.

Four-/six-arm tasks are FSC-only registrations: adding them here does not
advertise unsupported VQ trainer layouts through its separate task registry.
"""
from collections import Counter
import math
from model_jax.task_metadata import descriptor as graph_descriptor, reward_normalizer as graph_normalizer

LEGACY_TASKS=('bandit3','disjoint2x2','disjoint3x2')
TASKS=(*LEGACY_TASKS,'bandit2','disjoint2x3','tree3x2','bandit4','bandit6')


def descriptor(name):
    if name not in TASKS:raise ValueError('Unsupported FSC task: '+name)
    if name in ('bandit4','bandit6'):
        arms=int(name[6:])
        return dict(tree_size=arms,tree_type=name,paths=tuple((i,) for i in range(arms)),horizon=10)
    return graph_descriptor(name)


def reward_normalizer(name,reward_values=None):
    if name not in ('bandit4','bandit6'):return graph_normalizer(name,reward_values)
    from model_jax.best30_protocol import REWARDS
    values=tuple(REWARDS if reward_values is None else map(float,reward_values))
    if not values or any(not math.isfinite(v) for v in values):raise ValueError('Finite reward support required')
    counts=Counter(values);cdf=previous=0.;expectation=0.;arms=int(name[6:])
    for value,count in sorted(counts.items()):
        cdf+=count/len(values);current=cdf**arms
        expectation+=value*(current-previous);previous=current
    return expectation
