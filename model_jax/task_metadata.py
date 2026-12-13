"""Task descriptors and exact normalizers used by the FSC."""
from collections import Counter
import math

TASKS={
    'bandit2':dict(tree_size=2,tree_type='legacy',paths=((0,),(1,)),horizon=10),
    'bandit3':dict(tree_size=3,tree_type='bandit3',paths=((0,),(1,),(2,)),horizon=10),
    'disjoint2x2':dict(tree_size=4,tree_type='disjoint2x2',paths=((0,1),(2,3)),horizon=12),
    'disjoint3x2':dict(tree_size=6,tree_type='disjoint3x2',paths=((0,1),(2,3),(4,5)),horizon=12),
    'disjoint2x3':dict(tree_size=6,tree_type='disjoint2x3',paths=((0,1,2),(3,4,5)),horizon=12),
    'disjoint4x2':dict(tree_size=8,tree_type='disjoint4x2',paths=((0,1),(2,3),(4,5),(6,7)),horizon=16),
    'disjoint2x4':dict(tree_size=8,tree_type='disjoint2x4',paths=((0,1,2,3),(4,5,6,7)),horizon=16),
    # No rewarded root: each first-level node is shared by its two leaves.
    'tree2x2':dict(tree_size=6,tree_type='tree2x2',paths=((0,1),(0,2),(3,4),(3,5)),horizon=12),
    'tree3x2':dict(tree_size=9,tree_type='tree3x2',paths=((0,1),(0,2),(3,4),(3,5),(6,7),(6,8)),horizon=12),
}


def descriptor(name,horizon=None):
    if name not in TASKS:raise ValueError('Unsupported VQ task: '+name)
    result=dict(TASKS[name]);result['horizon']=result['horizon'] if horizon is None else horizon
    if not isinstance(result['horizon'],int) or result['horizon']<1:raise ValueError('Positive observation horizon required')
    return result


def reward_normalizer(name, reward_values=None):
    """Exact E[max path reward], preserving shared-node dependencies in trees.

    Convolve rewards along disjoint paths; for a two-level tree, each branch's
    best payoff is its parent reward plus the maximum of its two leaf rewards.
    Only different first-level branches are independent.
    """
    from model_jax.best30_protocol import REWARDS
    values=REWARDS if reward_values is None else tuple(map(float,reward_values))
    if not values or any(not math.isfinite(v) for v in values):raise ValueError('Finite nonempty reward support required')
    def maximum(pmf,n):
        cdf=previous=0.;result={}
        for value,p in sorted(pmf.items()):
            cdf+=p;current=cdf**n;result[value]=current-previous;previous=current
        return result
    reward_pmf=Counter()
    for value in values:reward_pmf[value]+=1/len(values)
    spec=descriptor(name)
    tree=name.startswith('tree')
    pmf=maximum(reward_pmf,2) if tree else {0:1.}
    for _ in range(1 if tree else len(spec['paths'][0])):
        nxt=Counter()
        for total,p in pmf.items():
            for reward,q in reward_pmf.items():nxt[total+reward]+=p*q
        pmf=dict(nxt)
    best=maximum(pmf,len(spec['paths'])//2 if tree else len(spec['paths']))
    return sum(value*p for value,p in best.items())
