"""Quadratic coefficients and reward-anchor proposals for the dense FSC."""

from dataclasses import dataclass

import numpy as np

from model.model import Controller, initial as lookup_initial
from model.reward_support import REWARDS

PROJECTION_FLOOR = 1e-5


def basis(rewards, degree, *, xp=np, clamp=True):
    r = xp.asarray(rewards)
    x = xp.clip(r, -4., 4.)/4 if clamp else r/4
    if degree != 2:
        raise ValueError("Quadratic router requires degree 2")
    return xp.stack([xp.ones_like(x), x, x*x-.46875], -1)


def probabilities(parameters, rewards):
    logits = np.einsum('rf,mnfd->mnrd', basis(rewards, 2), parameters)
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(-1, keepdims=True)


@dataclass(frozen=True, init=False)
class RewardController(Controller):
    parameters: np.ndarray
    kind = "quadratic"
    rewards = REWARDS

    def __init__(self, pi, parameters, tau):
        p = np.asarray(parameters, np.float64).copy()
        K = len(pi)
        N = pi.shape[1] - tau.shape[1]
        if p.shape != (K, N, 3, K) or not np.isfinite(p).all():
            raise ValueError("Invalid quadratic router coefficients")
        p.setflags(write=False)
        object.__setattr__(self, "parameters", p)
        super().__init__(pi, probabilities(p, self.rewards), tau)

    def validate(self, t):
        super().validate(t)
        if tuple(t.rewards) != self.rewards:
            raise ValueError("Router reward support changed")


def initial(t, K, seed):
    base = lookup_initial(t, K, seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed,K,t.nodes,981176]))
    p = rng.normal(0,.03,(K,t.nodes,3,K))
    p[:,:,0,:] = rng.normal(0,.5,(K,t.nodes,K))
    p -= p.mean(-1, keepdims=True)
    return RewardController(base.pi, p, base.tau)


def physical(c):
    return (c.pi,c.parameters,c.tau)


def masks_for(c):
    import jax
    return jax.tree_util.tree_map(lambda a:np.zeros_like(a,bool),physical(c))


def coordinates(c, floor=1e-5):
    def log(a):
        p = np.where(a == 0, floor, a)
        return np.log(p / p.sum(-1, keepdims=True))

    return (log(c.pi), c.parameters.copy(), log(c.tau)), physical(c), masks_for(c)


def project_probabilities(target,degree):
    """Fixed least-squares projection of centered finite log probabilities."""
    log=np.log(np.maximum(target,PROJECTION_FLOOR));log-=log.mean(-1,keepdims=True)
    return np.einsum('fr,...rd->...fd',basis_pseudoinverse(degree),log)


def install_plan(c,p):
    from model.native import install_plan as lookup_plan
    proposed,_,scope=lookup_plan(Controller(c.pi,c.q,c.tau),p)
    params=c.parameters.copy();masks=masks_for(c);m,n=p['node'],p['action']
    masks[0][m]=True
    if p['coupled_other_node'] is not None:masks[0][p['coupled_other_node']]=True
    if p['deadline_choice'] is not None:masks[2][m]=True
    if n<c.q.shape[1]:
        params[m,n]=project_probabilities(proposed.q[m,n],2)
        masks[1][m,n]=True
    result=RewardController(proposed.pi,params,proposed.tau)
    if n<c.q.shape[1]:
        tv=.5*np.abs(result.q[m,n]-proposed.q[m,n]).sum(-1)
        logits=np.log(np.maximum(proposed.q[m,n],PROJECTION_FLOOR))
        scope.update(target_realized_TV_mean=float(tv.mean()),target_realized_TV_max=float(tv.max()),
            projection_clipping_fraction=float((proposed.q[m,n]<PROJECTION_FLOOR).mean()),
            target_logit_span=float(np.ptp(logits,axis=-1).max()))
    scope['protection_scope']='independent state/node anchor or coefficient block'
    return result,masks,scope


def basis_pseudoinverse(degree):
    result=np.linalg.pinv(basis(REWARDS,degree))
    result.setflags(write=False)
    return result
