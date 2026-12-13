"""Reward-structured routers. Only one categorical label persists at execution.

Anchor distributions are physical probabilities; polynomial coefficients and the
existing neural parameters are unconstrained. Every DP table is reconstructed
from the actual trainable parameters. No materialized-table optimizer exists.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from model_jax.fsc_disjoint import Controller, initial as lookup_initial

ANCHORS = {4: (-4., -1., 1., 4.), 6: (-4., -2., -1., 1., 2., 4.),
           8: (-4., -3., -2., -1., 1., 2., 3., 4.)}
KINDS = ('lookup', 'interpolated4', 'interpolated6', 'interpolated8',
         'linear', 'quadratic', 'neural_numeric')
PROJECTION_FLOOR = 1e-5  # same finite-logit convention as the native optimizer


def interpolation_weights(rewards, anchors):
    anchors = np.asarray(anchors, float)
    rewards = np.asarray(rewards, float)
    if rewards.ndim != 1 or not np.isfinite(rewards).all():
        raise ValueError('Finite one-dimensional reward query required')
    if anchors.ndim != 1 or len(anchors) < 2 or not (np.diff(anchors) > 0).all():
        raise ValueError('Strictly increasing anchors required')
    x = np.clip(rewards, anchors[0], anchors[-1])
    left = np.clip(np.searchsorted(anchors, x, side='right')-1, 0, len(anchors)-2)
    w = (x-anchors[left])/(anchors[left+1]-anchors[left])
    out = np.zeros((len(x), len(anchors)))
    out[np.arange(len(x)), left] = 1-w
    out[np.arange(len(x)), left+1] = w
    return out


def basis(rewards, degree, *, xp=np, clamp=True):
    r = xp.asarray(rewards)
    x = xp.clip(r, -4., 4.)/4 if clamp else r/4
    features = [xp.ones_like(x), x]
    if degree == 2: features.append(x*x-.46875)
    elif degree != 1: raise ValueError('Degree must be 1 or 2')
    return xp.stack(features, -1)


def probabilities(parameters, kind, rewards, *, xp=np):
    if kind.startswith('interpolated'):
        weights = xp.asarray(interpolation_weights(rewards, ANCHORS[int(kind[12:])]))
        return xp.einsum('ra,mnad->mnrd', weights, parameters)
    if kind in ('linear', 'quadratic'):
        logits = xp.einsum('rf,mnfd->mnrd', basis(rewards, 1 if kind=='linear' else 2, xp=xp), parameters)
        logits = logits-xp.max(logits, axis=-1, keepdims=True)
        p = xp.exp(logits)
        return p/p.sum(-1, keepdims=True)
    raise ValueError('Unknown structured router')


@dataclass(frozen=True, init=False)
class RewardController(Controller):
    parameters: np.ndarray
    kind: str
    rewards: tuple

    def __init__(self, pi, parameters, tau, kind, rewards):
        if kind not in KINDS or kind in ('lookup','neural_numeric'):
            raise ValueError('Known structured router required')
        p = np.asarray(parameters, np.float64).copy()
        K = len(pi); N = pi.shape[1]-tau.shape[1]
        features = int(kind[12:]) if kind.startswith('interpolated') else 2 if kind=='linear' else 3
        if p.shape != (K,N,features,K) or not np.isfinite(p).all():
            raise ValueError('Invalid structured router parameters')
        if kind.startswith('interpolated'):
            # The native simplex validator rejects invalid rows, without silently
            # normalizing a malformed probability table.
            from model_jax.bandit_fsc import simplex
            simplex(p, 'anchor probabilities')
        rewards = tuple(float(r) for r in rewards)
        if rewards != ANCHORS[8]: raise ValueError('Primary task requires original eight rewards')
        p.setflags(write=False)
        object.__setattr__(self,'parameters',p)
        object.__setattr__(self,'kind',kind)
        object.__setattr__(self,'rewards',rewards)
        super().__init__(pi, probabilities(p,kind,rewards), tau)

    def validate(self,t):
        super().validate(t)
        if tuple(t.rewards)!=self.rewards: raise ValueError('Router alphabet changed')

    def save(self,path):
        np.savez_compressed(path, pi=self.pi, q=self.q, tau=self.tau,
            routing_encoder=np.asarray(self.kind), parameters=self.parameters,
            rewards=np.asarray(self.rewards), schema=np.asarray('reward_routing_v1'))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            c=cls(f['pi'],f['parameters'],f['tau'],str(f['routing_encoder']),f['rewards'])
            saved=Controller(f['pi'],f['q'],f['tau'])
            if not np.allclose(c.q,saved.q,atol=1e-13,rtol=0):
                raise ValueError('Saved routing differs from its actual parameters')
            object.__setattr__(c,'q',saved.q)
            return c


def initial(t,K,seed,kind,width=64):
    base=lookup_initial(t,K,seed)
    if kind=='lookup': return base
    if kind=='neural_numeric':
        from model_jax.fsc_neural_routing import initial as neural_initial
        return neural_initial(t,K,seed,width)
    if kind.startswith('interpolated'):
        indices=[list(t.rewards).index(a) for a in ANCHORS[int(kind[12:])]]
        p=base.q[:,:,indices,:]
    else:
        rng=np.random.default_rng(np.random.SeedSequence([seed,K,t.nodes,981176]))
        degree=1 if kind=='linear' else 2
        p=rng.normal(0,.03,(K,t.nodes,degree+1,K))
        p[:,:,0,:]=rng.normal(0,.5,(K,t.nodes,K))
        # Gauge centering does not alter probabilities or impose label ordering.
        p-=p.mean(-1,keepdims=True)
    return RewardController(base.pi,p,base.tau,kind,t.rewards)


def query(c,rewards):
    """Diagnostic scalar interface, clamped to [-4,4]; returns flags as well."""
    r=np.atleast_1d(np.asarray(rewards,float))
    if not np.isfinite(r).all():raise ValueError('Finite rewards required')
    if isinstance(c,RewardController): q=probabilities(c.parameters,c.kind,r)
    elif hasattr(c,'router'):
        # Preserve the trained alphabet's scale, not max(abs(query)).
        memory,node,weight,bias,out,ob=c.router
        h=np.tanh(memory[:,None,None,:]+node[None,:,None,:]
            +np.clip(r,-4,4)[None,None,:,None]/4*weight+bias)
        z=h@out+ob;z-=z.max(-1,keepdims=True);q=np.exp(z);q/=q.sum(-1,keepdims=True)
    else:
        q=np.einsum('ra,mnad->mnrd',interpolation_weights(r,ANCHORS[8]),c.q)
    return q, (r < -4) | (r > 4)


def physical(c):
    return (c.pi,c.parameters,c.tau) if isinstance(c,RewardController) else (c.pi,c.router,c.tau) if hasattr(c,'router') else (c.pi,c.q,c.tau)


def masks_for(c):
    import jax
    return jax.tree_util.tree_map(lambda a:np.zeros_like(a,bool),physical(c))


def coordinates(c, floor=1e-5):
    def log(a):
        p=np.where(a==0,floor,a);return np.log(p/p.sum(-1,keepdims=True))
    if isinstance(c,RewardController):
        z=(log(c.pi), log(c.parameters) if c.kind.startswith('interpolated') else c.parameters.copy(),log(c.tau))
    elif hasattr(c,'router'): z=(log(c.pi),tuple(a.copy() for a in c.router),log(c.tau))
    else:z=tuple(log(a) for a in physical(c))
    return z,physical(c),masks_for(c)


def decode_arrays(z,reference,masks,kind,rewards,*,xp=np):
    def softmax(a):
        e=xp.exp(a-xp.max(a,axis=-1,keepdims=True));return e/e.sum(-1,keepdims=True)
    pi=xp.where(masks[0],reference[0],softmax(z[0]))
    tau=xp.where(masks[2],reference[2],softmax(z[2]))
    if kind=='neural_numeric':
        from model_jax.fsc_neural_routing import routing_probabilities
        p=tuple(xp.where(m,r,a) for a,r,m in zip(z[1],reference[1],masks[1]))
        q=routing_probabilities(p,rewards,xp=xp)
    else:
        p=xp.where(masks[1],reference[1],softmax(z[1]) if kind=='lookup' or kind.startswith('interpolated') else z[1])
        q=p if kind=='lookup' else probabilities(p,kind,rewards,xp=xp)
    return (pi,q,tau),p


def decode(z,reference,masks,c):
    kind=getattr(c,'kind','neural_numeric' if hasattr(c,'router') else 'lookup')
    arrays,p=decode_arrays(z,reference,masks,kind,getattr(c,'rewards',ANCHORS[8]))
    if isinstance(c,RewardController):return RewardController(arrays[0],p,arrays[2],kind,c.rewards)
    if hasattr(c,'router'):
        from model_jax.fsc_neural_routing import NeuralController
        return NeuralController(arrays[0],p,arrays[2],c.rewards)
    return Controller(*arrays)


def project_probabilities(target,degree):
    """Fixed least-squares projection of centered finite log probabilities."""
    log=np.log(np.maximum(target,PROJECTION_FLOOR));log-=log.mean(-1,keepdims=True)
    return np.einsum('fr,...rd->...fd',basis_pseudoinverse(degree),log)


def install_plan(c,p):
    from model_jax.fsc_disjoint import install_plan as lookup_plan
    if not isinstance(c,RewardController):
        if hasattr(c,'router'):
            from model_jax.fsc_neural_routing import install_plan as neural_plan
            return neural_plan(c,p)
        return lookup_plan(c,p)
    proposed,_,scope=lookup_plan(Controller(c.pi,c.q,c.tau),p)
    params=c.parameters.copy();masks=masks_for(c);m,n=p['node'],p['action']
    masks[0][m]=True
    if p['coupled_other_node'] is not None:masks[0][p['coupled_other_node']]=True
    if p['deadline_choice'] is not None:masks[2][m]=True
    if n<c.q.shape[1]:
        if c.kind.startswith('interpolated'):
            indices=[list(c.rewards).index(a) for a in ANCHORS[int(c.kind[12:])]]
            params[m,n]=proposed.q[m,n,indices,:]
        else:params[m,n]=project_probabilities(proposed.q[m,n],1 if c.kind=='linear' else 2)
        masks[1][m,n]=True
    result=RewardController(proposed.pi,params,proposed.tau,c.kind,c.rewards)
    if n<c.q.shape[1]:
        tv=.5*np.abs(result.q[m,n]-proposed.q[m,n]).sum(-1)
        logits=np.log(np.maximum(proposed.q[m,n],PROJECTION_FLOOR))
        scope.update(target_realized_TV_mean=float(tv.mean()),target_realized_TV_max=float(tv.max()),
            projection_clipping_fraction=float((proposed.q[m,n]<PROJECTION_FLOOR).mean()),
            target_logit_span=float(np.ptp(logits,axis=-1).max()))
    scope['protection_scope']='independent state/node anchor or coefficient block'
    return result,masks,scope


def configuration(kind='lookup',peak=0.,role='pilot'):
    if kind not in KINDS or role not in ('pilot','main') or not np.isfinite(peak) or peak<0:
        raise ValueError('Known router, nonnegative peak, and pilot/main role required')
    if kind not in ('lookup','neural_numeric') and peak!=0:
        raise ValueError('Interpolation/polynomial variants have no auxiliary objective')
    return dict(kind=kind,peak=float(peak),auxiliary='smoothness' if kind=='lookup' else
        'occupancy' if kind=='neural_numeric' else 'none',experiment_role=role,
        schedule='call_budget_frozen_at_trial_start_hold20_decay40_zero40',
        minimum_completed_zero_phase_call_fraction=.2,projection_log_floor=PROJECTION_FLOOR,
        polynomial_bias_sd=.5,polynomial_slope_sd=.03,polynomial_center=.46875,
        clamp_real_queries=True,initial_action_deadline_matched=True,
        final_selection='development_only' if role=='pilot' else 'registered_validation_then_locked_test')


def parse_seeds(text):
    result=[]
    for item in text.split(','):
        if '-' in item:
            lo,hi=map(int,item.split('-'));result.extend(range(lo,hi+1))
        else:result.append(int(item))
    if not result or len(set(result))!=len(result) or any(x<0 or x>=2**31-100 for x in result):
        raise ValueError('Distinct valid seeds required')
    return result


@lru_cache(maxsize=2)
def basis_pseudoinverse(degree):
    result=np.linalg.pinv(basis(ANCHORS[8],degree))
    result.setflags(write=False)
    return result
