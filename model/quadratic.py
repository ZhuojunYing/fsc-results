"""Continuous Gaussian observations for the current quadratic Bandit3 FSC.

One K-state label is the entire persistent memory. Hidden rewards stay fixed;
each revisit gets independent observation noise. Training integrates routing
with deterministic Gaussian quadrature (an approximation); simulation uses the
actual continuous Gaussian interface. Old noiseless tasks are unchanged.
"""
from functools import lru_cache
import numpy as np
from model.environment import Task
from model.base_training.quadratic_runner import run_function
from model import native
from model import reward_router as routing




@lru_cache(maxsize=64)
def quadrature(sigma,order,clipped):
    """Unclipped GH; clipped GL interior plus exact Gaussian tail atoms."""
    rewards=np.asarray(routing.ANCHORS[8])
    if sigma==0:return rewards[:,None],np.ones((8,1))
    if not clipped:
        nodes,weights=np.polynomial.hermite.hermgauss(order)
        observations=rewards[:,None]+np.sqrt(2.)*sigma*nodes[None,:]
        weights=np.broadcast_to(weights/np.sqrt(np.pi),(8,order)).copy()
    else:
        from scipy.special import ndtr
        nodes,weights=np.polynomial.legendre.leggauss(order)
        observations=np.broadcast_to(np.r_[-4.,4*nodes,4.],(8,order+2)).copy()
        z=(observations[:,1:-1]-rewards[:,None])/sigma
        weights=np.c_[ndtr((-4-rewards)/sigma),
            4*weights[None,:]*np.exp(-z*z/2)/(np.sqrt(2*np.pi)*sigma),
            ndtr((rewards-4)/sigma)]
    np.testing.assert_allclose(weights.sum(-1),1.,atol=1e-12,rtol=0)
    weights=weights/weights.sum(-1,keepdims=True)
    observations.setflags(write=False);weights.setflags(write=False)
    return observations,weights


def observe_probabilities(parameters,observations,clip=False,*,xp=np):
    z=xp.einsum('rf,mnfd->mnrd',
        routing.basis(observations,2,xp=xp,clamp=clip),parameters)
    z=z-xp.max(z,axis=-1,keepdims=True)
    p=xp.exp(z)
    return p/p.sum(-1,keepdims=True)


def integrated_routing(parameters,sigma,order=64,clip=False,*,xp=np):
    observations,weights=quadrature(float(sigma),int(order),bool(clip))
    p=observe_probabilities(parameters,xp.asarray(observations.ravel()),clip,xp=xp)
    p=p.reshape(parameters.shape[0],parameters.shape[1],8,observations.shape[1],parameters.shape[-1])
    return xp.einsum('mnrsd,rs->mnrd',p,xp.asarray(weights))


def query_selected(c, states, arms, observations):
    """Evaluate selected transition rows at raw observations."""
    features = routing.basis(np.asarray(observations), 2, clamp=c.clip_observations)
    logits = np.einsum('bf,bfd->bd', features, c.parameters[np.asarray(states), np.asarray(arms)])
    logits -= logits.max(-1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(-1, keepdims=True)
    return probabilities


class QuadraticController(routing.RewardController):
    def __init__(self,pi,parameters,tau,sigma,order=64,clip=False):
        super().__init__(pi,parameters,tau,'quadratic',routing.ANCHORS[8])
        if not np.isfinite(sigma) or sigma<0:raise ValueError('Nonnegative observation sigma required')
        object.__setattr__(self,'sigma',float(sigma))
        object.__setattr__(self,'quadrature_order',int(order))
        object.__setattr__(self,'clip_observations',bool(clip))
        q=integrated_routing(self.parameters,self.sigma,self.quadrature_order,self.clip_observations)
        q.setflags(write=False);object.__setattr__(self,'q',q)

    def query_selected(self, states, arms, observations):
        return query_selected(self, states, arms, observations)

    def validate(self,t):
        super().validate(t)
        if (self.sigma!=t.sigma or self.quadrature_order!=t.quadrature_order
            or self.clip_observations!=t.clip_observations):raise ValueError('Noisy observation interface changed')

    def save(self,path):
        np.savez_compressed(path,pi=self.pi,parameters=self.parameters,tau=self.tau,q=self.q,
            sigma=self.sigma,quadrature_order=self.quadrature_order,
            clip_observations=self.clip_observations,schema='quadratic_gaussian_bandit3_v1')

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['schema'])!='quadratic_gaussian_bandit3_v1':raise ValueError('Wrong controller schema')
            c=cls(f['pi'],f['parameters'],f['tau'],float(f['sigma']),int(f['quadrature_order']),bool(f['clip_observations']))
            np.testing.assert_allclose(c.q,f['q'],atol=1e-13,rtol=0)
            return c


def initial(t,K,seed):
    c=routing.initial(native.Task('bandit3',t.opportunity),K,seed,'quadratic')
    return QuadraticController(c.pi,c.parameters,c.tau,t.sigma,t.quadrature_order,t.clip_observations)


def decode(z,reference,masks,c):
    from scipy.special import softmax
    pi=np.where(masks[0],reference[0],softmax(np.asarray(z[0]),axis=-1))
    parameters=np.where(masks[1],reference[1],np.asarray(z[1]))
    tau=np.where(masks[2],reference[2],softmax(np.asarray(z[2]),axis=-1))
    return QuadraticController(pi,parameters,tau,c.sigma,c.quadrature_order,c.clip_observations)


def install_plan(c,plan):
    # Preserve the current reward-anchor coefficient proposal, then evaluate its
    # actual Gaussian-integrated mapping. Hidden rewards never enter execution.
    raw=routing.RewardController(c.pi,c.parameters,c.tau,'quadratic',c.rewards)
    proposal,masks,scope=routing.install_plan(raw,plan)
    realized=QuadraticController(proposal.pi,proposal.parameters,proposal.tau,
        c.sigma,c.quadrature_order,c.clip_observations)
    scope['routing_objective']='continuous Gaussian integrated; anchor proposals only'
    return realized,masks,scope


def functions(t,K,worlds,chunk=64):
    import jax
    import jax.numpy as jnp
    base=native.functions(t,K,worlds,chunk)
    def full(z,reference,masks,xx,yy,ww):
        pi=jnp.where(masks[0],reference[0],jax.nn.softmax(z[0],-1))
        parameters=jnp.where(masks[1],reference[1],z[1])
        tau=jnp.where(masks[2],reference[2],jax.nn.softmax(z[2],-1))
        q=integrated_routing(parameters,t.sigma,t.quadrature_order,t.clip_observations,xp=jnp)
        x=jnp.concatenate([a.ravel() for a in (pi,q,tau)])
        return base['compiled']['value'](x,xx,yy,ww)
    full_vg=jax.jit(jax.value_and_grad(full))
    def rebind(bank):
        bound=base['rebind'](bank)
        return dict(value=bound['value'],vg=bound['vg'],
            full_vg=lambda z,r,m:full_vg(z,r,m,*bound['data']),
            rebind=rebind,compiled=bound['compiled'],data=bound['data'])
    return rebind(worlds)




def simulate(t,c,worlds,noise,policy_uniforms,memory_uniforms,role='test'):
    """Fresh continuous observations, shared physical-node/step noise bank."""
    from model.reward_reporting import trial_reward_fields
    c.validate(t);n=len(worlds);pay=t.payoffs(worlds);N=t.nodes
    if noise.shape!=(n,t.T+1,N) or policy_uniforms.shape!=(n,t.T+1) or memory_uniforms.shape!=(n,t.T+1):
        raise ValueError('Unexpected simulation bank shape')
    state=np.zeros(n,np.int32);alive=np.ones(n,bool);rows=[None]*n
    for depth in range(t.T+1):
        ids=np.flatnonzero(alive)
        if not len(ids):break
        probs=native.action_table(t,c,depth)[state[ids]]
        cdf=np.cumsum(probs,axis=-1);cdf[:,-1]=1.
        actions=(policy_uniforms[ids,depth,None]>=cdf).sum(-1)
        stop=actions>=N;finished=ids[stop]
        for idx,action,prob in zip(finished,actions[stop],probs[stop]):
            terminal=prob[N:]/prob[N:].sum();choice=int(action-N)
            rows[idx]=dict(trial=int(idx),selected_arm=choice,
                selected_reward_raw=float(pay[idx,choice]*t.reward_norm),
                **trial_reward_fields(float(terminal@pay[idx]),float(pay[idx,choice]),depth,t.opportunity,role))
        alive[finished]=False
        observe=ids[~stop];nodes=actions[~stop]
        if len(observe):
            if depth==t.T:raise ValueError('Observation at forced deadline')
            signal=worlds[observe,nodes]+t.sigma*noise[observe,depth,nodes]
            prob=query_selected(c,state[observe],nodes,signal)
            cdf=np.cumsum(prob,axis=-1);cdf[:,-1]=1.
            state[observe]=(memory_uniforms[observe,depth,None]>=cdf).sum(-1)
    if alive.any() or any(row is None for row in rows):raise ValueError('Nonterminating FSC')
    return rows
