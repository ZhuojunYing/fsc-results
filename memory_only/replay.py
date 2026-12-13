"""Replay objectives over the recorded history, conditional on that history."""
from functools import lru_cache
import numpy as np
from model.lookup import bins, tables
from model.environment import COST, T

def replay_numpy(z,data,sigma):
    a=data['arms'];b=data.get('bins',bins(data['signals'],sigma));n=len(a);K=len(z['stop']);v=tables(z);mass=np.zeros((n,K));mass[:,0]=1;terminal=np.zeros((n,T));survival=np.zeros_like(terminal);R=np.zeros(n)
    for t in range(T):
        Q=v['q'][:,a[:,t],b[:,t]].transpose(1,0,2);mass=np.einsum('nm,nmk->nk',mass,Q);survival[:,t]=mass.sum(-1)
        hazard=np.ones(K) if t==T-1 else v['s'];chosen=mass*hazard;terminal[:,t]=chosen.sum(-1);R+=np.sum((chosen@(v['tau'] if t==T-1 else v['d']))*data['payoffs'],-1);mass*=1-hazard
    N=terminal@np.arange(1,T+1);np.testing.assert_allclose(terminal.sum(-1),1,atol=1e-11,rtol=0);np.testing.assert_allclose(N,survival.sum(-1),atol=1e-10,rtol=0)
    return dict(reward=R,N=N,J=R-COST*N,terminal=terminal,survival=survival)


@lru_cache(maxsize=4)
def replay_kernels(K):
    import jax
    import jax.numpy as jnp
    if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
    def outcome(z,data):
        arms,bins,pay=data;Q=jax.nn.softmax(z['router'],-1);s=jax.nn.sigmoid(z['stop']);d=jax.nn.softmax(z['d'],-1);tau=jax.nn.softmax(z['tau'],-1)
        mass=jnp.zeros((len(arms),K)).at[:,0].set(1.)
        def step(carry,item):
            mass,R,N=carry;t,arm,b=item;mass=jnp.einsum('nm,nmk->nk',mass,Q[:,arm,b].transpose(1,0,2));N+=mass.sum(-1);h=jnp.where(t==29,jnp.ones_like(s),s);head=jnp.where(t==29,tau,d);R+=jnp.sum(((mass*h)@head)*pay,-1)
            return (mass*(1-h),R,N),None
        (_,R,N),_=jax.lax.scan(jax.checkpoint(step),(mass,jnp.zeros(len(arms)),jnp.zeros(len(arms))),(jnp.arange(T),arms.T,bins.T));return R,N,R-COST*N
    def loss(z,data,weights):return -jnp.sum(outcome(z,data)[2]*weights)/weights.sum()
    return jax.jit(outcome),jax.jit(jax.value_and_grad(loss))


def replay_data(data,indices,sigma):return tuple(np.asarray(v)[indices] for v in (data['arms'],data.get('bins',bins(data['signals'],sigma)),data['payoffs']))


def replay_predict(z,data,sigma,batch=256):
    fn,_=replay_kernels(len(z['stop']));parts=[]
    for start in range(0,len(data['arms']),batch):
        take=min(batch,len(data['arms'])-start);idx=np.minimum(np.arange(start,start+batch),len(data['arms'])-1);parts.append(np.stack([np.asarray(v)[:take] for v in fn(z,replay_data(data,idx,sigma))],-1))
    return np.concatenate(parts)
