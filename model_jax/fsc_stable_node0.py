"""Opt-in equivalent interior K2 coordinates; forced first action reads r directly."""
from functools import lru_cache
import time
import numpy as np
from model_jax.bandit_fsc import Controller
from model_jax.fsc_policy_free_optimization import task,Budget,LimitReached

DIMENSION=40


def bounds(floor):
    if not 0<floor<.5:raise ValueError('Strict positive interior node0 mass floor required')
    lo=np.zeros(40);hi=np.ones(40);lo[0]=floor;hi[0]=1-floor
    return lo,hi


def decode(z):
    z=np.asarray(z,dtype=np.float64)
    if z.shape!=(40,) or not np.isfinite(z).all() or z.min()<-1e-12 or z.max()>1+1e-12:raise ValueError('40 feasible finite coordinates required')
    s,r,u=z[:3];a,b,c=z[3:6]
    pi=np.array([[s*r,s*(1-r),(1-s)*u,(1-s)*(1-u)],
        [a,(1-a)*b,(1-a)*(1-b)*c,(1-a)*(1-b)*(1-c)]])
    q=np.stack((z[6:38],1-z[6:38]),-1).reshape(2,2,8,2)
    tau=np.stack((z[38:],1-z[38:]),-1)
    return Controller(pi,q,tau)


def encode(c,floor=1e-8):
    """Comparison/initialization inverse only; NEVER used by stable objectives."""
    s=c.pi[0,:2].sum();remaining=1-c.pi[1,0]
    if not floor<=s<=1-floor or remaining<=0 or c.pi[1,2:].sum()<=0:
        raise ValueError('Boundary inverse unavailable; no invented conditional probabilities')
    a=c.pi[1,0];b=c.pi[1,1]/remaining;c1=c.pi[1,2]/c.pi[1,2:].sum()
    z=np.r_[s,c.pi[0,0]/s,c.pi[0,2]/(1-s),a,b,c1,c.q[...,0].ravel(),c.tau[:,0]]
    np.testing.assert_allclose(decode(z).pi,c.pi,atol=2e-15,rtol=0)
    return z


def evaluate(z,cost=.05):
    """Stable NumPy forward/backward path: no inverse mass or old fallback."""
    t=task(cost);c=decode(z);s,r,u=np.asarray(z)[:3];kernel=np.einsum('sib,mibn->simn',t.likelihood,c.q)
    def policy(depth):
        p=c.pi.copy()
        if depth==0:p[0]=[r,1-r,0.,0.]
        return p
    V=np.empty((5,t.S,2));V[-1]=t.states@c.tau.T
    for depth in range(3,-1,-1):
        p=policy(depth);future=np.einsum('simn,sn->sim',kernel,V[depth+1])
        V[depth]=t.states@p[:,2:].T+np.einsum('mi,sim->sm',p[:,:2],future-cost)
    rho=np.zeros((5,t.S,2));rho[0,:,0]=t.prior;seen=np.zeros((4,t.S,2));seen[0,:,0]=t.prior
    stop=np.zeros(5);choice=np.zeros(2);samples=np.zeros(2);R=0.;revisits=0.
    for depth in range(4):
        p=policy(depth);terminal=rho[depth]@p[:,2:];stop[depth]=terminal.sum();choice+=terminal.sum(0);R+=float((terminal*t.states).sum())
        samples+=np.einsum('sm,mi->i',rho[depth],p[:,:2]);nxt=np.zeros_like(seen)
        for mask in range(4):
            for arm in range(2):
                flow=seen[mask]*p[None,:,arm]
                if mask&(1<<arm):revisits+=flow.sum()
                nxt[mask|(1<<arm)]+=np.einsum('sm,smn->sn',flow,kernel[:,arm])
        seen=nxt;rho[depth+1]=seen.sum(0)
        if abs(rho[depth+1].sum()+stop[:depth+1].sum()-1)>1e-11:raise ValueError('Stable probability conservation failed')
    terminal=rho[-1]@c.tau;stop[-1]=terminal.sum();choice+=terminal.sum(0);R+=float((terminal*t.states).sum());N=float(samples.sum());J=R-cost*N
    if abs(J-t.prior@V[0,:,0])>1e-10 or abs(stop.sum()-1)>1e-11:raise ValueError('Stable exact DP mismatch')
    return dict(J=J,reward=R,observations=N,expected_revisits=float(revisits),rho=rho,V=V,
        stop_time_distribution=stop,terminal_choice_probabilities=choice,deadline_probability=float(stop[-1]),initial_probs=np.array([r,1-r]))


@lru_cache(maxsize=1)
def functions():
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    t=task(0.);states=jnp.asarray(t.states);prior=jnp.asarray(t.prior);L=jnp.asarray(t.likelihood)
    def loss(z,cost):
        s,r,u=z[:3];a,b,c=z[3:6]
        pi=jnp.array([[s*r,s*(1-r),(1-s)*u,(1-s)*(1-u)],
            [a,(1-a)*b,(1-a)*(1-b)*c,(1-a)*(1-b)*(1-c)]])
        q=jnp.stack((z[6:38],1-z[6:38]),-1).reshape(2,2,8,2);tau=jnp.stack((z[38:],1-z[38:]),-1)
        kernel=jnp.einsum('sib,mibn->simn',L,q);V=states@tau.T
        for depth in range(3,-1,-1):
            p=pi.at[0].set(jnp.array([r,1-r,0.,0.])) if depth==0 else pi
            future=jnp.einsum('simn,sn->sim',kernel,V)
            V=states@p[:,2:].T+jnp.einsum('mi,sim->sm',p[:,:2],future-cost)
        return -(prior@V[:,0])
    return dict(value=jax.jit(loss),vg=jax.jit(jax.value_and_grad(loss)),population=jax.jit(jax.vmap(loss,in_axes=(0,None))))
