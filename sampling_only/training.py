"""Memory-bounded per-K kernels, averaged gradients and ONE shared Adam update."""
from functools import partial

import numpy as np
from model.occupancy import population
from sampling_only import policy, transfer


def functions(t, K, architecture="features"):
    import jax

    if not jax.config.read("jax_enable_x64"):
        raise ValueError("Float64 required")
    worlds, _ = population(t)
    if K == 64:
        from model.grouped import actor_functions

        return actor_functions(t, worlds, partial(policy.actions, architecture=architecture))
    import jax.numpy as j
    obs=t.observations(worlds);R=j.asarray(t.payoffs(worlds))
    def tables(z,G,actor_inputs,choice):
        p, stopping, continuation = policy.probabilities(z, actor_inputs, architecture, j)
        pi = j.concatenate((continuation[:, None] * p, stopping[:, None] * choice), axis=-1)
        first = p[0]
        kernels=j.stack([G[:,i,obs[:,i],:].transpose(1,0,2) for i in range(3)],1)
        transition=j.einsum('mi,wimn->wmn',pi[:,:3],kernels)
        first=j.einsum('i,win->wn',first,kernels[:,:,0,:])
        return pi,transition,first,continuation
    def loss(z,G,actor_inputs,choice,tau):
        pi,T,first,continuation=tables(z,G,actor_inputs,choice)
        immediate=R@pi[:,3:].T-t.opportunity*continuation[None,:]
        def step(V,_):return immediate+j.einsum('wmn,wn->wm',T,V),None
        V,_=jax.lax.scan(step,R@tau.T,None,length=t.T-1)
        return -j.mean(-t.opportunity+j.sum(first*V,-1))
    def flow(z,G,actor_inputs,choice,tau):
        pi,T,rho,_=tables(z,G,actor_inputs,choice)
        def step(carry,_):
            mass,reward,N=carry
            reward+=j.sum((mass@pi[:,3:])*R,-1)
            N+=mass@pi[:,:3].sum(-1)
            return (j.einsum('wm,wmn->wn',mass,T),reward,N),None
        (rho,r,N),_=jax.lax.scan(step,(rho,j.zeros(len(worlds)),j.ones(len(worlds))),None,length=t.T-1)
        r+=j.sum((rho@tau)*R,-1)
        return j.stack((j.mean(r),j.mean(N),j.mean(r-t.opportunity*N)))
    return dict(vg=jax.jit(jax.value_and_grad(loss)),value=jax.jit(loss),flow=jax.jit(flow))


def inputs(c, data, architecture="features"):
    return c.q, policy.inputs(data, architecture), data["d"], data["tau"]


class Pool:
    def __init__(self,t,items,architecture="features"):
        if not items:raise ValueError('Empty router pool')
        self.t=t;self.items=items;self.n=len(items);self.kernels={}
        self.architecture = architecture
        self.inputs=[]
        for c,data in items:
            if c.K not in self.kernels:self.kernels[c.K]=functions(t,c.K,architecture)
            self.inputs.append((c.K, inputs(c, data, architecture)))
    def vg(self,z):
        value=0.;g={k:np.zeros_like(v) for k,v in z.items()}
        for K,args in self.inputs:
            v,grad=self.kernels[K]['vg'](z,*args);value+=float(v)
            for key in g:g[key]+=np.asarray(grad[key])
        return value/self.n,{k:v/self.n for k,v in g.items()}
    def flow(self,z,individual=False):
        rows=np.asarray([np.asarray(self.kernels[K]['flow'](z,*args)) for K,args in self.inputs])
        if not np.isfinite(rows).all():raise ValueError('Nonfinite pooled physical DP')
        if abs(rows[:,2]-rows[:,0]+self.t.opportunity*rows[:,1]).max()>1e-10:raise ValueError('R-cost*N differs from J')
        return rows if individual else rows.mean(0)
    def value(self,z):return float(self.flow(z)[2])
    def independent(self,z):
        values=[]
        for c,data in self.items:
            candidate,first=transfer.tables(c,data,z,self.architecture)
            p=transfer.forward(self.t,candidate,first,data['worlds'])['population']
            values.append([p[k] for k in ('reward','observations','J')])
        return np.asarray(values).mean(0)
