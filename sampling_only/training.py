"""Memory-bounded per-K kernels, averaged gradients and ONE shared Adam update."""
import numpy as np
from sampling_only import transfer as model


def functions(old,t,K):
    if K == 64:
        from model.grouped import feature_functions

        return feature_functions(old, t, K)
    import jax
    import jax.numpy as j
    if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
    worlds,_=old.population(t);obs=t.observations(worlds);R=j.asarray(t.payoffs(worlds))
    def tables(z,G,F,H,d,tau):
        p,s,cont=old.features.probabilities(z,F,H,j)
        pi=j.concatenate((cont[:,None]*p,s[:,None]*d),-1)
        kernels=j.stack([G[:,i,obs[:,i],:].transpose(1,0,2) for i in range(3)],1)
        transition=j.einsum('mi,wimn->wmn',pi[:,:3],kernels)
        first=j.einsum('i,win->wn',p[0],kernels[:,:,0,:])
        return pi,transition,first
    def loss(z,G,F,H,d,tau):
        pi,T,first=tables(z,G,F,H,d,tau)
        immediate=R@pi[:,3:].T-t.opportunity*pi[:,:3].sum(-1)[None,:]
        def step(V,_):return immediate+j.einsum('wmn,wn->wm',T,V),None
        V,_=jax.lax.scan(step,R@tau.T,None,length=t.T-1)
        return -j.mean(-t.opportunity+j.sum(first*V,-1))
    def flow(z,G,F,H,d,tau):
        pi,T,rho=tables(z,G,F,H,d,tau)
        def step(carry,_):
            mass,reward,N=carry
            reward+=j.sum((mass@pi[:,3:])*R,-1)
            N+=mass@pi[:,:3].sum(-1)
            return (j.einsum('wm,wmn->wn',mass,T),reward,N),None
        (rho,r,N),_=jax.lax.scan(step,(rho,j.zeros(len(worlds)),j.ones(len(worlds))),None,length=t.T-1)
        r+=j.sum((rho@tau)*R,-1)
        return j.stack((j.mean(r),j.mean(N),j.mean(r-t.opportunity*N)))
    return dict(vg=jax.jit(jax.value_and_grad(loss)),value=jax.jit(loss),flow=jax.jit(flow))


class Pool:
    def __init__(self,old,t,items):
        from model.initialization import factor
        if not items:raise ValueError('Empty router pool')
        self.old=old;self.t=t;self.items=items;self.n=len(items);self.kernels={}
        self.inputs=[]
        for c,data in items:
            if c.K not in self.kernels:self.kernels[c.K]=functions(old,t,c.K)
            self.inputs.append((c.K,(np.asarray(c.q),data['arm'],data['stop'],factor(c.pi)[2],np.asarray(c.tau))))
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
            candidate,table=model.tables(self.old,c,data,z)
            p=model.forward(self.t,candidate,table['first'],data['worlds'])['population']
            values.append([p[k] for k in ('reward','observations','J')])
        return np.asarray(values).mean(0)
