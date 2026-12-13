"""Shared historical sampling and stopping weights and DP objective."""
import numpy as np

def initial_weights():
    return dict(p=np.zeros(5),s=np.r_[np.log(.05/.95),np.zeros(5)])


def probabilities(weights, arm, stop, xp=np):
    score=xp.einsum('mif,f->mi',xp.asarray(arm),weights['p']);e=xp.exp(score-xp.max(score,-1,keepdims=True));p=e/e.sum(-1,keepdims=True)
    logit=xp.asarray(stop)@weights['s'];s=xp.exp(-xp.logaddexp(0.,-logit));cont=xp.exp(-xp.logaddexp(0.,logit))
    return p,s,cont


def materialize(base, weights, arm, stop):
    from model.initialization import factor
    p,s,cont=probabilities(weights,arm,stop);d=factor(base.pi)[2]
    pi=np.c_[cont[:,None]*p,s[:,None]*d]
    if not np.isfinite(pi).all() or np.any(pi[:,:3].sum(-1)==0):raise ValueError('Invalid/underflowed feature policy')
    return base.replace(pi=pi,q_override=base.q)


def rule_kernel(t, base, worlds, arm, stop):
    import jax
    import jax.numpy as jnp
    if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
    from model.initialization import factor
    d=jnp.asarray(factor(base.pi)[2]);R=jnp.asarray(t.payoffs(worlds));obs=t.observations(worlds);G=jnp.asarray(base.q)
    kernels=jnp.stack([G[:,i,obs[:,i],:].transpose(1,0,2) for i in range(3)],1)
    def loss(weights):
        p,s,cont=probabilities(weights,arm,stop,jnp);pi=jnp.concatenate((cont[:,None]*p,s[:,None]*d),-1)
        transition=jnp.einsum('mi,wimn->wmn',pi[:,:3],kernels)
        immediate=R@pi[:,3:].T-t.opportunity*cont[None,:]
        def update(V,_):return immediate+jnp.einsum('wmn,wn->wm',transition,V),None
        V,_=jax.lax.scan(update,R@jnp.asarray(base.tau).T,None,length=t.T-1)
        first=jnp.einsum('i,win->wn',p[0],kernels[:,:,0,:])
        return -jnp.mean(-t.opportunity+jnp.sum(first*V,-1))
    return dict(value=jax.jit(loss),vg=jax.jit(jax.value_and_grad(loss)))
