"""SD-specific unbounded lookup execution and exact all512/replay objectives."""
from functools import lru_cache
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from scipy.special import ndtr,softmax,expit
from model import initialization as policy
from model import receiver_initial as old_memory
from model import alternative_routers as old_lookup
from model.environment import REWARD_VALUES as REWARDS, NORMALIZER as NORM, COST, T, task, worlds
from model.model import Controller as Base

def geometry(sigma):
    if sigma not in (4.,6.):raise ValueError('Only registered SD4/SD6')
    cdf=lambda x:float(ndtr((x-REWARDS)/sigma).mean())
    if sigma==4.:cuts=old_lookup.geometry()[1].copy()
    else:
        cuts=np.array([brentq(lambda x:cdf(x)-i/16,-100,100,xtol=1e-13) for i in range(1,16)]);cuts=(cuts-cuts[::-1])/2
    edges=np.r_[-np.inf,cuts,np.inf];a=(edges[:-1][None,:]-REWARDS[:,None])/sigma;b=(edges[1:][None,:]-REWARDS[:,None])/sigma
    B=np.where(a>=0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a))
    np.testing.assert_allclose(B.sum(-1),1,atol=2e-14,rtol=0);np.testing.assert_allclose(B.mean(0),1/16,atol=2e-13,rtol=0)
    if np.any(B<=0):raise ValueError('Bin mass positivity failure')
    cuts.setflags(write=False);B.setflags(write=False);return cuts,B




def bins(signals,sigma):return np.searchsorted(geometry(sigma)[0],signals,side='right')


def projection(parameters,sigma):
    if sigma==4.:
        return old_lookup.projected_initial(SimpleNamespace(parameters=parameters))[0]
    edges=np.r_[-np.inf,geometry(sigma)[0],np.inf];values=[];error=0.
    def f(o):
        x=o/4;features=np.array([1.,x,x*x-.46875]);q=softmax(np.einsum('f,mifj->mij',features,parameters),-1)
        return q*np.exp(-.5*((o-REWARDS)/sigma)**2).mean()/(sigma*np.sqrt(2*np.pi))
    for a,b in zip(edges[:-1],edges[1:]):
        x,e=quad_vec(f,a,b,epsabs=1e-11,epsrel=1e-11);y,e2=quad_vec(f,a,b,epsabs=1e-12,epsrel=1e-12)
        error=max(error,float(abs(x-y).max()),float(e),float(e2));values.append(y*16)
    Q=np.stack(values,2)
    if error>1e-9 or np.max(abs(Q.sum(-1)-1))>1e-9 or np.any(Q<0):raise ValueError('Initializer projection did not converge')
    Q=np.where(Q==0,1e-5,Q);Q/=Q.sum(-1,keepdims=True);L=np.log(Q);return L-L.mean(-1,keepdims=True)


def initial(sigma,K,seed,receiver=False):
    # SD4 preserves the canonical archived RNG. SD6 has its own fresh namespace.
    actual_seed=seed+(1000000 if sigma==6. else 0)
    if receiver:
        raw=old_memory.initial(K,actual_seed)
        return dict(router=projection(raw.parameters,sigma),stop=np.full(K,np.log(.05/.95)),d=raw.readout_logits[0].copy(),tau=raw.readout_logits[1].copy())
    # The archived Gaussian initializer takes its draws from this noiseless
    # initializer before integrating. Reuse those draws without materializing
    # an unused large-K quadratic quadrature tensor.
    from model import native
    from model import reward_router as routing
    raw=routing.initial(native.Task('bandit3',COST),K,actual_seed,'quadratic');_,_,d=policy.factor(raw.pi)
    base=SimpleNamespace(pi=np.c_[np.full((K,3),.95/3),.05*d],tau=raw.tau,parameters=raw.parameters)
    z,_=policy.encode(base,'D');z['router']=projection(raw.parameters,sigma);return z


def tables(z,xp=np):
    def sm(a):
        a=a-xp.max(a,-1,keepdims=True);v=xp.exp(a);return v/v.sum(-1,keepdims=True)
    return dict(q=sm(z['router']),p=sm(z['p']) if 'p' in z else None,s=xp.exp(-xp.logaddexp(0.,-z['stop'])),cont=xp.exp(-xp.logaddexp(0.,z['stop'])),d=sm(z['d']),tau=sm(z['tau']))


class Controller(Base):
    def __init__(self,z,sigma):
        self.z={k:np.asarray(v,np.float64).copy() for k,v in z.items()};self.sigma=float(sigma);self.clip=False;self.parameters=self.z['router'];self.kind='lookup_logits16';self.grid=tuple(geometry(self.sigma)[0]);self.rule='analytic_bins16'
        v=tables(self.z);self.p=v['p'];self.stop=v['s'];self.d=v['d'];self.variant='R3'
        if self.p is None:raise ValueError('Executing full controller requires sampling heads')
        super().__init__(np.c_[v['cont'][:,None]*self.p,self.stop[:,None]*self.d],np.einsum('rb,mibj->mirj',geometry(self.sigma)[1],v['q']),v['tau'])
    def query_selected(self,states,arms,observations):return softmax(self.parameters[np.asarray(states),np.asarray(arms),bins(observations,self.sigma)],-1)
    def validate(self,t):
        Base.validate(self,t)
        if t.sigma!=self.sigma or t.clip_observations:raise ValueError('Task/controller SD mismatch')
    def save(self,path):save(path,self.z,self.sigma)


def save(path,z,sigma):
    path=Path(path);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,schema='capacity_lookup16_v1',sigma=float(sigma),cuts=geometry(float(sigma))[0],**z);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        if str(f['schema'])!='capacity_lookup16_v1':raise ValueError('Wrong lookup component schema')
        sigma=float(f['sigma']);np.testing.assert_array_equal(f['cuts'],geometry(sigma)[0]);z={k:f[k] for k in ('router','p','stop','d','tau') if k in f.files}
    return z,sigma


def population(z,sigma):
    from model.evaluation import forward
    c=Controller(z,sigma);out=forward(task(sigma),c,worlds(),chunk=64)
    return {k:np.asarray(out[k]) for k in ('reward','observations','utility','stop_time_distribution')}


@lru_cache(maxsize=24)
def population_kernels(sigma,K,freeze=False):
    import jax
    import jax.numpy as jnp
    if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
    w=worlds();obs=jnp.asarray(np.searchsorted(REWARDS,w));pay=jnp.asarray(w/NORM);B=jnp.asarray(geometry(sigma)[1])
    def loss(z,frozen_G):
        q=jax.nn.softmax(z['router'],-1) if not freeze else None
        G=frozen_G if freeze else jnp.einsum('rb,mibj->mirj',B,q)
        p=jax.nn.softmax(z['p'],-1);s=jax.nn.sigmoid(z['stop']);cont=jax.nn.sigmoid(-z['stop']);d=jax.nn.softmax(z['d'],-1);tau=jax.nn.softmax(z['tau'],-1)
        kernel=jnp.stack([G[:,i,obs[:,i],:].transpose(1,0,2) for i in range(3)],1)
        transition=jnp.einsum('mi,wimn->wmn',cont[:,None]*p,kernel);immediate=s[None,:]*(pay@d.T)-COST*cont[None,:]
        def step(V,_):return immediate+jnp.einsum('wmn,wn->wm',transition,V),None
        V,_=jax.lax.scan(jax.checkpoint(step),pay@tau.T,None,length=T-1)
        first=jnp.einsum('i,win->wn',p[0],kernel[:,:,0]);return -jnp.mean(-COST+jnp.sum(first*V,-1))
    return jax.jit(loss),jax.jit(jax.value_and_grad(loss))
