"""Unbounded 16-bin lookup router for the two matched memory receivers."""
from functools import lru_cache
import os
from pathlib import Path
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from scipy.special import ndtr,softmax,expit
from model import receiver_initial as old_memory
from model.environment import REWARD_VALUES as REWARDS
from model.integration import normal_pdf

@lru_cache(maxsize=2)
def geometry(sigma):
    if sigma not in (4.,6.):raise ValueError('Only registered SD4/SD6')
    cdf=lambda x:float(ndtr((x-REWARDS)/sigma).mean())
    cuts=np.array([brentq(lambda x:cdf(x)-i/16,-100,100,xtol=1e-13) for i in range(1,16)])
    cuts=(cuts-cuts[::-1])/2
    edges=np.r_[-np.inf,cuts,np.inf];a=(edges[:-1][None,:]-REWARDS[:,None])/sigma;b=(edges[1:][None,:]-REWARDS[:,None])/sigma
    B=np.where(a>=0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a))
    np.testing.assert_allclose(B.sum(-1),1,atol=2e-14,rtol=0);np.testing.assert_allclose(B.mean(0),1/16,atol=2e-13,rtol=0)
    if np.any(B<=0):raise ValueError('Bin mass positivity failure')
    cuts.setflags(write=False);B.setflags(write=False);return cuts,B




def bins(signals,sigma):return np.searchsorted(geometry(sigma)[0],signals,side='right')


def projection(parameters,sigma):
    edges=np.r_[-np.inf,geometry(sigma)[0],np.inf];values=[];error=0.
    def f(o):
        x=o/4;features=np.array([1.,x,x*x-.46875]);q=softmax(np.einsum('f,mifj->mij',features,parameters),-1)
        if sigma == 4.:
            return q*np.mean(normal_pdf((np.asarray(o)-REWARDS)/4)/4)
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
    raise ValueError("Lookup initialization is available only for matched memory receivers")


def tables(z,xp=np):
    def sm(a):
        a=a-xp.max(a,-1,keepdims=True);v=xp.exp(a);return v/v.sum(-1,keepdims=True)
    return dict(q=sm(z['router']),p=sm(z['p']) if 'p' in z else None,s=xp.exp(-xp.logaddexp(0.,-z['stop'])),cont=xp.exp(-xp.logaddexp(0.,z['stop'])),d=sm(z['d']),tau=sm(z['tau']))


def save(path,z,sigma):
    path=Path(path);tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,schema='capacity_lookup16_v1',sigma=float(sigma),cuts=geometry(float(sigma))[0],**z);f.flush();os.fsync(f.fileno())
    tmp.replace(path)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        if str(f['schema'])!='capacity_lookup16_v1':raise ValueError('Wrong lookup component schema')
        sigma=float(f['sigma']);np.testing.assert_array_equal(f['cuts'],geometry(sigma)[0]);z={k:f[k] for k in ('router','p','stop','d','tau') if k in f.files}
    return z,sigma
