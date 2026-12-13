"""Unbounded current observations, one persistent integer label, five mappings."""
from functools import lru_cache
import itertools
import json
import os
from pathlib import Path
import numpy as np
from scipy.special import ndtr,softmax
from scipy.optimize import brentq
from scipy.integrate import quad,quad_vec
from model_jax.fsc_disjoint import Controller as Base
from noisy_fsc_k4.controllers import basis,interpolation_weights,project_simplex
from noisy_fsc_k4 import numerics as common

VARIANTS=('R0','R1','R2','R3','R4')
RULE='composite_0.0625';REFINED='composite_0.03125'
REWARDS=(-4.,-3.,-2.,-1.,1.,2.,3.,4.)
RAW=dict(R0=144,R1=192,R2=432,R3=768,R4=768)
DOF=dict(R0=108,R1=144,R2=324,R3=576,R4=576)


def mixture_cdf(x):return np.mean(ndtr((np.asarray(x)[...,None]-np.asarray(REWARDS))/4),axis=-1)
def mixture_pdf(x):return np.mean(common.normal_pdf((np.asarray(x)[...,None]-np.asarray(REWARDS))/4)/4,axis=-1)


@lru_cache(maxsize=1)
def geometry():
    quantiles=(.01,.05,.15,.30,.50,.70,.85,.95,.99)
    quantile=lambda p:brentq(lambda x:float(mixture_cdf(x)-p),-100.,100.,xtol=1e-13)
    anchors=np.array([quantile(p) for p in quantiles]);cuts=np.array([quantile(k/16) for k in range(1,16)])
    anchors=(anchors-anchors[::-1])/2;cuts=(cuts-cuts[::-1])/2
    B=common.bin_expectations(REWARDS,4.,tuple(cuts)).copy()
    if np.max(abs(B.mean(0)-1/16))>1e-13:raise ValueError('Prior bins are not equal mass')
    for a in (anchors,cuts,B):a.setflags(write=False)
    return anchors,cuts,B


@lru_cache(maxsize=2)
def interpolation_rule(rule):
    from scipy.special import roots_legendre
    anchors,_,_=geometry();step=float(rule.split('_')[1]);ab,w=roots_legendre(8);all_o=[];all_w=[]
    for r in REWARDS:
        edges=np.unique(np.r_[np.linspace(-8,8,int(np.ceil(16/step))+1),np.clip((anchors-r)/4,-8,8)])
        mid=(edges[1:]+edges[:-1])/2;half=np.diff(edges)/2;z=(mid[:,None]+half[:,None]*ab).ravel()
        weights=(half[:,None]*w*common.normal_pdf(mid[:,None]+half[:,None]*ab)).ravel()
        all_o.append(r+4*np.r_[-8,z,8]);all_w.append(np.r_[ndtr(-8),weights,ndtr(-8)])
    size=max(map(len,all_o));o=np.zeros((8,size));weights=np.zeros_like(o)
    for i,(a,b) in enumerate(zip(all_o,all_w)):o[i,:len(a)]=a;weights[i,:len(a)]=b
    return o,weights


class Router(Base):
    def __init__(self,pi,parameters,tau,variant,rule=RULE,q_override=None):
        if variant not in VARIANTS:raise ValueError('Unregistered router')
        p=np.asarray(parameters,float).copy();K=len(pi);features=dict(R0=3,R1=4,R2=9,R3=16,R4=16)[variant]
        if p.shape!=(K,3,features,K) or not np.isfinite(p).all():raise ValueError('Router shape/finite values invalid')
        if variant=='R4':common.valid_rows(p,1e-12)
        for key,value in dict(parameters=p,variant=variant,rule=rule,sigma=4.,clip=False,rewards=REWARDS,
            kind={'R0':'quadratic','R1':'cubic','R2':'logit_interpolation9','R3':'lookup_logits16','R4':'lookup_probabilities16'}[variant],
            degree={'R0':2,'R1':3}.get(variant),grid=tuple(geometry()[0] if variant=='R2' else geometry()[1]) if variant in ('R2','R3','R4') else ()).items():object.__setattr__(self,key,value)
        G=self.integrate(p,rule) if q_override is None else np.asarray(q_override)
        common.valid_rows(G,1e-10);Base.__init__(self,np.asarray(pi),G,np.asarray(tau));self.parameters.setflags(write=False)

    def integrate(self,parameters,rule,xp=np):
        def sm(x):
            e=xp.exp(x-xp.max(x,-1,keepdims=True));return e/e.sum(-1,keepdims=True)
        if self.variant in ('R3','R4'):
            Q=parameters if self.variant=='R4' else sm(parameters)
            return xp.einsum('rk,mikj->mirj',xp.asarray(geometry()[2]),Q)
        if self.variant=='R2':
            o,w=interpolation_rule(rule);weights=interpolation_weights(xp.asarray(o),geometry()[0],xp)
            logits=xp.einsum('rzf,mifj->mirzj',weights,parameters)
            return xp.einsum('mirzj,rz->mirj',sm(logits),xp.asarray(w))
        z,w=common.fixed_rule(rule);o=xp.asarray(REWARDS)[:,None]+4*xp.asarray(z)[None,:]
        logits=xp.einsum('rzf,mifj->mirzj',basis(o,self.degree,xp),parameters)
        return xp.einsum('mirzj,z->mirj',sm(logits),xp.asarray(w))

    def query_selected(self,states,arms,observations):
        o=np.asarray(observations);p=self.parameters[np.asarray(states),np.asarray(arms)]
        if self.variant in ('R0','R1'):return softmax(np.einsum('nf,nfj->nj',basis(o,self.degree),p),-1)
        if self.variant=='R2':return softmax(np.einsum('nf,nfj->nj',interpolation_weights(o,self.grid),p),-1)
        k=np.searchsorted(self.grid,o,side='right');rows=p[np.arange(len(o)),k]
        return rows if self.variant=='R4' else softmax(rows,-1)

    def replace(self,pi=None,parameters=None,tau=None,rule=None,q_override=None):
        return Router(self.pi if pi is None else pi,self.parameters if parameters is None else parameters,self.tau if tau is None else tau,self.variant,self.rule if rule is None else rule,q_override)
    def validate(self,t):
        Base.validate(self,t)
        if t.sigma!=4. or tuple(t.rewards)!=REWARDS or getattr(t,'clip_observations',False):raise ValueError('Task changed')
    def save(self,path):
        path=Path(path);tmp=path.with_suffix('.tmp')
        with tmp.open('wb') as stream:
            np.savez_compressed(stream,pi=self.pi,parameters=self.parameters,tau=self.tau,q=self.q,metadata=json.dumps(dict(schema='alternative_router_all512_v1',variant=self.variant,rule=self.rule)))
            stream.flush();os.fsync(stream.fileno())
        tmp.replace(path)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            meta=json.loads(str(f['metadata']))
            if meta.get('schema')!='alternative_router_all512_v1':
                from noisy_fsc_k4.controllers import Controller
                c=Controller.load(path)
                if (c.kind,c.sigma,c.clip)!=('quadratic',4.,False):raise ValueError('Only P0 quadratic imports permitted')
                return cls(c.pi,c.parameters,c.tau,'R0',c.rule,c.q)
            c=cls(f['pi'],f['parameters'],f['tau'],meta['variant'],meta['rule'],f['q'])
            np.testing.assert_allclose(c.q,c.integrate(c.parameters,c.rule),atol=1e-12,rtol=0);return c


def projected_initial(base):
    """Prior-bin averages of the untrained quadratic mapping, converged twice."""
    edges=np.r_[-np.inf,geometry()[1],np.inf];results=[];error=0.
    def f(o):return softmax(np.einsum('f,mifj->mij',basis(np.array(o),2),base.parameters),-1)*mixture_pdf(o)
    for lo,hi in zip(edges[:-1],edges[1:]):
        a,e=quad_vec(f,lo,hi,epsabs=1e-11,epsrel=1e-11);b,e2=quad_vec(f,lo,hi,epsabs=1e-12,epsrel=1e-12)
        error=max(error,float(abs(a-b).max()),float(e),float(e2));results.append(b*16)
    Q=np.stack(results,2)
    if error>1e-9 or np.max(abs(Q.sum(-1)-1))>1e-9 or np.any(Q<0):raise ValueError('Initial bin projection did not converge')
    zeros=int((Q==0).sum());Q=np.where(Q==0,1e-5,Q);Q/=Q.sum(-1,keepdims=True)
    logits=np.log(Q);logits-=logits.mean(-1,keepdims=True);physical=softmax(logits,-1)
    return logits,physical,dict(max_integral_error=error,initialization_only_zero_replacements=zeros,zero_convention='Exact zero only to1e-5 then normalize; both R3/R4 share resulting softmax rows')


def initialize(base,variant,lookup=None):
    p=base.parameters.copy();projection=None
    if variant=='R1':p=np.concatenate([p,np.zeros((4,3,1,4))],2)
    elif variant=='R2':p=np.einsum('kf,mifj->mikj',basis(geometry()[0],2),p)
    elif variant in ('R3','R4'):
        logits,physical,projection=projected_initial(base) if lookup is None else lookup;p=logits if variant=='R3' else physical
    return Router(base.pi,p,base.tau,variant),projection


@lru_cache(maxsize=1)
def independent_B():
    edges=np.r_[-np.inf,geometry()[1],np.inf];B=np.array([[quad(lambda x:float(common.normal_pdf((x-r)/4)/4),a,b,epsabs=1e-13,epsrel=1e-13)[0] for a,b in zip(edges[:-1],edges[1:])] for r in REWARDS])
    np.testing.assert_allclose(B,geometry()[2],atol=2e-13,rtol=0);return B


def reference(c,eps=1e-10):
    if c.variant in ('R3','R4'):
        Q=c.parameters if c.variant=='R4' else softmax(c.parameters,-1)
        return np.einsum('rk,mikj->mirj',independent_B(),Q),dict(analytic=True,independent_bin_quadrature=True)
    if c.variant in ('R0','R1'):return common.adaptive(c,eps=eps)
    G=np.empty((4,3,8,4));errors=[];anchors=np.array(c.grid)
    for m,a in np.ndindex(4,3):
        split=list(anchors)
        for k,(lo,hi) in enumerate(zip(anchors[:-1],anchors[1:])):
            for i,j in itertools.combinations(range(4),2):
                y0=c.parameters[m,a,k,i]-c.parameters[m,a,k,j];y1=c.parameters[m,a,k+1,i]-c.parameters[m,a,k+1,j];slope=(y1-y0)/(hi-lo)
                if abs(slope)>1e-14:
                    crossing=lo-y0/slope
                    if lo<=crossing<=hi:
                        split.append(crossing)
                        for f in (.01,.1,1.,4.,16.):split.extend([max(lo,crossing-f/abs(slope)),min(hi,crossing+f/abs(slope))])
        for r,mean in enumerate(REWARDS):
            points=sorted(set(x for x in [*np.arange(-7.5,8,.5),*((np.array(split)-mean)/4)] if -8<x<8))
            fun=lambda z:c.query_selected(np.array([m]),np.array([a]),np.array([mean+4*z]))[0]*common.normal_pdf(z)
            value,error,info=quad_vec(fun,-8,8,points=points,epsabs=eps,epsrel=eps,norm='max',limit=20000,full_output=True)
            if not info.success or error>max(1e-8,100*eps):raise ValueError('Knot/crossing-split adaptive reference failed')
            value+=ndtr(-8)*c.query_selected(np.full(2,m),np.full(2,a),mean+4*np.array([-8,8])).sum(0)
            G[m,a,r]=value;errors.append(error)
    common.valid_rows(G,1e-10);return G,dict(analytic=False,knots_and_crossings_resolved=True,max_estimated_error=float(max(errors)),tail_mass_bound=float(2*ndtr(-8)))
