"""Only a sampled K-state label persists; all router arithmetic is ephemeral."""
import json
import zlib
import numpy as np
from scipy.special import softmax
from model_jax import noisy_bandit3_fsc as legacy
from model_jax.fsc_disjoint import Controller as BaseController
from . import numerics

KINDS=('linear','quadratic','cubic','interpolation9','lookup17')


def basis(observations,degree,xp=np,clip=False):
    x=xp.asarray(observations);x=xp.clip(x,-4,4) if clip else x;x=x/4
    return xp.stack([xp.ones_like(x),x]+([x*x-.46875] if degree>=2 else [])+([x*x*x] if degree==3 else []),-1)


def interpolation_weights(observations,anchors,xp=np):
    a=xp.asarray(anchors);x=xp.clip(xp.asarray(observations),a[0],a[-1])
    j=xp.clip(xp.searchsorted(a,x,side='right')-1,0,len(anchors)-2);alpha=(x-a[j])/(a[j+1]-a[j])
    indices=xp.arange(len(anchors));return (indices==j[...,None])*(1-alpha[...,None])+(indices==(j+1)[...,None])*alpha[...,None]


class Controller(BaseController):
    def __init__(self,pi,parameters,tau,kind,sigma,rule='gh128',grid=(),clip=False,q_override=None):
        if kind not in KINDS and not kind.startswith(('interpolation','lookup')):raise ValueError('Unknown noisy router')
        K=len(pi);parameters=np.asarray(parameters,float).copy();grid=tuple(float(x) for x in grid)
        degree={'linear':1,'quadratic':2,'cubic':3}.get(kind)
        features=degree+1 if degree else len(grid) if kind.startswith('interpolation') else len(grid)+1
        if parameters.shape!=(K,3,features,K) or not np.isfinite(parameters).all():raise ValueError('Invalid router coefficients')
        if degree is None:numerics.valid_rows(parameters,1e-12)
        if degree is None and (len(grid)<2 or np.any(np.diff(grid)<=0)):raise ValueError('Ordered observation grid required')
        object.__setattr__(self,'parameters',parameters);object.__setattr__(self,'kind',kind)
        object.__setattr__(self,'degree',degree);object.__setattr__(self,'grid',grid)
        object.__setattr__(self,'sigma',float(sigma));object.__setattr__(self,'rule',rule);object.__setattr__(self,'clip',bool(clip))
        object.__setattr__(self,'rewards',tuple(legacy.routing.ANCHORS[8]))
        # q is computed before the frozen dataclass base binds its arrays.
        if q_override is not None:q=np.asarray(q_override)
        else:q=self.integrate(parameters,rule)
        numerics.valid_rows(q,1e-10);BaseController.__init__(self,np.asarray(pi),q,np.asarray(tau))
        self.parameters.setflags(write=False)

    def integrate(self,parameters,rule,xp=np):
        if self.kind.startswith('interpolation'):
            w=numerics.interpolation_expectations(self.rewards,self.sigma,self.grid)
            return xp.einsum('bj,majk->mabk',xp.asarray(w),parameters)
        if self.kind.startswith('lookup'):
            w=numerics.bin_expectations(self.rewards,self.sigma,self.grid)
            return xp.einsum('bj,majk->mabk',xp.asarray(w),parameters)
        z,w=numerics.fixed_rule(rule);obs=xp.asarray(self.rewards)[:,None]+self.sigma*xp.asarray(z)[None,:]
        logits=xp.einsum('bjf,mafk->mabjk',basis(obs,self.degree,xp,self.clip),parameters)
        logits-=xp.max(logits,-1,keepdims=True);prob=xp.exp(logits);prob/=prob.sum(-1,keepdims=True)
        return xp.einsum('mabjk,j->mabk',prob,xp.asarray(w))

    def query_selected(self,states,arms,observations):
        p=self.parameters[np.asarray(states),np.asarray(arms)]
        observations=np.asarray(observations);observations=np.clip(observations,-4,4) if self.clip else observations
        if self.degree:
            return softmax(np.einsum('bf,bfk->bk',basis(observations,self.degree),p),-1)
        if self.kind.startswith('interpolation'):
            return np.einsum('bj,bjk->bk',interpolation_weights(observations,self.grid),p)
        bins=np.searchsorted(self.grid,observations,side='right');return p[np.arange(len(bins)),bins]

    def replace(self,pi=None,parameters=None,tau=None,rule=None,q_override=None):
        return Controller(self.pi if pi is None else pi,self.parameters if parameters is None else parameters,
            self.tau if tau is None else tau,self.kind,self.sigma,self.rule if rule is None else rule,self.grid,self.clip,q_override)

    def validate(self,t):
        BaseController.validate(self,t)
        if self.sigma!=t.sigma or tuple(t.rewards)!=self.rewards or self.clip!=getattr(t,'clip_observations',False):raise ValueError('Observation interface changed')

    def save(self,path):
        np.savez_compressed(path,pi=self.pi,parameters=self.parameters,tau=self.tau,q=self.q,
            metadata=json.dumps(dict(schema='noisy_k4_followup_v1',kind=self.kind,sigma=self.sigma,rule=self.rule,grid=self.grid,clip=self.clip)))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if 'metadata' not in f:
                c=legacy.QuadraticController.load(path)
                return cls(c.pi,c.parameters,c.tau,'quadratic',c.sigma,'gh'+str(c.quadrature_order),clip=c.clip_observations)
            meta=json.loads(str(f['metadata']))
            if meta.pop('schema')!='noisy_k4_followup_v1':raise ValueError('Unknown follow-up controller schema')
            c=cls(f['pi'],f['parameters'],f['tau'],**meta,q_override=f['q'])
            np.testing.assert_allclose(c.integrate(c.parameters,c.rule),c.q,atol=1e-12,rtol=0);return c


def initial(t,K,seed,kind,rule,range_sd=4.):
    if kind.endswith('_wide'):range_sd=6.
    base=legacy.initial(t,K,seed);rng=np.random.default_rng(np.random.SeedSequence([seed,K,3,981176,zlib.crc32(kind.encode())]))
    if kind in ('linear','quadratic','cubic'):
        degree={'linear':1,'quadratic':2,'cubic':3}[kind]
        # Matched pi/tau and the original quadratic initialization, with fresh
        # random extra coefficients for cubic. No checkpoint is transferred.
        if degree==2:parameters=base.parameters.copy()
        else:
            parameters=rng.normal(0,.03,(K,3,degree+1,K));parameters[:,:,0]=rng.normal(0,.5,(K,3,K));parameters-=parameters.mean(-1,keepdims=True)
        grid=()
    else:
        span=max(abs(np.asarray(t.rewards)))+range_sd*t.sigma
        count=int(''.join(x for x in kind if x.isdigit()))
        grid=np.linspace(-span,span,count if kind.startswith('interpolation') else count-1)
        features=len(grid) if kind.startswith('interpolation') else len(grid)+1
        parameters=softmax(rng.normal(0,.5,(K,3,features,K)),-1)
    return Controller(base.pi,parameters,base.tau,kind,t.sigma,rule,grid,False)


def factor(pi):
    # Sum both physical categories independently. 1-s catastrophically loses
    # tiny terminal mass and can become negative for legal rows summing to
    # 1+one ulp. Conditional readouts must use the actual terminal mass.
    sampling=pi[:,:3].sum(-1);stop=pi[:,3:].sum(-1)
    s=sampling/(sampling+stop)
    p=np.divide(pi[:,:3],sampling[:,None],out=np.full_like(pi[:,:3],1/3),where=sampling[:,None]>0)
    d=np.divide(pi[:,3:],stop[:,None],out=np.full_like(pi[:,3:],1/3),where=stop[:,None]>0)
    return s,p,d


def compose(s,p,d,xp=np):return xp.concatenate([s[:,None]*p,(1-s[:,None])*d],-1)


def project_simplex(x):
    x=np.asarray(x);u=np.sort(x,axis=-1)[...,::-1];css=np.cumsum(u,-1)-1
    indices=np.arange(1,x.shape[-1]+1);rho=(u-css/indices>0).sum(-1)-1
    theta=np.take_along_axis(css,rho[...,None],-1)/(rho[...,None]+1)
    return np.maximum(x-theta,0)
