"""Frozen continuous quadratic routing and canonical bandit3 source policies."""
from dataclasses import dataclass,replace
import hashlib
import numpy as np
from scipy.special import softmax

from model.environment import REWARD_VALUES as REWARDS, NORMALIZER, COST, T, worlds

WORLDS=worlds()
THRESHOLD=1e-12
OBS=np.searchsorted(REWARDS,WORLDS);PAY=WORLDS/NORMALIZER


def digest(a):
    a=np.asarray(a);return hashlib.sha256(str((a.shape,a.dtype)).encode()+a.tobytes()).hexdigest()


def basis(o):
    x=np.asarray(o)/4
    return np.stack((np.ones_like(x),x,x*x-.46875),-1)


@dataclass(frozen=True)
class Source:
    router:np.ndarray
    p:np.ndarray
    s:np.ndarray
    cont:np.ndarray
    d:np.ndarray
    tau:np.ndarray
    sigma:float
    G:np.ndarray
    metadata:dict
    initial:int=0

    def __post_init__(self):
        K=len(self.router)
        if self.sigma not in (4.,6.) or self.router.shape!=(K,3,3,K):raise ValueError('Genuine quadratic source required')
        for name,shape in dict(p=(K,3),s=(K,),cont=(K,),d=(K,3),tau=(K,3),G=(K,3,8,K)).items():
            a=np.asarray(getattr(self,name),np.float64).copy()
            if a.shape!=shape or not np.isfinite(a).all() or a.min()<0:raise ValueError('Invalid source '+name)
            if name in ('p','d','tau','G') and abs(a.sum(-1)-1).max()>1e-10:raise ValueError('Invalid probability rows '+name)
            a.setflags(write=False);object.__setattr__(self,name,a)
        if abs(self.s+self.cont-1).max()>1e-12:raise ValueError('Stop/continue mass mismatch')
        a=np.asarray(self.router,np.float64).copy()
        if not np.isfinite(a).all():raise ValueError('Nonfinite router')
        a.setflags(write=False);object.__setattr__(self,'router',a)
        if not 0<=self.initial<K:raise ValueError('Invalid initial memory label')

    @property
    def K(self):return len(self.router)
    @property
    def parameters(self):return self.router
    @property
    def q(self):return self.G
    @property
    def rewards(self):return tuple(REWARDS)
    kind='quadratic';degree=2;clip=False;rule='certified_continuous'

    def query_selected(self,states,arms,observations):
        coefficients=self.router[np.asarray(states),np.asarray(arms)]
        return softmax(np.einsum('bf,bfj->bj',basis(observations),coefficients),axis=-1)

    def with_G(self,G):return replace(self,G=G)


def stationary_tables(c):
    return dict(p=np.broadcast_to(c.p,(29,c.K,3)),s=np.broadcast_to(c.s,(29,c.K)),
                cont=np.broadcast_to(c.cont,(29,c.K)),first=c.p[c.initial],initial=c.initial)


def population(c,tables,forward=False,keep_occupancy=False):
    p,s,cont,first=(np.asarray(tables[k]) for k in ('p','s','cont','first'))
    initial=int(tables.get('initial',c.initial));K=c.K
    if p.shape!=(29,K,3) or s.shape!=(29,K) or cont.shape!=s.shape or first.shape!=(3,):raise ValueError('Time actor table shapes differ')
    for a in (p,s,cont,first):
        if not np.isfinite(a).all() or a.min()<0:raise ValueError('Invalid actor table')
    if max(abs(p.sum(-1)-1).max(),abs(first.sum()-1),abs(s+cont-1).max())>1e-12:raise ValueError('Invalid time actor probabilities')
    kernels=np.stack([c.G[:,i,OBS[:,i],:].transpose(1,0,2) for i in range(3)],1)
    choice=PAY@c.d.T;deadline=PAY@c.tau.T
    if not forward:
        R=deadline.copy();N=np.zeros_like(R)
        for t in range(28,-1,-1):
            transition=np.einsum('mi,wimn->wmn',p[t],kernels)
            R=s[t][None,:]*choice+cont[t][None,:]*np.einsum('wmn,wn->wm',transition,R)
            N=cont[t][None,:]*(1+np.einsum('wmn,wn->wm',transition,N))
        first_mass=np.einsum('i,win->wn',first,kernels[:,:,initial,:])
        reward=float(np.mean(np.sum(first_mass*R,-1)));observations=float(1+np.mean(np.sum(first_mass*N,-1)))
        return dict(reward=reward,N=observations,J=reward-COST*observations)
    D=np.zeros((31,512,K));D[0,:,initial]=1/512
    D[1]=np.einsum('i,win->wn',first,kernels[:,:,initial,:])/512
    termination=np.zeros(31);reward=0.;observations=1.;routing=np.zeros_like(c.G[...,0])
    for arm in range(3):
        for r in range(8):routing[initial,arm,r]=first[arm]*np.mean(OBS[:,arm]==r)
    for t in range(1,30):
        stopped=D[t]*s[t-1][None,:];termination[t]=stopped.sum();reward+=float((stopped*choice).sum())
        alive=D[t]*cont[t-1][None,:];observations+=float(alive.sum())
        for arm in range(3):
            flow=alive*p[t-1,None,:,arm]
            for r in range(8):routing[:,arm,r]+=flow[OBS[:,arm]==r].sum(0)
        D[t+1]=np.einsum('wm,mi,wimn->wn',alive,p[t-1],kernels)
    termination[30]=D[30].sum();reward+=float((D[30]*deadline).sum())
    if abs(termination.sum()-1)>1e-10 or abs(termination@np.arange(31)-observations)>1e-10:raise ValueError('Forward termination/cost accounting failed')
    result=dict(reward=reward,N=observations,J=reward-COST*observations,deadline=float(termination[30]),termination=termination)
    if keep_occupancy:result.update(D=D,routing_exposure=routing)
    return result
