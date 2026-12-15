"""One categorical receiving memory and immutable time-indexed arm tables."""
from dataclasses import dataclass,replace
import numpy as np
from scipy.special import softmax
from model import physical as ref, quadratic
from model.lookup import geometry

KEYS=('router','stop','d','tau')
REWARDS=ref.REWARDS;WORLDS=ref.WORLDS;PAY=ref.PAY;OBS=ref.OBS
COST=ref.COST;T=ref.T;NORMALIZER=ref.NORMALIZER
digest=ref.digest


@dataclass(frozen=True)
class Sampling:
    A:np.ndarray
    a0:np.ndarray
    def __post_init__(self):
        if self.A.ndim!=3 or self.A.shape[0]!=29 or self.A.shape[2]!=3 or self.a0.shape!=(3,):
            raise ValueError('Frozen A[29,K_r,3] and a0[3] required')
        for name in ('A','a0'):
            x=np.asarray(getattr(self,name),np.float64).copy()
            if not np.isfinite(x).all() or x.min()<0 or abs(x.sum(-1)-1).max()>1e-12:
                raise ValueError('Invalid frozen sampling probabilities')
            x.setflags(write=False);object.__setattr__(self,name,x)
    @property
    def K(self):return self.A.shape[1]
    def hashes(self):return dict(A=digest(self.A),a0=digest(self.a0))



def validate(z,family,K=None):
    if set(z)!=set(KEYS):raise ValueError('Train only router, stop, ordinary choice and deadline choice')
    K=len(z['stop']) if K is None else K
    shapes = dict(router=(K, 3, 3 if family == "Q" else 16, K), stop=(K,), d=(K, 3), tau=(K, 3))
    if family not in ("Q", "L") or any(np.shape(z[k]) != shape for k, shape in shapes.items()):
        raise ValueError('Receiving parameter shapes differ')
    if any(np.asarray(z[k]).dtype!=np.float64 or not np.isfinite(z[k]).all() for k in KEYS):
        raise ValueError('Finite float64 receiving parameters required')


@dataclass(frozen=True)
class Receiver:
    z:dict
    sigma:float
    family:str
    G:np.ndarray
    initial:int=0
    def __post_init__(self):
        validate(self.z,self.family)
        if self.sigma not in (4.,6.) or self.G.shape!=(self.K,3,8,self.K):
            raise ValueError('Receiving SD/integrated kernel differs')
        frozen={}
        for name in KEYS:
            a=self.z[name].copy();a.setflags(write=False)
            frozen[name]=a
        object.__setattr__(self,'z',frozen)
        G=np.asarray(self.G,np.float64).copy();G.setflags(write=False);object.__setattr__(self,'G',G)
        if not np.isfinite(self.G).all() or self.G.min()<0 or abs(self.G.sum(-1)-1).max()>1e-10:
            raise ValueError('Invalid integrated receiving kernel')
        if not 0<=self.initial<self.K:raise ValueError('Invalid initial receiving label')
    @property
    def K(self):return len(self.z['stop'])
    @property
    def router(self):return self.z['router']
    @property
    def parameters(self):return self.router
    @property
    def s(self):return np.exp(-np.logaddexp(0.,-self.z['stop']))
    @property
    def cont(self):return np.exp(-np.logaddexp(0.,self.z['stop']))
    @property
    def d(self):return softmax(self.z['d'],-1)
    @property
    def tau(self):return softmax(self.z['tau'],-1)
    @property
    def q(self):return self.G
    @property
    def degree(self):return 2 if self.family == 'Q' else 0
    @property
    def kind(self):return 'quadratic' if self.family == 'Q' else 'lookup_logits16'
    @property
    def grid(self):return geometry(self.sigma)[0]
    rewards=tuple(REWARDS);clip=False
    def query_selected(self,states,arms,observations):
        if self.family == "Q":
            return quadratic.selected_probabilities(self.router, states, arms, observations)
        b=np.searchsorted(self.grid,observations,side='right')
        return softmax(self.router[np.asarray(states),np.asarray(arms),b],-1)
    def with_G(self,G):return replace(self,G=G)


def make(z,sigma,family,G=None,initial=0):
    if G is None:
        if family == "Q":
            G = quadratic.integrated_routing(z["router"], sigma, order=128)
        else:
            G = np.einsum("rb,mibj->mirj", geometry(sigma)[1], softmax(z["router"], -1))
    return Receiver({k:np.asarray(v,np.float64).copy() for k,v in z.items()},float(sigma),family,np.asarray(G,np.float64),initial)


def physical(c,frozen):
    if c.K!=frozen.K:raise ValueError('Sampling table uses a different receiving label space')
    return dict(p=frozen.A,s=np.broadcast_to(c.s,(29,c.K)),cont=np.broadcast_to(c.cont,(29,c.K)),
        first=frozen.a0,initial=c.initial)


def population(c,frozen,forward=False,keep_occupancy=False):
    return ref.population(c,physical(c,frozen),forward,keep_occupancy)
