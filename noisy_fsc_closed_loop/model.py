"""One categorical receiving memory and immutable time-indexed arm tables."""
from dataclasses import dataclass,replace
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from noisy_fsc_quadratic_time import model as ref
from noisy_fsc_quadratic_time import bases
from noisy_fsc_capacity.model import geometry,projection

VERSION='closed_loop_frozen_arm_receiver_v1'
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
    def save(self,path):np.savez_compressed(path,A=self.A,a0=self.a0)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if set(f.files)!=set(('A','a0')):raise ValueError('Only conditional sampling is frozen')
            return cls(f['A'],f['a0'])


def validate(z,family,K=None):
    if set(z)!=set(KEYS):raise ValueError('Train only router, stop, ordinary choice and deadline choice')
    K=len(z['stop']) if K is None else K
    shapes=dict(router=(K,3,3 if family=='Q' else 16,K),stop=(K,),d=(K,3),tau=(K,3))
    if family not in ('Q','L') or any(np.shape(z[k])!=v for k,v in shapes.items()):
        raise ValueError('Receiving parameter shapes differ')
    if any(np.asarray(z[k]).dtype!=np.float64 or not np.isfinite(z[k]).all() for k in KEYS):
        raise ValueError('Finite float64 receiving parameters required')


def initial_pair(sigma,K,seed):
    # Fresh verified P0 draw; both families share the same receiving readouts,
    # but neither inherits trained reference-router or donor readout weights.
    original=bases.initial(K,sigma,seed)
    Q={k:original[k].copy() for k in KEYS}
    L={k:v.copy() for k,v in Q.items()};L['router']=projection(Q['router'],sigma)
    validate(Q,'Q');validate(L,'L')
    for k in ('stop','d','tau'):np.testing.assert_array_equal(Q[k],L[k])
    return Q,L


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
    def degree(self):return 2 if self.family=='Q' else 0
    @property
    def kind(self):return 'quadratic' if self.family=='Q' else 'lookup_logits16'
    @property
    def grid(self):return geometry(self.sigma)[0]
    rewards=tuple(REWARDS);clip=False
    def query_selected(self,states,arms,observations):
        if self.family=='Q':
            coeff=self.router[np.asarray(states),np.asarray(arms)]
            return softmax(np.einsum('bf,bfj->bj',ref.basis(observations),coeff),-1)
        b=np.searchsorted(self.grid,observations,side='right')
        return softmax(self.router[np.asarray(states),np.asarray(arms),b],-1)
    def with_G(self,G):return replace(self,G=G)


def make(z,sigma,family,G=None,initial=0):
    K=len(z['stop'])
    if G is None:
        if family=='L':G=np.einsum('rb,mibj->mirj',geometry(sigma)[1],softmax(z['router'],-1))
        else:G=np.full((K,3,8,K),1/K)
    return Receiver({k:np.asarray(v,np.float64).copy() for k,v in z.items()},float(sigma),family,np.asarray(G,np.float64),initial)


def physical(c,frozen):
    if c.K!=frozen.K:raise ValueError('Sampling table uses a different receiving label space')
    return dict(p=frozen.A,s=np.broadcast_to(c.s,(29,c.K)),cont=np.broadcast_to(c.cont,(29,c.K)),
        first=frozen.a0,initial=c.initial)


def population(c,frozen,forward=False,keep_occupancy=False):
    return ref.population(c,physical(c,frozen),forward,keep_occupancy)


def save(path,z):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,**z)
    temp.replace(path)


def load(path,family):
    with np.load(path,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    validate(z,family);return z


def table_diagnostics(frozen,occupancy=None):
    from noisy_fsc_quadratic_time.actor import distinct
    flat=frozen.A.reshape(-1,3);K=frozen.K
    pair=.5*abs(frozen.A[:,:,None,:]-frozen.A[:,None,:,:]).sum(-1)
    mask=np.triu(np.ones((K,K),bool),1);v=pair[:,mask]
    entropy=-(frozen.A*np.log(np.maximum(frozen.A,1e-300))).sum(-1)
    weights=np.ones_like(entropy) if occupancy is None else np.asarray(occupancy)
    weights=weights/weights.sum()
    return dict(rows=29*K,distinct_rows=distinct(flat),distinct_tolerance_Linf=1e-10,
        mean_within_count_row_TV=float(v.mean()) if v.size else 0.,
        fraction_near_identical_pairs=float((v<=1e-6).mean()) if v.size else 1.,
        within_count_pairwise_TV=pair.tolist(),occupancy_weighted_entropy=float((weights*entropy).sum()),
        a0=frozen.a0.tolist(),sampling_hashes=frozen.hashes(),donor_K_is_provenance_not_receiving_state_count=True)


def jax_kernels(frozen,sigma,family,initial=0):
    import jax
    import jax.numpy as jnp
    from noisy_fsc_quadratic_time.integration import training_integral
    if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
    if not 0<=initial<frozen.K:raise ValueError('Initial receiving label out of range')
    A=jax.lax.stop_gradient(jnp.asarray(frozen.A));a0=jax.lax.stop_gradient(jnp.asarray(frozen.a0))
    bins=jnp.asarray(geometry(sigma)[1]);pay=jnp.asarray(PAY)
    def integrate(z,nodes,weights):
        if family=='L':return jnp.einsum('rb,mibj->mirj',bins,jax.nn.softmax(z['router'],-1))
        return training_integral(z['router'],nodes,weights,jnp)
    def gather(G):return jnp.stack([G[:,i,OBS[:,i],:].transpose(1,0,2) for i in range(3)],1)
    def loss(z,nodes,weights):
        G=integrate(z,nodes,weights);kernel=gather(G)
        s=jax.nn.sigmoid(z['stop']);cont=jax.nn.sigmoid(-z['stop'])
        choice=pay@jax.nn.softmax(z['d'],-1).T;terminal=pay@jax.nn.softmax(z['tau'],-1).T
        def step(V,p):
            transition=jnp.einsum('mi,wimn->wmn',p,kernel)
            return s[None,:]*choice+cont[None,:]*(-COST+jnp.einsum('wmn,wn->wm',transition,V)),None
        V,_=jax.lax.scan(jax.checkpoint(step),terminal,A[::-1])
        first=jnp.einsum('i,win->wn',a0,kernel[:,:,initial,:])
        return -jnp.mean(-COST+jnp.sum(first*V,-1)),G
    def forward(z,G):
        kernel=gather(G);s=jax.nn.sigmoid(z['stop']);cont=jax.nn.sigmoid(-z['stop'])
        choice=pay@jax.nn.softmax(z['d'],-1).T;terminal=pay@jax.nn.softmax(z['tau'],-1).T
        D=jnp.einsum('i,win->wn',a0,kernel[:,:,initial,:])/512
        def step(carry,p):
            D,R,N=carry;R+=jnp.sum(D*s[None,:]*choice);alive=D*cont[None,:]
            N+=alive.sum();D=jnp.einsum('wm,mi,wimn->wn',alive,p,kernel)
            return (D,R,N),None
        (D,R,N),_=jax.lax.scan(step,(D,jnp.array(0.),jnp.array(1.)),A)
        R+=jnp.sum(D*terminal);return jnp.stack((R,N,R-COST*N))
    return dict(integral=jax.jit(integrate),loss=jax.jit(loss),
        vg=jax.jit(jax.value_and_grad(loss,has_aux=True)),forward=jax.jit(forward))
