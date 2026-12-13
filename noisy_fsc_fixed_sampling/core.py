"""Exact memory marginalization on externally generated observation histories.

The probability vector is a training/evaluation expectation, not a deployed
continuous memory: a deployed learner stores a single sampled integer label.
Only the external teacher has its own history. No teacher state, counts, clock,
posterior or stop probability enters the learner's router or ordinary readout.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from scipy.special import softmax


@dataclass(frozen=True)
class Memory:
    parameters: np.ndarray
    readout_logits: np.ndarray

    def __post_init__(self):
        p=np.asarray(self.parameters,float).copy();d=np.asarray(self.readout_logits,float).copy()
        K=p.shape[0]
        if p.shape!=(K,3,3,K) or K<2 or d.shape!=(2,K,3):
            raise ValueError('Expected quadratic router [K,3,3,K] and early/deadline readouts [2,K,3]')
        if not np.isfinite(p).all() or not np.isfinite(d).all():raise ValueError('Nonfinite learner')
        p.setflags(write=False);d.setflags(write=False)
        object.__setattr__(self,'parameters',p);object.__setattr__(self,'readout_logits',d)

    @property
    def K(self):return self.parameters.shape[0]

    def query(self,states,arms,signals):
        x=np.asarray(signals)/4
        features=np.stack([np.ones_like(x),x,x*x-.46875],-1)
        return softmax(np.einsum('bf,bfk->bk',features,self.parameters[states,arms]),-1)

    def save(self,path):
        np.savez_compressed(path,schema='fixed_sampler_memory_v1',parameters=self.parameters,readout_logits=self.readout_logits)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['schema'])!='fixed_sampler_memory_v1':raise ValueError('Wrong learner schema')
            return cls(f['parameters'],f['readout_logits'])


def initial(K,seed):
    rng=np.random.default_rng(np.random.SeedSequence([217603001,K,seed]))
    p=rng.normal(0,.03,(K,3,3,K));p[:,:,0]=rng.normal(0,.5,(K,3,K))
    p-=p.mean(-1,keepdims=True)
    return Memory(p,rng.normal(0,.03,(2,K,3)))


def from_source(controller):
    """Transfer only the source router and conditional terminal readouts."""
    ordinary=controller.pi[:,3:];mass=ordinary.sum(-1,keepdims=True)
    ordinary=np.divide(ordinary,mass,out=np.full_like(ordinary,1/3),where=mass>0)
    probabilities=np.stack([ordinary,controller.tau])
    return Memory(controller.parameters,np.log(np.maximum(probabilities,1e-300)))


def validate_traces(data,T=30):
    arms=np.asarray(data['arms']);signals=np.asarray(data['signals']);N=np.asarray(data['N']);pay=np.asarray(data['payoffs'])
    if arms.ndim!=2 or arms.shape[1]!=T or signals.shape!=arms.shape or N.shape!=(len(arms),) or pay.shape!=(len(arms),3):
        raise ValueError('Invalid trace dimensions')
    if not len(N) or not np.issubdtype(arms.dtype,np.integer) or np.any((arms<0)|(arms>=3)):
        raise ValueError('Invalid sampled arms')
    if not np.issubdtype(N.dtype,np.integer) or np.any((N<1)|(N>T)) or not np.isfinite(signals).all() or not np.isfinite(pay).all():
        raise ValueError('Invalid trace values')
    return len(N)


def expected(memory,data,chunk=256):
    """Exact conditional expectation over learner routing and terminal choices."""
    n=validate_traces(data);output=np.empty(n)
    for start in range(0,n,chunk):
        stop=min(n,start+chunk);a=data['arms'][start:stop];x=data['signals'][start:stop]/4;N=data['N'][start:stop]
        mass=np.zeros((len(a),memory.K));mass[:,0]=1
        for depth in range(30):
            f=np.stack([np.ones(len(a)),x[:,depth],x[:,depth]**2-.46875],-1)
            p=memory.parameters[:,a[:,depth]].transpose(1,0,2,3)
            q=softmax(np.einsum('bf,bmfk->bmk',f,p),-1)
            advanced=np.einsum('bm,bmk->bk',mass,q)
            mass=np.where((depth<N)[:,None],advanced,mass)
        readout=softmax(memory.readout_logits[(N==30).astype(int)],-1)
        choices=np.einsum('bm,bmc->bc',mass,readout)
        output[start:stop]=np.sum(choices*data['payoffs'][start:stop],-1)
    return output


@lru_cache(maxsize=32)
def compiled(K,batch):
    """No sampling parameters exist in the optimizer's parameter tree."""
    import jax
    import jax.numpy as jnp
    def outcomes(z,data):
        arms,signals,N,pay=data
        mass=jnp.zeros((arms.shape[0],K)).at[:,0].set(1.)
        def step(m,values):
            depth,a,x=values;x=x/4
            features=jnp.stack([jnp.ones_like(x),x,x*x-.46875],-1)
            params=jnp.transpose(z['router'][:,a],(1,0,2,3))
            q=jax.nn.softmax(jnp.einsum('bf,bmfk->bmk',features,params),-1)
            m=jnp.where((depth<N)[:,None],jnp.einsum('bm,bmk->bk',m,q),m)
            return m,None
        mass,_=jax.lax.scan(step,mass,(jnp.arange(30),arms.T,signals.T))
        d=jax.nn.softmax(z['readout'][(N==30).astype(int)],-1)
        return jnp.sum(jnp.einsum('bm,bmc->bc',mass,d)*pay,-1)
    def loss(z,data,weights):return -jnp.sum(outcomes(z,data)*weights)/jnp.sum(weights)
    return jax.jit(outcomes),jax.jit(jax.value_and_grad(loss))


def batch_data(data,indices):
    return tuple(np.asarray(data[k])[indices] for k in ('arms','signals','N','payoffs'))


def sample(memory,data,uniforms):
    """Executable one-label learner, used to verify the marginalized evaluator."""
    n=validate_traces(data)
    if uniforms.shape!=(n,31):raise ValueError('One independent uniform per step plus terminal choice required')
    states=np.zeros(n,int)
    for depth in range(30):
        ids=np.flatnonzero(depth<data['N'])
        if not len(ids):break
        q=memory.query(states[ids],data['arms'][ids,depth],data['signals'][ids,depth])
        states[ids]=np.minimum((uniforms[ids,depth,None]>=np.cumsum(q,-1)).sum(-1),memory.K-1)
    choices=softmax(memory.readout_logits[(data['N']==30).astype(int),states],-1)
    chosen=np.minimum((uniforms[:,30,None]>=np.cumsum(choices,-1)).sum(-1),2)
    return data['payoffs'][np.arange(n),chosen]
