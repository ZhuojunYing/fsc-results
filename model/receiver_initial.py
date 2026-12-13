"""Shared fresh draws and schema for quadratic receiver parameters."""
from dataclasses import dataclass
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



def coordinates(K, sigma, seed):
    """Draw shared receiver heads and quadratic routing coefficients."""
    actual_seed = seed + (1000000 if sigma == 6. else 0)
    raw = initial(K, actual_seed)
    return dict(router=raw.parameters.copy(), stop=np.full(K, np.log(.05 / .95)),
                d=raw.readout_logits[0].copy(), tau=raw.readout_logits[1].copy())
