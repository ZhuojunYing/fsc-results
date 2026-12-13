"""FSC state and policy arrays, keyed by one categorical memory label."""
from dataclasses import dataclass
import hashlib
import numpy as np


def simplex(x,name,tol=1e-10):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all() or np.any(x<0) or not np.allclose(x.sum(-1),1,atol=tol,rtol=0):
        raise ValueError(f'Invalid {name} probability simplex')
    return x

@dataclass(frozen=True)
class Controller:
    pi: np.ndarray
    q: np.ndarray
    tau: np.ndarray

    def __post_init__(self):
        for name in ('pi', 'q', 'tau'):
            a = simplex(getattr(self, name), name).copy()
            a.setflags(write=False); object.__setattr__(self, name, a)
        if self.pi.ndim != 2 or self.q.ndim != 4 or self.tau.ndim != 2:
            raise ValueError('Expected pi[K,N+P], q[K,N,B,K], tau[K,P]')
        K, N, B, end = self.q.shape; P = self.tau.shape[-1]
        if K < 2 or B < 1 or end != K or self.pi.shape != (K, N+P) or self.tau.shape != (K, P):
            raise ValueError('Inconsistent discrete controller dimensions')

    @property
    def K(self): return len(self.pi)
    def validate(self, t):
        if self.q.shape[1:3] != (t.nodes, t.B) or self.tau.shape[1] != t.choices:
            raise ValueError('Controller does not match task')
    def save(self, path): np.savez_compressed(path, pi=self.pi, q=self.q, tau=self.tau)
    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if 'routing_encoder' not in f:return cls(f['pi'], f['q'], f['tau'])
            kind=str(f['routing_encoder'])
        if kind!='neural_numeric':
            from model.reward_router import RewardController
            return RewardController.load(path)
        from model.neural_router import NeuralController
        return NeuralController.load(path)


def pack(c): return np.concatenate([a.ravel() for a in (c.pi, c.q, c.tau)])


def key_array(c):
    # The native state machine only uses pack(...).tobytes() for cache keys.
    # Hashing avoids retaining a multi-MB K128 parameter vector per evaluation.
    h = hashlib.sha256()
    for a in (c.pi, c.q, c.tau): h.update(a.tobytes())
    for a in getattr(c,'router',()):h.update(a.tobytes())
    if hasattr(c,'parameters'):
        h.update(c.kind.encode());h.update(c.parameters.tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8)


def initial(t, K, seed):
    if not isinstance(K, int) or K < 2 or not 0 <= seed < 2**31-100:
        raise ValueError('K>=2 and valid independent initializer required')
    rng = np.random.default_rng(np.random.SeedSequence([seed, K, t.nodes, t.B, 981170]))
    return Controller(rng.dirichlet(np.ones(t.nodes+t.choices), K),
        rng.dirichlet(np.ones(K), (K, t.nodes, t.B)),
        rng.dirichlet(np.ones(t.choices), K))


def action_table(t, c, depth):
    if depth == t.T: return np.c_[np.zeros((c.K, t.nodes)), c.tau]
    if depth != 0: return c.pi
    p = c.pi.copy(); mass = p[0, :t.nodes].sum()
    p[0] = np.r_[p[0, :t.nodes]/mass if mass else np.full(t.nodes, 1/t.nodes), np.zeros(t.choices)]
    return p
