"""Fixed GH128 training with separately certified continuous final evaluation.

GH128 is an approximate objective. Its internal DP checks do not assert that
128-node quadrature converged to the continuous Gaussian expectation.
"""
import time
import numpy as np
from scipy.special import roots_hermitenorm
from memory_only import closed_loop as model
from memory_only.closed_loop_numerics import NumericalFailure

VERSION = 'closed_loop_Q_GH128_training_L_CDF_continuous_final_v1'


def mesh(K, sigma):
    x, w = roots_hermitenorm(128); w = w / np.sqrt(2*np.pi)
    means = np.broadcast_to(model.REWARDS, (K,3,8)).reshape(-1)
    return means[:,None] + sigma*x, np.broadcast_to(w, (K*24,128)).copy()


class Engine:
    def __init__(self,sigma,family,frozen,minimum_level=0,initial=0):
        if minimum_level: raise ValueError('GH128 does not silently refine or change quadrature order')
        self.sigma=sigma; self.family=family; self.frozen=frozen; self.initial=initial
        self.k=model.jax_kernels(frozen,sigma,family,initial); self.level=0; self.minimum_level=0
        self.mesh=mesh(frozen.K,sigma) if family=='Q' else (np.empty(0),np.empty(0))
        self.key=None; self.audit=[]
    def ensure(self,z):
        model.validate(z,self.family,self.frozen.K); key=model.digest(z['router'])
        if key==self.key:return
        self.G=np.asarray(self.k['integral'](z,*self.mesh))
        if not np.isfinite(self.G).all() or self.G.min()<0 or abs(self.G.sum(-1)-1).max()>1e-10:
            raise NumericalFailure('GH128/CDF transition normalization failed')
        self.key=key
    def receiver(self,z):self.ensure(z);return model.make(z,self.sigma,self.family,self.G,self.initial)
    def value(self,z):self.ensure(z);return float(self.k['loss'](z,*self.mesh)[0])
    def metrics(self,z):
        self.ensure(z); R,N,J=map(float,self.k['forward'](z,self.G));return dict(reward=R,N=N,J=J)
    def vg(self,z):
        self.ensure(z);(value,G),gradient=self.k['vg'](z,*self.mesh)
        if abs(np.asarray(G)-self.G).max()>1e-12:raise NumericalFailure('Stale GH128 transition in AD')
        return value,{k:np.asarray(v) for k,v in gradient.items()}
    def refine(self):raise NumericalFailure('GH128 numerical failure requires inspection; no automatic order change')
    def certify(self,z):
        c=self.receiver(z); a=model.population(c,self.frozen); b=model.population(c,self.frozen,forward=True)
        error=max(abs(a[k]-b[k]) for k in ('reward','N','J'))
        if error>1e-10:raise NumericalFailure('GH128/CDF independent DP mismatch')
        return a,dict(status='passed',algorithm=VERSION,family=self.family,scope='DP under GH128/CDF training kernel',
            continuous_Gaussian_accuracy_certified=self.family=='L',forward_backward_error=error,
            normalization_error=float(abs(c.G.sum(-1)-1).max()),quadrature_order=128 if self.family=='Q' else None,
            sampling_hashes=self.frozen.hashes(),receiving_router_sha256=model.digest(z['router']))
    def continuous(self,z):
        from memory_only.closed_loop_numerics import adaptive_progress,independent_bin_mass
        from scipy.special import softmax
        c=self.receiver(z); approximate=model.population(c,self.frozen); started=time.monotonic()
        if self.family=='Q':
            a,first=adaptive_progress(c,1e-10); G,second=adaptive_progress(c,1e-11)
            repeat=float((.5*abs(a-G).sum(-1)).max())
            if repeat>1e-8:raise ValueError('Independent continuous Gaussian reference did not converge')
            estimated=max(first['max_estimated_error'],second['max_estimated_error'])
            if estimated>1e-8:raise ValueError('Continuous Gaussian adaptive error estimate too large')
        else:
            G=np.einsum('rb,mibj->mirj',independent_bin_mass(self.sigma),softmax(z['router'],-1))
            repeat=0.;estimated=0.
        if G.min() < -1e-12 or not np.isfinite(G).all() or abs(G.sum(-1)-1).max()>1e-10:
            raise ValueError('Continuous reference normalization failed')
        actual=c.with_G(G); score=model.population(actual,self.frozen); forward=model.population(actual,self.frozen,forward=True)
        if max(abs(score[k]-forward[k]) for k in ('reward','N','J'))>1e-10:raise ValueError('Continuous final DP mismatch')
        certificate=dict(status='passed',algorithm=VERSION,family=self.family,
            scope='Repeated all-row continuous Gaussian reference for FINAL evaluation',
            continuous_Gaussian_accuracy_certified=True,adaptive_repeat_max_TV=repeat,
            adaptive_estimated_error=estimated,GH128_training_population=approximate,
            GH128_max_row_TV=float((.5*abs(c.G-G).sum(-1)).max()),
            GH128_minus_continuous={k:approximate[k]-score[k] for k in ('reward','N','J')},
            seconds=time.monotonic()-started,sampling_hashes=self.frozen.hashes())
        return actual,score,certificate
