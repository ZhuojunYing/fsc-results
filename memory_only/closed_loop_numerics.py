"""Changing-router integration, all-row certificates and fixed-table gradients."""
from functools import lru_cache
import time
import numpy as np
from scipy.integrate import quad,quad_vec
from scipy.special import ndtr,softmax
from model import refined_integration as reference
from memory_only import closed_loop as model

VERSION='closed_loop_Q_refined_AD_L_CDF_v1'


class NumericalFailure(ValueError):pass


def adaptive_progress(receiver,eps):
    """Same independent per-row quadrature, with an observable arm-level log."""
    rows=list(np.ndindex(receiver.K,3,8));G=np.empty_like(receiver.G);maximum=0.;started=time.monotonic()
    for start in range(0,len(rows),8):
        block=rows[start:start+8];part,info=reference.adaptive(receiver,eps=eps,rows=block)
        for row in block:G[row]=part[row]
        maximum=max(maximum,info['max_estimated_error'])
        print(f'Q certificate SD{receiver.sigma:g} K{receiver.K} eps={eps:g}: rows {start+len(block)}/{len(rows)}; {time.monotonic()-started:.1f}s',flush=True)
    return G,dict(max_estimated_error=maximum,rows=len(rows),tail_mass_bound=reference.TAIL)


@lru_cache(maxsize=2)
def independent_bin_mass(sigma):
    cuts=model.geometry(sigma)[0];edges=np.r_[-np.inf,cuts,np.inf];B=np.empty((8,16))
    for r,reward in enumerate(model.REWARDS):
        for b,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
            f=lambda o:np.exp(-.5*((o-reward)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
            a,e=quad(f,lo,hi,epsabs=1e-12,epsrel=1e-12)
            tight,more=quad(f,lo,hi,epsabs=1e-13,epsrel=1e-13)
            if max(abs(a-tight),e,more)>1e-10:raise NumericalFailure('Independent lookup bin integration failed')
            B[r,b]=tight
    if abs(B.sum(-1)-1).max()>1e-11:raise NumericalFailure('Unbounded lookup mass failed')
    return B


class Engine:
    def __init__(self,sigma,family,frozen,minimum_level=0,initial=0):
        self.sigma=float(sigma);self.family=family;self.frozen=frozen;self.initial=initial
        self.k=model.jax_kernels(frozen,sigma,family,initial);self.minimum_level=minimum_level
        self.level=minimum_level;self.key=None;self.mesh=(np.empty((0,)),np.empty((0,)))
        self.coarse=self.mesh;self.audit=[];self.checked_gradient_level=None
    def refine(self):
        if self.family!='Q' or self.level>=2:raise NumericalFailure('No certified finer AD grid remains; fit is blocked')
        self.minimum_level=self.level+1;self.level=self.minimum_level;self.key=None;self.checked_gradient_level=None
    def ensure(self,z):
        model.validate(z,self.family,self.frozen.K);key=model.digest(z['router'])
        if self.key==key:return
        started=time.monotonic()
        if self.family=='L':
            self.G=np.asarray(self.k['integral'](z,*self.mesh));self.key=key;return
        for level in range(max(self.level,self.minimum_level),3):
            stamp=time.monotonic();self.level=level
            coarse=reference.differentiable_mesh(z['router'],self.sigma,level)
            fine=reference.differentiable_mesh(z['router'],self.sigma,level+1)
            a=np.asarray(self.k['integral'](z,*coarse));b=np.asarray(self.k['integral'](z,*fine))
            tv=float((.5*abs(a-b).sum(-1)).max())
            self.audit.append(dict(kind='mesh',level=level,max_row_TV=tv,nodes_per_row=fine[0].shape[-1],
                seconds=time.monotonic()-stamp,extra_G_integrals=2,extra_objective_calls=0))
            if tv<=1e-7 and abs(b.sum(-1)-1).max()<1e-10:
                self.level=level;self.coarse=coarse;self.mesh=fine;self.G=b;self.key=key
                return
        raise NumericalFailure('All-row Q integration did not converge; no unverified update is accepted')
    def receiver(self,z):
        self.ensure(z);return model.make(z,self.sigma,self.family,self.G,self.initial)
    def metrics(self,z):
        self.ensure(z);R,N,J=map(float,self.k['forward'](z,self.G))
        return dict(reward=R,N=N,J=J)
    def value(self,z):
        self.ensure(z);return float(self.k['loss'](z,*self.mesh)[0])
    def vg(self,z):
        self.ensure(z);(value,G),gradient=self.k['vg'](z,*self.mesh)
        if np.max(abs(np.asarray(G)-self.G))>1e-12:raise NumericalFailure('AD used a stale or different receiving G')
        if self.family=='Q' and self.checked_gradient_level!=self.level:
            (_,other_G),other=self.k['vg'](z,*self.coarse)
            error=max(float(abs(np.asarray(gradient[k])-np.asarray(other[k])).max()) for k in gradient)
            self.audit.append(dict(kind='gradient_refinement',maximum_error=error,diagnostic_gradient_calls=1,extra_optimizer_updates=0))
            if error>1e-5:raise NumericalFailure('Q gradient did not converge across refinements')
            self.checked_gradient_level=self.level
        return value,{k:np.asarray(v) for k,v in gradient.items()}
    def certify(self,z):
        c=self.receiver(z);native=model.population(c,self.frozen)
        forward=model.population(c,self.frozen,forward=True,keep_occupancy=True)
        if max(abs(native[k]-forward[k]) for k in ('J','reward','N'))>1e-10:
            raise NumericalFailure('Independent forward/backward receiving DP mismatch')
        if self.family=='L':
            B=independent_bin_mass(c.sigma)
            expected=np.einsum('rb,mibj->mirj',B,softmax(z['router'],-1))
            reference_info=dict(kind='Independent unbounded Gaussian integration per bin',repeat_max_TV=0.)
        else:
            expected,first=adaptive_progress(c,eps=1e-10)
            tighter,second=adaptive_progress(c,eps=1e-11)
            repeat=float((.5*abs(tighter-expected).sum(-1)).max())
            if repeat>1e-8:raise NumericalFailure('Adaptive quadratic reference did not converge')
            expected=tighter;reference_info=dict(kind='Repeated independent all-row adaptive Gaussian',
                repeat_max_TV=repeat,estimated_error=max(first['max_estimated_error'],second['max_estimated_error']))
        actual=.5*abs(c.G-expected).sum(-1);ref=model.population(c.with_G(expected),self.frozen)
        errors={k:abs(native[k]-ref[k]) for k in ('J','reward','N')}
        if float(actual.max())>1e-5 or max(errors.values())>1e-5:
            raise NumericalFailure('Receiving kernel all-row TV or separate R/N/J certificate failed: '+str(errors))
        exposure=forward['routing_exposure'];exposure/=exposure.sum()
        return native,dict(status='passed',family=self.family,algorithm=VERSION,max_row_TV=float(actual.max()),
            occupancy_weighted_TV=float((actual*exposure).sum()),normalization_error=float(abs(c.G.sum(-1)-1).max()),
            population_errors=errors,reference=ref,reference_integration=reference_info,
            tail_mass_bound=reference.TAIL if self.family=='Q' else 0.,rows=c.K*24,level=self.level,
            sampling_hashes=self.frozen.hashes(),receiving_router_sha256=model.digest(z['router']))


_AdaptiveEngine=Engine
_ADAPTIVE_VERSION=VERSION


def activate(method):
    """Per-process registered mode; old immutable studies keep adaptive default."""
    global Engine,VERSION
    if method=='gh128':
        from memory_only.closed_loop_gh128 import Engine as Fixed,VERSION as version
        Engine=Fixed;VERSION=version
    elif method=='adaptive':Engine=_AdaptiveEngine;VERSION=_ADAPTIVE_VERSION
    else:raise ValueError('Unknown receiving integration method')


def projection_report(Q,L,sigma,frozen):
    engine=Engine(sigma,'Q',frozen);engine.ensure(Q);a=engine.receiver(Q);b=model.make(L,sigma,'L')
    prior_tv=float((.5*abs(a.G-b.G).sum(-1)).mean())
    R=model.population(a,frozen);S=model.population(b,frozen)
    # q_Q vs q_L under the marginal observation prior, not just TV after
    # integrating over true rewards (which can hide cancellation).
    from model.physical import basis
    cuts=model.geometry(sigma)[0];boundaries=np.r_[-np.inf,cuts,np.inf];pointwise=np.zeros((a.K,3))
    for bin_no,(lo,hi) in enumerate(zip(boundaries[:-1],boundaries[1:])):
        ql=softmax(L['router'][:,:,bin_no,:],-1)
        def f(o):
            q=softmax(np.einsum('f,mifj->mij',basis(np.asarray(o)),a.router),-1)
            density=np.exp(-.5*((o-model.REWARDS)/sigma)**2).mean()/(sigma*np.sqrt(2*np.pi))
            return .5*abs(q-ql).sum(-1)*density
        value,error=quad_vec(f,lo,hi,epsabs=1e-10,epsrel=1e-10,limit=10000)
        if error>1e-7:raise NumericalFailure('Initial Q/L prior-TV integral failed')
        pointwise+=value
    return dict(approximate_behavior_match=True,conditional_world_max_TV=float((.5*abs(a.G-b.G).sum(-1)).max()),
        prior_integrated_kernel_mean_TV=prior_tv,prior_expected_pointwise_TV=float(np.mean(pointwise)),
        initial_Q=R,initial_L=S,initial_L_minus_Q={k:S[k]-R[k] for k in R},
        shared_choice_and_stop_initials=True,projection='Conditional prior-predictive averaging in16 SD-specific bins; no trained source parameters')
