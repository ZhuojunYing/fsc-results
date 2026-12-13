"""Changing-router integration, all-row certificates and fixed-table gradients."""
from functools import lru_cache
import numpy as np
from scipy.integrate import quad
from scipy.special import softmax
from memory_only import closed_loop as model
from model import frozen as gaussian
from model.integration import valid_rows

LOOKUP_VERSION = "closed_loop_L_CDF_v1"
QUADRATIC_VERSION = "closed_loop_Q_GH128_training_adaptive_evaluation_v1"


def integration_version(family):
    return QUADRATIC_VERSION if family == "Q" else LOOKUP_VERSION


class NumericalFailure(ValueError):pass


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
        self.level=minimum_level;self.key=None
        self.audit=[]
    def refine(self):
        raise NumericalFailure("Receiver training uses fixed GH128 or analytic Gaussian bin masses")
    def ensure(self,z):
        model.validate(z,self.family,self.frozen.K);key=model.digest(z['router'])
        if self.key!=key:
            G = np.asarray(self.k["integral"](z))
            try:
                valid_rows(G)
            except ValueError as error:
                raise NumericalFailure(str(error)) from error
            self.G = G
            self.key = key
    def receiver(self,z):
        self.ensure(z);return model.make(z,self.sigma,self.family,self.G,self.initial)
    def metrics(self,z):
        self.ensure(z);R,N,J=map(float,self.k['forward'](z,self.G))
        return dict(reward=R,N=N,J=J)
    def value(self,z):
        self.ensure(z);return float(self.k['loss'](z)[0])
    def vg(self,z):
        self.ensure(z);(value,G),gradient=self.k['vg'](z)
        if np.max(abs(np.asarray(G)-self.G))>1e-12:raise NumericalFailure('AD used a stale or different receiving G')
        return value,{k:np.asarray(v) for k,v in gradient.items()}
    def certify(self,z):
        c=self.receiver(z);native=model.population(c,self.frozen)
        forward=model.population(c,self.frozen,forward=True,keep_occupancy=True)
        if max(abs(native[k]-forward[k]) for k in ('J','reward','N'))>1e-10:
            raise NumericalFailure('Independent forward/backward receiving DP mismatch')
        if self.family == "Q":
            return native, dict(status="passed", family="Q", algorithm=QUADRATIC_VERSION,
                                scope="GH128 training kernel", quadrature_order=128,
                                normalization_error=float(abs(c.G.sum(-1) - 1).max()),
                                sampling_hashes=self.frozen.hashes(), receiving_router_sha256=model.digest(z["router"]))
        B=independent_bin_mass(c.sigma)
        expected=np.einsum('rb,mibj->mirj',B,softmax(z['router'],-1))
        reference_info=dict(kind='Independent unbounded Gaussian integration per bin',repeat_max_TV=0.)
        actual=.5*abs(c.G-expected).sum(-1);ref=model.population(c.with_G(expected),self.frozen)
        errors={k:abs(native[k]-ref[k]) for k in ('J','reward','N')}
        if float(actual.max())>1e-5 or max(errors.values())>1e-5:
            raise NumericalFailure('Receiving kernel all-row TV or separate R/N/J certificate failed: '+str(errors))
        exposure=forward['routing_exposure'];exposure/=exposure.sum()
        return native,dict(status='passed',family=self.family,algorithm=LOOKUP_VERSION,max_row_TV=float(actual.max()),
            occupancy_weighted_TV=float((actual*exposure).sum()),normalization_error=float(abs(c.G.sum(-1)-1).max()),
            population_errors=errors,reference=ref,reference_integration=reference_info,
            tail_mass_bound=0.,rows=c.K*24,level=self.level,
            sampling_hashes=self.frozen.hashes(),receiving_router_sha256=model.digest(z['router']))

    def evaluate(self, z, cache):
        """Certify a continuous receiver kernel for independent simulation."""
        native, certificate = self.certify(z)
        receiver = self.receiver(z)
        if self.family == "L":
            return native, receiver, certificate

        def score(G):
            return model.population(receiver.with_G(G), self.frozen)

        G, integration = gaussian.integrate(z["router"], self.sigma, cache, score)
        actual = receiver.with_G(G)
        population = model.population(actual, self.frozen)
        forward = model.population(actual, self.frozen, forward=True)
        if max(abs(population[key] - forward[key]) for key in ("reward", "N", "J")) > 1e-10:
            raise NumericalFailure("Continuous receiver DP mismatch")
        certificate.update(scope="Continuous Gaussian evaluation", integration=integration,
                           gh128_max_row_TV=float((.5 * abs(receiver.G - G).sum(-1)).max()),
                           gh128_minus_continuous={key: native[key] - population[key] for key in population})
        return population, actual, certificate
