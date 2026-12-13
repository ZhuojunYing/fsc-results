"""Gaussian probability integrals: independent adaptive and fixed-rule paths."""
from functools import lru_cache
import time
import warnings
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr, roots_hermite, roots_legendre

TAIL_Z=8.
TOLERANCES=dict(weighted_TV=1e-5,utility=1e-4,max_TV_flag=1e-3,gradient_abs=1e-5,
    reference_repeat=1e-8,reference_eps=1e-10,tail_mass=1e-12,ranking_material=1e-4)
RULES=('gh64','gh128','gh256','gh512','composite_0.5','composite_0.25','composite_0.125','composite_0.0625','composite_0.03125')


def valid_rows(q,tolerance=1e-10):
    q=np.asarray(q)
    if not np.isfinite(q).all() or q.min()<-tolerance or abs(q.sum(-1)-1).max()>tolerance:
        raise ValueError('Invalid integrated probability rows; no silent normalization')
    return dict(minimum=float(q.min()),row_sum_error=float(abs(q.sum(-1)-1).max()))


@lru_cache(maxsize=32)
def fixed_rule(name):
    if name.startswith('gh'):
        order=int(name[2:]);x,w=roots_hermite(order);z=np.sqrt(2)*x;w=w/np.sqrt(np.pi)
    elif name.startswith('composite_'):
        step=float(name.split('_')[1]);edges=np.linspace(-TAIL_Z,TAIL_Z,int(np.ceil(2*TAIL_Z/step))+1)
        x,g=roots_legendre(8);mid=(edges[1:]+edges[:-1])/2;half=np.diff(edges)/2
        z=(mid[:,None]+half[:,None]*x).ravel()
        w=(half[:,None]*g*np.exp(-.5*(mid[:,None]+half[:,None]*x)**2)/np.sqrt(2*np.pi)).ravel()
        z=np.r_[-TAIL_Z,z,TAIL_Z];w=np.r_[ndtr(-TAIL_Z),w,ndtr(-TAIL_Z)]
    else:raise ValueError('Unknown fixed integration rule')
    if not np.isfinite(w).all() or w.min()<0 or abs(w.sum()-1)>1e-12:raise ValueError('Invalid Gaussian quadrature')
    z.setflags(write=False);w.setflags(write=False);return z,w


def normal_interval(a,b):
    """Stable interval mass, including intervals in the positive tail."""
    a=np.asarray(a);b=np.asarray(b)
    return np.where(a>0,ndtr(-a)-ndtr(-b),ndtr(b)-ndtr(a))


def normal_pdf(x):return np.exp(-np.asarray(x)**2/2)/np.sqrt(2*np.pi)


@lru_cache(maxsize=128)
def interpolation_expectations(rewards,sigma,anchors):
    anchors=np.asarray(anchors,float);r=np.asarray(rewards,float);w=np.zeros((len(r),len(anchors)))
    if sigma<=0:raise ValueError('Positive Gaussian SD required')
    for j,(a,b) in enumerate(zip(anchors[:-1],anchors[1:])):
        za=(a-r)/sigma;zb=(b-r)/sigma;mass=normal_interval(za,zb)
        moment=r*mass+sigma*(normal_pdf(za)-normal_pdf(zb))
        w[:,j]+=(b*mass-moment)/(b-a);w[:,j+1]+=(moment-a*mass)/(b-a)
    w[:,0]+=ndtr((anchors[0]-r)/sigma);w[:,-1]+=ndtr((r-anchors[-1])/sigma)
    valid_rows(w,1e-12)
    if w.min()<0:
        if w.min()<-1e-13:raise ValueError('Material negative analytic interpolation weight')
        w=np.maximum(w,0);w/=w.sum(-1,keepdims=True)
    w.setflags(write=False);return w


@lru_cache(maxsize=128)
def bin_expectations(rewards,sigma,cuts):
    r=np.asarray(rewards,float);bounds=np.r_[-np.inf,np.asarray(cuts),np.inf]
    w=normal_interval((bounds[:-1][None,:]-r[:,None])/sigma,(bounds[1:][None,:]-r[:,None])/sigma)
    valid_rows(w,1e-12);w.setflags(write=False);return w


def polynomial_points(parameters,degree):
    """Observation-space crossings and transition neighborhoods for one block."""
    from itertools import combinations
    p=np.asarray(parameters);points=[]
    for i,j in combinations(range(p.shape[-1]),2):
        coefficients=p[:,i]-p[:,j]
        raw=np.array([coefficients[0]-(.46875*coefficients[2] if degree>=2 else 0),
            coefficients[1]/4]+([coefficients[2]/16] if degree>=2 else [])+([coefficients[3]/64] if degree==3 else []))
        scale=max(1.,abs(raw).max())
        while len(raw)>1 and abs(raw[-1])<1e-14*scale:raw=raw[:-1]
        if len(raw)<=1:continue
        roots=np.polynomial.polynomial.polyroots(raw)
        derivative=np.polynomial.polynomial.polyder(raw)
        critical=np.polynomial.polynomial.polyroots(derivative) if len(derivative)>1 else []
        for root in list(roots)+list(critical):
            if abs(root.imag)>1e-9*(1+abs(root.real)):continue
            x=float(root.real);points.append(x);slope=abs(np.polynomial.polynomial.polyval(x,derivative))
            curvature=abs(np.polynomial.polynomial.polyval(x,np.polynomial.polynomial.polyder(derivative)))
            width=1/max(slope,np.sqrt(curvature),1e-12)
            for a in (.01,.1,1.,4.,16.):points.extend((x-a*width,x+a*width))
    return points


def adaptive(controller,eps=1e-10,rows=None):
    """Integrate every requested row with explicit Gaussian tail error control.

    Endpoint evaluation accounts for omitted tails; each component's remaining
    tail error is bounded by the omitted total probability, irrespective of
    polynomial behavior beyond the truncation interval.
    """
    start=time.monotonic();result=np.full_like(controller.q,np.nan);errors=[];records=[]
    rows=list(np.ndindex(controller.K,3,len(controller.rewards))) if rows is None else list(rows)
    tail=float(2*ndtr(-TAIL_Z));breaks={}
    if controller.degree:
        # Ephemeral per-call reuse across true-reward categories. There is no
        # global coefficient-keyed compilation/integration cache.
        breaks={(m,a):polynomial_points(controller.parameters[m,a],controller.degree) for m,a in {(m,a) for m,a,b in rows}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        for m,arm,b in rows:
            reward=controller.rewards[b];points=list(np.arange(-TAIL_Z+.5,TAIL_Z,.5))
            if controller.kind in ('linear','quadratic','cubic'):
                points += [(x-reward)/controller.sigma for x in breaks[m,arm]]
            else:points += [(x-reward)/controller.sigma for x in controller.grid]
            if controller.clip:points += [(-4-reward)/controller.sigma,(4-reward)/controller.sigma]
            points=sorted(x for x in points if -TAIL_Z<x<TAIL_Z)
            merged=[]
            for x in points:
                if not merged or x-merged[-1]>1e-11:merged.append(x)
            def integrand(z):
                return controller.query_selected(np.array([m]),np.array([arm]),np.array([reward+controller.sigma*z]))[0]*normal_pdf(z)
            value,error,info=quad_vec(integrand,-TAIL_Z,TAIL_Z,epsabs=eps,epsrel=eps,
                points=merged,norm='max',limit=20000,full_output=True)
            value+=ndtr(-TAIL_Z)*(controller.query_selected(np.array([m,m]),np.array([arm,arm]),
                reward+controller.sigma*np.array([-TAIL_Z,TAIL_Z])).sum(0))
            if not info.success or error>max(1e-8,eps*100):raise ValueError('Adaptive reference did not meet its requested tolerance')
            result[m,arm,b]=value;errors.append(float(error)+tail)
            records.append(dict(memory=m,arm=arm,reward=reward,estimated_error=float(error),evaluations=int(info.neval)))
    valid_rows(np.array([result[row] for row in rows]),max(1e-10,eps*100))
    return result,dict(rows=len(rows),total_rows=controller.K*3*len(controller.rewards),
        max_estimated_error=max(errors),tail_mass_bound=tail,eps=eps,seconds=time.monotonic()-start,
        warnings=[str(w.message) for w in caught],row_reports=records)


def row_errors(q,reference,occupancy):
    tv=.5*np.abs(q-reference).sum(-1);weights=np.asarray(occupancy,float)
    weights=weights/weights.sum() if weights.sum()>0 else np.full_like(weights,1/weights.size)
    low=weights<1e-5
    return dict(max_TV=float(tv.max()),median_TV=float(np.median(tv)),weighted_TV=float(np.sum(weights*tv)),
        max_L1=float(2*tv.max()),weighted_L1=float(2*np.sum(weights*tv)),
        low_occupancy_max_TV=float(tv[low].max()) if low.any() else 0.)


def reference_occupancy(t,c,worlds):
    """Expected routing-row visits under the reference mapping on matched worlds."""
    from model_jax.fsc_disjoint import action_table
    obs=t.observations(worlds);rho=np.zeros((len(worlds),c.K));rho[:,0]=1.
    weights=np.zeros_like(c.q[...,0]);stages=[]
    for depth in range(t.T):
        pi=action_table(t,c,depth);nxt=np.zeros_like(rho)
        for arm in range(3):
            flow=rho*pi[None,:,arm]
            for b in range(len(t.rewards)):weights[:,arm,b]+=flow[obs[:,arm]==b].sum(0)
            kernel=c.q[:,arm,obs[:,arm],:].transpose(1,0,2)
            nxt+=np.einsum('bm,bmk->bk',flow,kernel)
        rho=nxt;stages.append(rho.sum(0)/len(worlds))
    return weights/len(worlds),np.array(stages)
