"""Adaptive Gaussian integration for quadratic memory transitions."""
import time
import warnings
import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr

TAIL_Z=8.


def valid_rows(q,tolerance=1e-10):
    q=np.asarray(q)
    if not np.isfinite(q).all() or q.min()<-tolerance or abs(q.sum(-1)-1).max()>tolerance:
        raise ValueError('Integrated rows must be nonnegative and sum to one within tolerance')
    return dict(minimum=float(q.min()),row_sum_error=float(abs(q.sum(-1)-1).max()))


def normal_pdf(x):return np.exp(-np.asarray(x)**2/2)/np.sqrt(2*np.pi)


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
