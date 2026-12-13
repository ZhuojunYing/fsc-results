"""Full JOINT compressed-belief features; never consumes a trial history."""
import numpy as np
from scipy.integrate import quad_vec
from model.integration import fixed_rule

ARM_FEATURES=('mean_minus_best_mean','P_best_ties_split','reward_SD','VOI','VPI_arm')

STOP_FEATURES = ('intercept','best_mean','max_VOI','max_VPI_arm','VPI_all','value_gap')


def features(belief, worlds, normalizer, sigma, eps=1e-10, *, integrate=quad_vec):
    b=np.asarray(belief,float);worlds=np.asarray(worlds,float);R=worlds/normalizer
    if b.ndim!=1 or b.shape!=(len(worlds),) or not np.isfinite(b).all() or b.min()<0 or abs(b.sum()-1)>1e-12:
        raise ValueError('A normalized JOINT world belief is required')
    mu=b@R;best=mu.max();sd=np.sqrt(np.maximum(b@(R*R)-mu*mu,0))
    tied=worlds==worlds.max(-1,keepdims=True);pbest=b@(tied/tied.sum(-1,keepdims=True))
    values=np.unique(worlds);voi=[];vpi=[];errors=[]
    z,w=fixed_rule('composite_0.03125')
    for arm in range(3):
        mass=np.array([b[worlds[:,arm]==r].sum() for r in values])
        moment=np.array([b[worlds[:,arm]==r]@R[worlds[:,arm]==r] for r in values])
        item=float(moment.max(-1).sum()-best)
        def integrand(o):
            likelihood=np.exp(-.5*((o-values)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
            return np.array([float((likelihood@moment).max())])
        bounds=(float(values.min()-8*sigma),float(values.max()+8*sigma))
        points=np.arange(bounds[0]+sigma/2,bounds[1],sigma/2)
        integral,error=integrate(integrand,*bounds,epsabs=eps,epsrel=eps,points=points,limit=10000)
        tight,more=integrate(integrand,*bounds,epsabs=eps/10,epsrel=eps/10,points=points,limit=10000)
        if abs(float(integral[0]-tight[0]))>1e-8 or max(error,more)>1e-7:raise ValueError('VOI adaptive integral did not converge')
        observations=(values[:,None]+sigma*z).ravel()
        likelihood=np.exp(-.5*((observations[:,None]-values)/sigma)**2)
        density=likelihood@mass
        means=np.divide(likelihood@moment,density[:,None],out=np.zeros((len(density),3)),where=density[:,None]>0)
        independent=float(mass@(means.max(-1).reshape(len(values),len(z))@w))
        difference=abs(independent-float(tight[0]))
        if difference>1e-6:raise ValueError('Independent composite/adaptive VOI mismatch')
        one=float(tight[0]-best)
        if one < -1e-8 or one>item+1e-8:raise ValueError('VOI/perfect-information ordering failed')
        voi.append(max(0.,one));vpi.append(max(0.,item));errors.append(dict(adaptive=float(max(error,more)),independent=difference))
    full=float(b@R.max(-1)-best)
    if max(vpi)>full+1e-8:raise ValueError('Item/full perfect-information ordering failed')
    arm=np.stack((mu-best,pbest,sd,voi,vpi),-1)
    ordered = np.sort(mu)
    stop = np.array([1., best, max(voi), max(vpi), max(0., full), ordered[-1] - ordered[-2]])
    return arm, stop, dict(errors=errors,mean=mu.tolist(),VPI_all=full,
        units='Payoffs normalized once by the task normalizer; likelihood uses raw rewards and raw observation SD',
        model='Full joint belief, including correlations; full-retention hypothetical feature calculations only')
