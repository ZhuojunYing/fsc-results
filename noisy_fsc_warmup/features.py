"""Full JOINT compressed-belief features; never consumes a trial history."""
import numpy as np
from scipy.integrate import quad_vec
from noisy_fsc_k4.numerics import fixed_rule

ARM_FEATURES=('mean_minus_best_mean','P_best_ties_split','reward_SD','VOI','VPI_arm')
STOP_FEATURES=('intercept','best_mean','max_VOI','max_VPI_arm','VPI_all','top_two_mean_gap')


def features(belief, worlds, normalizer, sigma, eps=1e-10):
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
        integral,error=quad_vec(integrand,*bounds,epsabs=eps,epsrel=eps,points=points,limit=10000)
        tight,more=quad_vec(integrand,*bounds,epsabs=eps/10,epsrel=eps/10,points=points,limit=10000)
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
    ordered=np.sort(mu)
    arm=np.stack((mu-best,pbest,sd,voi,vpi),-1)
    stop=np.array([1.,best,max(voi),max(vpi),max(0.,full),ordered[-1]-ordered[-2]])
    return arm,stop,dict(errors=errors,mean=mu.tolist(),VPI_all=full,
        units='Payoffs normalized once by the task normalizer; likelihood uses raw rewards and raw observation SD',
        model='Full joint belief, including correlations; full-retention hypothetical feature calculations only')


def initial_weights():
    return dict(p=np.zeros(5),s=np.r_[np.log(.05/.95),np.zeros(5)])


def probabilities(weights, arm, stop, xp=np):
    score=xp.einsum('mif,f->mi',xp.asarray(arm),weights['p']);e=xp.exp(score-xp.max(score,-1,keepdims=True));p=e/e.sum(-1,keepdims=True)
    logit=xp.asarray(stop)@weights['s'];s=xp.exp(-xp.logaddexp(0.,-logit));cont=xp.exp(-xp.logaddexp(0.,logit))
    return p,s,cont


def materialize(base, weights, arm, stop):
    from noisy_fsc_initialization.policy import factor
    p,s,cont=probabilities(weights,arm,stop);d=factor(base.pi)[2]
    pi=np.c_[cont[:,None]*p,s[:,None]*d]
    if not np.isfinite(pi).all() or np.any(pi[:,:3].sum(-1)==0):raise ValueError('Invalid/underflowed feature policy')
    return base.replace(pi=pi,q_override=base.q)


def rule_kernel(t, base, worlds, arm, stop):
    import jax
    import jax.numpy as jnp
    if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
    from noisy_fsc_initialization.policy import factor
    d=jnp.asarray(factor(base.pi)[2]);R=jnp.asarray(t.payoffs(worlds));obs=t.observations(worlds);G=jnp.asarray(base.q)
    kernels=jnp.stack([G[:,i,obs[:,i],:].transpose(1,0,2) for i in range(3)],1)
    def loss(weights):
        p,s,cont=probabilities(weights,arm,stop,jnp);pi=jnp.concatenate((cont[:,None]*p,s[:,None]*d),-1)
        transition=jnp.einsum('mi,wimn->wmn',pi[:,:3],kernels)
        immediate=R@pi[:,3:].T-t.opportunity*cont[None,:]
        def update(V,_):return immediate+jnp.einsum('wmn,wn->wm',transition,V),None
        V,_=jax.lax.scan(update,R@jnp.asarray(base.tau).T,None,length=t.T-1)
        first=jnp.einsum('i,win->wn',p[0],kernels[:,:,0,:])
        return -jnp.mean(-t.opportunity+jnp.sum(first*V,-1))
    return dict(value=jax.jit(loss),vg=jax.jit(jax.value_and_grad(loss)))


def decoder_diagnostics(t, c, frozen, defined, training_arm, target_arm, training_mass, training_stop=None, target_stop=None):
    from fsc_world_decoder.core import evaluate
    ev=evaluate(t,c);mass=ev['ordinary_mass'];weights=mass/mass.sum();real=np.nan_to_num(ev['b_ord'])
    def distances(p,q):
        middle=(p+q)/2
        def kl(a,b):return np.sum(np.where(a>0,a*np.log(np.maximum(a,1e-300)/np.maximum(b,1e-300)),0.),-1)
        return .5*np.abs(p-q).sum(-1),.5*(kl(p,middle)+kl(q,middle))
    tv,js=distances(frozen,real)
    stages=[]
    for depth in range(1,t.T):
        active=ev['stage_defined'][depth];m=ev['stage_mass'][depth];den=m.sum()
        _,j=distances(frozen,np.nan_to_num(ev['b_stage'][depth]))
        stages.append(dict(depth=depth,alive_mass=float(den),JS=float(m@j/den) if den else None))
    # Fixed task-derived scales, diagnostic only: never used to train the rule.
    bound=max(abs(np.asarray(t.rewards)))/t.reward_norm
    scale=np.tile([2*bound,1.,bound,2*bound,2*bound],3)
    train=training_arm.reshape(len(training_arm),-1)/scale
    target=target_arm.reshape(len(target_arm),-1)/scale
    if training_stop is not None and target_stop is not None:
        stop_scale=np.array([bound,2*bound,2*bound,2*bound,2*bound])
        train=np.c_[train,np.asarray(training_stop)[:,1:]/stop_scale]
        target=np.c_[target,np.asarray(target_stop)[:,1:]/stop_scale]
    training_exposure=np.asarray(training_mass).copy();training_exposure[0]+=1. # Mandatory first rule invocation.
    target_exposure=mass.copy();target_exposure[0]+=1.;feature_weights=target_exposure/target_exposure.sum()
    train=train[training_exposure>1e-12]
    distance=np.sqrt(((target[:,None]-train[None])**2).sum(-1)).min(-1) if len(train) else np.full(c.K,np.nan)
    return dict(weighted_TV=float(weights@tv),weighted_JS_nats=float(weights@js),
        prior_fallback_ordinary_fraction=float(weights[~defined].sum()),initial_uses_prior_fallback=bool(not defined[0]),
        stage_miscalibration=stages,feature_nearest_source_distance=distance.tolist(),
        weighted_feature_distance=float(feature_weights@distance),feature_overlap_fraction=float(feature_weights@(distance<1e-8)),
        feature_exposure_by_state=target_exposure.tolist(),
        source_feature_scope='Source rule selected-policy decision exposure above 1e-12, including the mandatory first sample; not an online trajectory posterior',
        feature_distance_scaling='Fixed task-bound scales; full arm and stop features except constant intercept; arm order preserved; no data-dependent normalization',
        realized_ordinary_mass=mass.tolist())
