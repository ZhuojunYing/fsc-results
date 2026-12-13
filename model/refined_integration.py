"""All-row continuous Gaussian certificates with crossing-aware refinement."""
import time
import numpy as np
from scipy.special import ndtr,roots_legendre,softmax
from model.integration import adaptive,polynomial_points
from model import physical as model

VERSION='quadratic_crossing_composite16_adaptive_v1'
TAIL=float(2*ndtr(-8.))
MAX_TV=1e-5;SCORE_TOL=1e-5


def crossing_points(parameters,competitive=False):
    if not competitive:return np.asarray(polynomial_points(parameters,2))
    # Vectorized exact quadratic pair crossings and derivative-zero points.
    K=parameters.shape[-1];i,j=np.triu_indices(K,1);diff=parameters[:,i]-parameters[:,j]
    a=diff[2]/16;b=diff[1]/4;c=diff[0]-.46875*diff[2]
    roots=[];quadratic=abs(a)>1e-14;disc=b*b-4*a*c
    good=quadratic&(disc>=0)
    # The q-form avoids cancellation when the two roots have disparate sizes.
    q=-.5*(b[good]+np.copysign(np.sqrt(disc[good]),b[good]))
    roots.extend((q/a[good],np.divide(c[good],q,out=np.full_like(q,np.nan),where=q!=0)))
    linear=(~quadratic)&(abs(b)>1e-14)
    roots.append(-c[linear]/b[linear]);roots.append(-b[quadratic]/(2*a[quadratic]))
    centers=np.concatenate(roots) if roots else np.empty(0)
    centers=centers[np.isfinite(centers)]
    # Keep all near-competitive crossings. A broad base Gaussian mesh remains
    # present; final frozen certification additionally checks ALL pair roots.
    if not len(centers):return centers
    logits=model.basis(centers)@parameters
    second=np.partition(logits,-2,axis=-1)[:,-2]
    centers=centers[(logits.max(-1)-second)<40]
    # Uniform local neighborhoods in observation space, supplemented by the
    # actual maximum logit slope to resolve steep transitions.
    derivative=parameters[1][None,:]/4+centers[:,None]*parameters[2][None,:]/8
    width=1/np.maximum(np.ptp(derivative,axis=-1),1e-10)
    points=[centers]
    for scale in (.01,.1,1.,4.,16.):points.extend((centers-scale*width,centers+scale*width))
    return np.concatenate(points)


def row_mesh(parameters,sigma,reward,step=.25,order=16,competitive=False):
    x=crossing_points(parameters,competitive)
    points=np.r_[-8.,np.arange(-8.+step,8.,step),(x-reward)/sigma,8.]
    points=np.unique(points[(points>=-8)&(points<=8)])
    points=points[np.r_[True,np.diff(points)>1e-11]]
    leg,w=roots_legendre(order);mid=(points[1:]+points[:-1])/2;half=np.diff(points)/2
    z=(mid[:,None]+half[:,None]*leg).ravel()
    weights=(half[:,None]*w*np.exp(-.5*(mid[:,None]+half[:,None]*leg)**2)/np.sqrt(2*np.pi)).ravel()
    z=np.r_[-8,z,8];weights=np.r_[ndtr(-8.),weights,ndtr(-8.)]
    if abs(weights.sum()-1)>1e-12 or weights.min()<0:raise ValueError('Gaussian mesh mass error')
    return reward+sigma*z,weights


def composite(source,step=.25,order=16):
    G=np.empty_like(source.G)
    for m,arm,r in np.ndindex(source.K,3,8):
        observations,weights=row_mesh(source.router[m,arm],source.sigma,model.REWARDS[r],step,order)
        G[m,arm,r]=weights@softmax(model.basis(observations)@source.router[m,arm],axis=-1)
    if G.min()<0 or abs(G.sum(-1)-1).max()>1e-10:raise ValueError('Integrated row normalization failed')
    return G


def cache_key(source):
    return dict(coefficients=model.digest(source.router),sigma=source.sigma,reward_order=model.digest(model.REWARDS),algorithm=VERSION)


def certify(source):
    started=time.monotonic()
    reference,first=adaptive(source,eps=1e-10);tighter,second=adaptive(source,eps=1e-11)
    repeat=float((.5*abs(reference-tighter).sum(-1)).max())
    if repeat>1e-8 or TAIL>1e-12:raise ValueError('Independent adaptive reference did not converge')
    exact=model.population(source.with_G(tighter),model.stationary_tables(source),forward=True,keep_occupancy=True)
    weights=exact['routing_exposure'];weights=weights/weights.sum();previous=None;history=[];G=None
    for step in (.5,.25,.125,.0625,.03125,.015625,.0078125):
        current=composite(source,step=step,order=16)
        tv=.5*abs(current-tighter).sum(-1)
        refined=0. if previous is None else float((.5*abs(current-previous).sum(-1)).max())
        score=model.population(source.with_G(current),model.stationary_tables(source))
        errors={k:abs(score[k]-exact[k]) for k in ('J','reward','N')}
        history.append(dict(step=step,max_TV=float(tv.max()),weighted_TV=float((weights*tv).sum()),
                            refinement_max_TV=refined,population_errors=errors))
        if previous is not None and max(float(tv.max()),refined)<=MAX_TV and max(errors.values())<=SCORE_TOL:
            G=current;break
        previous=current
    if G is None:raise ValueError('Frozen quadratic kernel failed max-row TV or R/N/J convergence: '+str(history[-1]))
    old=model.population(source,model.stationary_tables(source))
    return G,dict(status='passed',cache_key=cache_key(source),row_count=source.K*3*8,
        primary='Finer crossing-aware composite16; raw continuous observations, no bins',
        independent='Repeated adaptive quad_vec over all state/arm/reward rows',tail_mass_bound=TAIL,
        adaptive_repeat_max_TV=repeat,adaptive_max_error=max(first['max_estimated_error'],second['max_estimated_error']),
        normalization_error=float(abs(G.sum(-1)-1).max()),max_row_TV=history[-1]['max_TV'],
        occupancy_weighted_TV=history[-1]['weighted_TV'],row_TV=(.5*abs(G-tighter).sum(-1)).tolist(),
        max_row_TV_tolerance=MAX_TV,score_tolerance=SCORE_TOL,refinements=history,
        reference={k:exact[k] for k in ('J','reward','N')},historical_kernel_score=old,
        historical_kernel_error={k:old[k]-exact[k] for k in old},
        original_training_bias_retained=bool(source.metadata.get('historical_GH_training_bias',False)),
        seconds=time.monotonic()-started)


def differentiable_mesh(router,sigma,level=0):
    """Parameter-conditioned fixed nodes for one AD evaluation; no binning.

    Nodes are frozen while taking derivatives of the Gaussian integral. The
    mesh is rebuilt for each candidate; crossing locations are not learned
    features. Coarse/fine G convergence is required before any Adam update.
    """
    step=.5/(2**level);order=8*(2**level)
    if level>3:raise ValueError('Source-training mesh failed its bounded refinement; no update made')
    rows=[]
    for m,arm,r in np.ndindex(len(router),3,8):
        rows.append(row_mesh(router[m,arm],sigma,model.REWARDS[r],step,order,competitive=True))
    size=1<<int(np.ceil(np.log2(max(len(x) for x,w in rows))))
    if size>131072:raise ValueError('Source-training integration memory cap exceeded; no update made')
    nodes=np.zeros((len(rows),size));weights=np.zeros_like(nodes)
    for i,(x,w) in enumerate(rows):nodes[i,:len(x)]=x;weights[i,:len(w)]=w
    return nodes,weights


def training_integral(router,nodes,weights,xp):
    import jax
    K=router.shape[0];blocks=xp.repeat(router[:,:,None,:,:],8,axis=2).reshape((-1,3,K))
    def one(args):
        parameters,x,w=args;u=x/4;basis=xp.stack((xp.ones_like(u),u,u*u-.46875),-1)
        logits=basis@parameters;prob=jax.nn.softmax(logits,-1)
        return xp.einsum('n,nj->j',w,prob)
    return jax.lax.map(jax.checkpoint(one),(blocks,xp.asarray(nodes),xp.asarray(weights))).reshape((K,3,8,K))
