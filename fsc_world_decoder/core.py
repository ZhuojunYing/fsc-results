"""Joint occupancy and fixed-policy backward DP; no hidden-world maximization."""
import hashlib
import itertools
import time
import numpy as np
from noisy_fsc_k4.controllers import factor,compose


def population(t):
    worlds=np.asarray(list(itertools.product(t.rewards,repeat=3)),float)
    return worlds,np.full(len(worlds),1/len(worlds))


def fingerprint(c):
    return hashlib.sha256(b''.join(np.asarray(x).tobytes() for x in (c.pi,c.parameters,c.tau))).hexdigest()


class RoutingCache:
    """Only one router/configuration cached; action changes do not reintegrate."""
    def __init__(self):self.key=None;self.G=None;self.integrations=0;self.hits=0;self.seconds=0.

    def get(self,c):
        key=(c.K,c.sigma,c.rule,c.kind,c.clip,hashlib.sha256(c.parameters.tobytes()).hexdigest())
        if key!=self.key:
            start=time.monotonic();self.G=c.integrate(c.parameters,c.rule);self.seconds+=time.monotonic()-start
            self.key=key;self.integrations+=1
        else:self.hits+=1
        return self.G


def policy(c,s=None,p=None,d=None,tau=None):
    old_s,old_p,old_d=factor(c.pi)
    s=old_s if s is None else s;p=old_p if p is None else p;d=old_d if d is None else d
    pi=compose(s,p,d)
    # Frozen groups retain their physical probabilities, including sub-ulp mass.
    if np.array_equal(s,old_s):
        pi[:,:3]=c.pi[:,:3].sum(-1,keepdims=True)*p
        pi[:,3:]=c.pi[:,3:].sum(-1,keepdims=True)*d
        if np.array_equal(p,old_p):pi[:,:3]=c.pi[:,:3]
        if np.array_equal(d,old_d):pi[:,3:]=c.pi[:,3:]
    return c.replace(pi=pi,tau=c.tau if tau is None else tau,q_override=c.q)


def restrict_initial(c,floor):
    if not 0<floor<.5:raise ValueError('Registered positive initial floor required')
    s,p,d=factor(c.pi)
    if s[0]>=floor:return c,0.
    s[0]=floor;out=policy(c,s=s,p=p,d=d)
    return out,float(np.abs(out.pi-c.pi).max())


def normalize_joint(joint,threshold):
    mass=joint.sum(0);defined=mass>threshold
    b=np.divide(joint.T,mass[:,None],out=np.full((joint.shape[1],joint.shape[0]),np.nan),where=defined[:,None])
    return b,mass,defined


def evaluate(t,c,worlds=None,prior=None,threshold=1e-12,conditional_first=None):
    began=time.monotonic()
    if worlds is None:worlds,default_prior=population(t);prior=default_prior if prior is None else prior
    worlds=np.asarray(worlds,float);W=len(worlds);K=c.K;T=t.T
    prior=np.full(W,1/W) if prior is None else np.asarray(prior,float)
    if prior.shape!=(W,) or np.any(prior<0) or not np.isclose(prior.sum(),1.,atol=1e-14):raise ValueError('Valid world prior required')
    obs=t.observations(worlds);R=t.payoffs(worlds);G=np.asarray(c.q)
    if G.shape!=(K,3,len(t.rewards),K) or not np.isfinite(G).all() or np.any(G<0) or not np.allclose(G.sum(-1),1.,atol=1e-10):raise ValueError('Invalid integrated router')
    # Gather once per physical arm and world reward index.
    kernels=np.stack([G[:,i,obs[:,i],:].transpose(1,0,2) for i in range(3)],1) # W,i,m,m'
    gathered=time.monotonic()
    first_mass=c.pi[0,:3].sum();p0=c.pi[0,:3]/first_mass if first_mass>0 else np.full(3,1/3)
    if conditional_first is not None:
        p0=np.asarray(conditional_first,float)
        if p0.shape!=(3,) or not np.isfinite(p0).all() or p0.min()<0 or abs(p0.sum()-1)>1e-12:
            raise ValueError('Valid mandatory-first conditional arm distribution required')
    transition=np.einsum('mi,wimn->wmn',c.pi[:,:3],kernels)
    D=np.zeros((T+1,W,K));D[0,:,0]=prior
    stop=np.zeros((T+1,W,3));sample_flux=np.zeros(T);sample_by_arm=np.zeros((T,3))
    for depth in range(T):
        if depth==0:
            D[1]=prior[:,None]*np.einsum('i,win->wn',p0,kernels[:,:,0,:])
            sample_flux[0]=1.;sample_by_arm[0]=p0
        else:
            stop[depth]=D[depth]@c.pi[:,3:]
            sample_by_arm[depth]=np.einsum('wm,mi->i',D[depth],c.pi[:,:3]);sample_flux[depth]=sample_by_arm[depth].sum()
            D[depth+1]=np.einsum('wm,wmn->wn',D[depth],transition)
    stop[T]=D[T]@c.tau
    reward=float(np.sum(stop*R[None,:,:]));N=float(sample_flux.sum());J=reward-t.opportunity*N
    forwarded=time.monotonic()
    V=np.zeros((T+1,W,K));V[T]=R@c.tau.T
    Q=np.zeros((T,W,K,6))
    for depth in range(T-1,-1,-1):
        Q[depth,:,:,:3]=-t.opportunity+np.einsum('wimn,wn->wmi',kernels,V[depth+1])
        Q[depth,:,:,3:]=R[:,None,:]
        V[depth]=np.einsum('ma,wma->wm',c.pi,Q[depth])
        if depth==0:V[0,:,0]=Q[0,:,0,:3]@p0
    backward=float(prior@V[0,:,0]);termination=stop.sum((1,2))
    if abs(J-backward)>1e-10 or abs(termination.sum()-1)>1e-10 or abs(N-D[1:].sum())>1e-10:raise ValueError('Forward/backward or mass accounting mismatch')
    backed=time.monotonic()
    b_stage=np.full((T+1,K,W),np.nan);stage_mass=np.zeros((T+1,K));defined=np.zeros((T+1,K),bool)
    for depth in range(T+1):b_stage[depth],stage_mass[depth],defined[depth]=normalize_joint(D[depth],threshold)
    b_ord,ordinary_mass,ordinary_defined=normalize_joint(D[1:T].sum(0),threshold)
    voluntary=D[1:T].sum(0)*c.pi[:,3:].sum(-1)[None,:]
    b_stop,stop_mass,stop_defined=normalize_joint(voluntary,threshold)
    g=np.einsum('twm,twma->ma',D[1:T],Q[1:T])
    qbar=np.divide(g,ordinary_mass[:,None],out=np.full_like(g,np.nan),where=ordinary_defined[:,None])
    q_stage=np.zeros((T,K,6))
    for depth in range(T):
        q_stage[depth]=np.einsum('wm,wma->ma',D[depth],Q[depth])
        q_stage[depth]=np.divide(q_stage[depth],stage_mass[depth,:,None],out=np.full((K,6),np.nan),where=defined[depth,:,None])
    s,p,d=factor(c.pi);h=prior@Q[0,:,0,:3]
    p_score=s[:,None]*g[:,:3];p_score[0]+=h
    s_score=np.sum(p*g[:,:3]-d*g[:,3:],-1)
    # Physical tiny stop mass is retained in the d sensitivity.
    d_score=c.pi[:,3:].sum(-1)[:,None]*g[:,3:]
    tau_score=D[T].T@R
    alive_mass=D.sum((1,2));conditional=np.divide(D.sum(1),alive_mass[:,None],out=np.zeros((T+1,K)),where=alive_mass[:,None]>0)
    entropy=-np.sum(conditional*np.log2(np.maximum(conditional,1e-300)),-1)
    return dict(J=J,reward=reward,observations=N,raw_reward=reward*t.reward_norm,D=D,V=V,Q=Q,g=g,h=h,p_score=p_score,s_score=s_score,
        d_score=d_score,tau_score=tau_score,b_ord=b_ord,b_T=b_stage[T],b_stage=b_stage,Qbar=qbar,Q_stage=q_stage,
        ordinary_mass=ordinary_mass,ordinary_defined=ordinary_defined,stage_mass=stage_mass,stage_defined=defined,
        voluntary_stop_mass=stop_mass,voluntary_belief=b_stop,voluntary_defined=stop_defined,termination=termination,
        effective_K=np.where(alive_mass>0,2.**entropy,np.nan),sample_flux=sample_flux,sample_by_arm=sample_by_arm,R=R,worlds=worlds,prior=prior,kernels=kernels,
        timing=dict(gather=gathered-began,forward=forwarded-gathered,backward=backed-forwarded,decoder_and_score_aggregation=time.monotonic()-backed))


def factorized_belief(b,worlds,rewards):
    b=np.asarray(b);marg=np.stack([np.stack([b[...,worlds[:,i]==r].sum(-1) for r in rewards],-1) for i in range(3)],-2)
    indices=np.stack([(worlds[:,i,None]==np.asarray(rewards)).argmax(-1) for i in range(3)],-1)
    product=np.ones_like(b)
    for i in range(3):product*=marg[...,i,indices[:,i]]
    return product,marg


def myopic_scores(t,c,ev,factorized=False):
    """A fixed successor memory readout, never a per-world optimal choice."""
    _,_,d=factor(c.pi);K=c.K;T=t.T;R=ev['R'];kernels=ev['kernels'];g=np.zeros((K,6))
    for depth in range(1,T):
        readout=c.tau if depth==T-1 else d
        sample=-t.opportunity+np.einsum('wimn,wn->wmi',kernels,R@readout.T)
        Q=np.concatenate([sample,np.broadcast_to(R[:,None,:],(len(R),K,3))],-1)
        if factorized:
            b=np.nan_to_num(ev['b_stage'][depth]);b,_=factorized_belief(b,ev['worlds'],t.rewards)
            g+=ev['stage_mass'][depth,:,None]*np.einsum('mw,wma->ma',b,Q)
        else:g+=np.einsum('wm,wma->ma',ev['D'][depth],Q)
    readout=c.tau if T==1 else d
    h=ev['prior']@(-t.opportunity+np.einsum('win,wn->wi',kernels[:,:,0,:],R@readout.T))
    s,p,d=factor(c.pi);ps=s[:,None]*g[:,:3];ps[0]+=h
    return dict(p_score=ps,s_score=np.sum(p*g[:,:3]-d*g[:,3:],-1),
        d_score=c.pi[:,3:].sum(-1)[:,None]*g[:,3:],tau_score=ev['tau_score'],myopic=True,factorized=factorized)


def information(ev,rewards):
    """Offline joint/marginal/relative statistics, undefined labels remain marked."""
    worlds=ev['worlds'];records=[];W=len(worlds)
    for label,b,mass,defined in (('ordinary',ev['b_ord'],ev['ordinary_mass'],ev['ordinary_defined']),
        ('deadline',ev['b_T'],ev['stage_mass'][-1],ev['stage_defined'][-1])):
        safe=np.nan_to_num(b);_,marg=factorized_belief(safe,worlds,rewards)
        means=safe@worlds;second=np.einsum('mw,wi,wj->mij',safe,worlds,worlds);cov=second-means[:,:,None]*means[:,None,:]
        best=worlds==worlds.max(-1,keepdims=True);best=best/best.sum(-1,keepdims=True)
        best_p=safe@best
        variables={'best_arm_tie_randomized':best}
        for i in range(3):variables['absolute_arm'+str(i)]=(worlds[:,i,None]==np.asarray(rewards)).astype(float)
        relative={}
        for i,j in ((0,1),(0,2),(1,2)):
            values=np.unique(worlds[:,i]-worlds[:,j]);mapping=(worlds[:,i,None]-worlds[:,j,None]==values).astype(float)
            variables[f'difference_{i}_{j}']=mapping;relative[f'{i}_{j}']=dict(values=values.tolist(),probabilities=(safe@mapping).tolist())
        measures={};weights=mass/mass.sum() if mass.sum()>0 else np.zeros_like(mass)
        for name,mapping in variables.items():
            joint=weights[:,None]*(safe@mapping);px=joint.sum(0);pm=joint.sum(1)
            denom=pm[:,None]*px[None,:];ratio=np.divide(joint,denom,out=np.ones_like(joint),where=denom>0)
            measures[name]=dict(MI_nats=float(np.sum(joint*np.log(np.maximum(ratio,1e-300)))),
                variable_entropy_nats=float(-np.sum(px*np.log(np.maximum(px,1e-300)))))
        records.append(dict(scope=label,defined=defined.tolist(),mass=mass.tolist(),mean=means.tolist(),covariance=cov.tolist(),
            absolute_marginals=marg.tolist(),best_arm_probabilities=best_p.tolist(),relative=relative,information=measures,
            tie_convention='Uniform among true-best tied arms, used only for offline decoding',unoccupied='Undefined; zero arrays in exported summaries are not measured beliefs'))
    return records


def routing_entropy(c,ev):
    """Occupancy-weighted E[H(q(.|m,i,o))], not H(E[q]). Offline only."""
    from noisy_fsc_k4.numerics import fixed_rule
    from noisy_fsc_k4.controllers import basis
    z,weights=fixed_rule(c.rule);signals=np.asarray(c.rewards)[:,None]+c.sigma*z[None,:]
    logits=np.einsum('rzf,mafk->marzk',basis(signals,c.degree),c.parameters)
    logits-=logits.max(-1,keepdims=True);prob=np.exp(logits);prob/=prob.sum(-1,keepdims=True)
    entropy=-np.sum(prob*np.log(np.maximum(prob,1e-300)),-1)
    expected=np.einsum('marz,z->mar',entropy,weights)
    weights_by_reward=np.zeros(expected.shape)
    joint=ev['D'][1:-1].sum(0)
    for arm in range(3):
        flux=joint*c.pi[:,arm][None,:]
        for r,value in enumerate(c.rewards):weights_by_reward[:,arm,r]=flux[ev['worlds'][:,arm]==value].sum(0)
        p0=factor(c.pi)[1][0,arm]
        for r,value in enumerate(c.rewards):weights_by_reward[0,arm,r]+=p0*ev['prior'][ev['worlds'][:,arm]==value].sum()
    return dict(expected_entropy_by_state_arm_reward=expected,weight=weights_by_reward,
        entropy_nats=float((expected*weights_by_reward).sum()/weights_by_reward.sum()))
