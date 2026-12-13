"""Stationary joint-world calibration and controller-belief diagnostics."""
import numpy as np
from model.occupancy import evaluate, population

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
    from model.integration import fixed_rule
    from model.routers import basis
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
