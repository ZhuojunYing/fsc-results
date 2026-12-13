"""External teachers own all acquisition and stopping decisions."""
import numpy as np
from scipy.special import softmax
from noisy_fsc_k4.diagnostics import draw

REWARDS=np.array([-4.,-3.,-2.,-1.,1.,2.,3.,4.])


def bank(n,seed,T=30,sigma=8.):
    # Common world and per-arm/per-visit noise across all crossed conditions.
    streams=np.random.SeedSequence(seed).spawn(6)
    return dict(worlds=np.random.default_rng(streams[0]).choice(REWARDS,(n,3)),
        noise=np.random.default_rng(streams[1]).normal(size=(n,3,T)),
        action=np.random.default_rng(streams[2]).random((n,T+1)),
        memory=np.random.default_rng(streams[3]).random((n,T)),sigma=float(sigma),
        teacher=np.random.default_rng(streams[4]).random(n),
        teacher_ties=np.random.default_rng(streams[5]).random((n,T+1,3)))


def posterior(counts,sums,sigma=8.):
    return softmax((sums[...,None]*REWARDS-.5*counts[...,None]*REWARDS**2)/sigma**2,-1)


def histories(data,sampler,normalizer):
    """Generate sampling traces independently of any learner model or seed.

    A frozen FSC teacher updates its OWN source label from each observation.
    A full-history Bayesian teacher receives only counts and signal sums.
    True hidden rewards are used only by the environment and reward labels.
    """
    worlds=data['worlds'];n=len(worlds);T=data['noise'].shape[-1]
    if T!=30:raise ValueError('Registered horizon is 30')
    if hasattr(sampler,'reset'):sampler.reset(n,data.get('teacher'))
    arms=np.zeros((n,T),np.int32);signals=np.zeros((n,T));N=np.zeros(n,np.int32)
    state=np.zeros(n,int);alive=np.ones(n,bool);counts=np.zeros((n,3),int);sums=np.zeros((n,3))
    source_choice=np.full(n,-1,int);source_expected=np.zeros(n)
    for depth in range(T+1):
        ids=np.flatnonzero(alive)
        if not len(ids):break
        if sampler.kind=='fsc':
            c=sampler.controller
            if depth==T:p=np.c_[np.zeros((len(ids),3)),c.tau[state[ids]]]
            elif depth==0:
                raw=c.pi[state[ids],:3];mass=raw.sum(-1,keepdims=True)
                p=np.c_[np.divide(raw,mass,out=np.full_like(raw,1/3),where=mass>0),np.zeros((len(ids),3))]
            else:p=c.pi[state[ids]]
            selected=draw(p,data['action'][ids,depth]);stopping=selected>=3
            source_choice[ids[stopping]]=selected[stopping]-3
            if stopping.any():
                d=p[stopping,3:];d=d/d.sum(-1,keepdims=True)
                source_expected[ids[stopping]]=np.sum(d*worlds[ids[stopping]],-1)/normalizer
        else:
            if hasattr(sampler,'decide_indexed'):
                selected=sampler.decide_indexed(counts[ids],sums[ids],depth,ids,data['teacher_ties'][ids,depth])
            else:selected=sampler.decide(counts[ids],sums[ids],depth)
            stopping=selected==3
            if stopping.any():
                mu=posterior(counts[ids[stopping]],sums[ids[stopping]],data['sigma'])@REWARDS
                source_choice[ids[stopping]]=mu.argmax(-1)
                source_expected[ids[stopping]]=worlds[ids[stopping],source_choice[ids[stopping]]]/normalizer
        done=ids[stopping];alive[done]=False;N[done]=depth
        observed=ids[~stopping];a=selected[~stopping]
        if len(observed):
            if depth==T or np.any((a<0)|(a>2)):raise ValueError('Invalid sampler action')
            signal=worlds[observed,a]+data['sigma']*data['noise'][observed,a,counts[observed,a]]
            arms[observed,depth]=a;signals[observed,depth]=signal
            if sampler.kind=='fsc':
                prob=sampler.controller.query_selected(state[observed],a,signal)
                state[observed]=draw(prob,data['memory'][observed,depth])
            counts[observed,a]+=1;sums[observed,a]+=signal
    if alive.any() or np.any(N<1) or np.any(source_choice<0):raise ValueError('Invalid stopping history')
    result=dict(arms=arms,signals=signals,N=N,payoffs=worlds/normalizer,
        source_reward=worlds[np.arange(n),source_choice]/normalizer,
        source_expected_reward=source_expected,
        history_reward=(posterior(counts,sums,data['sigma'])@REWARDS).max(-1)/normalizer)
    if getattr(sampler,'policy_ids',None) is not None:result['sampler_policy_id']=sampler.policy_ids.copy()
    return result


class FrozenFSC:
    kind='fsc'
    def __init__(self,controller,sigma=8.):
        if controller.sigma!=sigma or controller.K not in (2,4,8,16) or controller.clip:
            raise ValueError('Unclipped source controller with matching SD and K required')
        self.controller=controller
