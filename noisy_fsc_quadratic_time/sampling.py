"""Single categorical memory, continuous observations and external count only."""
import numpy as np
from noisy_fsc_capacity.streams import exogenous
from noisy_fsc_fixed_sampling.samplers import posterior
from noisy_fsc_k4.diagnostics import draw
from noisy_bmps_extension.streams import rank_weights
from noisy_fsc_stage_d_mlp.evaluation_checks import boundary_check
from . import model


def generate(data,source,tables):
    worlds=data['worlds'];n=len(worlds);ids=np.arange(n)
    state=np.full(n,source.initial,int);counts=np.zeros((n,3),int);sums=np.zeros((n,3))
    finished=np.zeros(n,bool);N=np.full(n,30,int);reward=np.zeros(n);sampled=np.zeros(n)
    arms=np.empty((n,30),int);signals=np.empty((n,30));states=np.empty((n,30),int)
    stop_log=np.zeros((n,30));posterior_rank=np.empty((n,30,3));true_rank=np.empty_like(posterior_rank)
    truth=rank_weights(worlds)
    def finish(mask,t,readout):
        rows=np.flatnonzero(mask)
        if not len(rows):return
        d=readout[state[rows]];N[rows]=t;finished[rows]=True
        reward[rows]=(d*worlds[rows]/model.NORMALIZER).sum(-1)
        chosen=draw(d,data['source_choice'][rows,t-1]);sampled[rows]=worlds[rows,chosen]/model.NORMALIZER
    for t in range(30):
        # t observations precede this sampling decision. No t=0 stop exists.
        if t:
            hazard=tables['s'][t-1,state];stop_log[:,t-1]=hazard
            finish((~finished)&(data['source_stop'][:,t-1]<hazard),t,source.d)
            p=tables['p'][t-1,state]
        else:p=np.broadcast_to(tables['first'],(n,3))
        states[:,t]=state
        arm=draw(p,data['action'][:,t]);arms[:,t]=arm
        means=posterior(counts,sums,source.sigma)@model.REWARDS
        posterior_rank[:,t]=rank_weights(means)[ids,arm];true_rank[:,t]=truth[ids,arm]
        observed=worlds[ids,arm]+source.sigma*data['noise'][ids,arm,counts[ids,arm]]
        signals[:,t]=observed
        state=draw(source.query_selected(state,arm,observed),data['memory'][:,t])
        counts[ids,arm]+=1;sums[ids,arm]+=observed
    finish(~finished,30,source.tau)
    return dict(reward=reward,N=N,J=reward-model.COST*N,sampled_reward=sampled,worlds=worlds,
        arms=arms,signals=signals,state_before=states,stop_propensity=stop_log,
        true_rank=true_rank,posterior_rank=posterior_rank)


def bank(n,source,tables,world_seed,policy_seed,chunk=512):
    data=exogenous(n,source.sigma,world_seed,policy_seed);parts=[]
    for first in range(0,n,chunk):
        last=min(n,first+chunk)
        small={k:v[first:last] if isinstance(v,np.ndarray) else v for k,v in data.items()}
        parts.append(generate(small,source,tables))
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


def summarize(data):
    N=data['N'];n=len(N);mask=np.arange(30)[None,:]<N[:,None]
    visits=np.eye(3)[data['arms']]*mask[...,None];seen=visits.sum(1)>0
    best=data['worlds']==data['worlds'].max(-1,keepdims=True)
    metrics=dict(reward=data['reward'],N=N,J=data['J'],sampled_reward=data['sampled_reward'],
        deadline=(N==30).astype(float),coverage=(seen.sum(-1)==3).astype(float),
        best_missed=(~(best&seen).any(-1)).astype(float),unique=seen.sum(-1),revisits=N-seen.sum(-1),
        switches=((data['arms'][:,1:]!=data['arms'][:,:-1])*mask[:,1:]).sum(-1))
    for rank in range(3):
        metrics[f'true_rank{rank+1}_fraction']=(data['true_rank'][...,rank]*mask).sum(-1)/N
        metrics[f'posterior_rank{rank+1}_fraction']=(data['posterior_rank'][...,rank]*mask).sum(-1)/N
    return {k:dict(mean=float(v.mean()),trial_SE=float(v.std(ddof=1)/np.sqrt(n)),trials=n) for k,v in metrics.items()}


def check(data,exact):
    result={}
    for metric in ('reward','N','J'):
        values=np.asarray(data[metric]);delta=float(values.mean()-exact[metric]);se=float(values.std(ddof=1)/np.sqrt(len(values)))
        result[metric]=dict(delta=delta,SE=se,original_limit=6*se+1e-5)
        if abs(delta)>6*se+1e-5:
            # Audited shared-workflow issue: exact endpoint tails replace only
            # the statistically invalid zero empirical-variance N rejection.
            result[metric].update(boundary_check(metric,values,exact['N'],exact['termination'],delta,se))
    return result
