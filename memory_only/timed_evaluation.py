"""Single categorical memory, continuous observations and external count only."""
import numpy as np
from memory_only.sampling import posterior
from model.diagnostics import draw
from memory_only.sampling import rank_weights
from model.evaluation_checks import boundary_check
from model import physical as model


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


def check(data,exact):
    result={}
    for metric in ('reward','N','J'):
        values=np.asarray(data[metric]);delta=float(values.mean()-exact[metric]);se=float(values.std(ddof=1)/np.sqrt(len(values)))
        result[metric]=dict(delta=delta,SE=se,original_limit=6*se+1e-5)
        if abs(delta)>6*se+1e-5:
            # At support endpoints, check the exact probability of a constant sample.
            result[metric].update(boundary_check(metric,values,exact['N'],exact['termination'],delta,se))
    return result
