"""Separate source/receiver memories and paired worlds/per-arm/per-visit noise."""
import numpy as np
from scipy.special import softmax
from memory_only import sampling as samplers
from memory_only import bmps
from memory_only.bmps_streams import scores,rank_weights
from model.diagnostics import draw,stats
from memory_only.metrics import outcomes
from model import lookup as model
from memory_only import replay


def exogenous(n,sigma,world_seed,policy_seed):
    common=samplers.bank(n,world_seed,T=30,sigma=sigma);private=samplers.bank(n,policy_seed,T=30,sigma=sigma)
    for key in ('action','memory','teacher','teacher_ties'):common[key]=private[key]
    a,b=np.random.SeedSequence([policy_seed,390713301]).spawn(2);common['source_stop']=np.random.default_rng(a).random((n,30));common['source_choice']=np.random.default_rng(b).random((n,30));return common


def generate(data,source):
    worlds=data['worlds'];n=len(worlds);sigma=data['sigma'];ids=np.arange(n);is_bayes=isinstance(source,bmps.BMPSPolicy)
    if is_bayes:source.reset(n,data['teacher']);frozen=source.weights.tobytes()
    else:
        if source.sigma!=sigma:raise ValueError('Source SD changed')
        frozen=b''.join(v.tobytes() for v in source.z.values())
    counts=np.zeros((n,3),int);sums=np.zeros((n,3));state=np.zeros(n,int);stopped=np.zeros(n,bool);N=np.full(n,30,int);R=np.zeros(n);sampled_R=np.zeros(n)
    arms=np.empty((n,30),int);signals=np.empty((n,30));before=np.full((n,30),-1,int);after=before.copy();hazard=np.zeros((n,30));probs_log=np.empty((n,30,3));full=np.empty((n,30));full_bin=np.empty((n,30));bin_logp=np.zeros((n,3,8));rank_true=np.empty((n,30,3));rank_post=rank_true.copy();truth=rank_weights(worlds)
    def finish(mask,t,d):
        rows=np.flatnonzero(mask)
        if not len(rows):return
        stopped[rows]=True;N[rows]=t;R[rows]=(d*worlds[rows]/model.NORM).sum(-1);chosen=draw(d,data['source_choice'][rows,t-1]);sampled_R[rows]=worlds[rows,chosen]/model.NORM
    for t in range(30):
        posterior=samplers.posterior(counts,sums,sigma);means=posterior@model.REWARDS
        if is_bayes:
            values=scores(source,counts,sums,ids,data['teacher_ties'][:,t]);a=values.argmax(-1);probs=np.eye(3)[a];h=(values.max(-1)<=0).astype(float);d=np.eye(3)[means.argmax(-1)]
        else:before[:,t]=state;probs=source.p[state];a=draw(probs,data['action'][:,t]);h=source.stop[state];d=source.d[state]
        hazard[:,t]=h;probs_log[:,t]=probs
        if t:finish((~stopped)&(data['source_stop'][:,t-1]<h),t,d[(~stopped)&(data['source_stop'][:,t-1]<h)])
        rank_true[:,t]=truth[ids,a];rank_post[:,t]=rank_weights(means)[ids,a]
        signal=worlds[ids,a]+sigma*data['noise'][ids,a,counts[ids,a]];arms[:,t]=a;signals[:,t]=signal
        if not is_bayes:state=draw(source.query_selected(state,a,signal),data['memory'][:,t]);after[:,t]=state
        counts[ids,a]+=1;sums[ids,a]+=signal;mu=samplers.posterior(counts,sums,sigma)@model.REWARDS;full[:,t]=worlds[ids,mu.argmax(-1)]/model.NORM
        b=model.bins(signal,sigma);bin_logp[ids,a]+=np.log(model.geometry(sigma)[1][:,b].T);binmeans=softmax(bin_logp,-1)@model.REWARDS;full_bin[:,t]=worlds[ids,binmeans.argmax(-1)]/model.NORM
    if is_bayes:
        finish(~stopped,30,np.eye(3)[mu[~stopped].argmax(-1)])
        if source.weights.tobytes()!=frozen:raise ValueError('Frozen BMPS changed')
    else:
        finish(~stopped,30,source.tau[state[~stopped]])
        if b''.join(v.tobytes() for v in source.z.values())!=frozen:raise ValueError('Frozen source changed')
    return dict(arms=arms,signals=signals,bins=model.bins(signals,sigma),worlds=worlds,payoffs=worlds/model.NORM,N_B=N,natural_reward=R,natural_sampled_reward=sampled_R,natural_J=R-.01*N,
        full_history_reward=full,binned_history_reward=full_bin,rank_true=rank_true,rank_posterior=rank_post,source_state_before=before,source_state_after=after,source_stop_propensity=hazard,source_arm_probabilities=probs_log,episode=np.arange(n))


def bank(n,sigma,world_seed,policy_seed,source,chunk=512):
    exo=exogenous(n,sigma,world_seed,policy_seed);parts=[]
    for start in range(0,n,chunk):
        end=min(start+chunk,n);part={k:v[start:end] if isinstance(v,np.ndarray) else v for k,v in exo.items()};out=generate(part,source);out['episode']+=start;parts.append(out)
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


def describe(data,terminal,reward):
    values=outcomes(data,terminal,reward);n=len(reward);T=30;times=np.arange(1,31);physical=np.eye(3)[data['arms']].cumsum(1);seen=physical>0;best=data['worlds']==data['worlds'].max(-1,keepdims=True);anybest=(seen&best[:,None,:]).any(-1)
    values['best_missed']=(terminal*~anybest).sum(-1);values['binned_history_reward']=(terminal*data['binned_history_reward']).sum(-1)
    values['switches']=np.sum(np.flip(np.cumsum(np.flip(terminal,axis=1),axis=1),axis=1)[:,1:]*(data['arms'][:,1:]!=data['arms'][:,:-1]),-1)
    values['blocks']=values['switches']+1;values['mean_block_length']=values['N']/values['blocks']
    survive=np.flip(np.cumsum(np.flip(terminal,axis=1),axis=1),axis=1);exposure=[]
    for label,mask in (('all',np.ones_like(survive,bool)),('before_source_stop',times[None,:]<=data['N_B'][:,None]),('after_source_stop',times[None,:]>data['N_B'][:,None])):
        w=survive*mask;den=w.sum();exposure.append(dict(region=label,N=float(den/n),near_stop99=float((w*(data['source_stop_propensity']>.99)).sum()/den) if den else None,near_stop999=float((w*(data['source_stop_propensity']>.999)).sum()/den) if den else None,physical_fractions=[float((w*(data['arms']==i)).sum()/den) if den else None for i in range(3)]))
    prefixes=[]
    for t in (5,10,15,20,30):prefixes.append(dict(N=t,coverage=float((seen[:,t-1].sum(-1)==3).mean()),full_history_reward=float(data['full_history_reward'][:,t-1].mean()),binned_history_reward=float(data['binned_history_reward'][:,t-1].mean())))
    return dict(summary={k:stats(v) for k,v in values.items()},source_exposure=exposure,stopping=terminal.mean(0).tolist(),survival=survive.mean(0).tolist(),prefixes=prefixes,
        binned_readout_caveat='Bin-likelihood posterior ignoring action-selection likelihood: diagnostic only for continuous-history BMPS acquisition; not its full coarsened-history posterior',tie_convention='Any true maximizer; fractional true/posterior rank ties; posterior greedy readout chooses first physical arm'),values


def receiver(z,data,sigma):
    outcome=replay.replay_numpy(z,data,sigma);report,values=describe(data,outcome['terminal'],outcome['reward']);mu=np.zeros((len(data['arms']),len(z['stop'])));mu[:,0]=1;Q=softmax(z['router'],-1);fixed=[]
    for t in range(30):
        mu=np.einsum('nm,nmk->nk',mu,Q[:,data['arms'][:,t],data['bins'][:,t]].transpose(1,0,2))
        if t+1 in (5,10,15,20,30):fixed.append(dict(N=t+1,reward=float(np.sum((mu@softmax(z['tau'] if t==29 else z['d'],-1))*data['payoffs'],-1).mean())))
    report['fixed_prefix_receiver']=fixed;return report,values


def sample_receiver(z,data,uniforms):
    n=len(data['arms']);K=len(z['stop']);state=np.zeros(n,int);alive=np.ones(n,bool);R=np.zeros(n);N=np.zeros(n,int);v=model.tables(z)
    for t in range(30):
        ids=np.flatnonzero(alive)
        if not len(ids):break
        state[ids]=draw(v['q'][state[ids],data['arms'][ids,t],data['bins'][ids,t]],uniforms[ids,t,0]);done=ids if t==29 else ids[uniforms[ids,t,1]<v['s'][state[ids]]]
        head=v['tau'] if t==29 else v['d'];choice=draw(head[state[done]],uniforms[done,t,2]);R[done]=data['payoffs'][done,choice];N[done]=t+1;alive[done]=False
    return dict(reward=R,N=N,J=R-.01*N)


def telemetry(z,data,sigma,receiver=True):
    K=len(z['stop']);v=model.tables(z);n=len(data['arms']);mass=np.zeros((n,K));mass[:,0]=1.;usage=np.zeros(K);entropy=0.;saturated=0.;total=0.
    H=-np.sum(v['q']*np.log(np.maximum(v['q'],1e-300)),-1);sat=v['q'].max(-1)>.99
    for t in range(30):
        a,b=data['arms'][:,t],data['bins'][:,t]
        if receiver:
            entropy+=float(np.sum(mass*H[:,a,b].T));saturated+=float(np.sum(mass*sat[:,a,b].T));total+=mass.sum();mass=np.einsum('nm,nmk->nk',mass,v['q'][:,a,b].transpose(1,0,2));usage+=mass.sum(0);mass*=0 if t==29 else 1-v['s']
        else:
            ids=np.flatnonzero(data['N_B']>=t+1);m=data['source_state_before'][ids,t];entropy+=H[m,a[ids],b[ids]].sum();saturated+=sat[m,a[ids],b[ids]].sum();total+=len(ids);usage+=np.bincount(data['source_state_after'][ids,t],minlength=K)
    weights=usage/usage.sum();head=lambda p:float(np.sum(weights*(-np.sum(p*np.log(np.maximum(p,1e-300)),-1))))
    return dict(occupancy=weights.tolist(),effective_states=float(np.exp(-np.sum(weights*np.log(np.maximum(weights,1e-300))))),routing_entropy=float(entropy/total),routing_max_probability_above99=float(saturated/total),stop_above99=float(weights@(v['s']>.99)),ordinary_choice_entropy=head(v['d']),deadline_choice_entropy=head(v['tau']),sampling_entropy=head(v['p']) if v['p'] is not None else None,estimator='Alive-mass weighted receiver expectation' if receiver else 'Actual sampled source memory before natural stop')


def from_checkpoint(path, kind, sigma):
    """Load a frozen source explicitly, without fitting or choosing a donor."""
    from types import SimpleNamespace
    from model import io
    from model.physical import load

    if kind == "lookup":
        z, stored_sigma = model.load(path)
        if stored_sigma != sigma:
            raise ValueError("Lookup acquisition checkpoint SD differs")
        return model.Controller(z, sigma)
    if kind == "bmps":
        weights = io.arrays(path)["weights"]
        return bmps.BMPSPolicy(weights, model.NORM, cost=model.COST, sigma=sigma)
    if kind != "quadratic":
        raise ValueError("Choose an explicit quadratic, lookup or bmps acquisition source")
    source = load(path)
    if source.sigma != sigma:
        raise ValueError("Quadratic acquisition checkpoint SD differs")
    if source.metadata.get("original", {}).get("clip"):
        raise ValueError("Stage B source uses unclipped observations")
    # The physical historical source has an explicit original zero-mass
    # convention in its loader. Preserve saved conditional heads if present.
    mass = source.cont
    parameters = dict(router=source.router, p=source.p, d=source.d, tau=source.tau, stop=source.s)
    return SimpleNamespace(sigma=sigma, p=source.p, d=source.d, tau=source.tau, stop=source.s,
                           K=source.K, cont=mass, query_selected=source.query_selected, z=parameters)
