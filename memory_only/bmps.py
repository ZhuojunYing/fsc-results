"""BMPS policy search adapted to the eight-point prior and a hard T30 deadline.

Source algorithm: Callaway, Rangel & Griffiths (2021), upstream bmps.jl and
bmps_ucb.jl, commit b341d8074ad283dfa8889397ed6d7339001051c4. Preserve the
stratified 3-D weight grid, convex VOI weights, UCB mean+3*SEM, full episode
returns and top-80 ensemble. Adapt Gaussian prior features to the ACTUAL
discrete prior; the Gaussian observation likelihood is unchanged. No human
parameter fitting: registered observation SD and normalized tc, switching cost=0, beta=infinity.
This is optimized approximate policy search, never an exact Bayes optimum.
"""
from dataclasses import asdict,dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import pickle
import time
import numpy as np
from scipy.special import softmax
from memory_only.sampling import REWARDS,posterior

SOURCE_COMMIT='b341d8074ad283dfa8889397ed6d7339001051c4'


@dataclass(frozen=True)
class SearchConfig:
    candidates:int=8000
    initial_rollouts:int=100
    top_policies:int=80
    rounds:int=5000
    rollouts_per_pull:int=10
    ucb_scale:float=3.
    candidate_batch:int=64
    seed:int=2021
    worker_seconds:float=19800.
    def validate(self):
        side=round(self.candidates**(1/3))
        if side<1 or side**3!=self.candidates:raise ValueError('Candidate count must be a positive perfect cube')
        if self.initial_rollouts<2 or not 1<=self.top_policies<=self.candidates or self.rounds<0 or self.rollouts_per_pull<1:
            raise ValueError('Invalid BMPS search budget')
        if self.candidate_batch<1 or self.ucb_scale<0 or self.worker_seconds<=0:raise ValueError('Invalid search runtime settings')


def validate_weights(weights):
    w=np.asarray(weights,float)
    if w.ndim!=2 or w.shape[1]!=4 or not len(w) or not np.isfinite(w).all() or np.any(w<0):raise ValueError('Finite nonnegative [future_cost,myopic,item,full] weights required')
    if not np.allclose(w[:,1:].sum(-1),1.,atol=1e-12,rtol=0):raise ValueError('VOI weights must lie on the simplex')
    return w


def features_numpy(counts,sums,normalizer,sigma=8.):
    """Independent NumPy reference; exact discrete perfect-information features."""
    from memory_only.bayes import BayesianPlanner
    p=posterior(np.asarray(counts),np.asarray(sums),sigma);means=p@REWARDS;current=means.max(-1)
    one=BayesianPlanner(normalizer,cost=0,sigma=sigma,depth=1)._action_values(p,1,1)[:,1:]-current[:,None]/normalizer
    item=[]
    for a in range(3):
        other=np.delete(means,a,axis=1).max(-1)
        item.append(((p[:,a]*np.maximum(REWARDS,other[:,None])).sum(-1)-current)/normalizer)
    cdf=p.cumsum(-1);mass=np.prod(cdf,axis=1)-np.prod(cdf-p,axis=1)
    full=(mass@REWARDS-current)/normalizer
    return dict(myopic=np.maximum(one,0.),item=np.maximum(np.stack(item,-1),0.),full=np.maximum(full,0.))


@lru_cache(maxsize=8)
def compiled_features(normalizer,sigma=8.):
    import jax
    import jax.numpy as jnp
    from jax.scipy.special import ndtr
    rewards=jnp.asarray(REWARDS)
    def calculate(counts,sums):
        logp=(sums[...,None]*rewards-.5*counts[...,None]*rewards**2)/sigma**2
        p=jax.nn.softmax(logp,-1);means=p@rewards;current=means.max(-1)
        one=[];item=[]
        for a in range(3):
            prior=p[:,a];other=jnp.max(jnp.stack([means[:,b] for b in range(3) if b!=a],-1),-1)
            logs=jnp.log(jnp.maximum(prior,1e-300))
            def bisect(_,bounds):
                low,high=bounds;middle=(low+high)/2
                mu=jax.nn.softmax(logs-.5*((middle[:,None]-rewards)/sigma)**2,-1)@rewards
                above=mu>other
                return jnp.where(above,low,middle),jnp.where(above,middle,high)
            low,high=jax.lax.fori_loop(0,40,bisect,(jnp.full_like(other,-20000.),jnp.full_like(other,20000.)))
            cdf=ndtr((((low+high)/2)[:,None]-rewards)/sigma)
            value=jnp.sum(prior*(other[:,None]*cdf+rewards*(1-cdf)),-1)
            value=jnp.where(other<=rewards[0],prior@rewards,value);value=jnp.where(other>=rewards[-1],other,value)
            one.append(jnp.maximum((value-current)/normalizer,0.))
            value=jnp.sum(prior*jnp.maximum(rewards,other[:,None]),-1)
            item.append(jnp.maximum((value-current)/normalizer,0.))
        cdf=jnp.cumsum(p,-1);mass=jnp.prod(cdf,1)-jnp.prod(cdf-p,1)
        full=jnp.maximum((mass@rewards-current)/normalizer,0.)
        return jnp.stack(one,-1),jnp.stack(item,-1),full,means/normalizer
    return jax.jit(calculate)


def maximum_future_cost(normalizer,cost=.01,sigma=8.):
    """Source max_cost doubling/halving/ten-percent-step procedure, beta=inf."""
    full=float(features_numpy(np.zeros((1,3)),np.zeros((1,3)),normalizer,sigma)['full'][0])
    threshold=full-cost
    if threshold<=0:raise ValueError('No profitable initial computation under perfect information')
    x=1.
    while x<threshold:x*=2
    while x>=threshold:x/=2
    step=x/10
    while x<threshold:x+=step
    return x


def candidates(config,normalizer,cost=.01,sigma=8.):
    config.validate();rng=np.random.default_rng(config.seed);g=round(config.candidates**(1/3))
    cells=np.indices((g,g,g)).reshape(3,-1,order='F').T
    cube=(cells+rng.random((config.candidates,3)))/g;ordered=np.sort(cube[:,1:],-1)
    weights=np.c_[cube[:,0]*maximum_future_cost(normalizer,cost,sigma),ordered[:,0],ordered[:,1]-ordered[:,0],1-ordered[:,1]]
    return validate_weights(weights),rng


class BMPSPolicy:
    kind='bayes'
    def __init__(self,weights,normalizer,cost=.01,sigma=8.):
        self.weights=validate_weights(weights).copy();self.weights.setflags(write=False)
        self.normalizer=float(normalizer);self.cost=float(cost);self.sigma=float(sigma);self.policy_ids=None
    def reset(self,n,uniforms):
        if uniforms is None or np.shape(uniforms)!=(n,):raise ValueError('Independent per-trial ensemble RNG required')
        self.policy_ids=np.minimum((np.asarray(uniforms)*len(self.weights)).astype(int),len(self.weights)-1)
    def decide_indexed(self,counts,sums,elapsed,ids,tie_uniforms):
        if self.policy_ids is None:raise ValueError('Reset the frozen ensemble before generating traces')
        if elapsed==30:return np.full(len(counts),3,int)
        one,item,full,_=compiled_features(self.normalizer,self.sigma)(counts,sums)
        w=self.weights[self.policy_ids[np.asarray(ids)]]
        voc=w[:,1,None]*np.asarray(one)+w[:,2,None]*np.asarray(item)+w[:,3,None]*np.asarray(full)[:,None]-self.cost-w[:,0,None]
        # Match the source's deterministic-policy tie noise. At the first
        # mandatory sample, ignore the stop option even when VOC is negative.
        voc+=1e-10*np.asarray(tie_uniforms)
        actions=voc.argmax(-1)
        return actions if elapsed==0 else np.where(voc.max(-1)>0,actions,3)


@lru_cache(maxsize=8)
def compiled_rollout(normalizer,sigma=8.,cost=.01):
    """Vectorized full-episode objective, including all samples and hard T30."""
    import jax
    import jax.numpy as jnp
    feature=compiled_features(normalizer,sigma);rewards=jnp.asarray(REWARDS)
    def rollout(weights,key):
        n=len(weights);kw,kn,kt=jax.random.split(key,3)
        worlds=rewards[jax.random.randint(kw,(n,3),0,8)]
        noise=jax.random.normal(kn,(n,3,30),dtype=jnp.float64)
        ties=jax.random.uniform(kt,(30,n,3),dtype=jnp.float64)
        initial=(jnp.zeros((n,3),jnp.int32),jnp.zeros((n,3)),jnp.ones(n,bool),jnp.zeros(n,jnp.int32),jnp.zeros(n))
        def step(state,values):
            counts,sums,alive,N,reward=state;depth,tie=values
            one,item,full,means=feature(counts,sums)
            voc=weights[:,1,None]*one+weights[:,2,None]*item+weights[:,3,None]*full[:,None]-cost-weights[:,0,None]+1e-10*tie
            arm=jnp.argmax(voc,-1);sampling=alive&((depth==0)|(jnp.max(voc,-1)>0))
            stopping=alive&~sampling;choice=means.argmax(-1)
            reward=jnp.where(stopping,worlds[jnp.arange(n),choice]/normalizer,reward)
            signal=worlds[jnp.arange(n),arm]+sigma*noise[jnp.arange(n),arm,jnp.minimum(counts[jnp.arange(n),arm],29)]
            increments=jax.nn.one_hot(arm,3,dtype=jnp.int32)*sampling[:,None]
            counts+=increments;sums+=increments*signal[:,None];N+=sampling.astype(jnp.int32)
            return (counts,sums,sampling,N,reward),None
        state,_=jax.lax.scan(step,initial,(jnp.arange(30),ties))
        counts,sums,alive,N,reward=state
        logits=(sums[...,None]*rewards-.5*counts[...,None]*rewards**2)/sigma**2
        choice=(jax.nn.softmax(logits,-1)@rewards).argmax(-1)
        reward=jnp.where(alive,worlds[jnp.arange(n),choice]/normalizer,reward)
        return reward-cost*N,reward,N
    return jax.jit(rollout)


def moments(state):
    counts=state['counts'];means=state['totals']/np.maximum(counts,1)
    centered=np.maximum(state['squares']-state['totals']**2/np.maximum(counts,1),0.)
    variance=np.divide(centered,counts-1,out=np.zeros_like(centered),where=counts>1)
    return means,np.sqrt(variance/np.maximum(counts,1))


def search(folder,normalizer,config=SearchConfig(),cost=.01,sigma=8.,identity=None,max_round=None):
    """Full-state, two-slot deterministic resume; never replace a paused search."""
    import jax
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);config.validate()
    expected=dict(config=asdict(config),normalizer=normalizer,cost=cost,sigma=sigma,identity=identity)
    pointer=folder/'resume.json';started=time.monotonic()
    if pointer.exists():
        bound=json.loads(pointer.read_text());payload=folder/bound['file']
        if hashlib.sha256(payload.read_bytes()).hexdigest()!=bound['sha256']:raise ValueError('Corrupt BMPS full search state')
        state=pickle.loads(payload.read_bytes())
        if state['identity']!=expected:raise ValueError('BMPS resume settings changed')
        rng=np.random.default_rng();rng.bit_generator.state=state['rng']
    else:
        if any(folder.iterdir()):raise ValueError('Partial BMPS output without authenticated full state')
        weights,rng=candidates(config,normalizer,cost,sigma)
        state=dict(identity=expected,weights=weights,totals=np.zeros(config.candidates),squares=np.zeros(config.candidates),
            counts=np.zeros(config.candidates,np.int64),initial_cursor=0,round=0,rng=rng.bit_generator.state)
    def save():
        state['rng']=rng.bit_generator.state
        old=json.loads(pointer.read_text())['file'] if pointer.exists() else None
        name='state_b.pkl' if old=='state_a.pkl' else 'state_a.pkl';path=folder/name;temporary=path.with_suffix('.tmp')
        temporary.write_bytes(pickle.dumps(state,protocol=5));temporary.replace(path)
        bound=dict(file=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        temporary=pointer.with_suffix('.tmp');temporary.write_text(json.dumps(bound));temporary.replace(pointer)
        progress=dict(initial_candidates=state['initial_cursor'],registered_candidates=config.candidates,
            UCB_round=state['round'],registered_UCB_rounds=config.rounds,credited_episodes=int(state['counts'].sum()),
            objective=f'normalized terminal reward minus {cost:g} times ALL observations through T30',sampling_cost=cost,source_commit=SOURCE_COMMIT)
        p=folder/'progress.json';tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(progress,indent=2));tmp.replace(p)
    kernel=compiled_rollout(normalizer,sigma,cost)
    def evaluate(indices,n_rollouts):
        for start in range(0,len(indices),config.candidate_batch):
            real=np.asarray(indices[start:start+config.candidate_batch]);padded=np.pad(real,(0,config.candidate_batch-len(real)),mode='edge')
            weights=np.repeat(state['weights'][padded],n_rollouts,axis=0)
            values=np.asarray(kernel(weights,jax.random.PRNGKey(int(rng.integers(0,2**32))))[0]).reshape(config.candidate_batch,n_rollouts)[:len(real)]
            state['totals'][real]+=values.sum(-1);state['squares'][real]+=(values**2).sum(-1);state['counts'][real]+=n_rollouts
    save()
    while state['initial_cursor']<config.candidates:
        start=state['initial_cursor'];end=min(start+config.candidate_batch,config.candidates)
        evaluate(np.arange(start,end),config.initial_rollouts);state['initial_cursor']=end;save()
        if end%max(config.candidate_batch,512)==0:print(f'BMPS initial candidates {end}/{config.candidates}',flush=True)
        if time.monotonic()-started>config.worker_seconds:raise TimeoutError('BMPS search paused with full state; resume --retry-incomplete')
    stop=config.rounds if max_round is None else min(config.rounds,max_round)
    for iteration in range(state['round'],stop):
        means,se=moments(state);upper=means+config.ucb_scale*se
        top=np.argsort(-upper,kind='stable')[:config.top_policies]
        evaluate(top,config.rollouts_per_pull);state['round']=iteration+1
        if state['round']%10==0 or state['round']==stop:save()
        if state['round']%100==0:print(f'BMPS UCB round {state["round"]}/{config.rounds}; best mean utility={moments(state)[0].max():.6f}',flush=True)
        if time.monotonic()-started>config.worker_seconds:save();raise TimeoutError('BMPS search paused with full state; resume --retry-incomplete')
    save();means,se=moments(state);selected=np.argsort(-means,kind='stable')[:config.top_policies]
    result=dict(completed=state['round']==config.rounds,round=state['round'],initial_candidates=state['initial_cursor'],
        weights=state['weights'][selected],selected_indices=selected,means=means[selected],standard_errors=se[selected],
        episodes=int(state['counts'].sum()),source_commit=SOURCE_COMMIT,selection='top-80 search means; uniform episode-level frozen ensemble; no replay validation/test used')
    if result['completed']:
        np.savez_compressed(folder/'ensemble.npz',weights=result['weights'],indices=selected,means=result['means'],standard_errors=result['standard_errors'])
    return result


def preflight_checks(normalizer,cost=.01,sigma=8.):
    """Independent feature values and representative full-episode CPU timing."""
    rng=np.random.default_rng(218701001);counts=rng.multinomial(12,[1/3]*3,size=32)
    sums=counts*rng.choice(REWARDS,(32,3))+sigma*np.sqrt(counts)*rng.normal(size=(32,3))
    reference=features_numpy(counts,sums,normalizer,sigma);one,item,full,_=compiled_features(normalizer,sigma)(counts,sums)
    error=max(float(np.max(np.abs(np.asarray(v)-reference[k]))) for k,v in (('myopic',one),('item',item),('full',full)))
    inequalities=bool(np.all(np.asarray(one)<=np.asarray(item)+1e-11) and np.all(np.asarray(item)<=np.asarray(full)[:,None]+1e-11))
    # Benchmark the actual search batch shapes, not a three-epoch learner.
    import jax
    config=SearchConfig();weights,_=candidates(config,normalizer,cost,sigma)
    kernel=compiled_rollout(normalizer,sigma,cost);profiles=[]
    for rollouts in (10,100):
        w=np.repeat(weights[:64],rollouts,0);key=jax.random.PRNGKey(19+rollouts);start=time.monotonic()
        values=kernel(w,key)[0];values.block_until_ready();compilation=time.monotonic()-start
        start=time.monotonic();values=kernel(w,key)[0];values.block_until_ready()
        profiles.append(dict(candidates=64,rollouts_per_candidate=rollouts,full_T=30,compile_and_first_seconds=compilation,warm_seconds=time.monotonic()-start))
    estimate=125*profiles[1]['warm_seconds']+10000*profiles[0]['warm_seconds']
    return dict(status='passed' if error<1e-9 and inequalities else 'blocked',method='BMPS full-episode UCB, exact discrete VOI features',
        maximum_feature_error=error,myopic_le_item_le_full=inequalities,profiles=profiles,sampling_cost=cost,sigma=sigma,
        estimated_search_kernel_seconds_excluding_IO_and_host_overhead=estimate,
        settings=asdict(config),source_commit=SOURCE_COMMIT,
        scope='Feature and execution checks; does not certify global Bayesian optimality')
