"""Read-only interventions, posteriors and held-out memory semantics."""
import numpy as np
from scipy.special import softmax
from model_jax.fsc_disjoint import action_table


def bank(t,n,seeds):
    required=('world','noise','action','memory','intervention')
    if len(set(seeds[k] for k in required))!=len(required):raise ValueError('Independent RNG streams required')
    return dict(worlds=np.random.default_rng(seeds['world']).choice(np.asarray(t.rewards),(n,3)),
        noise=np.random.default_rng(seeds['noise']).normal(size=(n,3,t.T+1)),
        action=np.random.default_rng(seeds['action']).random((n,t.T+1)),
        memory=np.random.default_rng(seeds['memory']).random((n,t.T+1)),
        intervention=np.random.default_rng(seeds['intervention']).random((n,t.T+1)))


def posterior(counts,sums,rewards,sigma):
    rewards=np.asarray(rewards);logits=(sums[...,None]*rewards-.5*counts[...,None]*rewards**2)/sigma**2
    p=softmax(logits,-1);mean=p@rewards;variance=p@(rewards**2)-mean**2
    cdf=np.cumsum(p,-1)-p;best=np.zeros_like(mean)
    for i in range(3):
        j,k=[v for v in range(3) if v!=i]
        best[...,i]=np.sum(p[...,i,:]*(cdf[...,j,:]*cdf[...,k,:]+.5*(p[...,j,:]*cdf[...,k,:]+p[...,k,:]*cdf[...,j,:])+p[...,j,:]*p[...,k,:]/3),-1)
    return dict(prob=p,mean=mean,variance=variance,p_best=best)


def stats(x):
    x=np.asarray(x,float)
    if not len(x):return dict(n=0,mean=None,SE=None,CI95=None)
    if not np.isfinite(x).all():raise ValueError('Nonfinite diagnostic outcomes')
    mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else 0.
    return dict(n=len(x),mean=mean,SE=se,CI95=[mean-1.96*se,mean+1.96*se])


def draw(prob,u):
    cdf=np.cumsum(prob,-1);cdf[:,-1]=1.;return (u[:,None]>=cdf).sum(-1)


def rollout(t,c,data,treatment='original',trigger=1,persistent=False,record=False):
    if c.clip:raise ValueError('This pilot registers the existing unclipped observation interface only')
    valid=('original','uniform_all','uniform_unseen','uniform_seen','prefix_coverage','prefix_original','prefix_uniform')
    if treatment not in valid:raise ValueError('Unknown diagnostic intervention')
    c.validate(t);worlds=data['worlds'];n=len(worlds);pay=t.payoffs(worlds)
    state=np.zeros(n,int);alive=np.ones(n,bool);counts=np.zeros((n,3),int);sums=np.zeros((n,3))
    previous=np.full(n,-1,int);eligible=np.zeros(n,bool);overridden=np.zeros(n,bool);fallback=np.zeros(n,bool)
    terminal_m=np.zeros(n,int);depths=np.zeros(n,int);choice=np.zeros(n,int);actual=np.zeros(n);expected=np.zeros(n)
    terminal_posterior=np.zeros((n,3));terminal_prob=np.zeros((n,3));first_arm=np.full(n,-1,int)
    stages=[];traces=[]
    for depth in range(t.T+1):
        ids=np.flatnonzero(alive)
        if not len(ids):break
        probs=action_table(t,c,depth)[state[ids]]
        selected=draw(probs,data['action'][ids,depth]);original=selected.copy()
        if treatment.startswith('prefix_') and depth<3:
            if depth==0:first_arm[ids]=selected
            else:
                eligible[ids]=True;overridden[ids]=True
                if treatment=='prefix_coverage':
                    mask=counts[ids]==0;selected=draw(mask/mask.sum(-1,keepdims=True),data['intervention'][ids,depth])
                elif treatment=='prefix_uniform':selected=np.minimum((3*data['intervention'][ids,depth]).astype(int),2)
                else:
                    p=probs[:,:3];mass=p.sum(-1,keepdims=True)
                    fallback[ids[mass[:,0]==0]]=True
                    p=np.divide(p,mass,out=np.full_like(p,1/3),where=mass>0)
                    selected=draw(p,data['intervention'][ids,depth])
        elif treatment!='original' and depth<t.T and ((depth>=trigger) if persistent else depth==trigger):
            candidates=(selected<3)&(~overridden[ids] if not persistent else True)
            eligible[ids[candidates]]=True;which=np.flatnonzero(candidates)
            if len(which):
                seen=counts[ids[which]]>0
                mask=np.ones_like(seen) if treatment=='uniform_all' else ~seen if treatment=='uniform_unseen' else seen
                allowed=mask.sum(-1);good=allowed>0;fallback[ids[which[~good]]]=True
                if good.any():
                    part=which[good];p=mask[good]/allowed[good,None]
                    selected[part]=draw(p,data['intervention'][ids[part],depth]);overridden[ids[part]]=True
        if record and depth>0:
            post=posterior(counts[ids],sums[ids],t.rewards,t.sigma);means=post['mean'];ranks=np.argsort(np.argsort(means,axis=-1,kind='stable'),axis=-1,kind='stable')
            stages.append(dict(depth=depth,trial=ids.copy(),memory=state[ids].copy(),counts=counts[ids].copy(),
                previous=previous[ids].copy(),world=worlds[ids].copy(),mean=means,variance=post['variance'],p_best=post['p_best'],
                best=np.argmax(means,-1),gap=np.sort(means,-1)[:,-1]-np.sort(means,-1)[:,-2],
                relative=means[:,[0,0,1]]-means[:,[1,2,2]],ranks=ranks,coverage=(counts[ids]>0)@np.array([1,2,4]),stop=(selected>=3).astype(int)))
        stop=selected>=3;done=ids[stop]
        if len(done):
            terminal_m[done]=state[done];depths[done]=depth;choice[done]=selected[stop]-3
            tp=probs[stop,3:];tp=tp/tp.sum(-1,keepdims=True)
            terminal_prob[done]=tp;expected[done]=np.sum(tp*pay[done],-1);actual[done]=pay[done,choice[done]]
            terminal_posterior[done]=posterior(counts[done],sums[done],t.rewards,t.sigma)['mean']/t.reward_norm
            if record:
                keep=done%max(1,int(np.ceil(n/256)))==0
                for idx in done[keep]:traces.append(dict(trial=int(idx),depth=depth,memory=int(state[idx]),
                    action='stop',choice=int(choice[idx]),deadline=depth==t.T,counts=counts[idx].tolist(),
                    true_rewards=worlds[idx].tolist(),posterior_mean=terminal_posterior[idx].tolist()))
        alive[done]=False;observed=ids[~stop];arms=selected[~stop]
        if len(observed):
            if depth==t.T:raise ValueError('Sampling at forced deadline')
            signal=worlds[observed,arms]+t.sigma*data['noise'][observed,arms,counts[observed,arms]]
            prob=c.query_selected(state[observed],arms,signal);nxt=draw(prob,data['memory'][observed,depth])
            if record:
                # Deterministic, outcome-independent subsample of complete traces.
                keep=observed%max(1,int(np.ceil(n/256)))==0
                for j in np.flatnonzero(keep):
                    idx=observed[j];traces.append(dict(trial=int(idx),depth=depth,previous_label=int(state[idx]),
                        arm=int(arms[j]),observation=float(signal[j]),next_label=int(nxt[j]),
                        original_action=int(original[np.flatnonzero(ids==idx)[0]]),counts_before=counts[idx].tolist(),
                        true_rewards=worlds[idx].tolist(),posterior_mean_before=posterior(counts[idx:idx+1],sums[idx:idx+1],t.rewards,t.sigma)['mean'][0].tolist()))
            state[observed]=nxt;counts[observed,arms]+=1;sums[observed,arms]+=signal;previous[observed]=arms
    if alive.any() or not np.array_equal(counts.sum(-1),depths) or np.any(depths<1):raise ValueError('Termination or sample accounting failure')
    unique=(counts>0).sum(-1);terminal=dict(memory=terminal_m,deadline=depths==t.T,posterior=terminal_posterior,
        probabilities=terminal_prob,true_pay=pay,expected=expected,trial=np.arange(n))
    metrics=dict(raw_reward=actual*t.reward_norm,reward=actual,expected_reward=expected,N=depths,
        cost=t.opportunity*depths,J=actual-t.opportunity*depths,expected_J=expected-t.opportunity*depths,
        coverage=unique,revisits=depths-unique,revisit_fraction=(depths-unique)/depths,deadline=(depths==t.T).astype(float),
        correct=(pay[np.arange(n),choice]==pay.max(-1)).astype(float))
    for i in range(3):metrics[f'arm_{i}_count']=counts[:,i]
    summary={k:stats(v) for k,v in metrics.items()}
    summary.update(eligibility=float(eligible.mean()),fallback=float(fallback.mean()),
        coverage_distribution=np.bincount(unique,minlength=4).tolist(),stop_distribution=np.bincount(depths,minlength=t.T+1).tolist())
    return dict(metrics=metrics,summary=summary,eligible=eligible,terminal=terminal,stages=stages,traces=traces)


def paired_effect(before,after,conditional=False):
    # Single-trigger eligibility is shared before the override. Persistent
    # eligibility is descriptive and must not define the primary estimand.
    mask=after['eligible'] if conditional else np.ones(len(after['eligible']),bool)
    return {k:stats(after['metrics'][k][mask]-v[mask]) for k,v in before['metrics'].items()}


def terminal_decomposition(fit,test,K):
    a=fit['terminal'];b=test['terminal'];decisions=np.zeros(len(b['memory']),int)
    for deadline in (False,True):
        for m in range(K):
            train=(a['memory']==m)&(a['deadline']==deadline);held=(b['memory']==m)&(b['deadline']==deadline)
            if train.any():choice=int(a['posterior'][train].mean(0).argmax())
            else:choice=int(b['probabilities'][held].mean(0).argmax()) if held.any() else 0
            decisions[held]=choice
    history=b['posterior'].max(-1);actual=np.sum(b['posterior']*b['probabilities'],-1)
    memory=b['posterior'][np.arange(len(decisions)),decisions]
    def decompose(mask):
        return dict(R_history=stats(history[mask]),R_actual=stats(actual[mask]),R_memory=stats(memory[mask]),
            readout_gap=stats((memory-actual)[mask]),history_vs_memory_gap=stats((history-memory)[mask]),
            total_terminal_information_gap=stats((history-actual)[mask]),
            realized_actual_check=stats((b['expected']-actual)[mask]))
    np.testing.assert_allclose((memory-actual)+(history-memory),history-actual,atol=1e-14)
    return dict(all=decompose(np.ones(len(history),bool)),early=decompose(~b['deadline']),deadline=decompose(b['deadline']),
        scope='Separate diagnostic fit/evaluation banks; finite-sample gaps retained without clipping; fixed stop histories; no training targets')


def stage_semantics(fit,test,K):
    rows=[];fit_by={s['depth']:s for s in fit['stages']}
    for b in test['stages']:
        a=fit_by.get(b['depth'])
        if a is None:continue
        counts=np.bincount(b['memory'],minlength=K);p=counts/counts.sum();positive=p[p>0]
        occupancy=dict(counts=counts.tolist(),literal_visited=int((counts>0).sum()),above_1e_3=int((p>1e-3).sum()),
            above_1e_2=int((p>1e-2).sum()),entropy_nats=float(-(positive*np.log(positive)).sum()),
            effective_K=float(np.exp(-(positive*np.log(positive)).sum())),alive=len(b['trial']))
        targets={key:(a[key],b[key]) for key in ('best','coverage','previous','stop')}
        for i in range(3):targets[f'rank_arm{i}']=(a['ranks'][:,i],b['ranks'][:,i])
        categorical={}
        for key,(x,y) in targets.items():
            labels=np.unique(x);global_choice=labels[np.argmax([(x==v).sum() for v in labels])]
            pred=np.full(len(y),global_choice)
            for m in range(K):
                values=x[a['memory']==m]
                if len(values):u,n=np.unique(values,return_counts=True);pred[b['memory']==m]=u[n.argmax()]
            categorical[key]=dict(accuracy=stats(pred==y),chance_accuracy=stats(global_choice==y),
                paired_accuracy_gain=stats((pred==y).astype(float)-(global_choice==y)))
            classes=np.unique(np.r_[x,y]);categorical[key].update(class_labels=classes.tolist(),
                fit_joint_counts=[[int(np.sum((a['memory']==m)&(x==label))) for label in classes] for m in range(K)],
                heldout_joint_counts=[[int(np.sum((b['memory']==m)&(y==label))) for label in classes] for m in range(K)])
        continuous={}
        for key in ('world','mean','variance','p_best','relative','counts','gap'):
            x=a[key];y=b[key];x=x[:,None] if x.ndim==1 else x;y=y[:,None] if y.ndim==1 else y
            baseline=x.mean(0);pred=np.broadcast_to(baseline,y.shape).copy()
            for m in range(K):
                if (a['memory']==m).any():pred[b['memory']==m]=x[a['memory']==m].mean(0)
            loss=((pred-y)**2).mean(-1);null=((baseline-y)**2).mean(-1)
            continuous[key]=dict(MSE=stats(loss),baseline_MSE=stats(null),MSE_improvement=stats(null-loss),
                relative_MSE_reduction=float(1-loss.mean()/null.mean()) if null.mean()>0 else None,
                MSE_per_output=((pred-y)**2).mean(0).tolist(),baseline_MSE_per_output=((baseline-y)**2).mean(0).tolist(),
                fit_mean_by_memory=[x[a['memory']==m].mean(0).tolist() if (a['memory']==m).any() else None for m in range(K)],
                heldout_mean_by_memory=[y[b['memory']==m].mean(0).tolist() if (b['memory']==m).any() else None for m in range(K)])
        rows.append(dict(stage=b['depth'],occupancy=occupancy,categorical=categorical,continuous=continuous))
    terminal=[]
    for deadline in (False,True):
        m=test['terminal']['memory'][test['terminal']['deadline']==deadline];count=np.bincount(m,minlength=K)
        terminal.append(dict(deadline=deadline,counts=count.tolist(),literal_visited=int((count>0).sum())))
    return dict(stages=rows,terminal_occupancy=terminal,decoder='Saturated state-to-target lookup; fit on a separate bank; stage-conditioned baselines; no across-fit label alignment')
