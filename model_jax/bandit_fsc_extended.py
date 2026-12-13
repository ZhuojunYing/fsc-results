"""Opt-in eight-reward theory and stable tied-deadline FSC parameterization.

The original evaluator and independent-tau optimizer are deliberately unchanged.
"""
from functools import lru_cache
import numpy as np
from model_jax.bandit_fsc import Task,Controller,evaluate,bayesian_reference

EIGHT=(-4.,-3.,-2.,-1.,1.,2.,3.,4.)
COSTS=(.01,.03,.05,.1,.12,.13,.2,.3,.37,.38,.5,.74,.76,1.)
CAPACITIES=(1,2,3,4,6,8,12,16,24,32)


def softmax(x):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError('Finite logits required')
    y=np.exp(x-x.max(axis=-1,keepdims=True));return y/y.sum(axis=-1,keepdims=True)


def tied_controller(logits):
    """Two parameter arrays only; terminal softmax never divides tiny pi mass."""
    if len(logits)!=2:raise ValueError('Tied model has action and transition logits only')
    actions,transitions=logits
    return Controller(softmax(actions),softmax(transitions),softmax(np.asarray(actions)[:,2:]))


def tied_logits(controller,floor=1e-5):
    if floor<=0:raise ValueError('Positive initialization floor required')
    return tuple(np.log(np.maximum(x,floor)) for x in (controller.pi,controller.q))


def analytical_reference(task):
    """Independent closed form for symmetric iid noiseless priors, T>=2."""
    if task.T<2 or not task.mandatory_first_sample or not np.allclose(task.priors[0],task.priors[1]):
        raise ValueError('Symmetric iid mandatory-first T>=2 task required')
    r=np.asarray(task.rewards);p=task.priors[0];mean=p@r
    gain=np.maximum(r[:,None],r[None,:])@p-np.maximum(r,mean)
    continuation=gain>task.opportunity+1e-12
    reward=float(p@(np.maximum(r,mean)+gain*continuation));n=float(1+p@continuation)
    return dict(gains=gain,p_continue=continuation.astype(float),reward=reward,observations=n,J=reward-task.opportunity*n,
                expected_normalized_reward=reward/task.reward_norm,expected_revisits=0.)


def full_information_witness(task):
    """Feasible (B+1)^2-state policy, not a minimum-capacity certificate."""
    ref=bayesian_reference(task);hist=ref['histories'];B=task.B;H=len(hist)
    order=np.r_[H-1,np.arange(H-1)];inverse=np.argsort(order)
    pi=np.zeros((H,4));tau=np.zeros((H,2));q=np.zeros((H,2,B,H))
    for node,h in enumerate(order):
        a=int(ref['policy'][0 if node==0 else 1,h]);pi[node,a]=1
        means=np.array([task.rewards[v] if v<B else task.priors[i]@np.asarray(task.rewards) for i,v in enumerate(hist[h])])
        tau[node,np.argmax(means)]=1
        for arm in range(2):
            for obs in range(B):
                target=hist[h].copy();target[arm]=obs;idx=int(target@np.array([B+1,1]))
                q[node,arm,obs,inverse[idx]]=1
    return Controller(pi,q,tau)


def fixed_deadline_intervention(task,c,action_logits=None):
    """No fitting. Undefined zero terminal mass gives exact value bounds, not fallback."""
    terminal=c.pi[:,2:];mass=terminal.sum(-1);defined=mass>0
    tau=c.tau.copy();tau[defined]=terminal[defined]/mass[defined,None]
    if action_logits is not None:
        if not np.allclose(softmax(action_logits),c.pi,atol=1e-12,rtol=1e-10):
            raise ValueError('Saved logits do not reproduce the saved action policy')
        tau=softmax(np.asarray(action_logits)[:,2:]);defined[:]=True
    original=evaluate(task,c);rho=original['rho'][-1]
    # Terminal reward is linear in tau and deadline occupancy is independent of tau.
    contribution=rho.T@task.states;lo=tau.copy();hi=tau.copy()
    lo[~defined]=np.eye(2)[contribution[~defined].argmin(-1)]
    hi[~defined]=np.eye(2)[contribution[~defined].argmax(-1)]
    low=evaluate(task,Controller(c.pi,c.q,lo));high=evaluate(task,Controller(c.pi,c.q,hi))
    return dict(original_J=original['J'],tied_fixed_J_low=low['J'],tied_fixed_J_high=high['J'],
        undefined_terminal_rows=int((~defined).sum()),undefined_deadline_mass=float(rho[:,~defined].sum()),
        value_identified=bool(abs(high['J']-low['J'])<1e-12),optimized_tied_result=False,
        intervention='fixed pi/q; tied terminal preferences; undefined rows bounded exactly')


@lru_cache(maxsize=64)
def _tied_functions(rewards,p1,p2,T,K,mandatory,lr,freeze_q):
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    task=Task(rewards,p1,p2,T,0.,mandatory);states=jnp.asarray(task.states);prior=jnp.asarray(task.prior);L=jnp.asarray(task.likelihood)
    def loss(logits,cost):
        actions,transitions=logits;pi=jax.nn.softmax(actions,-1);q=jax.nn.softmax(transitions,-1)
        tau=jax.nn.softmax(actions[:,2:],-1);V=states@tau.T
        kernels=jnp.einsum('sib,mibn->simn',L,q)
        for t in range(T-1,-1,-1):
            policy=pi
            if mandatory and t==0:policy=pi.at[0].set(jnp.r_[jax.nn.softmax(actions[0,:2]),jnp.zeros(2)])
            future=jnp.einsum('simn,sn->sim',kernels,V)
            V=states@policy[:,2:].T+jnp.einsum('mi,sim->sm',policy[:,:2],future-cost)
        return -(prior@V[:,0])
    vg=jax.jit(jax.value_and_grad(loss))
    @jax.jit
    def update(logits,m,v,step,cost):
        val,g=jax.value_and_grad(loss)(logits,cost)
        if freeze_q:g=(g[0],jnp.zeros_like(g[1]))
        n=step+1;m=tuple(.9*a+.1*b for a,b in zip(m,g));v=tuple(.999*a+.001*b*b for a,b in zip(v,g))
        out=tuple(x-lr*(a/(1-.9**n))/(jnp.sqrt(b/(1-.999**n))+1e-8) for x,a,b in zip(logits,m,v))
        return out,m,v,n,val,jnp.sqrt(sum(jnp.sum(x*x) for x in g))
    return vg,update


def tied_functions(task,K,learning_rate=.03,freeze_q=False):
    vg,update=_tied_functions(tuple(task.rewards),tuple(task.priors[0]),tuple(task.priors[1]),task.T,K,task.mandatory_first_sample,float(learning_rate),freeze_q)
    return lambda x:vg(x,np.float64(task.opportunity)),lambda x,m,v,n:update(x,m,v,n,np.float64(task.opportunity))


def tied_refine(task,controller,steps=2000,learning_rate=.03,check_every=25,patience=20,
                initial_logits=None,functions=None,checkpoint=None,resume_from=None,freeze_q=False,incumbent_logits=None):
    """Exact-objective Adam, with full two-array optimizer-state resume."""
    import hashlib,json,time
    from pathlib import Path
    import jax
    import jax.numpy as jnp
    from model_jax.bandit_fsc_optimization import save_refinement_state
    vg,update=functions or tied_functions(task,controller.K,learning_rate,freeze_q)
    raw=tied_logits(controller) if initial_logits is None else initial_logits
    logits=tuple(jnp.asarray(x) for x in raw);m=tuple(jnp.zeros_like(x) for x in logits);v=m;step=jnp.asarray(0)
    best_logits=tuple(np.asarray(x) for x in (raw if incumbent_logits is None else incumbent_logits));best=tied_controller(best_logits);best_J=evaluate(task,best)['J'];stale=0
    scope=json.loads(json.dumps(dict(task=task.config(),K=controller.K,learning_rate=learning_rate,check_every=check_every,
        patience=patience,deadline_variant='tied',parameter_arrays=2,freeze_q=freeze_q)))
    if resume_from is not None:
        path=Path(resume_from);meta=json.loads(path.with_suffix('.json').read_text())
        if meta['scope']!=scope or meta['sha256']!=hashlib.sha256(path.read_bytes()).hexdigest():raise ValueError('Tied Adam checkpoint provenance mismatch')
        with np.load(path,allow_pickle=False) as f:
            logits=tuple(jnp.asarray(f[f'logits_{i}']) for i in range(2));m=tuple(jnp.asarray(f[f'adam_m_{i}']) for i in range(2));v=tuple(jnp.asarray(f[f'adam_v_{i}']) for i in range(2))
            step=jnp.asarray(f['step']);stale=int(f['stale']);best_logits=tuple(np.array(f[f'best_logits_{i}']) for i in range(2))
            best=Controller(f['pi'],f['q'],f['tau']);best_J=float(f['best_J'])
        realized=tied_controller(best_logits)
        for a,b in zip((realized.pi,realized.q,realized.tau),(best.pi,best.q,best.tau)):np.testing.assert_allclose(a,b,atol=1e-14)
        if abs(evaluate(task,best)['J']-best_J)>1e-10:raise ValueError('Tied incumbent value mismatch')
    if int(step)>steps:raise ValueError('Resume exceeds registered budget')
    start=time.perf_counter();jax.block_until_ready(vg(logits));jax.block_until_ready(update(logits,m,v,step));compile_seconds=time.perf_counter()-start
    start=time.perf_counter();history=[]
    for index in (range(int(step),steps) if not (patience and stale>=patience) else ()):
        logits,m,v,step,val,norm=update(logits,m,v,step)
        if (index+1)%check_every and index+1!=steps:continue
        candidate=tied_controller(logits);verified=evaluate(task,candidate)['J']
        if candidate.pi[0,:2].sum()==0 or not np.isfinite([float(val),float(norm)]).all():raise ValueError('Nonfinite gradient or lost initial sampling support')
        if abs(-float(vg(logits)[0])-verified)>1e-10:raise ValueError('Tied JAX/NumPy mismatch')
        improvement=verified-best_J;stale=0 if improvement>1e-10 else stale+1
        if improvement>0:best,best_J,best_logits=candidate,verified,tuple(np.asarray(x) for x in logits)
        history.append(dict(phase='gradient',step=index+1,J=verified,best_J=best_J,gradient_norm=float(norm)))
        if checkpoint is not None:save_refinement_state(checkpoint,logits,m,v,step,best,best_logits,best_J,stale,scope)
        if patience and stale>=patience:break
    return best,history,dict(compile_seconds=compile_seconds,steady_seconds=time.perf_counter()-start,optimizer_steps=int(step))


def tied_lp_sweeps(task,c,sweeps=20,variant='weighted'):
    """Conservative LP: improve q only. Shared action/deadline logits stay fixed."""
    import time,warnings
    from scipy.optimize import linprog,OptimizeWarning
    from model_jax.bandit_fsc_optimization import node_program,recover_node
    history=[]
    for sweep in range(sweeps):
        before=evaluate(task,c)['J']
        for node in range(c.K):
            start=time.perf_counter();old=evaluate(task,c);p=node_program(task,c,node,old['V'],old['rho'],variant)
            eq=np.zeros((4,len(p['c'])));eq[:,:4]=np.eye(4)
            solver={k:p[k] for k in ('c','A_eq','b_eq','A_ub','b_ub','bounds')}
            solver['A_eq']=np.vstack((solver['A_eq'],eq));solver['b_eq']=np.r_[solver['b_eq'],c.pi[node]]
            setup=time.perf_counter()-start;start=time.perf_counter()
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=OptimizeWarning)
                result=linprog(**solver,method='highs',options=dict(threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
            solve=time.perf_counter()-start;accepted=False;minimum=None
            if result.success:
                recovered=recover_node(c,node,result.x);candidate=Controller(c.pi,recovered.q,c.tau);new=evaluate(task,candidate)
                # Same fixed pi/tau, independently recomputed backward values certify no stage regresses.
                minimum=float((new['V']-old['V']).min())
                if minimum>=-1e-8 and new['J']>=old['J']:c=candidate;accepted=True
            history.append(dict(phase='LP',sweep=sweep,node=node,J=evaluate(task,c)['J'],accepted=accepted,
                status=str(result.message),minimum_stagewise_gain=minimum,setup_seconds=setup,solve_seconds=solve,
                lp_scope='transitions_only_shared_action_deadline_fixed'))
        if evaluate(task,c)['J']<=before+1e-9:break
    return c,history
