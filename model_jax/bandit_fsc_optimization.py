"""Local finite-horizon BPI-inspired LPs plus exact-objective JAX refinement.

The all-stage backups below imply a finite-horizon monotonicity induction when
tau is held fixed. This is our finite-horizon construction, not the discounted
infinite-horizon theorem of Poupart & Boutilier (2003). Weighted backups and
joint pi/q/tau gradient refinement are explicitly extensions.
"""
from __future__ import annotations
from functools import lru_cache
import time
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
from model_jax.bandit_fsc import Controller,backward,evaluate,action_table


@lru_cache(None)
def marginal_equalities(K,B):
    n=4+2*B*K;eq=np.zeros((1+2*B,n));eq[0,:4]=1
    eq[1+np.repeat(np.arange(2*B),K),4+np.arange(2*B*K)]=1
    eq[1+np.arange(2*B),np.repeat(np.arange(2),B)]=-1
    rhs=np.zeros(len(eq));rhs[0]=1
    eq.setflags(write=False);rhs.setflags(write=False)
    return eq,rhs


def node_program(task,controller,node,V=None,rho=None,variant='weighted',floor=1e-6,tolerance=1e-9):
    if variant not in ('weighted','uniform'):raise ValueError('LP variants: uniform or weighted')
    if node not in range(controller.K) or floor<0 or tolerance<0:raise ValueError('Invalid LP configuration')
    if task.T==0:return None
    if V is None or rho is None:
        result=evaluate(task,controller);V=result['V'];rho=result['rho']
    K,B=controller.K,task.B;n=4+2*B*K
    C=np.zeros((task.T,task.S,n));C[:,:,:2]=-task.opportunity;C[:,:,2:4]=task.states[None,:,:]
    C[:,:,4:]=np.einsum('sib,tsn->tsibn',task.likelihood,V[1:],optimize=True).reshape(task.T,task.S,-1)
    constant=np.zeros((task.T,task.S));eq,rhs=marginal_equalities(K,B);eq=eq.copy();rhs=rhs.copy()
    if task.mandatory_first_sample and node==0:
        mass=controller.pi[node,:2].sum();extra=np.zeros(n);extra[:2]=1;eq=np.vstack((eq,extra));rhs=np.r_[rhs,mass]
        if mass>0:
            C[0,:,2:4]=0;C[0]/=mass
        else:
            # Initial mandatory action fallback is independent of u; q remains
            # unchanged for both zero-mass sample actions. Preserve it exactly.
            C[0]=0;constant[0]=V[0,:,node]
    old=np.r_[controller.pi[node],(controller.pi[node,:2,None,None]*controller.q[node]).ravel()]
    np.testing.assert_allclose(eq@old,rhs,atol=1e-12,rtol=0)
    np.testing.assert_allclose(np.einsum('tsv,v->ts',C,old)+constant,V[:-1,:,node],atol=1e-11,rtol=0)
    base=V[:-1,:,node]-constant;weights=rho[:-1,:,node]+floor/(task.T*task.S)
    weights/=weights.sum() if weights.sum()>0 else 1
    coeff=C.reshape(-1,n);target=base.ravel()
    objective=-(weights[...,None]*C).sum((0,1))
    if variant=='uniform':
        objective=np.r_[np.zeros(n),-1.];eq=np.pad(eq,((0,0),(0,1)))
        Aub=np.column_stack((-coeff,np.ones(len(coeff))));bub=-target
    else:Aub=-coeff;bub=-target+tolerance
    return dict(c=objective,A_eq=eq,b_eq=rhs,A_ub=Aub,b_ub=bub,bounds=[(0,None)]*len(objective),
        old_variables=np.r_[old,0.] if variant=='uniform' else old,coefficients=C,constant=constant,old_values=V[:-1,:,node])


def recover_node(controller,node,variables,zero_tol=1e-12,feasibility_tol=1e-8):
    K,B=controller.K,controller.q.shape[2];v=np.asarray(variables[:4+2*B*K],float)
    if not np.isfinite(v).all() or v.min()<-feasibility_tol:raise ValueError('Infeasible LP probabilities')
    u=np.maximum(v[:4],0);u/=u.sum();x=np.maximum(v[4:].reshape(2,B,K),0)
    if np.max(np.abs(x.sum(-1)-u[:2,None]))>feasibility_tol:raise ValueError('LP marginal mismatch')
    q=controller.q.copy();pi=controller.pi.copy();pi[node]=u
    for arm in range(2):
        if u[arm]>zero_tol:
            den=x[arm].sum(-1,keepdims=True)
            if (den<=0).any():raise ValueError('Positive sample probability with empty transition')
            q[node,arm]=x[arm]/den
    return Controller(pi,q,controller.tau)


def lp_node(task,controller,node,variant='weighted',floor=1e-6,tolerance=1e-9):
    from scipy.optimize import linprog,OptimizeWarning
    start=time.perf_counter();old=evaluate(task,controller)
    program=node_program(task,controller,node,old['V'],old['rho'],variant,floor,tolerance)
    setup=time.perf_counter()-start
    record=dict(phase='LP',node=node,lp_variant=variant,J_before=old['J'],J=old['J'],accepted=False,
        setup_seconds=setup,solve_seconds=0.,status='deadline_only' if program is None else 'not_solved')
    if program is None:return controller,record
    solver={k:program[k] for k in ('c','A_eq','b_eq','A_ub','b_ub','bounds')}
    start=time.perf_counter()
    with warnings.catch_warnings():
        # SciPy forwards this HiGHS option; prevent oversubscribing a1-CPU job.
        warnings.filterwarnings('ignore',message='Unrecognized options detected.*threads',category=OptimizeWarning)
        result=linprog(**solver,method='highs',options=dict(threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
    record.update(solve_seconds=time.perf_counter()-start,solver_status=int(result.status),status=str(result.message))
    if not result.success:return controller,record
    try:
        candidate=recover_node(controller,node,result.x);new=evaluate(task,candidate)
        # Independent actual-policy backup after numerical simplex repair.
        pi=action_table(task,candidate,0 if task.mandatory_first_sample else 1)[node]
        # Reconstruct every stage using the original continuation values.
        kernel=np.einsum('sib,ibn->sin',task.likelihood,candidate.q[node],optimize=True)
        future=np.einsum('sin,tsn->tsi',kernel,old['V'][1:],optimize=True)
        policies=np.broadcast_to(candidate.pi[node],(task.T,4)).copy()
        if task.mandatory_first_sample:policies[0]=pi
        backup=np.einsum('tj,sj->ts',policies[:,2:],task.states)+np.einsum('ti,tsi->ts',policies[:,:2],future-task.opportunity)
        minimum=float((backup-old['V'][:-1,:,node]).min())
        record.update(candidate_J=new['J'],minimum_stagewise_gain=minimum,
            uniform_slack=float(result.x[-1]) if variant=='uniform' else None,
            equality_error=float(np.max(np.abs(program['A_eq']@result.x-program['b_eq']))))
        if minimum < -max(1e-8,5*tolerance):record['status']='rejected_stagewise_dominance';return controller,record
        if new['J']<old['J']:
            record['status']='rejected_objective_decrease' if new['J']<old['J']-tolerance else 'numerical_tie_original_retained'
            return controller,record
        record.update(J=new['J'],accepted=True,status='accepted_exactly_rechecked')
        return candidate,record
    except ValueError as error:
        record['status']='invalid_candidate: '+str(error);return controller,record


def lp_sweeps(task,controller,sweeps=20,variant='weighted',floor=1e-6,tolerance=1e-9):
    history=[];current=controller
    for sweep in range(sweeps):
        before=evaluate(task,current)['J']
        for node in range(current.K):
            current,row=lp_node(task,current,node,variant,floor,tolerance);history.append(dict(sweep=sweep,**row))
        if evaluate(task,current)['J']<=before+tolerance:break
    return current,history


def logits_from_controller(controller,floor=1e-5):
    if floor<=0:raise ValueError('Positive logit smoothing floor required')
    return tuple(np.log(np.maximum(p,floor)) for p in (controller.pi,controller.q,controller.tau))


def controller_from_logits(logits):
    from scipy.special import softmax
    return Controller(*(softmax(np.asarray(x,dtype=np.float64),axis=-1) for x in logits))


@lru_cache(maxsize=64)
def _compiled_functions(rewards,prior1,prior2,T,K,mandatory,learning_rate):
    """Standalone FSC jobs enable float64; existing VQ training is unaffected."""
    from model_jax.bandit_fsc import Task
    task=Task(rewards,prior1,prior2,T,0.,mandatory)
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    states=jnp.asarray(task.states);prior=jnp.asarray(task.prior);L=jnp.asarray(task.likelihood)
    def loss(logits,cost):
        pi,q,tau=[jax.nn.softmax(x,axis=-1) for x in logits]
        kernels=jnp.einsum('sib,mibn->simn',L,q)
        V=states@tau.T
        for t in range(task.T-1,-1,-1):
            policy=pi
            if task.mandatory_first_sample and t==0:
                policy=pi.at[0].set(jnp.concatenate((jax.nn.softmax(logits[0][0,:2],axis=-1),jnp.zeros(2,jnp.float64))))
            future=jnp.einsum('simn,sn->sim',kernels,V)
            V=states@policy[:,2:].T+jnp.einsum('mi,sim->sm',policy[:,:2],future-cost)
        return -(prior@V[:,0])
    value_grad=jax.jit(jax.value_and_grad(loss))
    @jax.jit
    def update(logits,m,v,step,cost):
        value,g=jax.value_and_grad(loss)(logits,cost);n=step+1
        m=tuple(.9*a+.1*b for a,b in zip(m,g));v=tuple(.999*a+.001*b*b for a,b in zip(v,g))
        logits=tuple(x-learning_rate*(a/(1-.9**n))/(jnp.sqrt(b/(1-.999**n))+1e-8) for x,a,b in zip(logits,m,v))
        norm=jnp.sqrt(sum(jnp.sum(x*x) for x in g))
        return logits,m,v,n,value,norm
    return value_grad,update


def autodiff_functions(task,K,learning_rate=.03):
    import jax
    jax.config.update('jax_enable_x64',True)
    vg,step=_compiled_functions(tuple(task.rewards),tuple(task.priors[0]),tuple(task.priors[1]),task.T,K,task.mandatory_first_sample,float(learning_rate))
    cost=np.float64(task.opportunity)
    def value_grad(logits):return vg(logits,cost)
    def update(logits,m,v,n):return step(logits,m,v,n,cost)
    value_grad.compiled_core=vg;update.compiled_core=step
    return value_grad,update


def refine(task,controller,steps=2000,learning_rate=.03,check_every=25,patience=20,tolerance=1e-10,
           initial_logits=None,functions=None,checkpoint=None,resume_from=None):
    import jax
    import jax.numpy as jnp
    functions=autodiff_functions(task,controller.K,learning_rate) if functions is None else functions
    vg,update=functions;logits=tuple(jnp.asarray(x,dtype=jnp.float64) for x in
        (logits_from_controller(controller) if initial_logits is None else initial_logits))
    m=tuple(jnp.zeros_like(x) for x in logits);v=m;step=jnp.asarray(0)
    restored=None
    scope=dict(task=task.config(),K=controller.K,learning_rate=learning_rate,check_every=check_every,patience=patience)
    # JSON round-trip canonicalizes tuples consistently across processes.
    scope=json.loads(json.dumps(scope))
    if resume_from is not None:
        resume_from=Path(resume_from);meta=json.loads(resume_from.with_suffix('.json').read_text())
        if meta['sha256']!=hashlib.sha256(resume_from.read_bytes()).hexdigest() or meta['scope']!=scope:
            raise ValueError('Exact Adam checkpoint hash/configuration mismatch; no weight-only resume')
        with np.load(resume_from,allow_pickle=False) as saved:
            logits=tuple(jnp.asarray(saved[f'logits_{i}']) for i in range(3))
            m=tuple(jnp.asarray(saved[f'adam_m_{i}']) for i in range(3));v=tuple(jnp.asarray(saved[f'adam_v_{i}']) for i in range(3));step=jnp.asarray(saved['step'])
            restored=dict(best=Controller(saved['pi'],saved['q'],saved['tau']),best_J=float(saved['best_J']),
                best_logits=tuple(np.array(saved[f'best_logits_{i}']) for i in range(3)),stale=int(saved['stale']))
    start=time.perf_counter();initial,_=vg(logits);initial.block_until_ready()
    warm=update(logits,m,v,step);jax.block_until_ready(warm)
    compile_seconds=time.perf_counter()-start
    best=controller;best_J=evaluate(task,best)['J'];best_logits=logits_from_controller(best);history=[];stale=0;start=time.perf_counter()
    if restored is not None:
        best,best_J,best_logits,stale=(restored[k] for k in ('best','best_J','best_logits','stale'))
        if abs(evaluate(task,best)['J']-best_J)>1e-10:raise ValueError('Resume best-controller value mismatch')
    iteration_range=range(int(step),steps) if not (patience and stale>=patience) else ()
    if int(step)>steps:raise ValueError('Checkpoint exceeds requested optimizer budget')
    for index in iteration_range:
        logits,m,v,step,value,norm=update(logits,m,v,step)
        if (index+1)%check_every and index+1!=steps:continue
        candidate=controller_from_logits(logits)
        if task.mandatory_first_sample and candidate.pi[0,:2].sum()==0:raise ValueError('Optimizer lost positive initial sampling support; fallback is reference-only')
        verified=evaluate(task,candidate)['J']
        if not np.isfinite(float(value)) or not np.isfinite(float(norm)):raise ValueError('Nonfinite exact-objective gradient')
        if abs(-float(vg(logits)[0])-verified)>1e-10:raise ValueError('JAX/NumPy value mismatch')
        improvement=verified-best_J
        if improvement>0:best,best_J,best_logits=candidate,verified,tuple(np.asarray(x) for x in logits)
        stale=0 if improvement>tolerance else stale+1
        history.append(dict(phase='gradient',step=index+1,J=verified,best_J=best_J,gradient_norm=float(norm),
            compile_seconds=compile_seconds,steady_seconds=time.perf_counter()-start))
        if checkpoint is not None:
            save_refinement_state(checkpoint,logits,m,v,step,best,best_logits,best_J,stale,scope)
        if patience and stale>=patience:break
    return best,history,dict(compile_seconds=compile_seconds,steady_seconds=time.perf_counter()-start,optimizer_steps=int(step))


def save_refinement_state(path,logits,m,v,step,best,best_logits,best_J,stale,scope):
    from pathlib import Path
    arrays=dict(step=np.asarray(step),best_J=np.asarray(best_J),stale=np.asarray(stale),pi=best.pi,q=best.q,tau=best.tau)
    for label,tree in [('logits',logits),('adam_m',m),('adam_v',v),('best_logits',best_logits)]:
        arrays.update({f'{label}_{i}':np.asarray(x) for i,x in enumerate(tree)})
    path=Path(path);temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,**arrays)
    temporary.replace(path)
    meta=path.with_suffix('.json');tempmeta=meta.with_name(meta.name+'.tmp')
    tempmeta.write_text(json.dumps(dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),scope=scope,
        full_Adam_and_best_controller=True,step=int(step)),indent=2)+'\n');tempmeta.replace(meta)


def joint_perturb_refine(task,incumbent,seed,attempts,folder,steps=500,std=.5,learning_rate=.03,
                        check_every=25,patience=20,functions=None,resume=False):
    """Optional all-node/pi/q/tau perturbations; strict exact-incumbent acceptance."""
    folder=Path(folder);folder.mkdir(exist_ok=resume);history=[];records=[]
    for attempt in range(attempts):
        dest=folder/f'attempt{attempt}';dest.mkdir(exist_ok=resume)
        before=evaluate(task,incumbent)['J'];digest=lambda c:hashlib.sha256(b''.join(x.tobytes() for x in (c.pi,c.q,c.tau))).hexdigest()
        proof=dest/'complete.json'
        if resume and proof.exists():
            record=json.loads(proof.read_text())
            if record['input_arrays_sha256']!=digest(incumbent):raise ValueError('Joint-escape incumbent provenance differs')
            for p,h in record['files'].items():
                if hashlib.sha256(Path(p).read_bytes()).hexdigest()!=h:raise ValueError('Joint-escape checkpoint hash differs')
            incumbent=Controller.load(dest/'incumbent.npz');records.append(record['outcome']);continue
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),2027,attempt]))
        logits=tuple(x+rng.normal(0,std,x.shape) for x in logits_from_controller(incumbent))
        checkpoint=dest/'gradient_state.npz'
        candidate,rows,profile=refine(task,incumbent,steps=steps,learning_rate=learning_rate,initial_logits=logits,
            check_every=check_every,patience=patience,functions=functions,checkpoint=checkpoint,
            resume_from=checkpoint if resume and checkpoint.exists() else None)
        after=evaluate(task,candidate)['J'];accepted=after>before+1e-10
        input_hash=digest(incumbent)
        if accepted:incumbent=candidate
        incumbent.save(dest/'incumbent.npz')
        outcome=dict(attempt=attempt,seed_namespace=[int(seed),2027,attempt],J_before=before,candidate_J=after,
            J_after=evaluate(task,incumbent)['J'],accepted=accepted,perturbs_all_nodes=True,perturbs_pi_q_tau=True,K_preserved=incumbent.K,
            **profile)
        records.append(outcome);history.extend([dict(r,phase='joint_gradient',attempt=attempt) for r in rows])
        files={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file() and p.name!='complete.json'}
        proof.write_text(json.dumps(dict(input_arrays_sha256=input_hash,outcome=outcome,files=files),indent=2)+'\n')
    return incumbent,history,records
