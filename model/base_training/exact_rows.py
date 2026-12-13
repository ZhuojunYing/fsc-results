"""Teacher-free K2 conditional row/block search. No policy files or benchmarks read."""
from functools import lru_cache
import hashlib
import itertools
import numpy as np
from model.base_training.bandit2 import Controller,backward,evaluate as native_evaluate,action_table
from model.base_training.initial_update import embedded,evaluate as independent_dp
from model.base_training.budget import task,pack,Budget,LimitReached

ROW_IDS=tuple(np.ndindex(2,2,8))
DEFAULTS=dict(evaluations=20000,seconds=600.,row_sweeps=6,row_orders=['fixed','random','impact'],sweep_tolerance=1e-10,
    polynomial_atol=1e-10,polynomial_rtol=1e-10,tie_tolerance=1e-12,block_proposals=24,block_starts=3,
    block_random_starts=4,block_iterations=35,block_evaluations=400,block_global_evaluations=0,uniform_fraction=.3,
    interaction_pairs=12,post_block_row_passes=1,adam_steps=2000,refinement_steps=300,learning_rate=.03,structural_fraction=.75,boundary_logit_floor=1e-5,
    plan_moves=128,plans_per_move=12,eta=.5,protection_steps=20,joint_steps=40,tabu_length=4,node_tabu_tenure=1,
    local_move_probability=.5,coupled_node_probability=.25,coupled_deadline_probability=.25,coordinates='native',s_min=1e-8)
METHODS=('direct_adam','row_exact','row_exact_adam','row_block2','row_block234','row_block2_adam','row_block234_adam',
    'conditional_plan_greedy','conditional_plan_tabu')


def with_rows(c,rows,x):
    rows=np.asarray(rows,dtype=int);x=np.asarray(x,dtype=np.float64)
    if rows.ndim!=1 or x.shape!=rows.shape or len(set(rows.tolist()))!=len(rows) or np.any(rows<0) or np.any(rows>=32) or not np.isfinite(x).all() or np.any(x<0) or np.any(x>1):raise ValueError('Distinct K2 row IDs and bounded Bernoulli probabilities required')
    q=c.q.copy().reshape(32,2);q[rows]=np.stack((1-x,x),-1)
    return Controller(c.pi,q.reshape(2,2,8,2),c.tau)


def stable_coordinates(c,floor):
    """Canonical boundary-capable inverse; unused sticks are arbitrary, not new policy."""
    s=float(c.pi[0,:2].sum())
    if not floor<=s<=1-floor:raise ValueError('Candidate outside declared stable interior node0 domain')
    a=float(c.pi[1,0]);tail=float(c.pi[1,2:].sum());remaining=1-a
    return np.r_[s,c.pi[0,0]/s,c.pi[0,2]/(1-s),a,c.pi[1,1]/remaining if remaining>0 else .5,
        c.pi[1,2]/tail if tail>0 else .5,c.q[...,0].ravel(),c.tau[:,0]]


@lru_cache(maxsize=1)
def functions():
    """Native probability loss with the ORIGINAL exact-zero uniform first fallback."""
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    t=task();states=jnp.asarray(t.states);prior=jnp.asarray(t.prior);likelihood=jnp.asarray(t.likelihood)
    def loss(x):
        pi=x[:8].reshape(2,4);q=x[8:72].reshape(2,2,8,2);tau=x[72:].reshape(2,2)
        kernel=jnp.einsum('sib,mibn->simn',likelihood,q);V=states@tau.T
        for depth in range(3,-1,-1):
            p=pi
            if depth==0:
                mass=pi[0,:2].sum();arms=jnp.where(mass>0,pi[0,:2]/jnp.where(mass>0,mass,1.),.5)
                p=pi.at[0].set(jnp.r_[arms,jnp.zeros(2)])
            V=states@p[:,2:].T+jnp.einsum('mi,sim->sm',p[:,:2],jnp.einsum('simn,sn->sim',kernel,V)-.05)
        return -(prior@V[:,0])
    def full(logits,reference,masks):
        arrays=[jnp.where(mask,ref,jax.nn.softmax(z,-1)) for z,ref,mask in zip(logits,reference,masks)]
        return loss(jnp.concatenate([x.ravel() for x in arrays]))
    def stable_full(logits,reference,mask,floor):
        from model.base_training.stable_node import functions as stable_functions
        z=jax.nn.sigmoid(logits);z=z.at[0].set(floor+(1-2*floor)*z[0]);z=jnp.where(mask,reference,z)
        return stable_functions()['value'](z,.05)
    return dict(value=jax.jit(loss),vg=jax.jit(jax.value_and_grad(loss)),full_vg=jax.jit(jax.value_and_grad(full)),
        stable_full_vg=jax.jit(jax.value_and_grad(stable_full)))


class Oracle:
    """Every executed objective/gradient/verification call is charged; hits are explicit."""
    def __init__(self,c,settings,budget,observer=None):
        self.t=task();self.settings=settings;self.budget=budget;self.observer=observer;self.cache={};self.verified={};self.cache_hits=0
        self.current=c;self.best=c;self.bestJ=-np.inf;self.best_phase='initial';self.details_cache={};self.phase='initial';self.events=[]
        self.confirm(c);self.consider(c,self.verified[pack(c).tobytes()]['J'])
    def _charge(self,gradient=False):
        self.budget.check();self.budget.values+=1;self.budget.gradients+=int(gradient)
    def _native(self,c):
        if self.settings['coordinates']=='stable':
            from model.base_training.stable_node import evaluate
            return evaluate(stable_coordinates(c,self.settings['s_min']))['J']
        return backward(self.t,c)[0]
    def score(self,c,phase=None):
        if phase is not None:self.phase=phase
        key=pack(c).tobytes()
        if key in self.cache:self.cache_hits+=1;return self.cache[key]
        self._charge();J=float(self._native(c))
        if not np.isfinite(J):raise ValueError('Nonfinite exact objective')
        self.cache[key]=J;self.budget.record(self.phase,J,best_verified_J=self.bestJ,kind='value',candidate_sha256=hashlib.sha256(key).hexdigest(),verification_complete=False)
        event=self.budget.history[-1];self.consider(c,J);event.update(best_verified_J=self.bestJ,objective_evaluations=self.budget.values,seconds=self.budget.elapsed,verification_complete=key in self.verified)
        return J
    def components(self,c):
        key=pack(c).tobytes()
        if key not in self.details_cache:
            self._charge();flow=native_evaluate(self.t,c);self.details_cache[key]={k:flow[k] for k in ('J','reward','observations')}
            self.cache[key]=float(flow['J']);self.budget.record(self.phase,flow['J'],best_verified_J=self.bestJ,kind='native_components',verification_complete=False)
            event=self.budget.history[-1];self.consider(c,float(flow['J']));event.update(best_verified_J=self.bestJ,objective_evaluations=self.budget.values,seconds=self.budget.elapsed,verification_complete=key in self.verified)
        return np.array([self.details_cache[key][k] for k in ('J','reward','observations')])
    def confirm(self,c,J=None):
        key=pack(c).tobytes()
        if key in self.verified:
            result=self.verified[key]
        else:
            self._charge();a=native_evaluate(self.t,c)
            self._charge();b=independent_dp(self.t,embedded(c))
            errors={k:float(np.max(np.abs(np.asarray(a[k])-b[k]))) for k in ('J','reward','observations','expected_revisits','rho','stop_time_distribution','terminal_choice_probabilities')}
            errors['V_future_contexts']=float(np.max(np.abs(a['V'][1:]-b['V'][1:])))
            errors['V_initial_reachable_node0']=float(np.max(np.abs(a['V'][0,:,0]-b['V'][0,:,0])))
            # The adapter broadcasts q_initial at depth0. Its hypothetical initial node1 is unreachable and not the native ordinary-node1 interface.
            if max(errors.values())>1e-9:raise ValueError('Independent float64 accepted-controller verification failed')
            if self.settings['coordinates']=='stable':
                from model.base_training.stable_node import evaluate
                self._charge();v=evaluate(stable_coordinates(c,self.settings['s_min']))
                if abs(v['J']-a['J'])>1e-9:raise ValueError('Stable/physical policy disagreement')
            result={k:float(a[k]) for k in ('J','reward','observations','expected_revisits')};result.update(deadline_probability=float(a['stop_time_distribution'][-1]),verification_error=max(errors.values()))
            self.verified[key]=result;self.cache[key]=result['J']
        if J is not None and abs(result['J']-J)>1e-9:raise ValueError('Candidate objective differs from independent exact propagation')
        return result
    def consider(self,c,J):
        if J>self.bestJ:
            result=self.confirm(c,J);self.best=c;self.bestJ=result['J'];self.best_phase=self.phase
    def flow(self,c):
        self._charge();flow=independent_dp(self.t,embedded(c));self.budget.record('occupancy',flow['J'],best_verified_J=self.bestJ,kind='occupancy')
        return flow
    def gradient(self,c):
        self._charge(True);value,g=functions()['vg'](pack(c));J=-float(value);g=-np.asarray(g)
        if not np.isfinite(J) or not np.isfinite(g).all():raise ValueError('Nonfinite exact JAX gradient')
        key=pack(c).tobytes()
        if key in self.cache and abs(self.cache[key]-J)>1e-9:raise ValueError('NumPy/JAX objective mismatch')
        self.cache[key]=J;self.budget.record(self.phase,J,best_verified_J=self.bestJ,kind='value_and_gradient',verification_complete=False)
        event=self.budget.history[-1];self.consider(c,J);event.update(best_verified_J=self.bestJ,objective_evaluations=self.budget.values,seconds=self.budget.elapsed,verification_complete=key in self.verified)
        return J,g
    def accepted(self,c,kind,**metadata):
        result=self.confirm(c);previous=self.confirm(self.current);self.consider(c,result['J'])
        delta_reward=result['reward']-previous['reward'];delta_N=result['observations']-previous['observations'];delta_J=result['J']-previous['J']
        if abs(delta_J-delta_reward+.05*delta_N)>1e-10:raise ValueError('Accepted-move reward/cost decomposition failed')
        self.current=c
        event=dict(since_last_committed_reward_delta=delta_reward,since_last_committed_observations_delta=delta_N,since_last_committed_sampling_cost_delta=.05*delta_N,since_last_committed_J_delta=delta_J,kind=kind,**metadata,**result,objective_evaluations=self.budget.values,gradient_evaluations=self.budget.gradients,seconds=self.budget.elapsed)
        self.events.append(event)
        if self.observer:self.observer(c,self,event)
        return c


def row_optimum(c,row,o):
    """Globally conditional only after all polynomial/root/residual checks pass."""
    from numpy.polynomial import Chebyshev
    from scipy.optimize import minimize_scalar
    o.phase='single_row';old=float(c.q.reshape(32,2)[row,1]);base=o.score(c);nodes=np.cos(np.arange(5)*np.pi/4)
    samples=np.stack([o.components(with_rows(c,[row],[(v+1)/2])) for v in nodes]);coef=np.polynomial.chebyshev.chebfit(nodes,samples,4)
    fresh=np.array([.031,.119,.237,.413,.587,.733,.881,.967]);residual=np.zeros(3)
    for x in fresh:
        actual=o.components(with_rows(c,[row],[x]));pred=np.polynomial.chebyshev.chebval(2*x-1,coef)
        residual=np.maximum(residual,np.abs(pred-actual))
    scales=np.maximum(np.max(np.abs(samples),axis=0),1.);passed=bool(np.all(residual<=o.settings['polynomial_atol']+o.settings['polynomial_rtol']*scales) and o.t.T==4)
    p=Chebyshev(coef[:,0]).trim(tol=1e-13*scales[0]);roots=[];stationary=[]
    if p.degree()>0:
        for root in p.deriv().roots():
            if abs(np.imag(root))<=1e-9 and -1-1e-10<=float(np.real(root))<=1+1e-10:
                t=float(np.clip(np.real(root),-1,1));x=(t+1)/2;roots.append(x);stationary.append(abs(float(p.deriv()(t))))
        if stationary and max(stationary)>1e-7*scales[0]:passed=False
    fallback_attempts=[];xs=sorted(set([0.,1.,old,*roots]));candidates=[dict(x=x,J=o.score(with_rows(c,[row],[x]))) for x in xs]
    if not passed:
        # Multiple bounded intervals, dense screening, independently verified result; NO exact claim.
        grid=np.linspace(0,1,65);values=[o.score(with_rows(c,[row],[x])) for x in grid]
        candidates.extend(dict(x=float(x),J=float(v)) for x,v in zip(grid,values))
        for i in range(1,len(grid)-1):
            if values[i]>=values[i-1] and values[i]>=values[i+1]:
                result=minimize_scalar(lambda x:-o.score(with_rows(c,[row],[x])),bounds=(grid[i-1],grid[i+1]),method='bounded',options=dict(xatol=1e-12,maxiter=80))
                candidates.append(dict(x=float(result.x),J=o.score(with_rows(c,[row],[result.x]))))
                fallback_attempts.append(dict(bounds=[float(grid[i-1]),float(grid[i+1])],success=bool(result.success),message=str(result.message),nfev=int(result.nfev)))
    maximum=max([base,*[x['J'] for x in candidates]]);eligible=[x for x in candidates if x['J']>=maximum-o.settings['tie_tolerance']]
    winner=min(eligible,key=lambda x:(abs(x['x']-old),x['x'])) if maximum>base+o.settings['tie_tolerance'] else dict(x=old,J=base)
    final=c if winner['x']==old else with_rows(c,[row],[winner['x']]);actual=o.confirm(final,winner['J'])
    if actual['J']<base-o.settings['tie_tolerance']:raise ValueError('Row update reduced exact objective')
    other=np.arange(32)!=row
    if not np.array_equal(final.pi,c.pi) or not np.array_equal(final.tau,c.tau) or not np.array_equal(final.q.reshape(32,2)[other],c.q.reshape(32,2)[other]):raise ValueError('Single-row scope changed other parameters')
    record=dict(coefficient_reward_cost_identity_error=float(np.max(np.abs(coef[:,0]-coef[:,1]+.05*coef[:,2]))),row=int(row),row_id=ROW_IDS[row],old_x=old,new_x=float(final.q.reshape(32,2)[row,1]),before_J=base,after_J=actual['J'],gain=actual['J']-base,
        polynomial_degree=int(p.degree()),degree_bound=4,degree_justification='at most four shared-q updates per finite trajectory, including repeated rows',
        interpolation_residual_J_R_N=residual.tolist(),stationary_root_residuals=stationary,chebyshev_coefficients=coef.tolist(),candidates=candidates,
        fallback_attempts=fallback_attempts,exact_conditional_optimum=passed,solver='verified_quartic_conditional' if passed else 'bounded_multistart_fallback_no_exact_claim')
    return o.accepted(final,'row',**record),record


def row_sweeps(c,o,rng,max_sweeps=None,exclude=()):
    records=[];orders=o.settings['row_orders'];limit=o.settings['row_sweeps'] if max_sweeps is None else max_sweeps
    for sweep in range(limit):
        before=o.score(c);mode=orders[sweep%len(orders)];rows=np.array([i for i in range(32) if i not in exclude])
        if mode=='random':rows=rng.permutation(rows)
        elif mode=='impact':
            impact=np.array([max(abs(o.score(with_rows(c,[int(i)],[x]))-before) for x in (0.,1.)) for i in rows]);rows=rows[np.argsort(-impact,kind='stable')]
            o.events.append(dict(kind='row_order',order=mode,sweep=sweep,ordered_rows=rows.tolist(),endpoint_impact=sorted(impact.tolist(),reverse=True),source='exact current-controller endpoint perturbations only'))
        elif mode!='fixed':raise ValueError('Unknown row order')
        for position,row in enumerate(rows):
            c,record=row_optimum(c,int(row),o);o.events[-1].update(sweep=sweep,order=mode,position=position);records.append(dict(sweep=sweep,order=mode,position=position,**record))
        gain=o.score(c)-before;o.events.append(dict(kind='sweep',sweep=sweep,order=mode,gain=gain,rows=len(rows),J=o.score(c),objective_evaluations=o.budget.values))
        if sweep+1>=min(len(orders),limit) and gain<=o.settings['sweep_tolerance']:break
    return c,records


def choose_block(c,b,mode,o,rng):
    detail={}
    if mode=='uniform':return rng.choice(32,b,replace=False).tolist(),detail
    if mode=='occupancy':
        mass=o.flow(c)['context_occupancy'].sum(0).ravel();fraction=o.settings['uniform_fraction']
        p=np.full(32,1/32) if mass.sum()==0 else fraction/32+(1-fraction)*mass/mass.sum()
        return rng.choice(32,b,replace=False,p=p).tolist(),dict(row_selection_probabilities=p.tolist())
    if mode!='interaction':raise ValueError('Unknown block proposal mode')
    pairs=rng.choice(len(list(itertools.combinations(range(32),2))),o.settings['interaction_pairs'],replace=False);catalog=list(itertools.combinations(range(32),2));J=o.score(c);rank=[];o.phase='interaction_probe'
    for k in pairs:
        i,j=catalog[int(k)];x=c.q.reshape(32,2)[:,1];a=1. if x[i]<.5 else 0.;z=1. if x[j]<.5 else 0.
        probe=dict(kind='interaction_probe',rows=[i,j],candidate_x=[a,z]);o.events.append(probe)
        single_i=o.score(with_rows(c,[i],[a]));probe['single_i']=single_i;single_j=o.score(with_rows(c,[j],[z]));both=o.score(with_rows(c,[i,j],[a,z]));probe.update(single_j=single_j,joint=both,interaction=both-single_i-single_j+J);rank.append(dict(rows=[i,j],interaction=both-single_i-single_j+J))
    chosen=max(rank,key=lambda x:abs(x['interaction']))['rows'];rest=rng.choice([i for i in range(32) if i not in chosen],b-2,replace=False).tolist()
    return chosen+rest,dict(interaction_probes=rank,selection='largest absolute pair interaction; extra rows uniformly random')


class BlockLimit(Exception):pass


def block_search(c,rows,o,rng):
    from scipy.optimize import minimize,differential_evolution
    before=o.score(c);best=c;bestJ=before;start=o.budget.values;attempts=[]
    if not hasattr(o,'block_attempts'):o.block_attempts=[]
    attempt=dict(rows=rows,row_ids=[ROW_IDS[i] for i in rows],dimension=len(rows),before_J=before,status='in_progress');o.block_attempts.append(attempt)
    def guard():
        if o.budget.values-start+4>o.settings['block_evaluations']:raise BlockLimit('local block evaluator cap')
    def remember(candidate,J):
        nonlocal best,bestJ
        if J>bestJ:best,bestJ=candidate,float(J)
    def value(x):
        guard();candidate=with_rows(c,rows,x);J=o.score(candidate,'block');remember(candidate,J);return -J
    def vg(x):
        guard();candidate=with_rows(c,rows,x);o.phase='block';J,g=o.gradient(candidate);remember(candidate,J);qg=g[8:72].reshape(32,2)
        return -J,-(qg[rows,1]-qg[rows,0])
    candidates=[np.array(v,float) for v in itertools.product((0.,1.),repeat=len(rows))]+[np.full(len(rows),.5),c.q.reshape(32,2)[rows,1]]
    candidates.extend(rng.random((o.settings['block_random_starts'],len(rows))))
    status='completed'
    try:
        scored=[(value(x),x) for x in candidates]
        for _,x in sorted(scored,key=lambda x:x[0])[:o.settings['block_starts']]:
            result=minimize(vg,x,jac=True,method='L-BFGS-B',bounds=[(0,1)]*len(rows),options=dict(maxiter=o.settings['block_iterations'],ftol=1e-12,gtol=1e-9))
            value(result.x);attempts.append(dict(solver='L-BFGS-B',success=bool(result.success),message=str(result.message),nfev=int(result.nfev),njev=int(result.njev)))
        if o.settings['block_global_evaluations']:
            baseline=o.budget.values
            def global_value(x):
                if o.budget.values-baseline+4>o.settings['block_global_evaluations']:raise BlockLimit('declared small-dimensional DE cap')
                return value(x)
            result=differential_evolution(global_value,[(0,1)]*len(rows),seed=int(rng.integers(2**31)),popsize=5,maxiter=100,polish=False,tol=0,atol=0)
            attempts.append(dict(solver='differential_evolution',success=bool(result.success),nfev=int(result.nfev)))
    except BlockLimit as e:status=str(e)
    actual=o.confirm(best,bestJ)
    changed=np.zeros(32,bool);changed[rows]=True
    if not np.array_equal(c.pi,best.pi) or not np.array_equal(c.tau,best.tau) or not np.array_equal(c.q.reshape(32,2)[~changed],best.q.reshape(32,2)[~changed]):raise ValueError('Block search escaped selected rows')
    record=dict(rows=rows,row_ids=[ROW_IDS[i] for i in rows],dimension=len(rows),before_J=before,after_J=actual['J'],gain=actual['J']-before,
        evaluations=o.budget.values-start,status=status,attempts=attempts,solver='multistart_block_search',global_optimum_certified=False,total_degree_bound=4)
    attempt.update(record)
    return o.accepted(best,'block',**record),record


def masks_for(c,node=None,qrows=(),deadline=None):
    masks=[np.zeros_like(c.pi,bool),np.zeros_like(c.q,bool),np.zeros_like(c.tau,bool)]
    if node is not None:masks[0][node]=True
    if len(qrows):masks[1].reshape(32,2)[list(qrows)]=True
    if deadline is not None:masks[2][deadline]=True
    return tuple(masks)


def adam_refine(c,o,steps,masks=None,phase='adam',checkpoint=None):
    """Native Adam equations with explicit finite-logit entry lifting of unprotected boundaries."""
    if steps==0:return o.accepted(c,phase,steps=0,requested_steps=0)
    import jax
    import jax.numpy as jnp
    from scipy.special import softmax,expit
    o.phase=phase;floor=o.settings['boundary_logit_floor'];lifted=0;masks=masks_for(c) if masks is None else masks;reference=tuple(jnp.asarray(x) for x in (c.pi,c.q,c.tau));stable=o.settings['coordinates']=='stable'
    if stable:
        from model.base_training.stable_node import decode
        ref=stable_coordinates(c,o.settings['s_min']);coordinate_mask=np.r_[np.repeat(masks[0].all(1),3),masks[1].all(-1).ravel(),masks[2].all(1)]
        raw=ref.copy();raw[0]=(raw[0]-o.settings['s_min'])/(1-2*o.settings['s_min'])
        lifted=int(np.count_nonzero(((raw==0)|(raw==1))&~coordinate_mask));raw=np.where(raw==0,floor,np.where(raw==1,1-floor,raw))
        z=jnp.asarray(np.log(raw)-np.log1p(-raw))
        m=jnp.zeros_like(z);v=m
    else:
        lifted=sum(int(np.count_nonzero((x==0)&~mask)) for x,mask in zip((c.pi,c.q,c.tau),masks))
        from model.base_training.bandit2 import logits_from_controller
        positive=Controller(*[np.where(x==0,floor,x)/np.where(x==0,floor,x).sum(-1,keepdims=True) for x in (c.pi,c.q,c.tau)]) if lifted else c
        # Existing native finite-logit conversion; positive non-boundary probabilities are not clipped.
        z=tuple(jnp.asarray(x) for x in logits_from_controller(positive,floor=np.nextafter(0.,1.)))
        m=jax.tree_util.tree_map(jnp.zeros_like,z);v=m
    last=c;completed=0
    if lifted:
        if stable:
            values=expit(np.asarray(z));values[0]=o.settings['s_min']+(1-2*o.settings['s_min'])*values[0];values=np.where(coordinate_mask,ref,values);candidate=decode(values)
            arrays=[np.where(mask,old,new) for mask,old,new in zip(masks,(c.pi,c.q,c.tau),(candidate.pi,candidate.q,candidate.tau))]
        else:arrays=[np.where(mask,old,softmax(np.asarray(x),axis=-1)) for mask,old,x in zip(masks,(c.pi,c.q,c.tau),z)]
        last=Controller(*arrays);before=o.score(c);J=o.score(last,phase);o.confirm(last,J)
        o.accepted(last,phase+'_finite_logit_lift',unprotected_boundary_entries=lifted,boundary_logit_floor=floor,before_J=before,after_J=J,
            max_probability_change=float(np.max(np.abs(pack(last)-pack(c)))),entry_lift_is_not_a_new_independent_initialization=True)
    for step in range(1,steps+1):
        o._charge(True)
        if stable:
            value,g=functions()['stable_full_vg'](z,jnp.asarray(ref),jnp.asarray(coordinate_mask),o.settings['s_min']);g=jnp.where(coordinate_mask,0.,g)
        else:
            value,g=functions()['full_vg'](z,reference,masks);g=tuple(jnp.where(mask,0.,gg) for mask,gg in zip(masks,g))
        if not np.isfinite(float(value)) or not all(np.isfinite(np.asarray(a)).all() for a in jax.tree_util.tree_leaves(g)):raise ValueError('Nonfinite native masked Adam objective/gradient')
        if abs(-float(value)-o.score(last))>1e-9:raise ValueError('Adam objective/physical controller mismatch')
        m=jax.tree_util.tree_map(lambda a,b:.9*a+.1*b,m,g);v=jax.tree_util.tree_map(lambda a,b:.999*a+.001*b*b,v,g)
        z=jax.tree_util.tree_map(lambda x,a,b:x-o.settings['learning_rate']*(a/(1-.9**step))/(jnp.sqrt(b/(1-.999**step))+1e-8),z,m,v)
        if stable:
            values=expit(np.asarray(z));values[0]=o.settings['s_min']+(1-2*o.settings['s_min'])*values[0];values=np.where(coordinate_mask,ref,values);candidate=decode(values)
            arrays=[np.where(mask,old,new) for mask,old,new in zip(masks,(c.pi,c.q,c.tau),(candidate.pi,candidate.q,candidate.tau))]
        else:arrays=[np.where(mask,old,softmax(np.asarray(x),axis=-1)) for mask,old,x in zip(masks,(c.pi,c.q,c.tau),z)]
        candidate=Controller(*arrays);J=o.score(candidate,phase);o.confirm(candidate,J);last=candidate;completed=step
        if any(not np.array_equal(old[mask],new[mask]) for old,new,mask in zip((c.pi,c.q,c.tau),(last.pi,last.q,last.tau),masks)):raise ValueError('Protected plan components moved')
        o.accepted(last,phase+'_iterate',step=step,requested_steps=steps)
        o.last_adam_state=dict(step=step,requested_steps=steps,phase=phase,policy_sha256=hashlib.sha256(pack(last).tobytes()).hexdigest(),
            logits=jax.tree_util.tree_map(np.asarray,z),Adam_m=jax.tree_util.tree_map(np.asarray,m),Adam_v=jax.tree_util.tree_map(np.asarray,v),
            masks=masks,physical_reference=tuple(np.asarray(x) for x in (c.pi,c.q,c.tau)))
        if checkpoint:checkpoint(last,o.last_adam_state)
        o.budget.record(phase,J,best_verified_J=o.bestJ,step=step,protected_probability_entries=sum(int(x.sum()) for x in masks),kind='accepted_Adam_iterate')
    return o.accepted(last,phase,steps=completed,requested_steps=steps)
