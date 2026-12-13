"""Fixed-K tabu state machine: completed incumbents and exact microstep resume.

No file I/O, benchmark, teacher, saved-policy donor or cost sweep in this module.
"""
import copy
from functools import lru_cache
import time
import numpy as np
from model.base_training.bandit2 import Controller
from model.base_training.budget import Budget,LimitReached,pack
from model.base_training.exact_rows import Oracle,DEFAULTS,masks_for,functions as native_functions,stable_coordinates
from model.base_training.conditional_plans import plan_pool,plan_key,install_plan

SETTINGS=dict(DEFAULTS,plan_moves=10000,seconds=3600.)
ORACLE_FIELDS=('cache','verified','cache_hits','current','best','bestJ','best_phase','details_cache','phase','events')


@lru_cache(maxsize=1)
def functions():
    """Capture concrete stable constants BEFORE tracing the outer Adam loss.

    Calling the cached stable factory for the first time from inside a jitted
    loss caches tracer-valued constants in JAX0.4.26. The mathematical loss is
    unchanged; the new wrapper closes over an already constructed value function.
    Historical optimizer/evaluator source archives are not modified.
    """
    import jax
    import jax.numpy as jnp
    from model.base_training.stable_node import functions as stable_factory
    native=native_functions();stable_value=stable_factory()['value']
    def stable_full(logits,reference,mask,floor):
        z=jax.nn.sigmoid(logits);z=z.at[0].set(floor+(1-2*floor)*z[0]);z=jnp.where(mask,reference,z)
        return stable_value(z,.05)
    return dict(native,stable_full_vg=jax.jit(jax.value_and_grad(stable_full)))


class AtomicBudget(Budget):
    """A short admitted microstep finishes even if its wall timer expires.

    Reserve ten calls before admission; the actual counter still counts only
    executed calls. Unused tail capacity is reported, never silently overshot.
    """
    inside=False
    def check(self,n=1):
        if self.values+n>self.limit or (not self.inside and self.elapsed>=self.seconds):
            raise LimitReached('registered cumulative budget reached at microstep boundary')


def new_state(c,seed,settings):
    return dict(version=1,seed=int(seed),settings=dict(settings),incumbent=c,working=c,move=0,
        stage='new_move',recent=[],nodes={},pool=[],pool_index=0,trial=None,adam=None,trials=[],microsteps=0,invalid_stable_proposals=0)


def restore_oracle(payload,budget,observer=None):
    settings=payload['state']['settings'];horizon=settings.get('horizon',4)
    if horizon==4:
        o=Oracle.__new__(Oracle)
        from model.base_training.budget import task
        o.t=task()
    else:
        from model.base_training.restart_horizon import HorizonOracle,task_for_horizon,functions as horizon_functions
        if horizon!=10 or settings['coordinates']!='native':raise ValueError('Unsupported restart horizon/coordinates')
        horizon_functions(horizon)
        o=HorizonOracle.__new__(HorizonOracle);o.t=task_for_horizon(horizon)
    o.settings=settings;o.budget=budget;o.observer=observer
    for key in ORACLE_FIELDS:setattr(o,key,payload['oracle'][key])
    return o


def snapshot(state,o):
    """All optimizer moments, masks, references, proposal/RNG and oracle caches."""
    return dict(state=state,oracle={k:getattr(o,k) for k in ORACLE_FIELDS},
        budget=dict(values=o.budget.values,gradients=o.budget.gradients,history=o.budget.history,elapsed=o.budget.elapsed))


def budget_from_snapshot(payload,evaluations,seconds):
    b=AtomicBudget(seconds,evaluations);old=payload['budget']
    if evaluations<old['values'] or seconds<old['elapsed']:raise ValueError('Resume budget is below committed compute')
    b.values=old['values'];b.gradients=old['gradients'];b.history=old['history'];b.start=time.monotonic()-old['elapsed']
    return b


def _adam_init(s,o,masks,phase,steps):
    import jax
    import jax.numpy as jnp
    from scipy.special import expit,softmax
    c=s['working'];stable=s['settings']['coordinates']=='stable';floor=s['settings']['boundary_logit_floor']
    reference=tuple(np.asarray(x).copy() for x in (c.pi,c.q,c.tau))
    if stable:
        from model.base_training.stable_node import decode
        ref=stable_coordinates(c,s['settings']['s_min'])
        mask=np.r_[np.repeat(masks[0].all(1),3),masks[1].all(-1).ravel(),masks[2].all(1)]
        raw=ref.copy();raw[0]=(raw[0]-s['settings']['s_min'])/(1-2*s['settings']['s_min'])
        lifted=int(np.count_nonzero(((raw==0)|(raw==1))&~mask))
        raw=np.where(raw==0,floor,np.where(raw==1,1-floor,raw));z=np.log(raw)-np.log1p(-raw)
        values=expit(z);values[0]=s['settings']['s_min']+(1-2*s['settings']['s_min'])*values[0]
        candidate=decode(np.where(mask,ref,values))
    else:
        from model.base_training.bandit2 import logits_from_controller
        ref=reference;mask=masks
        lifted=sum(int(np.count_nonzero((x==0)&~m)) for x,m in zip(reference,masks))
        positive=Controller(*[np.where(x==0,floor,x)/np.where(x==0,floor,x).sum(-1,keepdims=True) for x in reference]) if lifted else c
        z=tuple(np.asarray(x) for x in logits_from_controller(positive,floor=np.nextafter(0.,1.)))
        candidate=Controller(*[np.where(m,old,softmax(x,-1)) for m,old,x in zip(masks,reference,z)])
    o.phase=phase
    if lifted:
        o.score(candidate);o.confirm(candidate);o.accepted(candidate,phase+'_finite_logit_lift',move=s['move'])
        s['working']=candidate
    z=jax.tree_util.tree_map(lambda x:np.asarray(x),z)
    s['adam']=dict(z=z,m=jax.tree_util.tree_map(np.zeros_like,z),v=jax.tree_util.tree_map(np.zeros_like,z),step=0,
        steps=steps,phase=phase,masks=tuple(masks),coordinate_mask=mask,reference=ref,physical_reference=reference)


def _adam_step(s,o):
    import jax
    import jax.numpy as jnp
    from scipy.special import expit,softmax
    a=s['adam'];stable=s['settings']['coordinates']=='stable';o.phase=a['phase'];o._charge(True)
    if o.t.T==4:kernels=functions()
    else:
        from model.base_training.restart_horizon import functions as horizon_functions
        if stable:raise ValueError('Stable-coordinate T10 search has not been registered')
        kernels=horizon_functions(o.t.T)
    if stable:
        value,g=kernels['stable_full_vg'](a['z'],jnp.asarray(a['reference']),jnp.asarray(a['coordinate_mask']),s['settings']['s_min'])
        g=jnp.where(a['coordinate_mask'],0.,g)
    else:
        value,g=kernels['full_vg'](a['z'],tuple(jnp.asarray(x) for x in a['reference']),a['masks'])
        g=tuple(jnp.where(mask,0.,x) for mask,x in zip(a['masks'],g))
    if not np.isfinite(float(value)) or not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(g)):
        raise ValueError('Nonfinite resumable Adam gradient')
    if abs(-float(value)-o.score(s['working']))>1e-9:raise ValueError('Adam/physical objective mismatch')
    step=a['step']+1
    m=jax.tree_util.tree_map(lambda x,y:.9*x+.1*y,a['m'],g)
    v=jax.tree_util.tree_map(lambda x,y:.999*x+.001*y*y,a['v'],g)
    z=jax.tree_util.tree_map(lambda x,y,w:x-s['settings']['learning_rate']*(y/(1-.9**step))/(jnp.sqrt(w/(1-.999**step))+1e-8),a['z'],m,v)
    if stable:
        from model.base_training.stable_node import decode
        values=expit(np.asarray(z));values[0]=s['settings']['s_min']+(1-2*s['settings']['s_min'])*values[0]
        candidate=decode(np.where(a['coordinate_mask'],a['reference'],values))
        arrays=[np.where(mask,old,new) for mask,old,new in zip(a['masks'],a['physical_reference'],(candidate.pi,candidate.q,candidate.tau))]
    else:arrays=[np.where(mask,old,softmax(np.asarray(x),-1)) for mask,old,x in zip(a['masks'],a['physical_reference'],z)]
    candidate=Controller(*arrays);o.score(candidate);o.confirm(candidate)
    if any(not np.array_equal(old[mask],new[mask]) for old,new,mask in zip(a['physical_reference'],arrays,a['masks'])):
        raise ValueError('Protected parameter or transition row moved')
    o.accepted(candidate,a['phase']+'_iterate',move=s['move'],step=step,requested_steps=a['steps'])
    s['working']=candidate
    a.update(step=step,z=jax.tree_util.tree_map(np.asarray,z),m=jax.tree_util.tree_map(np.asarray,m),v=jax.tree_util.tree_map(np.asarray,v))
    o.budget.record(a['phase'],o.verified[pack(candidate).tobytes()]['J'],best_verified_J=o.bestJ,
        kind='accepted_resumable_Adam_iterate',move=s['move'],step=step)


def advance(s,o):
    """Exactly one recoverable microstep; no wall/budget checks within its body."""
    settings=s['settings'];stage=s['stage'];move=s['move']
    if stage=='new_move':
        if move>=settings['plan_moves']:s['stage']='done';return
        s['recent']=[(p,u) for p,u in s['recent'] if u>=move];s['nodes']={n:u for n,u in s['nodes'].items() if u>=move}
        plans,rng=plan_pool(s['seed'],move,settings)
        s.update(plans=plans,proposal_rng_state=rng.bit_generator.state,pool=[],pool_index=0,stage='pool')
    elif stage=='pool':
        number=s['pool_index']
        if number==len(s['plans']):s['stage']='choose';return
        plan=s['plans'][number];candidate,masks,scope=install_plan(s['incumbent'],plan)
        valid=True
        if settings['coordinates']=='stable':
            try:stable_coordinates(candidate,settings['s_min'])
            except ValueError:valid=False;s['invalid_stable_proposals']+=1
        if valid:
            J=o.score(candidate,'plan_candidates')
            forbidden=plan_key(plan) in [p for p,u in s['recent']] or plan['node'] in s['nodes']
            s['pool'].append(dict(number=number,plan=plan,candidate=candidate,masks=masks,scope=scope,J=J,forbidden=forbidden))
        s['pool_index']+=1
    elif stage=='choose':
        available=[x for x in s['pool'] if not x['forbidden']]
        if not available:s['trials'].append(dict(move=move,status='no_nontabu_candidate'));s.update(move=move+1,stage='new_move');return
        rng=np.random.default_rng(0);rng.bit_generator.state=s['proposal_rng_state']
        local=bool(rng.random()<settings['local_move_probability'])
        chosen=available[int(rng.integers(len(available)))] if local else max(available,key=lambda x:x['J'])
        s['proposal_rng_state']=rng.bit_generator.state;old=s['incumbent'];before=o.score(old)
        installed=local or chosen['J']>=before-settings['tie_tolerance']
        s['trial']=dict(move=move,plan=chosen['plan'],chosen_candidate=chosen['number'],local_proposal=local,
            installed=installed,protected_downhill=bool(installed and local and chosen['J']<before),before_J=before,immediate_J=chosen['J'],
            before=old,proposal=chosen['candidate'],masks=chosen['masks'],scope=chosen['scope'],evaluation_start=o.budget.values,status='in_progress')
        s['working']=chosen['candidate'] if installed else old
        if installed:o.accepted(s['working'],'temporary_plan_install',move=move,local_proposal=local)
        s['stage']='adapt_init'
    elif stage in ('adapt_init','release_init'):
        protect=stage=='adapt_init';trial=s['trial']
        masks=trial['masks'] if protect and trial['local_proposal'] and trial['installed'] else masks_for(s['working'])
        _adam_init(s,o,masks,'plan_protected' if protect and trial['local_proposal'] else 'plan_unprotected' if protect else 'plan_released_joint',settings['protection_steps'] if protect else settings['joint_steps'])
        s['stage']='adapt_step' if protect else 'release_step'
    elif stage in ('adapt_step','release_step'):
        if s['adam']['step']<s['adam']['steps']:_adam_step(s,o)
        else:
            if stage=='adapt_step':s['trial']['protected_end_J']=o.score(s['working']);s['stage']='release_init'
            else:s['stage']='finish'
    elif stage=='finish':
        trial=s['trial'];J=o.score(s['working']);improved=J>trial['before_J']+settings['tie_tolerance']
        trial.update(trial_final_J=J,trial_final_delta=J-trial['before_J'],successful_escape=improved,
            status='completed',candidate_after=s['working'],evaluation_end=o.budget.values,
            improved_downhill_move=bool(trial['protected_downhill'] and improved))
        s['incumbent']=s['working'] if improved else trial['before'];s['working']=s['incumbent']
        o.accepted(s['incumbent'],'plan_final_accept' if improved else 'plan_rollback',move=move,delta_J=trial['trial_final_delta'])
        o.budget.record('completed_trial',o.verified[pack(s['incumbent']).tobytes()]['J'],best_verified_J=o.bestJ,
            completed_trial_J=o.verified[pack(s['incumbent']).tobytes()]['J'],move=move,kind='completed_trial_accept' if improved else 'completed_trial_rollback')
        if trial['installed']:
            s['recent'].append((plan_key(trial['plan']),move+settings['tabu_length']));s['recent']=s['recent'][-settings['tabu_length']:] if settings['tabu_length'] else []
            if settings['node_tabu_tenure']:s['nodes'][trial['plan']['node']]=move+settings['node_tabu_tenure']
        s['trials'].append(copy.deepcopy(trial));s.update(move=move+1,stage='new_move',trial=None,adam=None)
    elif stage!='done':raise ValueError('Unknown resume stage')


def run(state,o,checkpoint=lambda s,o:None,max_microsteps=None):
    count=0;reason='completed'
    while state['stage']!='done':
        if max_microsteps is not None and count>=max_microsteps:reason='test_pause';break
        try:o.budget.check(10)
        except LimitReached:reason='budget_paused';break
        o.budget.inside=True
        try:advance(state,o)
        finally:o.budget.inside=False
        state['microsteps']+=1;count+=1;checkpoint(state,o)
    return reason
