"""Tabu proposals, protected/released Adam, and resumable charged-call steps."""

import copy
import time

import numpy as np

from model.model import key_array
from model.native import plan_key, plan_pool, refresh_training_bank
from model.reward_router import coordinates, masks_for, physical
from model.base_training.budget import Budget, LimitReached

SETTINGS = dict(
    plan_moves=10000, seconds=3600., plans_per_move=12, eta=.5,
    protection_steps=20, joint_steps=40, tabu_length=4, node_tabu_tenure=1,
    local_move_probability=.5, coupled_node_probability=.25, coupled_deadline_probability=.25,
    tie_tolerance=1e-12, learning_rate=.03, boundary_logit_floor=1e-5,
)
ORACLE_FIELDS = ('cache','verified','cache_hits','current','best','bestJ','best_phase','details_cache','phase','events')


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

    from model.model import pack
    from model.quadratic import decode
    c=s['working'];z,reference,_=coordinates(c,s['settings']['boundary_logit_floor'])
    candidate=decode(z,reference,masks,c)
    if not np.allclose(pack(candidate),pack(c),atol=1e-14,rtol=0):
        o.score(candidate);o.confirm(candidate);o.accepted(candidate,phase+'_finite_logit_lift',move=s['move'])
        s['working']=candidate
    o.phase=phase
    s['adam']=dict(z=z,reference=reference,masks=masks,step=0,steps=steps,phase=phase,
        m=jax.tree_util.tree_map(np.zeros_like,z),v=jax.tree_util.tree_map(np.zeros_like,z),
        protected_output_start=None)


def _adam_step(s,o):
    import jax

    from model.quadratic import decode
    import jax.numpy as jnp
    a=s['adam'];o.phase=a['phase'];o._charge(True)
    value,g=o.kernels['full_vg'](a['z'],a['reference'],a['masks'])
    g=jax.tree_util.tree_map(lambda x,m:jnp.where(m,0.,x),g,a['masks'])
    if not np.isfinite(float(value)) or not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(g)):
        raise ValueError('Nonfinite reward-routing gradient')
    if abs(-float(value)-o.score(s['working']))>1e-9:raise ValueError('Physical/parameter objective mismatch')
    step=a['step']+1
    m=jax.tree_util.tree_map(lambda x,y:.9*x+.1*y,a['m'],g)
    v=jax.tree_util.tree_map(lambda x,y:.999*x+.001*y*y,a['v'],g)
    z=jax.tree_util.tree_map(lambda x,y,w:x-s['settings']['learning_rate']*(y/(1-.9**step))/
        (jnp.sqrt(w/(1-.999**step))+1e-8),a['z'],m,v)
    # Frozen variables and moments remain exactly unchanged, even with momentum.
    z=jax.tree_util.tree_map(lambda new,old,mask:jnp.where(mask,old,new),z,a['z'],a['masks'])
    m=jax.tree_util.tree_map(lambda x,mask:jnp.where(mask,0.,x),m,a['masks'])
    v=jax.tree_util.tree_map(lambda x,mask:jnp.where(mask,0.,x),v,a['masks'])
    candidate=decode(z,a['reference'],a['masks'],s['working'])
    for old,new,mask in zip(jax.tree_util.tree_leaves(a['reference']),
        jax.tree_util.tree_leaves(physical(candidate)),jax.tree_util.tree_leaves(a['masks'])):
        if not np.array_equal(old[mask],new[mask]):raise ValueError('Protected routing parameter moved')
    o.score(candidate);o.confirm(candidate)
    norms=[float(np.sqrt(sum(np.square(np.asarray(x)).sum() for x in jax.tree_util.tree_leaves(group)))) for group in g]
    drift=0.
    if a['protected_output_start'] is not None and np.any(a['masks'][1][0]):
        rows=np.any(a['masks'][1][0],axis=-1)
        drift=float((.5*np.abs(candidate.q[rows]-a['protected_output_start'][rows]).sum(-1)).max())
    o.accepted(candidate,a['phase']+'_iterate',move=s['move'],step=step,requested_steps=a['steps'],
        gradient_pi=norms[0],gradient_router=norms[1],gradient_tau=norms[2],protected_output_TV_max=drift)
    s['working']=candidate
    a.update(step=step,z=jax.tree_util.tree_map(np.asarray,z),m=jax.tree_util.tree_map(np.asarray,m),v=jax.tree_util.tree_map(np.asarray,v))
    o.budget.record(a['phase'],o.verified[key_array(candidate).tobytes()]['J'],best_verified_J=o.bestJ,
        kind='accepted_resumable_Adam_iterate',move=s['move'],step=step)


def advance(s,o):
    """Exactly one recoverable microstep; no wall/budget checks within its body."""
    from model.quadratic import install_plan

    refresh_training_bank(s, o)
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
        o.budget.record('completed_trial',o.verified[key_array(s['incumbent']).tobytes()]['J'],best_verified_J=o.bestJ,
            completed_trial_J=o.verified[key_array(s['incumbent']).tobytes()]['J'],move=move,kind='completed_trial_accept' if improved else 'completed_trial_rollback')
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
