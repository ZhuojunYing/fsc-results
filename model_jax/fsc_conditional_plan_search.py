"""Fixed-K conditional-plan/protection adaptation, not original belief-witness BBSLS."""
from collections import deque
import numpy as np
from model_jax.bandit_fsc import Controller,action_table
from model_jax.fsc_policy_free_optimization import task
from model_jax.fsc_exact_row_search import (ROW_IDS,Oracle,LimitReached,adam_refine,masks_for,row_sweeps,choose_block,block_search)


def plan_pool(seed,move,settings):
    """Addressed private RNG gives greedy/tabu the same unconditioned candidate pool."""
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),593120,int(move)]));plans=[];catalog={}
    actions=np.tile(np.arange(4),int(np.ceil(settings['plans_per_move']/4)));rng.shuffle(actions)
    for action in actions[:settings['plans_per_move']]:
        node=int(rng.integers(2));action=int(action);mapping=None
        if action<2:
            key=(node,action)
            if key not in catalog:catalog[key]=iter(rng.permutation(256).tolist())
            mapping=int(next(catalog[key]))
        coupled=int(rng.integers(4)) if rng.random()<settings['coupled_node_probability'] else None
        deadline=int(rng.integers(2)) if rng.random()<settings['coupled_deadline_probability'] else None
        plans.append(dict(node=node,action=action,mapping_id=mapping,eta=settings['eta'],coupled_other_action=coupled,deadline_choice=deadline))
    return plans,rng


def plan_key(plan):return tuple(plan[k] for k in ('node','action','mapping_id','eta','coupled_other_action','deadline_choice'))


def install_plan(c,plan):
    eta=float(plan['eta']);node=plan['node'];action=plan['action']
    if node not in (0,1) or action not in range(4) or not 0<eta<=1:raise ValueError('Original two-node plan and mixing strength required')
    pi=c.pi.copy();q=c.q.copy();tau=c.tau.copy();pi[node]=(1-eta)*pi[node]+eta*np.eye(4)[action];qrows=[]
    if action<2:
        mapping=int(plan['mapping_id'])
        if not 0<=mapping<256:raise ValueError('Eight independent binary destinations required')
        destinations=(mapping>>np.arange(8))&1;q[node,action]=(1-eta)*q[node,action]+eta*np.eye(2)[destinations]
        qrows=[ROW_IDS.index((node,action,i)) for i in range(8)]
    masks=list(masks_for(c,node,qrows,node if plan['deadline_choice'] is not None else None))
    if plan['coupled_other_action'] is not None:
        other=1-node;pi[other]=(1-eta)*pi[other]+eta*np.eye(4)[plan['coupled_other_action']];masks[0][other]=True
    if plan['deadline_choice'] is not None:tau[node]=(1-eta)*tau[node]+eta*np.eye(2)[plan['deadline_choice']]
    result=Controller(pi,q,tau)
    return result,tuple(masks),dict(modified_q_rows=qrows,row_ids=[ROW_IDS[i] for i in qrows],protected_pi_nodes=np.flatnonzero(masks[0].all(1)).tolist(),
        protected_deadline_nodes=np.flatnonzero(masks[2].all(1)).tolist(),initial_probs_before=action_table(task(),c,0)[0,:2].tolist(),
        initial_probs_after=action_table(task(),result,0)[0,:2].tolist(),ordinary_node0_before=c.pi[0].tolist(),ordinary_node0_after=result.pi[0].tolist())


def protected_trial(current,proposal,value,adapt,release,allow_downhill,tolerance,install=lambda c,meta:None,commit=lambda c,meta:None):
    """Shared production/fixture mechanics: protection precedes release and final test."""
    old=value(current);immediate=value(proposal);installed=allow_downhill or immediate>=old-tolerance
    working=proposal if installed else current
    meta=dict(protection_enabled=bool(installed and allow_downhill),before_J=old,immediate_J=immediate,immediate_delta=immediate-old,installed=installed,protected_downhill=bool(installed and allow_downhill and immediate<old))
    if installed:install(working,meta)
    working=adapt(working,bool(installed and allow_downhill));working=release(working);final=value(working);improved=final>old+tolerance
    meta.update(trial_final_J=final,trial_final_delta=final-old,successful_escape=improved,
        improved_downhill_move_rejected_by_greedy=bool(installed and immediate<old-tolerance and improved))
    result=working if improved else current;commit(result,dict(meta,rolled_back=not improved));return result,meta


def conditional_search(c,o,seed,tabu,checkpoint=None):
    recent=deque(maxlen=o.settings['tabu_length']);nodes={};records=[];o.plan_attempts=records
    for move in range(o.settings['plan_moves']):
        recent=deque([(pattern,until) for pattern,until in recent if until>=move],maxlen=o.settings['tabu_length']);nodes={node:until for node,until in nodes.items() if until>=move}
        plans,rng=plan_pool(seed,move,o.settings);pool=[];skipped=[]
        for number,plan in enumerate(plans):
            candidate,masks,scope=install_plan(c,plan)
            if o.settings['coordinates']=='stable':
                from model_jax.fsc_exact_row_search import stable_coordinates
                try:stable_coordinates(candidate,o.settings['s_min'])
                except ValueError:
                    skipped.append(dict(candidate=number,reason='outside verified stable node0 domain',plan=plan));continue
            J=o.score(candidate,'plan_candidates');forbidden=tabu and (plan_key(plan) in [x[0] for x in recent] or plan['node'] in nodes)
            pool.append((J,number,plan,candidate,masks,scope,forbidden))
        available=[x for x in pool if not x[-1]]
        if not available:
            records.append(dict(move=move,status='no_nontabu_candidate',skipped=skipped));continue
        local=bool(tabu and rng.random()<o.settings['local_move_probability'])
        chosen=available[int(rng.integers(len(available)))] if local else max(available,key=lambda x:x[0])
        J,number,plan,proposed,masks,scope,_=chosen
        def adapt(agent,protected):
            return adam_refine(agent,o,o.settings['protection_steps'],masks if protected else None,'plan_protected' if protected else 'unprotected_matched_phase',checkpoint)
        def release(agent):return adam_refine(agent,o,o.settings['joint_steps'],phase='plan_released_joint',checkpoint=checkpoint)
        def install(agent,meta):o.accepted(agent,'temporary_plan_install',move=move,plan=plan,**meta,**scope)
        def commit(agent,meta):o.accepted(agent,'plan_final_accept' if meta['successful_escape'] else 'plan_rollback',move=move,plan=plan,**meta)
        attempt=dict(move=move,plan=plan,chosen_candidate=number,local_proposal=local,status='in_progress',
            pool=[dict(candidate=i,plan=p,J=v,tabu_blocked=blocked) for v,i,p,_,_,_,blocked in pool],**scope);records.append(attempt)
        if o.observer:o.observer(c,o,dict(kind='plan_proposal_screen',**attempt))
        c,record=protected_trial(c,proposed,o.score,adapt,release,bool(tabu and local),o.settings['tie_tolerance'],install,commit)
        if tabu and record['installed']:
            recent.append((plan_key(plan),move+o.settings['tabu_length']))
            if o.settings['node_tabu_tenure']:nodes[plan['node']]=move+o.settings['node_tabu_tenure']
        attempt.update(skipped=skipped,tabu_patterns=list(recent),tabu_nodes=dict(nodes),status='completed',
            protection_steps=o.settings['protection_steps'] if tabu and local else 0,matched_unprotected_steps=0 if tabu and local else o.settings['protection_steps'],joint_steps=o.settings['joint_steps'],**record)
        if o.observer:o.observer(c,o,dict(kind='completed_plan_trial',move=move,tabu_patterns=list(recent),tabu_nodes=dict(nodes)))
    return c,records


def run_search(c,method,settings,budget,seed,observer=None,adam_checkpoint=None):
    """Independent method start; interrupted trial and best candidate remain distinct."""
    live=[c];phase=['initial'];details=dict(rows=[],blocks=[],plans=[])
    def accepted(candidate,o,event):
        live[0]=candidate;phase[0]=event['kind']
        if observer:observer(candidate,o,event)
    o=Oracle(c,settings,budget,accepted);rng=np.random.default_rng(np.random.SeedSequence([int(seed),217728]));o.search_rng=rng;status='completed';error=None
    try:
        if method=='direct_adam':c=adam_refine(c,o,settings['adam_steps'],phase='direct_adam',checkpoint=adam_checkpoint)
        elif method.startswith('row_'):
            refine=method.endswith('_adam');limits=(budget.limit,budget.seconds)
            if refine:
                budget.limit=int(limits[0]*settings['structural_fraction']);budget.seconds=limits[1]*settings['structural_fraction']
                details['structural_budget']=dict(evaluations=budget.limit,seconds=budget.seconds,reserved_full_budget=limits)
            try:
                c,details['rows']=row_sweeps(c,o,rng)
                if 'block' in method:
                    dims=(2,3,4) if '234' in method else (2,)
                    for proposal in range(settings['block_proposals']):
                        mode=('uniform','occupancy','interaction')[proposal%3];rows,proposal_info=choose_block(c,dims[(proposal//3)%len(dims)],mode,o,rng)
                        c,record=block_search(c,rows,o,rng);details['blocks'].append(dict(proposal=proposal,proposal_mode=mode,proposal_info=proposal_info,**record))
                        if record['gain']>settings['tie_tolerance'] and settings['post_block_row_passes']:
                            c,more=row_sweeps(c,o,rng,settings['post_block_row_passes']);details['rows'].extend(dict(after_block=proposal,**x) for x in more)
            except LimitReached as e:
                if not refine:raise
                c=live[0];details['structural_budget_exhausted']=str(e)
                o.budget.record('structural_budget_exhausted',o.verified[pack_key(c)]['J'],best_verified_J=o.bestJ,kind='declared_refinement_reservation')
            finally:
                if refine:budget.limit,budget.seconds=limits
            if refine:c=adam_refine(c,o,settings['refinement_steps'],phase='same_target_full_controller_Adam',checkpoint=adam_checkpoint)
        elif method in ('conditional_plan_greedy','conditional_plan_tabu'):
            c,details['plans']=conditional_search(c,o,seed,method.endswith('tabu'),adam_checkpoint)
        else:raise ValueError('Unknown independent method')
    except LimitReached as e:
        status='budget_exhausted';error=str(e);c=live[0]
        o.budget.record('budget_exhausted',o.verified[pack_key(c)]['J'],best_verified_J=o.bestJ,kind='last_committed_verified_iterate')
    if pack_key(c) not in o.verified:raise ValueError('Final current iterate lacks independent verification')
    # Row details also survive interruption via accepted events, rather than only successful returns.
    if hasattr(o,'plan_attempts'):details['plans']=o.plan_attempts
    if hasattr(o,'block_attempts'):details['block_attempts']=o.block_attempts
    details['events']=o.events
    return c,o.best,dict(status=status,message=error,interrupted_phase=phase[0] if status!='completed' else None,
        algorithm_family='bbsls_inspired_fixedK' if method.startswith('conditional_plan') else 'native_Adam_or_row_block_search',
        final_role='actual last committed independently verified visited iterate, including interrupted protected trials',best_role='best independently verified feasible same-run candidate, including rejected proposals',
        search_seed=int(seed),final_structural_RNG_state=rng.bit_generator.state,proposal_rng_rule='addressed seed/move namespace593120; independent of adaptation consumption',
        best_phase=o.best_phase,best_J=o.bestJ,cache_hits=o.cache_hits,details=details,resume_supported=False,
        checkpoint_role='source-bound inspection of search/Adam state; no fake SciPy or partial-phase resume',
        empirical_global_optimum_claim=False),o


def pack_key(c):
    from model_jax.fsc_policy_free_optimization import pack
    return pack(c).tobytes()
