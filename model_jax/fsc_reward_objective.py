"""Differentiable auxiliary objectives and the unchanged tabu state machine.

Coefficients are frozen at trial start from the registered cumulative call
budget. All candidates, Adam phases, verification and rollback share that one
objective/bank. Monitoring and held-out scores always use task utility alone.
"""
import ast
import inspect
import textwrap
import numpy as np
from model_jax import fsc_reward_routing as routing
from model_jax.fsc_disjoint import (Task, Controller, Oracle as BaseOracle, forward,
    functions as base_functions, key_array, pack, refresh_training_bank, plan_pool, plan_key)


def coefficient(peak,call_start,limit):
    if not np.isfinite(peak) or peak<0 or limit<=0:raise ValueError('Invalid auxiliary schedule')
    progress=call_start/limit
    return float(peak if progress<=.2 else peak*(.6-progress)/.4 if progress<.6 else 0.)


def smoothness(q,rewards=routing.ANCHORS[8],*,xp=np):
    gaps=xp.asarray(np.diff(np.asarray(rewards)/4))
    return xp.mean(xp.sum(xp.sum((q[:,:,1:]-q[:,:,:-1])**2,-1)/gaps,-1)/(len(rewards)-1))


def entropy(probabilities,*,xp=np):
    # Safe at exact zeros, including autodiff: no log(0) branch is evaluated.
    return -xp.sum(probabilities*xp.log2(xp.maximum(probabilities,1e-300)),axis=-1)


def occupancy_from_stage(w,*,xp=np):
    C=xp.sum(w,axis=0);total=C.sum();p=C/xp.maximum(total,1e-300)
    K=w.shape[-1]
    H=entropy(p,xp=xp)
    return H, H/np.log2(K) if K>1 else H*0, p


def occupancy_statistics(t,pi,q,tau,obs,pay,weights,*,xp=np):
    """One bounded world chunk; aggregate raw visit mass before entropy.

    rho is the UNCONDITIONED alive mass immediately after each observation.
    Initial state t=0 is excluded; forced-deadline mass t=T is included.
    """
    size=len(obs);K=pi.shape[0];N=t.nodes
    mass=pi[:,:N].sum(-1);first=pi[0,:N]/xp.maximum(mass[0],1e-300)
    first=xp.where(mass[0]>0,first,xp.ones(N)/N)
    transition=xp.zeros((size,K,K),dtype=pi.dtype);rho=xp.zeros((size,K),dtype=pi.dtype)
    for node in range(N):
        kernel=q[:,node,obs[:,node],:].transpose(1,0,2)
        transition=transition+pi[None,:,node,None]*kernel
        rho=rho+first[node]*q[0,node,obs[:,node],:]
    stages=[];utility=-t.opportunity*xp.ones(size)
    for depth in range(1,t.T+1):
        stages.append(xp.sum(rho*weights[:,None],axis=0))
        utility=utility+xp.sum((rho@(tau if depth==t.T else pi[:,N:]))*pay,-1)
        if depth<t.T:
            utility=utility-t.opportunity*(rho@mass)
            rho=xp.einsum('sm,smn->sn',rho,transition)
    return xp.stack(stages),xp.sum(utility*weights)


def independent_auxiliary(t,c,worlds,chunk=64):
    obs=t.observations(worlds);pay=t.payoffs(worlds)
    w=np.zeros((t.T,c.K));utility=0.
    for start in range(0,len(worlds),chunk):
        sl=slice(start,start+chunk)
        stage,u=occupancy_statistics(t,c.pi,c.q,c.tau,obs[sl],pay[sl],np.ones(len(obs[sl])))
        w+=stage;utility+=u
    w/=len(worlds);H,scaled,p=occupancy_from_stage(w)
    survival=w.sum(-1);conditional=w/np.maximum(survival[:,None],1e-300)
    return dict(smoothness=float(smoothness(c.q)),H_occ_bits=float(H),H_occ_scaled=float(scaled),
        effective_occupied_states=float(2**H),occupancy=p.tolist(),
        stage_entropy_bits=[float(entropy(v)) if s>0 else None for v,s in zip(conditional,survival)],
        stage_survival_mass=survival.tolist(),forward_utility=float(utility/len(worlds)),
        occupancy_max=float(p.max()),states_above_1e_3=int((p>1e-3).sum()),
        states_above_1e_2=int((p>1e-2).sum()))


def functions(t,K,worlds,chunk,kind,auxiliary):
    """Scalar coefficients/data are runtime arguments; no refresh recompilation."""
    import jax
    import jax.numpy as jnp
    base=base_functions(t,K,worlds,chunk)
    N=t.nodes;B=t.B;P=t.choices
    def unpack(x):
        a=K*(N+P);b=a+K*N*B*K
        return x[:a].reshape(K,N+P),x[a:b].reshape(K,N,B,K),x[b:].reshape(K,P)
    def physical_loss(x,xx,yy,ww,coeff):
        value=base['compiled']['value'](x,xx,yy,ww)
        pi,q,tau=unpack(x)
        if auxiliary=='smoothness':return value+coeff*smoothness(q,xp=jnp)
        if auxiliary=='occupancy':
            def active(_):
                def add(w,data):
                    obs,pay,weights=data
                    stage,_=occupancy_statistics(t,pi,q,tau,obs,pay,weights,xp=jnp)
                    return w+stage,None
                stages,_=jax.lax.scan(jax.checkpoint(add),jnp.zeros((t.T,K)),(xx,yy,ww))
                _,h,_=occupancy_from_stage(stages/len(worlds),xp=jnp)
                return value-coeff*h
            return jax.lax.cond(coeff==0,lambda _:value,active,None)
        return value
    def full(z,ref,masks,xx,yy,ww,coeff):
        arrays,_=routing.decode_arrays(z,ref,masks,kind,t.rewards,xp=jnp)
        return physical_loss(jnp.concatenate([a.ravel() for a in arrays]),xx,yy,ww,coeff)
    compiled=dict(value=jax.jit(physical_loss),vg=jax.jit(jax.value_and_grad(physical_loss)),
        full_vg=jax.jit(jax.value_and_grad(full)))
    context={'coefficient':0.}
    def rebind(bank):
        native=base['rebind'](bank);data=native['data']
        return dict(value=lambda x:compiled['value'](x,*data,context['coefficient']),
            vg=lambda x:compiled['vg'](x,*data,context['coefficient']),
            full_vg=lambda z,r,m:compiled['full_vg'](z,r,m,*data,context['coefficient']),
            set_coefficient=lambda c:context.update(coefficient=float(c)),
            rebind=rebind,compiled=compiled,native=native)
    return rebind(worlds)


class Oracle(BaseOracle):
    def configure(self,state):
        self.aux_coefficient=state.get('reward_auxiliary',{}).get('coefficient',
            self.settings['reward_routing']['peak'])
        self.kernels['set_coefficient'](self.aux_coefficient)

    def __init__(self,t,c,worlds,settings,budget,kernels):
        # Base constructor calls score; coefficient must exist beforehand.
        self.aux_coefficient=settings['reward_routing']['peak']
        kernels['set_coefficient'](self.aux_coefficient)
        super().__init__(t,c,worlds,settings,budget,kernels)

    def confirm(self,c,J=None):
        key=key_array(c).tobytes()
        if key not in self.verified:
            self._charge();flow=forward(self.t,c,self.worlds,self.settings['chunk'])
            utility=float(flow['utility'].mean());aux=self.settings['reward_routing']['auxiliary']
            metric=float(smoothness(c.q)) if aux=='smoothness' else independent_auxiliary(
                self.t,c,self.worlds,self.settings['chunk'])['H_occ_scaled'] if self.aux_coefficient else 0.
            contribution=self.aux_coefficient*metric*(-1 if aux=='smoothness' else 1)
            self._put(self.verified,key,dict(J=utility+contribution,utility=utility,
                reward=float(flow['reward'].mean()),observations=float(flow['observations'].mean()),
                deadline_probability=float(flow['stop_time_distribution'][:,-1].mean()),
                coefficient=self.aux_coefficient,auxiliary_metric=metric,auxiliary_contribution=contribution))
        result=self.verified[key]
        if J is not None and abs(result['J']-J)>1e-9:raise ValueError('Regularized forward/backward mismatch')
        return result


def adam_init(s,o,masks,phase,steps):
    import jax
    c=s['working'];z,reference,_=routing.coordinates(c,s['settings']['boundary_logit_floor'])
    candidate=routing.decode(z,reference,masks,c)
    if not np.allclose(pack(candidate),pack(c),atol=1e-14,rtol=0):
        o.score(candidate);o.confirm(candidate);o.accepted(candidate,phase+'_finite_logit_lift',move=s['move'])
        s['working']=candidate
    o.phase=phase
    s['adam']=dict(z=z,reference=reference,masks=masks,step=0,steps=steps,phase=phase,
        m=jax.tree_util.tree_map(np.zeros_like,z),v=jax.tree_util.tree_map(np.zeros_like,z),
        protected_output_start=c.q.copy() if hasattr(c,'router') else None)


def adam_step(s,o):
    import jax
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
    candidate=routing.decode(z,a['reference'],a['masks'],s['working'])
    for old,new,mask in zip(jax.tree_util.tree_leaves(a['reference']),
        jax.tree_util.tree_leaves(routing.physical(candidate)),jax.tree_util.tree_leaves(a['masks'])):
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


def prepare_trial(s,o):
    if s['stage']!='new_move' or s['move']>=s['settings']['plan_moves']:return
    old=s.get('reward_auxiliary')
    if old and old['move']==s['move']:return
    cfg=s['settings']['reward_routing'];calls=o.budget.values
    coeff=coefficient(cfg['peak'],calls,s['settings']['evaluations'])
    s['reward_auxiliary']=dict(move=s['move'],coefficient=coeff,call_start=calls,
        intended_zero_at_call=.6*s['settings']['evaluations'])
    o.aux_coefficient=coeff;o.kernels['set_coefficient'](coeff)
    o.cache={};o.verified={};o.details_cache={};o.bestJ=-np.inf
    o.current=o.best=s['incumbent'];o.score(s['incumbent'])


def run_function(kind,peak):
    from model_jax.fsc_disjoint import run_function as baseline
    # Exact legacy optimizer execution for the two unregularized controls.
    if peak==0 and kind in ('lookup','neural_numeric'):return baseline(kind)
    from model_jax import fsc_tabu_continuation as native
    from model_jax.fsc_neural_routing import plan_pool as neural_pool
    namespace=dict(vars(native),Controller=Controller,pack=key_array,plan_key=plan_key,
        plan_pool=neural_pool if kind=='neural_numeric' else plan_pool,
        install_plan=routing.install_plan,masks_for=routing.masks_for,
        _adam_init=adam_init,_adam_step=adam_step)
    for f in (native.advance,native.run):
        tree=ast.parse(textwrap.dedent(inspect.getsource(f)))
        exec(compile(tree,native.__file__+'::reward_routing','exec'),namespace)
    advance=namespace['advance']
    def step(s,o):
        refresh_training_bank(s,o)
        if peak>0:prepare_trial(s,o)
        elif s['stage']=='new_move':
            s['reward_auxiliary']=dict(move=s['move'],coefficient=0.,call_start=o.budget.values)
        old=len(s['trials']);advance(s,o)
        if len(s['trials'])>old and s['trials'][-1]['status']=='completed':
            trial=s['trials'][-1];trial['auxiliary_schedule']=dict(s['reward_auxiliary'])
            trial['auxiliary_schedule']['call_end']=o.budget.values
            trial['training_bank_generation']=s.get('training_bank_generation',0)
    namespace['advance']=step
    return namespace['run']
