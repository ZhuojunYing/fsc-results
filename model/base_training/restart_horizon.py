"""Horizon-aware native K2 kernels/oracle for restart reliability, no policy inputs.

The historical T4 optimizer remains the default. T10 shares the exact tabu move
state machine, with matching finite-horizon gradients and independent audits.
"""
from functools import lru_cache
import time
import numpy as np
from model.base_training.bandit2 import Task,action_table,evaluate
from model.reward_support import REWARDS as EIGHT
from model.base_training.budget import pack
from model.base_training.exact_rows import Oracle as NativeOracle,masks_for


def task_for_horizon(horizon=4,cost=.05):
    if not isinstance(horizon,int) or not 1<=horizon<=10:raise ValueError('Integer observation horizon1..10 required')
    return Task(EIGHT,max_observations=horizon,opportunity=float(cost),mandatory_first_sample=True)


@lru_cache(maxsize=10)
def functions(horizon):
    """Float64 original shared-q policy, mandatory first sample and post-q deadline."""
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    task=task_for_horizon(horizon);states=jnp.asarray(task.states);prior=jnp.asarray(task.prior);likelihood=jnp.asarray(task.likelihood)
    def loss(x,cost):
        pi=x[:8].reshape(2,4);q=x[8:72].reshape(2,2,8,2);tau=x[72:].reshape(2,2)
        kernel=jnp.einsum('sib,mibn->simn',likelihood,q);V=states@tau.T
        for depth in range(horizon-1,-1,-1):
            p=pi
            if depth==0:
                mass=pi[0,:2].sum()
                arms=jnp.where(mass>0,pi[0,:2]/jnp.where(mass>0,mass,1.),.5)
                p=pi.at[0].set(jnp.r_[arms,jnp.zeros(2)])
            V=states@p[:,2:].T+jnp.einsum('mi,sim->sm',p[:,:2],jnp.einsum('simn,sn->sim',kernel,V)-cost)
        return -(prior@V[:,0])
    def value(x):return loss(x,np.float64(.05))
    def full(logits,reference,masks):
        arrays=[jnp.where(mask,ref,jax.nn.softmax(z,-1)) for z,ref,mask in zip(logits,reference,masks)]
        return value(jnp.concatenate([x.ravel() for x in arrays]))
    def components(x,cost):
        N=jax.grad(loss,1)(x,cost)
        return -loss(x,cost)+cost*N,N
    return dict(value=jax.jit(value),vg=jax.jit(jax.value_and_grad(value)),
        full_vg=jax.jit(jax.value_and_grad(full)),components=jax.jit(components))


class HorizonOracle(NativeOracle):
    """Reuse verified native bookkeeping; only task and gradient horizon differ."""
    def __init__(self,c,settings,budget,observer=None):
        horizon=settings.get('horizon',4)
        if settings['coordinates']!='native':raise ValueError('Horizon-aware restart search supports native coordinates only')
        functions(horizon)  # Enable float64 before Adam logits/moments are made.
        self.t=task_for_horizon(horizon);self.settings=settings;self.budget=budget;self.observer=observer
        self.cache={};self.verified={};self.cache_hits=0;self.current=c;self.best=c;self.bestJ=-np.inf
        self.best_phase='initial';self.details_cache={};self.phase='initial';self.events=[]
        self.confirm(c);self.consider(c,self.verified[pack(c).tobytes()]['J'])

    def gradient(self,c):
        self._charge(True);value,g=functions(self.t.T)['vg'](pack(c));J=-float(value);g=-np.asarray(g)
        if not np.isfinite(J) or not np.isfinite(g).all():raise ValueError('Nonfinite horizon-aware JAX gradient')
        key=pack(c).tobytes()
        if key in self.cache and abs(self.cache[key]-J)>1e-9:raise ValueError('Horizon gradient/NumPy mismatch')
        self.cache[key]=J;self.budget.record(self.phase,J,best_verified_J=self.bestJ,kind='value_and_gradient',verification_complete=False)
        event=self.budget.history[-1];self.consider(c,J)
        event.update(best_verified_J=self.bestJ,objective_evaluations=self.budget.values,seconds=self.budget.elapsed,verification_complete=key in self.verified)
        return J,g


def scalar_forward(task,c):
    """Exact independent scalar DP over (world, node, seen arms), no path pruning.

    Aggregation is exact for a stationary FSC and avoids exponential history
    materialization at T10. Explicit enumeration is retained in small-T tests.
    """
    reward=N=revisits=0.;stop=np.zeros(task.T+1);choice=np.zeros(2)
    for world,indices,prior in zip(task.states,task.obs_idx,task.prior):
        mass={(0,0):float(prior)}
        for depth in range(task.T+1):
            next_mass={}
            for (node,seen),weight in mass.items():
                if depth==task.T:
                    for arm in (0,1):
                        flow=weight*c.tau[node,arm];reward+=flow*world[arm];choice[arm]+=flow;stop[depth]+=flow
                    continue
                p=action_table(task,c,depth)[node]
                for arm in (0,1):
                    terminal=weight*p[2+arm];reward+=terminal*world[arm];choice[arm]+=terminal;stop[depth]+=terminal
                    flow=weight*p[arm];N+=flow;revisits+=flow*bool(seen & (1<<arm))
                    for dest,prob in enumerate(c.q[node,arm,indices[arm]]):
                        key=(dest,seen | (1<<arm));next_mass[key]=next_mass.get(key,0.)+flow*prob
            mass=next_mass
    return dict(J=reward-task.opportunity*N,reward=reward,observations=N,expected_revisits=revisits,
        stop_time_distribution=stop,terminal_choice_probabilities=choice)


def exact_audit(c,horizon):
    from model.base_training.initial_update import embedded,evaluate as independent
    t=task_for_horizon(horizon);a=evaluate(t,c);b=independent(t,embedded(c));d=scalar_forward(t,c)
    errors=[]
    for k in ('J','reward','observations','expected_revisits','stop_time_distribution','terminal_choice_probabilities'):
        errors.extend([float(np.max(np.abs(np.asarray(a[k])-x[k]))) for x in (b,d)])
    f=functions(horizon);errors.append(abs(a['J']+float(f['value'](pack(c)))))
    R,N=f['components'](pack(c),np.float64(.05));errors.extend([abs(float(R)-a['reward']),abs(float(N)-a['observations'])])
    if max(errors)>1e-9 or abs(a['J']-a['reward']+.05*a['observations'])>1e-10 or abs(t.reward_norm-1.5625)>1e-12:
        raise ValueError('Horizon-aware exact controller audit failed')
    if abs(np.sum(a['stop_time_distribution'])-1)>1e-10 or not 1-1e-10<=a['observations']<=horizon+1e-10:
        raise ValueError('Horizon/mandatory-first/termination accounting failed')
    return dict(J=float(a['J']),reward=float(a['reward']),observations=float(a['observations']),expected_revisits=float(a['expected_revisits']),
        normalized_terminal_reward=float(a['reward']/t.reward_norm),sampling_cost=.05*float(a['observations']),
        deadline_probability=float(a['stop_time_distribution'][-1]),initial_sampling_mass=float(c.pi[0,:2].sum()),
        initial_sample_probabilities=action_table(t,c,0)[0,:2].tolist(),
        simplex_residual=float(max(np.max(np.abs(x.sum(-1)-1)) for x in (c.pi,c.q,c.tau))),max_independent_error=max(errors))


def warmup(c,settings):
    import jax.numpy as jnp
    started=time.monotonic();horizon=settings['horizon'];f=functions(horizon)
    f['vg'](pack(c))[0].block_until_ready()
    with np.errstate(divide='ignore'):z=tuple(jnp.asarray(np.log(x)) for x in (c.pi,c.q,c.tau))
    f['full_vg'](z,tuple(jnp.asarray(x) for x in (c.pi,c.q,c.tau)),masks_for(c))[0].block_until_ready()
    return dict(seconds=time.monotonic()-started,excluded_from_search_clock=True,objective_calls=2,horizon=horizon,
        scope='same fresh initialization; compilation only, no optimizer update')
