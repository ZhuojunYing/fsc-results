"""Exact update counts, independent sampling-block Adam age, no tabu proposals."""
import copy
import math
import numpy as np
from noisy_fsc_initialization import policy
from model_jax.fsc_disjoint import forward, training_bank

VARIANTS = ('D', 'U', 'W20', 'W50', 'G')


def budget(settings):
    calls = int(settings['evaluations'])
    if calls < 20000:
        raise ValueError('Primary pilots retain the full >=20,000-call allowance')
    steps = (calls - 2) // 3
    return dict(steps=steps, calls=2+3*steps, allowance=calls,
                convention='Two initial value/check calls; each update charges one value+gradient, one current forward check, and one candidate forward value')


def alpha(variant, step, steps):
    if variant not in VARIANTS or not 0 <= step <= steps:
        raise ValueError('Registered variant and update number required')
    if variant == 'D':return 1.
    if variant == 'U':return 0.
    if variant in ('W20', 'W50'):
        return float(step > math.floor((.2 if variant == 'W20' else .5)*steps))
    return float(np.clip((step/steps-.2)/.3, 0., 1.))


def checkpoints(steps, milestones, allowance):
    result = {0, steps}
    result.update(math.ceil(p*steps) for p in (0, .01, .05, .1, .2, .3, .5, .75, 1.))
    for fraction in (.2, .5):
        boundary = math.floor(fraction*steps)
        result.update((boundary, min(steps, boundary+1)))
    result.update(min(steps, max(0, (int(c)-2)//3)) for c in milestones if c <= allowance)
    return sorted(result)


def eligible_from(steps):
    # Common control window starts with W50's first released update.
    return math.floor(.5*steps)+1


def joint_tables(z, fraction, xp=np):
    def softmax(x):
        e=xp.exp(x-xp.max(x, -1, keepdims=True));return e/e.sum(-1, keepdims=True)
    raw=softmax(z['p']);p=(1-fraction)*xp.full_like(raw, 1/3)+fraction*raw
    stop=xp.exp(-xp.logaddexp(0., -z['stop']));cont=xp.exp(-xp.logaddexp(0., z['stop']))
    return dict(pi=xp.concatenate((cont[:,None]*p, stop[:,None]*softmax(z['d'])), -1),
                tau=softmax(z['tau']), p=p, underlying_p=raw, stop=stop, first=p[0])


def controller(base, z, fraction):
    values=joint_tables(z, fraction)
    if not all(np.isfinite(v).all() for v in z.values()):raise ValueError('Nonfinite direct-Adam coordinates')
    if np.any(values['pi'][:,:3].sum(-1)==0):raise ValueError('Sampling mass underflow; no extra initial policy is introduced')
    return base.replace(pi=values['pi'], tau=values['tau'], parameters=z['router'])


def loss_factory(t, base, worlds):
    import jax
    import jax.numpy as jnp
    if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
    def loss(z, fraction, obs, R):
        v=joint_tables(z, fraction, jnp);G=base.integrate(z['router'], base.rule, jnp)
        kernels=jnp.stack([G[:,i,obs[:,i],:].transpose(1,0,2) for i in range(3)], 1)
        transition=jnp.einsum('mi,wimn->wmn', v['pi'][:,:3], kernels)
        immediate=R@v['pi'][:,3:].T-t.opportunity*v['pi'][:,:3].sum(-1)[None,:]
        def update(V, _):return immediate+jnp.einsum('wmn,wn->wm',transition,V), None
        V,_=jax.lax.scan(update,R@v['tau'].T,None,length=t.T-1)
        first=jnp.einsum('i,win->wn',v['first'],kernels[:,:,0,:])
        return -jnp.mean(-t.opportunity+jnp.sum(first*V,-1))
    value=jax.jit(loss);gradient=jax.jit(jax.value_and_grad(loss))
    def bind(bank):
        obs=jnp.asarray(t.observations(bank));R=jnp.asarray(t.payoffs(bank))
        return dict(value=lambda z,a:value(z,a,obs,R), vg=lambda z,a:gradient(z,a,obs,R), bind=bind)
    return bind(worlds)


def init(z):
    return dict(z=copy.deepcopy(z), m={k:np.zeros_like(v) for k,v in z.items()},
                v={k:np.zeros_like(v) for k,v in z.items()}, age={k:0 for k in z},
                step=0, calls=0, gradients=0, optimization_seconds=0., compile_seconds=0.,
                diagnostic_seconds=0., diagnostic_calls=0, IO_seconds=0., wall_seconds=0., checkpoints=[], numerics=[], bank_generation=0)


def adam(state, gradients, rate, sample_active=True):
    """Frozen sampling coordinates AND moments/age are bitwise unchanged."""
    for key, g in gradients.items():
        if key=='p' and not sample_active:continue
        g=np.asarray(g)
        if not np.isfinite(g).all():raise ValueError('Nonfinite gradient')
        age=state['age'][key]+1
        state['m'][key]=.9*state['m'][key]+.1*g
        state['v'][key]=.999*state['v'][key]+.001*g*g
        state['z'][key]-=rate*(state['m'][key]/(1-.9**age))/(np.sqrt(state['v'][key]/(1-.999**age))+1e-8)
        state['age'][key]=age


def bank_at(t, settings, completed, refresh_updates):
    generation=completed//refresh_updates if settings.get('refresh_training_worlds') else 0
    worlds,digest=training_bank(t,settings,generation)
    return worlds, generation, digest


def update(t, base, state, kernels, worlds, variant, steps, rate):
    step=state['step']+1;fraction=alpha(variant,step,steps)
    current=controller(base,state['z'],fraction)
    value,g=kernels['vg'](state['z'],fraction)
    check=float(forward(t,current,worlds)['utility'].mean())
    if abs(-float(value)-check)>1e-9:raise ValueError('Current gradient/independent forward mismatch')
    adam(state,g,rate,sample_active=fraction>0)
    candidate=controller(base,state['z'],fraction)
    score=float(forward(t,candidate,worlds)['utility'].mean())
    if not np.isfinite(score):raise ValueError('Nonfinite candidate utility')
    state.update(step=step,calls=state['calls']+3,gradients=state['gradients']+1,alpha=fraction,last_training_utility=score)
    return candidate
