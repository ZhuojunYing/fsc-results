"""Archived feature scores and objective; explicit first-arm probabilities."""
from contextlib import contextmanager
import hashlib
import numpy as np

MODES={'S':('s',),'P':('p',),'PS':('p','s')}


def table_digest(c,data,d):
    return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in
        dict(router=c.parameters,G=c.q,B=data['B'],arm=data['arm'],stop=data['stop'],d=d,tau=c.tau,worlds=data['worlds']).items()}


def tables(old,c,data,z):
    from model.initialization import factor
    if z['p'].shape!=(5,) or z['s'].shape!=(6,) or not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError('Exact finite five/six-weight historical actor required')
    p,s,cont=old.features.probabilities(z,data['arm'],data['stop']);d=factor(c.pi)[2]
    pi=np.c_[cont[:,None]*p,s[:,None]*d]
    if not np.isfinite(pi).all() or abs(pi.sum(-1)-1).max()>1e-12:raise ValueError('Invalid actor table')
    candidate=c.replace(pi=pi,q_override=c.q)
    return candidate,dict(p=p,s=s,cont=cont,d=d,first=p[0].copy(),tau=c.tau)


def forward(t,c,first,worlds,chunk=64):
    """Forward population and occupancy with an explicit first-arm policy."""
    from model.evaluation import forward as propagate

    result = propagate(t, c, worlds, chunk, first=first, keep_occupancy=True)
    result["population"] = dict(reward=float(result["reward"].mean()),
                                observations=float(result["observations"].mean()),
                                J=float(result["utility"].mean()))
    return result


def kernel(old,t,c,data,initial,mode):
    """Stop gradients through frozen heads; all mathematics is archived code."""
    import jax
    import jax.numpy as jnp
    if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
    original=old.features.rule_kernel(t,c,data['worlds'],data['arm'],data['stop'])
    frozen={key:jnp.asarray(initial[key]) for key in initial if key not in MODES[mode]}
    def loss(z):
        weights={key:(z[key] if key in MODES[mode] else jax.lax.stop_gradient(frozen[key])) for key in initial}
        return original['value'](weights)
    return dict(value=jax.jit(loss),vg=jax.jit(jax.value_and_grad(loss)))


def assert_mask(old,c,data,initial,z,mode,before_hash):
    from model.initialization import factor
    if table_digest(c,data,factor(c.pi)[2])!=before_hash:raise ValueError('Frozen target changed')
    _,before=tables(old,c,data,initial);_,after=tables(old,c,data,z)
    for key in ('p','s'):
        if key not in MODES[mode]:
            np.testing.assert_array_equal(z[key],initial[key]);np.testing.assert_array_equal(after[key],before[key])


@contextmanager
def first_interface(old,first):
    """Use the archived simulator unchanged except its explicit first interface.

    Avoid recovering p by dividing a possibly underflowed continuation mass.
    No physical policy, terminal readout or RNG is otherwise changed.
    """
    namespace=old.measure.__globals__['simulate'].__globals__;original=namespace['action_table']
    def action(t,c,depth):
        if depth!=0:return original(t,c,depth)
        result=c.pi.copy();result[0]=np.r_[first,np.zeros(3)];return result
    namespace['action_table']=action
    try:yield
    finally:namespace['action_table']=original
