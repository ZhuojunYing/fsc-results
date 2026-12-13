"""Archived feature scores and objective; explicit first-arm probabilities."""
from contextlib import contextmanager
import hashlib
import numpy as np

MODES={'S':('s',),'P':('p',),'PS':('p','s')}


def table_digest(c,data,d):
    return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in
        dict(router=c.parameters,G=c.q,B=data['B'],arm=data['arm'],stop=data['stop'],d=d,tau=c.tau,worlds=data['worlds']).items()}


def tables(old,c,data,z):
    from noisy_fsc_initialization.policy import factor
    if z['p'].shape!=(5,) or z['s'].shape!=(6,) or not all(np.isfinite(v).all() for v in z.values()):
        raise ValueError('Exact finite five/six-weight historical actor required')
    p,s,cont=old.features.probabilities(z,data['arm'],data['stop']);d=factor(c.pi)[2]
    pi=np.c_[cont[:,None]*p,s[:,None]*d]
    if not np.isfinite(pi).all() or abs(pi.sum(-1)-1).max()>1e-12:raise ValueError('Invalid actor table')
    candidate=c.replace(pi=pi,q_override=c.q)
    return candidate,dict(p=p,s=s,cont=cont,d=d,first=p[0].copy(),tau=c.tau)


def forward(t,c,first,worlds,chunk=64):
    """Independent physical NumPy flow; explicit mandatory-first arm table."""
    worlds=np.asarray(worlds);obs=t.observations(worlds);pay=t.payoffs(worlds)
    rewards=[];numbers=[];stops=[];occupancy=np.zeros((t.T+1,c.K))
    for start in range(0,len(worlds),chunk):
        x=obs[start:start+chunk];R=pay[start:start+chunk];size=len(x)
        rho=np.zeros((size,c.K));transition=np.zeros((size,c.K,c.K))
        for arm in range(3):
            g=c.q[:,arm,x[:,arm],:].transpose(1,0,2)
            transition+=c.pi[None,:,arm,None]*g;rho+=first[arm]*c.q[0,arm,x[:,arm],:]
        r=np.zeros(size);N=np.ones(size);pmf=np.zeros((size,t.T+1))
        for depth in range(1,t.T+1):
            occupancy[depth]+=rho.sum(0)
            terminal=rho@(c.tau if depth==t.T else c.pi[:,3:]);r+=(terminal*R).sum(-1);pmf[:,depth]=terminal.sum(-1)
            if depth<t.T:N+=rho@c.pi[:,:3].sum(-1);rho=np.einsum('wm,wmn->wn',rho,transition,optimize=True)
        if abs(pmf.sum(-1)-1).max()>1e-10 or N.min()<1-1e-10 or N.max()>t.T+1e-10:
            raise ValueError('Mandatory-first/deadline/mass accounting failed')
        rewards.append(r);numbers.append(N);stops.append(pmf)
    r=np.concatenate(rewards);N=np.concatenate(numbers);pmf=np.concatenate(stops)
    return dict(reward=r,observations=N,utility=r-t.opportunity*N,stop_time_distribution=pmf,
        occupancy=occupancy/len(worlds),population=dict(reward=float(r.mean()),observations=float(N.mean()),J=float((r-t.opportunity*N).mean())))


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
    from noisy_fsc_initialization.policy import factor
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
