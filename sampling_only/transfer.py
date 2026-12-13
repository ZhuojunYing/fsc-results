"""Archived feature scores and objective; explicit first-arm probabilities."""
import numpy as np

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
