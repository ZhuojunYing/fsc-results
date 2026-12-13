"""s means STOP throughout this module. No hidden history or continuous carry."""
import hashlib
import numpy as np
from noisy_fsc_k4.controllers import initial as legacy_initial

VARIANTS=('A','B','C','D')


def factor(pi):
    sample=pi[:,:3].sum(-1);stop=pi[:,3:].sum(-1)
    p=np.divide(pi[:,:3],sample[:,None],out=np.full_like(pi[:,:3],1/3),where=sample[:,None]>0)
    d=np.divide(pi[:,3:],stop[:,None],out=np.full_like(pi[:,3:],1/3),where=stop[:,None]>0)
    return stop,p,d


def fingerprint(c):return hashlib.sha256(b''.join(x.tobytes() for x in (c.pi,c.parameters,c.tau))).hexdigest()


def initial(t,K,seed,variant,rule):
    if variant not in VARIANTS:raise ValueError('Primary variants are A-D only')
    base=legacy_initial(t,K,seed,'quadratic',rule)
    if not np.all(base.pi>0):raise ValueError('Matched random initialization must be strictly interior; no silent floor')
    stop,p,d=factor(base.pi)
    if variant in ('C','D'):p=np.full_like(p,1/3)
    if variant=='D':stop=np.full_like(stop,.05)
    if variant in ('A','B'):pi=base.pi.copy()
    else:pi=np.c_[(1-stop[:,None])*p,stop[:,None]*d]
    c=base.replace(pi=pi,q_override=base.q)
    return c,dict(seed=seed,variant=variant,legacy_hash=fingerprint(base),initial_hash=fingerprint(c),
        router_sha256=hashlib.sha256(c.parameters.tobytes()).hexdigest(),deadline_sha256=hashlib.sha256(c.tau.tobytes()).hexdigest(),
        stop=stop.tolist(),p=p.tolist(),d=d.tolist(),pi=pi.tolist(),first_arm=p[0].tolist(),
        namespace=[seed,K,t.nodes,t.B,981170],router_namespace=[seed,K,t.nodes,981176],
        boundary='Positive finite-logit primary initialization; zero-mass legacy first fallback remains uniform')


def encode(c,variant,floor=1e-5):
    # Match the historical conversion exactly: replace EXACT zeros only, then
    # normalize. Positive entries, however small, are never clamped to 1e-5.
    def lift(x):
        x=np.where(x==0,floor,x);return x/x.sum(-1,keepdims=True)
    pi=lift(c.pi);tau=lift(c.tau);stop,p,d=factor(pi);original_stop,original_p,original_d=factor(c.pi)
    ref=dict(pi=c.pi.copy(),tau=c.tau.copy(),router=c.parameters.copy(),stop=original_stop,
        cont=c.pi[:,:3].sum(-1),p=original_p,d=original_d)
    z=dict(pi=np.log(pi),tau=np.log(tau),router=c.parameters.copy()) if variant=='A' else dict(
        stop=np.log(stop)-np.log(pi[:,:3].sum(-1)),p=np.log(p),d=np.log(d),router=c.parameters.copy(),tau=np.log(tau))
    return z,ref


def masks(c,variant,physical=None):
    pi,router,tau=(np.zeros_like(x,bool) for x in (c.pi,c.parameters,c.tau)) if physical is None else physical
    if variant=='A':return dict(pi=pi,router=router,tau=tau)
    if not np.array_equal(pi.any(-1),pi.all(-1)):raise ValueError('Granular six-way protection is not equivalent to freezing a single factor')
    row=pi.all(-1)
    return dict(stop=row,p=np.broadcast_to(row[:,None],(c.K,3)).copy(),d=np.broadcast_to(row[:,None],(c.K,3)).copy(),router=router,tau=tau)


def physical(z,ref,mask,variant,xp=np):
    def sm(x):
        y=xp.exp(x-xp.max(x,-1,keepdims=True));return y/y.sum(-1,keepdims=True)
    if variant=='A':
        pi=xp.where(mask['pi'],xp.asarray(ref['pi']),sm(z['pi']));mass=pi[0,:3].sum()
        first=xp.where(mass>0,pi[0,:3]/xp.where(mass>0,mass,1.),xp.full(3,1/3))
    else:
        stop=xp.exp(-xp.logaddexp(0.,-z['stop']));cont=xp.exp(-xp.logaddexp(0.,z['stop']))
        stop=xp.where(mask['stop'],xp.asarray(ref['stop']),stop);cont=xp.where(mask['stop'],xp.asarray(ref['cont']),cont)
        p=xp.where(mask['p'],xp.asarray(ref['p']),sm(z['p']));d=xp.where(mask['d'],xp.asarray(ref['d']),sm(z['d']))
        pi=xp.concatenate([cont[:,None]*p,stop[:,None]*d],-1)
        fixed=mask['stop']&xp.all(mask['p'],-1)&xp.all(mask['d'],-1)
        pi=xp.where(fixed[:,None],xp.asarray(ref['pi']),pi);first=p[0]
    return dict(pi=pi,first=first,router=xp.where(mask['router'],xp.asarray(ref['router']),z['router']),
        tau=xp.where(mask['tau'],xp.asarray(ref['tau']),sm(z['tau'])))


def decode(z,ref,mask,c,variant):
    v=physical(z,ref,mask,variant)
    if not all(np.isfinite(x).all() for x in z.values()):raise ValueError('Finite actor/router logits required')
    out=c.replace(pi=v['pi'],parameters=v['router'],tau=v['tau'])
    if variant!='A' and np.any(out.pi[:,:3].sum(-1)==0):raise ValueError('Finite factorized logits underflowed; no extra initial-policy fallback is granted')
    return out
