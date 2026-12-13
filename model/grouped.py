"""Exact grouped world DP. Never construct a [world,arm,K,K] transition.

Padded reward groups have zero-weight entries; destinations are NEVER truncated.
Training-world duplicates are represented by their exact empirical weights.
"""
import numpy as np


def groups(obs):
    obs=np.asarray(obs,int)
    indices=[[np.flatnonzero(obs[:,a]==r) for r in range(8)] for a in range(3)]
    size=max(1,max(map(len,[x for arm in indices for x in arm])))
    # A few shape buckets keep fresh minibatches from recompiling every update.
    size=next((b for b in (8,16,32,64,128,256,512) if b>=size),size)
    ids=np.zeros((3,8,size),np.int32);mask=np.zeros_like(ids,float)
    for a in range(3):
        for r,x in enumerate(indices[a]):ids[a,r,:len(x)]=x;mask[a,r,:len(x)]=1
    return ids,mask


def backward(V,G,sampling,ids,mask,xp=np):
    out=xp.zeros_like(V)
    for a in range(3):
        for r in range(8):
            ix=ids[a,r];values=(V[ix]@G[:,a,r,:].T)*sampling[None,:,a]*mask[a,r,:,None]
            if xp is np:np.add.at(out,ix,values)
            else:out=out.at[ix].add(values)
    return out


def advance(rho,G,sampling,ids,mask):
    out=np.zeros_like(rho)
    for a in range(3):
        for r in range(8):
            ix=ids[a,r];values=((rho[ix]*sampling[None,:,a])@G[:,a,r,:])*mask[a,r,:,None]
            np.add.at(out,ix,values)
    return out


def forward(t,c,first,worlds,*,joint=False,**unused):
    worlds=np.asarray(worlds);unique,inverse=np.unique(worlds,axis=0,return_inverse=True)
    obs=t.observations(unique);pay=t.payoffs(unique);ids,mask=groups(obs);G=np.asarray(c.q)
    if G.shape!=(c.K,3,8,c.K) or not np.isfinite(G).all() or np.any(G<0) or np.max(abs(G.sum(-1)-1))>1e-10:raise ValueError('Invalid grouped integrated router')
    for label,prob,shape in (('ordinary',c.pi,(c.K,6)),('deadline',c.tau,(c.K,3)),('first',np.asarray(first),(3,))):
        if np.shape(prob)!=shape or not np.isfinite(prob).all() or np.any(prob<0) or np.max(abs(np.sum(prob,axis=-1)-1))>1e-10:raise ValueError('Invalid '+label+' policy')
    rho=sum(first[a]*G[0,a,obs[:,a],:] for a in range(3))
    reward=np.zeros(len(unique));N=np.ones(len(unique));pmf=np.zeros((len(unique),t.T+1));D=[]
    for depth in range(1,t.T+1):
        D.append(rho.copy());head=c.tau if depth==t.T else c.pi[:,3:]
        terminal=rho@head;reward+=(terminal*pay).sum(-1);pmf[:,depth]=terminal.sum(-1)
        if depth<t.T:N+=rho@c.pi[:,:3].sum(-1);rho=advance(rho,G,c.pi[:,:3],ids,mask)
    if np.max(abs(pmf.sum(1)-1))>1e-10:raise ValueError('Grouped termination mass differs')
    reward=reward[inverse];N=N[inverse];utility=reward-t.opportunity*N
    counts=np.bincount(inverse,minlength=len(unique));weights=counts/len(worlds)
    stage=np.zeros((t.T+1,len(unique),c.K));stage[0,:,0]=1;stage[1:]=D
    occupancy=np.einsum('twk,w->tk',stage,weights)
    out=dict(reward=reward,observations=N,utility=utility,stop_time_distribution=pmf[inverse],occupancy=occupancy,
        population=dict(reward=float(reward.mean()),observations=float(N.mean()),J=float(utility.mean())))
    if joint:out.update(joint=stage*weights[None,:,None],worlds=unique,weights=weights)
    return out


def objective(pi,G,tau,pay,obs,ids,mask,cost,T,weights,xp,first=None):
    if first is None:
        first=pi[0,:3]/xp.where(pi[0,:3].sum()>0,pi[0,:3].sum(),1.)
        first=xp.where(pi[0,:3].sum()>0,first,xp.ones(3)/3)
    immediate=pay@pi[:,3:].T-cost*pi[:,:3].sum(-1)[None,:]
    def step(V,_):return immediate+backward(V,G,pi[:,:3],ids,mask,xp),None
    import jax
    V,_=jax.lax.scan(jax.checkpoint(step),pay@tau.T,None,length=T-1)
    arrival=sum(first[a]*G[0,a,obs[:,a],:] for a in range(3))
    return -xp.sum((-cost+xp.sum(arrival*V,-1))*weights)/xp.sum(weights)


def feature_functions(t, worlds, actions):
    import jax
    import jax.numpy as j

    obs = t.observations(worlds)
    ids, mask = groups(obs)
    pay = j.asarray(t.payoffs(worlds))
    weights = j.ones(len(worlds))

    def loss(z, G, arm, continuation, terminal, tau):
        pi, first = actions(z, arm, continuation, terminal, j)
        return objective(pi, G, tau, pay, j.asarray(obs), j.asarray(ids), j.asarray(mask),
                         t.opportunity, t.T, weights, j, first=first)

    def flow(z, G, arm, continuation, terminal, tau):
        from types import SimpleNamespace

        pi, first = actions(z, arm, continuation, terminal)
        c = SimpleNamespace(K=len(pi), pi=pi, q=G, tau=tau)
        result = forward(t, c, first, worlds)["population"]
        return np.array([result["reward"], result["observations"], result["J"]])

    return dict(vg=jax.jit(jax.value_and_grad(loss)), value=jax.jit(loss), flow=flow)
