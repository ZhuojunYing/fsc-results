"""Opt-in external first-observation transition; native FSC implementation unchanged."""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from model.base_training.bandit2 import Controller,Task,simplex,action_table,exact_metrics


@dataclass(frozen=True)
class InitialController:
    ordinary: Controller
    q_initial: np.ndarray
    initial_sample_probs: np.ndarray | None = None
    def __post_init__(self):
        q=simplex(self.q_initial,'q_initial').copy()
        if q.shape!=(2,self.ordinary.q.shape[2],self.ordinary.K):raise ValueError('q_initial must have shape [2,B,K]')
        q.setflags(write=False);object.__setattr__(self,'q_initial',q)
        if self.initial_sample_probs is not None:
            x=simplex(self.initial_sample_probs,'initial_sample_probs').copy()
            if x.shape!=(2,):raise ValueError('Two initial arm probabilities required')
            x.setflags(write=False);object.__setattr__(self,'initial_sample_probs',x)
    @property
    def K(self):return self.ordinary.K
    def save(self,path):
        extra={} if self.initial_sample_probs is None else dict(initial_sample_probs=self.initial_sample_probs)
        np.savez_compressed(path,pi=self.ordinary.pi,q=self.ordinary.q,tau=self.ordinary.tau,q_initial=self.q_initial,**extra)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            return cls(Controller(f['pi'],f['q'],f['tau']),f['q_initial'],f['initial_sample_probs'] if 'initial_sample_probs' in f else None)


def embedded(c):return InitialController(c,c.q[0])


def policy(task,c,t):
    p=action_table(task,c.ordinary,t)
    if t==0 and c.initial_sample_probs is not None:
        if not task.mandatory_first_sample:raise ValueError('Separate initial arms require mandatory sampling')
        p=p.copy();p[0]=np.r_[c.initial_sample_probs,0.,0.]
    return p


def kernel(task,c,t):
    c.ordinary.validate_task(task)
    q=c.ordinary.q if t else np.broadcast_to(c.q_initial,c.ordinary.q.shape)
    return np.einsum('sib,mibn->simn',task.likelihood,q)


def evaluate(task,c,tol=1e-10):
    """Forward seen-mask bookkeeping and independent backward recursion, raw units."""
    V=np.empty((task.T+1,task.S,c.K));V[-1]=task.states@c.ordinary.tau.T
    for t in range(task.T-1,-1,-1):
        p=policy(task,c,t);future=np.einsum('simn,sn->sim',kernel(task,c,t),V[t+1])
        V[t]=task.states@p[:,2:].T+np.einsum('mi,sim->sm',p[:,:2],future-task.opportunity)
    rho=np.zeros((task.T+1,task.S,c.K));rho[0,:,0]=task.prior
    seen=np.zeros((4,task.S,c.K));seen[0,:,0]=task.prior
    stop=np.zeros(task.T+1);choice=np.zeros(2);samples=np.zeros(2);reward=0.;revisits=0.;later_node0=0.
    context=np.zeros((2,c.K,2,task.B));later_node0_sampling=0.
    for t in range(task.T):
        p=policy(task,c,t);k=kernel(task,c,t)
        terminal=rho[t]@p[:,2:];stop[t]=terminal.sum();choice+=terminal.sum(0);reward+=float((terminal*task.states).sum())
        samples+=np.einsum('sm,mi->i',rho[t],p[:,:2])
        context[int(t>0)]+=np.einsum('sm,mi,sib->mib',rho[t],p[:,:2],task.likelihood)
        if t>0:
            later_node0+=rho[t,:,0].sum();later_node0_sampling+=rho[t,:,0].sum()*p[0,:2].sum()
        nxt=np.zeros_like(seen)
        for mask in range(4):
            for arm in range(2):
                flow=seen[mask]*p[None,:,arm]
                if mask&(1<<arm):revisits+=flow.sum()
                nxt[mask|(1<<arm)]+=np.einsum('sm,smn->sn',flow,k[:,arm])
        seen=nxt;rho[t+1]=seen.sum(0)
        if not np.isclose(rho[t+1].sum()+stop[:t+1].sum(),1.,atol=tol):raise ValueError('Probability conservation failed')
    terminal=rho[-1]@c.ordinary.tau;stop[-1]=terminal.sum();choice+=terminal.sum(0);reward+=float((terminal*task.states).sum())
    N=float(samples.sum());J=reward-task.opportunity*N;back=float(task.prior@V[0,:,0])
    if abs(J-back)>tol or abs(stop.sum()-1)>tol or N>task.T+tol:raise ValueError('Exact evaluator consistency failed')
    discrepancy=.5*np.abs(c.q_initial-c.ordinary.q[0]).sum(-1)
    overlap=np.minimum(context[0,0],context[1,0])
    return dict(J=J,reward=reward,observations=N,expected_revisits=float(revisits),stop_time_distribution=stop,
        terminal_choice_probabilities=choice,samples_by_arm=samples,rho=rho,V=V,termination_probability=float(stop.sum()),
        deadline_choice_probability=float(stop[-1]),backward_forward_error=abs(J-back),
        ordinary_node0_sample_mass=float(c.ordinary.pi[0,:2].sum()),initial_sample_probs=policy(task,c,0)[0,:2],
        later_node0_decision_occupancy=float(later_node0),later_node0_sample_occupancy=float(later_node0_sampling),
        context_occupancy=context,initial_recurrent_TV=discrepancy,shared_tuple_overlap_mass=float(overlap.sum()),
        occupancy_weighted_initial_recurrent_TV=float((context[0,0]*discrepancy).sum()),
        **exact_metrics(task,reward,N,float(revisits)))


def enumerate_policy(task,initial,action,update,deadline):
    """Independent Python finite-world/history/tree evaluator; retains all positive mass."""
    reward=0.;N=0.;repeat=0.;stop=np.zeros(task.T+1);choice=np.zeros(2);histories=[]
    for world,prior in zip(task.states,task.prior):
        stack=[(initial,(),float(prior))]
        while stack:
            state,history,mass=stack.pop();t=len(history)
            p=np.r_[0.,0.,simplex(deadline(state,history),'deadline')] if t==task.T else simplex(action(state,history),'actions')
            if p.shape!=(4,):raise ValueError('Four physical actions required')
            if t==0 and task.mandatory_first_sample and p[2:].sum()!=0:raise ValueError('Initial policy must sample')
            histories.append(dict(world=world.tolist(),history=list(history),state=state,mass=mass,actions=p.tolist()))
            for arm in range(2):
                m=mass*p[2+arm];reward+=m*world[arm];choice[arm]+=m;stop[t]+=m
                if t==task.T or p[arm]==0:continue
                flow=mass*p[arm];N+=flow;repeat+=flow*any(a==arm for a,r in history)
                obs=float(world[arm]);distribution=update(state,history,arm,obs)
                if not np.isclose(sum(x[1] for x in distribution),1.,atol=1e-12):raise ValueError('Update mass mismatch')
                for dest,prob in distribution:
                    if prob>0:stack.append((dest,history+((arm,obs),),flow*prob))
    if abs(stop.sum()-1)>1e-10:raise ValueError('Enumerated termination mass failed')
    return dict(J=reward-task.opportunity*N,reward=reward,observations=N,expected_revisits=repeat,
        stop_time_distribution=stop,terminal_choice_probabilities=choice,histories=histories)


def independent(task,c):
    return enumerate_policy(task,0,lambda m,h:policy(task,c,len(h))[m],
        lambda m,h,a,r:list(enumerate((c.q_initial if not h else c.ordinary.q[m])[a,list(task.rewards).index(r)])),
        lambda m,h:c.ordinary.tau[m])


@lru_cache(maxsize=32)
def gradient_functions(rewards,p1,p2,T,K,mandatory,separate,lr):
    import jax
    jax.config.update('jax_enable_x64',True)
    import jax.numpy as jnp
    task=Task(rewards,p1,p2,T,0.,mandatory);states=jnp.asarray(task.states);prior=jnp.asarray(task.prior);L=jnp.asarray(task.likelihood)
    def loss(raw,cost):
        pi,q,tau=[jax.nn.softmax(x,-1) for x in raw[:3]];qi=jax.nn.softmax(raw[3],-1) if separate else q[0]
        V=states@tau.T
        for t in range(T-1,-1,-1):
            p=pi
            if t==0 and mandatory:p=pi.at[0].set(jnp.r_[jax.nn.softmax(raw[0][0,:2]),jnp.zeros(2)])
            qt=q if t else jnp.broadcast_to(qi,q.shape)
            future=jnp.einsum('sib,mibn,sn->sim',L,qt,V)
            V=states@p[:,2:].T+jnp.einsum('mi,sim->sm',p[:,:2],future-cost)
        return -(prior@V[:,0])
    vg=jax.jit(jax.value_and_grad(loss))
    @jax.jit
    def step(raw,m,v,count,cost,hold):
        val,g=jax.value_and_grad(loss)(raw,cost);n=count+1
        mm=tuple(jnp.where(mask,a,.9*a+.1*b) for a,b,mask in zip(m,g,hold))
        vv=tuple(jnp.where(mask,a,.999*a+.001*b*b) for a,b,mask in zip(v,g,hold))
        updated=tuple(jnp.where(mask,x,x-lr*(a/(1-.9**n))/(jnp.sqrt(b/(1-.999**n))+1e-8)) for x,a,b,mask in zip(raw,mm,vv,hold))
        return updated,mm,vv,n,val,jnp.sqrt(sum(jnp.sum(x*x) for x in g))
    return vg,step


def realize(raw):
    from model.base_training.bandit2 import softmax
    arrays=[softmax(x) for x in raw];ordinary=Controller(*arrays[:3])
    return InitialController(ordinary,arrays[3] if len(arrays)==4 else ordinary.q[0])


def permute(c,order):
    order=np.asarray(order);inverse=np.argsort(order)
    # The first action is external to label choice; return its exact distribution.
    mass=c.ordinary.pi[0,:2].sum()
    arms=c.initial_sample_probs if c.initial_sample_probs is not None else (c.ordinary.pi[0,:2]/mass if mass>0 else np.ones(2)/2)
    return InitialController(Controller(c.ordinary.pi[order],c.ordinary.q[order][:,:,:,order],c.ordinary.tau[order]),c.q_initial[:,:,order],arms),int(inverse[0])
