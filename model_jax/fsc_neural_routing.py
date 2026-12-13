"""Shared numerical-reward routing; the recurrent memory remains one K label.

The encoder sees only the current memory label, the sampled node label, and
the signed numerical reward divided by the largest reward magnitude. Hidden
activations are transient computations, never an additional recurrent state.
"""
from dataclasses import dataclass
import numpy as np
from model_jax.fsc_disjoint import Controller as TableController, initial as table_initial

PARAMETER_NAMES = ('memory_input','node_input','reward_input','hidden_bias','output','output_bias')


def routing_probabilities(parameters, rewards, *, xp=np):
    memory,node,reward_weight,bias,output,output_bias=parameters
    rewards=xp.asarray(rewards)
    scaled=rewards/xp.max(xp.abs(rewards))
    hidden=xp.tanh(memory[:,None,None,:]+node[None,:,None,:]
        +scaled[None,None,:,None]*reward_weight[None,None,None,:]+bias)
    logits=hidden@output+output_bias
    logits=logits-xp.max(logits,axis=-1,keepdims=True)
    exp=xp.exp(logits)
    return exp/xp.sum(exp,axis=-1,keepdims=True)


@dataclass(frozen=True,init=False)
class NeuralController(TableController):
    router: tuple
    rewards: tuple

    def __init__(self,pi,router,tau,rewards):
        router=tuple(np.asarray(a,dtype=np.float64).copy() for a in router)
        if len(router)!=6:raise ValueError('Six neural router parameter arrays required')
        K=len(pi);N=router[1].shape[0];H=router[0].shape[-1]
        expected=((K,H),(N,H),(H,),(H,),(H,K),(K,))
        if H<1 or any(a.shape!=shape or not np.isfinite(a).all() for a,shape in zip(router,expected)):
            raise ValueError('Invalid neural router parameter shapes or values')
        rewards=tuple(float(r) for r in rewards)
        if not rewards or not np.isfinite(rewards).all() or max(abs(r) for r in rewards)<=0:
            raise ValueError('Finite nonzero reward scale required')
        for a in router:a.setflags(write=False)
        object.__setattr__(self,'router',router);object.__setattr__(self,'rewards',rewards)
        super().__init__(pi,routing_probabilities(router,rewards),tau)

    def validate(self,t):
        super().validate(t)
        if self.rewards!=tuple(t.rewards):raise ValueError('Neural router reward support differs from task')

    def save(self,path):
        np.savez_compressed(path,pi=self.pi,q=self.q,tau=self.tau,
            routing_encoder=np.asarray('neural_numeric'),rewards=np.asarray(self.rewards),
            **dict(zip(PARAMETER_NAMES,self.router)))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['routing_encoder'])!='neural_numeric':raise ValueError('Unknown neural routing encoder')
            c=cls(f['pi'],tuple(f[k] for k in PARAMETER_NAMES),f['tau'],f['rewards'])
            saved=TableController(f['pi'],f['q'],f['tau'])
            if saved.q.shape!=c.q.shape or not np.allclose(c.q,saved.q,rtol=0,atol=1e-13):
                raise ValueError('Saved routing table does not match neural encoder')
            # Preserve the exported policy exactly across BLAS implementations;
            # recomputing the MLP may differ in its last floating-point bits.
            object.__setattr__(c,'q',saved.q)
            return c


def initial(t,K,seed,width=64):
    if not isinstance(width,int) or isinstance(width,bool) or width<1:
        raise ValueError('Positive integer encoder width required')
    # Pair action and deadline policies exactly with the lookup initialization.
    base=table_initial(t,K,seed)
    rng=np.random.default_rng(np.random.SeedSequence([seed,K,t.nodes,width,981174]))
    router=(rng.normal(0,.1,(K,width)),rng.normal(0,.1,(t.nodes,width)),
        rng.normal(0,.1,width),np.zeros(width),
        rng.normal(0,np.sqrt(2/(width+K)),(width,K)),np.zeros(K))
    return NeuralController(base.pi,router,base.tau,t.rewards)


def coordinates(c):
    """Unconstrained optimizer variables, physical reference and exact masks."""
    if isinstance(c,NeuralController):
        reference=(c.pi,c.router,c.tau)
        z=(np.log(c.pi),c.router,np.log(c.tau))
    else:
        reference=(c.pi,c.q,c.tau)
        z=tuple(np.log(a) for a in reference)
    import jax
    masks=jax.tree_util.tree_map(lambda a:np.zeros_like(a,bool),reference)
    return z,reference,masks


def masks_for(c):
    return (np.zeros_like(c.pi,bool),tuple(np.zeros_like(a,bool) for a in c.router),
        np.zeros_like(c.tau,bool))


def plan_pool(seed,move,settings):
    from model_jax.fsc_disjoint import plan_pool as table_pool
    plans,rng=table_pool(seed,move,settings)
    for p in plans:p['routing_perturbation_seed']=p.pop('mapping_id')
    return plans,rng


def install_plan(c,p):
    """Same actor/deadline proposals, with a neural parameter routing move.

    An arbitrary lookup row cannot be assigned independently in a shared MLP.
    Perturb its selected memory-input row reproducibly instead. Protection
    freezes those *parameters*; other shared weights may still change the
    resulting probabilities. No lookup override or extra recurrent state exists.
    """
    m,action,eta=p['node'],p['action'],p['eta'];N=c.q.shape[1];A=c.pi.shape[1]
    if not 0<=m<c.K or not 0<=action<A or not 0<eta<=1:raise ValueError('Invalid neural routing proposal')
    pi=c.pi.copy();tau=c.tau.copy();router=[a.copy() for a in c.router];masks=masks_for(c)
    pi[m]=(1-eta)*pi[m]+eta*np.eye(A)[action];masks[0][m]=True
    if action<N:
        seed=p['routing_perturbation_seed']
        if not isinstance(seed,int) or seed<0:raise ValueError('Neural proposal seed required')
        rng=np.random.default_rng(np.random.SeedSequence([seed%2**32,seed//2**32,m,action,c.K,981175]))
        router[0][m]+=eta*rng.normal(size=router[0].shape[-1]);masks[1][0][m]=True
    if p['coupled_other_node'] is not None:
        other=p['coupled_other_node'];a=p['coupled_other_action']
        if not 0<=other<c.K or other==m or not 0<=a<A:raise ValueError('Invalid coupled neural proposal')
        pi[other]=(1-eta)*pi[other]+eta*np.eye(A)[a];masks[0][other]=True
    if p['deadline_choice'] is not None:
        a=p['deadline_choice']
        if not 0<=a<c.tau.shape[-1]:raise ValueError('Invalid neural deadline proposal')
        tau[m]=(1-eta)*tau[m]+eta*np.eye(c.tau.shape[-1])[a];masks[2][m]=True
    return NeuralController(pi,router,tau,c.rewards),masks,dict(
        sampled_node=action if action<N else None,routing_proposal='memory-input parameter perturbation',
        protection_scope='neural parameters; shared outputs may change')


def _decode(z,reference,masks,rewards):
    from scipy.special import softmax
    return NeuralController(np.where(masks[0],reference[0],softmax(np.asarray(z[0]),-1)),
        tuple(np.where(m,r,np.asarray(a)) for a,r,m in zip(z[1],reference[1],masks[1])),
        np.where(masks[2],reference[2],softmax(np.asarray(z[2]),-1)),rewards)


def adam_init(s,o,masks,phase,steps):
    import jax
    c=s['working'];reference=(c.pi,c.router,c.tau);floor=s['settings']['boundary_logit_floor']
    lifted=sum(int(np.count_nonzero((a==0)&~m)) for a,m in ((c.pi,masks[0]),(c.tau,masks[2])))
    def logits(a):
        p=np.where(a==0,floor,a);p=p/p.sum(-1,keepdims=True)
        return np.log(p)
    z=(logits(c.pi),tuple(a.copy() for a in c.router),logits(c.tau));o.phase=phase
    if lifted:
        candidate=_decode(z,reference,masks,c.rewards)
        o.score(candidate);o.confirm(candidate);o.accepted(candidate,phase+'_finite_logit_lift',move=s['move'])
        s['working']=candidate
    s['adam']=dict(z=z,m=jax.tree_util.tree_map(np.zeros_like,z),v=jax.tree_util.tree_map(np.zeros_like,z),
        step=0,steps=steps,phase=phase,masks=masks,reference=reference)


def adam_step(s,o):
    import jax
    import jax.numpy as jnp
    a=s['adam'];o.phase=a['phase'];o._charge(True)
    value,g=o.kernels['full_vg'](a['z'],a['reference'],a['masks'])
    g=jax.tree_util.tree_map(lambda x,m:jnp.where(m,0.,x),g,a['masks'])
    if not np.isfinite(float(value)) or not all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(g)):
        raise ValueError('Nonfinite neural FSC gradient')
    if abs(-float(value)-o.score(s['working']))>1e-9:raise ValueError('Neural Adam/physical objective mismatch')
    step=a['step']+1
    m=jax.tree_util.tree_map(lambda x,y:.9*x+.1*y,a['m'],g)
    v=jax.tree_util.tree_map(lambda x,y:.999*x+.001*y*y,a['v'],g)
    z=jax.tree_util.tree_map(lambda x,y,w:x-s['settings']['learning_rate']*(y/(1-.9**step))/
        (jnp.sqrt(w/(1-.999**step))+1e-8),a['z'],m,v)
    candidate=_decode(z,a['reference'],a['masks'],s['working'].rewards)
    physical=(candidate.pi,candidate.router,candidate.tau)
    for old,new,mask in zip(jax.tree_util.tree_leaves(a['reference']),jax.tree_util.tree_leaves(physical),
                            jax.tree_util.tree_leaves(a['masks'])):
        if not np.array_equal(old[mask],new[mask]):raise ValueError('Protected neural FSC parameter moved')
    o.score(candidate);o.confirm(candidate)
    o.accepted(candidate,a['phase']+'_iterate',move=s['move'],step=step,requested_steps=a['steps'])
    s['working']=candidate
    a.update(step=step,z=jax.tree_util.tree_map(np.asarray,z),m=jax.tree_util.tree_map(np.asarray,m),v=jax.tree_util.tree_map(np.asarray,v))
    from model_jax.fsc_disjoint import key_array
    o.budget.record(a['phase'],o.verified[key_array(candidate).tobytes()]['J'],best_verified_J=o.bestJ,
        kind='accepted_resumable_Adam_iterate',move=s['move'],step=step)
