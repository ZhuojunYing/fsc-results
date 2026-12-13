"""Exact finite-horizon two-arm FSC task, evaluation and Bayesian reference.

K includes node0. The controller sees its node, the sampled arm and reward,
plus an external forced-terminal interface at T; no clock or seen-arm mask.
Values are raw reward units. Evaluation is exact, optimization need not be.
"""
from __future__ import annotations
from dataclasses import dataclass,field
import numpy as np

ACTIONS=('sample_1','sample_2','choose_1','choose_2')
ALPHABETS={'binary':(-1.,1.),'ternary':(-1.,0.,1.)}


def simplex(x,name,tol=1e-10):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all() or np.any(x<0) or not np.allclose(x.sum(-1),1,atol=tol,rtol=0):
        raise ValueError(f'Invalid {name} probability simplex')
    return x


@dataclass(frozen=True)
class Task:
    rewards:tuple[float,...]=(-1.,1.)
    prior1:tuple[float,...]|None=None
    prior2:tuple[float,...]|None=None
    max_observations:int=4
    opportunity:float=.1
    mandatory_first_sample:bool=False
    states:np.ndarray=field(init=False,repr=False,compare=False)
    prior:np.ndarray=field(init=False,repr=False,compare=False)
    obs_idx:np.ndarray=field(init=False,repr=False,compare=False)
    likelihood:np.ndarray=field(init=False,repr=False,compare=False)
    priors:np.ndarray=field(init=False,repr=False,compare=False)
    def __post_init__(self):
        r=np.asarray(self.rewards,dtype=np.float64);B=len(r)
        if r.ndim!=1 or not B or not np.isfinite(r).all() or len(np.unique(r))!=B:raise ValueError('Distinct finite rewards required')
        if not isinstance(self.max_observations,int) or self.max_observations<0:raise ValueError('Nonnegative integer sample horizon required')
        if not np.isfinite(self.opportunity) or self.opportunity<0:raise ValueError('Finite nonnegative time cost required')
        if self.mandatory_first_sample and self.max_observations==0:raise ValueError('A mandatory first sample requires T>=1')
        priors=np.stack([simplex(np.ones(B)/B if p is None else p,'prior') for p in (self.prior1,self.prior2)])
        if priors.shape!=(2,B):raise ValueError('One categorical prior per arm, matching reward alphabet')
        idx=np.indices((B,B)).reshape(2,-1).T
        arrays=dict(obs_idx=idx,states=r[idx],prior=priors[0,idx[:,0]]*priors[1,idx[:,1]],
            likelihood=np.eye(B)[idx],priors=priors)
        for name,x in arrays.items():x.setflags(write=False);object.__setattr__(self,name,x)
    @property
    def B(self):return len(self.rewards)
    @property
    def S(self):return len(self.states)
    @property
    def T(self):return self.max_observations
    @property
    def reward_norm(self):return float(self.prior@self.states.max(-1))
    def normalization(self):
        return dict(reward_norm=self.reward_norm,normalization_definition='E_prior[max(r1,r2)]',
            normalization_verified_matches_VQ_uniform_definition=bool(np.allclose(self.priors,1/self.B)),
            normalization_prior_generalization=not bool(np.allclose(self.priors,1/self.B)),
            normalized_reward_available=self.reward_norm>0)
    def config(self):return dict(rewards=list(self.rewards),prior1=self.priors[0].tolist(),prior2=self.priors[1].tolist(),
        max_observations=self.T,opportunity=self.opportunity,mandatory_first_sample=self.mandatory_first_sample,
        reward_units='raw objective; normalized terminal metric reported separately',normalization=self.normalization(),initial_node=0,
        deadline_flag_external=True,ordinary_timestep_available=False,seen_mask_available=False,actions=ACTIONS)


@dataclass(frozen=True)
class Controller:
    pi:np.ndarray
    q:np.ndarray
    tau:np.ndarray
    def __post_init__(self):
        for name in ('pi','q','tau'):
            x=simplex(getattr(self,name),name).copy();x.setflags(write=False);object.__setattr__(self,name,x)
        K=self.pi.shape[0]
        if K<1 or self.pi.shape!=(K,4) or self.tau.shape!=(K,2) or self.q.ndim!=4 or self.q.shape[:2]!=(K,2) or self.q.shape[2]<1 or self.q.shape[-1]!=K:
            raise ValueError('Expected pi[K,4],q[K,2,B,K],tau[K,2]')
    @property
    def K(self):return self.pi.shape[0]
    def validate_task(self,task):
        if self.q.shape[2]!=task.B:raise ValueError('Controller observation alphabet differs from task')
    def save(self,path,**extra):np.savez_compressed(path,pi=self.pi,q=self.q,tau=self.tau,**extra)
    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:return cls(f['pi'],f['q'],f['tau'])


def deterministic(actions,next_nodes,terminal):
    actions=np.asarray(actions,int);next_nodes=np.asarray(next_nodes,int);terminal=np.asarray(terminal,int);K=len(actions)
    if actions.shape!=(K,) or next_nodes.shape[:2]!=(K,2) or next_nodes.ndim!=3 or terminal.shape!=(K,):raise ValueError('Invalid deterministic table shapes')
    if np.any((actions<0)|(actions>3)) or np.any((next_nodes<0)|(next_nodes>=K)) or np.any((terminal<0)|(terminal>1)):raise ValueError('Index outside controller alphabet')
    return Controller(np.eye(4)[actions],np.eye(K)[next_nodes],np.eye(2)[terminal])


def immediate(task,K=1,arm=None):
    if arm is None:arm=int(np.argmax(task.priors@np.asarray(task.rewards)))
    return deterministic(np.full(K,2+arm),np.zeros((K,2,task.B),int),np.full(K,arm))


def hand_controller(task,K=None):
    """Stationary binaryK3 / ternaryK4 feasible decision policies, no history mask."""
    binary=tuple(task.rewards)==(-1.,1.);ternary=tuple(task.rewards)==(-1.,0.,1.)
    required=3 if binary else 4 if ternary else None
    if required is None or (K is not None and K<required):return None
    K=required if K is None else K
    actions=np.full(K,2,int);actions[0]=0;actions[1]=2;actions[2]=3
    nxt=np.zeros((K,2,task.B),int);nxt[0,0,0]=2;nxt[0,0,-1]=1
    terminal=np.zeros(K,int);terminal[2]=1
    if ternary:
        actions[3]=1;nxt[0,0,1]=3;nxt[3,1,:]=[1,1,2]
    return deterministic(actions,nxt,terminal)


def random_controller(task,K,seed):
    rng=np.random.default_rng(seed)
    return Controller(rng.dirichlet(np.ones(4),size=K),rng.dirichlet(np.ones(K),size=(K,2,task.B)),rng.dirichlet(np.ones(2),size=K))


def random_deterministic(task,K,seed):
    rng=np.random.default_rng(seed)
    return deterministic(rng.integers(4,size=K),rng.integers(K,size=(K,2,task.B)),rng.integers(2,size=K))


def action_table(task,controller,t):
    """Optional first-action availability mask; zero sample mass -> uniform arms."""
    if not task.mandatory_first_sample or t!=0:return controller.pi
    mass=controller.pi[:,:2].sum(-1,keepdims=True)
    p=np.divide(controller.pi[:,:2],mass,out=np.full((controller.K,2),.5),where=mass>0)
    result=controller.pi.copy();result[0]=np.r_[p[0],0.,0.]
    return result


def transition_kernels(task,controller):
    controller.validate_task(task)
    # Interface already averages P(o|s,i); future noisy likelihoods need no DP redesign.
    return np.einsum('sib,mibn->simn',task.likelihood,controller.q,optimize=True)


def backward(task,controller,kernels=None):
    kernels=transition_kernels(task,controller) if kernels is None else kernels
    V=np.empty((task.T+1,task.S,controller.K),np.float64)
    V[-1]=task.states@controller.tau.T
    for t in range(task.T-1,-1,-1):
        pi=action_table(task,controller,t)
        future=np.einsum('simn,sn->sim',kernels,V[t+1],optimize=True)
        V[t]=task.states@pi[:,2:].T+np.einsum('mi,sim->sm',pi[:,:2],future-task.opportunity,optimize=True)
    return float(task.prior@V[0,:,0]),V


def forward(task,controller,kernels=None):
    kernels=transition_kernels(task,controller) if kernels is None else kernels
    rho=np.zeros((task.T+1,task.S,controller.K));rho[0,:,0]=task.prior
    # Seen-arm bookkeeping belongs ONLY to this evaluator, never to the FSC.
    seen=np.zeros((4,task.S,controller.K));seen[0,:,0]=task.prior
    stop=np.zeros(task.T+1);counts=np.zeros(2);choice=np.zeros(2);payoff=0.;repeat=0.
    masks=np.arange(4);bits=np.array([1,2]);dest=(masks[:,None]|bits[None,:]).ravel()
    repeated=(masks[:,None]&bits[None,:])!=0
    for t in range(task.T):
        pi=action_table(task,controller,t)
        terminal=rho[t]@pi[:,2:];stop[t]=terminal.sum();choice+=terminal.sum(0);payoff+=float((terminal*task.states).sum())
        counts+=np.einsum('sm,mi->i',rho[t],pi[:,:2],optimize=True)
        repeat+=float(np.einsum('bsm,mi,bi->',seen,pi[:,:2],repeated,optimize=True))
        rho[t+1]=np.einsum('sm,mi,simn->sn',rho[t],pi[:,:2],kernels,optimize=True)
        propagation=np.einsum('bsm,mi,simn->bisn',seen,pi[:,:2],kernels,optimize=True)
        seen=np.zeros_like(seen);np.add.at(seen,dest,propagation.reshape(8,task.S,controller.K))
        np.testing.assert_allclose(seen.sum(0),rho[t+1],rtol=1e-12,atol=1e-13)
    terminal=rho[-1]@controller.tau;stop[-1]=terminal.sum();choice+=terminal.sum(0);payoff+=float((terminal*task.states).sum())
    samples=float(counts.sum());mass=rho.sum(axis=(0,1));usage=mass/mass.sum()
    entropy=float(-(usage[usage>0]*np.log(usage[usage>0])).sum())
    return dict(J=payoff-task.opportunity*samples,reward=payoff,observations=samples,samples_by_arm=counts,
        expected_revisits=repeat,revisit_fraction_of_samples=repeat/samples if samples>0 else 0.,
        stop_time_distribution=stop,terminal_choice_probabilities=choice,termination_probability=float(stop.sum()),rho=rho,
        available_nodes=controller.K,memory_capacity_bits=float(np.log2(controller.K)),occupied_nodes=int((mass>1e-12).sum()),node_usage=usage,node_usage_entropy_nats=entropy,
        deadline_choice_probability=float(stop[-1]),deadline_flag_external=True)


def evaluate(task,controller,tol=1e-10):
    kernels=transition_kernels(task,controller);J,V=backward(task,controller,kernels);result=forward(task,controller,kernels)
    if abs(J-result['J'])>tol:raise ValueError('Forward/backward value mismatch')
    if abs(result['termination_probability']-1)>tol or result['observations']>task.T+tol:raise ValueError('Invalid probability flow or horizon')
    result.update(J=J,backward_forward_error=abs(J-result['J']),V=V,**exact_metrics(task,result['reward'],result['observations'],result['expected_revisits']))
    return result


def exact_metrics(task,reward,observations,revisits=None):
    return dict(expected_raw_reward=float(reward),expected_normalized_reward=float(reward/task.reward_norm) if task.reward_norm>0 else None,
        expected_num_observations=float(observations),expected_num_revisits=None if revisits is None else float(revisits),
        expected_sampling_cost=float(task.opportunity*observations),expected_net_return=float(reward-task.opportunity*observations),
        opportunity_cost=task.opportunity,**task.normalization())


def pad_controller(controller,K):
    if K<controller.K:raise ValueError('Padding cannot remove nodes')
    old=controller.K;B=controller.q.shape[2]
    pi=np.zeros((K,4));pi[:,2]=1;pi[:old]=controller.pi
    tau=np.zeros((K,2));tau[:,0]=1;tau[:old]=controller.tau
    q=np.zeros((K,2,B,K));q[:,:,:,0]=1;q[:old]=0;q[:old,:,:,:old]=controller.q
    return Controller(pi,q,tau)


def bayesian_reference(task):
    """Globally optimal full observable-history DP, not a K-bounded FSC optimizer."""
    B=task.B;coords=np.indices((B+1,B+1)).reshape(2,-1).T;H=len(coords)
    rewards=np.asarray(task.rewards);means=np.where(coords<B,rewards[np.minimum(coords,B-1)],task.priors@rewards)
    known=np.eye(B)[np.minimum(coords,B-1)]
    probabilities=np.where((coords<B)[...,None],known,task.priors[None,:,:])
    strides=np.array([B+1,1]);next_ids=np.arange(H)[:,None,None]+(np.arange(B)[None,None,:]-coords[:,:,None])*strides[None,:,None]
    value=np.empty((task.T+1,H));policy=np.empty((task.T+1,H),int)
    payoff=np.empty_like(value);samples=np.zeros_like(value);revisits=np.zeros_like(value)
    terminal=means.argmax(-1);value[-1]=means.max(-1);payoff[-1]=value[-1];policy[-1]=terminal+2
    preference=np.array([2,3,0,1])
    for t in range(task.T-1,-1,-1):
        future=np.einsum('hib,hib->hi',probabilities,value[t+1,next_ids])
        q=np.concatenate((future-task.opportunity,means),axis=-1)
        if task.mandatory_first_sample and t==0:q[:,2:]=-np.inf
        a=preference[np.argmax(q[:,preference],-1)];policy[t]=a;value[t]=q[np.arange(H),a]
        fpay=np.einsum('hib,hib->hi',probabilities,payoff[t+1,next_ids])
        fnum=1+np.einsum('hib,hib->hi',probabilities,samples[t+1,next_ids])
        is_sample=a<2;index=np.minimum(a,1)
        payoff[t]=np.where(is_sample,fpay[np.arange(H),index],means[np.arange(H),np.maximum(a-2,0)])
        samples[t]=np.where(is_sample,fnum[np.arange(H),index],0)
        frevisit=(coords<B).astype(float)+np.einsum('hib,hib->hi',probabilities,revisits[t+1,next_ids])
        revisits[t]=np.where(is_sample,frevisit[np.arange(H),index],0)
    return dict(J=float(value[0,-1]),reward=float(payoff[0,-1]),observations=float(samples[0,-1]),
        values=value,policy=policy,histories=coords,globally_optimal_unrestricted_memory=True,
        globally_optimal_K_state=False,deadline_flag_external=True,
        **exact_metrics(task,float(payoff[0,-1]),float(samples[0,-1]),float(revisits[0,-1])))


def memory_semantics(task,result):
    rho=result['rho'];mass=rho.sum(1)
    posterior=np.divide(rho,mass[:,None,:],out=np.full_like(rho,np.nan),where=mass[:,None,:]>0)
    better=np.eye(3)[np.sign(task.states[:,0]-task.states[:,1]).astype(int)+1]
    p_better=np.einsum('tsm,sb->tmb',posterior,better)
    conditional_means=np.einsum('tsm,si->tmi',posterior,task.states)
    return dict(posterior=posterior,mass=mass,p_better=p_better,posterior_arm_means=conditional_means)


def deterministic_K1_certificate(task):
    """Enumerates all8 deterministic K1 tables; no stochastic optimality claim."""
    rows=[]
    for action in range(4):
        for terminal in range(2):
            c=deterministic([action],np.zeros((1,2,task.B),int),[terminal])
            rows.append((evaluate(task,c)['J'],action,terminal))
    return dict(best=max(rows),enumerated=8,globally_certified_deterministic_K1=True,certified_stochastic=False)


def exact_self_check(output_dir=None,repeats=50):
    """Runnable NumPy-only mathematical stage; no LP solver or model fitting."""
    import json,time,sys,tracemalloc
    from pathlib import Path
    from model_jax.bandit_fsc_optimization import node_program,recover_node
    checks=0;references=[];profiles=[]
    for label,K,optimum in [('binary',3,.4),('ternary',4,14/45)]:
        for T in (2,4,6):
            task=Task(ALPHABETS[label],max_observations=T);hand=evaluate(task,hand_controller(task,K));ref=bayesian_reference(task)
            assert abs(hand['J']-optimum)<1e-12 and abs(ref['J']-optimum)<1e-12
            references.append(dict(task=label,T=T,hand_J=hand['J'],Bayesian_J=ref['J'],samples=hand['observations']));checks+=2
        for mandatory in (False,True):
            task=Task(ALPHABETS[label],max_observations=3,mandatory_first_sample=mandatory)
            for seed in range(10):
                c=random_controller(task,3,seed);r=evaluate(task,c)
                assert r['J']<=bayesian_reference(task)['J']+1e-10;checks+=1
                for variant in ('weighted','uniform'):
                    for node in range(3):
                        program=node_program(task,c,node,variant=variant)
                        assert np.max(program['A_ub']@program['old_variables']-program['b_ub'])<1e-11
                        assert np.max(np.abs(program['A_eq']@program['old_variables']-program['b_eq']))<1e-11
                        restored=recover_node(c,node,program['old_variables'])
                        assert abs(evaluate(task,restored)['J']-r['J'])<1e-12;checks+=3
        for K in (2,4,8,16):
            task=Task(ALPHABETS[label]);c=random_controller(task,K,4);evaluate(task,c);tracemalloc.start();start=time.perf_counter()
            for _ in range(repeats):evaluate(task,c)
            elapsed=(time.perf_counter()-start)/repeats;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            profiles.append(dict(task=label,K=K,evaluation_seconds=elapsed,python_allocator_peak_bytes=peak))
    for mandatory in (False,True):
        task=Task(mandatory_first_sample=mandatory);c=immediate(task,3);p=node_program(task,c,0)
        np.testing.assert_array_equal(recover_node(c,0,p['old_variables']).q,c.q);checks+=1
    task=Task();repeat=deterministic([0],np.zeros((1,2,2),int),[1]);r=evaluate(task,repeat)
    assert r['observations']==4 and r['expected_revisits']==3 and abs(r['J']+.4)<1e-12;checks+=1
    assert evaluate(Task(max_observations=0),repeat)['observations']==0;checks+=1
    for rewards in ALPHABETS.values():
        assert abs(deterministic_K1_certificate(Task(rewards))['best'][0])<1e-12;checks+=1
    import hashlib
    core_path=Path(__file__).resolve();optimization_path=core_path.with_name('bandit_fsc_optimization.py')
    result=dict(status='passed',checks=checks,references=references,evaluation_profile=profiles,python=sys.version,numpy=np.__version__,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (core_path,optimization_path)},
        scope='NumPy-only DP, probability flow, hand controls, LP coefficient feasibility/reconstruction; no LP solves or JAX optimization executed',
        full_Torch_preflight_still_required=True)
    if output_dir is not None:
        output_dir=Path(output_dir);output_dir.mkdir(parents=True,exist_ok=False)
        (output_dir/'exact_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
