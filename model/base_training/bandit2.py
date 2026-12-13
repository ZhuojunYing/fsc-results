"""Legacy two-arm probability and evaluation helpers used by native search."""
from __future__ import annotations
from dataclasses import dataclass,field
import numpy as np
from model.model import simplex

ACTIONS=('sample_1','sample_2','choose_1','choose_2')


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


def logits_from_controller(controller,floor=1e-5):
    if floor<=0:raise ValueError('Positive logit smoothing floor required')
    return tuple(np.log(np.maximum(p,floor)) for p in (controller.pi,controller.q,controller.tau))


def softmax(x):
    x=np.asarray(x,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError('Finite logits required')
    y=np.exp(x-x.max(axis=-1,keepdims=True));return y/y.sum(axis=-1,keepdims=True)
