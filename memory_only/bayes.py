"""Approximate Bayesian finite-lookahead policy for the actual eight-point prior.

Beliefs and Gaussian likelihoods are exact; lookahead is truncated at `depth`
future observations and each predictive integral uses GH quadrature. The policy
replans after every actual observation. No optimality claim is made. Cost is in
normalized reward units and stop wins exact ties; the first sample is mandatory.
"""
import numpy as np
from scipy.special import softmax,ndtr
from memory_only.sampling import REWARDS,posterior


class BayesianPlanner:
    kind='bayes'
    def __init__(self,normalizer,cost=.01,sigma=8.,depth=2,order=9,chunk=32):
        if depth not in (1,2,3) or order<2 or cost<0 or sigma<=0 or chunk<1:raise ValueError('Invalid planner configuration')
        self.normalizer=float(normalizer);self.cost=float(cost);self.sigma=float(sigma)
        self.depth=int(depth);self.order=int(order);self.chunk=int(chunk)
        nodes,weights=np.polynomial.hermite.hermgauss(order)
        self.signals=(REWARDS[:,None]+np.sqrt(2)*sigma*nodes).ravel()
        self.weights=np.tile(weights/np.sqrt(np.pi),len(REWARDS))
        self.rewards_index=np.repeat(np.arange(8),order)
        self.log_likelihood=-.5*((self.signals[:,None]-REWARDS)/sigma)**2

    def _action_values(self,belief,remaining,depth):
        means=belief@REWARDS/self.normalizer;stop=means.max(-1)
        if remaining==0:return np.c_[stop,np.full((len(belief),3),-np.inf)]
        options=[]
        for arm in range(3):
            prior=belief[:,arm]
            if depth==1 or remaining==1:
                # With one sample left, the updated mean of this arm is
                # monotone in its signal. Solve the single crossing with the
                # best other mean, then integrate Gaussian tail moments exactly.
                other=np.max(np.delete(means,arm,axis=1),-1)*self.normalizer
                low=np.full(len(prior),-20000.);high=-low
                logprior=np.log(np.maximum(prior,1e-300))
                for _ in range(40):
                    middle=(low+high)/2
                    post=softmax(logprior-.5*((middle[:,None]-REWARDS)/self.sigma)**2,-1)
                    above=post@REWARDS>other
                    high=np.where(above,middle,high);low=np.where(above,low,middle)
                threshold=(low+high)/2
                cdf=ndtr((threshold[:,None]-REWARDS)/self.sigma)
                value=np.sum(prior*(other[:,None]*cdf+REWARDS*(1-cdf)),-1)
                value=np.where(other<=REWARDS[0],prior@REWARDS,value)
                value=np.where(other>=REWARDS[-1],other,value)
                options.append(-self.cost+value/self.normalizer)
                continue
            updated=softmax(np.log(np.maximum(prior,1e-300))[:,None,:]+self.log_likelihood[None,:,:],-1)
            weights=prior[:,self.rewards_index]*self.weights
            expanded=np.broadcast_to(belief[:,None,:,:],(len(belief),len(self.signals),3,8)).copy()
            expanded[:,:,arm]=updated
            flat=expanded.reshape(-1,3,8)
            values=self._action_values(flat,remaining-1,depth-1).max(-1).reshape(len(belief),-1)
            options.append(-self.cost+np.sum(weights*values,-1))
        return np.c_[stop,np.stack(options,-1)]

    def values(self,counts,sums,elapsed,depth=None):
        if not 0<=elapsed<=30:raise ValueError('Elapsed observations outside horizon')
        belief=posterior(np.asarray(counts),np.asarray(sums),self.sigma);out=[]
        for start in range(0,len(belief),self.chunk):
            out.append(self._action_values(belief[start:start+self.chunk],30-elapsed,self.depth if depth is None else depth))
        return np.concatenate(out)

    def decide(self,counts,sums,elapsed):
        values=self.values(counts,sums,elapsed)
        if elapsed==0:values[:,0]=-np.inf
        # Internal [stop,arm0,arm1,arm2] -> external [arm0,arm1,arm2,stop].
        indices=values.argmax(-1);return np.where(indices==0,3,indices-1)


def sensitivity(normalizer,seed=217603990,cost=.01,sigma=8.):
    """Finite lookahead/integration sensitivity, not an optimality certificate."""
    rng=np.random.default_rng(seed);counts=rng.multinomial(10,[1/3]*3,size=16);sums=np.zeros_like(counts,dtype=float)
    hidden=rng.choice(REWARDS,(len(counts),3))
    sums=counts*hidden+sigma*np.sqrt(counts)*rng.normal(size=counts.shape)
    rows=[];choices={};values={}
    for depth,order in ((1,9),(2,3),(2,9),(2,25),(3,3)):
        planner=BayesianPlanner(normalizer,cost=cost,sigma=sigma,depth=depth,order=order,chunk=2)
        q=planner.values(counts,sums,10);values[(depth,order)]=q;choices[(depth,order)]=q.argmax(-1)
        rows.append(dict(depth=depth,order=order,choices=q.argmax(-1).tolist(),values=q.tolist()))
    reference=values[(2,25)];primary=values[(2,9)]
    error=float(np.max(np.abs(primary-reference)))
    disagreement=float(np.mean(choices[(2,9)]!=choices[(2,25)]))
    return dict(status='passed' if np.isfinite(reference).all() and error<.001 and disagreement<=.125 else 'blocked',
        primary=dict(depth=2,order=9),reference=dict(depth=2,order=25),sampling_cost=cost,sigma=sigma,
        max_action_value_integration_difference=error,action_disagreement=disagreement,
        depth_1_vs_2_disagreement=float(np.mean(choices[(1,9)]!=choices[(2,9)])),
        depth_2_vs_3_disagreement=float(np.mean(choices[(2,3)]!=choices[(3,3)])),
        scope='16 synthetic posterior states; integration gate only, depth sensitivity descriptive; NOT convergence to full-horizon optimum',profiles=rows)
