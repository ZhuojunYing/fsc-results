"""Single receiving label; terminal choices are sampled for execution checks."""
import numpy as np
from memory_only import timed_evaluation as continuous
from model import environment
from memory_only import closed_loop as model


def exogenous(n, sigma, world_seed, policy_seed):
    world, noise = np.random.SeedSequence(world_seed).spawn(6)[:2]
    action, memory = np.random.SeedSequence(policy_seed).spawn(6)[2:4]
    stop, choice = np.random.SeedSequence([policy_seed, 390713301]).spawn(2)
    return dict(worlds=np.random.default_rng(world).choice(environment.REWARDS, (n, 3)),
                noise=np.random.default_rng(noise).normal(size=(n, 3, 30)),
                action=np.random.default_rng(action).random((n, 31)),
                memory=np.random.default_rng(memory).random((n, 30)),
                source_stop=np.random.default_rng(stop).random((n, 30)),
                source_choice=np.random.default_rng(choice).random((n, 30)), sigma=float(sigma))



def generate(data,receiver,frozen):
    before=frozen.hashes()
    result=continuous.generate(data,receiver,model.physical(receiver,frozen))
    result['marginalized_reward']=result['reward'].copy()
    result['reward']=result['sampled_reward'].copy()
    result['J']=result['reward']-model.COST*result['N']
    if before!=frozen.hashes():raise ValueError('Frozen conditional sampling changed in execution')
    return result


def bank(n,receiver,frozen,world_seed,policy_seed,chunk=512):
    data=exogenous(n,receiver.sigma,world_seed,policy_seed)
    # Chunk trials using shared world, observation, and receiver decision streams.
    parts=[]
    for first in range(0,n,chunk):
        small={k:v[first:first+chunk] if isinstance(v,np.ndarray) else v for k,v in data.items()}
        parts.append(generate(small,receiver,frozen))
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
