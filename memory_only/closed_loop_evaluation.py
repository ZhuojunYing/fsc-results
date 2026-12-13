"""Single receiving label; terminal choices are sampled for execution checks."""
import numpy as np
from memory_only import timed_evaluation as continuous
from memory_only.sources import exogenous
from memory_only import closed_loop as model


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
    # These exogenous teacher-uniform fields are not needed or passed to an
    # online policy. There is no donor/teacher/source memory in this model.
    data={k:v for k,v in data.items() if k not in ('teacher','teacher_ties')}
    parts=[]
    for first in range(0,n,chunk):
        small={k:v[first:first+chunk] if isinstance(v,np.ndarray) else v for k,v in data.items()}
        parts.append(generate(small,receiver,frozen))
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}


summarize=continuous.summarize
check=continuous.check
