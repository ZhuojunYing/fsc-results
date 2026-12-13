"""Original feature and receiver Adam updates and candidate checkpoints."""
import copy
import math

import numpy as np


def checkpoints(steps, milestones, allowance):
    result = {0, steps}
    result.update(math.ceil(p*steps) for p in (0, .01, .05, .1, .2, .3, .5, .75, 1.))
    for fraction in (.2, .5):
        boundary = math.floor(fraction*steps)
        result.update((boundary, min(steps, boundary+1)))
    result.update(min(steps, max(0, (int(c)-2)//3)) for c in milestones if c <= allowance)
    return sorted(result)


def init(z):
    return dict(z=copy.deepcopy(z), m={k:np.zeros_like(v) for k,v in z.items()},
                v={k:np.zeros_like(v) for k,v in z.items()}, age={k:0 for k in z},
                step=0, calls=0, gradients=0, optimization_seconds=0., compile_seconds=0.,
                diagnostic_seconds=0., diagnostic_calls=0, IO_seconds=0., wall_seconds=0., checkpoints=[], numerics=[], bank_generation=0)


def adam(state, gradients, rate, sample_active=True):
    """Frozen sampling coordinates AND moments/age are bitwise unchanged."""
    for key, g in gradients.items():
        if key=='p' and not sample_active:continue
        g=np.asarray(g)
        if not np.isfinite(g).all():raise ValueError('Nonfinite gradient')
        age=state['age'][key]+1
        state['m'][key]=.9*state['m'][key]+.1*g
        state['v'][key]=.999*state['v'][key]+.001*g*g
        state['z'][key]-=rate*(state['m'][key]/(1-.9**age))/(np.sqrt(state['v'][key]/(1-.999**age))+1e-8)
        state['age'][key]=age
