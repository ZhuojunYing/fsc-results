"""Bandit3 task contracts, population worlds and observation-bank inputs."""
from dataclasses import dataclass
from functools import lru_cache
import itertools
import numpy as np
from model.reward_support import REWARDS
from model.task_specs import TASKS, descriptor, reward_normalizer

REWARD_VALUES = np.array(REWARDS, dtype=np.float64)
NORMALIZER = 2.34375
COST = .01
T = 30

@dataclass(frozen=True)
class ReferenceTask:
    name: str
    opportunity: float = .1  # normalized units, as in VQ
    T: int | None = None
    rewards: tuple = REWARDS

    def __post_init__(self):
        if self.name not in TASKS:
            raise ValueError('Registered FSC task required')
        horizon = descriptor(self.name)['horizon']
        if self.T is None:
            object.__setattr__(self, 'T', horizon)
        if isinstance(self.T, bool) or not isinstance(self.T, int) or self.T != horizon:
            raise ValueError(f'{self.name} requires T{horizon}')
        if not np.isfinite(self.opportunity) or self.opportunity < 0:
            raise ValueError('Finite nonnegative normalized cost required')
        if not self.rewards or len(set(self.rewards)) != len(self.rewards) or not np.isfinite(self.rewards).all():
            raise ValueError('Distinct finite rewards required')
        if self.reward_norm <= 0:
            raise ValueError('Positive population reward normalizer required')

    @property
    def nodes(self): return descriptor(self.name)['tree_size']
    @property
    def paths(self): return descriptor(self.name)['paths']
    @property
    def choices(self): return len(self.paths)
    @property
    def B(self): return len(self.rewards)
    @property
    def reward_norm(self): return reward_normalizer(self.name, self.rewards)

    def observations(self, worlds):
        worlds = np.asarray(worlds, dtype=np.float64)
        if worlds.ndim != 2 or worlds.shape[1] != self.nodes or len(worlds) == 0:
            raise ValueError('Nonempty task-shaped world bank required')
        match = worlds[..., None] == np.asarray(self.rewards)
        if not match.any(-1).all(): raise ValueError('World contains an unknown reward')
        return match.argmax(-1).astype(np.int32)

    def payoffs(self, worlds):
        self.observations(worlds)
        return np.stack([np.asarray(worlds, dtype=np.float64)[:, path].sum(-1) for path in self.paths], -1) / self.reward_norm

@dataclass(frozen=True)
class Task(ReferenceTask):
    sigma: float = 1.
    quadrature_order: int = 64
    clip_observations: bool = False

    def __post_init__(self):
        if self.name!='bandit3':raise ValueError('Noisy Bandit3 required')
        if self.T is None:object.__setattr__(self,'T',30)
        if type(self.T)!=int or self.T<1:raise ValueError('Positive horizon required')
        if not np.isfinite([self.opportunity,self.sigma]).all() or min(self.opportunity,self.sigma)<0:
            raise ValueError('Finite nonnegative cost and observation sigma required')
        if tuple(self.rewards)!=REWARDS:raise ValueError('Preserve eight original hidden rewards')
        if type(self.quadrature_order)!=int or not 8<=self.quadrature_order<=256:
            raise ValueError('Quadrature order must be between 8 and 256')

def world_bank(t, count, seed):
    """count=0 explicitly requests exhaustive population enumeration."""
    if count < 0: raise ValueError('Nonnegative world count required')
    if count == 0:
        idx = np.indices((t.B,)*t.nodes).reshape(t.nodes, -1).T
        return np.asarray(t.rewards, dtype=np.float32)[idx]
    return np.random.default_rng(seed).choice(np.asarray(t.rewards, dtype=np.float32), (count, t.nodes))

@lru_cache(maxsize=1)
def worlds():
    values = np.array(list(itertools.product(REWARD_VALUES, repeat=3)))
    values.setflags(write=False)
    return values


def task(sigma):
    return Task('bandit3', COST, T, sigma=float(sigma), clip_observations=False)
