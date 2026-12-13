"""Bandit3 task contracts, population worlds and observation-bank inputs."""
from dataclasses import dataclass
from functools import lru_cache
import itertools
import numpy as np
from model.reward_support import REWARDS

REWARD_VALUES = np.array(REWARDS, dtype=np.float64)
NORMALIZER = 2.34375
COST = .01
T = 30

@dataclass(frozen=True)
class Task:
    name: str
    opportunity: float = .1
    T: int | None = None
    rewards: tuple = REWARDS

    sigma: float = 1.
    quadrature_order: int = 64
    clip_observations: bool = False

    def __post_init__(self):
        if self.name != 'bandit3':
            raise ValueError('Noisy Bandit3 required')
        if self.T is None:
            object.__setattr__(self, 'T', T)
        if type(self.T) is not int or self.T < 1:
            raise ValueError('Positive horizon required')
        if not np.isfinite([self.opportunity, self.sigma]).all() or min(self.opportunity, self.sigma) < 0:
            raise ValueError('Finite nonnegative cost and observation sigma required')
        if tuple(self.rewards) != REWARDS:
            raise ValueError('Use the eight registered rewards')
        if type(self.quadrature_order) is not int or not 8 <= self.quadrature_order <= 256:
            raise ValueError('Quadrature order must be between 8 and 256')

    @property
    def nodes(self):
        return 3

    @property
    def paths(self):
        return ((0,), (1,), (2,))

    @property
    def choices(self):
        return len(self.paths)

    @property
    def B(self):
        return len(self.rewards)

    @property
    def reward_norm(self):
        return NORMALIZER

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
