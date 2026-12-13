"""Cohort, optimization, and simulation settings for pooled sampling transfer."""

import math
from dataclasses import dataclass

from model import adam, io, study

from model.config import CONFIGS

DEFAULT_CONFIG = CONFIGS / "sampling_only" / "pooled.json"


@dataclass(frozen=True)
class SamplingConfig:
    sigmas: list[float]
    capacities: list[int]
    train_seeds_per_fold: int
    split_seed: int
    starts: int
    steps: int
    learning_rate: float
    checkpoint_calls: list[int]
    checkpoint_trials: int
    validation_trials: int
    test_trials: int

    def __post_init__(self):
        for name, allowed in (("sigmas", study.SIGMAS), ("capacities", study.CAPACITIES)):
            values = getattr(self, name)
            if not values or values != [value for value in allowed if value in values]:
                raise ValueError(f"Choose ordered, distinct {name} from {allowed}")
        counts = (self.train_seeds_per_fold, self.starts, self.steps,
                  self.checkpoint_trials, self.validation_trials, self.test_trials)
        if any(type(count) is not int or count < 1 for count in counts):
            raise ValueError("Cohort, start, step, and trial counts must be positive integers")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("Learning rate must be positive and finite")
        if (not self.checkpoint_calls or any(type(calls) is not int for calls in self.checkpoint_calls)
                or self.checkpoint_calls != sorted(set(self.checkpoint_calls))
                or self.checkpoint_calls[0] < 2 or self.checkpoint_calls[-1] != self.call_budget):
            raise ValueError("Checkpoint call milestones must increase through the final charged call")
        if len(self.eligible_steps) != len(set(self.eligible_steps)):
            raise ValueError("Checkpoint call milestones must select distinct optimizer updates")

    @property
    def call_budget(self):
        return 2 + 3 * self.steps

    @property
    def eligible_steps(self):
        return [(calls - 2) // 3 for calls in self.checkpoint_calls]

    @property
    def checkpoints(self):
        return adam.checkpoints(self.steps, self.checkpoint_calls, self.call_budget)


def load_config(path):
    return SamplingConfig(**io.read(io.input_path(path)))
