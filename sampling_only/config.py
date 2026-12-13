"""Stationary feature-policy configuration with registered source assets."""

from dataclasses import dataclass

from model.io import read
from sampling_only.policy import METHODS


@dataclass(frozen=True)
class SamplingConfig:
    variant: str
    steps: int = 6666
    learning_rate: float = .03
    checkpoint_trials: int = 5000
    validation_trials: int = 10000
    test_trials: int = 20000
    actor: str = "features"

    def __post_init__(self):
        if self.actor not in METHODS:
            raise ValueError("Choose the features or mlp actor")
        if self.variant != "stationary_pooled_z":
            raise ValueError("Use the stationary_pooled_z configuration")
        if (self.steps, self.learning_rate, self.checkpoint_trials, self.validation_trials, self.test_trials) != (
            6666, .03, 5000, 10000, 20000
        ):
            raise ValueError("Historical stationary preset requires its original budget and trial counts")


def load_config(path):
    return SamplingConfig(**read(path)["sampling"])
