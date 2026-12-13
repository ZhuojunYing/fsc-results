"""Stationary feature-policy configuration with registered source assets."""

from dataclasses import dataclass

from model.io import read


@dataclass(frozen=True)
class SamplingConfig:
    variant: str
    steps: int = 6666
    learning_rate: float = .03
    checkpoint_trials: int = 5000
    validation_trials: int = 10000
    test_trials: int = 20000

    def __post_init__(self):
        if self.variant not in ("stationary_single", "stationary_pooled_z"):
            raise ValueError("Choose stationary_single or stationary_pooled_z")
        if (self.steps, self.learning_rate, self.checkpoint_trials, self.validation_trials, self.test_trials) != (
            6666, .03, 5000, 10000, 20000
        ):
            raise ValueError("Historical stationary preset requires its original budget and trial counts")


def load_config(path):
    return SamplingConfig(**read(path)["sampling"])
