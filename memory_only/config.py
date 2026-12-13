"""Replay and closed-loop settings for the existing receiving-controller models."""

from dataclasses import dataclass

from model.io import read


@dataclass(frozen=True)
class ReceiverConfig:
    method: str
    sigma: float
    K: int
    seed: int
    multiplier: int = 1
    family: str = "L"
    integration: str = "adaptive"

    def __post_init__(self):
        if self.method not in ("replay", "closed_loop") or self.sigma not in (4., 6.):
            raise ValueError("Use replay or closed_loop at registered SD4/6")
        if type(self.K) is not int or self.K < 2 or type(self.seed) is not int or self.seed < 0:
            raise ValueError("Use a valid receiver capacity and independent seed")
        if self.multiplier not in (1, 2, 4):
            raise ValueError("Receiver budget must be the registered 1x, 2x or 4x")
        if self.family not in ("L", "Q") or self.integration not in ("adaptive", "gh128"):
            raise ValueError("Unknown closed-loop receiver or numerical method")
        if self.method == "replay" and (self.family != "L" or self.integration != "adaptive"):
            raise ValueError("Stage B uses the lookup receiver. Replay has no Gaussian integration.")


STAGE_B = dict(epochs=200, train_trials=32768, checkpoint_trials=5000, selection_trials=10000,
               test_trials=20000, batch=256, learning_rate=.003, gradient_clip=10., checkpoint_every=10)


def load_config(path):
    return ReceiverConfig(**read(path)["receiver"])
