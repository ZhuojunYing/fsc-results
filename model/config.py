"""Validated configuration for the exported noisy Bandit3 fits."""

from dataclasses import dataclass

from model.environment import Task
from model.io import input_path, read


@dataclass(frozen=True)
class ModelConfig:
    router: str
    policy: str
    integration: str
    sigma: float
    K: int
    seed: int
    horizon: int = 30
    cost: float = .01
    clip_observations: bool = False

    def __post_init__(self):
        if self.router == "lookup16":
            if (self.policy, self.integration) != ("factorized", "analytic_bins16"):
                raise ValueError("Lookup Stage A requires the factorized policy and analytic bin masses")
            if (self.sigma not in (4, 6) or self.horizon != 30 or self.cost != .01
                    or self.clip_observations):
                raise ValueError("Lookup Stage A is registered at SD4/6, T30, cost .01, unclipped")
        elif self.router == "quadratic":
            if (self.policy, self.integration) != ("joint", "gh128"):
                raise ValueError("The historical quadratic fit uses a joint policy and GH128")
        else:
            raise ValueError(f"Unknown router {self.router}")
        if type(self.K) is not int or self.K < 2 or type(self.seed) is not int or not 0 <= self.seed < 2**31 - 100:
            raise ValueError("Use integer K >= 2 and a valid independent seed")
        self.task()

    def task(self):
        return Task("bandit3", self.cost, self.horizon, sigma=self.sigma, quadrature_order=128,
                    clip_observations=self.clip_observations)


def load_config(path):
    path = input_path(path)
    config = read(path)
    return path, ModelConfig(**config["model"]), config


def require_cpu_float64():
    """Validate the execution settings before starting a JAX-backed fit."""
    import jax

    if not jax.config.read("jax_enable_x64") or jax.default_backend() != "cpu":
        raise ValueError("Set JAX_ENABLE_X64=1 and JAX_PLATFORM_NAME=cpu before starting the fit")
