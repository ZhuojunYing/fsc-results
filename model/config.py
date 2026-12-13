"""Validated configuration for the exported noisy Bandit3 fits."""

from dataclasses import dataclass
from pathlib import Path

from model.environment import Task
from model.io import input_path, read

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MODEL_CONFIGS = {"quadratic": "dense_quadratic.json", "lookup": "lookup.json"}
OPTIMIZERS = {"quadratic": "tabu-adam", "lookup": "adam"}
BASE_DIRS = {"quadratic": "runs/base", "lookup": "runs/base_lookup"}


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
        integrations = {"quadratic": "gh128", "lookup": "analytic_bins16"}
        if self.router not in integrations or self.policy != "joint" or self.integration != integrations[self.router]:
            raise ValueError("Use a joint FSC with quadratic GH128 or analytic 16-bin lookup routing")
        if self.router == "lookup" and (self.sigma not in (4., 6.) or self.clip_observations):
            raise ValueError("The lookup router supports Gaussian SD 4 or 6 with unbounded tails")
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
