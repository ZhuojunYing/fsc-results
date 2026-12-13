"""Training and episode-bank settings for frozen acquisition experiments."""

import math

from model import io
from model.config import CONFIGS

DEFAULT_CONFIG = CONFIGS / "memory_only" / "matched.json"
DEFAULT_TRAINING = io.read(DEFAULT_CONFIG)["training"]


def training_settings(overrides=None):
    overrides = overrides or {}
    defaults = DEFAULT_TRAINING
    if set(overrides) - defaults.keys():
        raise ValueError("Training settings must name replay or closed_loop")
    settings = {}
    for method, standard in defaults.items():
        values = overrides.get(method, {})
        if set(values) - standard.keys():
            raise ValueError(f"Unknown {method} training settings: {sorted(set(values) - standard.keys())}")
        settings[method] = dict(standard, **values)
        for key, value in settings[method].items():
            if type(standard[key]) is int:
                if type(value) is not int or value < 1:
                    raise ValueError(f"{method}.{key} must be a positive integer")
            elif not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{method}.{key} must be positive and finite")
    return settings
