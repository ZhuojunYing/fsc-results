"""Receiver optimization and independent evaluation settings."""

import math

from model import io
from model.config import CONFIGS

DEFAULT_CONFIG = CONFIGS / "memory_only" / "matched.json"
_DEFAULTS = io.read(DEFAULT_CONFIG)
DEFAULT_ROUTER = _DEFAULTS["router"]
ROUTER_FAMILIES = {"quadratic": "Q", "lookup": "L"}


def receiver_family(router):
    if router not in ROUTER_FAMILIES:
        raise ValueError("Receiver router must be quadratic or lookup")
    return ROUTER_FAMILIES[router]


def resolve_settings(recipe):
    resolved = dict(router=DEFAULT_ROUTER, namespace=_DEFAULTS["namespace"], source_fold=0)
    resolved.update(recipe)
    receiver_family(resolved["router"])
    if type(resolved["namespace"]) is not int or resolved["namespace"] < 0:
        raise ValueError("namespace must be a nonnegative integer")
    if type(resolved["source_fold"]) is not int or resolved["source_fold"] not in (0, 1):
        raise ValueError("source_fold must be 0 or 1")
    for section in ("training", "evaluation"):
        defaults = _DEFAULTS[section]
        supplied = recipe.get(section, {})
        extra = supplied.keys() - defaults.keys()
        if extra:
            raise ValueError(f"Unknown {section} settings: {sorted(extra)}")
        resolved[section] = dict(defaults, **supplied)
    steps = resolved["training"]["steps"]
    if type(steps) is not int or steps < 1:
        raise ValueError("training.steps must be a positive integer")
    rate = resolved["training"]["learning_rate"]
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError("training.learning_rate must be positive and finite")
    for key, count in resolved["evaluation"].items():
        if type(count) is not int or count < 2:
            raise ValueError(f"evaluation.{key} must be an integer of at least 2")
    return resolved
