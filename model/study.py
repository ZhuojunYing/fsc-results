"""Shared source identities for fresh dense quadratic fits and their analyses."""

from pathlib import Path

from model import io

CAPACITIES = (4, 8, 16, 32, 64)
SIGMAS = (4., 6.)


def source_slots(seeds, *, sigmas=SIGMAS, capacities=CAPACITIES):
    return [dict(index=index, sigma=sigma, K=K, seed=seed)
            for index, (sigma, K, seed) in enumerate(
                (sigma, K, seed) for sigma in sigmas for K in capacities for seed in seeds)]


def slot_path(root, sigma, K, seed):
    return Path(root) / f"SD{sigma:g}" / f"K{K}" / f"seed{seed}"


def selected_base(root, row, *, recipe_sha256=None, milestones=None, quadratic_bandit=False):
    folder = slot_path(root, row["sigma"], row["K"], row["seed"])
    finish = io.read(io.input_path(folder / "selection.json"))
    run = io.read(io.input_path(folder / "run.json"))
    if (finish.get("status") != "complete" or finish.get("test_used_for_selection") is not False
            or any(run["model"][key] != row[key] for key in ("sigma", "K", "seed"))):
        raise ValueError(f"Wrong base fit or incomplete checkpoint selection at {folder}")
    if quadratic_bandit or recipe_sha256 is not None:
        from model.config import ModelConfig

        model = ModelConfig(**run["model"])
        if (model.router, model.horizon, model.cost, model.clip_observations) != ("quadratic", 30, .01, False):
            raise ValueError(f"Reference controller uses a different task at {folder}")
    if recipe_sha256 is not None and (run["recipe_sha256"] != recipe_sha256
            or [record["allowance"] for record in finish["milestones"]] != milestones):
        raise ValueError(f"Reference controller uses a different base training recipe at {folder}")
    record = finish["selected"]
    checkpoint = io.input_path(record["checkpoint"], folder)
    io.verify_hash(checkpoint, record["sha256"])
    return checkpoint, record["sha256"]
