"""Complementary seed folds and independent episode banks."""

from dataclasses import asdict

import numpy as np

from model import io, study
from sampling_only.config import SamplingConfig
from sampling_only.policy import METHOD

BANK_ROLES = ("checkpoint_f0", "validation_f0", "checkpoint_f1", "validation_f1", "test")
BASE_MILESTONES = [5000, 10000, 20000]


def plan(config):
    half = config.train_seeds_per_fold
    seeds = np.arange(1, 2 * half + 1)
    rows = study.source_slots(seeds.tolist(), sigmas=config.sigmas, capacities=config.capacities)
    permutation = np.random.default_rng(config.split_seed).permutation(seeds).tolist()
    groups = [permutation[:half], permutation[half:]]
    folds = [dict(fold=fold, train=groups[fold], test=groups[1 - fold]) for fold in range(len(groups))]
    actors, starts, transfers = [], [], []
    for sigma in config.sigmas:
        cohort = [row for row in rows if row["sigma"] == sigma]
        for split in folds:
            fold = split["fold"]
            training = [row for row in cohort if row["seed"] in split["train"]]
            heldout = [row for row in cohort if row["seed"] in split["test"]]
            for capacity in (*config.capacities, "U"):
                index = len(actors)
                train = [row["index"] for row in training if capacity == "U" or row["K"] == capacity]
                actors.append(dict(index=index, sigma=sigma, fold=fold, capacity=capacity,
                                   train=train, heldout=[row["index"] for row in heldout]))
                for start in range(config.starts):
                    # Paired SD/K slots share initial draws for a given fold and start.
                    seed = [config.split_seed, fold, start, 713821, 512, 8, 8]
                    starts.append(dict(index=len(starts), actor=index, start=start, initialization_seed=seed))
                for row in heldout:
                    transfers.append(dict(index=len(transfers), actor=index, target=row["index"], sigma=sigma,
                                          fold=fold, donor_K=capacity, target_K=row["K"], seed=row["seed"]))
    return dict(method=METHOD, config=asdict(config), sources=rows, actors=actors,
                split=dict(seed=config.split_seed, permutation=permutation, folds=folds),
                starts=starts, transfers=transfers)


def bank_seeds(namespace, index):
    return {
        role: int(np.random.SeedSequence([namespace, index, i, 911641]).generate_state(1)[0])
        for i, role in enumerate(BANK_ROLES)
    }


def catalog(registry, *, methods=(METHOD,)):
    document = io.read(registry)
    if document["method"] not in methods:
        raise ValueError("Registry uses a different sampling protocol. Use a fresh --registry for Option D")
    config = SamplingConfig(**document["config"])
    expected = plan(config)
    for key in ("split", "actors", "starts", "transfers"):
        if document[key] != expected[key]:
            raise ValueError(f"Source registry differs from its configured design in {key}")
    if len(document["sources"]) != len(expected["sources"]):
        raise ValueError("Source registry has a different cohort size")
    for row, slot in zip(document["sources"], expected["sources"]):
        if any(row.get(key) != value for key, value in slot.items()):
            raise ValueError("Source registry differs from its configured source order")
        if row["banks"] != bank_seeds(document["namespace"], row["index"]):
            raise ValueError("Source registry differs from the registered bank seeds")
        if row["recipe_sha256"] != document["base_recipe_sha256"]:
            raise ValueError("All source slots must use the same base training recipe")
    return document, config


def register(base_dir, cache_dir, output, namespace, config, base_recipe):
    document = plan(config)
    recipe_path = io.input_path(base_recipe)
    recipe = io.read(recipe_path)
    settings = recipe["settings"]
    if (settings["training_worlds"], settings["refresh_training_worlds"], recipe["milestones"],
            recipe["checkpoint_trials"]) != (2048, True, BASE_MILESTONES, 5000):
        raise ValueError("Use the registered base training bank and cumulative call milestones")
    recipe_digest = io.sha(recipe_path)
    used = set()
    for row in document["sources"]:
        index = row["index"]
        banks = bank_seeds(namespace, index)
        if len(set(banks.values())) != len(banks) or used.intersection(banks.values()):
            raise ValueError("Bank seed collision. Choose another namespace before fitting.")
        used.update(banks.values())
        cache = study.slot_path(cache_dir.resolve(), row["sigma"], row["K"], row["seed"])
        row.update(base_dir=str(base_dir.resolve()), recipe_sha256=recipe_digest, banks=banks,
                   calibration=str(cache / "calibration.npz"))
    if output.exists():
        raise ValueError(f"Source registry already exists at {output}")
    io.write(output, dict(document, namespace=namespace, base_recipe_sha256=recipe_digest))
    return dict(registry=str(output), sources=len(document["sources"]), actors=len(document["actors"]),
                starts=len(document["starts"]), transfers=len(document["transfers"]))
