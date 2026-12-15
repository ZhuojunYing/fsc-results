"""Bind frozen sampling weights and the archived mandatory first action."""

from pathlib import Path

import numpy as np

from model import io, physical
from sampling_only import calibration, design, fit, policy

SOURCE_DIRECTORY = Path("runs/memory_sources")
REGISTRY = Path("runs/sampling/sources.json")


def archive_source(path, source):
    metadata = io.read(path)
    spec = metadata["spec"]
    if ((metadata["sigma"], metadata["source_K"], metadata["fold"]) !=
            (source["sigma"], source["K"], source["fold"])
            or metadata["selection_uses_heldout"] is not False
            or metadata["conditioning"] not in ("stationary", "time-conditioned")
            or (spec["architecture"], spec["representation"], spec["activation"])
            != ("equivariant8x8", "joint", "relu")
            or metadata["arm_order"] != [0, 1, 2]
            or metadata["permutations"] != [np.argsort(inverse).tolist() for _, inverse in policy.ARM_MAPS]
            or metadata["belief_multiplier"] != len(physical.WORLDS)
            or metadata["task"] != dict(worlds=len(physical.WORLDS), horizon=physical.T,
                                        cost=physical.COST, normalizer=physical.NORMALIZER)):
        raise ValueError(f"Incompatible archived sampling lock {path}")
    name = Path(metadata["arrays"])
    if name.name != str(name):
        raise ValueError(f"Expected a bundle-local archive filename in {path}")
    arrays = io.arrays(path.with_name(name.name), sha256=metadata["arrays_sha256"])
    weights = {key: arrays[key] for key in metadata["parameter_keys"]}
    policy.validate_weights(weights)
    np.testing.assert_array_equal(arrays["worlds"], physical.WORLDS)
    belief = arrays["reference_belief"]
    expected_shape = (source["K"], len(physical.WORLDS))
    if metadata["conditioning"] == "time-conditioned":
        expected_shape = (physical.T, *expected_shape)
    if (belief.shape != expected_shape or not np.isfinite(belief).all() or belief.min() < 0
            or np.max(abs(belief.sum(axis=-1) - 1.)) > 1e-12):
        raise ValueError("Invalid archived source beliefs")
    arms = policy.probabilities(weights, belief)[0]
    np.testing.assert_allclose(arms, arrays["reference_probabilities"], atol=2e-14, rtol=0)
    first = arrays["reference_probabilities"].reshape(-1, 3)[0]
    binding = dict(
        format="archived_option_d", conditioning=metadata["conditioning"], spec=spec,
        source=str(path), source_sha256=io.sha(path), checkpoint_sha256=metadata["selection"]["sha256"],
        checkpoint_update=metadata["selection"]["step"],
        reference_controller=metadata["reference_controller"], arrays_sha256=metadata["arrays_sha256"],
        reference_probability_max_error=float(np.max(abs(arms - arrays["reference_probabilities"]))),
    )
    return dict(weights, first=first), binding


def release_source(doc, actor, locked, lock_path):
    chosen = locked["selected"][str(actor["index"])]
    selection = io.read(chosen["selection"], sha256=chosen["selection_sha256"])
    if selection["test_used"] is not False or selection["chosen"]["sha256"] != chosen["weights_sha256"]:
        raise ValueError("Expected a training-selected sampling-only lock")
    weights = io.arrays(chosen["weights"], sha256=chosen["weights_sha256"])
    policy.validate_weights(weights)
    reference = doc["sources"][actor["train"][0]]
    _, data, files = calibration.registered_asset(reference)
    first = policy.probabilities(weights, data["belief"][0])[0]
    binding = dict(
        format=doc["method"], conditioning="time-conditioned", source=str(lock_path),
        source_sha256=io.sha(lock_path), registry_sha256=locked["registry_sha256"],
        checkpoint_sha256=chosen["weights_sha256"], checkpoint_update=selection["chosen"]["step"],
        reference_controller=reference["seed"], reference_files=files,
    )
    return dict(weights, first=first), binding


def resolve(slots, source_dir=None, registry=None, actor_lock=None):
    if source_dir is not None and (registry is not None or actor_lock is not None):
        raise ValueError("Use either exported source bundles or a release sampling registry and actor lock")
    if registry is None and actor_lock is None:
        folder = (source_dir or SOURCE_DIRECTORY).resolve()
        for row in slots:
            path = folder / f"SD{row['sigma']:g}_K{row['K']}.json"
            if path.is_file():
                arrays, binding = archive_source(path, row)
                yield row, arrays, binding
        return

    registry = io.input_path(registry or REGISTRY)
    lock = io.input_path(actor_lock or registry.with_name("actors.lock.json"))
    doc, _ = design.catalog(registry, methods=(policy.METHOD, policy.NATIVE_CHOICE_METHOD))
    locked = fit.load_lock(lock, registry, doc)
    matched = {(a["sigma"], a["capacity"], a["fold"]): a for a in doc["actors"]}
    for row in slots:
        actor = matched.get((row["sigma"], row["K"], row["fold"]))
        if actor is not None:
            arrays, binding = release_source(doc, actor, locked, lock)
            yield row, arrays, binding


def load(root, row):
    arrays = io.arrays(root / row["file"], sha256=row["sha256"])
    first = arrays.pop("first")
    policy.validate_weights(arrays)
    if first.shape != (3,) or not np.isfinite(first).all() or first.min() < 0 or abs(first.sum() - 1.) > 1e-12:
        raise ValueError("Invalid archived mandatory first-action probabilities")
    return arrays, first
