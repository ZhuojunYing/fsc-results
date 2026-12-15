"""Checkpoint receiver-only Adam and materialize its endpoint policies."""

import time

import jax
import numpy as np

from model import io
from model.adam import adam, init

MILESTONES = (0, 20, 100, 200, 500, 1000, 2000, 3000, 4000, 5000)
METRICS = ("reward", "N", "J")


def scores(tables):
    return dict(zip(METRICS, map(float, tables["scores"]), strict=True))


def run(folder, initial, kernels, identity, steps, rate, *, seconds=18000):
    state = (io.restore(folder, identity) if (folder / "resume.json").exists()
             else dict(init(initial), history={}))
    started = time.monotonic()
    previous_wall = state["wall_seconds"]

    def save():
        state["wall_seconds"] = previous_wall + time.monotonic() - started
        io.save_state(folder, state, identity)
        io.write(folder / "progress.json", dict(updates=state["step"], expected=steps,
                                               wall_seconds=state["wall_seconds"], history=state["history"]))

    arrays_path = folder / "initial_tables.npz"
    if not arrays_path.is_file():
        io.save_arrays(arrays_path, **jax.device_get(kernels["tables"](initial)))
    elif "initial_tables_sha256" in state:
        io.verify_hash(arrays_path, state["initial_tables_sha256"])
    state["initial_tables_sha256"] = io.sha(arrays_path)
    if not (folder / "resume.json").exists():
        save()
    baseline = io.arrays(arrays_path)["sampling"]
    stop_at = set(MILESTONES) | {steps}
    while state["step"] < steps:
        step = state["step"]
        if time.monotonic() - started >= seconds:
            save()
            return None
        loss, gradient = jax.device_get(kernels["gradient"](state["z"]))
        if not np.isfinite(loss):
            raise ValueError(f"Nonfinite objective at update {step}")
        state["calls"] += 1
        state["gradients"] += 1
        if step in stop_at and str(step) not in state["history"]:
            record(folder, state, kernels, baseline, gradient, float(loss))
        then = time.monotonic()
        adam(state, gradient, rate)
        state["optimization_seconds"] += time.monotonic() - then
        state["step"] += 1
        if state["step"] % 20 == 0:
            save()
    if str(steps) not in state["history"]:
        loss, gradient = jax.device_get(kernels["gradient"](state["z"]))
        state["calls"] += 1
        state["gradients"] += 1
        record(folder, state, kernels, baseline, gradient, float(loss))
    final = jax.device_get(kernels["tables"](state["z"]))
    io.save_arrays(folder / "final_tables.npz", **final)
    save()
    return scores(final)


def record(folder, state, kernels, baseline, gradient, loss):
    step = state["step"]
    tables = jax.device_get(kernels["tables"](state["z"]))
    np.testing.assert_allclose(tables["scores"][2], -loss, atol=1e-10, rtol=0)
    if any(not np.isfinite(values).all() for values in gradient.values()):
        raise ValueError(f"Nonfinite receiver gradient at update {step}")
    mass = tables["joint"].sum(axis=1)
    active = mass > 0.
    arm_weights = mass[:-1] * tables["continuation"]
    arm_weights /= arm_weights.sum() or 1.
    change = .5 * abs(tables["sampling"] - baseline).sum(axis=-1)
    path = folder / f"update_{step:04d}.npz"
    io.save_arrays(path, **state["z"])
    state["history"][str(step)] = dict(
        **scores(tables), checkpoint_sha256=io.sha(path),
        gradients={key: float(np.linalg.norm(values)) for key, values in gradient.items()},
        labels_by_observation=active.sum(axis=1).tolist(),
        label_mass=mass.sum(axis=0).tolist(),
        stopping_distribution=tables["termination"].tolist(),
        conditional_arm_means=np.einsum("tm,tma->a", arm_weights, tables["sampling"]).tolist(),
        sampling_change_TV=float(np.sum(arm_weights * change)),
    )
