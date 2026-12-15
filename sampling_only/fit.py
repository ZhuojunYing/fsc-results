"""Pooled Adam training, training-fold selection, and the held-out evaluation lock."""

from pathlib import Path

import numpy as np

from model import adam, evaluation, io
from model.config import require_cpu_float64
from model.environment import task
from sampling_only import calibration, policy, training, transfer


def candidate_score(pool, weights, seeds, trials):
    utilities = []
    for (controller, data), seed in zip(pool.items, seeds, strict=True):
        candidate, ordinary, first = transfer.action_tables(controller, data, weights)
        bank = evaluation.visit_bank(pool.t, trials, seed)
        result = evaluation.conditional_trials(pool.t, candidate, first, bank, ordinary=ordinary)
        utilities.append(float(result["utility"].mean()))
    return float(np.mean(utilities))


def train_start(folder, pool, config, banks, identity, initial):
    checkpoint_steps = set(config.checkpoints)
    eligible = set(config.eligible_steps)
    if (folder / "resume.json").is_file():
        state = io.restore(folder, identity)
        policy.validate_weights(state["z"])
    else:
        policy.validate_weights(initial)
        state = adam.init(initial)
        if abs(pool.value(initial) - pool.independent_value(initial)) > 1e-10:
            raise ValueError("Initial actor objective and independent flow differ")
        state.update(calls=2, chosen=[])
        io.save_state(folder, state, identity)

    checkpoints = folder / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    io.verify({folder / record["checkpoint"]: record["sha256"] for record in state["chosen"]})
    recorded = {record["step"] for record in state["chosen"]}
    for step in range(state["step"], config.steps + 1):
        if step in checkpoint_steps and step not in recorded:
            artifact = checkpoints / f"step_{step}.npz"
            io.save_arrays(artifact, **state["z"])
            record = dict(step=step, checkpoint=str(artifact.relative_to(folder)), sha256=io.sha(artifact),
                          checkpoint_utility=candidate_score(pool, state["z"], banks["checkpoint"],
                                                             config.checkpoint_trials))
            if step in eligible:
                record["validation_utility"] = candidate_score(pool, state["z"], banks["validation"],
                                                                config.validation_trials)
            state["chosen"].append(record)
        if step % 10 == 0 or step in checkpoint_steps:
            io.save_state(folder, state, identity)
        if step == config.steps:
            break

        value, gradient = pool.vg(state["z"])
        if abs(-float(value) - pool.value(state["z"])) > 1e-9:
            raise ValueError("Backward actor objective and forward flow differ")
        adam.adam(state, gradient, config.learning_rate)
        if not np.isfinite(pool.value(state["z"])):
            raise ValueError("Candidate actor objective is nonfinite")
        state.update(step=step + 1, calls=state["calls"] + 3, gradients=state["gradients"] + 1)

    if state["calls"] != config.call_budget or state["gradients"] != config.steps:
        raise ValueError("Full actor budget is incomplete")
    io.save_arrays(folder / "endpoint.npz", **state["z"])
    outcome = dict(chosen=min((r for r in state["chosen"] if r["step"] in eligible),
                              key=lambda r: (-r["validation_utility"], r["step"])),
                   candidates=state["chosen"], calls=state["calls"], updates=state["step"], test_used=False)
    io.write(folder / "selection.json", outcome)
    return outcome


def run_pool(doc, config, registry, actor, output, resume):
    require_cpu_float64()
    rows = [doc["sources"][index] for index in actor["train"]]
    banks = {role: [row["banks"][f"{role}_f{actor['fold']}"] for row in rows]
             for role in ("checkpoint", "validation")}
    if len(set(banks["checkpoint"] + banks["validation"])) != 2 * len(rows):
        raise ValueError("Checkpoint and validation banks require distinct seeds")

    items, paths = [], {}
    for row in rows:
        controller, data, files = calibration.registered_asset(row)
        items.append((controller, data))
        paths.update(files)
    pool = training.Pool(task(actor["sigma"]), items)
    identity = dict(method=policy.METHOD, registry_sha256=io.sha(registry), files=paths, actor=actor)
    folder = io.open_run(output, identity, resume)
    io.write(folder / "resolved.json", dict(
        sampling=doc["config"], actor=actor, architecture=policy.SHAPES, method=policy.METHOD,
        task=dict(sigma=actor["sigma"], horizon=pool.t.T, cost=pool.t.opportunity),
        optimizer="adam", terminal_choice=policy.TERMINAL_RULE,
        namespace=doc["namespace"], inputs=identity["files"],
    ))
    candidates, budgets = [], []
    for row in doc["starts"]:
        if row["actor"] != actor["index"]:
            continue
        start = row["start"]
        slot = folder / f"start_{start}"
        slot.mkdir(exist_ok=True)
        initial = policy.initial_weights(row["initialization_seed"])
        result = train_start(slot, pool, config, banks, dict(identity, start=start), initial)
        budgets.append(dict(start=start, calls=result["calls"], updates=result["updates"]))
        for record in result["candidates"]:
            candidates.append(dict(record, start=start, checkpoint=str(Path(slot.name) / record["checkpoint"])))
    eligible = (row for row in candidates if row["step"] in config.eligible_steps)
    choice = min(eligible, key=lambda row: (-row["validation_utility"], row["step"], row["start"]))
    io.verify(paths)
    weights = io.arrays(folder / choice["checkpoint"], sha256=choice["sha256"])
    scores = [dict(target=row["index"], reward=float(r), observations=float(n), J=float(j))
              for row, (r, n, j) in zip(rows, pool.flow(weights), strict=True)]
    io.write(folder / "selection.json", dict(chosen=choice, candidates=candidates, budgets=budgets,
                                             training_scores=scores, test_used=False))
    return dict(output_dir=str(folder), chosen=choice)


def lock_actors(doc, config, registry, fits_dir, output):
    if output.exists():
        raise ValueError(f"Actor lock already exists at {output}")
    digest = io.sha(registry)
    budgets = [dict(start=i, calls=config.call_budget, updates=config.steps) for i in range(config.starts)]
    expected = {(start, step) for start in range(config.starts) for step in config.eligible_steps}
    selected = {}
    for actor in doc["actors"]:
        index = actor["index"]
        selection = io.input_path(fits_dir / f"actor_{index}" / "selection.json")
        run_path = io.input_path(selection.with_name("run.json"))
        record, run = io.read(selection), io.read(run_path)
        if (record.get("test_used"), record.get("budgets")) != (False, budgets):
            raise ValueError(f"Actor {index} lacks full-budget, training-only selection")
        if (run.get("method"), run.get("registry_sha256"), run.get("actor")) != (policy.METHOD, digest, actor):
            raise ValueError(f"Selection does not match registered actor {index}")
        candidates = [row for row in record["candidates"] if row["step"] in config.eligible_steps]
        if {(row["start"], row["step"]) for row in candidates} != expected or len(candidates) != len(expected):
            raise ValueError(f"Actor {index} is missing eligible checkpoints")
        choice = min(candidates, key=lambda row: (-row["validation_utility"], row["step"], row["start"]))
        if choice != record["chosen"] or [row["target"] for row in record["training_scores"]] != actor["train"]:
            raise ValueError(f"Actor {index} selection differs from the training-fold records")
        weights = io.input_path(choice["checkpoint"], selection.parent)
        policy.validate_weights(io.arrays(weights, sha256=choice["sha256"]))
        selected[str(index)] = dict(selection=str(selection), selection_sha256=io.sha(selection),
                                    run_sha256=io.sha(run_path), weights=str(weights),
                                    weights_sha256=choice["sha256"])
    io.write(output, dict(method=policy.METHOD, registry_sha256=digest, selected=selected))
    return dict(lock=str(output), actors=len(selected))


def load_lock(path, registry, doc):
    locked = io.read(path)
    if (locked.get("method"), locked.get("registry_sha256")) != (doc["method"], io.sha(registry)):
        raise ValueError("Actor lock belongs to a different study")
    if set(locked["selected"]) != {str(actor["index"]) for actor in doc["actors"]}:
        raise ValueError("Both folds must be completely locked before held-out evaluation")
    for record in locked["selected"].values():
        selection = Path(record["selection"])
        io.verify({selection: record["selection_sha256"], selection.with_name("run.json"): record["run_sha256"],
                   record["weights"]: record["weights_sha256"]})
    return locked
