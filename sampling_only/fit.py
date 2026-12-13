"""One shared feature-weight update at a time, with original selection banks."""

from pathlib import Path

import numpy as np

from model import adam, evaluation, io
from model.config import require_cpu_float64
from model.environment import task
from sampling_only import calibration, design, policy, training, transfer


ELIGIBLE = (1666, 3332, 6666)


def candidate_scores(items, rows, z, fold, config, roles):
    values = {}
    counts = dict(checkpoint=config.checkpoint_trials, validation=config.validation_trials)
    for role in roles:
        trials = counts[role]
        scores = []
        for (c, data), row in zip(items, rows):
            t = task(c.sigma)
            material, first = transfer.tables(c, data, z, config.actor)
            bank = evaluation.visit_bank(t, trials, row["banks"][f"{role}_f{fold}" if fold is not None else role])
            result = evaluation.conditional_trials(t, material, first, bank)
            scores.append(float(result["utility"].mean()))
        values[role+"_utility"] = float(np.mean(scores))
    return values


def run(folder, config, rows, items, checkpoints, identity, *, initial, selection_role, fold=None):
    t = task(rows[0]["sigma"])
    by_step = set(checkpoints)
    if not set(ELIGIBLE).issubset(by_step) or min(by_step) < 0 or max(by_step) != config.steps:
        raise ValueError("Provide the original checkpoint steps, including all three eligible milestones")
    pool = training.Pool(t, items, config.actor)

    keys = ("checkpoint", "validation") if fold is None else (f"checkpoint_f{fold}", f"validation_f{fold}")
    for row in rows:
        if row["banks"][keys[0]] == row["banks"][keys[1]]:
            raise ValueError("Selection and audit banks require distinct seeds")
    if (folder / "resume.json").is_file():
        state = io.restore(folder, identity)
        policy.validate_weights(state["z"], config.actor)
    else:
        policy.validate_weights(initial, config.actor)
        state = adam.init(initial)
        if abs(pool.value(state["z"]) - float(pool.independent(state["z"])[2])) > 1e-10:
            raise ValueError("Initial backward objective and independent flow differ")
        state.update(calls=2, chosen=[])
        io.save_state(folder, state, identity)
    checkpoints_folder = folder / "checkpoints"
    checkpoints_folder.mkdir(exist_ok=True)
    for record in state["chosen"]:
        io.verify({str(folder / record["checkpoint"]): record["sha256"]})
    for step in range(state["step"], config.steps + 1):
        if step in by_step and not any(record["step"] == step for record in state["chosen"]):
            artifact = checkpoints_folder / f"step_{step}.npz"
            io.save_arrays(artifact, **state["z"])
            roles = ("checkpoint", "validation") if fold is not None and step in ELIGIBLE else ("checkpoint",)
            metrics = candidate_scores(items, rows, state["z"], fold, config, roles)
            state["chosen"].append(dict(step=step, checkpoint=str(artifact.relative_to(folder)),
                                        sha256=io.sha(artifact), **metrics))
        if step % 10 == 0 or step in by_step:
            io.save_state(folder, state, identity)
        if step == config.steps:
            break
        value, gradient = pool.vg(state["z"])
        if abs(-float(value) - pool.value(state["z"])) > 1e-9:
            raise ValueError("Backward actor objective and forward flow differ")
        adam.adam(state, gradient, config.learning_rate)
        if not np.isfinite(pool.value(state["z"])):
            raise ValueError("Candidate actor objective is nonfinite")
        state.update(step=step+1, calls=state["calls"]+3, gradients=state["gradients"]+1)
    if state["calls"] != 2 + 3 * config.steps or state["gradients"] != config.steps:
        raise ValueError("Full actor budget is incomplete")
    choice = min((r for r in state["chosen"] if r["step"] in ELIGIBLE),
                 key=lambda r: (-r[selection_role+"_utility"], r["step"]))
    if fold is None:
        selected = io.arrays(folder / choice["checkpoint"])
        choice = dict(choice, **candidate_scores(items, rows, selected, None, config, ("validation",)))
    io.save_arrays(folder / "endpoint.npz", **state["z"])
    outcome = dict(chosen=choice, candidates=state["chosen"], calls=state["calls"],
                   updates=state["step"], test_used=False)
    io.write(folder / "selection.json", outcome)
    return outcome


def run_pool(args, registry, doc, entries, cfg, config_path):
    require_cpu_float64()
    actor = {row["index"]: row for row in doc["actors"]}[args.actor]
    rows = [entries[i] for i in actor["train"]]
    # The fitter receives only train-fold checkpoint and validation banks.
    roles = (f"checkpoint_f{actor['fold']}", f"validation_f{actor['fold']}")
    rows = [dict(row, banks={role: row["banks"][role] for role in roles}) for row in rows]
    items, paths = calibration.bind_assets(rows, registry)
    identity = dict(method=policy.METHODS[cfg.actor], registry_sha256=io.sha(registry), config_sha256=io.sha(config_path),
                    files=paths, actor=actor)
    folder = io.open_run(args.output_dir, identity, args.resume)
    candidates, budgets = [], []
    for row in doc["pooled_starts"]:
        if row["actor"] != args.actor:
            continue
        slot = folder / f"start_{row['start']}"
        slot.mkdir(exist_ok=True)
        result = run(slot, cfg, rows, items, doc["checkpoints"], dict(identity, start=row["start"]),
                         initial=design.initializer(row, cfg.actor), selection_role="validation", fold=actor["fold"])
        budgets.append(dict(start=row["start"], calls=result["calls"], updates=result["updates"]))
        for record in result["candidates"]:
            candidates.append(dict(record, start=row["start"],
                                   checkpoint=str(Path(slot.name) / record["checkpoint"])))
    eligible = (row for row in candidates if row["step"] in ELIGIBLE)
    choice = min(eligible, key=lambda row: (-row["validation_utility"], row["step"], row["start"]))
    weights_path = folder / choice["checkpoint"]
    io.verify(dict(paths, **{str(weights_path): choice["sha256"]}))
    weights = io.arrays(weights_path)
    training_scores = training.Pool(task(actor["sigma"]), items, cfg.actor).flow(weights, individual=True)
    scores = [dict(target=row["index"], reward=float(r), observations=float(n), J=float(j))
              for row, (r, n, j) in zip(rows, training_scores)]
    io.write(folder / "selection.json", dict(chosen=choice, candidates=candidates, budgets=budgets,
                                             training_scores=scores, test_used=False))
    return dict(output_dir=str(folder), chosen=choice)


def selected_actor(selection, registry_hash, actor, architecture="features"):
    run_path = io.input_path(selection.with_name("run.json"))
    record, run = io.read(selection), io.read(run_path)
    expected = [dict(start=i, calls=20000, updates=6666) for i in range(3)]
    if (record.get("test_used"), record.get("budgets")) != (False, expected):
        raise ValueError("Lock requires three full-budget starts and training-only checkpoint selection")
    if (run.get("method"), run.get("registry_sha256"), run.get("actor")) != (policy.METHODS[architecture], registry_hash, actor):
        raise ValueError("Selection does not match the registered joint actor and fold")
    candidates = [row for row in record["candidates"] if row["step"] in ELIGIBLE]
    if {(row["start"], row["step"]) for row in candidates} != {
        (start, step) for start in range(3) for step in ELIGIBLE
    } or len(candidates) != 9:
        raise ValueError("Selection is missing an eligible checkpoint")
    choice = min(candidates, key=lambda row: (-row["validation_utility"], row["step"], row["start"]))
    if choice != record["chosen"] or [row["target"] for row in record["training_scores"]] != actor["train"]:
        raise ValueError("Selection receipt differs from the training-fold candidates or scores")
    weights = io.input_path(choice["checkpoint"], selection.parent)
    io.verify({str(weights): choice["sha256"]})
    policy.validate_weights(io.arrays(weights), architecture)
    return dict(selection=str(selection), selection_sha256=io.sha(selection),
                run_sha256=io.sha(run_path), weights=str(weights), weights_sha256=choice["sha256"])


def lock_actors(registry, doc, fits_dir, output, architecture="features"):
    if output.exists():
        raise ValueError("The actor lock already exists")
    digest = io.sha(registry)
    selected = {}
    for actor in doc["actors"]:
        index = actor["index"]
        path = io.input_path(fits_dir / f"actor_{index}" / "selection.json")
        selected[str(index)] = selected_actor(path, digest, actor, architecture)
    io.write(output, dict(method=policy.METHODS[architecture], registry_sha256=digest, selected=selected))
    return dict(lock=str(output), actors=len(selected))


def load_lock(path, registry, doc):
    digest = io.sha(registry)
    locked = io.read(path)
    if locked.get("method") not in policy.METHODS.values() or locked.get("registry_sha256") != digest:
        raise ValueError("Actor lock belongs to a different registry or method")
    if set(locked["selected"]) != {str(a["index"]) for a in doc["actors"]}:
        raise ValueError("Both folds must be completely locked before held-out evaluation")
    for record in locked["selected"].values():
        path = Path(record["selection"])
        io.verify({str(path): record["selection_sha256"], str(path.with_name("run.json")): record["run_sha256"],
                   record["weights"]: record["weights_sha256"]})
    return locked
