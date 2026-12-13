"""One shared feature-weight update at a time, with original selection banks."""

from types import SimpleNamespace

import numpy as np

from model import adam, evaluation, io, occupancy
from model.environment import task
from sampling_only import features, policy, training, transfer


ELIGIBLE = (1666, 3332, 6666)
COMPONENTS = ("p", "s")
RUNTIME = SimpleNamespace(population=occupancy.population, features=features)


def candidate_scores(items, rows, z, fold, config, roles):
    values = {}
    counts = dict(checkpoint=config.checkpoint_trials, validation=config.validation_trials)
    for role in roles:
        trials = counts[role]
        scores = []
        for (c, data), row in zip(items, rows):
            t = task(c.sigma)
            material, table = transfer.tables(RUNTIME, c, data, z)
            bank = evaluation.visit_bank(t, trials, row["banks"][f"{role}_f{fold}" if fold is not None else role])
            result = evaluation.conditional_trials(t, material, table["first"], bank)
            scores.append(float(result["utility"].mean()))
        values[role+"_utility"] = float(np.mean(scores))
    return values


def run(folder, config, rows, items, checkpoints, identity, *, initial, selection_role, fold=None):
    t = task(rows[0]["sigma"])
    by_step = set(checkpoints)
    if not set(ELIGIBLE).issubset(by_step) or min(by_step) < 0 or max(by_step) != config.steps:
        raise ValueError("Provide the original checkpoint steps, including all three eligible milestones")
    if fold is None:
        c, data = items[0]
        if c.K == 64:
            from model.initialization import factor

            kernels = training.functions(RUNTIME, t, c.K)
            args = (c.q, data["arm"], data["stop"], factor(c.pi)[2], c.tau)
            def vg(z):
                return kernels["vg"](z, *args)

            def initial_objective(z):
                return -float(kernels["value"](z, *args))
        else:
            kernels = policy.rule_kernel(t, c, data["worlds"], data["arm"], data["stop"])
            vg = kernels["vg"]

            def initial_objective(z):
                return -float(kernels["value"](z))
        def independent(z):
            candidate = policy.materialize(c, z, data["arm"], data["stop"])
            return float(evaluation.forward(t, candidate, data["worlds"])["utility"].mean())
        objective = independent
    else:
        pool = training.Pool(RUNTIME, t, items)
        vg = pool.vg
        objective = pool.value
        def independent(z):
            return float(pool.independent(z)[2])
        initial_objective = objective
    keys = ("checkpoint", "validation") if fold is None else (f"checkpoint_f{fold}", f"validation_f{fold}")
    for row in rows:
        if row["banks"][keys[0]] == row["banks"][keys[1]]:
            raise ValueError("Selection and audit banks require distinct seeds")
    if (folder / "resume.json").is_file():
        state = io.restore(folder, identity)
    else:
        state = adam.init(initial)
        if abs(initial_objective(state["z"]) - independent(state["z"])) > 1e-10:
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
        value, gradient = vg(state["z"])
        if abs(-float(value) - objective(state["z"])) > 1e-9:
            raise ValueError("Backward actor objective and forward flow differ")
        adam.adam(state, gradient, config.learning_rate)
        if not np.isfinite(objective(state["z"])):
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
