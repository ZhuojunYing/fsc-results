"""Evaluate a locked acquisition actor on a held-out frozen controller."""

import numpy as np

from model import evaluation, io
from model.diagnostics import stats
from model.environment import task, worlds
from model.model import action_table
from sampling_only import calibration, policy

METRICS = ("reward", "observations", "J")


def action_tables(controller, data, weights):
    """Materialize time-dependent acquisition and the two analytical readouts."""
    policy.validate_weights(weights)
    choice = data["choice"]
    pi, first = policy.actions(weights, data["belief"], data["belief_time"], choice)
    if not np.isfinite(pi).all() or np.max(np.abs(pi.sum(axis=-1) - 1.)) > 1e-12:
        raise ValueError("Invalid joint sampling and stopping table")
    return controller.replace(tau=choice), pi, first


def evaluate_target(row, actor, selected, lock_hash, trials_count, output, resume):
    if actor is not None and (row["index"] not in actor["heldout"] or row["sigma"] != actor["sigma"]):
        raise ValueError("Target must be held out at the actor's registered SD and fold")
    controller, data, paths = calibration.registered_asset(row)
    env = task(controller.sigma)
    if selected:
        weights = io.arrays(selected["weights"], sha256=selected["weights_sha256"])
        controller, ordinary, first = action_tables(controller, data, weights)
    else:
        ordinary, first = None, action_table(env, controller, 0)[0, :3]
    population = evaluation.forward(env, controller, worlds(), first=first, ordinary=ordinary)
    fields = ("reward", "observations", "utility")
    bank = evaluation.visit_bank(env, trials_count, row["banks"]["test"])
    trials = evaluation.conditional_trials(env, controller, first, bank, ordinary=ordinary)
    expected = evaluation.forward(env, controller, bank["worlds"], first=first, ordinary=ordinary)
    checks = {key: stats(trials[key] - expected[key]) for key in trials}
    for check in checks.values():
        check["passed"] = abs(check["mean"]) <= 5 * check["SE"] + 1e-4
    result = dict(
        method=policy.METHOD, lock_sha256=lock_hash, sigma=controller.sigma,
        terminal_choice=policy.TERMINAL_RULE if selected else "native",
        actor=actor["index"] if actor else None, donor_K=actor["capacity"] if actor else "native",
        fold=actor["fold"] if actor else None, target=row["index"], test_K=controller.K, seed=row["seed"],
        test_seed=row["banks"]["test"], weight_sha256=selected["weights_sha256"] if selected else None,
        population={key: float(population[field].mean()) for key, field in zip(METRICS, fields)},
        simulation={key: float(values.mean()) for key, values in trials.items()},
        checks=checks, certified=all(check["passed"] for check in checks.values()),
    )
    folder = io.open_run(output, dict(method=policy.METHOD, lock_sha256=lock_hash, files=paths,
                                     target=row["index"], actor=result["actor"]), resume)
    trial_path = folder / "trials.npz"
    io.save_arrays(trial_path, **trials)
    io.write(folder / "report.json", dict(result, trials_sha256=io.sha(trial_path)))
    return result
