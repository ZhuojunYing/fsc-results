"""Portable driver for the original mixed-call quadratic schedule."""

import numpy as np

from model import native, quadratic, reward_router
from model.evaluation import quadratic_checkpoint_bank
from model.base_training import tabu
from model.io import read, save_state, restore, sha, write


def fit(config, recipe, folder, identity):
    task = config.task()
    settings = dict(tabu.SETTINGS, **recipe["settings"])
    settings.update(coordinates="native", task="bandit3", horizon=task.T,
                    target_cost=task.opportunity, sigma=task.sigma, K=config.K,
                    quadrature_order=task.quadrature_order, clip_observations=task.clip_observations)
    if not settings.get("refresh_training_worlds") or "training_worlds" not in settings:
        raise ValueError("Native recipe must specify its refreshed training bank and original seeds")
    milestones = recipe["milestones"]
    if not milestones or list(milestones) != sorted(set(milestones)) or min(milestones) < 10:
        raise ValueError("Provide the original increasing cumulative objective-call milestones")
    checkpoint_bank, bank_seeds = recipe["checkpoint_trials"], recipe["checkpoint_bank"]
    banks = quadratic_checkpoint_bank(bank_seeds, checkpoint_bank, task.T)
    c = quadratic.initial(task, config.K, config.seed)
    worlds, _ = native.training_bank(task, settings)
    kernels = quadratic.functions(task, c.K, worlds, settings["chunk"])
    kernels["value"](native.pack(c)).block_until_ready()
    kernels["vg"](native.pack(c))[0].block_until_ready()
    kernels["full_vg"](*reward_router.coordinates(c))[0].block_until_ready()
    if (folder / "resume.json").is_file():
        saved = restore(folder, identity)
        state = saved["payload"]["state"]
        completed = saved["completed"]
        o = native.Oracle.__new__(native.Oracle)
        o.t, o.worlds, o.kernels, o.observer = task, worlds, kernels, None
        for key in tabu.ORACLE_FIELDS:
            setattr(o, key, saved["payload"]["oracle"][key])
        o.budget = tabu.budget_from_snapshot(saved["payload"], milestones[-1], settings["seconds"])
        o.settings = state["settings"]
        native.restore_training_bank(state, o)
    else:
        o = native.Oracle(task, c, worlds, settings, tabu.AtomicBudget(settings["seconds"], milestones[-1]), kernels)
        state = tabu.new_state(c, config.seed, settings)
        native.initialize_training_bank(state, o)
        c.save(folder / "initial.npz")
        completed = []
    for record in completed:
        if sha(folder / record["checkpoint"]) != record["sha256"]:
            raise ValueError("A selected milestone artifact changed")

    def checkpoint():
        native.compact_history(state)
        save_state(folder, {"payload": tabu.snapshot(state, o), "completed": completed}, identity)

    def commit(s, _):
        if s["microsteps"] % 10 == 0 or s["stage"] in ("new_move", "adapt_init", "release_init", "done", "finish"):
            checkpoint()

    for limit in milestones[len(completed):]:
        o.budget.limit = limit
        state["settings"]["evaluations"] = limit
        o.settings = state["settings"]
        outcome = quadratic.run_function()(state, o, commit)
        checkpoint()
        if outcome != "completed" and o.budget.values <= limit - 10:
            return {"status": "paused", "objective_calls": o.budget.values, "next_milestone": limit}
        controller = state["incumbent"]
        path = folder / f"calls_{limit}.npz"
        controller.save(path)
        trials = quadratic.simulate(task, controller, *banks, role="checkpoint")
        result = dict(checkpoint=path.name, sha256=sha(path), allowance=limit,
                      objective_calls=o.budget.values, gradient_calls=o.budget.gradients,
                      validation_utility=float(np.mean([trial["expected_net_reward"] for trial in trials])))
        completed.append(result)
        checkpoint()
    chosen = min(completed, key=lambda row: (-row["validation_utility"], row["allowance"]))
    result = dict(status="complete", selected=chosen, milestones=completed, test_used_for_selection=False)
    write(folder / "selection.json", result)
    return result
