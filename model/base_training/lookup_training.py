"""Direct population Adam for the factorized 16-bin full FSC."""

import time

import numpy as np

from model import adam, evaluation, io, lookup
from model.environment import worlds


def kernels(task):
    import jax
    import jax.numpy as jnp

    population = worlds()
    obs = jnp.asarray(task.observations(population))
    pay = jnp.asarray(task.payoffs(population))
    bin_mass = jnp.asarray(lookup.geometry(task.sigma)[1])

    def loss(z):
        G = jnp.einsum("rb,mibj->mirj", bin_mass, jax.nn.softmax(z["router"], -1))
        p = jax.nn.softmax(z["p"], -1)
        s, cont = jax.nn.sigmoid(z["stop"]), jax.nn.sigmoid(-z["stop"])
        d, tau = jax.nn.softmax(z["d"], -1), jax.nn.softmax(z["tau"], -1)
        kernel = jnp.stack([G[:, i, obs[:, i], :].transpose(1, 0, 2) for i in range(3)], 1)
        transition = jnp.einsum("mi,wimn->wmn", cont[:, None] * p, kernel)
        immediate = s[None, :] * (pay @ d.T) - task.opportunity * cont[None, :]

        def step(value, _):
            return immediate + jnp.einsum("wmn,wn->wm", transition, value), None

        value, _ = jax.lax.scan(jax.checkpoint(step), pay @ tau.T, None, length=task.T - 1)
        first = jnp.einsum("i,win->wn", p[0], kernel[:, :, 0])
        return -jnp.mean(-task.opportunity + jnp.sum(first * value, -1))

    return jax.jit(loss), jax.jit(jax.value_and_grad(loss))


def fit(config, recipe, folder, identity):
    task = config.task()
    settings = recipe["settings"]
    milestones = recipe["milestones"]
    steps = (milestones[-1] - 2) // 3
    eligible = (milestones[0] - 2) // 6 + 1
    checkpoints = {step for step in recipe["checkpoint_steps"] if step <= steps}
    checkpoints.update((calls - 2) // 3 for calls in milestones)
    value, gradient = kernels(task)

    def population(z):
        controller = lookup.Controller(z, task.sigma)
        return float(evaluation.forward(task, controller, worlds())["utility"].mean())

    if (folder / "resume.json").exists():
        state = io.restore(folder, identity)
        io.verify({folder / record["checkpoint"]: record["sha256"] for record in state["completed"]})
    else:
        z = lookup.initial_full(task, config.K, config.seed)
        state = adam.init(z)
        if abs(-float(value(z)) - population(z)) > 1e-10:
            raise ValueError("Initial lookup DP disagrees with independent probability flow")
        state.update(calls=2, best=None, best_J=None, best_step=None, measured=[], completed=[])
        lookup.save(folder / "initial.npz", z, task.sigma)
        io.save_state(folder, state, identity)

    started = time.monotonic()
    for step in range(state["step"], steps + 1):
        if step in checkpoints and step not in state["measured"]:
            score = -float(value(state["z"]))
            if abs(score - population(state["z"])) > 1e-10:
                raise ValueError("Candidate lookup DP disagrees with independent probability flow")
            if step >= eligible and (state["best_J"] is None or score > state["best_J"]):
                state.update(best={k: v.copy() for k, v in state["z"].items()}, best_J=score, best_step=step)
            state["measured"].append(step)
        calls = state["calls"]
        if calls in milestones and not any(row["allowance"] == calls for row in state["completed"]):
            path = folder / f"calls_{calls}.npz"
            lookup.save(path, state["best"], task.sigma)
            lookup.save(folder / f"endpoint_{calls}.npz", state["z"], task.sigma)
            state["completed"].append(dict(checkpoint=path.name, sha256=io.sha(path), allowance=calls,
                                           objective_calls=calls, gradient_calls=state["gradients"],
                                           selected_step=state["best_step"], population_utility=state["best_J"]))
        if step in checkpoints or step % 10 == 0:
            io.save_state(folder, state, identity)
        if step == steps:
            break
        if time.monotonic() - started >= settings["seconds"]:
            io.save_state(folder, state, identity)
            return dict(status="paused", objective_calls=calls, updates=step)
        loss, gradients = gradient(state["z"])
        if abs(-float(loss) - population(state["z"])) > 1e-9:
            raise ValueError("Lookup gradient objective disagrees with independent probability flow")
        adam.adam(state, gradients, settings["learning_rate"])
        if not np.isfinite(population(state["z"])):
            raise ValueError("Nonfinite lookup update")
        state.update(step=step + 1, calls=calls + 3, gradients=state["gradients"] + 1)

    if state["calls"] != milestones[-1] or state["gradients"] != steps:
        raise ValueError("Full lookup optimization budget is incomplete")
    record = dict(status="complete", selected=state["completed"][-1], milestones=state["completed"],
                  test_used_for_selection=False)
    io.write(folder / "selection.json", record)
    return record
