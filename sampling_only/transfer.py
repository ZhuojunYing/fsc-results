"""Apply learned sampling and stopping weights to a frozen target controller."""

import numpy as np

from model import evaluation, io
from model.diagnostics import stats
from model.environment import task
from model.model import action_table
from sampling_only import calibration, policy


def tables(c, data, weights, architecture="features"):
    policy.validate_weights(weights, architecture)
    pi, first = policy.actions(weights, policy.inputs(data, architecture), data["d"], architecture)
    if not np.isfinite(pi).all() or abs(pi.sum(axis=-1) - 1).max() > 1e-12:
        raise ValueError("Invalid joint sampling and stopping table")
    return c.replace(pi=pi, q_override=c.q), first


def forward(t, c, first, worlds, chunk=64):
    """Forward population and occupancy with an explicit first-arm policy."""
    from model.evaluation import forward as propagate

    result = propagate(t, c, worlds, chunk, first=first, keep_occupancy=True)
    result["population"] = dict(reward=float(result["reward"].mean()),
                                observations=float(result["observations"].mean()),
                                J=float(result["utility"].mean()))
    return result


def evaluate_target(args, registry, doc, entries, cfg, config_path):
    from sampling_only.fit import load_lock

    lock = io.input_path(args.lock)
    locked = load_lock(lock, registry, doc)
    method = policy.METHODS[cfg.actor]
    if locked["method"] != method:
        raise ValueError("Sampling configuration and selection lock use different actor architectures")
    row = entries[args.target]
    record = None
    if args.action == "transfer":
        actor = {a["index"]: a for a in doc["actors"]}[args.actor]
        if args.target not in actor["heldout"] or row["sigma"] != actor["sigma"]:
            raise ValueError("Target must be held out at the actor's registered SD and fold")
        record = locked["selected"][str(args.actor)]
    items, paths = calibration.bind_assets([row], registry)
    c, data = items[0]
    t = task(c.sigma)
    candidate, first = (tables(c, data, io.arrays(record["weights"]), cfg.actor) if record else
                        (c, action_table(t, c, 0)[0, :3]))
    population = forward(t, candidate, first, data["worlds"])["population"]
    bank = evaluation.visit_bank(t, cfg.test_trials, row["banks"]["test"])
    trials = evaluation.conditional_trials(t, candidate, first, bank)
    expected = forward(t, candidate, first, bank["worlds"])
    checks = {key: stats(trials[key] - expected[key]) for key in trials}
    for check in checks.values():
        check["passed"] = abs(check["mean"]) <= 5 * check["SE"] + 1e-4
    result = dict(method=method, lock_sha256=io.sha(lock), sigma=c.sigma,
                  actor=args.actor if record else None, donor_K=actor["capacity"] if record else "native",
                  fold=actor["fold"] if record else None, target=args.target, test_K=c.K, seed=row["seed"],
                  test_seed=row["banks"]["test"], weight_sha256=record["weights_sha256"] if record else None,
                  population=population, checks=checks, certified=all(r["passed"] for r in checks.values()),
                  simulation={key: float(y.mean()) for key, y in trials.items()})
    folder = io.open_run(args.output_dir, dict(method=method, lock_sha256=io.sha(lock),
                        config_sha256=io.sha(config_path), files=paths, target=args.target, actor=result["actor"]),
                        getattr(args, "resume", False))
    io.save_arrays(folder / "trials.npz", **trials)
    io.write(folder / "report.json", dict(result, trials_sha256=io.sha(folder / "trials.npz")))
    return result
