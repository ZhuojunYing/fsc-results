"""Train and evaluate pooled stationary sampling and stopping policies."""

import argparse
import json
from pathlib import Path

import numpy as np

from model import adam, evaluation, io, study
from model.config import require_cpu_float64
from model.diagnostics import stats
from model.environment import task
from model.model import action_table
from sampling_only import calibration, config, design, fit, policy, transfer


BANK_ROLES = ("checkpoint_f0", "validation_f0", "checkpoint_f1", "validation_f1", "test")
CHECKPOINTS = adam.checkpoints(6666, (5000, 10000, 20000), 20000)


def plan():
    sources, split = design.sources(), design.split()
    actors, starts, pairs = design.grid(sources, split)
    return dict(method=policy.METHOD, sources=sources, split=split, actors=actors,
                pooled_starts=starts, pooled_transfers=pairs)


def bank_seeds(namespace, index):
    return {role: int(np.random.SeedSequence([namespace, index, i, 911641]).generate_state(1)[0])
            for i, role in enumerate(BANK_ROLES)}


def catalog(registry):
    document = io.read(registry)
    expected = plan()
    for key in ("method", "split", "actors", "pooled_starts", "pooled_transfers"):
        if document.get(key) != expected[key]:
            raise ValueError(f"Source registry differs from the registered protocol in {key}")
    if document["checkpoints"] != CHECKPOINTS or len(document["sources"]) != len(expected["sources"]):
        raise ValueError("Source registry has a different checkpoint schedule or cohort size")
    for row, slot in zip(document["sources"], expected["sources"]):
        if any(row.get(key) != value for key, value in slot.items()):
            raise ValueError("Source registry differs from the planned source order")
        if row["banks"] != bank_seeds(document["namespace"], row["index"]):
            raise ValueError("Source registry differs from the registered bank seeds")
    return document, {row["index"]: row for row in document["sources"]}


def bind_assets(rows, registry):
    stack, sources = [], {}
    for row in rows:
        c, data, files = calibration.registered_asset(row, registry.parent)
        stack.append((c, data))
        sources.update(files)
    return stack, sources


def register(base_dir, cache_dir, output, namespace):
    document = plan()
    used = set()
    for row in document["sources"]:
        index = row["index"]
        banks = bank_seeds(namespace, index)
        if len(set(banks.values())) != len(banks) or used.intersection(banks.values()):
            raise ValueError("Bank seed collision. Use another namespace before running any fits.")
        used.update(banks.values())
        cache = cache_dir.resolve() / str(index)
        row.update(base_dir=str(base_dir.resolve()), features=str(cache / "frozen.npz"),
                   calibration_receipt=str(cache / "calibration.json"), banks=banks)
    if output.exists():
        raise ValueError("Source registration already exists. Reuse it to preserve seed pairing.")
    io.write(output, dict(document, checkpoints=CHECKPOINTS, namespace=namespace))
    return dict(registry=str(output), sources=len(document["sources"]))


def run_pool(args, registry, doc, entries, cfg, config_path):
    require_cpu_float64()
    actor = {row["index"]: row for row in doc["actors"]}[args.actor]
    rows = [entries[i] for i in actor["train"]]
    # The fitter receives only train-fold checkpoint and validation banks.
    roles = (f"checkpoint_f{actor['fold']}", f"validation_f{actor['fold']}")
    rows = [dict(row, banks={role: row["banks"][role] for role in roles}) for row in rows]
    items, paths = bind_assets(rows, registry)
    identity = dict(method=policy.METHOD, registry_sha256=io.sha(registry), config_sha256=io.sha(config_path),
                    files=paths, actor=actor)
    folder = io.open_run(args.output_dir, identity, args.resume)
    candidates, budgets = [], []
    for row in doc["pooled_starts"]:
        if row["actor"] != args.actor:
            continue
        slot = folder / f"start_{row['start']}"
        slot.mkdir(exist_ok=True)
        result = fit.run(slot, cfg, rows, items, doc["checkpoints"], dict(identity, start=row["start"]),
                         initial=design.initializer(row), selection_role="validation", fold=actor["fold"])
        budgets.append(dict(start=row["start"], calls=result["calls"], updates=result["updates"]))
        for record in result["candidates"]:
            candidates.append(dict(record, start=row["start"],
                                   checkpoint=str(Path(slot.name) / record["checkpoint"])))
    eligible = (row for row in candidates if row["step"] in fit.ELIGIBLE)
    choice = min(eligible, key=lambda row: (-row["validation_utility"], row["step"], row["start"]))
    weights_path = folder / choice["checkpoint"]
    io.verify(dict(paths, **{str(weights_path): choice["sha256"]}))
    from sampling_only.training import Pool

    weights = io.arrays(weights_path)
    training_scores = Pool(task(actor["sigma"]), items).flow(weights, individual=True)
    scores = [dict(target=row["index"], reward=float(r), observations=float(n), J=float(j))
              for row, (r, n, j) in zip(rows, training_scores)]
    io.write(folder / "selection.json", dict(chosen=choice, candidates=candidates, budgets=budgets,
                                             training_scores=scores, test_used=False))
    return dict(output_dir=str(folder), chosen=choice)


def selected_actor(selection, registry_hash, actor):
    run_path = io.input_path(selection.with_name("run.json"))
    record, run = io.read(selection), io.read(run_path)
    expected = [dict(start=i, calls=20000, updates=6666) for i in range(3)]
    if (record.get("test_used"), record.get("budgets")) != (False, expected):
        raise ValueError("Lock requires three full-budget starts and training-only checkpoint selection")
    if (run.get("method"), run.get("registry_sha256"), run.get("actor")) != (policy.METHOD, registry_hash, actor):
        raise ValueError("Selection does not match the registered joint actor and fold")
    candidates = [row for row in record["candidates"] if row["step"] in fit.ELIGIBLE]
    if {(row["start"], row["step"]) for row in candidates} != {
        (start, step) for start in range(3) for step in fit.ELIGIBLE
    } or len(candidates) != 9:
        raise ValueError("Selection is missing an eligible checkpoint")
    choice = min(candidates, key=lambda row: (-row["validation_utility"], row["step"], row["start"]))
    if choice != record["chosen"] or [row["target"] for row in record["training_scores"]] != actor["train"]:
        raise ValueError("Selection receipt differs from the training-fold candidates or scores")
    weights = io.input_path(choice["checkpoint"], selection.parent)
    io.verify({str(weights): choice["sha256"]})
    policy.validate_weights(io.arrays(weights))
    return dict(selection=str(selection), selection_sha256=io.sha(selection),
                run_sha256=io.sha(run_path), weights=str(weights), weights_sha256=choice["sha256"])


def lock_actors(registry, doc, fits_dir, output):
    if output.exists():
        raise ValueError("The actor lock already exists")
    digest = io.sha(registry)
    selected = {}
    for actor in doc["actors"]:
        index = actor["index"]
        path = io.input_path(fits_dir / f"actor_{index}" / "selection.json")
        selected[str(index)] = selected_actor(path, digest, actor)
    io.write(output, dict(method=policy.METHOD, registry_sha256=digest, selected=selected))
    return dict(lock=str(output), actors=len(selected))


def load_lock(path, registry, doc):
    digest = io.sha(registry)
    locked = io.read(path)
    if (locked.get("method"), locked.get("registry_sha256")) != (policy.METHOD, digest):
        raise ValueError("Actor lock belongs to a different registry or method")
    if set(locked["selected"]) != {str(a["index"]) for a in doc["actors"]}:
        raise ValueError("Both folds must be completely locked before held-out evaluation")
    for record in locked["selected"].values():
        path = Path(record["selection"])
        io.verify({str(path): record["selection_sha256"], str(path.with_name("run.json")): record["run_sha256"],
                   record["weights"]: record["weights_sha256"]})
    return locked


def evaluate_target(args, registry, doc, entries, cfg, config_path):
    lock = io.input_path(args.lock)
    locked = load_lock(lock, registry, doc)
    row = entries[args.target]
    record = None
    if args.action == "transfer":
        actor = {a["index"]: a for a in doc["actors"]}[args.actor]
        if args.target not in actor["heldout"] or row["sigma"] != actor["sigma"]:
            raise ValueError("Target must be held out at the actor's registered SD and fold")
        record = locked["selected"][str(args.actor)]
    items, paths = bind_assets([row], registry)
    c, data = items[0]
    t = task(c.sigma)
    candidate, first = (transfer.tables(c, data, io.arrays(record["weights"])) if record else
                        (c, action_table(t, c, 0)[0, :3]))
    population = transfer.forward(t, candidate, first, data["worlds"])["population"]
    bank = evaluation.visit_bank(t, cfg.test_trials, row["banks"]["test"])
    trials = evaluation.conditional_trials(t, candidate, first, bank)
    expected = transfer.forward(t, candidate, first, bank["worlds"])
    checks = {key: stats(trials[key] - expected[key]) for key in trials}
    for check in checks.values():
        check["passed"] = abs(check["mean"]) <= 5 * check["SE"] + 1e-4
    result = dict(method=policy.METHOD, lock_sha256=io.sha(lock), sigma=c.sigma,
                  actor=args.actor if record else None, donor_K=actor["capacity"] if record else "native",
                  fold=actor["fold"] if record else None, target=args.target, test_K=c.K, seed=row["seed"],
                  test_seed=row["banks"]["test"], weight_sha256=record["weights_sha256"] if record else None,
                  population=population, checks=checks, certified=all(r["passed"] for r in checks.values()),
                  simulation={key: float(y.mean()) for key, y in trials.items()})
    folder = io.open_run(args.output_dir, dict(method=policy.METHOD, lock_sha256=io.sha(lock),
                        config_sha256=io.sha(config_path), files=paths, target=args.target, actor=result["actor"]))
    io.save_arrays(folder / "trials.npz", **trials)
    io.write(folder / "report.json", dict(result, trials_sha256=io.sha(folder / "trials.npz")))
    return result


def command(args):
    if args.action == "plan":
        return plan()
    if args.action == "register":
        return register(Path(args.base_dir), Path(args.cache_dir), Path(args.output), args.namespace)
    if args.action == "calibrate":
        cfg_path = io.input_path(args.config)
        config.load_config(cfg_path)
        if args.registry:
            _, entries = catalog(io.input_path(args.registry))
            row = entries[args.index]
            source, _ = study.selected_base(row["base_dir"], row)
            output = Path(row["features"]).parent
        else:
            source = io.input_path(args.source)
            output = args.output_dir
        if calibration.load_controller(source).sigma not in (4., 6.):
            raise ValueError("Stationary feature analysis is registered at SD4/SD6")
        if bool(args.kernel) != bool(args.certificate):
            raise ValueError("Provide both --kernel and --certificate to consume a saved frozen G")
        kernel = io.input_path(args.kernel) if args.kernel else None
        certificate = io.input_path(args.certificate) if args.certificate else None
        identity = dict(method=policy.METHOD, config_sha256=io.sha(cfg_path),
                        inputs={str(p): io.sha(p) for p in (source, kernel, certificate) if p})
        folder = io.open_run(output, identity, args.resume)
        calibration.calibrate(source, folder, kernel, certificate, workers=args.workers)
        return dict(features=str(folder / "frozen.npz"), calibration_receipt=str(folder / "calibration.json"))

    registry = io.input_path(args.registry)
    doc, entries = catalog(registry)
    if args.action == "lock":
        return lock_actors(registry, doc, Path(args.fits_dir), Path(args.output))
    if args.action == "summarize":
        from sampling_only.report import summarize

        lock = io.input_path(args.lock)
        locked = load_lock(lock, registry, doc)
        return summarize(doc, locked, io.sha(lock), Path(args.results_dir), Path(args.output_dir))
    cfg_path = io.input_path(args.config)
    cfg = config.load_config(cfg_path)
    if args.action == "pool":
        return run_pool(args, registry, doc, entries, cfg, cfg_path)
    return evaluate_target(args, registry, doc, entries, cfg, cfg_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("plan")
    reg = sub.add_parser("register")
    reg.add_argument("--base-dir", required=True)
    reg.add_argument("--cache-dir", required=True)
    reg.add_argument("--output", required=True)
    reg.add_argument("--namespace", type=int, default=20261213)
    cal = sub.add_parser("calibrate")
    cal_source = cal.add_mutually_exclusive_group(required=True)
    cal_source.add_argument("--source")
    cal_source.add_argument("--registry")
    cal.add_argument("--index", type=int)
    cal.add_argument("--output-dir")
    cal.add_argument("--resume", action="store_true")
    cal.add_argument("--workers", type=int, default=1)
    cal.add_argument("--kernel")
    cal.add_argument("--certificate")
    pool = sub.add_parser("pool")
    pool.add_argument("--actor", type=int, required=True)
    pool.add_argument("--resume", action="store_true", help="Resume a trusted local run")
    lock = sub.add_parser("lock")
    lock.add_argument("--fits-dir", required=True)
    lock.add_argument("--output", required=True)
    evaluate = sub.add_parser("transfer")
    evaluate.add_argument("--actor", type=int, required=True)
    reference = sub.add_parser("reference")
    summary = sub.add_parser("summarize")
    summary.add_argument("--results-dir", required=True)
    for phase in (pool, lock, evaluate, reference, summary):
        phase.add_argument("--registry", required=True)
    for phase in (cal, pool, evaluate, reference):
        phase.add_argument("--config", required=True)
    for phase in (pool, evaluate, reference, summary):
        phase.add_argument("--output-dir", required=True)
    for phase in (evaluate, reference, summary):
        phase.add_argument("--lock", required=True)
    for phase in (evaluate, reference):
        phase.add_argument("--target", type=int, required=True)
    args = parser.parse_args(argv)
    if args.action == "calibrate" and (args.index is None if args.registry else not args.output_dir):
        parser.error("Provide --registry with --index, or --source with --output-dir")
    try:
        result = command(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
