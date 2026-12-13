"""Calibrate, fit, pool and transfer arm-selection policies with fixed stopping."""

import argparse
import json
from pathlib import Path

import numpy as np

from model import adam, evaluation, io, study
from model.config import require_cpu_float64
from model.diagnostics import stats
from model.environment import task
from sampling_only import calibration, config as configurations, design, fit, policy, transfer


def catalog(registry):
    document = io.read(registry)
    rows = document["sources"]
    index = {row["index"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Source registry contains duplicate controller indices")
    return document, index


def bind_assets(rows, registry):
    stack = []
    sources = {}
    for row in rows:
        c, data, files = calibration.registered_asset(row, registry.parent)
        stack.append((c, data))
        sources.update(files)
    return stack, sources


def summarized(reports):
    groups = {}
    seen = set()
    for row in reports:
        if row.get("policy_head") != policy.POLICY_HEAD:
            raise ValueError("Summaries require arm-only sampling reports")
        if not row["certified"]:
            raise ValueError("A transfer evaluation failed its registered numerical check")
        identity = (tuple(row["donor_indices"]), row["target"])
        if identity in seen:
            raise ValueError("Duplicate donor–target pair in a summary")
        seen.add(identity)
        for view in row["views"]:
            key = (row["sigma"], row["donor_K"], row["test_K"], view)
            groups.setdefault(key, []).append(row)
    return [
        dict(sigma=sd, donor_K=donor, test_K=target, view=view, paired_cells=len(rows),
             normalized_reward=float(np.mean([row["population"]["reward"] for row in rows])),
             mean_observations=float(np.mean([row["population"]["observations"] for row in rows])),
             utility=float(np.mean([row["population"]["J"] for row in rows])))
        for (sd, donor, target, view), rows in sorted(groups.items(), key=lambda pair: str(pair[0]))
    ]


def selected_actor(args, registry_hash):
    receipt = io.input_path(args.selected)
    record = io.read(receipt)
    if record.get("test_used") is not False:
        raise ValueError("Use a selection receipt made without the test bank")
    run = io.read(receipt.with_name("run.json"))
    if run.get("policy_head") != policy.POLICY_HEAD:
        raise ValueError("Select a fresh arm-only fit. Older joint sampling/stopping fits are incompatible.")
    choice = record["chosen"]
    weights = io.input_path(choice["checkpoint"], receipt.parent)
    digest = choice["sha256"]
    if run["registry_sha256"] != registry_hash:
        raise ValueError("Fit and target must use the same source registration")
    io.verify({str(weights): digest})
    return receipt, run, weights, digest


def register(base_dir, cache_dir, output, namespace):
    """List planned fresh sources; stages verify each completed checkpoint on use."""
    rows = design.sources()
    roles = ("checkpoint_f0", "validation_f0", "checkpoint_f1", "validation_f1", "test",
             "checkpoint", "validation")
    used = set()
    for row in rows:
        index = row["index"]
        values = [int(np.random.SeedSequence([namespace, index, role, 911641]).generate_state(1)[0])
                  for role in range(len(roles))]
        if len(set(values)) != len(roles) or used.intersection(values):
            raise ValueError("Bank seed collision. Use another namespace before running any fits.")
        used.update(values)
        cache = cache_dir.resolve() / str(index)
        row.update(base_dir=str(base_dir.resolve()), features=str(cache/"frozen.npz"),
                   calibration_receipt=str(cache/"calibration.json"), banks=dict(zip(roles, values)))
    if output.exists():
        raise ValueError("Source registration already exists. Reuse it to preserve seed pairing.")
    io.write(output, dict(checkpoints=adam.checkpoints(6666, (5000, 10000, 20000), 20000),
                          sources=rows, namespace=namespace))
    return dict(registry=str(output), sources=len(rows))


def command(args):
    if args.action == "register":
        return register(Path(args.base_dir), Path(args.cache_dir), Path(args.output), args.namespace)
    if args.action == "plan":
        actors, starts, pairs = design.grid(design.sources(), design.split())
        return dict(sources=design.sources(), split=design.split(), actors=actors,
                    pooled_starts=starts, pooled_transfers=pairs)
    if args.action == "summarize":
        return summarized([io.read(io.input_path(path)) for path in args.reports])

    config_path = io.input_path(args.config)
    cfg = configurations.load_config(config_path)
    identity = dict(variant=cfg.variant, config_sha256=io.sha(config_path))
    if args.action == "calibrate":
        if args.registry:
            _, entries = catalog(io.input_path(args.registry))
            row = entries[args.index]
            source, _ = study.selected_base(row["base_dir"], row)
            output = Path(row["features"]).parent
        else:
            source = io.input_path(args.source)
            output = args.output_dir
        controller = calibration.load_controller(source)
        if controller.sigma not in (4., 6.):
            raise ValueError("Stationary feature analysis is registered at SD4/SD6")
        if bool(args.kernel) != bool(args.certificate):
            raise ValueError("Provide both --kernel and --certificate to consume a saved frozen G")
        kernel = io.input_path(args.kernel) if args.kernel else None
        certificate = io.input_path(args.certificate) if args.certificate else None
        identity.update(inputs={str(p): io.sha(p) for p in (source, kernel, certificate) if p})
        folder = io.open_run(output, identity, args.resume)
        calibration.calibrate(source, folder, kernel, certificate, pooled=cfg.variant == "stationary_pooled_z", workers=args.workers)
        return dict(features=str(folder/"frozen.npz"), calibration_receipt=str(folder/"calibration.json"))

    registry = io.input_path(args.registry)
    doc, entries = catalog(registry)
    identity.update(registry_sha256=io.sha(registry), policy_head=policy.POLICY_HEAD)
    actors, starts, _ = design.grid(design.sources(), design.split())
    if args.action == "fit":
        require_cpu_float64()
        if cfg.variant != "stationary_single":
            raise ValueError("Individual fitting requires the stationary_single preset")
        row = entries[args.index]
        items, paths = bind_assets([row], registry)
        identity.update(files=paths, sources=[row["index"]], source_K=row["K"],
                        sigma=row["sigma"], source_seed=row["seed"])
        folder = io.open_run(args.output_dir, identity, args.resume)
        result = fit.run(folder, cfg, [row], items, doc["checkpoints"], identity,
                         initial=policy.initial_weights(), selection_role="checkpoint", fold=None)
        io.verify(paths)
        return dict(output_dir=str(folder), **result)

    if args.action == "pool":
        require_cpu_float64()
        if cfg.variant != "stationary_pooled_z":
            raise ValueError("Pooled fitting requires the stationary_pooled_z preset")
        actor = actors[args.actor]
        if actor["index"] != args.actor:
            raise ValueError("Actor index outside the registered grid")
        wanted = {row["index"]: row for row in design.sources()}
        rows = [entries[i] for i in actor["train"]]
        for row in rows:
            expected = wanted[row["index"]]
            if any(row[key] != expected[key] for key in ("sigma", "K", "seed")):
                raise ValueError("Pooling requires the original capacity/noise/seed slot assignments")
        items, paths = bind_assets(rows, registry)
        identity.update(files=paths, actor=actor, sources=actor["train"],
                        source_K=actor["capacity"], sigma=actor["sigma"])
        folder = io.open_run(args.output_dir, identity, args.resume)
        results = []
        for row in starts:
            if row["actor"] != args.actor:
                continue
            slot = folder / f"start_{row['start']}"
            slot.mkdir(exist_ok=True)
            start_identity = dict(identity, start=row["start"])
            result = fit.run(slot, cfg, rows, items, doc["checkpoints"], start_identity,
                             initial=design.initializer(row), selection_role="validation", fold=actor["fold"])
            for record in result["candidates"]:
                results.append(dict(record, start=row["start"],
                                    checkpoint=str(Path(slot.name) / record["checkpoint"])))
        eligible = (row for row in results if "validation_utility" in row)
        choice = min(eligible, key=lambda row: (-row["validation_utility"], row["step"], row["start"]))
        io.verify(paths)
        io.write(folder/"selection.json", dict(chosen=choice, candidates=results, test_used=False))
        return dict(output_dir=str(folder), chosen=choice)

    selected, donor_run, weights_path, weight_hash = selected_actor(
        args, identity["registry_sha256"]
    )
    row = entries[args.target]
    if donor_run["variant"] != cfg.variant or donor_run["sigma"] != row["sigma"]:
        raise ValueError("Pick a compatible selected actor and target SD")
    if cfg.variant == "stationary_pooled_z" and args.target not in donor_run["actor"]["heldout"]:
        raise ValueError("Target is not held out from the registered training fold")
    items, paths = bind_assets([row], registry)
    c, data = items[0]
    t = task(c.sigma)
    z = io.arrays(weights_path)
    candidate, first = transfer.tables(c, data, z)
    population = transfer.forward(t, candidate, first, data["worlds"])["population"]
    bank = evaluation.visit_bank(t, cfg.test_trials, row["banks"]["test"])
    trials = evaluation.conditional_trials(t, candidate, first, bank)
    expected = transfer.forward(t, candidate, first, bank["worlds"])
    checks = {key: stats(trials[key] - expected[key]) for key in trials}
    for check in checks.values():
        check["passed"] = abs(check["mean"]) <= 5 * check["SE"] + 1e-4
    relation = ("own" if args.target in donor_run["sources"] else
                "held_out_same_K" if donor_run["source_K"] == c.K else "cross_K")
    views = [relation]
    if cfg.variant == "stationary_pooled_z":
        views.append("pooled_held_out")
    else:
        if donor_run["source_seed"] == row["seed"]:
            views.append("matched_seed")
        if relation != "own":
            views.append("held_out")
    result = dict(policy_head=policy.POLICY_HEAD, sigma=c.sigma, donor_K=donor_run["source_K"], test_K=c.K, relation=relation, views=views,
                  donor_indices=donor_run["sources"], target=args.target, test_seed=row["banks"]["test"], weight_sha256=weight_hash,
                  population=population, checks=checks, certified=all(r["passed"] for r in checks.values()),
                  **{key: float(y.mean()) for key, y in trials.items()})
    folder = io.open_run(args.output_dir, dict(identity, files=paths, selected_sha256=io.sha(selected),
                                              weight_sha256=weight_hash, target=args.target))
    io.save_arrays(folder/"trials.npz", **trials)
    io.write(folder/"report.json", result)
    return result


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
    single = sub.add_parser("fit")
    single.add_argument("--index", type=int, required=True)
    pool = sub.add_parser("pool")
    pool.add_argument("--actor", type=int, required=True)
    evaluate = sub.add_parser("transfer")
    evaluate.add_argument("--selected", required=True, help="The selected fit's selection.json")
    evaluate.add_argument("--target", type=int, required=True)
    for phase in (single, pool, evaluate):
        phase.add_argument("--registry", required=True)
    for phase in (single, pool):
        phase.add_argument("--resume", action="store_true", help="Trust and resume this locally created run")
    cal.add_argument("--config", required=True)
    for phase in (single, pool, evaluate):
        phase.add_argument("--config", required=True)
        phase.add_argument("--output-dir", required=True)
    sub.add_parser("summarize").add_argument("reports", nargs="+")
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
