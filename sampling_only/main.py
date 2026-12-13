"""Train and evaluate a pooled stationary MLP for sampling and stopping."""

import argparse
import json
from pathlib import Path

from model import io
from sampling_only import calibration, design, fit, report, transfer
from sampling_only.config import DEFAULT_CONFIG, load_config


def entry(rows, index):
    if not 0 <= index < len(rows):
        raise ValueError(f"Index {index} is outside the registered plan")
    return rows[index]


def command(args):
    if args.action == "plan":
        return design.plan(load_config(args.config))
    if args.action == "register":
        return design.register(args.base_dir, args.cache_dir, args.output, args.namespace,
                               load_config(args.config), args.base_recipe)
    if args.action == "calibrate" and args.source:
        return run_calibration(io.input_path(args.source), args.output_dir, args)

    registry = io.input_path(args.registry)
    doc, config = design.catalog(registry)
    if args.action == "calibrate":
        row = entry(doc["sources"], args.index)
        source, _ = calibration.registered_source(row)
        return run_calibration(source, Path(row["calibration"]).parent, args)
    if args.action == "pool":
        actor = entry(doc["actors"], args.actor)
        return fit.run_pool(doc, config, registry, actor, args.output_dir, args.resume)
    if args.action == "lock":
        return fit.lock_actors(doc, config, registry, args.fits_dir, args.output)

    lock = io.input_path(args.lock)
    locked = fit.load_lock(lock, registry, doc)
    lock_hash = io.sha(lock)
    if args.action == "summarize":
        return report.summarize(doc, locked, lock_hash, args.results_dir, args.output_dir)
    target = entry(doc["sources"], args.target)
    actor = entry(doc["actors"], args.actor) if args.action == "transfer" else None
    selected = locked["selected"][str(actor["index"])] if actor else None
    return transfer.evaluate_target(target, actor, selected, lock_hash, config.test_trials, args.output_dir, args.resume)


def run_calibration(source, output, args):
    kernel = io.input_path(args.kernel) if args.kernel else None
    certificate = io.input_path(args.certificate) if args.certificate else None
    inputs = {str(path): io.sha(path) for path in (source, kernel, certificate) if path is not None}
    folder = io.open_run(output, dict(inputs=inputs, calibration="stationary_belief_v1"), args.resume)
    calibration.calibrate(source, folder, workers=args.workers, kernel_path=kernel, certificate_path=certificate)
    return dict(calibration=str(folder / "calibration.npz"), receipt=str(folder / "calibration.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    plan = sub.add_parser("plan")
    register = sub.add_parser("register")
    for phase in (plan, register):
        phase.add_argument("--config", default=DEFAULT_CONFIG)
    register.add_argument("--base-dir", type=Path, required=True)
    register.add_argument("--cache-dir", type=Path, required=True)
    register.add_argument("--base-recipe", default="configs/model/quadratic_recipe.json")
    register.add_argument("--output", type=Path, required=True)
    register.add_argument("--namespace", type=int, default=20261213)

    cal = sub.add_parser("calibrate")
    source = cal.add_mutually_exclusive_group(required=True)
    source.add_argument("--source")
    source.add_argument("--registry")
    cal.add_argument("--index", type=int)
    cal.add_argument("--output-dir", type=Path)
    cal.add_argument("--workers", type=int, default=1)
    cal.add_argument("--kernel")
    cal.add_argument("--certificate")

    pool = sub.add_parser("pool")
    pool.add_argument("--actor", type=int, required=True)
    lock = sub.add_parser("lock")
    lock.add_argument("--fits-dir", type=Path, required=True)
    lock.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser("transfer")
    evaluate.add_argument("--actor", type=int, required=True)
    reference = sub.add_parser("reference")
    summary = sub.add_parser("summarize")
    summary.add_argument("--results-dir", type=Path, required=True)
    for phase in (pool, lock, evaluate, reference, summary):
        phase.add_argument("--registry", required=True)
    for phase in (pool, evaluate, reference, summary):
        phase.add_argument("--output-dir", type=Path, required=True)
    for phase in (evaluate, reference, summary):
        phase.add_argument("--lock", required=True)
    for phase in (evaluate, reference):
        phase.add_argument("--target", type=int, required=True)
    for phase in (cal, pool, evaluate, reference):
        phase.add_argument("--resume", action="store_true")

    args = parser.parse_args(argv)
    if args.action == "calibrate":
        if args.registry and (args.index is None or args.output_dir is not None):
            parser.error("Use --registry with --index")
        if args.source and (args.output_dir is None or args.index is not None):
            parser.error("Use --source with --output-dir")
        if bool(args.kernel) != bool(args.certificate):
            parser.error("Provide both --kernel and --certificate to reuse a saved kernel")
        if args.workers < 1:
            parser.error("--workers must be positive")
    try:
        result = command(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
