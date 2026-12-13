"""Train and evaluate pooled stationary sampling and stopping policies."""

import argparse
import json
from pathlib import Path

from model import io
from sampling_only import calibration, config, policy
from sampling_only.design import catalog, plan, register
from sampling_only.fit import load_lock, lock_actors, run_pool
from sampling_only.transfer import evaluate_target


def command(args):
    if args.action == "plan":
        return plan()
    if args.action == "register":
        return register(Path(args.base_dir), Path(args.cache_dir), Path(args.output), args.namespace, args.base_recipe)
    if args.action == "calibrate":
        cfg_path = io.input_path(args.config)
        config.load_config(cfg_path)
        if args.registry:
            _, entries = catalog(io.input_path(args.registry))
            row = entries[args.index]
            source, _ = calibration.registered_source(row)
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
        architecture = config.load_config(io.input_path(args.config)).actor if args.config else "features"
        return lock_actors(registry, doc, Path(args.fits_dir), Path(args.output), architecture)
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
    reg.add_argument("--base-recipe", default="configs/model/quadratic_recipe.json")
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
    lock.add_argument("--config", help="Sampling config for the selected actor architecture (default: features)")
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
        phase.add_argument("--resume", action="store_true", help="Reuse the same locked evaluation identity and test bank")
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
