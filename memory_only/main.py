"""Run paired recorded-history and receiver-state acquisition experiments."""

import argparse
import json
from pathlib import Path

from memory_only import matched
from model import io
from model.config import require_cpu_float64


def command(args):
    if args.action == "plan":
        return matched.plan(io.read(io.input_path(args.config))["seeds"])
    root = Path(args.output_dir).resolve()
    if args.action == "register":
        return matched.register(args.config, args.base_dir, root, args.namespace)
    registration = io.read(io.input_path(root/"registration.json"))
    manifest = root/"experiment.json"
    q = io.read(manifest, sha256=registration["sha256"])
    seeds = list(dict.fromkeys(row["seed"] for row in q["sources"]))
    if any(q[key] != value for key, value in matched.plan(seeds).items()):
        raise ValueError("The registered matched grid changed")
    if args.action == "collect":
        return matched.collect(root, q)
    if args.index < 0:
        raise ValueError("Use a nonnegative source or fit index from plan")
    if args.action == "prepare":
        cache = Path(args.calibration_dir) if args.calibration_dir else None
        return matched.prepare_source(root, q, q["sources"][args.index], args.workers, cache)
    if args.action == "prepare-test":
        return matched.prepare_test(root, q, q["sources"][args.index])
    row = q["fits"][args.index]
    if args.action == "fit":
        require_cpu_float64()
        return matched.fit(root, q, row, args.resume)
    require_cpu_float64()
    return matched.evaluate(root, q, row, args.split)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    register = sub.add_parser("register")
    for phase in (plan, register):
        phase.add_argument("--config", default="configs/memory_only/matched.json")
    register.add_argument("--base-dir", required=True)
    register.add_argument("--namespace", type=int)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--calibration-dir")
    prepare.add_argument("--workers", type=int, default=1)
    fit = sub.add_parser("fit")
    fit.add_argument("--resume", action="store_true", help="Resume a trusted local receiver fit")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--split", choices=("validation", "test"), required=True)
    test = sub.add_parser("prepare-test")
    collect = sub.add_parser("collect")
    for phase in (register, prepare, test, fit, evaluate, collect):
        phase.add_argument("--output-dir", required=True)
    for phase in (prepare, test, fit, evaluate):
        phase.add_argument("--index", type=int, required=True)
    try:
        result = command(parser.parse_args(argv))
    except (ValueError, OSError, TypeError, KeyError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
