"""Train receiving memory with a frozen belief-conditioned sampling actor."""

import argparse
import json
from pathlib import Path

from memory_only import matched, sources
from memory_only.config import DEFAULT_CONFIG, DEFAULT_ROUTER, ROUTER_FAMILIES, resolve_settings
from model import io, study
from model.config import require_cpu_float64

OUTPUT = Path("runs/memory_dynamic")
RECIPE_KEYS = ("router", "seeds", "namespace", "sigmas", "capacities", "training", "evaluation", "source_fold")


def recipe(args, existing=None):
    if args.config:
        values = io.read(io.input_path(args.config))
    elif existing is not None:
        values = {key: existing[key] for key in RECIPE_KEYS if key in existing}
    else:
        values = io.read(DEFAULT_CONFIG)
    if extra := values.keys() - set(RECIPE_KEYS):
        raise ValueError(f"Unknown memory study settings: {sorted(extra)}")
    for key in ("router", "namespace", "source_fold"):
        value = getattr(args, key, None)
        if value is not None:
            values[key] = value
    training = dict(values.get("training", {}))
    for option, key in (("budget", "steps"), ("learning_rate", "learning_rate")):
        value = getattr(args, option, None)
        if value is not None:
            training[key] = value
    return resolve_settings(dict(values, training=training))


def select_fit(args, q):
    if args.index is not None:
        if any(getattr(args, attr, None) is not None for attr in ("source_K", "receiver_K", "sigma", "seed")):
            raise ValueError("Select a fit by index or by capacities, SD and seed")
        if 0 <= args.index < len(q["fits"]):
            return q["fits"][args.index]
        raise ValueError("Fit index is outside the registered grid")
    if args.source_K is None or args.receiver_K is None:
        raise ValueError("Specify --source-K and --receiver-K")
    key = (args.source_K, args.receiver_K, args.sigma or 4., args.seed if args.seed is not None else 1)
    for row in q["fits"]:
        if (row["donor_K"], row["K"], row["sigma"], row["seed"]) == key:
            return row
    raise ValueError("No receiver fit matches these settings in the study")


def register(args, root, config, required=None):
    registry = args.registry
    if (args.source_dir is None and args.actor_lock is None and registry is None
            and sources.REGISTRY.with_name("actors.lock.json").is_file()):
        registry = sources.REGISTRY
    return matched.register(config, root, source_dir=args.source_dir, registry=registry,
                            actor_lock=args.actor_lock, required=required)


def command(args):
    if args.action == "plan":
        config = recipe(args)
        return dict(router=config["router"], **matched.plan(config))
    root = args.output_dir.resolve()
    if args.action == "register":
        return register(args, root, recipe(args))
    if args.action == "train" and not (root / "registration.json").is_file():
        config = recipe(args)
        register(args, root, config, required=select_fit(args, matched.plan(config)))
    q = matched.load(root)
    if args.action == "collect":
        return matched.collect(root, q)

    row = select_fit(args, q)
    require_cpu_float64()
    if args.action == "train":
        if recipe(args, q) != {key: q[key] for key in RECIPE_KEYS if key in q}:
            raise ValueError("Training settings differ from the registered study. Choose a fresh output directory")
        if args.source_dir or args.registry or args.actor_lock:
            candidates = sources.resolve([q["sources"][row["source"]]], args.source_dir,
                                         args.registry, args.actor_lock)
            resolved = next(candidates, None)
            binding = matched.asset(q, row)
            if resolved is None or any(binding.get(key) != value for key, value in resolved[2].items()):
                raise ValueError("The requested source differs from the registered sampling lock")
    if args.action in ("fit", "train"):
        return matched.fit(root, q, row, args.resume)
    return matched.evaluate(root, q, row, args.split, args.workers)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="list source and receiver slots")
    registration = sub.add_parser("register", help="bind frozen source weights for independent receiver jobs")
    train = sub.add_parser("train", help="register a study if needed and fit one receiver")
    fit = sub.add_parser("fit", help="train one registered receiver index")
    evaluate = sub.add_parser("evaluate", help="evaluate the receiver's final checkpoint")
    collect = sub.add_parser("collect", help="aggregate the certified receiver results")
    for phase in (plan, registration, train):
        phase.add_argument("--config", type=Path)
        phase.add_argument("--router", choices=tuple(ROUTER_FAMILIES), help=f"default: {DEFAULT_ROUTER}")
        phase.add_argument("--source-fold", type=int, choices=(0, 1), help="training-only lock fold (default: 0)")
        phase.add_argument("--namespace", type=int, help="independent evaluation seed namespace")
    for phase in (registration, train):
        phase.add_argument("--source-dir", type=Path, help="directory of exported Option D actor bundles")
        phase.add_argument("--registry", type=Path, help="release sampling-only source registry")
        phase.add_argument("--actor-lock", type=Path, help="release sampling-only actor lock")
        phase.add_argument("--budget", type=int, help="Adam updates (default: 6666)")
        phase.add_argument("--learning-rate", type=float, help="Adam step size (default: .03)")
    for phase in (train, fit):
        phase.add_argument("--resume", action="store_true", help="resume a trusted local optimizer checkpoint")
    for phase in (train, evaluate):
        phase.add_argument("--source-K", type=int, choices=study.CAPACITIES)
        phase.add_argument("--receiver-K", type=int, choices=study.CAPACITIES)
        phase.add_argument("--sigma", type=float, choices=study.SIGMAS)
        phase.add_argument("--seed", type=int, help="independent receiver initialization seed (default: 1)")
    for phase in (train, fit, evaluate):
        phase.add_argument("--index", type=int, required=phase is fit)
    evaluate.add_argument("--split", choices=("validation", "test"), default="test")
    evaluate.add_argument("--workers", type=int, default=1, help="CPUs for adaptive quadratic integration")
    for phase in (registration, train, fit, evaluate, collect):
        phase.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    try:
        result = command(args)
    except (ValueError, OSError, TypeError, KeyError, IndexError, AssertionError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
