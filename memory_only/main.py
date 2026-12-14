"""Train memory, stopping and terminal-choice policies under frozen acquisition."""

import argparse
import fcntl
import json
from pathlib import Path

from memory_only import matched
from memory_only.config import DEFAULT_CONFIG, DEFAULT_ROUTER, ROUTER_FAMILIES, receiver_family, resolve_settings
from model import io, study
from model.config import require_cpu_float64

OUTPUT = Path("runs/memory")
BASE = Path("runs/base")
CALIBRATIONS = Path("runs/calibrated")


RECIPE_KEYS = ("router", "seeds", "namespace", "sigmas", "capacities", "training", "evaluation")


def recipe(args, existing=None):
    if args.config:
        result = io.read(io.input_path(args.config))
    elif existing is not None:
        result = {key: existing[key] for key in RECIPE_KEYS if key in existing}
    else:
        result = io.read(DEFAULT_CONFIG)
    extra = result.keys() - set(RECIPE_KEYS)
    if extra:
        raise ValueError(f"Unknown memory study settings: {sorted(extra)}")
    router = args.router or result.get("router", DEFAULT_ROUTER)
    receiver_family(router)
    namespace = getattr(args, "namespace", None)
    if namespace is not None:
        result["namespace"] = namespace
    training = dict(result.get("training", {}))
    if getattr(args, "budget", None) is not None:
        training["steps"] = args.budget
    if getattr(args, "learning_rate", None) is not None:
        training["learning_rate"] = args.learning_rate
    return resolve_settings(dict(result, router=router, training=training))


def select_fit(args, q):
    if getattr(args, "index", None) is not None:
        if any(getattr(args, name, None) is not None
               for name in ("source_K", "receiver_K", "sigma", "seed")):
            raise ValueError("Select a fit by --index or by capacities, SD and seed")
        return indexed(q["fits"], args.index)
    if any(getattr(args, key) is None for key in ("source_K", "receiver_K")):
        raise ValueError("Specify --source-K and --receiver-K")
    sigma = args.sigma if args.sigma is not None else 4.
    seed = args.seed if args.seed is not None else 1
    for row in q["fits"]:
        if (row["donor_K"], row["K"], row["sigma"], row["seed"]) == (
            args.source_K, args.receiver_K, sigma, seed
        ):
            return row
    raise ValueError("No fit matches these settings in the configured grid")


def indexed(rows, index):
    for row in rows:
        if row["index"] == index:
            return row
    raise ValueError(f"Index {index} is outside the registered plan")


def prepare(root, q, row, workers, cache, *, initialize=True):
    if cache is None:
        slot = study.slot_path(CALIBRATIONS, row["sigma"], row["K"], row["seed"])
        if (slot / "calibration.json").is_file():
            cache = CALIBRATIONS
    folder = matched.source_folder(root, row["index"])
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return matched.prepare_source(root, q, row, workers, cache, initialize=initialize)


def command(args):
    if args.action == "plan":
        config = recipe(args)
        return dict(router=config["router"], **matched.configured_plan(config))
    root = args.output_dir.resolve()
    registered = root / "registration.json"
    if args.action == "register":
        return matched.register(recipe(args), args.base_dir or BASE, root)
    if args.action == "train" and not registered.exists():
        config = recipe(args)
        select_fit(args, matched.configured_plan(config))
        matched.register(config, args.base_dir or BASE, root)

    q = matched.load(root)
    if args.action == "collect":
        return matched.collect(root, q)
    if args.action == "prepare":
        return prepare(root, q, indexed(q["sources"], args.index), args.workers, args.calibration_dir)

    row = select_fit(args, q)
    require_cpu_float64()
    if args.action == "train":
        defaults = {key: q[key] for key in RECIPE_KEYS if key in q}
        if recipe(args, q) != defaults or (args.base_dir and args.base_dir.resolve() != Path(q["base_dir"])):
            raise ValueError("Settings differ from the registered experiment. Choose a fresh --output-dir")
        donor, reference = (q["sources"][row[key]] for key in ("source", "reference"))
        prepare(root, q, donor, args.workers, args.calibration_dir, initialize=donor == reference)
        if donor != reference:
            prepare(root, q, reference, args.workers, args.calibration_dir)
    if args.action in ("fit", "train"):
        return matched.fit(root, q, row, args.resume)
    return matched.evaluate(root, q, row, args.split)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="list configured acquisition sources and receiver fits")
    register = sub.add_parser("register", help="register the grid for distributed work")
    train = sub.add_parser("train", help="prepare dependencies and train one receiver")
    prepare = sub.add_parser("prepare", help="prepare receiver initialization and acquisition assets for a source")
    fit = sub.add_parser("fit", help="train one index after its dependencies have been prepared")
    evaluate = sub.add_parser("evaluate", help="audit the selected receiver on validation or test episodes")
    collect = sub.add_parser("collect", help="aggregate the complete receiver test grid")
    for phase in (plan, register, train):
        phase.add_argument("--config", type=Path, help="optional experiment JSON (default: matched.json)")
        phase.add_argument("--router", choices=tuple(ROUTER_FAMILIES),
                           help=f"receiver router (default for new studies: {DEFAULT_ROUTER})")
    for phase in (register, train):
        phase.add_argument("--base-dir", type=Path, help="quadratic FSC root (default: runs/base)")
        phase.add_argument("--namespace", type=int, help="evaluation seed namespace (default: 20261213)")
    for phase in (prepare, train):
        phase.add_argument("--calibration-dir", type=Path, help="certified router kernels (default: runs/calibrated when available)")
        phase.add_argument("--workers", type=int, default=1, help="CPUs for K64 router integration (default: 1)")
    for phase in (train, fit):
        phase.add_argument("--resume", action="store_true", help="resume a trusted local fit with matching settings")
    train.add_argument("--optimizer", choices=("adam",), help="receiver optimizer (default: adam)")
    train.add_argument("--budget", type=int, help="Adam updates (default: 6666)")
    train.add_argument("--learning-rate", type=float, help="Adam step size (default: .03)")
    for phase in (train, evaluate):
        phase.add_argument("--source-K", type=int, choices=study.CAPACITIES, help="acquisition source capacity")
        phase.add_argument("--receiver-K", type=int, choices=study.CAPACITIES, help="receiver memory capacity")
        phase.add_argument("--sigma", type=float, choices=study.SIGMAS, help="Gaussian observation SD (default: 4)")
        phase.add_argument("--seed", type=int, help="matched donor and receiver initialization seed (default: 1)")
    for phase in (prepare, fit, evaluate):
        phase.add_argument("--index", type=int, required=phase is not evaluate, help="source or receiver index from plan")
    evaluate.add_argument("--split", choices=("validation", "test"), default="validation", help="evaluation split (default: validation)")
    for phase in (register, train, prepare, fit, evaluate, collect):
        phase.add_argument("--output-dir", type=Path, default=OUTPUT, help="experiment root (default: runs/memory)")

    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    try:
        result = command(args)
    except (ValueError, OSError, TypeError, KeyError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
