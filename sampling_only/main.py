"""Train and evaluate a pooled time-conditioned equivariant sampling and stopping MLP."""

import argparse
from dataclasses import replace
import fcntl
import json
from pathlib import Path

from model import io, study
from model.config import CONFIGS
from sampling_only import calibration, design, fit, report, transfer
from sampling_only.config import DEFAULT_CONFIG, load_config

REGISTRY = Path("runs/sampling/sources.json")
BASE = Path("runs/base")
CACHE = Path("runs/calibrated")
BASE_RECIPE = CONFIGS / "model" / "quadratic_recipe.json"
NAMESPACE = 20261213


def entry(rows, index):
    if not 0 <= index < len(rows):
        raise ValueError(f"Index {index} is outside the registered plan")
    return rows[index]


def configure(args, existing=None):
    cfg = load_config(args.config) if args.config else existing or load_config(DEFAULT_CONFIG)
    train, test = args.n_train, args.n_test
    if train is not None and test is not None and train != test:
        raise ValueError("Complementary folds require equal --n-train and --n-test")
    changes = {}
    count = train if train is not None else test
    if count is not None:
        changes["train_seeds_per_fold"] = count
    if args.split_seed is not None:
        changes["split_seed"] = args.split_seed
    if args.learning_rate is not None:
        changes["learning_rate"] = args.learning_rate
    if args.steps is not None:
        budget = 2 + 3 * args.steps
        changes.update(steps=args.steps, checkpoint_calls=[c for c in cfg.checkpoint_calls if c < budget] + [budget])
    return replace(cfg, **changes)


def register(args, config):
    namespace = NAMESPACE if args.namespace is None else args.namespace
    return design.register(args.base_dir or BASE, args.cache_dir or CACHE, args.registry,
                           namespace, config, args.base_recipe or BASE_RECIPE)


def check_registry_inputs(args, doc):
    if args.namespace is not None and args.namespace != doc["namespace"]:
        raise ValueError("--namespace differs from the registered episode banks")
    if args.base_recipe and io.sha(io.input_path(args.base_recipe)) != doc["base_recipe_sha256"]:
        raise ValueError("--base-recipe differs from the registered base recipe")
    for row in doc["sources"]:
        if args.base_dir and args.base_dir.resolve() != Path(row["base_dir"]):
            raise ValueError("--base-dir differs from the registered base directory")
        if args.cache_dir:
            slot = study.slot_path(args.cache_dir.resolve(), row["sigma"], row["K"], row["seed"])
            if slot / "calibration.npz" != Path(row["calibration"]):
                raise ValueError("--cache-dir differs from the registered calibration directory")


def pool_path(registry, actor):
    return registry.parent / "actors" / f"actor_{actor['index']}"


def actor_capacity(value):
    return "U" if value.lower() in ("u", "universal") else int(value)


def select_actors(args, doc):
    if args.actor is not None:
        if args.K is not None or args.fold is not None:
            raise ValueError("Use --actor or select by --K and --fold")
        actor = entry(doc["actors"], args.actor)
        if args.sigma is not None and args.sigma != actor["sigma"]:
            raise ValueError("--sigma differs from the registered actor")
        return [actor]
    if args.K is None:
        raise ValueError("Select a pooled actor with --K or --actor")
    sigma = 4. if args.sigma is None else args.sigma
    actors = [actor for actor in doc["actors"] if actor["capacity"] == args.K and actor["sigma"] == sigma
              and (args.fold is None or actor["fold"] == args.fold)]
    if not actors:
        raise ValueError("No registered actor has that K, sigma and fold")
    return actors


def select_target(args, doc):
    if args.target is not None:
        if args.target_K is not None or args.target_seed is not None:
            raise ValueError("Use --target or select by --target-K and --target-seed")
        row = entry(doc["sources"], args.target)
        if args.sigma is not None and args.sigma != row["sigma"]:
            raise ValueError("--sigma differs from the registered target")
        return row
    if args.target_K is None or args.target_seed is None:
        raise ValueError("Specify both --target-K and --target-seed")
    sigma = 4. if args.sigma is None else args.sigma
    for row in doc["sources"]:
        if (row["K"], row["sigma"], row["seed"]) == (args.target_K, sigma, args.target_seed):
            return row
    raise ValueError("No registered target has that capacity, sigma and seed")


def run_calibration(source, output, *, workers, kernel=None, certificate=None, resume=False, ensure=False):
    kernel = io.input_path(kernel) if kernel else None
    certificate = io.input_path(certificate) if certificate else None
    inputs = {str(path): io.sha(path) for path in (source, kernel, certificate) if path is not None}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_name(output.name + ".lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (ensure and (output / "calibration.json").is_file()):
            folder = io.open_run(output, dict(inputs=inputs, calibration="time_conditioned_belief_v1"),
                                 resume or (ensure and (output / "run.json").is_file()))
            calibration.calibrate(source, folder, workers=workers, kernel_path=kernel, certificate_path=certificate)
    return dict(calibration=str(output / "calibration.npz"), receipt=str(output / "calibration.json"))


def calibrate_row(row, args, ensure=False):
    source, _ = calibration.registered_source(row)
    return run_calibration(source, Path(row["calibration"]).parent, workers=args.workers, ensure=ensure,
                           kernel=getattr(args, "kernel", None), certificate=getattr(args, "certificate", None),
                           resume=False if ensure else args.resume)


def command(args):
    if args.action == "plan":
        return design.plan(configure(args))
    if args.action == "register":
        return register(args, configure(args))
    if args.action == "calibrate" and args.source:
        return run_calibration(io.input_path(args.source), args.output_dir, workers=args.workers,
                               kernel=args.kernel, certificate=args.certificate, resume=args.resume)

    if args.action == "train" and not args.registry.exists():
        config = configure(args)
        actors = select_actors(args, design.plan(config))
        if args.output_dir and len(actors) != 1:
            raise ValueError("Select one --fold to use an explicit --output-dir")
        register(args, config)
    registry = io.input_path(args.registry)
    doc, cfg = design.catalog(registry)
    if args.action == "calibrate":
        return calibrate_row(entry(doc["sources"], args.index), args)
    if args.action == "pool":
        actor = entry(doc["actors"], args.actor)
        return fit.run_pool(doc, cfg, registry, actor, args.output_dir or pool_path(registry, actor), args.resume)
    if args.action == "train":
        check_registry_inputs(args, doc)
        if configure(args, cfg) != cfg:
            raise ValueError("Settings differ from the registered cohort. Choose a fresh --registry")
        actors = select_actors(args, doc)
        if args.output_dir and len(actors) != 1:
            raise ValueError("Select one --fold to use an explicit --output-dir")
        for index in sorted({i for actor in actors for i in actor["train"]}):
            calibrate_row(doc["sources"][index], args, ensure=True)
        results = []
        for actor in actors:
            output = args.output_dir or pool_path(registry, actor)
            resume = args.resume and (len(actors) == 1 or (output / "run.json").exists())
            results.append(fit.run_pool(doc, cfg, registry, actor, output, resume))
        return {"fits": results}
    lock = args.lock or registry.parent / "actors.lock.json"
    if args.action == "lock":
        return fit.lock_actors(doc, cfg, registry, args.fits_dir or registry.parent / "actors", args.output or lock)

    locked = fit.load_lock(io.input_path(lock), registry, doc)
    lock_hash = io.sha(lock)
    results = registry.parent / "test"
    if args.action == "summarize":
        return report.summarize(doc, locked, lock_hash, args.results_dir or results,
                                args.output_dir or registry.parent / "summary")
    row = select_target(args, doc)
    actor = None
    if args.action == "transfer":
        actors = select_actors(args, doc)
        heldout = [candidate for candidate in actors if row["index"] in candidate["heldout"]]
        if len(heldout) != 1:
            raise ValueError("Target must be held out for the selected actor")
        actor = heldout[0]
    if not Path(row["calibration"]).with_suffix(".json").is_file():
        calibrate_row(row, args, ensure=True)
    selected = locked["selected"][str(actor["index"])] if actor else None
    output = (results / "transfer" / str(actor["index"]) if actor else results / "reference") / str(row["index"])
    return transfer.evaluate_target(row, actor, selected, lock_hash, cfg.test_trials,
                                    args.output_dir or output, args.resume)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="list configured sources, actor folds, and transfer pairs")
    reg = sub.add_parser("register", help="register sources before distributing calibration or fitting")
    train = sub.add_parser("train", help="calibrate dependencies and fit one or both folds for a capacity")
    for phase in (plan, reg, train):
        phase.add_argument("--config", help="optional cohort and training JSON (default: pooled.json)")
        phase.add_argument("--n-train", type=int, help="training controllers per SD/K and fold (default: 15)")
        phase.add_argument("--n-test", type=int, help="held-out controllers per SD/K; equals --n-train (default: 15)")
        phase.add_argument("--split-seed", type=int, help="seed for the common fold permutation (default: 20261210)")
        phase.add_argument("--steps", type=int, help="Adam update budget per start (default: 6666)")
        phase.add_argument("--learning-rate", type=float, help="Adam learning rate (default: .03)")
        phase.add_argument("--optimizer", choices=("adam",), help="acquisition optimizer")
    for phase in (reg, train):
        phase.add_argument("--base-dir", type=Path, help="quadratic fits (default: runs/base)")
        phase.add_argument("--cache-dir", type=Path, help="frozen calibration root (default: runs/calibrated)")
        phase.add_argument("--base-recipe", help="expected base training recipe (default: quadratic_recipe.json)")
        phase.add_argument("--namespace", type=int, help="episode-bank namespace (default: 20261213)")
    reg.add_argument("--output", "--registry", dest="registry", type=Path, default=REGISTRY)

    cal = sub.add_parser("calibrate", help="calibrate one registered source or one explicit checkpoint")
    cal.add_argument("--source", help="selected checkpoint for standalone calibration")
    cal.add_argument("--index", type=int, help="registered source index")
    cal.add_argument("--kernel", help="previously certified transition kernel")
    cal.add_argument("--certificate", help="receipt for --kernel")
    pool = sub.add_parser("pool", help="fit one registered actor after its training calibrations")
    pool.add_argument("--actor", type=int, required=True)
    lock = sub.add_parser("lock", help="lock the selected checkpoints for the complete cohort")
    lock.add_argument("--fits-dir", type=Path)
    lock.add_argument("--output", type=Path)
    evaluate = sub.add_parser("transfer", help="evaluate an actor on one held-out target")
    reference = sub.add_parser("reference", help="evaluate the target's original full FSC")
    summary = sub.add_parser("summarize", help="aggregate completed transfer tests and references")
    summary.add_argument("--results-dir", type=Path)
    for phase in (cal, pool, train, lock, evaluate, reference, summary):
        phase.add_argument("--registry", type=Path, default=REGISTRY, help="source registry (default: runs/sampling/sources.json)")
    for phase in (cal, pool, train, evaluate, reference, summary):
        phase.add_argument("--output-dir", type=Path)
    for phase in (train, evaluate):
        phase.add_argument("--actor", type=int, help="registered actor index")
        phase.add_argument("--K", type=actor_capacity, help="actor training capacity or universal")
        phase.add_argument("--fold", type=int, choices=(0, 1), help="omit to train both or infer the held-out fold")
    for phase in (evaluate, reference):
        phase.add_argument("--target", type=int, help="registered target index")
        phase.add_argument("--target-K", type=int, help="target memory capacity")
        phase.add_argument("--target-seed", type=int, help="target full-FSC seed")
    for phase in (train, evaluate, reference):
        phase.add_argument("--sigma", type=float, help="Gaussian observation SD (default: 4 for K/seed selection)")
    for phase in (lock, evaluate, reference, summary):
        phase.add_argument("--lock", type=Path, help="actor selection lock (default: actors.lock.json beside registry)")
    for phase in (cal, train, evaluate, reference):
        phase.add_argument("--workers", type=int, default=1, help="CPUs for a K64 calibration (default: 1)")
    for phase in (cal, pool, train, evaluate, reference):
        phase.add_argument("--resume", action="store_true")

    args = parser.parse_args(argv)
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be positive")
    if args.action == "calibrate":
        if args.source and (args.output_dir is None or args.index is not None):
            parser.error("Use --source with --output-dir")
        if not args.source and (args.index is None or args.output_dir is not None):
            parser.error("Use --index to calibrate a registered source")
        if bool(args.kernel) != bool(args.certificate):
            parser.error("Provide both --kernel and --certificate to reuse a saved kernel")
    try:
        result = command(args)
    except (ValueError, OSError, KeyError, TypeError, IndexError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
