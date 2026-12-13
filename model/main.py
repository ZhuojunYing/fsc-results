"""Train and score fresh dense quadratic FSCs."""

import argparse
from dataclasses import asdict, replace
import json

from model import evaluation, io, quadratic, study
from model.config import load_config, require_cpu_float64
from model.base_training import training
from model.environment import worlds


def command(args):
    if args.action == "plan":
        return study.source_slots(range(1, args.seed_count + 1))
    path, config, _ = load_config(args.config)
    overrides = {key: getattr(args, key) for key in ("K", "sigma", "seed")
                 if getattr(args, key) is not None}
    config = replace(config, **overrides)
    task = config.task()
    if args.action == "evaluate":
        controller = quadratic.QuadraticController.load(io.input_path(args.checkpoint))
        controller.validate(task)
        if config.K != controller.K:
            raise ValueError("Checkpoint capacity differs from the configured K")
        result = evaluation.forward(task, controller, worlds())
        return {key: float(result[key].mean()) for key in ("reward", "observations", "utility")}

    require_cpu_float64()
    recipe_path = io.input_path(args.recipe)
    recipe = io.read(recipe_path)
    required = ("settings", "milestones", "checkpoint_trials", "checkpoint_bank")
    if any(key not in recipe for key in required):
        raise ValueError("The recipe requires settings, milestones, checkpoint_trials and checkpoint_bank")
    if any(key not in recipe["settings"] for key in ("training_worlds", "training_world_seed", "chunk", "seconds")):
        raise ValueError("The recipe requires the training bank, chunk and time allowance")
    identity = dict(model=asdict(config), config_sha256=io.sha(path), recipe_sha256=io.sha(recipe_path))
    output = study.slot_path(args.base_dir, config.sigma, config.K, config.seed)
    out = io.open_run(output, identity, args.resume)
    return training.fit(config, recipe, out, identity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--seed-count", type=int, choices=(5, 30), default=30)
    fit = sub.add_parser("train")
    fit.add_argument("--recipe", required=True)
    fit.add_argument("--base-dir", required=True)
    fit.add_argument("--resume", action="store_true", help="Resume trusted state from this same local fit")
    score = sub.add_parser("evaluate")
    score.add_argument("--checkpoint", required=True)
    for phase in (fit, score):
        phase.add_argument("--config", required=True)
        phase.add_argument("--sigma", type=float)
        phase.add_argument("--K", type=int)
        phase.add_argument("--seed", type=int)
    try:
        result = command(parser.parse_args(argv))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
