"""Train or evaluate an FSC with explicit model and training configuration."""

import argparse
import json
from dataclasses import asdict

from model import lookup, quadratic, evaluation, training
from model.config import load_config, require_cpu_float64
from model.io import input_path, open_run, read, sha


def command(args):
    path, config, _ = load_config(args.config)
    task = config.task()
    if args.action == "evaluate":
        checkpoint = input_path(args.checkpoint)
        if config.router == "quadratic":
            controller = quadratic.QuadraticController.load(checkpoint)
        else:
            parameters, sigma = lookup.load(checkpoint)
            controller = lookup.Controller(parameters, sigma)
        if config.K != controller.K:
            raise ValueError("The checkpoint does not match the configured K")
        result = evaluation.forward(task, controller, lookup.worlds())
        return {key: float(result[key].mean()) for key in ("reward", "observations", "utility")}
    require_cpu_float64()
    recipe_path = input_path(args.recipe)
    recipe = read(recipe_path)
    if config.router == "lookup16":
        multiplier = recipe["multiplier"]
        points = recipe["checkpoint_steps"]
        steps = 6666 * multiplier
        if multiplier not in (1, 2, 4) or not {6666 * m for m in (1, 2, 4) if m <= multiplier}.issubset(points):
            raise ValueError("The lookup recipe needs the registered 1x/2x/4x target and checkpoint schedule")
        if not any(3334 <= step <= 6666 for step in points) or min(points) < 0:
            raise ValueError("The lookup recipe needs eligible checkpoint steps")
    else:
        from model.historical import training as historical
        required = ("settings", "milestones", "checkpoint_trials", "checkpoint_bank")
        if any(key not in recipe for key in required):
            raise ValueError("The native recipe requires settings, milestones, checkpoint_trials and checkpoint_bank")
        if any(key not in recipe["settings"] for key in ("training_worlds", "training_world_seed", "chunk", "seconds")):
            raise ValueError("Supply the original native training bank, chunk and walltime")
    identity = dict(model=asdict(config), config_sha256=sha(path), recipe_sha256=sha(recipe_path))
    out = open_run(args.output_dir, identity, args.resume)
    if config.router == "quadratic":
        return historical.fit(config, recipe, out, identity)
    initial = lookup.initial(config.sigma, config.K, config.seed)
    done = training.full(out / "fit", initial, config.sigma, steps, points, identity)
    return dict(status="complete" if done else "paused", output_dir=str(out))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--config", required=True)
    fit.add_argument("--recipe", required=True, help="Original bank, allowance and checkpoint recipe JSON")
    fit.add_argument("--output-dir", required=True)
    fit.add_argument("--resume", action="store_true", help="Trust and resume this locally created run")
    score = sub.add_parser("evaluate")
    score.add_argument("--config", required=True)
    score.add_argument("--checkpoint", required=True)
    try:
        result = command(parser.parse_args(argv))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
