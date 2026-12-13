"""Train and evaluate full finite-state controllers."""

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from model import evaluation, io, lookup, quadratic, study
from model.base_training import lookup_training, tabu, training
from model.config import BASE_DIRS, CONFIGS, MODEL_CONFIGS, OPTIMIZERS, ModelConfig, require_cpu_float64
from model.environment import worlds


def checkpoint_model(path):
    with np.load(path, allow_pickle=False) as artifact:
        schema = str(artifact["schema"])
        if schema == "quadratic_gaussian_bandit3_v1":
            router, integration, field = "quadratic", "gh128", "pi"
        elif schema == "capacity_lookup16_v1":
            router, integration, field = "lookup", "analytic_bins16", "p"
        else:
            raise ValueError(f"Unrecognized full FSC checkpoint schema {schema}")
        if field not in artifact:
            raise ValueError("Evaluation requires a full FSC checkpoint")
        return dict(router=router, policy="joint", integration=integration,
                    sigma=float(artifact["sigma"]), K=len(artifact[field]),
                    clip_observations=bool(artifact.get("clip_observations", False)))


def resolve_model(args, saved=None):
    overrides = io.read(io.input_path(args.config)) if args.config else {}
    recorded = saved or {}
    router = args.router or overrides.get("model", {}).get("router") or recorded.get("router") or "quadratic"
    if router not in MODEL_CONFIGS:
        raise ValueError(f"Unknown router {router!r}. Choose quadratic or lookup.")
    default = CONFIGS / "model" / MODEL_CONFIGS[router]
    model = io.read(default)["model"]
    model.update(overrides.get("model", recorded))
    if model["router"] != router:
        raise ValueError("--router must match the supplied model configuration or checkpoint")
    model.update({key: getattr(args, key) for key in ("K", "sigma", "seed", "horizon", "cost")
                  if getattr(args, key) is not None})
    return ModelConfig(**model), Path(args.config or default), overrides.get("training", {})


def resolve_recipe(args, model, config_recipe):
    if args.optimizer and args.optimizer != OPTIMIZERS[model.router]:
        raise ValueError(f"{model.router} routing uses the {OPTIMIZERS[model.router]} optimizer")
    if args.recipe and config_recipe:
        raise ValueError("Supply training settings in --config or in --recipe")
    path = io.input_path(args.recipe or CONFIGS / "model" / f"{model.router}_recipe.json")
    source = io.read(path)
    recipe = dict(source, **config_recipe)
    recipe["settings"] = dict(source["settings"], **config_recipe.get("settings", {}))
    if args.learning_rate is not None:
        recipe["settings"]["learning_rate"] = args.learning_rate
    rate = recipe["settings"].get("learning_rate", .03)
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if args.budget is not None:
        retained = {calls for calls in recipe["milestones"] if calls <= args.budget}
        recipe["milestones"] = sorted(retained | {args.budget})
    milestones = recipe["milestones"]
    if not milestones or any(type(n) is not int for n in milestones) or milestones != sorted(set(milestones)):
        raise ValueError("Objective-call milestones must be increasing integers")
    if model.router == "lookup":
        if any(n < 5 or (n - 2) % 3 for n in milestones):
            raise ValueError("Lookup budgets must equal 2 + 3 × the number of Adam updates")
        checkpoints = recipe["checkpoint_steps"]
        if not checkpoints or any(type(step) is not int or step < 0 for step in checkpoints):
            raise ValueError("Lookup checkpoint steps must be nonnegative integers")
    elif milestones[0] < 10:
        raise ValueError("Quadratic training requires at least 10 charged calls")
    digest = io.sha(path) if recipe == source else hashlib.sha256(
        json.dumps(recipe, sort_keys=True).encode()
    ).hexdigest()
    return recipe, digest


def command(args):
    if args.action == "plan":
        if args.seed_count < 1:
            raise ValueError("--seed-count must be positive")
        return study.source_slots(range(1, args.seed_count + 1))
    checkpoint = io.input_path(args.checkpoint) if args.action == "evaluate" and args.checkpoint else None
    saved = None
    if checkpoint:
        marker = checkpoint.with_name("run.json")
        if marker.is_file():
            saved = io.read(marker)["model"]
        else:
            saved = checkpoint_model(checkpoint)
    model, config_path, config_recipe = resolve_model(args, saved)
    base_dir = args.base_dir or BASE_DIRS[model.router]
    folder = study.slot_path(base_dir, model.sigma, model.K, model.seed)
    if args.action == "evaluate":
        if checkpoint is None:
            checkpoint, _ = study.selected_base(base_dir, asdict(model))
            recorded = io.read(folder / "run.json")["model"]
            model, _, _ = resolve_model(args, recorded)
        if model.router == "quadratic":
            controller = quadratic.QuadraticController.load(checkpoint)
        else:
            weights, sigma = lookup.load(checkpoint)
            controller = lookup.Controller(weights, sigma)
        if model.K != controller.K:
            raise ValueError("Checkpoint capacity differs from --K or the resolved model configuration")
        result = evaluation.forward(model.task(), controller, worlds())
        scores = {key: float(result[key].mean()) for key in ("reward", "observations", "utility")}
        if args.output:
            io.write(args.output, dict(checkpoint=str(checkpoint), model=asdict(model), **scores))
        return scores

    require_cpu_float64()
    recipe, digest = resolve_recipe(args, model, config_recipe)
    identity = dict(model=asdict(model), config_sha256=io.sha(config_path), recipe_sha256=digest)
    out = io.open_run(folder, identity, args.resume)
    defaults = tabu.SETTINGS if model.router == "quadratic" else {"learning_rate": .03, "seconds": 18000.}
    io.write(out / "resolved.json", dict(model=asdict(model), optimizer=OPTIMIZERS[model.router],
             training=dict(recipe, settings=dict(defaults, **recipe["settings"]))))
    fit = training.fit if model.router == "quadratic" else lookup_training.fit
    return fit(model, recipe, out, identity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan", help="list registered quadratic source slots")
    plan.add_argument("--seed-count", type=int, default=30, help="independent seeds per SD/K (default: 30)")
    fit = sub.add_parser("train", help="fit one full FSC and select its checkpoint")
    fit.add_argument("--recipe", help="optional training recipe JSON")
    fit.add_argument("--resume", action="store_true", help="resume with the same resolved settings")
    fit.add_argument("--optimizer", choices=tuple(OPTIMIZERS.values()), help="tabu-adam for quadratic, adam for lookup")
    fit.add_argument("--learning-rate", type=float, help="Adam step size (default: .03)")
    fit.add_argument("--budget", type=int, help="final charged objective-call allowance (default: 20000)")
    score = sub.add_parser("evaluate", help="evaluate the selected full FSC over the world population")
    score.add_argument("--checkpoint", help="explicit NPZ checkpoint (default: selected checkpoint of the requested fit)")
    score.add_argument("--output", type=Path, help="also save evaluation as JSON at this path")
    for phase in (fit, score):
        phase.add_argument("--config", help="optional model JSON with an optional training section")
        phase.add_argument("--router", choices=tuple(MODEL_CONFIGS), help="memory router (default: quadratic)")
        phase.add_argument("--K", type=int, help="memory states (default: 4)")
        phase.add_argument("--sigma", type=float, help="Gaussian observation SD (default: 4)")
        phase.add_argument("--seed", type=int, help="independent initialization seed (default: 1)")
        phase.add_argument("--horizon", type=int, help="maximum observations (default: 30)")
        phase.add_argument("--cost", type=float, help="cost per observation (default: .01)")
        phase.add_argument("--base-dir", type=Path, help="fit directory root (default: runs/base or runs/base_lookup)")
    try:
        result = command(parser.parse_args(argv))
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
