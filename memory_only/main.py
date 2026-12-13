"""Generate histories, fit and evaluate fixed-acquisition FSC receivers."""

import argparse
import json
from dataclasses import asdict

import numpy as np

from model import io, lookup
from model.config import require_cpu_float64
from model.diagnostics import stats
from memory_only import closed_loop, closed_loop_evaluation, closed_loop_numerics, closed_loop_training
from memory_only import config as settings
from memory_only import replay, sources, training


def load_bank(path, role):
    expected = io.read(path.with_suffix(".json"))
    if expected.get("schema") == "capacity_source_streams_v1":
        expected = dict(role=expected["split"], source_sha256=expected["source_sha256"],
                        kind="bmps" if expected["family"] == "BMPS" else "lookup",
                        family=expected["family"], sigma=expected["sigma"], sha256=expected["sha256"],
                        seeds=[expected["world_seed"], expected["policy_seed"]])
    if expected["role"] != role:
        raise ValueError(f"Provide a separately registered {role} bank")
    io.verify({str(path): expected["sha256"]})
    values = io.arrays(path)
    n = settings.STAGE_B[dict(train="train_trials", checkpoint="checkpoint_trials",
                               validation="selection_trials", test="test_trials")[role]]
    if values["arms"].shape != (n, 30):
        raise ValueError("Bank length or horizon differs from registered Stage B")
    return values, expected


def check_bank_pair(train, checkpoint, sigma):
    fields = ("source_sha256", "kind", "sigma")
    if any(train[key] != checkpoint[key] for key in fields) or train["sigma"] != sigma:
        raise ValueError("Banks must match the frozen acquisition source and SD")
    if (any(a == b for a, b in zip(train["seeds"], checkpoint["seeds"]))
            or train["sha256"] == checkpoint["sha256"]):
        raise ValueError("Banks must use distinct world and policy seeds")


def metrics(values):
    return {key: stats(values[key]) for key in ("reward", "N", "J")}


def command(args):
    if args.action == "summarize":
        reports = [io.read(io.input_path(path)) for path in args.reports]
        if not all(x.get("split") == "test" for x in reports):
            raise ValueError("Summaries require test evaluation reports")
        groups = {}
        for row in reports:
            spec = row["receiver"]
            key = spec["sigma"], spec["K"], spec["method"], row.get("donor_family", row["donor"])
            slots = groups.setdefault(key, {})
            if spec["seed"] in slots:
                raise ValueError("Duplicate receiver seed in a summary cell")
            slots[spec["seed"]] = row
        output = []
        for (sigma, K, method, donor), rows in sorted(groups.items()):
            summary = dict(sigma=sigma, K=K, method=method, donor=donor, seed_n=len(rows))
            for key in ("reward", "N", "J"):
                y = np.array([row["metrics"][key]["mean"] for row in rows.values()])
                summary[key] = float(y.mean())
                summary[key+"_seed_SD"] = float(y.std(ddof=1)) if len(y) > 1 else None
            output.append(summary)
        return output

    config_path = io.input_path(args.config)
    receiver = settings.load_config(config_path)
    identity = dict(receiver=asdict(receiver), config_sha256=io.sha(config_path))
    if args.action == "generate":
        if receiver.method != "replay":
            raise ValueError("Closed-loop sampling uses a frozen arm table, not an observation bank")
        checkpoint = io.input_path(args.source)
        role = args.role
        counts = {"train": settings.STAGE_B["train_trials"], "checkpoint": settings.STAGE_B["checkpoint_trials"],
                  "validation": settings.STAGE_B["selection_trials"], "test": settings.STAGE_B["test_trials"]}
        inputs = dict(role=role, source_sha256=io.sha(checkpoint), kind=args.kind, sigma=receiver.sigma,
                      seeds=[args.world_seed, args.policy_seed], trials=counts[role])
        donor = sources.from_checkpoint(checkpoint, args.kind, receiver.sigma)
        inputs["family"] = "BMPS" if args.kind == "bmps" else f"K{donor.K}"
        folder = io.open_run(args.output_dir, dict(identity, **inputs))
        data = sources.bank(counts[role], receiver.sigma, args.world_seed, args.policy_seed, donor)
        io.verify({str(checkpoint): inputs["source_sha256"]})
        bank_path = folder / "bank.npz"
        io.save_arrays(bank_path, **data)
        io.write(bank_path.with_suffix(".json"), dict(inputs, sha256=io.sha(bank_path)))
        return dict(bank=str(bank_path), **inputs)

    if receiver.method == "closed_loop":
        table_path = io.input_path(args.arm_table)
        frozen = closed_loop.Sampling.load(table_path)
        if frozen.K != receiver.K:
            raise ValueError("Frozen sampling table uses a different receiving label space")
        closed_loop_numerics.activate(receiver.integration)
        identity.update(arm_table_sha256=io.sha(table_path))

    if args.action == "fit":
        require_cpu_float64()
        if receiver.method == "replay":
            train_path = io.input_path(args.train_bank)
            checkpoint_path = io.input_path(args.checkpoint_bank)
            train, train_record = load_bank(train_path, "train")
            check, check_record = load_bank(checkpoint_path, "checkpoint")
            check_bank_pair(train_record, check_record, receiver.sigma)
            identity.update(train=train_record, checkpoint=check_record)
            folder = io.open_run(args.output_dir, identity, args.resume)
            initial = lookup.initial(receiver.sigma, receiver.K, receiver.seed, receiver=True)
            done = training.replay(folder / "fit", initial, receiver.sigma, train, check,
                                   settings.STAGE_B["epochs"] * receiver.multiplier,
                                   settings.STAGE_B, dict(identity, seed=receiver.seed))
            io.verify({str(train_path): train_record["sha256"], str(checkpoint_path): check_record["sha256"]})
        else:
            folder = io.open_run(args.output_dir, identity, args.resume)
            variants = closed_loop.initial_pair(receiver.sigma, receiver.K, receiver.seed)
            initial = variants[0 if receiver.family == "Q" else 1]
            done = closed_loop_training.run(folder / "fit", initial, receiver.sigma, receiver.family,
                                           frozen, 6666 * receiver.multiplier, identity)
            io.verify({str(table_path): identity["arm_table_sha256"]})
        return dict(status="complete" if done else "paused", output_dir=str(folder))

    checkpoint = io.input_path(args.checkpoint)
    identity.update(checkpoint_sha256=io.sha(checkpoint))
    if receiver.method == "replay":
        fit_run = io.read(checkpoint.parent.parent / "run.json")
        if (fit_run.get("receiver") != asdict(receiver) or not fit_run.get("train")
                or checkpoint.name != f"selected_{receiver.multiplier}.npz"):
            raise ValueError("Provide the locked receiver selected by the registered replay fit")
        split = "validation" if args.validation_bank else "test"
        bank_path = io.input_path(args.validation_bank or args.test_bank)
        data, record = load_bank(bank_path, split)
        check_bank_pair(fit_run["train"], record, receiver.sigma)
        check_bank_pair(fit_run["checkpoint"], record, receiver.sigma)
        identity.update(test_bank=record, receiver_seed=args.receiver_seed)
        z, sigma = lookup.load(checkpoint)
        if sigma != receiver.sigma or len(z["stop"]) != receiver.K or "p" in z:
            raise ValueError("Incompatible replay receiver checkpoint")
        analytic = replay.replay_numpy(z, data, sigma)
        trials = {key: analytic[key] for key in ("reward", "N", "J")}
        report = dict(metrics=metrics(analytic), receiver=asdict(receiver), split=split,
                      donor=record["source_sha256"], donor_family=record.get("family", record["kind"]),
                      checks={}, certified=True)
        if split == "test":
            rng = np.random.default_rng(args.receiver_seed)
            sampled = sources.sample_receiver(z, data, rng.random((len(data["arms"]), 30, 3)))
            checks = {key: stats(sampled[key]-analytic[key]) for key in trials}
            for row in checks.values():
                row["passed"] = abs(row["mean"]) <= 6 * row["SE"] + 1e-4
            report.update(sampled=metrics(sampled), checks=checks,
                          certified=all(x["passed"] for x in checks.values()))
    else:
        fit_run = io.read(checkpoint.parent.parent / "run.json")
        if fit_run != {k: v for k, v in identity.items() if k != "checkpoint_sha256"}:
            raise ValueError("Closed-loop fit must match the frozen table and receiver configuration")
        if checkpoint.name != f"selected_{receiver.multiplier}.npz":
            raise ValueError("Provide the certified selected closed-loop checkpoint")
        identity.update(world_seed=args.world_seed, policy_seed=args.policy_seed)
        z = closed_loop.load(checkpoint, receiver.family)
        engine = closed_loop_numerics.Engine(receiver.sigma, receiver.family, frozen)
        if receiver.integration == "gh128":
            physical, population, certificate = engine.continuous(z)
        else:
            population, certificate = engine.certify(z)
            physical = engine.receiver(z)
        result = closed_loop_evaluation.bank(settings.STAGE_B["test_trials"], physical, frozen,
                                             args.world_seed, args.policy_seed)
        exact = closed_loop.population(physical, frozen, forward=True)
        checks = closed_loop_evaluation.check(result, exact)
        trials = {key: result[key] for key in ("reward", "N", "J")}
        report = dict(metrics=metrics(trials), population=population, checks=checks, certified=True,
                      certificate=certificate, receiver=asdict(receiver), split="test", donor=identity["arm_table_sha256"])
    folder = io.open_run(args.output_dir, identity)
    io.save_arrays(folder / "trials.npz", **trials)
    io.write(folder / "report.json", report)
    return dict(output_dir=str(folder), certified=report["certified"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--source", required=True)
    generate.add_argument("--kind", choices=("quadratic", "lookup", "bmps"), required=True)
    generate.add_argument("--role", choices=("train", "checkpoint", "validation", "test"), required=True)
    generate.add_argument("--world-seed", type=int, required=True)
    generate.add_argument("--policy-seed", type=int, required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--train-bank")
    fit.add_argument("--checkpoint-bank")
    fit.add_argument("--resume", action="store_true", help="Trust and resume this locally generated run")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True)
    banks = evaluate.add_mutually_exclusive_group()
    banks.add_argument("--test-bank")
    banks.add_argument("--validation-bank")
    evaluate.add_argument("--receiver-seed", type=int)
    evaluate.add_argument("--world-seed", type=int)
    evaluate.add_argument("--policy-seed", type=int)
    for phase in (fit, evaluate):
        phase.add_argument("--arm-table")
    for phase in (generate, fit, evaluate):
        phase.add_argument("--config", required=True)
        phase.add_argument("--output-dir", required=True)
    sub.add_parser("summarize").add_argument("reports", nargs="+")
    args = parser.parse_args(argv)
    try:
        if args.action in ("fit", "evaluate"):
            spec = settings.load_config(io.input_path(args.config))
            flags = ("train_bank", "checkpoint_bank") if args.action == "fit" else ()
            if args.action == "evaluate" and spec.method == "replay" and not args.validation_bank:
                flags = ("test_bank", "receiver_seed")
            if spec.method == "closed_loop":
                flags = ("arm_table",) if args.action == "fit" else ("arm_table", "world_seed", "policy_seed")
            if any(getattr(args, name) is None for name in flags):
                raise ValueError("This stage requires " + ", ".join("--"+name.replace("_", "-") for name in flags))
        result = command(args)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
