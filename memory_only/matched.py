"""Register, fit, and evaluate crossed source and receiver capacities."""

from contextlib import contextmanager
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from memory_only import closed_loop, closed_loop_evaluation, closed_loop_numerics
from memory_only import closed_loop_training, dynamic_beliefs, sources, timed_evaluation
from memory_only.closed_loop_training import METRICS
from memory_only.config import receiver_family
from model import io, lookup, receiver_initial, study
from model.diagnostics import stats


def plan(recipe):
    seeds = recipe["seeds"]
    if not seeds or list(seeds) != sorted(set(seeds)) or any(type(seed) is not int or seed < 1 for seed in seeds):
        raise ValueError("Provide an increasing list of distinct positive receiver seeds")
    sigmas = recipe.get("sigmas", list(study.SIGMAS))
    capacities = recipe.get("capacities", list(study.CAPACITIES))
    for name, values, allowed in (("sigmas", sigmas, study.SIGMAS), ("capacities", capacities, study.CAPACITIES)):
        if not values or list(values) != [value for value in allowed if value in values]:
            raise ValueError(f"Choose ordered and distinct {name} from {allowed}")
    slots = [dict(index=index, sigma=sd, K=K, fold=recipe["source_fold"])
             for index, (sd, K) in enumerate((sd, K) for sd in sigmas for K in capacities)]
    fits = []
    for source in slots:
        for K in capacities:
            for seed in seeds:
                fits.append(dict(index=len(fits), sigma=source["sigma"], K=K, seed=seed,
                                 donor_K=source["K"], source=source["index"]))
    return dict(sources=slots, fits=fits)


def register(recipe, root, *, source_dir=None, registry=None, actor_lock=None, required=None):
    if root.exists():
        raise ValueError(f"Study already exists at {root}")
    grid = plan(recipe)
    bound = list(sources.resolve(grid["sources"], source_dir, registry, actor_lock))
    available = {row["index"] for row, _, _ in bound}
    if not available:
        raise ValueError("No compatible sampling locks found. Supply --source-dir or a sampling-only --registry and --actor-lock")
    if required is not None and required["source"] not in available:
        raise ValueError("The selected source capacity has no compatible sampling lock")
    if len({binding["conditioning"] for _, _, binding in bound}) != 1:
        raise ValueError("Use the same source training conditioning throughout a study")
    root.parent.mkdir(parents=True, exist_ok=True)
    source_assets = {}
    missing = [row for row in grid["sources"] if row["index"] not in available]
    with TemporaryDirectory(dir=root.parent, prefix=f".{root.name}-") as temp:
        staging = Path(temp) / "study"
        (staging / "sources").mkdir(parents=True)
        for row, values, binding in bound:
            relative = f"sources/actor_{row['index']}.npz"
            path = staging / relative
            io.save_arrays(path, **values)
            source_assets[str(row["index"])] = dict(row, **binding, file=relative, sha256=io.sha(path))
        q = dict(method=dynamic_beliefs.METHOD, **grid, **recipe,
                 source_assets=source_assets, missing_sources=missing)
        io.write(staging / "experiment.json", q)
        io.write(staging / "registration.json", {"sha256": io.sha(staging / "experiment.json")})
        staging.rename(root)
    return dict(output=str(root), router=recipe["router"], sources=len(available), fits=len(grid["fits"]),
                available_fits=sum(row["source"] in available for row in grid["fits"]), missing_sources=missing)


def load(root):
    registration = io.read(io.input_path(root / "registration.json"))
    q = io.read(root / "experiment.json", sha256=registration["sha256"])
    if q.get("method") != dynamic_beliefs.METHOD:
        raise ValueError("Choose a fresh output directory for a dynamic-belief study")
    if any(q[key] != values for key, values in plan(q).items()):
        raise ValueError("The registered grid differs from the configured capacities and seeds")
    return q


@contextmanager
def fit_lock(root, index):
    folder = root / "fits"
    folder.mkdir(exist_ok=True)
    with (folder / f"{index}.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield folder / str(index)


def asset(q, row):
    try:
        return q["source_assets"][str(row["source"])]
    except KeyError as exc:
        raise ValueError(f"No compatible locked actor for SD{row['sigma']:g} K{row['donor_K']}") from exc


def fit(root, q, row, resume):
    source = asset(q, row)
    weights, first = sources.load(root, source)
    sd, K, seed = row["sigma"], row["K"], row["seed"]
    family = receiver_family(q["router"])
    initial = (lookup.initial(sd, K, seed, receiver=True) if family == "L"
               else receiver_initial.coordinates(K, sd, seed))
    closed_loop.validate(initial, family, K)
    identity = dict(method=q["method"], row=row, source_sha256=source["sha256"],
                    initial_sha256=io.digest_arrays(initial), recipe_sha256=io.sha(root / "experiment.json"))
    with fit_lock(root, row["index"]) as path:
        folder = io.open_run(path, identity, resume)
        selection = folder / "selection.json"
        if selection.is_file():
            report = io.read(selection)
            io.verify({folder / report["checkpoint"]: report["checkpoint_sha256"],
                       folder / "final_tables.npz": report["tables_sha256"]})
            return report
        kernel = dynamic_beliefs.kernels(sd, family, weights, first)
        steps, rate = q["training"]["steps"], q["training"]["learning_rate"]
        result = closed_loop_training.run(folder, initial, kernel, identity, steps, rate)
        if result is None:
            return dict(status="paused", index=row["index"], **io.read(folder / "progress.json"))
        checkpoint = folder / f"update_{steps:04d}.npz"
        report = dict(status="complete", row=row, source_sha256=source["sha256"],
                      checkpoint=checkpoint.name, checkpoint_sha256=io.sha(checkpoint),
                      tables_sha256=io.sha(folder / "final_tables.npz"), updates=steps, population=result)
        io.write(selection, report)
    return report


def test_seed(q, row, split):
    values = [q["namespace"], int(row["sigma"]), row["K"], row["seed"]]
    if split == "validation":
        values.append(2)
    return np.random.SeedSequence(values).generate_state(2).tolist()


def evaluate(root, q, row, split, workers=1):
    source = asset(q, row)
    weights, first = sources.load(root, source)
    sd = row["sigma"]
    family = receiver_family(q["router"])
    with fit_lock(root, row["index"]) as folder:
        chosen = io.read(io.input_path(folder / "selection.json"))
        if (chosen["row"], chosen["source_sha256"], chosen["updates"]) != (
                row, source["sha256"], q["training"]["steps"]):
            raise ValueError("Receiver checkpoint belongs to a different study")
        report = folder / f"{split}.json"
        if report.is_file():
            result = io.read(report)
            if (result["identity"], result["checkpoint_sha256"], result["split"]) != (
                    row, chosen["checkpoint_sha256"], split):
                raise ValueError("Evaluation belongs to another checkpoint or split")
            io.verify_hash(folder / f"{split}_tables.npz", result["tables_sha256"])
            if split == "test":
                io.verify_hash(folder / "test_trials.npz", result["trials_sha256"])
            return result
        z = io.arrays(folder / chosen["checkpoint"], sha256=chosen["checkpoint_sha256"])
        tables = io.arrays(folder / "final_tables.npz", sha256=chosen["tables_sha256"])
        kernel = dynamic_beliefs.kernels(sd, family, weights, first)
        receiver, arms, final, exact, certificate = closed_loop_numerics.certify(
            z, sd, family, kernel, tables, folder / "continuous_kernel", workers
        )
        seeds = test_seed(q, row, split)
        sampled = closed_loop_evaluation.bank(q["evaluation"][f"{split}_trials"], receiver, arms, *seeds)
        try:
            checks = timed_evaluation.check(sampled, exact)
            certified = True
        except ValueError as error:
            checks, certified = {"error": str(error)}, False
        io.save_arrays(folder / f"{split}_tables.npz", **final)
        result = dict(identity=row, certified=certified, split=split, seeds=seeds,
                      updates=chosen["updates"], checkpoint_sha256=chosen["checkpoint_sha256"],
                      tables_sha256=io.sha(folder / f"{split}_tables.npz"),
                      population=exact, sampled={key: stats(sampled[key]) for key in METRICS},
                      checks=checks, kernel_certificate=certificate)
        if split == "test":
            trials_path = folder / "test_trials.npz"
            io.save_arrays(trials_path, **{key: sampled[key] for key in METRICS})
            result["trials_sha256"] = io.sha(trials_path)
        io.write(report, result)
    return result


def collect(root, q):
    rows, pending, groups = [], [], {}
    for row in q["fits"]:
        folder = root / "fits" / str(row["index"])
        path = folder / "test.json"
        if not path.is_file():
            pending.append(row["index"])
            continue
        report = io.read(path)
        selection = io.read(folder / "selection.json")
        if (report["identity"] != row or report["checkpoint_sha256"] != selection["checkpoint_sha256"]
                or report["updates"] != q["training"]["steps"]):
            raise ValueError("Foreign receiver evaluation report")
        io.verify_hash(folder / "test_tables.npz", report["tables_sha256"])
        io.verify_hash(folder / "test_trials.npz", report["trials_sha256"])
        summary = dict(row, certified=report["certified"], updates=report["updates"],
                       **{key: report["population"][key] for key in METRICS})
        rows.append(summary)
        if report["certified"]:
            groups.setdefault((row["sigma"], row["donor_K"], row["K"]), []).append(summary)
    means = []
    for (sigma, donor, receiver), values in sorted(groups.items()):
        result = dict(sigma=sigma, donor_K=donor, K=receiver, seed_n=len(values))
        for metric in METRICS:
            sample = np.array([value[metric] for value in values])
            result[metric] = float(sample.mean())
            result[f"{metric}_seed_SD"] = float(sample.std(ddof=1)) if len(sample) > 1 else None
        means.append(result)
    output = root / "results"
    output.mkdir(exist_ok=True)
    for name, table in (("by_seed", rows), ("mean_and_seed_SD", means)):
        if table:
            io.write_csv(output / f"{name}.csv", table)
    certified = sum(row["certified"] for row in rows)
    result = dict(all_complete=certified == len(q["fits"]), planned=len(q["fits"]), fits=len(rows),
                  certified=certified, pending=pending, missing_sources=q["missing_sources"], results=str(output))
    io.write(output / "summary.json", result)
    return result
