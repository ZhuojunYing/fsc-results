"""Fit receiving memory under frozen, receiver-state-dependent sampling."""

from pathlib import Path

import numpy as np

from memory_only import arm_tables, closed_loop, closed_loop_evaluation, closed_loop_numerics
from memory_only import closed_loop_training, sources, timed_evaluation
from memory_only.config import DEFAULT_ROUTER, receiver_family, resolve_settings
from model import frozen, io, lookup, physical, receiver_initial, study
from model.diagnostics import stats
from model.routers import load_calibration

METRICS = ("reward", "N", "J")
EVALUATION_SEED_ROLES = {"validation": 2, "test": 3}


def plan(seeds, sigmas=study.SIGMAS, capacities=study.CAPACITIES):
    if not seeds or list(seeds) != sorted(set(seeds)) or any(type(seed) is not int or seed < 1 for seed in seeds):
        raise ValueError("Provide an increasing list of distinct positive receiver seeds")
    for name, values, allowed in (("sigmas", sigmas, study.SIGMAS), ("capacities", capacities, study.CAPACITIES)):
        if not values or list(values) != [value for value in allowed if value in values]:
            raise ValueError(f"Choose ordered, distinct {name} from {allowed}")
    slots = study.source_slots(seeds, sigmas=sigmas, capacities=capacities)
    indices = {(row["sigma"], row["K"], row["seed"]): row["index"] for row in slots}
    rows = []
    for donor in slots:
        sigma, seed = donor["sigma"], donor["seed"]
        for K in capacities:
            rows.append(dict(index=len(rows), sigma=sigma, K=K, seed=seed, donor_K=donor["K"],
                             source=donor["index"], reference=indices[sigma, K, seed]))
    return dict(sources=slots, fits=rows)


def configured_plan(recipe):
    return plan(recipe["seeds"], recipe.get("sigmas", study.SIGMAS),
                recipe.get("capacities", study.CAPACITIES))


def register(recipe, base_dir, output):
    router = recipe.get("router", DEFAULT_ROUTER)
    receiver_family(router)
    recipe = resolve_settings(dict(recipe, router=router))
    q = dict(configured_plan(recipe), **recipe, base_dir=str(Path(base_dir).resolve()))
    output.mkdir(parents=True, exist_ok=False)
    io.write(output/"experiment.json", q)
    io.write(output/"registration.json", {"sha256": io.sha(output/"experiment.json")})
    return dict(output=str(output), router=router, sources=len(q["sources"]), fits=len(q["fits"]))


def load(root):
    registration = io.read(io.input_path(root / "registration.json"))
    q = io.read(root / "experiment.json", sha256=registration["sha256"])
    q.setdefault("router", "lookup")
    receiver_family(q["router"])
    grid = configured_plan(q)
    legacy = q.get("fits") and "method" in q["fits"][0]
    if legacy:
        # Preserve fit indices and checkpoint identities from mixed-method registrations.
        grid["fits"] = [dict(row, index=2 * row["index"] + 1, method="closed_loop")
                        for row in grid["fits"]]
        q["fits"] = [row for row in q["fits"] if row.get("method") == "closed_loop"]
        old_settings = q.get("training", {})
        q["training"] = old_settings.get("closed_loop", {})
        evaluation = old_settings.get("replay", {})
        q["evaluation"] = {new: evaluation[old] for new, old in
                           (("validation_trials", "selection_trials"), ("test_trials", "test_trials"))
                           if old in evaluation}
    if any(q[key] != expected for key, expected in grid.items()):
        raise ValueError("The registered grid differs from the configured capacities and seeds")
    return resolve_settings(q)


def seeds(q, index, role):
    return np.random.SeedSequence(
        [q["namespace"], index, EVALUATION_SEED_ROLES[role], 216641205]
    ).generate_state(2).tolist()


def input_arrays(folder, name):
    path = folder/f"{name}.npz"
    receipt = io.read(io.input_path(path.with_suffix(".json")))
    return io.arrays(path, sha256=receipt["sha256"]), receipt


def save_arrays(folder, name, values, info):
    path = folder/f"{name}.npz"
    io.save_arrays(path, **values)
    io.write(path.with_suffix(".json"), dict(info, sha256=io.sha(path)))


def basis(donor, G):
    c = physical.Source(donor.z["parameters"], donor.p, donor.stop, donor.pi[:, :3].sum(-1),
                        donor.d, donor.tau, donor.sigma, G, {})
    ordinary = physical.stationary_tables(c)
    native = physical.population(c, ordinary, forward=True, keep_occupancy=True)
    joint = native["D"][1:30]
    mass = joint.sum(-2)
    belief = np.divide(joint.swapaxes(-1, -2), mass[..., None],
                       out=np.zeros_like(joint.swapaxes(-1, -2)), where=mass[..., None] > 0)
    belief = np.where(mass[..., None] > physical.THRESHOLD, belief, 1/len(physical.WORLDS))
    forced = dict(ordinary, s=np.zeros_like(ordinary["s"]), cont=np.ones_like(ordinary["cont"]))
    donor_given_world = physical.population(c, forced, forward=True, keep_occupancy=True)["D"][1:30]
    donor_given_world *= len(physical.WORLDS)
    np.testing.assert_allclose(donor_given_world.sum(-1), 1., atol=1e-12, rtol=0)
    return dict(belief=belief, donor_given_world=donor_given_world, p=donor.p,
                first=donor.p[0], reference_mass=mass)


def source_folder(root, index):
    return root/"sources"/str(index)


def fit_folder(root, index):
    return root/"fits"/str(index)


def prepare_source(root, q, row, workers, calibration_dir=None, *, initialize=True):
    folder = source_folder(root, row["index"])
    folder.mkdir(parents=True, exist_ok=True)
    source, digest = study.selected_base(q["base_dir"], row, quadratic_bandit=True)
    marker = folder/"source.json"
    identity = dict(row, sha256=digest)
    if marker.exists() and io.read(marker) != identity:
        raise ValueError("Selected source changed after memory preparation")
    if not marker.exists():
        io.write(marker, identity)
    if not (folder/"basis.json").exists():
        donor = sources.quadratic_source(source, row["sigma"])
        if calibration_dir:
            slot = study.slot_path(calibration_dir, row["sigma"], row["K"], row["seed"])
            array = slot / "calibration.npz"
            data, receipt = load_calibration(array, array.with_suffix(".json"), digest)
            G = data["G"]
            certificate = receipt["certificate"]
        else:
            def score(values):
                c = physical.Source(donor.z["parameters"], donor.p, donor.stop,
                                    donor.pi[:, :3].sum(-1), donor.d, donor.tau, donor.sigma, values, {})
                return physical.population(c, physical.stationary_tables(c))
            G, certificate = frozen.integrate(donor.z["parameters"], row["sigma"],
                                              folder/"integration", score, workers)
        save_arrays(folder, "basis", basis(donor, G), dict(identity=identity, kernel=certificate))
    if initialize and not (folder/"initial.json").exists():
        router = q.get("router", "lookup")
        if router == "quadratic":
            init = receiver_initial.coordinates(row["K"], row["sigma"], row["seed"])
        else:
            init = lookup.initial(row["sigma"], row["K"], row["seed"], receiver=True)
        save_arrays(folder, "initial", init, dict(identity=identity, router=router))
    return identity


def arm_table(root, row):
    donor, donor_receipt = input_arrays(source_folder(root, row["source"]), "basis")
    reference, reference_receipt = input_arrays(source_folder(root, row["reference"]), "basis")
    table = arm_tables.sampling_table(donor["p"], donor["first"], reference["belief"],
                                      donor["donor_given_world"], same_controller=row["source"] == row["reference"])
    return table, dict(donor=donor_receipt["sha256"], reference=reference_receipt["sha256"])


def fit(root, q, row, resume):
    folder = fit_folder(root, row["index"])
    init, receipt = input_arrays(source_folder(root, row["reference"]), "initial")
    router = q.get("router", "lookup")
    family = receiver_family(router)
    closed_loop.validate(init, family, row["K"])
    identity = dict(row=row, initial=receipt["sha256"], recipe=io.sha(root/"experiment.json"))
    sd = row["sigma"]
    table, table_source = arm_table(root, row)
    identity.update(arm_table=table.hashes(), table_source=table_source)
    folder = io.open_run(folder, identity, resume)
    geometry = {"bins": 16} if family == "L" else {"degree": 2}
    settings = q["training"]
    io.write(folder/"resolved.json", dict(
        row=row, router=router, namespace=q["namespace"], task=dict(horizon=30, cost=.01, **geometry),
        optimizer="adam", training=settings, evaluation=q["evaluation"],
        integration=closed_loop_numerics.integration_version(family), inputs=identity,
    ))
    steps = settings["steps"]
    done = closed_loop_training.run(folder/"state", init, sd, family, table, steps, identity,
                                    standard=steps, learning_rate=settings["learning_rate"])
    if not done:
        return dict(status="paused", index=row["index"])
    checkpoint = folder/"state"/"selected_1.npz"
    milestone = io.read(folder/"state"/"milestones.json")["1"]
    report = dict(status="complete", row=row, selected=str(checkpoint.relative_to(folder)),
                  sha256=io.sha(checkpoint), updates=milestone["updates"])
    io.write(folder/"selection.json", report)
    return report


def evaluate(root, q, row, split):
    folder = fit_folder(root, row["index"])
    selection = io.read(io.input_path(folder/"selection.json"))
    if selection["row"] != row:
        raise ValueError("Receiver checkpoint identity changed")
    checkpoint = folder/selection["selected"]
    io.verify_hash(checkpoint, selection["sha256"])
    if split == "test":
        audit = io.read(io.input_path(folder/"validation.json"))
        if audit["weights_sha256"] != selection["sha256"]:
            raise ValueError("Test requires a validation report for these selected weights")
    sd = row["sigma"]
    family = receiver_family(q.get("router", "lookup"))
    table, _ = arm_table(root, row)
    z = closed_loop.load(checkpoint, family)
    engine = closed_loop_numerics.Engine(sd, family, table)
    population, receiver, certificate = engine.evaluate(z, folder/"continuous_kernel")
    sampled = closed_loop_evaluation.bank(q["evaluation"][f"{split}_trials"], receiver, table,
                                         *seeds(q, row["source"], split))
    expected = closed_loop.population(receiver, table, forward=True)
    try:
        checks = timed_evaluation.check(sampled, expected)
        certified = True
    except ValueError as error:
        checks, certified = {"error": str(error)}, False
    checks.update(kernel_certificate=certificate, population=population)
    scores = {key: stats(sampled[key]) for key in METRICS}
    report = dict(identity=row, split=split, checks=checks, certified=certified, metrics=scores,
                  sampled=scores,
                  weights_sha256=selection["sha256"], updates=selection["updates"])
    if split == "test":
        io.save_arrays(folder/"test_trials.npz", **{key: sampled[key] for key in METRICS})
    io.write(folder/f"{split}.json", report)
    return report


def collect(root, q):
    rows, groups = [], {}
    for row in q["fits"]:
        report = io.read(io.input_path(fit_folder(root, row["index"])/"test.json"))
        if report["identity"] != row:
            raise ValueError("Foreign receiver test report")
        summary = dict(row, certified=report["certified"], updates=report["updates"],
                       **{key: report["sampled"][key]["mean"] for key in METRICS})
        rows.append(summary)
        groups.setdefault((row["sigma"], row["donor_K"], row["K"]), []).append(summary)
    means = []
    for (sigma, donor, receiver), values in sorted(groups.items()):
        result = dict(sigma=sigma, donor_K=donor, K=receiver, seed_n=len(values),
                      certified_n=sum(v["certified"] for v in values))
        for metric in METRICS:
            sample = np.array([v[metric] for v in values])
            result[metric] = float(sample.mean())
            result[f"{metric}_seed_SD"] = float(sample.std(ddof=1)) if len(sample) > 1 else None
        means.append(result)
    output = root / ("results_closed_loop" if "method" in q["fits"][0] else "results")
    output.mkdir(exist_ok=True)
    for name, table in (("by_seed", rows), ("mean_and_seed_SD", means)):
        io.write_csv(output / f"{name}.csv", table)
    return dict(fits=len(rows), certified=sum(row["certified"] for row in rows), results=str(output))
