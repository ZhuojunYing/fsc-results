"""Fresh five-seed matched memory study, with separate replay and live acquisition."""

from pathlib import Path

import numpy as np

from memory_only import arm_tables, closed_loop, closed_loop_evaluation, closed_loop_numerics
from memory_only import closed_loop_training, replay, sources, timed_evaluation, training
from memory_only.config import DEFAULT_ROUTER, receiver_family, training_settings
from model import frozen, io, lookup, physical, receiver_initial, study
from model.diagnostics import stats
from model.routers import load_calibration

METHODS = ("replay", "closed_loop")
METRICS = ("reward", "N", "J")
ROLES = ("train", "checkpoint", "validation", "test")
FIELDS = ("arms", "signals", "bins", "payoffs")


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
            for method in METHODS:
                rows.append(dict(index=len(rows), sigma=sigma, K=K, seed=seed, donor_K=donor["K"],
                                 source=donor["index"], reference=indices[sigma, K, seed], method=method))
    return dict(sources=slots, fits=rows)


def configured_plan(recipe):
    return plan(recipe["seeds"], recipe.get("sigmas", study.SIGMAS),
                recipe.get("capacities", study.CAPACITIES))


def register(recipe, base_dir, output):
    router = recipe.get("router", DEFAULT_ROUTER)
    receiver_family(router)
    recipe = dict(recipe, router=router, training=training_settings(recipe.get("training")))
    multipliers = recipe["replay_multipliers"]
    grid = configured_plan(recipe)
    values = [multipliers[f"{row['sigma']:g}"][str(row["K"])] for row in grid["sources"]]
    if any(value not in (1, 2, 4) or (row["K"] == 64 and value != 1)
           for row, value in zip(grid["sources"], values, strict=True)):
        raise ValueError("Replay requires 1x, 2x or 4x allowances, with 1x for K64")
    q = dict(grid, **recipe, base_dir=str(Path(base_dir).resolve()))
    output.mkdir(parents=True, exist_ok=False)
    io.write(output/"experiment.json", q)
    io.write(output/"registration.json", {"sha256": io.sha(output/"experiment.json")})
    return dict(output=str(output), router=router, sources=len(q["sources"]), fits=len(q["fits"]))


def seeds(q, index, role):
    return np.random.SeedSequence([q["namespace"], index, ROLES.index(role), 216641205]).generate_state(2).tolist()


def trials(q, role):
    return training_settings(q.get("training"))["replay"][dict(train="train_trials", checkpoint="checkpoint_trials",
                        validation="selection_trials", test="test_trials")[role]]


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


def prepare_source(root, q, row, workers, calibration_dir=None, parts=("basis", "initial", "banks")):
    folder = source_folder(root, row["index"])
    folder.mkdir(parents=True, exist_ok=True)
    source, digest = study.selected_base(q["base_dir"], row, quadratic_bandit=True)
    marker = folder/"source.json"
    identity = dict(row, sha256=digest)
    if marker.exists() and io.read(marker) != identity:
        raise ValueError("Selected source changed after memory preparation")
    if not marker.exists():
        io.write(marker, identity)
    donor = sources.quadratic_source(source, row["sigma"])
    if "basis" in parts and not (folder/"basis.json").exists():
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
    if "initial" in parts and not (folder/"initial.json").exists():
        router = q.get("router", "lookup")
        if router == "quadratic":
            init = receiver_initial.coordinates(row["K"], row["sigma"], row["seed"])
        else:
            init = lookup.initial(row["sigma"], row["K"], row["seed"], receiver=True)
        save_arrays(folder, "initial", init, dict(identity=identity, router=router))
    if "banks" in parts:
        for role in ROLES[:-1]:
            make_bank(folder, donor, q, row, role)
    return identity


def make_bank(folder, donor, q, row, role):
    if (folder/f"{role}.json").exists():
        return
    private = seeds(q, row["index"], role)
    fields = (*FIELDS, "worlds") if role == "test" else FIELDS
    histories = sources.bank(trials(q, role), row["sigma"], *private, donor, fields=fields)
    save_arrays(folder, role, histories, dict(seeds=private, split=role))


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
    settings = training_settings(q.get("training"))
    method = row["method"]
    if method == "replay":
        src = source_folder(root, row["source"])
        inputs = [input_arrays(src, role) for role in ("train", "checkpoint")]
        (train, tr), (check, cr) = inputs
        identity.update(bank=tr["sha256"], checkpoint=cr["sha256"])
        multiplier = q["replay_multipliers"][f"{sd:g}"][str(row["K"])]
    else:
        table, table_source = arm_table(root, row)
        identity.update(arm_table=table.hashes(), table_source=table_source)
        multiplier = 1
    folder = io.open_run(folder, identity, resume)
    geometry = {"bins": 16} if family == "L" else {"degree": 2}
    integration = (closed_loop_numerics.integration_version(family) if method == "closed_loop"
                   else "recorded_observations")
    io.write(folder/"resolved.json", dict(
        row=row, router=router, namespace=q["namespace"], task=dict(horizon=30, cost=.01, **geometry),
        optimizer="adam", training=settings, integration=integration, replay_multiplier=multiplier, inputs=identity,
    ))
    if method == "replay":
        recipe = settings["replay"]
        done = training.replay(folder/"state", init, sd, train, check, recipe["epochs"]*multiplier, recipe, row,
                               family=family)
    else:
        recipe = settings["closed_loop"]
        steps = recipe["steps"]
        done = closed_loop_training.run(folder/"state", init, sd, family, table, steps, identity,
                                        standard=steps, learning_rate=recipe["learning_rate"])
    if not done:
        return dict(status="paused", index=row["index"])
    checkpoint = folder/"state"/f"selected_{multiplier}.npz"
    milestone = io.read(folder/"state"/"milestones.json")[str(multiplier)]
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
    if row["method"] == "replay":
        if family == "Q":
            z = closed_loop.load(checkpoint, family)
        else:
            z, sigma = lookup.load(checkpoint)
            if sigma != sd:
                raise ValueError("Receiver checkpoint SD mismatch")
        data, _ = input_arrays(source_folder(root, row["source"]), split)
        n = len(data["arms"])
        parts = [replay.replay_numpy(z, {key: value[start:start+512] for key, value in data.items()}, sd, family)
                 for start in range(0, n, 512)]
        expected = {key: np.concatenate([part[key] for part in parts]) for key in METRICS}
        rng = np.random.SeedSequence([q["namespace"], row["reference"], row["source"], int(split == "test"), 72392])
        sampled = sources.sample_receiver(z, data, np.random.default_rng(rng).random((n, 30, 3)), family)
        checks = {key: stats(sampled[key] - expected[key]) for key in METRICS}
        for check in checks.values():
            check["passed"] = abs(check["mean"]) <= 5*check["SE"] + 1e-4
        certified = all(check["passed"] for check in checks.values())
        scores = {key: stats(expected[key]) for key in METRICS}
    else:
        table, _ = arm_table(root, row)
        z = closed_loop.load(checkpoint, family)
        engine = closed_loop_numerics.Engine(sd, family, table)
        population, receiver, certificate = engine.evaluate(z, folder/"continuous_kernel")
        sampled = closed_loop_evaluation.bank(trials(q, split), receiver, table,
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
                  sampled={key: stats(sampled[key]) for key in METRICS},
                  weights_sha256=selection["sha256"], updates=selection["updates"])
    if split == "test":
        io.save_arrays(folder/"test_trials.npz", **{key: sampled[key] for key in METRICS})
    io.write(folder/f"{split}.json", report)
    return report


def prepare_test(root, q, row):
    for fit_row in q["fits"]:
        if fit_row["source"] == row["index"] and fit_row["method"] == "replay":
            io.input_path(fit_folder(root, fit_row["index"])/"validation.json")
    folder = source_folder(root, row["index"])
    path, digest = study.selected_base(q["base_dir"], row, quadratic_bandit=True)
    if io.read(folder/"source.json")["sha256"] != digest:
        raise ValueError("Test source changed since preparation")
    make_bank(folder, sources.quadratic_source(path, row["sigma"]), q, row, "test")
    return dict(source=row["index"], bank=str(folder/"test.npz"))


def collect(root, q):
    rows, groups = [], {}
    for row in q["fits"]:
        report = io.read(io.input_path(fit_folder(root, row["index"])/"test.json"))
        if report["identity"] != row:
            raise ValueError("Foreign receiver test report")
        summary = dict(row, certified=report["certified"], updates=report["updates"],
                       **{key: report["sampled"][key]["mean"] for key in METRICS})
        rows.append(summary)
        groups.setdefault((row["sigma"], row["donor_K"], row["K"], row["method"]), []).append(summary)
    means, differences = [], []
    for (sigma, donor, receiver, method), values in sorted(groups.items()):
        cell = dict(sigma=sigma, donor_K=donor, K=receiver)
        result = dict(cell, method=method, seed_n=len(values), certified_n=sum(v["certified"] for v in values))
        for metric in METRICS:
            sample = np.array([v[metric] for v in values])
            result[metric] = float(sample.mean())
            result[f"{metric}_seed_SD"] = float(sample.std(ddof=1)) if len(sample)>1 else None
        means.append(result)
        if method == "closed_loop":
            other = {v["seed"]: v for v in groups[sigma, donor, receiver, "replay"]}
            for value in values:
                rv = other[value["seed"]]
                differences.append(dict(cell, seed=value["seed"], certified=value["certified"] and rv["certified"],
                                        **{key: value[key] - rv[key] for key in METRICS}))
    output = root/"results"
    output.mkdir(exist_ok=True)
    for name, table in (("by_seed", rows), ("mean_and_seed_SD", means), ("closed_loop_minus_replay", differences)):
        io.write_csv(output / f"{name}.csv", table)
    return dict(fits=len(rows), certified=sum(row["certified"] for row in rows), results=str(output))
