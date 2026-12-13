"""Fresh five-seed matched memory study, with separate replay and live acquisition."""

import csv
from pathlib import Path

import numpy as np

from memory_only import arm_tables, closed_loop, closed_loop_evaluation, closed_loop_numerics
from memory_only import closed_loop_training, replay, sources, training
from memory_only.config import STAGE_B
from model import frozen, io, lookup, physical, study
from model.diagnostics import stats

SEEDS = (1, 2, 3, 4, 5)
METHODS = ("replay", "closed_loop")
METRICS = ("reward", "N", "J")
ROLES = ("train", "checkpoint", "validation", "test")
FIELDS = ("arms", "signals", "bins", "payoffs")
CLOSED_LOOP_STEPS = 6666


def plan():
    slots = study.source_slots(SEEDS)
    indices = {(row["sigma"], row["K"], row["seed"]): row["index"] for row in slots}
    rows = []
    for donor in slots:
        sigma, seed = donor["sigma"], donor["seed"]
        for K in study.CAPACITIES:
            for method in METHODS:
                rows.append(dict(index=len(rows), sigma=sigma, K=K, seed=seed, donor_K=donor["K"],
                                 source=donor["index"], reference=indices[sigma, K, seed], method=method))
    return dict(sources=slots, fits=rows)


def register(config, base_dir, output, namespace=None):
    recipe = io.read(io.input_path(config))
    multipliers = recipe["replay_multipliers"]
    values = [multipliers[f"{sigma:g}"][str(K)] for sigma in study.SIGMAS for K in study.CAPACITIES]
    if any(m not in (1, 2, 4) for m in values) or any(multipliers[f"{sd:g}"]["64"] != 1 for sd in study.SIGMAS):
        raise ValueError("Replay requires the registered 1x/2x/4x choices and K64 uses 1x")
    q = dict(plan(), **recipe, base_dir=str(Path(base_dir).resolve()))
    if namespace is not None:
        q["namespace"] = namespace
    output.mkdir(parents=True, exist_ok=False)
    io.write(output/"experiment.json", q)
    io.write(output/"registration.json", {"sha256": io.sha(output/"experiment.json")})
    return dict(output=str(output), sources=len(q["sources"]), fits=len(q["fits"]))


def seeds(q, index, role):
    return np.random.SeedSequence([q["namespace"], index, ROLES.index(role), 216641205]).generate_state(2).tolist()


def trials(role):
    return STAGE_B[dict(train="train_trials", checkpoint="checkpoint_trials",
                        validation="selection_trials", test="test_trials")[role]]


def input_arrays(folder, name):
    path = folder/f"{name}.npz"
    receipt = io.read(io.input_path(path.with_suffix(".json")))
    io.verify({str(path): receipt["sha256"]})
    return io.arrays(path), receipt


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


def prepare_source(root, q, row, workers, calibration_dir=None):
    folder = source_folder(root, row["index"])
    folder.mkdir(parents=True, exist_ok=True)
    source, digest = study.selected_base(q["base_dir"], row)
    marker = folder/"source.json"
    identity = dict(row, sha256=digest)
    if marker.exists() and io.read(marker) != identity:
        raise ValueError("Selected source changed after memory preparation")
    if not marker.exists():
        io.write(marker, identity)
    donor = sources.quadratic_source(source, row["sigma"])
    if not (folder/"basis.json").exists():
        if calibration_dir:
            index = next(r["index"] for r in study.source_slots(range(1, 31))
                         if (r["sigma"], r["K"], r["seed"]) == (row["sigma"], row["K"], row["seed"]))
            array = calibration_dir/str(index)/"frozen.npz"
            receipt = io.read(io.input_path(array.with_name("calibration.json")))
            if (receipt["status"], receipt["source_sha256"], receipt["feature_sha256"]) != (
                    "passed", digest, io.sha(array)):
                raise ValueError("Frozen kernel cache does not match the selected donor")
            G = io.arrays(array)["G"]
            certificate = receipt["certificate"]
        else:
            def score(values):
                c = physical.Source(donor.z["parameters"], donor.p, donor.stop,
                                    donor.pi[:, :3].sum(-1), donor.d, donor.tau, donor.sigma, values, {})
                return physical.population(c, physical.stationary_tables(c))
            G, certificate = frozen.integrate(donor.z["parameters"], row["sigma"],
                                              folder/"integration", score, workers)
        save_arrays(folder, "basis", basis(donor, G), dict(identity=identity, kernel=certificate))
    if not (folder/"initial.json").exists():
        init = lookup.initial(row["sigma"], row["K"], row["seed"], receiver=True)
        save_arrays(folder, "initial", init, dict(identity=identity))
    for role in ROLES[:-1]:
        make_bank(folder, donor, q, row, role)
    return identity


def make_bank(folder, donor, q, row, role):
    if (folder/f"{role}.json").exists():
        return
    private = seeds(q, row["index"], role)
    fields = (*FIELDS, "worlds") if role == "test" else FIELDS
    histories = sources.bank(trials(role), row["sigma"], *private, donor, fields=fields)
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
    identity = dict(row=row, initial=receipt["sha256"], recipe=io.sha(root/"experiment.json"))
    sd = row["sigma"]
    if row["method"] == "replay":
        src = source_folder(root, row["source"])
        inputs = [input_arrays(src, role) for role in ("train", "checkpoint")]
        (train, tr), (check, cr) = inputs
        identity.update(bank=tr["sha256"], checkpoint=cr["sha256"])
        multiplier = q["replay_multipliers"][f"{sd:g}"][str(row["K"])]
        folder = io.open_run(folder, identity, resume)
        done = training.replay(folder/"state", init, sd, train, check, STAGE_B["epochs"]*multiplier, STAGE_B, row)
    else:
        table, table_source = arm_table(root, row)
        identity.update(arm_table=table.hashes(), table_source=table_source)
        multiplier = 1
        folder = io.open_run(folder, identity, resume)
        done = closed_loop_training.run(folder/"state", init, sd, "L", table, CLOSED_LOOP_STEPS, identity)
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
    io.verify({str(checkpoint): selection["sha256"]})
    if split == "test":
        audit = io.read(io.input_path(folder/"validation.json"))
        if audit["weights_sha256"] != selection["sha256"]:
            raise ValueError("Test requires a validation report for these selected weights")
    sd = row["sigma"]
    if row["method"] == "replay":
        z, sigma = lookup.load(checkpoint)
        if sigma != sd:
            raise ValueError("Receiver checkpoint SD mismatch")
        data, _ = input_arrays(source_folder(root, row["source"]), split)
        n = len(data["arms"])
        parts = [replay.replay_numpy(z, {key: value[start:start+512] for key, value in data.items()}, sd)
                 for start in range(0, n, 512)]
        expected = {key: np.concatenate([part[key] for part in parts]) for key in METRICS}
        rng = np.random.SeedSequence([q["namespace"], row["reference"], row["source"], int(split == "test"), 72392])
        sampled = sources.sample_receiver(z, data, np.random.default_rng(rng).random((n, 30, 3)))
        checks = {key: stats(sampled[key] - expected[key]) for key in METRICS}
        for check in checks.values():
            check["passed"] = abs(check["mean"]) <= 5*check["SE"] + 1e-4
        certified = all(check["passed"] for check in checks.values())
        scores = {key: stats(expected[key]) for key in METRICS}
    else:
        table, _ = arm_table(root, row)
        z = closed_loop.load(checkpoint, "L")
        engine = closed_loop_numerics.Engine(sd, "L", table)
        population, certificate = engine.certify(z)
        receiver = engine.receiver(z)
        sampled = closed_loop_evaluation.bank(trials(split), receiver, table,
                                              *seeds(q, row["source"], split))
        expected = closed_loop.population(receiver, table, forward=True)
        try:
            checks = closed_loop_evaluation.check(sampled, expected)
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
    path, digest = study.selected_base(q["base_dir"], row)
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
        with (output/f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return dict(fits=len(rows), certified=sum(row["certified"] for row in rows), results=str(output))
