"""Certify frozen Gaussian transitions and materialize stationary belief features."""

import numpy as np
from scipy.integrate import quad_vec

from model import frozen, integration, io, occupancy, quadratic, study
from model.config import ModelConfig
from model.environment import task
from model.initialization import factor
from model.routers import Controller
from sampling_only import features, policy


def load_controller(path):
    c = quadratic.QuadraticController.load(path)
    if c.clip_observations or c.quadrature_order != 128:
        raise ValueError("Use an unclipped quadratic reference trained with GH128")
    return Controller(c.pi, c.parameters, c.tau, "quadratic", c.sigma, q_override=c.q)


def registered_source(row):
    source, _ = study.selected_base(row["base_dir"], row)
    folder = study.slot_path(row["base_dir"], row["sigma"], row["K"], row["seed"])
    run_path, selection_path = folder / "run.json", folder / "selection.json"
    run, selection = io.read(run_path), io.read(selection_path)
    model = ModelConfig(**run["model"])
    if (model.horizon, model.cost, model.clip_observations) != (30, .01, False):
        raise ValueError(f"Reference controller uses a different task at {folder}")
    if (run["recipe_sha256"] != row["recipe_sha256"] or
            [r["allowance"] for r in selection["milestones"]] != [5000, 10000, 20000]):
        raise ValueError(f"Reference controller uses a different base training recipe at {folder}")
    return source, (run_path, selection_path)


def adaptive_kernel(controller, pooled=False):
    first, report = integration.adaptive(controller, eps=1e-10)
    final, tighter = integration.adaptive(controller, eps=1e-11)
    component = float(np.max(np.abs(first - final)))
    if component > 1e-8:
        raise ValueError("Frozen-router adaptive G did not converge")
    result = dict(status="passed", tolerances=[1e-10, 1e-11], max_repeat_component=component,
                  integration=report, tighter_integration=tighter)
    if pooled:
        t = task(controller.sigma)
        repeat = float((.5 * np.abs(first - final).sum(-1)).max())
        scores = [occupancy.evaluate(t, controller.replace(q_override=g)) for g in (first, final)]
        errors = {key: abs(scores[0][key] - scores[1][key]) for key in ("reward", "observations", "J")}
        estimated = max(report["max_estimated_error"], tighter["max_estimated_error"])
        if (max(repeat, estimated) > 1e-8 or max(errors.values()) > 1e-5
                or abs(final.sum(-1) - 1).max() > 1e-10):
            raise ValueError("Independent frozen-router repeat certificate failed")
        result.update(max_repeat_TV=repeat, reference_score_errors=errors, estimated_error=estimated)
    return final, result


def pooled_features(*args):
    """Retain the original failure-triggered VOI grid refinement in the pooled protocol."""
    try:
        return features.features(*args)
    except ValueError as error:
        if str(error) != "VOI adaptive integral did not converge":
            raise
    audit = []

    def refine(function, lo, hi, **options):
        points = np.asarray(options["points"])
        spacing = np.min(np.diff(points))
        results = []
        for factor in (8, 16):
            settings = dict(options, points=np.unique(np.r_[points, np.arange(lo+spacing/factor, hi, spacing/factor)]),
                            epsabs=min(options["epsabs"], 1e-12), epsrel=min(options["epsrel"], 1e-12),
                            full_output=True)
            value, error, info = quad_vec(function, lo, hi, **settings)
            if not info.success or error > 1e-10:
                raise ValueError("Historical VOI refined error gate failed")
            results.append((value, error))
        difference = float(np.max(abs(results[0][0] - results[1][0])))
        if difference > 1e-10:
            raise ValueError("Historical VOI refined grids disagree")
        audit.append(dict(factors=[8, 16], difference=difference, error=max(r[1] for r in results)))
        return results[-1]

    arm, stop, report = features.features(*args, integrate=refine)
    return arm, stop, dict(report, numerical_refinement=audit)


def calibrate(source_path, folder, kernel_path=None, certificate_path=None, *, workers=1):
    controller = load_controller(source_path)
    if kernel_path is None:
        if controller.K < 64:
            G, certificate = adaptive_kernel(controller, pooled=True)
        else:
            t = task(controller.sigma)
            def score(values):
                report = occupancy.evaluate(t, controller.replace(q_override=values))
                return {key: report[key] for key in ("reward", "observations", "J")}
            G, certificate = frozen.integrate(controller.parameters, controller.sigma,
                                              folder/"integration", score, workers)
    else:
        certificate = io.read(certificate_path)
        G = io.arrays(kernel_path)["G"]
        digest = io.sha(kernel_path)
        if "feature_sha256" in certificate:
            bound = certificate["feature_sha256"] == digest and certificate["kernel_digest"] == io.sha_array(G)
            tolerances = certificate["certificate"]["tolerances"]
        else:
            bound = certificate.get("kernel_sha256") == digest
            tolerances = certificate.get("tolerances")
        if not bound or (certificate.get("status"), certificate.get("source_sha256"), tolerances) != (
            "passed", io.sha(source_path), [1e-10, 1e-11]
        ):
            raise ValueError("Certified kernel receipt does not bind this source and both historical tolerances")
        if "feature_sha256" in certificate:
            certificate = certificate["certificate"]
    integration.valid_rows(G)
    if G.shape != controller.q.shape:
        raise ValueError("Certified kernel has a different controller geometry")
    t = task(controller.sigma)
    controller = controller.replace(q_override=G)
    ev = occupancy.evaluate(t, controller)
    worlds, _ = occupancy.population(t)
    B = ev["b_ord"].copy()
    defined = ev["ordinary_defined"]
    B[~defined] = 1 / len(worlds)
    pairs = [pooled_features(b, worlds, t.reward_norm, t.sigma) for b in B]
    data = dict(G=G, B=B, defined=defined, arm=np.asarray([p[0] for p in pairs]),
                stop=np.asarray([p[1] for p in pairs]), d=factor(controller.pi)[2],
                tau=controller.tau, worlds=worlds,
                original_ordinary_mass=ev["ordinary_mass"])
    path = folder / "frozen.npz"
    io.save_arrays(path, **data)
    report = dict(method=policy.METHOD, status="passed", source_sha256=io.sha(source_path), feature_sha256=io.sha(path),
                  kernel_digest=io.sha_array(G), sigma=controller.sigma, K=controller.K,
                  certificate=certificate, features=[p[2] for p in pairs],
                  feature_order=dict(arm=list(features.ARM_FEATURES), stop=list(features.STOP_FEATURES)))
    io.write(folder / "calibration.json", report)
    return report


def registered_asset(item, base):
    if "base_dir" in item:
        source_path, provenance = registered_source(item)
    else:
        source_path = io.input_path(item["source"], base)
        provenance = ()
    cache = io.input_path(item["features"], base)
    receipt = io.input_path(item["calibration_receipt"], base)
    checks = io.read(receipt)
    if checks.get("method") != policy.METHOD:
        raise ValueError("Calibrate for joint sampling and stopping; an earlier certified G can be reused")
    data = io.arrays(cache)
    c = load_controller(source_path)
    if (checks.get("status"), checks.get("source_sha256"), checks.get("feature_sha256"),
            checks.get("kernel_digest")) != ("passed", io.sha(source_path), io.sha(cache),
                                              io.sha_array(data["G"])):
        raise ValueError("Reference checkpoint or features disagree with the calibration receipt")
    if (c.K, c.sigma) != (item["K"], item["sigma"]) or c.q.shape != data["G"].shape:
        raise ValueError("Wrong registered capacity, SD or kernel shape")
    integration.valid_rows(data["G"])
    worlds, _ = occupancy.population(task(c.sigma))
    np.testing.assert_array_equal(data["worlds"], worlds)
    if data["arm"].shape != (c.K, 3, 5) or data["stop"].shape != (c.K, 6):
        raise ValueError("Wrong feature dimensions")
    if not np.isfinite(data["arm"]).all() or not np.isfinite(data["stop"]).all():
        raise ValueError("Nonfinite feature values")
    np.testing.assert_array_equal(data["d"], factor(c.pi)[2])
    np.testing.assert_array_equal(data["tau"], c.tau)
    files = (source_path, cache, receipt, *provenance)
    return c.replace(q_override=data["G"]), data, {str(p): io.sha(p) for p in files}


def bind_assets(rows, registry):
    stack, sources = [], {}
    for row in rows:
        c, data, files = registered_asset(row, registry.parent)
        stack.append((c, data))
        sources.update(files)
    return stack, sources
