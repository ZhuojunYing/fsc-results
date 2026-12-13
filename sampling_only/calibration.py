"""Certify frozen Gaussian transitions and materialize stationary belief features."""

import hashlib

import numpy as np
from scipy.integrate import quad_vec

from model.initialization import factor

from model import integration, io, occupancy, physical
from model.environment import task
from model.routers import Controller
from sampling_only import features


def load_controller(path):
    source = physical.load(path)
    if source.metadata.get("original", {}).get("clip"):
        raise ValueError("Use the original unclipped reference controller")
    raw = io.arrays(path)
    pi = raw.get("pi")
    if pi is None:
        pi = np.c_[source.cont[:, None] * source.p, source.s[:, None] * source.d]
    return Controller(pi, source.router, source.tau, "quadratic", source.sigma, q_override=source.G)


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


def calibrate(source_path, folder, kernel_path=None, certificate_path=None, *, pooled=False):
    controller = load_controller(source_path)
    if kernel_path is None:
        G, certificate = adaptive_kernel(controller, pooled)
    else:
        certificate = io.read(certificate_path)
        if (certificate.get("status"), certificate.get("source_sha256"), certificate.get("kernel_sha256"),
                certificate.get("tolerances")) != ("passed", io.sha(source_path), io.sha(kernel_path), [1e-10, 1e-11]):
            raise ValueError("Certified kernel receipt does not bind this source and both historical tolerances")
        G = io.arrays(kernel_path)["G"]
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
    calculate = pooled_features if pooled else features.features
    pairs = [calculate(b, worlds, t.reward_norm, t.sigma) for b in B]
    data = dict(G=G, B=B, defined=defined, arm=np.asarray([p[0] for p in pairs]),
                stop=np.asarray([p[1] for p in pairs]), worlds=worlds,
                original_ordinary_mass=ev["ordinary_mass"])
    path = folder / "frozen.npz"
    io.save_arrays(path, **data)
    report = dict(status="passed", source_sha256=io.sha(source_path), feature_sha256=io.sha(path),
                  kernel_digest=io.sha_array(G), sigma=controller.sigma, K=controller.K,
                  certificate=certificate, features=[p[2] for p in pairs])
    io.write(folder / "calibration.json", report)
    return report


def registered_asset(item, base):
    source_path = io.input_path(item["source"], base)
    cache = io.input_path(item["features"], base)
    receipt = io.input_path(item["calibration_receipt"], base)
    checks = io.read(receipt)
    data = io.arrays(cache)
    c = load_controller(source_path)
    if "router_receipt" in item:
        router_receipt = io.input_path(item["router_receipt"], base)
        router = io.read(router_receipt)
        if (router["identity"]["index"] != item["index"] or checks["source"] != item["index"]
                or not checks["stationary"] or router["GH128_actor_kernel"] is not False
                or router["G_array_sha256"] != hashlib.sha256(data["G"].tobytes()).hexdigest()):
            raise ValueError("Original pooled router and feature receipts disagree")
        q = io.arrays(source_path)
        physical_hash = hashlib.sha256(b"".join(q[key].tobytes() for key in ("pi", "parameters", "tau"))).hexdigest()
        if physical_hash != router["source_physical_sha256"]:
            raise ValueError("The archived pooled router belongs to a different physical checkpoint")
        for name, digest in checks["hashes"].items():
            if hashlib.sha256(data[name].tobytes()).hexdigest() != digest:
                raise ValueError(f"Original pooled feature array changed: {name}")
        checks = dict(status="passed", source_sha256=io.sha(source_path),
                      feature_sha256=io.sha(cache), kernel_digest=io.sha_array(data["G"]))
        files = (source_path, cache, receipt, router_receipt)
    else:
        files = (source_path, cache, receipt)
    if checks.get("status") != "passed":
        raise ValueError("Frozen data require a passing calibration receipt")
    if "frozen_hashes" in checks:
        archived = dict(router=c.parameters, d=factor(c.pi)[2], tau=c.tau, G=data["G"],
                        B=data["B"], arm_features=data["arm"], stop_features=data["stop"])
        frozen = checks["frozen_hashes"]
        if any(hashlib.sha256(v.tobytes()).hexdigest() != frozen[key] for key, v in archived.items()):
            raise ValueError("Historical calibration array hashes differ")
        for key, eps in (("integration", 1e-10), ("tighter_integration", 1e-11)):
            if checks[key]["eps"] != eps or not 0 <= checks[key]["max_estimated_error"] <= 1e-8:
                raise ValueError("Historical calibration tolerance or error bound differs")
        if any(checks["identity"].get(key, item[key]) != item[key] for key in ("K", "sigma", "seed")):
            raise ValueError("Historical calibration seed identity differs")
    elif (io.sha(source_path), io.sha(cache), io.sha_array(data["G"])) != (
            checks["source_sha256"], checks["feature_sha256"], checks["kernel_digest"]):
        raise ValueError("Reference checkpoint or features disagree with the calibration receipt")
    if (c.K, c.sigma) != (item["K"], item["sigma"]) or c.q.shape != data["G"].shape:
        raise ValueError("Wrong registered capacity, SD or kernel shape")
    integration.valid_rows(data["G"])
    worlds, _ = occupancy.population(task(c.sigma))
    np.testing.assert_array_equal(data["worlds"], worlds)
    if data["arm"].shape != (c.K, 3, 5) or data["stop"].shape != (c.K, 6):
        raise ValueError("Wrong historical feature dimensions")
    if not np.isfinite(data["arm"]).all() or not np.isfinite(data["stop"]).all():
        raise ValueError("Nonfinite historical feature values")
    return c.replace(q_override=data["G"]), data, {str(p): io.sha(p) for p in files}
