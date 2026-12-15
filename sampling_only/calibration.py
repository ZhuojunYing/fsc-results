"""Decode stationary and time-conditioned beliefs under the original FSC."""

import numpy as np

from model import frozen, integration, io, occupancy, quadratic, study
from model.environment import task
from model.initialization import factor
from model.routers import Controller, load_calibration
from sampling_only.design import BASE_MILESTONES
from sampling_only.policy import analytical_choice


def beliefs(controller):
    env = task(controller.sigma)
    occupied = occupancy.evaluate(env, controller)
    uniform = 1. / occupied["b_ord"].shape[-1]
    pooled = np.where(occupied["ordinary_defined"][:, None], occupied["b_ord"], uniform)
    supported = occupied["stage_defined"][1:env.T]
    timed = np.where(supported[..., None], occupied["b_stage"][1:env.T], uniform)
    return pooled, timed


def load_controller(path):
    controller = quadratic.QuadraticController.load(path)
    if controller.clip_observations or controller.quadrature_order != 128:
        raise ValueError("Use an unclipped quadratic reference trained with GH128")
    if controller.sigma not in study.SIGMAS:
        raise ValueError("Reference noise level is outside the study")
    return Controller(controller.pi, controller.parameters, controller.tau, "quadratic", controller.sigma,
                      q_override=controller.q)


def registered_source(row):
    return study.selected_base(row["base_dir"], row, recipe_sha256=row["recipe_sha256"],
                               milestones=BASE_MILESTONES)


def adaptive_kernel(controller, workers, folder):
    env = task(controller.sigma)

    def score(kernel):
        result = occupancy.evaluate(env, controller.replace(q_override=kernel))
        return {key: result[key] for key in ("reward", "observations", "J")}

    if controller.K >= 64:
        return frozen.integrate(controller.parameters, controller.sigma, folder, score, workers)

    tolerance, tighter_tolerance = frozen.TOLERANCES
    first, first_report = integration.adaptive(controller, eps=tolerance)
    final, final_report = integration.adaptive(controller, eps=tighter_tolerance)
    component = float(np.max(np.abs(first - final)))
    if component > 1e-8:
        raise ValueError("Frozen-router adaptive G did not converge")
    repeat = float((.5 * np.abs(first - final).sum(-1)).max())
    scores = [score(kernel) for kernel in (first, final)]
    errors = {key: abs(scores[0][key] - scores[1][key]) for key in scores[0]}
    estimated = max(first_report["max_estimated_error"], final_report["max_estimated_error"])
    if (max(repeat, estimated) > 1e-8 or max(errors.values()) > 1e-5
            or np.max(np.abs(final.sum(-1) - 1.)) > 1e-10):
        raise ValueError("Independent frozen-router repeat certificate failed")
    return final, dict(status="passed", tolerances=list(frozen.TOLERANCES),
                       max_repeat_component=component, max_repeat_TV=repeat, reference_score_errors=errors,
                       estimated_error=estimated, integration=first_report, tighter_integration=final_report)


def calibrate(source_path, folder, *, workers=1, kernel_path=None, certificate_path=None):
    controller = load_controller(source_path)
    source_digest = io.sha(source_path)
    if kernel_path is None:
        kernel, certificate = adaptive_kernel(controller, workers, folder / "integration")
    else:
        data, receipt = load_calibration(kernel_path, certificate_path, source_digest)
        kernel, certificate = data["G"], receipt["certificate"]
    integration.valid_rows(kernel)
    if kernel.shape != controller.q.shape:
        raise ValueError("Certified kernel has a different controller geometry")

    original = controller.replace(q_override=kernel)
    belief, belief_time = beliefs(original)
    path = folder / "calibration.npz"
    io.save_arrays(path, G=kernel, belief=belief, belief_time=belief_time,
                   d=factor(original.pi)[2], tau=original.tau)
    report = dict(status="passed", source_sha256=source_digest, calibration_sha256=io.sha(path),
                  kernel_digest=io.sha_array(kernel), sigma=original.sigma, K=original.K, certificate=certificate)
    io.write(path.with_suffix(".json"), report)
    return report


def registered_asset(row):
    source, digest = registered_source(row)
    cache = io.input_path(row["calibration"])
    receipt = io.input_path(cache.with_suffix(".json"))
    data, metadata = load_calibration(cache, receipt, digest)
    controller = load_controller(source)
    expected = (row["K"], row["sigma"])
    if (controller.K, controller.sigma) != expected or (metadata["K"], metadata["sigma"]) != expected:
        raise ValueError("Wrong registered source capacity or noise level")
    if data["G"].shape != controller.q.shape:
        raise ValueError("Wrong calibrated kernel dimensions")
    integration.valid_rows(data["G"])
    if not np.array_equal(data["d"], factor(controller.pi)[2]) or not np.array_equal(data["tau"], controller.tau):
        raise ValueError("Calibrated choice policies differ from the selected source")
    controller = controller.replace(q_override=data["G"])
    if "belief_time" not in data:
        # Reuse older certified transition kernels to reconstruct the time decoder.
        pooled, data["belief_time"] = beliefs(controller)
        np.testing.assert_allclose(data["belief"], pooled, atol=1e-12, rtol=1e-12)
    env = task(controller.sigma)
    shapes = {"belief": (controller.K, 512), "belief_time": (env.T - 1, controller.K, 512)}
    for key, shape in shapes.items():
        belief = data[key]
        if (belief.shape != shape or belief.dtype != np.float64 or not np.isfinite(belief).all()
                or np.any(belief < 0.) or np.any(np.abs(belief.sum(-1) - 1.) > 1e-12)):
            raise ValueError(f"Expected normalized {key} over all 512 worlds with shape {shape}")
    data["choice"] = analytical_choice(env, data["belief"])
    base = study.slot_path(row["base_dir"], row["sigma"], row["K"], row["seed"])
    files = {str(path): io.sha(path) for path in (receipt, base / "run.json", base / "selection.json")}
    files.update({str(source): digest, str(cache): metadata["calibration_sha256"]})
    return controller, data, files
