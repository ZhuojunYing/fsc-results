"""Read frozen quadratic FSC parameters for sampling table construction."""

from types import SimpleNamespace

import numpy as np
from scipy.special import softmax

from model import io


def quadratic_source(path, sigma):
    values = io.arrays(path)
    if (str(values["schema"]), float(values["sigma"]), bool(values["clip_observations"])) != (
            "quadratic_gaussian_bandit3_v1", sigma, False):
        raise ValueError("Use an unclipped quadratic source fit at the registered SD")
    pi, coefficients, tau = (values[key] for key in ("pi", "parameters", "tau"))
    K = len(pi)
    if pi.shape != (K, 6) or coefficients.shape != (K, 3, 3, K) or tau.shape != (K, 3):
        raise ValueError("Invalid quadratic source shapes")
    for a in (pi, tau):
        if not np.isfinite(a).all() or a.min() < 0 or abs(a.sum(-1)-1).max() > 1e-10:
            raise ValueError("Invalid source probability row")
    if not np.isfinite(coefficients).all():
        raise ValueError("Nonfinite source router coefficients")
    mass = pi[:, :3].sum(-1)
    logits = next((values[key] for key in ("pi_logits", "z_pi", "logits_pi")
                   if key in values and values[key].shape == pi.shape), None)
    if logits is not None:
        np.testing.assert_allclose(softmax(logits, -1), pi, atol=1e-12, rtol=0)
        p = softmax(logits[:, :3], -1)
    else:
        if np.any(mass <= 0):
            raise ValueError("Forced continuation is undefined for a source with zero sampling mass and no saved logits")
        with np.errstate(divide="ignore"):
            p = softmax(np.log(pi[:, :3]), -1)
    stop = pi[:, 3:].sum(-1)
    d = np.divide(pi[:, 3:], stop[:, None], out=np.full((K, 3), 1/3), where=stop[:, None] > 0)
    for a in (pi, coefficients, tau, p, stop, d):
        a.setflags(write=False)

    return SimpleNamespace(K=K, sigma=sigma, pi=pi, p=p, d=d, stop=stop, tau=tau,
                           z=dict(parameters=coefficients))
