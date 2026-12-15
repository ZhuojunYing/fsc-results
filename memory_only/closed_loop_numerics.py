"""Certify the receiving router and the realized conditional sampling tables."""

from functools import lru_cache

import jax
import numpy as np
from scipy.integrate import quad
from scipy.special import softmax

from memory_only import closed_loop
from memory_only.closed_loop_training import METRICS, scores
from model import frozen, physical
from model.integration import valid_rows
from model.lookup import geometry


@lru_cache(maxsize=2)
def independent_bin_mass(sigma):
    cuts = np.r_[-np.inf, geometry(sigma)[0], np.inf]
    mass = np.empty((len(physical.REWARDS), len(cuts) - 1))
    for index, reward in enumerate(physical.REWARDS):
        def density(signal):
            return np.exp(-.5 * ((signal - reward) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))

        for b, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:], strict=True)):
            first, error = quad(density, lo, hi, epsabs=1e-12, epsrel=1e-12)
            tight, tight_error = quad(density, lo, hi, epsabs=1e-13, epsrel=1e-13)
            if max(abs(first - tight), error, tight_error) > 1e-10:
                raise ValueError("Independent Gaussian bin integration failed")
            mass[index, b] = tight
    np.testing.assert_allclose(mass.sum(-1), 1., atol=1e-11, rtol=0)
    return mass


def certify(z, sigma, family, kernels, trained, cache, workers):
    valid_rows(trained["G"])
    if family == "Q":
        def score(G):
            return dict(zip(METRICS, map(float, kernels["score_kernel"](z, G)), strict=True))

        G, receipt = frozen.integrate(z["router"], sigma, cache, score, workers)
        tables = jax.device_get(kernels["continuous"](z, G))
        certificate = dict(method="adaptive_gaussian", **receipt,
                           GH128_minus_continuous={m: scores(trained)[m] - scores(tables)[m] for m in METRICS})
    else:
        G = np.einsum("rb,mibn->mirn", independent_bin_mass(sigma), softmax(z["router"], axis=-1))
        reference = kernels["score_kernel"](z, G)
        tv = float((.5 * abs(G - trained["G"]).sum(axis=-1)).max())
        errors = abs(np.asarray(reference) - trained["scores"])
        if tv > 1e-5 or errors.max() > 1e-5:
            raise ValueError("Independent Gaussian lookup integration disagrees with the forward objective")
        tables = trained
        certificate = dict(method="analytic_gaussian_bins", max_row_TV=tv,
                           population_errors=dict(zip(METRICS, map(float, errors), strict=True)))
    valid_rows(tables["G"])
    receiver = closed_loop.make(z, sigma, family, tables["G"])
    arms = closed_loop.Sampling(tables["sampling"], tables["first"])
    forward = closed_loop.population(receiver, arms, forward=True)
    backward = closed_loop.population(receiver, arms)
    for result in (forward, backward):
        np.testing.assert_allclose([result[m] for m in METRICS], tables["scores"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(forward["termination"], tables["termination"], atol=1e-10, rtol=0)
    forward["termination"] = forward["termination"].tolist()
    return receiver, arms, tables, forward, certificate
