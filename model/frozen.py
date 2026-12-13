"""Certified adaptive integration for frozen dense quadratic routers."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing
import os
from pathlib import Path

import numpy as np
from scipy.integrate import quad_vec
from scipy.special import ndtr, softmax

from model import io, kronrod
from model.environment import REWARDS
from model.integration import polynomial_points

TOLERANCES = (1e-10, 1e-11)


@lru_cache(maxsize=1024)
def crossings(raw):
    coeff = np.frombuffer(raw, dtype=np.float64).reshape(-1, 3)
    return tuple(polynomial_points(coeff.T, 2))


def row_integral(coeff, reward, sigma, eps):
    raw = np.ascontiguousarray(coeff, dtype=np.float64).tobytes()
    points = [*np.arange(-7.5, 8, .5), *((x-reward)/sigma for x in crossings(raw))]
    merged = []
    for x in sorted(x for x in points if -8 < x < 8):
        if not merged or x-merged[-1] > 1e-11:
            merged.append(x)

    def probability(signal):
        x = signal/4
        return softmax(coeff @ np.array([1., x, x*x-.46875]))

    def integrand(z):
        return probability(reward+sigma*z)*np.exp(-z*z/2)/np.sqrt(2*np.pi)

    result = kronrod.initial_mesh(coeff, reward, sigma, merged, eps)
    if result is None:
        # SciPy counts the initial breakpoint intervals against its limit.
        value, error, info = quad_vec(integrand, -8, 8, epsabs=eps, epsrel=eps, points=merged,
                                      norm="max", limit=len(merged)+1+20000, full_output=True)
        if not info.success or error > max(1e-8, 100*eps):
            raise ValueError(f"Adaptive Gaussian row failed at reward {reward}, SD {sigma}: {info.message}")
    else:
        value, error, _ = result
    value += ndtr(-8)*(probability(reward-8*sigma)+probability(reward+8*sigma))
    if not np.isfinite(value).all() or value.min() < 0 or abs(value.sum()-1) > 1e-10:
        raise ValueError("Adaptive transition probabilities failed mass conservation")
    return value, float(error+2*ndtr(-8))


def integrate_block(rows, sigma, eps):
    values = [row_integral(coeff, reward, sigma, eps) for coeff, reward in rows]
    return np.stack([value for value, _ in values]), max(error for _, error in values)


def integrate(parameters, sigma, folder, score, workers=1):
    """Cache each independent row block at both historical tolerances."""
    if workers < 1 or (workers > 1 and any(os.environ.get(key) != "1" for key in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))):
        raise ValueError("For multiple workers set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1")
    if workers > int(os.environ.get("SLURM_CPUS_PER_TASK", workers)):
        raise ValueError("Integration workers exceed allocated CPUs")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    K = len(parameters)
    coordinates = list(np.ndindex(K, 3, len(REWARDS)))
    identity = dict(coefficients=io.sha_array(parameters), sigma=sigma,
                    method=io.digest_arrays({name: np.frombuffer(Path(path).read_bytes(), np.uint8)
                        for name, path in (("integration", __file__), ("kronrod", kronrod.__file__))}),
                    rows=len(coordinates), block_size=32, tolerances=list(TOLERANCES))
    marker = folder/"identity.json"
    if marker.exists() and io.read(marker) != identity:
        raise ValueError("Adaptive cache belongs to a different router or implementation")
    if not marker.exists():
        io.write(marker, identity)

    def pass_rows(pass_index, eps, pool):
        G = np.empty((K, 3, len(REWARDS), K))
        errors = []
        pending = deque()

        def resolve():
            block, path, receipt, future = pending.popleft()
            values, error = future.result()
            io.save_arrays(path, G=values)
            io.write(receipt, dict(sha256=io.sha(path), error=error))
            G[tuple(np.asarray(block).T)] = values
            errors.append(error)

        for offset in range(0, len(coordinates), 32):
            block = coordinates[offset:offset+32]
            path = folder/f"pass_{pass_index}_{offset}.npz"
            receipt = path.with_suffix(".json")
            if receipt.is_file():
                saved = io.read(receipt)
                io.verify({str(path): saved["sha256"]})
                G[tuple(np.asarray(block).T)] = io.arrays(path)["G"]
                errors.append(saved["error"])
            else:
                rows = [(parameters[m, arm].T.copy(), REWARDS[r]) for m, arm, r in block]
                if pool is None:
                    values, error = integrate_block(rows, sigma, eps)
                    io.save_arrays(path, G=values)
                    io.write(receipt, dict(sha256=io.sha(path), error=error))
                    G[tuple(np.asarray(block).T)] = values
                    errors.append(error)
                else:
                    pending.append((block, path, receipt, pool.submit(integrate_block, rows, sigma, eps)))
                    if len(pending) >= 2*workers:
                        resolve()
        while pending:
            resolve()
        return G, max(errors)

    if workers == 1:
        results = [pass_rows(i, eps, None) for i, eps in enumerate(TOLERANCES)]
    else:
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = [pass_rows(i, eps, pool) for i, eps in enumerate(TOLERANCES)]
    first, final = [values for values, _ in results]
    tv = float((.5*np.abs(first-final).sum(-1)).max())
    scores = [score(values) for values in (first, final)]
    differences = {key: abs(float(scores[0][key])-float(scores[1][key])) for key in scores[0]}
    estimated = max(error for _, error in results)
    if max(tv, estimated) > 1e-8 or max(differences.values()) > 1e-5:
        raise ValueError("Frozen router did not pass the two-tolerance R/N/J check")
    return final, dict(status="passed", tolerances=list(TOLERANCES), max_repeat_TV=tv,
                       estimated_error=estimated, reference_score_errors=differences)
