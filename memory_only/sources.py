"""Frozen dense FSC acquisition and independent receiver execution."""

from types import SimpleNamespace

import numpy as np
from scipy.special import softmax

from model import environment, io, lookup, physical, quadratic
from model.diagnostics import draw


def exogenous(n, sigma, world_seed, policy_seed):
    world, noise = np.random.SeedSequence(world_seed).spawn(6)[:2]
    action, memory = np.random.SeedSequence(policy_seed).spawn(6)[2:4]
    stop, choice = np.random.SeedSequence([policy_seed, 390713301]).spawn(2)
    return dict(worlds=np.random.default_rng(world).choice(environment.REWARDS, (n, 3)),
                noise=np.random.default_rng(noise).normal(size=(n, 3, 30)),
                action=np.random.default_rng(action).random((n, 31)),
                memory=np.random.default_rng(memory).random((n, 30)),
                source_stop=np.random.default_rng(stop).random((n, 30)),
                source_choice=np.random.default_rng(choice).random((n, 30)), sigma=float(sigma))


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

    def query_selected(state, arms, signal):
        return softmax(np.einsum("bf,bfj->bj", physical.basis(signal), coefficients[state, arms]), -1)

    return SimpleNamespace(K=K, sigma=sigma, pi=pi, p=p, d=d, stop=stop, tau=tau,
                           z=dict(parameters=coefficients), query_selected=query_selected)


def generate(data, source):
    """Continue the donor for 30 steps using its own evolving memory label."""
    worlds, sigma = data["worlds"], data["sigma"]
    if sigma != source.sigma:
        raise ValueError("Source and history SD differ")
    n = len(worlds)
    states = np.zeros(n, int)
    counts = np.zeros((n, 3), int)
    arms = np.empty((n, 30), int)
    signals = np.empty((n, 30))
    ids = np.arange(n)
    for step in range(30):
        arm = draw(source.p[states], data["action"][:, step])
        signal = worlds[ids, arm] + sigma*data["noise"][ids, arm, counts[ids, arm]]
        states = draw(source.query_selected(states, arm, signal), data["memory"][:, step])
        counts[ids, arm] += 1
        arms[:, step] = arm
        signals[:, step] = signal
    return dict(arms=arms, signals=signals, bins=lookup.bins(signals, sigma),
                worlds=worlds, payoffs=worlds/environment.NORMALIZER)


def bank(n, sigma, world_seed, policy_seed, source, chunk=512, fields=None):
    data = exogenous(n, sigma, world_seed, policy_seed)
    parts = []
    for start in range(0, n, chunk):
        result = generate({key: value[start:start+chunk] if isinstance(value, np.ndarray) else value
                           for key, value in data.items()}, source)
        parts.append(result)
    return {key: np.concatenate([part[key] for part in parts]) for key in (fields or parts[0])}


def sample_receiver(z, data, uniforms, family="L"):
    n = len(data["arms"])
    state = np.zeros(n, int)
    alive = np.ones(n, bool)
    R = np.zeros(n)
    N = np.zeros(n, int)
    v = lookup.tables(z)
    for t in range(30):
        ids = np.flatnonzero(alive)
        if not len(ids):
            break
        arms = data["arms"][ids, t]
        if family == "Q":
            probabilities = quadratic.selected_probabilities(z["router"], state[ids], arms, data["signals"][ids, t])
        else:
            probabilities = v["q"][state[ids], arms, data["bins"][ids, t]]
        state[ids] = draw(probabilities, uniforms[ids, t, 0])
        done = ids if t == 29 else ids[uniforms[ids, t, 1] < v["s"][state[ids]]]
        head = v["tau"] if t == 29 else v["d"]
        choice = draw(head[state[done]], uniforms[done, t, 2])
        R[done] = data["payoffs"][done, choice]
        N[done] = t+1
        alive[done] = False
    return dict(reward=R, N=N, J=R-.01*N)
