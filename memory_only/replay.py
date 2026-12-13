"""Marginalize the receiver state, stopping, and choice along recorded histories."""

from functools import lru_cache

import numpy as np
from scipy.special import softmax

from model.environment import COST, T
from model.lookup import bins, tables
from model.reward_router import basis


def replay_numpy(z, data, sigma, family="L"):
    arms, observations, payoffs = replay_data(data, slice(None), sigma, family)
    n, K = len(arms), len(z["stop"])
    heads = tables(z)
    mass = np.zeros((n, K))
    mass[:, 0] = 1
    terminal = np.zeros((n, T))
    survival = np.zeros_like(terminal)
    reward = np.zeros(n)
    for t in range(T):
        if family == "Q":
            features = basis(observations[:, t], 2, clamp=False)
            logits = np.einsum("bf,mbfj->bmj", features, z["router"][:, arms[:, t]])
            transition = softmax(logits, axis=-1)
        else:
            transition = heads["q"][:, arms[:, t], observations[:, t]].transpose(1, 0, 2)
        mass = np.einsum("nm,nmk->nk", mass, transition)
        survival[:, t] = mass.sum(-1)
        hazard = np.ones(K) if t == T - 1 else heads["s"]
        chosen = mass * hazard
        terminal[:, t] = chosen.sum(-1)
        reward += np.sum((chosen @ (heads["tau"] if t == T - 1 else heads["d"])) * payoffs, -1)
        mass *= 1 - hazard
    N = terminal @ np.arange(1, T + 1)
    np.testing.assert_allclose(terminal.sum(-1), 1, atol=1e-11, rtol=0)
    np.testing.assert_allclose(N, survival.sum(-1), atol=1e-10, rtol=0)
    return dict(reward=reward, N=N, J=reward - COST*N, terminal=terminal, survival=survival)


@lru_cache(maxsize=10)
def replay_kernels(K, family="L"):
    import jax
    import jax.numpy as jnp

    if not jax.config.read("jax_enable_x64"):
        raise ValueError("Float64 required")

    def outcome(z, data):
        arms, observations, payoffs = data
        routing = z["router"] if family == "Q" else jax.nn.softmax(z["router"], -1)
        stop = jax.nn.sigmoid(z["stop"])
        choice, deadline = (jax.nn.softmax(z[key], -1) for key in ("d", "tau"))
        mass = jnp.zeros((len(arms), K)).at[:, 0].set(1.)

        def step(carry, item):
            mass, reward, N = carry
            t, arm, observation = item
            if family == "Q":
                features = basis(observation, 2, clamp=False, xp=jnp)
                logits = jnp.einsum("bf,mbfj->bmj", features, routing[:, arm])
                transition = jax.nn.softmax(logits, -1)
            else:
                transition = routing[:, arm, observation].transpose(1, 0, 2)
            mass = jnp.einsum("nm,nmk->nk", mass, transition)
            N += mass.sum(-1)
            hazard = jnp.where(t == T - 1, jnp.ones_like(stop), stop)
            head = jnp.where(t == T - 1, deadline, choice)
            reward += jnp.sum(((mass * hazard) @ head) * payoffs, -1)
            return (mass * (1 - hazard), reward, N), None

        initial = (mass, jnp.zeros(len(arms)), jnp.zeros(len(arms)))
        (_, reward, N), _ = jax.lax.scan(jax.checkpoint(step), initial,
                                        (jnp.arange(T), arms.T, observations.T))
        return reward, N, reward - COST*N

    def loss(z, data, weights):
        return -jnp.sum(outcome(z, data)[2] * weights) / weights.sum()

    return jax.jit(outcome), jax.jit(jax.value_and_grad(loss))


def replay_data(data, indices, sigma, family="L"):
    if family == "Q":
        observations = data["signals"]
    else:
        observations = data["bins"] if "bins" in data else bins(data["signals"], sigma)
    return tuple(np.asarray(values)[indices] for values in (data["arms"], observations, data["payoffs"]))


def replay_predict(z, data, sigma, batch=256, family="L"):
    predict, _ = replay_kernels(len(z["stop"]), family)
    parts = []
    for start in range(0, len(data["arms"]), batch):
        take = min(batch, len(data["arms"]) - start)
        indices = np.minimum(np.arange(start, start + batch), len(data["arms"]) - 1)
        result = predict(z, replay_data(data, indices, sigma, family))
        parts.append(np.stack([np.asarray(v)[:take] for v in result], -1))
    return np.concatenate(parts)
