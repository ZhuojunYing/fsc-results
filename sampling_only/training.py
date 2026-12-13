"""Population DP and equally weighted gradients across training controllers."""

from types import SimpleNamespace

import numpy as np

from model import evaluation, grouped
from model.environment import worlds
from sampling_only import policy


def grouped_functions(t, population):
    import jax
    import jax.numpy as jnp

    obs = t.observations(population)
    ids, mask = grouped.groups(obs)
    pay = jnp.asarray(t.payoffs(population))
    weights = jnp.ones(len(population))

    def loss(z, G, belief, choice, tau):
        pi, first = policy.actions(z, belief, choice, jnp)
        return grouped.objective(pi, G, tau, pay, jnp.asarray(obs), jnp.asarray(ids), jnp.asarray(mask),
                                 t.opportunity, t.T, weights, jnp, first=first)

    def flow(z, G, belief, choice, tau):
        pi, first = policy.actions(z, belief, choice)
        controller = SimpleNamespace(K=len(pi), pi=pi, q=G, tau=tau)
        result = grouped.forward(t, controller, first, population)["population"]
        return np.array([result["reward"], result["observations"], result["J"]])

    return dict(vg=jax.jit(jax.value_and_grad(loss)), flow=flow)


def functions(t, K):
    import jax
    import jax.numpy as jnp

    if not jax.config.read("jax_enable_x64"):
        raise ValueError("Float64 required")
    population = worlds()
    if K == 64:
        return grouped_functions(t, population)

    obs = t.observations(population)
    pay = jnp.asarray(t.payoffs(population))

    def tables(z, G, belief, choice):
        p, stopping, continuation = policy.probabilities(z, belief, jnp)
        pi = jnp.concatenate((continuation[:, None] * p, stopping[:, None] * choice), axis=-1)
        # Kernel axes are world, arm, current label, next label.
        kernels = jnp.stack([G[:, arm, obs[:, arm], :].transpose(1, 0, 2) for arm in range(3)], 1)
        transition = jnp.einsum("mi,wimn->wmn", pi[:, :3], kernels)
        first = jnp.einsum("i,win->wn", p[0], kernels[:, :, 0, :])
        return pi, transition, first, continuation

    def loss(z, G, belief, choice, tau):
        pi, transition, first, continuation = tables(z, G, belief, choice)
        immediate = pay @ pi[:, 3:].T - t.opportunity * continuation[None, :]

        def step(value, _):
            return immediate + jnp.einsum("wmn,wn->wm", transition, value), None

        value, _ = jax.lax.scan(step, pay @ tau.T, None, length=t.T - 1)
        return -jnp.mean(-t.opportunity + jnp.sum(first * value, axis=-1))

    def flow(z, G, belief, choice, tau):
        pi, transition, rho, _ = tables(z, G, belief, choice)

        def step(carry, _):
            mass, reward, observations = carry
            reward += jnp.sum((mass @ pi[:, 3:]) * pay, -1)
            observations += mass @ pi[:, :3].sum(-1)
            mass = jnp.einsum("wm,wmn->wn", mass, transition)
            return (mass, reward, observations), None

        initial = (rho, jnp.zeros(len(population)), jnp.ones(len(population)))
        (rho, reward, observations), _ = jax.lax.scan(step, initial, None, length=t.T - 1)
        reward += jnp.sum((rho @ tau) * pay, -1)
        return jnp.stack((jnp.mean(reward), jnp.mean(observations), jnp.mean(reward - t.opportunity * observations)))

    return dict(vg=jax.jit(jax.value_and_grad(loss)), flow=jax.jit(flow))


def inputs(controller, calibration):
    return controller.q, calibration["belief"], calibration["d"], calibration["tau"]


class Pool:
    """Stream one controller at a time through shared kernels of the same K."""

    def __init__(self, t, items):
        if not items:
            raise ValueError("Empty training pool")
        self.t = t
        self.items = items
        self.kernels = {}
        self.inputs = []
        for controller, calibration in items:
            K = controller.K
            if K not in self.kernels:
                self.kernels[K] = functions(t, K)
            self.inputs.append((K, inputs(controller, calibration)))

    def vg(self, weights):
        value = 0.
        gradient = {name: np.zeros_like(weight) for name, weight in weights.items()}
        for K, inputs_for_controller in self.inputs:
            loss, derivatives = self.kernels[K]["vg"](weights, *inputs_for_controller)
            value += float(loss)
            for name in gradient:
                gradient[name] += np.asarray(derivatives[name])
        count = len(self.inputs)
        return value / count, {name: derivative / count for name, derivative in gradient.items()}

    def flow(self, weights):
        rows = np.asarray([np.asarray(self.kernels[K]["flow"](weights, *args)) for K, args in self.inputs])
        if not np.isfinite(rows).all() or np.max(np.abs(rows[:, 2] - rows[:, 0]
                                                       + self.t.opportunity * rows[:, 1])) > 1e-10:
            raise ValueError("Invalid pooled reward, observation count, or utility")
        return rows

    def value(self, weights):
        return float(self.flow(weights).mean(0)[2])

    def independent_value(self, weights):
        from sampling_only.transfer import materialize

        scores = []
        for controller, calibration in self.items:
            candidate, first = materialize(controller, calibration, weights)
            flow = evaluation.forward(self.t, candidate, worlds(), first=first)
            scores.append(float(flow["utility"].mean()))
        return float(np.mean(scores))
