"""Population DP and equally weighted gradients across training controllers."""

import numpy as np

from model import evaluation, grouped
from model.environment import worlds
from sampling_only import policy


def functions(t):
    import jax
    import jax.numpy as jnp

    if not jax.config.read("jax_enable_x64"):
        raise ValueError("Float64 required")
    population = worlds()
    obs = t.observations(population)
    pay = jnp.asarray(t.payoffs(population))
    ids, mask = grouped.groups(obs)
    if not np.all(mask):
        raise ValueError("The full population must have equal world counts per arm and reward")
    inverse = jnp.asarray(np.argsort(ids.reshape(3, len(population)), axis=1))
    ids = jnp.asarray(ids)

    def world_order(values):
        # Restore world order after batched products over the arm and reward groups.
        return jnp.take_along_axis(values.reshape(3, len(population), -1), inverse[..., None], axis=1)

    def loss(z, G, belief, belief_time, choice):
        ordinary, first = policy.actions(z, belief, belief_time, choice, jnp)
        router = G.transpose(1, 2, 0, 3)

        def step(value, actions):
            sample = actions[:, :3]
            by_arm = world_order(jnp.einsum("arwn,armn->arwm", value[ids], router))
            continuation = jnp.einsum("awm,ma->wm", by_arm, sample)
            immediate = pay @ actions[:, 3:].T - t.opportunity * sample.sum(-1)
            return immediate + continuation, None

        value, _ = jax.lax.scan(jax.checkpoint(step), pay @ choice.T, ordinary, reverse=True)
        arrival = sum(first[arm] * G[0, arm, obs[:, arm], :] for arm in range(3))
        return t.opportunity - jnp.mean(jnp.sum(arrival * value, axis=-1))

    def flow(z, G, belief, belief_time, choice):
        ordinary, first = policy.actions(z, belief, belief_time, choice, jnp)
        router = G.transpose(1, 2, 0, 3)
        arrival = sum(first[arm] * G[0, arm, obs[:, arm], :] for arm in range(3))

        def step(carry, actions):
            mass, reward, count = carry
            sampling = actions[:, :3].T
            weighted = mass[ids] * sampling[:, None, None, :]
            next_mass = world_order(jnp.einsum("arwm,armn->arwn", weighted, router)).sum(0)
            reward += jnp.sum((mass @ actions[:, 3:]) * pay, axis=-1)
            count += mass @ sampling.sum(0)
            return (next_mass, reward, count), None

        initial = (arrival, jnp.zeros(len(population)), jnp.ones(len(population)))
        (mass, reward, count), _ = jax.lax.scan(step, initial, ordinary)
        reward += jnp.sum((mass @ choice) * pay, axis=-1)
        return jnp.stack((reward.mean(), count.mean(), (reward - t.opportunity * count).mean()))

    return dict(vg=jax.jit(jax.value_and_grad(loss)), flow=jax.jit(flow))


def inputs(controller, calibration):
    return controller.q, calibration["belief"], calibration["belief_time"], calibration["choice"]


class Pool:
    """Stream one controller at a time through shared kernels of the same K."""

    def __init__(self, t, items):
        if not items:
            raise ValueError("Empty training pool")
        self.t = t
        self.items = items
        import jax

        self.kernels = functions(t)
        self.inputs = [jax.device_put(inputs(controller, calibration)) for controller, calibration in items]

    def vg(self, weights):
        value = 0.
        gradient = {name: np.zeros_like(weight) for name, weight in weights.items()}
        for inputs_for_controller in self.inputs:
            loss, derivatives = self.kernels["vg"](weights, *inputs_for_controller)
            value += float(loss)
            for name in gradient:
                gradient[name] += np.asarray(derivatives[name])
        count = len(self.inputs)
        return value / count, {name: derivative / count for name, derivative in gradient.items()}

    def flow(self, weights):
        rows = np.asarray([np.asarray(self.kernels["flow"](weights, *args)) for args in self.inputs])
        if not np.isfinite(rows).all() or np.max(np.abs(rows[:, 2] - rows[:, 0]
                                                       + self.t.opportunity * rows[:, 1])) > 1e-10:
            raise ValueError("Invalid pooled reward, observation count, or utility")
        return rows

    def value(self, weights):
        return float(self.flow(weights).mean(0)[2])

    def independent_value(self, weights):
        from sampling_only.transfer import action_tables

        scores = []
        for controller, calibration in self.items:
            candidate, ordinary, first = action_tables(controller, calibration, weights)
            flow = evaluation.forward(self.t, candidate, worlds(), first=first, ordinary=ordinary)
            scores.append(float(flow["utility"].mean()))
        return float(np.mean(scores))
