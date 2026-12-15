"""Differentiate the receiving controller's joint world–memory occupancy."""

import numpy as np

from model import physical, quadratic
from model.lookup import geometry
from sampling_only.policy import probabilities

METHOD = "dynamic_belief_frozen_sampling_v1"
PRIOR = np.full(len(physical.WORLDS), 1 / len(physical.WORLDS))


def kernels(sigma, family, weights, first):
    import jax
    import jax.numpy as jnp

    groups = np.argsort(physical.OBS.T, axis=1, kind="stable").reshape(3, 8, -1)
    inverse = np.argsort(groups.reshape(3, -1), axis=1)[..., None]
    first = jnp.asarray(first)
    pay = jnp.asarray(physical.PAY)
    masses = geometry(sigma)[1] if family == "L" else None

    @jax.custom_jvp
    def beliefs(joint):
        mass = joint.sum(axis=0)[:, None]
        denominator = jnp.where(mass > 0, mass, 1.)
        return jnp.where(mass > 0, joint.T / denominator, PRIOR)

    @beliefs.defjvp
    def belief_derivative(primals, tangents):
        (joint,), (change,) = primals, tangents
        belief = beliefs(joint)
        mass = joint.sum(axis=0)[:, None]
        denominator = jnp.where(mass > 0, mass, 1.)
        # Center the derivative before dividing by the mass of a rare label.
        centered = change.T - belief * change.sum(axis=0)[:, None]
        return belief, jnp.where(mass > 0, centered / denominator, 0.)

    def integrate(router):
        if family == "L":
            return jnp.einsum("rb,mibn->mirn", masses, jax.nn.softmax(router, axis=-1))

        def memory_row(coefficients):
            return quadratic.integrated_routing(coefficients[None], sigma, order=128, xp=jnp)[0]

        return jax.lax.map(jax.checkpoint(memory_row), router)

    def forward(z, G, materialize):
        # Group 512 worlds by the eight latent rewards of each arm for routing.
        kernel = G.transpose(1, 2, 0, 3)
        first_kernel = kernel[np.arange(3)[:, None], physical.OBS.T, 0]
        joint = jnp.einsum("i,iwn,w->wn", first, first_kernel, PRIOR)
        s = jax.nn.sigmoid(z["stop"])
        cont = jax.nn.sigmoid(-z["stop"])
        d = jax.nn.softmax(z["d"], axis=-1)
        tau = jax.nn.softmax(z["tau"], axis=-1)
        ordinary_reward = pay @ d.T

        def step(occupancy, _):
            belief = beliefs(occupancy)
            arms = probabilities(weights, belief, xp=jnp)[0]
            stopped = occupancy * s
            continuing = occupancy * cont
            weighted = continuing[groups] * arms.T[:, None, None, :]
            arrivals = jnp.einsum("irwm,irmn->irwn", weighted, kernel)
            following = jnp.take_along_axis(
                arrivals.reshape(3, len(PRIOR), -1), inverse, axis=1
            ).sum(axis=0)
            scores = ((stopped * ordinary_reward).sum(), following.sum(), stopped.sum())
            return following, (scores, occupancy, belief, arms) if materialize else scores

        last, sequence = jax.lax.scan(jax.checkpoint(step), joint, None, length=physical.T - 1)
        scores = sequence[0] if materialize else sequence
        reward = scores[0].sum() + (last * (pay @ tau.T)).sum()
        observations = joint.sum() + scores[1].sum()
        result = jnp.stack((reward, observations, reward - physical.COST * observations))
        if not materialize:
            return result
        _, occupancies, belief, arms = sequence
        return dict(
            scores=result, G=G, joint=jnp.concatenate((occupancies, last[None])),
            belief=jnp.concatenate((belief, beliefs(last)[None])),
            sampling=arms, first=first, stop=s, continuation=cont, choice=d, deadline_choice=tau,
            termination=jnp.concatenate((jnp.zeros(1), scores[2], last.sum()[None])),
        )

    def loss(z):
        return -forward(z, integrate(z["router"]), False)[2]

    return dict(
        gradient=jax.jit(jax.value_and_grad(loss)),
        tables=jax.jit(lambda z: forward(z, integrate(z["router"]), True)),
        continuous=jax.jit(lambda z, G: forward(z, G, True)),
        score_kernel=jax.jit(lambda z, G: forward(z, G, False)),
    )
