"""Small computational checks of the exported FSC model and both analyses."""

from types import SimpleNamespace

import numpy as np

from fsc_results.memory_transfer import sampling_table
from fsc_world_decoder import core as decoder
from model_jax import fsc_disjoint, noisy_bandit3_fsc as native
from noisy_fsc_capacity import model as replay
from noisy_fsc_closed_loop import model as closed
from noisy_fsc_k4.controllers import Controller
from noisy_fsc_pooled.kernel import Pool
from noisy_fsc_warmup import features


def check():
    task = native.Task("bandit3", 0.01, 30, sigma=4.0, quadrature_order=128)
    worlds, _ = decoder.population(task)
    base = native.initial(task, 4, 1)
    result = fsc_disjoint.forward(task, base, worlds)
    R, N, J = (result[k].mean() for k in ("reward", "observations", "utility"))
    np.testing.assert_allclose(J, R - task.opportunity * N, rtol=0, atol=1e-10)
    native.run_function()

    # Small synthetic histories using the same R, N, J interface as Stage B.
    rng = np.random.default_rng(11)
    arms = rng.integers(0, 3, size=(16, task.T))
    hidden = worlds[:len(arms)]
    signals = np.take_along_axis(hidden, arms, axis=1) + task.sigma * rng.normal(size=arms.shape)
    bank = dict(arms=arms, signals=signals, payoffs=task.payoffs(hidden))
    receiver = replay.initial(task.sigma, 4, 1, receiver=True)
    assert set(receiver) == {"router", "stop", "d", "tau"}
    exact = replay.replay_numpy(receiver, bank, task.sigma)
    replay_v = replay.replay_predict(receiver, bank, task.sigma, batch=16)
    np.testing.assert_allclose(replay_v, np.column_stack([exact[k] for k in ("reward", "N", "J")]),
                               rtol=0, atol=1e-10)

    frozen = sampling_table(np.full((8, 3), 1/3), np.full(3, 1/3),
                            np.full((29, 4, 2), 1/2), np.full((29, 2, 8), 1/8))
    controller = closed.make(receiver, task.sigma, "L")
    backward = closed.population(controller, frozen)
    forward = closed.population(controller, frozen, forward=True)
    np.testing.assert_allclose([backward[k] for k in ("reward", "N", "J")],
                               [forward[k] for k in ("reward", "N", "J")], rtol=0, atol=1e-10)

    # The smoke check can reuse the small base kernel. Historical Z analyses
    # use their independently certified adaptive kernels instead.
    c = Controller(base.pi, base.parameters, base.tau, "quadratic", task.sigma, q_override=base.q)
    belief = np.full(len(worlds), 1 / len(worlds))
    arm, stop, _ = features.features(belief, worlds, task.reward_norm, task.sigma)
    data = dict(arm=np.broadcast_to(arm, (c.K, *arm.shape)),
                stop=np.broadcast_to(stop, (c.K, len(stop))), worlds=worlds)
    bridge = SimpleNamespace(population=decoder.population, features=features)
    pool = Pool(bridge, task, [(c, data), (c, data)])
    weights = features.initial_weights()
    loss, grad = pool.vg(weights)
    np.testing.assert_allclose(pool.flow(weights), pool.independent(weights), rtol=0, atol=1e-10)
    np.testing.assert_allclose(loss, -pool.value(weights), rtol=0, atol=1e-10)
    assert all(np.isfinite(v).all() for v in grad.values())
    print("Passed: base FSC, replay receiver, closed-loop receiver, pooled sampling and stopping.")


if __name__ == "__main__":
    check()
