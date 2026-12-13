"""Stationary arm selection and stopping on a frozen world belief."""

import numpy as np

METHOD = "stationary_joint_z_15x15_v1"
METHODS = {"features": METHOD, "mlp": "stationary_mlp_8x8_z_15x15_v1"}
FEATURE_SHAPES = {"p": (5,), "s": (6,)}
MLP_SHAPES = {
    "W_h1": (512, 8), "c_h1": (8,),
    "W_h2": (8, 8), "c_h2": (8,),
    "W_p": (8, 3), "c_p": (3,),
    "W_s": (8, 1), "c_s": (1,),
}


def initial_weights(architecture="features", seed=None):
    intercept = np.log(.05 / .95)
    if architecture == "features":
        return {"p": np.zeros(5), "s": np.r_[intercept, np.zeros(5)]}
    if architecture != "mlp":
        raise ValueError(f"Unknown acquisition architecture {architecture}")
    if seed is None:
        raise ValueError("The MLP requires a registered initialization seed")
    rng = np.random.default_rng(seed)
    weights = {name: np.zeros(shape) for name, shape in MLP_SHAPES.items()}
    for name in ("W_h1", "W_h2"):
        shape = MLP_SHAPES[name]
        limit = np.sqrt(6. / sum(shape))
        weights[name] = rng.uniform(-limit, limit, shape)
    weights["c_s"][0] = intercept
    return weights


def validate_weights(weights, architecture="features"):
    shapes = {"features": FEATURE_SHAPES, "mlp": MLP_SHAPES}.get(architecture)
    if shapes is None or weights.keys() != shapes.keys():
        raise ValueError(f"Checkpoint parameters do not match the {architecture} actor")
    for name, shape in shapes.items():
        values = np.asarray(weights[name])
        if values.shape != shape or values.dtype != np.float64 or not np.isfinite(values).all():
            raise ValueError(f"Expected finite float64 {architecture} parameter {name} with shape {shape}")


def inputs(data, architecture):
    if architecture == "features":
        return data["arm"], data["stop"]
    if architecture == "mlp":
        belief = np.asarray(data["B"])
        if (belief.shape != (len(data["d"]), 512) or not np.isfinite(belief).all()
                or np.any(belief < 0.) or np.max(np.abs(belief.sum(-1) - 1.)) > 1e-12):
            raise ValueError("The MLP requires normalized stationary beliefs over all 512 worlds")
        return (belief,)
    raise ValueError(f"Unknown acquisition architecture {architecture}")


def probabilities(weights, inputs, architecture, xp=np):
    if architecture == "features":
        arm, stop = inputs
        score = xp.einsum("mif,f->mi", xp.asarray(arm), weights["p"])
        logit = xp.asarray(stop) @ weights["s"]
    elif architecture == "mlp":
        belief, = inputs
        h1 = xp.maximum((512. * xp.asarray(belief)) @ weights["W_h1"] + weights["c_h1"], 0.)
        h2 = xp.maximum(h1 @ weights["W_h2"] + weights["c_h2"], 0.)
        score = h2 @ weights["W_p"] + weights["c_p"]
        logit = (h2 @ weights["W_s"] + weights["c_s"])[:, 0]
    else:
        raise ValueError(f"Unknown acquisition architecture {architecture}")
    e = xp.exp(score - xp.max(score, axis=-1, keepdims=True))
    sampling = e / e.sum(axis=-1, keepdims=True)
    stopping = xp.exp(-xp.logaddexp(0., -logit))
    continuation = xp.exp(-xp.logaddexp(0., logit))
    return sampling, stopping, continuation


def actions(weights, inputs, choice, architecture, xp=np):
    sampling, stopping, continuation = probabilities(weights, inputs, architecture, xp)
    ordinary = xp.concatenate((continuation[:, None] * sampling, stopping[:, None] * choice), axis=-1)
    return ordinary, sampling[0]
