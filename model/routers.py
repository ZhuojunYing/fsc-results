"""Frozen dense quadratic controllers with an explicit integrated transition kernel."""
import numpy as np
from scipy.special import softmax

from model import io
from model.environment import REWARDS
from model.model import Controller as BaseController


def basis(observations, degree=2, xp=np, clip=False):
    if degree != 2:
        raise ValueError("The frozen router is quadratic")
    x = xp.asarray(observations)
    x = (xp.clip(x, -4, 4) if clip else x)/4
    return xp.stack((xp.ones_like(x), x, x*x-.46875), -1)


class Controller(BaseController):
    kind = "quadratic"
    degree = 2
    clip = False
    rewards = REWARDS

    def __init__(self, pi, parameters, tau, kind, sigma, q_override):
        if kind != self.kind:
            raise ValueError("The frozen router is quadratic")
        K = len(pi)
        parameters = np.asarray(parameters, float).copy()
        if parameters.shape != (K, 3, 3, K) or not np.isfinite(parameters).all():
            raise ValueError("Invalid quadratic router coefficients")
        super().__init__(pi, q_override, tau)
        if self.q.shape != (K, 3, 8, K):
            raise ValueError("The frozen kernel axes are memory, arm, reward, destination")
        parameters.setflags(write=False)
        self.parameters = parameters
        self.sigma = float(sigma)

    def query_selected(self, states, arms, observations):
        coeff = self.parameters[np.asarray(states), np.asarray(arms)]
        return softmax(np.einsum("bf,bfk->bk", basis(observations), coeff), -1)

    def replace(self, pi=None, tau=None, q_override=None):
        return Controller(self.pi if pi is None else pi, self.parameters, self.tau if tau is None else tau, self.kind,
                          self.sigma, self.q if q_override is None else q_override)

    def validate(self, t):
        super().validate(t)
        if self.sigma != t.sigma or tuple(t.rewards) != self.rewards or t.clip_observations:
            raise ValueError("Observation interface changed")


def factor(pi):
    # Sum both physical categories independently. 1-s catastrophically loses
    # tiny terminal mass and can become negative for legal rows summing to
    # 1+one ulp. Conditional readouts must use the actual terminal mass.
    sampling=pi[:,:3].sum(-1);stop=pi[:,3:].sum(-1)
    s=sampling/(sampling+stop)
    p=np.divide(pi[:,:3],sampling[:,None],out=np.full_like(pi[:,:3],1/3),where=sampling[:,None]>0)
    d=np.divide(pi[:,3:],stop[:,None],out=np.full_like(pi[:,3:],1/3),where=stop[:,None]>0)
    return s,p,d


def load_calibration(path, receipt_path, source_sha256):
    """Read a certified frozen kernel and the arrays associated with its source."""
    from model.frozen import TOLERANCES

    receipt = io.read(receipt_path)
    if "calibration_sha256" not in receipt:
        raise ValueError("Expected a calibration receipt with its artifact digest")
    certificate = receipt["certificate"]
    if (receipt["status"], receipt["source_sha256"], certificate["tolerances"]) != (
            "passed", source_sha256, list(TOLERANCES)):
        raise ValueError("Calibration does not match the selected controller and integration tolerances")
    data = io.arrays(path, sha256=receipt["calibration_sha256"])
    if io.sha_array(data["G"]) != receipt["kernel_digest"]:
        raise ValueError("Frozen kernel differs from its certificate")
    return data, receipt
