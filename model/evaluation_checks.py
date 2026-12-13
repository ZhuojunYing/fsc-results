"""Exact boundary-tail check when an observation-count sample has zero SE.

The empirical six-SE check is kept verbatim elsewhere. At N=1 (or T), its
zero estimated variance can reject an entirely probable all-boundary sample.
Use the exact stopping-time PMF only in that degenerate boundary case.
"""
import math
import numpy as np

FAILURE = 'D population/continuous simulation mismatch'
ALPHA = math.erfc(6 / math.sqrt(2))


def boundary_check(metric, values, expected_N, termination, delta, empirical_SE):
    def reject(reason):
        raise ValueError(FAILURE + ': ' + reason)
    v = np.asarray(values, float); pmf = np.asarray(termination, float)
    if (metric != 'N' or empirical_SE != 0. or v.ndim != 1 or len(v) < 2
            or not np.isfinite(v).all() or not np.all(v == v[0])):
        reject('exact boundary recovery requires constant N with zero empirical SE')
    if (pmf.shape != (31,) or not np.isfinite(pmf).all() or pmf.min() < 0.
            or abs(pmf.sum() - 1.) > 1e-10 or pmf[0] != 0.):
        reject('invalid exact T30 stopping distribution')
    observed = int(v[0])
    if v[0] != observed or observed not in (1,30):
        reject('only the mandatory-first or deadline boundary is supported')
    exact_mean = float(np.arange(31) @ pmf)
    if (not np.isfinite([expected_N, delta]).all() or abs(exact_mean - expected_N) > 1e-10
            or abs((float(v.mean()) - expected_N) - delta) > 1e-12):
        reject('stopping PMF, exact mean, or recorded discrepancy disagrees')
    atom = float(pmf[observed])
    if not 0. < atom <= 1. + 1e-12:reject('invalid boundary probability')
    atom = min(atom, 1.)
    log_event = len(v) * math.log(atom)
    # At a support endpoint this is the exact one-sided sample-mean tail.
    # Twice that tail is conservative for a two-sided test. Keep the same
    # nominal false-rejection level as the original two-sided six-sigma gate.
    if log_event + math.log(2.) < math.log(ALPHA):
        reject('all-boundary sample is implausible under the exact distribution')
    event_probability = math.exp(log_event)
    return dict(statistical_recovery=dict(
        method='Exact support-boundary tail; zero empirical variance',
        metric='N', trials=len(v), observed_N=observed, exact_mean=expected_N,
        exact_boundary_probability=atom, all_trials_boundary_probability=event_probability,
        conservative_two_sided_p=min(1., 2*event_probability), two_sided_alpha=ALPHA,
        original_delta=delta, original_empirical_SE=empirical_SE, original_limit=1e-5,
        exact_PMF_mean_error=abs(exact_mean-expected_N), accepted=True,
        numerical_tolerance_changed=False, simulation_count_changed=False))
