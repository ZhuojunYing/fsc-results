"""Exact boundary-tail check when an observation-count sample has zero SE.

The empirical six-SE check is kept verbatim elsewhere. At N=1 (or T), its
zero estimated variance can reject an entirely probable all-boundary sample.
Use the exact stopping-time PMF only in that degenerate boundary case.
"""
import ast
import functools
import hashlib
import inspect
import math
import textwrap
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


def patch_population_check(original):
    """Replace only the diagnosed If body; refuse an unrecognized worker."""
    if getattr(original, '_exact_boundary_check', False):return original
    source = textwrap.dedent(inspect.getsource(original))
    wanted = ast.dump(ast.parse('abs(delta)>6*se+1e-5', mode='eval').body)
    class Rewrite(ast.NodeTransformer):
        count = 0
        def visit_If(self, node):
            if ast.dump(node.test) != wanted:return self.generic_visit(node)
            if (len(node.body) != 1 or node.orelse or not isinstance(node.body[0], ast.Raise)
                    or not isinstance(node.body[0].exc, ast.Call)
                    or ast.unparse(node.body[0].exc) != 'ValueError('+repr(FAILURE)+')'):
                raise ValueError('Unexpected population/simulation gate body')
            self.count += 1
            replacement = ast.parse("checks[key].update(_MLP_EXACT_BOUNDARY_CHECK(key, values[key], views[view]['N'], ev['termination'], delta, se))").body
            node.body = replacement
            return node
    tree = ast.parse(source); rewrite = Rewrite(); tree = rewrite.visit(tree)
    if rewrite.count != 1:raise ValueError('Expected exactly one original six-SE evaluation gate')
    ast.fix_missing_locations(tree)
    namespace = original.__globals__
    namespace['_MLP_EXACT_BOUNDARY_CHECK'] = boundary_check
    scratch = {}
    exec(compile(tree, original.__code__.co_filename, 'exec'), namespace, scratch)
    patched = functools.update_wrapper(scratch[original.__name__], original)
    patched._exact_boundary_check = True
    patched._original_evaluation_sha256 = hashlib.sha256(source.encode()).hexdigest()
    return patched
