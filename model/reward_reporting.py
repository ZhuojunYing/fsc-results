"""Terminal reward reporting; winner selection retains its original estimator."""
import math

SAMPLED_ESTIMATOR = 'single_sampled_terminal_action'
EXPECTED_ESTIMATOR = 'expected_terminal_policy_reward'


def trial_reward_fields(expected, sampled, observations, cost, role):
    """Inputs are normalized already; only independent-test reporting changes."""
    if role not in ('checkpoint', 'selection', 'test'):
        raise ValueError('Unknown evaluation bank role')
    if not all(math.isfinite(float(x)) for x in (expected, sampled, observations, cost)):
        raise ValueError('Nonfinite trial outcome')
    reward = float(sampled if role == 'test' else expected)
    return dict(reward=reward, sampled_reward=float(sampled), expected_reward=float(expected),
        observations=float(observations), net_reward=reward-float(cost)*observations,
        expected_net_reward=float(expected)-float(cost)*observations)
