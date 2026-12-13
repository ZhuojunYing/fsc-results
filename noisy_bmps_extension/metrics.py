"""Paired episode uncertainty and termination-weighted behavioral estimands."""
import numpy as np
from noisy_fsc_k4.diagnostics import stats


def outcomes(master, terminal, reward):
    """Marginalize termination before taking trial ratios; never ratio of means."""
    n, T = terminal.shape; times = np.arange(1, T+1)
    np.testing.assert_allclose(terminal.sum(-1), 1., atol=1e-10, rtol=0)
    if terminal.min() < -1e-12:
        raise ValueError('Negative termination mass')
    N = terminal @ times; physical = np.eye(3)[master['arms']].cumsum(1)
    unique = (physical > 0).sum(-1)
    before = np.minimum(times[None, :], master['N_B'][:, None])
    ids = np.arange(n)[:, None]
    full = np.sum(terminal*master['full_history_reward'], -1)
    result = dict(reward=reward, N=N, J=reward-.01*N, full_history_reward=full,
                  full_history_J=full-.01*N, gap=full-reward,
                  coverage=np.sum(terminal*(unique == 3), -1),
                  unique=np.sum(terminal*unique, -1), revisits=np.sum(terminal*(times-unique), -1),
                  deadline=terminal[:, -1], additional=N-master['N_B'],
                  earlier=np.sum(terminal*(times < master['N_B'][:, None]), -1),
                  equal=np.sum(terminal*(times == master['N_B'][:, None]), -1),
                  later=np.sum(terminal*(times > master['N_B'][:, None]), -1))
    if 'full_history_posterior_value' in master:
        result['full_history_posterior_value'] = np.sum(terminal*master['full_history_posterior_value'], -1)
    for i in range(3):
        result[f'visits_arm{i}'] = np.sum(terminal*physical[:, :, i], -1)
    first = np.stack([np.where(master['arms'] == i, times, T+1).min(-1) for i in range(3)], -1)
    order = first.argsort(-1, kind='stable')
    for rank in range(3):
        visits = np.take_along_axis(physical, np.broadcast_to(order[:, None, rank:rank+1], (n, T, 1)), -1)[..., 0]
        result[f'visits_encounter{rank+1}'] = np.sum(terminal*visits, -1)
    for kind in ('true', 'posterior'):
        cumulative = master['rank_'+kind].cumsum(1)
        pre = cumulative[ids, before-1]; suffix = cumulative-pre
        suffix_N = times[None, :]-before
        result['suffix_probability'] = np.sum(terminal*(suffix_N > 0), -1)
        for rank in range(3):
            count = cumulative[:, :, rank]
            result[f'{kind}_count{rank+1}'] = np.sum(terminal*count, -1)
            result[f'{kind}_fraction{rank+1}'] = np.sum(terminal*count/times, -1)
            for region, values, length in (('prefix', pre[:, :, rank], before), ('suffix', suffix[:, :, rank], suffix_N)):
                result[f'{kind}_{region}_count{rank+1}'] = np.sum(terminal*values, -1)
                ratio = np.divide(values, length, out=np.zeros_like(values), where=length > 0)
                result[f'{kind}_{region}_fraction{rank+1}'] = np.sum(terminal*ratio, -1)
        result['prefix_N'] = np.sum(terminal*before, -1)
        result['suffix_N'] = np.sum(terminal*suffix_N, -1)
    return result


def summary(values):
    result = {k: stats(v) for k, v in values.items()}
    for kind in ('true', 'posterior'):
        for region in ('', 'prefix_', 'suffix_'):
            denominator = values['N' if not region else region+'N'].mean()
            result[kind+'_'+region+'pooled_fractions'] = [
                float(values[f'{kind}_{region}count{i}'].mean()/denominator) if denominator > 0 else None
                for i in (1, 2, 3)]
    result['ratio_estimand'] = 'fraction: E[N_rank/N], termination-weighted within episode; pooled: E[N_rank]/E[N]'
    result['suffix_fraction_estimand'] = 'Zero contribution on no-suffix outcomes; divide by suffix_probability mean for suffix-conditional E[ratio]'
    suffix_probability = values['suffix_probability'].mean()
    result['suffix_conditional_trial_fractions'] = {
        kind:[float(values[f'{kind}_suffix_fraction{i}'].mean()/suffix_probability) if suffix_probability > 0 else None for i in (1, 2, 3)]
        for kind in ('true', 'posterior')}
    return result


def paired(before, after, subset=None):
    return {k: stats((after[k]-before[k])[subset] if subset is not None else after[k]-before[k])
            for k in ('reward', 'N', 'J', 'coverage', 'gap', 'full_history_reward', 'full_history_J')}


def stopping_distribution(master, terminal):
    differences = np.arange(-29, 30)
    delta = np.arange(1, 31)[None, :]-master['N_B'][:, None]
    return dict(N=np.arange(1, 31).tolist(), probability=terminal.mean(0).tolist(),
                difference=differences.tolist(), difference_probability=[float(np.mean(np.sum(terminal*(delta == x), -1))) for x in differences])


def sample_index(master, terminal):
    survive = np.flip(np.cumsum(np.flip(terminal, axis=1), axis=1), axis=1)
    rows = []
    for t in range(30):
        weight = survive[:, t]; total = weight.sum()
        row = dict(sample=t+1, expected_samples=float(total), survival=float(weight.mean()),
                   posterior_entropy=float(weight@master['posterior_entropy'][:, t]/total) if total else None)
        for kind in ('true', 'posterior'):
            row[kind+'_fractions'] = ((weight[:, None]*master['rank_'+kind][:, t]).sum(0)/total).tolist() if total else [None]*3
        rows.append(row)
    return rows
