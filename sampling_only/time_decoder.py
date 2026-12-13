"""Analytic predecision occupancy, fixed time decoder, and temporal information."""
import numpy as np
from model import physical as model


def normalized(joint):
    mass=joint.sum(-2)
    raw=np.divide(joint.swapaxes(-1,-2),mass[...,None],out=np.zeros_like(joint.swapaxes(-1,-2)),where=mass[...,None]>0)
    defined=mass>model.THRESHOLD
    return raw,mass,defined


def construct(source):
    ev=model.population(source,model.stationary_tables(source),forward=True,keep_occupancy=True)
    raw,mass,defined=normalized(ev['D'][1:30])
    pooled,stationary_mass,stationary_defined=normalized(ev['D'][1:30].sum(0))
    B=np.where(defined[...,None],raw,1/512)
    stationary=np.where(stationary_defined[:,None],pooled,1/512)
    rebuilt=np.divide(np.einsum('tm,tmw->mw',mass,raw),mass.sum(0)[:,None],
        out=np.zeros_like(pooled),where=mass.sum(0)[:,None]>0)
    error=float(abs(rebuilt-pooled).max())
    if error>1e-12:raise ValueError('Raw occupancy pooling identity failed')
    np.testing.assert_allclose(B.sum(-1),1,atol=1e-12,rtol=0)
    with np.errstate(divide='ignore',invalid='ignore'):
        log_ratio=np.log(np.maximum(raw,1e-300))-np.log(np.maximum(pooled[None],1e-300))
        kl=(raw*log_ratio).sum(-1)
    weights=mass/mass.sum();information=float((weights*kl).sum())
    if information< -1e-12:raise ValueError('Negative conditional temporal mutual information')
    marginal=np.stack([np.einsum('tmw,wr->tmr',raw,np.eye(8)[model.OBS[:,arm]]) for arm in range(3)],-2)
    means=np.einsum('tmw,wi->tmi',raw,model.WORLDS/model.NORMALIZER)
    variance=np.einsum('tmw,wi->tmi',raw,(model.WORLDS/model.NORMALIZER)**2)-means**2
    differences=np.stack([means[...,i]-means[...,j] for i,j in ((0,1),(0,2),(1,2))],-1)
    data=dict(B=B,B_stationary=stationary,raw_B=raw,raw_stationary=pooled,mass=mass,defined=defined,
        stationary_mass=stationary_mass,stationary_defined=stationary_defined,
        reference_D=ev['D'],routing_exposure=ev['routing_exposure'])
    report=dict(axis='B[t-1,m,w]: t=1..29 observations received, before stopping; initial sampling uses pooled B_stationary[initial]',
        threshold=model.THRESHOLD,threshold_units='Unconditional joint occupancy mass',pooling_identity_error=error,
        fallback_raw_weight=float(mass[~defined].sum()/mass.sum()),reference_J=ev['J'],reference_reward=ev['reward'],reference_N=ev['N'],
        I_world_time_given_memory_nats=information,I_world_time_given_memory_bits=information/np.log(2),
        temporal_KL_per_state=np.divide((mass*kl).sum(0),mass.sum(0),out=np.zeros(source.K),where=mass.sum(0)>0).tolist(),
        belief_marginals=marginal.tolist(),decoded_means=means.tolist(),decoded_variances=variance.tolist(),
        pairwise_mean_differences=differences.tolist(),ordinary_states=source.K,clock_assisted=True)
    return data,report


def hashes(data):return {k:model.digest(v) for k,v in data.items() if isinstance(v,np.ndarray)}
