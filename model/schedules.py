"""Deterministic historical bank refresh and lookup schedules."""
import hashlib
import numpy as np
from model.environment import world_bank

def training_bank(t, settings, generation=0):
    """Deterministic banks paired across controller seeds, K and costs."""
    seed = settings['training_world_seed']
    if generation:
        seed = np.random.SeedSequence([seed, t.nodes, generation, 981172])
    worlds = world_bank(t, settings['training_worlds'], seed)
    return worlds, hashlib.sha256(worlds.tobytes()).hexdigest()


def initialize_training_bank(state, oracle):
    if not state['settings'].get('refresh_training_worlds'): return
    digest = hashlib.sha256(oracle.worlds.tobytes()).hexdigest()
    state['training_bank_generation'] = 0
    state['training_banks'] = [dict(generation=0, move=0, worlds_sha256=digest,
        worlds=len(oracle.worlds), unique_worlds=len(np.unique(oracle.worlds,axis=0)),
        incumbent_J=oracle.score(state['incumbent']))]


def restore_training_bank(state, oracle):
    if not state['settings'].get('refresh_training_worlds'): return
    generation = state['training_bank_generation']
    worlds, digest = training_bank(oracle.t, state['settings'], generation)
    if (state['training_banks'][-1]['generation'] != generation
        or state['training_banks'][-1]['worlds_sha256'] != digest):
        raise ValueError('Refreshed-bank resume fingerprint mismatch')
    oracle.worlds = worlds; oracle.kernels = oracle.kernels['rebind'](worlds)


def refresh_training_bank(state, oracle):
    """Refresh only after a fully accepted/rolled-back protected+release trial.

    No cross-bank best-score comparison is meaningful. Reset all oracle scores
    and rebase the incumbent on the new bank before generating any proposals.
    The native run loop reserves ten calls for this atomic microstep; rebasing
    charges a value and an independent verification within that same budget.
    """
    settings = state['settings']
    if not settings.get('refresh_training_worlds'): return
    if 'training_banks' not in state: raise ValueError('Missing refreshed-bank resume state')
    if state['stage'] != 'new_move' or state['move'] >= settings['plan_moves']: return
    completed = sum(x['status']=='completed' for x in state['trials'])
    if completed <= state['training_bank_generation']: return
    if state['trial'] is not None or state['adam'] is not None:
        raise ValueError('Cannot refresh within a live tabu trial')
    worlds, digest = training_bank(oracle.t, settings, completed)
    oracle.kernels = oracle.kernels['rebind'](worlds); oracle.worlds = worlds
    oracle.cache = {}; oracle.verified = {}; oracle.details_cache = {}
    oracle.best = oracle.current = state['incumbent']; oracle.bestJ = -np.inf
    oracle.best_phase = oracle.phase = 'training_bank_refresh'
    state['working'] = state['incumbent']
    state['pool'] = []; state['pool_index'] = 0
    J = oracle.score(state['incumbent'])
    state['training_bank_generation'] = completed
    entry = dict(generation=completed, move=state['move'], worlds_sha256=digest,
        worlds=len(worlds), unique_worlds=len(np.unique(worlds,axis=0)), incumbent_J=J)
    state['training_banks'].append(entry)
    oracle.budget.record('training_bank_refresh', J, training_bank_generation=completed,
        worlds_sha256=digest, kind='incumbent_rebased')


STANDARD=6666


MILESTONES=(1,2,4)


def decision(gains,threshold=.002):
    if not gains or not np.isfinite(gains).all():raise ValueError('All preregistered probes required')
    return 4 if any(g>threshold for g in gains) else 1
