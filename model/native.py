"""Discrete stochastic FSCs for noiseless Bandit3 and disjoint composite arms.

The actor sees only its K-state memory. Routing sees memory, sampled node and
its eight-valued reward. No reward history, visited mask or ordinary clock is
an input; the mandatory first sample and deadline are external interfaces.
DP integrates policy/routing randomness exactly conditional on a fixed bank
of worlds. A sampled bank is not an exact population objective.
"""
import ast
from functools import lru_cache
import hashlib
import inspect
import textwrap
import numpy as np
from model.evaluation import forward, forward_reference, simulate, simulate_reference
from model.objective import functions
from model.model import Controller, pack, key_array, initial, action_table
from model.environment import ReferenceTask as Task, world_bank
from model.schedules import training_bank, initialize_training_bank, restore_training_bank, refresh_training_bank























def plan_pool(seed, move, settings):
    t = Task(settings['task']); K = settings['K']; A = t.nodes+t.choices
    rng = np.random.default_rng(np.random.SeedSequence([seed, move, t.nodes, 981171]))
    actions = np.tile(np.arange(A), int(np.ceil(settings['plans_per_move']/A))); rng.shuffle(actions)
    plans = []; used = {}
    for action in actions[:settings['plans_per_move']]:
        node = int(rng.integers(K)); coupled = rng.random() < settings['coupled_node_probability']
        mapping = None
        if action < t.nodes:
            seen = used.setdefault((node, int(action)), set())
            while True:
                mapping = sum(int(v)*K**i for i, v in enumerate(rng.integers(K, size=t.B)))
                if mapping not in seen: seen.add(mapping); break
        plans.append(dict(node=node, action=int(action), eta=settings['eta'],
            mapping_id=mapping,
            coupled_other_node=int(rng.choice([x for x in range(K) if x != node])) if coupled else None,
            coupled_other_action=int(rng.integers(A)) if coupled else None,
            deadline_choice=int(rng.integers(t.choices)) if rng.random() < settings['coupled_deadline_probability'] else None))
    return plans, rng


def plan_key(p): return tuple(p[k] for k in sorted(p))


def install_plan(c, p):
    node, action, eta = p['node'], p['action'], p['eta']; N, B = c.q.shape[1:3]; P = c.tau.shape[-1]; A = N+P
    if not 0 <= node < c.K or not 0 <= action < A or not 0 < eta <= 1: raise ValueError('Invalid disjoint plan')
    arrays = [a.copy() for a in (c.pi, c.q, c.tau)]; pi, q, tau = arrays
    masks = [np.zeros_like(a, bool) for a in arrays]
    pi[node] = (1-eta)*pi[node]+eta*np.eye(A)[action]; masks[0][node] = True
    if action < N:
        mapping = p['mapping_id']
        if not isinstance(mapping, int) or not 0 <= mapping < c.K**B: raise ValueError('Invalid reward routing map')
        destinations = [(mapping//c.K**i) % c.K for i in range(B)]
        q[node, action] = (1-eta)*q[node, action]+eta*np.eye(c.K)[destinations]; masks[1][node, action] = True
    if p['coupled_other_node'] is not None:
        other, a = p['coupled_other_node'], p['coupled_other_action']
        if not 0 <= other < c.K or other == node or not 0 <= a < A: raise ValueError('Invalid coupled row')
        pi[other] = (1-eta)*pi[other]+eta*np.eye(A)[a]; masks[0][other] = True
    if p['deadline_choice'] is not None:
        a = p['deadline_choice']
        if not 0 <= a < P: raise ValueError('Invalid deadline path')
        tau[node] = (1-eta)*tau[node]+eta*np.eye(P)[a]; masks[2][node] = True
    return Controller(*arrays), tuple(masks), dict(sampled_node=action if action < N else None)


@lru_cache(maxsize=2)
def run_function(routing_encoder='lookup'):
    """Reuse the native protected/released Adam tabu state machine privately."""
    from model.historical import tabu as native
    if routing_encoder not in ('lookup','neural_numeric'):raise ValueError('Unknown routing encoder')
    namespace = dict(vars(native), Controller=Controller, pack=key_array,
        plan_pool=plan_pool, plan_key=plan_key, install_plan=install_plan)
    for f in (native._adam_init, native._adam_step, native.advance, native.run):
        tree = ast.parse(textwrap.dedent(inspect.getsource(f)))
        if f is native._adam_step:
            class Dispatch(ast.NodeTransformer):
                count = 0
                def visit_If(self, node):
                    if ast.unparse(node.test) == 'o.t.T == 4':
                        self.count += 1
                        return ast.parse('kernels=o.kernels').body[0]
                    return self.generic_visit(node)
            dispatch = Dispatch(); tree = dispatch.visit(tree)
            if dispatch.count != 1: raise ValueError('Native tabu kernel dispatch changed')
        ast.fix_missing_locations(tree)
        exec(compile(tree, native.__file__+'::disjoint', 'exec'), namespace)
    if routing_encoder=='neural_numeric':
        from model import neural_router as neural
        namespace.update(_adam_init=neural.adam_init,_adam_step=neural.adam_step,
            plan_pool=neural.plan_pool,install_plan=neural.install_plan,masks_for=neural.masks_for)
    advance = namespace['advance']
    def advance_with_refresh(s, o):
        refresh_training_bank(s, o)
        history_start = len(o.budget.history); event_start = len(o.events)
        advance(s, o)
        if s['settings'].get('refresh_training_worlds'):
            generation = s.get('training_bank_generation', 0)
            for entry in o.budget.history[history_start:]: entry['training_bank_generation'] = generation
            for entry in o.events[event_start:]: entry['training_bank_generation'] = generation
            if s['trials']: s['trials'][-1].setdefault('training_bank_generation', generation)
    namespace['advance'] = advance_with_refresh
    return namespace['run']










class Oracle:
    """Hashed, bounded memoization; independently verify accepted DP values."""
    def __init__(self, t, c, worlds, settings, budget, kernels=None):
        self.t, self.worlds, self.settings, self.budget = t, worlds, settings, budget
        self.kernels = kernels or functions(t, c.K, worlds, settings['chunk'],
            routing_encoder='neural_numeric' if hasattr(c,'router') else 'lookup')
        self.cache = {}; self.verified = {}; self.cache_hits = 0
        self.current = self.best = c; self.bestJ = -np.inf; self.best_phase = self.phase = 'initial'
        self.events = []; self.details_cache = {}; self.observer = None
        self.score(c)

    def _charge(self, gradient=False):
        self.budget.check(); self.budget.values += 1; self.budget.gradients += int(gradient)
    def _put(self, cache, key, value):
        cache[key] = value
        if len(cache) > 128: del cache[next(iter(cache))]
    def score(self, c, phase=None):
        if phase is not None: self.phase = phase
        key = key_array(c).tobytes()
        if key in self.cache: self.cache_hits += 1; return self.cache[key]
        self._charge(); value = -float(self.kernels['value'](pack(c)))
        if not np.isfinite(value): raise ValueError('Nonfinite bank objective')
        self._put(self.cache, key, value)
        self.budget.record(self.phase, value, kind='value', best_verified_J=self.bestJ)
        self.consider(c, value)
        return value
    def confirm(self, c, J=None):
        key = key_array(c).tobytes()
        if key not in self.verified:
            self._charge(); flow = forward(self.t, c, self.worlds, self.settings['chunk'])
            result = dict(J=float(flow['utility'].mean()), reward=float(flow['reward'].mean()),
                observations=float(flow['observations'].mean()), deadline_probability=float(flow['stop_time_distribution'][:, -1].mean()))
            self._put(self.verified, key, result)
        result = self.verified[key]
        if J is not None and abs(result['J']-J) > 1e-9: raise ValueError('Independent FSC forward/backward mismatch')
        return result
    def consider(self, c, J):
        if J > self.bestJ:
            self.confirm(c, J); self.best = c; self.bestJ = J; self.best_phase = self.phase
    def accepted(self, c, kind, **metadata):
        result = self.confirm(c, self.score(c)); previous = self.confirm(self.current)
        self.consider(c, result['J']); self.current = c
        self.events.append(dict(kind=kind, **metadata, **result,
            reward_delta=result['reward']-previous['reward'], observations_delta=result['observations']-previous['observations']))
        return c






def compact_history(state):
    """Drop historical parameter copies, retaining all live resume state.

    The native optimizer never reuses completed-trial controller arrays or
    masks. Current trial, working/incumbent controllers, Adam, RNG and tabu
    state remain intact. Completed-trial metrics/proposals remain inspectable.
    """
    for trial in state['trials']:
        for name in ('before','proposal','candidate_after'):
            value=trial.get(name)
            if isinstance(value,Controller):
                trial[name]=dict(controller_sha256=key_array(value).tobytes().hex())
        masks=trial.get('masks')
        if isinstance(masks,tuple):
            def summary(m):
                return [summary(a) for a in m] if isinstance(m,tuple) else dict(
                    shape=list(m.shape),true_flat_indices=np.flatnonzero(m).tolist())
            trial['masks']=summary(masks)
