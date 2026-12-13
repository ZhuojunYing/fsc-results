"""Discrete stochastic FSCs for noiseless Bandit3 and disjoint composite arms.

The actor sees only its K-state memory. Routing sees memory, sampled node and
its eight-valued reward. No reward history, visited mask or ordinary clock is
an input; the mandatory first sample and deadline are external interfaces.
DP integrates policy/routing randomness exactly conditional on a fixed bank
of worlds. A sampled bank is not an exact population objective.
"""
import ast
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import inspect
import textwrap
import numpy as np
from model_jax.bandit_fsc import simplex
from model_jax.best30_protocol import REWARDS
from model_jax.fsc_tasks import TASKS, descriptor, reward_normalizer



@dataclass(frozen=True)
class Task:
    name: str
    opportunity: float = .1  # normalized units, as in VQ
    T: int | None = None
    rewards: tuple = REWARDS

    def __post_init__(self):
        if self.name not in TASKS:
            raise ValueError('Registered FSC task required')
        horizon = descriptor(self.name)['horizon']
        if self.T is None:
            object.__setattr__(self, 'T', horizon)
        if isinstance(self.T, bool) or not isinstance(self.T, int) or self.T != horizon:
            raise ValueError(f'{self.name} requires T{horizon}')
        if not np.isfinite(self.opportunity) or self.opportunity < 0:
            raise ValueError('Finite nonnegative normalized cost required')
        if not self.rewards or len(set(self.rewards)) != len(self.rewards) or not np.isfinite(self.rewards).all():
            raise ValueError('Distinct finite rewards required')
        if self.reward_norm <= 0:
            raise ValueError('Positive population reward normalizer required')

    @property
    def nodes(self): return descriptor(self.name)['tree_size']
    @property
    def paths(self): return descriptor(self.name)['paths']
    @property
    def choices(self): return len(self.paths)
    @property
    def B(self): return len(self.rewards)
    @property
    def reward_norm(self): return reward_normalizer(self.name, self.rewards)

    def observations(self, worlds):
        worlds = np.asarray(worlds, dtype=np.float64)
        if worlds.ndim != 2 or worlds.shape[1] != self.nodes or len(worlds) == 0:
            raise ValueError('Nonempty task-shaped world bank required')
        match = worlds[..., None] == np.asarray(self.rewards)
        if not match.any(-1).all(): raise ValueError('World contains an unknown reward')
        return match.argmax(-1).astype(np.int32)

    def payoffs(self, worlds):
        self.observations(worlds)
        return np.stack([np.asarray(worlds, dtype=np.float64)[:, path].sum(-1) for path in self.paths], -1) / self.reward_norm


@dataclass(frozen=True)
class Controller:
    pi: np.ndarray
    q: np.ndarray
    tau: np.ndarray

    def __post_init__(self):
        for name in ('pi', 'q', 'tau'):
            a = simplex(getattr(self, name), name).copy()
            a.setflags(write=False); object.__setattr__(self, name, a)
        if self.pi.ndim != 2 or self.q.ndim != 4 or self.tau.ndim != 2:
            raise ValueError('Expected pi[K,N+P], q[K,N,B,K], tau[K,P]')
        K, N, B, end = self.q.shape; P = self.tau.shape[-1]
        if K < 2 or B < 1 or end != K or self.pi.shape != (K, N+P) or self.tau.shape != (K, P):
            raise ValueError('Inconsistent discrete controller dimensions')

    @property
    def K(self): return len(self.pi)
    def validate(self, t):
        if self.q.shape[1:3] != (t.nodes, t.B) or self.tau.shape[1] != t.choices:
            raise ValueError('Controller does not match task')
    def save(self, path): np.savez_compressed(path, pi=self.pi, q=self.q, tau=self.tau)
    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if 'routing_encoder' not in f:return cls(f['pi'], f['q'], f['tau'])
            kind=str(f['routing_encoder'])
        if kind!='neural_numeric':
            from model_jax.fsc_reward_routing import RewardController
            return RewardController.load(path)
        from model_jax.fsc_neural_routing import NeuralController
        return NeuralController.load(path)


def pack(c): return np.concatenate([a.ravel() for a in (c.pi, c.q, c.tau)])


def key_array(c):
    # The native state machine only uses pack(...).tobytes() for cache keys.
    # Hashing avoids retaining a multi-MB K128 parameter vector per evaluation.
    h = hashlib.sha256()
    for a in (c.pi, c.q, c.tau): h.update(a.tobytes())
    for a in getattr(c,'router',()):h.update(a.tobytes())
    if hasattr(c,'parameters'):
        h.update(c.kind.encode());h.update(c.parameters.tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8)


def initial(t, K, seed):
    if not isinstance(K, int) or K < 2 or not 0 <= seed < 2**31-100:
        raise ValueError('K>=2 and valid independent initializer required')
    rng = np.random.default_rng(np.random.SeedSequence([seed, K, t.nodes, t.B, 981170]))
    return Controller(rng.dirichlet(np.ones(t.nodes+t.choices), K),
        rng.dirichlet(np.ones(K), (K, t.nodes, t.B)),
        rng.dirichlet(np.ones(t.choices), K))


def world_bank(t, count, seed):
    """count=0 explicitly requests exhaustive population enumeration."""
    if count < 0: raise ValueError('Nonnegative world count required')
    if count == 0:
        idx = np.indices((t.B,)*t.nodes).reshape(t.nodes, -1).T
        return np.asarray(t.rewards, dtype=np.float32)[idx]
    return np.random.default_rng(seed).choice(np.asarray(t.rewards, dtype=np.float32), (count, t.nodes))


def action_table(t, c, depth):
    if depth == t.T: return np.c_[np.zeros((c.K, t.nodes)), c.tau]
    if depth != 0: return c.pi
    p = c.pi.copy(); mass = p[0, :t.nodes].sum()
    p[0] = np.r_[p[0, :t.nodes]/mass if mass else np.full(t.nodes, 1/t.nodes), np.zeros(t.choices)]
    return p


def forward_reference(t, c, worlds, chunk=64):
    """Independent NumPy probability flow; never samples an FSC decision."""
    c.validate(t); obs = t.observations(worlds); pay = t.payoffs(worlds)
    all_reward, all_obs, all_stop = [], [], []
    for start in range(0, len(obs), chunk):
        x = obs[start:start+chunk]; y = pay[start:start+chunk]
        rho = np.zeros((len(x), c.K)); rho[:, 0] = 1
        reward = np.zeros(len(x)); observations = reward.copy(); stops = []
        for depth in range(t.T+1):
            pi = action_table(t, c, depth)
            terminal = rho @ pi[:, t.nodes:]
            reward += (terminal*y).sum(-1); stops.append(terminal.sum(-1))
            if depth == t.T: break
            nxt = np.zeros_like(rho)
            for node in range(t.nodes):
                flow = rho*pi[None, :, node]; observations += flow.sum(-1)
                kernel = c.q[:, node, x[:, node], :].transpose(1, 0, 2)
                nxt += np.einsum('sm,smn->sn', flow, kernel, optimize=True)
            rho = nxt
        all_reward.append(reward); all_obs.append(observations); all_stop.append(np.stack(stops, -1))
    reward = np.concatenate(all_reward); observations = np.concatenate(all_obs); stops = np.concatenate(all_stop)
    if (not np.allclose(stops.sum(-1), 1, atol=1e-10, rtol=0)
        or np.any(observations < 1-1e-10) or np.any(observations > t.T+1e-10)):
        raise ValueError('FSC mandatory-first/termination probability failure')
    return dict(reward=reward, observations=observations,
        utility=reward-t.opportunity*observations, stop_time_distribution=stops)


def forward(t, c, worlds, chunk=64):
    """Independent NumPy flow, reusing one substochastic kernel per world.

    The FSC is stationary before its deadline. Mixing over sampling nodes
    once is valid conditional on a world, even with stochastic revisits.
    """
    c.validate(t); obs=t.observations(worlds); pay=t.payoffs(worlds)
    N=t.nodes; T=t.T; mass=c.pi[:,:N].sum(-1)
    first=action_table(t,c,0)[0,:N]
    rewards=[]; observations=[]; stop_times=[]
    for start in range(0,len(obs),chunk):
        x=obs[start:start+chunk]; y=pay[start:start+chunk]; size=len(x)
        transition=np.zeros((size,c.K,c.K)); rho=np.zeros((size,c.K))
        for node in range(N):
            kernel=c.q[:,node,x[:,node],:].transpose(1,0,2)
            transition+=c.pi[None,:,node,None]*kernel
            rho+=first[node]*c.q[0,node,x[:,node],:]
        R=np.zeros(size); count=np.ones(size); stops=np.zeros((size,T+1))
        for depth in range(1,T+1):
            terminal=rho@(c.tau if depth==T else c.pi[:,N:])
            R+=(terminal*y).sum(-1); stops[:,depth]=terminal.sum(-1)
            if depth<T:
                count+=rho@mass
                rho=np.einsum('sm,smn->sn',rho,transition,optimize=True)
        rewards.append(R);observations.append(count);stop_times.append(stops)
    reward=np.concatenate(rewards);count=np.concatenate(observations);stops=np.concatenate(stop_times)
    if (not np.allclose(stops.sum(-1),1,atol=1e-10,rtol=0)
        or np.any(count<1-1e-10) or np.any(count>T+1e-10)):
        raise ValueError('FSC mandatory-first/termination probability failure')
    return dict(reward=reward,observations=count,utility=reward-t.opportunity*count,
        stop_time_distribution=stops)


def functions(t, K, worlds, chunk=64, *, implementation='optimized',routing_encoder='lookup'):
    """World-block-rematerialized JAX DP with exact conditional gradients.

    Reuse M[world,m,n]=sum_a pi[m,a]*q[m,a,reward_a,n] throughout the
    horizon. Only bounded [chunk,K,K] kernels and [T,chunk,K] horizon values
    are needed. The original node-by-node kernel remains a numerical oracle.
    """
    import jax
    import jax.numpy as jnp
    if not jax.config.read('jax_enable_x64'):
        raise ValueError('FSC DP requires a fresh JAX_ENABLE_X64=1 worker')
    if implementation not in ('reference','optimized'):
        raise ValueError('Unknown FSC DP implementation')
    if routing_encoder not in ('lookup','neural_numeric'):raise ValueError('Unknown routing encoder')
    count = len(worlds)
    N, P, B = t.nodes, t.choices, t.B
    def unpack(x):
        end = K*(N+P); qend = end+K*N*B*K
        return x[:end].reshape(K, N+P), x[end:qend].reshape(K, N, B, K), x[qend:].reshape(K, P)
    def reference_loss(x, xx, yy, ww):
        pi, q, tau = unpack(x)
        mass = pi[0, :N].sum()
        first = pi.at[0].set(jnp.r_[pi[0, :N]/jnp.where(mass > 0, mass, 1), jnp.zeros(P)])
        first = first.at[0, :N].set(jnp.where(mass > 0, first[0, :N], 1/N))
        def block(data):
            obs, pay, weight = data
            def step(V, depth):
                p = jnp.where(depth == 0, first, pi)
                out = pay @ p[:, N:].T
                for node in range(N):
                    kernels = q[:, node, obs[:, node], :].transpose(1, 0, 2)
                    future = jnp.einsum('smn,sn->sm', kernels, V)
                    out += p[None, :, node]*(future-t.opportunity)
                return out, None
            V, _ = jax.lax.scan(jax.checkpoint(step), pay @ tau.T, jnp.arange(t.T-1, -1, -1))
            return -(V[:, 0]*weight).sum()/count
        def add(total, data): return total+jax.checkpoint(block)(data), None
        return jax.lax.scan(add, jnp.asarray(0., jnp.float64), (xx, yy, ww))[0]
    def optimized_loss(x, xx, yy, ww):
        pi,q,tau=unpack(x)
        sampling_mass=pi[:,:N].sum(-1)
        first_mass=sampling_mass[0]
        first=jnp.where(first_mass>0,pi[0,:N]/jnp.where(first_mass>0,first_mass,1.),1/N)
        def block(data):
            obs,pay,weight=data
            transition=jnp.zeros((chunk,K,K),dtype=x.dtype)
            initial=jnp.zeros((chunk,K),dtype=x.dtype)
            for node in range(N):
                kernel=q[:,node,obs[:,node],:].transpose(1,0,2)
                transition+=pi[None,:,node,None]*kernel
                initial+=first[node]*q[0,node,obs[:,node],:]
            terminal=pay@pi[:,N:].T-t.opportunity*sampling_mass[None,:]
            def step(V,_):
                return terminal+jnp.einsum('smn,sn->sm',transition,V),None
            V,_=jax.lax.scan(step,pay@tau.T,None,length=t.T-1)
            value=-t.opportunity+jnp.sum(initial*V,-1)
            return -(value*weight).sum()/count
        def add(total,data):return total+jax.checkpoint(block)(data),None
        return jax.lax.scan(add,jnp.asarray(0.,jnp.float64),(xx,yy,ww))[0]
    loss=optimized_loss if implementation=='optimized' else reference_loss
    def full(z, reference, masks, xx, yy, ww):
        if routing_encoder=='lookup':
            arrays=[jnp.where(m,r,jax.nn.softmax(a,-1)) for a,r,m in zip(z,reference,masks)]
        else:
            from model_jax.fsc_neural_routing import routing_probabilities
            router=jax.tree_util.tree_map(lambda a,r,m:jnp.where(m,r,a),z[1],reference[1],masks[1])
            arrays=(jnp.where(masks[0],reference[0],jax.nn.softmax(z[0],-1)),
                routing_probabilities(router,t.rewards,xp=jnp),
                jnp.where(masks[2],reference[2],jax.nn.softmax(z[2],-1)))
        return loss(jnp.concatenate([a.ravel() for a in arrays]), xx, yy, ww)
    compiled = dict(value=jax.jit(loss), vg=jax.jit(jax.value_and_grad(loss)),
        full_vg=jax.jit(jax.value_and_grad(full)))
    def rebind(bank):
        # World data are JIT arguments: refreshing a same-sized bank reuses
        # the executable, rather than compiling new closed-over constants.
        obs = t.observations(bank); pay = t.payoffs(bank)
        if len(obs) != count: raise ValueError('Refreshed training bank size changed')
        pad = (-count) % chunk
        data = (jnp.asarray(np.pad(obs, ((0,pad),(0,0))).reshape(-1,chunk,t.nodes)),
            jnp.asarray(np.pad(pay, ((0,pad),(0,0))).reshape(-1,chunk,t.choices)),
            jnp.asarray(np.r_[np.ones(count),np.zeros(pad)].reshape(-1,chunk)))
        return dict(value=lambda x:compiled['value'](x,*data),
            vg=lambda x:compiled['vg'](x,*data),
            full_vg=lambda z,r,m:compiled['full_vg'](z,r,m,*data),
            rebind=rebind, compiled=compiled, data=data)
    return rebind(worlds)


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
    from model_jax import fsc_tabu_continuation as native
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
        from model_jax import fsc_neural_routing as neural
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


def simulate_reference(t, c, worlds, policy_seed, memory_seed, role='test'):
    """One sampled independent rollout/world, matching the existing FSC tests."""
    from model_jax.best30_rewards import trial_reward_fields
    c.validate(t); obs = t.observations(worlds); payoff = t.payoffs(worlds)
    rng = np.random.default_rng(policy_seed); memory = np.random.default_rng(memory_seed); rows = []
    for i in range(len(worlds)):
        state = 0
        for depth in range(t.T+1):
            p = action_table(t, c, depth)[state]; action = int(rng.choice(len(p), p=p))
            if action >= t.nodes:
                terminal = p[t.nodes:]; terminal = terminal/terminal.sum()
                choice = action-t.nodes
                rows.append(dict(trial=i, selected_arm=choice,
                    selected_reward_raw=float(payoff[i, choice]*t.reward_norm),
                    **trial_reward_fields(float(terminal@payoff[i]), float(payoff[i, choice]), depth, t.opportunity, role)))
                break
            state = int(memory.choice(c.K, p=c.q[state, action, obs[i, action]]))
        else: raise ValueError('FSC failed to terminate')
    return rows


def simulate(t,c,worlds,policy_seed,memory_seed,role='test'):
    """Cache categorical CDFs while preserving the original RNG draw order."""
    from model_jax.best30_rewards import trial_reward_fields
    c.validate(t);obs=t.observations(worlds);pay=t.payoffs(worlds)
    tables=(action_table(t,c,0),c.pi,action_table(t,c,t.T))
    def cdf(p):
        result=np.cumsum(p,axis=-1)
        return result/result[...,-1:]
    actor=tuple(cdf(p) for p in tables);routing=cdf(c.q)
    rng=np.random.default_rng(policy_seed);memory=np.random.default_rng(memory_seed);rows=[]
    N=t.nodes;T=t.T
    for i in range(len(worlds)):
        state=0
        for depth in range(T+1):
            table=0 if depth==0 else 2 if depth==T else 1
            action=int(np.searchsorted(actor[table][state],rng.random(),side='right'))
            if action>=N:
                terminal=tables[table][state,N:];terminal=terminal/terminal.sum();choice=action-N
                rows.append(dict(trial=i,selected_arm=choice,
                    selected_reward_raw=float(pay[i,choice]*t.reward_norm),
                    **trial_reward_fields(float(terminal@pay[i]),float(pay[i,choice]),depth,t.opportunity,role)))
                break
            state=int(np.searchsorted(routing[state,action,obs[i,action]],memory.random(),side='right'))
        else:raise ValueError('FSC failed to terminate')
    return rows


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
