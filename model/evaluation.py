"""Independent probability flow and categorical policy simulation."""
import numpy as np
from model.model import action_table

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


def forward(t, c, worlds, chunk=64, *, first=None, keep_occupancy=False):
    """Independent NumPy flow, reusing one substochastic kernel per world.

    The FSC is stationary before its deadline. Mixing over sampling nodes
    once is valid conditional on a world, even with stochastic revisits.
    """
    c.validate(t); obs=t.observations(worlds); pay=t.payoffs(worlds)
    N=t.nodes; T=t.T; mass=c.pi[:,:N].sum(-1)
    if first is None:
        first=action_table(t,c,0)[0,:N]
    else:
        first=np.asarray(first)
        if (first.shape!=(N,) or not np.isfinite(first).all() or first.min()<0
                or abs(first.sum()-1)>1e-12):
            raise ValueError("Expected a normalized mandatory-first sampling distribution")
    occupancy=np.zeros((T+1,c.K)) if keep_occupancy else None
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
            if occupancy is not None:
                occupancy[depth]+=rho.sum(0)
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
    result=dict(reward=reward,observations=count,utility=reward-t.opportunity*count,
        stop_time_distribution=stops)
    if occupancy is not None:
        result["occupancy"]=occupancy/len(worlds)
    return result


def simulate_reference(t, c, worlds, policy_seed, memory_seed, role='test'):
    """One sampled independent rollout/world, matching the existing FSC tests."""
    from model.reward_reporting import trial_reward_fields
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
    from model.reward_reporting import trial_reward_fields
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


def quadratic_checkpoint_bank(seeds, trials, horizon):
    """Native checkpoint RNG: by physical node and timestep, float32 worlds and noise."""
    from model.reward_support import REWARDS

    worlds = np.random.default_rng(seeds["world"]).choice(np.asarray(REWARDS, np.float32), (trials, 3))
    noise = np.random.default_rng(seeds["noise"]).normal(size=(trials, horizon + 1, 3)).astype(np.float32)
    policy = np.random.default_rng(seeds["policy"]).random((trials, horizon + 1))
    memory = np.random.default_rng(seeds["memory"]).random((trials, horizon + 1))
    return worlds, noise, policy, memory


def visit_bank(task, trials, seed):
    """Historical feature-policy bank: by physical arm and visit number."""
    streams = np.random.SeedSequence(seed).spawn(6)
    return dict(worlds=np.random.default_rng(streams[0]).choice(task.rewards, (trials, 3)),
                noise=np.random.default_rng(streams[1]).normal(size=(trials, 3, task.T)),
                action=np.random.default_rng(streams[2]).random((trials, task.T + 1)),
                memory=np.random.default_rng(streams[3]).random((trials, task.T + 1)),
                intervention=np.random.default_rng(streams[4]).random((trials, task.T + 1)),
                override=np.random.default_rng(streams[5]).random((trials, task.T + 1)))


def conditional_trials(task, controller, first, bank):
    """Expected-choice reward conditional on sampled stopping and memory histories."""
    from model.diagnostics import draw

    controller.validate(task)
    first = np.asarray(first)
    if first.shape != (3,) or np.any(first < 0) or not np.isfinite(first).all() or abs(first.sum() - 1) > 1e-12:
        raise ValueError("Expected a normalized mandatory-first sampling distribution")
    worlds = bank["worlds"]
    pay = task.payoffs(worlds)
    state = np.zeros(len(worlds), int)
    alive = np.ones(len(worlds), bool)
    counts = np.zeros((len(worlds), 3), int)
    reward = np.zeros(len(worlds))
    observations = np.zeros(len(worlds), int)
    for depth in range(task.T + 1):
        ids = np.flatnonzero(alive)
        if not len(ids):
            break
        if depth == 0:
            probabilities = np.broadcast_to(np.r_[first, np.zeros(3)], (len(ids), 6))
        else:
            probabilities = action_table(task, controller, depth)[state[ids]]
        actions = draw(probabilities, bank["action"][ids, depth])
        done = actions >= 3
        stopped = ids[done]
        if len(stopped):
            heads = controller.tau[state[stopped]] if depth == task.T else controller.pi[state[stopped], 3:]
            heads = heads / heads.sum(-1, keepdims=True)
            reward[stopped] = (heads * pay[stopped]).sum(-1)
            observations[stopped] = depth
            alive[stopped] = False
        continuing, arms = ids[~done], actions[~done]
        if len(continuing):
            if depth == task.T:
                raise ValueError("Observation after the forced deadline")
            visit = counts[continuing, arms]
            signal = worlds[continuing, arms] + task.sigma * bank["noise"][continuing, arms, visit]
            router = controller.query_selected(state[continuing], arms, signal)
            state[continuing] = draw(router, bank["memory"][continuing, depth])
            counts[continuing, arms] += 1
    if alive.any() or (observations < 1).any() or not np.array_equal(observations, counts.sum(-1)):
        raise ValueError("Mandatory-first/deadline observation accounting failed")
    return dict(reward=reward, observations=observations, utility=reward - task.opportunity * observations)
