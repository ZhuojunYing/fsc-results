"""Differentiable integrated population dynamic programming."""
import numpy as np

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
            from model.neural_router import routing_probabilities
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
