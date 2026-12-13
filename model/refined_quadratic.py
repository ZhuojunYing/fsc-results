"""Only genuinely missing quadratic bases; differentiable refined integration."""
from pathlib import Path
import time
import numpy as np
from scipy.special import softmax
from model import physical as model
from model import refined_integration as integration


def initial(K,sigma,seed):
    from model import native
    from model import reward_router as routing
    original=routing.initial(native.Task('bandit3',model.COST),K,seed,'quadratic')
    terminal=original.pi[:,3:];terminal=terminal/terminal.sum(-1,keepdims=True)
    router=original.parameters.copy()
    if abs(router.mean(-1)).max()>1e-12:raise ValueError('P0 destination centering differs')
    z=dict(router=router,p=np.zeros((K,3)),stop=np.full(K,np.log(.05/.95)),
           d=np.log(terminal),tau=np.log(original.tau))
    return z


def source(z,sigma,G=None):
    K=len(z['stop']);s=np.exp(-np.logaddexp(0.,-z['stop']));cont=np.exp(-np.logaddexp(0.,z['stop']))
    return model.Source(z['router'],softmax(z['p'],-1),s,cont,softmax(z['d'],-1),softmax(z['tau'],-1),sigma,
        np.full((K,3,8,K),1/K) if G is None else G,
        dict(training_family='Modern P0 quadratic, all512 direct Adam, crossing-aware differentiable Gaussian integration',
             historical_GH_training_bias=False,source_initializer='Exact seed-specific quadratic draw; uniform p, stop=.05; fresh original d/tau'))


def save(path,z):
    path=Path(path);temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as f:np.savez_compressed(f,**z)
    temporary.replace(path)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!=set(('router','p','stop','d','tau')):raise ValueError('Modern quadratic coordinates differ')
        return {k:f[k] for k in f.files}


class Engine:
    save=staticmethod(save)
    def __init__(self,sigma,K):
        import jax
        import jax.numpy as jnp
        if not jax.config.read('jax_enable_x64'):raise ValueError('Float64 required')
        self.sigma=sigma;self.K=K;self.key=None;self.level=0;self.audit=[];self.gradient_checks=0
        def loss(z,nodes,weights):
            G=integration.training_integral(z['router'],nodes,weights,jnp)
            gathered=jnp.stack([G[:,i,model.OBS[:,i],:].transpose(1,0,2) for i in range(3)],1)
            p=jax.nn.softmax(z['p'],-1);s=jax.nn.sigmoid(z['stop']);cont=jax.nn.sigmoid(-z['stop'])
            choice=jnp.asarray(model.PAY)@jax.nn.softmax(z['d'],-1).T
            transition=jnp.einsum('mi,wimn->wmn',p,gathered)
            def step(V,_):return s[None,:]*choice+cont[None,:]*(-model.COST+jnp.einsum('wmn,wn->wm',transition,V)),None
            V,_=jax.lax.scan(jax.checkpoint(step),jnp.asarray(model.PAY)@jax.nn.softmax(z['tau'],-1).T,None,length=29)
            first=jnp.einsum('i,win->wn',p[0],gathered[:,:,0,:])
            return -jnp.mean(-model.COST+jnp.sum(first*V,-1)),G
        self.value_G=jax.jit(loss);self.gradient=jax.jit(jax.value_and_grad(loss,has_aux=True))
        self.integral=jax.jit(lambda router,nodes,weights:integration.training_integral(router,nodes,weights,jnp))

    def ensure(self,z):
        key=model.digest(z['router'])
        if key==self.key:return
        started=time.monotonic()
        for level in range(self.level,3):
            coarse=integration.differentiable_mesh(z['router'],self.sigma,level)
            fine=integration.differentiable_mesh(z['router'],self.sigma,level+1)
            a=np.asarray(self.integral(z['router'],*coarse));b=np.asarray(self.integral(z['router'],*fine))
            tv=float((.5*abs(a-b).sum(-1)).max())
            if tv<=1e-7 and abs(b.sum(-1)-1).max()<1e-10:
                self.level=level;self.mesh=fine;self.coarse=coarse;self.G=b;self.key=key
                self.audit.append(dict(kind='integration_mesh',level=level,max_coarse_fine_TV=tv,
                    nodes_per_row=fine[0].shape[-1],seconds=time.monotonic()-started,extra_optimizer_updates=0,
                    extra_G_integrals=2,extra_objective_evaluations=0))
                return
        raise ValueError('Missing-base all-row differentiable integration did not converge; no optimizer update made')

    def value(self,z):self.ensure(z);return float(self.value_G(z,*self.mesh)[0])
    def evaluate(self,z):
        self.ensure(z);c=source(z,self.sigma,self.G)
        return model.population(c,model.stationary_tables(c))
    def vg(self,z):
        self.ensure(z);(value,G),gradient=self.gradient(z,*self.mesh)
        if self.gradient_checks==0:
            (_,other_G),other=self.gradient(z,*self.coarse)
            error=max(float(abs(np.asarray(gradient[k])-np.asarray(other[k])).max()) for k in gradient)
            if error>1e-5:raise ValueError('Missing-base coarse/fine Gaussian gradient mismatch')
            self.audit.append(dict(kind='independent_integration_gradient_refinement',max_abs_error=error,
                diagnostic_gradient_calls=1,charged_optimizer_gradient_calls=1,extra_optimizer_updates=0))
            self.gradient_checks+=1
        return value,gradient
    def telemetry(self,z,step=None):
        self.ensure(z);out=dict(quadrature_level=self.level,nodes_per_row=self.mesh[0].shape[-1],
            coefficient_norm=float(np.linalg.norm(z['router'])),initial_arm=softmax(z['p'][0]).tolist())
        if step in (0,3334,6666,13332,26664):
            c=source(z,self.sigma,self.G);_,certificate=integration.certify(c)
            if max(abs(x) for x in certificate['historical_kernel_error'].values())>1e-5:
                raise ValueError('Source objective certificate failed; retain failure, do not lock this fit')
            self.audit.append(dict(kind='independent_adaptive_all_row_audit',step=step,certificate=certificate,
                diagnostic_only=True,extra_optimizer_updates=0))
            out['adaptive_certificate']=certificate
        return out
