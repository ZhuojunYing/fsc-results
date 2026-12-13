"""Replay minibatch optimizer, selection and continuation."""
import copy
from pathlib import Path
import time
import numpy as np
from model import lookup as model
from model.io import read, write, save_state, restore, sha_array
from model.adam import init
from model.schedules import MILESTONES
from memory_only import closed_loop, replay as replay_data

def fresh(z):
    state = init(z)
    state.update(best=None, best_J=None, best_step=None, history=[], milestones={}, setup=False,
                 epoch=0, order=None, cursor=0, epoch_loss=0., batches=0, rng=None, attempts=0)
    return state


def replay(folder, initial, sigma, data, checkpoint, target_epochs, settings, identity,
           session_seconds=18000, max_updates=None, family="L"):
    import jax
    import jax.numpy as jnp
    import optax
    from model.io import digest_arrays
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);K=len(initial['stop']);n=len(data['arms']);batch=settings['batch'];standard=settings['epochs']
    binding=dict(identity=identity,initial={k:sha_array(v) for k,v in initial.items()},train_sha256=digest_arrays(data),checkpoint_sha256=digest_arrays(checkpoint),settings=settings,sigma=sigma,mode='quadratic_replay' if family == 'Q' else 'lookup_replay')
    optimizer=optax.chain(optax.clip_by_global_norm(settings['gradient_clip']),optax.adam(settings['learning_rate'],b1=.9,b2=.999,eps=1e-8))
    _,vg=replay_data.replay_kernels(K, family)
    @jax.jit
    def update(z,opt,d,w):
        loss,g=vg(z,d,w);changes,opt=optimizer.update(g,opt,z);return optax.apply_updates(z,changes),opt,loss,optax.global_norm(g)
    if (folder/'resume.json').exists():s=restore(folder,binding)
    else:
        if any(folder.iterdir()):raise ValueError('Partial receiver without authenticated resume')
        s=fresh(initial);s['opt']=jax.tree_util.tree_map(np.asarray,optimizer.init(initial));s['rng']=np.random.default_rng(np.random.SeedSequence([217603020,K,identity['seed']+(1000000 if sigma==6 else 0)])).bit_generator.state
        baseline=float(replay_data.replay_predict(initial,checkpoint,sigma,batch,family)[:,2].mean());s.update(best=copy.deepcopy(initial),best_J=baseline,best_step=0,history=[dict(step=0,epoch=0,J=baseline)],setup=True);save_state(folder,s,binding)
    z=jax.tree_util.tree_map(jnp.asarray,s['z']);opt=jax.tree_util.tree_map(jnp.asarray,s['opt']);rng=np.random.default_rng();rng.bit_generator.state=s['rng'];start=time.monotonic();base_wall=s['wall_seconds'];updates=0;s['attempts']+=1
    idx=np.minimum(np.arange(batch),n-1);stamp=time.monotonic();update(z,opt,replay_data.replay_data(data,idx,sigma,family),np.ones(batch))[2].block_until_ready();s['compile_seconds']+=time.monotonic()-stamp
    def commit():
        s.update(z=jax.tree_util.tree_map(np.asarray,z),opt=jax.tree_util.tree_map(np.asarray,opt),rng=copy.deepcopy(rng.bit_generator.state),wall_seconds=base_wall+time.monotonic()-start);save_state(folder,s,binding)
    while s['epoch']<target_epochs:
        if time.monotonic()-start>session_seconds or (max_updates is not None and updates>=max_updates):commit();return False
        if s['order'] is None:s['order']=rng.permutation(n);s['cursor']=0
        real=s['order'][s['cursor']:s['cursor']+batch];idx=np.pad(real,(0,batch-len(real)),mode='edge');weights=np.r_[np.ones(len(real)),np.zeros(batch-len(real))]
        z,opt,loss,norm=update(z,opt,replay_data.replay_data(data,idx,sigma,family),weights)
        if not np.isfinite([float(loss),float(norm)]).all():raise ValueError('Nonfinite replay gradient')
        s['step']+=1;s['gradients']+=1;s['calls']+=1;updates+=1;s['cursor']+=len(real);s['epoch_loss']+=float(loss);s['batches']+=1
        if s['cursor']==n:
            s['epoch']+=1;s['order']=None;u=s['epoch']
            if u%settings['checkpoint_every']==0 or u%standard==0:
                J=float(replay_data.replay_predict(z,checkpoint,sigma,batch,family)[:,2].mean());s['diagnostic_calls']+=int(np.ceil(len(checkpoint['arms'])/batch))
                s['history'].append(dict(epoch=u,step=s['step'],J=J,training_loss=s['epoch_loss']/s['batches'],gradient_norm=float(norm),wall_seconds=base_wall+time.monotonic()-start))
                if J>s['best_J']:s.update(best=jax.tree_util.tree_map(lambda v:np.asarray(v).copy(),z),best_J=J,best_step=s['step'])
            if u%standard==0 and u//standard in MILESTONES and str(u//standard) not in s['milestones']:
                m=u//standard
                for role, value in (("selected", s["best"]), ("endpoint", z)):
                    path = folder / f"{role}_{m}.npz"
                    if family == "Q":
                        closed_loop.save(path, value)
                    else:
                        model.save(path, value, sigma)
                s['milestones'][str(m)]=dict(epochs=u,updates=s['step'],calls=s['calls'],selected_step=s['best_step'],best_J=s['best_J'],endpoint_J=s['history'][-1]['J']);write(folder/'milestones.json',s['milestones']);write(folder/'history.json',s['history'])
            s['epoch_loss']=0.;s['batches']=0;commit()
        elif s['step']%10==0:commit()
    commit()
    if s['step']!=target_epochs*int(np.ceil(n/batch)):raise ValueError('Full receiver epoch/update allowance incomplete')
    return True
