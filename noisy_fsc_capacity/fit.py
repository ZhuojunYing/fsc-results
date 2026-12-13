"""Same-logical-fit 1x/2x/4x milestones; online prefix selection and exact resume."""
import copy
import os
from pathlib import Path
import pickle
import time
import numpy as np
from fsc_results.io import read,write,sha
from noisy_fsc_warmup import direct
from . import model

STANDARD=6666
MILESTONES=(1,2,4)


def decision(gains,threshold=.002):
    if not gains or not np.isfinite(gains).all():raise ValueError('All preregistered probes required')
    return 4 if any(g>threshold for g in gains) else 1


def save_state(folder,state,identity):
    pointer=folder/'resume.json';old=read(pointer)['file'] if pointer.exists() else None;path=folder/('state_b.pkl' if old=='state_a.pkl' else 'state_a.pkl');tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:pickle.dump(dict(identity=identity,state=state),f,protocol=5);f.flush();os.fsync(f.fileno())
    tmp.replace(path);write(pointer,dict(file=path.name,sha256=sha(path)))


def restore(folder,identity):
    pointer=read(folder/'resume.json');path=folder/pointer['file']
    if sha(path)!=pointer['sha256']:raise ValueError('Corrupt optimizer checkpoint')
    with path.open('rb') as f:payload=pickle.load(f)
    if payload['identity']!=identity:raise ValueError('Foreign logical fit, sources, data, optimizer or schedule')
    return payload['state']


def fresh(z):
    s=direct.init(z);s.update(best=None,best_J=None,best_step=None,history=[],milestones={},setup=False,epoch=0,order=None,cursor=0,epoch_loss=0.,batches=0,rng=None,attempts=0);return s


def full(folder,initial,sigma,target,points,identity,frozen=None,imported=None,session_seconds=18000,max_updates=None,standard=STANDARD):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);K=len(initial['stop']);params={k:v.copy() for k,v in initial.items() if frozen is None or k!='router'}
    frozen_G=np.zeros((K,3,8,K)) if frozen is None else np.einsum('rb,mibj->mirj',model.geometry(sigma)[1],model.softmax(frozen,-1))
    binding=dict(identity=identity,sigma=sigma,standard=standard,points=points,initial={k:sha_array(v) for k,v in initial.items()},frozen=sha_array(frozen) if frozen is not None else None,optimizer=dict(rate=.03,beta1=.9,beta2=.999,eps=1e-8),mode='full' if frozen is None else 'heads_only')
    def material(z):return dict(z,router=frozen) if frozen is not None else z
    if (folder/'resume.json').exists():s=restore(folder,binding)
    else:
        if any(folder.iterdir()):raise ValueError('Partial fit without authenticated resume')
        s=fresh(params)
        if imported:
            if frozen is not None:raise ValueError('No donor head initialization')
            s.update(copy.deepcopy(imported));s['setup']=True
        save_state(folder,s,binding)
    value,vg=model.population_kernels(float(sigma),K,frozen is not None);stamp=time.monotonic();vg(s['z'],frozen_G)[0].block_until_ready();s['compile_seconds']+=time.monotonic()-stamp;s['attempts']+=1
    start=time.monotonic();updates=0;wall_base=s['wall_seconds'];points=set(points)
    def commit():s['wall_seconds']=wall_base+time.monotonic()-start;save_state(folder,s,binding)
    if not s['setup']:
        loss=float(value(s['z'],frozen_G));ind=model.population(material(s['z']),sigma)['utility'].mean()
        if abs(-loss-ind)>1e-10:raise ValueError('Initial all512 forward/backward mismatch')
        s['calls']=2;s['setup']=True;commit()
    while True:
        u=s['step']
        if u in points and not any(r['step']==u for r in s['history']):
            J=-float(value(s['z'],frozen_G));s['diagnostic_calls']+=1
            independent=model.population(material(s['z']),sigma)
            if abs(J-independent['utility'].mean())>1e-10:raise ValueError('Independent exact lookup DP mismatch')
            eligible=u>=standard//2+1
            if eligible and (s['best_J'] is None or J>s['best_J']):s.update(best={k:np.asarray(v).copy() for k,v in s['z'].items()},best_J=J,best_step=u)
            s['history'].append(dict(step=u,calls=s['calls'],J=J,reward=float(independent['reward'].mean()),N=float(independent['observations'].mean()),eligible=eligible,wall_seconds=wall_base+time.monotonic()-start))
        if u and u%standard==0 and u//standard in MILESTONES and str(u//standard) not in s['milestones']:
            m=u//standard
            if s['best'] is None:raise ValueError('No eligible selected checkpoint')
            for role,z in (('selected',s['best']),('endpoint',s['z'])):model.save(folder/f'{role}_{m}.npz',material(z),sigma)
            s['milestones'][str(m)]=dict(updates=u,calls=s['calls'],selected_step=s['best_step'],best_J=s['best_J'],endpoint_J=s['history'][-1]['J'])
            write(folder/'milestones.json',s['milestones']);write(folder/'history.json',s['history']);commit()
        if u>=target:break
        if time.monotonic()-start>session_seconds or (max_updates is not None and updates>=max_updates):commit();return False
        stamp=time.monotonic();loss,g=vg(s['z'],frozen_G);check=float(model.population(material(s['z']),sigma)['utility'].mean())
        if abs(-float(loss)-check)>1e-9:raise ValueError('Full population gradient mismatch')
        direct.adam(s,{k:np.asarray(v) for k,v in g.items()},.03);candidate=float(model.population(material(s['z']),sigma)['utility'].mean())
        if not np.isfinite(candidate):raise ValueError('Nonfinite Adam update')
        s['step']+=1;s['calls']+=3;s['gradients']+=1;updates+=1;s['optimization_seconds']+=time.monotonic()-stamp
        if s['step']%10==0:commit()
    commit()
    if s['calls']!=2+3*s['step'] or s['gradients']!=s['step'] or set(s['age'].values())!={s['step']}:raise ValueError('Cumulative objective/gradient/age accounting mismatch')
    write(folder/'history.json',s['history']);return True


def sha_array(a):
    import hashlib
    if a is None:return None
    a=np.asarray(a);return hashlib.sha256(str((a.shape,a.dtype)).encode()+a.tobytes()).hexdigest()


def replay(folder,initial,sigma,data,checkpoint,target_epochs,settings,identity,session_seconds=18000,max_updates=None):
    import jax
    import jax.numpy as jnp
    import optax
    from noisy_fsc_fixed_sampling.training import digest_arrays
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);K=len(initial['stop']);n=len(data['arms']);batch=settings['batch'];standard=settings['epochs']
    binding=dict(identity=identity,initial={k:sha_array(v) for k,v in initial.items()},train_sha256=digest_arrays(data),checkpoint_sha256=digest_arrays(checkpoint),settings=settings,sigma=sigma,mode='lookup_replay')
    optimizer=optax.chain(optax.clip_by_global_norm(settings['gradient_clip']),optax.adam(settings['learning_rate'],b1=.9,b2=.999,eps=1e-8))
    _,vg=model.replay_kernels(K)
    @jax.jit
    def update(z,opt,d,w):
        loss,g=vg(z,d,w);changes,opt=optimizer.update(g,opt,z);return optax.apply_updates(z,changes),opt,loss,optax.global_norm(g)
    if (folder/'resume.json').exists():s=restore(folder,binding)
    else:
        if any(folder.iterdir()):raise ValueError('Partial receiver without authenticated resume')
        s=fresh(initial);s['opt']=jax.tree_util.tree_map(np.asarray,optimizer.init(initial));s['rng']=np.random.default_rng(np.random.SeedSequence([217603020,K,identity['seed']+(1000000 if sigma==6 else 0)])).bit_generator.state
        baseline=float(model.replay_predict(initial,checkpoint,sigma,batch)[:,2].mean());s.update(best=copy.deepcopy(initial),best_J=baseline,best_step=0,history=[dict(step=0,epoch=0,J=baseline)],setup=True);save_state(folder,s,binding)
    z=jax.tree_util.tree_map(jnp.asarray,s['z']);opt=jax.tree_util.tree_map(jnp.asarray,s['opt']);rng=np.random.default_rng();rng.bit_generator.state=s['rng'];start=time.monotonic();base_wall=s['wall_seconds'];updates=0;s['attempts']+=1
    idx=np.minimum(np.arange(batch),n-1);stamp=time.monotonic();update(z,opt,model.replay_data(data,idx,sigma),np.ones(batch))[2].block_until_ready();s['compile_seconds']+=time.monotonic()-stamp
    def commit():
        s.update(z=jax.tree_util.tree_map(np.asarray,z),opt=jax.tree_util.tree_map(np.asarray,opt),rng=copy.deepcopy(rng.bit_generator.state),wall_seconds=base_wall+time.monotonic()-start);save_state(folder,s,binding)
    while s['epoch']<target_epochs:
        if time.monotonic()-start>session_seconds or (max_updates is not None and updates>=max_updates):commit();return False
        if s['order'] is None:s['order']=rng.permutation(n);s['cursor']=0
        real=s['order'][s['cursor']:s['cursor']+batch];idx=np.pad(real,(0,batch-len(real)),mode='edge');weights=np.r_[np.ones(len(real)),np.zeros(batch-len(real))]
        z,opt,loss,norm=update(z,opt,model.replay_data(data,idx,sigma),weights)
        if not np.isfinite([float(loss),float(norm)]).all():raise ValueError('Nonfinite replay gradient')
        s['step']+=1;s['gradients']+=1;s['calls']+=1;updates+=1;s['cursor']+=len(real);s['epoch_loss']+=float(loss);s['batches']+=1
        if s['cursor']==n:
            s['epoch']+=1;s['order']=None;u=s['epoch']
            if u%settings['checkpoint_every']==0 or u%standard==0:
                J=float(model.replay_predict(z,checkpoint,sigma,batch)[:,2].mean());s['diagnostic_calls']+=int(np.ceil(len(checkpoint['arms'])/batch))
                s['history'].append(dict(epoch=u,step=s['step'],J=J,training_loss=s['epoch_loss']/s['batches'],gradient_norm=float(norm),wall_seconds=base_wall+time.monotonic()-start))
                if J>s['best_J']:s.update(best=jax.tree_util.tree_map(lambda v:np.asarray(v).copy(),z),best_J=J,best_step=s['step'])
            if u%standard==0 and u//standard in MILESTONES and str(u//standard) not in s['milestones']:
                m=u//standard
                for role,value in (('selected',s['best']),('endpoint',z)):model.save(folder/f'{role}_{m}.npz',value,sigma)
                s['milestones'][str(m)]=dict(epochs=u,updates=s['step'],calls=s['calls'],selected_step=s['best_step'],best_J=s['best_J'],endpoint_J=s['history'][-1]['J']);write(folder/'milestones.json',s['milestones']);write(folder/'history.json',s['history'])
            s['epoch_loss']=0.;s['batches']=0;commit()
        elif s['step']%10==0:commit()
    commit()
    if s['step']!=target_epochs*int(np.ceil(n/batch)):raise ValueError('Full receiver epoch/update allowance incomplete')
    return True
