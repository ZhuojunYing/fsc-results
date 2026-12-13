"""Same-logical-fit 1x/2x/4x milestones; online prefix selection and exact resume."""
import copy
from pathlib import Path
import time
import numpy as np
from model.io import write, save_state, restore, sha_array
from model.schedules import STANDARD, MILESTONES, decision
from model import adam as direct
from model import lookup as model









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
