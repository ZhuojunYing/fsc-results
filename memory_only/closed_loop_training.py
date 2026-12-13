"""Same-fit calibrated Adam, certified anchors and accounted numerical rollback."""
import copy
import pickle
from pathlib import Path
import time
import numpy as np
from model.io import read,write,sha
from memory_only.training import fresh
from model.io import restore, save_state
from model.adam import adam
from memory_only.closed_loop_schedule import POINTS
from memory_only import closed_loop as model
from memory_only import closed_loop_numerics as numerics
from memory_only import closed_loop_checkpoints as checkpoints

STANDARD=6666
CERT_POINTS=set([0,3334,6666,13332,26664,*range(1000,26665,1000)])


def anchor(folder,s,binding):
    old=read(folder/'certified.json')['file'] if (folder/'certified.json').exists() else None
    name='certified_b.pkl' if old=='certified_a.pkl' else 'certified_a.pkl'
    path=folder/name;temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:pickle.dump(dict(identity=binding,state=s),f,protocol=5)
    temp.replace(path);write(folder/'certified.json',dict(file=name,sha256=sha(path),step=s['step']))


def recovered(folder,binding):
    pointer=read(folder/'certified.json');path=folder/pointer['file']
    if sha(path)!=pointer['sha256']:raise ValueError('Certified optimizer anchor changed')
    with path.open('rb') as f:payload=pickle.load(f)
    if payload['identity']!=binding:raise ValueError('Foreign certified optimizer anchor')
    return payload['state']


def run(folder, initial, sigma, family, frozen, target, identity, standard=STANDARD,
        session_seconds=18000, max_updates=None, engine=None, learning_rate=.03):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);model.validate(initial,family,frozen.K)
    points=sorted(set(POINTS)|{standard//2+1,standard,2*standard,4*standard}|CERT_POINTS)
    certificates=set(CERT_POINTS)|{0,standard//2+1,standard,2*standard,4*standard}
    binding=dict(identity=identity,initial={k:model.digest(v) for k,v in initial.items()},sigma=sigma,family=family,
        sampling=frozen.hashes(),standard=standard,optimizer=dict(rate=learning_rate,beta1=.9,beta2=.999,eps=1e-8),
        integration=numerics.integration_version(family),points=points,certificate_points=sorted(certificates))
    if (folder/'resume.json').exists():s=restore(folder,binding)
    else:
        if any(folder.iterdir()):raise ValueError('Unbound partial receiving fit; preserve for review')
        s=fresh(initial);s.update(attempted_calls=0,attempted_gradients=0,minimum_level=0,gradient_norms={},update_norms={},numeric_restores=[],
            integration_summary=dict(mesh_checks=0,max_row_TV=0.,extra_G_integrals=0,seconds=0.,diagnostic_gradient_calls=0),
            certificates=[],compile_gradient_calls=0,certified_steps=[],discarded_work_seconds=0.)
        save_state(folder,s,binding)
    engine=numerics.Engine(sigma,family,frozen,s['minimum_level']) if engine is None else engine
    started=time.monotonic();wall=s['wall_seconds'];first_step=s['step'];compiled=False
    def commit():
        s['wall_seconds']=wall+time.monotonic()-started;s['minimum_level']=max(engine.minimum_level,engine.level)
        save_state(folder,s,binding);write(folder/'history.json',s['history']);write(folder/'milestones.json',s['milestones'])
    def drain():
        for a in engine.audit:
            dst=s['integration_summary']
            if a['kind']=='mesh':
                dst['mesh_checks']+=1;dst['max_row_TV']=max(dst['max_row_TV'],a['max_row_TV'])
                dst['extra_G_integrals']+=a['extra_G_integrals'];dst['seconds']+=a['seconds']
            else:dst['diagnostic_gradient_calls']+=a.get('diagnostic_gradient_calls',0)
        engine.audit.clear()
    while True:
        iteration_started=time.monotonic()
        try:
            if not compiled:
                stamp=time.monotonic();s['compile_gradient_calls']+=1
                engine.vg(s['z']);s['compile_seconds']+=time.monotonic()-stamp;compiled=True
            if not s['setup']:
                s['attempted_calls']+=1;value=engine.value(s['z'])
                s['attempted_calls']+=1;truth=engine.metrics(s['z'])
                s['calls']=2;s['setup']=True
                if abs(float(value)+truth['J'])>1e-10:raise numerics.NumericalFailure('Initial receiving AD/forward mismatch')
            u=s['step']
            if u in points and not any(r['step']==u for r in s['history']):
                ev=engine.metrics(s['z']);s['diagnostic_calls']+=1;eligible=u>=standard//2+1
                if eligible and (s['best_J'] is None or ev['J']>s['best_J']):
                    s.update(best=copy.deepcopy(s['z']),best_J=ev['J'],best_step=u)
                if eligible:checkpoints.put(folder/'candidates.sqlite3',binding,u,s['z'],ev['J'],engine.level)
                s['history'].append(dict(step=u,calls=s['calls'],attempted_calls=s['attempted_calls'],**ev,eligible=eligible,
                    gradients=s['gradient_norms'],updates=s['update_norms'],
                    parameter_norms={k:float(np.linalg.norm(v)) for k,v in s['z'].items()},wall_seconds=wall+time.monotonic()-started))
            if u in certificates and u not in s['certified_steps']:
                print(f'Receiver {family} SD{sigma:g} K{frozen.K}: certifying update {u}/{target}; calls={s["calls"]}',flush=True)
                stamp=time.monotonic();ev,cert=engine.certify(s['z'])
                entry=dict(step=u,endpoint=cert)
                if s['best'] is not None:
                    identical=all(np.array_equal(s['best'][k],s['z'][k]) for k in model.KEYS)
                    best,bc=(ev,cert) if identical else engine.certify(s['best'])
                    if abs(best['J']-s['best_J'])>1e-10:raise numerics.NumericalFailure('Selected prefix objective changed')
                    entry['selected']=bc
                s['certificates'].append(entry);s['certified_steps'].append(u)
                s['diagnostic_seconds']+=time.monotonic()-stamp
                print(f'Receiver {family} update {u}: certified J={ev["J"]:.8f}; attempted calls={s["attempted_calls"]}',flush=True)
            if u and u%standard==0 and u//standard in (1,2,4) and str(u//standard) not in s['milestones']:
                m=u//standard
                if s['best'] is None or u not in s['certified_steps']:raise ValueError('No certified eligible selected model')
                for role,z in (('selected',s['best']),('endpoint',s['z'])):model.save(folder/f'{role}_{m}.npz',z)
                write(folder/f'certificate_{m}.json',s['certificates'][-1])
                s['milestones'][str(m)]=dict(updates=u,calls=s['calls'],attempted_calls=s['attempted_calls'],
                    selected_step=s['best_step'],best_J=s['best_J'],endpoint_J=engine.metrics(s['z'])['J'])
            if u in s['certified_steps']:
                # Save the certified optimizer state with its selected prefix checkpoint.
                drain();commit();anchor(folder,s,binding)
            if u>=target:break
            if time.monotonic()-started>session_seconds or (max_updates is not None and u-first_step>=max_updates):
                drain();commit();return False
            stamp=time.monotonic()
            s['attempted_calls']+=1;s['attempted_gradients']+=1;value,g=engine.vg(s['z'])
            s['attempted_calls']+=1;truth=engine.metrics(s['z'])
            if abs(float(value)+truth['J'])>1e-9:raise numerics.NumericalFailure('Receiving AD/independent forward mismatch')
            before={k:v.copy() for k,v in s['z'].items()};adam(s,g,learning_rate)
            s['attempted_calls']+=1;candidate=engine.metrics(s['z'])
            if not np.isfinite(candidate['J']):raise numerics.NumericalFailure('Nonfinite receiving candidate')
            s['step']+=1;s['calls']+=3;s['gradients']+=1
            s['gradient_norms']={k:float(np.linalg.norm(v)) for k,v in g.items()}
            s['update_norms']={k:float(np.linalg.norm(s['z'][k]-v)) for k,v in before.items()}
            s['optimization_seconds']+=time.monotonic()-stamp
            if s['step']%10==0:drain();commit()
        except numerics.NumericalFailure as exc:
            drain()
            s['discarded_work_seconds']+=time.monotonic()-iteration_started
            failure=folder/'numerical_failures'/str(time.time_ns());failure.mkdir(parents=True)
            model.save(failure/'failed_weights.npz',s['z'])
            with (failure/'failed_optimizer.pkl').open('wb') as f:pickle.dump(dict(identity=binding,state=s),f,protocol=5)
            write(failure/'report.json',dict(error=str(exc),step=s['step'],attempted_calls=s['attempted_calls'],
                sampling_hashes=frozen.hashes(),family=family,level=engine.level,tolerance_relaxed=False))
            physical=s['attempted_calls'];restores=copy.deepcopy(s['numeric_restores'])
            totals={k:copy.deepcopy(s[k]) for k in ('attempted_gradients','compile_seconds','compile_gradient_calls','optimization_seconds','diagnostic_seconds','diagnostic_calls','integration_summary','discarded_work_seconds')}
            try:engine.refine()
            except numerics.NumericalFailure:
                drain();commit();raise
            level=engine.minimum_level
            if (folder/'certified.json').exists():s=recovered(folder,binding)
            elif s['step']==0:
                s=fresh(initial);s.update(attempted_calls=physical,attempted_gradients=0,minimum_level=level,gradient_norms={},update_norms={},
                    numeric_restores=[],integration_summary=dict(mesh_checks=0,max_row_TV=0.,extra_G_integrals=0,seconds=0.,diagnostic_gradient_calls=0),
                    certificates=[],compile_gradient_calls=0,certified_steps=[],discarded_work_seconds=0.)
            else:raise numerics.NumericalFailure('No certified receiving optimizer anchor exists; fit is blocked')
            s.update(totals);s['attempted_calls']=physical;s['minimum_level']=level
            if (folder/'candidates.sqlite3').exists():
                stamp=time.monotonic()
                best,recomputed=checkpoints.truncate_and_reevaluate(folder/'candidates.sqlite3',binding,s['step'],engine,failure)
                s['diagnostic_seconds']+=time.monotonic()-stamp
                write(failure/'refined_candidate_scores.json',recomputed)
                s['diagnostic_calls']+=len(recomputed)
                if best is not None:s.update(best=best['z'],best_J=best['J'],best_step=best['step'])
            s['numeric_restores']=restores+[dict(failure=str(failure),restored_step=s['step'],minimum_level=level,attempted_calls=physical)]
            engine.key=None;compiled=False;commit()
    drain();commit()
    if s['calls']!=2+3*s['step'] or s['gradients']!=s['step'] or set(s['age'].values())!={s['step']}:
        raise ValueError('Receiving successful-update ledger or Adam ages differ')
    if frozen.hashes()!=binding['sampling']:raise ValueError('Frozen sampling table changed')
    return True
