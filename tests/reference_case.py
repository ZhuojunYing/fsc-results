"""Deterministic synthetic equivalence case; no archived results are used."""
import argparse
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace

import jax
import numpy as np

from model import native as core, quadratic
from model import reward_router as routing
from model.historical import tabu
from model import lookup, training as fit, io
from memory_only import sources as streams, replay as replay_ops, training as memory_fit
from memory_only import closed_loop as closed, closed_loop_training as closed_training
from model.routers import Controller, factor
from model import integration
from sampling_only import design, training as kernel
from sampling_only import transfer, features
from model import adam as direct
from model import occupancy
from model.io import read

def collect():
    out = {}
    def put(prefix, values):
        for name, val in values.items():
            out[prefix + name] = np.asarray(val)
    def pack(c):
        return dict(pi=c.pi, q=c.q, tau=c.tau, parameters=c.parameters)
    t = quadratic.Task('bandit3', .01, 30, sigma=4., quadrature_order=128)
    worlds,_ = occupancy.population(t)
    c = quadratic.initial(t, 2, 7)
    put('quadratic_',pack(c))
    zero = quadratic.initial(quadratic.Task('bandit3', .01, 30, sigma=0., quadrature_order=128), 2, 7)
    put('zero_',pack(zero))
    put('task_',dict(worlds=worlds, normalization=t.reward_norm,
        first=core.action_table(t,c,0), deadline=core.action_table(t,c,30)))
    z, ref, _ = routing.coordinates(c, 1e-8)
    masks = routing.masks_for(c)
    loss, g = quadratic.functions(t,2,worlds)['full_vg'](z,ref,masks)
    put('native_grad_',dict(value=loss, **{str(i):v for i,v in enumerate(g)}))
    for name, fn in [('forward_',core.forward),('independent_',core.forward_reference)]:
        result=fn(t,c,worlds)
        put(name,{k:result[k] for k in ('reward','observations','utility','stop_time_distribution')})
    rng=np.random.default_rng(9824);n=29
    rows=quadratic.simulate(t,c,worlds[:n],rng.normal(size=(n,31,3)),rng.random((n,31)),rng.random((n,31)))
    put('sim_', {k:[row[k] for row in rows] for k in rows[0]})
    source=Controller(c.pi,c.parameters,c.tau,'quadratic',4.,q_override=c.q)
    cc=source.query_selected(np.array([0,1,1,0]),np.array([0,1,2,2]),np.array([-123.,0.,123.,3.9]))
    out['selected_rows']=cc
    for tolerance in (1e-10,1e-11):
        G,_=integration.adaptive(source,eps=tolerance)
        out['adaptive_'+str(tolerance)]=G
    settings=dict(task='bandit3', K=2, coordinates='native', plan_moves=2,plans_per_move=3,
       coupled_node_probability=.3,coupled_deadline_probability=.3,eta=.2,local_move_probability=.5,
       tie_tolerance=1e-12,protection_steps=2,joint_steps=2,tabu_length=2,node_tabu_tenure=1,
       boundary_logit_floor=1e-8, learning_rate=.03, training_world_seed=918,training_worlds=16,
       refresh_training_worlds=True,chunk=8)
    initial_bank,_=core.training_bank(t,settings)
    budget=tabu.AtomicBudget(120,500)
    oracle=core.Oracle(t,c,initial_bank,settings,budget,kernels=quadratic.functions(t,2,initial_bank,8))
    state=tabu.new_state(c,7,settings);core.initialize_training_bank(state,oracle)
    history=[]
    def record(s,o):
        history.append((s['stage'],s['move'],s['pool_index'],o.budget.values,o.budget.gradients))
        masks=s.get('adam')
        if masks is not None:
            for group in ('m','v','masks'):
                put(f'optimizer_{len(history)}_{group}_',{str(i):v for i,v in enumerate(masks[group])})
    out['native_reason']=np.asarray(quadratic.run_function()(state,oracle,record,max_microsteps=40))
    out['native_trace']=np.asarray(json.dumps(history))
    out['native_trials']=np.asarray(json.dumps([{k:r[k] for k in ('plan','chosen_candidate','local_proposal','installed','scope','successful_escape')} for r in state['trials']],sort_keys=True))
    out['native_refresh']=np.asarray([r['worlds_sha256'] for r in state['training_banks']])
    put('native_final_',pack(oracle.best))
    obs=occupancy.evaluate(t,source)
    put('decoder_', {k:obs[k] for k in ('b_ord','ordinary_mass','ordinary_defined','termination')})
    arm,stop=zip(*(features.features(b,worlds,t.reward_norm,t.sigma)[:2] for b in obs['b_ord']))
    data=dict(arm=np.asarray(arm), stop=np.asarray(stop), worlds=worlds)
    put('features_',data)
    old=SimpleNamespace(population=occupancy.population,features=features)
    weights=features.initial_weights()
    p=kernel.Pool(old,t,[(source,data),(source,data)])
    adam=direct.init(weights)
    for i in range(3):
        value,grad=p.vg(adam['z'])
        put(f'pooled_{i}_',dict(value=value,**grad))
        direct.adam(adam,grad,.03)
    put('actor_',adam['z'])
    candidate,table=transfer.tables(old,source,data,adam['z'])
    put('transfer_',dict(pi=candidate.pi,G=candidate.q,tau=candidate.tau, first=table['first']))
    put('transfer_RNJ_',transfer.forward(t,candidate,table['first'],worlds)['population'])
    out['folds']=np.asarray(json.dumps(design.split(),sort_keys=True))
    for sd in (4.,6.):
        z=lookup.initial(sd,2,7)
        put(f'lookup{sd:g}_',z)
        edges,masses=lookup.geometry(sd)
        put(f'bins{sd:g}_',dict(edges=edges,masses=masses,bins=lookup.bins(np.r_[edges-1e-12,edges,edges+1e-12],sd)))
    s,p,d=factor(c.pi)
    native_source=SimpleNamespace(sigma=4.,p=p,stop=c.pi[:,3:].sum(-1),d=d,tau=c.tau,
       z=pack(c),query_selected=source.query_selected)
    generated=streams.generate(streams.exogenous(7,4.,321,456),native_source)
    put('histories_',generated)
    bank={k:generated[k] for k in ('arms','signals','bins','payoffs')}
    initial=lookup.initial(4.,2,7,receiver=True)
    put('receiver_',initial)
    put('replay_',replay_ops.replay_numpy(initial,bank,4.))
    idx=np.array([0,1,2,2]);replay_loss,replay_g=replay_ops.replay_kernels(2)[1](initial,replay_ops.replay_data(bank,idx,4.),np.array([1.,1.,1.,0.]))
    put('replay_grad_',dict(value=replay_loss,**replay_g))
    f=closed.Sampling(np.broadcast_to(p,(29,2,3)),p[0])
    put('closed_',closed.population(closed.make(initial,4.,'L'),f))
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        paths=[root/'lookup',root/'lookup_resumed']
        def run_full(path, **kw): return fit.full(path,lookup.initial(4.,2,7),4.,3,[0,1,2,3],{'seed':7},standard=3,**kw)
        assert run_full(paths[0])
        assert not run_full(paths[1],max_updates=1)
        assert run_full(paths[1])
        def snapshot(path):
            pointer=read(path/'resume.json')
            with (path/pointer['file']).open('rb') as stream:
                return pickle.load(stream)['state']
        for label,path in zip(('joint','resumed'),paths):
            final=snapshot(path)
            out[label+'_counters']=np.array([final[k] for k in ('step','calls','gradients','best_step')])
            for key in ('z','m','v','age'):
                put(label+'_'+key+'_',final[key])
            selected,_=lookup.load(path/'selected_1.npz')
            put(label+'_selected_',selected)
        replay_config=dict(batch=4,epochs=2,learning_rate=.003,gradient_clip=10.,checkpoint_every=1)
        replay_run=root/'replay'
        assert not memory_fit.replay(replay_run,initial,4.,bank,bank,2,replay_config,{'seed':7},max_updates=1)
        assert memory_fit.replay(replay_run,initial,4.,bank,bank,2,replay_config,{'seed':7})
        rs=snapshot(replay_run)
        out['replay_counters']=np.array([rs[k] for k in ('step','calls','epoch','best_step')])
        put('replay_trained_',rs['z'])
        for i, val in enumerate(jax.tree_util.tree_leaves(rs['opt'])):
            out[f'replay_optimizer_{i}']=np.asarray(val)
        raw=root/'quadratic.npz';c.save(raw)
        put('roundtrip_quadratic_',pack(quadratic.QuadraticController.load(raw)))
        cpath=root/'closed';closed_training.run(cpath,initial,4.,'L',f,2,{'seed':7},standard=2)
        cs=snapshot(cpath)
        out['closed_counters']=np.array([cs[k] for k in ('step','calls','gradients','best_step')])
        put('closed_trained_',cs['z'])
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    np.savez_compressed(args.output,**collect())
