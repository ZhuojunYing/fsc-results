"""Outcome-independent source slots, complementary folds and Z-only work grid."""
import numpy as np

KS=(4,8,16,32)
SDS=(4.,6.)
SPLIT_SEED=20261210


def sources():
    return [dict(index=i,sigma=sd,K=K,seed=s,nominal_seed=s,actual_rng_seed=s)
        for i,(sd,K,s) in enumerate((sd,K,s) for sd in SDS for K in KS for s in range(1,31))]


def split():
    p=np.random.default_rng(SPLIT_SEED).permutation(np.arange(1,31)).tolist()
    return dict(seed=SPLIT_SEED,permutation=p,folds=[dict(fold=f,train=p[15*f:15*(f+1)],
        test=p[15*(1-f):15*(2-f)]) for f in (0,1)],shared_slot_permutation=True)


def grid(rows,folds):
    slots=[];fits=[];cells=[]
    for sd in SDS:
        for f in folds['folds']:
            for capacity in (*KS,'U'):
                train=[r['index'] for r in rows if r['sigma']==sd and r['seed'] in f['train'] and (capacity=='U' or r['K']==capacity)]
                heldout=[r['index'] for r in rows if r['sigma']==sd and r['seed'] in f['test']]
                slot=dict(index=len(slots),sigma=sd,fold=f['fold'],capacity=capacity,train=train,heldout=heldout)
                slots.append(slot)
                for start in range(3):
                    fits.append(dict(index=len(fits),actor=slot['index'],sigma=sd,fold=f['fold'],capacity=capacity,start=start,
                        perturbation_seed=[SPLIT_SEED,f['fold'],start,713821],perturbation_SD=0. if start==0 else .1))
                for i in heldout:
                    cells.append(dict(index=len(cells),actor=slot['index'],target=i,sigma=sd,fold=f['fold'],
                        donor_K=capacity,target_K=rows[i]['K'],seed=rows[i]['seed'],mode='Z'))
    assert (len(slots),len(fits),len(cells))==(20,60,1200)
    assert sum(len(s['train']) for s in slots)==480
    for s in slots:
        assert not set(s['train']) & set(s['heldout'])
        assert len(s['train'])==(60 if s['capacity']=='U' else 15) and len(s['heldout'])==60
        if s['capacity']=='U':
            assert all(sum(rows[i]['K']==K for i in s['train'])==15 for K in KS)
    return slots,fits,cells


def initializer(old,fit):
    original=old.features.initial_weights();z={k:np.asarray(v).copy() for k,v in original.items()}
    if fit['start']:
        rng=np.random.default_rng(np.random.SeedSequence(fit['perturbation_seed']))
        for key in ('p','s'):z[key]+=rng.normal(0,fit['perturbation_SD'],z[key].shape)
    return z


def pilots(fits):
    return [r['index'] for r in fits if r['sigma']==4. and r['fold']==0 and r['capacity'] in (4,'U') and r['start']==0]
