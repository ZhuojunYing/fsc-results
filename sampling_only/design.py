"""Outcome-independent source slots, complementary folds."""
import numpy as np

from model import adam, io

from model.study import CAPACITIES as KS, SIGMAS as SDS, source_slots
from sampling_only.policy import METHOD, initial_weights

SPLIT_SEED=20261210


def sources():
    return source_slots(range(1,31))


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
    assert (len(slots),len(fits),len(cells))==(24,72,1800)
    assert sum(len(s['train']) for s in slots)==600
    for s in slots:
        assert not set(s['train']) & set(s['heldout'])
        assert len(s['train'])==(75 if s['capacity']=='U' else 15) and len(s['heldout'])==75
        if s['capacity']=='U':
            assert all(sum(rows[i]['K']==K for i in s['train'])==15 for K in KS)
    return slots,fits,cells


def initializer(fit, architecture="features"):
    if architecture == "mlp":
        # Each start gets fresh hidden matrices; matching folds/starts share draws across K and SD.
        seed = np.random.SeedSequence([*fit["perturbation_seed"], 512, 8, 8])
        return initial_weights(architecture, seed)
    z = initial_weights(architecture)
    if fit['start']:
        rng=np.random.default_rng(np.random.SeedSequence(fit['perturbation_seed']))
        for name in ('p', 's'):
            z[name] += rng.normal(0, fit['perturbation_SD'], z[name].shape)
    return z


BANK_ROLES = ("checkpoint_f0", "validation_f0", "checkpoint_f1", "validation_f1", "test")
CHECKPOINTS = adam.checkpoints(6666, (5000, 10000, 20000), 20000)


def plan():
    rows, folds = sources(), split()
    actors, starts, pairs = grid(rows, folds)
    return dict(method=METHOD, sources=rows, split=folds, actors=actors,
                pooled_starts=starts, pooled_transfers=pairs)


def bank_seeds(namespace, index):
    return {role: int(np.random.SeedSequence([namespace, index, i, 911641]).generate_state(1)[0])
            for i, role in enumerate(BANK_ROLES)}


def catalog(registry):
    document = io.read(registry)
    expected = plan()
    for key in ("method", "split", "actors", "pooled_starts", "pooled_transfers"):
        if document.get(key) != expected[key]:
            raise ValueError(f"Source registry differs from the registered protocol in {key}")
    if document["checkpoints"] != CHECKPOINTS or len(document["sources"]) != len(expected["sources"]):
        raise ValueError("Source registry has a different checkpoint schedule or cohort size")
    for row, slot in zip(document["sources"], expected["sources"]):
        if any(row.get(key) != value for key, value in slot.items()):
            raise ValueError("Source registry differs from the planned source order")
        if row["banks"] != bank_seeds(document["namespace"], row["index"]):
            raise ValueError("Source registry differs from the registered bank seeds")
        if row["recipe_sha256"] != document["base_recipe_sha256"]:
            raise ValueError("All source slots must use the same base training recipe")
    return document, {row["index"]: row for row in document["sources"]}


def register(base_dir, cache_dir, output, namespace, base_recipe="configs/model/quadratic_recipe.json"):
    document = plan()
    recipe_path = io.input_path(base_recipe)
    recipe = io.read(recipe_path)
    if (recipe["settings"]["training_worlds"], recipe["settings"]["refresh_training_worlds"],
            recipe["milestones"], recipe["checkpoint_trials"]) != (2048, True, [5000, 10000, 20000], 5000):
        raise ValueError("Use the registered base training bank and cumulative call milestones")
    recipe_digest = io.sha(recipe_path)
    used = set()
    for row in document["sources"]:
        index = row["index"]
        banks = bank_seeds(namespace, index)
        if len(set(banks.values())) != len(banks) or used.intersection(banks.values()):
            raise ValueError("Bank seed collision. Use another namespace before running any fits.")
        used.update(banks.values())
        cache = cache_dir.resolve() / str(index)
        row.update(base_dir=str(base_dir.resolve()), recipe_sha256=recipe_digest, features=str(cache / "frozen.npz"),
                   calibration_receipt=str(cache / "calibration.json"), banks=banks)
    if output.exists():
        raise ValueError("Source registration already exists. Reuse it to preserve seed pairing.")
    io.write(output, dict(document, checkpoints=CHECKPOINTS, namespace=namespace, base_recipe_sha256=recipe_digest))
    return dict(registry=str(output), sources=len(document["sources"]))
