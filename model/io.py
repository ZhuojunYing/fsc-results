"""Atomic JSON and file hashes shared by the FSC trainers."""
import hashlib
import json
import os
import pickle
import numpy as np
from pathlib import Path

def read(path):return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def verify(files):
    for path,digest in files.items():
        if sha(path)!=digest:raise ValueError('Bound file changed: '+str(path))


def save_state(folder,state,identity):
    pointer=folder/'resume.json';old=read(pointer)['file'] if pointer.exists() else None;path=folder/('state_b.pkl' if old=='state_a.pkl' else 'state_a.pkl');tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:pickle.dump(dict(identity=identity,state=state),f,protocol=5);f.flush();os.fsync(f.fileno())
    tmp.replace(path);write(pointer,dict(file=path.name,sha256=sha(path)))


def restore(folder,identity):
    pointer=read(folder/'resume.json')
    if pointer['file'] not in ('state_a.pkl','state_b.pkl'):raise ValueError('Invalid local optimizer checkpoint name')
    path=folder/pointer['file']
    if sha(path)!=pointer['sha256']:raise ValueError('Corrupt optimizer checkpoint')
    with path.open('rb') as f:payload=pickle.load(f)
    if payload['identity']!=identity:raise ValueError('Foreign logical fit, sources, data, optimizer or schedule')
    return payload['state']


def sha_array(a):
    import hashlib
    if a is None:return None
    a=np.asarray(a);return hashlib.sha256(str((a.shape,a.dtype)).encode()+a.tobytes()).hexdigest()


def digest_arrays(values):
    import hashlib
    h=hashlib.sha256()
    for key in sorted(values):
        a=np.asarray(values[key]);h.update(key.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()


def input_path(value, base=None):
    """Resolve explicit asset paths relative to the owning config when appropriate."""
    path = Path(value).expanduser()
    if base is not None and not path.is_absolute():
        path = Path(base) / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Missing input file {path}. Supply the saved asset or its producing manifest.")
    return path


def arrays(path):
    with np.load(input_path(path), allow_pickle=False) as archive:
        return {name: archive[name].copy() for name in archive.files}


def save_arrays(path, **values):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **values)
    temporary.replace(path)


def open_run(path, identity, resume=False):
    """Bind a fresh output directory or explicitly resume a trusted local run."""
    path = Path(path).resolve()
    marker = path / "run.json"
    if resume:
        if not marker.is_file() or read(marker) != identity:
            raise ValueError("Cannot resume: local run identity differs or run.json is missing")
    else:
        if path.exists():
            raise ValueError(f"Output exists at {path}. Use a new path, or --resume for a trusted local run.")
        path.mkdir(parents=True)
        write(marker, identity)
    return path
