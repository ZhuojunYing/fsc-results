"""Atomic JSON and file hashes shared by the FSC trainers."""
import hashlib
import json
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
