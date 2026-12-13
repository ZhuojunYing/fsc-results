"""Packed candidate checkpoints keep numerical recovery within the file quota."""
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import numpy as np


def pack(z):
    f=io.BytesIO();np.savez_compressed(f,**z);return f.getvalue()


def unpack(blob):
    with np.load(io.BytesIO(blob),allow_pickle=False) as f:return {k:f[k] for k in f.files}


def connection(path,binding):
    path=Path(path);db=sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=DELETE');db.execute('PRAGMA synchronous=FULL')
    db.execute('CREATE TABLE IF NOT EXISTS metadata (binding TEXT NOT NULL)')
    rows=db.execute('SELECT binding FROM metadata').fetchall()
    text=json.dumps(binding,sort_keys=True)
    if not rows:db.execute('INSERT INTO metadata VALUES (?)',(text,));db.commit()
    elif rows!=[(text,)]:db.close();raise ValueError('Foreign candidate checkpoint store')
    db.execute('CREATE TABLE IF NOT EXISTS candidates (step INTEGER PRIMARY KEY,weights BLOB NOT NULL,J REAL NOT NULL,level INTEGER NOT NULL)')
    db.commit();return db


def put(path,binding,step,z,J,level):
    with closing(connection(path,binding)) as db:
        blob=pack(z);old=db.execute('SELECT weights FROM candidates WHERE step=?',(step,)).fetchone()
        if old:
            arrays=unpack(old[0])
            for k in z:np.testing.assert_array_equal(arrays[k],z[k])
        else:db.execute('INSERT INTO candidates VALUES (?,?,?,?)',(step,blob,float(J),level));db.commit()


def truncate_and_reevaluate(path,binding,limit,engine,failure_folder):
    with closing(connection(path,binding)) as db:
        # Preserve all discarded candidate snapshots in one failure artifact.
        with closing(sqlite3.connect(Path(failure_folder)/'candidates_before_restore.sqlite3')) as backup:db.backup(backup)
        db.execute('DELETE FROM candidates WHERE step>?',(limit,));db.commit()
        best=None;records=[]
        for step,blob,old in db.execute('SELECT step,weights,J FROM candidates ORDER BY step').fetchall():
            z=unpack(blob);score,certificate=engine.certify(z)
            records.append(dict(step=step,old_J=old,refined_J=score['J'],certificate=certificate))
            db.execute('UPDATE candidates SET J=?,level=? WHERE step=?',(score['J'],engine.level,step))
            if best is None or score['J']>best['J']:best=dict(step=step,z=z,J=score['J'])
        db.commit()
    return best,records
