"""Atomic JSON and file hashes shared by the FSC trainers."""
import csv
import hashlib
import json
import os
import pickle
from pathlib import Path

import numpy as np


def read(path, *, sha256=None):
    if sha256 is not None:
        verify_hash(path, sha256)
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def verify_hash(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Bound file changed: {path}")


def verify(files):
    for path, digest in files.items():
        verify_hash(path, digest)


def write_csv(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_state(folder, state, identity):
    pointer = folder / "resume.json"
    previous = read(pointer)["file"] if pointer.exists() else None
    path = folder / ("state_b.pkl" if previous == "state_a.pkl" else "state_a.pkl")
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        pickle.dump(dict(identity=identity, state=state), stream, protocol=5)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    write(pointer, dict(file=path.name, sha256=sha(path)))


def restore(folder, identity):
    pointer = read(folder / "resume.json")
    if pointer["file"] not in ("state_a.pkl", "state_b.pkl"):
        raise ValueError("Invalid local optimizer checkpoint name")
    path = folder / pointer["file"]
    verify_hash(path, pointer["sha256"])
    with path.open("rb") as stream:
        payload = pickle.load(stream)
    if payload["identity"] != identity:
        raise ValueError("Optimizer checkpoint identity differs from the registered run")
    return payload["state"]


def sha_array(array):
    if array is None:
        return None
    array = np.asarray(array)
    geometry = str((array.shape, array.dtype)).encode()
    return hashlib.sha256(geometry + array.tobytes()).hexdigest()


def digest_arrays(values):
    digest = hashlib.sha256()
    for key in sorted(values):
        array = np.asarray(values[key])
        digest.update(key.encode())
        digest.update(str((array.shape, array.dtype)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def input_path(value, base=None):
    """Resolve explicit asset paths relative to the owning config when appropriate."""
    path = Path(value).expanduser()
    if base is not None and not path.is_absolute():
        path = Path(base) / path
    path = path.resolve()
    if not path.is_file():
        raise ValueError(f"Missing input file {path}. Supply the saved asset or its producing manifest.")
    return path


def arrays(path, *, sha256=None):
    path = input_path(path)
    if sha256 is not None:
        verify_hash(path, sha256)
    with np.load(path, allow_pickle=False) as archive:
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
