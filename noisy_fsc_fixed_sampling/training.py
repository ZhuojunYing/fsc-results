"""Array digest used to authenticate replay optimizer state."""
import numpy as np

def digest_arrays(values):
    import hashlib
    h=hashlib.sha256()
    for key in sorted(values):
        a=np.asarray(values[key]);h.update(key.encode());h.update(str((a.shape,a.dtype)).encode());h.update(a.tobytes())
    return h.hexdigest()
