"""Numerical distinct-row diagnostic used by the closed-loop model."""
import numpy as np

def distinct(a,tolerance=1e-10):
    representatives=[]
    for row in a:
        if not representatives or np.all(np.max(np.abs(np.asarray(representatives)-row),axis=-1)>tolerance):
            representatives.append(row)
    return len(representatives)
