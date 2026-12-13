"""Separate the ordinary joint head into stop, conditional arm and choice probabilities."""
import numpy as np


def factor(pi):
    sample=pi[:,:3].sum(-1);stop=pi[:,3:].sum(-1)
    p=np.divide(pi[:,:3],sample[:,None],out=np.full_like(pi[:,:3],1/3),where=sample[:,None]>0)
    d=np.divide(pi[:,3:],stop[:,None],out=np.full_like(pi[:,3:],1/3),where=stop[:,None]>0)
    return stop,p,d
