"""Monte Carlo statistics and categorical sampling."""

import numpy as np


def stats(x):
    x=np.asarray(x,float)
    if not len(x):return dict(n=0,mean=None,SE=None,CI95=None)
    if not np.isfinite(x).all():raise ValueError('Nonfinite diagnostic outcomes')
    mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else 0.
    return dict(n=len(x),mean=mean,SE=se,CI95=[mean-1.96*se,mean+1.96*se])


def draw(prob,u):
    cdf=np.cumsum(prob,-1);cdf[:,-1]=1.;return (u[:,None]>=cdf).sum(-1)
