"""Batch the initial GK21 mesh. Adaptive subdivision stays with SciPy."""
import numpy as np
from scipy.special import softmax

# Same Gauss 10 / Kronrod 21 rule as scipy.integrate.quad_vec.
POSITIVE = np.array([
    .995657163025808081, .973906528517171720, .930157491355708226,
    .865063366688984511, .780817726586416897, .679409568299024406,
    .562757134668604683, .433395394129247191, .294392862701460198,
    .148874338981631211,
])
NODES = np.r_[POSITIVE, 0., -POSITIVE[::-1]]
HALF_K = np.array([
    .0116946388673718743, .0325581623079647275, .0547558965743519960,
    .0750396748109199528, .0931254545836976055, .109387158802297642,
    .123491976262065851, .134709217311473326, .142775938577060081,
    .147739104901338491,
])
KRONROD = np.r_[HALF_K, .149445554002916906, HALF_K[::-1]]
HALF_G = np.array([.0666713443086881376, .149451349150580593, .219086362515982044,
                   .269266719309996355, .295524224714752870])
GAUSS = np.r_[HALF_G, HALF_G[::-1]]


def initial_mesh(coeff, reward, sigma, points, eps):
    """Return only when the unchanged mesh passes a conservative error check."""
    edges = np.r_[-8., points, 8.]
    total = np.zeros(len(coeff))
    total_error = 0.
    for start in range(0,len(edges)-1,256):
        block = edges[start:start+257]
        center = .5*(block[:-1]+block[1:])
        half = .5*np.diff(block)
        z = center[:,None] + half[:,None]*NODES
        x = (reward+sigma*z)/4
        basis = np.stack((np.ones_like(x),x,x*x-.46875),axis=-1)
        values = softmax(basis@coeff.T,axis=-1)
        values *= (np.exp(-.5*z*z)/np.sqrt(2*np.pi))[:,:,None]
        kronrod = np.einsum('n,bnl->bl',KRONROD,values)
        gauss = np.einsum('n,bnl->bl',GAUSS,values[:,1::2])
        integral = half[:,None]*kronrod
        difference = half*np.max(np.abs(kronrod-gauss),axis=-1)
        deviation = half*np.max(np.einsum('n,bnl->bl',KRONROD,
            np.abs(values-.5*kronrod[:,None,:])),axis=-1)
        ratio = np.divide(200*difference,deviation,out=np.zeros_like(difference),where=deviation>0)
        adjusted = np.where((deviation>0)&(difference>0),
                            deviation*np.minimum(1.,ratio)**1.5,difference)
        rounding = 50*np.finfo(np.float64).eps*np.max(integral,axis=-1)
        total += integral.sum(0)
        total_error += float(np.maximum(adjusted,rounding).sum()+rounding.sum())
    # SciPy subdivides until the error is below eps/8. Include the accumulated
    # roundoff budget here, and require a further twofold margin.
    if np.isfinite(total).all() and total_error <= eps/16:
        return total,total_error,21*(len(edges)-1)
    return None
