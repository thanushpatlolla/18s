"""Full-batch gradients for the pooled two-layer MNIST squared loss."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

RATE = .03


def gradient(params, cov, target):
    u,v=params
    resid=(u@v)@cov-target
    return resid@v.T, u.T@resid


def taylor_gradient(params, origin, g0, cov, target):
    u,v=origin
    du,dv=params[0]-u,params[1]-v
    resid=u@v@cov-target
    dr=(du@v+u@dv)@cov
    return g0[0]+dr@v.T+resid@dv.T, g0[1]+du.T@resid+u.T@dr


def update(params, memory, damping, grads, beta, rate=RATE):
    next_params=[]; next_memory=[]
    for w,z,e,g in zip(params,memory,damping,grads):
        new=beta*z+(1-beta)*(g@g.T)
        values,frame=np.linalg.eigh(new+e*np.eye(len(new)))
        step=-rate*(frame/np.sqrt(values))@frame.T@g
        next_params.append(w+step)
        next_memory.append(new)
    return tuple(next_params), tuple(next_memory)


def frozen_edge(origin, memory, damping, g0, cov, target, beta):
    u,v = origin
    half = []
    for state,e,g in zip(memory,damping,g0):
        state = beta*state + (1-beta)*(g@g.T)
        ev,frame = np.linalg.eigh(state+e*np.eye(len(state)))
        half.append((frame*ev**-.25)@frame.T)
    resid = u@v@cov-target

    def matvec(z):
        du = half[0]@z[:u.size].reshape(u.shape)
        dv = half[1]@z[u.size:].reshape(v.shape)
        dr = (du@v+u@dv)@cov
        hu = dr@v.T+resid@dv.T
        hv = du.T@resid+u.T@dr
        return np.r_[(half[0]@hu).ravel(),(half[1]@hv).ravel()]

    n = u.size+v.size
    op = LinearOperator((n,n),matvec=matvec,dtype=float)
    vals,vec=eigsh(op,k=1,which='LA',v0=np.linspace(1,2,n),tol=1e-10)
    assert np.linalg.norm(matvec(vec[:,0])-vals[0]*vec[:,0]) < 1e-7*vals[0]
    return RATE*vals[0]/2


def mid(a,b):
    return tuple((x+y)/2 for x,y in zip(a,b))
