"""MNIST quartic: checkpoint-only central flow and forecasts of its midpoint error."""
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import eigsh, LinearOperator

HERE = Path(__file__).resolve().parent
import mnist

DIMS = ((10,16),(16,49))
N = 944


def parts(x):
    return x[..., :160].reshape(x.shape[:-1]+DIMS[0]), x[..., 160:].reshape(x.shape[:-1]+DIMS[1])


def pack(x,y):
    return np.concatenate([x.reshape(x.shape[:-2]+(-1,)),y.reshape(y.shape[:-2]+(-1,))],axis=-1)


EXTRA_SEEDS = (773,797,809,827,853,877)


def hessian(w,c,t):
    u,v=parts(w)
    r=u@v@c-t
    vc=v@c
    def hv(z):
        a,b=parts(z)
        j=a@vc+u@(b@c)
        return pack(j@v.T+r@b.swapaxes(-1,-2),u.T@j+a.swapaxes(-1,-2)@r)
    return hv


def apply(mats,z):
    a,b=parts(z)
    return pack(mats[0]@a,mats[1]@b)


def powers(states,d):
    values,frames=zip(*(np.linalg.eigh(v+e*np.eye(len(v))) for v,e in zip(states,d)))
    def power(p):
        return tuple((u*(s**p))@u.T for s,u in zip(values,frames))
    return values,frames,power


def sharp(w,state,d,eta,c,t,rank=1):
    _,_,power=powers(state,d)
    root=power(-.25)
    hv=hessian(w,c,t)
    def mv(x): return eta/2*apply(root,hv(apply(root,x)))
    op=LinearOperator((N,N),matvec=mv,dtype=float)
    vals, vec=eigsh(op,k=rank,which='LA',tol=1e-7,v0=START)
    return vals[::-1],vec[:,::-1].T


START=np.random.default_rng(4301).normal(size=N)


def project_cone(f,K,ij,factors,k):
    def proj(z):
        M=np.empty((k,k))
        M[ij]=z/factors
        M[(ij[1],ij[0])]=M[ij]
        val,vec=np.linalg.eigh(M)
        return ((vec*val.clip(0))@vec.T)[ij]*factors
    if k==1:
        return np.maximum(f,0)/max(K[0,0],1e-20),0.
    x=proj(f)
    active=np.linalg.norm(x)
    if active<1e-12:
        return np.zeros_like(x),0.
    K=(K+K.T)/2
    lip=np.linalg.norm(K,np.inf)
    x=np.zeros_like(f); y=x
    for i in range(2500):
        new=proj(y+(f-K@y)/lip)
        if i%12==0:
            res=lip*np.linalg.norm(new-proj(new+(f-K@new)/lip))/active
            if res<2e-6: return new,res
        y=new+i/(i+3)*(new-x)
        x=new
    if res>5e-4: raise ArithmeticError(f'cone residual {res:g}, {k} modes')
    return new,res


def third_pairs(w,us,vs,i,j,c):
    u,v=parts(w)
    J=(us@v+u@vs)@c
    cross=(us[i]@vs[j]+us[j]@vs[i])@c
    left=cross@v.T+J[i]@vs[j].transpose(0,2,1)+J[j]@vs[i].transpose(0,2,1)
    right=u.T@cross+us[i].transpose(0,2,1)@J[j]+us[j].transpose(0,2,1)@J[i]
    return pack(left,right)


def central_step(w,state,d,eta,beta,c,t,dt,guess,threshold,clock="ema"):
    values,frames,power=powers(state,d)
    half=power(-.25); B=power(-.5)
    hv=hessian(w,c,t)
    def mv(x): return eta/2*apply(half,hv(apply(half,x)))
    op=LinearOperator((N,N),matvec=mv,dtype=float)
    rank=min(max(guess+2,3),N-1)
    while True:
        vals,vec=eigsh(op,k=rank,which='LA',tol=2e-6,v0=START)
        if vals[0]<threshold or rank==N-1: break
        rank=min(2*rank,N-1)
    edge=vals[-1]
    keep=vals>=threshold
    k=np.count_nonzero(keep)
    u,v=parts(w)
    g=mnist.gradient((u,v),c,t)
    dw=-eta*apply(B,pack(*g))
    alpha=(1-beta)/beta if clock=="state-first" else 1-beta
    dv=tuple(alpha*(p@p.T-old) for p,old in zip(g,state))
    residual=0.; active=0
    if k:
        vals=vals[keep]
        modes=apply(half,vec[:,keep].T)
        us,vs=parts(modes)
        i,j=np.triu_indices(k)
        factors=np.where(i==j,1.,np.sqrt(2.))
        T=third_pairs(w,us,vs,i,j,c)*factors[:,None]
        BT=apply(B,T)
        F=np.where(i==j,vals[i]-1.,0.)
        f=F/dt+(eta/2)*(T@dw)
        K=eta**2/4*(T@BT.T)
        noise=[]
        for z,q,e,ds in zip((us,vs),frames,values,dv):
            row=q.T@z
            gram=row[i]@row[j].transpose(0,2,1)
            gram=(gram+gram.transpose(0,2,1))*(.5*factors[:,None,None])
            s=np.sqrt(e)
            deriv=gram/(s[:,None]+s[None,:])
            forcing=gram*(2/eta)**2*(s[:,None]*s[None,:])
            D=deriv.reshape(len(i),-1)
            f-=D@(q.T@ds@q).ravel()
            K+=alpha*D@forcing.reshape(len(i),-1).T
            noise.append((q,forcing))
        coeff,residual=project_cone(f,K,(i,j),factors,k)
        active=int(np.linalg.norm(coeff)>1e-14)
        dw-=eta/2*(coeff@BT)
        dv=tuple(s+alpha*q@np.einsum('p,pij->ij',coeff,n)@q.T for s,(q,n) in zip(dv,noise))
    return w+dt*dw,tuple(x+dt*y for x,y in zip(state,dv)),k,(edge,k,active,residual)


def flow(w,state,d,eta,beta,c,t,dt,threshold,horizon=64,clock="ema"):
    hist=[w.copy()]; logs=[]; guess=2
    for n in range(horizon):
        entries=[]
        for _ in range(round(1/dt)):
            w,state,guess,entry=central_step(w,state,d,eta,beta,c,t,dt,guess,threshold,clock)
            entries.append(entry)
        logs.append(np.max(entries,axis=0))
        hist.append(w.copy())
    return np.stack(hist),np.stack(logs)


def cubic_gradient(params,origin,g0,c,t):
    u,v=origin
    a,b=params[0]-u,params[1]-v
    jc=(a@v+u@b)@c
    kc=(a@b)@c
    x,y=mnist.taylor_gradient(params,origin,g0,c,t)
    return x+kc@v.T+jc@b.T, y+u.T@kc+a.T@jc


def discrete(raw,prev,memory,d,eta,beta,c,t,horizon,degree):
    original=w=parts(raw)
    hist=[(raw+prev)/2]
    g0=mnist.gradient(w,c,t)
    for _ in range(horizon):
        if degree==2: g=mnist.taylor_gradient(w,original,g0,c,t)
        elif degree==3: g=cubic_gradient(w,original,g0,c,t)
        else: g=mnist.gradient(w,c,t)
        nxt,memory=mnist.update(w,memory,d,g,beta,eta)
        hist.append(pack(*mnist.mid(w,nxt)))
        w=nxt
    return np.stack(hist)


def checkpoint(seed,beta,a,schedule):
    s=np.load(HERE/'statistics.npz'); c,t=s['cov'],s['target']
    f=np.load(HERE/f'checkpoint-{seed}.npz')
    base=f['w']; memo=(f['v0'],f['v1']); eps=f['d']
    old=pack(*(p*l for p,l in zip(parts(f['prev']),(a,1/a))))
    raw=pack(*(p*l for p,l in zip(parts(base),(a,1/a))))
    state=(memo[0]/a**2,memo[1]*a**2)
    d=eps*np.array([a**-2,a**2])
    origin=(old+raw)/2
    eta=.03
    if schedule=='matched':
        def orig_ratio(w,vs,ds):
            p=parts(w)
            return mnist.frozen_edge(p,vs,ds,mnist.gradient(p,c,t),c,t,beta)
        eta*=orig_ratio(base,memo,eps)/orig_ratio(raw,state,d)
    ratio=sharp(origin,state,d,eta,c,t)[0][0]
    if schedule=='feasible':
        eta*=.90/ratio
        ratio=.90
    inflate=max(1.,ratio)
    flow_state=tuple((v+e*np.eye(len(v)))*inflate**2-e*np.eye(len(v)) for v,e in zip(state,d))
    return c,t,old,raw,state,d,origin,eta,ratio,flow_state
