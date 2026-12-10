"""Autonomous one-update error estimates on archived full-resolution MNIST networks."""
from pathlib import Path
from functools import lru_cache
import argparse
import csv
import gzip
import itertools
import sys
import numpy as np
from scipy.special import softmax
from scipy.sparse.linalg import LinearOperator,eigsh

HERE=Path(__file__).resolve().parent
import os
MNIST_DIR=Path(os.environ.get("MNIST_DIR", HERE/"mnist")).expanduser().resolve()
ARCHIVE=HERE/"inputs"
CHECK=HERE.parent/"quartic"
sys.path.insert(0,str(CHECK))
from sweep import inverse_root_derivative
from run import project_cone
sys.path.insert(0,str(HERE))
DAMP=.0001
RIDGE=.002
N=16*785+10*17
SEEDS=(3079,3083,3089,3109,3119,3121)
rng=np.random.default_rng(6501)
START=rng.normal(size=N)
START/=np.linalg.norm(START)

def unpack(v):
    return v[:12560].reshape(16,785),v[12560:].reshape(10,17)

def pack(z):
    return np.concatenate([a.ravel() for a in z])

def apply(B,v):
    return pack([b@a for b,a in zip(B,unpack(v))])

def powers(s,p):
    return [(u*e**p)@u.T for e,u in [np.linalg.eigh(z+DAMP*np.eye(len(z))) for z in s]]

@lru_cache(None)
def data():
    folder=MNIST_DIR
    with gzip.open(folder/'train-images-idx3-ubyte.gz','rb') as f:
        raw=np.frombuffer(f.read(),dtype=np.uint8,offset=16).reshape(60000,784)
    x=np.ones((60000,785)); x[:,:784]=raw/np.float32(255)
    with gzip.open(folder/'train-labels-idx1-ubyte.gz','rb') as f:
        y=np.frombuffer(f.read(),dtype=np.uint8,offset=8).astype(int)
    return x,y

class Objective:
    def __init__(self,w):
        self.w=w
        x,y=data()
        a,b=unpack(w)
        self.hidden=np.tanh(x@a.T)
        self.dh=1-self.hidden*self.hidden
        self.p=softmax(self.hidden@b[:,:-1].T+b[:,-1],axis=1)
        self.err=self.p.copy()
        self.err[np.arange(len(y)),y]-=1
        self.err/=len(y)
        self.eb=self.err@b[:,:-1]

    def grad(self):
        x,_=data()
        ga=(self.eb*self.dh).T@x
        gb=np.column_stack([self.err.T@self.hidden,self.err.sum(axis=0)])
        return pack((ga,gb))+RIDGE*self.w

    def hv(self,v):
        x,y=data(); _,b=unpack(self.w); va,vb=unpack(v)
        h1=(x@va.T)*self.dh
        l1=h1@b[:,:-1].T+self.hidden@vb[:,:-1].T+vb[:,-1]
        err1=self.p*(l1-np.sum(self.p*l1,axis=1,keepdims=True))/len(y)
        da=((err1@b[:,:-1]+self.err@vb[:,:-1])*self.dh-2*self.eb*self.hidden*h1).T@x
        db=np.column_stack([err1.T@self.hidden+self.err.T@h1,err1.sum(axis=0)])
        return pack((da,db))+RIDGE*v

def next_step(raw,s,beta,eta):
    g=Objective(raw).grad()
    return algebraic_step(g,s,beta,eta)

def algebraic_step(g,s,beta,eta):
    new=[beta*z+(1-beta)*a@a.T for z,a in zip(s,unpack(g))]
    return -eta*apply(powers(new,-.5),g),new

def top(obj,s,k=1,warm=None):
    root=powers(s,-.25)
    def mv(v):
        return apply(root,obj.hv(apply(root,v)))
    op=LinearOperator((N,N),matvec=mv,dtype=float)
    initial=START if warm is None else warm+.001*START
    lam,vec=eigsh(op,k=k,which='LA',ncv=max(8,2*k+2),v0=initial,tol=7e-6,maxiter=250)
    return lam,vec

def field(w,s,b,eta):
    g=Objective(w).grad()
    return -eta*apply(powers(s,-.5),g),[(1-b)*(a@a.T-z) for z,a in zip(s,unpack(g))]

def shift(s,ds,dt):
    return [a+dt*b for a,b in zip(s,ds)]

def smooth_step(w,s,b,eta,dt):
    k1,d1=field(w,s,b,eta)
    k2,d2=field(w+dt*k1/2,shift(s,d1,dt/2),b,eta)
    k3,d3=field(w+dt*k2/2,shift(s,d2,dt/2),b,eta)
    k4,d4=field(w+dt*k3,shift(s,d3,dt),b,eta)
    return w+dt/6*(k1+2*k2+2*k3+k4),[z+dt/6*(p+2*q+2*r+t) for z,p,q,r,t in zip(s,d1,d2,d3,d4)]

def prediction(prev,raw,s,b,eta):
    m=(prev+raw)/2
    obj=Objective(m); g=obj.grad()
    B=powers(s,-.5); f=-eta*apply(B,g)
    ev,fr=zip(*(np.linalg.eigh(z+DAMP*np.eye(len(z))) for z in s))
    ds=[(1-b)*(a@a.T-z) for z,a in zip(s,unpack(g))]
    dB=inverse_root_derivative(ev,fr,ds)
    ah=-eta*apply(B,obj.hv(f))
    am=-eta*apply(dB,g)
    # The physical midpoint movement is available directly from checkpoint arithmetic.
    q=(raw-prev)/2
    step,_=next_step(raw,s,b,eta); discrete=q+step/2
    blind,_=algebraic_step(g+obj.hv(q),s,b,eta)
    return dict(zero=np.zeros_like(raw),velocity=discrete-f,
                fixed=discrete-f-ah/2,live=discrete-f-(ah+am)/2,
                blind=q+blind/2-f-(ah+am)/2)

def smooth_reference(m,s,b,eta,topvec,n=4):
    w=m.copy(); state=[v.copy() for v in s]
    ratios=[]
    for _ in range(n):
        w,state=smooth_step(w,state,b,eta,1/n)
        ev,vec=top(Objective(w),state,warm=topvec)
        topvec=vec[:,-1]
        ratios.append(float(eta*ev[-1]/2))
    return w,ratios

def constrained_step(w,s,b,eta,dt,topvec):
    obj=Objective(w); g=obj.grad(); B=powers(s,-.5); half=powers(s,-.25)
    evs,frames=zip(*(np.linalg.eigh(z+DAMP*np.eye(len(z))) for z in s))
    k=2
    while True:
        lam,vec=top(obj,s,k,topvec)
        vals=eta*lam/2
        if vals[0]<.99: break
        k*=2
    topvec=vec[:,-1]
    smooth,newstate=smooth_step(w,s,b,eta,dt)
    keep=vals>=.99
    k=int(sum(keep))
    if k==0: return smooth,newstate,topvec,vals[-1],0
    vals=vals[keep]
    modes=np.stack([apply(half,v) for v in vec[:,keep].T])
    i,j=np.triu_indices(k); factors=np.where(i==j,1.,np.sqrt(2.))
    # Directional derivative of H(w) times another mode by central differences.
    # Physical displacement is 2e-5 in parameter Euclidean norm.
    def pair(ii,jj):
        v=modes[ii]; eps=2e-5/np.linalg.norm(v)
        return (Objective(w+eps*v).hv(modes[jj])-Objective(w-eps*v).hv(modes[jj]))/(2*eps)
    T=np.stack([fac*pair(ii,jj) for ii,jj,fac in zip(i,j,factors)])
    BT=np.stack([apply(B,v) for v in T])
    f=np.where(i==j,vals[i]-1,0.)/dt+(eta/2)*(T@((smooth-w)/dt))
    K=eta**2/4*(T@BT.T)
    noises=[]
    for layer,(q,e,old,new) in enumerate(zip(frames,evs,s,newstate)):
        R=np.stack([q.T@unpack(u)[layer] for u in modes])
        gram=R[i]@R[j].transpose(0,2,1)
        gram=(gram+gram.transpose(0,2,1))*(.5*factors[:,None,None])
        v=np.sqrt(e)
        deriv=gram/(v[:,None]+v[None,:])
        forcing=(2/eta)**2*gram*(v[:,None]*v[None,:])
        f-=deriv.reshape(len(i),-1)@(q.T@((new-old)/dt)@q).ravel()
        K+=(1-b)*deriv.reshape(len(i),-1)@forcing.reshape(len(i),-1).T
        noises.append((q,forcing))
    coeff,res=project_cone(f,K,(i,j),factors,k)
    if res>5e-4: raise ArithmeticError(res)
    smooth-=dt*eta/2*(coeff@BT)
    newstate=[new+dt*(1-b)*q@np.einsum('p,pij->ij',coeff,forcing)@q.T for new,(q,forcing) in zip(newstate,noises)]
    return smooth,newstate,topvec,vals[-1],int(np.linalg.norm(coeff)>1e-13)

def constrained(m,s,b,eta,vec,n):
    w=m.copy(); s=[v.copy() for v in s]; ratios=[]; active=0
    for _ in range(n):
        w,s,vec,r,k=constrained_step(w,s,b,eta,1/n,vec); ratios.append(r); active+=k
    ratios.append(float(eta*top(Objective(w),s,warm=vec)[0][-1]/2))
    return w,ratios,active

def run_state(seed,age,prev,raw,s,b0,eta0,control=False,stored=None,from_init=False):
    m=(prev+raw)/2; lam,vec=top(Objective(m),s); limit=2/lam[-1]
    v=vec[:,-1]
    grid=[('from_init' if from_init else 'steady' if control else 'native',b0,eta0)]
    if not control: grid.extend(('switch',b,frac*limit) for b in (.25,.9,.99) for frac in (.45,.92))
    norm=np.linalg.norm(m)
    for label,b,eta in grid:
        file=HERE/'runs'/f'{seed}-{age}-{label}-{b:g}-{eta:.9g}.npz'
        if file.exists(): continue
        out=dict(seed=seed,age=age,kind=label,beta=b,eta=eta,ratio=eta/limit,norm=norm)
        delta,_=next_step(raw,s,b,eta)
        if stored is not None and label=='native':
            out['replay_rel']=np.linalg.norm(raw+delta-stored)/np.linalg.norm(delta)
        if eta<limit:
            predictions=prediction(prev,raw,s,b,eta)
            # Scoring independently constructs the real next midpoint, using the actual objective.
            true=((raw+delta)+raw)/2
            ref,ratios=smooth_reference(m,s,b,eta,v)
            active=0
            ref_diff=np.nan
            if max(ratios)>.995:
                rough,_,_=constrained(m,s,b,eta,v,8)
                ref,ratios,active=constrained(m,s,b,eta,v,16)
                ref_diff=np.linalg.norm(ref-rough)
            elif seed in (3079,3109,4903):
                fine,_=smooth_reference(m,s,b,eta,v,n=8)
                ref_diff=np.linalg.norm(ref-fine)
            out.update(observed=true-ref,flow=ref,center=m,actual_center=true,active=active,
                       max_ratio=max(eta/limit,*ratios),ref_diff=ref_diff,**predictions)
        temp=file.with_suffix('.tmp.npz'); np.savez_compressed(temp,**out);temp.replace(file)
    return limit

def one(seed):
    b0=.9 if seed in SEEDS[:3] else .99
    ages=(64,192) if b0==.9 else (192,1590)
    file=ARCHIVE/f'row-tanh16-b{b0}-s{seed}-mnist-lr0.036-p1.npz'
    with np.load(file) as z:
        for age in ages:
            def w_at(t):return pack(tuple(z[f'w{t}_{i}'].astype(float) for i in range(2)))
            prev,raw=w_at(age-1),w_at(age)
            state=[z[f'v{age}_{i}'] for i in range(2)]
            limit=run_state(seed,age,prev,raw,state,b0,float(z['eta']),stored=w_at(age+1))
            eta=.45*limit
            for _ in range(12):
                d,state=next_step(raw,state,.9,eta)
                prev,raw=raw,raw+d
            run_state(seed,age+12,prev,raw,state,.9,eta,control=True)
            print('finished',seed,age,flush=True)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args(); (HERE/'runs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool: list(pool.map(one,args.seeds))
