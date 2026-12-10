"""Uninterrupted training controls with fully fixed settings from initialization."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip,itertools
import numpy as np
from study import HERE,MNIST_DIR,ARCHIVE,pack,unpack,data,next_step,run_state,softmax

FRESH=(4903,4919,4931)

@lru_cache(None)
def test_data():
    folder=MNIST_DIR
    with gzip.open(folder/'t10k-images-idx3-ubyte.gz','rb') as f:
        raw=np.frombuffer(f.read(),dtype=np.uint8,offset=16).reshape(10000,784)
    x=np.ones((10000,785)); x[:,:784]=raw/np.float32(255)
    with gzip.open(folder/'t10k-labels-idx1-ubyte.gz','rb') as f:
        y=np.frombuffer(f.read(),dtype=np.uint8,offset=8)
    return x,y

def accuracy(raw):
    a,b=unpack(raw);x,y=test_data()
    return np.mean((np.tanh(x@a.T)@b[:,:-1].T+b[:,-1]).argmax(axis=1)==y)

def one(job):
    seed,beta,eta=job
    rng=np.random.default_rng(seed)
    ws=[rng.normal(0,n**-.5,(k,n+1)) for n,k in ((784,16),(16,10))]
    for a in ws:a[:,-1]=0.
    state=[.01*np.eye(len(a)) for a in ws]
    raw=pack(ws)
    for h in range(1,193):
        delta,state=next_step(raw,state,beta,eta);prev,raw=raw,raw+delta
        if h in (64,192):
            np.savez(HERE/'training'/f'{seed}-{h}-{beta:g}-{eta:g}.npz',prev=prev,raw=raw,s0=state[0],s1=state[1],accuracy=accuracy(raw))
            run_state(seed,h,prev,raw,state,beta,eta,control=True,from_init=True)
    print('trained',job,flush=True)

if __name__=='__main__':
    (HERE/'runs').mkdir(exist_ok=True)
    (HERE/'training').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:list(pool.map(one,itertools.product(FRESH,(.25,.9,.99),(.008,.016))))
