"""Independent autograd, recorded-step, and numerical-reference checks."""
from study import *
from pathlib import Path
import torch

def autodiff():
    f=next((ARCHIVE).glob('row-tanh16-b0.9-s3079-mnist-lr0.036-p1.npz'))
    with np.load(f) as z:
        x,y=data()
        raw=pack([z[f'w192_{i}'].astype(float) for i in range(2)])
        m=(raw+pack([z[f'w191_{i}'].astype(float) for i in range(2)]))/2
        state=[z[f'v192_{i}'] for i in range(2)]
    w=torch.tensor(m,dtype=torch.float64,requires_grad=True)
    a=w[:12560].reshape(16,785); b=w[12560:].reshape(10,17)
    pred=torch.tanh(torch.from_numpy(x)@a.T)@b[:,:-1].T+b[:,-1]
    loss=torch.nn.functional.cross_entropy(pred,torch.tensor(y))+RIDGE/2*(w@w)
    grad,=torch.autograd.grad(loss,w,create_graph=True)
    obj=Objective(m)
    np.testing.assert_allclose(grad.detach().numpy(),obj.grad(),atol=5e-14,rtol=1e-8)
    hv,=torch.autograd.grad(grad,w,grad_outputs=torch.from_numpy(START))
    np.testing.assert_allclose(hv.numpy(),obj.hv(START),atol=2e-14,rtol=1e-8)
    beta=.25; eta=.014
    vel,ds=field(m,state,beta,eta)
    eps=2e-5
    acc=(field(m+eps*vel,shift(state,ds,eps),beta,eta)[0]-field(m-eps*vel,shift(state,ds,-eps),beta,eta)[0])/(2*eps)
    d=prediction(2*m-raw,raw,state,beta,eta)
    np.testing.assert_allclose(2*(d['velocity']-d['live']),acc,atol=3e-10,rtol=1e-6)
    print('Full-data nonlinear gradient and Hessian-vector product match independent PyTorch autograd. Flow acceleration matches finite differences.')

def exports():
    with (HERE/'conditions.csv').open() as f: cases=list(csv.DictReader(f))
    with (HERE/'predictions.csv').open() as f: preds=list(csv.DictReader(f))
    assert len(cases)==132 and len(set(r['file'] for r in cases))==132
    valid=[r for r in cases if r['admitted']=='True']
    assert len(preds)==len(valid)*6
    errors=[float(r['replay_relative']) for r in cases if r['replay_relative']]
    print('Original one-update replay versus stored float32 training: max relative update error',max(errors))
    assert max(errors)<.001
    for r in valid:
        with np.load(HERE/'runs'/r['file']) as z:
            np.testing.assert_array_equal(z['observed'],z['actual_center']-z['flow'])
            assert np.all(np.isfinite(z['observed']))
    print('Checked all 132 branches, including inadmissible starts and saved target vectors.')

if __name__=='__main__':
    torch.set_num_threads(2);autodiff()
    if (HERE/'predictions.csv').exists():exports()
