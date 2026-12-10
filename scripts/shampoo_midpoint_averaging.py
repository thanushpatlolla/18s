"""Compare one and two rounds of weight averaging on the same Shampoo trajectory."""
import csv

import numpy as np
from matplotlib import pyplot as plt

import shampoo_quadratic_flow_cutoff as study


def angle(weight):
    return np.degrees(np.arctan2(np.linalg.norm(weight[:, :-1]), np.linalg.norm(weight[:, -1])))


def measure(beta, pulse, horizon=160):
    q, c = .9, .8
    rows, shape, base, direction = study.geometry(4, q, c)
    h = rows[:, None]*shape
    w0 = base + pulse*direction
    w1 = (1-2*shape)*w0
    memory = np.diag(rows**2)
    assert np.linalg.eigvalsh((memory-(1-beta)*(h*w0)@(h*w0).T)/beta).min() > 0
    raw = [w0, w1]
    for _ in range(horizon):
        w, memory = study.step(raw[-1], memory, beta, h)
        raw.append(w)
    raw = np.stack(raw)
    paired = (raw[1:]+raw[:-1])/2
    twice = (raw[:-2]+2*raw[1:-1]+raw[2:])/4
    np.testing.assert_allclose(twice, (paired[:-1]+paired[1:])/2, rtol=0, atol=4e-16)
    origin = paired[0]
    # No re-initialization. The two observations have centers half an update apart.
    first, second = 1-c, (1-2*c)*(1-c*beta)
    residuals = []
    for n in range(1, horizon+1):
        pred_one = origin*np.exp(-2*shape*n)
        pred_two = origin*np.exp(-2*shape*(n-.5))
        filtered_prediction = (pred_one+origin*np.exp(-2*shape*(n-1)))/2
        fast_theory = pulse*(first+second)/2*direction[:, :-1]
        slow_theory = pulse*(1+q)**2/4*q**(n-1)*direction[:, -1]
        theory = np.column_stack((fast_theory,slow_theory))
        residuals.append((beta,pulse,n,angle(paired[n]),angle(twice[n-1]),angle(pred_two),
                          np.linalg.norm(paired[n]-pred_one),np.linalg.norm(twice[n-1]-pred_two),
                          np.linalg.norm(twice[n-1]-filtered_prediction),np.linalg.norm(twice[n-1]-theory)))
        first, second = second, (1-(1+2*c)*beta)*second-(2*c-1)*beta*first
    return residuals


def main():
    with (study.OUT/'errors.csv').open() as f:
        betas = sorted({float(row['beta']) for row in csv.DictReader(f)
                        if (row['rows'],row['q'],row['c'],row['memory'])==('4','0.9','0.8','full')})
    records = [r for b in betas for eps in (.0001,.001) for r in measure(b,eps)]
    study.write_csv(study.OUT/'midpoint-averaging.csv',
                    ['beta','pulse','last_pair_index','one_average_deg','two_averages_deg','flow_at_two_average_deg',
                     'one_average_weight_error','two_average_weight_error','two_average_filtered_flow_error',
                     'two_average_linearization_miss'],records)
    array = np.asarray(records)
    for eps in (.0001,.001):
        assert array[array[:,1]==eps,-1].max() < eps**2
    fig, axes = plt.subplots(2,3,figsize=(10.4,5.6),sharex=True,sharey='row',layout='constrained')
    for col,beta in enumerate((.008,.50,.995)):
        data = array[(array[:,0]==beta)&(array[:,1]==.001)]
        t = data[:,2]
        ax = axes[0,col]
        ax.plot(t,data[:,3],color='#94613F',label='Two weights')
        ax.plot(t-.5,data[:,4],color='#146477',lw=2,label='Three weights')
        ax.plot(t-.5,data[:,5],color='#202328',ls='--',label='Central flow')
        ax.set(title=f'β = {beta:g}',ylim=(-3,94))
        ax = axes[1,col]
        ax.semilogy(t,data[:,6],color='#94613F')
        ax.semilogy(t-.5,data[:,7],color='#146477',lw=2)
        ax.set_xlabel('Updates since forecast origin')
        for a in axes[:,col]:
            a.grid(axis='y',alpha=.18)
            a.spines[['right','top']].set_visible(False)
    axes[0,0].set_ylabel('Angle from slow column (degrees)')
    axes[1,0].set_ylabel('Absolute weight forecast error')
    axes[0,1].legend(frameon=False,loc='center')
    fig.savefig(study.OUT/'midpoint-averaging.png',dpi=160)
    plt.close(fig)
    print(f'{len(betas)} beta values, {len(records)} scored observations')


if __name__=='__main__':
    main()
