"""One checkpoint calculation per prediction, followed by independent full-flow scoring."""
import argparse
import itertools
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
import run

REFERENCE = (701, 719, 733, 751)
TEST = (901, 919, 937, 953, 971, 991)
BETAS = (0., .25, .5, .75, .9, .99, .999)
RATES = (.004, .008, .012, .016, .020, .024, .030)
SCALES = (.5, 1., 2.)
HORIZON = 64


def path_for(seed, scale, beta, rate, fine=False):
    return ROOT / ('refined' if fine else 'paths') / f'{seed}-a{scale:g}-b{beta:g}-lr{rate:g}.npz'


def inverse_root_derivative(values, frames, direction):
    """Frechet derivative of A^(-1/2), including repeated eigenvalues."""
    result = []
    for lam, u, v in zip(values, frames, direction):
        s = np.sqrt(lam)
        divided = -1 / (s[:, None] * s[None, :] * (s[:, None] + s[None, :]))
        result.append(u @ (divided * (u.T @ v @ u)) @ u.T)
    return tuple(result)


def forecast_vectors(raw, prev, state, damp, beta, eta, c, t):
    m = (prev + raw) / 2
    g = run.mnist.gradient(run.parts(m), c, t)
    gvec = run.pack(*g)
    ev, frames, power = run.powers(state, damp)
    B = power(-.5)
    velocity = -eta * run.apply(B, gvec)
    ds = tuple((1-beta) * (x @ x.T - s) for x, s in zip(g, state))
    dB = inverse_root_derivative(ev, frames, ds)
    accel = -eta * (run.apply(dB, gvec) + run.apply(B, run.hessian(m, c, t)(velocity)))

    def phase_velocity(w):
        phase_grad = run.mnist.gradient(run.parts(w), c, t)
        v = tuple(beta*s + (1-beta)*(x@x.T) for x, s in zip(phase_grad, state))
        return -eta * run.apply(run.powers(v, damp)[2](-.5), run.pack(*phase_grad))

    plus = phase_velocity(raw)
    minus = phase_velocity(prev)
    # Discrete midpoint increment is known algebraically from the checkpoint.
    # A smooth-flow Taylor expansion is valid locally at a strictly interior start.
    first = (raw - prev + plus)/2 - velocity - accel/2
    bias = (plus + minus)/2 - velocity
    return first, bias


def forecast(raw, prev, state, damp, beta, eta, c, t):
    first, bias = forecast_vectors(raw, prev, state, damp, beta, eta, c, t)
    h = np.arange(1, HORIZON+1)
    dist = np.linalg.norm
    predicted = dist(first[None, :] + (h-1)[:, None]*bias, axis=1)
    return np.r_[0, predicted], dist(first), dist(bias)


def run_case(case):
    seed, scale, beta, rate, fine = case
    path = path_for(*case)
    if path.exists():
        return
    c, t, prev, raw, state, damp, mid, _, edge_at_03, _ = run.checkpoint(seed, beta, scale, 'common')
    eta_limit = .03/edge_at_03
    edge = rate/eta_limit
    out = dict(seed=seed, scale=scale, beta=beta, rate=rate, eta_limit=eta_limit,
               edge=edge, norm=np.linalg.norm(mid))
    if edge < 1.:
        pred, first, bias = forecast(raw, prev, state, damp, beta, rate, c, t)
        dt, window = (.0625, .82) if fine else (.125, .88)
        flow, logs = run.flow(mid, state, damp, rate, beta, c, t, dt, window)
        obs = run.discrete(raw, prev, state, damp, rate, beta, c, t, HORIZON, 4)
        out.update(predicted=pred, first=first, bias=bias, flow=flow, observed=obs,
                   actual=np.linalg.norm(flow-obs, axis=1),
                   travel=np.linalg.norm(obs-mid, axis=1), logs=logs)
        assert np.all(np.isfinite(flow)) and np.all(np.isfinite(obs))
    tmp = path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, **out)
    tmp.replace(path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--fine', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', choices=TEST, default=TEST)
    parser.add_argument('--betas', type=float, nargs='+', choices=BETAS, default=BETAS)
    parser.add_argument('--rates', type=float, nargs='+', choices=RATES, default=RATES)
    parser.add_argument('--scales', type=float, nargs='+', choices=SCALES, default=SCALES)
    args = parser.parse_args()
    (ROOT / ('refined' if args.fine else 'paths')).mkdir(exist_ok=True)
    seeds = (901,) if args.fine else args.seeds
    jobs = [(*c, args.fine) for c in itertools.product(seeds, args.scales,
             (0., .9, .99) if args.fine else args.betas, (.012,.016) if args.fine else args.rates)]
    jobs = [case for case in jobs if not path_for(*case).exists()]
    failures = []
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(run_case, j): j for j in jobs}
        for i, job in enumerate(as_completed(futures),1):
            try:
                job.result()
            except Exception as exc:
                failures.append((futures[job], str(exc)))
                print('ERROR', futures[job], repr(exc), flush=True)
            if i%100 == 0:
                print(f'{i}/{len(jobs)}', flush=True)
    if failures:
        raise RuntimeError(failures)
