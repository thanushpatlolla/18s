"""Central flow versus consecutive-weight midpoints on an exactly soluble matrix quadratic.

From repo root: python scripts/shampoo_quadratic_flow_cutoff.py
All calculations are small deterministic CPU float64 references.
"""
import csv
import gzip
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

def inverse_sqrt(m):
    values, vectors = np.linalg.eigh(m)
    if values.min() <= 0:
        raise ValueError('Expected an SPD matrix')
    return (vectors * values**-.5) @ vectors.T

OUT = Path(__file__).resolve().parents[1] / "reports" / "shampoo-training" / "quadratic-flow-cutoff"
HORIZON = 128
CASES = [(q, c) for q in (.75, .90, .96) for c in (.65, .80, .95)]


def limits(q, c):
    lower = q * (1 - q) / ((1 + 2*c)*q + 2*c - 1)
    upper = min(q*q / (2*c - 1), q*(1 + q) / ((1 + 2*c)*q - (2*c - 1)))
    return lower, upper


def radius(beta, c):
    return max(abs(np.roots([1., (1+2*c)*beta-1, (2*c-1)*beta])))


def geometry(m, q, c):
    rows = np.geomspace(1., 3., m)
    shape = np.full((m, m+1), c)
    np.fill_diagonal(shape, 1.)
    shape[:, -1] = (1-q)/2
    base = np.eye(m, m+1)
    pulse = np.zeros_like(base)
    for i in range(0, m, 2):
        pulse[i, i+1] = 1/rows[i]
        pulse[i+1, i] = 1/rows[i+1]
    pulse /= np.linalg.norm(pulse)
    pulse[0, -1] = 1.
    return rows, shape, base, pulse


def step(w, v, beta, h, diagonal=False):
    g = h*w
    updated = beta*v + (1-beta)*(g @ g.T)
    if diagonal:
        updated = np.diag(np.diag(updated))
    return w - 2*inverse_sqrt(updated) @ g, updated


def measured_radius(rows, shape, base, beta):
    # Differentiate actual updates with symmetric perturbations in W and V.
    # Read out the sum of the first two off-diagonal weights and one memory entry.
    h = rows[:, None]*shape
    v = np.diag(rows**2)
    pulse_w = np.zeros_like(base)
    pulse_w[0, 1], pulse_w[1, 0] = 1/rows[:2]
    pulse_w /= pulse_w.sum()
    pulse_v = np.zeros_like(v)
    pulse_v[0, 1] = pulse_v[1, 0] = rows[0]*rows[1]
    columns = []
    for dw, dv in [(pulse_w, 0.), (0., pulse_v)]:
        outputs = []
        for delta in [-1e-5, 1e-5]:
            w1, v1 = step(base + delta*dw, v + delta*dv, beta, h)
            outputs.append(np.array([-w1[0, 1]-w1[1, 0], v1[0, 1]/(rows[0]*rows[1])]))
        columns.append((outputs[1]-outputs[0])/2e-5)
    return max(abs(np.linalg.eigvals(np.column_stack(columns))))


def trajectory(geometry_data, q, c, beta, eps, diagonal):
    rows, shape, base, pulse = geometry_data
    h = rows[:, None]*shape
    v = np.diag(rows**2)
    prev = base + eps*pulse
    g0 = h*prev
    # Construct a legal incoming state so all beta values have identical W0,W1,V1.
    incoming = (v-(1-beta)*(g0 @ g0.T))/beta
    assert np.linalg.eigvalsh(incoming).min() > 0
    w = (1-2*shape)*prev
    initial = (prev+w)/2
    assert np.max(abs(initial - eps*(1-shape)*pulse)) < 1e-14
    gradient_center = shape*initial
    balance = np.eye(len(rows)) - gradient_center @ gradient_center.T
    assert np.max(abs(balance - np.diag(np.diag(balance)))) < 1e-14
    assert balance.diagonal().min() > 0
    initial_norm = np.linalg.norm(initial)
    rows_out = []
    # Discrete linear response in the two-state formula; normalized by pulse size.
    # W1 carries the minus phase. At n=0 the physical midpoint is known exactly.
    direction = pulse[:, :-1]
    # Next midpoint from the full tangent update at W1. Its memory input is zero.
    x1 = (1-2*c)*direction
    grad = c*rows[:, None]*x1
    dgram = -(grad*rows[None, :] + rows[:, None]*grad.T)
    memory_pulse = (1-beta)*dgram
    if diagonal:
        memory_pulse = np.diag(np.diag(memory_pulse))
    du = memory_pulse / (rows[:, None]+rows[None, :])
    x2 = (1-2*c)*x1 - 2*du/rows[:, None]
    midpoint = (1-c)*direction
    next_midpoint = (x1+x2)/2
    coeffs = (1-(1+2*c)*beta, -(2*c-1)*beta)
    for n in range(HORIZON+1):
        target = (prev+w)/2
        forecast = initial*np.exp(-2*shape*n)
        # atan2 remains well defined when the exponentially small forecast norm underflows.
        def slow_angle(mat):
            return np.degrees(np.arctan2(np.linalg.norm(mat[:, :-1]), np.linalg.norm(mat[:, -1])))
        fast = np.linalg.norm(target[:, :-1])
        slow = np.linalg.norm(target[:, -1])
        error = np.linalg.norm(target-forecast)
        target_tangent = np.column_stack((midpoint, (1+q)/2*q**n*pulse[:, -1]))
        rows_out.append((n, fast, slow, np.linalg.norm(forecast[:, :-1]), np.linalg.norm(forecast[:, -1]),
                         error, slow_angle(target), slow_angle(forecast),
                         np.linalg.norm(target-eps*target_tangent)/eps, initial_norm))
        if n != HORIZON:
            if diagonal:
                following = (1-2*c)*next_midpoint
            else:
                following = coeffs[0]*next_midpoint + coeffs[1]*midpoint
            midpoint, next_midpoint = next_midpoint, following
            prev, (w, v) = w, step(w, v, beta, h, diagonal)
    return rows_out


FIELDS = ["step", "observed_fast", "observed_slow", "flow_fast", "flow_slow", "absolute_error",
          "observed_angle_deg", "flow_angle_deg", "nonlinear_minus_tangent_per_pulse", "initial_midpoint_norm"]


def write_csv(path, fields, records):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(records)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    checks, scores, samples = [], [], {}
    with gzip.open(OUT/"paths.csv.gz", "wt", newline="") as paths:
        out = csv.writer(paths)
        descriptors = ["rows", "q", "c", "beta", "pulse", "memory"]
        out.writerow(descriptors + FIELDS)
        for m, (q, c) in itertools.product((2,4,8), CASES):
            geom = geometry(m, q, c)
            lower, upper = limits(q, c)
            measured = lambda b: measured_radius(*geom[:3], b)-q
            middle = (lower+upper)/2
            lo_meas = brentq(measured, .0001, middle, xtol=1e-13)
            hi_meas = brentq(measured, middle, .999999, xtol=1e-13)
            checks.append((m,q,c,lower,lo_meas,upper,hi_meas))
            betas = sorted(set([.003,.008,.015,.025,.04,.06,.09,.12,.20,.35,.50,.70,.80,.87,
                                .92,.95,.975,.985,.995,.999] +
                               [round(b+s*.002,8) for b in (lower,upper) for s in (-1,0,1)]))
            betas = [b for b in betas if 0 < b < 1]
            for beta, eps in itertools.product(betas,(.0001,.001)):
                modes = [False, True] if (m,q,c)==(4,.9,.8) else [False]
                for diagonal in modes:
                    mode = "diagonal" if diagonal else "full"
                    path = trajectory(geom,q,c,beta,eps,diagonal)
                    prefix = [m,q,c,beta,eps,mode]
                    for row in path:
                        out.writerow(prefix+[format(float(x),".12g") for x in row])
                    scores.append(prefix+[max(t[5] for t in path), max(t[8] for t in path),
                                           path[16][5], path[64][5], path[-1][5]])
                    if (m,q,c,eps)==(4,.9,.8,.001):
                        samples[beta,mode]=np.array(path)
    write_csv(OUT/"cutoffs.csv", ["rows","q","c","lower_theory","lower_numeric","upper_theory","upper_numeric"], checks)
    write_csv(OUT/"errors.csv", descriptors+["peak_abs_error","peak_tangent_miss_per_pulse","error_16","error_64","error_128"],scores)
    mismatch = max(max(abs(r[3]-r[4]),abs(r[5]-r[6])) for r in checks)
    assert mismatch < 1e-7, mismatch
    print(len(scores), "paths;", len(checks)*2, "cutoff checks; max beta discrepancy", mismatch)
    check_polar_endpoint()
    mixed = mixed_checks()
    plot(samples)
    plot_geometries(checks, mixed)
    finite_error_check(samples)


def check_polar_endpoint():
    results = []
    for m, eps in itertools.product((2, 4, 8), (.001, .05, .2)):
        rows, shape, base, pulse = geometry(m, .9, .8)
        pulse[:, -1] = 0.
        offset = eps*pulse
        w = base + offset
        v = np.diag(rows**2)
        worst = 0.
        for _ in range(HORIZON):
            next_w, v = step(w, v, 0., rows[:, None]*shape)
            worst = max(worst, np.linalg.norm((w+next_w)/2-offset))
            w = next_w
        results.append((m, eps, worst))
    assert max(row[2] for row in results) < 1e-11
    write_csv(OUT/"polar-endpoint.csv", ["rows","offset_norm","max_midpoint_error"], results)


def mixed_checks():
    # Simulate in dense row and column bases. The exact quadratic has different
    # pair curvatures, and the pulse excites diagonal, symmetric and skew modes.
    records = []
    for m, q, curvatures, seed in [
        (6, .92, [.61, .77, .92], 7727),
        (10, .85, [.61, .70, .76, .83, .97], 8219),
    ]:
        rng = np.random.default_rng(seed)
        left = np.linalg.qr(rng.normal(size=(m, m)))[0]
        right = np.linalg.qr(rng.normal(size=(m+1, m+1)))[0]
        rows = np.exp(rng.uniform(0, np.log(4), size=m))
        shape = np.full((m,m+1), .72)
        np.fill_diagonal(shape, 1.)
        shape[:, -1] = (1-q)/2
        start = np.eye(m,m+1)
        perturb = np.zeros_like(start)
        perturb[np.diag_indices(m)] = rng.normal(size=m)
        for i, c in zip(range(0,m,2),curvatures):
            shape[i,i+1] = shape[i+1,i] = c
            perturb[i,i+1], perturb[i+1,i] = rng.normal(size=2)
        perturb /= np.linalg.norm(perturb)
        perturb[0,-1] = 1.
        eps = .001
        w0 = start+eps*perturb
        w1 = (1-2*shape)*w0
        m0 = (w0+w1)/2
        assert np.linalg.norm((shape*m0)@(shape*m0).T-np.diag(np.sum((shape*m0)**2,axis=1))) < 1e-14
        rates = [1.] + curvatures
        bounds = [limits(q,c) for c in rates]
        lower, upper = max(r[0] for r in bounds), min(r[1] for r in bounds)
        skew_radius = max(abs(1-2*c) for c in curvatures)
        window = skew_radius < q and lower < upper
        for b in (.008,.04,.12,.5,.8,.9,.995):
            w = left@w1@right.T
            old = left@w0@right.T
            v = (left*rows**2)@left.T
            g0 = rows[:,None]*shape*w0
            assert np.linalg.eigvalsh((np.diag(rows**2)-(1-b)*g0@g0.T)/b).min() > 0
            rho = max(skew_radius, *(radius(b,c) for c in rates))
            for n in range(HORIZON+1):
                mid = left.T @ ((w+old)/2) @ right
                cf = m0*np.exp(-2*shape*n)
                if n in (0,8,16,32,64,96,128):
                    fast = np.linalg.norm(mid[:,:-1])
                    slow = np.linalg.norm(mid[:,-1])
                    angle = np.degrees(np.arctan2(fast,slow))
                    records.append((m,q,seed,b,n,window,lower if window else "", upper if window else "",
                                    rho,q,fast,slow,angle,np.linalg.norm(mid-cf)))
                g = left @ (rows[:,None]*shape*(left.T@w@right)) @ right.T
                v = b*v+(1-b)*g@g.T
                old, w = w, w-2*inverse_sqrt(v)@g
    write_csv(OUT/"mixed-modes.csv", ["rows","q","seed","beta","step","window_exists","lower","upper",
                                      "predicted_fast_rate","slow_rate","observed_fast","observed_slow",
                                      "observed_angle_deg","absolute_error"],records)
    return records


def plot(samples):
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False,
                         "savefig.facecolor":"white", "font.family":"DejaVu Sans"})
    fig, axes = plt.subplots(2, 2, figsize=(11,7.8), layout="constrained")
    palette = ["#226685","#B4502A","#15765C"]
    betas = [.008,.50,.995]
    captions = ["short memory", "intermediate memory", "long memory"]
    x = np.linspace(.0001,.9999,800)
    ax = axes[0,0]
    ax.plot(x, [radius(b,.8) for b in x], color="#304154", lw=2.4, label="Oscillation in the midpoint")
    ax.axhline(.9, ls="--", color="#964816", label="Slow weight")
    lo,hi=limits(.9,.8)
    ax.axvspan(lo,hi,alpha=.11,color="#16875D")
    ax.set(xlabel="Memory β",ylabel="Fraction remaining per update", title="A   Which part decays more slowly?",ylim=(0.3,1.025))
    for b,col in zip(betas,palette):
        ax.scatter(b,radius(b,.8),color=col,zorder=4)
    ax.legend(frameon=False,loc="lower right",fontsize=9)
    for b,col,name in zip(betas,palette,captions):
        d = samples[b,"full"]
        t = d[:,0]
        axes[0,1].plot(t,d[:,6],color=col,lw=1.8,label=f"β = {b:g}   {name}")
        axes[1,0].semilogy(t,np.maximum(d[:,5],1e-19),color=col,lw=1.8)
    d=samples[.5,"full"]
    axes[0,1].plot(d[:,0],d[:,7],"--",color="#242424",label="Central flow (all three β)")
    axes[0,1].set(title="B   Where do the averaged weights point?", ylabel="Angle from the slow column (degrees)",xlabel="Updates after the starting pair",ylim=(-3,94))
    axes[0,1].legend(frameon=False,fontsize=8,loc="center left", bbox_to_anchor=(.05,.47), facecolor="white")
    axes[1,0].set(title="C   How far does the forecast miss?",ylabel="Distance between weight matrices",xlabel="Updates after the starting pair",ylim=(1e-11,2e-3))
    d=samples[.008,"full"]; diag=samples[.008,"diagonal"]
    ax=axes[1,1]
    ax.semilogy(d[:,0],d[:,1],lw=2.4,color=palette[0],label="Observed, full Shampoo memory")
    ax.semilogy(d[:,0],np.maximum(diag[:,1],1e-20),lw=2,color="#775186",label="Observed, diagonal memory control")
    ax.semilogy(d[:,0],np.maximum(d[:,3],1e-80),"--",color="#242424",label="Central-flow prediction")
    ax.set(title="D   Short memory, same starting weights",ylabel="Size of midpoint in the fast columns",xlabel="Updates after the starting pair",ylim=(1e-10,2e-3),xlim=(0,65))
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.18)
    fig.savefig(OUT/"midpoint-directions.png",dpi=175)
    plt.close(fig)


def plot_geometries(checks, mixed):
    fig, axes = plt.subplots(1, 2, figsize=(11.2,4.8), layout="constrained")
    ax = axes[0]
    colors = {0.75:"#73568A", 0.9:"#226685", 0.96:"#15765C"}
    subset = [r for r in checks if r[0]==8]
    for index, (_,q,c,lo,lobs,hi,hobs) in enumerate(subset):
        ax.plot([lo,hi],[index]*2,color=colors[q],lw=3)
        ax.scatter([lobs,hobs],[index]*2,s=36,facecolors="white",edgecolors=colors[q],zorder=3)
    ax.set(yticks=range(len(subset)),yticklabels=[f"q={q:.2f}   c={c:.2f}" for _,q,c,*_ in subset],
           xlabel="Memory β", xlim=(-.04,1.04), title="A   Predicted range with the correct late direction")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.15)
    ax=axes[1]
    for m,col,name,marker in [(6,"#226685","6 × 7, predicted interval .033–.846","o"),
                              (10,"#B4502A","10 × 11, no predicted interval","s")]:
        data = [r for r in mixed if r[0]==m and r[4]==128]
        ax.scatter([r[3] for r in data],[r[-2] for r in data],s=45,color=col,marker=marker,label=name)
    ax.axvspan(.0325318246,.8464,color="#226685",alpha=.075)
    ax.axhline(0,color="#333333",ls="--",lw=1,label="Central flow at update 128")
    ax.set(xlabel="Memory β",ylabel="Observed angle from slow column (degrees)",
           title="B   Two quadratics with several competing directions",ylim=(-5,96))
    ax.legend(frameon=False,loc="center",fontsize=9)
    ax.grid(axis="y",alpha=.16)
    fig.savefig(OUT/"geometry-comparisons.png",dpi=175)
    plt.close(fig)


def finite_error_check(samples):
    q, c = .9, .8
    geom = geometry(4,q,c)
    eps = .001
    tol = .1
    horizons = (8,16,32,64,128)
    grid = np.linspace(0,1,10001)

    def relative_error(n,beta):
        current, following = 1-c, (1-2*c)*(1-c*beta)
        for _ in range(n):
            current, following = following, (1-(1+2*c)*beta)*following-(2*c-1)*beta*current
        fast_miss = current-(1-c)*np.exp(-2*c*n)
        slow_miss = (1+q)/2*(q**n-np.exp(-(1-q)*n))
        return np.hypot(fast_miss,slow_miss)/np.hypot(1-c,(1+q)/2)

    records = []
    colors = plt.cm.viridis(np.linspace(.07,.82,len(horizons)))
    fig, ax = plt.subplots(figsize=(8.1,4.6), layout="constrained")
    for n,color in zip(horizons,colors):
        values = relative_error(n,grid)
        changes = np.flatnonzero((values[:-1]-tol)*(values[1:]-tol)<0)
        assert len(changes)==1
        j=changes[0]
        forecast = brentq(lambda b:relative_error(n,b)-tol,grid[j],grid[j+1])

        def measured(b):
            row=trajectory(geom,q,c,b,eps,False)[n]
            return row[5]/row[-1]
        observed=brentq(lambda b:measured(b)-tol,forecast-.001,forecast+.001,xtol=1e-13)
        records.append((n,tol,forecast,observed,eps))
        ax.plot(grid,100*values,lw=2,color=color,label=f"{n} updates")
        points = [(b,100*path[n,5]/path[n,-1]) for (b,mode),path in samples.items() if mode=="full" and b<.14]
        ax.scatter(*zip(*points),s=22,facecolors="none",edgecolors=[color],zorder=4)
    ax.axhline(100*tol,color="#333333",ls="--",lw=1.2)
    ax.text(.103,11.5,"10% error",color="#333333",fontsize=9)
    ax.set(xlim=(0,.14),ylim=(0,70),xlabel="Memory β  (short-memory detail)",
           ylabel="Forecast miss as % of starting midpoint size",
           title="At which β does the forecast miss by 10%?")
    ax.grid(axis="y",alpha=.16)
    ax.legend(frameon=False,ncol=2)
    fig.savefig(OUT/"finite-error.png",dpi=175)
    plt.close(fig)
    write_csv(OUT/"finite-error.csv", ["updates","error_tolerance","linear_prediction_beta","finite_pulse_beta","pulse"],records)
    assert max(abs(row[2]-row[3]) for row in records) < 1e-5


if __name__ == "__main__":
    run()
