# A dip in overlap with one unfrustrated spike

Take $H=\lambda I+uu^T/d$, with $\|u\|^2=d$. The spike eigenvalue is
one before adding the ridge. The best sign is $\mathrm{sign}(u)$, since
this maximizes $|u^Ts|$. Every pair preference is simultaneously satisfiable.

Start at independent $r_i\sim U(-1,1)$ and perturb each coordinate by an
independent random sign. Use unit SignGD steps and score absolute overlap
at reversal. A flat spike uses all ones. A Gaussian spike normalizes an
independent standard normal vector. At $d=1024$ we get

| Ridge | Flat overlap | Gaussian overlap | Gaussian spike alignment | Gaussian phase alignment |
|---:|---:|---:|---:|---:|
| .05 | 1.000 | .964 | .999 | .043 |
| .50 | .979 | .806 | .901 | .297 |
| .75 | .933 | .873 | .743 | .483 |
| 1.00 | .978 | .986 | .324 | .807 |
| 2.00 | 1.000 | 1.000 | .061 | .980 |

Spike alignment is $|u^Ts|/\sum|u_i|$. Phase alignment is absolute
overlap with $\mathrm{sign}(r)$. At small ridge the two starts tend to
recover the same spike partition. At large ridge the coordinate remainders
almost entirely determine the partition. In between, the largest spike
coordinates can align while small ones retain their phase. Different
relative orientations of these two contributions reduce overlap.

## A continuum calculation

Write $m=\mathbb E[ux]$ in a population with $\mathbb E[u^2]=1$.
For a flat spike and a uniform length-two interval centered at $a$, the
update splits the interval at $-a/\lambda$ and shifts the two pieces one
unit toward each other. When the split is interior they exactly tile a
length-two interval centered at the split. With an exterior split the entire
interval moves one step. Thus the center obeys

$$
a'=\mathrm{clip}(-a/\lambda,a-1,a+1).
$$

For $\lambda>1$ small center shifts contract. For $0<\lambda<1$ a
small nonzero center grows in magnitude by $1/\lambda$ per step until
its magnitude enters $[\lambda/(1+\lambda),1/(1+\lambda)]$. The entire
cloud then alternates coherently. A perfectly centered continuum stays
centered even when unstable. Finite samples supply perturbations.

For heterogeneous $u$ the same interval map holds conditional on $u$,
with threshold $-um/\lambda$. Seek a symmetric cycle of conditional
centers $a(u),-a(u)$ with positive collective orientation. Its centers are
$a(u)=\mathrm{clip}(hu,-1,1)/2$, where $h=2m/\lambda$. The mean sign
conditional on $u$ is $2a(u)$ by the change in center. Self-consistency gives

$$
\lambda h=\mathbb E[u\,\mathrm{clip}(hu,-1,1)].
$$

For Gaussian $u$, integration by parts gives $\lambda=\Pr(|u|<1/h)$
on the nonzero branch. Thus for $0<\lambda<1$, take
$z=\Phi^{-1}((1+\lambda)/2)$ and $h=1/z$. Predicted spike alignment is
$\lambda h/\sqrt{2/\pi}$. At $\lambda\ge1$ use the zero branch.

The even-time coordinate is the unique representative of its initial
residue modulo two in the interval centered at $a(u)$. For positive $a$
the residues with negative sign that become positive are $(-1,a-1)$ and
$(-a,0)$, of combined length $2a$. Negative centers follow by reflection.
Phase alignment is therefore
$P=\mathbb E[(1-h|u|)_+]=\lambda-\sqrt{2/\pi}(1-e^{-z^2/2})/z$ on
the nonzero Gaussian branch. The independent signed step reverses the
diagonal signs, so globally negate the companion's even signs to align
the remainders. Matching collective orientations predict overlap 1.
Opposite orientations give $|2P-1|$ because disjoint halves of the
residues change sign.

This is a stationary continuum calculation. It assumes both replicas
reach symmetric conditional intervals and does not predict the probability
of either orientation or guarantee attraction. At ridge .50 the Gaussian
predictions are .929 spike alignment, .259 phase alignment and .482
opposite-orientation overlap. Observed values are .901, .297 and .475.
Opposite orientations arose in 34.2% of pairs. Matching orientations had
.979 overlap. Near ridge .90 the approximation misses badly, predicting
.080 opposite-orientation overlap against .580 observed.

[Results](spike.csv) cover 24 seeds starting at 13000 with 64 pairs per
seed at each dimension. The low and high bounds for overall overlap are
percentiles from 5,000 whole-seed bootstrap draws. The columns q_neg and
q_pos condition on opposite and matching spike orientations after alignment.
Zero spike projections belong to neither group. At ridge 1 the flat
continuum has no unique preferred amplitude, recorded as NaN. Run from
the repository root with NumPy.

```sh
python -m experiments.spin_selection.theory.spike
python -m pytest -q tests/test_spin_spike.py
```
