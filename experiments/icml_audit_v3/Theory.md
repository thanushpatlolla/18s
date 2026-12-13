# Which oscillations survive memory?

**Technical note • 13 December 2026 • independent derivations for author review**

A centered cycle of one-sided Shampoo can be strictly stable, unstable, stable again and then unstable as the second-moment memory increases. This happens already for a single $2\times2$ matrix with a positive-definite quadratic loss. In higher dimension the stable set can have arbitrarily many connected components, even with **zero relaxation gap** and fixed raw capture $25/78$. This rules out a general cutoff of the form $0<\beta<\beta_*(S)$.

There is a positive result. For an undamped full-row branch on an SPD quadratic, **some** interior memory works exactly when the direction passes a strict second-order maximum test. **Every** interior memory works exactly when it also attains the row SDP bound. Stability along a sequence approaching one is equivalent to stability for every interior memory. The diagonal geometry has a single exact cutoff. The matrix geometry has a computable polynomial test and explicit inclusion and exclusion bounds.

These are local statements about the autonomous update with the new Gram used immediately, no momentum and no bias correction. Stability refers to all multipliers strictly inside the unit disk, except where a symmetry quotient is specified. An unstable orbit still exists. No claim of priority, global convergence, a basin weight, or a speed advantage follows.

## 1. Orbit and relaxation

Use row-major vectorization, Frobenius products, $m\le n$, and write $\mathcal P X=PX$ for the lift $P\otimes I_n$. Take $H=H^*\succ0$ and loss $\langle W,H W\rangle/2$. Divide weights by $a=\eta/2$, memory by $a^2$, and put $\delta=\varepsilon/a^2$ for inside-root damping. After alternating the weight sign, the map is

$$
V'=\beta V+(1-\beta)(Hx)(Hx)^\top,\qquad
x'=2(V'+\delta I)^{-1/2}Hx-x .
$$

At a centered orbit $x=S$, let $P=(V+\delta I)^{1/2}\succ0$. Its defining equations are

$$
HS=PS,\qquad SS^\top=I-\delta P^{-2},\qquad V=P^2-\delta I.
\tag{1}
$$

Indeed stationarity makes $V=(HS)(HS)^\top$ and the weight equation gives the first equality. The reverse substitution is exact. These conditions are independent of $\beta\in(0,1)$. In the undamped case $P$ is the unique left polar modulus at this orbit.

Define $\mathcal R(X)_{ij}=\sum_k X_{(i,k),(j,k)}$, so $\mathcal R^*P=\mathcal P$. For $s=\mathrm{vec}(S)$ and $\delta=0$,

$$
q=s^\top Hs=\mathrm{tr}P\le S_{\rm op}\le
B=\max_{X\succeq0,\ \mathcal R X=I}\langle H,X\rangle
=\min_{\mathcal D\succeq H}\mathrm{tr}D\le\gamma q,
\quad \gamma=\lambda_{\max}(\mathcal P^{-1/2}H\mathcal P^{-1/2}).
\tag{2}
$$

The spectral ball is the convex hull of row isometries by SVD and independent rounding of singular values to signs. Convexity of the PSD objective therefore permits a maximizer among them. Lifting $ss^\top$ drops only rank. Slater holds with $I_{mn}/n$. The last feasible multiplier is $\gamma P$, and $\gamma\ge1$ by (1). If $q=B$, complementary slackness with any optimal multiplier gives $DS=HS$, hence $D=P$ and $\gamma=1$. The converse follows from (2). This argument concerns the score of this branch. $S_{\rm op}=B$ alone is weaker. Products of blocks use one partial trace per diagonal block. The scalar-coordinate specialization uses one $1\times1$ block per coordinate.

## 2. The joint derivative as a symmetric quadratic pencil

Work in the weight inner product $\langle X,Y\rangle_P=\langle X,PY\rangle$ and use $A=\mathcal P^{-1}H$, positive self-adjoint in this metric. Below, matrix inequalities and square roots of operators use this metric, equivalently whiten by $\mathcal P^{1/2}$. Let $L_P(D)=PD+DP$. Define

$$
N X=P^{-1}L_P^{-1}\!\left(P(XS^\top+SX^\top)P\right)S,\qquad D=I-N.
$$

For $\delta=0$, $N$ is the orthogonal projector in this metric onto $\{P^{-1}CS:C=C^\top\}$. Its complement projects onto the tangent space $\mathcal T=\{X:XS^\top+SX^\top=0\}$. To see this, let $C$ be the Sylvester solution. Multiplying by $P^{-1}$ on both sides gives $P^{-1}C+CP^{-1}=XS^\top+SX^\top$, hence $X-NX$ is tangent and $NX$ is normal. For damping, write $S=S_0 F$ by SVD with $S_0 S_0^\top=I$ and $F$ a symmetric right contraction. Then $N$ is the undamped projector for $S_0$ sandwiched by right multiplication by $F$. Thus $0\preceq N\preceq I$. For positive damping choose $\|F\|<1$ so $D\succ0$.

For perturbations $u=\Delta x$ and $z=P^{-1}L_P^{-1}(\Delta V)S$, differentiation gives

$$
z'=\beta z+(1-\beta)NAu,\qquad u'=(2A-I)u-2z'.
\tag{3}
$$

The inverse derivative contributes $-2P^{-1}(\Delta P)S$. Extending $z$ to the whole weight space adds only eigenvalues $\beta$ on the quotient by the image of the memory map. Its kernel in the true memory space also evolves by $\beta$. This accounts for redundant coordinates even without full row rank. In original signs the two-step derivative is conjugate to the square of the alternating-frame derivative.

**Pencil theorem.** Put $c=(1-\beta)/(2\beta)$ and $K=A^{1/2}DA^{1/2}$. Strict stability is equivalent to every zero of the determinant of

$$
Q(z)=z^2(A+cK)+z[(1+c)I-A]+c(I-K)
\tag{4}
$$

lying in the open left half-plane. Here $z$ is now a scalar spectral variable.

**Proof.** The characteristic matrix polynomial after eliminating memory in (3) is

$$
(t-\beta)(t+1)I-2[(t-\beta)I-(1-\beta)tN]A.
$$

The determinant identity follows by a block Schur complement first for $t\ne\beta$, then by polynomial equality. At $t=-1$ the bracket is invertible since $N\preceq I$ and $\beta>0$. Substitute $t=(1+z)/(1-z)$, clear the denominator and divide by $4\beta$. The coefficients are $(I+cD)A$, $(1+c)I-A$, and $c(I-DA)$. Conjugate by $A^{1/2}$. The mass matrix is SPD and $Q(1)=(1+2c)I$. Thus no exceptional point was lost. The Cayley map takes the open unit disk to the open left half-plane. This also supplies an exact finite decision procedure by Hurwitz minors.

### What the pencil proves

1. **Existence of a stable memory.** Strict stability for at least one $\beta\in(0,1)$ is equivalent to $K\prec I$. Necessity follows because a nonpositive smallest eigenvalue of $Q(0)$ forces a real zero at $z\ge0$ by continuity and positive leading coefficient. Sufficiency follows whenever $1+c>\gamma$ and $K\prec I$. All three coefficients are then positive definite. Testing against a complex null vector reduces the equation to a scalar quadratic with positive real coefficients.
2. **Local geometry.** Without damping the nonzero spectrum of $K$ equals that of $DAD$ on $\mathcal T$. For a row-isometric path through $S$ with velocity $U$, twice differentiating its constraint gives the second variation of $q/2$ as $\langle U,(H-\mathcal P)U\rangle$. Thus $K\prec I$ is exactly negative definiteness on the tangent space. A degenerate strict maximum need not pass. A continuous symmetry may give a unit multiplier even at a global maximizer.
3. **Uniform inclusion.** If the local test passes, all $0<\beta<1/(2\gamma-1)$ are stable. This interval can be strictly smaller than the stable set.
4. **Finite exclusion.** Stability implies $Q(x)\succ0$ for every real $x\ge0$. Test a unit top eigenvector of $A$ at $0<x<1$ and discard the nonpositive term $c(x^2-1)K$. This yields
$$
\gamma<\min_{0<x<1}\frac{1+c+c/x}{1-x}
=(\sqrt{1+2c}+\sqrt c)^2
=\frac{(1+\sqrt{(1-\beta)/2})^2}{\beta}=:U_\beta .
\tag{5}
$$
The minimum is interior, obtained from $(1+c)x^2+2cx-c=0$. Consequently $q/B>1/U_\beta$ in the undamped case. If $B/S_{\rm op}\ge U_\beta$, **no** full-row centered branch is strictly stable. This is an exclusion test, potentially loose. A numerical upper bound on $B$ cannot prove this last premise. One needs a lower bound on $B$ and an upper bound on $S_{\rm op}$.
5. **Long memory.** As $\beta\uparrow1$, (5) forces $\gamma=1$ on any fixed branch surviving along such a sequence. By (2) this means $q=B$. Conversely, $K\prec I$ and $q=B$ imply stability throughout $(0,1)$ by item 3. This proves the equivalences in the opening.
6. **When a scalar cutoff is exact.** If $A$ commutes with $D$, simultaneous diagonalization in (4) makes $K\prec I$ and $\gamma<1+c$ necessary and sufficient. The second condition can fail to be necessary without commutation, as §4 demonstrates.

### Diagonal case and exact cut checks

For full-support $s\in\{\pm1\}^d$ with $d_i=s_i(Hs)_i>0$, take $P=\mathrm{diag}(d_i)$. Now $N=I$ and $K=0$. In an eigenmode $\lambda$ of $P^{-1}H$ the alternating characteristic polynomial is

$$
t^2-[\beta(2\lambda+1)-1]t+\beta(2\lambda-1).
$$

Its Jury inequalities are $2(1-\beta)>0$, $4\beta\lambda>0$, $1-\beta(2\lambda-1)>0$. Thus the review's scalar cutoff is exact and $q/B\ge1/\gamma>2\beta/(1+\beta)$. Endpoints are excluded. $\beta=0$ retains a neutral mode. At equality the offending complex pair lies on the unit circle for $\gamma>1$.

For a square-root-weighted incidence matrix $J$, $H=J^\top J+\delta_0 I$ gives $q=4\,\mathrm{Cut}(s)+\delta_0 d$. This is a pure least-squares Gram matrix after augmenting $J$. For successive weights $(2,1,2,1)$ and ridge one the low and high cuts have fields $5I,7I$ and scores $20,28$. The top eigenvalue is seven. The thresholds are $5/9,1$. The low cut is one-flip stable since the margins exceed the diagonal four. A general off-diagonal interaction can require signed weights. The flip gain is $4(H_{ii}-d_i)$.

For the triangle $4I-\mathbf1\mathbf1^\top$, optimal signs score 11 and have fields $(3,3,5)$ up to permutation, giving $\gamma=4/3$. The remaining patterns have $\gamma=4$. The SDP optimum is 12 by the zero-sum equilateral Gram and upper bound $4I$. Above $3/5$ even the best full-support centered branch is unstable. This does not eliminate other attractors.

## 3. Damping changes the variational problem

For $\delta>0$ define the regularized objective on $\|X\|_{\rm op}<1$ by

$$
\Phi_\delta(X)=\tfrac12\langle X,HX\rangle+\sqrt\delta\,\mathrm{tr}\sqrt{I-XX^\top}.
$$

Its critical points satisfy (1). Indeed if $\psi$ is the negative of the square-root term then $\nabla\psi(X)=\sqrt\delta(I-XX^\top)^{-1/2}X$. The inverse gradient is $f(G)=(GG^\top+\delta I)^{-1/2}G$ by SVD. At $PS$, $Df=D\mathcal P^{-1}$ by the Sylvester calculation, symmetric positive definite in Euclidean coordinates. Thus $\nabla^2\Phi_\delta\prec0$ iff $H\prec(D\mathcal P^{-1})^{-1}$, equivalently $K\prec I$. This gives the damped version of the local test.

The covariance relaxation of $2\Phi_\delta$ has value

$$
B_\delta=\max_{X\succeq0,\ \mathcal R X\preceq I}
\{\langle H,X\rangle+2\sqrt\delta\,\mathrm{tr}\sqrt{I-\mathcal R X}\}
=\min_{\mathcal P\succeq H}\mathrm{tr}(P+\delta P^{-1}).
\tag{6}
$$

To derive it, introduce $Y=I-\mathcal R X\succeq0$. For $P\succ0$ the supremum of $2\sqrt\delta\,\mathrm{tr}\sqrt Y-\mathrm{tr}(PY)$ is $\delta\,\mathrm{tr}P^{-1}$ at $Y=\delta P^{-2}$, by completing the Frobenius square in $\sqrt Y$. Maximizing over $X$ requires $\mathcal P\succeq H$. A small positive multiple of the identity gives strict primal feasibility. For zero damping take the equality formulation (2). At a damped cycle, $2\Phi_\delta(S)=\mathrm{tr}(P+\delta P^{-1})$. Equality to $B_\delta$ forces the same multiplier by uniqueness of $Y=\delta P^{-2}$ given $P$ and vice versa. Conversely dual feasibility gives equality. Since $D\prec I$, $\gamma\le1$ already implies $K\prec I$ for positive damping. The long-memory equivalence carries over to (6) with $\gamma\le1$ including a possible zero orbit. The multiplier $\max(1,\gamma)P$ gives a finite bound by (5) on the **regularized** objective.

For an even smooth nonquadratic loss in normalized units, at a centered orbit replace $HS$ in (1) by the gradient at $S$ and use the local SPD Hessian in (3)–(4). Evenness makes the two phases agree after sign reversal. The local second-variation tests continue to apply. The global quadratic SDP identity requires the quadratic relation and cannot be inferred from a single neural Hessian.


## 4. A two-row counterexample with exact stability intervals

Use the orthonormal basis formed by dividing each of the following matrices by $\sqrt2$,

$$
I,\qquad Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix},\qquad
X=\begin{pmatrix}0&1\\1&0\end{pmatrix},\qquad
Y=\begin{pmatrix}0&1\\-1&0\end{pmatrix}.
$$

In that basis take $H=1\oplus A_0$, where

$$
A_0=\frac1{50}\begin{pmatrix}156&0&35\\0&24&20\\35&20&49\end{pmatrix}.
$$

The leading minors of $A_0$ are positive, with determinant $11457/15625$. At zero damping $S=P=I$ is an exact orbit. The tangent eigenvalue is $49/50$, so this is a nondegenerate local maximum. The true maximum and row SDP both equal $6.24$. Indeed $Z$ attains it. For the dual take $P_*=3.12I-0.70X$. The slack annihilates $Z$ and on $(I,X,Y)$ has diagonal $(2.12,2.64,2.14)$ and off-diagonals $(-.70,0,-.40)$ in upper-triangle order. Strict diagonal dominance proves feasibility. The branch scores $2$, giving capture $25/78$. The SDP relaxation gap is zero throughout.

For $0\le\delta<1$ use $S=\sqrt{1-\delta}I$, $P=I$. In (3), $N$ acts by $1-\delta$ on symmetric directions and zero on skew directions. The identity mode gives a stable scalar pair for interior memory, with trace $3\beta-1+2\delta(1-\beta)$ and determinant $\beta$. With $E=[e_1,e_2]\in\mathbb R^{3\times2}$ the remaining joint matrix is

$$
J=\begin{pmatrix}
2A_0-I-2ER&-2\beta E\\R&\beta I_2
\end{pmatrix},
\qquad R=(1-\beta)(1-\delta)E^\top A_0 .
\tag{7}
$$

**Exact check.** Put $p(z)=\det((1+z)I-(1-z)J)=\sum_{j=0}^5 a_j z^{5-j}$ and $\Delta_i=\det[a_{2j-k+1}]_{k,j=0}^{i-1}$, with missing coefficients zero. For $a_0>0$, Hurwitz requires $\Delta_1,\ldots,\Delta_4,a_5>0$ since $\Delta_5=a_5\Delta_4$. Here $a_0$ and $a_5$ are positive in the open interval at zero damping. The table lists all interior roots, rounded for display. Each has multiplicity one.

| Test at zero damping | Roots in $(0,1)$ |
|---|---|
| $\Delta_1$ | none |
| $\Delta_2$ | 0.448234221 |
| $\Delta_3$ | 0.345638603, 0.400339398, 0.927031543 |
| $\Delta_4$ | 0.325529610, 0.418398441, 0.420475949, 0.929497547 |

All tests are positive at $0.24$. The signs therefore give **precisely** the two open intervals

$$
(0,0.3255296097\ldots)\ \cup\
(0.4183984407\ldots,0.4204759489\ldots),
$$

where the endpoints mean the first three roots of $\Delta_4$ (decimal prefixes shown). At equality strict stability fails. The result persists at $\delta=.01$, with intervals approximately $(0,.339913)\cup(.399079,.418044)$. At $\delta=.10$ no interior memory passes. In this example $\det(I-\mathrm{diag}(\delta,\delta,1)A_0)=(47772\delta^2-45125\delta+1250)/62500$. Once its first root is reached the local test cannot recover because $K$ increases in Loewner order with $\delta$.

For reproduction, **reentry.py** constructs (7), **verify.py** uses exact rational root isolation to widths at most $10^{-12}$ and independent root counts, and **results/theory.json** gives coefficients, rational isolators and signs throughout. Directly iterating the nonlinear map from a $10^{-6}$ leading-mode perturbation contracts by a factor 0.064 after 500 steps at .42. At .37 it exits a radius .05 neighborhood by step 332. The signs are established algebraically, independent of these runs.

## 5. Arbitrarily many components in one layer

**Theorem.** For each integer $l\ge1$ there is a single $2l\times 2l$ layer, an SPD Hessian and the undamped cycle $S=P=I$ for which the strictly stable subset of $(0,1)$ has at least $l+1$ connected components. The cycle is a nondegenerate local maximum. The optimal spectral score equals the row SDP and the cycle captures exactly $25/78$ of it. The dimension changes with $l$.

**Local construction.** Replace $(A_0)_{22}$ by $u$ and $(A_0)_{13}=(A_0)_{31}$ by $v$ in the three-dimensional block, keeping the other entries fixed. Let $F=\Delta_4/[\beta(1-\beta)]$ at zero damping. This is polynomial. We first produce a double zero in $\beta$ that can be moved and lowered independently. The following is a finite rational certificate, implemented in **many.py**.

Set $\beta_0=37/100$, $w=(u,v)$, $w_0=(.524722687842,.717189030227)$ exactly, $G=(F,F_\beta)$ and $B=G_w(\beta_0,w_0)^{-1}$. In the closed infinity-norm box of radius $r=10^{-8}$ about $w_0$, direct coefficient bounds give

$$
\|BG(\beta_0,w_0)\|_\infty<3\cdot10^{-13},\qquad
\sup\|I-BG_w\|_\infty<2.4\cdot10^{-5}.
$$

Specifically substitute $w=w_0+r h$ in every polynomial and sum the absolute coefficients for $|h_i|\le1$, using row sums for the matrix bound. For lower bounds subtract the sum of absolute nonconstant coefficients from the center value. The same calculation gives $F_{\beta\beta}>100000$, $a_0>3.65$, $a_5>.063$, $\Delta_1>19$, $\Delta_2>80$, $\Delta_3>35$, $\det A_0(u,v)>.83$, and $0<u,v<1$. Full rational values are in **results/many.json**. These inequalities also give SPD by leading minors.

The map $w\mapsto w-BG(\beta_0,w)$ maps the box strictly into itself and is a contraction. Its fixed point has $G=0$ and nonsingular $G_w$. By the implicit function theorem, for every center $b$ sufficiently close to $\beta_0$ and every sufficiently small depth $h>0$, there are parameters with $F(b)=-h$ and $F_\beta(b)=0$. On a common smaller interval around $\beta_0$, all other tests stay positive and $F_{\beta\beta}$ stays uniformly positive by continuity. Thus each block can exclude an arbitrarily short closed interval about any chosen center in that interval. More precisely if $F_{\beta\beta}\ge m_0>0$, then $F(t)\ge-h+m_0(t-b)^2/2$. The excluded set lies within radius $\sqrt{2h/m_0}$ and contains $b$. Choose $l$ distinct interior centers and small enough depths to separate them and leave stable points on both ends.

**Assembly.** Split a single square matrix into $2\times2$ tiles. Apply each chosen Hessian to its own diagonal tile, and apply $\frac12 I$ to all off-diagonal entries. At the identity, projection onto symmetric matrices respects the diagonal tiles and pairs of transposed off-diagonal tiles. Each such pair commutes with its scalar Hessian, so all its modes are stable for every interior memory by §2. The diagonal tiles follow (7) independently. Their stable sets intersect, proving the count. A block-diagonal dual with tiles $3.12I-v_i X$ dominates each diagonal operator by the same diagonal dominance argument as in §4 and dominates $\frac12 I$ on all other tiles. The block-diagonal matrix with tiles $Z$ attains its trace. This proves the fixed capture and tightness claims. The largest tangent curvature is .98.

**Finite witness.** The five rational parameter pairs saved in **results/many.json** give a $10\times10$ example. At $\beta=.37+j/10000$, $j=-5,\ldots,5$, the branch is stable for odd $j$ and unstable for even $j$. The script uses numerical root finding only to propose the pairs. It checks each sign by exact rational arithmetic. This is also a finite robustness argument. The strict sign margins at finitely many witnesses persist under sufficiently small changes to the coupled operator that preserve the orbit. Even without fixing the orbit, the tangent Hessian is nonsingular, so the critical point continues locally by the implicit function theorem on the orthogonal group. The exact score and tightness are claimed for the constructed family only.


## 6. The column model and its rotor

Let $H[W]=W\,\mathrm{diag}(h_i)$ for a square matrix with positive curvatures and $\delta<\min h_i^2$. At the canonical branch $P=\mathrm{diag}(h_i)$ and $S_{ii}=\sqrt{1-\delta/h_i^2}$. Quotient out left multiplication by an orthogonal matrix acting also on the Gram. The diagonal directions each give the scalar pair of §4 with damping $\delta/h_i^2$. For an off-diagonal pair put $a=h_i$, $b=h_j$, $s_i=S_{ii}$, $s_j=S_{jj}$. For weight perturbations $x,y$ at $ij,ji$ and symmetric memory perturbation $e$, the physical derivative is

$$
f=\beta e+(1-\beta)(b^2s_jx+a^2s_i y),\qquad
x'=(2b/a-1)x-\frac{2s_jf}{a(a+b)},\quad
y'=(2a/b-1)y-\frac{2s_if}{b(a+b)},\quad e'=f.
$$

The symmetry contributes one eigenvalue $+1$. With $R=b/a+a/b$ and $u=\delta/(ab)$, the remaining two have sum $-1+2u+\beta(2R-1-2u)$ and product $\beta(5-2R)$ by trace and determinant. The nontrivial Jury condition is $2(1-u)-\beta(4R-6-2u)>0$, since the others are $2u+\beta(4-2u)>0$ and $1-\beta(5-2R)>0$. Take the minimum over pairs of $(1-u)/(2R-3-u)$. For zero damping the extreme ratio controls the first loss of stability. The full-row formula cannot be used at $\delta\ge\min h_i^2$.

For $H[W]=\mathrm{diag}(h_i)W$ and zero damping, $A=I$, leaving a unit rotation mode and stable scalar pairs at all interior memories. At $h=(1,r)$ the two orientations have identical Hessian spectrum and optimal score $1+r$, but row bounds $2r$ versus $1+r$. The column constraint forces every dual $P\succeq rI$ by testing the stiff column alone. The row case permits $P=\mathrm{diag}(1,r)$. In particular, perfect capture does not imply transverse stability.

### The active-column instability is a flip in the rotating frame

The [team's earlier construction](https://github.com/thanushpatlolla/optimizer-geometry-eos/blob/70c48591c094df788bc6dfca62fc32b3a34e1c32/docs/shampoo-regime-boundaries.md) supplies the undamped rotor and the missing-column threshold. The following calculation supplies a polynomial certificate for the previously numerical active-column threshold. Let $k=\sqrt{1+14\beta+\beta^2}-\beta\in(1,3)$, $\beta=(k^2-1)/(14-2k)$, and

$$
T=\tan^2(\varphi/2)=\frac{(3-k)(k-1)}{2(k+5)},\quad h=\frac{2(k-1)}{7-k},
\quad a^2=\frac{(k+1)(k^2-2k+13)}{4(k+5)} .
$$

Normalize active curvature to one. The post-EMA root and active position in the turning sign frame are $S=\left(\begin{smallmatrix}1+T+hT&-h\sqrt T\\-h\sqrt T&h\end{smallmatrix}\right)$ and $a e_1$. Write $R$ for rotation by $-\varphi$, $L=\mathrm{tr}S=(k+1)/2$, $D=\det S=(k^2-1)/(k+5)$ and $C=\cos\varphi$. Direct substitution gives $R(2S^{-1}-I)e_1=e_1$ and $\beta R S^2 R^\top+(1-\beta)a^2 e_1 e_1^\top=S^2$.

The missing column has relative curvature $\lambda=1/r$ and physical moving-frame matrix $M=R(I-2\lambda S^{-1})$. Its sign may be reversed by the choice of alternating frame. With this convention $1+\mathrm{tr}M+\det M=4(\lambda-1)(\lambda-h)/D$. Also $1-\det M=2\lambda(L-2\lambda)/D$ is positive when $\lambda<h$ because $L>2h$. Finally $1-\mathrm{tr}M+\det M=2(1-C)(1-\lambda L/D)+4\lambda^2/D$ stays positive since

$$
8D-(1-C)L^2=\frac{(k-1)(k+1)(k^2-14k+97)}{2(7-k)(k+5)}>0 .
$$

Thus the missing-column test is precisely $\beta>(r+2)/(r(2r+1))$.

For the active block scale the position perturbation by $a$ and incoming memory perturbation by $a^2$. With $x,V$ denoting these scaled perturbations, form

$$
F=\beta V+(1-\beta)(xe_1^\top+e_1 x^\top),\quad SJ+JS=a^2F,
$$
$$
x'=R[(2S^{-1}-I)x-2S^{-1}JS^{-1}e_1],\qquad V'=RFR^\top.
$$

This is a five-dimensional linear map. Conjugate vectors by $\mathrm{diag}(1,\sqrt T)^{-1}$ and symmetric matrices by the corresponding congruence to obtain rational functions of $k$. Divide its characteristic polynomial by the symmetry factor $t-1$, then apply the same Cayley transform to the quartic. **rotor.py** implements these steps exactly, verifying both closure identities. **results/rotor.json** gives the quartic and factored Hurwitz tests. Of the five tests $a_0,a_1,\Delta_2,\Delta_3,a_4$, the last four are positive on $(1,3)$ by real-root isolation of numerators and denominators and evaluation at $k=2$. The leading coefficient has the opposite sign to

$$
p(k)=k^7+3k^6-51k^5-73k^4-3085k^3+12153k^2-19713k+14221 .
$$

The only root there lies between $1.6303316969854$ and $1.6303316969858$. It is simple. The leading coefficient vanishes at a multiplier $-1$, and $a_1>0$ ensures a simple crossing. This certifies a **linear flip** without classifying nonlinear bifurcation type. The full rotor is strictly stable modulo rotation precisely when

$$
\beta>\max\left\{\beta_H,\frac{r+2}{r(2r+1)}\right\},
\qquad \beta_H=0.154383972029\ldots .
$$

The two terms switch at $r\simeq4.25940$. In particular there is **no strict coexistence of these two explicit states** once $\beta_c(r)\le\beta_H$. Other modulated states can persist. For damping the quoted quadratic in $\beta$ is an elimination condition for the weak column. Selecting its physical root and proving stability of the active rotor require additional tests.

## 7. What equation (10) can say

For a smooth degree-zero oracle $\Pi$ at $HS$ with $\Pi(HS)=S$, let $J_\Pi=D\Pi(HS)H$. For the unscaled step at $\pm\eta S/2$, the weight derivative is $I-2J_\Pi$ and the two-step derivative its square, by homogeneity and oddness. Nonzero sign fields give $J_\Pi=0$. Within a fixed sign itinerary nearby translated two-cycles persist. Robust sign selection is compatible with neutral weights.

For full row rank $G=PS$, solve $PC+CP=FG^\top+GF^\top$. Differentiating $G=PS$ gives $D\mathrm{polar}_G[F]=P^{-1}(F-CS)$. On the orbit $J_\Pi=DA$. Its nonzero eigenvalues are those of the tangent compression of $A$. For a square polar factor the skew matrix $\Omega=(\Delta S)S^\top$ equivalently solves $P\Omega+\Omega P=FS^\top-SF^\top$. The tangent directions of the unscaled bounce contract exactly when the tangent eigenvalues lie in $(0,1)$, which for SPD $H$ is the strict second-order test. There remain neutral weight modes off that tangent. A sign or determinant change can occur in discrete time or across rank loss. Smooth motion inside $O(m)$ alone preserves the component.

For the scaled update with multiplier $\|G\|_*/w$ let $\kappa=\langle S,HS\rangle$, $\alpha=1-\eta\kappa/w$, and $Q$ project perpendicular to $S$ in Frobenius coordinates. At a nonzero ray write the next iterate in the same projective chart. The derivative of the multiplier contributes a multiple of $S$ killed by $Q$, giving

$$
Q(I-(\eta\kappa/w)J_\Pi)Q/\alpha .
$$

The formula requires $\alpha\ne0$. For $\eta\kappa/w>2$ the radial size grows, while all transverse eigenvalues contract iff $\lambda_{\max}(J_\Pi)<1$ for SPD $H$ (the radial eigenvalue of $J_\Pi$ is zero). At equality a transverse zero mode remains neutral if present. For the review normalization $w=d$ for signs and $w=m$ for one matrix. The repository uses $w=1$ in both scaled branches, global for sign and layerwise for polar. A common ray need not exist under different layer factors. For a nonsymmetric two-cycle use the ordered product of the two phase derivatives.

At locked axes with fields $a,b$ and common off-axis curvature $c_{\rm off}$ the tangent eigenvalue is $2c_{\rm off}/(a+b)$ by the skew Sylvester equation. At zero memory the alternating joint multipliers are $0,-1,4c_{\rm off}/(a+b)-1$. This is a local unlocking criterion. The objective itself can also change. For a PSD locked operator with diagonal block $A$ and $c_{\rm off}\ge0$, any orthogonal step scores
$$
m c_{\rm off}+x^\top(A-c_{\rm off}I)x,\qquad x=\mathrm{diag}(S).
$$
If $c_{\rm off}\le\min A_{ii}$, separate convexity on the containing box and successive endpoint rounding give the exact sign optimum. In particular only nonnegative diagonal entries are needed for this rounding step. If $c_{\rm off}\ge\lambda_{\max}(A)$ a zero-diagonal permutation attains $mc_{\rm off}$ for $m\ge2$. Between these sufficient regimes neither candidate need maximize the objective.


## 8. Central flow, the covariance equation and stationarity

Return to physical coordinates. Write $w=\bar w+\xi$, with zero mean displacement, vectorized covariance $\Sigma$, gradient $g$, Hessian $H$, third derivative $T$, and $B=(\bar V+\varepsilon I)^{-1/2}$ acting on rows. Taylor expansion gives
$$
\mathbb E\nabla L=g+\tfrac12T[\Sigma]+O(\mathbb E\|\xi\|^3),\qquad
Q=\mathrm{mat}(H\xi).
$$
For the Gram the same order gives $gg^\top+\mathbb E QQ^\top+\frac12(gT[\Sigma]^\top+T[\Sigma]g^\top)$ with matrix reshaping understood. A frozen-within-cycle metric and the **linearized gradient for the Gram** yield the draft's closure
$$
\dot{\bar w}=-\eta\mathcal B(g+\tfrac12 T[\Sigma]),\qquad
\dot{\bar V}=(1-\beta)(gg^\top+\mathcal R(H\Sigma H)-\bar V).
\tag{8}
$$
This modeling step drops the displayed cross term, fluctuations of $B$ correlated with gradients, and discrete-time errors. Away from small $g$ it is not a complete second-order average. On a centered quadratic the Taylor and Gram expansions are exact. Freezing and replacing the discrete map by a flow still require justification.

**Velocity-level closure.** Let $a=\eta/2$, $P=(\bar V+\varepsilon I)^{1/2}/a$, $\mathcal F=\mathcal P-H\succeq0$ and let $Z$ have orthonormal columns spanning $\ker\mathcal F$ in weight coordinates. Take $\Sigma=a^2 X$, $X=Z Y Z^\top$, $Y\succeq0$. If using scaled Hessian eigenvectors, map them back by $\mathcal B^{1/2}$ before orthonormalizing. For a differentiable viable path one needs $Z^\top\dot{\mathcal F}Z\succeq0$. Imposing no covariance into directions that move strictly inward gives the additional closure
$$
Y\succeq0,\quad C+\mathcal L(Y)=Z^\top\dot{\mathcal F}Z\succeq0,\qquad
\langle Y,C+\mathcal L(Y)\rangle=0.
$$
Differentiate $a^2 P^2=\bar V+\varepsilon I$ and $H$ along (8). With $T[v]$ the Hessian directional derivative, the constant and linear terms are
$$
C=Z^\top\left\{\mathcal R^*L_P^{-1}[(1-\beta)(gg^\top-\bar V)/a^2]
+\eta T[\mathcal B g]\right\}Z ,
$$
$$
\mathcal L(Y)=Z^\top\left\{(1-\beta)\mathcal R^* L_P^{-1}[P\mathcal R(X)P]
+\tfrac12\eta a^2 T[\mathcal B T[X]]\right\}Z .
$$
Indeed $HZ=\mathcal P Z$ on the edge. In an eigenbasis of $P$ the memory operator multiplies entry $ij$ by $p_i p_j/(p_i+p_j)>0$. The curvature term is a positive multiple of a Gram operator by symmetry of $T$ and positivity of $\mathcal B$. Thus these are the KKT conditions of minimizing $\langle C,Y\rangle+\langle Y,\mathcal L(Y)\rangle/2$ on the PSD cone. For interior $\beta$, the first term of $\mathcal L$ is coercive on the PSD cone because $\mathrm{tr}\mathcal R(X)=\mathrm{tr}Y$, ensuring a minimizer. Uniqueness on differences of PSD matrices does not follow. Empty kernel gives zero covariance. Negative slack puts a start outside the strict closure. Restricting to the top three approximate modes is a numerical approximation.

**Stationary equivalence.** On a centered SPD quadratic $g=0,T=0$. If $\dot{\bar V}=0$, (8) and edge support give
$$
\bar V=a^2 P\,\mathcal R(X)\,P,\quad
\mathcal R(X)=I-\delta P^{-2},\quad
X\succeq0,\quad \mathcal F\succeq0,\quad \mathcal F X=0.
$$
These are exactly the KKT equations of (2) or (6). Conversely a KKT pair gives stationary memory $\bar V=a^2P^2-\varepsilon I$ and covariance $\Sigma=a^2 X$, with zero velocity slack. A rank-one solution supplies a single branch when (1) holds. Higher rank can represent multiple modes and need not be realized by one discrete orbit. For a fixed nonzero gradient, stationarity of memory alone adds $gg^\top/a^2$ to the numerator of the inverse penalty, giving $\mathrm{tr}P+\mathrm{tr}[(\delta I+gg^\top/a^2)P^{-1}]$. This follows by differentiating the objective and comparing the row constraint. It recovers the diagonal stationary program of [Cohen et al., Proposition 2](https://proceedings.iclr.cc/paper_files/paper/2025/file/62bf42cc047db5b290e7d5737c1f6a8d-Paper-Conference.pdf#page=10) after a factor-of-two change in the multiplier. It is a conditional identity for (8), with no convergence or tracking guarantee.

## 9. Scope of the evidence

The polynomial, implicit-function and rotor arguments are reproducible proofs with exact computational steps. An independent human proof review is still appropriate. The finite-difference suite checks the changes of coordinates numerically on SPD, nonscalar, rectangular and damped examples. It neither supplies the root counts nor establishes a statistical claim. The paired performance study and the architecture probes are separate evidence. An instantaneous slow variable can even reverse direction because on a quadratic branch its gradient is $U'(y)+\eta^2\langle S,H'(y)S\rangle/8$. Choosing the rank-one coupling along one of the two orthogonal four-cycle cuts reverses which branch advances. Curvature capture alone does not encode the sign of this derivative.
