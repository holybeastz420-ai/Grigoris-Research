# Why exactness can survive averaging and fail on one prediction

The parity identity and trained-model tests were [specified in advance](protocol.md). The following calculations are **explanatory follow-ups after seeing the training results**. They use the same samples, models and optimizer settings. There are no extra seeds. The ten weight inspections replayed the primary fits and reproduced their predictions exactly.

## 1. Random starts leave a function behind

Let $P_z=K(z,X)K(X,X)^\dagger$ be the row of interpolation weights. For fixed-kernel gradient flow from $f_0$ the prediction at convergence is $P_z y + f_0(z)-P_z f_0(X)$. The initial output has mean zero. Denote its covariance by R. Direct expansion gives
$$
 E[(f(z)-q(z))^2]=(P_z y-q(z))^2+
 R(z,z)-2P_z R(X,z)+P_z R(X,X)P_z^\top .
$$
The three R terms are the variance of the leftover initial output. For the standardized initialization $R_I=C^2/(1/4)$, $R_S=H/(3/2)$ by independence of the readout coefficients. The formula is exact for a deterministic population kernel with this random start. The random finite empirical tangent matrix is a different predictor and can depend on the same initialization. It makes **no** exact distributional assertion for nonlinear training.

The general variance formula is known. [Lee et al., Corollary 1, Eqs. 14–16](https://arxiv.org/abs/1902.06720v4) give the Gaussian law for wide linearized networks. [Zhang et al., Theorems 2–4](https://arxiv.org/abs/1905.07777v3) explicitly separate the initial-function residual and expected error and study cancellation at initialization. [Chen, Li and Lin, Proposition 4.1](https://arxiv.org/abs/2410.05626v1) treat gradient flow at finite times. The pseudoinverse here follows by the same positive-eigenvalue calculation in [step 1](01-weight-sharing.md), which handles redundant paired data.

### Strictly positive raw variance on an unseen line

Fix $d\ge 2$ and a nonzero test direction z parallel to none of the inputs. For any fixed weights b, even the optimal choice, the random feature residual $\phi(z)-\sum b_i\phi(x_i)$ has strictly positive second moment for both architectures.

* For S, suppose this second moment is zero. The residual is continuous in w and Gaussian measure gives every open ball positive mass, so the identity would hold for every w. Choose a point in $z^\perp$ outside all $x_i^\perp$. Such a point exists because finitely many proper linear subspaces cannot cover $z^\perp$ (each has measure zero in it). Move w along the normal z, taken to be unit length. At the crossing, $r(w^Tz)^2$ has a second-derivative jump. Every term on the other side is locally polynomial, a contradiction.
* For I the residual is continuous in $(u,v)$. Fix v with $v^T z>0$ and repeat the crossing for u. The test feature now has a first-derivative jump of strictly positive magnitude. Again no training feature can supply it.

The second moment divided by the initialization variance scale equals the variance in the formula with $b=P_z$, since the independent readout has mean zero and unit variance. At any finite collection of inputs the random initial outputs converge to a joint Gaussian by the multivariate central limit theorem on independent rows. In this limiting **fixed-kernel** model the prediction at any one such z has a continuous, nondegenerate Gaussian law and therefore probability zero of equaling a prescribed scalar exactly. Even if the deterministic mean is perfect, an individual draw almost surely misses that point. This argument concerns the random-start kernel model. Taking training time and network width to infinity in either order for the actual nonlinear network would require additional justification.

For paired identifying data, the S mean is exact. The even part of every shared initial realization is quadratic. The projection on paired data commutes with reflection, since the antipodal permutation commutes with the Gram matrix and its pseudoinverse. The even part of the initial output is therefore recovered by P, leaving only odd residual. Equivalently, the S even variance vanishes. In I the even residual itself can have a corner, since averaging the two signs leaves an absolute product. In fact the same crossing proof works with $|u^Tz|\,|v^Tz|$ in the even test feature.

### Quantitative check

The [initialization table](../code/results/training/initialization_risk.csv) averages the expression over the fixed test set. For the even or odd component replace $P_z$ by $(P_z\pm P_{-z})/2$, and do the same to the test argument of the covariance. Each component has prior variance $1/2$ because $R(z,-z)=0$. The two ordinary RMS columns take the **square root after averaging squared errors** over both directions and starts. The variance columns stay in squared units. They differ slightly from means of per-seed RMSEs in the [primary test](04-training-results.md).

| d | Model | Zero-start RMSE | Even variance | Odd variance | Predicted ordinary RMS | Trained ordinary RMS at 4,096 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | I | .0444 | .00656 | .00636 | .1220 | .1287 |
| 2 | S | <1e−12 | 0 | .00090 | .0299 | .0321 |
| 3 | I | .0751 | .01697 | .02320 | .2140 | .2078 |
| 3 | S | <1e−12 | 0 | .00641 | .0800 | .0604 |
| 5 | I | .1068 | .03303 | .05261 | .3115 | .3292 |
| 5 | S | <1e−12 | 0 | .01720 | .1312 | .1374 |

The zeros are analytic. Computed S even variances were below $1.1\times10^{-16}$. In dimension five about 88% of I's predicted ordinary-start MSE is random-start variance, $0.08565/0.09704$. The observed gap cannot all be attributed to the deterministic interpolation error of I. At ordinary start both bias and leftover noise favor S in this setting.

## 2. A direct test on the final weights

For these two checks write the output as $c\sum_j a_j\phi_j(x)$, with c the saved positive scale. The inputs can move along affine lines because equality on the unit sphere extends by homogeneity. No assumption about training dynamics is needed.

**Shared raw output.** Group parallel nonzero weights as $w_j=s_j n$ for a chosen unit representative n of each line. That group contributes
$$
 B_+r(n^Tx)^2+B_-r(-n^Tx)^2,\qquad
 B_\pm=c\sum_{j:\ \pm s_j>0}a_js_j^2 .
$$
The raw output is quadratic if and only if $B_+=B_-$ on **each** line. Sufficiency follows from $r(t)^2+r(-t)^2=t^2$. For necessity, cross the plane $n^\perp$ at a point avoiding all other planes, along n. The right second derivative minus the left one is $2(B_+-B_-)$. A quadratic has zero jump, giving the criterion. A single unopposed row with nonzero coefficient suffices to rule out a quadratic. This explains the effect of mirroring rows during training.

**Independent even output.** Suppose one active $u_j$ is nonparallel to every other factor, including its own $v_j$. At a point $x_0\in u_j^\perp$ avoiding all the other planes, cross along $u_j/\|u_j\|$. The smooth product part of the even feature contributes no first-derivative jump. The absolute product contributes
$$
 \frac{c a_j}{2}\|u_j\|\,|v_j^T x_0| .
$$
This is nonzero. Thus even averaging cannot make this fit quadratic. This is a sufficient obstruction only. Aligned, repeated or specially constructed rows can evade it. The use of isolated derivative jumps is related to [Dereich and Kassing, Lemma 3.1](https://arxiv.org/abs/2108.05643v1) on piecewise affine shallow ReLU representations.

**Measured witnesses.** For each primary fit I chose one row deterministically by largest absolute predicted jump, using for I the normalized projection of its partner onto the crossing plane. For S the crossing uses a coordinate axis projected onto the plane. The [saved clearance](../code/results/training/local_jumps.csv) bounds the step before another gate changes. On each side the whole function is quadratic in the displacement. Three evaluations per side including the common center give exact one-sided differences in exact arithmetic. For I, all five first-derivative jumps of the **even** output had magnitude 0.612–0.949, with maximum relative discrepancy $1.08\times10^{-11}$ from the formula. For S all five second-derivative jumps of the **raw** output had magnitude 1.29–3.31 with discrepancy at most $2.82\times10^{-7}$. Each is a witness of nonexactness. Jump size depends on width and scaling, and is not a test RMSE.

## 3. Why some controls hit the cap

* **Wrong target class.** Stack the symmetric coordinates of $xx^T$ into rows of Z for every signed input. For even labels y, paired squared-error decomposition bounds S train RMSE below by $\min_b\|Zb-y\|/\sqrt N$. For $x_1^4$ normalized on the sphere this is 0.333333 in three dimensions and 0.459565 in five. All ten runs attained these floors to numerical precision. More training cannot repair the mismatch. The target is evaluated only on the sphere, so this is an angular failure.
* **Almost-pairs.** After rotating the negative inputs by 0.15 radians the shared population Gram is full rank. At $d=5$ its condition number is 7,001, versus 74.5 on the positive spectrum with exact pairing. A fixed-kernel residual after T steps has form $A(f_0(X)-y)$, $A=(I-0.8K/\lambda_{\max})^T$ where T is an exponent. Its expected mean square is $(\|Ay\|^2+\operatorname{tr}(ARA^\top))/N$. At 10,000 steps this predicts training RMS 0.00172. The actual five-run pooled RMS was 0.00194. Slow modes are a plausible explanation. These runs cannot show what would happen at interpolation.
* **Almost-equal branches.** At correlation 0.9 the five d = 5 runs had mean train RMSE $5.65\times10^{-5}$ at the cap. The observed test error of 0.150 is descriptive. Exact equality of the projections has an optimizer symmetry that small perturbations need not preserve.

[All floor and conditioning calculations](../code/results/training/fit_diagnostics.csv) · [Code](../code/explain.py) · [Replayed primary parameters](../code/results/training/primary_weights.npz)
