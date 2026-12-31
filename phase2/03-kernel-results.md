# Step 3 · Which quadratic fits generalize?

**All 168 rank and exactness predictions for the two tangent kernels matched.** This is numerical evidence for the [proved result](01-weight-sharing.md) on four dimensions, seven designs and three quadratics. Only paired directions count toward the shared kernel's guaranteed quadratic space. The independent kernel interpolated the same examples but always left some error on new directions. All results on this page use zero initial function. Ordinary nonlinear training is a separate test.

![Shared error with missing signs and independent approximation on the circle](../code/results/kernel/kernels.png)

Panel A uses the same mixed target in all rows. Every design shown identifies all 15 coefficients in dimension 5. Panels B and C use the two-dimensional target or the indicated individual Fourier modes. Signed center count n includes both members of a pair.

## 1. Angular predictions in several dimensions

Test RMSE on the mixed target of population RMS one. The balanced design has $2d^2$ examples. Each test set consists of 2,048 directions and their opposites. RF trains only the readout in the population limit. Quadratic regression is an oracle for the assumed target class.

| d | Training examples | Independent | Shared | Independent RF | Shared RF | ReLU tangent | Quadratic regression |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 0.04441 | 1.82e−15 | 0.00636 | 9.63e−16 | 0.08086 | 7.44e−16 |
| 3 | 18 | 0.07505 | 1.57e−15 | 0.02416 | 1.68e−15 | 0.11490 | 2.97e−16 |
| 5 | 50 | 0.10675 | 1.76e−15 | 0.04100 | 5.67e−15 | 0.15000 | 8.79e−16 |
| 8 | 128 | 0.11776 | 3.38e−15 | 0.04848 | 1.99e−14 | 0.15788 | 9.85e−16 |

* In the [504 design rows](../code/results/kernel/designs.csv), S recovered 51 of 84 targets to the $10^{-8}$ maximum-error threshold. The largest maximum error among those 51 was $6.20\times10^{-14}$. The smallest maximum error among the other 33 was 0.103. I recovered 0 of 84, with smallest maximum error 0.0204. Both interpolated, with worst training RMSE $1.56\times10^{-14}$. These counts reflect a designed test suite, not a population frequency.
* For $d=5$, signed axes alone suffice for S on the identity target. Adding one unpaired sum for each pair of coordinates identifies all quadratics. The mixed target still has RMSE 0.402. Including 14 of 15 opposite inputs leaves 0.0880. The final opposite input reduces it to $4.17\times10^{-15}$. Adding ten more *unpaired* directions retains exactness. For 25 pairs the S Gram rank is 40 despite 50 observations, as predicted by $50-25+15$.
* Explicit quadratic regression recovered every target on every identifying design to maximum error below $2\times10^{-14}$. The independent RF baseline also improved substantially on the full independent kernel. This rules out any claim that a product network is the preferred way to fit a known quadratic.
* The [one-dimensional control](../code/results/kernel/identification.csv) recovered both rays exactly. In each higher dimension the two positive-definite matrices with off-diagonal entries $\pm0.5$ give identical labels on the signed axes. Their correct held-out labels are 0.5 and 1.5. Every algorithm tested there gave the same prediction for the two training sets.

## 2. Reproduction and validation of the kernels

For [Choraria et al., Theorem 1, Eq. 6](https://arxiv.org/pdf/2202.13473v1#page=4), the independent scaling is $\sqrt{2/m}$. The published equation implies diagonal 1.5, orthogonal $1/(2\pi^2)=0.05066$ and antipodal 0. At $d=5$, width 65,536, empirical means over five seeds were **1.509** [1.467, 1.550], **0.05205** [0.04994, 0.05417] and **0** [0, 0]. These reference numbers come from evaluating their equation. The shared calculation instead uses $1/\sqrt m$ and gives 3.5, 0.25 and 0. Empirical means were 3.537 [3.466, 3.609], 0.24867 [0.24513, 0.25221] and 0.

| d | Relative Gram error I at 64 | I at 65,536 [95% CI] | S at 64 | S at 65,536 [95% CI] |
|---:|---:|---:|---:|---:|
| 2 | .589 | .0172 [.0094, .0250] | .451 | .0149 [.0088, .0211] |
| 3 | .623 | .0156 [.0103, .0208] | .361 | .0117 [.0087, .0147] |
| 5 | .522 | .0160 [.0090, .0229] | .450 | .0137 [.0078, .0196] |
| 8 | .609 | .0154 [.0075, .0232] | .540 | .0171 [.0036, .0306] |

[All 160 Jacobian probes](../code/results/kernel/jacobians.csv) and [summaries](../code/results/kernel/jacobian_summary.csv) include intermediate widths and separate readout and hidden terms. The six probes lie in a common plane, so this checks scaling in different ambient dimensions. The larger design experiment above uses all coordinates. [Central differences](../code/results/kernel/derivatives.csv) on every parameter at width eight gave worst discrepancy $4.30\times10^{-10}$ across vector products and Gram entries. Off-unit scaling agreed within $7.11\times10^{-15}$. [Cusp estimates](../code/results/kernel/cusps.csv) at angle 0.001 were 0.159905 versus 0.159155 for the independent linear term, and 0.21220670 versus 0.21220659 for the shared cubic term. Both met the 2% test.

## 3. Circle constants and a numerical failure

The [42 integrated Fourier coefficients](../code/results/kernel/fourier.csv) through order 20 agreed with the [formulas](01-circle.md) to $2.23\times10^{-16}$ absolute error. The order of convergence [follows from prior work](02-rate-prior-work.md).

| Target | Predicted limit of $n^2$ RMSE | Measured at 512 | Slope on n ≥ 128 |
|---|---:|---:|---:|
| Constant | 1.003193 | 1.003216 | −2.00024 |
| Cosine of twice the angle | 1.539236 | 1.539322 | −2.00058 |
| Sine of twice the angle | 1.539236 | 1.539322 | −2.00058 |
| Mixed | 2.079379 | 2.079494 | −2.00057 |

* In the [first run](../code/results/kernel/explicit_inverse/circle.csv) six even-grid S results missed the $10^{-8}$ criterion at n = 384 and 512. The worst was $1.05\times10^{-7}$. At 512 the retained spectrum spans a factor $2.61\times10^9$. The train residual was already too large. Explicitly assembling $V\Lambda^\dagger V^T$ before multiplying y introduced cancellation.
* I kept the identical eigensystem and cutoff, changing the evaluation order to $(V\Lambda^\dagger)(V^Ty)$. In the [factored run](../code/results/kernel/circle.csv) every even-grid S RMSE was below $2\times10^{-15}$. Odd grids had no pairs. The mixed S error fell from 0.188 at five to $1.96\times10^{-8}$ at 127. Tiny finite error on dense unpaired inputs can look exact in a plot.
* For I, integrated interpolation error differed from the alias prediction by at most $1.11\times10^{-9}$ **relative**. Best integrated least-squares error on grids through 128 differed from its formula by at most $4.11\times10^{-12}$ relative. At 128 the mixed interpolation-to-best error ratio was 2.448 versus the limiting $\sqrt6=2.449$. Every grid and all [50 irregular trials](../code/results/kernel/irregular.csv) exceeded the conservative lower bound by a factor of at least 720. This is weak evidence about optimal placement.
* At n = 256 mixed I RMSE was $3.17\times10^{-5}$ on the regular grid, $4.10\times10^{-5}$ [3.99, 4.21] in units of $10^{-5}$ under jitter and $2.72\times10^{-4}$ [1.92, 3.53] in units of $10^{-4}$ for independent random angles. See [all irregular intervals and conditioning](../code/results/kernel/irregular_summary.csv). This does not estimate an asymptotic rate for random sampling.

## 4. A separate numerical baseline

[Beaglehole, Belkin and Pandit, Fig. 6.1b and §6](https://arxiv.org/pdf/2205.13525v3#page=11) describe optimum $M/N$ as roughly 1. Repeating the $N=20$ cosine calculation with variance 1 and their Proposition 4.2 wrapped Laplace spectrum gives a [grid minimum](../code/results/kernel/laplace_reference.csv) at **0.65** for full expected MSE (0.40639) and **0.70** for approximation plus noisy estimation error (0.32804). At ratio 1 the values are 0.42382 and 0.35043. This reproduces the scale and trade-off, without matching 1 literally.

A separate check avoids the Gram solver. Between consecutive samples of distance L each translated wrapped exponential solves $f''=M^2f$. Therefore the interpolant at offset x uses just the two endpoint weights $\sinh(M(L-x))/\sinh(ML)$ and $\sinh(Mx)/\sinh(ML)$. Averaging the squared cosine residual over the 20 phases and adding the sum of squared weights gives the conditional MSE. Adaptive integration agreed with the full error curve to $2.2\times10^{-15}$ over 100 bandwidths. The omitted noise-free term accounts for part of the distinction between the two minima. I cannot infer the source of any remaining difference from the figure.

[Reproduce](../code/README.md) · [Fixed protocol](protocol.md) · [Run history](run-log.md)
