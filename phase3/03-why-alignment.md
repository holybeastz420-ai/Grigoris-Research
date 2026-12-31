# What pushes the two reads together?

This is a **local explanation after the grid**. It distinguishes a learning signal that moves the two vectors together from a signal that rewards their product. The only prospective prediction in this phase is the [separate crossover test](04-prediction.md).

Consider the same fitted-intercept model and gradient flow for half mean squared error. For bilinear gates define $A=E[(y-f(x))xx^\top]$ using the current residual (the expectation can also be a sample mean). With $g,v$ of unit norm, write $c=g^\top v$ and let $P$ project onto their plane, for $|c|<1$. Direct differentiation gives

$$
\dot a=g^\top A v/\sqrt m,\qquad
\dot g=a A v/\sqrt m,\qquad
\dot v=a A g/\sqrt m.
$$

The intercept contributes no gradient term because the residual has zero mean. Differentiating **normalized** cosine at this point gives

$$
\dot c=\frac{a}{\sqrt m}(g^\top A g+v^\top A v-2c\,g^\top A v)
      =\frac{a}{\sqrt m}(1-c^2)\mathrm{tr}(PA).
$$

The last equality follows by taking the orthonormal basis $g,(v-cg)/\sqrt{1-c^2}$. Thus whether absolute alignment increases depends on the sign of $c\,a\,\mathrm{tr}(PA)$, whereas the readout responds to the cross term $g^\top A v$. For example, the two coordinate axes can carry a strong off-diagonal interaction with zero sum of diagonal responses. Learning the product need not require closing the angle. This identity uses a unit-norm instant. It is not a trajectory equation at arbitrary norms.

At a zero readout the first angular velocity vanishes. For centrally symmetric inputs and an even target, at initialization the same gradient formulas for the three gates acquire a factor $k=1,1/2,1/2$. Indeed the odd part of the feature integrates to zero against an even residual, as do its derivatives with respect to the reads. For ReLU assume zero probability of a gate exactly at its kink. The identity for $\dot a$ holds at time zero and the read-update formulas hold to first order in time, since they multiply a continuous gradient factor by $a$ starting at zero. The residual may later lose this symmetry.

Differentiating once more at time zero for fixed $0<|c|<1$ yields

$$
\left.\frac{d^2|c|}{dt^2}\right|_0
=\frac{k^2}{m}\operatorname{sign}(c)(1-c^2)(g^\top A_0 v)\,\mathrm{tr}(P A_0).
$$

Under isotropic initialization conditional on the plane and signed angle, $g$ is uniform in the plane and the perpendicular component of $v$ has either sign with equal probability. Hence $E[g^\top A_0 v\mid P,c]=c\,\mathrm{tr}(P A_0)/2$. The conditional mean initial acceleration is

$$
\frac{k^2}{2m}|c|(1-c^2)\,\mathrm{tr}(P A_0)^2.
$$

This explains how an initially tiny average change can be larger for residuals whose diagonal contributions add across the plane. Opposite signs can cancel. A shuffled finite sample can still give a nonzero squared trace, which is why the control matters. This calculation gives no finite-time guarantee for a 512-step run, especially on asymmetric data or the mixed target. It does not imply that angle growth causes a test advantage.
**Check on a separate fixture.** For 32 evenly spaced orientations in a fixed plane, an antipodally symmetric 200-point fixture and four signed cosines, [a central derivative of the actual gradient field](code/check_angles.py) reproduced the per-row formula within $6.3\times10^{-17}$ and the plane average within $10^{-11}$ for all gates. [All 12 checks](results/angular_check.csv) verify the algebra. This symmetric fixture is not a training benchmark.
