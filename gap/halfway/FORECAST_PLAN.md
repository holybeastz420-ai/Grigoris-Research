# Prospective measurement on known endpoints

**Declared during development fitting, before the halfway replication draws.** The uploaded claims and step 1 make the six attributes exploratory. This note defines the measurements and selection on those tasks. A later commit will freeze the selected predictor, its calibration, test tasks and failure criteria. Numerical forecasts will be committed after fitting and before any reverse sampling on the new tasks.

## Hypothesis

Guidance asks the network to reduce the distinction between the two ends. Sometimes it can move along the physical change visible **within** each observed end. Sometimes it can just erase the distinguishing features. We predict higher middle rates when the guidance direction moves a denoised observation along the first route at **both** ends on average. This is a local diagnostic. It ignores global reachability and cannot establish that the sampler follows a gradient flow between the ends.

## How to measure the direction

Write $X(z,a,b)$ for a clean rendering, $a,b$ for nuisance variables, $D(y)$ for the unconditional clean estimate, and $L(y)$ for the sum of the two log probabilities at a noisy observation $y$. The guide step direction $g$ is the gradient of $L$, multiplied by the learned diagonal reverse variance for the DDPM. For the pilot, positive scalar factors cancel in a cosine. Use the actual ensemble of log probabilities or each separate DDPM classifier as in sampling. No reverse update, clean intermediate, or generated image is used in this calculation.

At the low end take $x=X(.2,a,b)$ and $u=x-X(.05,a,b)$. At the high end take $x=X(.8,a,b)$ and $u=x-X(.95,a,b)$. These finite differences point inward using only the observed range. They require a known scalar and matched nuisance, extra information beyond image labels. At a forward-noised copy $y$ of $x$ measure

$$
T=\cos\left(g,\ \nabla_y \langle u,D(y)\rangle\right),\qquad
G=\cos(g,u).
$$

**Why T.** Let $F(y)=\langle u,D(y)\rangle$. At a differentiable point, changing $y$ by $\epsilon v$ gives $F(y+\epsilon v)-F(y)=\epsilon\,v^\top J_D(y)^\top u+o(\epsilon)$. Among steps with length $\|g\|$, the largest first-order coefficient is $\|g\|\cdot\|J_D^\top u\|$ by Cauchy–Schwarz, attained parallel to $J_D^\top u$ if both vectors are nonzero. The fraction achieved by $v=g$ is exactly T. G is the simpler version that ignores how the denoiser transforms small perturbations. At a zero vector assign 0. Test the derivative numerically. The identity says nothing about the sign of the eventual correlation. The pilot adds a scaled gradient to a clean estimate before clipping and the DDPM shifts a reverse mean. Neither actually recomputes $D(y+\epsilon g)$ in the same step.

For each seed use 128 independent uniform nuisance pairs and matched standard normal noise on the two sides at effective σ = .5, 1 and 2. Use the nearest DDPM noise level after channel averaging, the clipped source clean estimate and the pilot's native clean estimate. Average cosines equally over examples, sides, scales, classifier runs and seeds. Log zero cases. Fixed random seeds 41000+s (nuisance) and 42000+s (noise). For the DDPM use RGB inner products after tiling the single-channel direction. Store per-probe values for binary, renormalized and full reject guides.

## Competitors and choice

* The principal outcome is **strict valid middle fraction under binary pilot guidance**. Use the shift-tolerant fraction and other guide arms as secondary checks. The three DDPM tasks are a procedure comparison on already familiar attributes.
* Compute two non-guidance baselines on the same probes. The geometry baseline is the cosine of $u$ and the vector from its inner edge to the opposite inner edge. The prior baseline is the cosine of $u$ and $D(y)-x$. Also include the constant mean. No candidate uses an unobserved edge, a fitted success judge or a reverse path as an input.
* Choose **only between T and G** by smallest leave-one-attribute-out mean absolute error over the six binary strict rates. Use one slope plus intercept by least squares with nonnegative slope and clip predictions to [0,1]. T wins ties. Fit competitors the same way. Report both candidates and all baselines, even if the winning diagnostic underperforms a simple alternative. This is exploratory model selection on six observations. Do not make a significance claim from the selection score.
* Refit once on all six. Freeze this formula and the calibration before training new tasks. No recalibration after seeing any held-out rates. Predict the other arm and judge rates using separate six-task calibrations of the same selected feature. A forecast of a condition mean is not a prediction about a specific individual noise draw.
The [direction implementation](forecast.py) includes a double-precision central-difference check on six examples with a random nonlinear denoiser and reject classifier. The maximum absolute derivative discrepancy was 3.38 × 10⁻¹² or less. This checks the local identity only.
