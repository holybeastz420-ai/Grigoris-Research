# Step 4 · Does the gap survive moving the weights?

**Yes on the paired quadratic task.** Sharing reduced ordinary single-pass error in every matched main run. It did **not** usually give exact single-pass predictions. Exactness concerns the even component once the network fits enough paired directions. A wider network can still be wrong on a new direction because its initial output was random. The effect changes under different input coverage and can reverse for a different target class.

## The prespecified test

Dimension 5, 50 inputs, 1,024 rows, ordinary Gaussian initialization, one dense indefinite quadratic of population RMS one, full-batch GD, 4,096 held-out points. All ten training RMSEs were below $10^{-7}$. Each column below is the mean of five seed-level RMSEs, with 95% Student intervals. Each difference is computed within a seed first. Lower error is better.

| Test quantity | Independent I | Shared S | I minus S [95% CI] |
|---|---:|---:|---:|
| **Single pass, primary** | **0.3275** [0.2810, 0.3739] | **0.1377** [0.1165, 0.1590] | **0.1897 [0.1292, 0.2502]** |
| Two-pass average | 0.2347 [0.2083, 0.2612] | $3.19\times10^{-9}$ | 0.2347 [0.2083, 0.2612] |
| Odd component alone | 0.2273 [0.1787, 0.2759] | 0.1377 [0.1165, 0.1590] | 0.0896 [0.0289, 0.1502] |

This met the [advance rule](protocol.md) of a mean gap at least 0.01, a strictly positive lower endpoint and every seed fitted in both models. The five raw pairs were 0.3770 / 0.1142, 0.3047 / 0.1549, 0.3578 / 0.1415, 0.3051 / 0.1514 and 0.2927 / 0.1268 in seed order. Five wins give **two-sided exact sign p = 0.0625**. The t result relies on approximate normality of seed differences. The data are too small for a distribution-free 5% two-sided claim. The mean squared error decomposition is exact per seed. Squaring separate means in this table need not reproduce it.

## Width and initialization

![Mean raw test RMSE with 95 percent seed intervals in each dimension](../code/results/training/widths.png)

Solid lines use random initial output. Dashed lines subtract a frozen initial copy at both train and test time. Shaded regions are pointwise 95% t intervals. Vertical scales differ across panels.

Ordinary-start means and paired intervals are below. Width is number of product rows.

| d | Width | I | S | Gap [95% CI] |
|---:|---:|---:|---:|---:|
| 2 | 64 | .1068 | .0272 | .0796 [.0474, .1119] |
| 2 | 256 | .0919 | .0187 | .0733 [.0418, .1047] |
| 2 | 1,024 | .1221 | .0267 | .0953 [.0511, .1396] |
| 2 | 4,096 | .1234 | .0305 | .0929 [.0502, .1356] |
| 3 | 64 | .2130 | .0733 | .1396 [.0637, .2155] |
| 3 | 256 | .2387 | .0561 | .1827 [.0870, .2783] |
| 3 | 1,024 | .2146 | .0660 | .1486 [.0860, .2112] |
| 3 | 4,096 | .2057 | .0580 | .1477 [.1160, .1795] |
| 5 | 64 | .3101 | .1633 | .1468 [.0569, .2366] |
| 5 | 256 | .3110 | .1228 | .1881 [.1454, .2309] |
| 5 | 1,024 | .3275 | .1377 | .1897 [.1292, .2502] |
| 5 | 4,096 | .3288 | .1337 | .1951 [.1688, .2215] |

All 240 main fits met the stopping tolerance. All six large-width ordinary cells met the broader rule. The same held for the other six ordinary and all twelve centered cells. These are repeated, correlated comparisons. The [seed streams](../code/products.py) share parameters across widths, and five independent starts do not become 120 independent replications. The [full summaries](../code/results/training/fit_summary.csv) include centered means and intervals for each model. The [paired table](../code/results/training/paired_gaps.csv) retains each contrast, including the failures.

At $d=5$ and width 4,096 centering reduced I to 0.1076 and S to 0.0145. The zero-start kernel values were 0.1068 and approximately zero. At ordinary start, increasing width from 1,024 to 4,096 changed S from 0.1377 to 0.1337. A [random-initialization variance calculation](04-mechanism.md) explains the difference between the two procedures. The calculation accounts for most of I's predicted ordinary error as well. It would be misleading to attribute the entire observed gap to the exact-interpolation theorem.

## What changed during real training?

The implementation recomputes activations and all gradients at every update. At the primary setting I and S moved 4.66% and 6.32% of their initial parameter norms. Their training tangent matrices changed 5.03% and 2.36% in relative Frobenius norm. Mean test RMS distances to their **own converged initial linearizations** were 0.0391 and 0.00787. At width 64 the corresponding kernel changes were 35.8% and 32.2%, with prediction distances 0.223 and 0.0884. The advantage is visible even where the frozen approximation is visibly imperfect. This provides limited evidence about feature learning beyond the specific small models.

The comparison holds scale and training rule fixed. Initial output variance is one per model, learning rate uses the same initial largest-eigenvalue rule, and both get the same tolerance and step cap. There was no test-driven tuning. Compute consumed can differ. In the primary test I took 680 updates on average and S took 1,311. Matching parameter budgets and testing Adam below address two alternative explanations.

## What sharing buys

![Signed residual around the circle for ordinary and opposite-averaged predictions](../code/results/training/angles.png)

One full circle, dimension 2, width 1,024, ordinary start, first seed (17). Open markers show training directions at zero residual to plotting precision. Each curve uses held-out angles. The shared model's solid residual changes sign across opposite inputs. Its dashed average sits on zero. The independent dashed residual still bends between sampled lines.

* For arbitrary final parameters, $r(t)^2+r(-t)^2=t^2$ makes the shared even part quadratic. Across all 205 shared fits, including the controls, direct evaluation of the final quadratic matrix agreed with averaging to within $1.07\times10^{-14}$. All 180 eligible paired quadratic S fits satisfied the [finite-residual bound](01-weight-sharing.md). The worst ratio of observed maximum even error to the bound was 0.781. The largest parity decomposition error among all 410 product fits was $6.60\times10^{-17}$.
* The independent even part contains $|u^Tx|\,|v^Tx|$. [Derivative checks on the saved weights](04-mechanism.md) locate a first-derivative jump in each primary independent even fit. They also locate a second-derivative jump in each primary raw shared fit. Small residuals alone would not establish this.
* For exact quadratic labels and accurate paired fits, S can use the **explicit matrix** $\tfrac c2\sum_j a_j w_jw_j^T$ instead of two forward passes, with c the output scale and the initial matrix subtracted if centered. This assumes an even target. Ordinary quadratic regression already solves this noiseless problem exactly and more simply. The point of this study is to understand the inductive bias.

## Controls and failures

Five seeds per architecture. The following contrasts use the same $d=5$ mixed target unless stated. Means refer to raw RMSE. The intervals below are paired t intervals for I minus S.

| Change | I | S | Gap [95% CI] | Interpretation |
|---|---:|---:|---:|---|
| Mirror the rows at initialization | .3035 | $1.13\times10^{-7}$ | .3035 [.2439, .3631] | Both stay even. Only S reaches near-training precision on new directions. |
| Full-batch Adam | .3354 | .1329 | .2025 [.1470, .2581] | The GD choice alone does not explain the gap. |
| Match parameter count | .3275 | .1411 | .1864 [.1383, .2345] | 1,024 independent versus 1,877 shared rows, 11,264 versus 11,262 trainable scalars. |
| Start separate branches identically, halve shared hidden rate | .1378 | .1378 | 0 [0, 0] | Equal projections persist under exchange-symmetric GD. Storing one array is not essential. |
| Start separate branches with correlation .9 | .1500 | .1377 | .0122 [.0006, .0239] | All I fits missed the train criterion. In d = 2 and 3 both fit but intervals included zero. |
| Perturb every opposite by 0.15 radians | .3335 | .1142 | .2193 [.1591, .2795] | All S fits missed the train criterion. New small eigenvalues make this an optimization confound. |
| Change target to normalized $x_1^4$ | .3480 | .3862 | −.0381 [−.0610, −.0153] | **Reversal.** S cannot even match these training labels. |

In all three dimensions mirroring kept odd RMS below $3.67\times10^{-16}$ for both models. Equal separate factors and half-rate sharing produced identical predictions to the last stored bit in all 15 comparisons. This matters for the wording of the claim. The experiment changes both the joint initialization of the two projections and their parameterization. The structural change is using the **same projection** within a row.

In all, 33 of 410 runs reached the step cap. Three near-equal runs in dimension 3 still met the looser fit criterion. The other 30 were five near-equal I runs in dimension 5, 15 perturbed S runs, and ten quartic S runs. None were discarded. [The projection floors and slow-mode check](04-mechanism.md) distinguish architectural and optimization explanations. No failed fit counts as support for a gap after interpolation.

## External experiment reconstruction

[Wu et al., Fig. 2 and Appendix E.1](https://arxiv.org/abs/2209.07736v2) compare broad directional support, both coordinates positive, and a conventional neural network for $x_1^2+x_2^2$. I used all specified training counts and Adam settings, with explicit [implementation choices](protocol.md) where a figure-specific configuration was missing. This is a qualitative replication. There are no published scalar errors for that figure. The [kernel checks](03-kernel-results.md) give separate quantitative comparisons to published theory and a reported numerical optimum.

| Model and training region | Mean train RMSE | Relative RMSE at radius 1 | Relative RMSE at radius 2 [95% CI] |
|---|---:|---:|---:|
| I, full disk | .0455 | .0396 | .0396 [.0098, .0695] |
| S, full disk | .0581 | .0503 | .0503 [.0279, .0727] |
| Three-linear-layer ReLU, full disk | .2311 | .1338 | .4335 [.4316, .4355] |
| I, first quadrant | .0283 | 1.2019 | 1.2019 [.9639, 1.4399] |
| S, first quadrant | .0317 | 1.0995 | 1.0995 [.6106, 1.5884] |

Relative error divides by the true value $r^2$. On the radius-two test the independent full-disk advantage over restricted inputs was 1.1622 [0.9446, 1.3799], and over the conventional network 0.3939 [0.3630, 0.4248]. This agrees with the reported direction of the effects. The comparison includes differences in training fit. Positive homogeneity fixes the radial law of each architecture. For I and S the relative error is constant along each ray.

**Sharing did not show a general advantage here.** The full-disk I minus S estimate was −0.0106 [−0.0256, 0.0043]. In the quadrant comparison it was 0.1024 [−0.2505, 0.4552]. This setting changes the target, optimizer, number of inputs, width and exact pairing together. It cannot isolate which change matters. [Raw trials](../code/results/training/support.csv) · [All intervals](../code/results/training/support_summary.csv) · [Matched comparisons](../code/results/training/support_gaps.csv).

## Scope

One deliberately simple noiseless study with fixed designs, one rotated main target per dimension, one synthetic support reproduction, specific Gaussian scaling, no biases, one product block and five seeds. The independent architecture can represent quadratics by construction. No result shows that other training dynamics cannot find such representations. The shared architecture can be too restrictive. The result makes a mechanistic claim on a defined problem, with no evidence of superiority on natural datasets or deep architectures.

[Reproduce from source](../code/README.md) · [410 per-run rows](../code/results/training/fits.csv) · [Run history](run-log.md) · [Prior work](../novelty.md)
