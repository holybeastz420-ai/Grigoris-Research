# Prospective out-of-attribute test

Specified **before any new halfway draws on the original six** and before any training on these twelve tasks. All 12 are included. The original six and all source-model results are development evidence. [Sampling and judging](PROTOCOL.md), [classifier balance measurements](TIES.md) and [projection features](FORECAST_PLAN.md) have already been specified. The final numerical predictions require fitted models on the new training ends. Commit them **before the first reverse step on any new task**, with checkpoint and input hashes. See [freeze.py](freeze.py) for the sampler guard.

## Prediction and hard test

Choose between T and G and calibrate on the original six as specified in the [development plan](FORECAST_PLAN.md). Record the fitted constants at the next freeze. The renderer source is already specified below. Its SHA-256 digest before development sampling is `c1177ba2d2a187ecd35e53f40174354e81c70f18430307b369fed89ea04b1ca4`.

Use the single selected diagnostic across all 12 tasks, guides and judges. Multiply by the corresponding fitted nonnegative slope, add the intercept and clip to [0,1]. Each outcome has its own six-task coefficients. No re-fitting, feature switching or reevaluation of cutoffs. The result on ordinary **binary guidance with the strict judge** is primary. All other forecasts, including the unselected diagnostic, are comparisons.

A useful prediction needs **all** of the following on the 12 primary rates.

* Spearman rank correlation of at least .60, computed on the clipped forecasts with average ranks for ties. Constant predictions fail.
* Mean absolute error at most .20 in fraction units, or 20 percentage points.
* Mean absolute error at least .05 smaller than predicting the mean of the six development rates for every new task.

An additional claim that the guidance diagnostic offers information beyond simple alternatives also requires at least **.03 less error than each** of two fitted competitors, geometry alone and the denoiser alone. All thresholds are judgment calls about practical utility. Reporting the strongest comparison after the test cannot rescue the designated forecast. Also report majority calls at ≥50%, mean signed error, root mean square error, each seed's error at the fixed forecast, and the range when dropping any one attribute **without** refitting. Give a one-sided descriptive permutation reference for the primary rank statistic using 199,999 random shuffles of attribute outcomes, seed 18091, with a plus-one correction. The 12 tasks are designed and related. They are neither random draws from a population of possible attributes nor 4,320 independent tests of prediction.

## Task definitions

[Rendering code](new_tasks.py). All are new to the two supplied pilots. Each is a change in a different scalar in a 16 × 16 grayscale image. Shared nuisance shifts the object center independently and uniformly by ±1 pixel along x and y. Write x,y relative to that center, with positive y pointing down. Let $s=2z-1$. The denoiser only sees z in [0,.2] or [.8,1]. The classifier also sees this range. The damaged versions can inadvertently resemble real middles, which are audited separately. No transfer of weights between attributes.

| Task | Scalar change | Intended central form |
|---|---|---|
| Aspect | Ellipse radii $3.5e^{-.44s}$ and $3.5e^{.44s}$ | Circle at constant area |
| Aperture | Radius $.8+3.1z$ of a hole inside a disc of radius 5.6 | Ring of intermediate thickness |
| Curvature | Centerline $y=3.8s(1-(x/5)^2)$ on [−5,5], full vertical thickness 2.2 | Straight ribbon between opposite bows |
| Opening | Angle $36+110z$ degrees between two length-5.7 segments with radius .95 | One chevron with the intermediate opening |
| Shear | Horizontal displacement $.7sy$ in a 5.5 × 8.5 rectangle | Upright rectangle between opposite slants |
| Balance | Left and right disc brightness $.42+.5z$ and $.92-.5z$ at x = ±3.6, radius 2.4 | Equally bright pair, fixed total continuous intensity |
| Taper | Sides at $y=\pm(2.6+1.7sx/5)$ on [−5,5] | Uniform-height strip between opposite tapers |
| Notch depth | Centered bottom cut of width 3.7 reaching $1.2+7.2z$ into a 10 × 10 square | Intermediate slot |
| Orbit | Angle $\pi(z-.5)$ from up, distance 4.9, radii 1.7 and 1.35 | Satellite above anchor |
| Phase | Fraction $.5+.3125s$ lit from the left of each chord of a disc of radius 5.25 | Half disc |
| Frequency | $.5+1.3z$ periods of a centered sine on [−5.5,5.5], amplitude 2, thickness 2.5 | Intermediate spatial frequency |
| Squareness | Exponent $5^z$ in a superellipse of radius 5.8 | Rounded shape between a diamond and a square |

The set deliberately includes changes in shape, fill, pose of a part and brightness allocation. Some are related to each other or the original six. They are a within-renderer transfer check. Testing new resolutions, natural images, an unknown physical degree of freedom or another sampler would be different claims. The approach uses more than binary labels, since it needs known matched changes **inside** each observed end. It does not need a picture from the gap as a forecast input.

## Ordering, scoring and controls

Use the pilot only, three end-to-end seeds, all four arms, the same 120 draws per arm within a seed, weight 10 for each end. Source tests end with the three development tasks as requested. A correct count is two components on Balance and Orbit and one otherwise. Strict and translation-tolerant scoring retain their fixed z windows and full-frame MSE. A translation moves the entire motif together. The additional six-task physical flags do not generalize automatically and will not be used for these tasks.

1. Fit on the specified ends. Compute diagnostic values on known ends with forward noise. Write and commit numerical predictions, including the baseline predictions.
2. Calibrate the fixed judges on synthetic controls. Warn about each judge that accepts fewer than 90% of true central controls or over 10% of the two clean extremes as middle. Also report acceptance rates of endpoint averages and unions, which may themselves be real middles on some tasks. Include every task in the test even if a judge fails.
3. Generate, score, check the noise-matched classifier balance and report. A high template score can conceal a broken object. Report component-count sensitivity separately. No alternative thresholds or judge revisions will change the pass criteria above.
