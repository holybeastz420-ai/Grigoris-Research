# Why zero middles can mean two different things

![Matched pilot samples and predicted peak brightness](figures/position-trace.png)

**1. Start with the actual sampler.** At noisy image $y=X+\sigma\epsilon$ write $A,B$ for the two exact conditional means of the clean image, $U$ for the unconditional mean, and $p=\Pr(C=0\mid y)$. The two endpoint classes partition the data and have the same noise process. Conditioning on the label gives $U=pA+(1-p)B$. The pilot's weight-2 clean-image estimate is

$$
U+2\big[(A+B)/2-U\big]=A+B-U=(1-p)A+pB.
$$

So exact guidance swaps the two probabilities. Every training image has black columns 7 and 8 (zero-based). Every one of these four estimates must also be black there. The final step returns the estimate. A true centered disc requires ink in both columns. This argument concerns exact images. A loose template judge might still accept a near-boundary impostor. It also assumes exact conditional means. Other guidance weights, a separately trained classifier, and the source DDPM's learned variance update require different analyses.

A second implication is easy to check. Sum pixel brightness in [0,1] before clipping. On the 6,000 images in seed 0 the sum is between 12.1875 and 13. Any convex combination stays in those bounds. A truly blank frame is impossible for that estimate. With the empirical posterior computed directly, the [same 160 noise fields](results/conflict/exact_position_0.csv) give 160 valid endpoints and zero middles. Compute the posterior by weighting each training image $x_i$ by $\exp(-\lVert y-x_i\rVert^2/(2\sigma^2))$ and normalizing, inside each class for $A,B$ and over all images for $U$. No theorem about convergence of a continuous-time sampler is needed.

**2. Inspect the learned estimate.** The neural network is trained on typical noisy endpoint images. Its predictions at a shared off-distribution input need not satisfy the identity. On the [guided trajectory](results/conflict/pilot_position_0_branches.csv.gz), the median peak on a black-to-white scale at step 24 is 0.316, against 0.999 for exact guidance on the *same noisy inputs*. At step 28 even the two separate class estimates have median peaks near 0.13. At the final step the median total brightness is 14.31 but the median peak is 0.29. Much of the light is diffuse. The common description “blank” reflects the detector's threshold. Among the 160 draws, 139 have no detected object. The learned failure to make a distinct object is additional to the exact model's support limitation. Neither observation implies that every diffusion model must fail on position.

**3. Change the symmetry.** Let $T$ circularly shift the columns by one. In the cyclic network every convolution respects the wrap. The remaining operations use only pointwise channel transforms, spatially symmetric reductions, y-only pooling and y-only row mixing shared across x. Hence $D(Ty,\sigma,c)=T D(y,\sigma,c)$ for any fixed label. Scalar linear combinations, the two Heun evaluations and addition of shifted noise all commute with $T$. By induction the sampler maps a shifted noise history to a shifted result. The independent Gaussian history has the same distribution after shifting, so the output law is invariant. For any success test $h$ this gives

$$
\mathbb E h(X)=\mathbb E\!\left[\frac1{16}\sum_{k=0}^{15} h(T^k X)\right].
$$

The right side is the random-placement baseline, measurable from the draws. The population right-class data are also the left-class data shifted by eight columns. An equivariant predictor has identical population squared-error objectives for the two classes, by a change of variables using that shift. The class-conditioned outputs can therefore coincide at a common optimum. Finite data, shared parameters and finite optimization need not realize this. Exact symmetry by itself does **not** imply valid shapes. It predicts where a shape can appear, and why class-free guidance might add little.

**4. A separate classifier changes the argument.** Its position-sensitive gradient breaks the symmetry. The product of two binary class probabilities is largest at $p=1/2$, regardless of what caused the uncertainty. The [classifier probe](results/classifier_objective.csv) measures $-\log(4p(1-p))$, averaged across classifiers before taking the median across draws. At $\sigma=1$, the penalty for a blank is 0.173, lower than 0.299 for a central dot. For length it is 5.50 versus 1.07 for a central bar. This is evidence for an ambiguity in the reward. It does not prove that every trajectory optimizes it globally.
