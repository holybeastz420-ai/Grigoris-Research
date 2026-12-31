# Phase 1 · evidence and open problems

**31 December 2026.** The question common to several projects is what information survives a restriction on a model or on its observations. This is my reading of the work. See the [scorecard](ideas.md) for the comparison. No project has been selected and no experiment has run.

[Reading ledger](papers.md) · [Candidate questions](ideas.md) · [Handoff and search status](HANDOFF.md)

## What the papers establish

| Theme | Evidence in the papers | Implication I would investigate |
|---|---|---|
| How products share coefficients | [PolyGAN](https://arxiv.org/abs/1908.06571), [Π-Nets](https://arxiv.org/abs/2003.03828) and the [journal extension](https://arxiv.org/abs/2006.13026) construct many orders using a limited set of factors. [PDC](https://arxiv.org/abs/2104.07916) allows different factors by degree. | Two architectures with the same maximum degree can have different attainable coefficient sets. A clean comparison needs to control both width and factor sharing. |
| Compression and expressivity | [MONet](https://arxiv.org/abs/2401.17992), Eq. 1 and App. A, shows how a compressed branch produces monomials. Table 9 varies shrinkage. Section 5 leaves the family of expressible expansions open. The [thesis](https://doi.org/10.25560/90057), §8.1.2, asks related questions about decomposition and order. | Finding a term somewhere in an expansion leaves open whether one can assign its coefficient freely across many output functions. |
| Operations versus implementations | [Poly-NL](https://arxiv.org/abs/2107.02859) and [Poly-SA](https://doi.org/10.1109/TPAMI.2022.3231971) compare triplets and channel interactions. [Regularization of polynomial networks](https://arxiv.org/abs/2303.13896) and [PolyNeXt](https://arxiv.org/abs/2605.20839) demonstrate the importance of normalization, pooling and training choices. | State the model class exactly. Input-dependent normalization changes the function. An exact result for one polynomial map would need a separate transfer check in the implemented block. |
| Learning versus representing | The [complexity paper](https://arxiv.org/abs/2202.05068) constrains factor norms. The [spectral paper](https://arxiv.org/abs/2202.13473) and [extrapolation paper](https://arxiv.org/abs/2209.07736) study learning through kernels. The [Hadamard survey](https://arxiv.org/abs/2504.13112), §§6–7, discusses rank, optimization, robustness and extrapolation. | An exact approximation floor could separate architecture error from data or optimization error. A poor learned fit alone cannot make this distinction. |
| Fidelity and interpretation | [µMoE](https://arxiv.org/abs/2402.12550) measures class dependence by ablation. [Mixture of Decoders](https://arxiv.org/abs/2505.21364) attains near-full individual expert ranks despite shared column directions. | Per-expert matrix rank, freedom across experts, and the causal role of a routed feature measure different things. Cloning or splitting experts could distort an ablation score. |
| Reliability in generation | [Zero-shot interpolation](https://arxiv.org/abs/2405.19201) values some unseen intermediates. [Dynamic Guidance](https://arxiv.org/abs/2510.05356) discourages unlikely intermediates. [Reverse dynamics](https://arxiv.org/abs/2605.06831) studies conditional escape from unstable midpoints and acknowledges equal exact marginals. | Define the valid set independently of training density. Conditional escape can improve while the population mass in an undesirable set stays constant. |
| Information lost in measurement | [PRISM](https://arxiv.org/abs/2609.33279) holds the observation count fixed on HAR-C. [ChronoFlow](https://arxiv.org/abs/2609.33276) generates counts, panels and conditional values, and reports metric-dependent effects of replacing early stages with true values. | Equal observation counts can retain different task information. It may be possible to predict exactly when a panel change makes a target unidentifiable. |
| Error correction and evaluation | [Corrective diffusion](https://arxiv.org/abs/2512.15596v3) finds a gain on injected errors and much lower recovery on naturally failing programs. [Single-pass detection](https://arxiv.org/abs/2502.15435v1) Table 8 shows sensitivity to the families used in training. | Which errors actually reach the intervention point? A conditional success rate on synthetic inputs can reverse its implication under a different input mixture. |
| Shared factors in generation | [MLC-VAE](https://arxiv.org/abs/2009.04075v1) Table 2 varies missing pairs. [MI-NeRF](https://arxiv.org/abs/2403.19920v2) App. B measures the rank of learned factors. [MIGS](https://arxiv.org/abs/2407.07284v2) App. D leaves optimal rank open. | Compare the same number of missing combinations arranged differently. A fitted matrix's rank need not reveal the rank required by the observations. |
| Which guarantees survive implementation? | [ELLE](https://arxiv.org/abs/2401.11618v2) App. B.11 gives a failure of a cheaper local linearity test. [LipsLev](https://arxiv.org/abs/2501.13676v2) bounds margins under edits. [NAS-RobBench](https://arxiv.org/abs/2403.13134v1) combines a kernel bound with finite architecture rankings. | A finite diagnostic, a mathematical guarantee and a ranking in practice each need separate evidence. For S the missing link is the width needed to observe the population spectrum. |

**Inference about the group.** The [UW site](https://grigoris.ece.wisc.edu/), [publication list](https://grigoris.ece.wisc.edu/scripts/publications.js) and recent manuscripts suggest continued interest in polynomial vision backbones, efficient tensor parameterizations, interpretable language models, diffusion errors and reliability under distribution shift. The two irregular-time-series preprints indicate a collaboration on the observation process. These are public signals. They do not establish private projects, openings or advising plans for Spring 2027. The unread portion of [the ledger](papers.md) makes the synthesis provisional.

## M · What does a shared bottleneck cost?

### Two widths, one constraint

With column-vector inputs, write the polynomial core of [MONet, Eq. 1](https://arxiv.org/abs/2401.17992) as

$$
h(x)=C\big[(Ax)\odot (BDx)+Ax\big].
$$

Here $x\in\mathbb R^d$, $A$ has $m$ rows, $D$ has $r$ rows, $B$ maps $r$ to $m$, and $C$ forms the output channels. The hidden product count is $m$. The dimension available to the **same compressed branch in every output** is at most $r$. Biases, normalization, stacking and image-level performance need separate treatment.

Every quadratic term has one leg in the row space of $D$. If $P$ projects onto $\ker D$, an attainable symmetric quadratic coefficient $H$ must satisfy $PHP=0$. This constraint holds simultaneously for all outputs. Increasing $m$ cannot remove it. The interesting case is a layer that could fit any one output on its own but fails when asked to fit them together.

### A diagnostic family

Let $x$ be standard Gaussian and $z=Ux$ for a fixed orthogonal $U$. Each edge $e=\{i,j\}$ in a simple weighted graph defines one output $f_e(x)=\sqrt{w_e}z_i z_j$ with $i\ne j$ and $w_e>0$. An output isometry preserves the total squared loss. Work in the latent basis when writing the entries of $P$. Allow enough hidden units to cancel the tied linear skip. The proposed sufficient width is $m\geq |E|+d$.

**Initial conjecture, examined below.** For total population squared error, the optimal value at shared rank at most $r$ may be

$$
R^*(r)=\min_{S\subseteq [d],\,|S|\leq r}
\sum_{\{i,j\}\in E\,:\,i,j\notin S}w_{ij}.
$$

In words, choose up to $r$ variables. The predicted price of compression is the weight of interactions involving none of them. This would be stronger than counting parameters or checking exact representation at zero error. Even if $D$ learns arbitrary dense mixtures, a coordinate choice could attain the optimum in the hidden basis.

**Illustration of the conjecture.** Compare three unit-weight edges sharing a center with three disjoint unit-weight edges in six dimensions. At $r=1$ the predicted total residuals are 0 and 2. Each individual target is a single product in either graph. A random rotation hides the coordinate pattern from the fitted model. These are analytic predictions, with no runs behind them.

### Pressure test of M · 31 December

**Screening derivation.** This checks whether the conjecture above is plausible enough to rank. It has not been numerically verified or independently reviewed. The relevant prior results and why several components are standard are in [novelty.md](novelty.md). Here r denotes the compressed dimension (called ℓ in the paper), never the shrinkage ratio. Use the bias-free core and total squared error, with unrestricted real weights. Assume $0\le r\le d$. Rotate to the latent coordinates. An isometric output embedding preserves lower bounds by projection and upper bounds by composing the readout.

**First try to refute the interpretation.** The exact threshold alone is easy. The product of two linear forms restricted to a vector space vanishes identically only if one vanishes there. Thus each exactly fitted edge requires at least one coordinate vector in the row space. The graph analogy predates this proposal. Also the problem can be trivial if one output can mix the edges, or if hidden width is binding. An exact-fit example by itself would be weak.

**Could a dense projection win at positive error?** Enlarge a deficient row space to dimension r for a lower bound. Write $P$ for the projection onto its orthogonal complement, $Q=I-P$, and $p_{ij}=P_{ij}$. For edge ij omit the square root weight temporarily and write $T=(e_i e_j^T+e_j e_i^T)/2$. For any residual matrix $R=T-H$, $PRP=PTP$. The linear skip cannot help by symmetry of the Gaussian. Expanding four Gaussian factors gives

$$
\mathbb E (z^T R z)^2=2\|R\|_F^2+(\operatorname{tr}R)^2,\qquad
2\|PTP\|_F^2=p_{ii}p_{jj}+p_{ij}^2,\qquad \operatorname{tr}(PTP)=p_{ij}.
$$

The mixed residual blocks optimally vanish. For fixed trace on Q, equal diagonal entries minimize the squared norm. Minimize $2r a^2+(p_{ij}+ra)^2$ to get $QRQ=-p_{ij}Q/(r+2)$. The r=0 case is direct. Consequently the per-edge floor with this full-rank branch is

$$
w_{ij}\left(p_{ii}p_{jj}+p_{ij}^2+\frac{2p_{ij}^2}{r+2}\right).
$$

An intercept removes only the final term. Dropping it accidentally gives an incorrect fixed-branch formula for the published core. Equality for all edges at an arbitrary fixed branch is possible at $m\ge dr+d$. The products of each coordinate with each row-space basis form span every quadratic with $PHP=0$. Use d extra rows with B zero and A the coordinate basis to cancel each output's linear part through C. This is a sufficient construction. A smaller width suffices at the global optimum.

**Rounding and recovery.** The numbers $s_i=p_{ii}$ lie in $[0,1]$ and sum to $d-r$. For any two fractional entries, slide them in opposite directions to either endpoint of the feasible interval. Choose endpoint probabilities that preserve both means. At least one entry becomes integral. The expected product of this pair decreases by the variance of the displacement. All other expected pair products stay fixed in this step. Iteration therefore produces an omitted set O of size $d-r$ with inclusion probabilities $s_i$ and expected omitted cost at most $\sum w_{ij}s_i s_j$. This is no larger than the loss bound above. Conversely, project onto the complement of a minimum-cost O. For each covered edge use its selected variable in BD and its other variable in A, route it to its output, and cancel the skip with at most d extra rows as above. Missed edges each cost their weight. This closes the proposed global formula for $m\ge |E|+d$ without any premise that optimization finds it.

If the best omitted set $O_*$ is unique with gap $\Delta>0$ to the second best, loss within $\epsilon$ of optimum implies $\Pr(O\ne O_*)\le\epsilon/\Delta$. For a rank-r branch,

$$
\|P-P_*\|_F^2=2\sum_{i\notin O_*}p_{ii}
=2\mathbb E |O\setminus O_*|\le 2\min(r,d-r)\,\epsilon/\Delta.
$$

This controls the projector only. If the fitted branch has deficient rank the argument controls its completion. If sets tie, even exact fits need not recover a coordinate subspace. For one edge in three coordinates choose a rank-two space containing its first endpoint and any linear combination of the other two coordinates.

**Counterexamples and controls.**

- Collapse the four unit edges of a complete bipartite 2 by 2 graph into one output. The target $(z_1+z_2)(z_3+z_4)$ has the same energy 4. One compressed direction suffices with a skip-cancelling unit, whereas separate outputs leave error 2 at r=1. The orthogonality restriction matters. For a full-column-rank output map the unmixed optimum times the extreme squared singular values brackets the mixed optimum by left inversion and forward composition.
- On uniformly signed coordinate axes of radius $\sqrt d$ in the latent basis, covariance is still identity but every off-diagonal target is zero. Even the weighted optimum fails. Conversely on the sphere of radius $\sqrt d$, the fourth moment scales the pure quadratic loss by $d/(d+2)$ and the sign symmetry remains. Distinguish these two tests.
- With one unit and one edge the tied skip cannot vanish without killing the product. Scaling A down by t and B up by $1/t$ takes the error to zero without attaining it. **Infimum and minimum differ.** More generally with unit weights the infimum at arbitrary m is $\max(R^*(r), |E|-m)$ where $R^*$ is the cover value. The output span has dimension at most m and the target outputs are orthonormal in mean square. Keep up to m covered edges from an optimal set and scale away their skips to approach the bound. This argument does not settle unequal weights at small m.
- A real [normalized block](https://arxiv.org/abs/2504.13112) or a second layer need not satisfy the same restrictions. The open learning question is whether an observed excess error actually tracks subspace selection once width, weight growth and fitting error are accounted for.

### Possible small reproduction

[MONet §4.3, Eqs. 2–3](https://arxiv.org/abs/2401.17992) reports a two-species Lotka–Volterra example with 100 points over $[0,10]$. The source coefficients of $x,xy$ in the first equation are $1.56,-1.12$ and of $y,xy$ in the second are $-3.10,1.21$. The reported recovered cross terms are $-1.12001$ and $1.21001$. Both outputs use the same interaction. This is a useful one-edge sanity check, insufficient evidence for the graph claim. The [linked repository](https://github.com/ycheng-allen/Multilinear_Operator_Networks) did not yield a complete ODE recipe in the README. Initial state, derivative targets, split and fitting details need confirmation or explicit disclosure before calling a run a reproduction. These are published numbers only.

## E · Identification and interpolation are different tests

The following checks use the [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/file/acb3565a58dea4c39c84af35d4225d97-Paper-Conference.pdf), pp. 4–6, [supplement](https://proceedings.neurips.cc/paper_files/paper/2022/file/acb3565a58dea4c39c84af35d4225d97-Supplemental-Conference.pdf), App. C.3, and [arXiv v2](https://arxiv.org/abs/2209.07736v2). They are analytic checks of candidate premises, with no learning runs.

**Information.** Theorem 6 allows the training set to consist solely of the signed basis. Every off-diagonal coefficient is then invisible. Even $I\pm\epsilon(e_1e_2^T+e_2e_1^T)$ for $0<\epsilon<1$ are positive definite, give identical labels there, and differ at $e_1+e_2$. No label-based learner can guarantee both. Instead require the matrices $x_i x_i^T$ to span the symmetric matrices. The basis plus normalized pair sums suffices by subtraction. Pair all directions with their negatives for the next comparison. This critique leaves degree-two radial homogeneity and the paper's many-direction examples intact.

**Kernel.** Section 3.1 specifies independent Gaussian factors. The product of expectations in Eq. 37 cannot in general be represented by taking both factors from a single draw as in Eq. 39. For example the second moment of a unit Gaussian ReLU is 1/2. Its square is 1/4, whereas the fourth moment is 3/2. Even after rescaling, the angular shapes differ. The left side of Eq. 58 at a fixed w is a sum of two outer products of rank at most one each. It cannot equal a full-rank right side in dimension three. Averaging over w would remove this rank objection, but Eq. 58 is used pointwise. Separate issues concern the step from a product to a single draw and the restrictions on the training set.

**Why a richer design alone cannot fix independent factors.** Take the zero-initial-function kernel predictor with squared loss. Each finite fit lies in the span of the kernel sections at the data. For angle $0\le\theta\le\pi$, write
$$
G=(\pi-\theta)/(2\pi),\quad C=(\sin\theta+(\pi-\theta)\cos\theta)/(2\pi),\quad
K=4\cos\theta\,G C+2C^2.
$$
This is the degree-two angular kernel of [Wu, Eq. 2](https://arxiv.org/abs/2209.07736) and [Choraria, Eq. 6](https://arxiv.org/abs/2202.13473) up to scale. Along a great circle through one center, its even extension has a corner with slope $-1/\pi$ on the right. At the antipode $C=O((\pi-\theta)^3)$, so the first derivative vanishes. Every other distinct section is smooth there. Combine duplicate centers first. Matching a smooth quadratic requires the coefficient of every corner to vanish, impossible for a nonzero target in dimension at least two. This is a statement about finite kernel spans, not arbitrary nonzero initial functions or nonlinear feature learning.

**Why tying changes the answer.** A tied neuron uses $[w^T x]_+^2$. Adding the antipodal feature recovers $(w^T x)^2$. The corresponding sum for its weight derivative is $2(w^T x)x$. All even tangent features are therefore quadratic. The Gaussian readout features span the quadratics in the even part since a nonzero symmetric matrix cannot vanish as a quadratic on Gaussian draws almost surely. For paired data the zero-start minimum-norm interpolant is even by reflection symmetry and uniqueness. It interpolates because quadratic targets belong to this feature space. Thus an identifying paired design forces exactness. A plain quadratic kernel needs only identification. Use a pseudoinverse if paired features are redundant.

**Quantitative lead to try to defeat.** On the unit circle, the proposed best root-mean-square error with n arbitrary independent-product kernel sections has order $n^{-2}$ for each fixed nonzero quadratic. This is a screening argument, pending a formal check against approximation theory.

1. For normalized Fourier coefficients, twice integrating the cosine integral by parts gives $\lambda_j\sim 1/(\pi^2 j^2)$ from the derivative jump. The piecewise second derivative is integrable and its oscillatory integral tends to zero. Low modes 0 and ±2 are positive, already from $C^2$ (the rectified cosine has nonzero constant and second coefficients).
2. A fit at angles $t_l$ has coefficients $\lambda_j b_j$ with $b_j=\sum_l a_l e^{-ijt_l}$. Take a nonzero target mode h in 0, ±2. Either its error is already at least half its magnitude or $|b_h|$ is bounded below. Pick a fixed integer L large enough that all $h+Lj$ for nonzero j lie outside the target and in the two-sided tail estimate.
3. Form the $2n$ by $2n$ matrix $B_{uv}=b_{h+L(u-v)}$. Its rank is at most n by the exponential sum. Since $|\operatorname{tr} B|\le\sqrt n\|B\|_F$, the off-diagonal squared sum is at least $2n|b_h|^2$. Each off-diagonal value occurs at most $2n$ times by lag. The unwanted modes carry at least a constant times $n^{-4}$ squared error by Parseval.
4. On a regular n-gon with $n>4$, interpolation of mode h distributes it over $h+jn$ in proportion to $\lambda_{h+jn}$ because these exponentials agree on the samples. The sum of the unwanted coefficients before normalization is $O(n^{-2})$. Superpose the three target modes to match the lower order. This gives a test at unseen angles. Training error alone cannot distinguish the kernels.

## S · Spectral claims and finite width

**Check what the index counts.** [Choraria et al.](https://arxiv.org/abs/2202.13473v1), Eqs. 7–8 and Thm. 2, and [Wu et al.](https://arxiv.org/abs/2209.07736v2), Eq. 5 and Thm. 7, expand on $S^d$ in $d+1$ variables. The displayed eigenvalue multiplies each harmonic in the degree-k block. The multiplicity grows as $k^{d-1}$. The trace for a continuous positive kernel under uniform probability is its finite diagonal integral. A degree-summed quantity would require different notation.

- The first lower power $k^{-d/2-2}$, even on the stated subsequence excluding 2 mod 4, would force a divergent trace for $d\ge4$.
- The second power $k^{-d/2}$ for fixed N would force divergence for every positive sphere dimension. Restricting to multiples of a fixed N or a parity class does not restore summability. In [App. D](https://proceedings.neurips.cc/paper_files/paper/2022/file/acb3565a58dea4c39c84af35d4225d97-Supplemental-Conference.pdf), Eqs. 62–65 pass from a product of linearization coefficients to a power estimate. Recheck multiplicities and every factor before using that calculation.
- For fixed $N\ge2$ the angular shape $K_N=2(N\cos\theta\,G C^{N-1}+C^N)$ has a nonzero linear corner at zero and none at π. Up to a global constant this holds for the displayed kernel independently of the width scaling in a finite model. [Bietti and Bach, Thms. 1 and 7](https://arxiv.org/abs/2009.14397), use ambient dimension. The first noninteger endpoint power is 1/2 on one end only, with differentiable half-power expansions from sine and arccosine. This points to $k^{-(d+1)}$ on both parities at fixed N. The circle argument above needs no general harmonic theorem. A parity gain or faster fitting in a finite band is compatible with this check.

**What the public code changes.** [The extrapolation class pinets](https://github.com/LIONS-EPFL/pntk/blob/7a301dbd340525fdfb4dd1dd48b61703f2d32fad/extra/pinet_large.py) multiplies distinct projections. [The spectral class pi_model_ntk](https://github.com/LIONS-EPFL/pntk/blob/7a301dbd340525fdfb4dd1dd48b61703f2d32fad/spectral/utils.py) updates y to y times a new ReLU **plus y**. [Its trainer](https://github.com/LIONS-EPFL/pntk/blob/7a301dbd340525fdfb4dd1dd48b61703f2d32fad/spectral/main.py) initializes Gaussian weights. The spectral generator samples in d coordinates and passes $(d-1)/2$ to the Gegenbauer evaluator. For $S^{d-1}$ the standard parameter is $(d-2)/2$. Check the exact configuration before interpreting a residual projection. The snapshot does not establish which revision produced the paper figures.

**Width diagnostic.** A single pure path is nonzero at a fixed unit input with probability $2^{-N}$. It fires somewhere on a circle with probability $N/2^{N-1}$ because all N random directions must fit in an open semicircle. Almost surely exactly one of them can start that semicircle when it exists. The released residual path needs only the first gate at a fixed input, with probability 1/2 in the bias-free case.

A sharper candidate check asks if a direction with positive infinite-width energy is observable even when many paths fire. Let $g=\sqrt 2[Z]_+$ for standard normal Z. Then $E g^2=1$, $E g=1/\sqrt\pi$ and $E g^4=6$. For a single normalized product feature $F$ and any unit-modulus Fourier mode, the expected absolute coefficient is at most $\pi^{-N/2}$ by integrating the pointwise first moment. For m paths the measured mode energy $V=m^{-1}\sum_i |\widehat F_i|^2$ therefore satisfies

$$
\Pr(V\ge u)\le u^{-1/2} E\sqrt V\le\sqrt{m/u}\,\pi^{-N/2}.
$$

This bounds diagonal Fourier energy of the finite kernel, not its ordered eigenvalues. For tangent features of a path with independent standard normal readout, each of the N vector gradient blocks has expected norm $\pi^{-N/2}$ at fixed input since $E|a|\sqrt 2\Pr(Z>0)=1/\sqrt\pi$. The readout derivative adds one more block. Normalizing by $\sqrt{N+1}$ for unit expected diagonal multiplies the bound by at most $\sqrt{N+1}$. At a threshold u comparable to a population mode, this is informative only after controlling that mode's size as N varies. For the constant mode the normalized kernel stays bounded below in an arc of width proportional to $1/\sqrt N$ near zero, but one must control the negative part and oscillations for other modes. The residual factors instead use $1+[Z]_+$, with a different first-to-second moment ratio. No universal threshold for trained networks follows. This last comparison, with the same normalization and matched frequencies, is the surviving research question.

## C · What the channel count actually measures

For the [proposed relaxation](ideas.md), take an independent isotropic query x and centered symmetric fluctuations M with identity covariance in a Frobenius-orthonormal basis. Then mean-square output error is the squared Frobenius norm of the error operator on symmetric matrices. A centered Gaussian sample covariance after scalar rescaling is one realization. Include the mean by a separate skip. For self-queries, exact polynomial equality can be tested by isolating the term linear in the query and quadratic in one other token. The independent-query risk calculation does not automatically transfer.

**Free projections.** With $D=d(d+1)/2$, the map on M is the identity into matrices, of rank D. Each channel contributes a rank-one matrix $ba^T$ times a scalar measurement. The normalized error is at least $(D-m)_+/D$ by projecting onto the channel span. This is attainable with independent u and v. Use any m diagonal entries when $m\le d$. Otherwise retain all diagonals and $m-d$ off-diagonal pairs. For a kept pair ij use measurement $M_{ij}$ times $(e_i+e_j)(e_i+e_j)^T$. For diagonal i use $e_i^T M(e_i-\sum_{j\sim i}e_j)$ times $e_i e_i^T$, summing only over kept pairs. The extra diagonals cancel. This gives the orthogonal projection onto the chosen coordinates. For $m>D$ pad with zeros. The proposed simplex identity also holds by expanding the differences, using the zero sum to kill diagonal contributions and the frame identity on both sides of M. These short constructions make the unrestricted curve a weak contribution.

**Tie u=v.** Write the target coefficients as $T_{ij,kl}=(\delta_{ik}\delta_{jl}+\delta_{il}\delta_{jk})/2$. The channel tensor is $b_i a_j u_k u_l$. Regroup indices as $(i,k),(j,l)$. A tied channel still has rank one. The target becomes half the sum of the coordinate-swap matrix and the outer product of the vectorized identity with itself. Along the identity its eigenvalue is $(d+1)/2$. On traceless symmetric and skew matrices the eigenvalues are $1/2$ and $-1/2$. Regrouping preserves the sum of squared entries, and all original tensors are symmetric in k,l. Thus exact fit requires at least $d^2$ channels, and relative error is at least $(d^2-m)_+/(4D)$ in addition to the earlier bound (take the maximum). This rank argument overlaps [established projector calculations](https://arxiv.org/abs/1302.0667).

An elementary upper bound is $d(d-1)+2d$. For each ordered off-diagonal output entry ij, use $(e_i+e_j)^T M(e_i+e_j)/2$ times $e_i e_j^T$. The correction matrix multiplying each $M_{ii}$ is supported on row i and column i, hence has rank at most two and costs at most two tied channels. The exact tied curve remains open in this screen.

**Architecture mismatch.** In [Poly-NL Eq. 6](https://arxiv.org/abs/2107.02859) the query is multiplied coordinatewise as written, and W1, W2 can differ. Even allowing copies of each raw query coordinate but no freely projected queries, each input coordinate must generate an arbitrary column of M for exactness, costing at least d channels per coordinate. Entry measurements suffice with independent projections. A tied-context result for free queries is therefore a comparison of variants, with a weaker link to the published layer.

## A · Can the unconditional sign be predicted?

[Reverse dynamics, Props. 4.7 and 5.1 and App. I](https://arxiv.org/abs/2605.06831v2) distinguishes conditioning on midpoint entry from equal marginals. For an exact suffix define H as a **specified event**, e.g. a central interval between modes. A positive-variance Gaussian mixture gives it positive mass. At fixed switch time let D be the deterministic preimage, $d=1_D$, and k the stochastic conditional event probability. Both map the correct incoming law p to the same event probability, so $\int(d-k)\,dp=0$. With incoming law q, the deterministic minus stochastic event rate equals
$$
\int(d-k)\,d(q-p)=\int_D(1-k)\,dq-\int_{D^c} k\,dq.
$$

This elementary identity already counts induced errors as well as rescues. In one dimension an increasing exact flow maps quantiles to quantiles. In a symmetric two-mode model with central H, D is a central interval and k follows by conditioning the forward Gaussian transition. If $q/p$ decreases with distance from zero, subtract its value at the edge of D inside the first integral against p. The remaining integrand is nonnegative on both sides. An increasing ratio reverses the conclusion. This is a simple sufficient ordering, not a consequence of an arbitrary learned prefix.

Conversely take two equal-p-mass subintervals of D with different average k, and adjust their density ratios from 1 to $1\pm\eta$ in opposite directions for $0<\eta<1$. Reverse that choice to get a second prefix. Both have identical D mass and total variation from p, but the gaps have opposite signs. Choose both intervals inside the same measured band to keep its count fixed as well. A central finite interval and a nondegenerate Gaussian transition give a nonconstant posterior, since it tends to zero in the tails and is analytic. Equal-band statistics alone are inadequate. This construction does not show that either perturbation is typical of learned scores. For approximate suffixes, the event gap can change by as much as the sum of the two mean absolute conditional-probability errors under q. A sign smaller than that uncertainty has no guarantee.

[Search comparisons](novelty.md) · [Scores](ideas.md). No empirical tests or baseline reproductions have been run.
