# Phase 1 · Choosing an independent study

**31 December 2026. Awaiting the student's choice.** All 16 existing ideas were screened. No new candidates were added. [Mathematical checks](analysis.md) and [five closest works per finalist](novelty.md) inform the ranking. No experiments, baseline reproductions or claims of priority.

## Top three

1. **E · When knowing the quadratic is still insufficient.** On a circle, values along three well-chosen lines identify a quadratic. Yet the kernel for two independent rectified factors puts a corner at every training direction. Tying the factors removes the problem for paired data. Can we measure the best unavoidable off-angle error and show exactly which assumptions restore zero error? This is my recommendation. It has a small decisive example, two positive controls and a natural follow-up beyond the counterexample. The risk is that classical approximation theory already implies the sharp rate.
2. **S · Which frequencies can a finite network actually use?** A large average response to a wave may come from a few unusually large paths. Compare the predicted energy with the energy in a typical finite draw. The published spectral code also keeps a shortcut, which changes how many paths can fire. The challenge is to connect energy at initialization to learning without conflating them.
3. **M · What does one narrow branch cost across many outputs?** Draw three edges meeting at one vertex and three disjoint edges. All six targets are individually one product. With one shared direction the predicted total errors are zero and two, respectively, even after a hidden rotation. The useful question is whether the gap in fitted loss diagnoses which variables the model kept. Combining outputs, changing the input law or limiting product count can invalidate an overbroad claim.

All three can be defended using linear algebra, calculus and basic probability. For E and S, a Fourier coefficient is an average against a sine or cosine. The high-dimensional extensions are optional. No particular coursework, programming background or access to a GPU is assumed.

## Step 5 · Scores after the literature check

Use a 1–5 scale with equal weights. Originality measures distance from the closest identified result, importance asks whether a substantive conclusion would change, fit measures proximity to a specific Chrysos question, feasibility includes CPU cost and whiteboard clarity, and negative value asks whether a failed prediction would still teach us something. A 1 indicates a decisive weakness, 3 indicates a credible question with a major caveat and 5 indicates strong support. Scores are judgments, not success probabilities. A direct consequence or minor variation earns at most 2 for originality. The eleven held ideas have less detailed priority evidence. No bonus for existing notes, code or search depth.

| ID | Originality | Importance | Fit | Feasibility | Negative value | Total /25 | Decisive consideration |
|---|---:|---:|---:|---:|---:|---:|---|
| E | 4 | 5 | 5 | 5 | 5 | 24 | A failed exactness claim still yields a corrected design rule. The strongest question concerns fixed-target rates and tying. |
| S | 4 | 5 | 5 | 4 | 5 | 23 | Even a null width effect would separate asymptotic claims, parity and the implementation. Rare large paths make reliable estimates harder. |
| M | 4 | 4 | 5 | 5 | 4 | 22 | The weighted simultaneous residual appears distinctive. Reach beyond this narrow family is uncertain and the zero threshold is elementary. |
| A | 2 | 4 | 5 | 5 | 4 | 20 | Sign reversal is useful, but elementary for arbitrary incoming laws. It needs evidence of realistic prefix errors. |
| T | 2 | 4 | 5 | 5 | 3 | 19 | Directly addresses panel shift. The unrestricted result is a marginalization and parity argument. |
| C | 2 | 3 | 4 | 5 | 4 | 18 | Original threshold already known. Tied lower bound reuses a projector argument and adds a constraint. |
| I | 2 | 4 | 4 | 5 | 3 | 18 | A cloning failure could affect interpretation. Grouping indistinguishable copies is an obvious repair. |
| P | 2 | 3 | 5 | 5 | 3 | 18 | The scalar norm trade-off and skip cancellation are immediate. The multivariate case overlaps M. |
| V | 2 | 4 | 4 | 4 | 4 | 18 | Numerical soundness matters. Existing residual certificates are strong and applicability depends on the solver implementation. |
| D | 2 | 3 | 5 | 4 | 3 | 17 | A toy derivative test is easy. Isolating the cause in a normalized trained backbone is harder. |
| Z | 2 | 3 | 4 | 5 | 3 | 17 | Matching finite summaries misses dependencies by construction. A full-stream discriminator changes the question. |
| G | 1 | 3 | 5 | 5 | 2 | 16 | Class reweighting is a useful control already motivated by the paper. |
| R | 2 | 3 | 4 | 5 | 2 | 16 | Homogeneous factors can rebalance. Fixed skips reduce much of the question to P. |
| J | 1 | 3 | 4 | 5 | 2 | 15 | Missing combinations admit arbitrary completions without a structural assumption. |
| B | 1 | 3 | 4 | 4 | 2 | 14 | Marginal preservation is a standard flux calculation. Translating it into a useful intervention is harder. |
| H | 1 | 2 | 4 | 5 | 2 | 14 | The core result follows from the phase of one monomial. |

**Sensitivity.** Doubling any single axis leaves the same top three and E first. Doubling feasibility ties S and M. Removing originality entirely ties A with M for third. The choice between the leading three is close enough that a one-point difference should not override interest in the mathematics. The previous depth of work on M carries no weight.

## How the shortlist was formed

The five initial questions below are retained to show what the disproof attempts changed. Refer to [the overlap findings](novelty.md) for the current verdicts. The other eleven and the common CPU comparisons follow.

### M · Which interactions survive a shared narrow branch?

[MONet](https://arxiv.org/abs/2401.17992) §5 asks which expansions can be expressed. When each output needs a different quadratic interaction, does the smallest possible population error equal the weight of edges left uncovered by the best choice of $r$ variables?

- **Proposed insight.** Every output's quadratic coefficient must vanish when restricted to the same nullspace. On rotated Gaussian edge targets, compare Gaussian projection error with pair inclusion probabilities under a projection determinantal process. The sign of the off-diagonal term may let us separate subspace misalignment, combinatorial regret and residual fitting error.
- **Discriminating comparison.** Stars and matchings can have the same individual ranks, edge weights, input dimension, total output energy and parameter budget. The proposed error curves differ sharply. Test a hidden rotation and a known basis. Separate the common branch width $r$ from the number of products $m$.
- **If the clean prediction survives.** Ask if a unique best cover forces stability of the fitted subspace. Then investigate too few product units, nonorthogonal outputs, non-Gaussian inputs, repeated variables and normalization. The exact statement is only about one core.
- **Risk.** A graph-to-isotropic-space theorem may already give the exact-fit threshold. The meaningful target is a quantitative loss law and, if possible, a recovery diagnostic. See the [derivation notes](analysis.md) and [comparison table](novelty.md).

### E · Can a product kernel fail after the quadratic is identifiable?

[Wu et al.](https://arxiv.org/abs/2209.07736v2), Theorem 6, motivates separating radial extrapolation, identifying a quadratic from directions, and interpolation by a specific kernel. The signed-basis counterexample is in [analysis.md](analysis.md). Repairing the sampling condition alone may leave a second obstruction.

- Require the lifted measurements $x_i x_i^\top$ to span the symmetric matrices. Use antipodal pairs to control parity. Test whether the infinite-width kernel of **independent** ReLU factors still fails to reproduce even a nonzero quadratic exactly on the sphere from finitely many centers.
- The candidate mechanism is a cusp in the angular kernel at each center that finite expansions cannot cancel. Inspect the actual kernel in [Choraria et al., Eq. 6](https://arxiv.org/abs/2202.13473). Compare tied factors, for which the even part of a squared ReLU feature is quadratic. Check initialization, gradient terms, the treatment of opposite centers and the minimum-norm convention.
- Potential stronger question: how does angular error change as factor correlation approaches one, directions become dense, or antipodal symmetry is perturbed? The circle permits Fourier and aliasing checks. Include a plain quadratic kernel as a positive control.
- Audit App. C.3, especially Eqs. 37–39 and 58, against the [official supplement](https://proceedings.neurips.cc/paper_files/paper/2022/file/acb3565a58dea4c39c84af35d4225d97-Supplemental-Conference.pdf). Check independent versus shared weights and pointwise versus averaged rank. A counterexample by itself is likely too small. The [Wu thesis](https://diva-portal.org/smash/get/diva2:1698082/FULLTEXT01.pdf) could resolve the assumptions.

### S · Which frequencies are actually accessible at finite width?

[Choraria et al.](https://arxiv.org/abs/2202.13473) and [Wu et al.](https://arxiv.org/abs/2209.07736) report faster fitting of high harmonics with polynomial networks. Is this due to lifting parity zeros, a change in constants, a finite-frequency crossover, or a different tail exponent?

- Check the trace diagnostic in [analysis.md](analysis.md). The recorded lower-bound powers are $k^{-d/2-2}$ on a specified subsequence and $k^{-d/2}$ respectively. Do not use them before resolving whether they refer to per-mode or summed quantities.
- Investigate the product degree $N$ and harmonic degree $k$ jointly. For a normalized kernel proportional to $N t\kappa_1(t)\kappa_2(t)^{N-1}+\kappa_2(t)^N$, the working picture is an angular core of width $N^{-1/2}$, a band near $k\asymp\sqrt N$, and a cusp tail. A crossover near $\sqrt{N\log N}$ is speculative. Recheck the normalization and endpoint expansion.
- In a product of $N$ independent zero-bias ReLU gates a path fires at a fixed input with probability $2^{-N}$. Can finite width erase the infinite-width spectral advantage? Compare analytic quadrature with finite random-feature Gram matrices on circles and spheres. Keep degree, width, training time and normalization distinct.
- Reproduction leads are App. E of the first paper and Fig. 5 / App. E.4 of the second, including width 32,768, 1,000 samples and several harmonics. An exact kernel or reduced-width check would need clear labeling. Check the [random polynomial network paper](https://doi.org/10.1109/TNNLS.2023.3288577) and the endpoint-asymptotic literature first.

### C · How expensive is diagonal attention in channel width?

[Poly-NL](https://arxiv.org/abs/2107.02859) and [Poly-SA](https://doi.org/10.1109/TPAMI.2022.3231971) preserve access to spatial triplets. Does a diagonal cubic core also have enough independent channels to reproduce a dense covariance response?

- For an independent query $x$, a symmetric context statistic $M=X^\top X/n$ and feature dimension $d$, compare $Mx$ with $\sum_{j=1}^m b_j(a_j^\top x)(u_j^\top M v_j)$. State explicitly that freely projected queries relax some implementations. For self-queries, isolate the mixed terms instead of assuming independence.
- A dimension argument suggests $D=d(d+1)/2$ channels. The proposed matching construction uses projected simplex vertices $p_i$ with $\sum_i p_i=0$ and $\sum_i p_i p_i^\top=I$. Try the expansion $M=-\sum_{i<j}(p_i^\top M p_j)(p_i-p_j)(p_i-p_j)^\top$. This is a scratch identity for verification, without an originality claim.
- **High priority risk.** [Ye and Lim on structured matrix computations](https://arxiv.org/abs/1601.00292) and [optimal matrix-vector algorithms](https://arxiv.org/abs/1603.06658) may settle the threshold. Check if their measurement forms factor as required. Drop the threshold as a contribution if it is a direct specialization.
- What might survive is the **sub-threshold** loss curve under centered isotropic covariance fluctuations. A rank argument suggests a relative floor $1-m/D$. When is it attainable with the required factorization? Compare tied $u=v$ against independent key and value projections. Check block constructions, conditioning and an affine skip for the mean. Avoid extending conclusions to softmax or a normalized vision network.

### A · When does a stochastic suffix remove more errors than it creates?

[The 2026 diffusion paper](https://arxiv.org/abs/2605.06831) already treats conditional escape and equal exact marginals. The remaining question is the sign of the **unconditional** change when the same imperfect prefix feeds two different suffixes.

- At a fixed time $\tau$, let $q_\tau$ denote the distribution arriving from a learned or perturbed prefix, and $p_\tau$ the true marginal. For an undesirable final set $H$, let $d(x)$ be deterministic probability-flow membership and $k(x)$ the reverse-SDE conditional probability of ending in $H$.
- For exact suffixes, equal marginals suggest the gap is $\int(d-k)\,\mathrm d(q_\tau-p_\tau)$. In a separated one-dimensional Gaussian mixture, compute the deterministic preimage by quantile transport and the stochastic probability by Bayes' rule. Keep the contributions from both rescued and newly induced errors.
- Could two prefixes with the same midpoint count and a comparable error budget give opposite signs? Can a small noisy-time sample bound the sign? Check a product mixture and inexact suffixes separately. An observation conditioned on the first time a path enters a band answers a different question.
- Finite positive-variance Gaussian tails need an explicit event definition. The [dynamic guidance paper](https://arxiv.org/abs/2510.05356) and [zero-shot interpolation paper](https://arxiv.org/abs/2405.19201) have different notions of a desirable intermediate. Check the [Ashiq thesis](https://minds.wisc.edu/items/7bcc114c-9ac4-4419-91da-4425e4bd7e46). A restatement of marginal equality alone is insufficient.

## Other candidates and reasons to hold them

| ID | Question and first discriminator | Reason to hold or reject the simple version |
|---|---|---|
| P | **Can a fixed skip make the best approximation unattainable?** In [coupled CP](https://arxiv.org/abs/2003.03828), try fitting a pure even quadratic with a tied linear term. Compare with [PDC](https://arxiv.org/abs/2104.07916). | A scalar rescaling example is elementary. The interesting part would be a sharp error versus norm or optimization law. See notes below. |
| R | **When do layerwise norm caps cost expressive power?** In the [complexity bounds](https://arxiv.org/abs/2202.05068), redistribute row scales and compare the attainable functions under product and factor caps, with and without forced unit skip entries. | Homogeneous unrestricted factors may yield equivalent function classes after rescaling. Check that first. A different projection routine alone is weak. |
| V | **Can low-rank polynomial verification certify its own numerical slack?** In [VPN](https://arxiv.org/abs/2209.07235), compare a certified Hessian upper bound and a convex-solver lower bound with exact small-box optima. | Finite power iteration and finite optimization may leave gaps. Inspect the actual implementation and existing certified eigenvalue and dual-gap methods before claiming any defect. |
| H | **How much phase symmetry can a complex polynomial enforce?** [APOLLO](https://arxiv.org/abs/2206.06811) uses ordinary transposes. Compare a pure holomorphic polynomial with one containing conjugates on a global phase orbit. | Exact unit-weight equivariance already restricts homogeneous degrees. The basic observation is too familiar unless it explains a quantitative performance gap in the actual architecture. |
| I | **Is an expert specialization metric invariant to splitting a functionally identical expert?** In [µMoE](https://arxiv.org/abs/2402.12550), duplicate experts and divide their routing mass. Compare single ablations, coalition ablations and the fraction excluded as zero effect. Relate to [MxD](https://arxiv.org/abs/2505.21364). | A change in score can arise mechanically. A meaningful claim requires a function-preserving intervention under the exact gate and a comparison with existing attribution axioms. |
| B | **Can a state-dependent diffusion schedule change conditional escape while preserving the marginal law?** Compare corrected and uncorrected drifts for a noise schedule localized near a midpoint. | Adaptive stochasticity and divergence corrections are established territory. Drop a proposal that amounts only to adding noise. Related to [reverse dynamics](https://arxiv.org/abs/2605.06831). |
| T | **When does a missing sensor combination make transfer impossible?** In the [PRISM](https://arxiv.org/abs/2609.33279) setting, compare mask laws with the same budget and low-order inclusion rates. A higher-order parity label can distinguish co-observation patterns. | Separate lost Bayes information from learned shortcuts. Check whether the downward closure of source panels already characterizes identifiability in missing-data theory. Mask deletion cannot create an unseen jointly observed panel. |
| Z | **Can a generator match five direct diagnostics yet reverse a prediction?** In [ChronoFlow](https://arxiv.org/abs/2609.33276), construct laws with equal pattern, marginal, transition and correlation summaries but different timing–value dependence. | The sixth diagnostic is a learned discriminator, which could detect this change. The paper already discusses incomplete coverage. Quantitative detection limits would matter. |
| D | **Which effective degree explains gradient behavior in activation-free backbones?** Hold quadratic branches fixed and separate the effect of branching from the input-dependent divisor in [PolyNeXt](https://arxiv.org/abs/2605.20839), §5 and App. C.5. | A generic normalization ablation is too close to existing work. Require a mechanism distinguishing derivative growth from polynomial degree. |
| J | **Can an unseen conditional combination be identified at all?** [CoPE](https://arxiv.org/abs/2104.05077) motivates testing whether identical observed pairs admit different held-out joint laws despite matching attribute scores. | A one-pair failure without a structural recovery criterion would be a generic nonidentifiability example. |
| G | **Does guidance improve apparent precision by shifting probability away from rare modes?** Separate raw and class-balanced support error for [Dynamic Guidance](https://arxiv.org/abs/2510.05356). | The paper already documents class-mass skew. Keep as a potential control for A, not a standalone project as stated. |

### Additional mathematical notes retained

**P.** For $f(x)=\beta+\sum_{j=1}^m(a_j^\top x)(1+b_j^\top x)$ and target $\ell^\top x+x^\top Qx$, the span of the first factors must contain $\ell$, and the form must vanish on its orthogonal complement. For nonzero $\ell$, the working minimum-width guess is $1+\max(n_+,n_-)$ for the inertia of $Q$ restricted to $\ell^\perp$. For $\ell=0$ and $Q\ne0$, try the same expression with the full inertia, since the first factors must sum to zero. Scaling $a_j$ down and $b_j$ up might make a smaller width approach an unattained infimum. Check degeneracies, readout freedom, bias, norm growth and the existing tensor border-rank literature.

**I.** Duplicating all softmax experts equally splits mass. For entmax, the scratch logit scale for $k$ copies is $k^{1-\alpha}$, to be rederived. Top-K ties, rescaling and support size require separate checks. A probe selected for high test F1 is a different diagnostic from a causal intervention.

**Screening rule.** Exclude direct method combinations, isolated tuning changes and dataset substitutions. In particular, simply using a learned pattern generator for PRISM is already suggested by its limitations section. The scorecard above applies after the prior-work checks.

## Step 3 · Common screening test, 31 December 2026

The current machine has a quota of 4 CPUs (400,000 µs per 100,000 µs), 5 visible logical CPUs, 16 GiB of cgroup memory, 31.45 GiB of disk with 29.83 GiB free at entry, and no exposed GPU. These are proposed discriminators, **zero runs**. They target narrow mathematical claims. Reproducing large image, language or medical models is outside this budget. Even a dense 1,024 by 1,024 double matrix takes 8 MiB. Stream independent draws and use tiny models. No advanced machinery should be essential to the explanation.

I asked the same questions of each idea. Can a matched control separate the proposed cause from a simpler explanation? Does a substantive question remain after doing the elementary calculation? Is there a specific published claim or decision that would change? No credit for a long derivation, a ready implementation or an earlier search.

| ID | Small CPU comparison | Whiteboard check and first decision |
|---|---|---|
| A | Integrate two 1D Gaussian components on a grid, exchange equal masses within a band. Compare exact and shifted incoming laws. | Count both directions of crossing. Keep only if the sign can be predicted under a realistic prefix restriction. Arbitrary shifts make sign reversal easy. |
| B | Tabulate a smooth noise bump and flux on a 1D density grid, with and without the drift correction. | Balancing flux already prescribes the correction. Hold unless a new restriction yields an optimal schedule. |
| C | Enumerate bases at dimensions 2–6 and compare channel residuals with the rank floor under identity covariance. | Each channel adds one matrix direction. Check the factorization of both the measurements and the reconstruction before retaining any width claim. |
| D | Differentiate a scalar product divided by a root mean square, compare a frozen denominator at matched values over 8 layers. | The quotient rule already predicts different derivatives. Reject a normalization ablation alone. |
| E | Take 3 distinct lines with both signs in 2D, then regular polygons up to 512 vertices. Compare tied, independent and quadratic kernels. | Check three quadratic coefficients first, then corners in the fitted curve. Keep if the discrepancy survives unique identification. |
| G | Integrate errors under a 90/10 two-mode law and its 50/50 reweighting with unchanged conditional rates. | A weighted average can improve purely by changing class counts. Reject as a standalone claim. |
| H | Evaluate low-degree complex monomials at 32 phases with and without conjugation. | A term with powers p and q rotates by (p−q) times the angle. Reject this immediate frequency test as a contribution. |
| I | Clone all 4 experts twice in a small dense gate. Compare singleton removal and deleting all copies, holding the function fixed. | In entmax, scaling logits and the threshold by the same factor scales each positive mass by its power 1/(α−1). The proposed scale works for α>1. Singleton effects change mechanically. Hold pending an identifiable group rule. |
| J | Fill a missing binary outcome in a 2 by 2 table two ways, then require additive effects. | Without structure either completion works. With additive effects three corners fix the fourth. Reject this elementary dichotomy. |
| M | Enumerate all subsets at d≤12, compare analytic risks on rotated stars and matchings. Include scalar output mixing at equal energy. | Each edge must touch the selected variables for exact fit. That part is immediate. Keep the positive-error question only if dense projections and the tied skip are addressed. |
| P | Compare the Gaussian scalar fit to x² with a bounded second factor, an independent skip and a second unit. | For a(x+bx²) the risk is a²+3(ab−1)². At abs(b)≤B the optimum is 3/(1+3B²). Two units cancel the linear term. Hold the multivariate version because vanishing subspaces already explain much of it. |
| R | Balance two factor norms for a 2 by 2 matrix product, then fix a skip coefficient to one. | Multiplying one factor by c and dividing the other by c preserves the homogeneous term. Forced skips reduce to P in the simplest case. Hold. |
| S | Integrate the circle kernel and project small batches of finite features onto the same modes, varying degree and width independently. | Count live paths, then ask how much squared amplitude those paths carry. Keep if the loss of frequency information extends beyond a dead gate count. |
| T | Enumerate all 6-bit inputs with labels given by parity or its complement. Match the number of observed entries and compare panel coverage. | With independent masks, labeled source panels and no distribution shift, a containing panel suffices by marginalization. For an uncovered target panel its full parity is fair on every source panel, so either label rule fits. Strong runner-up, but the unrestricted criterion follows directly. |
| V | Solve a 2D quadratic on a box by checking corners, edge stationary points and interior stationary sets. Compare a certified bound with truncated iterations. | A Rayleigh quotient alone lower bounds the largest eigenvalue. A claim about deployed certificates needs implementation evidence. Hold. |
| Z | Enumerate short binary event streams, perturb their joint probabilities in directions preserving recorded summaries and compare a timing-based label. | Equal summaries can conceal dependence. A discriminator observing the full stream can separate different laws. Hold without a detection limit. |

**Screening decision before the literature check — A, C, E, M and S.** Each leaves a measurable quantitative question tied to a specific operator or inference claim. T is the closest alternative on practicality. It and P would need a stronger claim to displace one of the five at this stage. No replacement candidates generated.
