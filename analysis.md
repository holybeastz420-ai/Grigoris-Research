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

Let $x$ be standard Gaussian and $z=Ux$ for a fixed orthogonal $U$. Each edge $e=\{i,j\}$ in a simple weighted graph defines one output $f_e(x)=\sqrt{w_e}z_i z_j$ with $i\ne j$ and $w_e>0$. An output isometry preserves the total squared loss. Work in the latent basis when writing the entries of $P$. Allow enough hidden units to cancel the tied linear skip. The current sufficient-width guess is $m\geq |E|+d$.

**Working conjecture, not a result.** For total population squared error, the optimal value at shared rank at most $r$ may be

$$
R^*(r)=\min_{S\subseteq [d],\,|S|\leq r}
\sum_{\{i,j\}\in E\,:\,i,j\notin S}w_{ij}.
$$

In words, choose up to $r$ variables. The predicted price of compression is the weight of interactions involving none of them. This would be stronger than counting parameters or checking exact representation at zero error. Even if $D$ learns arbitrary dense mixtures, a coordinate choice could attain the optimum in the hidden basis.

**Illustration of the conjecture.** Compare three unit-weight edges sharing a center with three disjoint unit-weight edges in six dimensions. At $r=1$ the predicted total residuals are 0 and 2. Each individual target is a single product in either graph. A random rotation hides the coordinate pattern from the fitted model. These are analytic predictions, with no runs behind them.

### Reasoning to carry forward

1. For fixed $D$, isolate the missing quadratic component on its nullspace. Under a Gaussian, orthogonality of centered quadratic forms suggests an unavoidable contribution $w_{ij}(p_{ii}p_{jj}+p_{ij}^2)$ per edge. Check the factor of two when using a symmetric coefficient rather than a Hessian, and track trace error when the intercept is unavailable.
2. A rank-$(d-r)$ orthogonal projection defines a projection determinantal point process on omitted coordinates. Its pair inclusion probability is $p_{ii}p_{jj}-p_{ij}^2$. The sign difference suggests splitting the lower bound into expected omitted-edge weight and a nonnegative $2\sum_e w_e p_{ij}^2$ term. A second possible route rounds the diagonal by varying two entries with fixed sum. Both mathematical devices are established techniques. Their relevance to this target family needs a prior-work check.
3. A coordinate choice should realize each covered edge with one product. Rows with a zero multiplicative factor can compensate the linear skip across outputs. Check the construction against the precise published parameterization. If the best coordinate set has a unique positive gap, near-optimal loss may force the learned subspace close to it. That possible stability result is more useful than an existence claim alone.
4. Separate the minimum over subspaces from the residual for a fitted model. If a model misses the proposed floor, test insufficient $m$, regularization, missed subspace and optimization error individually. Enumerating covers is an oracle for small graphs, not a proposed scalable solver.

**Limits.** The simple sum uses orthogonal output coefficients. Correlated outputs can cancel, repeated variables introduce diagonal terms, and non-Gaussian fourth moments can change the geometry. At small $m$ a second constraint comes from the dimension of the output span. The shared-rank and hidden-width limits need not combine by a simple rule. LayerNorm inside the branches, as in [the survey's example, App. S.2.2](https://arxiv.org/abs/2504.13112), invalidates direct use of the quadratic calculation. A claim about the full normalized architecture would be premature.

### Closest work located so far

This is an overlap log. Only the entries labeled **read** support paper-level comparisons. Other rows identify what still has to be ruled out.

| Work and depth | Overlap | Difference or unresolved risk |
|---|---|---|
| [Cheng et al., MONet](https://arxiv.org/abs/2401.17992) · read | Exactly the shared projection and the shrinkage question. | Its monomial construction and accuracy sweep leave simultaneous approximation error for a multi-output target unresolved. This is the main anchor. |
| [Chrysos et al., PDC](https://arxiv.org/abs/2104.07916) · read | Coupling and decoupling factors changes attainable polynomial coefficients. | The comparison varies factors across degrees. M fixes degree two and varies a subspace shared across outputs. |
| [Chrysos et al., Hadamard survey](https://arxiv.org/abs/2504.13112) · read | Discusses rank and shows normalization in a Mu-Layer implementation. | It motivates the constraint and narrows where the proposed calculation applies. |
| [Ta et al., low-rank adaptation in MONet](https://doi.org/10.1109/CVPR52734.2025.02267) · abstract | Same named architecture and low-rank factors. | The abstract concerns incremental learning and forgetting. Check whether the full text also bounds the function class under branch compression. |
| [Identifiability of Deep Polynomial Neural Networks](https://arxiv.org/abs/2506.17093) · abstract | Algebraic characterization of polynomial parameterizations. | Generic parameter recovery and minimum approximation error for structured targets are different questions. A rank or variety characterization inside could still subsume part of M. |
| [Independent sets and isotropic spaces](https://arxiv.org/abs/1904.03950v2) · title in M2/M3 | Direct connection between graphs and vanishing restrictions of forms. | High risk for the **zero-error threshold**. Check alternating versus symmetric forms, and whether a quantitative weighted approximation or stability theorem is already present. |
| [Wang, UW thesis on polynomial vision and compression](https://minds.wisc.edu/items/531bdb12-2f20-4a5f-bee6-a79d9aec6f24) · title | Same research setting and compression vocabulary. | Check exactly what is tied across blocks and what is limited inside one block. No inference about the thesis results yet. |
| [Tucker decomposition for interpretable neural ODEs](https://openreview.net/forum?id=1AmGKznxyD) · record | Polynomial vector fields and latent ranks. | Particularly relevant to a possible reproduction. The full workshop PDF was inaccessible. |

Also retained in [papers.md](papers.md) are leads on bilinear MLPs, tensor recompression, second-order RNNs and tree tensor networks. Search still needs to distinguish the simultaneous zero set, approximation under an input law, and recovery from examples. None of the rows rules out prior work conclusively.

### Possible small reproduction

[MONet §4.3, Eqs. 2–3](https://arxiv.org/abs/2401.17992) reports a two-species Lotka–Volterra example with 100 points over $[0,10]$. The source coefficients of $x,xy$ in the first equation are $1.56,-1.12$ and of $y,xy$ in the second are $-3.10,1.21$. The reported recovered cross terms are $-1.12001$ and $1.21001$. Both outputs use the same interaction. This is a useful one-edge sanity check, insufficient evidence for the graph claim. The [linked repository](https://github.com/ycheng-allen/Multilinear_Operator_Networks) did not yield a complete ODE recipe in the README. Initial state, derivative targets, split and fitting details need confirmation or explicit disclosure before calling a run a reproduction. These are published numbers only.

## Other observations worth preserving

- **E.** [Wu et al., Theorem 6 and App. C.3](https://arxiv.org/abs/2209.07736v2) prompted a basic identification check. At the signed standard basis, zero and $x_1x_2$ have identical values yet disagree at $e_1+e_2$. Even positive definite forms $I\pm\epsilon(e_1e_2^\top+e_2e_1^\top)$ with $0<\epsilon<1$ can agree there. Recheck the exact quantifiers, weight tying and omitted training assumptions before presenting a correction. The [proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/file/acb3565a58dea4c39c84af35d4225d97-Paper-Conference.pdf) preserve the concern. Figure 2 uses many directions and a sum of squares, so that example alone does not test invisible cross terms.
- **S.** Compare [Choraria et al., Theorem 2 and App. D](https://arxiv.org/abs/2202.13473v1) with [Wu et al., Theorem 7](https://arxiv.org/abs/2209.07736v2). If the lower bounds are per eigenvalue on $S^d$, multiplying by harmonic multiplicity of order $k^{d-1}$ should give a summable series for a bounded positive kernel. The powers recorded in the notes would violate that test in some dimensions. Check the dimension convention, multiplicities, parity subsequences, normalization and any corrections first.
- **C.** [Poly-SA, Eqs. 14–18](https://doi.org/10.1109/TPAMI.2022.3231971) keeps a diagonal channel statistic. The [two](https://arxiv.org/abs/1601.00292) [Ye–Lim papers](https://arxiv.org/abs/1603.06658) surfaced through Scholar. They are an immediate priority risk for any claimed minimum width for symmetric matrix-vector multiplication. Read their actual permitted linear forms before deciding whether a constrained approximation question survives.
- **A.** [Reverse dynamics, App. I](https://arxiv.org/abs/2605.06831v2) already distinguishes exact marginals from conditional behavior. The reported learned-score 25-mode rates are 0.078 and 0.005. A path-dependent first entry into a midpoint neighborhood changes the population under comparison. The potential contribution is a signed event-specific effect at a fixed switch time under a common inexact incoming law. The [UW diffusion thesis](https://minds.wisc.edu/items/7bcc114c-9ac4-4419-91da-4425e4bd7e46) has yet to be checked.
- **Compute.** The original environment supported small dense linear algebra, kernel quadrature, low-dimensional simulations and small controlled learning studies. There was no usable GPU. The [handoff](HANDOFF.md) records exact limits. A new environment must be measured independently.

All candidate mechanisms, including less developed alternatives, appear in [ideas.md](ideas.md). No proof, empirical result, final ranking or novelty verdict has been established.
