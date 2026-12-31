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

## Other observations worth preserving

- **E.** [Wu et al., Theorem 6 and App. C.3](https://arxiv.org/abs/2209.07736v2) prompted a basic identification check. At the signed standard basis, zero and $x_1x_2$ have identical values yet disagree at $e_1+e_2$. Even positive definite forms $I\pm\epsilon(e_1e_2^\top+e_2e_1^\top)$ with $0<\epsilon<1$ can agree there. Recheck the exact quantifiers, weight tying and omitted training assumptions before presenting a correction. The [proceedings](https://proceedings.neurips.cc/paper_files/paper/2022/file/acb3565a58dea4c39c84af35d4225d97-Paper-Conference.pdf) preserve the concern. Figure 2 uses many directions and a sum of squares, so that example alone does not test invisible cross terms.
- **S.** Compare [Choraria et al., Theorem 2 and App. D](https://arxiv.org/abs/2202.13473v1) with [Wu et al., Theorem 7](https://arxiv.org/abs/2209.07736v2). If the lower bounds are per eigenvalue on $S^d$, multiplying by harmonic multiplicity of order $k^{d-1}$ should give a summable series for a bounded positive kernel. The powers recorded in the notes would violate that test in some dimensions. Check the dimension convention, multiplicities, parity subsequences, normalization and any corrections first.
- **C.** [Poly-SA, Eqs. 14–18](https://doi.org/10.1109/TPAMI.2022.3231971) keeps a diagonal channel statistic. The [two](https://arxiv.org/abs/1601.00292) [Ye–Lim papers](https://arxiv.org/abs/1603.06658) surfaced through Scholar. They are an immediate priority risk for any claimed minimum width for symmetric matrix-vector multiplication. Read their actual permitted linear forms before deciding whether a constrained approximation question survives.
- **A.** [Reverse dynamics, App. I](https://arxiv.org/abs/2605.06831v2) already distinguishes exact marginals from conditional behavior. The reported learned-score 25-mode rates are 0.078 and 0.005. A path-dependent first entry into a midpoint neighborhood changes the population under comparison. The potential contribution is a signed event-specific effect at a fixed switch time under a common inexact incoming law. The [UW diffusion thesis](https://minds.wisc.edu/items/7bcc114c-9ac4-4419-91da-4425e4bd7e46) has yet to be checked.
- **Compute.** The original environment supported small dense linear algebra, kernel quadrature, low-dimensional simulations and small controlled learning studies. There was no usable GPU. The [handoff](HANDOFF.md) records exact limits. A new environment must be measured independently.

All candidate mechanisms, including less developed alternatives, appear in [ideas.md](ideas.md). No proof, empirical result, final ranking or novelty verdict has been established.
