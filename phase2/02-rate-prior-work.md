# Does the circle rate follow from prior work?

**Yes.** The order $n^{-2}$ in root mean square, including the lower bound for **each fixed nonzero quadratic** with centers chosen for that target, follows from established results. Credit the quadrature bound of [Krieg and Vybíral](https://arxiv.org/abs/2302.02639v2) and the projection argument of [Sloan and Kaarnioja](https://arxiv.org/abs/2308.06052v3). The [direct calculation](01-circle.md) gives a short independent verification and constants to test. I would give the rate no novelty credit.

Here n counts signed centers on the circle, angle has uniform probability measure, $k(t)=K_I(\cos t)$ and its raw Fourier coefficients satisfy $\lambda_j\asymp(1+|j|)^{-2}>0$. A fixed quadratic has Fourier support in $F=\{-2,0,2\}$. These facts are proved in [step 1](01-circle.md). The inference connecting each source to this particular product network is ours. All new references below received targeted full-text checks of the identified statements and surrounding definitions, not full cover-to-cover readings.

## 1. The two suggested leads

### [Dũng and Huy, 2012.08086v3](https://arxiv.org/pdf/2012.08086v3#page=8)

**Theorem 2.7 supplies the order of the approximation upper bound.** In their convolution notation take $p=2$, $r=2$, $\kappa=0$ and the generating function $\varphi_\lambda=k$. Write $q=k*g$, with $\widehat g_h=q_h/\lambda_h$ on F and zero elsewhere. This is a fixed trigonometric polynomial, hence its $L^2$ norm is finite.

To check Definition 2.6, extend the discrete mask to an even, positive, smooth function. For $|x|\ge3$ use the rational tail from step 1. For $|x|\le 5/2$ use the exponential of the polynomial in $x^2$ interpolating $\log\lambda_j$ at $j^2=0,1,4$. Blend the two smoothly and positively on $5/2<|x|<3$. Then $F_0(u)=e^{2u}\lambda(e^u)$ and its first two derivatives are bounded for $u\ge0$ by smoothness on bounded intervals and the tail expansion at infinity. This is a mask of type $(2,0)$. Their stated estimate for $2m+1$ translates is $O(m^{-2})$. Taking $m=\lfloor(n-1)/2\rfloor$ suffices for best approximation.

Two reasons to give an independent upper proof follow. Their operator uses the convolution density and has no obligation to interpolate the sampled target. Also the displayed sampling locations in (2.3) omit the $2\pi$ factor for a period-$2\pi$ convention, and the proof invokes Corollary 2.5 with a comparability hypothesis on the second derivative (Definition 2.1) that the smooth patch above need not satisfy. [Dũng, Micchelli and Huy, 1702.08603v1](https://arxiv.org/pdf/1702.08603v1#page=4), Eq. (2.3) and Theorem 2.1, give a discrete alternative. Use their two sequences both equal to $1/\lambda_j$. Their ratio is one. The supremum of the reciprocal tail is $O(m^{-2})$, and block j away from zero has maximum $O((m|j|)^{-2})$. The square sum of those maxima is $O(m^{-4})$, as required.

**Theorem 3.6 does not give the fixed-target lower bound.** Equation (3.23) concerns an infimum over generators and a worst case over a whole convolution ball. The difficult member can change with n. Even the formal one-dimensional specialization of that lower expression has a logarithmic loss. Our question allows a new choice of all centers and weights for the *same* q at every n.

### [Wenzel, 2601.01808v1](https://arxiv.org/pdf/2601.01808v1#page=3)

**Theorem 1(iii) predicts the critical exponent.** For a compact Lipschitz region in Euclidean space with native space equivalent to $H^\tau$ and continuous dependence of expansion coefficients on distinct data sites (Assumption 12, Proposition 13 for interpolation), an $O(h_X^\beta)$ estimate with $\beta>2\tau$ on every quasi-uniform sequence forces the target to be zero. The analogy here is $\tau=1$ and $h_X\asymp n^{-1}$.

* On an interval, periodic $H^1$ has matching end traces and is a proper subspace of the $H^1$ in that statement. Viewed as an embedded circle, the domain is a manifold without interior in the ambient plane. The author discusses the manifold distinction in §4.2.
* Ruling out a faster algebraic power on **every** well-spaced sequence would still allow improvements on selected sequences, clustered centers, or even $n^{-2}/\log n$. Our lower bound excludes all three.

Thus this is a strong saturation precedent. It alone does not imply the desired quantifiers.

## 2. A published lower bound that does settle the quantifiers

Take arbitrary centers $t_l$ and coefficients $a_l$ and let $g(t)=\sum_{l=1}^n a_l k(t-t_l)$. Fix one $h\in F$ with $q_h\ne0$. Use **only** indices $h+5s$, $s\in\mathbb Z$, in Parseval. Among them only $s=0$ belongs to F. Put
$$
 x_l=-5t_l/(2\pi)\pmod 1,\qquad
 w_l=\lambda_h a_l e^{-iht_l}/q_h .
$$
The Fourier coefficient of g at j is $\lambda_j\sum_l a_l e^{-ijt_l}$. Consequently
$$
 \|q-g\|_2^2\ \ge\ |q_h|^2\sum_{s\in\mathbb Z}
 \left(\frac{\lambda_{h+5s}}{\lambda_h}\right)^2
 \left|\mathbf1_{s=0}-\sum_l w_l e^{2\pi i s x_l}\right|^2 .
$$
The squared ratio is bounded below by $c_h\mu_s$ for some $c_h>0$ and $\mu_s=(1+|s|)^{-4}$. This follows from the positive tail limit and finitely many positive low coefficients. **With those weights $\mu_s$ the sum is exactly a quadrature error squared**, maximized over the unit ball with norm squared $\sum_s|\widehat f_s|^2/\mu_s$. Indeed the weighted Fourier basis $\sqrt{\mu_s}\exp(2\pi isx)$ is orthonormal in this space. The squared norm of the integration error functional is the sum of its squared values on that basis. This is the dual norm, even though q itself stays fixed.

[Krieg and Vybíral, Eq. (2), Definition 1 and Corollary 2](https://arxiv.org/pdf/2302.02639v2#page=13) allow arbitrary complex weights. Their symmetric, summable, nonnegative and decreasing sequence assumptions hold for $\mu$. Their **minimum** possible squared error satisfies
$$
 e_n(H_\mu)^2\ge
 \min\left\{\frac{\mu_0}{2},\frac1{8n}\sum_{s\ge4n}\mu_s\right\}
 \ \gtrsim\ n^{-4}.
$$
For example, just the $4n$ terms from $4n$ through $8n-1$ each contribute at least $(8n)^{-4}$ before division. Coincident nodes may be combined or padded by zero weights. Taking square roots gives $\|q-g\|_2\gtrsim_q n^{-2}$ for **every** choice. This argument works for any fixed nonzero trigonometric polynomial by replacing 5 by an integer larger than its frequency diameter. It requires no novelty of the elementary rank proof.

## 3. A published interpolation upper bound

Use [Sloan and Kaarnioja, Theorem 1](https://arxiv.org/pdf/2308.06052v3#page=6) on a period, with normalized measure (or change variables to $[0,1]$). On real periodic functions set
$$
 \|f\|_H^2=\sum_j|\widehat f_j|^2/\lambda_j,\qquad
 \|f\|_B^2=\sum_j|\widehat f_j|^2/\lambda_j^2.
$$
Then H is the reproducing space of k by Fourier evaluation. It has a norm equivalent to periodic $H^1$, $B\subset H\subset L^2$ continuously, and $|\langle f,g\rangle_H|\le\|f\|_2\|g\|_B$ by Cauchy–Schwarz. H-orthogonal projection P onto the sampled kernel span interpolates by reproduction. For largest circular gap $\Delta$, $e=f-Pf$ vanishes at both ends of each gap. On an interval of length $\ell$, integrating from an endpoint and applying Cauchy–Schwarz gives $\int|e|^2\le\ell^2\int|e'|^2$. Summing and using orthogonal contraction gives
$$
 \|f-Pf\|_2\le C\Delta\|f\|_H .
$$
Theorem 1 thus gives $\|q-Pq\|_2\le C^2\Delta^2\|q\|_B$. Directly, $\|q-Pq\|_H^2=\langle q-Pq,q\rangle_H\le\|q-Pq\|_2\|q\|_B$. Apply the first bound to $q-Pq$ and cancel. Our q belongs to B. Any design with maximum gap $O(1/n)$ attains the order, even if a few pairs of points are very close. This says nothing about numerical stability when solving the Gram system.

## 4. Priority beyond the exponent

| Work checked | What to credit and what remains to test |
|---|---|
| [Beaglehole, Belkin and Pandit, Lemma 5.2 and Appendix B](https://arxiv.org/abs/2205.13525v3) | On the same regular circle grid, Fourier coefficients in one congruence class determine both best span approximation and noiseless interpolation. Substitution gives the same best-span expression. I use the direct interpolation derivation in step 1 for normalization. With their normalized Fourier basis, a unit Fourier mode evaluated on N points has Euclidean norm $\sqrt N$, which matters in reading the $1/N$ factor in part (b). I give the alias method and limiting constants no priority claim. |
| [Bach, Appendices C and D](https://arxiv.org/abs/1412.8690v2), [Liu et al., p. 2](https://arxiv.org/abs/2611.00656v1) | The forbidden harmonics of rectified powers are known. Liu et al. explicitly give $\sigma_k(t)+(-1)^k\sigma_k(-t)=t^k$. Taking $k=2$ already gives the finite shared network's even part. Using two evaluations to isolate it is an immediate consequence. |
| [Bietti and Mairal, Proposition 5](https://arxiv.org/abs/1905.12173v2), [Zhang et al., Theorem 1](https://arxiv.org/abs/2406.12615v3) | The two-layer bias-free ReLU kernel has no higher odd modes, and the network has a linear odd part. These are close degree-one precedents. |
| [Mao and Xu, (1.5)–(1.8)](https://arxiv.org/abs/2510.04060v3) | Bounds for spans of individual rectified-power neurons use hidden-direction geometry including antipodal separation. Our n counts training inputs. Each translated tangent section averages over Gaussian neurons. Their spacing factor can vanish under antipodal pairing. |
| [Choraria et al., Eq. 6](https://arxiv.org/abs/2202.13473v1) and [Wu et al., §§3–4](https://arxiv.org/abs/2209.07736v2) | The independent kernel and the quadratic extrapolation question predate this project. See the [source audit](01-source-audit.md). |

The narrower question worth testing is the contrast between **two joint laws for the factors**, using the same identifying inputs. Does the exact characterization by paired lines for the shared kernel, versus a corner at every independent center, help predict the behavior of a trained network? Ordinary initialization, parity enforcement, and the contribution of odd errors can give quite different answers.

## 5. Search record and remaining uncertainty

[Carvalho et al., Theorems 2–3](https://arxiv.org/abs/2404.12928v1) give strict positivity for ordinary bias-free networks with nonproportional inputs and an obstruction to linear dependence among nonpolynomial ridges. Antipodes violate the nonproportional assumption. [Liu, Mao and Xu, Definition 1 and Theorem 2](https://arxiv.org/abs/2511.02625v2) analyze dependence on antipodal separation for shallow rectified-power Gram matrices. The paired case here has zero separation in that metric. Neither of these results characterizes the smooth members of the two finite section spans we compare. A short consequence of the shared cusp proof is useful for the numerical audit. If X has N distinct signed directions including p paired lines of projector rank r, the shared Gram has rank $N-p+r$. A null expansion must have equal coefficients on both signs, zero elsewhere, and zero sum of the resulting projectors weighted by those coefficients since L is invertible. This accounts for exactly $p-r$ null dimensions.

The [Phase 1 record](../novelty.md) includes the earlier arXiv, OpenReview, GitHub and attempted Scholar searches. I did not repeat them. This extension used [44 new arXiv and OpenAlex queries](search/rate-queries.csv) and [508 result rows](search/rate-hits.csv), including late 2026 results. [Five OpenAlex forward searches](search/citation-queries.csv) produced [64 citing rows](search/citations.csv). The logs give replay URLs, total and returned counts and stable paper links when supplied. Rows include unrelated title hits, duplicates and top-20 cutoffs in the OpenAlex keyword searches. Backward checks included the earlier translate construction, the Sobolev projection argument and rectified-power antecedents. The full texts of the works discussed in this note were available for the indicated checks. The search logs themselves are discovery metadata only.

**Assessment.** No prior work found in these checks stating the joint finite paired-line characterization and independent-product obstruction in this form. The ingredients are elementary or known. This is a narrow research question with a real risk of being judged a short corollary, even if the training tests work. Before any submission, the eventual empirical claim would need its own search.
