# Exact angular calculation for independent products

These are derivations for the kernels in [step 1](01-weight-sharing.md), with the same raw scaling. This is a statement about deterministic approximation on a circle. [Step 2](02-rate-prior-work.md) shows how the rate follows from published results. The calculation here is a cross-check.

Parameterize a unit vector by $x(t)=(\cos t,\sin t)$, with uniform probability $dt/(2\pi)$. Use the complex orthonormal functions $e^{ijt}$ for integer j. A quadratic on this circle is
$$
 q(t)=(A_{11}+A_{22})/2+(A_{11}-A_{22})\cos(2t)/2+A_{12}\sin(2t).
$$
Only its Fourier coefficients $q_h$ at $h\in F=\{0,2,-2\}$ can be nonzero. Write $k(t)=K_I(\cos t)$ and $\lambda_j=\int_{-\pi}^{\pi} k(t)e^{-ijt}\,dt/(2\pi)$. Throughout this note n counts signed **points**, not pairs. The metric is root mean square (RMS) on unseen angles, including the entire circle up to null sets. The squared metric has twice the decay exponent.

## 1. Fourier coefficients without an asymptotic assumption

For $0\le t\le\pi$ the direct row calculation gives
$$
 4\pi^2 k(t)=\sin^2 t+2(\pi-t)\sin(2t)+\tfrac32 (\pi-t)^2(1+\cos(2t)).
$$
The kernel is even. Denote integration against $dt/\pi$ on this interval by brackets. Integration by parts gives
$$
 B_j=\langle(\pi-t)\sin(jt)\rangle=1/j,\quad
 D_j=\langle(\pi-t)^2\cos(jt)\rangle=2/j^2\quad(j\ne0),
$$
and $B_0=0,D_0=\pi^2/3$. Thus
$$
 4\pi^2\lambda_j=
 \tfrac12\mathbf1_{j=0}-\tfrac14\mathbf1_{|j|=2}
 +B_{2+j}+B_{2-j}+\tfrac32 D_j+\tfrac34(D_{j-2}+D_{j+2}).
$$
Combining fractions yields
$$
 \lambda_0=\frac18+\frac9{16\pi^2},\quad
 \lambda_{\pm2}=\frac1{16}+\frac{27}{128\pi^2},\quad
 \lambda_j=\frac{j^4+2j^2+24}{2\pi^2 j^2(j^2-4)^2}\quad (j\ne0,\pm2).
$$
All are strictly positive. In particular $\lambda_j\sim c/j^2$ with $c=1/(2\pi^2)$ and $\lambda_j\ge c/j^2$ for $|j|\ge3$. Absolute convergence justifies evaluation and regrouping of the Fourier series. The leading power agrees with the first derivative jump $-1/\pi$ at zero.

As a check for the shared kernel, $2\pi K_S(\cos t)=(\pi-t)(4+3\cos 2t)+(7/2)\sin 2t$ on this interval. Its coefficients at $0,\pm2$ are $1,3/8,3/8$. All other even coefficients vanish by the paired identity. For odd j use $\langle(\pi-t)\cos jt\rangle=2/(\pi j^2)$ and $\langle\sin jt\rangle=2/(\pi j)$ in the product-to-sum identities. The result is $8(j^2+8)/(\pi^2j^2(j^2-4)^2)$. No general theory of spherical harmonics is required for either computation.

## 2. No choice of n centers beats order n to the power −2

**Claim.** For any fixed nonzero q as above, let $E_n(q)$ be the infimum of $\|q-g\|_2$ over sums $g(t)=\sum_{l=1}^n a_l k(t-t_l)$, allowing arbitrary centers, repetitions and signed real coefficients. Then $E_n(q)\asymp_q n^{-2}$. The lower bound even allows complex weights. The upper bound below uses a real interpolant for real q.

**Lower bound.** Pick $h\in F$ with $q_h\ne0$ and put $b_j=\sum_l a_l e^{-ijt_l}$. Then $g_j=\lambda_j b_j$. If $|q_h-g_h|\ge |q_h|/2$, Parseval already gives a constant lower bound. Otherwise $|b_h|\ge |q_h|/(2\lambda_h)$. The next argument forces energy into unwanted modes, irrespective of the size or signs of the fitted weights.

Form the $2n\times2n$ matrix $M_{uv}=b_{h+5(u-v)}$, with $0\le u,v<2n$. Each center contributes $a_l e^{-iht_l}$ times the outer product of $(e^{-5iut_l})_u$ with its conjugate transpose. Thus $\operatorname{rank} M\le n$. Let P be orthogonal projection onto its range. Since $PM=M$, Cauchy–Schwarz for matrices gives
$$
 2n|b_h|=|\operatorname{tr} M|=|\operatorname{tr}(P^*M)|
 \le \sqrt n\,\|M\|_F.
$$
Subtracting $2n|b_h|^2$ from the squared norm lower bound leaves at least $2n|b_h|^2$ off the diagonal. Each lag occurs at most $2n$ times. Consequently
$$
 \sum_{0<|l|<2n}|b_{h+5l}|^2\ge |b_h|^2.
$$
All these frequencies have absolute value between 3 and $10n$, outside F. Parseval and the explicit positive tail give
$$
 \|q-g\|_2\ge \frac{c}{100n^2}|b_h|
 \ge \frac{c|q_h|}{200\lambda_h n^2}.
$$
Together the two cases give a uniform lower constant, for example $|q_h|\min(1/2,c/(200\lambda_h))$. This bound is deliberately conservative. There is no restriction on spacing or conditioning, and the centers can depend on q. ∎

## 3. A regular polygon attains that order

Take centers $t_l=2\pi l/n$ with $0\le l<n$ and $n>4$. For each $h\in F$ write
$$
 A_{h,n}=\sum_{r\ne0}\lambda_{h+rn},\qquad
 B_{h,n}=\sum_{r\ne0}\lambda_{h+rn}^2 .
$$
The regular grid samples all modes $h+rn$ identically. Orthogonality of roots of unity shows that
$$
 g^{(h)}(t)=\frac{\sum_l e^{iht_l}k(t-t_l)}{n(\lambda_h+A_{h,n})}
 =\frac{\sum_r\lambda_{h+rn}e^{i(h+rn)t}}{\lambda_h+A_{h,n}}.
$$
This fits $e^{iht}$ exactly at all n centers. The denominator is positive and the Gram matrix is invertible. For real q the sum $\sum_h q_h g^{(h)}$ is real by conjugation. The three residue classes are distinct. Squaring Fourier coefficient errors and adding gives the exact integrated error
$$
 \|q-g\|_2^2=\sum_{h\in F}|q_h|^2
 \frac{A_{h,n}^2+B_{h,n}}{(\lambda_h+A_{h,n})^2}.
$$
Since $|h+rn|\ge |r|n/2$ for $r\ne0,n>4$, the scaled terms are bounded by constants times $r^{-2}$ and $r^{-4}$. By dominated convergence, $n^2 A_{h,n}\to c\pi^2/3$ and $n^4 B_{h,n}\to c^2\pi^4/45$, using the ordinary sums of inverse squares and fourth powers. Hence
$$
 \boxed{\lim_{n\to\infty} n^2 \|q-g\|_2=
 \left(\sum_{h\in F}\frac{|q_h|^2}{30\lambda_h^2}\right)^{1/2}.}
$$
This supplies the matching upper bound and a numerical target more discriminating than fitting a slope. For a single real constant, sine or cosine divide the RMS by the target RMS to get limit $1/(\sqrt{30}\lambda_h)$. The stated constants use the raw kernel. A global kernel rescaling cancels in the ratio in the exact formula.

The **best least-squares span approximation** on this grid is different from interpolation. For one mode, minimizing $|1-\lambda_h z|^2+B_{h,n}|z|^2$ over a common coefficient z gives squared relative error $B_{h,n}/(\lambda_h^2+B_{h,n})$. Other residue classes cannot help. It also has order $n^{-2}$ in RMS, with a leading constant smaller by $\sqrt6$. Neither grid constant is asserted optimal among arbitrary placements.

**Controls.** For shared factors, even $n\ge6$ pairs every direction and samples at least three distinct lines. Three distinct directions modulo sign give three distinct points $(\cos 2t,\sin 2t)$ on a circle, which cannot be collinear, so the quadratic is recovered exactly. For odd n there are no pairs, and the shared predictor generally has odd errors. For independent factors even-n pairing eliminates odd frequencies only. This rate describes a two-dimensional input and the fixed kernel interpolant. It makes no claim about a high-dimensional sphere, random angles or finite nonlinear training.
