# How weight sharing changes exact learning in product networks

Research notes, step 1. Statements below refer to an explicitly defined model and predictor. There are no experimental results here. The [source audit](01-source-audit.md) gives context for the choice of training data.

## The question and the prediction

Does a noiseless fit at finitely many directions determine a quadratic **away from those directions**? There are three different tests.

* **Information.** The labels must determine the quadratic among quadratics.
* **Kernel learning.** Even if they do, the function picked by interpolation might leave that class.
* **Training.** A nonlinear optimizer can move the features. Conclusions about a fixed kernel require separate tests on the network itself.

Prediction for the kernel test, in ambient dimension $d\ge 2$: a shared model recovers **every** homogeneous quadratic exactly if and only if the *paired* directions alone determine the quadratic. An independent model with the same rectifier cannot recover **any nonzero** quadratic by a finite kernel expansion. For actual networks the shared model's even part is always quadratic. The odd part can remain, so we should report both. These results concern a bias-free two-factor block. They say nothing by themselves about stacked, normalized or residual models.

## 1. What is shared?

Write $r(s)=\max(s,0)$ and $q_A(x)=x^T A x$, taking A symmetric without loss of generality. Consider

$$
 f(x)=m^{-1/2}\sum_{j=1}^m a_j\phi_j(x),\qquad
 \phi_I(x)=r(u^Tx)r(v^Tx),\qquad \phi_S(x)=r(w^Tx)^2 .
$$

I has independent trainable vectors u and v, S has **one** trainable vector w used twice. Different units and all distinct parameter entries start as independent standard normals. The scalar readout is trainable. Unless stated otherwise the metric on the parameters is Euclidean, with the same learning rate for each scalar. We give raw kernel formulas. Dividing each kernel by its diagonal on unit inputs affects training time but leaves ridgeless interpolation invariant.

Nonzero data can be reduced to unit directions by dividing labels by the squared norm. The origin contains no information. Repeated directions combine into one for exact consistent interpolation. The product models and their tangent features obey $f(cx)=c^2 f(x)$ for $c\ge0$. Knowing radial scaling does not determine dependence on angle.

### Derivation from a single row

Let x and y be unit length, $t=x^Ty=\cos\theta$, $s=\sin\theta$, $b=\pi-\theta$, $0\le\theta\le\pi$. In their plane write $U=w^T x=R\cos z$ and $V=w^T y=R\cos(z-\theta)$ where z is uniform, independent of R. The squared radius is the sum of two independent squared standard normals, so $E R^2=2$ and $E R^4=8$. Endpoints follow by continuity. The common positive arc is $\theta-\pi/2<z<\pi/2$. Hence

$$
 G=\Pr(U,V>0)=\frac b{2\pi},\quad
 C=E[r(U)r(V)]=\frac{s+bt}{2\pi},\quad
 H=E[r(U)^2r(V)^2]=\frac{b(1+2t^2)+3st}{2\pi}.
$$

For the last two identities shift to $h=z-\theta/2$ and use $\cos z\cos(z-\theta)=(t+\cos 2h)/2$. The integrals on $[-b/2,b/2]$ of $1,\cos 2h,\cos^2 2h$ are $b,s,b/2-st/2$ respectively. Multiply the first and second powers of that product by $2/(2\pi)$ and $8/(2\pi)$ respectively.

The neural tangent kernel (NTK) is the inner product of parameter gradients. At initialization it is the average of independent row contributions. For any fixed finite list of inputs each entry converges almost surely to its expectation by the strong law, since Gaussian polynomial moments are finite. This calculation is at initialization. It does not assume that the nonlinear network stays there during training.

* I has unscaled row derivatives $\phi_I(x)$, $a\mathbf 1_{u^Tx>0}r(v^Tx)x$ and $a\mathbf 1_{v^Tx>0}r(u^Tx)x$. The readout gives $C^2$. Each of the two hidden blocks gives $tGC$ by independence and $E a^2=1$.
* S has derivatives $\phi_S(x)$ and $2a r(w^Tx)x$. The shared derivative is a sum **before** taking the inner product. It contributes $4tC$ and the readout gives H. Initializing separate vectors identically but allowing them to move independently would instead give $H+2tC$ at initialization.

Thus our two kernels are

$$
\begin{aligned}
 K_I(t)&=C^2+2tGC=\frac{s^2+4bst+3b^2t^2}{4\pi^2},\\
 K_S(t)&=H+4tC=\frac{b(1+6t^2)+7st}{2\pi}.
\end{aligned}
$$

For nonunit inputs multiply by $\|x\|^2\|y\|^2$ after computing the cosine of the angle. At $t=1,0,-1$ the raw values are $(3/4,1/(4\pi^2),0)$ and $(7/2,1/4,0)$. For the corresponding readout-only kernels use $C^2,H$ with diagonals $1/4,3/2$. The [published independent kernel](https://arxiv.org/abs/2202.13473v1) has an extra global factor 2.

### Which predictor is analyzed?

For a positive semidefinite kernel K and inputs X let $B=K(X,X)$. The predictor is $p(x)=K(x,X)B^\dagger y$, with the Moore–Penrose inverse and no ridge. For consistent y this is the unique interpolant **in the span of the training sections**, equivalently the minimum kernel-norm solution. Indeed any two span fits differ by $\sum_i c_i K(\cdot,x_i)$ with squared norm $c^T Bc=0$. Components orthogonal to the span vanish at the centers and can only increase the norm. A function already in the span is therefore recovered exactly from its labels. Also $B^\dagger$ gives the same predictions for duplicated consistent inputs as removing duplicates.

This formula follows from squared-loss gradient flow at fixed kernel with initial function zero. On the training set the residual solves $\dot e=-B e$ for half the sum of squared errors. Each positive eigenvalue $\lambda$ contributes $\int_0^\infty e^{-t\lambda}dt=1/\lambda$. A null vector of B pairs to zero with every test section by the norm argument above. For general initial function $f_0$ the solution is

$$
 f_0(x)+K(x,X)B^\dagger(y-f_0(X)).
$$

The zero-start choice can be implemented by subtracting a frozen copy of the initial output, leaving the Jacobian at initialization unchanged. Ordinary Gaussian initialization at this scaling has **nonzero output variance** even as width grows. A zero ensemble mean is insufficient to justify replacing a realization by zero. We do not claim exactness for arbitrary initial functions, penalized fits or early stopping.

## 2. Information and the sharing theorem

A direction and its negative give one equation $\langle A,xx^T\rangle_F=q_A(x)$. Put $D=d(d+1)/2$. The measurements determine every symmetric matrix precisely when the projectors span $\mathrm{Sym}_d$. If the span is deficient, any nonzero symmetric matrix perpendicular to it gives the same labels as zero. Conversely a spanning set has no such kernel. For example take the d axes and each $(e_i+e_j)/\sqrt 2$ for $i<j$. The latter label minus half the two diagonal labels gives $A_{ij}$. A **paired line** in X means that *both* signs occur after normalizing directions.

### Proposition 1. Shared factors give an exact paired-design criterion

Let $\mathcal V$ be the span of $zz^T$ from paired lines, and $L(B)=\tfrac14\operatorname{tr}(B)I_d+\tfrac32 B$. The shared kernel predictor recovers a specified $q_A$ everywhere if and only if $A\in L(\mathcal V)$. In particular it recovers all quadratics if and only if the paired lines determine them. Extra unpaired inputs are allowed. No generic-position assumption is needed.

**Proof of sufficiency.** Average the sections at z and $-z$. In the expression for $K_S$ replace $(t,b)$ by $(-t,\pi-b)$, leaving s unchanged. The odd terms cancel, giving

$$
\frac{K_S(t)+K_S(-t)}2=\frac14+\frac32t^2 .
$$

Homogeneous extension of this section is $q_{L(zz^T)}(x)$ for unit z. Thus every claimed quadratic is in the training span and is recovered by the span argument. L has eigenvalue $3/2$ on traceless matrices and $3/2+d/4$ on multiples of the identity, so it is invertible. This proves the usual sufficient condition for fully paired designs and the claimed dimension of the guaranteed space.

**Proof of necessity.** Along a unit-speed great circle through a center z, with signed arclength h from z, its section has expansion

$$
 K_S(\cos h)=\tfrac12(1+6\cos^2 h)+\frac{2}{3\pi}|h|^3+O(|h|^5).
$$

Indeed $7\sin\theta\cos\theta-\theta(1+6\cos^2\theta)$ starts with $(4/3)\theta^3$. The one-sided series are analytic. The opposite section has the opposite cubic irregularity because their sum is a polynomial. All other sections are analytic around z since their dot products there lie strictly between $-1$ and 1. A smooth fit must have zero jump in its third derivative, forcing equal coefficients on the two signs of this line. If one sign is missing its coefficient is zero. Repeat for every line. Only the averaged sections remain, proving the necessity. Equality on the sphere determines the symmetric matrix by homogeneity and polarization. ∎

A direct version for the paired case uses no derivatives. The minimum-norm solution is even because reflecting the inputs preserves the kernel, the paired constraints and the norm. Its even part lies in the quadratic span computed above. Identification finishes the proof. This shorter proof is useful at a whiteboard.

### Proposition 2. Independent factors obstruct all finite exact fits in this kernel

For $d\ge2$, no finite linear combination of independent sections equals a nonzero homogeneous quadratic everywhere. Indeed the only continuously differentiable function on the sphere in that finite span is zero.

**Proof.** Combine repeated centers. At a chosen center, $C=1/2+O(h^2)$, $G=1/2-|h|/(2\pi)$ and $t=1+O(h^2)$. Hence

$$
 K_I(\cos h)=3/4-|h|/(2\pi)+O(h^2).
$$

Near its antipode $C=O(|h|^3)$ and $G=O(|h|)$, giving $K_I(-\cos h)=O(h^4)$. Every other section is smooth there. The right derivative minus the left derivative of the fit is therefore $-1/\pi$ times the coefficient of this center, even when the antipode was also sampled. A differentiable fit forces this coefficient to be zero. Repeating at each center proves the claim. In particular distinct independent sections are linearly independent, so their Gram matrix is positive definite. This is an interpolation obstruction even when all coefficients are identifiable. ∎

**Boundaries.** In one dimension the unit sphere consists of just two points. Both kernels recover any quadratic there given both signs. In higher dimensions the obstruction concerns angular generalization. Each learned ray can still be scaled exactly. The architecture I itself can represent any quadratic at finite width, for instance by expanding $st=(r(s)-r(-s))(r(t)-r(-t))$ on each pair of coordinates. The restriction concerns the predictor selected by a finite set of kernel sections, not representability by a freely designed set of neurons.

## 3. A prediction that survives moving the weights

Let $f_\pm(x)=(f(x)\pm f(-x))/2$. For **arbitrary final parameters**, including weights moved by nonlinear training,

$$
 f_{S,+}(x)=x^T\left(\frac1{2\sqrt m}\sum_j a_jw_jw_j^T\right)x,\qquad
 f_{I,+}(x)=\frac1{4\sqrt m}\sum_j a_j\left[(u_j^Tx)(v_j^Tx)+|u_j^Tx|\,|v_j^Tx|\right].
$$

These follow from $r(t)^2+r(-t)^2=t^2$ and $r(t)=(t+|t|)/2$. The same property holds for centered differences of such networks. With symmetric test measure, squared error decomposes exactly as $\|f_+-q_A\|_2^2+\|f_-\|_2^2$ by parity. Thus averaging two predictions removes the odd contribution at the price of a second evaluation. For S, interpolation on an identifying set of paired lines implies exactness of the *averaged* predictor at every width. For I, absolute products can introduce additional even harmonics. A raw shared network can still have error in its odd component. This is a falsifiable mechanism for a trained-network comparison.

**Stability check.** For p paired unit lines let Z have rows given by the symmetric vectorization of $x_i x_i^T$ (diagonal entries and $\sqrt2$ times the upper off-diagonal entries). This preserves the Frobenius norm. If the smallest singular value is positive and the train RMS error over $2p$ examples is e, the shared even residual matrix B obeys $\|B\|_F\le\sqrt p\,e/\sigma_{\min}(Z)$ by averaging errors on each pair and applying the singular value bound. The absolute error on every unit direction is at most this quantity by Cauchy–Schwarz. The same bound holds for any predictor whose even part is a quadratic. There is no corresponding bound here for the raw odd error.

**Stronger training control.** If rows are initialized in pairs with equal readouts and opposite hidden vectors, reflection and row permutation leave the parameters unchanged jointly. Squared loss on paired, equally weighted data is invariant under this transformation. Full-batch gradient updates preserve it by equivariance (take the same derivative convention at zero). Both raw networks then stay even. Under those conditions any interpolating S is exact. This control disentangles enforcing parity from sharing the two factors inside each row.

[Circle proof and testable constants](01-circle.md) · [Which assumptions are needed](01-source-audit.md)
