# What saturation and stationarity can imply

An audit of [Fishman et al., §4.2, pp. 4–5](https://arxiv.org/pdf/2409.12517v2#page=4). The relevant question is when a training signal selects one sign of an interaction. Their observations about outlier channels are independent empirical evidence.

## Keep both signs

Write $v=w_1$, $g=w_2$ and $h(t)=t\sigma(t)$ with logistic $\sigma$. For a per-example output derivative $\delta_i$, input $x_i$ and L2 coefficient $\mu>0$, stationarity requires

$$
0=\mu v+\sum_i\delta_i h(g^\top x_i)x_i,\qquad
0=\mu g+\sum_i\delta_i(v^\top x_i) h'(g^\top x_i)x_i.
$$

The stated limit is $\sigma'(g^\top x_i)\to0$ for every example, at a stationary point. For finite inputs and weights it is never exactly zero. A limiting interpretation also needs the discarded products with $\delta_i,v,x_i$ to vanish (relative to the scale being used). Grant this simplification. With $A=-\sum_i\delta_i\sigma(g^\top x_i)x_ix_i^\top/\mu$, the reduced equations are $v=Ag,\ g=Av$. Therefore

$$
A(v+g)=v+g,\qquad A(v-g)=-(v-g).
$$

The two components are orthogonal by symmetry. This forces equal norms, but $A^2v=v$ can mix the $+1$ and $-1$ eigenspaces of $A$. In fact for nonzero rows

$$
\cos(v,g)=\frac{\|v+g\|^2-\|v-g\|^2}{\|v+g\|^2+\|v-g\|^2}.
$$

The reduced equations imply alignment if only one sign is available, e.g. $A$ is semidefinite. With both signs a mixture is possible. For approximate equations with residuals $r_1=v-Ag$ and $r_2=g-Av$, $\|v-g\|\le(\|r_1\|+\|r_2\|)/\operatorname{dist}(-1,\operatorname{spec} A)$ when the denominator is positive, by diagonalizing $I+A$. The corresponding bound for $\|v+g\|$ uses distance to $+1$. Small errors alone cannot control a component whose denominator approaches zero.

## A two-coordinate example with ordinary squared loss

Use the two standard basis inputs in dimension 2 and a single SwiGLU output $f(x)=(v^\top x) h(g^\top x)$. Choose any $T\ge4$, $\mu=1/2$ and put

$$
b=\sqrt{T h(T)/h'(T)},\quad g=(T,T),\quad v=(b,-b),\quad
y=(Y,-Y),\quad Y=b\{h(T)+\mu/h(T)\}.
$$

Use half the sum of squared errors plus $\mu(\|v\|^2+\|g\|^2)/2$. In coordinate $i$ the error is $-\mu v_i/h(T)$. Substitution gives zero value gradient and gate gradient $\mu(T-b^2 h'(T)/h(T))=0$. Cosine is exactly zero while both gate logits can be arbitrarily large. Each finite example is even a strict local minimum. Write $h,h',h''$ at $T$. The Hessian is block diagonal with two blocks, in order $(v_i,g_i)$,

$$
\begin{pmatrix}
h^2+\mu & v_i h'(h-\mu/h)\\
v_i h'(h-\mu/h) & b^2 h'^2-\mu b^2 h''/h+\mu
\end{pmatrix}.
$$

The leading entry is positive. The determinant equals
$\mu(h^2+\mu)+b^2 h'^2(3\mu-\mu^2/h^2)-\mu b^2(h^2+\mu)h''/h>0$,
since $h^2>\mu$ and $h''=\sigma'(T)[2+T(1-2\sigma(T))]<0$ for $T\ge4$. Thus both blocks are positive definite.

The labels in this family change with $T$. For an example with a **fixed objective**, keep both inputs and $\mu$ and take the same smooth nonnegative sample loss $1+\cos u$ on each scalar output. The stationarity equations for the same vectors reduce to
$\sin(bh(T))=\mu b/h(T)$. The right side tends to $1/2$. The continuous phase $bh(T)$ tends to infinity and crosses arbitrarily large consecutive phases with sine 0 and 1. The intermediate value theorem gives exact stationary points at unbounded $T$, all with zero cosine. This loss is deliberately artificial. The example addresses sufficiency of the equations, with no assertion that one optimizer trajectory converges to infinity. Under the usual finite-point reading there is no exact zero sigmoid derivative.

In both constructions $A$ tends to $\mathrm{diag}(1,-1)$. Fitting opposite-sign signals can keep the two components alive. Neither construction establishes their prevalence in language models, or the effects of decoupled AdamW decay.

## Numerical cross-check specified before running

On the squared-loss family use $T=4,8,16,32$, 80 decimal digits, central differences of the scalar loss with step $10^{-20}$ and an independent differentiated Hessian. Require largest absolute gradient below $10^{-30}$, strictly positive smallest Hessian eigenvalue, and absolute cosine below $10^{-30}$ at every point. Record every row, including failures. This checks the algebra only.
**Outcome.** [All four points](results/stationary.csv) passed [this check](code/check_stationary.py). The largest absolute finite difference was $2.62\times10^{-41}$ or less. All minimum eigenvalues exceeded 1 and cosine was zero, including at sigmoid derivative $1.27\times10^{-14}$. This concerns the squared-loss family with changing labels.
