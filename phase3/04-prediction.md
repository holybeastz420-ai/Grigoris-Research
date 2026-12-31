# One forecast before fresh networks: a reversal in which start is better

**Prediction.** At equal initial feature scale, starting nearer parallel should reduce test MSE first, then increase it on the *same target*. For a quadratic with one term per node and edge of a tree, the predicted crossover depends on dimension and gate but is identical for a path and a star. This is a theorem for a population readout model and a **conjecture for finite training of all weights**. Only the latter can pass the main test. The [earlier grid](03-training.md) motivated the comparison. Its failures still count.

## Two rates on the same degree

Let $x\sim N(0,I_d)$. Use unit $g$ uniform on the sphere and $v=\epsilon(\rho g+\sqrt{1-\rho^2}z)$, where $z$ is uniform perpendicular to $g$ and $\epsilon$ is a fair sign. Define $H(x)=\phi(g^\top x)v^\top x$ and $h(x)=H(x)-E_x H(x)$. The readout kernel acts on a centered function $q$ by

$$ Kq=E_{g,v}[h\,\langle h,q\rangle],\qquad \langle f,q\rangle=E_x[f(x)q(x)]. $$

This is full population gradient descent with the hidden reads fixed and infinitely many features in the $1/\sqrt m$ convention. For a zero readout and step size $\eta$, the prediction updates as $f_{t+1}=f_t+\eta K(y-f_t)$ by differentiating half mean squared error. We make no infinite-width assertion about training both factors at finite width.

**Proposition.** Put $r=\rho^2$ and write $\phi(s)=k s+\psi(s)$ with even $\psi$. For bilinear, ReGLU and SwiGLU, $k$ is $1,1/2,1/2$. Let $A=E[\phi(Z)^2]$, $B=E[Z^2\phi(Z)^2]$ for standard normal $Z$. Then

$$
D=E_{g,v,x}h^2=A+(B-A-k^2)r,\quad
\lambda_R=2k^2r/d,\quad
\lambda_T=\frac{2k^2[1+(1-2/d)r]}{(d-1)(d+2)}.
$$

Here $R=(\|x\|^2-d)/\sqrt{2d}$ is the radial eigenfunction. Every centered traceless quadratic $T=x^\top Qx$ with $Q=Q^\top,\ \mathrm{tr}\,Q=0$ has the same eigenvalue $\lambda_T$. At step size $1/D$ the radial rate increases and the traceless rate **decreases** with starting alignment. Both unnormalized eigenvalues increase for $d>2$.

**Proof.**

1. Conditional on $s=g^\top x$, the second moment of $v^\top x$ is $1-r+rs^2$. The mean of $H$ is $k\epsilon\rho$ since the $\psi$ term is odd in $x$. Subtracting its squared mean gives $D$.
2. Under $(g,v)\to(-g,-v)$ the centered even part $k[(g^\top x)(v^\top x)-g^\top v]$ is unchanged, while $\psi(g^\top x)v^\top x$ flips. Their kernel cross terms average to zero. Thus $K$ maps centered quadratics into centered quadratics. For $q_Q=x^\top Qx-\mathrm{tr}\,Q$, Gaussian fourth moments give $\|q_Q\|_2^2=2\,\mathrm{tr}(Q^2)$ and $\langle h,q_Q\rangle=2k g^\top Qv$. In detail, the pairing of $g$ with $v$ cancels the mean and the other two pairings each give $g^\top Qv$.
3. For $Q=I/\sqrt{2d}$ the squared inner product is $2k^2 r/d$. The cross moment with any traceless $Q$ is zero, since $E[g^\top Qg]=\mathrm{tr}(Q)/d$ and $E[z\mid g]=0$.
4. Normalize a traceless $Q$ by $2\,\mathrm{tr}(Q^2)=1$. The spherical moment $E(g^\top Qg)^2=1/[d(d+2)]$ follows by dividing the Gaussian quadratic second moment by $E\|x\|^4=d(d+2)$, using independence of length and direction. Since $E[zz^\top\mid g]=(I-gg^\top)/(d-1)$,

$$
E(g^\top Qz)^2=\frac{1/(2d)-1/[d(d+2)]}{d-1}=\frac{1}{2(d-1)(d+2)}.
$$

   Average the squared inner product in step 2 using weights $r,1-r$. The mixed term vanishes conditional on $g$. This gives $\lambda_T$ for every unit traceless form. By polarization of the quadratic form $\langle q,Kq\rangle$, $K$ is scalar on this subspace. Together with step 3 this proves both eigenvalue claims.
5. Write $C=B-A-k^2$. Differentiating the scaled rates with respect to $r$ gives signs $A>0$ and $(1-2/d)A-C<0$. In fact $C-A=E[(Z^2-2)\psi(Z)^2]$. It is zero for bilinear and $1/4$ for ReGLU. For SiLU, $\psi(s)=s\tanh(s/2)/2$. Under the probability law tilted by $Z^2$, the mean of $Z^2$ is 3. Both $Z^2$ and $\tanh^2(Z/2)$ increase with $|Z|$ and hence have nonnegative covariance (average the product of differences of two independent copies). Therefore $E[(Z^2-2)\psi^2]>0$. This proves the strict inequality in every finite dimension here. ∎

## Why the ranking should flip

For any simple tree with adjacency matrix $M$, take
$$
y(x)=\frac{\sum_i(x_i^2-1)+2\sum_{\{i,j\}\text{ an edge}} x_i x_j}{\sqrt{6d-4}}.
$$
Every tree has $d-1$ edges, $\mathrm{tr}\,M=0$, $\mathrm{tr}\,M^2=2(d-1)$. Hence $y=\sqrt p R+\sqrt{1-p}T$ with $p=d/(3d-2)$ and unit $T=x^\top Mx/\sqrt{4(d-1)}$. Both terms have mean zero. The two trees generally have different spectra and need different predictors. Their population error curves in this model coincide because only the two squared component sizes enter:

$$
L_t=p(1-\lambda_R/D)^{2t}+(1-p)(1-\lambda_T/D)^{2t}.
$$

For low and high starts .5 and .9, $r_{\rm low}>1/d$ in both planned dimensions. The unscaled radial rate exceeds the traceless rate exactly when $dr>1$, by substitution. The four scaled rates therefore satisfy $0<T_h<T_l<R_l<R_h<1$, using subscripts for high and low. Define the four residual multipliers $q=1-\text{rate}$. Then $L_t(h)-L_t(l)$ equals

$$
(1-p)(q_{T_h}^{2t}-q_{T_l}^{2t})-p(q_{R_l}^{2t}-q_{R_h}^{2t}).
$$

For $t>0$ the ratio of the first parenthesis to the second is strictly increasing. Each difference is the integral of $2t u^{2t-1}$ over its corresponding interval, and the entire numerator interval lies to the right of the denominator interval. Increasing $t$ by $s>0$ reweights the integrands by a common constant times $u^{2s}$, strictly favoring the numerator. The ratio tends to infinity since $q_{T_h}>q_{R_l}$. The calculated difference at step 1 is negative in all six gate-dimension cases. Thus there is exactly one positive crossing after step 1 in the continuous interpolation. Both errors still decrease. With the same learning rate for both starts, both unscaled eigenvalues grow with $r$ and all multipliers are positive in our settings, so there is **no predicted reversal**.

## Numerical forecast fixed before training

[Calculation code](code/forecast.py) · [unrounded rates and forecasts](results/forecast.csv). Normal moments use numerical integration for SiLU. These values have no fitted coefficients and use no tree samples.

| Dimension | Gate | Predicted crossing | Early update and high minus low MSE | Late update and high minus low MSE |
|---:|---|---:|---:|---:|
| 8 | Bilinear | 31.99 | 11, −.0768 | 64, +.0044 |
| 8 | ReGLU | 44.77 | 15, −.0661 | 90, +.0237 |
| 8 | SwiGLU | 29.78 | 10, −.0611 | 60, +.0291 |
| 12 | Bilinear | 52.29 | 17, −.0783 | 105, +.0052 |
| 12 | ReGLU | 72.39 | 24, −.0705 | 145, +.0280 |
| 12 | SwiGLU | 48.71 | 16, −.0662 | 98, +.0335 |

**Why this can fail.** Finite feature samples need not separate even and odd or radial and traceless modes. Only the training intercept is fitted. Finite data perturb all rates. Free hidden weights move, changing the kernel, and the odd part of a prediction may cost test error even with an even target. The late bilinear signal is particularly small. No projection onto the two modes enters training or the primary evaluation.
