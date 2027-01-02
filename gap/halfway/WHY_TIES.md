# What a tie can tell us

At a whiteboard, draw a dot on the left and a dot on the right. Halfway in **position** is one centered dot. Halfway in **pixel values** is two dim dots. A blank could also be equally hard to classify. There are three different questions here. Which images tie? How much probability sits close to each kind of tie? Which ones can a learned sampler actually reach?

## 1. Which images tie?

For one binary classifier let $d$ be the difference of its two logits, $p=1/(1+e^{-d})$, and $L=\log p+\log(1-p)$. Then

$$
L=-\log 4-2\log\cosh(d/2),\qquad \nabla L=-\tanh(d/2)\nabla d.
$$

The first identity follows by putting the probabilities over a common denominator. The second follows by differentiation. The maximum occurs at $d=0$, where the gradient vanishes. If the logits are twice differentiable, the Hessian there is $-\tfrac12\nabla d\nabla d^\top$ by the product rule. This has rank at most one. The guidance term cannot favor a particular point along a surface of exact ties. Away from it the gradient can move an image toward almost any kind of tie. For an ensemble the losses add. Several different surfaces can constrain more than one direction.

Adding a third probability $p_X$ for damage changes the situation. Set $q=p_A/(p_A+p_B)$. Substituting $p_A=(1-p_X)q$ and $p_B=(1-p_X)(1-q)$ gives

$$
\log p_A+\log p_B = \log(q(1-q))+2\log(1-p_X).
$$

On the A/B tie surface only the second term varies. It can favor one dot over a blank **if** the classifier learned that distinction. It can favor the wrong image too. For example, the negative examples can include perfectly legitimate dimmer discs. Removing the third logit before softmax tests the first term alone at identical weights. Retraining a two-logit network changes more.

## 2. A precise statement for a static target

At one fixed noise level imagine a base distribution $P$ over images and an event $H$, such as “the clean example behind this observation is a valid middle.” Consider the ideal reweighting $P_\lambda$ proportional to $[4p(1-p)]^\lambda P$. Suppose arbitrarily small neighborhoods of $d=0$ have positive probability. If $r(s)=P(H\mid d=s)$ has a version continuous at zero, then $P_\lambda(H)\to r(0)$ as $\lambda\to\infty$.

**Proof.** Write $w(s)=1/\cosh^2(s/2)$. It is even and strictly decreasing for positive s. For every $\delta>0$,

$$
P_\lambda(|d|\ge\delta)\le
\frac{1}{P(|d|<\delta/2)}
\left[\frac{w(\delta)}{w(\delta/2)}\right]^\lambda \longrightarrow 0.
$$

Bound the numerator by $w(\delta)^\lambda$ and restrict the normalizing integral to the inner interval to get the inequality. Reweighting depends only on d, so $P_\lambda(H)=\mathbb E_\lambda[r(d)]$. Given any $\epsilon>0$, choose $\delta$ so $|r(d)-r(0)|<\epsilon$ in that interval. Outside it the difference is at most one. The total error is bounded by $\epsilon+P_\lambda(|d|\ge\delta)$. This proves the claim.

If ties of exactly zero margin have positive probability, the limit is simply $P(H\mid d=0)$ even without continuity. The bounded weights converge pointwise to the indicator of exact ties, so both integrals converge. These elementary facts explain why strong reweighting can concentrate on whichever outcomes the base model makes most common among ties. They provide no general ordering of those outcomes.

## 3. Why measure the sampler separately?

A finite reweighting cannot give positive probability to a base-null event. In particular, take the exact training law over clean images with no intermediate positions. Simply multiplying by nonnegative bounded weights can never produce a new position. The [published product motivation](https://arxiv.org/pdf/2405.19201v2) and the [learned reverse updates](../SOURCE_AUDIT.md) must be distinguished. Finite steps, learned scores and classifier errors can change what is reachable. A result about a static product alone is insufficient. See also the [comparison with exact-flow and approximate-tilting results](PRIOR_WORK.md).

The [prospective diagnostic](FORECAST_PLAN.md) measures whether the guidance direction at observations of known ends points along a physical change. The step from that local statement to a forecast of final images is an empirical hypothesis. The derivations above do not prove it.
