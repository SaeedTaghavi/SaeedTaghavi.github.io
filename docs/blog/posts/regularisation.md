---
draft: true
date:
  created: 2026-12-04
categories:
  - Machine learning
  - Numerical methods
slug: regularisation
description: "Regularisation beyond ridge and the lasso: ill-posed problems, the penalty as a constraint and as a prior, sparsity, early stopping, and a map of the methods."
cover: img/ml-reg-cover.png
tags:
  - Machine learning
  - Numerical methods
  - Python
---

# Regularisation: one idea in many forms

In the [notes on linear regression](ml-notes-02-linear-regression.md#regularisation), regularisation appears as a repair for overfitting: add a term to the loss, and the wild weights of a flexible model calm down. That is one use of an idea that is older and wider than machine learning. It started with problems whose exact solution exists and is useless, and it now covers methods that add nothing to the loss at all. This post puts the pieces in one place.

<!-- more -->

The post uses one small problem throughout, the sharpening of a blurred signal, because it shows the idea in its original setting. The connection to regression is made at each step.

## A problem with too many answers

A problem is called well-posed if it has a solution, if the solution is unique, and if the solution changes only a little when the data change a little. The definition is Hadamard's, from the beginning of the twentieth century. A problem that fails one of the three conditions is ill-posed, and a great many practical problems are.

Regression with more features than examples fails the second condition. There are infinitely many weight vectors that fit the training data exactly, and the data cannot choose among them.

The third condition fails more quietly, and an experiment shows how. Take a signal of 120 values. Blur it, so that every value is replaced by a weighted average of its neighbours, and add a little noise, as any measurement would. The task is to get the signal back.

<figure markdown="span">
  ![Four panels. A signal with a box and a bump and its blurred, slightly noisy measurement. The result of undoing the blur directly, an oscillation of size ten to the fifteen. Three reconstructions with a penalty of different strength. The error of the reconstruction against the strength of the penalty, a curve with a minimum](img/ml-reg-illposed.png){ loading=lazy }
  <figcaption>Top left: the signal, in grey, and what is measured, in blue: the signal blurred, with noise of size 0.002. Top right: the result of undoing the blur exactly. The axis is in units of 10¹⁵. Bottom left: the result with a penalty that is too weak (blue), too strong (dashed) and well chosen (red). Bottom right: the error of the result against the strength of the penalty, with the same three cases marked.</figcaption>
</figure>

The blur is a matrix $\mathbf{A}$, the signal a vector $\mathbf{u}$, and the measurement is $\mathbf{b} = \mathbf{A}\mathbf{u} + \text{noise}$. The matrix is square and can be inverted, so the obvious answer is $\mathbf{A}^{-1}\mathbf{b}$. The top right panel shows that answer. It oscillates with an amplitude of $2 \times 10^{15}$, for a signal that lies between 0 and 1.

Nothing went wrong in the arithmetic. Blurring removes fine detail: a rapid oscillation in the signal is averaged almost to nothing. Undoing the blur must therefore amplify rapid oscillations enormously, and it cannot tell an oscillation that was in the signal from one that came with the noise. The numbers that describe this are the singular values of $\mathbf{A}$, the factors by which it shrinks the different patterns in a signal. Here they run from 1 down to $3 \times 10^{-19}$. Inversion divides by them, so a noise component of size 0.002 can come back a billion billion times larger. Even without any noise the inversion fails, with an error of 20, because the rounding errors of the computer, in the sixteenth digit, are amplified in the same way.

So a solution exists and is unique, and it is worthless, because it depends violently on the data. This is the situation regularisation was invented for.

## The idea: state a preference

When the data cannot decide, something else has to. Regularisation adds a second term to the problem, one that says which answers are preferred:

$$
\min_{\mathbf{u}}\;\; \underbrace{L(\mathbf{u})}_{\text{how badly the answer fits the data}} \;+\; \lambda\,\underbrace{R(\mathbf{u})}_{\text{how unwelcome the answer is}} .
$$

The first term is the data term, or the loss. The second is the regularisation term, also called the penalty or the regulariser. The number $\lambda \ge 0$ sets the balance: zero trusts the data completely, and a large value all but ignores them. "Changing the loss function" and "adding a penalty" are one step, described two ways.

The same step can be described in two further ways, and each is useful.

- **As a constraint.** Minimising the loss plus $\lambda R$ is the same as minimising the loss alone among the answers with $R(\mathbf{u}) \le t$, for a budget $t$ that shrinks as $\lambda$ grows. In this picture the regulariser fences off a region, and its shape decides what the solutions look like. Part 2 draws this for [ridge and the lasso](ml-notes-02-linear-regression.md#lasso).
- **As a prior.** In the language of probability, the data term is the likelihood of the measurement, the penalty is the negative logarithm of a prior distribution over the answers, and the minimiser is the most probable answer given both. A squared penalty is a Gaussian prior and an absolute one a Laplace prior. Part 2 [derives this](ml-notes-02-linear-regression.md#maximum-a-posteriori-where-the-penalty-comes-from) for regression.

All three say one thing: an answer has to be earned twice, by fitting the data and by being the kind of answer we were prepared to believe. This is Occam's razor made into a formula. Among the answers that explain the data about equally well, take the simplest, where the regulariser defines what simple means.

## Tikhonov regularisation

The oldest and plainest choice is the squared length of the answer, $R(\mathbf{u}) = \lVert\mathbf{u}\rVert^2$. For the blurred signal the problem becomes

$$
\min_{\mathbf{u}}\; \lVert\mathbf{A}\mathbf{u} - \mathbf{b}\rVert^2 + \lambda\lVert\mathbf{u}\rVert^2,
\qquad
\mathbf{u}_\lambda = \left(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I}\right)^{-1}\mathbf{A}^\top\mathbf{b}.
$$

It is named after Andrey Tikhonov, who studied it for integral equations in the 1940s and 1960s. In statistics the same formula was found again in 1970 by Hoerl and Kennard and called ridge regression. Part 2 has it as [the first penalty](ml-notes-02-linear-regression.md#ridge-regression), with $\boldsymbol{\Phi}$ and $\mathbf{w}$ in the place of $\mathbf{A}$ and $\mathbf{u}$.

The bottom panels of the figure show what it does. With a well-chosen $\lambda$ the result, in red, is closer to the signal than the measurement was: the error falls from 0.127 for the blurred data to 0.083. With a $\lambda$ that is too small the noise comes through, and with one that is too large the result is flatter than the measurement itself. The error as a function of $\lambda$ has a single valley.

Why this works can be read from the singular values. Write $\sigma_i$ for them. The exact inverse multiplies the $i$-th pattern in the data by $1/\sigma_i$, which is the cause of the explosion. The regularised solution multiplies it by

$$
\frac{\sigma_i}{\sigma_i^2 + \lambda} \;=\; \frac{1}{\sigma_i}\cdot\frac{\sigma_i^2}{\sigma_i^2 + \lambda} .
$$

The second factor is a filter. For patterns that the blur passed well, with $\sigma_i^2$ much larger than $\lambda$, it is close to 1, and they are restored. For patterns that the blur destroyed, with $\sigma_i^2$ much smaller than $\lambda$, it is close to 0, and they are left out, noise and all. $\lambda$ is the threshold between what is recovered and what is given up.

That is also the limit of the method. The sharp edges of the box in the signal are fine detail. The blur removed them, and no choice of $\lambda$ brings them back. Regularisation does not recover lost information. It refuses to invent it.

## The regulariser says what kind of answer to expect

The squared length prefers small answers. Other regularisers prefer other things, and the choice is where knowledge about the problem enters.

A noisy signal makes a clean comparison. Take a staircase, a signal that is constant in pieces with four jumps, and add noise. Two regularisers are applied, and both penalise the differences between neighbouring values, so both ask for a signal that does not jump about. One squares the differences. The other takes their absolute values, and is known as total variation.

<figure markdown="span">
  ![Three panels with the same staircase signal in grey. The noisy measurement as dots, a reconstruction that follows the steps but stays wiggly on the flat parts, and a reconstruction made of flat pieces with sharp steps](img/ml-reg-kinds.png){ loading=lazy }
  <figcaption>The same noisy measurement of a staircase, cleaned with two penalties on the differences between neighbours. Middle: the squares of the differences. Right: their absolute values. Each used the strength that gave it the smallest error.</figcaption>
</figure>

The error of the noisy measurement is 0.127. The squared penalty brings it to 0.093 and the absolute one to 0.059. More telling than the numbers is the look of the two results.

The squared penalty returns a signal that is still restless on the flat parts. A square makes one large difference far more expensive than several small ones, and it barely charges for the small wiggles of the noise. A penalty strong enough to flatten those wiggles would also smear every jump over many points. The strength with the smallest error is a compromise: it keeps the jumps fairly sharp and leaves much of the noise in.

The absolute penalty has no such conflict. It charges for a difference in proportion to its size, so one jump of 1 costs the same as ten steps of 0.1, and nothing is gained by smearing a jump. It can therefore be strong enough to set most differences to exactly zero. What it returns is flat pieces with sharp steps: of the 119 differences between neighbours, 15 are not zero, against 4 in the true signal.

This is the lasso of part 2 in another place. An absolute penalty produces exact zeros. Applied to the weights it removes features. Applied to the differences it removes changes, and what is left is flat pieces. The staircase suits it because a staircase really is flat almost everywhere. On a signal that is smooth and curved, the squared penalty would be the better choice. Neither is better in general. Each is a statement about the answer, and a statement can be right or wrong.

The same reasoning produces most of the regularisers in use.

| What is expected of the answer | Regulariser | Known as |
|---|---|---|
| Small values | sum of squares, $\lVert\mathbf{w}\rVert^2$ | Tikhonov, ridge, weight decay |
| Few values that are not zero | sum of absolute values, $\lVert\mathbf{w}\rVert_1$ | lasso, basis pursuit |
| Few, and correlated ones kept together | a blend of the two | elastic net |
| Whole groups in or out | sum of the lengths of the groups | group lasso |
| Smooth | squares of the differences or derivatives | smoothing splines |
| Flat pieces with sharp edges | absolute values of the differences | total variation |
| A matrix of low rank | sum of its singular values | nuclear norm |
| Similar values at points that are close | squared differences along the edges of a graph | Laplacian regularisation |

The last two belong to settings beyond a single regression. The nuclear norm is used when the unknown is a table with missing entries, such as ratings of films by viewers, and the expectation is that a few underlying tastes explain it. The graph regulariser is used when only some of the examples have labels: it asks the prediction to change little between examples that resemble each other, and so lets the unlabelled examples shape the answer. The same construction ties several related tasks together, by penalising the difference between their solutions.

## Sparsity, and why the absolute value

The wish for few non-zero values has a direct expression: count them. The count is written $\lVert\mathbf{w}\rVert_0$. Minimising a loss with a penalty on the count is a search over all subsets of the features, and it is known to be computationally intractable in general. Criteria such as AIC and BIC are of this kind. They charge a fixed price per parameter, which is why they are used to compare a handful of candidate models and not to search through millions.

The absolute value is the way out. It is the closest penalty to the count that is still convex, which means that it has no local minima to get trapped in and can be minimised reliably.

<figure markdown="span">
  ![Five shapes in a row: a four-pointed star with curved-in sides, a diamond, a diamond with bulging sides, a disc and a square](img/ml-reg-balls.png){ loading=lazy }
  <figcaption>The region that a budget allows, for five penalties on two weights. Each penalty is the sum of |<em>w</em>|<sup><em>q</em></sup> over the weights, except the elastic net, which blends the second and the fourth, and the last, which is the largest |<em>w</em>|.</figcaption>
</figure>

The figure shows the family. A corner on an axis is a place where one weight is zero, and a solution tends to land on a corner because corners stick out. So corners are what gives sparsity. The star on the left has the sharpest corners and is not convex. The disc is convex and has no corners. Among the pure powers, $q = 1$ is the only one with both properties: below it the region is not convex, and above it the corners are gone. That is the whole reason for the place of the $L_1$ penalty in statistics and signal processing. The elastic net, between diamond and disc, keeps the corners and rounds the edges, which is what makes it [keep correlated features together](ml-notes-02-linear-regression.md#elastic-net). The square on the right has corners too, but they lie off the axes, where no weight is zero. It pushes the weights towards equal size instead.

The corners have a price: at a corner the penalty has no derivative, so plain gradient descent does not apply. The standard remedy alternates two steps. Take a gradient step on the loss, then pull the result back towards the region that the penalty allows. For the absolute value that second step is the soft threshold of part 2: move every weight towards zero by a fixed amount, and set it to zero if it would cross. Methods of this form are called proximal.

## Regularisation without a penalty

Everything so far added a term to the problem. That is called explicit regularisation. A method can also be regularised by how it is run, with nothing added, and this is called implicit regularisation. The clearest case is stopping an iteration early.

Solve the blurred-signal problem by gradient descent on the plain, unpenalised loss, starting from zero. Run to the end, the iteration converges to the useless exact solution. Stop it on the way, and it does not.

<figure markdown="span">
  ![Left: the error of gradient descent against the number of steps, falling to a minimum and rising again, with a second curve of the same shape for a penalty. Right: the reconstructions after few, a moderate number and very many steps](img/ml-reg-early-stopping.png){ loading=lazy }
  <figcaption>Left: the error of gradient descent on the unpenalised loss after t steps, in red, and the error of Tikhonov regularisation with λ = 1/(ηt), dashed, where η is the step length. Right: the iterate after 10 steps (dashed), after 3,548 steps (red), where the error is smallest, and after 1.8 million steps (blue), with the signal in grey.</figcaption>
</figure>

The error falls for the first few thousand steps, reaches 0.082 after 3,548, and then rises again as the iteration starts to fit the noise. The best iterate is as good as the best penalised solution, which had an error of 0.083. The dashed curve makes the connection close enough to use: stopping after $t$ steps of length $\eta$ behaves like a penalty of strength $\lambda \approx 1/(\eta t)$. Few steps are a strong penalty, and many steps a weak one. The two are not identical. They differ in the first handful of steps and drift a little apart at the end, but around the minimum, where it matters, the curves lie on top of each other. Here the best stopping time corresponds to $\lambda = 2.8 \times 10^{-4}$, and the best penalty was $2.2 \times 10^{-4}$.

The reason is the same filter as before. Gradient descent rebuilds the answer pattern by pattern, and it gets the patterns with large singular values right first: after $t$ steps the pattern with singular value $\sigma_i$ has been recovered to the fraction $1 - (1 - \eta\sigma_i^2)^t$. That is close to 1 where $\sigma_i^2$ is well above $1/(\eta t)$ and close to 0 where it is well below. The patterns that the blur destroyed, which carry mostly noise, are the last to arrive, and stopping early leaves them out. Time plays the part of $1/\lambda$.

This is why early stopping is standard in the training of neural networks: watch the error on validation data, and stop when it starts to rise. It costs nothing, and it works for the reason shown here.

Other implicit regularisers are in everyday use.

- **The noise of stochastic gradient descent.** Training on small random batches keeps the iterate from settling into the sharpest minima of the loss.
- **Dropout.** Units of a network are switched off at random during training, so no unit can rely on a particular partner.
- **Data augmentation.** Each training image is also shown shifted, flipped or rescaled, which tells the model that these changes should not matter.
- **A robust loss.** A loss that grows more slowly than the square for large errors keeps a few wild measurements from dominating the fit.
- **Averaging many models.** A forest of trees, each fitted to a different sample of the data, is steadier than any single tree.
- **The choice of the model itself.** A straight line cannot overfit ten points in the way a polynomial of degree nine does. Restricting the family of functions is the oldest regulariser of all.

## How much?

Every regulariser comes with a strength, and the figures above show that it matters: too little, and the noise wins; too much, and the answer is whatever the regulariser likes best, regardless of the data. The best strength in those figures was found by comparing with the true signal, which is a privilege of a simulation. In practice there is no true signal to compare with, and one of these is used instead.

- **Cross-validation.** Hold back part of the data, fit to the rest, and measure the error on the part held back. It is the standard method in machine learning and has [a post of its own](cross-validation.md).
- **The discrepancy principle.** If the size of the noise is known, choose the largest $\lambda$ for which the answer still fits the data to within the noise. Fitting more closely than the noise would be fitting the noise.
- **The L-curve.** Plot the size of the answer against its misfit for many values of $\lambda$. The curve has the shape of an L, and the corner is a reasonable compromise.
- **The Bayesian route.** Treat $\lambda$ as an unknown with a distribution of its own, and let the data inform it.

The first is for prediction problems, where data can be held back. The second and third come from inverse problems such as the blurred signal, where they cannot.

## Summary

| | |
|---|---|
| What regularisation is | a preference among answers, added to a problem that the data alone do not settle |
| When it is needed | when there is no unique solution, or when the solution reacts violently to small changes in the data |
| Three ways to say it | a penalty added to the loss, a constraint on the answer, a prior belief about it |
| What the regulariser encodes | what a plausible answer looks like: small, sparse, smooth, flat in pieces, of low rank |
| Explicit and implicit | a term added to the problem, or a property of how it is solved, such as stopping early |
| What it costs | bias: the answer is pulled towards what the regulariser prefers |
| What it buys | stability: the answer no longer follows the noise |
| What it cannot do | bring back information that the data do not contain |

The trade in the last three rows is the [bias-variance trade-off](ml-notes-02-linear-regression.md#bias-and-variance) of part 2, and it is the same in every form the idea takes.

## In code

The blurred signal, the direct inversion and Tikhonov regularisation take a dozen lines:

```python
import numpy as np

n = 120
x = np.linspace(0.0, 1.0, n)
truth = np.where((x > 0.2) & (x < 0.4), 1.0, 0.0) + 0.8 * np.exp(-0.5 * ((x - 0.7) / 0.07) ** 2)

i = np.arange(n)
A = np.exp(-0.5 * ((i[:, None] - i[None, :]) / 4.0) ** 2)   # every value becomes an average of its neighbours
A /= A.sum(axis=1, keepdims=True)
b = A @ truth + 0.002 * np.random.default_rng(0).standard_normal(n)   # the measurement


def rms(u):
    return np.sqrt(np.mean((u - truth) ** 2))


direct = np.linalg.solve(A, b)                               # undo the blur exactly
print(f"measurement {rms(b):.3f}   direct inversion {rms(direct):.1e}")

for lam in (4e-7, 2e-4, 1.0):
    u = np.linalg.solve(A.T @ A + lam * np.eye(n), A.T @ b)  # Tikhonov
    print(f"lambda = {lam:.0e}   error {rms(u):.3f}")
```

```text
measurement 0.127   direct inversion 4.9e+14
lambda = 4e-07   error 0.269
lambda = 2e-04   error 0.083
lambda = 1e+00   error 0.301
```

And early stopping, with the penalty that matches each stopping time:

```python
eta = 1.0 / np.linalg.norm(A, 2) ** 2          # a safe step length
u = np.zeros(n)
for t in range(1, 100001):
    u = u + eta * A.T @ (b - A @ u)            # one step of gradient descent on the unpenalised loss
    if t in (10, 1000, 3548, 100000):
        penalised = np.linalg.solve(A.T @ A + np.eye(n) / (eta * t), A.T @ b)
        print(f"t = {t:6d}   stopped here {rms(u):.3f}   penalty with lambda = 1/(eta t) {rms(penalised):.3f}")
```

```text
t =     10   stopped here 0.107   penalty with lambda = 1/(eta t) 0.123
t =   1000   stopped here 0.084   penalty with lambda = 1/(eta t) 0.086
t =   3548   stopped here 0.082   penalty with lambda = 1/(eta t) 0.083
t = 100000   stopped here 0.120   penalty with lambda = 1/(eta t) 0.107
```

The script that draws the figures is [`scripts/ml_regularisation.py`](https://github.com/SaeedTaghavi/SaeedTaghavi.github.io/blob/master/scripts/ml_regularisation.py) in this site's repository.

## Further reading

Overviews:

- The Wikipedia article on [regularization in mathematics](https://en.wikipedia.org/wiki/Regularization_(mathematics)) covers the same ground with more on learning with several tasks and with unlabelled data.
- I. Goodfellow, Y. Bengio and A. Courville, [*Deep Learning*](https://www.deeplearningbook.org/) (MIT Press, 2016), chapter 7. The regularisers of neural networks, explicit and implicit.
- J. Kukačka, V. Golkov and D. Cremers, "Regularization for deep learning: a taxonomy" (2017). [arXiv:1710.10686](https://arxiv.org/abs/1710.10686)
- A. Neumaier, "Solving ill-conditioned and singular linear systems: a tutorial on regularization", *SIAM Review* 40, 636–666 (1998). [doi:10.1137/S0036144597321909](https://doi.org/10.1137/S0036144597321909)
- P. C. Hansen, *Discrete Inverse Problems: Insight and Algorithms* (SIAM, 2010). The singular values, the filters, the discrepancy principle and the L-curve, on problems like the one in this post.

Original papers:

- A. N. Tikhonov and V. Y. Arsenin, *Solutions of Ill-Posed Problems* (Winston, 1977). The book that made the method known in the West.
- A. E. Hoerl and R. W. Kennard, "Ridge regression: biased estimation for nonorthogonal problems", *Technometrics* 12, 55–67 (1970). [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
- R. Tibshirani, "Regression shrinkage and selection via the lasso", *Journal of the Royal Statistical Society B* 58, 267–288 (1996). [doi:10.1111/j.2517-6161.1996.tb02080.x](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)
- H. Zou and T. Hastie, "Regularization and variable selection via the elastic net", *Journal of the Royal Statistical Society B* 67, 301–320 (2005). [doi:10.1111/j.1467-9868.2005.00503.x](https://doi.org/10.1111/j.1467-9868.2005.00503.x)
- M. Yuan and Y. Lin, "Model selection and estimation in regression with grouped variables", *Journal of the Royal Statistical Society B* 68, 49–67 (2006). The group lasso. [doi:10.1111/j.1467-9868.2005.00532.x](https://doi.org/10.1111/j.1467-9868.2005.00532.x)
- L. I. Rudin, S. Osher and E. Fatemi, "Nonlinear total variation based noise removal algorithms", *Physica D* 60, 259–268 (1992). [doi:10.1016/0167-2789(92)90242-F](https://doi.org/10.1016/0167-2789(92)90242-F)
- B. K. Natarajan, "Sparse approximate solutions to linear systems", *SIAM Journal on Computing* 24, 227–234 (1995). Why penalising the count is intractable. [doi:10.1137/S0097539792240406](https://doi.org/10.1137/S0097539792240406)
- Y. Yao, L. Rosasco and A. Caponnetto, "On early stopping in gradient descent learning", *Constructive Approximation* 26, 289–315 (2007). [doi:10.1007/s00365-006-0663-2](https://doi.org/10.1007/s00365-006-0663-2)
- N. Srivastava, G. Hinton, A. Krizhevsky, I. Sutskever and R. Salakhutdinov, "Dropout: a simple way to prevent neural networks from overfitting", *Journal of Machine Learning Research* 15, 1929–1958 (2014). [jmlr.org/papers/v15/srivastava14a.html](https://jmlr.org/papers/v15/srivastava14a.html)
