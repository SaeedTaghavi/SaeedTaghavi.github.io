---
draft: true
date:
  created: 2026-12-03
categories:
  - Machine learning
slug: machine-learning-notes-02-linear-regression-exercises
description: "Fifteen exercises on linear regression with solutions: explore the data, fit a line, score it six ways, change the loss, regularise, model real data."
cover: img/ml-linreg-ex-cover.png
tags:
  - Machine learning
  - Series
  - Python
---

# Machine learning notes, part 2, hands on: exercises in linear regression

Reading a derivation is not the same as being able to use it. This post is the practical half of [part 2](ml-notes-02-linear-regression.md): fifteen exercises that follow its sections, from a line fitted by hand to a real medical data set with ten features. Each exercise states a task first. The solution, with code, numbers and a short discussion, is folded away underneath, so that you can try before you look.

<!-- more -->

The exercises use three small synthetic data sets, where the rule that produced the data is known and every answer can be checked against it, and one real one: the diabetes data that ships with scikit-learn, so nothing has to be downloaded. The real data are explored before they are modelled: what the target looks like, which features are related to it, and which are related to each other. Along the way every way of scoring a fit from part 2 is computed and compared: the sum of the residuals, the sum of their absolute values, the sum of their squares, the mean absolute error, the mean relative error and the coefficient of determination. And the central comparison of part 2, a model with and without regularisation, is made three times, on a curve, on the real data, and by simulation. One exercise asks a question of another kind: do two groups of patients need two different models? Exercise 14 sets the three penalties, ridge, the lasso and the elastic net, against each other on data built so that each of them wins once and the weak side of each one shows. The last exercise writes the same models once more in PyTorch, where the gradients come for free and the lasso needs one extra step.

## How to use this post

<!-- notebook:skip -->
The whole post also exists as a notebook, with an empty cell for each attempt and the solutions after it. It runs in the browser on Google Colab, with nothing to install:

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SaeedTaghavi/SaeedTaghavi.github.io/blob/master/notebooks/ml-notes-02-linear-regression-exercises.ipynb)
<!-- notebook:end -->

Every solution is folded. Click the green bar labelled "Solution" under a task to open it. The figures are inside the solutions too, because they give the answers away.

Type the code yourself, in a notebook or a plain Python file, one exercise at a time. Predict the answer before you run anything, and write the prediction down. Most of what there is to learn here is in the gap between the prediction and the result.

You need Python with NumPy, SciPy, scikit-learn, pandas and Matplotlib:

```bash
pip install numpy scipy scikit-learn pandas matplotlib
```

Only the last exercise needs one more package, PyTorch (`pip install torch`).

The code blocks build on each other, in order. They start with the first data set, which the first five exercises share: 60 points around the line $y = 2 + 0.8x$, with Gaussian noise of standard deviation 1, split at random into 45 for training and 15 for testing.

```python
import numpy as np


def line_data(seed=0, n=60, n_train=45):
    """Points around y = 2 + 0.8 x, with Gaussian noise of standard deviation 1."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, n)
    y = 2.0 + 0.8 * x + rng.normal(0.0, 1.0, n)
    order = rng.permutation(n)
    tr, te = order[:n_train], order[n_train:]
    return x[tr], y[tr], x[te], y[te]


def design(x):
    """A column of ones for the bias, then the feature."""
    return np.column_stack([np.ones_like(x), x])


def rms(y, y_hat):
    return np.sqrt(np.mean((y - y_hat) ** 2))


x, y, x_test, y_test = line_data()
X, X_test = design(x), design(x_test)
N = x.size
```

Because the seed is fixed, your numbers should agree with mine to the last digit shown.

## Exercise 1: the recipe, before any code

Part 2 designs a learning method in [five steps](ml-notes-02-linear-regression.md#the-problem): experience, target, representation, evaluation and optimisation.

**Task.** Write the five steps down, in one sentence each, for two problems. The first is the data set above: predict $y$ from $x$. The second is this question from a hospital: "From ten measurements taken today, how far will a patient's diabetes have progressed in one year?" For each step, say what is given by the problem and what you have to choose.

??? success "Solution"

    | Step | The line data | The hospital's question |
    |---|---|---|
    | 1. Experience | 60 pairs $(x, y)$. One feature, so $D = 1$. 45 pairs for training, 15 put aside for testing. | 442 patients for whom the answer is already known. Ten features, so $D = 10$: age, sex, body mass index, blood pressure and six blood measurements. |
    | 2. Target | A function from $x$ to a real number $y$. | A function from the ten measurements to one real number, the progression after a year. A real number, so this is regression. |
    | 3. Representation | A line, $\hat y = w_0 + w_1 x$: two parameters. | A hyperplane, $\hat y = w_0 + w_1 x_1 + \dots + w_{10} x_{10}$: eleven parameters. |
    | 4. Evaluation | The mean squared error on the training pairs. | The mean squared error again, perhaps with a penalty on the weights. |
    | 5. Optimisation | The normal equations, or gradient descent. | The same. With eleven parameters the normal equations are instant. |

    Steps 1 and 2 are given: they come with the data and with the question. Steps 3, 4 and 5 are choices, and each of them will be changed in the exercises below. Exercise 4 changes the loss, exercise 5 the optimiser, exercises 6 and 11 the representation, and exercises 7 and 11 add a penalty to the loss.

    One thing is easy to miss in step 1. The test set is part of the experience, but the model never learns from it. It is put aside before anything else happens, and it is used once, at the end.

## Exercise 2: fit a line with the normal equations

Part 2 derives the [normal equations](ml-notes-02-linear-regression.md#optimisation-i-the-normal-equations), $\mathbf{X}^\top\mathbf{X}\,\mathbf{w} = \mathbf{X}^\top\mathbf{y}$.

**Task.**

1. Solve the normal equations for the training set with `np.linalg.solve`. Check the result against `np.linalg.lstsq` and against scikit-learn's `LinearRegression`.
2. Compute the residuals $\mathbf{r} = \mathbf{y} - \mathbf{X}\mathbf{w}$ and then $\mathbf{X}^\top\mathbf{r}$. What do you expect, and why?
3. Compute the root-mean-square error on the training set and on the test set.
4. The data were generated with a bias of 2 and a slope of 0.8. You will not get exactly these numbers back. Is that a mistake?

??? success "Solution"

    ```python
    w = np.linalg.solve(X.T @ X, X.T @ y)          # the normal equations
    w_lstsq = np.linalg.lstsq(X, y, rcond=None)[0]  # the same, by a more stable route

    from sklearn.linear_model import LinearRegression
    sk = LinearRegression().fit(x[:, None], y)      # scikit-learn adds the bias itself

    print(w.round(4), w_lstsq.round(4), sk.intercept_.round(4), sk.coef_.round(4))

    r = y - X @ w
    print(X.T @ r)                                   # zero, up to rounding
    print(rms(y, X @ w).round(3), rms(y_test, X_test @ w).round(3))
    ```

    ```text
    [2.1712 0.7839] [2.1712 0.7839] 2.1712 [0.7839]
    [ 2.84217094e-14 -5.68434189e-14]
    0.939 1.197
    ```

    All three routes give a bias of 2.1712 and a slope of 0.7839.

    $\mathbf{X}^\top\mathbf{r}$ is zero because that is what the normal equations say: $\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) = \mathbf{0}$. It has two rows, and each one is worth reading. The first column of $\mathbf{X}$ is all ones, so the first row says that the residuals sum to zero. The second row says that the residuals are uncorrelated with $x$: nothing that a line could still explain is left in them.

    The training error is 0.939 and the test error 1.197. The noise in the data has a standard deviation of 1, and no model can do better than that on new points. The training error is below 1 because the line was chosen to suit these 45 points.

    Getting 2.17 and 0.78 where 2 and 0.8 went in is not a mistake. Forty-five noisy points do not determine the line exactly. How far off the estimate can be expected to be is given by the standard errors of the weights:

    ```python
    sigma2 = np.sum(r**2) / (N - 2)                  # noise variance, estimated from the residuals
    se = np.sqrt(sigma2 * np.diag(np.linalg.inv(X.T @ X)))
    print(se.round(3))
    ```

    ```text
    [0.286 0.049]
    ```

    The bias is 0.17 away from the truth with a standard error of 0.29, and the slope 0.016 away with a standard error of 0.049. Both are well within what the noise allows.

    For a single feature the normal equations reduce to the formulas from school, slope $= \operatorname{cov}(x, y)/\operatorname{var}(x)$ and bias $= \bar y - \text{slope}\cdot\bar x$. It is worth checking that they give the same two numbers.

## Exercise 3: six ways to score a line

Part 2 discusses six numbers that summarise the residuals, three in the section on [the loss](ml-notes-02-linear-regression.md#the-loss) and three in the section on [other ways to measure the error](ml-notes-02-linear-regression.md#other-ways-to-measure-the-error).

**Task.**

1. Write a function `measures(y, y_hat)` that returns all six: the sum of the residuals, the sum of the absolute residuals, the sum of the squared residuals, the mean absolute error (MAE), the mean relative error (MRE) and the coefficient of determination $R^2$.
2. Apply it on the training set to three lines: the least-squares line of exercise 2, a line that is too flat (slope 0.4, passing through the centre of the data $(\bar x, \bar y)$), and the least-squares line moved up by 1.
3. Which of the six can tell the good line from both bad ones?
4. Apply it to the least-squares line on the test set. One of the six is much worse there than on the training set. Find out why.

??? success "Solution"

    ```python
    def measures(y, y_hat):
        r = y - y_hat
        return {
            "sum r": r.sum(),
            "sum |r|": np.abs(r).sum(),
            "sum r^2": (r**2).sum(),
            "MAE": np.abs(r).mean(),
            "MRE": (np.abs(r) / np.abs(y)).mean(),
            "R^2": 1.0 - (r**2).sum() / ((y - y.mean()) ** 2).sum(),
        }


    def show(label, m):
        print(f"{label:16s}" + "".join(f"{v:12.3f}" for v in m.values()))


    w_flat = np.array([y.mean() - 0.4 * x.mean(), 0.4])  # through the centre, half the slope
    w_high = w + np.array([1.0, 0.0])                    # the best line, moved up by one

    print(" " * 16 + "".join(f"{k:>12s}" for k in measures(y, y)))
    show("least squares", measures(y, X @ w))
    show("too flat", measures(y, X @ w_flat))
    show("moved up by 1", measures(y, X @ w_high))
    show("test set", measures(y_test, X_test @ w))
    ```

    ```text
                           sum r     sum |r|     sum r^2         MAE         MRE         R^2
    least squares          0.000      35.021      39.646       0.778       0.155       0.857
    too flat              -0.000      52.965      96.530       1.177       0.297       0.651
    moved up by 1        -45.000      51.140      84.646       1.136       0.265       0.694
    test set              -0.270      15.505      21.479       1.034       0.555       0.816
    ```

    **The sum of the residuals** is zero for the best line and zero for the line that is far too flat. It cannot tell them apart, because positive and negative residuals cancel. Every line through the centre of the data scores zero. It does notice the line that was moved up: 45 points, each one unit too low, give $-45$. So this sum measures only whether a line is too high or too low on average. That makes it a check on the bias and nothing more.

    **The other five** all rank the three lines correctly. The absolute sum and the MAE carry the same information, since one is the other divided by $N$, and so do the sum of squares and $R^2$, since $R^2$ is one minus the sum of squares divided by a constant. So there are really three different views here: absolute, squared and relative.

    They do not agree on which bad line is worse. By the squared error the flat line is worse (96.5 against 84.6). By the absolute error the two are nearly level (53.0 against 51.1). The flat line makes a few large errors at the ends of the range, and the square counts those more than in proportion.

    **On the test set** the MRE jumps from 0.155 to 0.555, while the MAE only goes from 0.78 to 1.03. One point is responsible:

    ```python
    rel = np.abs(y_test - X_test @ w) / np.abs(y_test)
    i = np.argmax(rel)
    print(y_test[i].round(3), (X_test @ w)[i].round(3), rel[i].round(2), np.median(rel).round(3))
    ```

    ```text
    0.422 2.83 5.71 0.167
    ```

    One test point has a target of 0.42. The line predicts 2.83 for it, which is a miss of 2.4, a little more than two standard deviations of the noise. Divided by a target of 0.42, that is a relative error of 571%. The median relative error on the test set is 17%, close to the training value. This is the weakness that part 2 warns about: the relative error explodes when a target is close to zero. Where targets can be near zero, report the median of the relative errors, or do not use a relative measure at all.

## Exercise 4: a different loss gives a different line

So far the six numbers were used to score a line that least squares had found. Any of them can also be used the other way round, as the loss that training minimises. To see the difference, damage the data first: raise five of the training targets by 9, as if five measurements had gone wrong.

**Task.**

1. Build the damaged training set: `y_out = y.copy()` and then `y_out[:5] += 9.0`.
2. Fit a line by minimising, in turn, the sum of the squared residuals, the sum of the absolute residuals, and the mean relative error. Only the first has a formula. For the others use `scipy.optimize.minimize` with `method="Nelder-Mead"`, started at the least-squares solution.
3. Which line is closest to the true one, $(2, 0.8)$?
4. Now try to "train" with the sum of the residuals as the loss. What goes wrong?
5. Score all three lines with all six measures, on the damaged training set and on the clean test set. What pattern do you see?

??? success "Solution"

    ```python
    from scipy.optimize import minimize

    y_out = y.copy()
    y_out[:5] += 9.0                      # five training targets are now far too high

    losses = {
        "squares": lambda w: np.sum((y_out - X @ w) ** 2),
        "absolute": lambda w: np.sum(np.abs(y_out - X @ w)),
        "relative": lambda w: np.mean(np.abs(y_out - X @ w) / np.abs(y_out)),
    }
    start = np.linalg.lstsq(X, y_out, rcond=None)[0]
    precise = dict(xatol=1e-10, fatol=1e-12, maxiter=20000)
    fits = {}
    for name, loss in losses.items():
        res = minimize(loss, start, method="Nelder-Mead", options=precise)
        fits[name] = res.x
        gap = np.linalg.norm(res.x - [2.0, 0.8])
        print(f"{name:9s} w = {res.x.round(3)}   distance from (2, 0.8): {gap:.3f}")
    ```

    ```text
    squares   w = [2.939 0.83 ]   distance from (2, 0.8): 0.940
    absolute  w = [2.193 0.783]   distance from (2, 0.8): 0.194
    relative  w = [1.495 0.853]   distance from (2, 0.8): 0.508
    ```

    <figure markdown="span">
      ![Scatter of the training points with five outliers far above the rest, the true line, and the three lines fitted with three different losses](img/ml-linreg-ex-losses.png){ loading=lazy }
      <figcaption>The damaged training set and three fits of the same model. The least-squares line, dashed, is lifted towards the five outliers along its whole length. The line of least absolute values, in red, lies almost on top of the grey line that generated the data. The line of least relative error, dotted, starts too low and is too steep.</figcaption>
    </figure>

    **Least squares is pulled away.** Five points out of 45 raise the bias from 2.17 to 2.94. A residual of 9 counts as 81 in the sum of squares, as much as 81 ordinary points with a residual of 1, so the line gives up a little accuracy everywhere to come closer to the five.

    **Least absolute values hardly moves.** It returns $(2.19, 0.78)$, almost exactly the least-squares fit to the undamaged data, $(2.17, 0.78)$. For this loss a residual of 9 counts nine times as much as a residual of 1, and not 81 times. Part 2 gives the reason in one sentence: the constant that minimises the squared error is the mean, and the one that minimises the absolute error is the median. Five wild values shift a mean. They do not shift a median.

    **Least relative error does something else.** Its bias is too low and its slope too high. Dividing by $|y_n|$ makes an error at a small target expensive and an error at a large target cheap, so the line hugs the points at the lower left and lets the upper right go. The outliers, which have large targets, are cheap to ignore, which is why this fit is also more robust than least squares. But it answers a different question, and it would be the right loss only if errors really mattered in proportion to the target.

    **The sum of the residuals is not a loss at all.**

    ```python
    for b in (0.0, 10.0, 1000.0):
        print(b, np.sum(y_out - b).round(1))          # the flat line y = b
    for s in (0.0, 0.8, 3.0):
        line = y_out.mean() + s * (x - x.mean())      # any line through the centre of the data
        print(s, np.sum(y_out - line).round(10))
    ```

    ```text
    0.0 321.7
    10.0 -128.3
    1000.0 -44678.3
    0.0 -0.0
    0.8 -0.0
    3.0 -0.0
    ```

    It has no minimum. Raising the line makes it more and more negative without end, so a minimiser would send the bias to infinity. And if we ask for it to be zero instead, every line through the centre of the data qualifies, whatever its slope. Either way it does not pick out a line.

    **Each line wins on its own measure.**

    ```python
    print("clean test set")
    print(" " * 16 + "".join(f"{k:>12s}" for k in measures(y, y)))
    for name, wf in fits.items():
        show(name, measures(y_test, X_test @ wf))
    print("training set, outliers included")
    for name, wf in fits.items():
        show(name, measures(y_out, X @ wf))
    ```

    ```text
    clean test set
                           sum r     sum |r|     sum r^2         MAE         MRE         R^2
    squares              -15.211      18.656      36.736       1.244       0.734       0.685
    absolute              -0.514      15.498      21.504       1.033       0.559       0.816
    relative               4.677      16.256      22.920       1.084       0.461       0.803
    training set, outliers included
    squares                0.000      89.116     445.324       1.980       0.297       0.374
    absolute              44.271      78.581     489.726       1.746       0.212       0.311
    relative              59.572      80.699     524.404       1.793       0.198       0.262
    ```

    On the training set, the least-squares line has the smallest sum of squares and the largest $R^2$, the absolute fit has the smallest absolute sum and MAE, and the relative fit has the smallest MRE. This has to be so: each was chosen to minimise exactly that number. It is also the reason a model should not be judged by the loss it was trained with on the data it was trained on.

    The clean test set is the honest judge, and there the least-squares line is the worst of the three on every measure, with an $R^2$ of 0.69 against 0.82. The loss that looked best in training was the one that the outliers had fooled.

    One more thing is hidden in the table. Maximising $R^2$ is the same as minimising the sum of squares, so "training for $R^2$" is least squares under another name.

## Exercise 5: gradient descent, and why scaling matters

Go back to the undamaged training set. Part 2 shows that [gradient descent](ml-notes-02-linear-regression.md#optimisation-ii-gradient-descent) converges only if the learning rate is below $2/\lambda_{\max}$, where $\lambda_{\max}$ is the largest eigenvalue of $\mathbf{X}^\top\mathbf{X}/N$, and that the number of steps grows with the condition number.

**Task.**

1. Compute the eigenvalues of $\mathbf{X}^\top\mathbf{X}/N$, the condition number, and the largest safe learning rate.
2. Write batch gradient descent for $J(\mathbf{w}) = \lVert\mathbf{X}\mathbf{w} - \mathbf{y}\rVert^2/(2N)$, starting from $\mathbf{w} = \mathbf{0}$. Run it with $\eta = 0.01$, $0.05$ and $0.058$. For each, count the steps until $\mathbf{w}$ is within $10^{-6}$ of the exact solution of exercise 2.
3. Standardise the feature, $z = (x - \bar x)/s_x$, and repeat with $\eta = 0.5$ and $\eta = 1$. Explain the result with the eigenvalues.
4. Convert the weights of the standardised fit back to the original units, and check them against exercise 2.

??? success "Solution"

    ```python
    H = X.T @ X / N
    lam = np.linalg.eigvalsh(H)
    print(lam.round(4), (lam[1] / lam[0]).round(1), (2 / lam[1]).round(4))


    def descend(X, y, eta, n_steps):
        """Batch gradient descent on J(w) = ||Xw - y||^2 / (2N), from w = 0. Returns every iterate."""
        w = np.zeros(X.shape[1])
        path = [w.copy()]
        for _ in range(n_steps):
            w = w - eta * X.T @ (X @ w - y) / len(y)
            path.append(w.copy())
        return np.array(path)


    def steps_needed(path, target, tol=1e-6):
        hit = np.flatnonzero(np.linalg.norm(path - target, axis=1) < tol)
        return int(hit[0]) if hit.size else None


    for eta in (0.01, 0.05, 0.058):
        path = descend(X, y, eta, 20000 if eta < 0.057 else 200)
        print(eta, steps_needed(path, w), np.abs(path[-1]).max().round(3))
    ```

    ```text
    [ 0.2445 35.0864] 143.5 0.057
    0.01 5933 2.171
    0.05 1181 2.171
    0.058 None 1055.49
    ```

    The eigenvalues are 0.24 and 35.1. Their ratio, the condition number, is 143.5, and the largest safe rate is $2/35.1 = 0.057$.

    With $\eta = 0.01$ the method needs 5,933 steps. With $\eta = 0.05$ it needs 1,181. With $\eta = 0.058$, just one thousandth above the limit, it never arrives: after 200 steps the weights have grown past a thousand and keep growing. The step from "works" to "explodes" is that sharp.

    Even the good rate needs more than a thousand steps for a problem with two parameters. The reason is the condition number. The rate must be small enough for the steep direction, with curvature 35, and with such a rate the flat direction, with curvature 0.24, barely moves.

    ```python
    z = (x - x.mean()) / x.std()
    Z = design(z)
    print(np.linalg.eigvalsh(Z.T @ Z / N).round(3))
    wz = np.linalg.lstsq(Z, y, rcond=None)[0]
    for eta in (0.5, 1.0):
        print(eta, steps_needed(descend(Z, y, eta, 200), wz))

    slope = wz[1] / x.std()                       # back to the original units
    print((wz[0] - slope * x.mean()).round(4), slope.round(4))
    ```

    ```text
    [1. 1.]
    0.5 23
    1.0 1
    2.1712 0.7839
    ```

    After standardising, both eigenvalues are exactly 1. The column of ones and the standardised feature are orthogonal, since the feature has mean zero, and both have a mean square of one. The loss is a perfectly round bowl, the negative gradient points straight at the minimum, and with $\eta = 1$ a single step lands on it. With $\eta = 0.5$ it takes 23 steps, each one halving the distance.

    <figure markdown="span">
      ![The loss minus its minimum against the step number for gradient descent with three learning rates on the raw feature and one on the standardised feature](img/ml-linreg-ex-descent.png){ loading=lazy }
      <figcaption>The loss above its minimum, on a logarithmic axis. On the raw feature a small rate creeps (dotted), a larger one is faster but still needs more than a thousand steps (solid blue), and a rate just above the limit diverges (dashed). On the standardised feature the same method is done after a couple of dozen steps (red).</figcaption>
    </figure>

    From 1,181 steps to 23, or to 1, without changing the model, the data or the method. Only the units of the feature changed. This is what part 2 means by ["scale the features"](ml-notes-02-linear-regression.md#scale-the-features).

    The standardised model is $\hat y = a + b\,z$ with $z = (x - \bar x)/s_x$. Multiplying out gives a slope of $b/s_x$ and a bias of $a - b\,\bar x/s_x$ in the original units, which is $(2.1712, 0.7839)$ again. Standardising changes the coordinates of the weights and not the line.

## Exercise 6: how flexible should the model be?

The next two exercises need a curve. The second data set has 40 training points of $f(x) = \sin(1.5x) + 0.3x$ on the interval from 0 to 6, with noise of standard deviation 0.25, and 200 test points.

```python
def curve(x):
    return np.sin(1.5 * x) + 0.3 * x


def curve_data(seed=1, n=40, n_test=200, noise=0.25):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 6.0, n))
    y = curve(x) + noise * rng.standard_normal(n)
    x_test = rng.uniform(0.0, 6.0, n_test)
    y_test = curve(x_test) + noise * rng.standard_normal(n_test)
    return x, y, x_test, y_test


xc, yc, xc_test, yc_test = curve_data()
```

A line cannot follow this curve, so the model becomes a polynomial of degree $M$, as in the section on [basis functions](ml-notes-02-linear-regression.md#beyond-straight-lines-basis-functions). It is still linear regression: the model is linear in the weights.

**Task.**

1. Write `poly_design(x, degree)`, which returns the columns $1, u, u^2, \dots, u^M$ with $u = x/3 - 1$. This maps the interval $[0, 6]$ to $[-1, 1]$ before the powers are taken.
2. For $M = 1, \dots, 12$, fit by least squares and record the training error.
3. Write 5-fold [cross-validation](cross-validation.md) yourself, and record its error for every $M$. Which degree does it choose?
4. Only now compute the test error for every $M$. Was the choice a good one?
5. Why the rescaling in step 1? Compare the condition number of the design matrix with and without it.

??? success "Solution"

    ```python
    def poly_design(x, degree):
        """Columns 1, u, ..., u^degree with u = x / 3 - 1, which maps [0, 6] to [-1, 1]."""
        return np.vander(x / 3.0 - 1.0, degree + 1, increasing=True)


    def fit_least_squares(Phi, y):
        return np.linalg.lstsq(Phi, y, rcond=None)[0]


    def k_fold_rms(make_design, fit, x, y, k=5, seed=0):
        """Train on k - 1 folds, test on the one left out, and pool the errors of all k rounds."""
        order = np.random.default_rng(seed).permutation(x.size)
        folds = np.array_split(order, k)
        squared = []
        for i in range(k):
            val = folds[i]
            tr = np.concatenate([folds[j] for j in range(k) if j != i])
            w = fit(make_design(x[tr]), y[tr])
            squared.append((y[val] - make_design(x[val]) @ w) ** 2)
        return np.sqrt(np.mean(np.concatenate(squared)))


    for M in range(1, 13):
        wM = fit_least_squares(poly_design(xc, M), yc)
        train = rms(yc, poly_design(xc, M) @ wM)
        cv = k_fold_rms(lambda v: poly_design(v, M), fit_least_squares, xc, yc)
        test = rms(yc_test, poly_design(xc_test, M) @ wM)
        print(f"M = {M:2d}   training {train:.3f}   cross-validation {cv:.3f}   test {test:.3f}")
    ```

    ```text
    M =  1   training 0.768   cross-validation 0.793   test 0.727
    M =  2   training 0.572   cross-validation 0.613   test 0.563
    M =  3   training 0.558   cross-validation 0.629   test 0.551
    M =  4   training 0.221   cross-validation 0.269   test 0.265
    M =  5   training 0.197   cross-validation 0.263   test 0.257
    M =  6   training 0.174   cross-validation 0.224   test 0.233
    M =  7   training 0.172   cross-validation 0.225   test 0.249
    M =  8   training 0.170   cross-validation 0.247   test 0.246
    M =  9   training 0.168   cross-validation 0.264   test 0.258
    M = 10   training 0.166   cross-validation 0.274   test 0.261
    M = 11   training 0.165   cross-validation 0.281   test 0.252
    M = 12   training 0.161   cross-validation 0.267   test 0.287
    ```

    <figure markdown="span">
      ![The 40 training points with polynomial fits of degree 1, 6 and 12, and the training, cross-validation and test errors against the degree](img/ml-linreg-ex-degree.png){ loading=lazy }
      <figcaption>Left: the training points, the curve that generated them in grey, and three fits. Degree 1 (dotted) misses the shape, degree 6 (red) follows it, and degree 12 (dashed) follows it too but shoots off at both ends. Right: the three errors. The training error only ever falls. The other two fall, level out and rise again slowly.</figcaption>
    </figure>

    **The training error falls with every degree**, from 0.768 to 0.161. It has to: a polynomial of degree $M + 1$ contains every polynomial of degree $M$, so it can never fit the training points worse. Chosen by the training error, the answer would always be the largest model on offer.

    **Cross-validation chooses $M = 6$**, with an error of 0.224, a hair ahead of $M = 7$. The test error, which played no part in the choice, is also lowest at $M = 6$, at 0.233. That is as low as the noise allows. The noise has a standard deviation of 0.25, and a test error slightly below it is the luck of these 200 test points.

    **Three regimes are visible.** Degrees 1 to 3 underfit: all three errors are high, and training and test error are close together. From degree 4 the model can make the two bends of the curve and the errors drop by half. Beyond degree 7 the training error keeps creeping down while the other two creep up: the extra flexibility is spent on the noise. The overfitting is mild here, because 40 points are a fair number for 13 parameters. Exercise 13 shows how much worse it gets near the ends of the range.

    **The test error is not allowed to choose.** If it had been used to pick $M$, it would no longer be an honest estimate of the error on new data. It happens to agree with cross-validation here, and that is the outcome one hopes for.

    ```python
    for M in (1, 6, 12):
        scaled = np.linalg.cond(poly_design(xc, M))
        raw = np.linalg.cond(np.vander(xc, M + 1, increasing=True))
        print(f"M = {M:2d}   scaled {scaled:.1e}   raw {raw:.1e}")
    ```

    ```text
    M =  1   scaled 1.8e+00   raw 7.5e+00
    M =  6   scaled 1.2e+02   raw 1.2e+06
    M = 12   scaled 2.6e+04   raw 7.3e+12
    ```

    **The rescaling is about numbers, not about the model.** On raw $x$ the column $x^{12}$ runs up to $6^{12} \approx 2 \times 10^9$ next to a column of ones, and the condition number of the design matrix is $7 \times 10^{12}$. In double precision that leaves three or four trustworthy digits. With $x$ mapped to $[-1, 1]$ every column stays between $-1$ and 1 and the condition number is 26,000. Both versions describe the same family of curves. Only one of them can be computed reliably.

## Exercise 7: with and without regularisation

Keep the degree at 12, which exercise 6 showed to be more than the data need, and control the model with a [penalty](ml-notes-02-linear-regression.md#regularisation) instead. Part 2 writes the ridge loss as

$$
J_{\text{ridge}}(\mathbf{w}) = \frac{1}{2N}\lVert\boldsymbol{\Phi}\mathbf{w} - \mathbf{y}\rVert^2 + \frac{\lambda}{2}\lVert\mathbf{w}\rVert^2,
\qquad
\mathbf{w}^* = \left(\boldsymbol{\Phi}^\top\boldsymbol{\Phi} + N\lambda\,\mathbf{I}\right)^{-1}\boldsymbol{\Phi}^\top\mathbf{y}.
$$

A word on the word "penalty". Regularisation changes the loss function: a second term is added to the squared error, and the fit then minimises the sum of the two. That added term is called the penalty, or the regularisation term, because it makes large weights cost something. "Changing the loss" and "adding a penalty" are two descriptions of one step. The new loss is the old loss plus the penalty.

The exercises use two penalties, and it helps to have both in view before starting. They are the same model with a different term added to the loss.

| | Ridge | Lasso |
|---|---|---|
| Penalty | $\tfrac{\lambda}{2}\sum_j w_j^2$, the squared weights | $\lambda\sum_j \lvert w_j\rvert$, the absolute weights |
| Effect on the weights | all become smaller, none exactly zero | some become exactly zero |
| What it gives | a model that keeps every feature | a model that selects features |
| Correlated features | shares the weight among them | keeps one and drops the others |
| How it is solved | by the formula above | by an iterative algorithm, here scikit-learn's |

In both, $\lambda$ sets how strong the penalty is: zero means no penalty, and a large value pushes all weights to zero. It is not found by the fit itself. It is chosen by trying several values and comparing them on data the fit did not use, which is what cross-validation does. That method has [a post of its own](cross-validation.md).

**Task.**

1. Write `fit_ridge(Phi, y, lam)` from the closed form. Leave the bias out of the penalty.
2. Fit the degree-12 polynomial without a penalty. Record the length of the weight vector (without the bias), the training error and the test error.
3. Do the same with a penalty, for $\ln\lambda = -20, -19, \dots, 0$. Choose $\lambda$ by 5-fold cross-validation.
4. Compare "without" and "with". What did the penalty change most?
5. Check your `fit_ridge` against scikit-learn's `Ridge`. Its parameter `alpha` is not the $\lambda$ above. What is it?
6. Fit the lasso with scikit-learn for $\lambda = 10^{-4}, 10^{-3}, 10^{-2}$. How many of the twelve weights survive?

??? success "Solution"

    ```python
    def fit_ridge(Phi, y, lam):
        """Minimise ||Phi w - y||^2 / (2N) + lam / 2 * ||w[1:]||^2. The bias is not penalised."""
        N, P = Phi.shape
        D = np.eye(P)
        D[0, 0] = 0.0
        return np.linalg.solve(Phi.T @ Phi + N * lam * D, Phi.T @ y)


    M = 12
    Phi, Phi_test = poly_design(xc, M), poly_design(xc_test, M)

    def report(label, w, extra=""):
        size = np.linalg.norm(w[1:])                  # length of the weight vector, without the bias
        print(f"{label:16s}  |w| = {size:7.2f}   training {rms(yc, Phi @ w):.3f}   "
              f"test {rms(yc_test, Phi_test @ w):.3f}{extra}")


    w0 = fit_least_squares(Phi, yc)
    report("no penalty", w0)

    best = (np.inf, None)
    for ln_lam in range(-20, 1):
        lam = np.exp(ln_lam)
        cv = k_fold_rms(lambda v: poly_design(v, M), lambda A, b: fit_ridge(A, b, lam), xc, yc)
        best = min(best, (cv, ln_lam))
        if ln_lam in (-18, -10, -2):
            report(f"ln lambda = {ln_lam}", fit_ridge(Phi, yc, lam), f"   cross-validation {cv:.3f}")
    print("chosen by cross-validation: ln lambda =", best[1])
    ```

    ```text
    no penalty        |w| =  787.62   training 0.161   test 0.287
    ln lambda = -18   |w| =  142.07   training 0.164   test 0.261   cross-validation 0.274
    ln lambda = -10   |w| =   12.14   training 0.178   test 0.257   cross-validation 0.232
    ln lambda = -2    |w| =    0.81   training 0.634   test 0.618   cross-validation 0.660
    chosen by cross-validation: ln lambda = -10
    ```

    <figure markdown="span">
      ![The degree-12 polynomial fitted without and with a ridge penalty, and the training, cross-validation and test errors against the logarithm of the penalty](img/ml-linreg-ex-ridge.png){ loading=lazy }
      <figcaption>Left: the degree-12 polynomial without a penalty (dashed) and with the penalty that cross-validation chose (red). In the middle of the range the two agree. At the ends the unpenalised curve runs away and the penalised one stays with the grey curve that generated the data. Right: the three errors against ln λ, with a grey line at the chosen value.</figcaption>
    </figure>

    | | Length of $\mathbf{w}$ | Training error | Test error |
    |---|---|---|---|
    | Without a penalty | 787.6 | 0.161 | 0.287 |
    | With the chosen penalty, $\ln\lambda = -10$ | 12.1 | 0.178 | 0.257 |

    **The weights changed most.** A penalty of $\lambda = e^{-10} \approx 0.00005$ makes the weight vector 65 times shorter. The unpenalised fit uses large weights of opposite sign that cancel almost exactly inside the data and stop cancelling at the edges, which is the wild behaviour at the ends of the left panel.

    **The training error went up, and that is the point.** It rises from 0.161 to 0.178, because the fit no longer follows the noise as closely. The test error falls from 0.287 to 0.257, the same as the degree-5 polynomial of exercise 6. The model has thirteen weights and behaves like one with six.

    **Too much penalty underfits.** At $\ln\lambda = -2$ the curve has been flattened and all three errors are above 0.6. The penalty moves the model continuously from overfitting to underfitting, and cross-validation finds the place in between. The gain is modest on these data. It becomes large when the model has many more parameters than the data can support, as in exercise 11.

    ```python
    from sklearn.linear_model import Lasso, Ridge

    lam = np.exp(-10)
    sk = Ridge(alpha=len(yc) * lam).fit(Phi[:, 1:], yc)   # scikit-learn's alpha is N * lambda
    print(np.abs(sk.coef_ - fit_ridge(Phi, yc, lam)[1:]).max())

    for lam in (1e-4, 1e-3, 1e-2):
        lasso = Lasso(alpha=lam, max_iter=500000, tol=1e-10).fit(Phi[:, 1:], yc)
        kept = np.flatnonzero(lasso.coef_) + 1
        train = rms(yc, lasso.predict(Phi[:, 1:]))
        test = rms(yc_test, lasso.predict(Phi_test[:, 1:]))
        print(f"lambda = {lam:g}: powers kept {kept}, training {train:.3f}, test {test:.3f}")
    ```

    ```text
    6.754152792609602e-12
    lambda = 0.0001: powers kept [ 1  2  3  4  8 11], training 0.173, test 0.252
    lambda = 0.001: powers kept [ 2  3  4 11 12], training 0.193, test 0.247
    lambda = 0.01: powers kept [1 2 3 6], training 0.336, test 0.326
    ```

    **scikit-learn's `alpha` is $N\lambda$ for ridge.** Its `Ridge` minimises a sum of squares, not a mean, so the penalty has to be multiplied by the number of examples. With that, the two solutions agree to eleven decimal places. Its `Lasso` uses the mean, like part 2, so there `alpha` is plain $\lambda$. A value copied from one to the other means something different.

    **The lasso removes weights.** With $\lambda = 0.001$ it keeps five of the twelve powers and sets the other seven to exactly zero, and its test error, 0.247, is the best in this exercise. Ridge never sets a weight to zero. Which powers the lasso keeps changes from one $\lambda$ to the next, because the powers of $u$ are strongly correlated with each other and the lasso picks among correlated features more or less arbitrarily, as part 2 [warns](ml-notes-02-linear-regression.md#lasso).

## Exercise 8: real data, and a look at them before any model

Synthetic data have a truth to compare with. Real data do not, and the test set is all there is. The diabetes data set comes from a study of 442 patients. For each there are ten measurements taken at the start, and one number recorded a year later that measures how far the disease has progressed.

With synthetic data we knew what was in them, because we made them. With real data that knowledge has to be worked for, and the work comes before any model. Step 1 of the recipe says that the features "have to be found, by exploring the data". The usual name for this is exploratory data analysis. Its aim is to know three things before fitting: what the target looks like, which features are related to it, and which features are related to each other.

**Task.**

1. Load the data as a pandas data frame, with `load_diabetes(scaled=False, as_frame=True).frame`. Print its first rows with `head()` and its summary statistics with `describe()`. How many patients and features are there? Are any values missing or duplicated? What range does each feature cover, and how many distinct values does it take?
2. Split the data into 80% for training and 20% for testing, with `train_test_split(..., test_size=0.2, random_state=0)`. Do it now, and explore only the training patients from here on. Why?
3. Describe the target: its range, mean, median and skewness. Draw its histogram.
4. Compute the correlation of every feature with the target. Which features are most strongly related to it? Draw a scatter plot of the target against the strongest one.
5. Fit a line to that one feature alone. Compare its $R^2$ with the square of the correlation.
6. Compute the correlations of the features with each other. Which pairs are strongly related?
7. Before the next exercise, write down what you expect: which features will get large weights, which weights will be hard to pin down, and what $R^2$ is within reach.

??? success "Solution"

    A table is easiest to look at as a pandas data frame, one row per patient and one column per measurement.

    ```python
    import pandas as pd
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    pd.set_option("display.width", 100, "display.max_columns", None)   # show every column

    # Ten features and the target, in their original units.
    frame = load_diabetes(scaled=False, as_frame=True).frame
    print(frame.shape)
    print(frame.head())
    ```

    ```text
    (442, 11)
        age  sex   bmi     bp     s1     s2    s3   s4      s5    s6  target
    0  59.0  2.0  32.1  101.0  157.0   93.2  38.0  4.0  4.8598  87.0   151.0
    1  48.0  1.0  21.6   87.0  183.0  103.2  70.0  3.0  3.8918  69.0    75.0
    2  72.0  2.0  30.5   93.0  156.0   93.6  41.0  4.0  4.6728  85.0   141.0
    3  24.0  1.0  25.3   84.0  198.0  131.4  40.0  5.0  4.8903  89.0   206.0
    4  50.0  1.0  23.0  101.0  192.0  125.4  52.0  4.0  4.2905  80.0   135.0
    ```

    **`head` shows the first rows as they are.** There are 442 rows and 11 columns: ten features and, last, the target. The features are age, sex, body mass index (`bmi`), blood pressure (`bp`) and six measurements from a blood sample, `s1` to `s6`. Five rows are enough to see what kind of numbers each column holds, and to catch the obvious accidents: a column of text where numbers were expected, a date read as a number, a header that ended up in the data.

    ```python
    print(frame.describe().round(1))
    ```

    ```text
             age    sex    bmi     bp     s1     s2     s3     s4     s5     s6  target
    count  442.0  442.0  442.0  442.0  442.0  442.0  442.0  442.0  442.0  442.0   442.0
    mean    48.5    1.5   26.4   94.6  189.1  115.4   49.8    4.1    4.6   91.3   152.1
    std     13.1    0.5    4.4   13.8   34.6   30.4   12.9    1.3    0.5   11.5    77.1
    min     19.0    1.0   18.0   62.0   97.0   41.6   22.0    2.0    3.3   58.0    25.0
    25%     38.2    1.0   23.2   84.0  164.2   96.0   40.2    3.0    4.3   83.2    87.0
    50%     50.0    1.0   25.7   93.0  186.0  113.0   48.0    4.0    4.6   91.0   140.5
    75%     59.0    2.0   29.3  105.0  209.8  134.5   57.8    5.0    5.0   98.0   211.5
    max     79.0    2.0   42.2  133.0  301.0  242.4   99.0    9.1    6.1  124.0   346.0
    ```

    **`describe` summarises every column in eight numbers.** They are the count, the mean, the standard deviation, the smallest value, the three quartiles and the largest value. Each row of the summary answers a question.

    - **`count`** is 442 in every column, so no value is missing.
    - **`mean` and `std`** show that the features are on very different scales. `s5` has a standard deviation of 0.5 and `s1` one of 34.6. Exercise 5 showed what that does to gradient descent, and it matters for the penalties too, because a penalty treats all weights alike.
    - **`min` and `max`** are the check for impossible values. Ages run from 19 to 79 and body mass index from 18 to 42.2, which are all plausible for adult patients.
    - **The quartiles** show the shape of each column. For the target, the median (the `50%` row) is 140.5 and the mean is 152.1. A mean above the median points to a tail towards high values.

    ```python
    missing, duplicated = int(frame.isna().sum().sum()), int(frame.duplicated().sum())
    print("missing:", missing, "  duplicated rows:", duplicated)
    print(frame.nunique().to_frame("distinct values").T)
    ```

    ```text
    missing: 0   duplicated rows: 0
                     age  sex  bmi   bp   s1   s2  s3  s4   s5  s6  target
    distinct values   58    2  163  100  141  302  63  66  184  56     214
    ```

    **The data are clean.** No value is missing and no row appears twice. That is a luxury of a data set prepared for teaching. With data of your own, this first look is where the missing values, the duplicated rows, the impossible ages and the columns in the wrong units turn up, and dealing with them usually takes longer than the modelling.

    **Sex is a category, not a quantity.** It takes only two values, 1 and 2. It is a label that happens to be written as a number. With two categories a single column is still fine for a linear model. A category with three or more values would need one column for each. All the other columns take dozens of different values and are quantities.

    These three looks are at the whole table, and they are only for finding problems with the data. Everything from here on could influence a modelling decision, so it comes after the split.

    ```python
    names = list(frame.columns[:-1])
    Xd, yd = frame[names].to_numpy(), frame["target"].to_numpy()

    X_tr, X_te, y_tr, y_te = train_test_split(Xd, yd, test_size=0.2, random_state=0)
    n_tr = len(y_tr)
    print(n_tr, len(y_te))

    skew = np.mean((y_tr - y_tr.mean()) ** 3) / y_tr.std() ** 3
    print(y_tr.min(), y_tr.max(), y_tr.mean().round(1), np.median(y_tr))
    print(y_tr.std().round(1), skew.round(2))
    ```

    ```text
    353 89
    25.0 346.0 151.6 139.0
    78.3 0.44
    ```

    **Split first, then explore.** Everything decided after looking at the data is part of the training: which features to keep, whether to transform the target, which model to try. If the test patients are in the picture when those decisions are made, they have influenced the model, and the test error is no longer an honest estimate. So the 89 test patients are put aside now and are not looked at again until a model is finished.

    **The target is spread widely and leans to the low side.** It runs from 25 to 346, with a mean of 151.6 and a median of 139. The mean lies above the median and the skewness is $+0.44$: there are more patients with a low value and a thinner tail of high ones, as the histogram below shows. The asymmetry is mild. Had it been strong, with a few values ten times larger than the rest, the squared error would be dominated by those few patients, and modelling the logarithm of the target would be worth trying.

    ```python
    # An 11 x 11 matrix of correlations: the ten features, then the target.
    C = np.corrcoef(np.column_stack([X_tr, y_tr]), rowvar=False)
    with_target = C[:-1, -1]
    for i in np.argsort(-np.abs(with_target)):
        print(f"{names[i]:4s} {with_target[i]:+.2f}")

    bmi = X_tr[:, 2]
    slope_bmi = np.sum((bmi - bmi.mean()) * (y_tr - y_tr.mean())) / np.sum((bmi - bmi.mean()) ** 2)
    line_bmi = y_tr.mean() + slope_bmi * (bmi - bmi.mean())
    r2_bmi = measures(y_tr, line_bmi)["R^2"]
    print(slope_bmi.round(2), round(r2_bmi, 3), (with_target[2] ** 2).round(3))
    ```

    ```text
    bmi  +0.61
    s5   +0.59
    s4   +0.45
    bp   +0.44
    s3   -0.43
    s6   +0.38
    s1   +0.21
    age  +0.19
    s2   +0.16
    sex  +0.04
    10.58 0.376 0.376
    ```

    The two plots that the task asks for take a few lines of Matplotlib:

    ```python
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].hist(y_tr, bins=np.arange(20, 361, 20))
    axes[0].axvline(y_tr.mean(), color="black")                 # the mean
    axes[0].axvline(np.median(y_tr), color="black", ls="--")     # the median
    axes[0].set_xlabel("target")
    axes[0].set_ylabel("number of patients")
    order = np.argsort(bmi)
    axes[1].scatter(bmi, y_tr, s=10)
    axes[1].plot(bmi[order], line_bmi[order], color="black")
    axes[1].set_xlabel("bmi")
    axes[1].set_ylabel("target")
    plt.show()
    ```

    The figure below shows the same two plots, drawn with more care, together with the two that the next steps produce.

    <figure markdown="span">
      ![Four panels: a histogram of the target with its mean and median, a scatter plot of the target against body mass index with a fitted line, a bar chart of the correlation of each feature with the target, and a matrix of the correlations between the features](img/ml-linreg-ex-explore.png){ loading=lazy }
      <figcaption>The 353 training patients before any model. Top left: the target, with more patients at low values than at high ones. Top right: the target against body mass index, the feature most strongly related to it, with the least-squares line. Bottom left: the correlation of each feature with the target. Bottom right: the correlations of the features with each other, red for positive and blue for negative. The dark squares off the diagonal are the pairs that carry almost the same information.</figcaption>
    </figure>

    **Two features stand out, and four more follow.** Body mass index and `s5` have correlations of 0.61 and 0.59 with the target. Then come `s4`, blood pressure, `s3` (negative) and `s6`, between 0.38 and 0.45 in size. Age, `s1` and `s2` are weak, and sex is at 0.04.

    **One feature already explains a good part.** A line on body mass index alone has a slope of 10.6 units of the target per unit of body mass index, and an $R^2$ of 0.376 on the training set. That is exactly the squared correlation, $0.61^2$, and it is no coincidence: for a line with one feature, $R^2$ is the square of the correlation coefficient. It also sets expectations. If the best single feature gives 0.38, ten features that overlap with each other will not give 0.9.

    The scatter plot says the same thing in another way. The cloud rises with body mass index, and it is wide: at any one value, patients differ by 150 units or more. No line through that cloud can predict an individual patient closely.

    ```python
    pairs = [(abs(C[i, j]), names[i], names[j], C[i, j]) for i in range(10) for j in range(i + 1, 10)]
    for _, a, b, c in sorted(pairs, reverse=True)[:5]:
        print(f"{a:3s} and {b:3s} {c:+.2f}")

    vif = np.diag(np.linalg.inv(C[:-1, :-1]))        # variance inflation factors
    print(" ".join(f"{n} {v:.1f}" for n, v in zip(names, vif)))

    plt.imshow(C[:-1, :-1], cmap="coolwarm", vmin=-1, vmax=1)   # the matrix as a picture
    plt.xticks(range(10), names)
    plt.yticks(range(10), names)
    plt.colorbar(label="correlation")
    plt.show()
    ```

    ```text
    s1  and s2  +0.89
    s3  and s4  -0.75
    s2  and s4  +0.66
    s4  and s5  +0.63
    s1  and s4  +0.56
    age 1.3 sex 1.2 bmi 1.5 bp 1.5 s1 53.4 s2 34.7 s3 15.2 s4 9.5 s5 10.1 s6 1.5
    ```

    **The blood measurements overlap heavily.** `s1` and `s2` have a correlation of 0.89, and `s3` and `s4` one of $-0.75$. Six of the 45 pairs are above 0.5 in size, and every one of them is among `s1` to `s5`. Age, sex, body mass index, blood pressure and `s6` are less entangled: none of their correlations with another feature reaches 0.5.

    The last line of the output puts a number on what this does to a linear model. The variance inflation factor of a feature says how many times larger the variance of its weight is than it would be if the feature were unrelated to the others. It is 53 for `s1` and 35 for `s2`, and at most 1.5 for age, sex, body mass index, blood pressure and `s6`.

    **What to expect from the model.** Three predictions follow, and the next exercise checks them.

    - Body mass index and blood pressure will get clear, stable weights. They are related to the target and are not tied closely to any other feature.
    - The weights of `s1` to `s5` will be hard to pin down, and different methods will distribute them differently. The data can say what these five measurements predict together. They cannot say how to divide the credit.
    - $R^2$ will end up well below 1, and somewhere above the 0.38 of the best single feature.

    **What exploration cannot tell.** A correlation looks at one feature at a time, and only at straight-line relations. A feature that looks useless alone can matter once the others are accounted for, and a strong relation that is curved can have a correlation near zero. Sex, at 0.04, is the case to watch in the next exercise. Exploration suggests. The model, checked on data it has not seen, decides.

## Exercise 9: three models for the diabetes data

Now the modelling, on the same split.

**Task.**

1. Standardise the features. Which patients may the mean and the standard deviation be computed from?
2. Fit three models: least squares, ridge with $\lambda$ chosen by `RidgeCV`, and the lasso with $\lambda$ chosen by `LassoCV`.
3. Score all three on the test set with the six measures. Add a fourth "model" that ignores the features and always predicts the mean of the training targets.
4. Read the weights. Which features matter most? Where do the three models disagree? Compare with what you expected at the end of exercise 8.
5. Draw the regularisation path of the lasso: every weight as a function of $\lambda$, with $\lambda$ on a logarithmic axis. In which order do the features enter the model as $\lambda$ gets smaller? Where on the path is the $\lambda$ that cross-validation chose?

??? success "Solution"

    ```python
    mean, std = X_tr.mean(axis=0), X_tr.std(axis=0)    # from the training patients only
    Z_tr, Z_te = (X_tr - mean) / std, (X_te - mean) / std

    from sklearn.linear_model import LassoCV, RidgeCV

    grid = np.logspace(-3, 3, 61)
    models = {
        "least squares": LinearRegression().fit(Z_tr, y_tr),
        "ridge": RidgeCV(alphas=grid * n_tr).fit(Z_tr, y_tr),      # alpha = N * lambda
        "lasso": LassoCV(cv=5, random_state=0).fit(Z_tr, y_tr),
    }
    print(f"lambda: ridge {models['ridge'].alpha_ / n_tr:.4f}  lasso {models['lasso'].alpha_:.3f}")

    print(" " * 16 + "".join(f"{k:>12s}" for k in measures(y, y)))
    show("mean only", measures(y_te, np.full_like(y_te, y_tr.mean())))
    for name, model in models.items():
        show(name, measures(y_te, model.predict(Z_te)))
    r2_train = [measures(y_tr, m.predict(Z_tr))["R^2"] for m in models.values()]
    print("R^2 on the training set:", " ".join(f"{v:.3f}" for v in r2_train))
    ```

    ```text
    lambda: ridge 0.0631  lasso 0.417
                           sum r     sum |r|     sum r^2         MAE         MRE         R^2
    mean only            233.045    5271.244  456995.732      59.227       0.520      -0.001
    least squares       -178.817    4109.449  304759.081      46.174       0.380       0.332
    ridge                -99.222    4088.766  303184.881      45.941       0.378       0.336
    lasso               -126.234    4108.084  305762.551      46.158       0.380       0.330
    R^2 on the training set: 0.554 0.551 0.552
    ```

    **The mean and the standard deviation come from the training patients only.** The test patients stand in for patients who have not arrived yet. If their values helped to set the scaling, information from the future would have leaked into the model. The leak would be tiny here. The habit is what counts, because in other problems it is not tiny.

    **The baseline gives the numbers a meaning.** Predicting the training mean for everyone has an $R^2$ of zero on the test set, which is what $R^2$ is built to give for it, and is wrong by 59 units on average. The linear models are wrong by 46. So ten measurements bring the average error down by a fifth and explain a third of the variance. That is a real gain and a modest one: most of what will happen to a patient in a year is not in these ten numbers.

    **Each measure says something different about the same predictions.** The MAE of 46 is in the units of the target, on a scale from 25 to 346. The MRE of 0.38 says that a typical prediction is off by 38% of the true value, which sounds worse and is the same fact. The relative errors are largest for the patients with the lowest targets. The sum of the residuals, $-179$ over 89 patients, says the predictions are 2 units too high on average, which is nothing against a typical error of 46.

    **Training flatters.** $R^2$ is 0.55 on the training set and 0.33 on the test set. The gap is a reminder of which of the two to report.

    **The penalties change almost nothing in the predictions.** All three models have a test $R^2$ within 0.006 of each other. There are 353 patients for ten weights, and with that much data per parameter there is little overfitting for a penalty to remove. This is a result worth remembering: regularisation is not always needed. Exercise 11 makes it needed.

    ```python
    print(" " * 14 + "".join(f"{n:>7s}" for n in names))
    for name, model in models.items():
        print(f"{name:14s}" + "".join(f"{c:7.1f}" for c in model.coef_))
    ```

    ```text
                      age    sex    bmi     bp     s1     s2     s3     s4     s5     s6
    least squares    -1.7  -11.6   27.5   14.4  -31.2   15.3    1.2    8.2   35.8    2.1
    ridge            -1.2  -10.6   26.5   13.7   -5.6   -4.4   -9.7    5.5   24.1    2.9
    lasso            -0.9  -10.7   27.7   13.5  -10.5   -0.0   -8.5    3.7   28.1    1.8
    ```

    <figure markdown="span">
      ![The weights of the ten standardised features for least squares, ridge and the lasso as grouped bars, and the predicted against the measured progression for the 89 test patients](img/ml-linreg-ex-diabetes.png){ loading=lazy }
      <figcaption>Left: the weights of the three models. They agree on body mass index and blood pressure, and disagree on the blood measurements s1 to s5. Right: the predictions of the lasso for the 89 test patients against what was measured. A perfect model would put every point on the grey line. The cloud follows the line, and it is wide.</figcaption>
    </figure>

    **The weights can be compared because the features were standardised.** Each weight is the change in the prediction for one standard deviation of its feature. Body mass index (`bmi`, about 27), the blood measurement `s5` and blood pressure (`bp`, about 14) carry most of the prediction in all three models. Age carries almost none.

    **The exploration of exercise 8 predicted the pattern.** The three models agree closely on body mass index and blood pressure, the two features that are related to the target and not tied closely to any other feature. They disagree on `s1` to `s5`, the group that overlaps.

    **The clearest disagreement is on `s1` and `s2`.** Least squares gives them $-31$ and $+15$. Ridge gives $-6$ and $-4$. The lasso gives $-10$ and exactly zero. These two measurements have a correlation of 0.89, so they carry nearly the same information, and the data cannot say how to divide the credit between them. Least squares settles on a large negative weight and a large positive one that mostly cancel. Ridge prefers small weights and shares the effect. The lasso drops one of the pair. The predictions hardly differ, and the stories do. This is the main caution about reading weights as explanations: when features are correlated, the weights are not determined by the data, even when the predictions are.

    **Sex is the surprise.** Its correlation with the target was 0.04, the weakest of all, and its weight is about $-11$ in every model, larger than that of age, `s4` or `s6`. Taken alone it says almost nothing. Once body mass index and the blood measurements are in the model, it does. This is what a correlation with the target, one feature at a time, cannot see.

    **The regularisation path.** One value of $\lambda$ gives one set of weights. The picture that is drawn most often for the lasso shows all values at once: every weight as a curve over $\lambda$. scikit-learn computes the whole path in one call.

    ```python
    from sklearn.linear_model import lasso_path

    lams, paths, _ = lasso_path(Z_tr, y_tr - y_tr.mean(), alphas=np.logspace(2, -2, 200))

    enters = {name: lams[np.flatnonzero(w)[0]] for name, w in zip(names, paths)}
    for name, lam in sorted(enters.items(), key=lambda item: -item[1]):
        print(f"{name:4s} enters at lambda = {lam:5.2f}")

    plt.semilogx(lams, paths.T)
    plt.axvline(models["lasso"].alpha_, color="black", ls="--")   # the lambda of cross-validation
    plt.xlabel("lambda")
    plt.ylabel("weight")
    plt.legend(names, ncol=2)
    plt.show()
    ```

    ```text
    bmi  enters at lambda = 45.53
    s5   enters at lambda = 43.47
    bp   enters at lambda = 18.04
    s3   enters at lambda = 17.23
    sex  enters at lambda =  6.52
    s2   enters at lambda =  4.71
    s1   enters at lambda =  2.58
    s6   enters at lambda =  2.35
    age  enters at lambda =  1.07
    s4   enters at lambda =  0.89
    ```

    <figure markdown="span">
      ![The weights of the ten features as curves against the regularisation parameter on a logarithmic axis, for the lasso and for ridge, with a vertical line at the value chosen by cross-validation](img/ml-linreg-ex-path.png){ loading=lazy }
      <figcaption>The regularisation paths on the diabetes data. Left, the lasso: read from right to left, the weights leave zero one after the other. Right, ridge: all ten weights shrink together and none reaches zero. In red the three features that every model agrees on, in blue the correlated pair s1 and s2. The dashed line is the λ that cross-validation chose.</figcaption>
    </figure>

    **Read the lasso path from right to left.** Above $\lambda = 48$ every weight is zero and the model predicts the mean for everyone. As the penalty is relaxed, the features enter one at a time: body mass index first, `s5` right after it, then blood pressure and `s3`, then sex, and the rest below $\lambda = 5$.

    **The order of entry is a ranking, and it is not the ranking of exercise 8.** Body mass index and `s5` come first in both. But `s4`, which had the third largest correlation with the target, is the last of all ten to enter. By then `s3` and `s5` are in the model, `s4` is strongly correlated with both, and it has little left to add. The correlation asked "is this feature related to the target?". The path asks "is it still useful, given the features already in?".

    **A weight can come and go.** `s2` enters at $\lambda = 4.7$ with a negative weight, is pushed back to exactly zero once `s1` has entered, and reappears with a positive weight at the left edge. That is the correlated pair of exercise 8 seen along the whole path. Body mass index and blood pressure, in contrast, run almost flat over two orders of magnitude of $\lambda$: their weights hardly depend on the penalty.

    **Cross-validation chose a point far to the left.** At $\lambda = 0.417$ nine of the ten weights are in the model, and body mass index and blood pressure are at their least-squares values. That is the picture behind the earlier result that the penalty changes almost nothing here. How that value was found, and how much it can be trusted, is worked out for exactly this example in the post on [cross-validation](cross-validation.md#the-example-the-lasso-on-the-diabetes-data). In short: the error is nearly the same for every $\lambda$ between 0.05 and 2.5, so the dashed line marks the lowest point of a flat valley and not a sharp optimum.

    **Ridge looks different, as part 2 said it would.** In the right panel no curve hits zero at a definite place. All ten weights fade together, and at $\lambda = 1000$ the smallest is still 0.003 in size and not zero. Ridge shrinks. The lasso selects.

## Exercise 10: one model for everyone, or one for each group?

This exercise is less about fitting and more about asking the data a question. The sex column divides the patients into two groups. The general model of exercise 9 gives that column one weight, about $-11$. One weight lets the two groups differ by a constant and by nothing else: every other weight is forced to be the same for both. Is it?

A note on the labels first. The column holds the codes 1 and 2, and the documentation of the data set does not say which code stands for which sex. So the groups are called "sex = 1" and "sex = 2" here, and no result below should be read as a statement about men or about women.

**Task.**

1. Divide the training patients by the sex code. How many are in each group? Do the groups differ in the target, in age, in body mass index?
2. Fit three least-squares models on the standardised features. The first is the general model: all training patients and all ten features. The other two are one per group, on the nine remaining features. Use the same standardisation for all three, so that the weights can be compared.
3. Compare the weights of the two group models, feature by feature. Compute the standard error of every weight. For which features are the two groups more than two standard errors apart?
4. Two models always fit the training data at least as well as one. Why? Is the improvement here more than chance would give? Answer in two ways: with an F test, and by dividing the patients into two groups at random many times.
5. On the test set, predict every patient once with the general model and once with the model of their own group. Compare with the six measures.
6. What would you conclude? And what would you want to check before telling anyone?

??? success "Solution"

    ```python
    rest = [i for i, name in enumerate(names) if name != "sex"]   # the nine other features
    g_tr, g_te = X_tr[:, 1], X_te[:, 1]                           # the sex column: 1 or 2

    for code in (1, 2):
        tr = g_tr == code
        age, bmi_mean = X_tr[tr, 0].mean(), X_tr[tr, 2].mean()
        print(f"sex = {code}: {tr.sum()} training and {(g_te == code).sum()} test patients,"
              f" mean target {y_tr[tr].mean():.1f}, age {age:.1f}, bmi {bmi_mean:.1f}")
    ```

    ```text
    sex = 1: 181 training and 54 test patients, mean target 148.6, age 46.4, bmi 25.9
    sex = 2: 172 training and 35 test patients, mean target 154.8, age 51.2, bmi 26.8
    ```

    **The groups are of similar size and have a similar target.** There are 181 and 172 training patients. Their mean targets are 149 and 155, six units apart on a scale where the standard deviation is 78. The second group is five years older on average and has a slightly higher body mass index. So the groups differ somewhat in their features and hardly in the target.

    ```python
    def ols(Z, y):
        """Least squares with a bias: weights, their standard errors, sum of squared residuals."""
        A = np.column_stack([np.ones(len(y)), Z])
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        rss = np.sum((y - A @ w) ** 2)
        se = np.sqrt(rss / (len(y) - A.shape[1]) * np.diag(np.linalg.inv(A.T @ A)))
        return w, se, rss


    w_all, _, rss_all = ols(Z_tr, y_tr)        # the general model: sex is one of its ten features
    group = {code: ols(Z_tr[g_tr == code][:, rest], y_tr[g_tr == code]) for code in (1, 2)}

    print("        sex = 1        sex = 2     apart by")
    for k, i in enumerate(rest, start=1):
        (w1, se1, _), (w2, se2, _) = group[1], group[2]
        apart = (w1[k] - w2[k]) / np.sqrt(se1[k] ** 2 + se2[k] ** 2)
        first, second = f"{w1[k]:6.1f} ± {se1[k]:4.1f}", f"{w2[k]:6.1f} ± {se2[k]:4.1f}"
        print(f"{names[i]:4s} {first}  {second}    {apart:+5.1f} se")
    ```

    ```text
            sex = 1        sex = 2     apart by
    age    -8.7 ±  4.7     8.2 ±  4.3     -2.6 se
    bmi    21.5 ±  4.7    34.5 ±  5.3     -1.9 se
    bp     14.7 ±  4.7    15.4 ±  5.2     -0.1 se
    s1    -62.4 ± 31.4   -22.6 ± 27.3     -1.0 se
    s2     41.7 ± 25.6     5.5 ± 21.5     +1.1 se
    s3      8.5 ± 15.5     8.6 ± 16.4     -0.0 se
    s4     11.8 ± 13.5    12.6 ± 12.1     -0.0 se
    s5     48.0 ± 13.5    30.6 ± 11.9     +1.0 se
    s6     -0.8 ±  4.9     4.7 ±  4.8     -0.8 se
    ```

    <figure markdown="span">
      ![The weights of the nine features in the two group models with error bars, and the target against body mass index with one fitted line for each group](img/ml-linreg-ex-groups.png){ loading=lazy }
      <figcaption>Left: the weights of the two group models, with one standard error to each side. Blue circles are the patients with sex = 1, red squares those with sex = 2. Most pairs overlap. Age does not: its weight is negative in one group and positive in the other. Right: the target against body mass index, with the least-squares line of each group. The line of the second group, dashed, is steeper.</figcaption>
    </figure>

    **Seven of the nine weights agree.** For blood pressure, `s3` and `s4` the two groups give nearly the same number, and for `s6` both weights are close to zero. For `s1`, `s2` and `s5` the numbers look different, 40 units apart for `s1`, but their standard errors are large, up to 31, so each gap is about one standard error and means nothing. This is the collinearity of exercise 8 again, now with half the patients in each model, which makes it worse.

    **Age is the feature that stands out.** Its weight is $-8.7$ in the first group and $+8.2$ in the second, 2.6 standard errors apart. With the other measurements held fixed, older patients of the first group tend to have a lower value of the target, and older patients of the second group a higher one. The general model of exercise 9 gave age a weight of $-1.7$, and its solution said that age "carries almost none" of the prediction. That was the average of two effects of opposite sign. A single model for everyone can hide a pattern of this kind completely.

    **Body mass index comes second.** Its weight is 21.5 in the first group and 34.5 in the second, 1.9 standard errors apart. The right panel of the figure shows it for body mass index alone: the line of the second group is steeper.

    ```python
    from scipy import stats

    rss_split = group[1][2] + group[2][2]
    n, extra = len(y_tr), 9                    # the two models have nine weights more than the one
    tss = np.sum((y_tr - y_tr.mean()) ** 2)
    r2_one, r2_two = 1 - rss_all / tss, 1 - rss_split / tss
    print(f"R^2 on the training set: one model {r2_one:.3f}, two models {r2_two:.3f}")

    F = ((rss_all - rss_split) / extra) / (rss_split / (n - 20))
    print(f"F = {F:.2f}, p = {stats.f.sf(F, extra, n - 20):.3f}")

    rss_nine = ols(Z_tr[:, rest], y_tr)[2]     # one model that never sees the sex column
    gain = rss_nine - rss_split
    rng = np.random.default_rng(0)
    random_gains = []
    for _ in range(2000):
        fake = rng.permutation(g_tr)           # groups of the same sizes, assigned at random
        parts = [ols(Z_tr[fake == c][:, rest], y_tr[fake == c])[2] for c in (1, 2)]
        random_gains.append(rss_nine - sum(parts))
    random_gains = np.array(random_gains)
    middle, high = np.median(random_gains), np.percentile(random_gains, 95)
    print(f"gain by sex {gain:.0f}; random groups: median {middle:.0f}, 95% below {high:.0f};"
          f" as good as sex: {np.mean(random_gains >= gain):.4f}")
    ```

    ```text
    R^2 on the training set: one model 0.554, two models 0.580
    F = 2.25, p = 0.019
    gain by sex 93316; random groups: median 26820, 95% below 49840; as good as sex: 0.0005
    ```

    **Two models must fit the training data at least as well as one.** The general model is a special case of the pair: it is what the two models become when they are forced to share nine weights and differ only in their bias. Lifting that restriction can only lower the training error. $R^2$ rises from 0.554 to 0.580, at the price of 20 parameters where there were 11. So the rise proves nothing by itself. The question is whether it is larger than nine extra parameters would produce on any data.

    **The F test says it is.** It compares the drop in the sum of squares per extra parameter with the noise that is left. The result is $F = 2.25$ and $p = 0.019$: if the two groups really shared their nine weights, an improvement this large would turn up in about 2 data sets out of 100.

    **Random groups say the same, without a formula.** Take one model on the nine features, which knows nothing about the sex column, and split it in two. When the patients are divided at random into groups of 181 and 172, the sum of squares on the training set still drops, by 26,820 in the median: ten extra parameters always find some noise to fit. In 95% of the random divisions the drop is below 49,840. Dividing by the sex code gives a drop of 93,316. One random division in 2,000 did as well. This comparison includes the constant shift between the groups, which the F test had already handed to the general model.

    ```python
    pred_all = w_all[0] + Z_te @ w_all[1:]
    pred_split = np.empty_like(y_te)
    for code in (1, 2):
        te = g_te == code
        pred_split[te] = group[code][0][0] + Z_te[te][:, rest] @ group[code][0][1:]

    print(" " * 16 + "".join(f"{k:>12s}" for k in measures(y, y)))
    show("one model", measures(y_te, pred_all))
    show("two models", measures(y_te, pred_split))
    for code in (1, 2):
        te = g_te == code
        one, own = np.abs(y_te[te] - pred_all[te]).mean(), np.abs(y_te[te] - pred_split[te]).mean()
        print(f"sex = {code}: MAE {one:.1f} with the general model, {own:.1f} with their own")
    ```

    ```text
                           sum r     sum |r|     sum r^2         MAE         MRE         R^2
    one model           -178.817    4109.449  304759.081      46.174       0.380       0.332
    two models             8.933    4063.701  299427.051      45.660       0.382       0.344
    sex = 1: MAE 50.4 with the general model, 50.5 with their own
    sex = 2: MAE 39.6 with the general model, 38.1 with their own
    ```

    **On new patients the gain is small.** $R^2$ on the test set goes from 0.332 to 0.344 and the mean absolute error from 46.2 to 45.7, while the mean relative error does not improve at all. The patients of the second group are predicted a little better by their own model, 38.1 against 39.6. For the first group nothing changes. With 54 and 35 test patients, differences of this size cannot be told from luck.

    **What to conclude.** There is evidence that the two groups are not described by the same weights, and it comes mostly from age and, less clearly, from body mass index. The evidence is moderate, and it does not make the predictions noticeably better. That is a common outcome, and it is worth noticing that the two questions are different: "do the groups differ?" is a question about the weights, and "does knowing the group help to predict?" is a question about the test error.

    **What to check before telling anyone.**

    - **Nine weights were compared, and the largest gap was reported.** Among nine comparisons, a gap of 2.6 standard errors somewhere happens by chance in about 8 data sets out of 100. That is far less striking than the same gap in a single comparison planned in advance.
    - **It is one split and one data set.** The pattern in age should be looked for in the test patients, in other random splits, and best of all in other data.
    - **Each model has half the patients.** The standard errors are larger than in the general model, which is why differences of 40 between weights can mean nothing.
    - **A difference between groups is not an explanation.** The second group is older and heavier on average. The model says how the predictions differ, not why.

    **The same thing in the language of features.** Fitting one model per group is the same as fitting one model in which every feature also appears multiplied by the group. Such products are called interaction terms. That suggests a middle road: keep the general model and add only the interactions that seem to matter, here the product of sex and age, with a penalty to keep them honest. Exercise 11 does this wholesale, with the products of all pairs of features.

    **Your own questions.** Nothing here is special to sex. The patients can be divided by age (above and below the median), by body mass index (above and below 30), or by any other column, and the same five steps can be repeated. Two rules keep this honest. Decide the question before looking at the answer. And remember that every extra division tried makes it more likely that one of them looks interesting by chance alone.

## Exercise 11: make the model too flexible, then rein it in

In exercise 9 the penalties had nothing to do. Give them something. A hyperplane in the ten features cannot express that the effect of one measurement depends on another. Adding the square of every feature and the product of every pair can. That is $10 + 10 + 45 = 65$ features for the same 353 patients.

**Task.**

1. Build the 65 features with `PolynomialFeatures(degree=2, include_bias=False)` and standardise them, again with the statistics of the training set.
2. Fit least squares, ridge and the lasso as before.
3. Compare $R^2$ on the training set and on the test set, the number of weights that are not zero, and the size of the largest weight. Compare each model with its version from exercise 9.

??? success "Solution"

    ```python
    from sklearn.preprocessing import PolynomialFeatures

    expand = PolynomialFeatures(degree=2, include_bias=False).fit(X_tr)
    P_tr, P_te = expand.transform(X_tr), expand.transform(X_te)
    p_mean, p_std = P_tr.mean(axis=0), P_tr.std(axis=0)
    Q_tr, Q_te = (P_tr - p_mean) / p_std, (P_te - p_mean) / p_std
    print(Q_tr.shape)

    big = {
        "least squares": LinearRegression().fit(Q_tr, y_tr),
        "ridge": RidgeCV(alphas=grid * n_tr).fit(Q_tr, y_tr),
        "lasso": LassoCV(cv=5, random_state=0, max_iter=100000).fit(Q_tr, y_tr),
    }
    for name, model in big.items():
        r2_tr = measures(y_tr, model.predict(Q_tr))["R^2"]
        m_te = measures(y_te, model.predict(Q_te))
        kept, largest = np.sum(model.coef_ != 0), np.abs(model.coef_).max()
        print(f"{name:14s} R^2 training {r2_tr:.3f}   R^2 test {m_te['R^2']:.3f}   "
              f"MAE test {m_te['MAE']:.1f}   weights kept {kept:2d}   largest {largest:.1f}")
    ```

    ```text
    (353, 65)
    least squares  R^2 training 0.632   R^2 test 0.291   MAE test 46.4   weights kept 65   largest 3387.8
    ridge          R^2 training 0.559   R^2 test 0.345   MAE test 45.4   weights kept 65   largest 7.7
    lasso          R^2 training 0.591   R^2 test 0.333   MAE test 44.7   weights kept 22   largest 44.9
    ```

    | Test $R^2$ | 10 features | 65 features |
    |---|---|---|
    | Least squares, no penalty | 0.332 | 0.291 |
    | Ridge | 0.336 | 0.345 |
    | Lasso | 0.330 | 0.333 |

    **Without a penalty, more features made the model worse.** On the training set $R^2$ went up, from 0.554 to 0.632, as it always does when features are added. On the test set it went down, from 0.332 to 0.291. The largest weight is 3,388, on features that all have a standard deviation of one, against 36 before. The model is using huge weights that cancel on the training patients and do not cancel on new ones. It is the degree-12 polynomial of exercise 7 again, in 65 dimensions.

    **With a penalty, the same 65 features help a little.** Ridge reaches a test $R^2$ of 0.345, the best number in this post for these data, with no weight larger than 7.7. The lasso reaches 0.333 with 22 of the 65 features and throws the other 43 out.

    **This is the comparison "with and without regularisation" in its real form.** The penalty did not make a good model better by much. What it did was allow a model that is too flexible for the data to be used without harm. On ten features the choice of penalty barely mattered. On 65 it was the difference between the worst model in the table and the best.

    The gain from the extra features is small in the end, 0.345 against 0.336, and one split into training and test sets cannot establish a difference of that size. A fair conclusion is that squares and products add little here, and that the penalties kept them from doing damage.

## Exercise 12: do the residuals look like Gaussian noise?

Part 2 shows that minimising the squared error is [maximum likelihood](ml-notes-02-linear-regression.md#the-probabilistic-view) when the targets are the model plus Gaussian noise of one fixed size. That is an assumption about the data, and it can be checked.

**Task.** For the least-squares model of exercise 9:

1. Estimate the standard deviation $\sigma$ of the noise from the training residuals. What is the maximum likelihood estimate?
2. If the noise is Gaussian, 95% of the residuals lie within $1.96\,\sigma$ of zero. What share of the test residuals does?
3. Compute the skewness of the training residuals, which is zero for a Gaussian.
4. Does the size of the residuals depend on the prediction? Compute the correlation between $|r_n|$ and $\hat y_n$.

??? success "Solution"

    ```python
    ols = models["least squares"]
    r_tr = y_tr - ols.predict(Z_tr)
    r_te = y_te - ols.predict(Z_te)

    sigma = np.sqrt(np.mean(r_tr**2))                       # the maximum likelihood estimate
    print(sigma.round(1))
    print(np.mean(np.abs(r_te) < 1.96 * sigma).round(3))     # 0.95 expected for Gaussian noise
    print((np.mean(r_tr**3) / sigma**3).round(2))            # skewness, 0 for a Gaussian
    print(np.corrcoef(np.abs(r_tr), ols.predict(Z_tr))[0, 1].round(2))
    ```

    ```text
    52.3
    0.933
    0.0
    0.17
    ```

    **The maximum likelihood estimate of $\sigma^2$ is the mean squared residual**, which gives $\sigma = 52.3$. So the loss at its minimum is itself the estimate of the noise: the model says "the answer is $\hat y$, give or take 52". The estimate is a little too small, because the weights were fitted to the same data. Dividing by $N - D - 1$ in place of $N$ corrects for it.

    **93.3% of the test residuals lie within $1.96\,\sigma$**, where 95% is expected. With 89 patients the difference is one or two patients, so the interval $\hat y \pm 1.96\,\sigma$ is an honest statement of the uncertainty of a prediction. It is also a wide one: about $\pm 100$ on a scale that runs from 25 to 346.

    **The residuals are symmetric**, with a skewness of 0.00. There is no sign of a long tail on one side, which is where the squared error would be the wrong choice and the absolute error of exercise 4 the better one.

    **The spread is not quite constant.** The correlation of 0.17 between the size of a residual and the prediction says that the errors are somewhat larger for patients with a high predicted value. The model assumes one $\sigma$ for everyone. The assumption is slightly off, not enough to distrust the fit, and enough to make the uncertainty a little too narrow for the high predictions and a little too wide for the low ones.

    A plot does this job faster than four numbers: draw the residuals against the predictions, and a histogram of the residuals with the Gaussian curve on top.

## Exercise 13: bias and variance by simulation

One data set gives one fit, and it is impossible to tell from it how much of the error is the model's fault and how much is luck. With synthetic data the experiment can be repeated, which is how part 2 measures [bias and variance](ml-notes-02-linear-regression.md#bias-and-variance).

**Task.**

1. Draw 300 training sets of 40 points each from the curve of exercise 6.
2. On each one, fit four models: polynomials of degree 1, 5 and 12 without a penalty, and degree 12 with a ridge penalty of $\ln\lambda = -9$. Record the predictions of each on a fixed grid of 60 values of $x$ from 0.2 to 5.8.
3. For each model compute the squared bias, which is the squared distance between the average prediction and the true curve, and the variance of the predictions across the 300 sets. Average both over the grid, once for the middle of the range, $1 < x < 5$, and once for all of it.
4. Which model has the most bias? Which has the most variance, and where?

??? success "Solution"

    ```python
    rng = np.random.default_rng(5)
    x_grid = np.linspace(0.2, 5.8, 60)
    truth = curve(x_grid)
    candidates = {"degree 1": (1, None), "degree 5": (5, None), "degree 12": (12, None),
                  "degree 12, ridge": (12, np.exp(-9.0))}
    predictions = {name: [] for name in candidates}

    for _ in range(300):                                    # 300 data sets from the same source
        xs = np.sort(rng.uniform(0.0, 6.0, 40))
        ys = curve(xs) + 0.25 * rng.standard_normal(40)
        for name, (M, lam) in candidates.items():
            Phi_s = poly_design(xs, M)
            ws = fit_least_squares(Phi_s, ys) if lam is None else fit_ridge(Phi_s, ys, lam)
            predictions[name].append(poly_design(x_grid, M) @ ws)

    middle = (x_grid > 1.0) & (x_grid < 5.0)
    for name, p in predictions.items():
        p = np.array(p)
        b2 = (p.mean(axis=0) - truth) ** 2                  # squared bias at every grid point
        var = p.var(axis=0)                                 # variance at every grid point
        print(f"{name:18s} middle: bias^2 {b2[middle].mean():.4f}  variance {var[middle].mean():.4f}   "
              f"whole range: bias^2 {b2.mean():.4f}  variance {var.mean():.4f}")
    ```

    ```text
    degree 1           middle: bias^2 0.5409  variance 0.0196   whole range: bias^2 0.4985  variance 0.0240
    degree 5           middle: bias^2 0.0070  variance 0.0094   whole range: bias^2 0.0078  variance 0.0179
    degree 12          middle: bias^2 0.0001  variance 0.0213   whole range: bias^2 0.0155  variance 5.1785
    degree 12, ridge   middle: bias^2 0.0065  variance 0.0083   whole range: bias^2 0.0056  variance 0.0181
    ```

    The noise itself has a variance of $0.25^2 = 0.0625$. It is added to every row and no model can remove it.

    **The line is all bias.** Its squared bias is 0.54 and its variance 0.02. Three hundred different data sets give nearly the same line, and that line is wrong in the same way every time. More data would not help it. Only a more flexible model would.

    **Degree 12 without a penalty is all variance, and the variance sits at the ends.** In the middle of the range it is the model with the least bias, 0.0001, and a variance of 0.021, twice that of degree 5. Over the whole range its variance is 5.2, eighty times the noise. Almost all of that comes from the two ends, where a polynomial of high degree swings by large amounts from one data set to the next. That is the behaviour at the edges of the left panel in exercises 6 and 7, now measured. The figure of 5.2 is itself unstable: it is an average dominated by a few wild fits, and another seed can give a rather different number. The message does not depend on it.

    **The penalty buys a large drop in variance for a small rise in bias.** With $\ln\lambda = -9$ the degree-12 polynomial has a variance of 0.018 over the whole range where it had 5.2, and its bias in the middle rises from 0.0001 to 0.0065. The sum is the lowest of the four models, level with degree 5. This is the trade that regularisation makes, and the reason it works: a little systematic error accepted, a lot of sensitivity to the particular data set removed.

## Exercise 14: where each penalty is strong, and where it is weak

On the diabetes data the penalties were hard to tell apart, and there was no way to say which one was right, because nobody knows the true weights of real data. With synthetic data the truth can be chosen, and it can be chosen three times, each time to suit a different penalty.

The exercise uses a third penalty next to ridge and the lasso. The elastic net adds both terms at once,

$$
\lambda\left(\alpha\,\lVert\mathbf{w}\rVert_1 + \frac{1 - \alpha}{2}\,\lVert\mathbf{w}\rVert^2\right),
$$

with a mixing parameter $\alpha$ between 0, which is ridge, and 1, which is the lasso. Part 2 has [a section on it](ml-notes-02-linear-regression.md#elastic-net). In scikit-learn it is `ElasticNetCV(l1_ratio=0.5)`, where `l1_ratio` is the $\alpha$ above.

The three sources of data have the same size: 40 features, 60 training examples, 2,000 test examples, and Gaussian noise of standard deviation 1 on the target. They differ in the truth.

| Name | The features | The true weights |
|---|---|---|
| `sparse` | independent | five features matter, with weights 3, −2, 2, −1.5 and 1. The other 35 have weight zero |
| `dense` | independent | all forty matter a little, with weights of +0.4 and −0.4 in turn |
| `groups` | three groups of five near-copies of a hidden quantity, and 25 independent ones | the fifteen group features matter, with weights 0.4, −0.3 and 0.2 inside the three groups. The other 25 have weight zero |

**Task.**

1. Write `make_data(kind, seed)` for the three sources. It returns the training set, the test set and the true weights.
2. Before running anything, write down which of ridge, the lasso and the elastic net you expect to have the smallest test error on each source.
3. Draw 50 data sets from each source. On each one fit least squares, ridge, the lasso and the elastic net with $\alpha = 0.5$, with $\lambda$ chosen by cross-validation. Record the test error, how many of the features that matter each model keeps, and how many of those that do not.
4. On the `groups` data, how often does each model keep all five features of the first group? Their true weights are all 0.4. How far apart are the five fitted weights?
5. Let cross-validation choose $\alpha$ as well, among 0.1, 0.5, 0.9 and 1. Which value does it choose on each source, and how close does that come to the best of the three penalties?
6. Averages hide what a single fit looks like. Build one data set that has all three kinds of feature at once: 40 examples and 20 features, of which $x_1$ to $x_3$ are near-copies of one hidden quantity with a true weight of 1 each, $x_4$ to $x_8$ are independent with weights 2, −1.5, 1, −0.7 and 0.5, and $x_9$ to $x_{20}$ have weight zero. Draw the regularisation path of each penalty, and compare the weights at the $\lambda$ of cross-validation with the true ones.
7. Collect the result in a table: for each penalty, where it is strong and where it is weak.

??? success "Solution"

    ```python
    from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV


    def make_data(kind, seed, n=60, n_test=2000, p=40):
        """Forty features, noise of standard deviation 1, and a truth that is known."""
        rng = np.random.default_rng(seed)
        w = np.zeros(p)
        if kind == "sparse":                       # five features matter, 35 do not
            w[:5] = [3.0, -2.0, 2.0, -1.5, 1.0]
        elif kind == "dense":                      # all forty matter a little
            w[:] = 0.4 * np.where(np.arange(p) % 2 == 0, 1.0, -1.0)
        else:                                      # "groups": three groups of five near-copies matter
            w[0:5], w[5:10], w[10:15] = 0.4, -0.3, 0.2

        def draw(m):
            F = rng.standard_normal((m, p))
            if kind == "groups":
                z = rng.standard_normal((m, 3))    # the three hidden quantities
                for g in range(3):
                    F[:, 5 * g:5 * g + 5] = z[:, [g]] + 0.2 * rng.standard_normal((m, 5))
            return F, F @ w + rng.standard_normal(m)

        Xa, ya = draw(n)
        Xa_new, ya_new = draw(n_test)
        return Xa, ya, Xa_new, ya_new, w


    lam_grid = np.logspace(-3, 3, 31)


    def fit_all(Xa, ya):
        return {
            "least squares": LinearRegression().fit(Xa, ya),
            "ridge": RidgeCV(alphas=lam_grid * len(ya)).fit(Xa, ya),     # alpha is N * lambda for ridge
            "lasso": LassoCV(cv=5, max_iter=100000).fit(Xa, ya),
            "elastic net": ElasticNetCV(l1_ratio=0.5, cv=5, max_iter=100000).fit(Xa, ya),
        }


    for kind in ("sparse", "dense", "groups"):
        scores = {}
        for seed in range(50):                                           # 50 data sets from the same source
            Xa, ya, Xa_new, ya_new, w_true = make_data(kind, seed)
            matter = w_true != 0
            for name, model in fit_all(Xa, ya).items():
                kept = model.coef_ != 0
                scores.setdefault(name, []).append([
                    rms(ya_new, model.predict(Xa_new)),                  # the error on new data
                    np.sum(kept & matter), np.sum(kept & ~matter),       # features kept: right ones, wrong ones
                    np.all(kept[:5]), np.std(model.coef_[:5])])          # the first group: complete? how uneven?
        print(f"{kind}: {matter.sum()} of 40 features matter")
        for name, s in scores.items():
            error, right, wrong, complete, uneven = np.mean(s, axis=0)
            line = f"  {name:14s} test error {error:.3f}   kept {right:5.2f} that matter, {wrong:5.2f} that do not"
            if kind == "groups":
                line += f"   first group complete {complete:4.0%}, spread of its weights {uneven:.2f}"
            print(line)
    ```

    ```text
    sparse: 5 of 40 features matter
      least squares  test error 1.839   kept  5.00 that matter, 35.00 that do not
      ridge          test error 1.722   kept  5.00 that matter, 35.00 that do not
      lasso          test error 1.197   kept  5.00 that matter, 10.80 that do not
      elastic net    test error 1.374   kept  5.00 that matter, 22.78 that do not
    dense: 40 of 40 features matter
      least squares  test error 1.839   kept 40.00 that matter,  0.00 that do not
      ridge          test error 1.565   kept 40.00 that matter,  0.00 that do not
      lasso          test error 1.889   kept 34.48 that matter,  0.00 that do not
      elastic net    test error 1.808   kept 35.76 that matter,  0.00 that do not
    groups: 15 of 40 features matter
      least squares  test error 1.761   kept 15.00 that matter, 25.00 that do not   first group complete 100%, spread of its weights 0.89
      ridge          test error 1.184   kept 15.00 that matter, 25.00 that do not   first group complete 100%, spread of its weights 0.04
      lasso          test error 1.146   kept  8.26 that matter,  7.04 that do not   first group complete   8%, spread of its weights 0.37
      elastic net    test error 1.125   kept 13.74 that matter,  9.14 that do not   first group complete  98%, spread of its weights 0.14
    ```

    <figure markdown="span">
      ![Six bar charts in two rows. Top: the error on new data of four methods on three kinds of data. Bottom: the number of features each method keeps, divided into features that matter and features that do not](img/ml-linreg-ex-penalties.png){ loading=lazy }
      <figcaption>Averages over 50 data sets from each source. Top: the error on new data. The dotted line is the noise, which no model can get below. Bottom: the features each model keeps. The part in full colour counts features that matter, the pale part features that do not, and the dashed line marks how many matter in truth.</figcaption>
    </figure>

    | Test error | `sparse` | `dense` | `groups` |
    |---|---|---|---|
    | Least squares | 1.84 | 1.84 | 1.76 |
    | Ridge | 1.72 | **1.56** | 1.18 |
    | Lasso | **1.20** | 1.89 | 1.15 |
    | Elastic net, $\alpha = 0.5$ | 1.37 | 1.81 | **1.12** |

    Each penalty wins once. Ridge and the lasso each have a source on which they fail. The elastic net with a fixed $\alpha$ is never the worst of the three, and where it wins, it wins narrowly.

    **Few features matter: the lasso wins and ridge barely helps.** The lasso finds all five features in every data set and brings the error to 1.20, where the noise alone is 1. Ridge reaches 1.72, hardly better than no penalty at all. It can only make weights smaller. It cannot make them zero, so it carries 35 weights that are pure noise and has to shrink the five real ones along with them. The lasso is not clean either: it keeps 10.8 of the 35 useless features on average. Cross-validation chooses $\lambda$ for the smallest error, and that value is too small for a tidy selection. The one-standard-error rule of the [cross-validation post](cross-validation.md) is the usual remedy.

    **All features matter a little: ridge wins and the lasso does harm.** The lasso's error, 1.89, is higher than that of least squares, 1.84. It sets five or six of the forty weights to zero, and here every zero is a mistake, because every feature has an effect. Its whole advantage rests on the assumption that most weights are zero. When the assumption is false, the lasso is worse than doing nothing. Ridge fits this truth, many small weights of similar size, and has the lowest error, 1.56. No method comes near the noise, because forty real effects cannot be pinned down from sixty examples.

    **Correlated groups: the errors are close and the models are not.** All three penalties help a great deal here, from 1.76 to below 1.2. Correlated features are where least squares suffers most: it gives the five members of the first group weights with a spread of 0.89 around a true value of 0.4. The penalties differ in what they return.

    - The lasso keeps 8.3 of the 15 group features and all five of the first group in only 8% of the data sets. It takes one or two members to stand for a group, and which ones changes from one data set to the next. The prediction is fine. The list of selected features cannot be trusted.
    - Ridge gives the five members nearly equal weights, with a spread of 0.04, which is the truth. But it also keeps all 25 features that do not matter.
    - The elastic net keeps the first group complete in 98% of the data sets, with a spread of 0.14, and still removes 16 of the 25 useless features. It has the lowest error of the three, 1.12.

    One detail in the table is worth a second look: least squares has the same error, 1.84, on the first two sources. Its error depends on the features and the noise, which are the same random draws in both, and not on the true weights. A penalty is different. It encodes a guess about the weights, and it helps to the extent that the guess is right.

    ```python
    for kind in ("sparse", "dense", "groups"):
        errors, chosen = [], []
        for seed in range(50):
            Xa, ya, Xa_new, ya_new, w_true = make_data(kind, seed)
            model = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5, max_iter=100000).fit(Xa, ya)
            errors.append(rms(ya_new, model.predict(Xa_new)))
            chosen.append(float(model.l1_ratio_))
        counts = ", ".join(f"{a} in {chosen.count(a)}" for a in (0.1, 0.5, 0.9, 1.0))
        print(f"{kind:7s} test error {np.mean(errors):.3f}   alpha chosen: {counts}")
    ```

    ```text
    sparse  test error 1.196   alpha chosen: 0.1 in 0, 0.5 in 0, 0.9 in 1, 1.0 in 49
    dense   test error 1.640   alpha chosen: 0.1 in 48, 0.5 in 0, 0.9 in 0, 1.0 in 2
    groups  test error 1.136   alpha chosen: 0.1 in 6, 0.5 in 29, 0.9 in 9, 1.0 in 6
    ```

    **With $\alpha$ chosen by cross-validation, the elastic net adapts.** On the `sparse` data it chooses $\alpha = 1$, the lasso, in 49 of the 50 data sets, and matches the lasso's error. On the `dense` data it chooses 0.1, the value closest to ridge, in 48 of 50, and reaches 1.64, between ridge and the rest. On the `groups` data it mostly chooses 0.5. It is never the worst and never far from the best, which is why it is a reasonable default when nothing is known about the truth. The price is a second hyperparameter and four times the computing, and on the `dense` data it still falls short of ridge, because the grid of $\alpha$ stopped at 0.1.

    **One data set, seen closely.** The numbers so far are averages. The last comparison follows a single data set that contains a correlated group, independent features and useless features together.

    ```python
    def mixed_data(seed=23, n=40, p=20):
        """One data set with all three kinds of feature."""
        rng = np.random.default_rng(seed)
        w = np.zeros(p)
        w[0:3] = 1.0                                   # x1 to x3: near-copies of one hidden quantity
        w[3:8] = [2.0, -1.5, 1.0, -0.7, 0.5]           # x4 to x8: independent features that matter
        Xm = rng.standard_normal((n, p))               # x9 to x20: features that do not matter
        Xm[:, 0:3] = rng.standard_normal((n, 1)) + 0.15 * rng.standard_normal((n, 3))
        return Xm, Xm @ w + rng.standard_normal(n), w


    Xm, ym, w_m = mixed_data()
    fits = {
        "ridge": RidgeCV(alphas=lam_grid * len(ym)).fit(Xm, ym),
        "lasso": LassoCV(cv=5, max_iter=100000).fit(Xm, ym),
        "elastic net": ElasticNetCV(l1_ratio=0.5, cv=5, max_iter=100000).fit(Xm, ym),
    }
    print("feature   true  ridge  lasso  elastic net")
    for j in range(20):
        print(f"x{j + 1:<8d}{w_m[j]:5.2f} " + " ".join(f"{m.coef_[j] + 0.0:6.2f}" for m in fits.values()))
    ```

    ```text
    feature   true  ridge  lasso  elastic net
    x1        1.00   1.02   1.04   1.01
    x2        1.00   1.13   1.75   1.16
    x3        1.00   0.69   0.00   0.59
    x4        2.00   2.05   2.10   2.02
    x5       -1.50  -1.70  -1.74  -1.70
    x6        1.00   1.28   1.18   1.18
    x7       -0.70  -0.68  -0.64  -0.68
    x8        0.50   0.05   0.00   0.00
    x9        0.00   0.23   0.20   0.20
    x10       0.00   0.13   0.09   0.11
    x11       0.00   0.31   0.18   0.21
    x12       0.00  -0.06   0.00   0.00
    x13       0.00   0.15   0.03   0.12
    x14       0.00   0.15   0.00   0.02
    x15       0.00  -0.02   0.00   0.00
    x16       0.00  -0.10  -0.05  -0.06
    x17       0.00  -0.32  -0.29  -0.29
    x18       0.00  -0.02   0.00   0.00
    x19       0.00   0.05   0.00   0.04
    x20       0.00   0.07   0.00   0.00
    ```

    The paths take a few more lines. `enet_path` computes the path of the elastic net for a given $\alpha$, and with $\alpha = 1$ that of the lasso. The ridge path comes from the closed form of exercise 7.

    ```python
    from sklearn.linear_model import enet_path

    Xc, yc = Xm - Xm.mean(axis=0), ym - ym.mean()          # the path has no bias, so centre the data first
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, (name, mix) in zip(axes, {"lasso": 1.0, "ridge": 0.0, "elastic net": 0.5}.items()):
        if name == "ridge":
            lam_axis = np.logspace(-3, 3, 200)             # ridge needs a larger lambda to shrink the weights
            paths = np.array([np.linalg.solve(Xc.T @ Xc + len(yc) * v * np.eye(20), Xc.T @ yc) for v in lam_axis])
            chosen_lam = fits[name].alpha_ / len(yc)       # back from scikit-learn's alpha to lambda
        else:
            lam_axis, paths, _ = enet_path(Xc, yc, l1_ratio=mix, alphas=np.logspace(-3, 1, 200))
            paths, chosen_lam = paths.T, fits[name].alpha_
        ax.semilogx(lam_axis, paths[:, 8:], color="lightgrey")            # features that do not matter
        ax.semilogx(lam_axis, paths[:, 3:8], color="tab:blue", ls="--")   # independent features that matter
        ax.semilogx(lam_axis, paths[:, :3], color="tab:red")              # the correlated group
        ax.axvline(chosen_lam, color="black", ls=":")                     # the lambda of cross-validation
        ax.set_title(name)
        ax.set_xlabel("lambda")
    axes[0].set_ylabel("weight")
    plt.show()

    pos = np.arange(20)                                    # the weights at the chosen lambda, as bars
    plt.figure(figsize=(12, 3.6))
    for k, (name, m) in enumerate(fits.items()):
        plt.bar(pos + 0.27 * (k - 1), m.coef_, 0.27, label=name)
    plt.hlines(w_m, pos - 0.45, pos + 0.45, color="black", label="true weight")
    plt.xticks(pos, [f"x{j + 1}" for j in pos])
    plt.legend()
    plt.show()
    ```

    <figure markdown="span">
      ![Three panels with the weights of twenty features against the regularisation parameter, for the lasso, ridge and the elastic net, and below them a bar chart of the fitted weights of the three methods next to the true weights](img/ml-linreg-ex-penalty-paths.png){ loading=lazy }
      <figcaption>One data set with three kinds of feature. (A) to (C): the regularisation paths of the lasso, of ridge and of the elastic net. Thick lines are the three members of the correlated group, dashed lines the five independent features that matter, grey lines the twelve features that do not. The dotted vertical line is the λ that cross-validation chose. (D): the weights at that λ, with the true weight of each feature as a black line.</figcaption>
    </figure>

    All three paths start from the same place on the left, the least-squares weights, and those are already wrong about the group: 0.77, 2.06 and 0.22 for three features whose true weights are all 1. What each penalty does from there is its character.

    - **(A) The lasso splits the group.** At the chosen $\lambda$ the three members have the weights 1.04, 1.75 and 0: one is dropped and another carries its share. Along the path the members trade places. Near $\lambda = 2$ it is $x_3$ alone that stands for the group, the very member that is dropped at the chosen $\lambda$. So which one is dropped depends on $\lambda$ as well as on the data. The useless features do become exactly zero, but only from $\lambda = 0.33$, well above the value chosen: there, six of the twelve are still in the model.
    - **(B) Ridge shrinks everything and removes nothing.** The three group weights are drawn towards each other, 1.02, 1.13 and 0.69 at the chosen $\lambda$, and no curve ever reaches zero. So every one of the twenty features has a weight in the final model, the useless ones $x_9$ to $x_{20}$ included. The largest of those is $-0.32$.
    - **(C) The elastic net does some of both.** The group weights come together as under ridge, 1.01, 1.16 and 0.59, and from $\lambda \approx 0.7$ upwards the three curves are one. The useless features leave the model one after another, as under the lasso. At the chosen $\lambda$ eight of the twelve are still in.
    - **(D) Against the truth.** The root-mean-square error of the twenty weights is 0.19 for the elastic net, 0.20 for ridge and 0.32 for the lasso, and three quarters of the lasso's squared error sits in the group. One feature is missed by all three: $x_8$, with a true weight of 0.5, gets 0.05 from ridge and exactly zero from the other two. Forty examples are not enough to tell an effect of that size from noise, and no penalty changes that.

    The data set was chosen to be typical and not flattering. Over 60 data sets drawn in the same way, the median outcome is the one shown: the lasso keeps two of the three group members and six useless features, the elastic net all three members and eight useless features, and ridge everything.

    | | Strong | Weak |
    |---|---|---|
    | Ridge | when many features each contribute a little; with correlated features, where it shares the weight evenly and is stable; has a closed form | when few features matter: it keeps every feature, the useless ones included, so the model cannot be read and gains little |
    | Lasso | when few features matter: it finds them, sets the rest to zero and gives a model that can be read | when many features matter, where it can be worse than no penalty; with correlated features, where its selection is arbitrary and unstable; it keeps some useless features when $\lambda$ is chosen for prediction |
    | Elastic net | with correlated groups, which it keeps together while still removing features; as a default, with $\alpha$ chosen by cross-validation | two hyperparameters and more computing; less sparse than the lasso; with a fixed $\alpha$ it is second best when the truth is purely sparse or purely dense |

    None of this says which penalty to use on a given real data set, where the truth is hidden. It says what each choice assumes. The lasso bets that most weights are zero, ridge that they are all small, and the elastic net that features come in groups. On real data the bet is checked the usual way, by the error on data the fit did not see, and by asking whether the selected features stay the same when the data change a little.

## Exercise 15: the same models in PyTorch

Everything so far used NumPy for the formulas and scikit-learn for the penalised fits. The same models can be written in PyTorch, the library that neural networks are built with. It offers one thing the other two do not: you write down the loss, and it works out the gradient. Seen from there, linear regression is the smallest neural network, one layer with no hidden units, and what is learned here carries over unchanged to larger ones.

PyTorch is one more package to install, `pip install torch`. On Google Colab it is already there.

**Task.**

1. Solve the normal equations of exercise 2 with `torch.linalg.solve`.
2. Create the weights with `requires_grad=True`, write the loss of exercise 5 for the standardised feature, and call `backward()`. Compare the gradient PyTorch returns with the formula $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})/N$. Then run 60 steps of gradient descent with `torch.optim.SGD` and a learning rate of 0.5.
3. Train the line on the damaged data of exercise 4 with its three losses: squares, absolute values and relative error. Only the line that computes the loss should change. Use the optimiser `Adam`.
4. Fit ridge to the data set of exercise 14, task 6, at the $\lambda$ that cross-validation chose there. Do it twice: with the penalty added to the loss, and with the `weight_decay` argument of the optimiser. Which value of `weight_decay` corresponds to $\lambda$?
5. Fit the lasso in the same way, with $\lambda\lVert\mathbf{w}\rVert_1$ added to the loss. scikit-learn sets eight of the twenty weights to exactly zero. How many does this fit set to zero?
6. Repair it. Take the gradient step on the squared error alone, and then apply the soft threshold of part 2 to the result. Extend the same loop to the elastic net.

??? success "Solution"

    ```python
    import torch

    torch.set_default_dtype(torch.float64)                 # the precision of NumPy, so the numbers can be compared

    x, y, x_test, y_test = line_data()                     # the line of exercises 2 to 5 again
    Xt, yt = torch.tensor(design(x)), torch.tensor(y)
    w_exact = torch.linalg.solve(Xt.T @ Xt, Xt.T @ yt)     # the normal equations
    print(w_exact)
    ```

    ```text
    tensor([2.1712, 0.7839])
    ```

    The same bias and slope as in exercise 2. A tensor is PyTorch's array, and for linear algebra it behaves like NumPy's.

    ```python
    z = (x - x.mean()) / x.std()                           # the standardised feature of exercise 5
    Zt = torch.tensor(design(z))

    wt = torch.zeros(2, requires_grad=True)                # PyTorch records every operation on wt
    loss = ((Zt @ wt - yt) ** 2).mean() / 2                # the loss, written as in part 2
    loss.backward()                                        # and from the record computes the gradient
    print(wt.grad, Zt.T @ (Zt @ wt.detach() - yt) / len(yt))

    wt = torch.zeros(2, requires_grad=True)
    optimiser = torch.optim.SGD([wt], lr=0.5)
    for step in range(60):
        loss = ((Zt @ wt - yt) ** 2).mean() / 2
        optimiser.zero_grad()                              # forget the gradient of the previous step
        loss.backward()
        optimiser.step()                                   # wt <- wt - lr * gradient
    slope = wt[1].item() / x.std()                         # back to the original units
    print(round(wt[0].item() - slope * x.mean(), 4), round(slope, 4))
    ```

    ```text
    tensor([-6.1490, -2.2959]) tensor([-6.1490, -2.2959])
    2.1712 0.7839
    ```

    **The gradient was never written down.** The first line of the output shows the gradient from `backward()` next to the formula of part 2, and they are the same two numbers. The training loop is the pattern of every PyTorch program: compute the loss, call `backward()`, take a step. After 60 steps the line is $(2.1712, 0.7839)$ again.

    ```python
    y_out = y.copy()
    y_out[:5] += 9.0                                       # the five damaged targets of exercise 4
    yt_out = torch.tensor(y_out)
    losses_t = {
        "squares": lambda p: ((p - yt_out) ** 2).mean(),
        "absolute": lambda p: (p - yt_out).abs().mean(),
        "relative": lambda p: ((p - yt_out).abs() / yt_out.abs()).mean(),
    }
    for name, loss_of in losses_t.items():
        wt = torch.zeros(2, requires_grad=True)
        optimiser = torch.optim.Adam([wt], lr=0.05)
        shrink = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=0.998)   # smaller steps as training goes on
        for step in range(4000):
            loss = loss_of(Zt @ wt)                        # the only line that differs between the three fits
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            shrink.step()
        slope = wt[1].item() / x.std()
        print(f"{name:9s} w = [{wt[0].item() - slope * x.mean():.3f} {slope:.3f}]")
    ```

    ```text
    squares   w = [2.939 0.830]
    absolute  w = [2.193 0.783]
    relative  w = [1.495 0.853]
    ```

    **A new loss costs one line.** These are the three lines of exercise 4, to the third decimal. There, the absolute and the relative loss needed a search method that does not use gradients, which works for two parameters and not for two thousand. Here the gradient comes for free, for any loss that can be written down. The absolute value has a kink at zero, so its gradient does not get smaller near the minimum. That is the reason for `Adam` and for the shrinking learning rate: with a constant rate the weights would keep rattling around the answer.

    ```python
    Xm, ym, w_m = mixed_data()                             # the data set of exercise 14, task 6
    Xc_t = torch.tensor(Xm - Xm.mean(axis=0))              # centred, so that no bias is needed
    yc_t = torch.tensor(ym - ym.mean())
    step_size = 1.0 / torch.linalg.eigvalsh(Xc_t.T @ Xc_t / len(ym)).max().item()   # a safe learning rate


    def train(penalty=None, weight_decay=0.0, steps=5000):
        wt = torch.zeros(20, requires_grad=True)
        optimiser = torch.optim.SGD([wt], lr=step_size, weight_decay=weight_decay)
        for _ in range(steps):
            loss = ((Xc_t @ wt - yc_t) ** 2).mean() / 2
            if penalty is not None:
                loss = loss + penalty(wt)                  # the penalty is added to the loss
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        return wt.detach()


    lam_r = fits["ridge"].alpha_ / len(ym)                 # scikit-learn's alpha is N * lambda for ridge
    w_ridge = torch.tensor(fits["ridge"].coef_)
    in_loss = train(penalty=lambda v: lam_r / 2 * (v ** 2).sum())
    by_decay = train(weight_decay=lam_r)
    print(f"penalty in the loss: {(in_loss - w_ridge).abs().max().item():.0e}   "
          f"weight decay: {(by_decay - w_ridge).abs().max().item():.0e}")
    ```

    ```text
    penalty in the loss: 1e-13   weight decay: 1e-13
    ```

    **Ridge is weight decay.** Both routes agree with scikit-learn to thirteen decimal places. The gradient of $\tfrac{\lambda}{2}\lVert\mathbf{w}\rVert^2$ is $\lambda\mathbf{w}$, and `weight_decay` adds exactly that term to the gradient, so with the loss written as in part 2, `weight_decay` is $\lambda$ itself. Two cautions for later use. `weight_decay` acts on every parameter handed to the optimiser, a bias included, which is why the data were centred here and no bias is fitted. And the equality holds for plain `SGD`. Under `Adam` a penalty in the loss and a decay of the weights are no longer the same thing, which is the reason `AdamW` exists.

    ```python
    from sklearn.linear_model import ElasticNet, Lasso

    lam_l = fits["lasso"].alpha_
    w_lasso = torch.tensor(Lasso(alpha=lam_l, tol=1e-13, max_iter=10**7).fit(Xm, ym).coef_)   # solved to full precision
    gone = w_lasso == 0                                    # the weights scikit-learn sets to zero

    in_loss = train(penalty=lambda v: lam_l * v.abs().sum())
    print("scikit-learn: exactly zero", int(gone.sum()), "  PyTorch: exactly zero", int((in_loss == 0).sum()))
    print(in_loss[gone].numpy().round(3))
    ```

    ```text
    scikit-learn: exactly zero 8   PyTorch: exactly zero 0
    [ 0.024  0.01  -0.01   0.014  0.028 -0.005  0.032 -0.002]
    ```

    **The penalty in the loss gives no zeros.** scikit-learn sets eight weights to exactly zero. Gradient descent on the same loss sets none: the eight end up between $-0.01$ and $0.03$. The loss is right and the method is the problem. The gradient of $\lambda|w|$ is $\pm\lambda$ for every $w$ that is not zero, however small. So a weight near zero is pushed across zero by a step of fixed size, then pushed back, and never comes to rest. This is the version found in many tutorials. It does make the weights small, but nothing has been selected.

    ```python
    def soft(v, t):
        """The soft threshold of part 2: move every entry towards zero by t, and stop at zero."""
        return torch.sign(v) * torch.clamp(v.abs() - t, min=0.0)


    def train_prox(lam, mix=1.0, steps=20000):
        wt = torch.zeros(20, requires_grad=True)
        for _ in range(steps):
            loss = ((Xc_t @ wt - yc_t) ** 2).mean() / 2    # only the squared error goes through autograd
            grad, = torch.autograd.grad(loss, wt)
            with torch.no_grad():
                moved = wt - step_size * grad              # an ordinary gradient step
                wt.copy_(soft(moved, step_size * lam * mix) / (1.0 + step_size * lam * (1.0 - mix)))
        return wt.detach()


    w_prox = train_prox(lam_l)
    print("lasso:       exactly zero", int((w_prox == 0).sum()), "  same features:", bool(((w_prox == 0) == gone).all()),
          f"  largest difference {(w_prox - w_lasso).abs().max().item():.0e}")

    lam_e = fits["elastic net"].alpha_
    w_enet = torch.tensor(ElasticNet(alpha=lam_e, l1_ratio=0.5, tol=1e-13, max_iter=10**7).fit(Xm, ym).coef_)
    w_prox = train_prox(lam_e, mix=0.5)
    print("elastic net: exactly zero", int((w_prox == 0).sum()), "  same features:",
          bool(((w_prox == 0) == (w_enet == 0)).all()), f"  largest difference {(w_prox - w_enet).abs().max().item():.0e}")
    ```

    ```text
    lasso:       exactly zero 8   same features: True   largest difference 6e-12
    elastic net: exactly zero 5   same features: True   largest difference 2e-12
    ```

    **The soft threshold gives the zeros back.** The loop treats the two parts of the loss differently. The squared error is smooth and gets a gradient step. The penalty has a kink and gets the step that solves it exactly, the soft threshold: a weight that the gradient step leaves within `step_size * lam` of zero is set to zero and stays there. The result has the same eight zeros as scikit-learn and the same weights to eleven decimal places. For the elastic net the threshold uses $\lambda\alpha$ and the result is divided by $1 + \text{step}\cdot\lambda(1 - \alpha)$, which is the formula of part 2 with the step size in it. This scheme is called proximal gradient descent, or ISTA.

    | | NumPy and scikit-learn | PyTorch |
    |---|---|---|
    | Gradients | derived by hand, or hidden in the solver | computed from the loss |
    | A new loss | a new derivation or a slow search | one line |
    | Ridge | a formula | `weight_decay`, or the penalty in the loss |
    | Lasso, elastic net | exact zeros, built in | exact zeros only with the soft-threshold step |
    | Cross-validation, paths | built in | a loop that you write |
    | Accuracy | to the solver's tolerance | as far as the steps and the learning rate take it |

    For a linear model with a few features scikit-learn is the shorter road, and nothing in this exercise changes that. The point of doing it once in PyTorch is the other direction. Replace `Xc_t @ wt` by a network with hidden layers, and the loss, the penalty, `weight_decay` and the training loop stay exactly as they are.

## More to try

These have no solutions here. Each one takes the code above a step further.

- **Mini-batches.** Replace the batch gradient in exercise 5 by the gradient of a random batch of 8 points. Plot the path of $\mathbf{w}$ in the plane of bias and slope for a constant learning rate and for one that decays.
- **Another robust loss.** The Huber loss is quadratic for small residuals and linear for large ones. Add it to exercise 4 and compare its line with the other three. Then make the outliers worse, $+30$ in place of $+9$, and see which fits move.
- **Outliers in the other direction.** In exercise 4, damage five points at the largest $x$ by lowering them. An outlier at the end of the range tilts the line where one in the middle only lifts it. Which loss copes best?
- **Other basis functions.** Repeat exercises 6 and 7 with nine Gaussian bumps in place of the powers of $x$. Compare the size of the weights without a penalty.
- **Learning curves.** For the degree-5 and the degree-12 polynomial, plot the training and the test error against the number of training points, from 15 to 400. Where do the two curves of each model meet, and at what value?
- **Lasso from scratch.** Implement coordinate descent with soft thresholding, as described in part 2, and check it against scikit-learn on the diabetes data.
- **Other groups.** Repeat exercise 10 with the patients divided by age, above and below the median, and then by body mass index, above and below 30. Write down what you expect before each one.
- **How stable is the conclusion?** Repeat exercises 9 and 11 for 50 different values of `random_state` in the split. Report the mean and the spread of the test $R^2$ of each model. Is ridge on 65 features really better than least squares on 10?
- **More features than examples.** Repeat exercise 14 with 30 training examples in place of 60, so that there are fewer examples than features. Least squares no longer has a single solution. How many features does the lasso keep at most, and does the elastic net keep more?
- **A target that is a count.** Simulate targets from a Poisson distribution whose mean depends on $x$. Fit least squares, and then the model that maximum likelihood gives for Poisson noise, and compare.

## Code

Every number and every figure in this post comes from one script, [`scripts/ml_linreg_exercises.py`](https://github.com/SaeedTaghavi/SaeedTaghavi.github.io/blob/master/scripts/ml_linreg_exercises.py) in this site's repository. It contains the solutions as functions, one per group of exercises, and it prints more intermediate results than the post shows:

```bash
pip install -r scripts/requirements.txt
python scripts/ml_linreg_exercises.py
python scripts/ml_linreg_exercises.py --only diabetes
```

The notebook is [`notebooks/ml-notes-02-linear-regression-exercises.ipynb`](https://github.com/SaeedTaghavi/SaeedTaghavi.github.io/blob/master/notebooks/ml-notes-02-linear-regression-exercises.ipynb) in the same repository. It is not written by hand: [`scripts/post_to_notebook.py`](https://github.com/SaeedTaghavi/SaeedTaghavi.github.io/blob/master/scripts/post_to_notebook.py) generates it from this post and runs it from top to bottom, so the post and the notebook cannot drift apart.

The diabetes data are from B. Efron, T. Hastie, I. Johnstone and R. Tibshirani, "Least angle regression", *Annals of Statistics* 32, 407–499 (2004), the paper that introduced the LARS algorithm mentioned in part 2. [doi:10.1214/009053604000000067](https://doi.org/10.1214/009053604000000067)
