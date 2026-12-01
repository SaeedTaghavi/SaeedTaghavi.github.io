---
draft: true
date:
  created: 2026-12-02
categories:
  - Machine learning
slug: cross-validation
description: "Cross-validation from the ground up: why a model cannot be chosen on its training data, how k folds work, how far the choice can be trusted, how it fails."
cover: img/ml-cv-cover.png
tags:
  - Machine learning
  - Python
---

# Cross-validation: choosing a model without fooling yourself

In the [exercises on linear regression](ml-notes-02-linear-regression-exercises.md#exercise-9-three-models-for-the-diabetes-data) there is a figure with a dashed vertical line, and next to it the words "chosen by cross-validation". The line marks one value of a number called $\lambda$, and the figure does not say how it was found. This post does. It explains what cross-validation is, works through that example in full, asks how far the result can be trusted, and shows the mistake that makes the method report success where there is nothing to find.

<!-- more -->

The post assumes [part 2 of the machine learning notes](ml-notes-02-linear-regression.md), or at least its idea of a model that is fitted to training data and judged on test data.

## The problem: a number that the fit cannot choose

A regularised model minimises a loss with two terms:

$$
J(\mathbf{w}) = \underbrace{\frac{1}{2N}\lVert\mathbf{X}\mathbf{w} - \mathbf{y}\rVert^2}_{\text{how badly the model fits}} \;+\; \underbrace{\lambda\,R(\mathbf{w})}_{\text{the penalty}} .
$$

The first term is the squared error. The second is the penalty, also called the regularisation term: a term added to the loss that grows with the size of the weights, so that large weights cost something. "Regularising a model", "changing its loss" and "adding a penalty" all describe this one step. For the lasso the penalty is the sum of the absolute weights, $R(\mathbf{w}) = \sum_j |w_j|$, and for ridge regression it is half the sum of their squares.

The number $\lambda$ sets how much the penalty counts against the fit. With $\lambda = 0$ there is no penalty and the model is ordinary least squares. With a very large $\lambda$ the penalty wins and every weight is zero. Somewhere in between is a good model, and the question is where.

The fit cannot answer that. If $\lambda$ were chosen together with the weights, by minimising the loss on the training data, the answer would always be $\lambda = 0$, because without a penalty the training error is smallest. Numbers of this kind, which have to be fixed before the fit and steer it from outside, are called [hyperparameters](ml-notes-02-linear-regression.md#parameters-and-hyperparameters). The degree of a polynomial is one, and $\lambda$ is another.

So $\lambda$ must be judged on data that the fit did not see. The test set is such data, and it is exactly the data that must not be used. The test set exists to answer one question at the very end: how good is the finished model on new data? If it has already helped to choose $\lambda$, it is no longer new, and its answer is too optimistic. Something else is needed.

## A first idea: hold out part of the training data

Put the test set aside. Divide what is left into two parts, say 80% and 20%. Fit the model on the larger part for each candidate $\lambda$, measure the error of each fit on the smaller part, and keep the $\lambda$ with the smallest error. The smaller part is called the validation set.

This works, and it has two weaknesses.

- **It wastes data.** A fifth of the training examples never help to fit the weights while $\lambda$ is being chosen.
- **It depends on luck.** Which examples land in the validation set is decided by a random draw, and another draw can give another answer.

The second weakness is easy to underestimate, so here it is in numbers. The data are those of the exercises: 353 patients of a diabetes study for training, ten measurements each, and the lasso as the model. I divided the same 353 patients at random into 80% and 20%, chose $\lambda$ on the validation part, and repeated this 200 times. The chosen $\lambda$ ranged from 0.01 to 11.8, a factor of more than a thousand, and the models it led to kept between 4 and 10 of the ten features. The data were the same every time. Only the draw changed.

## Cross-validation

Cross-validation removes the first weakness and reduces the second. The idea is to let every example take a turn in the validation set.

1. Cut the training data into $K$ parts of equal size, called folds. Five and ten are the usual choices.
2. Put the first fold aside, fit the model on the other $K - 1$, and measure the error on the fold that was put aside.
3. Do the same with the second fold put aside, then the third, until every fold has been the validation set once.
4. Average the $K$ errors. The average is the cross-validation error of this model.

<figure markdown="span">
  ![Five rows of five blocks. In each row a different block is marked validate and the other four are marked train. An arrow leads from every row to an error, and the five errors are averaged. A separate block to the right is the test set](img/ml-cv-folds.png){ loading=lazy }
  <figcaption>Cross-validation with five folds. In every round four folds are used to fit the model and the fifth to measure its error. Each fold is the validation set once. The test set, in amber, takes no part.</figcaption>
</figure>

In a formula, with $\mathbf{w}^{(-k)}_\lambda$ for the weights fitted without fold $k$:

$$
\text{CV}(\lambda) = \frac{1}{K}\sum_{k=1}^{K}\;\frac{1}{|F_k|}\sum_{n \in F_k}\Bigl(y_n - \hat y\bigl(\mathbf{x}_n, \mathbf{w}^{(-k)}_\lambda\bigr)\Bigr)^2 .
$$

Every example is predicted exactly once, by a model that was fitted without it. That is what makes the number honest. Every model is fitted on a share $(K-1)/K$ of the data, 80% for five folds, which is close to the full amount. The price is work: $K$ fits for every candidate $\lambda$ where one hold-out split needed one.

To choose $\lambda$, compute $\text{CV}(\lambda)$ for a list of candidates and take the one with the smallest value. Then comes a step that is easy to forget: fit the model once more, with the chosen $\lambda$, on all the training data. The $K$ models of the folds were only instruments for measuring. The model that is kept is the one fitted on everything.

## The example: the lasso on the diabetes data

Now the dashed line. The model is the lasso, the data are the 353 training patients with their ten standardised features, the candidates are 100 values of $\lambda$ between 48 and 0.048, and there are five folds.

<figure markdown="span">
  ![Left: the error on the fold left out against lambda, as five thin curves and their mean, with two marked points. Right: the regularisation path of the lasso with two vertical lines at the same two values of lambda](img/ml-cv-curve.png){ loading=lazy }
  <figcaption>Left: the error that cross-validation measures, for each of the five folds in grey and their mean in blue. The red dot is the smallest mean error. The open square is the choice of the one-standard-error rule, explained below. Right: the same two values of λ on the regularisation path. Each one is a vertical line, and where a line crosses the curves it reads off one model.</figcaption>
</figure>

**Reading the curve.** At the right end $\lambda$ is so large that no feature is in the model. The prediction is the mean for everyone, and the error on the folds is 78, the spread of the target itself. As $\lambda$ gets smaller the features enter and the error falls. From about $\lambda = 3$ downwards it hardly changes any more. The smallest value is at $\lambda = 0.417$, with a root-mean-square error of 53.5. That is the dashed line of the exercises.

**The valley is flat.** The mean error stays within 1% of its minimum for every $\lambda$ between 0.048 and 2.56, a factor of fifty. So the 0.417 is the lowest point of a nearly level stretch, and it should not be read as a sharp optimum. Any value in that range would have been about as good.

**The folds disagree more than the candidates do.** At $\lambda = 0.417$ the five folds give errors of 54.6, 51.3, 55.7, 51.5 and 54.3. They differ by more than four units, while moving $\lambda$ across the whole flat stretch changes the mean by a quarter of a unit. The noise in the measurement is larger than the effect being measured. This is the usual situation, and it is the reason for the next idea.

**The one-standard-error rule.** Five numbers have a mean, and the mean has a standard error: their standard deviation divided by $\sqrt 5$. At the minimum, the mean squared error is 2,863 with a standard error of 92. Every $\lambda$ whose error lies within that margin cannot be told apart from the best one. The rule says: among those, take the simplest model, which is the one with the largest $\lambda$. Here that is $\lambda = 4.48$, the open square in the figure.

| | Features kept | $R^2$ on the test set | Mean absolute error on the test set |
|---|---|---|---|
| No penalty | 10 | 0.332 | 46.2 |
| Smallest error, $\lambda = 0.417$ | 9 | 0.330 | 46.2 |
| One-standard-error rule, $\lambda = 4.48$ | 6 | 0.344 | 46.1 |

The right panel shows what the two choices mean. At 0.417 nine features are in the model. At 4.48 only six are left: sex, body mass index, blood pressure, `s2`, `s3` and `s5`. On the 89 test patients the model with six features is as good as the others, and a model that predicts as well with fewer features is easier to explain and to use. That its $R^2$ is a little higher here is within the noise and should not be read as a victory.

**The number that cross-validation reports is too good.** The cross-validation error of the chosen model is 53.5. On the test set the same model has an error of 58.6. Part of the gap is the luck of 89 test patients. Part of it is built in: the minimum of a noisy curve is too low, because the $\lambda$ that came out on top did so partly by chance. The error that selected a model is never a fair estimate of that model. That estimate is the job of the test set, which is why it had to be kept out of all this.

## How far can the choice be trusted?

Cross-validation still involves a random draw, the assignment of examples to folds. The experiment from the beginning can be repeated for it. The table gives, for 200 random divisions of the same 353 patients, the $\lambda$ that was chosen and the model it led to.

| Method | Median $\lambda$ | 90% of the choices | Features kept | Test $R^2$ of the chosen model |
|---|---|---|---|---|
| One hold-out split, 80 : 20 | 1.02 | 0.01 to 6.64 | 4 to 10 | 0.316 to 0.344 |
| 5-fold | 0.76 | 0.01 to 1.57 | 7 to 10 | 0.328 to 0.340 |
| 10-fold | 1.02 | 0.04 to 1.57 | 7 to 10 | 0.329 to 0.339 |
| Leave-one-out, 353 folds | 1.17 | no randomness | 7 | 0.336 |

<figure markdown="span">
  ![Three rows of dots on a logarithmic axis of lambda, one row for a single hold-out split, one for 5-fold and one for 10-fold cross-validation. The dots of the hold-out row are spread much more widely](img/ml-cv-stability.png){ loading=lazy }
  <figcaption>The λ chosen in each of 200 random divisions of the same data, with a bar at the median. A single hold-out split, at the top, scatters over three orders of magnitude. Cross-validation with five or ten folds is tighter, and still spans a factor of a hundred. The dots at the left edge are divisions that preferred the smallest λ on offer, which amounts to no penalty.</figcaption>
</figure>

Three things follow.

- **Cross-validation is steadier than one split.** Its choices lie in a narrower range, because every example is used for validation and no single unlucky fifth decides.
- **The chosen $\lambda$ is still not a fact about the data.** Even with ten folds it moves by a factor of a hundred from one division to the next. And so does the list of features: between 7 and 10 of them survive, depending on the draw. A statement such as "the lasso selected these nine features" describes one draw.
- **The quality of the chosen model hardly moves.** Whatever $\lambda$ came out, the test $R^2$ stayed between 0.33 and 0.34. This is the flat valley again, seen from the other side. Cross-validation is good at what matters, finding a model that predicts well, and poor at something it is often asked to do as well, naming the one right value.

In practice two things reduce the scatter: more folds, and repeating the whole procedure with several divisions and averaging the curves.

## How many folds?

| $K$ | Each fit uses | Number of fits | Remarks |
|---|---|---|---|
| 5 | 80% of the data | 5 per candidate | the usual default |
| 10 | 90% | 10 per candidate | a little less pessimistic, twice the work |
| $N$, leave-one-out | all but one example | $N$ per candidate | no random draw, and the most work |

A model fitted on 80% of the data is slightly worse than one fitted on all of it, so cross-validation with few folds overestimates the error a little. More folds reduce that and cost more fits. Five or ten folds are the standard compromise.

Leave-one-out looks ideal and is rarely worth it, with one exception. For least squares and for ridge regression, the prediction for an example that was left out can be computed from the fit on all the data, by a formula, with no refitting at all. This is how scikit-learn's `RidgeCV` works when it is called without a number of folds, as in the exercises. The formula is given [further down](#shortcuts-that-avoid-the-folds).

Folds must respect the structure of the data. Three cases come up often.

- **Classes of very different size.** Each fold should contain the classes in the proportions of the whole. This is called stratified cross-validation.
- **Several rows that belong together**, such as many measurements of one patient. All of them must go into the same fold. Otherwise the model is tested on a patient it has already seen.
- **Data ordered in time.** The folds must not be shuffled. The model is fitted on the past and validated on what came after, as it will be used.

## How it goes wrong: information that leaks

The whole method rests on one condition: the validation fold plays no part in building the model that is tested on it. Everything that learns from the data belongs inside the loop, and not before it. That includes the scaling of the features, the filling of missing values, and above all the choice of which features to use.

The last one is the classic mistake, and an experiment shows how bad it is. Take 50 examples and 1,000 features, all of them random numbers, and a target that is random too. There is nothing to learn. Now pick the 20 features that correlate best with the target, and cross-validate a least-squares model on those 20.

| Where the 20 features are selected | $R^2$ by cross-validation |
|---|---|
| Before the folds are made, on all 50 examples | 0.37 |
| Inside every round, on the training folds only | $-0.37$ |

Done the wrong way, cross-validation reports that the model explains more than a third of the variance of pure noise. Over 20 repetitions with fresh noise the average was 0.35, and once it was 0.73. Among a thousand random features, twenty will correlate with any target by chance, and when all the examples are used to find them, the examples of the validation fold have already voted for the features they are later tested on.

Done the right way, the selection is repeated in every round without the validation fold, and the result is $-0.37$: worse than predicting the mean, which is the correct verdict on a model built from noise.

For the scaling of the features the leak is much smaller. On the diabetes data, scaling inside every fold leads to the same $\lambda = 0.417$ as scaling once beforehand. The habit is still worth having, and scikit-learn makes it easy: a pipeline bundles the preparation with the model, so that cross-validation refits both in every round.

A second leak was already mentioned. The cross-validation error of the model that won is not an estimate of its error on new data. Either a test set is kept for that, or the whole procedure, the choice of $\lambda$ included, is wrapped in a second, outer cross-validation. The second option is called nested cross-validation.

## Beyond the basic recipe

The recipe so far is complete. Three practical questions remain: where the list of candidates comes from, what to do when there are two hyperparameters, and whether the folds can be avoided. All three are answered here on the same 353 patients.

<figure markdown="span">
  ![Three panels. The cross-validation error against lambda for four mixing parameters of the elastic net. The leave-one-out error of ridge regression computed by a formula and by refitting, which coincide. Two information criteria along the lasso path, each with a marked minimum](img/ml-cv-extras.png){ loading=lazy }
  <figcaption>(A) The cross-validation error of the elastic net, one curve for each mixing parameter α, with a red dot at the minimum of each. (B) The leave-one-out error of ridge regression: by a formula from a single fit (blue), by 353 separate fits (circles), and the 5-fold error for comparison (grey). (C) Two information criteria along the lasso path, with a marker wherever the set of features changes and a red marker at the minimum of each. The grey vertical lines are the two choices of cross-validation for the same model: dashed for the smallest error, which is the red dot on the blue curve of panel (A), and dotted for the one-standard-error rule.</figcaption>
</figure>

### Where the candidates come from

The example used "100 values of $\lambda$ between 48 and 0.048". Those numbers are not arbitrary.

The upper end is the smallest $\lambda$ at which the lasso sets every weight to zero. Above it nothing changes any more, so there is no point in looking further. It can be computed before any fit:

$$
\lambda_{\max} = \frac{1}{N}\,\max_j\,\bigl|\mathbf{x}_j^\top(\mathbf{y} - \bar y)\bigr| ,
$$

the largest covariance, in size, between a feature and the target. For the diabetes data this is 47.99, and the first feature to enter below it is the body mass index. For the elastic net with mixing parameter $\alpha$ the same number is divided by $\alpha$.

From there the grid goes down in equal steps on a logarithmic scale, because the effect of $\lambda$ is multiplicative: going from 0.1 to 0.2 matters as much as going from 10 to 20. scikit-learn takes 100 values down to $\lambda_{\max}/1000$, each about 7% smaller than the one before. That is the 48 and the 0.048.

One check is worth making every time: the minimum should not sit at the end of the grid. If it does, the curve was still falling when the candidates ran out, and the grid has to be extended.

### Two hyperparameters at once: the elastic net

The [elastic net](ml-notes-02-linear-regression.md#elastic-net) has a second hyperparameter, the mixing parameter $\alpha$ between ridge ($\alpha = 0$) and the lasso ($\alpha = 1$). Cross-validation handles it without a new idea.

1. Fix a short list of values for $\alpha$, for example 0.1, 0.5, 0.9 and 1.
2. For each of them, compute the whole path in $\lambda$ and its cross-validation error, exactly as before.
3. Take the pair $(\lambda, \alpha)$ with the smallest error.

Step 2 sounds expensive, a hundred fits for every $\alpha$ and every fold, and is not. The solutions for two neighbouring values of $\lambda$ are close to each other. So the solver starts each fit from the solution of the previous one, and needs only a few sweeps to adjust it. This is called a warm start, and it makes a whole path cost little more than a few single fits.

| $\alpha$ | $\lambda$ at the minimum | Cross-validation error (RMS) | Features kept |
|---|---|---|---|
| 0.1 | 0.480 | 54.72 | 10 |
| 0.5 | 0.096 | 53.60 | 10 |
| 0.9 | 0.285 | 53.56 | 10 |
| 1, the lasso | 0.417 | 53.51 | 9 |

Panel (A) shows the four curves. The pair with the smallest error is $\alpha = 1$ and $\lambda = 0.417$, so here the elastic net chooses to be the lasso. Two things should be said about that result.

- **The data cannot tell the values of $\alpha$ apart.** The minima for 0.5, 0.9 and 1 differ by 0.09. The five folds differ among themselves by 4.3. The choice of $\alpha$ is decided by a margin fifty times smaller than the noise in the measurement, and another division into folds could turn it around. A second hyperparameter gives cross-validation a second chance to fit noise.
- **The curve for $\alpha = 0.1$ has its minimum at the end of its grid.** Its grid runs from 480 down to 0.48, and 0.48 is where the minimum is reported. That is the warning sign from above. The curve had not levelled off, and the 54.72 says more about the grid than about $\alpha = 0.1$.

### Shortcuts that avoid the folds

**Ridge: leave-one-out from a single fit.** For ridge regression the predictions on the training data are a linear function of the targets, $\hat{\mathbf{y}} = \mathbf{H}\mathbf{y}$, with

$$
\mathbf{H}(\lambda) = \mathbf{X}\left(\mathbf{X}^\top\mathbf{X} + N\lambda\,\mathbf{I}\right)^{-1}\mathbf{X}^\top .
$$

The diagonal entry $H_{nn}$ says how much example $n$ contributes to its own prediction. That is all that is needed to undo the contribution. The error that leaving example $n$ out would give is the ordinary residual divided by $1 - H_{nn}$, and so

$$
\text{LOO}(\lambda) = \frac{1}{N}\sum_{n=1}^{N}\left(\frac{y_n - \hat y_n}{1 - H_{nn}(\lambda)}\right)^2 .
$$

One fit on all the data gives the same number as $N$ fits that each leave one example out. It is exact, not an approximation. On the diabetes data, at six values of $\lambda$, the formula and 353 separate fits agree to twelve decimal places, which is panel (B). The formula chooses $\lambda = 0.063$, with an error of 53.8. Five folds choose 0.035, with 53.6. Both lie on the flat part of the curve.

A variant replaces every $H_{nn}$ by their average. It is called generalised cross-validation and chooses the same 0.063 here. scikit-learn's `RidgeCV` uses this shortcut when it is called without a number of folds. The shortcut exists for every model whose predictions are linear in the targets. The lasso is not one of them, because which features it keeps depends on the targets.

**Lasso: an information criterion.** For the lasso there is a way to choose $\lambda$ with no validation at all. Fit the path once, on all the training data, and give every model on it a score with two terms:

$$
\begin{aligned}
\text{AIC}(\lambda) &= \frac{\lVert\mathbf{y} - \mathbf{X}\mathbf{w}_\lambda\rVert^2}{\hat\sigma^2} + 2\,k(\lambda) , \\[4pt]
\text{BIC}(\lambda) &= \frac{\lVert\mathbf{y} - \mathbf{X}\mathbf{w}_\lambda\rVert^2}{\hat\sigma^2} + \ln(N)\,k(\lambda) .
\end{aligned}
$$

AIC is the Akaike information criterion and BIC the Bayesian one. In both, the first term is the misfit on the training data, measured in units of the noise variance $\hat\sigma^2$, and $k(\lambda)$ is the number of features in the model, the weights that are not zero. The second term is a charge for each of those features. The two criteria differ only in the size of the charge: 2 for AIC, and $\ln N$ for BIC, which grows with the number of examples. The $\lambda$ with the smallest score wins.

Two things make this work. For the lasso, the number of non-zero weights is a fair count of how many parameters were effectively fitted, although the features were selected by looking at the data. And the noise variance can be estimated from the unpenalised fit, which gives 2,823 here, a standard deviation of 53.

| Method | $\lambda$ | Features kept | $R^2$ on the test set |
|---|---|---|---|
| Cross-validation, smallest error | 0.417 | 9 | 0.330 |
| AIC | 1.09 | 7 | 0.335 |
| BIC | 2.58 | 6 | 0.340 |
| Cross-validation, one-standard-error rule | 4.48 | 6 | 0.344 |

Panel (C) shows both criteria, and it is about the same model as the blue curve of panel (A), the lasso. The curves in the two panels look different because they do not plot the same quantity. Panel (A) plots an error, measured on the folds, in the units of the target, and its minimum is at $\lambda = 0.417$, the dashed grey line in panel (C). Panel (C) plots a score: the misfit on the training data plus a charge for every feature, counted from its own minimum.

The charge is what moves the minimum. The criteria ask for a good fit with few features, so they settle on a larger $\lambda$ and a smaller model. Cross-validation has no such charge. Its curve is almost level between 0.05 and 2.6, and inside that stretch it has no reason to prefer few features over many. The one-standard-error rule adds that preference by hand, which is why it ends up next to BIC.

With 353 patients $\ln N$ is 5.87, so BIC charges almost three times as much per feature as AIC and prefers the smaller model. It keeps six features, and they are the same six that the one-standard-error rule kept: sex, body mass index, blood pressure, `s2`, `s3` and `s5`. AIC keeps seven. All four choices in the table lie in the flat valley, and on the test set they cannot be told apart.

The criteria cost one path where cross-validation costs five. The price is what they assume: a linear model that is roughly right, Gaussian noise, and an estimate of the noise variance, which is hard to get when there are more features than examples. Cross-validation assumes none of that. It only needs the folds to be made properly, which is why it remains the default and the criteria are the quick alternative.

## In code

Cross-validation by hand is a loop. This reproduces the curve of the figure at four values of $\lambda$.

```python
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold, train_test_split

data = load_diabetes(scaled=False)
X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.2, random_state=0)
mean, std = X_tr.mean(axis=0), X_tr.std(axis=0)
Z_tr, Z_te = (X_tr - mean) / std, (X_te - mean) / std


def cv_errors(lam, Z, y, k=5):
    """The mean squared error of the lasso with this lambda, on each fold in turn."""
    errors = []
    for train, val in KFold(k).split(Z):
        model = Lasso(alpha=lam).fit(Z[train], y[train])       # fitted without the fold
        errors.append(np.mean((y[val] - model.predict(Z[val])) ** 2))
    return np.array(errors)


for lam in (30.0, 4.475, 0.417, 0.05):
    e = cv_errors(lam, Z_tr, y_tr)
    print(f"lambda = {lam:6.3f}   RMS on each fold {np.sqrt(e).round(1)}   mean {np.sqrt(e.mean()):.1f}")
```

```text
lambda = 30.000   RMS on each fold [63.  62.9 67.9 63.8 73.3]   mean 66.3
lambda =  4.475   RMS on each fold [55.1 52.  56.5 52.9 55.1]   mean 54.3
lambda =  0.417   RMS on each fold [54.6 51.3 55.7 51.5 54.3]   mean 53.5
lambda =  0.050   RMS on each fold [54.5 51.5 55.8 51.4 54.9]   mean 53.7
```

scikit-learn does the same for a whole list of candidates in one call, and keeps the error of every fold, from which the one-standard-error rule takes two lines.

```python
from sklearn.linear_model import LassoCV

cv = LassoCV(cv=5).fit(Z_tr, y_tr)
mean_error = cv.mse_path_.mean(axis=1)                 # one row per lambda, one column per fold
se = cv.mse_path_.std(axis=1, ddof=1) / np.sqrt(5)
best = np.argmin(mean_error)
within = mean_error <= mean_error[best] + se[best]     # as good as the best, within its standard error
simplest = np.flatnonzero(within)[0]                   # the list of lambdas runs from large to small

for lam in (cv.alphas_[best], cv.alphas_[simplest]):
    model = Lasso(alpha=lam).fit(Z_tr, y_tr)                # the final fit, on all the training data
    r = y_te - model.predict(Z_te)
    r2 = 1 - np.sum(r**2) / np.sum((y_te - y_te.mean()) ** 2)
    print(f"lambda = {lam:.3f}: {np.sum(model.coef_ != 0)} features, R^2 on the test set {r2:.3f}")
```

```text
lambda = 0.417: 9 features, R^2 on the test set 0.330
lambda = 4.475: 6 features, R^2 on the test set 0.344
```

A pipeline puts the scaling inside the folds. It takes the raw features, and the scaler is refitted in every round.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pipeline = make_pipeline(StandardScaler(), Lasso(max_iter=50000))
search = GridSearchCV(pipeline, {"lasso__alpha": cv.alphas_}, cv=5, scoring="neg_mean_squared_error")
search.fit(X_tr, y_tr)
print(round(search.best_params_["lasso__alpha"], 3))
```

```text
0.417
```

And the experiment with the noise, first with the mistake and then without it.

```python
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_predict

rng = np.random.default_rng(0)
X = rng.standard_normal((50, 1000))          # a thousand features of pure noise
y = rng.standard_normal(50)                  # and a target that has nothing to do with them
folds = KFold(5, shuffle=True, random_state=0)


def r2_of(pred):
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


chosen = SelectKBest(f_regression, k=20).fit(X, y).get_support()        # wrong: all the data choose
print(r2_of(cross_val_predict(LinearRegression(), X[:, chosen], y, cv=folds)).round(2))

inside = make_pipeline(SelectKBest(f_regression, k=20), LinearRegression())   # right: each round chooses
print(r2_of(cross_val_predict(inside, X, y, cv=folds)).round(2))
```

```text
0.37
-0.37
```

The last three blocks belong to the section "Beyond the basic recipe". First the grid and the three ready-made estimators. Each one builds its grid, runs the folds and refits on all the data in a single call.

```python
from sklearn.linear_model import ElasticNetCV, RidgeCV

N = len(y_tr)
lam_max = np.abs(Z_tr.T @ (y_tr - y_tr.mean())).max() / N       # the smallest lambda that empties the lasso
print(f"lambda_max = {lam_max:.2f}; the grid of LassoCV runs from {cv.alphas_.max():.2f} to {cv.alphas_.min():.3f}")

ridge = RidgeCV(alphas=np.logspace(-3, 2, 101) * N).fit(Z_tr, y_tr)   # leave-one-out, by the formula
enet = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5, max_iter=100000).fit(Z_tr, y_tr)
print(f"ridge:       lambda = {ridge.alpha_ / N:.3f}")                # scikit-learn's alpha is N * lambda for ridge
print(f"lasso:       lambda = {cv.alpha_:.3f}")                       # and plain lambda for the other two
print(f"elastic net: lambda = {enet.alpha_:.3f}, alpha = {enet.l1_ratio_}")
```

```text
lambda_max = 47.99; the grid of LassoCV runs from 47.99 to 0.048
ridge:       lambda = 0.063
lasso:       lambda = 0.417
elastic net: lambda = 0.417, alpha = 1.0
```

A word on the names: scikit-learn calls the strength of the penalty `alpha` and the mixing parameter `l1_ratio`. In this post they are $\lambda$ and $\alpha$.

The leave-one-out formula for ridge, checked against the long way.

```python
from sklearn.linear_model import Ridge

lam = 0.063
A = np.column_stack([np.ones(N), Z_tr])                 # a column of ones for the bias
D = np.eye(A.shape[1])
D[0, 0] = 0.0                                           # the bias is not penalised
H = A @ np.linalg.solve(A.T @ A + N * lam * D, A.T)     # predictions on the training data = H @ y
shortcut = np.mean(((y_tr - H @ y_tr) / (1 - np.diag(H))) ** 2)

slow = []
for i in range(N):                                      # the same number the long way: 353 fits
    rest = np.arange(N) != i
    model = Ridge(alpha=N * lam).fit(Z_tr[rest], y_tr[rest])
    slow.append((y_tr[i] - model.predict(Z_tr[i:i + 1])[0]) ** 2)
print(np.sqrt(shortcut).round(6), np.sqrt(np.mean(slow)).round(6))
```

```text
53.823842 53.823842
```

And the lasso chosen by an information criterion, with no folds.

```python
from sklearn.linear_model import LassoLarsIC

for criterion in ("aic", "bic"):
    ic = LassoLarsIC(criterion=criterion).fit(Z_tr, y_tr)
    kept = [name for name, c in zip(data.feature_names, ic.coef_) if c != 0]
    print(f"{criterion}: lambda = {ic.alpha_:.2f}, {len(kept)} features: {', '.join(kept)}")
```

```text
aic: lambda = 1.09, 7 features: sex, bmi, bp, s1, s3, s5, s6
bic: lambda = 2.58, 6 features: sex, bmi, bp, s2, s3, s5
```

The script that draws the figures and runs the repetitions is [`scripts/ml_cross_validation.py`](https://github.com/SaeedTaghavi/SaeedTaghavi.github.io/blob/master/scripts/ml_cross_validation.py) in this site's repository.

## Summary

| Question | Answer |
|---|---|
| Why not choose $\lambda$ on the training data? | The training error always prefers no penalty. |
| Why not on the test data? | They would no longer be new, and the final error would be too optimistic. |
| What does cross-validation do? | It lets every training example be predicted once by a model fitted without it, and averages the errors. |
| Which $\lambda$ to take? | The one with the smallest error, or the simplest one within one standard error of it. |
| What comes after the choice? | One more fit, with that $\lambda$, on all the training data. |
| How reliable is the chosen value? | Not very. The quality of the chosen model is reliable, the value is not. |
| What must be inside the loop? | Everything that learns from the data: scaling, selecting features, filling gaps. |
| What is the cross-validation error of the winner worth? | Less than it looks. The final estimate comes from the test set. |
| Where do the candidate values come from? | A logarithmic grid, from the smallest $\lambda$ that empties the model down by a factor of a thousand. |
| And with two hyperparameters? | One curve for each value of the second one, and the pair with the smallest error. More choices mean more room for noise. |
| Can the folds be avoided? | For ridge, exactly: leave-one-out from a single fit. For the lasso, by an information criterion, at the price of assumptions. |

## Further reading

- T. Hastie, R. Tibshirani and J. Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/) (2nd edition, Springer, 2009), section 7.10. Cross-validation, the one-standard-error rule, and "the wrong and the right way to do cross-validation", which is the experiment with the noise.
- S. Arlot and A. Celisse, "A survey of cross-validation procedures for model selection", *Statistics Surveys* 4, 40–79 (2010). What is known about the choice of $K$. [doi:10.1214/09-SS054](https://doi.org/10.1214/09-SS054)
- G. C. Cawley and N. L. C. Talbot, "On over-fitting in model selection and subsequent selection bias in performance evaluation", *Journal of Machine Learning Research* 11, 2079–2107 (2010). Why the error that selected a model flatters it. [jmlr.org/papers/v11/cawley10a.html](https://www.jmlr.org/papers/v11/cawley10a.html)
- M. Stone, "Cross-validatory choice and assessment of statistical predictions", *Journal of the Royal Statistical Society B* 36, 111–147 (1974). The paper that gave the method its standing. [doi:10.1111/j.2517-6161.1974.tb00994.x](https://doi.org/10.1111/j.2517-6161.1974.tb00994.x)
- J. Friedman, T. Hastie and R. Tibshirani, "Regularization paths for generalized linear models via coordinate descent", *Journal of Statistical Software* 33(1), 1–22 (2010). The grid that starts at $\lambda_{\max}$, warm starts, and the elastic net with two hyperparameters. [doi:10.18637/jss.v033.i01](https://doi.org/10.18637/jss.v033.i01)
- G. H. Golub, M. Heath and G. Wahba, "Generalized cross-validation as a method for choosing a good ridge parameter", *Technometrics* 21, 215–223 (1979). The leave-one-out formula and its averaged variant. [doi:10.1080/00401706.1979.10489751](https://doi.org/10.1080/00401706.1979.10489751)
- H. Zou, T. Hastie and R. Tibshirani, "On the 'degrees of freedom' of the lasso", *Annals of Statistics* 35, 2173–2192 (2007). Why the number of non-zero weights can be used in AIC and BIC. [doi:10.1214/009053607000000127](https://doi.org/10.1214/009053607000000127)
- The scikit-learn guide on [cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), for the many ways of making folds.
