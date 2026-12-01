"""
scripts/ml_linreg_exercises.py

Motivation
----------
Solutions, numbers and figures for the blog post "Machine learning notes,
part 2, hands on: exercises in linear regression". The goal is to work
through linear regression on data, one exercise per section of the notes:
fit a line, score it in six ways, train it with different losses, run
gradient descent, choose the complexity of a model, regularise it, and do
all of it once more on real measurements. It is pursued with NumPy for
everything that can be written by hand, SciPy for the losses that have no
closed form, and scikit-learn for the lasso and for the diabetes data that
ships with it.

What it measures
----------------
* line:      a line fitted by the normal equations in three ways, and the six
             measures (sum of residuals, of absolute and of squared residuals,
             MAE, MRE, R^2) for a good and for two poor lines.
* losses:    the same line model trained with four different losses on data
             with five outliers, and all six measures of each result on clean
             test data.
* descent:   gradient descent on raw and on standardised features: the
             largest safe learning rate, and the number of steps needed.
* degree:    polynomials of degree 1 to 12 on 40 noisy points of a curve:
             training error, 5-fold cross-validation error and test error.
* ridge:     the degree-12 polynomial without a penalty, with a ridge penalty
             chosen by cross-validation, and with a lasso penalty.
* explore:   a look at the diabetes data before any model: the distribution
             of the target, the correlation of every feature with it, and the
             correlations of the features with each other.
* diabetes:  least squares, ridge and lasso on the diabetes data of
             scikit-learn (442 patients, 10 features), with the six measures
             on a test set, the weights, and a look at the residuals.
* path:      the regularisation paths of the lasso and of ridge on the
             diabetes data: every weight against the penalty, and the order
             in which the features enter the lasso model.
* groups:    one least-squares model for all diabetes patients against one
             for each of the two values of the sex column: the weights with
             their standard errors, an F test, a permutation test, and the
             six measures on the test set.
* variance:  bias and variance of four models, from 300 simulated data sets.
* penalties: ridge, the lasso and the elastic net on three kinds of simulated
             data, each built to favour one of them: the error on new data
             and the features each model keeps, averaged over 50 data sets.
* onedataset: one data set with a correlated group, independent features and
             useless features at once: the regularisation paths of the three
             penalties, and the fitted weights next to the true ones.
* torch:     the same models in PyTorch: the normal equations, gradient
             descent with automatic gradients, three losses, ridge as weight
             decay, and the lasso and elastic net with a soft-threshold step.
             Needs the torch package and is skipped without it.

Usage
-----
    pip install -r scripts/requirements.txt
    python scripts/ml_linreg_exercises.py
    python scripts/ml_linreg_exercises.py --only losses
    python scripts/ml_linreg_exercises.py --out-dir /tmp/figs --dpi 600
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#13212b"
MUTED = "#a3b1ba"
ACCENT = "#cf3e24"
# Same roles as the site figures: grey for context such as the true curve,
# blue for data and for the plain least-squares result, vermilion for the
# result an exercise is about, amber for a third category.
BLUE = "#1a5188"
AMBER = "#efb93a"
AMBER_EDGE = "#a87412"  # amber marks need a darker edge on white
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "blog" / "posts" / "img"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def line_data(seed=0, n=60, n_train=45):
    """Points around y = 2 + 0.8 x with Gaussian noise of standard deviation 1."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 10.0, n)
    y = 2.0 + 0.8 * x + rng.normal(0.0, 1.0, n)
    order = rng.permutation(n)
    tr, te = order[:n_train], order[n_train:]
    return x[tr], y[tr], x[te], y[te]


def outlier_data(shift=9.0, n_bad=5):
    """The line data, with the targets of the first five training points raised by 9."""
    x, y, x_test, y_test = line_data()
    y = y.copy()
    y[:n_bad] += shift
    return x, y, x_test, y_test, np.arange(n_bad)


def curve(x):
    return np.sin(1.5 * x) + 0.3 * x


def curve_data(seed=1, n=40, n_test=200, noise=0.25):
    """Noisy points of sin(1.5 x) + 0.3 x on [0, 6]."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 6.0, n))
    y = curve(x) + noise * rng.standard_normal(n)
    x_test = rng.uniform(0.0, 6.0, n_test)
    y_test = curve(x_test) + noise * rng.standard_normal(n_test)
    return x, y, x_test, y_test


# --------------------------------------------------------------------------
# Tools
# --------------------------------------------------------------------------


def design(x):
    """A column of ones for the bias, then the feature."""
    return np.column_stack([np.ones_like(x), x])


def poly_design(x, degree):
    """Columns 1, u, ..., u^degree with u = x / 3 - 1, which maps [0, 6] to [-1, 1]."""
    return np.vander(x / 3.0 - 1.0, degree + 1, increasing=True)


def fit_least_squares(X, y):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_ridge(Phi, y, lam):
    """Minimise ||Phi w - y||^2 / (2N) + lam / 2 * ||w[1:]||^2."""
    N, P = Phi.shape
    D = np.eye(P)
    D[0, 0] = 0.0  # do not penalise the bias
    A = np.vstack([Phi, np.sqrt(N * lam) * D])
    b = np.concatenate([y, np.zeros(P)])
    return np.linalg.lstsq(A, b, rcond=None)[0]


def rms(y, y_hat):
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def measures(y, y_hat):
    """The six ways of scoring a fit that the notes discuss."""
    r = y - y_hat
    return {
        "sum r": float(r.sum()),
        "sum |r|": float(np.abs(r).sum()),
        "sum r^2": float((r**2).sum()),
        "MAE": float(np.abs(r).mean()),
        "MRE": float((np.abs(r) / np.abs(y)).mean()),
        "R^2": float(1.0 - (r**2).sum() / ((y - y.mean()) ** 2).sum()),
    }


def show(label, m):
    print(f"  {label:26s} sum r = {m['sum r']:+8.3f}  sum |r| = {m['sum |r|']:7.3f}  sum r^2 = {m['sum r^2']:8.3f}  "
          f"MAE = {m['MAE']:.3f}  MRE = {m['MRE']:.3f}  R^2 = {m['R^2']:+.3f}")


def k_fold_rms(make_design, fit, x, y, k=5, seed=0):
    """Root-mean-square error over k folds: train on k - 1 of them, test on the one left out."""
    order = np.random.default_rng(seed).permutation(x.size)
    folds = np.array_split(order, k)
    squared = []
    for i in range(k):
        val = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        w = fit(make_design(x[tr]), y[tr])
        squared.append((y[val] - make_design(x[val]) @ w) ** 2)
    return float(np.sqrt(np.mean(np.concatenate(squared))))


def tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=11)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=13, color=INK)


# --------------------------------------------------------------------------
# Exercises
# --------------------------------------------------------------------------


def ex_line(out=None, dpi=None):
    from sklearn.linear_model import LinearRegression

    x, y, x_test, y_test = line_data()
    X, X_test = design(x), design(x_test)
    N = x.size
    print(f"line: {N} training and {x_test.size} test points; x from {x.min():.2f} to {x.max():.2f}, "
          f"y from {y.min():.2f} to {y.max():.2f}")

    w_normal = np.linalg.solve(X.T @ X, X.T @ y)
    w_lstsq = fit_least_squares(X, y)
    sk = LinearRegression().fit(x[:, None], y)
    print(f"line: normal equations  w = ({w_normal[0]:.4f}, {w_normal[1]:.4f})")
    print(f"line: lstsq             w = ({w_lstsq[0]:.4f}, {w_lstsq[1]:.4f})")
    print(f"line: scikit-learn      w = ({sk.intercept_:.4f}, {sk.coef_[0]:.4f})")
    r = y - X @ w_normal
    print(f"line: X^T r = ({(X.T @ r)[0]:+.1e}, {(X.T @ r)[1]:+.1e}); RMS error on training {rms(y, X @ w_normal):.3f}, "
          f"on test {rms(y_test, X_test @ w_normal):.3f}")
    slope_formula = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    print(f"line: slope from cov/var = {slope_formula:.4f}, bias from the means = {y.mean() - slope_formula * x.mean():.4f}")

    print("line: the six measures on the training set")
    w_flat = np.array([y.mean() - 0.4 * x.mean(), 0.4])  # through the centre of the data, half the slope
    w_high = w_normal + np.array([1.0, 0.0])  # the best line, moved up by one
    for label, w in (("least-squares line", w_normal), ("flat line through centre", w_flat),
                     ("best line moved up by 1", w_high)):
        show(label, measures(y, X @ w))
    print("line: the six measures of the least-squares line on the test set")
    show("least-squares line", measures(y_test, X_test @ w_normal))


def ex_losses(out, dpi):
    from scipy.optimize import minimize

    x, y, x_test, y_test, bad = outlier_data()
    X, X_test = design(x), design(x_test)
    truth = np.array([2.0, 0.8])

    losses = {
        "sum of squares": lambda w: np.sum((y - X @ w) ** 2),
        "sum of absolute values": lambda w: np.sum(np.abs(y - X @ w)),
        "mean relative error": lambda w: np.mean(np.abs(y - X @ w) / np.abs(y)),
    }
    start = fit_least_squares(X, y)
    fits = {}
    for name, loss in losses.items():
        res = minimize(loss, start, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
        fits[name] = res.x
    print(f"losses: least squares in closed form w = ({start[0]:.3f}, {start[1]:.3f})")
    for name, w in fits.items():
        print(f"losses: minimising the {name:23s} w = ({w[0]:.3f}, {w[1]:.3f}); "
              f"distance from the true (2, 0.8): {np.linalg.norm(w - truth):.3f}")

    # The sum of the residuals has no minimum: raising the line lowers it without end.
    for b in (0.0, 10.0, 1000.0):
        print(f"losses: sum of residuals for the line y = {b:g}: {np.sum(y - b):+.1f}")
    slopes = (0.0, 0.8, 3.0)
    zero = [np.sum(y - (y.mean() + s * (x - x.mean()))) for s in slopes]
    print(f"losses: sum of residuals for lines through the centre with slopes {slopes}: "
          + ", ".join(f"{z:+.1e}" for z in zero))

    print("losses: the six measures on the clean test set")
    for name, w in fits.items():
        show(name, measures(y_test, X_test @ w))
    print("losses: the six measures on the training set, outliers included")
    for name, w in fits.items():
        show(name, measures(y, X @ w))

    fig, ax = plt.subplots(figsize=(9.5, 4.6), layout="constrained")
    good = np.setdiff1d(np.arange(x.size), bad)
    ax.plot(x[good], y[good], ls="none", marker="o", ms=5, color=BLUE, label="training points")
    ax.plot(x[bad], y[bad], ls="none", marker="D", ms=7, mfc=AMBER, mec=AMBER_EDGE, mew=1.2, label="the five outliers")
    xx = np.array([0.0, 10.0])
    ax.plot(xx, truth[0] + truth[1] * xx, color=MUTED, lw=2.4, label="the line behind the data")
    w = fits["sum of squares"]
    ax.plot(xx, w[0] + w[1] * xx, color=INK, lw=1.6, ls=(0, (5, 2)), label="least squares")
    w = fits["sum of absolute values"]
    ax.plot(xx, w[0] + w[1] * xx, color=ACCENT, lw=1.8, label="least absolute values")
    w = fits["mean relative error"]
    ax.plot(xx, w[0] + w[1] * xx, color=BLUE, lw=1.6, ls=(0, (1, 1.5)), label="least relative error")
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 20.5)
    ax.set_xlabel("$x$", fontsize=12, color=INK)
    ax.set_ylabel("$y$", fontsize=12, color=INK)
    title(ax, "One model, three losses")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def ex_descent(out, dpi):
    x, y, _, _ = line_data()
    N = x.size
    X = design(x)
    w_star = fit_least_squares(X, y)
    H = X.T @ X / N
    lam = np.linalg.eigvalsh(H)
    print(f"descent: raw feature: eigenvalues of X^T X / N = {lam[0]:.4f}, {lam[1]:.3f}; "
          f"condition number {lam[1] / lam[0]:.1f}; largest safe rate 2 / lambda_max = {2 / lam[1]:.4f}")

    def run(X, y, eta, n_steps):
        w = np.zeros(X.shape[1])
        loss, path = [], [w.copy()]
        for _ in range(n_steps):
            loss.append(np.mean((X @ w - y) ** 2) / 2.0)
            w = w - eta * X.T @ (X @ w - y) / X.shape[0]
            path.append(w.copy())
        loss.append(np.mean((X @ w - y) ** 2) / 2.0)
        return np.array(path), np.array(loss)

    def steps_to(path, target, tol=1e-6):
        hit = np.flatnonzero(np.linalg.norm(path - target, axis=1) < tol)
        return int(hit[0]) if hit.size else -1

    floor = np.mean((X @ w_star - y) ** 2) / 2.0
    curves = {}
    for label, eta in (("small", 0.01), ("safe", 0.05), ("too large", 0.058)):
        path, loss = run(X, y, eta, 20000 if label != "too large" else 300)
        curves[label] = loss
        print(f"descent: raw feature, eta = {eta:g} ({label}): {steps_to(path, w_star)} steps to come within 1e-6; "
              f"loss after 100 steps {loss[100]:.3g}")
    path, _ = run(X, y, 2.0 / (lam[0] + lam[1]), 20000)
    print(f"descent: raw feature, best fixed rate 2 / (lambda_min + lambda_max) = {2.0 / (lam[0] + lam[1]):.4f}: "
          f"{steps_to(path, w_star)} steps")

    z = (x - x.mean()) / x.std()
    Z = design(z)
    lam_z = np.linalg.eigvalsh(Z.T @ Z / N)
    wz_star = fit_least_squares(Z, y)
    path, loss_z = run(Z, y, 1.0, 50)
    print(f"descent: standardised feature: eigenvalues {lam_z[0]:.3f}, {lam_z[1]:.3f}; with eta = 1: "
          f"{steps_to(path, wz_star)} step(s) to come within 1e-6")
    path, loss_z_half = run(Z, y, 0.5, 200)
    print(f"descent: standardised feature, eta = 0.5: {steps_to(path, wz_star)} steps")
    # Back to the original units: y = a + b z with z = (x - mean) / std.
    b = wz_star[1] / x.std()
    print(f"descent: weights in the original units from the standardised fit: ({wz_star[0] - b * x.mean():.4f}, {b:.4f}); "
          f"direct: ({w_star[0]:.4f}, {w_star[1]:.4f})")

    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    k = np.arange(301)
    ax.plot(k, curves["small"][:301] - floor, color=BLUE, lw=1.6, ls=(0, (1, 1.5)))
    ax.plot(k, curves["safe"][:301] - floor, color=BLUE, lw=1.6)
    ax.plot(k[:130], curves["too large"][:130] - floor, color=INK, lw=1.4, ls=(0, (5, 2)))
    ax.plot(np.arange(loss_z_half.size)[:60], np.maximum(loss_z_half[:60] - floor, 1e-16), color=ACCENT, lw=1.8)
    ax.annotate("raw $x$, $\\eta$ = 0.01", (165, 1.2), fontsize=11, color=BLUE)
    ax.annotate("raw $x$, $\\eta$ = 0.05", (165, 1.5e-4), fontsize=11, color=BLUE)
    ax.annotate("raw $x$, $\\eta$ = 0.058,\njust above the limit", (135, 2e2), fontsize=11, color=INK)
    ax.annotate("standardised $x$,\n$\\eta$ = 0.5", (32, 1e-11), fontsize=11, color=ACCENT)
    ax.set_yscale("log")
    ax.set_ylim(1e-13, 1e5)
    ax.set_xlim(0, 300)
    ax.set_xlabel("step", fontsize=12, color=INK)
    ax.set_ylabel("loss minus its minimum", fontsize=12, color=INK)
    title(ax, "Gradient descent on the same line, four ways")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def ex_degree(out, dpi):
    x, y, x_test, y_test = curve_data()
    degrees = np.arange(1, 13)
    train, cv, test = [], [], []
    for M in degrees:
        w = fit_least_squares(poly_design(x, M), y)
        train.append(rms(y, poly_design(x, M) @ w))
        cv.append(k_fold_rms(lambda v: poly_design(v, M), fit_least_squares, x, y))
        test.append(rms(y_test, poly_design(x_test, M) @ w))
        print(f"degree: M = {M:2d}: training {train[-1]:.3f}, 5-fold cross-validation {cv[-1]:.3f}, test {test[-1]:.3f}")
    best = int(degrees[int(np.argmin(cv))])
    print(f"degree: cross-validation chooses M = {best}; the test error is lowest for M = {int(degrees[int(np.argmin(test))])}")
    for M in (1, best, 12):
        cond = np.linalg.cond(poly_design(x, M))
        raw = np.linalg.cond(np.vander(x, M + 1, increasing=True))
        print(f"degree: condition number of the design matrix for M = {M}: {cond:.1e} with x scaled to [-1, 1], {raw:.1e} with raw x")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    ax = axes[0]
    xx = np.linspace(0.0, 6.0, 400)
    ax.plot(xx, curve(xx), color=MUTED, lw=2.0)
    ax.plot(x, y, ls="none", marker="o", ms=4.5, color=BLUE)
    for M, colour, dash in ((1, INK, (0, (1, 1.5))), (best, ACCENT, "-"), (12, INK, (0, (5, 2)))):
        w = fit_least_squares(poly_design(x, M), y)
        ax.plot(xx, poly_design(xx, M) @ w, color=colour, lw=1.6, ls=dash)
    ax.set_ylim(-1.2, 3.4)
    ax.set_xlabel("$x$", fontsize=12, color=INK)
    ax.set_ylabel("$y$", fontsize=12, color=INK)
    title(ax, f"Degree 1, {best} and 12")
    tidy(ax)

    ax = axes[1]
    ax.plot(degrees, train, color=BLUE, lw=1.6, marker="o", ms=4)
    ax.plot(degrees, cv, color=ACCENT, lw=1.6, marker="s", ms=4, ls=(0, (5, 1.5)))
    ax.plot(degrees, test, color=INK, lw=1.4, marker="^", ms=4, ls=(0, (1, 1.5)))
    ax.annotate("training", (9.2, train[8] - 0.045), fontsize=11, color=BLUE)
    ax.annotate("cross-validation", (7.0, cv[9] + 0.03), fontsize=11, color=ACCENT)
    ax.annotate("test", (10.6, test[10] - 0.05), fontsize=11, color=INK)
    ax.set_xticks(degrees)
    ax.set_ylim(0.1, 0.75)
    ax.set_xlabel("degree $M$", fontsize=12, color=INK)
    ax.set_ylabel("RMS error", fontsize=12, color=INK)
    title(ax, "Three errors against the degree")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def ex_ridge(out, dpi):
    from sklearn.linear_model import Lasso, Ridge

    x, y, x_test, y_test = curve_data()
    M = 12
    Phi, Phi_test = poly_design(x, M), poly_design(x_test, M)
    N = x.size

    w0 = fit_least_squares(Phi, y)
    lams = np.exp(np.arange(-20.0, 1.0, 1.0))
    train, cv, test, norm = [], [], [], []
    for lam in lams:
        w = fit_ridge(Phi, y, lam)
        train.append(rms(y, Phi @ w))
        test.append(rms(y_test, Phi_test @ w))
        norm.append(np.linalg.norm(w[1:]))
        cv.append(k_fold_rms(lambda v: poly_design(v, M), lambda A, b: fit_ridge(A, b, lam), x, y))
    i = int(np.argmin(cv))
    lam_best = lams[i]
    w_ridge = fit_ridge(Phi, y, lam_best)
    print(f"ridge: degree {M}, {N} points")
    print(f"ridge: no penalty:            |w| = {np.linalg.norm(w0[1:]):10.1f}  training {rms(y, Phi @ w0):.3f}  test {rms(y_test, Phi_test @ w0):.3f}")
    for j in (2, i, len(lams) - 3):
        print(f"ridge: ln lambda = {np.log(lams[j]):5.1f}:        |w| = {norm[j]:10.2f}  training {train[j]:.3f}  "
              f"cross-validation {cv[j]:.3f}  test {test[j]:.3f}" + ("   <- chosen by cross-validation" if j == i else ""))
    sk = Ridge(alpha=N * lam_best, fit_intercept=False).fit(Phi[:, 1:] - Phi[:, 1:].mean(axis=0), y - y.mean())
    mine = fit_ridge(Phi, y, lam_best)[1:]
    print(f"ridge: largest difference from scikit-learn's Ridge(alpha = N * lambda): {np.abs(sk.coef_ - mine).max():.1e}")

    # The lasso on the same features: how many of the 12 weights survive.
    for alpha in (1e-4, 1e-3, 1e-2):
        lasso = Lasso(alpha=alpha, max_iter=500000, tol=1e-10).fit(Phi[:, 1:], y)
        y_hat = lasso.predict(Phi_test[:, 1:])
        print(f"ridge: lasso with lambda = {alpha:g}: {int(np.sum(lasso.coef_ != 0))} of {M} weights are not zero "
              f"(powers {', '.join(str(k + 1) for k in np.flatnonzero(lasso.coef_))}); "
              f"training {rms(y, lasso.predict(Phi[:, 1:])):.3f}, test {rms(y_test, y_hat):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    ax = axes[0]
    xx = np.linspace(0.0, 6.0, 400)
    ax.plot(xx, curve(xx), color=MUTED, lw=2.0)
    ax.plot(x, y, ls="none", marker="o", ms=4.5, color=BLUE)
    ax.plot(xx, poly_design(xx, M) @ w0, color=INK, lw=1.5, ls=(0, (5, 2)))
    ax.plot(xx, poly_design(xx, M) @ w_ridge, color=ACCENT, lw=1.8)
    ax.set_ylim(-1.2, 3.4)
    ax.set_xlabel("$x$", fontsize=12, color=INK)
    ax.set_ylabel("$y$", fontsize=12, color=INK)
    title(ax, "Degree 12, without and with a penalty")
    tidy(ax)

    ax = axes[1]
    ln = np.log(lams)
    ax.plot(ln, train, color=BLUE, lw=1.6, marker="o", ms=3.5)
    ax.plot(ln, cv, color=ACCENT, lw=1.6, marker="s", ms=3.5, ls=(0, (5, 1.5)))
    ax.plot(ln, test, color=INK, lw=1.4, marker="^", ms=3.5, ls=(0, (1, 1.5)))
    ax.axvline(np.log(lam_best), color=MUTED, lw=1.0)
    ax.annotate("training", (-19.5, train[0] - 0.035), fontsize=11, color=BLUE)
    ax.annotate("cross-validation", (-19.5, cv[0] + 0.02), fontsize=11, color=ACCENT)
    ax.annotate("test", (-4.2, test[-5] - 0.05), fontsize=11, color=INK)
    ax.set_ylim(0.1, 0.75)
    ax.set_xlabel("$\\ln\\lambda$", fontsize=12, color=INK)
    ax.set_ylabel("RMS error", fontsize=12, color=INK)
    title(ax, "Three errors against the penalty")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def ex_explore(out, dpi):
    """Look at the diabetes data before any model is fitted. Training patients only."""
    from matplotlib.colors import LinearSegmentedColormap
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    data = load_diabetes(scaled=False)
    Xraw, y, names = data.data, data.target, list(data.feature_names)
    print(f"explore: shape {Xraw.shape}; missing values {int(np.isnan(Xraw).sum() + np.isnan(y).sum())}; "
          f"duplicated rows {Xraw.shape[0] - np.unique(np.column_stack([Xraw, y]), axis=0).shape[0]}")
    print("explore: distinct values per feature: " + ", ".join(f"{n} {np.unique(c).size}" for n, c in zip(names, Xraw.T)))

    # The first rows and the summary statistics, as pandas prints them. pandas
    # is used for these two tables only, so the rest runs without it.
    try:
        import pandas as pd
    except ImportError:
        print("explore: pandas is not installed, so head() and describe() are skipped")
    else:
        frame = load_diabetes(scaled=False, as_frame=True).frame
        with pd.option_context("display.width", 100, "display.max_columns", None):
            print("explore: the first five rows")
            print(frame.head())
            print("explore: summary statistics of every column")
            print(frame.describe().round(1))

    X, _, t, _ = train_test_split(Xraw, y, test_size=0.2, random_state=0)
    N = t.size
    skew = np.mean((t - t.mean()) ** 3) / t.std() ** 3
    print(f"explore: {N} training patients; target mean {t.mean():.1f}, median {np.median(t):.1f}, "
          f"standard deviation {t.std():.1f}, from {t.min():.0f} to {t.max():.0f}, skewness {skew:+.2f}")
    print(f"explore: sex: {int(np.sum(X[:, 1] == 1))} patients coded 1 and {int(np.sum(X[:, 1] == 2))} coded 2")

    C = np.corrcoef(np.column_stack([X, t]), rowvar=False)
    with_target = C[:-1, -1]
    order = np.argsort(-np.abs(with_target))
    print("explore: correlation of each feature with the target, strongest first: "
          + ", ".join(f"{names[i]} {with_target[i]:+.2f}" for i in order))
    pairs = [(abs(C[i, j]), names[i], names[j], C[i, j]) for i in range(10) for j in range(i + 1, 10)]
    pairs.sort(reverse=True)
    print("explore: the most correlated pairs of features: " + ", ".join(f"{a}-{b} {c:+.2f}" for _, a, b, c in pairs[:5]))
    print(f"explore: pairs with |correlation| above 0.5: {sum(p[0] > 0.5 for p in pairs)} of {len(pairs)}")

    Z = (X - X.mean(axis=0)) / X.std(axis=0)
    eig = np.linalg.eigvalsh(Z.T @ Z / N)
    vif = np.diag(np.linalg.inv(C[:-1, :-1]))
    print(f"explore: eigenvalues of the correlation matrix from {eig[0]:.4f} to {eig[-1]:.2f}; condition number {eig[-1] / eig[0]:.0f}")
    print("explore: variance inflation factors: " + ", ".join(f"{n} {v:.1f}" for n, v in zip(names, vif)))
    far = np.abs(Z) > 3
    print(f"explore: values more than 3 standard deviations from the mean: {int(far.sum())} "
          f"({', '.join(f'{n} {int(c)}' for n, c in zip(names, far.sum(axis=0)) if c)})")

    b = order[0]
    slope = np.sum((X[:, b] - X[:, b].mean()) * (t - t.mean())) / np.sum((X[:, b] - X[:, b].mean()) ** 2)
    bias = t.mean() - slope * X[:, b].mean()
    r2_one = 1.0 - np.sum((t - bias - slope * X[:, b]) ** 2) / np.sum((t - t.mean()) ** 2)
    print(f"explore: a line on {names[b]} alone: slope {slope:.2f} per unit, R^2 on the training set {r2_one:.3f}, "
          f"which is the squared correlation {with_target[b] ** 2:.3f}")
    full = np.linalg.lstsq(np.column_stack([np.ones(N), Z]), t, rcond=None)[0]
    r2_all = 1.0 - np.sum((t - np.column_stack([np.ones(N), Z]) @ full) ** 2) / np.sum((t - t.mean()) ** 2)
    print(f"explore: all ten features: R^2 on the training set {r2_all:.3f}")

    # Correlations lie around a meaningful centre, zero, so they get a diverging
    # map: blue for negative, vermilion for positive, light grey in the middle.
    diverging = LinearSegmentedColormap.from_list("corr", [BLUE, "#e6eaed", ACCENT])
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.2), layout="constrained")

    ax = axes[0, 0]
    ax.hist(t, bins=np.arange(20, 361, 20), color=BLUE, edgecolor="white", linewidth=0.8)
    ax.axvline(t.mean(), color=ACCENT, lw=1.8, label=f"mean, {t.mean():.0f}")
    ax.axvline(np.median(t), color=INK, lw=1.4, ls=(0, (5, 2)), label=f"median, {np.median(t):.0f}")
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="upper right")
    ax.set_xlabel("progression after one year, $y$", fontsize=12, color=INK)
    ax.set_ylabel("number of patients", fontsize=12, color=INK)
    title(ax, "The target")
    tidy(ax)

    ax = axes[0, 1]
    ax.plot(X[:, b], t, ls="none", marker="o", ms=4, color=BLUE, alpha=0.75)
    xx = np.array([X[:, b].min(), X[:, b].max()])
    ax.plot(xx, bias + slope * xx, color=ACCENT, lw=1.8)
    ax.set_xlabel("body mass index, bmi", fontsize=12, color=INK)
    ax.set_ylabel("$y$", fontsize=12, color=INK)
    title(ax, f"The strongest single feature, $r$ = {with_target[b]:.2f}")
    tidy(ax)

    ax = axes[1, 0]
    pos = np.arange(10)
    values = with_target[order]
    ax.barh(pos, values, color=[ACCENT if v > 0 else BLUE for v in values], height=0.7)
    ax.axvline(0.0, color=MUTED, lw=1.0)
    ax.set_yticks(pos)
    ax.set_yticklabels([names[i] for i in order], fontsize=11, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.7, 0.7)
    ax.set_xlabel("correlation with the target", fontsize=12, color=INK)
    title(ax, "Each feature against the target")
    tidy(ax)

    ax = axes[1, 1]
    im = ax.imshow(C[:-1, :-1], cmap=diverging, vmin=-1, vmax=1)
    ax.set_xticks(pos)
    ax.set_yticks(pos)
    ax.set_xticklabels(names, fontsize=11, color=INK, rotation=45)
    ax.set_yticklabels(names, fontsize=11, color=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.ax.tick_params(colors=INK, labelsize=11)
    bar.outline.set_visible(False)
    bar.set_label("correlation", fontsize=12, color=INK)
    title(ax, "The features against each other")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def ex_diabetes(out, dpi):
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
    from sklearn.model_selection import train_test_split

    data = load_diabetes(scaled=False)
    Xraw, y, names = data.data, data.target, data.feature_names
    print(f"diabetes: {Xraw.shape[0]} patients, {Xraw.shape[1]} features: {', '.join(names)}")
    print(f"diabetes: target from {y.min():.0f} to {y.max():.0f}, mean {y.mean():.1f}, standard deviation {y.std():.1f}")
    print("diabetes: feature ranges: " + "; ".join(f"{n} {lo:.3g} to {hi:.3g}" for n, lo, hi in
                                                   zip(names, Xraw.min(axis=0), Xraw.max(axis=0))))

    X_tr, X_te, y_tr, y_te = train_test_split(Xraw, y, test_size=0.2, random_state=0)
    mean, std = X_tr.mean(axis=0), X_tr.std(axis=0)  # statistics of the training set only
    Z_tr, Z_te = (X_tr - mean) / std, (X_te - mean) / std
    N = y_tr.size
    print(f"diabetes: {N} patients for training, {y_te.size} for testing")

    alphas = np.logspace(-3, 3, 61)
    models = {
        "least squares": LinearRegression().fit(Z_tr, y_tr),
        "ridge": RidgeCV(alphas=alphas * N).fit(Z_tr, y_tr),  # scikit-learn's alpha is N * lambda
        "lasso": LassoCV(cv=5, random_state=0).fit(Z_tr, y_tr),
    }
    print(f"diabetes: ridge chooses lambda = {models['ridge'].alpha_ / N:.3g}; lasso chooses lambda = {models['lasso'].alpha_:.3g}")
    baseline = np.full_like(y_te, y_tr.mean())
    print("diabetes: the six measures on the test set")
    show("mean of the training targets", measures(y_te, baseline))
    for name, model in models.items():
        show(name, measures(y_te, model.predict(Z_te)))
    print("diabetes: R^2 on the training set: "
          + ", ".join(f"{name} {measures(y_tr, m.predict(Z_tr))['R^2']:.3f}" for name, m in models.items()))
    print("diabetes: RMS error on the test set: "
          + ", ".join(f"{name} {rms(y_te, m.predict(Z_te)):.1f}" for name, m in models.items()))
    print("diabetes: weights of the standardised features")
    print("  " + " ".join(f"{n:>7s}" for n in ["", *names]))
    for name, model in models.items():
        print(f"  {name[:7]:>7s} " + " ".join(f"{c:7.1f}" for c in model.coef_))
    kept = [n for n, c in zip(names, models["lasso"].coef_) if c != 0]
    print(f"diabetes: the lasso keeps {len(kept)} of {len(names)} features: {', '.join(kept)}")

    # A model that is too flexible for 353 patients: add every square and every
    # product of two features, 65 columns in all. Now the penalty has work to do.
    from sklearn.preprocessing import PolynomialFeatures

    expand = PolynomialFeatures(degree=2, include_bias=False).fit(X_tr)
    P_tr, P_te = expand.transform(X_tr), expand.transform(X_te)
    keep = P_tr.std(axis=0) > 0
    p_mean, p_std = P_tr[:, keep].mean(axis=0), P_tr[:, keep].std(axis=0)
    Q_tr, Q_te = (P_tr[:, keep] - p_mean) / p_std, (P_te[:, keep] - p_mean) / p_std
    big = {
        "least squares": LinearRegression().fit(Q_tr, y_tr),
        "ridge": RidgeCV(alphas=alphas * N).fit(Q_tr, y_tr),
        "lasso": LassoCV(cv=5, random_state=0, max_iter=100000).fit(Q_tr, y_tr),
    }
    print(f"diabetes: with squares and products: {Q_tr.shape[1]} features for {N} patients; "
          f"ridge chooses lambda = {big['ridge'].alpha_ / N:.3g}, lasso chooses lambda = {big['lasso'].alpha_:.3g}")
    for name, model in big.items():
        m_tr, m_te = measures(y_tr, model.predict(Q_tr)), measures(y_te, model.predict(Q_te))
        print(f"diabetes:   {name:14s} R^2 training {m_tr['R^2']:.3f}, test {m_te['R^2']:+.3f}; MAE test {m_te['MAE']:.1f}; "
              f"weights that are not zero: {int(np.sum(model.coef_ != 0))}; largest |weight| {np.abs(model.coef_).max():.1f}")
    labels = expand.get_feature_names_out(names)[keep]
    top = np.argsort(-np.abs(big["lasso"].coef_))[:6]
    print("diabetes:   the six largest lasso weights: " + ", ".join(f"{labels[i]} {big['lasso'].coef_[i]:+.1f}" for i in top))

    # The residuals of least squares: are they what Gaussian noise would give?
    ols = models["least squares"]
    r_tr = y_tr - ols.predict(Z_tr)
    r_te = y_te - ols.predict(Z_te)
    sigma = np.sqrt(np.mean(r_tr**2))
    inside = np.mean(np.abs(r_te) < 1.96 * sigma)
    skew = np.mean(r_tr**3) / sigma**3
    print(f"diabetes: sigma from the training residuals {sigma:.1f}; share of test residuals within 1.96 sigma: {inside:.3f}; "
          f"skewness of the training residuals {skew:+.2f}")
    print(f"diabetes: correlation between |residual| and prediction on training data: "
          f"{np.corrcoef(np.abs(r_tr), ols.predict(Z_tr))[0, 1]:+.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    ax = axes[0]
    pos = np.arange(len(names))
    width = 0.27
    ax.bar(pos - width, models["least squares"].coef_, width, color=BLUE, label="least squares")
    ax.bar(pos, models["ridge"].coef_, width, color=ACCENT, label="ridge")
    ax.bar(pos + width, models["lasso"].coef_, width, color=AMBER, edgecolor=AMBER_EDGE, linewidth=1.0, label="lasso")
    ax.axhline(0.0, color=MUTED, lw=1.0)
    ax.set_xticks(pos)
    ax.set_xticklabels(names, fontsize=11, color=INK)
    ax.set_ylabel("weight of the standardised feature", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="lower left")
    title(ax, "The weights of three fits")
    tidy(ax)

    ax = axes[1]
    y_hat = models["lasso"].predict(Z_te)
    ax.plot([0, 360], [0, 360], color=MUTED, lw=1.2)
    ax.plot(y_te, y_hat, ls="none", marker="o", ms=5, color=BLUE)
    ax.annotate("perfect prediction", (238, 262), fontsize=11, color=INK, rotation=38)
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 360)
    ax.set_aspect("equal")
    ax.set_xlabel("measured progression $y$", fontsize=12, color=INK)
    ax.set_ylabel("predicted $\\hat y$, lasso", fontsize=12, color=INK)
    title(ax, f"The {y_te.size} test patients")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def spread(values, gap):
    """Positions for labels: the values, pushed apart until neighbours are at least a gap apart."""
    order = np.argsort(values)
    pos = np.array(values, dtype=float)[order]
    for _ in range(200):
        moved = False
        for i in range(len(pos) - 1):
            short = gap - (pos[i + 1] - pos[i])
            if short > 1e-9:
                pos[i] -= short / 2.0
                pos[i + 1] += short / 2.0
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


def ex_path(out, dpi):
    """The regularisation paths of the lasso and of ridge on the diabetes data."""
    from sklearn.datasets import load_diabetes
    from sklearn.linear_model import LassoCV, RidgeCV, lasso_path
    from sklearn.model_selection import train_test_split

    data = load_diabetes(scaled=False)
    names = list(data.feature_names)
    X_tr, _, y_tr, _ = train_test_split(data.data, data.target, test_size=0.2, random_state=0)
    Z = (X_tr - X_tr.mean(axis=0)) / X_tr.std(axis=0)
    yc = y_tr - y_tr.mean()
    N = len(yc)

    lams, lasso_w, _ = lasso_path(Z, yc, alphas=np.logspace(2, -2, 200))
    lam_max = float(np.max(np.abs(Z.T @ yc)) / N)
    print(f"path: above lambda = {lam_max:.1f} every lasso weight is zero")
    entry = {name: float(lams[np.flatnonzero(w)[0]]) for name, w in zip(names, lasso_w)}
    print("path: lambda at which each feature enters the lasso model, largest first: "
          + ", ".join(f"{n} {v:.2f}" for n, v in sorted(entry.items(), key=lambda kv: -kv[1])))
    lam_cv = float(LassoCV(cv=5, random_state=0).fit(Z, y_tr).alpha_)
    at_cv = lasso_w[:, int(np.argmin(np.abs(lams - lam_cv)))]
    print(f"path: at the cross-validated lambda = {lam_cv:.3f}: {int(np.sum(at_cv != 0))} weights are not zero")
    for lam in (10.0, 3.0, 1.0):
        w = lasso_w[:, int(np.argmin(np.abs(lams - lam)))]
        print(f"path: at lambda = {lam:g} the lasso keeps " + ", ".join(n for n, v in zip(names, w) if v != 0))
    flips = [n for n, w in zip(names, lasso_w) if np.any(w > 0) and np.any(w < 0)]
    print(f"path: weights that change sign along the lasso path: {', '.join(flips) if flips else 'none'}")

    ridge_lams = np.logspace(3, -3, 200)
    ridge_w = np.array([np.linalg.solve(Z.T @ Z + N * lam * np.eye(Z.shape[1]), Z.T @ yc) for lam in ridge_lams]).T
    ridge_cv = float(RidgeCV(alphas=np.logspace(-3, 3, 61) * N).fit(Z, y_tr).alpha_ / N)
    print(f"path: ridge, cross-validated lambda = {ridge_cv:.4f}; smallest |weight| at lambda = 1000: "
          f"{np.abs(ridge_w[:, 0]).min():.3f}")

    # Ten lines are too many colours. Vermilion for the three features that all
    # models agree on, blue for the correlated pair they disagree on, ink for the rest.
    colour = {n: INK for n in names} | {"bmi": ACCENT, "s5": ACCENT, "bp": ACCENT, "s1": BLUE, "s2": BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), layout="constrained", sharey=True)
    for ax, grid, W, chosen, name, left in ((axes[0], lams, lasso_w, lam_cv, "Lasso", 1e-2),
                                            (axes[1], ridge_lams, ridge_w, ridge_cv, "Ridge", 1e-3)):
        start = W[:, np.argmin(grid)]
        where = spread(start, 4.3)
        for n, w, y_label in zip(names, W, where):
            ax.plot(grid, w, color=colour[n], lw=1.8 if colour[n] != INK else 1.2)
            ax.annotate(n, (left, y_label), xytext=(-5, 0), textcoords="offset points", ha="right", va="center",
                        fontsize=11, color=colour[n], annotation_clip=False)
        ax.axhline(0.0, color=MUTED, lw=1.0)
        ax.axvline(chosen, color=MUTED, lw=1.2, ls=(0, (4, 2)))
        ax.annotate("chosen by\ncross-validation", (chosen, -30), xytext=(6, 0), textcoords="offset points",
                    fontsize=11, color=INK, va="center")
        ax.set_xscale("log")
        ax.set_xlim(left, grid.max())
        ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
        ax.tick_params(axis="y", pad=30)
        title(ax, f"{name}: every weight against the penalty")
        tidy(ax)
    axes[0].set_ylabel("weight of the standardised feature", fontsize=12, color=INK)
    axes[0].set_ylim(-36, 42)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def ex_groups(out, dpi):
    """One model for all patients, or one for each of the two values of the sex column?"""
    from scipy import stats
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    data = load_diabetes(scaled=False)
    names = list(data.feature_names)
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.2, random_state=0)
    mean, std = X_tr.mean(axis=0), X_tr.std(axis=0)
    Z_tr, Z_te = (X_tr - mean) / std, (X_te - mean) / std
    rest = [i for i, n in enumerate(names) if n != "sex"]  # the nine other features
    g_tr, g_te = X_tr[:, 1], X_te[:, 1]

    def ols(Z, y):
        """Least squares with a bias. Returns the weights, their standard errors and the residual sum of squares."""
        A = np.column_stack([np.ones(len(y)), Z])
        w = np.linalg.lstsq(A, y, rcond=None)[0]
        rss = float(np.sum((y - A @ w) ** 2))
        se = np.sqrt(rss / (len(y) - A.shape[1]) * np.diag(np.linalg.inv(A.T @ A)))
        return w, se, rss

    def predict(w, Z):
        return w[0] + Z @ w[1:]

    for code in (1, 2):
        tr, te = g_tr == code, g_te == code
        print(f"groups: sex = {code}: {int(tr.sum())} training and {int(te.sum())} test patients; "
              f"target mean {y_tr[tr].mean():.1f}, standard deviation {y_tr[tr].std():.1f}; "
              + ", ".join(f"{names[i]} {X_tr[tr, i].mean():.1f}" for i in (0, 2, 3, 6, 8)))
    t, p = stats.ttest_ind(y_tr[g_tr == 1], y_tr[g_tr == 2], equal_var=False)
    print(f"groups: difference of the mean targets: t = {t:.2f}, p = {p:.2f}")

    w_all, se_all, rss_all = ols(Z_tr, y_tr)  # ten features, the sex column among them
    fits = {code: ols(Z_tr[g_tr == code][:, rest], y_tr[g_tr == code]) for code in (1, 2)}
    rss_split = fits[1][2] + fits[2][2]
    n, p_all, p_split = len(y_tr), 11, 20
    F = ((rss_all - rss_split) / (p_split - p_all)) / (rss_split / (n - p_split))
    p_value = float(stats.f.sf(F, p_split - p_all, n - p_split))
    tss = float(np.sum((y_tr - y_tr.mean()) ** 2))
    print(f"groups: training: one model, {p_all} parameters, R^2 = {1 - rss_all / tss:.3f}; two models, {p_split} parameters, "
          f"R^2 = {1 - rss_split / tss:.3f}")
    print(f"groups: F test for the nine extra parameters: F = {F:.2f}, p = {p_value:.3f}")

    print("groups: weights of the nine shared features, with standard errors")
    print("  " + " ".join(f"{names[i]:>12s}" for i in rest))
    for code in (1, 2):
        w, se, _ = fits[code]
        print(f"  sex = {code}  " + " ".join(f"{a:6.1f} ±{b:4.1f}" for a, b in zip(w[1:], se[1:])))
    z = (fits[1][0][1:] - fits[2][0][1:]) / np.sqrt(fits[1][1][1:] ** 2 + fits[2][1][1:] ** 2)
    print("  difference in standard errors: " + " ".join(f"{names[i]} {v:+.1f}" for i, v in zip(rest, z)))
    print(f"groups: biases {fits[1][0][0]:.1f} and {fits[2][0][0]:.1f}")

    pred_all = predict(w_all, Z_te)
    pred_split = np.where(g_te == 1, predict(fits[1][0], Z_te[:, rest]), predict(fits[2][0], Z_te[:, rest]))
    print("groups: the six measures on the test set")
    show("one model for all", measures(y_te, pred_all))
    show("one model per group", measures(y_te, pred_split))
    for code in (1, 2):
        te = g_te == code
        print(f"groups: test patients with sex = {code}: MAE {np.abs(y_te[te] - pred_all[te]).mean():.1f} with one model, "
              f"{np.abs(y_te[te] - pred_split[te]).mean():.1f} with their own")

    # How often would a random split into two groups of these sizes do as well?
    # The yardstick is one model on the nine features, which knows nothing of
    # the sex column, so that a random label and the real one start level.
    rss_nine = ols(Z_tr[:, rest], y_tr)[2]
    gain = rss_nine - rss_split
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(2000):
        fake = rng.permutation(g_tr)
        gains.append(rss_nine - sum(ols(Z_tr[fake == c][:, rest], y_tr[fake == c])[2] for c in (1, 2)))
    gains = np.array(gains)
    print(f"groups: one model on the nine features: R^2 = {1 - rss_nine / tss:.3f}")
    print(f"groups: drop of the training sum of squares when that model is split in two: by sex {gain:.0f} "
          f"({100 * gain / rss_nine:.1f}%); by 2000 random splits: median {np.median(gains):.0f}, "
          f"95th percentile {np.percentile(gains, 95):.0f}, largest {gains.max():.0f}; "
          f"share of random splits that do as well: {np.mean(gains >= gain):.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    ax = axes[0]
    pos = np.arange(len(rest))
    for code, colour, marker, shift in ((1, BLUE, "o", -0.14), (2, ACCENT, "s", 0.14)):
        w, se, _ = fits[code]
        ax.errorbar(pos + shift, w[1:], yerr=se[1:], ls="none", marker=marker, ms=6, color=colour, capsize=3,
                    label=f"sex = {code}")
    ax.axhline(0.0, color=MUTED, lw=1.0)
    ax.set_xticks(pos)
    ax.set_xticklabels([names[i] for i in rest], fontsize=11, color=INK)
    ax.set_ylabel("weight of the standardised feature", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="lower left")
    title(ax, "The weights of the two models")
    tidy(ax)

    ax = axes[1]
    bmi = X_tr[:, 2]
    xx = np.array([bmi.min(), bmi.max()])
    for code, colour, marker, dash in ((1, BLUE, "o", "-"), (2, ACCENT, "s", (0, (5, 2)))):
        sel = g_tr == code
        ax.plot(bmi[sel], y_tr[sel], ls="none", marker=marker, ms=4, color=colour, alpha=0.6)
        s = np.sum((bmi[sel] - bmi[sel].mean()) * (y_tr[sel] - y_tr[sel].mean())) / np.sum((bmi[sel] - bmi[sel].mean()) ** 2)
        ax.plot(xx, y_tr[sel].mean() + s * (xx - bmi[sel].mean()), color=colour, lw=1.8, ls=dash)
        print(f"groups: line on bmi alone for sex = {code}: slope {s:.2f}")
    ax.set_xlabel("body mass index, bmi", fontsize=12, color=INK)
    ax.set_ylabel("$y$", fontsize=12, color=INK)
    title(ax, "One feature, a line for each group")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def ex_variance(out=None, dpi=None, n_sets=300, n=40, noise=0.25, seed=5):
    rng = np.random.default_rng(seed)
    x_grid = np.linspace(0.2, 5.8, 60)
    truth = curve(x_grid)
    lam = float(np.exp(-9.0))
    models = {
        "degree 1": (1, None),
        "degree 5": (5, None),
        "degree 12": (12, None),
        "degree 12 with ridge, ln lambda = -9": (12, lam),
    }
    preds = {name: [] for name in models}
    for _ in range(n_sets):
        x = np.sort(rng.uniform(0.0, 6.0, n))
        y = curve(x) + noise * rng.standard_normal(n)
        for name, (M, penalty) in models.items():
            Phi = poly_design(x, M)
            w = fit_least_squares(Phi, y) if penalty is None else fit_ridge(Phi, y, penalty)
            preds[name].append(poly_design(x_grid, M) @ w)
    print(f"variance: {n_sets} data sets of {n} points, noise variance {noise**2:.4f}")
    # A polynomial of high degree is least reliable near the ends of the data,
    # so the averages are taken over the middle of the range and over all of it.
    inner = (x_grid > 1.0) & (x_grid < 5.0)
    for name, p in preds.items():
        p = np.array(p)
        gap2 = (p.mean(axis=0) - truth) ** 2
        var = p.var(axis=0)
        print(f"variance: {name:38s} for 1 < x < 5: bias^2 = {gap2[inner].mean():.4f}, variance = {var[inner].mean():.4f}, "
              f"sum with the noise = {gap2[inner].mean() + var[inner].mean() + noise**2:.4f}; "
              f"for all x: bias^2 = {gap2.mean():.4f}, variance = {var.mean():.4f}")


def make_data(kind, seed, n=60, n_test=2000, p=40):
    """Three sources of data with 40 features, built so that the truth is known.

    sparse: five features matter, 35 do not.
    dense:  all forty matter a little.
    groups: three groups of five near-copies of a hidden quantity matter, 25 do not.
    """
    rng = np.random.default_rng(seed)
    w = np.zeros(p)
    if kind == "sparse":
        w[:5] = [3.0, -2.0, 2.0, -1.5, 1.0]
    elif kind == "dense":
        w[:] = 0.4 * np.where(np.arange(p) % 2 == 0, 1.0, -1.0)
    else:
        w[0:5], w[5:10], w[10:15] = 0.4, -0.3, 0.2

    def draw(m):
        F = rng.standard_normal((m, p))
        if kind == "groups":
            z = rng.standard_normal((m, 3))
            for g in range(3):
                F[:, 5 * g:5 * g + 5] = z[:, [g]] + 0.2 * rng.standard_normal((m, 5))
        return F, F @ w + rng.standard_normal(m)

    X, y = draw(n)
    X_te, y_te = draw(n_test)
    return X, y, X_te, y_te, w


def ex_penalties(out, dpi, repeats=50):
    import warnings

    from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression, RidgeCV

    warnings.simplefilter("ignore")
    grid = np.logspace(-3, 3, 31)

    def fit_all(X, y):
        return {
            "least squares": LinearRegression().fit(X, y),
            "ridge": RidgeCV(alphas=grid * len(y)).fit(X, y),
            "lasso": LassoCV(cv=5, max_iter=100000).fit(X, y),
            "elastic net": ElasticNetCV(l1_ratio=0.5, cv=5, max_iter=100000).fit(X, y),
            "elastic net, mix by CV": ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9, 1.0], cv=5, max_iter=100000).fit(X, y),
        }

    kinds = {"sparse": "Few features matter", "dense": "All matter a little", "groups": "Correlated groups"}
    results = {}
    for kind in kinds:
        rows, mixes = {}, []
        for seed in range(repeats):
            X, y, X_te, y_te, w = make_data(kind, seed)
            relevant = w != 0
            for name, model in fit_all(X, y).items():
                kept = model.coef_ != 0
                rows.setdefault(name, []).append((
                    rms(y_te, model.predict(X_te)), np.sum(kept & relevant), np.sum(kept & ~relevant),
                    np.all(kept[:5]), np.std(model.coef_[:5]), np.sqrt(np.mean((model.coef_ - w) ** 2))))
                if name == "elastic net, mix by CV":
                    mixes.append(model.l1_ratio_)
        results[kind] = {name: np.mean(np.array(r, dtype=float), axis=0) for name, r in rows.items()}
        results[kind]["relevant"] = int(relevant.sum())
        print(f"penalties: {kind}: {int(relevant.sum())} of 40 features matter; averages over {repeats} data sets")
        for name, m in results[kind].items():
            if name == "relevant":
                continue
            print(f"penalties:   {name:24s} test RMS {m[0]:.3f}; relevant kept {m[1]:5.2f}; others kept {m[2]:5.2f}; "
                  f"all of the first five kept {m[3]:.2f}; spread of the first five weights {m[4]:.3f}; "
                  f"RMS error of the weights {m[5]:.3f}")
        print(f"penalties:   mix chosen by CV: " + ", ".join(
            f"{v:g} in {int(np.sum(np.array(mixes) == v))}" for v in (0.1, 0.5, 0.9, 1.0)))

    methods = ("least squares", "ridge", "lasso", "elastic net")
    colours = {"least squares": MUTED, "ridge": AMBER, "lasso": BLUE, "elastic net": ACCENT}
    ticks = ["least\nsquares", "ridge", "lasso", "elastic\nnet"]
    pos = np.arange(len(methods))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.4), layout="constrained", sharey="row")
    for k, (kind, heading) in enumerate(kinds.items()):
        res = results[kind]
        # Top: the error on new data. No method can get below the noise, which is 1.
        ax = axes[0, k]
        for i, name in enumerate(methods):
            edge = AMBER_EDGE if name == "ridge" else "none"
            ax.bar(i, res[name][0], 0.62, color=colours[name], edgecolor=edge, linewidth=1.0)
            ax.annotate(f"{res[name][0]:.2f}", (i, res[name][0] + 0.03), ha="center", fontsize=11, color=INK)
        ax.axhline(1.0, color=INK, lw=1.0, ls=(0, (1, 2)))
        ax.set_xticks(pos)
        ax.set_xticklabels([])
        ax.set_xlim(-0.6, 4.6)  # room on the right for the labels of the two reference lines
        ax.set_ylim(0.0, 2.2)
        title(ax, heading)
        tidy(ax)
        # Bottom: how many features each model keeps. Full colour: features that matter. Pale: features that do not.
        ax = axes[1, k]
        for i, name in enumerate(methods):
            edge = AMBER_EDGE if name == "ridge" else "none"
            ax.bar(i, res[name][1], 0.62, color=colours[name], edgecolor=edge, linewidth=1.0)
            ax.bar(i, res[name][2], 0.62, bottom=res[name][1], color=colours[name], alpha=0.3,
                   edgecolor=edge, linewidth=1.0)
        ax.axhline(res["relevant"], color=INK, lw=1.0, ls=(0, (5, 2)))
        ax.annotate(f"{res['relevant']}\nmatter", (4.55, res["relevant"] + 1.0), ha="right", fontsize=11, color=INK)
        ax.set_xticks(pos)
        ax.set_xticklabels(ticks, fontsize=11, color=INK)
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(0, 48)
        tidy(ax)
    axes[0, 0].set_ylabel("error on new data (RMS)", fontsize=12, color=INK)
    axes[1, 0].set_ylabel("features kept, out of 40", fontsize=12, color=INK)
    axes[0, 2].annotate("the\nnoise", (4.55, 1.04), ha="right", fontsize=11, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def mixed_data(seed=23, n=40, p=20):
    """One data set with all three kinds of feature at once.

    x1 to x3:   near-copies of one hidden quantity, each with a true weight of 1.
    x4 to x8:   independent features that matter, with weights 2, -1.5, 1, -0.7, 0.5.
    x9 to x20:  independent features that do not matter.
    """
    rng = np.random.default_rng(seed)
    w = np.zeros(p)
    w[0:3] = 1.0
    w[3:8] = [2.0, -1.5, 1.0, -0.7, 0.5]
    X = rng.standard_normal((n, p))
    X[:, 0:3] = rng.standard_normal((n, 1)) + 0.15 * rng.standard_normal((n, 3))
    return X, X @ w + rng.standard_normal(n), w


def ex_onedataset(out, dpi):
    import warnings

    from matplotlib.lines import Line2D
    from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV, enet_path

    warnings.simplefilter("ignore")
    X, y, w = mixed_data()
    N, P = X.shape
    Xc, yc = X - X.mean(axis=0), y - y.mean()
    grid = np.logspace(-3, 3, 31)
    chosen = {
        "ridge": RidgeCV(alphas=grid * N).fit(X, y),
        "lasso": LassoCV(cv=5, max_iter=100000).fit(X, y),
        "elastic net": ElasticNetCV(l1_ratio=0.5, cv=5, max_iter=100000).fit(X, y),
    }
    lam = {"ridge": chosen["ridge"].alpha_ / N, "lasso": chosen["lasso"].alpha_, "elastic net": chosen["elastic net"].alpha_}

    lams = np.logspace(-3, 1, 300)
    lams_ridge = np.logspace(-3, 3, 300)
    paths = {
        "lasso": (lams, enet_path(Xc, yc, l1_ratio=1.0, alphas=lams, tol=1e-9, max_iter=200000)[1].T[::-1]),
        "ridge": (lams_ridge, np.array([np.linalg.solve(Xc.T @ Xc + N * v * np.eye(P), Xc.T @ yc) for v in lams_ridge])),
        "elastic net": (lams, enet_path(Xc, yc, l1_ratio=0.5, alphas=lams, tol=1e-9, max_iter=200000)[1].T[::-1]),
    }

    corr = np.corrcoef(X[:, :3], rowvar=False)
    print(f"onedataset: correlations inside the group: {corr[0, 1]:.2f}, {corr[0, 2]:.2f}, {corr[1, 2]:.2f}")
    print("onedataset: chosen lambda: " + ", ".join(f"{name} {v:.3f}" for name, v in lam.items()))
    print("onedataset: feature   true  ridge  lasso  elastic net")
    for j in range(P):
        print(f"onedataset: x{j + 1:<8d}{w[j]:5.2f} " + " ".join(f"{chosen[name].coef_[j]:6.2f}" for name in chosen))
    for name, model in chosen.items():
        c = model.coef_
        print(f"onedataset: {name:12s} group members kept {int(np.sum(c[:3] != 0))} of 3; independent kept "
              f"{int(np.sum(c[3:8] != 0))} of 5; noise features kept {int(np.sum(c[8:] != 0))} of 12; "
              f"RMS error of the weights {np.sqrt(np.mean((c - w) ** 2)):.3f}")

    colours = {"lasso": BLUE, "ridge": AMBER_EDGE, "elastic net": ACCENT}  # a thin amber line needs the darker tone
    fig, axes = plt.subplot_mosaic([["lasso", "ridge", "elastic net"], ["bars", "bars", "bars"]],
                                   figsize=(10.5, 7.8), layout="constrained", height_ratios=[1.0, 0.95])
    heads = {"lasso": "(A) Lasso", "ridge": "(B) Ridge", "elastic net": "(C) Elastic net, $\\alpha$ = 0.5"}
    for name, (grid_l, path) in paths.items():
        ax = axes[name]
        ax.plot(grid_l, path[:, 8:], color=MUTED, lw=0.9)
        ax.plot(grid_l, path[:, 3:8], color=colours[name], lw=1.3, ls=(0, (4, 2)))
        ax.plot(grid_l, path[:, 0:3], color=colours[name], lw=2.0)
        ax.axvline(lam[name], color=INK, lw=1.0, ls=(0, (1, 2)))
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xscale("log")
        ax.set_xlim(grid_l[0], grid_l[-1])
        ax.set_ylim(-1.9, 4.3)  # the band above the curves holds the legend and the notes
        ax.set_yticks([-1, 0, 1, 2, 3])
        ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
        title(ax, heads[name])
        tidy(ax)
    axes["lasso"].set_ylabel("weight", fontsize=12, color=INK)
    for name in ("ridge", "elastic net"):
        axes[name].set_yticklabels([])
    handles = [Line2D([], [], color=INK, lw=2.0), Line2D([], [], color=INK, lw=1.3, ls=(0, (4, 2))),
               Line2D([], [], color=MUTED, lw=0.9)]
    axes["ridge"].legend(handles, ["correlated group", "independent, matter", "do not matter"], frameon=False,
                         fontsize=11, labelcolor=INK, loc="upper right", handlelength=2.4)
    arrow = dict(arrowstyle="->", color=INK, lw=0.9)
    group = {name: chosen[name].coef_[:3] for name in chosen}
    axes["lasso"].annotate("the group is split,\none member is zero", (lam["lasso"] * 1.15, group["lasso"].max() + 0.04),
                           (0.2, 3.25), fontsize=11, color=INK, arrowprops=arrow)
    axes["lasso"].annotate("useless\nfeatures:\nexactly zero", (0.45, -0.03), (1.4e-3, -1.62),
                           fontsize=11, color=INK, arrowprops=arrow)
    axes["ridge"].annotate("all weights\nshrink, none is\nexactly zero", (40.0, -0.04), (3.5, -1.75),
                           fontsize=11, color=INK, arrowprops=arrow)
    axes["elastic net"].annotate("the group\nstays together", (0.75, 0.84), (0.4, 3.25),
                                 fontsize=11, color=INK, arrowprops=arrow)

    # (D) The weights at the chosen lambda, next to the true ones.
    ax = axes["bars"]
    pos = np.arange(P)
    width = 0.26
    fills = {"ridge": AMBER, "lasso": BLUE, "elastic net": ACCENT}
    for k, name in enumerate(("ridge", "lasso", "elastic net")):
        ax.bar(pos + (k - 1) * width, chosen[name].coef_, width, color=fills[name], label=name,
               edgecolor=AMBER_EDGE if name == "ridge" else "none", linewidth=1.0)
    ax.hlines(w, pos - 0.45, pos + 0.45, color=INK, lw=2.0, label="true weight", zorder=4)
    ax.axhline(0, color=MUTED, lw=1.0)
    for edge in (2.5, 7.5):
        ax.axvline(edge, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    ax.set_ylim(-1.9, 3.2)
    for x_mid, text in ((1.0, "correlated group"), (5.0, "independent, matter"), (13.5, "do not matter")):
        ax.annotate(text, (x_mid, 3.1), ha="center", va="top", fontsize=11, color=INK)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"$x_{{{j + 1}}}$" for j in pos], fontsize=11, color=INK)
    ax.set_xlim(-0.6, P - 0.4)
    ax.set_ylabel("weight", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="lower right", ncol=4)
    ax.annotate("the lasso drops $x_3$\nand loads $x_2$", (2.0, -0.04), (0.2, -1.35), fontsize=11, color=INK,
                arrowprops=arrow)
    ax.annotate("a weak effect,\nmissed by all three", (7.0, 0.58), (7.35, 1.5), fontsize=11, color=INK,
                arrowprops=arrow)
    ax.annotate("ridge leaves a weight on every\nfeature, also on all of these,\nwhose true weights are zero",
                (12.6, 0.95), fontsize=11, color=INK)
    title(ax, "(D) The weights at the chosen $\\lambda$, against the truth")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def ex_torch(out=None, dpi=None):
    """The models of the earlier exercises once more, in PyTorch. Needs the torch package."""
    try:
        import torch
    except ImportError:
        print("torch: PyTorch is not installed (pip install torch), so this exercise is skipped")
        return
    import warnings

    from sklearn.linear_model import ElasticNet, ElasticNetCV, Lasso, LassoCV, RidgeCV

    warnings.simplefilter("ignore")
    torch.set_default_dtype(torch.float64)

    # The line of exercises 2 to 5: the normal equations, then autograd and gradient descent.
    x, y, _, _ = line_data()
    Xt, yt = torch.tensor(design(x)), torch.tensor(y)
    print("torch: normal equations:", torch.linalg.solve(Xt.T @ Xt, Xt.T @ yt).numpy().round(4))
    Zt = torch.tensor(design((x - x.mean()) / x.std()))
    wt = torch.zeros(2, requires_grad=True)
    (((Zt @ wt - yt) ** 2).mean() / 2).backward()
    by_hand = Zt.T @ (Zt @ wt.detach() - yt) / len(yt)
    print("torch: gradient at zero, autograd", wt.grad.numpy().round(4), "and by the formula", by_hand.numpy().round(4))

    def fit_line(loss_of, optimiser_of, steps, decay=None):
        wt = torch.zeros(2, requires_grad=True)
        optimiser = optimiser_of([wt])
        shrink = torch.optim.lr_scheduler.ExponentialLR(optimiser, gamma=decay) if decay else None
        for _ in range(steps):
            loss = loss_of(Zt @ wt)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            if shrink:
                shrink.step()
        slope = wt[1].item() / x.std()
        return wt[0].item() - slope * x.mean(), slope

    bias, slope = fit_line(lambda p: ((p - yt) ** 2).mean() / 2, lambda ps: torch.optim.SGD(ps, lr=0.5), 60)
    print(f"torch: 60 steps of SGD: bias {bias:.4f}, slope {slope:.4f}")

    # The three losses of exercise 4 on the damaged targets.
    y_out = y.copy()
    y_out[:5] += 9.0
    yo = torch.tensor(y_out)
    for name, loss_of in (("squares", lambda p: ((p - yo) ** 2).mean()), ("absolute", lambda p: (p - yo).abs().mean()),
                          ("relative", lambda p: ((p - yo).abs() / yo.abs()).mean())):
        bias, slope = fit_line(loss_of, lambda ps: torch.optim.Adam(ps, lr=0.05), 4000, decay=0.998)
        print(f"torch: loss {name:9s} bias {bias:.3f}, slope {slope:.3f}")

    # The three penalties on the data set of exercise 14.
    X, y, _ = mixed_data()
    N = len(y)
    grid = np.logspace(-3, 3, 31)
    ridge = RidgeCV(alphas=grid * N).fit(X, y)
    lam_r = ridge.alpha_ / N
    lam_l = LassoCV(cv=5, max_iter=100000).fit(X, y).alpha_
    lam_e = ElasticNetCV(l1_ratio=0.5, cv=5, max_iter=100000).fit(X, y).alpha_
    Xc, yc = torch.tensor(X - X.mean(axis=0)), torch.tensor(y - y.mean())
    step_size = 1.0 / torch.linalg.eigvalsh(Xc.T @ Xc / N).max().item()

    def train(penalty=None, weight_decay=0.0, steps=5000):
        wt = torch.zeros(X.shape[1], requires_grad=True)
        optimiser = torch.optim.SGD([wt], lr=step_size, weight_decay=weight_decay)
        for _ in range(steps):
            loss = ((Xc @ wt - yc) ** 2).mean() / 2
            if penalty is not None:
                loss = loss + penalty(wt)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        return wt.detach()

    def train_prox(lam, mix=1.0, steps=20000):
        wt = torch.zeros(X.shape[1], requires_grad=True)
        for _ in range(steps):
            grad, = torch.autograd.grad(((Xc @ wt - yc) ** 2).mean() / 2, wt)
            with torch.no_grad():
                moved = wt - step_size * grad
                soft = torch.sign(moved) * torch.clamp(moved.abs() - step_size * lam * mix, min=0.0)
                wt.copy_(soft / (1.0 + step_size * lam * (1.0 - mix)))
        return wt.detach()

    w_ridge = torch.tensor(ridge.coef_)
    print(f"torch: ridge, lambda = {lam_r:.3f}: largest difference from scikit-learn, penalty in the loss "
          f"{(train(penalty=lambda v: lam_r / 2 * (v ** 2).sum()) - w_ridge).abs().max().item():.0e}, weight decay "
          f"{(train(weight_decay=lam_r) - w_ridge).abs().max().item():.0e}")
    w_lasso = torch.tensor(Lasso(alpha=lam_l, tol=1e-13, max_iter=10**7).fit(X, y).coef_)
    gone = w_lasso == 0
    in_loss = train(penalty=lambda v: lam_l * v.abs().sum())
    print(f"torch: lasso, lambda = {lam_l:.3f}: scikit-learn sets {int(gone.sum())} weights to zero; with the penalty in the "
          f"loss {int((in_loss == 0).sum())} are zero, and those {int(gone.sum())} lie between "
          f"{in_loss[gone].min().item():.3f} and {in_loss[gone].max().item():.3f}")
    w_prox = train_prox(lam_l)
    print(f"torch: lasso with the soft threshold: {int((w_prox == 0).sum())} zeros, the same features "
          f"{bool(((w_prox == 0) == gone).all())}, largest difference {(w_prox - w_lasso).abs().max().item():.0e}")
    w_enet = torch.tensor(ElasticNet(alpha=lam_e, l1_ratio=0.5, tol=1e-13, max_iter=10**7).fit(X, y).coef_)
    w_prox = train_prox(lam_e, mix=0.5)
    print(f"torch: elastic net with the soft threshold: {int((w_prox == 0).sum())} zeros, the same features "
          f"{bool(((w_prox == 0) == (w_enet == 0)).all())}, largest difference {(w_prox - w_enet).abs().max().item():.0e}")


FIGURES = {
    "line": (None, ex_line),
    "losses": ("ml-linreg-ex-losses.png", ex_losses),
    "descent": ("ml-linreg-ex-descent.png", ex_descent),
    "degree": ("ml-linreg-ex-degree.png", ex_degree),
    "ridge": ("ml-linreg-ex-ridge.png", ex_ridge),
    "explore": ("ml-linreg-ex-explore.png", ex_explore),
    "diabetes": ("ml-linreg-ex-diabetes.png", ex_diabetes),
    "path": ("ml-linreg-ex-path.png", ex_path),
    "groups": ("ml-linreg-ex-groups.png", ex_groups),
    "variance": (None, ex_variance),
    "penalties": ("ml-linreg-ex-penalties.png", ex_penalties),
    "onedataset": ("ml-linreg-ex-penalty-paths.png", ex_onedataset),
    "torch": (None, ex_torch),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", choices=sorted(FIGURES), default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for key, (name, draw) in FIGURES.items():
        if args.only and key != args.only:
            continue
        if name is None:
            draw()
            continue
        out = args.out_dir / name
        draw(out, args.dpi)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
