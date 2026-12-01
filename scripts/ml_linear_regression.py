"""
scripts/ml_linear_regression.py

Motivation
----------
Figures and numbers for the blog post "Machine learning notes, part 2: linear
regression". The goal is to show, on data small enough to check by hand, every
step of the post: the two ways of minimising the squared error, what basis
functions add, how overfitting appears and how regularisation removes it, and
where the error of a fitted model comes from. It is pursued with plain NumPy
for everything that has a closed form, and with scikit-learn only for the
lasso, which has none.

What it measures
----------------
* problem:        a schematic of the task: a training set, the line fitted to
                  it, one residual, and a test set with one prediction.
* plane:          the model for one feature, a line, next to the model for
                  two features, a plane, each with its residuals.
* losses:         one poor line through five points, scored by the sum of the
                  residuals, of their absolute values and of their squares.
* measures:       the least-squares line of the same five points, reported as
                  mean absolute error, mean relative error and R^2.
* spaces:         the same points with three candidate lines in data space,
                  and the same three candidates as points in parameter space,
                  on the contours of the loss.
* step:           gradient descent on a one-dimensional bowl: the walk from an
                  initial weight, and the direction of a step on either side
                  of the minimum.
* rates:          the first steps on J(theta) = theta^2 for a learning rate
                  that is too small, about right, and too large.
* convexity:      the chord test on a convex and a non-convex function, and
                  gradient descent with and without momentum on the second.
* descent:        a straight-line fit by gradient descent, in data space and
                  in parameter space, against the solution of the normal
                  equations, and the loss for three learning rates.
* polynomial:     polynomials of order 0, 1, 3 and 9 fitted to 10 noisy points
                  of sin(2 pi x), and the training and test error for every
                  order from 0 to 9.
* regularisation: the order-9 polynomial with an L2 penalty, for a weak and a
                  strong penalty, and both errors against ln(lambda).
* pairs:          the simulated data of the next figure before any fit: the
                  target against each of its 12 features, of which 3 matter.
* correlations:   the same data as a matrix of correlations between the 12
                  features and the target.
* paths:          the weights of a ridge and a lasso fit against the strength
                  of the penalty, on data where only 3 of 12 features matter,
                  and the shrinkage each penalty applies to a single weight.
* elasticnet:     the lasso, ridge and the elastic net on data with two groups
                  of strongly correlated features: the three constraint
                  regions, the weights on one data set, and averages over 200.
* enpaths:        the regularisation path of the elastic net on the same data,
                  for three values of the mixing parameter.
* constraint:     the constraint regions of the lasso (a diamond) and of ridge
                  (a disc) for two weights, with the contours of a squared
                  error and the point where the lowest contour touches each.
* bias-variance:  100 data sets of 25 points, each fitted with 24 Gaussian
                  basis functions at three penalties; the individual fits,
                  their average, and bias^2, variance and test error against
                  ln(lambda).

Throughout, the loss is J(w) = 1/(2N) ||Xw - y||^2 + lambda R(w), with
R(w) = 1/2 ||w||^2 for ridge and R(w) = ||w||_1 for the lasso, and the bias
weight is never penalised.

Usage
-----
    pip install -r scripts/requirements.txt
    python scripts/ml_linear_regression.py
    python scripts/ml_linear_regression.py --only polynomial
    python scripts/ml_linear_regression.py --out-dir /tmp/figs --dpi 600
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import lasso_path

INK = "#13212b"
MUTED = "#a3b1ba"
ACCENT = "#cf3e24"
# Same roles as the site figures: grey for context and reference curves, blue
# for data and for anything simulated or estimated, vermilion for the result a
# panel is about, amber for a secondary series.
BLUE = "#1a5188"
AMBER = "#efb93a"
AMBER_EDGE = "#a87412"  # amber marks need a darker edge on white
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "blog" / "posts" / "img"

NOISE = 0.3  # standard deviation of the noise added to sin(2 pi x)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def target(x):
    return np.sin(2.0 * np.pi * x)


def poly_design(x, M):
    """Design matrix with the columns 1, x, ..., x^M."""
    return np.vander(x, M + 1, increasing=True)


def gauss_design(x, centres, s):
    """A column of ones, then one Gaussian bump of width s per centre."""
    phi = np.exp(-0.5 * ((x[:, None] - centres[None, :]) / s) ** 2)
    return np.column_stack([np.ones_like(x), phi])


def fit_least_squares(X, y):
    """Minimise ||Xw - y||^2. Solved by SVD, without forming (X^T X)^-1."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def fit_ridge(X, y, lam):
    """Minimise 1/(2N) ||Xw - y||^2 + lam/2 ||w[1:]||^2.

    The penalty is written as N extra "data points" that pull each weight
    towards zero, so the same least-squares solver can be used. This is the
    solution of (X^T X + N lam D) w = X^T y, with D the identity except for a
    zero in the place of the bias, but it is much better conditioned.
    """
    N, P = X.shape
    D = np.eye(P)
    D[0, 0] = 0.0
    A = np.vstack([X, np.sqrt(N * lam) * D])
    b = np.concatenate([y, np.zeros(P)])
    return np.linalg.lstsq(A, b, rcond=None)[0]


def gradient_descent(X, y, eta, n_steps, w_init=None):
    """Batch gradient descent on J(w) = 1/(2N) ||Xw - y||^2.

    Returns every iterate, as an array of shape (n_steps + 1, P).
    """
    N, P = X.shape
    w = np.zeros(P) if w_init is None else np.array(w_init, dtype=float)
    path = np.empty((n_steps + 1, P))
    path[0] = w
    for k in range(n_steps):
        grad = X.T @ (X @ w - y) / N
        w = w - eta * grad
        path[k + 1] = w
    return path


def mse_loss(X, y, w):
    r = X @ w - y
    return 0.5 * np.mean(r**2)


def rms(X, y, w):
    return np.sqrt(np.mean((X @ w - y) ** 2))


def sine_data(n, rng, grid=True):
    x = np.linspace(0.0, 1.0, n) if grid else rng.uniform(0.0, 1.0, n)
    return x, target(x) + NOISE * rng.standard_normal(n)


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------


def tidy(ax, ticks=True):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=11)
    if not ticks:
        ax.set_xticks([])
        ax.set_yticks([])


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=13, color=INK)


def amber_points(ax, x, y, **kw):
    ax.plot(x, y, ls="none", marker="D", ms=5, mfc=AMBER, mec=AMBER_EDGE, mew=1.0, **kw)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def fig_convexity(out, dpi):
    def convex(w):
        return 0.25 * (w - 0.3) ** 2 + 0.5

    def bumpy(w):
        return 0.05 * w**4 - 0.5 * w**2 + 0.3 * w + 2.0

    def d_bumpy(w):
        return 0.2 * w**3 - w + 0.3

    w = np.linspace(-3.6, 3.6, 600)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), layout="constrained")

    # Chord test, convex: the chord between any two points stays above.
    ax = axes[0]
    a, b = -2.4, 2.9
    ax.plot(w, convex(w), color=INK, lw=1.8)
    ax.plot([a, b], [convex(a), convex(b)], color=ACCENT, lw=1.6, marker="o", ms=5)
    ax.annotate("chord stays above", (-1.3, 2.45), color=ACCENT, fontsize=12)
    title(ax, "Convex")

    # Chord test, non-convex: one chord that dips below the function.
    ax = axes[1]
    a, b = -2.0, 2.7
    ax.plot(w, bumpy(w), color=INK, lw=1.8)
    ax.plot([a, b], [bumpy(a), bumpy(b)], color=ACCENT, lw=1.6, marker="o", ms=5)
    ax.annotate("chord dips below", (-0.1, 0.55), color=ACCENT, fontsize=12)
    roots = np.roots([0.2, 0.0, -1.0, 0.3]).real
    w_global, w_local = roots.min(), roots.max()
    ax.annotate("global\nminimum", (w_global, bumpy(w_global)), (w_global + 1.0, 3.2),
                fontsize=11, color=INK, ha="center",
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("local\nminimum", (w_local, bumpy(w_local)), (w_local - 0.3, 3.2),
                fontsize=11, color=INK, ha="center",
                arrowprops=dict(arrowstyle="->", color=MUTED))
    title(ax, "Non-convex")

    # Gradient descent with and without momentum, same start, same step.
    ax = axes[2]
    eta, beta, steps, w0 = 0.1, 0.9, 400, 3.4
    plain = [w0]
    for _ in range(steps):
        plain.append(plain[-1] - eta * d_bumpy(plain[-1]))
    heavy, v = [w0], 0.0
    for _ in range(steps):
        v = beta * v - eta * d_bumpy(heavy[-1])
        heavy.append(heavy[-1] + v)
    plain, heavy = np.array(plain), np.array(heavy)
    ax.plot(w, bumpy(w), color=MUTED, lw=1.8)
    ax.plot(heavy[:60], bumpy(heavy[:60]), color=AMBER_EDGE, lw=0.6, alpha=0.7)
    amber_points(ax, heavy[:60:2], bumpy(heavy[:60:2]))
    ax.plot(plain[:60], bumpy(plain[:60]), ls="none", marker="o", ms=4, color=BLUE)
    ax.annotate("plain\ndescent", (plain[-1], bumpy(plain[-1])),
                (1.7, 3.2), fontsize=11, color=BLUE, ha="center",
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("with\nmomentum", (heavy[-1], bumpy(heavy[-1])),
                (-0.9, 3.2), fontsize=11, color=AMBER_EDGE, ha="center",
                arrowprops=dict(arrowstyle="->", color=MUTED))
    title(ax, "Descent with momentum")
    print(f"convexity: minima at w = {w_global:.3f} (global, J = {bumpy(w_global):.3f}) "
          f"and w = {w_local:.3f} (local, J = {bumpy(w_local):.3f})")
    print(f"convexity: from w0 = {w0}, eta = {eta}: plain descent ends at {plain[-1]:.3f}, "
          f"momentum (beta = {beta}) at {heavy[-1]:.3f}")

    for ax in axes:
        tidy(ax, ticks=False)
        ax.set_xlabel("w", fontsize=12, color=INK)
        ax.set_ylim(-0.25, 3.9)
    axes[0].set_ylabel("J(w)", fontsize=12, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_descent(out, dpi, seed=1):
    rng = np.random.default_rng(seed)
    N = 50
    x = rng.uniform(0.0, 2.0, N)
    y = 1.0 + 1.5 * x + 0.3 * rng.standard_normal(N)
    X = np.column_stack([np.ones(N), x])

    w_star = fit_least_squares(X, y)
    H = X.T @ X / N
    eig = np.linalg.eigvalsh(H)
    eta_max = 2.0 / eig[-1]
    eta = 0.5
    path = gradient_descent(X, y, eta, 200)
    print(f"descent: w* = ({w_star[0]:.3f}, {w_star[1]:.3f}), J(w*) = {mse_loss(X, y, w_star):.4f}")
    print(f"descent: eigenvalues of X^T X / N = {eig[0]:.3f}, {eig[1]:.3f}; "
          f"condition number {eig[1] / eig[0]:.1f}; eta must stay below {eta_max:.3f}")
    for k in (1, 2, 10, 50, 200):
        print(f"descent: eta = {eta}, step {k:3d}: w = ({path[k, 0]:.3f}, {path[k, 1]:.3f}), "
              f"J = {mse_loss(X, y, path[k]):.4f}")

    # The same fit after standardising x: the loss surface becomes round.
    xs = (x - x.mean()) / x.std()
    Xs = np.column_stack([np.ones(N), xs])
    eig_s = np.linalg.eigvalsh(Xs.T @ Xs / N)
    ws = fit_least_squares(Xs, y)

    def steps_to(Xm, w_ref, eta_, tol=1e-6):
        p = gradient_descent(Xm, y, eta_, 5000)
        err = np.linalg.norm(p - w_ref, axis=1)
        return int(np.argmax(err < tol))

    print(f"descent: steps to reach |w - w*| < 1e-6: raw x, eta = 0.5: {steps_to(X, w_star, 0.5)}; "
          f"raw x, best eta = {2 / (eig[0] + eig[1]):.3f}: {steps_to(X, w_star, 2 / (eig[0] + eig[1]))}; "
          f"standardised x (eigenvalues {eig_s[0]:.2f}, {eig_s[1]:.2f}), eta = 1: {steps_to(Xs, ws, 1.0)}")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), layout="constrained")

    # Data space: the line after a few steps, and the least-squares line.
    ax = axes[0]
    ax.scatter(x, y, s=12, color=BLUE, linewidths=0, zorder=2)
    xx = np.array([0.0, 2.0])
    shown = (0, 1, 2)
    for k in shown:
        ax.plot(xx, path[k, 0] + path[k, 1] * xx, color=MUTED, lw=1.1, zorder=1)
        ax.annotate(f"{k}", (2.02, path[k, 0] + path[k, 1] * 2.0), fontsize=10, color=INK, va="center")
    ax.plot(xx, w_star[0] + w_star[1] * xx, color=ACCENT, lw=1.8, zorder=3)
    ax.annotate("least squares", (0.05, 5.3), fontsize=11, color=ACCENT)
    ax.annotate("grey: descent after\n0, 1 and 2 steps", (0.05, 4.2), fontsize=11, color=INK)
    ax.set_xlabel("x", fontsize=12, color=INK)
    ax.set_ylabel("y", fontsize=12, color=INK)
    ax.set_xlim(-0.05, 2.2)
    ax.set_ylim(-0.3, 5.9)
    title(ax, "Data space")

    # Parameter space: contours of J, the path of the iterates, the minimum.
    ax = axes[1]
    g0, g1 = np.meshgrid(np.linspace(-0.4, 2.2, 300), np.linspace(-0.4, 2.6, 300))
    W = np.stack([g0.ravel(), g1.ravel()], axis=1)
    J = 0.5 * np.mean((W @ X.T - y) ** 2, axis=1).reshape(g0.shape)
    levels = mse_loss(X, y, w_star) + np.array([0.01, 0.05, 0.15, 0.4, 0.8, 1.5, 2.5, 4.0])
    ax.contour(g0, g1, J, levels=levels, colors=MUTED, linewidths=0.9)
    ax.plot(path[:, 0], path[:, 1], color=BLUE, lw=1.0, marker="o", ms=3)
    ax.plot(*w_star, ls="none", marker="*", ms=13, color=ACCENT, zorder=3)
    ax.annotate("start", path[0], (path[0, 0] + 0.08, path[0, 1] - 0.22), fontsize=11, color=BLUE)
    ax.annotate("normal\nequations", w_star, (w_star[0] + 0.25, w_star[1] + 0.45), fontsize=11,
                color=ACCENT, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_xlabel("$w_0$", fontsize=12, color=INK)
    ax.set_ylabel("$w_1$", fontsize=12, color=INK)
    title(ax, "Parameter space")

    # Loss against the step number for three learning rates.
    ax = axes[2]
    J_star = mse_loss(X, y, w_star)
    runs = [(0.02, (0, (1, 1.5)), "too small"), (eta, "-", "good"), (1.02 * eta_max, (0, (5, 2)), "too large")]
    for eta_k, dash, label in runs:
        p = gradient_descent(X, y, eta_k, 60)
        Jk = np.array([mse_loss(X, y, wk) for wk in p])
        ax.plot(Jk - J_star, color=BLUE, lw=1.5, ls=dash)
        print(f"descent: eta = {eta_k:.3f} ({label}): J - J* after 60 steps = {Jk[-1] - J_star:.3g}")
    ax.set_yscale("log")
    ax.set_ylim(1e-5, 3e2)
    ax.set_xlabel("step", fontsize=12, color=INK)
    ax.set_ylabel("$J(w) - J(w^*)$", fontsize=12, color=INK)
    ax.annotate(f"$\\eta$ = {1.02 * eta_max:.2f}", (33, 40), fontsize=11, color=INK)
    ax.annotate("$\\eta$ = 0.02", (40, 0.42), fontsize=11, color=INK)
    ax.annotate("$\\eta$ = 0.5", (33, 2.5e-4), fontsize=11, color=INK)
    title(ax, "Three learning rates")

    for ax in axes:
        tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def polynomial_data(seed):
    rng = np.random.default_rng(seed)
    x, y = sine_data(10, rng)
    x_test, y_test = sine_data(100, rng)
    return x, y, x_test, y_test


def fig_polynomial(out, dpi, seed=31):
    x, y, x_test, y_test = polynomial_data(seed)
    xx = np.linspace(0.0, 1.0, 400)
    orders = (0, 1, 3, 9)

    fig = plt.figure(figsize=(10.5, 5.2), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.15])
    for i, M in enumerate(orders):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        w = fit_least_squares(poly_design(x, M), y)
        ax.plot(xx, target(xx), color=MUTED, lw=2.0)
        ax.plot(xx, poly_design(xx, M) @ w, color=ACCENT, lw=1.6)
        ax.scatter(x, y, s=22, color=BLUE, linewidths=0, zorder=3)
        ax.set_ylim(-1.7, 1.7)
        ax.set_xlim(-0.03, 1.03)
        title(ax, f"M = {M}")
        tidy(ax)
        ax.set_xticks([0, 1])
        ax.set_yticks([-1, 0, 1])
        print(f"polynomial: M = {M}: w = " + ", ".join(f"{v:.2f}" for v in w))

    ax = fig.add_subplot(gs[:, 2])
    Ms = np.arange(10)
    train = [rms(poly_design(x, M), y, fit_least_squares(poly_design(x, M), y)) for M in Ms]
    test = [rms(poly_design(x_test, M), y_test, fit_least_squares(poly_design(x, M), y)) for M in Ms]
    ax.plot(Ms, train, color=BLUE, lw=1.4, marker="o", ms=5)
    ax.plot(Ms, test, color=ACCENT, lw=1.4, marker="s", ms=5)
    ax.axhline(NOISE, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    ax.annotate("noise level", (0.1, NOISE + 0.015), fontsize=11, color=INK)
    ax.annotate("training", (6.2, train[6] + 0.05), fontsize=12, color=BLUE)
    ax.annotate("test", (6.6, test[7] + 0.12), fontsize=12, color=ACCENT)
    ax.set_ylim(0, 1.0)
    ax.set_xticks(Ms)
    ax.set_xlabel("order M", fontsize=12, color=INK)
    ax.set_ylabel("root-mean-square error", fontsize=12, color=INK)
    title(ax, "Error against the order")
    tidy(ax)
    for M in Ms:
        print(f"polynomial: M = {M}: RMS train {train[M]:.3f}, test {test[M]:.3f}")

    # More data cures the same model: order 9 with 15 and with 100 points.
    for n in (15, 100):
        rng = np.random.default_rng(seed + n)
        xn, yn = sine_data(n, rng)
        wn = fit_least_squares(poly_design(xn, 9), yn)
        print(f"polynomial: M = 9 with N = {n}: RMS train {rms(poly_design(xn, 9), yn, wn):.3f}, "
              f"test {rms(poly_design(x_test, 9), y_test, wn):.3f}, max |w| = {np.abs(wn).max():.3g}")

    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_regularisation(out, dpi, seed=31):
    x, y, x_test, y_test = polynomial_data(seed)
    xx = np.linspace(0.0, 1.0, 400)
    X, X_test, XX = poly_design(x, 9), poly_design(x_test, 9), poly_design(xx, 9)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), layout="constrained")
    for ax, ln_lam in zip(axes[:2], (-10.0, -2.0)):
        w = fit_ridge(X, y, np.exp(ln_lam))
        ax.plot(xx, target(xx), color=MUTED, lw=2.0)
        ax.plot(xx, XX @ w, color=ACCENT, lw=1.6)
        ax.scatter(x, y, s=22, color=BLUE, linewidths=0, zorder=3)
        ax.set_ylim(-1.7, 1.7)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xticks([0, 1])
        ax.set_yticks([-1, 0, 1])
        title(ax, f"M = 9, ln $\\lambda$ = {ln_lam:.0f}")
        tidy(ax)

    for ln_lam in (-np.inf, -18.0, -10.0, -2.0):
        lam = np.exp(ln_lam)
        w = fit_ridge(X, y, lam) if lam > 0 else fit_least_squares(X, y)
        print(f"regularisation: ln lambda = {ln_lam}: w = " + ", ".join(f"{v:.2f}" for v in w))
        print(f"regularisation: ln lambda = {ln_lam}: |w[1:]| = {np.linalg.norm(w[1:]):.3g}, "
              f"RMS train {rms(X, y, w):.3f}, test {rms(X_test, y_test, w):.3f}")

    ax = axes[2]
    ln_lams = np.linspace(-38.0, 2.0, 140)
    train = [rms(X, y, fit_ridge(X, y, np.exp(v))) for v in ln_lams]
    test = [rms(X_test, y_test, fit_ridge(X, y, np.exp(v))) for v in ln_lams]
    ax.plot(ln_lams, train, color=BLUE, lw=1.5)
    ax.plot(ln_lams, test, color=ACCENT, lw=1.5, ls=(0, (5, 1.5)))
    ax.axhline(NOISE, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    best = int(np.argmin(test))
    print(f"regularisation: lowest test RMS {test[best]:.3f} at ln lambda = {ln_lams[best]:.1f} "
          f"(training RMS there {train[best]:.3f})")
    ax.annotate("training", (-30, train[30] + 0.035), fontsize=12, color=BLUE)
    ax.annotate("test", (-30, test[30] + 0.035), fontsize=12, color=ACCENT)
    ax.annotate("noise level", (-24, NOISE - 0.075), fontsize=11, color=INK)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("ln $\\lambda$", fontsize=12, color=INK)
    ax.set_ylabel("root-mean-square error", fontsize=12, color=INK)
    title(ax, "Error against the penalty")
    tidy(ax)

    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def sparse_data(seed=0, N=60, P=12):
    """60 examples with 12 standardised features. Only the first three influence the target."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, P))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    w_true = np.zeros(P)
    w_true[:3] = (3.0, -2.0, 1.5)
    y = X @ w_true + rng.standard_normal(N)
    y = y - y.mean()  # centred, so no bias weight is needed
    return X, y, w_true


def fig_pairs(out, dpi, seed=0):
    # The simulated data of the paths figure, before any fit: the target
    # against each of the twelve features in turn, with the least-squares line
    # of that feature alone. This is the row of a pair plot that matters here.
    X, y, w_true = sparse_data(seed)
    N, P = X.shape
    r = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in range(P)])
    print("pairs: correlation of each feature with the target: " + ", ".join(f"x{j + 1} {v:+.2f}" for j, v in enumerate(r)))
    print(f"pairs: irrelevant features: |r| from {np.abs(r[3:]).min():.2f} to {np.abs(r[3:]).max():.2f}; "
          f"an |r| above {2 / np.sqrt(N):.2f} would look significant by the usual rule of thumb")
    between = np.corrcoef(X, rowvar=False)
    off = np.abs(between[np.triu_indices(P, 1)])
    print(f"pairs: correlations between features: largest {off.max():.2f}, median {np.median(off):.2f}")

    fig, axes = plt.subplots(2, 6, figsize=(10.5, 4.4), layout="constrained", sharex=True, sharey=True)
    xx = np.array([-2.8, 2.8])
    for j, ax in enumerate(axes.ravel()):
        matters = w_true[j] != 0
        colour = ACCENT if matters else MUTED
        ax.plot(X[:, j], y, ls="none", marker="o" if matters else "s", ms=3.5, color=colour, alpha=0.9)
        ax.plot(xx, r[j] * y.std() * xx, color=INK, lw=1.3)  # features have unit spread, so the slope is r * std(y)
        ax.set_title(f"$x_{{{j + 1}}}$, $r$ = {r[j]:+.2f}", loc="left", fontsize=11.5, color=INK)
        ax.set_xlim(-2.9, 2.9)
        ax.set_xticks([-2, 0, 2])
        tidy(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel("target $y$", fontsize=12, color=INK)
    for ax in axes[1]:
        ax.set_xlabel("feature", fontsize=12, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_correlations(out, dpi, seed=0):
    # The same data as one picture: the correlation of every pair among the
    # twelve features and the target. Correlations lie around a meaningful
    # centre, zero, so they get a diverging map: blue for negative, red for
    # positive, light grey in the middle.
    from matplotlib.colors import LinearSegmentedColormap

    X, y, w_true = sparse_data(seed)
    P = X.shape[1]
    C = np.corrcoef(np.column_stack([X, y]), rowvar=False)
    print("correlations: last row, the target against x1 to x12: " + ", ".join(f"{v:+.2f}" for v in C[-1, :-1]))
    off = C[:P, :P][np.triu_indices(P, 1)]
    print(f"correlations: between features, {off.size} pairs: from {off.min():+.2f} to {off.max():+.2f}, "
          f"{int(np.sum(np.abs(off) > 0.26))} above 0.26 in size")

    diverging = LinearSegmentedColormap.from_list("corr", [BLUE, "#e6eaed", ACCENT])
    fig, ax = plt.subplots(figsize=(6.6, 5.6), layout="constrained")
    im = ax.imshow(C, cmap=diverging, vmin=-1, vmax=1)
    labels = [f"$x_{{{j + 1}}}$" for j in range(P)] + ["$y$"]
    ax.set_xticks(range(P + 1))
    ax.set_yticks(range(P + 1))
    ax.set_xticklabels(labels, fontsize=11, color=INK)
    ax.set_yticklabels(labels, fontsize=11, color=INK)
    ax.axhline(P - 0.5, color=INK, lw=1.2)  # the target is set apart from the features
    ax.axvline(P - 0.5, color=INK, lw=1.2)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, -0.5, 0, 0.5, 1])
    bar.ax.tick_params(colors=INK, labelsize=11)
    bar.outline.set_visible(False)
    bar.set_label("correlation", fontsize=12, color=INK)
    title(ax, "Twelve features and the target")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def grouped_data(seed, N=60, N_test=1000):
    """Twelve features: two groups of three near-copies of a hidden quantity, and six of pure noise.

    The target depends on the two hidden quantities, 3 z1 - 2 z2, plus noise.
    So the features of a group are strongly correlated with each other, and
    each of them carries the same information about the target.
    """
    rng = np.random.default_rng(seed)

    def draw(n):
        z = rng.standard_normal((n, 2))
        X = np.empty((n, 12))
        X[:, 0:3] = z[:, [0]] + 0.15 * rng.standard_normal((n, 3))
        X[:, 3:6] = z[:, [1]] + 0.15 * rng.standard_normal((n, 3))
        X[:, 6:] = rng.standard_normal((n, 6))
        return X, 3.0 * z[:, 0] - 2.0 * z[:, 1] + rng.standard_normal(n)

    X, y = draw(N)
    X_te, y_te = draw(N_test)
    mean, std, y_mean = X.mean(axis=0), X.std(axis=0), y.mean()
    return (X - mean) / std, y - y_mean, (X_te - mean) / std, y_te - y_mean


def fig_elasticnet(out, dpi, repeats=200):
    import warnings

    from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV

    warnings.simplefilter("ignore")
    mix = 0.5  # the share of the L1 penalty in the elastic net
    grid = np.logspace(-3, 3, 61)

    def fit_all(X, y):
        N = len(y)
        return {
            "lasso": LassoCV(cv=5).fit(X, y),
            "elastic net": ElasticNetCV(l1_ratio=mix, cv=5).fit(X, y),
            "ridge": RidgeCV(alphas=grid * N).fit(X, y),
        }

    # One data set for the figure and the table of weights.
    X, y, X_te, y_te = grouped_data(0)
    corr = np.corrcoef(X, rowvar=False)
    print(f"elasticnet: correlation inside a group: {corr[0, 1]:.2f}, {corr[0, 2]:.2f}, {corr[1, 2]:.2f}; "
          f"between the groups: {corr[0, 3]:.2f}")
    first = fit_all(X, y)
    print("elasticnet: weights on one data set (features 1-3 group one, 4-6 group two, 7-12 noise)")
    for name, model in first.items():
        print(f"  {name:12s} " + " ".join(f"{c:6.2f}" for c in model.coef_))
    print(f"elasticnet: chosen lambda: lasso {first['lasso'].alpha_:.3f}, elastic net {first['elastic net'].alpha_:.3f}, "
          f"ridge {first['ridge'].alpha_ / len(y):.3f}")

    # The same comparison on many data sets drawn from the same source.
    stats = {name: {"group": [], "noise": [], "spread": [], "rms": []} for name in first}
    for seed in range(repeats):
        Xs, ys, Xt, yt = grouped_data(seed)
        for name, model in fit_all(Xs, ys).items():
            w = model.coef_
            stats[name]["group"].append(np.sum(w[:6] != 0))
            stats[name]["noise"].append(np.sum(w[6:] != 0))
            stats[name]["spread"].append(0.5 * (w[0:3].std() + w[3:6].std()))
            stats[name]["rms"].append(np.sqrt(np.mean((yt - model.predict(Xt)) ** 2)))
    print(f"elasticnet: averages over {repeats} data sets")
    for name, s in stats.items():
        print(f"  {name:12s} group features kept {np.mean(s['group']):.2f} of 6; noise features kept {np.mean(s['noise']):.2f} of 6; "
              f"spread of the weights inside a group {np.mean(s['spread']):.3f}; test RMS error {np.mean(s['rms']):.3f}")
    all_six = {name: float(np.mean(np.array(s["group"]) == 6)) for name, s in stats.items()}
    print("elasticnet: share of data sets in which all six group features are kept: "
          + ", ".join(f"{name} {v:.2f}" for name, v in all_six.items()))

    looks = {"lasso": (BLUE, "o"), "elastic net": (ACCENT, "s"), "ridge": (AMBER, "D")}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained", width_ratios=[1, 1.7])

    # Left: the three constraint regions, each scaled to pass through (1, 0).
    ax = axes[0]
    g1, g2 = np.meshgrid(np.linspace(-1.35, 1.35, 500), np.linspace(-1.35, 1.35, 500))
    ax.axhline(0.0, color=MUTED, lw=1.0)
    ax.axvline(0.0, color=MUTED, lw=1.0)
    penalty = mix * (np.abs(g1) + np.abs(g2)) + 0.5 * (1 - mix) * (g1**2 + g2**2)
    ax.contourf(g1, g2, penalty, levels=[0.0, mix + 0.5 * (1 - mix)], colors=[ACCENT], alpha=0.16)
    ax.contour(g1, g2, penalty, levels=[mix + 0.5 * (1 - mix)], colors=[ACCENT], linewidths=2.0)
    ax.contour(g1, g2, np.abs(g1) + np.abs(g2), levels=[1.0], colors=[BLUE], linewidths=1.5)
    ax.contour(g1, g2, g1**2 + g2**2, levels=[1.0], colors=[AMBER_EDGE], linewidths=1.5, linestyles=[(0, (5, 2))])
    arrow = dict(arrowstyle="->", color=MUTED)
    ax.annotate("lasso", (-0.5, -0.5), (-1.3, -1.25), fontsize=11, color=BLUE, arrowprops=arrow)
    ax.annotate("elastic net", (-0.54, 0.6), (-1.3, 1.15), fontsize=11, color=ACCENT, arrowprops=arrow)
    ax.annotate("ridge", (0.71, 0.71), (0.75, 1.15), fontsize=11, color=AMBER_EDGE, arrowprops=arrow)
    ax.set_aspect("equal")
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_xlabel("$w_1$", fontsize=12, color=INK)
    ax.set_ylabel("$w_2$", fontsize=12, color=INK)
    title(ax, "Three constraint regions")
    tidy(ax)

    # Right: the weights of the three fits on one data set.
    ax = axes[1]
    pos = np.arange(12)
    width = 0.27
    for k, (name, model) in enumerate(first.items()):
        colour, _ = looks[name]
        ax.bar(pos + (k - 1) * width, model.coef_, width, color=colour, label=name,
               edgecolor=AMBER_EDGE if name == "ridge" else "none", linewidth=1.0)
    ax.axhline(0.0, color=MUTED, lw=1.0)
    for edge in (2.5, 5.5):
        ax.axvline(edge, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    top = ax.get_ylim()[1]
    for x_mid, text in ((1.0, "group one"), (4.0, "group two"), (8.5, "noise")):
        ax.annotate(text, (x_mid, top), ha="center", va="top", fontsize=11, color=INK)
    ax.set_xticks(pos)
    ax.set_xticklabels([f"$x_{{{j + 1}}}$" for j in pos], fontsize=11, color=INK)
    ax.set_ylabel("weight", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="lower right")
    title(ax, "The weights on one data set")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_enpaths(out, dpi, seed=0):
    """The regularisation path of the elastic net: one path in lambda for each mixing parameter."""
    from sklearn.linear_model import enet_path

    X, y, _, _ = grouped_data(seed)
    N = len(y)
    lams = np.exp(np.linspace(np.log(1e-3), np.log(60.0), 400))
    mixes = (1.0, 0.5, 0.1)
    groups = ((slice(6, 12), MUTED, 1.0), (slice(3, 6), BLUE, 1.6), (slice(0, 3), ACCENT, 1.6))

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), layout="constrained", sharey=True)
    for ax, mix in zip(axes, mixes):
        _, coefs, _ = enet_path(X, y, l1_ratio=mix, alphas=lams, tol=1e-9, max_iter=200000)
        paths = coefs.T[::-1]  # enet_path returns the alphas in decreasing order
        for cols, colour, lw in groups:
            ax.plot(lams, paths[:, cols], color=colour, lw=lw)
        lam_max = np.abs(X.T @ y).max() / (N * mix)
        ax.axvline(lam_max, color=MUTED, lw=1.0, ls=(0, (1, 2)))
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xscale("log")
        ax.set_xlim(lams[0], lams[-1])
        ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
        name = {1.0: "$\\alpha$ = 1, the lasso", 0.5: "$\\alpha$ = 0.5", 0.1: "$\\alpha$ = 0.1"}[mix]
        title(ax, name)
        tidy(ax)

        nonzero = paths != 0
        inside = lambda mask: lams[mask].max() if mask.any() else float("nan")  # noqa: E731
        i = int(np.argmin(np.abs(lams - 0.3)))
        print(f"enpaths: alpha = {mix}: all weights zero from lambda = {lam_max:.2f}; "
              f"all of group one in the model below {inside(nonzero[:, 0:3].all(axis=1)):.2f}, "
              f"all six group features below {inside(nonzero[:, 0:6].all(axis=1)):.2f}, "
              f"first noise feature below {inside(nonzero[:, 6:].any(axis=1)):.3f}")
        print(f"enpaths: alpha = {mix}: at lambda = {lams[i]:.2f}: group one "
              + ", ".join(f"{v:.2f}" for v in paths[i, 0:3]) + "; group two "
              + ", ".join(f"{v:.2f}" for v in paths[i, 3:6])
              + f"; non-zero weights {int(nonzero[i].sum())}")
    print("enpaths: least-squares weights of the six group features: "
          + ", ".join(f"{v:.2f}" for v in fit_least_squares(X, y)[:6]))
    axes[0].set_ylim(-1.7, 2.1)
    axes[0].set_ylabel("weight", fontsize=12, color=INK)
    axes[0].annotate("group one", (1.3e-3, 1.75), fontsize=11, color=ACCENT)
    axes[0].annotate("group two", (1.3e-3, -1.5), fontsize=11, color=BLUE)
    axes[0].annotate("noise", (1.3e-3, 0.3), fontsize=11, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_paths(out, dpi, seed=0):
    X, y, w_true = sparse_data(seed)
    N, P = X.shape
    relevant = w_true != 0

    lams = np.exp(np.linspace(np.log(1e-3), np.log(30.0), 200))
    ridge = np.array([np.linalg.solve(X.T @ X + N * lam * np.eye(P), X.T @ y) for lam in lams])
    _, lasso, _ = lasso_path(X, y, alphas=lams)
    lasso = lasso.T[::-1]  # lasso_path returns the alphas in decreasing order

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.0), layout="constrained", width_ratios=[1, 1, 1.25])
    for ax, paths, name in ((axes[0], ridge, "Ridge, $L_2$"), (axes[1], lasso, "Lasso, $L_1$")):
        for j in np.flatnonzero(~relevant):
            ax.plot(lams, paths[:, j], color=MUTED, lw=1.0)
        for j in np.flatnonzero(relevant):
            ax.plot(lams, paths[:, j], color=ACCENT, lw=1.7)
        ax.axhline(0, color=INK, lw=0.5)
        ax.set_xscale("log")
        ax.set_ylim(-2.6, 3.6)
        ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
        title(ax, name)
        tidy(ax)
    axes[0].set_ylabel("weight", fontsize=12, color=INK)
    axes[0].annotate("3 features that matter", (1.2e-3, 3.2), fontsize=11, color=ACCENT)
    axes[0].annotate("9 that do not", (1.2e-3, 0.42), fontsize=11, color=INK)

    for lam in (0.01, 0.1, 0.3, 1.0, 3.0):
        i = int(np.argmin(np.abs(lams - lam)))
        print(f"paths: lambda = {lams[i]:.3f}: non-zero weights: ridge {np.sum(ridge[i] != 0)}, "
              f"lasso {np.sum(lasso[i] != 0)}; lasso relevant weights = "
              + ", ".join(f"{v:.2f}" for v in lasso[i, :3])
              + "; ridge relevant weights = " + ", ".join(f"{v:.2f}" for v in ridge[i, :3]))
    print("paths: least-squares weights = " + ", ".join(f"{v:.2f}" for v in fit_least_squares(X, y)))
    print(f"paths: lasso is all zero from lambda = {np.abs(X.T @ y).max() / N:.3f}")

    # Shrinkage of one weight when the features are orthonormal.
    ax = axes[2]
    lam = 1.0
    w_ls = np.linspace(-3.5, 3.0, 400)  # the curves end at the example
    ax.plot(w_ls, w_ls, color=MUTED, lw=1.2)
    ax.plot(w_ls, w_ls / (1.0 + lam), color=INK, lw=1.5, ls=(0, (5, 2)))
    ax.plot(w_ls, np.sign(w_ls) * np.maximum(np.abs(w_ls) - lam, 0.0), color=INK, lw=1.7)
    ax.axhline(0, color=INK, lw=0.5)
    # One weight followed through all three lines: least squares gives 3.
    ax.plot([3, 3], [-3.9, 3], color=MUTED, lw=1.0, ls=(0, (1, 2)))
    ax.plot(3, 3, ls="none", marker="o", ms=6, color=MUTED)
    ax.plot(3, 2, ls="none", marker="o", ms=7, color=INK)
    ax.plot(3, 1.5, ls="none", marker="s", ms=6.5, mfc="white", mec=INK, mew=1.5)
    ax.annotate("no penalty: 3", (3.25, 2.88), fontsize=11, color=INK)
    ax.annotate("lasso: 2", (3.25, 1.88), fontsize=11, color=INK)
    ax.annotate("ridge: 1.5", (3.25, 1.2), fontsize=11, color=INK)
    ax.annotate("lasso: exactly zero\nbetween $-\\lambda$ and $\\lambda$", (-0.95, -1.9), fontsize=11, color=INK)
    ax.set_xlabel("weight without the penalty", fontsize=12, color=INK)
    ax.set_ylabel("weight with the penalty", fontsize=12, color=INK)
    ax.set_xlim(-3.7, 6.0)
    ax.set_ylim(-3.9, 3.9)
    title(ax, "One weight, $\\lambda$ = 1")
    tidy(ax)

    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_bias_variance(out, dpi, seed=7):
    rng = np.random.default_rng(seed)
    L, N = 100, 25
    centres, s = np.linspace(0.0, 1.0, 24), 0.1
    xx = np.linspace(0.0, 1.0, 200)
    XX = gauss_design(xx, centres, s)
    x_test = rng.uniform(0.0, 1.0, 2000)
    y_test = target(x_test) + NOISE * rng.standard_normal(x_test.size)
    X_test = gauss_design(x_test, centres, s)

    sets = []
    for _ in range(L):
        x, y = sine_data(N, rng, grid=False)
        sets.append((gauss_design(x, centres, s), y))

    def run(ln_lam):
        lam = np.exp(ln_lam)
        W = np.array([fit_ridge(X, y, lam) for X, y in sets])
        fits = W @ XX.T  # one row per data set
        mean = fits.mean(axis=0)
        bias2 = np.mean((mean - target(xx)) ** 2)
        variance = np.mean(fits.var(axis=0))
        test = np.mean((W @ X_test.T - y_test) ** 2)
        train = np.mean([np.mean((X @ w - y) ** 2) for (X, y), w in zip(sets, W)])
        return fits, mean, bias2, variance, test, train

    fig = plt.figure(figsize=(10.5, 7.0), layout="constrained")
    gs = fig.add_gridspec(3, 3, width_ratios=[1, 1, 1.3])
    shown = (1.0, -4.0, -9.0)
    for row, ln_lam in enumerate(shown):
        fits, mean, bias2, variance, test, train = run(ln_lam)
        print(f"bias-variance: ln lambda = {ln_lam}: bias^2 = {bias2:.4f}, variance = {variance:.4f}, "
              f"sum + noise = {bias2 + variance + NOISE**2:.4f}, test MSE = {test:.4f}, train MSE = {train:.4f}")
        ax = fig.add_subplot(gs[row, 0])
        ax.plot(xx, fits[:20].T, color=BLUE, lw=0.6, alpha=0.75)
        title(ax, f"ln $\\lambda$ = {ln_lam:.0f}: 20 of the 100 fits")
        ax2 = fig.add_subplot(gs[row, 1])
        ax2.plot(xx, target(xx), color=MUTED, lw=2.4)
        ax2.plot(xx, mean, color=ACCENT, lw=1.6)
        title(ax2, "average of the 100 fits")
        for a in (ax, ax2):
            a.set_ylim(-1.7, 1.7)
            a.set_xticks([0, 1])
            a.set_yticks([-1, 0, 1])
            tidy(a)
        if row == 0:
            ax2.annotate("sin(2$\\pi$x)", (0.52, 0.9), fontsize=11, color=INK)
            ax2.annotate("average", (0.02, -0.75), fontsize=11, color=ACCENT)

    ax = fig.add_subplot(gs[:, 2])
    ln_lams = np.linspace(-11.0, 2.0, 40)
    res = np.array([run(v)[2:] for v in ln_lams])
    bias2, variance, test = res[:, 0], res[:, 1], res[:, 2]
    total = bias2 + variance + NOISE**2
    ax.plot(ln_lams, bias2, color=BLUE, lw=1.6, ls=(0, (5, 1.5)))
    ax.plot(ln_lams, variance, color=ACCENT, lw=1.6)
    ax.plot(ln_lams, total, color=INK, lw=1.4)
    amber_points(ax, ln_lams[::2], test[::2])
    ax.axhline(NOISE**2, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    best = int(np.argmin(total))
    print(f"bias-variance: bias^2 + variance + noise is lowest, {total[best]:.4f}, at ln lambda = {ln_lams[best]:.2f} "
          f"(bias^2 {bias2[best]:.4f}, variance {variance[best]:.4f}); measured test MSE there {test[best]:.4f}")
    ax.annotate("bias$^2$", (0.3, bias2[-6] - 0.035), fontsize=12, color=BLUE)
    ax.annotate("variance", (-8.3, variance[6] + 0.012), fontsize=12, color=ACCENT)
    ax.annotate("bias$^2$ + variance + noise", (-9.3, 0.262), fontsize=12, color=INK)
    ax.annotate("diamonds: test error", (-9.3, 0.243), fontsize=11, color=AMBER_EDGE)
    ax.annotate("noise", (-2.5, NOISE**2 - 0.012), fontsize=11, color=INK)
    ax.set_ylim(0, 0.3)
    ax.set_xlabel("ln $\\lambda$", fontsize=12, color=INK)
    ax.set_ylabel("mean squared error", fontsize=12, color=INK)
    title(ax, "Where the error comes from")
    tidy(ax)

    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def line_data(seed=4, n_train=30, n_test=10):
    """Points around y = 1 + 1.5 x, split at random into a training and a test set."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    x = rng.uniform(0.0, 2.0, n)
    y = 1.0 + 1.5 * x + 0.3 * rng.standard_normal(n)
    order = rng.permutation(n)
    tr, te = order[:n_train], order[n_train:]
    return x[tr], y[tr], x[te], y[te]


def fig_problem(out, dpi):
    x, y, x_test, y_test = line_data()
    X = np.column_stack([np.ones_like(x), x])
    X_test = np.column_stack([np.ones_like(x_test), x_test])
    w = fit_least_squares(X, y)
    print(f"problem: w = ({w[0]:.3f}, {w[1]:.3f}); RMS error on the {x.size} training points "
          f"{rms(X, y, w):.3f}, on the {x_test.size} test points {rms(X_test, y_test, w):.3f}")

    def line(v):
        return w[0] + w[1] * v

    xx = np.array([0.0, 2.0])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0), layout="constrained", sharey=True)

    # Training: the examples and the model they select.
    ax = axes[0]
    ax.plot(xx, line(xx), color=ACCENT, lw=1.8, zorder=2)
    ax.scatter(x, y, s=22, color=BLUE, linewidths=0, zorder=3)
    res = y - line(x)
    i = int(np.argmax(np.where((x > 0.5) & (x < 1.5), res, -np.inf)))
    ax.plot([x[i], x[i]], [line(x[i]), y[i]], color=MUTED, lw=1.6, zorder=1)
    ax.annotate("residual", (x[i], 0.5 * (y[i] + line(x[i]))), (x[i] - 0.52, y[i] + 0.35), fontsize=12,
                color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("training set:\n30 examples (x, y)", (0.04, 4.15), fontsize=12, color=BLUE)
    ax.annotate("model:  $\\hat{y} = w_0 + w_1 x$", (1.02, 1.45), fontsize=12, color=ACCENT)
    title(ax, "Training: the examples choose the model")

    # Testing: the same model on points it has not seen, and one prediction.
    ax = axes[1]
    ax.plot(xx, line(xx), color=ACCENT, lw=1.8, zorder=2)
    ax.scatter(x, y, s=14, color=MUTED, linewidths=0, zorder=1)
    ax.plot(x_test, y_test, ls="none", marker="D", ms=6, mfc=AMBER, mec=AMBER_EDGE, mew=1.1, zorder=3)
    x_new = 1.3
    dash = (0, (4, 2))
    ax.plot([x_new, x_new], [0.3, line(x_new)], color=INK, lw=0.9, ls=dash, zorder=1)
    ax.plot([-0.08, x_new], [line(x_new), line(x_new)], color=INK, lw=0.9, ls=dash, zorder=1)
    ax.plot(x_new, line(x_new), ls="none", marker="o", ms=7, mfc="white", mec=INK, mew=1.3, zorder=4)
    ax.annotate("new input $x$", (x_new + 0.04, 0.42), fontsize=12, color=INK)
    ax.annotate("prediction $\\hat{y}$", (0.0, line(x_new) + 0.1), fontsize=12, color=INK)
    ax.annotate("test set: 10 examples\nthe model has not seen", (0.04, 4.15), fontsize=12, color=AMBER_EDGE)
    ax.annotate("grey: the training set", (1.36, 1.75), fontsize=11, color=INK)
    title(ax, "Testing: the model meets new inputs")

    for ax in axes:
        tidy(ax)
        ax.set_xlim(-0.08, 2.08)
        ax.set_ylim(0.3, 4.8)
        ax.set_xlabel("input $x$", fontsize=12, color=INK)
    axes[0].set_ylabel("target $y$", fontsize=12, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_spaces(out, dpi):
    x, y, _, _ = line_data()
    X = np.column_stack([np.ones_like(x), x])
    w_star = fit_least_squares(X, y)
    # Three weight vectors: the least-squares one and two poor ones.
    candidates = [
        ("A", w_star, ACCENT, "-", "*", 13),
        ("B", np.array([2.3, 0.35]), INK, (0, (5, 2)), "s", 6),
        ("C", np.array([0.1, 2.6]), INK, (0, (1, 1.5)), "^", 7),
    ]
    for name, w, *_ in candidates:
        print(f"spaces: {name}: w = ({w[0]:.2f}, {w[1]:.2f}), J = {mse_loss(X, y, w):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    xx = np.array([0.0, 2.0])

    ax = axes[0]
    ax.scatter(x, y, s=20, color=BLUE, linewidths=0, zorder=2)
    for name, w, colour, dash, _, _ in candidates:
        ax.plot(xx, w[0] + w[1] * xx, color=colour, lw=1.7, ls=dash, zorder=3)
        ax.annotate(name, (2.04, w[0] + w[1] * 2.0), fontsize=13, color=colour, va="center", fontweight="bold")
    ax.annotate("each line is one\nchoice of $(w_0, w_1)$", (0.04, 4.75), fontsize=12, color=INK)
    ax.set_xlim(-0.08, 2.2)
    ax.set_ylim(0.0, 5.6)
    ax.set_xlabel("input $x$", fontsize=12, color=INK)
    ax.set_ylabel("target $y$", fontsize=12, color=INK)
    title(ax, "Data space: feature and target")

    ax = axes[1]
    g0, g1 = np.meshgrid(np.linspace(-0.6, 3.0, 300), np.linspace(-0.4, 3.3, 300))
    W = np.stack([g0.ravel(), g1.ravel()], axis=1)
    J = 0.5 * np.mean((W @ X.T - y) ** 2, axis=1).reshape(g0.shape)
    levels = mse_loss(X, y, w_star) + np.array([0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5])
    ax.contour(g0, g1, J, levels=levels, colors=MUTED, linewidths=0.9)
    offsets = {"A": (0.12, 0.12), "B": (0.12, 0.1), "C": (0.12, 0.1)}
    for name, w, colour, _, marker, size in candidates:
        ax.plot(w[0], w[1], ls="none", marker=marker, ms=size, color=colour, zorder=3)
        dx, dy = offsets[name]
        ax.annotate(name, (w[0] + dx, w[1] + dy), fontsize=13, color=colour, fontweight="bold")
    ax.annotate("each point is one line\nin data space", (1.55, 2.75), fontsize=12, color=INK)
    ax.annotate("grey: contours of the loss $J(w_0, w_1)$,\nlowest at A", (-0.5, -0.25), fontsize=12, color=INK)
    ax.set_xlabel("bias $w_0$", fontsize=12, color=INK)
    ax.set_ylabel("slope $w_1$", fontsize=12, color=INK)
    title(ax, "Parameter space: one axis per weight")

    for ax in axes:
        tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def few_points():
    """Five hand-picked points near y = 0.9 + 0.75 x, and their least-squares line."""
    x = np.array([0.6, 1.8, 3.0, 4.2, 5.4])
    y = 0.9 + 0.75 * x + np.array([0.3, -0.45, 0.55, -0.3, 0.3])
    w = fit_least_squares(np.column_stack([np.ones_like(x), x]), y)
    return x, y, w


def fig_losses(out, dpi):
    # One deliberately poor line, through the centre of the data with too
    # small a slope, scored in three ways. Residuals are y - y_hat.
    x, y, w_ls = few_points()
    slope = 0.3
    w_bad = np.array([y.mean() - slope * x.mean(), slope])
    for name, w in (("poor line", w_bad), ("least-squares line", w_ls)):
        r = y - (w[0] + w[1] * x)
        print(f"losses: {name}: w = ({w[0]:.3f}, {w[1]:.3f}); sum r = {r.sum():+.3f}, "
              f"sum |r| = {np.abs(r).sum():.3f}, sum r^2 = {np.sum(r**2):.3f}")

    w = w_bad
    y_hat = w[0] + w[1] * x
    r = y - y_hat
    xx = np.array([-0.4, 6.8])
    side = np.array([-1, 1, 1, 1, 1])  # which way each square is drawn

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), layout="constrained")
    panels = [
        ("Sum of residuals", [f"{v:+.2f}" for v in r], f"sum = {r.sum():+.2f}".replace("-0.00", "0.00").replace("+0.00", "0.00")),
        ("Sum of absolute residuals", [f"{abs(v):.2f}" for v in r], f"sum = {np.abs(r).sum():.2f}"),
        ("Sum of squared residuals", [f"{v**2:.2f}" for v in r], f"sum = {np.sum(r**2):.2f}"),
    ]
    for k, (ax, (name, labels, total)) in enumerate(zip(axes, panels)):
        ax.plot(xx, w[0] + w[1] * xx, color=ACCENT, lw=1.8, zorder=2)
        for i in range(x.size):
            # Signed residuals: solid above the line, dashed below it.
            dash = (0, (2.5, 1.5)) if (k == 0 and r[i] < 0) else "-"
            ax.plot([x[i], x[i]], [y_hat[i], y[i]], color=INK, lw=1.8, ls=dash, zorder=3)
            if k == 2:
                x0 = x[i] if side[i] > 0 else x[i] - abs(r[i])
                ax.add_patch(plt.Rectangle((x0, min(y[i], y_hat[i])), abs(r[i]), abs(r[i]),
                                           facecolor=MUTED, alpha=0.45, edgecolor=INK, lw=0.8, zorder=1))
            far = y[i] + (0.14 if r[i] > 0 else -0.14)  # label beyond the point
            ax.annotate(labels[i], (x[i], far), fontsize=10, color=INK, ha="center",
                        va="bottom" if r[i] > 0 else "top")
        ax.scatter(x, y, s=34, color=BLUE, linewidths=0, zorder=4)
        ax.annotate(total, (-0.3, 5.45), fontsize=13, color=INK)
        ax.set_xlim(-0.5, 6.9)
        ax.set_ylim(0.9, 6.0)
        ax.set_aspect("equal")
        title(ax, name)
        tidy(ax, ticks=False)
        ax.set_xlabel("x", fontsize=12, color=INK)
    axes[0].set_ylabel("y", fontsize=12, color=INK)
    axes[0].annotate("above the line: +\nbelow the line: $-$", (3.4, 1.1), fontsize=10, color=INK)
    axes[2].annotate("area of each square", (3.2, 1.2), fontsize=10, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_measures(out, dpi):
    # The least-squares line of the same five points, reported in three ways.
    x, y, w = few_points()
    y_hat = w[0] + w[1] * x
    r = y - y_hat
    mae = np.mean(np.abs(r))
    rel = np.abs(r) / np.abs(y)
    ss_res, ss_tot = np.sum(r**2), np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    print(f"measures: w = ({w[0]:.3f}, {w[1]:.3f}); MAE = {mae:.3f}; RMS = {np.sqrt(np.mean(r**2)):.3f}; "
          f"MRE = {100 * rel.mean():.1f}% (per point: " + ", ".join(f"{100 * v:.0f}%" for v in rel)
          + f"); SS_res = {ss_res:.3f}, SS_tot = {ss_tot:.3f}, R^2 = {r2:.3f}")

    xx = np.array([-0.2, 6.2])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), layout="constrained", sharey=True)

    def base(ax):
        ax.plot(xx, w[0] + w[1] * xx, color=ACCENT, lw=1.8, zorder=2)
        ax.scatter(x, y, s=34, color=BLUE, linewidths=0, zorder=5)

    # MAE: the average length of the segments, drawn as a band around the line.
    ax = axes[0]
    ax.fill_between(xx, w[0] + w[1] * xx - mae, w[0] + w[1] * xx + mae, color=MUTED, alpha=0.4, lw=0, zorder=1)
    base(ax)
    for i in range(x.size):
        ax.plot([x[i], x[i]], [y_hat[i], y[i]], color=INK, lw=1.8, zorder=3)
    ax.annotate(f"MAE = {mae:.2f}", (-0.05, 5.9), fontsize=13, color=INK)
    ax.annotate("the average length\nof the segments", (-0.05, 4.9), fontsize=10, color=INK)
    ax.annotate("band: line $\\pm$ MAE", (3.0, 0.35), fontsize=10, color=INK)
    title(ax, "Mean absolute error")

    # MRE: each segment as a fraction of the target it belongs to.
    ax = axes[1]
    base(ax)
    for i in range(x.size):
        ax.plot([x[i] - 0.09, x[i] - 0.09], [0.0, y[i]], color=MUTED, lw=4.0, solid_capstyle="butt", zorder=1)
        ax.plot([x[i] + 0.06, x[i] + 0.06], [y_hat[i], y[i]], color=INK, lw=1.8, zorder=3)
        ax.annotate(f"{100 * rel[i]:.0f}%", (x[i], max(y[i], y_hat[i]) + 0.18), fontsize=10, color=INK, ha="center")
    ax.annotate(f"MRE = {100 * rel.mean():.0f}%", (-0.05, 5.9), fontsize=13, color=INK)
    ax.annotate("black segment divided\nby grey bar, averaged", (-0.05, 4.9), fontsize=10, color=INK)
    title(ax, "Mean relative error")

    # R^2: distances to the line against distances to the mean.
    ax = axes[2]
    ax.axhline(y.mean(), color=MUTED, lw=1.4, ls=(0, (4, 2)), zorder=1)
    base(ax)
    for i in range(x.size):
        ax.plot([x[i] - 0.07, x[i] - 0.07], [y.mean(), y[i]], color=MUTED, lw=4.0, solid_capstyle="butt", zorder=1)
        ax.plot([x[i] + 0.07, x[i] + 0.07], [y_hat[i], y[i]], color=INK, lw=1.8, zorder=3)
    ax.annotate(f"$R^2$ = {r2:.2f}", (-0.05, 5.9), fontsize=13, color=INK)
    ax.annotate("mean of y", (4.55, y.mean() - 0.42), fontsize=10, color=INK)
    ax.annotate("1 $-$ (black squared, summed)\n     / (grey squared, summed)", (1.2, 0.35), fontsize=10, color=INK)
    title(ax, "Coefficient of determination")

    for ax in axes:
        tidy(ax)
        ax.set_xlim(-0.3, 6.3)
        ax.set_ylim(0.0, 6.5)
        ax.set_xlabel("x", fontsize=12, color=INK)
    axes[0].set_ylabel("y", fontsize=12, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_plane(out, dpi, seed=6):
    # One feature gives a line, two give a plane. Both are fitted by the same
    # least-squares call; only the design matrix has one more column.
    x, y, _, _ = line_data()
    w1 = fit_least_squares(np.column_stack([np.ones_like(x), x]), y)

    rng = np.random.default_rng(seed)
    N = 40
    a, b = rng.uniform(0.0, 2.0, N), rng.uniform(0.0, 2.0, N)
    t = 1.0 + 1.2 * a + 0.8 * b + 0.35 * rng.standard_normal(N)
    X2 = np.column_stack([np.ones(N), a, b])
    w2 = fit_least_squares(X2, t)
    print(f"plane: one feature: w = ({w1[0]:.3f}, {w1[1]:.3f})")
    print(f"plane: two features, generated with (1, 1.2, 0.8): w = ({w2[0]:.3f}, {w2[1]:.3f}, {w2[2]:.3f}), "
          f"RMS error {rms(X2, t, w2):.3f}")

    fig = plt.figure(figsize=(10.5, 4.6))
    ax = fig.add_axes([0.07, 0.14, 0.38, 0.74])
    xx = np.array([0.0, 2.0])
    ax.plot(xx, w1[0] + w1[1] * xx, color=ACCENT, lw=1.8, zorder=2)
    fit = w1[0] + w1[1] * x
    for xi, yi, fi in zip(x, y, fit):
        ax.plot([xi, xi], [fi, yi], color=INK, lw=1.0, ls="-" if yi > fi else (0, (2.5, 1.5)), zorder=1)
    ax.scatter(x, y, s=24, color=BLUE, linewidths=0, zorder=3)
    ax.annotate("$\\hat{y} = w_0 + w_1 x$", (0.05, 4.2), fontsize=12, color=ACCENT)
    ax.set_xlabel("feature $x$", fontsize=12, color=INK)
    ax.set_ylabel("target $y$", fontsize=12, color=INK)
    ax.set_xlim(-0.08, 2.08)
    title(ax, "One feature: a line")
    tidy(ax)

    ax = fig.add_axes([0.45, 0.0, 0.56, 1.04], projection="3d")
    g1, g2 = np.meshgrid(np.linspace(0, 2, 9), np.linspace(0, 2, 9))
    plane = w2[0] + w2[1] * g1 + w2[2] * g2
    fit = X2 @ w2
    below = t < fit
    # Drawn back to front: points under the plane, the plane, points above it.
    for ai, bi, ti, fi in zip(a[below], b[below], t[below], fit[below]):
        ax.plot([ai, ai], [bi, bi], [fi, ti], color=INK, lw=1.0, ls=(0, (2.5, 1.5)))
    ax.scatter(a[below], b[below], t[below], s=22, color=BLUE, depthshade=False, linewidths=0)
    ax.plot_surface(g1, g2, plane, color=ACCENT, alpha=0.28, linewidth=0, shade=False)
    ax.plot_wireframe(g1, g2, plane, color=ACCENT, linewidth=0.5, rstride=2, cstride=2)
    for ai, bi, ti, fi in zip(a[~below], b[~below], t[~below], fit[~below]):
        ax.plot([ai, ai], [bi, bi], [fi, ti], color=INK, lw=1.0)
    ax.scatter(a[~below], b[~below], t[~below], s=22, color=BLUE, depthshade=False, linewidths=0)
    ax.set_xlabel("feature $x_1$", fontsize=12, color=INK, labelpad=4)
    ax.set_ylabel("feature $x_2$", fontsize=12, color=INK, labelpad=4)
    ax.set_zlabel("target $y$", fontsize=12, color=INK, labelpad=2)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.tick_params(colors=INK, labelsize=10, pad=1)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.line.set_color(MUTED)
        axis._axinfo["grid"]["color"] = "#dfe5e9"
    ax.view_init(elev=24, azim=-62)
    ax.set_box_aspect((1, 1, 0.85), zoom=0.86)
    ax.text2D(0.12, 0.865, "Two features: a plane", transform=ax.transAxes, fontsize=13, color=INK)
    ax.text2D(0.12, 0.795, "$\\hat{y} = w_0 + w_1 x_1 + w_2 x_2$", transform=ax.transAxes, fontsize=12, color=ACCENT)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def chord_arrows(ax, ws, f, colour=BLUE):
    """Arrows from each iterate to the next, along the chords of the curve."""
    for a, b in zip(ws[:-1], ws[1:]):
        ax.annotate("", (b, f(b)), (a, f(a)),
                    arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.5, shrinkA=0, shrinkB=0, mutation_scale=11))


def fig_step(out, dpi):
    # Gradient descent in one dimension: the walk, and why the sign is minus.
    def J(w):
        return 0.5 * (w - 1.0) ** 2 + 0.4

    def dJ(w):
        return w - 1.0

    w = np.linspace(-2.4, 4.4, 400)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained", sharey=True)

    ax = axes[0]
    ws = [3.6]
    for _ in range(5):
        ws.append(ws[-1] - 0.38 * dJ(ws[-1]))
    ws = np.array(ws)
    print("step: eta = 0.38 from w0 = 3.6: " + ", ".join(f"{v:.2f}" for v in ws))
    ax.plot(w, J(w), color=INK, lw=1.8)
    t = np.array([2.55, 4.3])
    ax.plot(t, J(ws[0]) + dJ(ws[0]) * (t - ws[0]), color=MUTED, lw=1.6, ls=(0, (4, 2)))
    chord_arrows(ax, ws, J)
    ax.plot(ws, J(ws), ls="none", marker="o", ms=6, color=BLUE, zorder=3)
    ax.plot(1.0, J(1.0), ls="none", marker="*", ms=15, color=ACCENT, zorder=4)
    ax.annotate("initial weight", (ws[0], J(ws[0])), (2.75, 1.25), fontsize=11, color=INK,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("tangent: its slope\nis the gradient", (4.1, J(ws[0]) + dJ(ws[0]) * (4.1 - ws[0])), (0.3, 4.55),
                fontsize=11, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("minimum", (1.0, J(1.0)), (-1.9, 0.95), fontsize=11, color=ACCENT,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_xticks([1.0, ws[0]])
    ax.set_xticklabels(["$w^*$", "$w_0$"])
    title(ax, "Start anywhere and walk downhill")

    ax = axes[1]
    ax.plot(w, J(w), color=INK, lw=1.8)
    for w0, text, tx in ((3.2, "slope > 0:\nstep to the left", 2.15), (-1.2, "slope < 0:\nstep to the right", -2.3)):
        t = np.array([w0 - 0.9, w0 + 0.9])
        ax.plot(t, J(w0) + dJ(w0) * (t - w0), color=MUTED, lw=1.6, ls=(0, (4, 2)))
        ax.plot(w0, J(w0), ls="none", marker="o", ms=6, color=BLUE, zorder=3)
        w1 = w0 - 0.5 * dJ(w0)
        ax.annotate("", (w1, 0.05), (w0, 0.05),
                    arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8, mutation_scale=13))
        ax.plot([w0, w0], [0.05, J(w0)], color=MUTED, lw=0.9, ls=(0, (1, 2)))
        ax.annotate(text, (tx, 4.35), fontsize=11, color=INK)
    ax.plot(1.0, J(1.0), ls="none", marker="*", ms=15, color=ACCENT, zorder=4)
    ax.set_xticks([1.0])
    ax.set_xticklabels(["$w^*$"])
    title(ax, "The minus sign always points downhill")

    for ax in axes:
        tidy(ax)
        ax.set_yticks([])
        ax.set_ylim(-0.15, 5.6)
        ax.set_xlim(-2.5, 4.5)
        ax.set_xlabel("weight $w$", fontsize=12, color=INK)
    axes[0].set_ylabel("loss $J(w)$", fontsize=12, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_rates(out, dpi):
    # Three learning rates on J(theta) = theta^2, started at theta = 3.
    def J(th):
        return th**2

    th = np.linspace(-4.6, 4.6, 400)
    runs = [(0.02, 10, "Too small"), (0.3, 6, "About right"), (1.05, 4, "Too large")]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), layout="constrained", sharey=True)
    for ax, (eta, n, name) in zip(axes, runs):
        ws = [3.0]
        for _ in range(n):
            ws.append(ws[-1] - eta * 2.0 * ws[-1])
        ws = np.array(ws)
        print(f"rates: eta = {eta}: " + ", ".join(f"{v:.2f}" for v in ws))
        ax.plot(th, J(th), color=INK, lw=1.8)
        chord_arrows(ax, ws, J)
        ax.plot(ws, J(ws), ls="none", marker="o", ms=5, color=BLUE, zorder=3)
        ax.plot(ws[0], J(ws[0]), ls="none", marker="o", ms=8, mfc="white", mec=BLUE, mew=1.6, zorder=4)
        ax.plot(0.0, 0.0, ls="none", marker="*", ms=14, color=ACCENT, zorder=4)
        ax.set_xlim(-4.7, 4.7)
        ax.set_ylim(-0.8, 21.5)
        ax.set_xlabel("$\\theta$", fontsize=12, color=INK)
        ax.set_yticks([0, 10, 20])
        title(ax, f"{name}: $\\eta$ = {eta}")
        tidy(ax)
    axes[0].set_ylabel("$J(\\theta) = \\theta^2$", fontsize=12, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_constraint(out, dpi):
    # The geometric picture of the two penalties, for two weights. The squared
    # error is a quadratic bowl around the least-squares solution c. The lasso
    # confines the weights to a diamond, ridge to a disc of the same size t.
    # The constrained solution is the point of the region with the lowest loss.
    c = np.array([1.6, 1.8])
    H = np.array([[0.5, 0.2], [0.2, 1.6]])
    t = 1.0

    def J(w1, w2):
        d1, d2 = w1 - c[0], w2 - c[1]
        return 0.5 * (H[0, 0] * d1**2 + 2 * H[0, 1] * d1 * d2 + H[1, 1] * d2**2)

    # c lies outside both regions, so each solution is on the boundary.
    a = np.linspace(-1.0, 1.0, 200001)
    diamond = np.concatenate([np.column_stack([a, 1 - np.abs(a)]), np.column_stack([a, np.abs(a) - 1])]) * t
    angle = np.linspace(0.0, 2 * np.pi, 400001)
    circle = t * np.column_stack([np.cos(angle), np.sin(angle)])
    best = {}
    for name, edge in (("lasso", diamond), ("ridge", circle)):
        w = edge[np.argmin(J(edge[:, 0], edge[:, 1]))]
        best[name] = w
        print(f"constraint: {name}: budget t = {t:g}, solution ({w[0]:.3f}, {w[1]:.3f}), loss {J(*w):.3f}; "
              f"least squares at ({c[0]}, {c[1]}), loss 0")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.1), layout="constrained")
    g1, g2 = np.meshgrid(np.linspace(-1.6, 4.5, 400), np.linspace(-1.5, 3.3, 400))
    panels = (("lasso", "Lasso: $|w_1| + |w_2| \\leq t$", np.array([[t, 0], [0, t], [-t, 0], [0, -t]])),
              ("ridge", "Ridge: $w_1^2 + w_2^2 \\leq t^2$", circle[::400]))
    for ax, (name, heading, outline) in zip(axes, panels):
        w = best[name]
        ax.axhline(0.0, color=MUTED, lw=1.0)
        ax.axvline(0.0, color=MUTED, lw=1.0)
        ax.fill(outline[:, 0], outline[:, 1], facecolor=BLUE, alpha=0.16, edgecolor="none")
        ax.plot(*np.vstack([outline, outline[:1]]).T, color=BLUE, lw=1.8)
        touching = J(*w)
        ax.contour(g1, g2, J(g1, g2), levels=touching * np.array([0.08, 0.3, 0.6]), colors=MUTED, linewidths=0.9)
        ax.contour(g1, g2, J(g1, g2), levels=[touching], colors=INK, linewidths=1.5)
        ax.plot(*c, ls="none", marker="x", ms=9, mew=2.0, color=INK)
        ax.plot(*w, ls="none", marker="o", ms=9, color=ACCENT, zorder=5)
        ax.annotate("least-squares\nsolution", c + np.array([0.12, 0.1]), fontsize=11, color=INK)
        ax.annotate("constraint\nregion", (-0.42, -0.2), fontsize=11, color=BLUE)
        ax.set_aspect("equal")
        ax.set_xlim(-1.6, 4.5)
        ax.set_ylim(-1.5, 3.3)
        ax.set_xlabel("$w_1$", fontsize=12, color=INK)
        ax.set_ylabel("$w_2$", fontsize=12, color=INK)
        title(ax, heading)
        tidy(ax)
    axes[0].annotate("solution at a corner:\n$w_1 = 0$ exactly", best["lasso"], (1.5, -0.9), fontsize=11, color=ACCENT,
                     arrowprops=dict(arrowstyle="->", color=MUTED))
    axes[1].annotate("solution on the rim:\nboth weights non-zero", best["ridge"], (1.5, -0.9), fontsize=11,
                     color=ACCENT, arrowprops=dict(arrowstyle="->", color=MUTED))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


FIGURES = {
    "constraint": ("ml-linreg-constraint.png", fig_constraint),
    "problem": ("ml-linreg-problem.png", fig_problem),
    "step": ("ml-linreg-step.png", fig_step),
    "rates": ("ml-linreg-rates.png", fig_rates),
    "plane": ("ml-linreg-plane.png", fig_plane),
    "losses": ("ml-linreg-losses.png", fig_losses),
    "measures": ("ml-linreg-measures.png", fig_measures),
    "spaces": ("ml-linreg-spaces.png", fig_spaces),
    "convexity": ("ml-linreg-convexity.png", fig_convexity),
    "descent": ("ml-linreg-gradient-descent.png", fig_descent),
    "polynomial": ("ml-linreg-polynomial.png", fig_polynomial),
    "regularisation": ("ml-linreg-regularisation.png", fig_regularisation),
    "pairs": ("ml-linreg-pairs.png", fig_pairs),
    "correlations": ("ml-linreg-correlations.png", fig_correlations),
    "paths": ("ml-linreg-paths.png", fig_paths),
    "elasticnet": ("ml-linreg-elastic-net.png", fig_elasticnet),
    "enpaths": ("ml-linreg-elastic-net-paths.png", fig_enpaths),
    "bias-variance": ("ml-linreg-bias-variance.png", fig_bias_variance),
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
        out = args.out_dir / name
        draw(out, args.dpi)
        print(f"saved {out}")


if __name__ == "__main__":
    main()
