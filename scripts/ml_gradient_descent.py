"""
scripts/ml_gradient_descent.py

Motivation
----------
Figures and numbers for the blog post "Gradient descent and its
difficulties". The goal is to show each difficulty of gradient descent on a
function small enough to draw, together with the remedy that is used for it.
It is pursued with plain NumPy implementations of the optimisers, run on
quadratic bowls, on a function with a saddle point, on a least-squares
problem, and on the linear system of one time step of a diffusion equation.

What it measures
----------------
* basins:       an animation. Gradient descent from a grid of 11 x 11 starts on a surface
                with three minima, and the number of starts that end in each.
                Written as an MP4 video, which needs ffmpeg, with its last
                frame as a PNG.
* cg:         gradient descent with the best step at every iteration and
                the conjugate gradient method, on a bowl with condition number
                25 and on one implicit time step of the two-dimensional
                diffusion equation on a 31 x 31 grid, for three time steps.
* conditioning: gradient descent with its best fixed learning rate on three
                quadratic bowls with condition numbers 1, 5 and 25, and the
                number of steps each one needs.
* momentum:     plain descent and descent with momentum on a bowl with
                condition number 100, as paths and as error against the step
                number, together with Nesterov's variant, Adam and Newton.
* saddle:       descent on f(x, y) = x^4/4 - x^2/2 + y^2/2, which has two
                minima and a saddle point between them, started exactly above
                the saddle and slightly beside it.
* sgd:          a least-squares fit by full-batch, mini-batch and single
                example gradient descent, as paths in parameter space and as
                loss against the number of passes through the data, with a
                constant and with a decaying learning rate.

Usage
-----
    pip install -r scripts/requirements.txt
    python scripts/ml_gradient_descent.py
    python scripts/ml_gradient_descent.py --only saddle
    python scripts/ml_gradient_descent.py --out-dir /tmp/figs --dpi 600
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#13212b"
MUTED = "#a3b1ba"
ACCENT = "#cf3e24"
# Same roles as the site figures: grey for context such as contours, blue for
# the iterates of the plain method, vermilion for the minimum and for the
# method a panel is about, amber for a third series.
BLUE = "#1a5188"
AMBER = "#efb93a"
AMBER_EDGE = "#a87412"  # amber marks need a darker edge on white
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "blog" / "posts" / "img"


# --------------------------------------------------------------------------
# Optimisers. Each takes a function grad(w) and returns every iterate.
# --------------------------------------------------------------------------


def gradient_descent(grad, w0, eta, n_steps):
    w = np.array(w0, dtype=float)
    path = [w.copy()]
    for _ in range(n_steps):
        w = w - eta * grad(w)
        path.append(w.copy())
    return np.array(path)


def momentum(grad, w0, eta, beta, n_steps):
    """Heavy ball: a velocity that remembers past gradients."""
    w = np.array(w0, dtype=float)
    v = np.zeros_like(w)
    path = [w.copy()]
    for _ in range(n_steps):
        v = beta * v - eta * grad(w)
        w = w + v
        path.append(w.copy())
    return np.array(path)


def nesterov(grad, w0, eta, beta, n_steps):
    """Momentum with the gradient taken at the point the velocity leads to."""
    w = np.array(w0, dtype=float)
    v = np.zeros_like(w)
    path = [w.copy()]
    for _ in range(n_steps):
        v = beta * v - eta * grad(w + beta * v)
        w = w + v
        path.append(w.copy())
    return np.array(path)


def adam(grad, w0, eta, n_steps, beta1=0.9, beta2=0.999, eps=1e-8):
    """Momentum on the gradient, and a separate step size for every weight."""
    w = np.array(w0, dtype=float)
    m = np.zeros_like(w)
    s = np.zeros_like(w)
    path = [w.copy()]
    for k in range(1, n_steps + 1):
        g = grad(w)
        m = beta1 * m + (1 - beta1) * g
        s = beta2 * s + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**k)  # both averages start at zero: correct the bias
        s_hat = s / (1 - beta2**k)
        w = w - eta * m_hat / (np.sqrt(s_hat) + eps)
        path.append(w.copy())
    return np.array(path)


# --------------------------------------------------------------------------
# Solvers for A x = b with a symmetric positive definite A, which is the
# minimisation of x^T A x / 2 - b^T x. A is given as a function that applies
# it to a vector, so a sparse matrix never has to be stored. Each returns
# every iterate and the residual |b - A x| after every step, relative to the
# residual at the start.
# --------------------------------------------------------------------------


def _norm(v):
    return float(np.sqrt(np.sum(v * v)))


def fixed_step_solve(apply_A, b, eta, x0=None, tol=1e-8, max_steps=100000):
    """Gradient descent with a fixed learning rate. The gradient is A x - b."""
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    r = b - apply_A(x)
    scale = _norm(r)
    path, history = [x.copy()], [1.0]
    while history[-1] >= tol and len(history) <= max_steps:
        x = x + eta * r
        r = b - apply_A(x)
        path.append(x.copy())
        history.append(_norm(r) / scale)
    return np.array(path), np.array(history)


def steepest_descent(apply_A, b, x0=None, tol=1e-8, max_steps=100000):
    """Gradient descent with the exact best step along each gradient."""
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    r = b - apply_A(x)
    scale = _norm(r)
    path, history = [x.copy()], [1.0]
    while history[-1] >= tol and len(history) <= max_steps:
        q = apply_A(r)
        alpha = np.sum(r * r) / np.sum(r * q)
        x = x + alpha * r
        r = r - alpha * q
        path.append(x.copy())
        history.append(_norm(r) / scale)
    return np.array(path), np.array(history)


def conjugate_gradient(apply_A, b, x0=None, tol=1e-8, max_steps=100000):
    """The same exact step, along directions that are conjugate to each other."""
    x = np.zeros_like(b) if x0 is None else np.array(x0, dtype=float)
    r = b - apply_A(x)
    p = r.copy()
    rho = np.sum(r * r)
    scale = _norm(r)
    path, history = [x.copy()], [1.0]
    while history[-1] >= tol and len(history) <= max_steps:
        q = apply_A(p)
        alpha = rho / np.sum(p * q)
        x = x + alpha * p
        r = r - alpha * q
        rho_new = np.sum(r * r)
        p = r + (rho_new / rho) * p  # the new residual, plus a share of the old direction
        rho = rho_new
        path.append(x.copy())
        history.append(np.sqrt(rho) / scale)
    return np.array(path), np.array(history)


def diffusion_step(n, length, D, dt):
    """One implicit time step of the diffusion equation u_t = D (u_xx + u_yy).

    The grid has n x n points on a square of the given side, and u is zero on
    the boundary. Backward Euler in time and central differences in space
    give (I - dt D Laplacian) u_new = u_old for the (n - 2)^2 interior values.
    Returns the function that applies this matrix and its extreme eigenvalues.
    """
    s = D * dt / (length / (n - 1)) ** 2

    def apply_A(u):
        v = (1.0 + 4.0 * s) * u
        v[1:, :] -= s * u[:-1, :]
        v[:-1, :] -= s * u[1:, :]
        v[:, 1:] -= s * u[:, :-1]
        v[:, :-1] -= s * u[:, 1:]
        return v

    k = np.arange(1, n - 1)
    lam = 4.0 * np.sin(0.5 * np.pi * k / (n - 1)) ** 2  # of minus the 1-D second difference
    return apply_A, 1.0 + 2.0 * s * lam.min(), 1.0 + 2.0 * s * lam.max()


def steps_to(path, target, tol):
    """First step at which the iterate is within tol of the target, or -1."""
    err = np.linalg.norm(path - target, axis=1)
    hit = np.flatnonzero(err < tol)
    return int(hit[0]) if hit.size else -1


# --------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------


def tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=11)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=13, color=INK)


def star(ax, x, y):
    ax.plot(x, y, ls="none", marker="*", ms=15, color=ACCENT, zorder=5)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------


def fig_conditioning(out, dpi):
    # J(w) = (w1^2 + kappa w2^2) / 2: curvatures 1 and kappa.
    start = np.array([4.0, 1.5])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.9), layout="constrained", sharey=True)
    g1, g2 = np.meshgrid(np.linspace(-4.8, 4.8, 300), np.linspace(-2.4, 2.4, 300))
    for ax, kappa in zip(axes, (1.0, 5.0, 25.0)):
        h = np.array([1.0, kappa])
        eta = 2.0 / (1.0 + kappa)  # the best fixed rate
        path = gradient_descent(lambda w: h * w, start, eta, 2000)
        n = steps_to(path, 0.0, 1e-6)
        rate = (kappa - 1.0) / (kappa + 1.0)
        print(f"conditioning: kappa = {kappa:g}: eta = {eta:.4f}, error factor per step {rate:.3f}, "
              f"{n} steps to come within 1e-6")
        J = 0.5 * (g1**2 + kappa * g2**2)
        levels = 0.5 * (start[0] ** 2 + kappa * start[1] ** 2) * np.array([0.02, 0.08, 0.2, 0.4, 0.7, 1.0, 1.5])
        ax.contour(g1, g2, J, levels=levels, colors=MUTED, linewidths=0.9)
        ax.plot(path[:40, 0], path[:40, 1], color=BLUE, lw=1.2, marker="o", ms=3.5)
        star(ax, 0, 0)
        ax.set_aspect("equal")
        ax.set_xlim(-4.8, 4.8)
        ax.set_ylim(-2.4, 2.4)
        ax.set_xlabel("$w_1$", fontsize=12, color=INK)
        title(ax, f"$\\kappa$ = {kappa:g}: {n} step" + ("" if n == 1 else "s"))
        tidy(ax)
    axes[0].set_ylabel("$w_2$", fontsize=12, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_momentum(out, dpi):
    kappa = 100.0
    h = np.array([1.0, kappa])
    start = np.array([4.0, 0.4])

    def grad(w):
        return h * w

    n = 1000
    eta_gd = 2.0 / (1.0 + kappa)
    # Best parameters of the heavy ball for a quadratic with these curvatures.
    eta_m = 4.0 / (1.0 + np.sqrt(kappa)) ** 2
    beta_m = ((np.sqrt(kappa) - 1.0) / (np.sqrt(kappa) + 1.0)) ** 2
    runs = {
        "gradient descent": gradient_descent(grad, start, eta_gd, n),
        "momentum": momentum(grad, start, eta_m, beta_m, n),
        "Nesterov": nesterov(grad, start, 1.0 / kappa, (np.sqrt(kappa) - 1.0) / (np.sqrt(kappa) + 1.0), n),
        "Adam": adam(grad, start, 0.1, n),
    }
    print(f"momentum: kappa = {kappa:g}; gradient descent eta = {eta_gd:.4f}, factor {(kappa - 1) / (kappa + 1):.3f}; "
          f"momentum eta = {eta_m:.4f}, beta = {beta_m:.3f}, factor {(np.sqrt(kappa) - 1) / (np.sqrt(kappa) + 1):.3f}")
    for name, path in runs.items():
        print(f"momentum: {name}: {steps_to(path, 0.0, 1e-6)} steps to come within 1e-6; "
              f"error after 50 steps {np.linalg.norm(path[50]):.2e}")
    newton = start - grad(start) / h  # one Newton step: divide by the curvature
    print(f"momentum: Newton's method after one step: error {np.linalg.norm(newton):.1e}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    ax = axes[0]
    g1, g2 = np.meshgrid(np.linspace(-1.2, 4.6, 300), np.linspace(-0.62, 0.62, 300))
    J = 0.5 * (g1**2 + kappa * g2**2)
    ax.contour(g1, g2, J, levels=[0.1, 0.5, 1.5, 3.5, 6.5, 10.5, 16.0], colors=MUTED, linewidths=0.9)
    p = runs["gradient descent"]
    ax.plot(p[:60, 0], p[:60, 1], color=BLUE, lw=1.0, marker="o", ms=3)
    p = runs["momentum"]
    ax.plot(p[:60, 0], p[:60, 1], color=ACCENT, lw=1.2, marker="s", ms=3)
    star(ax, 0, 0)
    end = runs["gradient descent"][59]
    ax.annotate("gradient descent,\n60 steps", (end[0], end[1]), (-1.0, -1.45), fontsize=11, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("with momentum,\n60 steps", (0.0, 0.0), (-1.0, 1.1), fontsize=11, color=ACCENT,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_xlabel("$w_1$, curvature 1", fontsize=12, color=INK)
    ax.set_ylabel("$w_2$, curvature 100", fontsize=12, color=INK)
    title(ax, "A valley with $\\kappa$ = 100")
    tidy(ax)

    ax = axes[1]
    styles = {
        "gradient descent": (BLUE, "-", (300, 2.5e-1)),
        "momentum": (ACCENT, "-", (22, 1.2e-9)),
        "Nesterov": (INK, (0, (5, 2)), (270, 4e-10)),
        "Adam": (AMBER_EDGE, (0, (1, 1.5)), (160, 2.5e-3)),
    }
    for name, path in runs.items():
        colour, dash, where = styles[name]
        err = np.linalg.norm(path, axis=1)
        ax.plot(err[:401], color=colour, lw=1.6, ls=dash)
        ax.annotate(name, where, fontsize=11, color=colour)
    ax.set_yscale("log")
    ax.set_ylim(1e-10, 20)
    ax.set_xlabel("step", fontsize=12, color=INK)
    ax.set_ylabel("distance to the minimum", fontsize=12, color=INK)
    title(ax, "Error against the step number")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_saddle(out, dpi):
    def f(w):
        x, y = w[..., 0], w[..., 1]
        return 0.25 * x**4 - 0.5 * x**2 + 0.5 * y**2

    def grad(w):
        return np.array([w[0] ** 3 - w[0], w[1]])

    eta, n = 0.1, 400
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")

    ax = axes[0]
    g1, g2 = np.meshgrid(np.linspace(-1.9, 1.9, 300), np.linspace(-0.7, 1.7, 300))
    F = f(np.stack([g1, g2], axis=-1))
    ax.contour(g1, g2, F, levels=[-0.22, -0.15, -0.05, 0.0, 0.1, 0.3, 0.6, 1.0, 1.5], colors=MUTED, linewidths=0.9)
    for x0, colour, marker in ((0.0, INK, "o"), (0.02, BLUE, "o"), (-0.02, BLUE, "o")):
        p = gradient_descent(grad, [x0, 1.5], eta, n)
        ax.plot(p[:, 0], p[:, 1], color=colour, lw=1.2, marker=marker, ms=3)
        print(f"saddle: start ({x0}, 1.5): ends at ({p[-1, 0]:.3f}, {p[-1, 1]:.3f}), f = {f(p[-1]):.3f}")
    ax.plot([-1, 1], [0, 0], ls="none", marker="*", ms=15, color=ACCENT, zorder=5)
    ax.plot(0, 0, ls="none", marker="X", ms=10, mfc="white", mec=INK, mew=1.4, zorder=5)
    ax.annotate("saddle point", (0, 0), (0.25, -0.5), fontsize=11, color=INK,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("minimum", (-1, 0), (-1.8, -0.5), fontsize=11, color=ACCENT)
    ax.annotate("minimum", (1, 0), (1.15, -0.5), fontsize=11, color=ACCENT)
    ax.annotate("start", (0.08, 1.52), fontsize=11, color=INK)
    ax.set_xlabel("$x$", fontsize=12, color=INK)
    ax.set_ylabel("$y$", fontsize=12, color=INK)
    title(ax, "Two minima and the saddle between them")
    tidy(ax)

    ax = axes[1]
    labels = {1e-2: (62, -0.12), 1e-4: (108, -0.12), 1e-6: (152, -0.12)}
    for x0, dash in ((1e-2, "-"), (1e-4, (0, (5, 2))), (1e-6, (0, (1, 1.5)))):
        p = gradient_descent(grad, [x0, 1.5], eta, n)
        loss = f(p)
        ax.plot(loss, color=BLUE, lw=1.6, ls=dash)
        leave = int(np.argmax(loss < -0.125))
        print(f"saddle: offset {x0:g}: loss falls below -0.125 (half way down) at step {leave}")
        ax.annotate(f"$10^{{{int(np.log10(x0))}}}$", labels[x0], fontsize=11, color=BLUE)
    ax.axhline(0.0, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    ax.axhline(-0.25, color=MUTED, lw=1.0, ls=(0, (4, 2)))
    ax.annotate("height of the saddle", (210, 0.02), fontsize=11, color=INK)
    ax.annotate("height of the minima", (210, -0.235), fontsize=11, color=INK)
    ax.annotate("distance of the start\nfrom the line $x = 0$:", (70, 0.42), fontsize=11, color=INK)
    ax.set_xlim(0, 400)
    ax.set_ylim(-0.3, 1.2)
    ax.set_xlabel("step", fontsize=12, color=INK)
    ax.set_ylabel("$f$", fontsize=12, color=INK)
    title(ax, "A plateau, then a fall")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_sgd(out, dpi, seed=3):
    rng = np.random.default_rng(seed)
    N = 200
    x = rng.standard_normal(N)
    y = 1.0 + 2.0 * x + 0.5 * rng.standard_normal(N)
    X = np.column_stack([np.ones(N), x])
    w_star = np.linalg.lstsq(X, y, rcond=None)[0]

    def loss(w):
        return 0.5 * np.mean((X @ w - y) ** 2)

    def run(batch, epochs, eta0, decay=0.0, seed_run=0):
        """Mini-batch descent. Returns the iterate after every step and after every pass."""
        r = np.random.default_rng(seed_run)
        w = np.array([-1.0, -0.5])
        steps, passes, k = [w.copy()], [w.copy()], 0
        for _ in range(epochs):
            order = r.permutation(N)
            for i in range(0, N, batch):
                idx = order[i : i + batch]
                g = X[idx].T @ (X[idx] @ w - y[idx]) / idx.size
                w = w - eta0 / (1.0 + decay * k) * g
                k += 1
                steps.append(w.copy())
            passes.append(w.copy())
        return np.array(steps), np.array(passes)

    J_star = loss(w_star)
    print(f"sgd: w* = ({w_star[0]:.3f}, {w_star[1]:.3f}), J* = {J_star:.4f}")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")

    ax = axes[0]
    g0, g1 = np.meshgrid(np.linspace(-1.4, 2.0, 300), np.linspace(-0.9, 3.0, 300))
    W = np.stack([g0.ravel(), g1.ravel()], axis=1)
    J = 0.5 * np.mean((W @ X.T - y) ** 2, axis=1).reshape(g0.shape)
    ax.contour(g0, g1, J, levels=J_star + np.array([0.02, 0.1, 0.3, 0.7, 1.3, 2.2, 3.5, 5.0]),
               colors=MUTED, linewidths=0.9)
    s1, _ = run(1, 2, 0.1)
    s16, _ = run(16, 4, 0.1)
    sN, _ = run(N, 60, 0.1)
    ax.plot(s1[:, 0], s1[:, 1], color=AMBER_EDGE, lw=0.7, alpha=0.9)
    ax.plot(s16[:, 0], s16[:, 1], color=BLUE, lw=1.2, marker="o", ms=2.5)
    ax.plot(sN[:, 0], sN[:, 1], color=INK, lw=1.6, ls=(0, (5, 2)))
    star(ax, *w_star)
    ax.annotate("one example\nper step", (-1.3, 2.35), fontsize=11, color=AMBER_EDGE)
    ax.annotate("16 per step", (0.75, 0.55), fontsize=11, color=BLUE)
    ax.annotate("all 200 per step", (-0.05, -0.75), fontsize=11, color=INK)
    ax.set_xlabel("$w_0$", fontsize=12, color=INK)
    ax.set_ylabel("$w_1$", fontsize=12, color=INK)
    title(ax, "Paths in parameter space")
    tidy(ax)

    ax = axes[1]
    epochs = 30
    curves = [
        ("all 200, $\\eta$ = 0.1", run(N, epochs, 0.1)[1], INK, (0, (5, 2)), (11.5, 1.4)),
        ("16, $\\eta$ = 0.1", run(16, epochs, 0.1)[1], BLUE, "-", (19.5, 8e-4)),
        ("1, $\\eta$ = 0.1", run(1, epochs, 0.1)[1], AMBER_EDGE, (0, (1, 1.5)), (6.5, 6e-2)),
        ("1, decaying $\\eta$", run(1, epochs, 0.1, decay=0.01)[1], ACCENT, "-", (2.5, 5e-7)),
    ]
    for name, passes, colour, dash, where in curves:
        gap = np.array([loss(w) for w in passes]) - J_star
        ax.plot(gap, color=colour, lw=1.6, ls=dash)
        ax.annotate(name, where, fontsize=11, color=colour)
        print(f"sgd: {name}: J - J* after 1 pass {gap[1]:.2e}, mean over passes 21 to 30 {gap[21:].mean():.2e}")
    ax.set_yscale("log")
    ax.set_ylim(2e-7, 8)
    ax.set_xlabel("passes through the data", fontsize=12, color=INK)
    ax.set_ylabel("$J(w) - J(w^*)$", fontsize=12, color=INK)
    title(ax, "Loss against the work done")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_basins(out, dpi):
    """An animation, not a still: many starts on one surface with three minima.

    The surface is a shallow bowl with three wells of different depth and one
    hill. Every start follows plain gradient descent with the same learning
    rate. The video is written with ffmpeg at a fixed size, whatever dpi is
    asked for, and its last frame is saved next to it as the poster.
    """
    from matplotlib import animation

    wells = [(-1.6, 0.3, 1.6, 1.1), (0.5, -1.6, 2.2, 1.0), (1.9, 0.6, 1.0, 0.7)]  # x, y, depth, width^2
    hills = [(0.2, 1.5, 1.3, 0.9)]
    bowl = 0.06

    def bumps(x, y):
        for cx, cy, a, s in wells:
            yield cx, cy, -a, s, np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / s)
        for cx, cy, a, s in hills:
            yield cx, cy, a, s, np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / s)

    def f(x, y):
        return bowl * (x**2 + y**2) + sum(a * e for _, _, a, _, e in bumps(x, y))

    def grad(w):
        x, y = w[:, 0], w[:, 1]
        gx, gy = 2 * bowl * x, 2 * bowl * y
        for cx, cy, a, s, e in bumps(x, y):
            gx = gx - 2 * a * (x - cx) / s * e
            gy = gy - 2 * a * (y - cy) / s * e
        return np.column_stack([gx, gy])

    # A small rate, so that the motion can be followed: 160 steps in 8 seconds.
    eta, n_steps, hold, fps = 0.05, 160, 40, 20
    sx, sy = np.meshgrid(np.linspace(-2.9, 2.9, 11), np.linspace(-2.3, 2.3, 11))
    w = np.column_stack([sx.ravel(), sy.ravel()])
    path = [w.copy()]
    for _ in range(12000):
        w = w - eta * grad(w)
        path.append(w.copy())
    path = np.array(path)

    # The minima: descend from the centre of each well. Then count where the starts end.
    m = np.array([[cx, cy] for cx, cy, _, _ in wells])
    for _ in range(12000):
        m = m - eta * grad(m)
    end = path[-1]
    nearest = np.argmin(np.linalg.norm(end[:, None, :] - m[None, :, :], axis=2), axis=1)
    arrived = np.linalg.norm(end - m[nearest], axis=1) < 1e-3
    for i, (mx, my) in enumerate(m):
        print(f"basins: minimum at ({mx:.2f}, {my:.2f}), f = {f(mx, my):.2f}: "
              f"{int(np.sum(arrived & (nearest == i)))} of {end.shape[0]} starts end here")
    print(f"basins: {int(np.sum(~arrived))} starts are in no minimum after {path.shape[0] - 1} steps")
    near = np.linalg.norm(path[n_steps] - m[nearest], axis=1) < 0.05
    print(f"basins: after {n_steps} steps, {int(near.sum())} of {end.shape[0]} are within 0.05 of their minimum")
    for i in np.flatnonzero(~near):
        print(f"basins:   still on its way: start ({path[0, i, 0]:.2f}, {path[0, i, 1]:.2f}), "
              f"now at ({path[n_steps, i, 0]:.2f}, {path[n_steps, i, 1]:.2f})")

    # The height of the surface is continuous data, so it gets a perceptually
    # uniform map: cividis, mixed with white because it fills a large area.
    # Dark is low and bright is high, as on a map of a landscape, where the
    # valleys lie in shadow. The paths cross both the light and the dark end,
    # so they carry a white outline.
    from matplotlib import patheffects
    from matplotlib.colors import ListedColormap

    colours = plt.get_cmap("cividis")(np.linspace(0.0, 1.0, 256))
    colours[:, :3] = 0.78 * colours[:, :3] + 0.22
    height = ListedColormap(colours)
    halo = [patheffects.withStroke(linewidth=2.1, foreground="white")]

    fig, ax = plt.subplots(figsize=(7.2, 5.4), layout="constrained")
    g1, g2 = np.meshgrid(np.linspace(-3.3, 3.3, 400), np.linspace(-2.7, 3.0, 400))
    F = f(g1, g2)
    im = ax.imshow(F, extent=(-3.3, 3.3, -2.7, 3.0), origin="lower", aspect="auto", cmap=height,
                   interpolation="bilinear", vmin=-2.1, vmax=1.5)
    ax.contour(g1, g2, F, levels=np.arange(-2.0, 1.6, 0.25), colors=INK, alpha=0.3, linewidths=0.6,
               linestyles="solid")
    bar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.05, ticks=[-2, -1, 0, 1])
    bar.set_label("height $J(\\mathbf{w})$", fontsize=12, color=INK)
    bar.ax.tick_params(colors=INK, labelsize=11)
    bar.outline.set_visible(False)
    ax.plot(path[0, :, 0], path[0, :, 1], ls="none", marker="o", ms=3.5, mfc="white", mec=INK, mew=0.8, zorder=2)
    trails = [ax.plot([], [], color=BLUE, lw=1.2, path_effects=halo)[0] for _ in range(path.shape[1])]
    dots = ax.plot([], [], ls="none", marker="o", ms=5.5, color=BLUE, mec="white", mew=0.9, zorder=4)[0]
    ax.plot(m[:, 0], m[:, 1], ls="none", marker="*", ms=17, color=ACCENT, mec="white", mew=0.9, zorder=5)
    counter = ax.text(1.0, 1.02, "", transform=ax.transAxes, ha="right", va="bottom", fontsize=13, color=INK)
    ax.set_xlim(-3.3, 3.3)
    ax.set_ylim(-2.7, 3.0)
    ax.set_xlabel("$w_1$", fontsize=12, color=INK)
    ax.set_ylabel("$w_2$", fontsize=12, color=INK)
    title(ax, f"Gradient descent from {path.shape[1]} starts, $\\eta$ = {eta:g}")
    tidy(ax)

    def draw(frame):
        k = min(frame, n_steps)
        for i, line in enumerate(trails):
            line.set_data(path[: k + 1, i, 0], path[: k + 1, i, 1])
        dots.set_data(path[k, :, 0], path[k, :, 1])
        counter.set_text(f"step {k}")
        return [*trails, dots, counter]

    video_dpi = 150 if dpi >= 150 else 80  # 1080 x 810 pixels, or a small draft
    writer = animation.FFMpegWriter(
        fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24", "-movflags", "+faststart"]
    )
    anim = animation.FuncAnimation(fig, draw, frames=n_steps + hold + 1, blit=False)
    anim.save(out, writer=writer, dpi=video_dpi)
    draw(n_steps)
    fig.savefig(out.with_suffix(".png"), dpi=video_dpi)
    plt.close(fig)


def fig_cg(out, dpi):
    # Left: a bowl with kappa = 25. The minimum of w^T H w / 2 is the solution
    # of H w = 0. The start is low on the wall of the valley, where the
    # gradient has similar components along and across it.
    kappa = 25.0
    h = np.array([1.0, kappa])
    start = np.array([4.0, 0.3])
    zero = np.zeros(2)
    sd, _ = steepest_descent(lambda w: h * w, zero, x0=start, tol=0.0, max_steps=200)
    cg, _ = conjugate_gradient(lambda w: h * w, zero, x0=start, tol=0.0, max_steps=2)
    fixed, _ = fixed_step_solve(lambda w: h * w, zero, 2.0 / (1.0 + kappa), x0=start, tol=0.0, max_steps=400)
    print(f"cg: bowl with kappa = {kappa:g}: steps to come within 1e-6: best fixed rate {steps_to(fixed, 0.0, 1e-6)}, "
          f"best step every time {steps_to(sd, 0.0, 1e-6)}; conjugate gradient is at a distance of "
          f"{np.linalg.norm(cg[2]):.1e} after 2 steps")
    h100 = np.array([1.0, 100.0])
    cg100, _ = conjugate_gradient(lambda w: h100 * w, zero, x0=np.array([4.0, 0.4]), tol=0.0, max_steps=2)
    print(f"cg: valley with kappa = 100 of the momentum figure: distance {np.linalg.norm(cg100[2]):.1e} after 2 steps")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    ax = axes[0]
    g1, g2 = np.meshgrid(np.linspace(-0.6, 4.6, 300), np.linspace(-0.62, 0.62, 300))
    J = 0.5 * (g1**2 + kappa * g2**2)
    ax.contour(g1, g2, J, levels=[0.05, 0.4, 1.2, 2.6, 4.6, 7.2, 10.5], colors=MUTED, linewidths=0.9)
    ax.plot(sd[:60, 0], sd[:60, 1], color=BLUE, lw=1.0, marker="o", ms=3)
    ax.plot(cg[:, 0], cg[:, 1], color=ACCENT, lw=1.8, marker="s", ms=5, zorder=4)
    star(ax, 0, 0)
    ax.annotate("gradient descent,\nbest step every time", (sd[6, 0], sd[6, 1]), (2.3, 0.36), fontsize=11, color=BLUE,
                arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("conjugate gradient:\ntwo steps", (0.5 * cg[1, 0], 0.5 * cg[1, 1]), (0.4, -0.5), fontsize=11,
                color=ACCENT, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("start", (4.08, 0.33), fontsize=11, color=INK)
    ax.set_xlabel("$w_1$, curvature 1", fontsize=12, color=INK)
    ax.set_ylabel("$w_2$, curvature 25", fontsize=12, color=INK)
    title(ax, "A bowl with $\\kappa$ = 25")
    tidy(ax)

    # Right: one implicit time step of the 2-D diffusion equation on a
    # 31 x 31 grid, a square of side 10 with D = 1, started from a warm spot
    # of width 1 away from the centre. A single hot grid point would be a
    # misleading test: it lives on one colour of the checkerboard, and for it
    # the exact step and the best fixed step are the same number.
    n, length, D = 31, 10.0, 1.0
    inner = np.linspace(0.0, length, n)[1:-1]
    gx, gy = np.meshgrid(inner, inner, indexing="ij")
    b = 100.0 * np.exp(-0.5 * ((gx - 3.5) ** 2 + (gy - 6.0) ** 2))
    shown = None
    for dt in (0.1, 1.0, 10.0):
        apply_A, lam_min, lam_max = diffusion_step(n, length, D, dt)
        runs = {
            "fixed": fixed_step_solve(apply_A, b, 2.0 / (lam_min + lam_max))[1],
            "exact": steepest_descent(apply_A, b)[1],
            "cg": conjugate_gradient(apply_A, b)[1],
        }
        print(f"cg: diffusion step, {b.size} unknowns, dt = {dt:g}: kappa = {lam_max / lam_min:.1f}; steps to a relative "
              f"residual of 1e-8: fixed rate {runs['fixed'].size - 1}, exact step {runs['exact'].size - 1}, "
              f"conjugate gradient {runs['cg'].size - 1}")
        if dt == 1.0:
            shown = runs
            kappa_shown = lam_max / lam_min

    ax = axes[1]
    n_sd, n_cg = shown["exact"].size - 1, shown["cg"].size - 1
    ax.plot(shown["exact"], color=BLUE, lw=1.6)
    ax.plot(shown["cg"], color=ACCENT, lw=1.6, marker="s", ms=3)
    ax.annotate(f"gradient descent, best step\nevery time: {n_sd} steps to $10^{{-8}}$", (62, 4e-2), fontsize=11,
                color=BLUE)
    ax.annotate(f"conjugate gradient:\n{n_cg} steps", (62, 2e-7), fontsize=11, color=ACCENT)
    ax.set_yscale("log")
    ax.set_xlim(0, 150)
    ax.set_ylim(1e-8, 3)
    ax.set_xlabel("step", fontsize=12, color=INK)
    ax.set_ylabel("residual, relative to the start", fontsize=12, color=INK)
    title(ax, f"One time step of diffusion, $\\kappa$ = {kappa_shown:.0f}")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


FIGURES = {
    "basins": ("ml-gd-basins.mp4", fig_basins),
    "cg": ("ml-gd-conjugate-gradient.png", fig_cg),
    "conditioning": ("ml-gd-conditioning.png", fig_conditioning),
    "momentum": ("ml-gd-momentum.png", fig_momentum),
    "saddle": ("ml-gd-saddle.png", fig_saddle),
    "sgd": ("ml-gd-sgd.png", fig_sgd),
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
