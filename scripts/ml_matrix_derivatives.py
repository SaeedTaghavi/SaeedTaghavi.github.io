"""
scripts/ml_matrix_derivatives.py

Motivation
----------
Figures and checks for the blog post "Derivatives of vectors and
matrices". The goal is to show what a gradient and
a Hessian say about a function of two variables, and to confirm every identity
in the post's tables against a finite difference. It is pursued with plain
NumPy.

What it measures
----------------
* gradient:   contours of a function of two variables with its gradient at a
              grid of points, and at one point the gradient, the tangent of
              the contour and the directional derivative in every direction.
* layouts:    the shape of the six derivatives that fit in a matrix, in the
              numerator and in the denominator layout, drawn as grids of
              cells. No computation.
* stationary: the three kinds of stationary point, a minimum, a saddle point
              and a maximum, with the gradient field around each and the
              eigenvalues of the Hessian.
* finite:     the error of a forward and of a central difference for the
              derivative of exp(x) at x = 1, against the step h.
* check:      no figure. Compares every identity of the post with a central
              difference on random vectors and matrices and prints the largest
              deviation.

Usage
-----
    pip install -r scripts/requirements.txt
    python scripts/ml_matrix_derivatives.py
    python scripts/ml_matrix_derivatives.py --only check
    python scripts/ml_matrix_derivatives.py --out-dir /tmp/figs --dpi 600
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#13212b"
MUTED = "#a3b1ba"
ACCENT = "#cf3e24"
# Same roles as the site figures: grey for contours and reference lines, blue
# for computed quantities such as the gradient field, vermilion for the one
# thing a panel is about.
BLUE = "#1a5188"
AMBER = "#efb93a"
AMBER_EDGE = "#a87412"  # amber marks need a darker edge on white
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "blog" / "posts" / "img"


def numerical_gradient(f, x, h=1e-5):
    """Central differences. Works for a vector or a matrix x and a scalar f."""
    g = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        e = np.zeros_like(x, dtype=float)
        e.flat[i] = h
        g.flat[i] = (f(x + e) - f(x - e)) / (2.0 * h)
    return g


def numerical_jacobian(f, x, h=1e-5):
    """Jacobian of a vector function of a vector: one row per output."""
    cols = []
    for i in range(x.size):
        e = np.zeros_like(x, dtype=float)
        e[i] = h
        cols.append((f(x + e) - f(x - e)) / (2.0 * h))
    return np.column_stack(cols)


def tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=11)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=13, color=INK)


def fig_gradient(out, dpi):
    A = np.array([[1.0, 0.4], [0.4, 2.0]])

    def f(x, y):
        return 0.5 * (A[0, 0] * x**2 + 2 * A[0, 1] * x * y + A[1, 1] * y**2)

    def grad(p):
        return A @ p

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    ax = axes[0]
    g1, g2 = np.meshgrid(np.linspace(-3, 3, 300), np.linspace(-2.2, 2.2, 300))
    ax.contour(g1, g2, f(g1, g2), levels=[0.15, 0.6, 1.4, 2.5, 4.0, 6.0, 8.5], colors=MUTED, linewidths=0.9)
    q1, q2 = np.meshgrid(np.linspace(-2.5, 2.5, 9), np.linspace(-1.8, 1.8, 7))
    u, v = A[0, 0] * q1 + A[0, 1] * q2, A[1, 0] * q1 + A[1, 1] * q2
    ax.quiver(q1, q2, u, v, color=BLUE, angles="xy", scale_units="xy", scale=9, width=0.005)
    p = np.array([1.6, 0.9])
    g = grad(p)
    t = np.array([-g[1], g[0]]) / np.linalg.norm(g)  # along the contour
    ax.plot([p[0] - 1.0 * t[0], p[0] + 1.0 * t[0]], [p[1] - 1.0 * t[1], p[1] + 1.0 * t[1]],
            color=INK, lw=1.4, ls=(0, (4, 2)))
    ax.annotate("", p + 0.45 * g, p, arrowprops=dict(arrowstyle="-|>", color=ACCENT, lw=2.2, mutation_scale=15))
    ax.plot(*p, ls="none", marker="o", ms=6, color=ACCENT, zorder=4)
    ax.annotate("$\\nabla f$", p + 0.45 * g + np.array([0.08, -0.05]), fontsize=13, color=ACCENT)
    ax.annotate("tangent of\nthe contour", (2.0, -0.15), fontsize=11, color=INK)
    ax.set_aspect("equal")
    ax.set_xlim(-3, 3)
    ax.set_ylim(-2.2, 2.4)
    ax.set_xlabel("$x_1$", fontsize=12, color=INK)
    ax.set_ylabel("$x_2$", fontsize=12, color=INK)
    title(ax, "The gradient points straight uphill")
    tidy(ax)
    print(f"gradient: at ({p[0]}, {p[1]}): grad f = ({g[0]:.2f}, {g[1]:.2f}), length {np.linalg.norm(g):.3f}")

    # Directional derivative at the same point, for every direction.
    ax = axes[1]
    phi = np.linspace(0.0, 360.0, 361)
    d = g[0] * np.cos(np.radians(phi)) + g[1] * np.sin(np.radians(phi))
    phi_g = np.degrees(np.arctan2(g[1], g[0]))
    ax.plot(phi, d, color=BLUE, lw=1.8)
    ax.axhline(0.0, color=MUTED, lw=1.0)
    for angle, text, dy in ((phi_g, "along $\\nabla f$:\nsteepest ascent", 0.25),
                            (phi_g + 180.0, "against $\\nabla f$:\nsteepest descent", -0.95)):
        val = np.linalg.norm(g) * (1 if dy > 0 else -1)
        ax.plot(angle, val, ls="none", marker="o", ms=7, color=ACCENT, zorder=3)
        ax.annotate(text, (angle + 8, val + dy if dy < 0 else val - 0.75), fontsize=11, color=ACCENT)
    for angle in (phi_g + 90.0, phi_g + 270.0):
        ax.plot(angle, 0.0, ls="none", marker="s", ms=6, color=INK, zorder=3)
    ax.annotate("along the contour:\nno change", (phi_g + 96, 0.3), fontsize=11, color=INK)
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_ylim(-3.6, 3.6)
    ax.set_xlabel("direction of the step, in degrees", fontsize=12, color=INK)
    ax.set_ylabel("rate of change of $f$", fontsize=12, color=INK)
    title(ax, "Rate of change in every direction")
    tidy(ax)
    print(f"gradient: direction of the gradient {phi_g:.1f} degrees")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_layouts(out, dpi):
    # Each object is drawn as a grid of cells, one cell per entry: a scalar is
    # one cell, a vector a column of cells, a matrix a block. The sizes are
    # m = 3, n = 4, Y 2 x 3 and X 4 x 2, so that every shape is different from
    # its transpose. Filled in vermilion: the arrangement this post uses.
    s = 0.17  # side of one cell
    step = 1.3  # distance between two cases
    cases = [
        ("$\\partial y/\\partial x$", "scalar\nby scalar", (1, 1), (1, 1),
         ((1, 1), "a number"), ((1, 1), "a number"), None),
        ("$\\partial\\mathbf{y}/\\partial x$", "vector\nby scalar", (3, 1), (1, 1),
         ((3, 1), "$m \\times 1$"), ((1, 3), "$1 \\times m$"), "num"),
        ("$\\partial\\mathbf{Y}/\\partial x$", "matrix\nby scalar", (2, 3), (1, 1),
         ((2, 3), "$r \\times s$"), None, "num"),
        ("$\\partial y/\\partial\\mathbf{x}$", "scalar\nby vector", (1, 1), (4, 1),
         ((1, 4), "$1 \\times n$"), ((4, 1), "$n \\times 1$\nthe gradient"), "den"),
        ("$\\partial\\mathbf{y}/\\partial\\mathbf{x}$", "vector\nby vector", (3, 1), (4, 1),
         ((3, 4), "$m \\times n$\nthe Jacobian"), ((4, 3), "$n \\times m$"), "num"),
        ("$\\partial y/\\partial\\mathbf{X}$", "scalar\nby matrix", (1, 1), (4, 2),
         ((2, 4), "$q \\times p$"), ((4, 2), "$p \\times q$\nthe shape of $\\mathbf{X}$"), "den"),
    ]
    y_title, y_bar, y_num, y_den = 5.55, 4.05, 2.35, 0.95

    def cells(ax, cx, y, shape, anchor, used=False, context=False):
        rows, cols = shape
        w, h = cols * s, rows * s
        y0 = {"bottom": y, "top": y - h, "centre": y - h / 2}[anchor]
        if used:
            edge, face = ACCENT, (*plt.matplotlib.colors.to_rgb(ACCENT), 0.28)
        elif context:
            edge, face = INK, (*plt.matplotlib.colors.to_rgb(MUTED), 0.45)
        else:
            edge, face = INK, "none"
        for i in range(rows):
            for j in range(cols):
                ax.add_patch(plt.Rectangle((cx - w / 2 + j * s, y0 + i * s), s, s,
                                           facecolor=face, edgecolor=edge, lw=1.3))
        return y0

    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99)
    for k, (symbol, name, top, bottom, num, den, used) in enumerate(cases):
        cx = k * step
        ax.text(cx, y_title, symbol, ha="center", va="center", fontsize=15, color=INK)
        ax.text(cx, y_title - 0.48, name, ha="center", va="center", fontsize=11, color=INK, linespacing=1.15)
        # The derivative as a fraction of shapes: what is differentiated over
        # what it is differentiated by.
        cells(ax, cx, y_bar + 0.1, top, "bottom", context=True)
        ax.plot([cx - 0.36, cx + 0.36], [y_bar, y_bar], color=INK, lw=1.3)
        cells(ax, cx, y_bar - 0.1, bottom, "top", context=True)
        for y, result, key in ((y_num, num, "num"), (y_den, den, "den")):
            if result is None:
                ax.text(cx, y, "rarely\nused", ha="center", va="center", fontsize=11, color=INK, linespacing=1.15)
                continue
            shape, label = result
            y0 = cells(ax, cx, y, shape, "centre", used=(used == key))
            ax.text(cx, y0 - 0.1, label, ha="center", va="top", fontsize=11,
                    color=ACCENT if used == key else INK, linespacing=1.2)
    for y, text in ((y_bar, "the derivative\nas shapes"), (y_num, "numerator\nlayout"), (y_den, "denominator\nlayout")):
        ax.text(-1.55, y, text, ha="center", va="center", fontsize=12, color=INK, linespacing=1.2)
    ax.plot([-2.2, 5 * step + 0.65], [3.05, 3.05], color=MUTED, lw=1.0)
    ax.set_xlim(-2.3, 5 * step + 0.75)
    ax.set_ylim(-0.2, 5.9)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_stationary(out, dpi):
    cases = [
        ("Minimum", np.diag([1.0, 2.0])),
        ("Saddle point", np.diag([1.0, -2.0])),
        ("Maximum", np.diag([-1.0, -2.0])),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), layout="constrained", sharey=True)
    g1, g2 = np.meshgrid(np.linspace(-2, 2, 200), np.linspace(-2, 2, 200))
    q1, q2 = np.meshgrid(np.linspace(-1.6, 1.6, 7), np.linspace(-1.6, 1.6, 7))
    for ax, (name, H) in zip(axes, cases):
        F = 0.5 * (H[0, 0] * g1**2 + H[1, 1] * g2**2)
        levels = np.unique(np.concatenate([-np.array([3.0, 1.8, 0.9, 0.3]), [0.0], np.array([0.3, 0.9, 1.8, 3.0])]))
        ax.contour(g1, g2, F, levels=levels, colors=MUTED, linewidths=0.9, linestyles="solid")
        ax.quiver(q1, q2, H[0, 0] * q1, H[1, 1] * q2, color=BLUE, angles="xy", scale_units="xy", scale=7.5, width=0.006)
        ax.plot(0, 0, ls="none", marker="o", ms=8, color=ACCENT, zorder=4)
        eig = np.linalg.eigvalsh(H)
        ax.set_aspect("equal")
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_xticks([-2, 0, 2])
        ax.set_yticks([-2, 0, 2])
        ax.set_xlabel("$x_1$", fontsize=12, color=INK)
        title(ax, f"{name}: $\\lambda$ = {eig[0]:g}, {eig[1]:g}")
        tidy(ax)
        print(f"stationary: {name}: eigenvalues of the Hessian {eig[0]:g}, {eig[1]:g}")
    axes[0].set_ylabel("$x_2$", fontsize=12, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_finite(out, dpi):
    x0 = 1.0
    exact = np.exp(x0)
    h = np.logspace(-15, -1, 300)
    forward = np.abs((np.exp(x0 + h) - np.exp(x0)) / h - exact)
    central = np.abs((np.exp(x0 + h) - np.exp(x0 - h)) / (2 * h) - exact)
    for name, err in (("forward", forward), ("central", central)):
        i = int(np.argmin(np.where(err > 0, err, np.inf)))
        print(f"finite: {name} difference: smallest error {err[i]:.1e} at h = {h[i]:.1e}; "
              f"error at h = 1e-5: {err[np.argmin(np.abs(h - 1e-5))]:.1e}")
    print(f"finite: machine epsilon {np.finfo(float).eps:.1e}, its square root {np.sqrt(np.finfo(float).eps):.1e}, "
          f"its cube root {np.finfo(float).eps ** (1 / 3):.1e}")

    fig, ax = plt.subplots(figsize=(7.5, 4.3), layout="constrained")
    ax.loglog(h, forward, color=BLUE, lw=1.6)
    ax.loglog(h, np.where(central > 0, central, np.nan), color=ACCENT, lw=1.6, ls=(0, (5, 1.5)))
    ax.annotate("forward difference", (2e-7, 2e-6), fontsize=11, color=BLUE)
    ax.annotate("central difference", (2e-4, 4e-11), fontsize=11, color=ACCENT)
    ax.annotate("rounding error\ngrows as $1/h$", (2e-15, 2e-10), fontsize=11, color=INK)
    ax.annotate("truncation error\ngrows as $h$ or $h^2$", (4e-5, 3e-3), fontsize=11, color=INK)
    ax.set_xlabel("step $h$", fontsize=12, color=INK)
    ax.set_ylabel("error of the derivative", fontsize=12, color=INK)
    ax.set_ylim(1e-13, 1.0)
    title(ax, "Derivative of $e^x$ at $x = 1$ by finite differences")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def check_identities(out=None, dpi=None, seed=0):
    """Every identity in the post against a central difference."""
    rng = np.random.default_rng(seed)
    n, m = 5, 4
    x = rng.standard_normal(n)
    a = rng.standard_normal(n)
    A = rng.standard_normal((n, n))
    B = rng.standard_normal((m, n))
    b = rng.standard_normal(m)

    def report(name, exact, numeric):
        print(f"check: {name:34s} largest deviation {np.abs(exact - numeric).max():.1e}")

    # Scalar by vector, written as gradients (denominator layout).
    report("grad a^T x = a", a, numerical_gradient(lambda z: a @ z, x))
    report("grad x^T x = 2x", 2 * x, numerical_gradient(lambda z: z @ z, x))
    report("grad (x^T a)^2 = 2 (a^T x) a", 2 * (a @ x) * a, numerical_gradient(lambda z: (z @ a) ** 2, x))
    report("grad x^T A x = (A + A^T) x", (A + A.T) @ x, numerical_gradient(lambda z: z @ A @ z, x))
    report("grad |Bx - b|^2 = 2 B^T (Bx - b)", 2 * B.T @ (B @ x - b),
           numerical_gradient(lambda z: np.sum((B @ z - b) ** 2), x))
    # Vector by vector: Jacobians (numerator layout).
    report("Jacobian of Bx = B", B, numerical_jacobian(lambda z: B @ z, x))
    report("Jacobian of x^T A = A^T", A.T, numerical_jacobian(lambda z: z @ A, x))
    report("Jacobian of tanh(x) = diag(1 - tanh^2)", np.diag(1 - np.tanh(x) ** 2),
           numerical_jacobian(np.tanh, x))
    # Chain rule: gradient of f(g(x)) with g(x) = Bx and f(u) = sum(tanh(u)).
    report("chain rule: B^T (1 - tanh^2(Bx))", B.T @ (1 - np.tanh(B @ x) ** 2),
           numerical_gradient(lambda z: np.sum(np.tanh(B @ z)), x))
    # Hessian of x^T A x, as the Jacobian of its gradient.
    report("Hessian of x^T A x = A + A^T", A + A.T, numerical_jacobian(lambda z: (A + A.T) @ z, x))
    # Scalar by matrix (denominator layout: same shape as the matrix).
    X = rng.standard_normal((n, n)) + 3.0 * np.eye(n)
    c, d = rng.standard_normal(n), rng.standard_normal(n)
    W = rng.standard_normal((n, 3))
    Y = rng.standard_normal((m, 3))
    report("d a^T X b / dX = a b^T", np.outer(c, d), numerical_gradient(lambda Z: c @ Z @ d, X))
    report("d tr(A X) / dX = A^T", A.T, numerical_gradient(lambda Z: np.trace(A @ Z), X))
    report("d tr(X^T A X) / dX = (A + A^T) X", (A + A.T) @ X, numerical_gradient(lambda Z: np.trace(Z.T @ A @ Z), X))
    report("d |X|_F^2 / dX = 2X", 2 * X, numerical_gradient(lambda Z: np.sum(Z**2), X))
    report("d ln det X / dX = X^-T", np.linalg.inv(X).T,
           numerical_gradient(lambda Z: np.log(np.linalg.det(Z)), X))
    report("d |BW - Y|_F^2 / dW = 2 B^T (BW - Y)", 2 * B.T @ (B @ W - Y),
           numerical_gradient(lambda Z: np.sum((B @ Z - Y) ** 2), W))


FIGURES = {
    "gradient": ("ml-md-gradient.png", fig_gradient),
    "layouts": ("ml-md-layouts.png", fig_layouts),
    "stationary": ("ml-md-stationary.png", fig_stationary),
    "finite": ("ml-md-finite-differences.png", fig_finite),
    "check": (None, check_identities),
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
