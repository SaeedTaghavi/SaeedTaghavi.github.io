"""
scripts/ml_regularisation.py

Motivation
----------
Figures and numbers for the blog post "Regularisation: one idea in many
forms". The goal is to show regularisation outside regression, where it began:
as the cure for a problem whose direct solution exists and is useless, and as
a statement about what kind of answer is expected. It is pursued with one
small inverse problem, the unblurring of a signal of 120 points, solved with
plain NumPy, and with scikit-learn's lasso for the one penalty that has no
closed form.

What it measures
----------------
* illposed:  a signal is blurred and a little noise is added. The direct
             inversion, Tikhonov regularisation at three strengths, and the
             error of the result against the strength.
* early:     gradient descent on the same problem, stopped after t steps,
             against Tikhonov regularisation with lambda = 1 / (eta t).
* kinds:     a noisy staircase signal cleaned with two penalties on its
             differences: a quadratic one, which prefers smooth signals, and
             an absolute one (total variation), which prefers flat pieces.
* balls:     the unit "balls" of five penalties in two dimensions.

Usage
-----
    pip install -r scripts/requirements.txt
    python scripts/ml_regularisation.py
    python scripts/ml_regularisation.py --only early
    python scripts/ml_regularisation.py --out-dir /tmp/figs --dpi 600
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#13212b"
MUTED = "#a3b1ba"
ACCENT = "#cf3e24"
# Same roles as the site figures: grey for the truth, which is the reference,
# blue for the data and for the plain method, red for the regularised result.
BLUE = "#1a5188"
AMBER = "#efb93a"
AMBER_EDGE = "#a87412"  # amber marks need a darker edge on white
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "blog" / "posts" / "img"


def blur_problem(n=120, width=4.0, noise=0.002, seed=0):
    """A signal, the matrix that blurs it, and the blurred signal with a little noise."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    truth = np.where((x > 0.2) & (x < 0.4), 1.0, 0.0) + 0.8 * np.exp(-0.5 * ((x - 0.7) / 0.07) ** 2)
    i = np.arange(n)
    A = np.exp(-0.5 * ((i[:, None] - i[None, :]) / width) ** 2)  # each point becomes a Gaussian average of its neighbours
    A /= A.sum(axis=1, keepdims=True)
    b = A @ truth + noise * rng.standard_normal(n)
    return x, truth, A, b


def tikhonov(A, b, lam):
    """Minimise ||A u - b||^2 + lam ||u||^2."""
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)


def rms(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=11)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=13, color=INK)


def fig_illposed(out, dpi):
    x, truth, A, b = blur_problem()
    sv = np.linalg.svd(A, compute_uv=False)
    print(f"illposed: {len(x)} unknowns; singular values of the blur from {sv[0]:.3f} down to {sv[-1]:.1e}; "
          f"condition number {sv[0] / sv[-1]:.1e}")
    print(f"illposed: the blur changes the signal by {rms(A @ truth, truth):.3f} (RMS); the noise has size 0.002")
    naive = np.linalg.solve(A, b)
    clean = np.linalg.solve(A, A @ truth)
    print(f"illposed: direct inversion of the noisy data: largest value {np.abs(naive).max():.1e}, RMS error {rms(naive, truth):.1e}")
    print(f"illposed: direct inversion of data without noise: RMS error {rms(clean, truth):.1e}")

    lams = np.logspace(-9, 1, 101)
    errors = np.array([rms(tikhonov(A, b, lam), truth) for lam in lams])
    best = float(lams[np.argmin(errors)])
    weak = float(lams[(lams < best) & (errors >= 0.25)].max())  # weak enough for the noise to show
    shown = (weak, best, 1.0)
    for lam in shown:
        u = tikhonov(A, b, lam)
        print(f"illposed: Tikhonov, lambda = {lam:.1e}: RMS error {rms(u, truth):.3f}, largest value {np.abs(u).max():.2f}, "
              f"misfit to the data {rms(A @ u, b):.4f}")
    print(f"illposed: RMS error of the blurred data taken as the answer: {rms(b, truth):.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), layout="constrained")
    ax = axes[0, 0]
    ax.plot(x, truth, color=MUTED, lw=2.4)
    ax.plot(x, b, color=BLUE, lw=1.4, marker="o", ms=2.5)
    ax.annotate("the signal", (0.41, 0.93), fontsize=11, color=INK)
    ax.annotate("what is measured:\nblurred, with noise", (0.62, 1.04), fontsize=11, color=BLUE)
    ax.set_ylim(-0.25, 1.3)
    title(ax, "The problem")
    tidy(ax)

    ax = axes[0, 1]
    ax.plot(x, naive, color=BLUE, lw=1.0)
    ax.plot(x, truth, color=MUTED, lw=2.4)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax.yaxis.get_offset_text().set_color(INK)
    ax.yaxis.get_offset_text().set_fontsize(11)
    title(ax, "Undoing the blur directly")
    tidy(ax)

    ax = axes[1, 0]
    ax.plot(x, truth, color=MUTED, lw=2.4)
    ax.plot(x, tikhonov(A, b, shown[2]), color=INK, lw=1.3, ls=(0, (5, 2)))
    ax.plot(x, tikhonov(A, b, shown[0]), color=BLUE, lw=1.0)
    ax.plot(x, tikhonov(A, b, shown[1]), color=ACCENT, lw=1.9)
    ax.set_ylim(-0.25, 1.3)
    ax.set_xlabel("position", fontsize=12, color=INK)
    title(ax, "With a penalty, at three strengths")
    tidy(ax)

    ax = axes[1, 1]
    ax.plot(lams, errors, color=BLUE, lw=1.8)
    for lam, colour, marker in ((shown[0], BLUE, "o"), (shown[1], ACCENT, "o"), (shown[2], INK, "s")):
        ax.plot(lam, rms(tikhonov(A, b, lam), truth), ls="none", marker=marker, ms=8, color=colour, zorder=4)
    ax.annotate("too weak:\nnoise wins", (1.2e-6, 0.3), fontsize=11, color=BLUE)
    ax.annotate("best", (best * 0.35, errors.min() - 0.055), fontsize=11, color=ACCENT)
    ax.annotate("too strong:\nblurred again", (2.5e-3, 0.37), fontsize=11, color=INK)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 0.55)
    ax.set_xlabel("strength of the penalty, $\\lambda$", fontsize=12, color=INK)
    ax.set_ylabel("RMS error of the result", fontsize=12, color=INK)
    title(ax, "The error against the strength")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_early(out, dpi):
    x, truth, A, b = blur_problem()
    U, s, Vt = np.linalg.svd(A)
    eta = 1.0 / s[0] ** 2  # the largest safe step is below 2 / s_max^2
    coeff = U.T @ b

    def descent(t):
        """Gradient descent on ||A u - b||^2 / 2 from u = 0, after t steps, without the loop."""
        return Vt.T @ ((1.0 - (1.0 - eta * s**2) ** t) / s * coeff)

    # Check the shortcut against the loop itself.
    u = np.zeros_like(b)
    for _ in range(200):
        u = u + eta * A.T @ (b - A @ u)
    print(f"early: the shortcut and 200 real steps differ by at most {np.abs(u - descent(200)).max():.1e}")

    steps = np.unique(np.round(np.logspace(0, 7, 141)).astype(np.int64))
    err_gd = np.array([rms(descent(float(t)), truth) for t in steps])
    err_tik = np.array([rms(tikhonov(A, b, 1.0 / (eta * t)), truth) for t in steps])
    t_best = int(steps[np.argmin(err_gd)])
    lams = np.logspace(-9, 1, 201)
    tik_all = np.array([rms(tikhonov(A, b, lam), truth) for lam in lams])
    print(f"early: step length eta = {eta:.3f}")
    print(f"early: gradient descent is best after {t_best} steps, RMS error {err_gd.min():.3f}; "
          f"the matching lambda = 1 / (eta t) is {1.0 / (eta * t_best):.1e}")
    print(f"early: Tikhonov is best at lambda = {lams[np.argmin(tik_all)]:.1e}, RMS error {tik_all.min():.3f}")
    t_late = int(steps[(steps > t_best) & (err_gd >= 0.25)].min())  # late enough for the noise to show
    for t in (10, t_best, t_late):
        print(f"early: after {t} steps: RMS error {rms(descent(float(t)), truth):.3f}; "
              f"Tikhonov at lambda = 1 / (eta t): {rms(tikhonov(A, b, 1.0 / (eta * t)), truth):.3f}")
    print(f"early: largest gap between the two curves: {np.abs(err_gd - err_tik).max():.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    ax = axes[0]
    ax.plot(steps, err_gd, color=ACCENT, lw=2.0)
    ax.plot(steps, err_tik, color=INK, lw=1.4, ls=(0, (5, 2)))
    ax.plot(t_best, err_gd.min(), ls="none", marker="o", ms=8, color=ACCENT, zorder=4)
    ax.annotate("gradient descent,\nstopped after $t$ steps", (40, 0.18), fontsize=11, color=ACCENT)
    ax.annotate("penalty with\n$\\lambda = 1/(\\eta t)$", (2.5, 0.36), fontsize=11, color=INK)
    ax.set_xscale("log")
    ax.set_ylim(0.0, 0.45)
    ax.set_xlabel("number of steps $t$", fontsize=12, color=INK)
    ax.set_ylabel("RMS error of the result", fontsize=12, color=INK)
    title(ax, "Stopping early is a penalty")
    tidy(ax)

    ax = axes[1]
    ax.plot(x, truth, color=MUTED, lw=2.4)
    ax.plot(x, descent(10.0), color=INK, lw=1.3, ls=(0, (5, 2)))
    ax.plot(x, descent(float(t_late)), color=BLUE, lw=1.0)
    ax.plot(x, descent(float(t_best)), color=ACCENT, lw=1.9)
    ax.set_ylim(-0.25, 1.3)
    ax.set_xlabel("position", fontsize=12, color=INK)
    title(ax, f"After 10, {t_best} and {t_late:,} steps")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_kinds(out, dpi, n=120, noise=0.15, seed=1):
    from sklearn.linear_model import Lasso

    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, n)
    truth = np.select([x < 0.2, x < 0.45, x < 0.7, x < 0.85], [0.0, 1.0, 0.3, 1.4], default=0.6)
    b = truth + noise * rng.standard_normal(n)
    D = np.diff(np.eye(n), axis=0)  # the differences between neighbours

    def smooth(lam):
        """Minimise ||u - b||^2 + lam ||D u||^2: large differences are expensive, small ones almost free."""
        return np.linalg.solve(np.eye(n) + lam * D.T @ D, b)

    steps_up = np.tril(np.ones((n, n)))[:, 1:]  # a signal written as the running sum of its jumps

    def flat(lam):
        """Minimise ||u - b||^2 / (2n) + lam ||D u||_1: every difference costs in proportion to its size."""
        model = Lasso(alpha=lam, max_iter=200000, tol=1e-9).fit(steps_up, b)
        return model.intercept_ + steps_up @ model.coef_, int(np.sum(model.coef_ != 0))

    lam_s = np.logspace(-2, 3, 101)
    err_s = np.array([rms(smooth(lam), truth) for lam in lam_s])
    lam_f = np.logspace(-4, -1, 61)
    err_f = np.array([rms(flat(lam)[0], truth) for lam in lam_f])
    best_s, best_f = float(lam_s[np.argmin(err_s)]), float(lam_f[np.argmin(err_f)])
    u_s, (u_f, jumps) = smooth(best_s), flat(best_f)
    print(f"kinds: noisy signal: RMS error {rms(b, truth):.3f}; the true signal has {int(np.sum(np.diff(truth) != 0))} jumps")
    print(f"kinds: quadratic penalty on the differences, best lambda {best_s:.2f}: RMS error {err_s.min():.3f}")
    print(f"kinds: absolute penalty on the differences, best lambda {best_f:.4f}: RMS error {err_f.min():.3f}, "
          f"{jumps} differences that are not zero")
    edge = int(np.argmax(np.abs(np.diff(truth))))
    for name, u in (("quadratic", u_s), ("absolute", u_f)):
        width = int(np.sum(np.abs(u[edge - 8:edge + 9] - truth[edge - 8:edge + 9]) > 0.15))
        print(f"kinds: {name}: points near the largest jump that are off by more than 0.15: {width} of 17")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7), layout="constrained", sharey=True)
    panels = (("The measurement", b, BLUE), ("Penalty on squared differences", u_s, ACCENT),
              ("Penalty on absolute differences", u_f, ACCENT))
    for ax, (name, u, colour) in zip(axes, panels):
        ax.plot(x, truth, color=MUTED, lw=2.4)
        if u is b:
            ax.plot(x, u, ls="none", marker="o", ms=3, color=colour)
        else:
            ax.plot(x, u, color=colour, lw=1.8)
        ax.set_xlabel("position", fontsize=12, color=INK)
        title(ax, name)
        tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_balls(out, dpi):
    g1, g2 = np.meshgrid(np.linspace(-1.25, 1.25, 500), np.linspace(-1.25, 1.25, 500))
    a1, a2 = np.abs(g1), np.abs(g2)
    shapes = (
        ("$q = 1/2$", np.sqrt(a1) + np.sqrt(a2), "corners, not convex"),
        ("$q = 1$, lasso", a1 + a2, "corners, convex"),
        ("elastic net", (0.5 * (a1 + a2) + 0.25 * (g1**2 + g2**2)) / 0.75, "corners, convex"),
        ("$q = 2$, ridge", g1**2 + g2**2, "no corners, convex"),
        ("$q = \\infty$", np.maximum(a1, a2), "corners off the axes"),
    )
    fig, axes = plt.subplots(1, 5, figsize=(10.5, 2.75), layout="constrained")
    for ax, (name, value, remark) in zip(axes, shapes):
        ax.axhline(0.0, color=MUTED, lw=0.9)
        ax.axvline(0.0, color=MUTED, lw=0.9)
        ax.contourf(g1, g2, value, levels=[0.0, 1.0], colors=[BLUE], alpha=0.16)
        ax.contour(g1, g2, value, levels=[1.0], colors=[BLUE], linewidths=1.8)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(name, fontsize=12, color=INK)
        ax.set_xlabel(remark, fontsize=11, color=INK)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


FIGURES = {
    "illposed": ("ml-reg-illposed.png", fig_illposed),
    "early": ("ml-reg-early-stopping.png", fig_early),
    "kinds": ("ml-reg-kinds.png", fig_kinds),
    "balls": ("ml-reg-balls.png", fig_balls),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", choices=sorted(FIGURES), default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main():
    warnings.simplefilter("ignore")  # the direct inversion is ill-conditioned on purpose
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
