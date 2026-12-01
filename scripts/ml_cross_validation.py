"""
scripts/ml_cross_validation.py

Motivation
----------
Figures and numbers for the blog post "Cross-validation: choosing a model
without fooling yourself". The goal is to show where the "lambda chosen by
cross-validation" in the exercises on linear regression comes from, how far
that choice can be trusted, and how the method goes wrong. It is pursued with
the lasso on the diabetes data of scikit-learn, the same model and the same
split as in the exercises, and with a data set of pure noise for the mistake
that cross-validation is most often used to hide.

What it measures
----------------
* folds:     a drawing of 5-fold cross-validation. No computation.
* curve:     the cross-validation error of the lasso against lambda, fold by
             fold and on average, the lambda with the smallest error, the
             lambda of the one-standard-error rule, and both on the
             regularisation path and on the test set.
* stability: the lambda chosen by a single hold-out split, by 5-fold and by
             10-fold cross-validation, each repeated with 200 different
             random divisions of the same patients.
* leak:      50 examples of pure noise with 1000 features. Features are
             selected before cross-validation, which is wrong, and inside
             it, which is right.

Usage
-----
    pip install -r scripts/requirements.txt
    python scripts/ml_cross_validation.py
    python scripts/ml_cross_validation.py --only curve
    python scripts/ml_cross_validation.py --out-dir /tmp/figs --dpi 600
"""

import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

INK = "#13212b"
MUTED = "#a3b1ba"
ACCENT = "#cf3e24"
# Same roles as the site figures: grey for context, blue for data and for the
# part that is trained on, vermilion for the result and for the part that is
# validated on, amber for the test set, which is a third kind of data.
BLUE = "#1a5188"
AMBER = "#efb93a"
AMBER_EDGE = "#a87412"  # amber marks need a darker edge on white
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "blog" / "posts" / "img"


def diabetes():
    """The diabetes data, split and standardised as in the exercises post."""
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    data = load_diabetes(scaled=False)
    X_tr, X_te, y_tr, y_te = train_test_split(data.data, data.target, test_size=0.2, random_state=0)
    mean, std = X_tr.mean(axis=0), X_tr.std(axis=0)
    return list(data.feature_names), (X_tr - mean) / std, (X_te - mean) / std, y_tr, y_te


def tidy(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=11)


def title(ax, text):
    ax.set_title(text, loc="left", fontsize=13, color=INK)


def fig_folds(out, dpi):
    k = 5
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    width, height, gap = 1.0, 0.5, 0.06
    for row in range(k):
        y = (k - row) * (height + 0.22)
        ax.text(-0.25, y + height / 2, f"round {row + 1}", ha="right", va="center", fontsize=12, color=INK)
        for col in range(k):
            held_out = col == row
            ax.add_patch(plt.Rectangle((col * (width + gap), y), width, height,
                                       facecolor=ACCENT if held_out else BLUE,
                                       alpha=0.9 if held_out else 0.28, edgecolor=ACCENT if held_out else BLUE, lw=1.2))
            ax.text(col * (width + gap) + width / 2, y + height / 2, "validate" if held_out else "train",
                    ha="center", va="center", fontsize=11, color="white" if held_out else INK)
        ax.annotate("", (k * (width + gap) + 0.55, y + height / 2), (k * (width + gap) + 0.05, y + height / 2),
                    arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4))
        ax.text(k * (width + gap) + 0.65, y + height / 2, f"error {row + 1}", va="center", fontsize=12, color=ACCENT)
    top = k * (height + 0.22) + height
    for col in range(k):
        ax.text(col * (width + gap) + width / 2, top + 0.14, f"fold {col + 1}", ha="center", fontsize=11, color=INK)
    # The test set stands apart: it takes no part in any round.
    x_test = k * (width + gap) + 2.0
    ax.add_patch(plt.Rectangle((x_test, height + 0.22), 0.9, top - (height + 0.22), facecolor=AMBER, alpha=0.5,
                               edgecolor=AMBER_EDGE, lw=1.4))
    ax.text(x_test + 0.45, (top + height + 0.22) / 2, "test set:\nnot used\nuntil the\nvery end", ha="center",
            va="center", fontsize=11, color=INK, linespacing=1.3)
    ax.text(k * (width + gap) + 0.65, 0.32, "average of the five\n= cross-validation error", va="center",
            fontsize=12, color=ACCENT, linespacing=1.3)
    ax.text((k * (width + gap) - gap) / 2, 0.32, "the training data, cut into five folds", ha="center", va="center",
            fontsize=12, color=INK)
    ax.set_xlim(-1.45, x_test + 1.05)
    ax.set_ylim(0.0, top + 0.45)
    ax.axis("off")
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_curve(out, dpi):
    from sklearn.linear_model import Lasso, LassoCV, LinearRegression, lasso_path

    names, Z_tr, Z_te, y_tr, y_te = diabetes()
    cv = LassoCV(cv=5, random_state=0).fit(Z_tr, y_tr)
    lams = cv.alphas_  # from large to small
    errors = cv.mse_path_  # one row per lambda, one column per fold
    mean, se = errors.mean(axis=1), errors.std(axis=1, ddof=1) / np.sqrt(errors.shape[1])
    i_min = int(np.argmin(mean))
    i_1se = int(np.flatnonzero(mean <= mean[i_min] + se[i_min])[0])  # the largest lambda within one standard error
    lam_min, lam_1se = float(lams[i_min]), float(lams[i_1se])
    print(f"curve: {len(lams)} values of lambda from {lams.max():.1f} down to {lams.min():.3f}, {errors.shape[1]} folds")
    print(f"curve: scikit-learn's choice alpha_ = {cv.alpha_:.3f}")
    for label, i in (("smallest error", i_min), ("one-standard-error rule", i_1se)):
        print(f"curve: {label}: lambda = {lams[i]:.3f}, mean squared error {mean[i]:.0f} +- {se[i]:.0f} "
              f"(RMS {np.sqrt(mean[i]):.1f}); per fold RMS: " + ", ".join(f"{np.sqrt(e):.1f}" for e in errors[i]))
    flat = lams[mean <= 1.01 * mean[i_min]]
    print(f"curve: the mean error is within 1% of its minimum for lambda from {flat.min():.3f} to {flat.max():.2f}")
    print(f"curve: mean squared error at the largest lambda (no features) {mean[0]:.0f}, at the smallest {mean[-1]:.0f}")

    def score(model):
        r = y_te - model.predict(Z_te)
        return 1 - np.sum(r**2) / np.sum((y_te - y_te.mean()) ** 2), np.abs(r).mean(), np.sqrt(np.mean(r**2))

    print("curve: on the 89 test patients")
    for label, model in (("no penalty", LinearRegression().fit(Z_tr, y_tr)),
                         (f"lambda = {lam_min:.3f}", Lasso(alpha=lam_min).fit(Z_tr, y_tr)),
                         (f"lambda = {lam_1se:.2f}", Lasso(alpha=lam_1se).fit(Z_tr, y_tr))):
        r2, mae, rmse = score(model)
        kept = [n for n, c in zip(names, model.coef_) if c != 0]
        print(f"curve:   {label:16s} R^2 {r2:.3f}, MAE {mae:.1f}, RMS {rmse:.1f}; {len(kept)} features: {', '.join(kept)}")

    # Scaling inside the folds, as a pipeline does it, against scaling once beforehand.
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import GridSearchCV, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    data = load_diabetes(scaled=False)
    X_tr, _, _, _ = train_test_split(data.data, data.target, test_size=0.2, random_state=0)
    search = GridSearchCV(make_pipeline(StandardScaler(), Lasso(max_iter=50000)), {"lasso__alpha": lams}, cv=5,
                          scoring="neg_mean_squared_error").fit(X_tr, y_tr)
    print(f"curve: with the scaling inside every fold the choice is lambda = {search.best_params_['lasso__alpha']:.3f}")

    path_lams, path_w, _ = lasso_path(Z_tr, y_tr - y_tr.mean(), alphas=np.logspace(2, -2, 200))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5), layout="constrained")
    ax = axes[0]
    for j, fold in enumerate(errors.T):
        ax.plot(lams, np.sqrt(fold), color=MUTED, lw=0.9, label="each of the five folds" if j == 0 else None)
    ax.plot(lams, np.sqrt(mean), color=BLUE, lw=2.0, label="their mean")
    ax.plot(lam_min, np.sqrt(mean[i_min]), ls="none", marker="o", ms=8, color=ACCENT, zorder=4)
    ax.plot(lam_1se, np.sqrt(mean[i_1se]), ls="none", marker="s", ms=7, mfc="white", mec=INK, mew=1.5, zorder=4)
    ax.annotate("smallest error,\n$\\lambda$ = %.2f" % lam_min, (lam_min, np.sqrt(mean[i_min]) + 0.5), (0.11, 62),
                fontsize=11, color=ACCENT, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.annotate("one-standard-error\nrule, $\\lambda$ = %.1f" % lam_1se, (lam_1se, np.sqrt(mean[i_1se]) + 0.6), (0.9, 68),
                fontsize=11, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="upper left")
    ax.set_xscale("log")
    ax.set_xlim(lams.min(), lams.max())
    ax.set_ylim(46, 84)
    ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
    ax.set_ylabel("RMS error on the fold left out", fontsize=12, color=INK)
    title(ax, "The error that cross-validation measures")
    tidy(ax)

    ax = axes[1]
    colour = {n: INK for n in names} | {"bmi": ACCENT, "s5": ACCENT, "bp": ACCENT, "s1": BLUE, "s2": BLUE}
    for n, w in zip(names, path_w):
        ax.plot(path_lams, w, color=colour[n], lw=1.8 if colour[n] != INK else 1.1)
    ax.axhline(0.0, color=MUTED, lw=1.0)
    ax.axvline(lam_min, color=ACCENT, lw=1.4, ls=(0, (4, 2)))
    ax.axvline(lam_1se, color=INK, lw=1.4, ls=(0, (1, 1.5)))
    ax.annotate("smallest\nerror", (lam_min, 37), xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                fontsize=11, color=ACCENT)
    ax.annotate("one-standard-\nerror rule", (lam_1se, 37), xytext=(6, 0), textcoords="offset points", va="center",
                fontsize=11, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(lams.min(), lams.max())
    ax.set_ylim(-36, 42)
    ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
    ax.set_ylabel("weight of the standardised feature", fontsize=12, color=INK)
    title(ax, "The two choices on the path")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_stability(out, dpi, repeats=200):
    from sklearn.linear_model import Lasso, LassoCV
    from sklearn.model_selection import KFold, ShuffleSplit

    names, Z_tr, Z_te, y_tr, y_te = diabetes()
    grid = np.logspace(1.7, -2, 60)

    def test_r2(lam):
        model = Lasso(alpha=lam).fit(Z_tr, y_tr)
        r = y_te - model.predict(Z_te)
        return 1 - np.sum(r**2) / np.sum((y_te - y_te.mean()) ** 2), int(np.sum(model.coef_ != 0))

    schemes = {
        "one hold-out split, 80 : 20": lambda s: ShuffleSplit(n_splits=1, test_size=0.2, random_state=s),
        "5-fold": lambda s: KFold(5, shuffle=True, random_state=s),
        "10-fold": lambda s: KFold(10, shuffle=True, random_state=s),
    }
    chosen = {}
    for label, make in schemes.items():
        picks = np.array([LassoCV(alphas=grid, cv=make(s)).fit(Z_tr, y_tr).alpha_ for s in range(repeats)])
        chosen[label] = picks
        scores = np.array([test_r2(lam) for lam in np.unique(picks)])
        lookup = dict(zip(np.unique(picks), scores))
        r2 = np.array([lookup[p][0] for p in picks])
        kept = np.array([lookup[p][1] for p in picks])
        q = np.percentile(picks, [5, 50, 95])
        print(f"stability: {label:28s} lambda: median {q[1]:.2f}, 90% between {q[0]:.2f} and {q[2]:.2f}, "
              f"from {picks.min():.2f} to {picks.max():.2f}; at the lower end of the grid: {int(np.sum(picks == grid.min()))}; "
              f"features kept: {int(kept.min())} to {int(kept.max())}; "
              f"test R^2 of the chosen model: {r2.min():.3f} to {r2.max():.3f}")
    loo = LassoCV(alphas=grid, cv=len(y_tr)).fit(Z_tr, y_tr)
    print(f"stability: leave-one-out, {len(y_tr)} folds, no randomness: lambda = {loo.alpha_:.2f}, "
          f"test R^2 {test_r2(loo.alpha_)[0]:.3f}")

    fig, ax = plt.subplots(figsize=(8.5, 3.9), layout="constrained")
    rng = np.random.default_rng(0)
    looks = (("one hold-out split, 80 : 20", INK, "o"), ("5-fold", BLUE, "s"), ("10-fold", ACCENT, "D"))
    for row, (label, colour, marker) in enumerate(looks):
        picks = chosen[label]
        ax.plot(picks, row + rng.uniform(-0.22, 0.22, picks.size), ls="none", marker=marker, ms=4.5, color=colour,
                alpha=0.55)
        ax.plot([np.median(picks)] * 2, [row - 0.36, row + 0.36], color=colour, lw=2.2)
    ax.set_yticks(range(3))
    ax.set_yticklabels([name for name, _, _ in looks], fontsize=11, color=INK)
    ax.set_ylim(-0.6, 2.6)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("the $\\lambda$ that was chosen", fontsize=12, color=INK)
    title(ax, f"The same data, divided at random {repeats} times")
    tidy(ax)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def leak(out=None, dpi=None, seed=0, n=50, p=1000, k=20, repeats=20):
    from sklearn.feature_selection import SelectKBest, f_regression
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.pipeline import make_pipeline

    wrong, right = [], []
    for s in range(repeats):
        rng = np.random.default_rng(seed + s)
        X = rng.standard_normal((n, p))
        y = rng.standard_normal(n)  # the target has nothing to do with the features
        folds = KFold(5, shuffle=True, random_state=s)

        def r2(pred):
            return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)

        best = SelectKBest(f_regression, k=k).fit(X, y).get_support()  # the mistake: all the data choose the features
        wrong.append(r2(cross_val_predict(LinearRegression(), X[:, best], y, cv=folds)))
        inside = make_pipeline(SelectKBest(f_regression, k=k), LinearRegression())
        right.append(r2(cross_val_predict(inside, X, y, cv=folds)))
    print(f"leak: {n} examples, {p} features of pure noise, the {k} best-looking features kept, {repeats} repetitions")
    print(f"leak: features selected before cross-validation: R^2 = {wrong[0]:.2f} in the first run, "
          f"mean {np.mean(wrong):.2f}, from {np.min(wrong):.2f} to {np.max(wrong):.2f}")
    print(f"leak: features selected inside every fold:        R^2 = {right[0]:.2f} in the first run, "
          f"mean {np.mean(right):.2f}, from {np.min(right):.2f} to {np.max(right):.2f}")


FIGURES = {
    "folds": ("ml-cv-folds.png", fig_folds),
    "curve": ("ml-cv-curve.png", fig_curve),
    "stability": ("ml-cv-stability.png", fig_stability),
    "leak": (None, leak),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", choices=sorted(FIGURES), default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main():
    warnings.simplefilter("ignore")  # the lasso warns when a tiny lambda has not fully converged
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
