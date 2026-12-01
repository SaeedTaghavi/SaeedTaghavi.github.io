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
* extras:    where the grid of lambda comes from, the cross-validation error
             of the elastic net for four mixing parameters, the
             leave-one-out error of ridge by a formula and by refitting, and
             the lasso chosen by AIC and BIC along its path.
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


def fig_extras(out, dpi):
    """Where the grid comes from, two hyperparameters at once, and two ways to choose lambda without folds."""
    from sklearn.linear_model import (ElasticNet, ElasticNetCV, Lasso, LassoCV, LassoLarsIC, LinearRegression, Ridge,
                                      RidgeCV)
    from sklearn.model_selection import KFold

    names, Z_tr, Z_te, y_tr, y_te = diabetes()
    N, P = Z_tr.shape
    yc = y_tr - y_tr.mean()

    def r2_test(model):
        r = y_te - model.predict(Z_te)
        return 1 - np.sum(r**2) / np.sum((y_te - y_te.mean()) ** 2)

    # 1. The grid of candidates: from the smallest lambda that empties the model, down three orders of magnitude.
    lam_max = np.abs(Z_tr.T @ yc).max() / N
    cv = LassoCV(cv=5).fit(Z_tr, y_tr)
    lams = cv.alphas_
    print(f"extras: lambda_max = max |x_j^T y| / N = {lam_max:.3f}; scikit-learn's grid runs from {lams.max():.3f} "
          f"to {lams.min():.4f}, {len(lams)} values, each {lams[0] / lams[1]:.4f} times the next")
    for factor in (1.001, 0.99, 0.9):
        kept = int(np.sum(Lasso(alpha=lam_max * factor).fit(Z_tr, y_tr).coef_ != 0))
        print(f"extras:   at {factor} lambda_max the lasso keeps {kept} features")
    mean_l = cv.mse_path_.mean(axis=1)
    se_l = cv.mse_path_.std(axis=1, ddof=1) / np.sqrt(5)
    i_min = int(np.argmin(mean_l))
    lam_min, lam_1se = float(lams[i_min]), float(lams[np.flatnonzero(mean_l <= mean_l[i_min] + se_l[i_min])[0]])

    # 2. The elastic net: one cross-validation curve for each mixing parameter.
    mixes = (0.1, 0.5, 0.9, 1.0)
    en = ElasticNetCV(l1_ratio=list(mixes), cv=5, max_iter=100000).fit(Z_tr, y_tr)
    curves = {}
    for k, mix in enumerate(mixes):
        mean = en.mse_path_[k].mean(axis=1)
        i = int(np.argmin(mean))
        model = ElasticNet(alpha=en.alphas_[k][i], l1_ratio=mix, max_iter=100000).fit(Z_tr, y_tr)
        curves[mix] = (en.alphas_[k], mean, i)
        print(f"extras: alpha = {mix}: grid from {en.alphas_[k].max():.1f} to {en.alphas_[k].min():.3f}; smallest CV error "
              f"{np.sqrt(mean[i]):.2f} (RMS) at lambda = {en.alphas_[k][i]:.3f}; {int(np.sum(model.coef_ != 0))} features; "
              f"test R^2 {r2_test(model):.3f}")
    print(f"extras: chosen pair: alpha = {en.l1_ratio_}, lambda = {en.alpha_:.3f}; test R^2 {r2_test(en):.3f}")
    spread = [np.sqrt(c[1][c[2]]) for c in curves.values()]
    print(f"extras: the four minima differ by {max(spread) - min(spread):.2f}; the five folds at the lasso minimum differ by "
          f"{np.sqrt(cv.mse_path_[i_min]).max() - np.sqrt(cv.mse_path_[i_min]).min():.1f}")
    wide = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0], cv=5, max_iter=100000).fit(Z_tr, y_tr)
    print(f"extras: with seven values of alpha the chosen pair is alpha = {wide.l1_ratio_}, lambda = {wide.alpha_:.3f}")

    # 3. Ridge: the leave-one-out error from one fit, by the formula, against refitting N times.
    A = np.column_stack([np.ones(N), Z_tr])  # the bias is a column of ones that is not penalised
    D = np.eye(P + 1)
    D[0, 0] = 0.0

    def loo_by_formula(lam):
        H = A @ np.linalg.solve(A.T @ A + N * lam * D, A.T)
        r = y_tr - H @ y_tr
        h = np.diag(H)
        return np.mean((r / (1.0 - h)) ** 2), np.mean(r**2) / (1.0 - h.mean()) ** 2  # exact, and generalised CV

    def loo_by_refitting(lam):
        errors = []
        for i in range(N):
            keep = np.arange(N) != i
            model = Ridge(alpha=N * lam).fit(Z_tr[keep], y_tr[keep])
            errors.append((y_tr[i] - model.predict(Z_tr[i:i + 1])[0]) ** 2)
        return np.mean(errors)

    ridge_lams = np.logspace(-3, 2, 101)
    loo = np.array([loo_by_formula(lam) for lam in ridge_lams])
    check_lams = np.logspace(-3, 2, 6)
    refit = np.array([loo_by_refitting(lam) for lam in check_lams])
    gaps = [abs(loo_by_formula(lam)[0] - e) for lam, e in zip(check_lams, refit)]
    print(f"extras: ridge, leave-one-out: formula against {N} refits at {len(check_lams)} values of lambda: "
          f"largest difference {max(gaps):.1e}")
    i_loo, i_gcv = int(np.argmin(loo[:, 0])), int(np.argmin(loo[:, 1]))
    sk = RidgeCV(alphas=ridge_lams * N).fit(Z_tr, y_tr)
    fold5 = np.array([np.mean([np.mean((y_tr[v] - Ridge(alpha=N * lam).fit(Z_tr[t], y_tr[t]).predict(Z_tr[v])) ** 2)
                               for t, v in KFold(5).split(Z_tr)]) for lam in ridge_lams])
    print(f"extras: ridge: leave-one-out chooses lambda = {ridge_lams[i_loo]:.3f} (RMS {np.sqrt(loo[i_loo, 0]):.2f}); "
          f"generalised CV chooses {ridge_lams[i_gcv]:.3f}; RidgeCV chooses {sk.alpha_ / N:.3f}; "
          f"5-fold chooses {ridge_lams[int(np.argmin(fold5))]:.3f} (RMS {np.sqrt(fold5.min()):.2f})")
    print(f"extras: ridge: test R^2 at the leave-one-out choice {r2_test(Ridge(alpha=N * ridge_lams[i_loo]).fit(Z_tr, y_tr)):.3f}")

    # 4. The lasso without folds: an information criterion along the path.
    # The criterion is smallest just before a new feature enters, so it only has to be evaluated at the
    # values of lambda where the set of features changes. LARS returns exactly those.
    from sklearn.linear_model import lars_path

    knots, _, knot_w = lars_path(Z_tr, yc, method="lasso")
    rss = np.sum((yc[:, None] - Z_tr @ knot_w) ** 2, axis=0)
    k_active = np.sum(knot_w != 0, axis=0)
    ols = LinearRegression().fit(Z_tr, y_tr)
    sigma2 = np.sum((y_tr - ols.predict(Z_tr)) ** 2) / (N - P - 1)
    aic, bic = rss / sigma2 + 2 * k_active, rss / sigma2 + np.log(N) * k_active
    print(f"extras: noise variance from the least-squares fit {sigma2:.0f} (standard deviation {np.sqrt(sigma2):.1f}); ln N = {np.log(N):.2f}")
    print("extras: lambda where the set of features changes, features in the model, AIC and BIC above their minima")
    for lam, k, a, b in zip(knots, k_active, aic - aic.min(), bic - bic.min()):
        print(f"extras:   lambda {lam:7.3f}  features {k:2d}  AIC +{a:6.1f}  BIC +{b:6.1f}")
    for label, crit in (("AIC", aic), ("BIC", bic)):
        i = int(np.argmin(crit))
        kept = [n for n, c in zip(names, knot_w[:, i]) if c != 0]
        r = y_te - (y_tr.mean() + Z_te @ knot_w[:, i])  # the weights at that value of lambda, straight from the path
        r2 = 1 - np.sum(r**2) / np.sum((y_te - y_te.mean()) ** 2)
        print(f"extras: {label} chooses lambda = {knots[i]:.3f}: {len(kept)} features ({', '.join(kept)}), test R^2 {r2:.3f}")
    for label, lam in (("CV, smallest error", lam_min), ("CV, one-standard-error rule", lam_1se)):
        model = Lasso(alpha=lam).fit(Z_tr, y_tr)
        print(f"extras: {label}: lambda = {lam:.3f}: {int(np.sum(model.coef_ != 0))} features, test R^2 {r2_test(model):.3f}")
    for criterion in ("aic", "bic"):
        ic = LassoLarsIC(criterion=criterion).fit(Z_tr, y_tr)
        print(f"extras: scikit-learn's LassoLarsIC({criterion}) chooses lambda = {ic.alpha_:.3f}, "
              f"{int(np.sum(ic.coef_ != 0))} features")

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.1), layout="constrained")
    # (A) one curve for each mixing parameter
    ax = axes[0]
    looks = {0.1: (INK, (0, (1, 1.5)), 1.2), 0.5: (INK, (0, (4, 2)), 1.2), 0.9: (INK, "-", 1.0), 1.0: (BLUE, "-", 2.0)}
    for mix, (grid, mean, i) in curves.items():
        colour, dash, lw = looks[mix]
        ax.plot(grid, np.sqrt(mean), color=colour, ls=dash, lw=lw, label=f"$\\alpha$ = {mix:g}" + (", the lasso" if mix == 1 else ""))
        ax.plot(grid[i], np.sqrt(mean[i]), ls="none", marker="o", ms=5, color=ACCENT, zorder=4)
    ax.set_xscale("log")
    ax.set_ylim(52, 82)
    ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
    ax.set_ylabel("RMS error on the fold left out", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="upper left", handlelength=2.4)
    title(ax, "(A) Elastic net: one curve per $\\alpha$")
    tidy(ax)
    # (B) ridge: leave-one-out by the formula and by refitting
    ax = axes[1]
    ax.plot(ridge_lams, np.sqrt(fold5), color=MUTED, lw=1.2, label="5 folds")
    ax.plot(ridge_lams, np.sqrt(loo[:, 0]), color=BLUE, lw=2.0, label="leave-one-out, formula")
    ax.plot(check_lams, np.sqrt(refit), ls="none", marker="o", ms=7, mfc="white", mec=INK, mew=1.4,
            label=f"leave-one-out, {N} refits", zorder=4)
    ax.plot(ridge_lams[i_loo], np.sqrt(loo[i_loo, 0]), ls="none", marker="o", ms=6, color=ACCENT, zorder=5)
    ax.set_xscale("log")
    ax.set_ylim(52, 82)
    ax.set_yticklabels([])
    ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="upper left")
    title(ax, "(B) Ridge: no refitting needed")
    tidy(ax)
    # (C) the lasso: two information criteria along the path
    ax = axes[2]
    ax.plot(knots, bic - bic.min(), color=BLUE, lw=2.0, marker="o", ms=4, label="BIC")
    ax.plot(knots, aic - aic.min(), color=INK, lw=1.2, ls=(0, (4, 2)), marker="s", ms=4, mfc="white", label="AIC")
    ax.plot(knots[int(np.argmin(bic))], 0.0, ls="none", marker="o", ms=7, color=ACCENT, zorder=5)
    ax.plot(knots[int(np.argmin(aic))], 0.0, ls="none", marker="s", ms=7, color=ACCENT, zorder=5)
    # The two grey lines are the choices of cross-validation for the same model, the lasso of panel (A).
    ax.axvline(lam_min, color=MUTED, lw=1.2, ls=(0, (4, 2)))
    ax.axvline(lam_1se, color=MUTED, lw=1.2, ls=(0, (1, 1.5)))
    ax.annotate("cross-validation:\nsmallest error", (lam_min * 0.93, 12.5), rotation=90, ha="right", va="bottom",
                fontsize=11, color=INK)
    ax.annotate("cross-validation:\none-standard-error rule", (lam_1se * 0.93, 17.0), rotation=90, ha="right",
                va="bottom", fontsize=11, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(lams.min(), lams.max())
    ax.set_ylim(-2, 40)
    ax.set_xlabel("$\\lambda$", fontsize=12, color=INK)
    ax.set_ylabel("criterion, above its minimum", fontsize=12, color=INK)
    ax.legend(frameon=False, fontsize=11, labelcolor=INK, loc="upper left")
    title(ax, "(C) Lasso: no folds at all")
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
    "extras": ("ml-cv-extras.png", fig_extras),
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
