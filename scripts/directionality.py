"""
scripts/directionality.py

Motivation
----------
Figures and numbers for the blog post "Who leads and who drives: measuring
direction between two signals". The goal is to see which measures of
direction can be trusted for which kind of signal. It is pursued with two
small models in which the answer is known:

* an aperiodic one, the two-area excitatory-inhibitory rate network of
  Mastrogiuseppe, Carmona, Yu, Kohn and Machens (bioRxiv 2026), a linear
  network driven by one common white-noise input, with their parameters
  w = 1.5, h = 0.5, k = 1.01;
* a periodic one, two noisy phase oscillators in which the first drives the
  second and nothing goes back.

For the linear network everything is computed exactly: the cross-covariance
from the Lyapunov equation, and the Granger causality from the state-space
form of the sampled process (Barnett and Seth 2015), by solving a discrete
Riccati equation. For Gaussian signals the transfer entropy is half the
Granger causality (Barnett, Barrett and Seth 2009), so it is not computed
separately. One simulation is added as a check of both.

What it measures
----------------
* traces-network, traces-oscillators:
             a stretch of the two signals of each model in time, with a
             shorter stretch enlarged.
* crosscov: the cross-covariance of the two excitatory populations, its peak
             lag and its area asymmetry, against the difference in input to
             the two populations.
* granger:   the Granger causality between the same two signals, in both
             directions, against the same input difference, against the
             measurement noise, and against private noise in every unit.
* periodic:  for the two oscillators, the cross-covariance, the area
             asymmetry against the length of the lag window, and, against
             the frequency mismatch: the peak lag, the directionality index
             of Rosenblum and Pikovsky (2001) and the Granger causality.

Usage
-----
    pip install -r scripts/requirements.txt
    python scripts/directionality.py
    python scripts/directionality.py --only periodic
    python scripts/directionality.py --out-dir /tmp/figs --dpi 600
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigvals, expm, solve_continuous_lyapunov, solve_discrete_are
from scipy.signal import hilbert

INK = "#13212b"
MUTED = "#a3b1ba"
ACCENT = "#cf3e24"
# Same roles as the site figures: grey for reference, blue for simulated or
# estimated data, red for theory and the main result, amber for a secondary
# series.
BLUE = "#1a5188"
AMBER = "#efb93a"
AMBER_EDGE = "#a87412"  # amber marks need a darker edge on white
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "blog" / "posts" / "img"

E1, E2 = 0, 2  # the two excitatory populations in r = (E1, I1, E2, I2)


# --------------------------------------------------------------------------
# The linear two-area network
# --------------------------------------------------------------------------
def connectivity(w=1.5, h=0.5, k=1.01):
    """Two areas, each with balanced E-I coupling, joined by excitatory projections."""
    return np.array(
        [
            [w, -k * w, h, 0.0],
            [w, -k * w, h, 0.0],
            [h, 0.0, w, -k * w],
            [h, 0.0, w, -k * w],
        ]
    )


def input_vector(d_exc=0.0, d_inh=0.0):
    """Input strengths; d_exc is the input to E1 minus the input to E2."""
    return np.array([1 + d_exc / 2, 1 + d_inh / 2, 1 - d_exc / 2, 1 - d_inh / 2])


def stationary(W, u, private=0.0):
    """Drift matrix A and stationary covariance of dr/dt = (W - I) r + noise.

    The noise is one white source entering through u, plus independent white
    noise of variance `private` in every unit.
    """
    A = W - np.eye(len(W))
    S_inp = np.outer(u, u) + private * np.eye(len(W))
    return A, solve_continuous_lyapunov(A, -S_inp)


def cross_cov(A, S0, taus, i=E1, j=E2):
    """C(tau) = <r_i(t) r_j(t + tau)>, from C(tau) = S0 exp(A^T tau) for tau >= 0."""
    out = np.empty(len(taus))
    for n, tau in enumerate(taus):
        M = S0 @ expm(A.T * abs(tau))
        out[n] = M[i, j] if tau >= 0 else M[j, i]
    return out


def areas(A, S0, i=E1, j=E2):
    """Area under C(tau) for positive and for negative lags, over all lags."""
    M = S0 @ np.linalg.inv(-A.T)
    return M[i, j], M[j, i]


def asymmetry_score(A, S0, i=E1, j=E2):
    plus, minus = areas(A, S0, i, j)
    return (plus - minus) / (plus + minus)


def peak_lag(A, S0, i=E1, j=E2, span=3.0, step=0.01):
    """Lag of the maximum of C(tau) on a grid of lags."""
    taus = np.round(np.arange(-span, span + step / 2, step), 10)
    return taus[int(np.argmax(cross_cov(A, S0, taus, i, j)))]


def slopes_at_zero(A, S0, i=E1, j=E2):
    """dC/dtau just right and just left of zero lag. A maximum at zero needs (-, +)."""
    M = S0 @ A.T
    return M[i, j], -M[j, i]


def area_from_spectrum(A, u, i=E1, j=E2):
    """AUC+ - AUC- computed from the imaginary part of the cross-spectrum.

    With S(w) the Fourier transform of C(tau), the difference of the two
    areas equals -(2 / pi) * integral over w > 0 of Im S(w) / w.
    """
    omega = np.logspace(-5, 4, 40001)
    im = np.empty(len(omega))
    S_inp = np.outer(u, u)
    for n, w in enumerate(omega):
        H = np.linalg.inv(1j * w * np.eye(len(A)) - A)
        M = H @ S_inp @ H.conj().T  # <r r^dagger> at frequency w
        im[n] = M[j, i].imag  # S_ij = M_ji
    y = im / omega
    return -(2 / np.pi) * np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(omega))


def response_zeros(A, u, i):
    """Zeros of the transfer function from the common input to unit i.

    A zero with positive real part means that the input cannot be recovered
    from the past of that unit alone.
    """
    n = len(A)
    M = np.zeros((n + 1, n + 1))  # the zeros are the finite generalised
    M[:n, :n] = A  # eigenvalues of the pencil [[A - sI, u], [e_i, 0]]
    M[:n, n] = u
    M[n, i] = 1.0
    N = np.zeros((n + 1, n + 1))
    N[:n, :n] = np.eye(n)
    z = eigvals(M, N)
    return np.sort(z[np.isfinite(z)].real)


def sampled(A, S0, dt):
    """The exact discrete-time form x[t+1] = F x[t] + noise of covariance Q."""
    F = expm(A * dt)
    Q = S0 - F @ S0 @ F.T
    return F, 0.5 * (Q + Q.T)


def innovation_cov(F, Q, H, R):
    """Covariance of the one-step prediction error of y = H x + noise(R)."""
    P = solve_discrete_are(F.T, H.T, Q, R)
    return H @ P @ H.T + R


def granger(A, S0, dt=0.1, r_obs=1e-6, i=E1, j=E2):
    """Exact Granger causality (i -> j, j -> i) between two observed units.

    The signals are sampled every dt and measured with independent noise of
    variance r_obs. F(i -> j) = log(error of j from its own past / error of j
    from the past of both).
    """
    F, Q = sampled(A, S0, dt)
    H = np.zeros((2, len(A)))
    H[0, i] = H[1, j] = 1.0
    R = r_obs * np.eye(2)
    both = innovation_cov(F, Q, H, R)
    own_i = innovation_cov(F, Q, H[:1], R[:1, :1])[0, 0]
    own_j = innovation_cov(F, Q, H[1:], R[1:, 1:])[0, 0]
    return np.log(own_j / both[1, 1]), np.log(own_i / both[0, 0])


def simulate_ou(A, S0, dt, n, rng):
    """A sample path of the network, sampled every dt, with the exact update."""
    F, Q = sampled(A, S0, dt)
    w, V = np.linalg.eigh(Q)
    L = V * np.sqrt(np.clip(w, 0.0, None))
    xi = rng.standard_normal((n, len(A))) @ L.T
    x = np.zeros((n, len(A)))
    for t in range(1, n):
        x[t] = F @ x[t - 1] + xi[t]
    return x[2000:]


# --------------------------------------------------------------------------
# Estimators that work on data
# --------------------------------------------------------------------------
def xcov(x, y, maxlag):
    """C(l) = <x(t) y(t + l)> for l = -maxlag ... maxlag, by FFT."""
    x = x - x.mean()
    y = y - y.mean()
    n = len(x)
    nf = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(x, nf)) * np.fft.rfft(y, nf), nf) / n
    return np.arange(-maxlag, maxlag + 1), np.concatenate([c[-maxlag:], c[: maxlag + 1]])


def window_score(lags, c, win):
    """Area asymmetry (AUC+ - AUC-) / (AUC+ + AUC-) over the lags |l| <= win."""
    plus = c[(lags > 0) & (lags <= win)].sum()
    minus = c[(lags < 0) & (lags >= -win)].sum()
    return (plus - minus) / (plus + minus)


def var_granger(y, p):
    """Granger causality (0 -> 1, 1 -> 0) between two columns, from VAR(p) fits."""
    n = len(y)
    lagged = [y[p - k - 1 : n - k - 1] for k in range(p)]
    X_both = np.hstack(lagged)
    out = []
    for target in (1, 0):
        Y = y[p:, target]
        X_own = np.hstack([l[:, [target]] for l in lagged])
        res_both = Y - X_both @ np.linalg.lstsq(X_both, Y, rcond=None)[0]
        res_own = Y - X_own @ np.linalg.lstsq(X_own, Y, rcond=None)[0]
        out.append(np.log(res_own.var() / res_both.var()))
    return out[0], out[1]


# --------------------------------------------------------------------------
# Two noisy phase oscillators
# --------------------------------------------------------------------------
def simulate_phases(w1, w2, eps, sigma, dt, n, rng):
    """Oscillator 1 runs freely; oscillator 2 is pulled towards it with strength eps."""
    p1 = np.empty(n)
    p2 = np.empty(n)
    a, b = rng.uniform(0, 2 * np.pi, 2)
    xi = sigma * np.sqrt(dt) * rng.standard_normal((n, 2))
    for t in range(n):
        p1[t], p2[t] = a, b
        a, b = a + w1 * dt + xi[t, 0], b + (w2 + eps * np.sin(a - b)) * dt + xi[t, 1]
    return p1, p2


def directionality_index(p1, p2, lag, order=2):
    """Rosenblum and Pikovsky's index: +1 if 1 drives 2, -1 if 2 drives 1.

    The increment of each phase over `lag` samples is fitted by a Fourier
    series in both phases. c12 measures how much the increment of phase 2
    depends on phase 1, and c21 the reverse.
    """
    d1 = p1[lag:] - p1[:-lag]
    d2 = p2[lag:] - p2[:-lag]
    a, b = p1[:-lag], p2[:-lag]
    cols, mn = [], []
    for m in range(-order, order + 1):
        for n in range(-order, order + 1):
            cols.append(np.exp(1j * (m * a + n * b)))
            mn.append((m, n))
    X = np.stack(cols, axis=1)
    mn = np.array(mn)
    G = X.conj().T @ X
    f1 = np.linalg.solve(G, X.conj().T @ d1)
    f2 = np.linalg.solve(G, X.conj().T @ d2)
    c21 = np.sqrt(np.sum(mn[:, 1] ** 2 * np.abs(f1) ** 2))
    c12 = np.sqrt(np.sum(mn[:, 0] ** 2 * np.abs(f2) ** 2))
    return (c12 - c21) / (c12 + c21)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK, labelsize=9)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)


def panel_title(ax, text):
    ax.set_title(text, loc="left", fontsize=10, color=INK)


def fig_crosscov(out, dpi, seed=1):
    W = connectivity()
    d_show = 1.0
    A, S0 = stationary(W, input_vector(d_show))
    taus = np.linspace(-7, 7, 701)
    c = cross_cov(A, S0, taus)
    lag_star = peak_lag(A, S0)
    plus, minus = areas(A, S0)
    score = (plus - minus) / (plus + minus)
    print(f"crosscov: input difference {d_show}: AUC+ = {plus:.3f}, AUC- = {minus:.3f}, "
          f"score = {score:+.3f}, peak lag = {lag_star:+.3f}, peak = {c.max():.3f}, "
          f"correlation at the peak = {c.max() / np.sqrt(S0[E1, E1] * S0[E2, E2]):.3f}")
    right, left = slopes_at_zero(A, S0)
    print(f"crosscov: slope of C just right of zero lag = {right:+.3f}, just left = {left:+.3f}")
    print(f"crosscov: AUC+ - AUC- = {plus - minus:.5f}; from the cross-spectrum: "
          f"{area_from_spectrum(A, input_vector(d_show)):.5f}")

    rng = np.random.default_rng(seed)
    dt = 0.05
    x = simulate_ou(A, S0, dt, 400_000, rng)
    lags, c_sim = xcov(x[:, E1], x[:, E2], int(7 / dt))
    print(f"crosscov: simulated score over |lag| <= 7: {window_score(lags, c_sim, int(7 / dt)):+.3f}")

    diffs = np.linspace(-1.5, 1.5, 61)
    scores, peaks = [], []
    for d in diffs:
        Ad, Sd = stationary(W, input_vector(d))
        scores.append(asymmetry_score(Ad, Sd))
        peaks.append(peak_lag(Ad, Sd))
    print(f"crosscov: peak lag over all input differences: {min(peaks):+.2f} to {max(peaks):+.2f}; "
          f"score from {min(scores):+.3f} to {max(scores):+.3f}")
    Ai, Si = stationary(W, input_vector(0.0, 1.5))
    print(f"crosscov: input difference to I of 1.5 instead: score = {asymmetry_score(Ai, Si):+.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.5), layout="constrained")
    a = ax[0]
    a.fill_between(taus[taus >= 0], c[taus >= 0], color=ACCENT, alpha=0.16, lw=0)
    a.fill_between(taus[taus <= 0], c[taus <= 0], color=MUTED, alpha=0.35, lw=0)
    a.plot(taus, c[::-1], color=MUTED, lw=1.2, ls="--")
    a.plot(taus, c, color=ACCENT, lw=1.8)
    a.plot(lags[::10] * dt, c_sim[::10], "o", ms=3.2, color=BLUE, mec="white", mew=0.4)
    a.axvline(lag_star, color=INK, lw=0.8, ls=":")
    a.text(1.7, 0.10 * c.max(), "AUC$^+$", color=ACCENT, fontsize=10, ha="center")
    a.text(-1.5, 0.10 * c.max(), "AUC$^-$", color="#51606b", fontsize=10, ha="center")
    a.annotate("peak lag", xy=(lag_star, c.max()), xytext=(2.2, c.max() * 0.98),
               fontsize=9, color=INK, va="center",
               arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))
    a.text(-6.8, c.max() * 0.80, "mirror\nimage", color="#51606b", fontsize=8.5, va="top")
    a.set_xlabel(r"lag $\tau$")
    a.set_ylabel(r"cross-covariance $C(\tau)$")
    a.set_ylim(0, c.max() * 1.12)
    panel_title(a, "one cross-covariance")

    a = ax[1]
    a.axhline(0, color=MUTED, lw=0.8)
    a.axvline(0, color=MUTED, lw=0.8)
    a.plot(diffs, scores, color=ACCENT, lw=1.8)
    a.plot([d_show], [score], "o", color=ACCENT, ms=5)
    a.set_xlabel("input to E$_1$ minus input to E$_2$")
    a.set_ylabel("area asymmetry")
    panel_title(a, "the area")

    a = ax[2]
    a.axhline(0, color=MUTED, lw=0.8)
    a.axvline(0, color=MUTED, lw=0.8)
    a.plot(diffs, peaks, color=ACCENT, lw=1.8)
    a.plot([d_show], [lag_star], "o", color=ACCENT, ms=5)
    a.set_xlabel("input to E$_1$ minus input to E$_2$")
    a.set_ylabel("lag of the peak")
    a.set_ylim(-1, 1)
    panel_title(a, "the lag of the peak")

    for a in ax:
        tidy(a)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_granger(out, dpi, seed=2):
    W = connectivity()
    dt = 0.1
    diffs = np.linspace(-1.5, 1.5, 61)
    clean, noisy = [], []
    for d in diffs:
        A, S0 = stationary(W, input_vector(d))
        clean.append(granger(A, S0, dt, 1e-6))
        noisy.append(granger(A, S0, dt, 1e-2))
    clean, noisy = np.array(clean), np.array(noisy)

    A, S0 = stationary(W, input_vector(1.0))
    print(f"granger: input difference 1.0: var(E1) = {S0[E1, E1]:.3f}, var(E2) = {S0[E2, E2]:.3f}, "
          f"score = {asymmetry_score(A, S0):+.3f}")
    for r in (1e-6, 1e-3, 1e-2, 1e-1):
        f12, f21 = granger(A, S0, dt, r)
        print(f"granger:   measurement noise {r:g}: F(1->2) = {f12:.4f}, F(2->1) = {f21:.4f}")
    for step in (0.02, 0.1, 0.5):
        f12, f21 = granger(A, S0, step, 1e-6)
        print(f"granger:   sampling step {step:g}, noise 1e-6: F(1->2) = {f12:.5f}, F(2->1) = {f21:.5f}")

    print(f"granger:   zeros of the response of E1: {np.round(response_zeros(A, input_vector(1.0), E1), 2)}, "
          f"of E2: {np.round(response_zeros(A, input_vector(1.0), E2), 2)}")
    A0, S00 = stationary(connectivity(h=0.0), input_vector(1.0))
    f12, f21 = granger(A0, S00, dt, 1e-6)
    print(f"granger: no connections between areas, input difference 1.0, noise 1e-6: "
          f"F(1->2) = {f12:.4f}, F(2->1) = {f21:.4f}; zeros of the response of E2: "
          f"{np.round(response_zeros(A0, input_vector(1.0), E2), 2)}")

    rng = np.random.default_rng(seed)
    x = simulate_ou(A, S0, dt, 400_000, rng)
    y = x[:, [E1, E2]] + np.sqrt(1e-2) * rng.standard_normal((len(x), 2))
    e12, e21 = var_granger(y, 20)
    f12, f21 = granger(A, S0, dt, 1e-2)
    print(f"granger: check on a simulation, noise 0.01: exact {f12:.4f}, {f21:.4f}; VAR(20) fit {e12:.4f}, {e21:.4f}")

    r_values = np.logspace(-6, 0, 49)
    by_noise = np.array([granger(A, S0, dt, r) for r in r_values])
    top = int(np.argmax(by_noise[:, 0]))
    print(f"granger: F(1->2) is largest, {by_noise[top, 0]:.3f}, at measurement noise {r_values[top]:.3f}; "
          f"at noise 1 it is {by_noise[-1, 0]:.3f}")

    privates = np.logspace(-3, 1, 49)
    score_p, net_p = [], []
    for p in privates:
        Ap, Sp = stationary(W, input_vector(1.0), private=p)
        f12, f21 = granger(Ap, Sp, dt, 1e-6)
        score_p.append(asymmetry_score(Ap, Sp))
        net_p.append((f12 - f21) / (f12 + f21))
    score_p, net_p = np.array(score_p), np.array(net_p)
    flip = privates[np.argmax(net_p < 0)] if np.any(net_p < 0) else np.nan
    print(f"granger: private noise: net Granger changes sign near variance {flip:.3f}; "
          f"score stays in [{score_p.min():+.3f}, {score_p.max():+.3f}]")
    for p in (0.01, 0.1, 1.0):
        Ap, Sp = stationary(W, input_vector(1.0), private=p)
        f12, f21 = granger(Ap, Sp, dt, 1e-6)
        print(f"granger:   private {p:g}: score = {asymmetry_score(Ap, Sp):+.3f}, "
              f"F(1->2) = {f12:.4f}, F(2->1) = {f21:.4f}")

    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.5), layout="constrained")
    a = ax[0]
    a.axvline(0, color=MUTED, lw=0.8)
    a.plot(diffs, noisy[:, 0], color=BLUE, lw=1.8)
    a.plot(diffs, noisy[:, 1], color=BLUE, lw=1.8, ls="--")
    a.plot(diffs, clean[:, 0], color=INK, lw=1.4)
    a.plot(diffs, clean[:, 1], color=INK, lw=1.4, ls="--")
    a.text(1.45, noisy[-1, 0] * 0.80, r"1$\to$2", color=BLUE, fontsize=9, ha="right")
    a.text(-1.45, noisy[0, 1] * 0.80, r"2$\to$1", color=BLUE, fontsize=9, ha="left")
    a.text(0, noisy[:, 0].max() * 0.55, "with measurement\nnoise", color=BLUE, fontsize=8.5, ha="center")
    a.text(-1.45, -0.016, "exact signals: both directions", color=INK, fontsize=8.5, ha="left")
    a.set_xlabel("input to E$_1$ minus input to E$_2$")
    a.set_ylabel("Granger causality (nats)")
    a.set_ylim(bottom=-0.022)
    panel_title(a, "against the input difference")

    a = ax[1]
    a.plot(r_values, by_noise[:, 0], color=BLUE, lw=1.8, label=r"1$\to$2")
    a.plot(r_values, by_noise[:, 1], color=BLUE, lw=1.8, ls="--", label=r"2$\to$1")
    a.set_xscale("log")
    a.set_xlabel("variance of the measurement noise")
    a.set_ylabel("Granger causality (nats)")
    a.legend(frameon=False, fontsize=9, loc="upper left")
    panel_title(a, "against the measurement noise")

    a = ax[2]
    a.axhline(0, color=MUTED, lw=0.8)
    a.plot(privates, score_p, color=ACCENT, lw=1.8, label="area asymmetry")
    a.plot(privates, net_p, color=BLUE, lw=1.8, ls="--", label="net Granger causality")
    a.set_xscale("log")
    a.legend(frameon=False, fontsize=9, loc="lower left")
    a.set_xlabel("variance of the private noise")
    a.set_ylabel("direction (positive: 1 before 2)")
    a.set_ylim(-1.1, 1.1)
    panel_title(a, "against private noise")

    for a in ax:
        tidy(a)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_periodic(out, dpi, seed=3):
    rng = np.random.default_rng(seed)
    w1 = 2 * np.pi  # oscillator 1 has period 1
    eps, sigma, dt, n = 1.0, 0.5, 0.01, 600_000
    per = int(round(1 / dt))  # samples in one period

    def measures(mismatch):
        p1, p2 = simulate_phases(w1, w1 + mismatch, eps, sigma, dt, n, rng)
        x1, x2 = np.cos(p1), np.cos(p2)
        lags, c = xcov(x1, x2, 8 * per)
        near = np.abs(lags) <= per // 2
        k = int(np.argmax(c[near]))
        lag_peak = lags[near][k] / per
        peak_corr = c[near][k] / np.sqrt(x1.var() * x2.var())
        env = np.abs(hilbert(c))
        inner = np.abs(lags) <= 6 * per  # the Hilbert transform is poor at the ends
        lag_env = lags[inner][int(np.argmax(env[inner]))] / per
        d = directionality_index(p1[::5], p2[::5], lag=per // 5)
        f12, f21 = var_granger(np.stack([x1, x2], axis=1)[::10], 10)
        return dict(lags=lags / per, c=c, env=env, lag_peak=lag_peak, lag_env=lag_env,
                    peak_corr=peak_corr, d=d, f12=f12, f21=f21)

    show = measures(0.4 * eps)  # the driven oscillator is the faster one
    print(f"periodic: mismatch +0.4: peak lag = {show['lag_peak']:+.3f} periods, "
          f"envelope peak lag = {show['lag_env']:+.2f} periods, "
          f"correlation at the peak = {show['peak_corr']:.2f}, index d = {show['d']:+.2f}, "
          f"F(1->2) = {show['f12']:.4f}, F(2->1) = {show['f21']:.4f}")
    windows = np.arange(0.05, 6.0001, 0.05)
    lags_s = np.round(show["lags"] * per).astype(int)
    by_window = np.array([window_score(lags_s, show["c"], int(round(wn * per))) for wn in windows])
    for wn in (0.25, 0.5, 1.0, 2.0, 5.0):
        print(f"periodic:   area asymmetry over |lag| <= {wn:g} periods: "
              f"{window_score(lags_s, show['c'], int(round(wn * per))):+.2f}")

    mism = np.linspace(-0.8, 0.8, 9)
    rows = [measures(m * eps) for m in mism]
    for m, r in zip(mism, rows):
        print(f"periodic:   mismatch/eps = {m:+.1f}: peak lag = {r['lag_peak']:+.3f}, "
              f"envelope peak lag = {r['lag_env']:+.2f}, "
              f"peak correlation = {r['peak_corr']:.2f}, d = {r['d']:+.2f}, "
              f"F(1->2) = {r['f12']:.4f}, F(2->1) = {r['f21']:.4f}")
    fine = np.linspace(-0.8, 0.8, 161)
    locked = np.arcsin(-fine) / (2 * np.pi)  # lag in periods without noise

    fig, ax = plt.subplot_mosaic([["c", "lag"], ["win", "dir"]], figsize=(10.5, 6.6), layout="constrained")
    a = ax["c"]
    a.axhline(0, color=MUTED, lw=0.8)
    a.axvline(0, color=MUTED, lw=0.8)
    a.plot(show["lags"], show["env"], color=MUTED, lw=1.4)
    a.plot(show["lags"], show["c"], color=BLUE, lw=1.3)
    k_env = int(np.argmin(np.abs(show["lags"] - show["lag_env"])))
    a.plot([show["lag_env"]], [show["env"][k_env]], "s", color=AMBER, mec=AMBER_EDGE, mew=1.0, ms=6)
    k_pk = int(np.argmin(np.abs(show["lags"] - show["lag_peak"])))
    a.plot([show["lag_peak"]], [show["c"][k_pk]], "o", color=BLUE, mec="white", mew=0.6, ms=6)
    a.text(-5.8, show["env"].max() * 1.04, "envelope", color="#51606b", fontsize=8.5)
    a.set_xlim(-6, 6)
    a.set_xlabel("lag (periods)")
    a.set_ylabel(r"cross-covariance $C(\tau)$")
    panel_title(a, "the cross-covariance of two oscillators")

    a = ax["win"]
    a.axhline(0, color=MUTED, lw=0.8)
    a.plot(windows, np.clip(by_window, -4, 4), color=BLUE, lw=1.3)
    a.set_ylim(-4.2, 4.2)
    a.set_xlabel("largest lag included (periods)")
    a.set_ylabel("area asymmetry")
    panel_title(a, "its area asymmetry, for each choice of window")

    a = ax["lag"]
    a.axhline(0, color=MUTED, lw=0.8)
    a.axvline(0, color=MUTED, lw=0.8)
    a.plot(fine, locked, color=ACCENT, lw=1.6)
    a.plot(mism, [r["lag_peak"] for r in rows], "o", color=BLUE, ms=5, label="peak nearest to zero lag")
    a.plot(mism, [r["lag_env"] for r in rows], "s", color=AMBER, mec=AMBER_EDGE, mew=1.0, ms=5,
           label="peak of the envelope")
    a.legend(frameon=False, fontsize=9, loc="center right")
    a.set_xlabel(r"frequency mismatch $(\omega_2 - \omega_1)/\varepsilon$")
    a.set_ylabel("lag of the peak (periods)")
    panel_title(a, "two lags: the nearest peak and the envelope")

    a = ax["dir"]
    a.axhline(0, color=MUTED, lw=0.8)
    a.axvline(0, color=MUTED, lw=0.8)
    net = [(r["f12"] - r["f21"]) / (r["f12"] + r["f21"]) for r in rows]
    a.plot(mism, [r["d"] for r in rows], "o", color=BLUE, ms=5, label="phase-dynamics index")
    a.plot(mism, net, "s", color=AMBER, mec=AMBER_EDGE, mew=1.0, ms=5, label="net Granger causality")
    a.set_ylim(-1.1, 1.1)
    a.set_xlabel(r"frequency mismatch $(\omega_2 - \omega_1)/\varepsilon$")
    a.set_ylabel("direction (positive: 1 drives 2)")
    a.legend(frameon=False, fontsize=9, loc="lower left")
    panel_title(a, "two measures of who drives whom")

    for a in ax.values():
        tidy(a)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def trace_axes(width_ratios=(1.7, 1)):
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.3), width_ratios=width_ratios, layout="constrained")
    return fig, ax


def fig_traces_network(out, dpi, seed=4, zoom=(31.0, 41.0)):
    """The two excitatory populations in time, raw and rescaled."""
    A, S0 = stationary(connectivity(), input_vector(1.0))
    dt = 0.02
    rng = np.random.default_rng(seed)
    x = simulate_ou(A, S0, dt, 2000 + 3500, rng)  # the first 2000 samples are dropped
    t = np.arange(len(x)) * dt
    e1, e2 = x[:, E1], x[:, E2]
    z1, z2 = e1 / np.sqrt(S0[E1, E1]), e2 / np.sqrt(S0[E2, E2])
    print(f"traces-network: standard deviation of E1 = {np.sqrt(S0[E1, E1]):.2f}, of E2 = {np.sqrt(S0[E2, E2]):.2f}; "
          f"correlation in the stretch shown = {np.corrcoef(e1, e2)[0, 1]:.2f}")

    fig, ax = trace_axes()
    a = ax[0]
    a.axvspan(*zoom, color=MUTED, alpha=0.25, lw=0)
    a.axhline(0, color=MUTED, lw=0.8)
    a.plot(t, e1, color=BLUE, lw=1.1, label="E$_1$, input 1.5")
    a.plot(t, e2, color=ACCENT, lw=1.1, ls=(0, (4, 1.2)), label="E$_2$, input 0.5")
    a.set_xlim(t[0], t[-1])
    a.set_xlabel("time")
    a.set_ylabel("activity")
    a.legend(frameon=False, fontsize=9, ncols=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    panel_title(a, "the two signals")

    a = ax[1]
    keep = (t >= zoom[0]) & (t <= zoom[1])
    a.axhline(0, color=MUTED, lw=0.8)
    a.plot(t[keep], z1[keep], color=BLUE, lw=1.3)
    a.plot(t[keep], z2[keep], color=ACCENT, lw=1.3, ls=(0, (4, 1.2)))
    a.set_xlim(*zoom)
    a.set_xlabel("time")
    a.set_ylabel("activity / its standard deviation")
    panel_title(a, "the shaded stretch, rescaled")

    for a in ax:
        tidy(a)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def fig_traces_oscillators(out, dpi, seed=5, shown=20, width=3):
    """The two oscillators in time, when the driven one is the faster one."""
    w1, eps, sigma, dt = 2 * np.pi, 1.0, 0.5, 0.01
    per = int(round(1 / dt))
    rng = np.random.default_rng(seed)
    p1, p2 = simulate_phases(w1, w1 + 0.4 * eps, eps, sigma, dt, 130 * per, rng)
    p1, p2 = p1[100 * per :], p2[100 * per :]
    t = np.arange(len(p1)) * dt  # in periods of oscillator 1
    x1, x2 = np.cos(p1), np.cos(p2)
    diff = (p1 - p2)[: shown * per]
    # Enlarge the stretch whose mean phase difference is closest to the mean
    # of everything shown, so that it is a typical one.
    starts = np.arange(1, shown - width)
    means = np.array([diff[s * per : (s + width) * per].mean() for s in starts])
    best = int(np.argmin(np.abs(means - diff.mean())))
    zoom = (float(starts[best]), float(starts[best] + width))
    print(f"traces-oscillators: phase of 1 minus phase of 2 over the {shown} periods shown: mean = {diff.mean():+.2f} rad "
          f"({diff.mean() / (2 * np.pi):+.3f} periods), from {diff.min():+.2f} to {diff.max():+.2f}; "
          f"without noise it would be {np.arcsin(-0.4):+.2f}")
    print(f"traces-oscillators: enlarged stretch {zoom}: mean = {means[best]:+.2f} rad "
          f"({means[best] / (2 * np.pi):+.3f} periods)")

    fig, ax = trace_axes()
    a = ax[0]
    a.axvspan(*zoom, color=MUTED, alpha=0.25, lw=0)
    a.plot(t, x1, color=BLUE, lw=1.1, label="oscillator 1 (drives)")
    a.plot(t, x2, color=ACCENT, lw=1.1, ls=(0, (4, 1.2)), label="oscillator 2 (driven, faster)")
    a.set_xlim(0, shown)
    a.set_xlabel("time (periods of oscillator 1)")
    a.set_ylabel(r"$x = \cos\varphi$")
    a.legend(frameon=False, fontsize=9, ncols=2, loc="lower right", bbox_to_anchor=(1.0, 1.0))
    panel_title(a, "the two signals")

    a = ax[1]
    keep = (t >= zoom[0]) & (t <= zoom[1])
    a.plot(t[keep], x1[keep], color=BLUE, lw=1.4)
    a.plot(t[keep], x2[keep], color=ACCENT, lw=1.4, ls=(0, (4, 1.2)))
    a.set_xlim(*zoom)
    a.set_xlabel("time (periods of oscillator 1)")
    a.set_ylabel(r"$x = \cos\varphi$")
    panel_title(a, "the shaded stretch")

    for a in ax:
        tidy(a)
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


FIGURES = {
    "traces-network": ("directionality-traces-network.png", fig_traces_network),
    "traces-oscillators": ("directionality-traces-oscillators.png", fig_traces_oscillators),
    "crosscov": ("directionality-crosscov.png", fig_crosscov),
    "granger": ("directionality-granger.png", fig_granger),
    "periodic": ("directionality-periodic.png", fig_periodic),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", choices=sorted(FIGURES), default=None)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def main():
    args = parse_args()
    plt.rcParams.update({"axes.labelcolor": INK, "text.color": INK, "axes.labelsize": 10})
    for key, (name, draw) in FIGURES.items():
        if args.only in (None, key):
            draw(args.out_dir / name, args.dpi)
            print(f"wrote {args.out_dir / name}")


if __name__ == "__main__":
    main()
