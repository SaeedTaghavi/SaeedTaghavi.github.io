---
draft: true
date:
  created: 2026-12-01
categories:
  - Information theory
  - Stochastic dynamics
slug: direction-between-two-signals
description: "Cross-covariance lag, peak and area, Granger causality, transfer entropy and a phase-based index, tried on an aperiodic and a periodic pair of signals where the direction is known."
cover: img/directionality-cover.png
tags:
  - Information theory
  - Stochastic dynamics
  - Phase oscillators
  - Synchrony
  - Python
---

# Who leads and who drives: measuring direction between two signals

Two signals are recorded together and they are clearly related. The next question is whether the relation has a direction. There are many measures that claim to answer it, and they do not agree with each other. In this post I try the common ones on two pairs of signals where the direction is known, one pair aperiodic and one periodic. The result is that a measure that works for one kind of signal can fail for the other, and that the word "direction" covers two different questions.

<!-- more -->

The starting point is a recent preprint by Mastrogiuseppe, Carmona, Yu, Kohn and Machens, [Input-dependent directionality of interactions between cortical areas](https://doi.org/10.64898/2026.05.18.725829). They measure direction with the asymmetry of the cross-covariance, and I wanted to know two things. Would Granger causality or transfer entropy give the same answer on their model? And what should replace their measure when the signals are oscillations?

## Two questions under one word

"Signal 1 comes before signal 2" and "signal 1 acts on signal 2" sound alike, and they are not the same statement.

- **Who leads?** The fluctuations of one signal appear earlier than the matching fluctuations of the other. This is a statement about order in time. The cross-covariance and everything computed from it answer this question.
- **Who drives?** The past of one signal changes what the other does next. This is a statement about influence. Granger causality, transfer entropy and the phase-dynamics index below answer this one.

A signal can lead without driving, and it can drive without leading. Both happen in the examples that follow.

## The cross-covariance and its three numbers

For two signals $x_1(t)$ and $x_2(t)$ with their means removed, the cross-covariance at lag $\tau$ is

$$
C(\tau) = \big\langle x_1(t)\, x_2(t+\tau) \big\rangle .
$$

Dividing by the two standard deviations gives the cross-correlation, which has the same shape. With this convention, weight at positive lags means that $x_2$ repeats later what $x_1$ did earlier, so signal 1 leads. Three numbers are usually read from the curve.

- **The height of the peak.** It says how strongly the two signals are related. It has no direction.
- **The lag of the peak.** It is read as the delay between the two signals.
- **The area.** Call the area under the curve at positive lags $\mathrm{AUC}^+$ and at negative lags $\mathrm{AUC}^-$. The asymmetry score is

$$
\text{score} = \frac{\mathrm{AUC}^+ - \mathrm{AUC}^-}{\mathrm{AUC}^+ + \mathrm{AUC}^-} .
$$

The score is the measure used in the preprint. It is positive when signal 1 leads, it is zero for a curve that is its own mirror image, and it is the same for the covariance and the correlation. It stays between $-1$ and $1$ only while $C(\tau)$ is positive at all lags. This condition matters later.

The area has a simple form in the frequency domain. Let $S(\omega)$ be the Fourier transform of $C(\tau)$, the cross-spectrum. The mirror-symmetric part of $C$ goes into the real part of $S$ and the antisymmetric part into the imaginary part, and

$$
\mathrm{AUC}^+ - \mathrm{AUC}^- = -\frac{2}{\pi}\int_0^\infty \frac{\operatorname{Im} S(\omega)}{\omega}\, d\omega,
\qquad
\mathrm{AUC}^+ + \mathrm{AUC}^- = S(0).
$$

So the score is the imaginary part of the cross-spectrum, weighted towards low frequencies, divided by the cross-spectrum at zero frequency. On the model of the next section the two sides of the first equation give 0.60267 and 0.60266. After normalisation, the imaginary part of the cross-spectrum is the imaginary part of coherency that Nolte and colleagues proposed for EEG. Their reason was that signals which are only instantaneous mixtures of independent sources cannot produce it.

## An aperiodic pair: two areas and one input

The model of the preprint is a linear rate network,

$$
\frac{d\mathbf{r}}{dt} = -\mathbf{r} + W\mathbf{r} + \mathbf{u}\,\xi(t),
$$

where $\xi(t)$ is a single white-noise input and $\mathbf{u}$ says how strongly it enters each unit. In its smallest form there are two areas, each with one excitatory and one inhibitory population, so $\mathbf{r} = (E_1, I_1, E_2, I_2)$. Inside an area, excitation and inhibition nearly cancel. Between areas, the connections are excitatory and equal in both directions. The two signals are the two excitatory populations. I use the parameters of their Figure 4: $w = 1.5$ inside an area, $h = 0.5$ between areas, and inhibition stronger than excitation by the factor $k = 1.01$.

<figure markdown="span">
  ![The activity of the two excitatory populations in time, and a shorter stretch with both rescaled](img/directionality-traces-network.png){ loading=lazy }
  <figcaption>Left: a simulation of the two excitatory populations when E<sub>1</sub> (blue) receives input 1.5 and E<sub>2</sub> (red, dashed) receives 0.5. Right: the shaded stretch, with each signal divided by its standard deviation.</figcaption>
</figure>

The figure shows the two signals in time. They have no rhythm, and they differ mostly in size: the standard deviations are 1.49 and 0.49. Once each is divided by its standard deviation they lie almost on top of each other, with a correlation of 0.97 in this stretch. There is no visible shift between them. Where they do part, as in the rise at the end of the enlarged stretch, the blue curve moves first. That small and irregular difference is all the direction there is to measure.

The wiring is symmetric, so nothing in it favours a direction. The direction comes from the input. The main results of the preprint, as I read them, are these:

- With the connections fixed, the direction changes when the input changes. An input that is aligned with a single eigenvector of $W$ gives a symmetric cross-covariance. Any other input excites several eigenvectors, each with its own timescale, and the cross-covariance becomes asymmetric.
- In this balanced network, the area whose excitatory population receives more input leads. A difference in the input to the inhibitory populations has almost no effect.
- The authors state that this direction is not the transmission of a signal from one area to the other. Both areas express the same input, one of them with more of the fast timescale.

<figure markdown="span">
  ![The cross-covariance of the two excitatory populations, its area asymmetry and the lag of its peak against the input difference](img/directionality-crosscov.png){ loading=lazy }
  <figcaption>Left: the cross-covariance of the two excitatory populations when E<sub>1</sub> receives input 1.5 and E<sub>2</sub> receives 0.5. Red is the exact curve, the blue dots are a simulation, and the dashed grey curve is the mirror image. Middle: the asymmetry score against the difference in input. Right: the lag of the peak against the same difference.</figcaption>
</figure>

The figure repeats their calculation for the three numbers. All values are exact, from the Lyapunov equation of the network, and the left panel adds a simulation as a check.

- **The area works.** With an input of 1.5 to $E_1$ and 0.5 to $E_2$, the areas are $\mathrm{AUC}^+ = 1.84$ and $\mathrm{AUC}^- = 1.24$, and the score is $+0.20$. It grows smoothly with the input difference, from $-0.41$ to $+0.41$ over the range shown. The same difference of 1.5 given to the inhibitory populations instead moves the score by only 0.013.
- **The lag of the peak sees nothing.** The peak is at zero lag for every input difference. The curve has a corner there, falling on both sides, with slopes $-0.38$ to the right and $+0.37$ to the left. The model has no transmission delay, so nothing moves the peak. The direction is in the tails of the curve.
- **The height of the peak** is a correlation of 0.97. The two signals are nearly the same signal.

So, of the three numbers, only the area shows the direction in this model. That fits the mechanism: the two areas do not pass a signal along with a delay, they filter one input with different mixtures of a fast and a slow timescale.

## Granger causality and transfer entropy on the same model

Granger causality asks whether the past of $x_1$ improves the prediction of $x_2$ beyond what the past of $x_2$ already gives:

$$
F_{1\to 2} = \ln \frac{\text{error of } x_2 \text{ predicted from its own past}}{\text{error of } x_2 \text{ predicted from both pasts}} .
$$

Transfer entropy asks the same question without assuming a linear predictor. It is the information that the past of $x_1$ carries about the present of $x_2$ once the past of $x_2$ is known. An [earlier post](infomeasure.md) shows how to estimate it. For Gaussian signals the two are the same quantity: the transfer entropy is exactly half the Granger causality (Barnett, Barrett and Seth). The network above is linear and driven by Gaussian noise, so every statement below about Granger causality holds for transfer entropy too, with all values divided by two. Transfer entropy cannot see anything here that Granger causality misses.

For a linear model the Granger causality does not have to be estimated. It can be computed exactly from the model, by writing the sampled signals as a state-space process and solving a Riccati equation (Barnett and Seth). I sample the two signals every 0.1 time units. The calculation needs some measurement noise, so the "exact" case below has noise of variance $10^{-6}$.

<figure markdown="span">
  ![Granger causality between the two excitatory populations against the input difference, against the measurement noise and against private noise](img/directionality-granger.png){ loading=lazy }
  <figcaption>Granger causality between the two excitatory populations, in nats. Solid: from 1 to 2. Dashed: from 2 to 1. Left: against the input difference, for exact signals in black and with measurement noise of variance 0.01 in blue. Middle: against the variance of the measurement noise, at an input difference of 1. Right: the asymmetry score in red and the net Granger causality (the difference of the two directions divided by their sum) in blue, against the variance of noise that is private to each unit.</figcaption>
</figure>

**With exact signals, Granger causality is zero in both directions.** At an input difference of 1, where the score is $+0.20$, both directions are below 0.0001 nats, and they stay below 0.001 for sampling steps from 0.02 to 0.5. The reason is in the model. Both signals are filtered copies of the same white noise. If the filter of $x_2$ can be undone, the past of $x_2$ alone already gives the whole past of the input, and the past of $x_1$ has nothing to add. Nothing is transferred between the two signals in the sense of prediction. They are two views of one source.

A filter can be undone when all the zeros of its transfer function have negative real part. This holds for both populations here. It can fail: with the connections between the areas removed and the same input difference, the response of $E_2$ has a zero at $+0.52$, and $F_{1\to 2}$ is 0.10 with exact signals.

**With measurement noise, Granger causality appears, and the noise sets its size.** With noise, the past of a signal no longer pins the input down, and the other signal helps. At an input difference of 1, $F_{1\to 2}$ is 0.03 nats for a noise variance of 0.001 and 0.15 for 0.01. It is largest, 0.19, near a variance of 0.03, and falls to 0.06 at a variance of 1. The variances of the two signals are 2.21 and 0.24, so the same noise hurts $x_2$ much more than $x_1$, and it is the cleaner signal that helps predict the noisier one. In this model that direction is the same as the direction of the score, but for a different reason. A fit of an autoregressive model of order 20 to 400,000 simulated samples gives 0.145 and 0.0034, against the exact 0.150 and 0.0034.

**With private noise, the two measures can disagree in sign.** Now give every unit its own independent noise as well. Private fluctuations of one area can reach the other only through the connections, so there is real transmission in both directions. The score stays positive and shrinks, from $+0.19$ towards zero. The net Granger causality starts positive, crosses zero when the private noise has a variance near 0.56, and is negative beyond it. At a variance of 1 the score is $+0.04$ while $F_{1\to2} = 0.002$ and $F_{2\to1} = 0.005$.

My answer to the first question is therefore this. Granger causality and transfer entropy can be computed on such signals, and for this model they are one measure, not two. But they do not measure the directionality of the preprint. In the clean version of the model they vanish while the cross-covariance is clearly asymmetric, and in a noisy version their size and even their sign depend on the kind and the amount of noise. Neither measure is wrong. The score answers "who leads", and the model was built to show a lead without a transmission. For the question of the preprint, the area of the cross-covariance is the right tool. For the question of transmission, Granger causality is the right family, and then the known cautions apply: unequal noise in the two signals, populations that are not recorded, and the sampling step all change the result (Vinck and colleagues; Stokes and Purdon).

## A periodic pair: one oscillator drives another

For the periodic case I take two phase oscillators with noise:

$$
\begin{aligned}
d\varphi_1 &= \omega_1\,dt + \sigma\,dW_1,\\
d\varphi_2 &= \big[\omega_2 + \varepsilon \sin(\varphi_1 - \varphi_2)\big]\,dt + \sigma\,dW_2 .
\end{aligned}
$$

Oscillator 1 runs freely and oscillator 2 is pulled towards it, so 1 drives 2 and nothing goes back. The signals are $x_i = \cos\varphi_i$. Oscillator 1 has period 1, the coupling is $\varepsilon = 1$, the noise is $\sigma = 0.5$, and each run lasts 6000 periods. The one thing I vary is the mismatch $\omega_2 - \omega_1$ between the natural frequencies. The equations are integrated with the [Euler–Maruyama scheme](euler-maruyama-noisy-oscillator.md).

<figure markdown="span">
  ![The two oscillator signals over twenty periods, and three of those periods enlarged](img/directionality-traces-oscillators.png){ loading=lazy }
  <figcaption>Left: the two signals when the driven oscillator is the faster one (mismatch 0.4 ε). Oscillator 1, which drives, is in blue, and oscillator 2 is in red, dashed. Right: the shaded stretch, chosen because its mean phase difference is closest to the mean of the twenty periods.</figcaption>
</figure>

In time, the two signals look like this. They stay together, so the coupling is doing its work, but the red curve, the driven one, reaches its maxima first. Over the twenty periods shown it is ahead by 0.066 periods on average, which is 0.42 rad, close to the 0.41 rad of the same pair without noise. The noise makes the difference wander, between 1.60 rad ahead and 0.44 rad behind. So the eye, looking at these traces, would name the wrong oscillator as the source.

<figure markdown="span">
  ![For two coupled noisy oscillators: the cross-covariance and its envelope, the area asymmetry against the lag window, the two lags against the frequency mismatch, and two measures of influence](img/directionality-periodic.png){ loading=lazy }
  <figcaption>Top left: the cross-covariance when the driven oscillator is the faster one (mismatch 0.4 ε), with its envelope in grey, the peak nearest to zero lag as a blue dot and the peak of the envelope as an amber square. Bottom left: the asymmetry score of that curve as a function of the largest lag included, cut off at ±4. Top right: the lag of the nearest peak (blue dots, with the noise-free value in red) and of the envelope (amber squares) against the mismatch. Bottom right: the phase-dynamics index (blue dots) and the net Granger causality (amber squares) against the mismatch. Positive values mean 1 before 2, or 1 drives 2.</figcaption>
</figure>

**The height of the peak** still works as a measure of strength: the correlation at the peak is between 0.65 and 0.87.

**The lag of the nearest peak follows the frequency mismatch.** When two oscillators lock, the phase difference settles where the pull balances the mismatch, at $\sin(\varphi_1 - \varphi_2) = (\omega_1 - \omega_2)/\varepsilon$. If the driven oscillator is naturally slower, it lags, by 0.16 periods at a mismatch of $-0.8\,\varepsilon$. If it is naturally faster, it is ahead, by 0.14 periods at $+0.8\,\varepsilon$, although it is still the one being driven. The lag of the peak, and the phase lag, which is the same number, tell who is ahead. They do not tell who drives. A pair of cortical areas with a clear sender and a negative phase lag has been reported and modelled (Matias and colleagues). There is a second problem: for a periodic signal a lead of a quarter period and a lag of three quarters are the same thing.

**The area fails.** The cross-covariance of two oscillators is itself an oscillation. Its positive and negative lobes cancel, so the sum $\mathrm{AUC}^+ + \mathrm{AUC}^-$ in the denominator is close to zero and the score is no longer bounded. Its value depends on where the integration stops: for the curve in the figure it is $-0.53$, $+11.99$, $-0.51$, $-0.91$ and $-2.93$ for windows of 0.25, 0.5, 1, 2 and 5 periods. The frequency form of the score says the same. For a signal with a single frequency $\omega_0$ the numerator is the imaginary part of the cross-spectrum at $\omega_0$, which is proportional to the sine of the phase lag, and the denominator is the cross-spectrum at zero frequency, where an oscillation has almost no power. So at best the area repeats the phase lag, and at worst it is a ratio of two numbers near zero.

**The envelope of the cross-covariance points the right way.** The curve in the top left panel is not symmetric in its envelope: the oscillation is largest about one period after zero lag. The peak of the envelope is at a positive lag for every mismatch, between 0.8 and 1.2 periods. The fast oscillation inside the envelope carries the phase relation. The envelope carries the slow fluctuations of the phase, and those do travel from 1 to 2: when noise shifts the phase of oscillator 1, oscillator 2 follows, with a delay of the order of $1/\varepsilon$. In the frequency domain the same information is the slope of the phase of the cross-spectrum across the band of the oscillation, not its value. The phase slope index of Nolte and colleagues is built on it.

**The phase-dynamics index works.** Rosenblum and Pikovsky proposed to model how each phase advances as a function of both phases, and to ask how much the advance of $\varphi_2$ depends on $\varphi_1$, and the reverse. Call the two strengths $c_{12}$ and $c_{21}$. The index $d = (c_{12} - c_{21})/(c_{12} + c_{21})$ is $+1$ when 1 drives 2 and $-1$ in the opposite case. Here it is between $+0.78$ and $+0.97$ for every mismatch.

**Granger causality works here too.** Computed on the raw signals with an autoregressive model of order 10, $F_{1\to 2}$ is between 0.06 and 0.13 nats and $F_{2\to 1}$ is at most 0.002. The noise is what makes this possible: the past of oscillator 2 does not fix its future, and the phase of oscillator 1 helps. The signals are not Gaussian, so the transfer entropy is no longer exactly half of this, but it asks the same question. Versions of it that are computed on the phases exist (Paluš and Stefanovska; Lobier and colleagues).

## Which measure for which signal

| Measure | Question | Aperiodic pair (one input, two areas) | Periodic pair (one oscillator drives another) |
| --- | --- | --- | --- |
| Height of the peak | how strongly related | 0.97 | 0.65 to 0.87 |
| Lag of the peak | who leads | zero for every input | follows the frequency mismatch, not the coupling |
| Area asymmetry | who leads | follows the input difference | depends on the window, unbounded |
| Lag of the envelope | who leads, in the slow fluctuations | not tested | positive for every mismatch |
| Granger causality, transfer entropy | who drives | zero for exact signals, set by the noise otherwise | from 1 to 2 for every mismatch |
| Phase-dynamics index | who drives | not defined, there is no phase | $+0.78$ to $+0.97$ |

For aperiodic signals of the kind in the preprint, with positive cross-covariance at all lags and no clear delay, the area asymmetry is the measure to use, and its meaning is "who leads".

For periodic signals I would use these, in this order:

1. The phase-dynamics index, when each signal is an oscillation with a well-defined phase. It answers "who drives" and does not confuse it with the phase lag.
2. Granger causality or a transfer entropy on the phases, as a second opinion that rests on different assumptions.
3. If it has to be a measure from the cross-covariance, the lag of the envelope or the phase slope, and not the nearest peak or the area.

## Limits

These results come from two small models and one set of parameters each, so they show what can happen, not what always happens.

- The periodic measures need noise or transients. Two oscillators that are perfectly locked and perfectly periodic trace a single closed curve, each is fully predicted by its own past, and no method can read a direction from them. The phase-dynamics index loses accuracy as the locking gets tighter.
- The phase must mean something. For a broad-band signal the phase from a Hilbert transform is not the phase of an oscillator. For a narrow-band signal it still depends on the observable, and Kralemann and colleagues give a transformation that removes this dependence.
- I tested coupling in one direction only. With coupling in both directions, the phase slope index and other measures can misjudge the stronger direction (Vinck and colleagues).
- On real data the asymmetry score also needs a window. For the early response to a stimulus in recordings from V1 and V2, the preprint uses lags up to 8 ms.
- None of these measures separates a drive from a common cause that was not recorded. Only an intervention does that.

## In code

The asymmetry score of two sampled signals, over the lags up to `max_lag` samples:

```python
import numpy as np

def asymmetry_score(x1, x2, max_lag):
    """Positive when x1 leads x2."""
    x1 = x1 - x1.mean()
    x2 = x2 - x2.mean()
    n = len(x1)
    plus = sum(np.mean(x1[: n - l] * x2[l:]) for l in range(1, max_lag + 1))
    minus = sum(np.mean(x1[l:] * x2[: n - l]) for l in range(1, max_lag + 1))
    return (plus - minus) / (plus + minus)
```

The phase-dynamics index of two unwrapped phases, with the advance of each phase over `lag` samples fitted by a Fourier series in both phases:

```python
def directionality_index(phi1, phi2, lag, order=2):
    """+1 when 1 drives 2, -1 when 2 drives 1."""
    d1 = phi1[lag:] - phi1[:-lag]
    d2 = phi2[lag:] - phi2[:-lag]
    a, b = phi1[:-lag], phi2[:-lag]
    mn = np.array([(m, n) for m in range(-order, order + 1)
                          for n in range(-order, order + 1)])
    X = np.exp(1j * (np.outer(a, mn[:, 0]) + np.outer(b, mn[:, 1])))
    G = X.conj().T @ X
    f1 = np.linalg.solve(G, X.conj().T @ d1)
    f2 = np.linalg.solve(G, X.conj().T @ d2)
    c21 = np.sqrt(np.sum(mn[:, 1] ** 2 * np.abs(f1) ** 2))  # 2 acts on 1
    c12 = np.sqrt(np.sum(mn[:, 0] ** 2 * np.abs(f2) ** 2))  # 1 acts on 2
    return (c12 - c21) / (c12 + c21)
```

The script that draws the figures and prints every number quoted above is [`scripts/directionality.py`](https://github.com/SaeedTaghavi/SaeedTaghavi.github.io/blob/master/scripts/directionality.py) in this site's repository. It also holds the exact calculation of the Granger causality.

## Further reading

- F. Mastrogiuseppe, J. Carmona, B. M. Yu, A. Kohn and C. K. Machens, "Input-dependent directionality of interactions between cortical areas", bioRxiv (2026). [doi:10.64898/2026.05.18.725829](https://doi.org/10.64898/2026.05.18.725829)
- J. D. Semedo and colleagues, "Feedforward and feedback interactions between visual cortical areas use different population activity patterns", Nat. Commun. 13, 1099 (2022). The V1 and V2 recordings whose change of direction the preprint explains. [doi:10.1038/s41467-022-28552-w](https://doi.org/10.1038/s41467-022-28552-w)
- C. W. J. Granger, "Investigating causal relations by econometric models and cross-spectral methods", Econometrica 37, 424 (1969). [doi:10.2307/1912791](https://doi.org/10.2307/1912791)
- T. Schreiber, "Measuring information transfer", Phys. Rev. Lett. 85, 461 (2000). [doi:10.1103/PhysRevLett.85.461](https://doi.org/10.1103/PhysRevLett.85.461)
- L. Barnett, A. B. Barrett and A. K. Seth, "Granger causality and transfer entropy are equivalent for Gaussian variables", Phys. Rev. Lett. 103, 238701 (2009). [doi:10.1103/PhysRevLett.103.238701](https://doi.org/10.1103/PhysRevLett.103.238701)
- L. Barnett and A. K. Seth, "Granger causality for state-space models", Phys. Rev. E 91, 040101(R) (2015). [doi:10.1103/PhysRevE.91.040101](https://doi.org/10.1103/PhysRevE.91.040101)
- G. Nolte and colleagues, "Identifying true brain interaction from EEG data using the imaginary part of coherency", Clin. Neurophysiol. 115, 2292 (2004). [doi:10.1016/j.clinph.2004.04.029](https://doi.org/10.1016/j.clinph.2004.04.029)
- G. Nolte and colleagues, "Robustly estimating the flow direction of information in complex physical systems", Phys. Rev. Lett. 100, 234101 (2008). The phase slope index. [doi:10.1103/PhysRevLett.100.234101](https://doi.org/10.1103/PhysRevLett.100.234101)
- M. G. Rosenblum and A. S. Pikovsky, "Detecting direction of coupling in interacting oscillators", Phys. Rev. E 64, 045202(R) (2001). [doi:10.1103/PhysRevE.64.045202](https://doi.org/10.1103/PhysRevE.64.045202)
- D. A. Smirnov and B. P. Bezruchko, "Estimation of interaction strength and direction from short and noisy time series", Phys. Rev. E 68, 046209 (2003). Corrections and confidence intervals for the phase-dynamics index. [doi:10.1103/PhysRevE.68.046209](https://doi.org/10.1103/PhysRevE.68.046209)
- B. Kralemann, L. Cimponeriu, M. Rosenblum, A. Pikovsky and R. Mrowka, "Phase dynamics of coupled oscillators reconstructed from data", Phys. Rev. E 77, 066205 (2008). [doi:10.1103/PhysRevE.77.066205](https://doi.org/10.1103/PhysRevE.77.066205)
- M. Paluš and A. Stefanovska, "Direction of coupling from phases of interacting oscillators: an information-theoretic approach", Phys. Rev. E 67, 055201 (2003). [doi:10.1103/PhysRevE.67.055201](https://doi.org/10.1103/PhysRevE.67.055201)
- M. Lobier, F. Siebenhühner, S. Palva and J. M. Palva, "Phase transfer entropy: a novel phase-based measure for directed connectivity in networks coupled by oscillatory interactions", NeuroImage 85, 853 (2014). [doi:10.1016/j.neuroimage.2013.08.056](https://doi.org/10.1016/j.neuroimage.2013.08.056)
- F. S. Matias and colleagues, "Modeling positive Granger causality and negative phase lag between cortical areas", NeuroImage 99, 411 (2014). [doi:10.1016/j.neuroimage.2014.05.063](https://doi.org/10.1016/j.neuroimage.2014.05.063)
- M. Vinck and colleagues, "How to detect the Granger-causal flow direction in the presence of additive noise?", NeuroImage 108, 301 (2015). [doi:10.1016/j.neuroimage.2014.12.017](https://doi.org/10.1016/j.neuroimage.2014.12.017)
- P. A. Stokes and P. L. Purdon, "A study of problems encountered in Granger causality analysis from a neuroscience perspective", Proc. Natl. Acad. Sci. USA 114, E7063 (2017). [doi:10.1073/pnas.1704663114](https://doi.org/10.1073/pnas.1704663114)
