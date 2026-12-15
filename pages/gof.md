# Goodness of fit
You have a curve that looks plausible. How much of the mismatch could ordinary measurement noise explain? Use this page to choose a measure of disagreement, build a fair comparison and decide what the result justifies.

## The one idea

Imagine three independent measurements with known Gaussian errors. After subtracting a prediction fixed in advance and dividing by each measurement's standard error, the differences are $-1,0,2$. These standardised differences are called **pulls**.

Square them so opposite signs cannot cancel. Their sum is $(-1)^2+0^2+2^2=5$. That number is the **discrepancy**, a score for how far the data depart from the prediction. How unusual is it?

1. **State the null hypothesis.** Here the predictions and the error model are both correct. Choose a discrepancy sensitive to the failure you care about before looking at the result.
2. **Measure the discrepancy.** Here $Q=\sum_i r_i^2$, where $r_i$ is the pull for reading $i$.
3. **Build the null distribution.** Imagine repeating the entire experiment under the null hypothesis and recording the score each time. In this example the scores follow a chi-square distribution with three degrees of freedom, one per independent pull.
4. **Choose the relevant tail.** For unusually large discrepancies, the p-value is the probability of a score at least as large as yours under that null hypothesis. Here you can compute it with `stats.chi2.sf(5, 3)`. The survival function `sf` gives the probability above the cutoff.

Suppose you fitted a common offset to the readings. The residuals now satisfy one constraint, leaving two independent directions. Recompute the pulls after fitting and compare their new squared sum with the two-degree reference. The [worked curve example](04-goodness-of-fit-1.html) explains when subtracting a parameter is justified.

**Quick check.** A lab fits an unknown width to the sample. In simulated samples, should the lab keep that fitted width fixed when scoring the fit?

::: details Answer
Use the fitted width to generate each sample, then estimate the width again from that sample before scoring it. Otherwise the observed fit had a chance to adapt to noise that the simulated fits lacked.
:::

::: details Going deeper
This simulation is a **parametric bootstrap**. Generate samples from the fitted model, matching the original design, sample size and dependence. Repeat fitting and any selection in every sample. For $B$ simulations and $b$ scores at least as extreme as the observed score, use $(b+1)/(B+1)$ to avoid reporting zero on a finite run. For a fitted composite hypothesis the calibration can still be approximate. Check sensitivity to simulation count and plausible model choices, particularly near boundaries. See [Chapter 5](05-goodness-of-fit-2.html).
:::

## Which test do I need?

Start in the first column. Ask what was fixed before you saw the data and what was estimated. Here $n$ counts observations, $k$ counts categories, and $p$ or $m$ counts fitted parameters. For a table $r$ and $c$ count rows and columns. The chi-square references below are large-sample approximations unless an exact model is specified.

| Your situation | Test | Null distribution | The trap | Python |
|---|---|---|---|---|
| Measurements with known errors, a fitted curve with $p$ parameters | Chi-square of the residuals | $\chi^2$ with $n-p$ degrees of freedom | Wrong or correlated errors. Exact for full-rank linear fits with independent Gaussian errors weighted by inverse variance, or after whitening with known covariance | `stats.chi2.sf(c2, n - p)` |
| Same, but errors unknown | Residual plots, runs test, lack-of-fit F test with replicates | Depends on the test | Scaling errors until reduced chi-square is 1, then "testing" the fit: it passes by construction | `stats.f.sf` |
| Multinomial counts, fixed total and known probabilities | Pearson chi-square | $\chi^2$ with $k-1$ | Expected counts under about 5 | `stats.chisquare(obs, exp)` |
| Multinomial counts, $m$ parameters fitted to those counts | Pearson or deviance | $\chi^2$ with $k-1-m$ | For a fixed total and regular grouped fit. If fitted before binning, simulate the full procedure | `stats.chisquare(obs, exp, ddof=m)` for Pearson |
| Histogram with few counts per bin | Poisson deviance | Simulate | $\chi^2$ is a poor approximation here | [Poisson example](06-cern-find-a-particle.html) |
| Continuous sample, model fully specified in advance | Kolmogorov–Smirnov (KS), Cramér–von Mises, Anderson–Darling | Distribution-free for independent draws and a fixed continuous CDF | Anderson–Darling gives more weight to tail gaps | `stats.kstest`, `stats.cramervonmises` |
| Continuous sample, parameters fitted from it | The same statistics | **Simulate, refitting each time** | `kstest(x, stats.norm(mean, sd).cdf)` with the fitted mean and sd gives p-values that are too large | `stats.goodness_of_fit` |
| "Is it normal?" | QQ plot, then Shapiro-Wilk or Lilliefors | Tabulated or simulated | With huge samples, harmless departures are rejected | `stats.shapiro`, `lilliefors` |
| Are two samples from the same distribution? | Two-sample KS, or a permutation test | Continuous independent samples for standard KS, exchangeable labels for shuffling | Many features: correct for multiple tests | `stats.ks_2samp`, `stats.permutation_test` |
| Two categorical variables | Chi-square of the table | $\chi^2$ with $(r-1)(c-1)$ | Tiny cells: use Fisher | `stats.chi2_contingency` |
| Regular nested models with identifiable parameters and an interior null | Likelihood ratio | $\chi^2$ with the number of extra parameters | Parameter on a boundary (a peak with zero height) or a peak of unknown position: simulate | `stats.chi2.sf(2 * (l1 - l0), k)` |
| Which of several models? | AIC, BIC | None: this is ranking, not testing | The best of five bad models is still bad | `.aic`, `.bic` |
| Predicted probabilities | Reliability curve, Hosmer-Lemeshow | About $\chi^2$ with $g-2$ on the training data, $g$ on fresh data | Here $g$ counts groups. Sparse groups or fitted probabilities can distort the reference | `calibration_curve` |
| Predicted distributions or intervals | PIT histogram, coverage | Uniform for a correct continuous probability integral transform (PIT). Coverage is the share inside the interval | Dependence changes the reference | `stats.kstest(pit, "uniform")` |
| Is anything left in the residuals of a time series? | Ljung-Box | $\chi^2$ with lags minus the sum of fitted autoregressive and moving-average orders | Forgetting to subtract them | `acorr_ljungbox(r, model_df=p+q)` |
| Independent Poisson counts with equal means | Dispersion, variance over mean | $\chi^2$ with $n-1$ for $(n-1)s^2/\bar{x}$ | Dependence and varying exposure can inflate variance | `stats.chi2.sf` |
| VaR exceedances | Kupiec, Christoffersen | $\chi^2$ with 1 for frequency, 1 for independence, 2 for the joint test | Few exceedances, so little power | By hand, chapter 20 |

`stats` is `scipy.stats`; `lilliefors` and `acorr_ljungbox` live in `statsmodels.stats.diagnostic`.

Use the cumulative distribution function (CDF) of a fixed model with the one-sample KS or Cramér–von Mises routines. For a fitted normal model, simulate with refitting. Anderson–Darling calibration depends on the procedure, so check which distribution and parameter fit a table assumes.

A reliability diagram compares average predictions with observed event rates in groups. It does not run a Hosmer–Lemeshow test. For predictive distributions, compare independent PIT values with a uniform reference. For intervals, compare observed coverage with the promised fraction. Check for clusters of misses in both cases.

In the time-series row, `p` counts autoregressive terms and `q` counts moving-average terms. Pick a lag count larger than their sum. The Poisson reference uses sample variance with denominator $n-1$.

## Five sentences to keep

- **A large p-value leaves alternatives open.** Power is the chance of detecting a specified departure when it is present. Small samples may have little power.
- **A small p-value calls for a size check.** A large dataset can expose a small discrepancy. Compare it with the tolerance of the decision.
- **A fit can look too close.** A very small chi-square can reflect inflated error bars or dependence. Inspect the measurement process.
- **Reduced chi-square has a spread.** Divide the score by its degrees of freedom $\nu$. Under the chi-square model its mean is one and its standard deviation is $\sqrt{2/\nu}$.
- **Inspect the pattern.** Plot residuals against inputs or compare observed and predicted quantiles in a QQ plot. A tail probability alone cannot locate a failure.

| Degrees of freedom | Standard deviation | Distance of 1.2 from one |
|---|---|---|
| 50 | $\sqrt{2/50}=0.2$ | One standard deviation |
| 5,000 | $\sqrt{2/5000}=0.02$ | Ten standard deviations |

## Where you will use it

| Chapter | What gets tested |
|---|---|
| [Goodness of fit I](04-goodness-of-fit-1.html) | Curves with error bars, histograms |
| [Goodness of fit II](05-goodness-of-fit-2.html) | Whole distributions, fitted parameters, nested models |
| [Find a particle](06-cern-find-a-particle.html) | Is that bump real? |
| [Experiments](10-experiments.html) | Was the randomisation healthy? |
| [Credit risk](11-credit-risk.html) | Do predicted probabilities match reality? |
| [Forecasting](12-forecasting-load.html) | Do 90% intervals contain 90%? |
| [Sensors](14-sensors-hydraulic.html) and [Production](18-production.html) | Has the data drifted? |
| [Extreme rain](17-extreme-rain.html) | Do the tails hold? |
| [Returns](19-returns.html) and [Value at risk](20-value-at-risk.html) | Are losses as rare as the model says? |
| [Honest backtest](22-honest-backtest.html) | Is the best of many strategies just luck? |
