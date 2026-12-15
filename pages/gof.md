# Goodness of fit
Every test here asks the same thing: if this model were true, how often would data disagree with it at least this much?

## The one idea

Every goodness-of-fit test has four steps. Only the third one changes.

1. **Choose a discrepancy.** One number that grows as the data move away from the model: a sum of squared pulls, the largest gap between two cumulative curves, a ratio of likelihoods.
2. **Compute it on your data.**
3. **Find its null distribution:** what that number looks like when the model is true. It comes from theory, from a table, or from simulation.
4. **Read the tail.** The p-value is the fraction of the null distribution at least as extreme as your number.

Most mistakes are in step 3. You use a null distribution that belongs to a different situation, almost always one where no parameter was fitted.

::: note When in doubt, simulate
The parametric bootstrap works whenever you can simulate from your model. Fit the model. Simulate a data set of the same size from the fit. **Refit on the simulated data**, compute the discrepancy, repeat a thousand times. If you skip the refit, your p-values come out too large and bad models pass.
:::

## Which test do I need?

| Your situation | Test | Null distribution | The trap | Python |
|---|---|---|---|---|
| Measurements with known errors, a fitted curve with $p$ parameters | Chi-square of the residuals | $\chi^2$ with $n-p$ degrees of freedom | Wrong or correlated errors. Exact only for linear models with Gaussian errors | `stats.chi2.sf(c2, n - p)` |
| Same, but errors unknown | Residual plots, runs test, lack-of-fit F test with replicates | Depends on the test | Scaling errors until reduced chi-square is 1, then "testing" the fit: it passes by construction | `stats.f.sf` |
| Counts in categories, known probabilities | Pearson chi-square | $\chi^2$ with $k-1$ | Expected counts under about 5 | `stats.chisquare(obs, exp)` |
| Binned counts, $m$ parameters fitted to those counts | Pearson or deviance | $\chi^2$ with $k-1-m$ | Fitting on the unbinned data: the truth lies between $k-1-m$ and $k-1$ | `stats.chisquare(obs, exp, ddof=m)` |
| Histogram with few counts per bin | Poisson deviance | Simulate | $\chi^2$ is a poor approximation here | `stats.power_divergence(..., lambda_="log-likelihood")` |
| Continuous sample, model fully specified in advance | KS, Cramér-von Mises, Anderson-Darling | Known, the same for every continuous model | KS is weak in the tails; Anderson-Darling is not | `stats.kstest`, `stats.cramervonmises` |
| Continuous sample, parameters fitted from it | The same statistics | **Simulate, refitting each time** | `kstest(x, stats.norm(mean, sd).cdf)` with the fitted mean and sd gives p-values that are too large | `stats.goodness_of_fit` |
| "Is it normal?" | QQ plot, then Shapiro-Wilk or Lilliefors | Tabulated or simulated | With huge samples, harmless departures are rejected | `stats.shapiro`, `lilliefors` |
| Are two samples from the same distribution? | Two-sample KS, or a permutation test | Exact, or by shuffling | Many features: correct for multiple tests | `stats.ks_2samp`, `stats.permutation_test` |
| Two categorical variables | Chi-square of the table | $\chi^2$ with $(r-1)(c-1)$ | Tiny cells: use Fisher | `stats.chi2_contingency` |
| Does the bigger, nested model fit better? | Likelihood ratio | $\chi^2$ with the number of extra parameters | Parameter on a boundary (a peak with zero height) or a peak of unknown position: simulate | `stats.chi2.sf(2 * (l1 - l0), k)` |
| Which of several models? | AIC, BIC | None: this is ranking, not testing | The best of five bad models is still bad | `.aic`, `.bic` |
| Predicted probabilities | Reliability curve, Hosmer-Lemeshow | About $\chi^2$ with $g-2$ on the training data, $g$ on fresh data | Depends on the bins | `calibration_curve` |
| Predicted distributions or intervals | PIT histogram, coverage | Uniform on 0 to 1 | Serial correlation makes plain KS too strict | `stats.kstest(pit, "uniform")` |
| Is anything left in the residuals of a time series? | Ljung-Box | $\chi^2$ with lags minus fitted ARMA terms | Forgetting to subtract them | `acorr_ljungbox(r, model_df=p)` |
| Counts, "is it Poisson?" | Dispersion, variance over mean | $\chi^2$ with $n-1$ for $(n-1)s^2/\bar{x}$ | Overdispersion is the rule in business data | `stats.chi2.sf` |
| VaR exceedances | Kupiec, Christoffersen | $\chi^2$ with 1 and 2 | Few exceedances, so little power | By hand, chapter 20 |

`stats` is `scipy.stats`; `lilliefors` and `acorr_ljungbox` live in `statsmodels.stats.diagnostic`.

## Five sentences to keep

- **Not rejected is not the same as correct.** With 20 points almost everything passes.
- **Rejected is not the same as useless.** With a million rows everything fails. Ask how big the misfit is and whether it changes the decision.
- **A fit can be too good.** A chi-square far below its degrees of freedom usually means overestimated errors.
- **Reduced chi-square has a width.** It is $1 \pm \sqrt{2/\nu}$. With $\nu = 50$ degrees of freedom, 1.2 is ordinary; with $\nu = 5000$ it is a disaster.
- **Look before you test.** Residuals, QQ plots and PIT histograms tell you *how* a model fails. A p-value only says that it does.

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
