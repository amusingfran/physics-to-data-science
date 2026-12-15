---
id: "21"
title: Factors and portfolios
part: quant
weeks: "23"
hours: 22
data: [ff_factors, ff_industries]
summary: Explain a portfolio's returns with factors and honest standard errors, find the few real modes in a covariance matrix, and see why optimal weights estimated from data lose to equal weight.
---

## The problem

A fund that holds mostly technology shares reports 3% annual **alpha**, a return above what its exposures would predict, and asks for a performance fee. That fee pays the manager for meeting a performance benchmark. Would you approve it if the fund was picked from a list after seeing the results?

A colleague also wants to replace the equal-weight mix in a pension fund's ten-industry allocation. The proposed weights look optimal on historical data. You need to know how they perform on days that played no part in choosing them. This chapter teaches methods for evaluating those claims. It offers no investment recommendation.

By the end you can

- fit a factor regression and separate the intercept from a day's prediction error,
- assess an alpha claim using time-series standard errors and a correction for multiple tests,
- compare correlation modes with an independent-noise benchmark,
- test portfolio weights on later returns and measure uncertainty in their advantage over equal weight.

You will use [least squares and covariance](03-least-squares-nist.html), [Bonferroni correction](05-goodness-of-fit-2.html), [daily returns and dependence](19-returns.html), and eigenvectors.

## The data

Each row is one US trading day. Kenneth French's data library supplies ten value-weighted industry portfolios, where larger companies receive more weight, and four **factors**, return series that represent common sources of variation. A return spread subtracts the return of one group from that of another.

| Column | What it measures |
|---|---|
| `mkt_rf` | US market return minus the risk-free rate, the daily return on the cash benchmark |
| `smb` | Size spread, small firms minus large firms |
| `hml` | Value spread, high minus low book-to-market firms. Book-to-market divides accounting equity by market value. |
| `mom` | Momentum spread, recent winners minus recent losers |
| `rf` | The risk-free rate itself |

An **excess return** is the return above cash. A 0.25% industry return on a day when cash earns 0.05% gives $0.25-0.05=0.20$ percentage points of excess return. `mkt_rf` is already an excess return. Subtract cash once from each industry return so the intercept measures return beyond both cash and the fitted factor contributions.

In the accompanying notebook, run the setup cell first and follow the cells in order. On the web page, expand folded code to inspect how each plot is made.

Run the imports and the file checks. `.shape` gives the number of rows and columns. Check that the dates align and find which series has missing values.

```python
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.covariance import LedoitWolf
from coursekit import load, path, sql, C, style
plt = style()

ff = load("ff_factors"); ind = load("ff_industries")
print(ff.shape, ff.date.min().date(), ff.date.max().date(), "| industries:", ind.shape)
print("same dates in both files:", bool((ff.date.values == ind.date.values).all()))
print("missing values:", int(ff.drop(columns="date").isna().sum().sum()), "in factors (all in mom),", int(ind.drop(columns="date").isna().sum().sum()), "in industries")
```

Both files have 26,360 matching dates. The first 101 momentum values are missing. The July 1963 cutoff uses the start of the three-factor era, by which point momentum is already complete.

`merge(..., on="date")` pairs the rows by trading date. In the resulting tables, `X` holds factor columns and `R` holds industry excess returns. The `axis=0` argument aligns the cash subtraction by row so every industry uses the cash return for the same day.

```python
df = ff.merge(ind, on="date")
df = df[df.date >= "1963-07-01"].reset_index(drop=True)      # Fama-French start for the three-factor era; momentum is complete well before
names = ["nodur", "durbl", "manuf", "enrgy", "hitec", "telcm", "shops", "hlth", "utils", "other"]
X = df[["mkt_rf", "smb", "hml", "mom"]]
R = df[names].sub(df.rf, axis=0)                              # industry returns in excess of the risk-free rate, decimals per day
print(len(df), "days from", df.date.min().date(), "to", df.date.max().date())
print("annualised mean excess return (%) and volatility (%):")
print(pd.DataFrame({"mean": 252 * R.mean() * 100, "vol": np.sqrt(252) * R.std() * 100}).round(1).T.to_string())
```

Check that the filtered table contains 15,940 days. To compare columns on a common scale, the code multiplies the daily mean by 252 trading days and daily volatility, the standard deviation of returns, by $\sqrt{252}$. These are annualisation conventions. The square-root rule for actual annual volatility assumes daily returns are uncorrelated.

| Annualised summary | Low | High |
|---|---:|---:|
| Mean excess return | 5.2% (telecom) | 9.4% (high tech) |
| Volatility | 14.0% (nondurables) | 24.8% (durables) |

**Quick check.** Which table should you use to calculate how much a dollar invested in an industry actually grew?

::: details Answer
Use the original industry returns, including their cash component. Use excess returns to measure performance relative to cash.
:::

## Regression on factors: alpha, beta and honest errors

### How much of a tech return comes from its exposures?

Take the high-tech industry portfolio as the fund. Suppose that on one day the market factor rises 0.50 percentage points and the value factor rises 0.20. A fund with market beta 1.2 and value beta $-0.5$ gets $1.2(0.50)=0.60$ points from the market and $-0.5(0.20)=-0.10$ from value. With a daily intercept of 0.01 and the other factors at zero, the fitted excess return is $0.01+0.60-0.10=0.51$. If the observed excess return is 0.55, the **residual**, observed minus fitted, is $0.55-0.51=0.04$ points.

The **alpha** is the intercept, the fitted excess return when all factors are zero. Each **beta** is a sensitivity, the change in fitted excess return per unit change in one factor with the others held fixed. For industry $i$ on day $t$,

$$r_{i,t}-r_{f,t}=\alpha_i+\beta_i^\top f_t+\varepsilon_{i,t}.$$

Here $r_{i,t}$ is the industry return, $r_{f,t}$ the cash rate, $f_t$ the vector of factor returns, and $\beta_i^\top f_t$ the sum of the factor contributions. $\varepsilon_{i,t}$ is the model error. A fitted residual estimates it for one day. The intercept describes performance relative to the factors you chose. Omitted exposures can contribute to it too.

### How uncertain is the intercept?

Recall that ordinary least squares (OLS) picks coefficients to minimise the sum of squared residuals. A **standard error** estimates how much a coefficient would vary across repeated samples. With unequal residual variance or dependence across nearby days, the usual OLS standard errors can misstate that variation. Newey-West estimates the covariance of the same coefficients while allowing both patterns. The option `HAC` stands for heteroskedasticity and autocorrelation consistent. The two terms mean unequal variance and dependence measured by correlation across time, respectively.

For a small example, take intercept contributions $u=(1,2,-1,-2)$, where each $u$ is the residual times the intercept's design entry (one). Same-day products give $1^2+2^2+(-1)^2+(-2)^2=10$. At a lag of one day the adjacent products sum to $2-2+2=2$. With only one lag, the **Bartlett weight** is $1-1/(1+1)=1/2$. Count the lag in both directions and the total is $10+2(1/2)(2)=12$. With four observations and only an intercept, its standard error from these terms is $\sqrt{12}/4$. Lag terms can also reduce the estimate if their sum is negative.

::: details Going deeper
For exercise 21.1, let $X$ be the design matrix including the constant column and let $x_t$ be row $t$ written as a column. Compute the fitted residual $e_t$ and form $u_t=x_t e_t$. Start with $S=\sum_t u_t u_t^\top$. For each lag $j=1,\ldots,L$, form $G_j=\sum_{t=j+1}^n u_t u_{t-j}^\top$, where $n$ is the number of days. Add $(1-j/(L+1))(G_j+G_j^\top)$ to $S$. The coefficient covariance estimate is $(X^\top X)^{-1}S(X^\top X)^{-1}$. Take square roots of its diagonal for the standard errors. With $L=0$ this is the White HC0 estimate, which allows unequal variance without including serial covariance.
:::

In the code, `sm.add_constant(X)` adds the intercept column. Run both fits to compare their standard errors. In the output, start at `const`. The test statistic divides the coefficient by its standard error to measure its distance from zero. The HAC summary labels it `z` because it uses a large-sample normal reference. The comparison printout uses the label `t` for both fits.

```python
def factor_fit(y, X, lags=5):
    m = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m
m = factor_fit(R["hitec"], X)
print(m.summary().tables[1])
plain = sm.OLS(R["hitec"], sm.add_constant(X)).fit()
print("alpha, annualised: %.2f%%; t plain %.2f, t Newey-West %.2f; R2 %.3f" % (252 * 100 * m.params["const"], plain.tvalues["const"], m.tvalues["const"], m.rsquared))
```

| High-tech fit | Estimate | How to read it |
|---|---:|---|
| Alpha | 3.15% per year | Annualised intercept |
| Test statistic, plain / Newey-West | 2.67 / 2.58 | The standard error changes and the intercept stays fixed |
| Market beta | 1.18 | More sensitive to the market factor than a one-for-one response |
| Value beta | $-0.57$ | Negative exposure to value, consistent with a tilt towards growth stocks |
| $R^2$ | 0.831 | Fraction of sample return variation explained by the regression |

### What if you could have reported any industry?

For one two-sided test at the 5% level, a large-sample normal cutoff is $|t|>1.96$. With ten independent tests and all alphas zero, the chance of at least one false alarm is $1-0.95^{10}\approx40\%$. The industries share market conditions, so independence is an illustration here.

The [Bonferroni correction](05-goodness-of-fit-2.html) divides the overall false-alarm budget across tests. It gives each of ten tests $0.05/10$, split equally between the upper and lower tails. `stats.norm.isf(0.05 / 20)` finds the positive cutoff from that upper-tail probability. This correction bounds the chance of any false rejection even when the tests are dependent.

Fit each industry with the same factor columns. The loop stores one result row per industry. `tab["t (NW)"].abs()` lets you screen both positive and negative estimates. One **basis point** (bp) is one hundredth of a percentage point, so the table multiplies daily decimal alpha by $252\times10{,}000$ to get basis points per year.

```python
rows = []
for n in names:
    f = factor_fit(R[n], X)
    rows.append((n, 252 * 1e4 * f.params["const"], f.tvalues["const"], *f.params[["mkt_rf", "smb", "hml", "mom"]], f.rsquared))
tab = pd.DataFrame(rows, columns=["industry", "alpha bp/yr", "t (NW)", "beta mkt", "smb", "hml", "mom", "R2"]).set_index("industry")
print(tab.round(2).to_string())
print("t statistics beyond 1.96:", int((tab["t (NW)"].abs() > 1.96).sum()), "of 10;  Bonferroni threshold for 10 tests:", round(stats.norm.isf(0.05 / 20), 2))
```

Four of ten statistics clear the single-test cutoff. Every industry falls below the adjusted absolute cutoff of 2.81. The high-tech estimate is worth investigating. It falls short of the evidence needed to justify the fee on this screen.

**Quick check.** Should your overall error budget depend only on the industries whose results you reported?

::: details Answer
Count the tests that could have produced the reported claim, including candidates you screened and left out.
:::

### Do the errors or exposures change over time?

Recall [volatility clustering](19-returns.html). Large moves tend to occur near other large moves. Squaring residuals lets you see dependence in their size even when positive and negative residuals alternate. In the sequence $1,-1,3,-3$, the signs switch every day while the squares $1,1,9,9$ visibly group by magnitude.

The **Ljung-Box test** combines sample autocorrelations through a chosen lag into a statistic $Q$. Apply it to residuals to look for linear dependence and to squared residuals to look for dependence in size. The **Jarque-Bera test** checks whether asymmetry and kurtosis match a normal distribution. Excess kurtosis is the standardised fourth moment minus the normal reference of three, making it sensitive to large deviations.

Run the diagnostic tests. `lags=[10]` requests a single joint result through lag ten, and `.iloc[0]` takes the first row of that result. `.bse["const"]` extracts the intercept's standard error for comparison across fits.

```python
e = pd.Series(m.resid)
lb = acorr_ljungbox(e, lags=[10], return_df=True)
lb2 = acorr_ljungbox(e ** 2, lags=[10], return_df=True)
jb = stats.jarque_bera(e)
print(f"Ljung-Box on residuals, 10 lags: Q = {lb.lb_stat.iloc[0]:.1f}, p = {lb.lb_pvalue.iloc[0]:.1e}")
print(f"Ljung-Box on squared residuals:  Q = {lb2.lb_stat.iloc[0]:.0f}, p = {lb2.lb_pvalue.iloc[0]:.1e}")
print(f"Jarque-Bera: {jb[0]:.0f}, excess kurtosis {stats.kurtosis(e):.1f}")
print("standard error of alpha, bp/yr: plain %.1f, Newey-West %.1f, 21 lags %.1f" % (
    252 * 1e4 * plain.bse["const"], 252 * 1e4 * m.bse["const"], 252 * 1e4 * factor_fit(R["hitec"], X, 21).bse["const"]))
```

| Diagnostic for high tech | Cached result |
|---|---:|
| Ljung-Box $Q$, residuals | 99.1 |
| Ljung-Box $Q$, squared residuals | 4,372 |
| Jarque-Bera statistic | 23,852 |
| Excess kurtosis | 6.0 |
| Alpha standard error, plain | 117.9 bp/year |
| Alpha standard error, Newey-West with 5 lags | 121.9 bp/year |
| Alpha standard error, Newey-West with 21 lags | 120.1 bp/year |

The squared residuals give strong evidence of clustering. A printed p-value of zero here means the computed tail probability is below the numerical range. The alpha standard error changes little between the two tested HAC lag choices. Both fits still use a single set of betas for the whole sample.

To see how a market exposure can move, fit a line with an intercept to each trailing window using the market alone. Its slope is the covariance of industry and market excess returns divided by the market variance, as in [least squares](03-least-squares-nist.html). This **rolling beta** measures a single-factor exposure. The earlier market coefficient measures an exposure holding the other factors fixed.

In pandas, `.rolling(window)` groups the current day with the preceding days in a window of the requested length. The first windows return `NaN` until enough observations exist. `np.nanmin` and `np.nanmax` skip those missing estimates.

```python
def rolling_beta(y, x, window):
    """Slope of y on x (with intercept) in each trailing window of `window` observations; NaN until the window is full."""
    y, x = pd.Series(np.asarray(y, float)), pd.Series(np.asarray(x, float))
    return (y.rolling(window).cov(x) / x.rolling(window).var()).to_numpy()

b = {n: rolling_beta(R[n], X["mkt_rf"], 252) for n in ["hitec", "utils", "enrgy"]}
print("market beta, 252-day window, range over time:", {k: (round(float(np.nanmin(v)), 2), round(float(np.nanmax(v)), 2)) for k, v in b.items()})
```

| Industry | Low beta | High beta |
|---|---:|---:|
| High tech | 0.90 | 2.14 |
| Utilities | 0.04 | 1.04 |
| Energy | $-0.50$ | 1.52 |

Read the plot against the horizontal line at beta one. The 252-day estimates vary enough that a full-sample estimate can hide periods of very different exposure. Sampling noise also contributes to fluctuations in the rolling estimates.

```python hide
fig, ax = plt.subplots(figsize=(9, 4))
for (k, v), c in zip(b.items(), [C.blue, C.orange, C.aqua]):
    ax.plot(df.date, v, color=c, label=k, lw=1.2)
ax.axhline(1, color=C.muted, lw=1)
ax.set(ylabel="market beta (252-day window)", title="Betas are not constants: sector market betas drift by a unit or more"); ax.legend()
plt.show()
```

**Quick check.** Would increasing the Newey-West lag setting make the fitted beta vary from day to day?

::: details Answer
No. The lag setting changes the estimate of uncertainty. To allow different betas across periods you need to change the model or refit it on different windows.
:::

## Normal modes of the industries

### Do ten industries give you ten separate risks?

You can estimate a covariance matrix to see which returns move together, then divide each covariance by both series' standard deviations to get the correlation matrix. This puts high- and low-volatility industries on the same scale. Its eigenvectors pick out **modes**, or directions of joint motion. Each eigenvalue measures the variance of the corresponding unit-length direction in the standardised returns.

For two industries with correlation 0.5, the matrix has diagonal entries of 1 and off-diagonal entries of 0.5. The common direction $(1,1)$ has eigenvalue $1+0.5=1.5$, and the contrast $(1,-1)$ has eigenvalue $1-0.5=0.5$. The common mode takes $1.5/(1.5+0.5)=75\%$ of total standardised variance. As with coupled oscillators, eigenvectors separate collective patterns. Here the matrix is estimated from noisy observations, and the eigenvalues measure variance.

Even independent series can have sample correlations. How large can their eigenvalues get through sampling noise alone? The **Marchenko-Pastur band** describes the limiting spread of sample eigenvalues for independent noise under standard sampling assumptions. With $N$ industries, $T$ days, and $q=N/T$ as the ratio of the two, its lower and upper edges are $(1-\sqrt q)^2$ and $(1+\sqrt q)^2$ for the windows used here. In a toy window with two series and eight observations, $q=2/8=1/4$ and the upper edge is $(1+1/2)^2=2.25$. This is an arithmetic illustration of the edge. The formula assumes a large matrix and is an approximate benchmark in finite samples.

The code uses `rowvar=False` so that columns are industries. `eigvalsh` returns the eigenvalues of a symmetric matrix, and `[::-1]` reverses them so the largest comes first.

```python
def mp_edges(n_assets, n_obs):
    q = n_assets / n_obs
    return (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2

def corr_eigs(A):
    return np.linalg.eigvalsh(np.corrcoef(A, rowvar=False))[::-1]

```

Build an empirical comparison too. For each window, independently shuffle the daily observations inside each industry column. This keeps each industry's observed values and breaks their alignment and time dependence. On each shuffled table record the **largest** eigenvalue, since that is the first mode you would report after searching the spectrum. Repeat 300 times and use `np.quantile(null, .95)` to read the 95th percentile, the value that about 95% of those simulated maxima fall below.

```python
rng = np.random.default_rng(21)
Rv = R.to_numpy()
for label, lo, T in [("last 6 months", -126, 126), ("last 5 years", -1260, 1260), ("whole sample", 0, len(Rv))]:
    A = Rv[lo:] if lo else Rv
    ev = corr_eigs(A)
    null = np.array([corr_eigs(np.column_stack([rng.permutation(A[:, j]) for j in range(10)])).max() for _ in range(300)])
    print(f"{label:>13}: T = {T:5d}, MP upper edge {mp_edges(10, T)[1]:.2f}, shuffled-data 95% point of the largest {np.quantile(null, .95):.2f}; eigenvalues above the MP edge: {(ev > mp_edges(10, T)[1]).sum()}; top three {np.round(ev[:3], 2)}")
```

| Window | Days | MP upper edge | Shuffled maximum, 95th percentile | Modes above MP edge | Largest three eigenvalues |
|---|---:|---:|---:|---:|---|
| Last six months | 126 | 1.64 | 1.59 | 2 | 2.97, 2.30, 1.07 |
| Last five years | 1,260 | 1.19 | 1.17 | 2 | 5.38, 1.25, 0.86 |
| Whole sample | 15,940 | 1.05 | 1.05 | 1 | 6.96, 0.72, 0.52 |

The second mode clears the edge by a small margin in the five-year window. The similar shuffled cutoffs support the scale of the noise benchmark for these windows. Neither benchmark models volatility clustering or gives an exact finite-sample test for the number of independent risks.

In the five-year plot, the histogram shows eigenvalues from simulated independent series and the shaded region shows the theoretical band. Compare the vertical lines for the observed modes with the right edge.

```python hide
A = Rv[-1260:]; ev = corr_eigs(A)
sim = np.concatenate([corr_eigs(rng.standard_normal((1260, 10))) for _ in range(400)])
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(sim, bins=np.linspace(0, 8, 160), density=True, color=C.muted, alpha=.6, label="10 independent assets, 1260 days")
lo, hi = mp_edges(10, 1260)
ax.axvspan(lo, hi, color=C.muted, alpha=.15)
for i, v in enumerate(ev):
    ax.axvline(v, color=C.blue if v > hi else C.orange, lw=1.5, label="eigenvalue above the noise band" if i == 0 else "eigenvalue inside or below it" if i == len(ev) - 1 else None)
ax.set(ylim=(0, 5), xlabel="eigenvalue of the correlation matrix", ylabel="density", title="One mode towers over the noise band; a second just clears its edge"); ax.legend(fontsize=8)
plt.show()
```

### What moves together in the largest mode?

Use `np.linalg.eigh` when you also want the eigenvectors. Sort the eigenvalues and apply the same column order to the eigenvectors. Each entry in an eigenvector is a **loading**, a signed weight that says how the industry participates in that mode. Look first at the sign pattern and then compare the resulting common direction with the market factor.

```python
ev_w, V = np.linalg.eigh(np.corrcoef(Rv, rowvar=False)); order = ev_w.argsort()[::-1]; ev_w, V = ev_w[order], V[:, order]
V = V * np.sign(V.sum(0))                                  # sign convention: loadings sum to positive
print("share of variance in the first mode:", round(ev_w[0] / 10, 3), "| first mode loadings:", dict(zip(names, np.round(V[:, 0], 2).tolist())))
print("second mode (contrast between sectors):", dict(zip(names, np.round(V[:, 1], 2).tolist())))
print("market factor against the first mode (correlation):", round(np.corrcoef(Rv @ V[:, 0], X.mkt_rf)[0, 1], 3))
```

The first mode accounts for 69.6% of the variance of the standardised series. Its loadings all point the same way and range from 0.27 to 0.36. The raw-return projection has correlation 0.984 with the market factor, strong evidence that this direction represents broad market movement.

| Selected second-mode loadings | Value |
|---|---:|
| Energy | 0.53 |
| Utilities | 0.59 |
| High tech | $-0.41$ |
| Durables | $-0.35$ |

The second mode contrasts these groups. Its whole-sample eigenvalue of 0.72 is below the edge. Once a dominant mode accounts for most of the variance, the remaining modes answer a different question from the one posed by the independent-series benchmark.

::: details Going deeper
Multiplying an eigenvector by $-1$ leaves the mode unchanged. The code chooses the sign so its loadings sum to a positive number for these data. The sum of the eigenvalues is the trace, the sum of the diagonal entries, which is ten for this correlation matrix. Use that total to calculate each share of standardised variance.

`Rv @ V[:, 0]` multiplies raw excess returns by the first eigenvector. It gives one projection value per day. A principal component score for the correlation matrix would first centre each column and divide it by its standard deviation. The printed market correlation uses the raw projection.
:::

**Quick check.** Does the whole-sample count of one rule out an economically meaningful second mode?

::: details Answer
No. One mode cleared the whole-sample benchmark for independent noise. The second direction can still capture a useful contrast, and its prominence can vary by window.
:::

## Markowitz, and why it fails out of sample

### What should the weights optimise?

A **weight** is the fraction of current portfolio value allocated to an asset. A short position has a negative weight and gains when that asset falls. Equal weight, $1/N$ per asset, needs only the number $N$ of assets.

**Mean-variance optimisation** uses expected excess returns and covariance to choose weights. You can minimise variance for a fully invested portfolio, or maximise the **Sharpe ratio**, mean excess return divided by its standard deviation over the same period. A daily mean of 0.05% and daily standard deviation of 1% give a daily Sharpe of $0.05/1=0.05$. Under the annualisation convention, multiply by $\sqrt{252}$ because the mean scales with time and the standard deviation with its square root.

For minimum variance the weight direction is $\Sigma^{-1}\mathbf{1}$, where $\Sigma$ is the covariance matrix and $\mathbf{1}$ is a vector of ones. Scale the result to sum to one. For maximum Sharpe the direction is $\Sigma^{-1}\mu$, where $\mu$ is the vector of mean excess returns. Here the risky weights are scaled so that their absolute values sum to one. Any fraction left after subtracting the signed weights from one goes to cash.

For two uncorrelated assets with variances $1$ and $4$, solving the minimum-variance system gives $1/1$ and $1/4$. After dividing by their sum the weights are $0.8$ and $0.2$. If the estimated means are $1$ and $4$ in matching return units, the maximum-Sharpe system instead gives $1/1$ and $4/4$, which scale to equal weights. A noisy estimate of either mean changes that second answer. Over a five-year window the uncertainty in a mean can be of the same order as the mean itself. Optimisation can amplify this error, particularly along directions whose estimated variances are small.

**Covariance shrinkage** blends the sample covariance with a more stable target. It trades some systematic bias for less fluctuation across samples. The backtest compares the sample covariance and the Ledoit-Wolf shrunk estimate for minimum variance.

::: details Going deeper
The target here is the identity matrix times the average sample variance. With sample covariance $S$, $N$ assets and shrinkage fraction $\delta$, use $(1-\delta)S+\delta\,\mathrm{tr}(S)I/N$, where $\mathrm{tr}(S)$ is the sum of the sample variances and $I$ is the identity matrix. Ledoit-Wolf estimates $\delta$ from the training data. Exercise 21.3 takes it as an input. At $\delta=1$ all variances match and all covariances vanish, so minimum variance gives equal weights.
:::

Define the two weight functions. `np.linalg.solve(S, b)` solves the system $Sw=b$ without explicitly computing the inverse. Look at the last line in each function to see which sum determines the scaling.

```python
def mv_weights(S):
    """Minimum-variance weights summing to one (shorting allowed)."""
    w = np.linalg.solve(S, np.ones(len(S)))
    return w / w.sum()

def ms_weights(S, mu):
    """Maximum-Sharpe (tangency) direction, scaled so that the absolute weights sum to one (no leverage)."""
    w = np.linalg.solve(S, mu)
    return w / np.abs(w).sum()

```

### What would the weights have earned on later data?

A **walk-forward evaluation** repeats the same procedure on a moving calendar. On the first trading day of each month, use the previous 1,260 days to estimate weights. Then evaluate on that month's returns, which were unseen at the time the weights were set. Updating the portfolio to its target weights is a **rebalance**. Between rebalances the weights drift with prices.

The first close-to-close return assumes you can establish the new weights at the previous close using information through that close. If that timing is unavailable, delay execution and retest. The fee model omits the cost of borrowing assets for short sales and the cash or securities posted as collateral.

Start with 50 dollars in each of two assets. If one rises 20% and the other stays flat, their values become 60 and 50 dollars. Now the weights are $60/110=6/11$ and $50/110=5/11$. Restoring equal weights requires selling five dollars of one and buying five dollars of the other. Our **turnover** convention adds both absolute weight changes, so turnover is $(5+5)/110=1/11$. At 10 basis points per unit traded, the cost deducted from the daily return is $0.001/11$.

Build the schedule by converting dates to month labels. `month.shift()` aligns each label with the previous day's label. `np.flatnonzero` returns the positions where the label changes. Keep only dates with a full training window.

```python
TR = df[names].to_numpy(); rf = df.rf.to_numpy(); dates = df.date
month = dates.dt.to_period("M")
first_of_month = np.flatnonzero((month != month.shift()).to_numpy())
reb = [i for i in first_of_month if i >= 1260]               # rebalance on the first trading day of a month with 5 years of history
reb_end = reb[1:] + [len(df)]
```

In the loop, `a` is the first trading day of the month and `e` is the first position after the month. Python slices exclude the right endpoint. The training slice ends just before `a` and the evaluation slice starts at `a`. `H` contains excess returns for fitting. `TR` contains total returns for valuing the holdings.

`np.cumprod(1 + returns, axis=0)` builds the cumulative growth of each asset down the days. The code combines those growth paths with the starting weights and the cash growth. Dividing today's value by yesterday's converts the path back to daily returns. The final asset values divided by final portfolio value give the drifted weights used to calculate the next month's turnover.

```python
strats = ["equal weight", "min variance, sample", "min variance, Ledoit-Wolf", "max Sharpe, sample"]
gross = {s: np.zeros(len(df)) for s in strats}; turn = {s: [] for s in strats}; lev = {s: [] for s in strats}
prev = {s: None for s in strats}
for a, e in zip(reb, reb_end):
    H = R.to_numpy()[a - 1260:a]                              # only data before day a
    S, mu = np.cov(H, rowvar=False), H.mean(0)
    W = {"equal weight": np.full(10, .1), "min variance, sample": mv_weights(S),
         "min variance, Ledoit-Wolf": mv_weights(LedoitWolf().fit(H).covariance_), "max Sharpe, sample": ms_weights(S, mu)}
    growth = np.cumprod(1 + TR[a:e], axis=0); cash = np.cumprod(1 + rf[a:e])
    for s, w in W.items():
        value = growth @ w + (1 - w.sum()) * cash                        # assets drift; whatever is not in the assets sits in cash at rf
        gross[s][a:e] = value / np.r_[1.0, value[:-1]] - 1
        turn[s].append(np.abs(w - prev[s]).sum() if prev[s] is not None else 0.0); lev[s].append(np.abs(w).sum())
        drift = growth[-1] * w; prev[s] = drift / value[-1]
print("first rebalance:", dates[reb[0]].date(), "| rebalances:", len(reb), "| out-of-sample days:", len(df) - reb[0])
```

The first rebalance is on August 1, 1968, and the evaluation runs through October 2026. The output counts 699 monthly rebalances and 14,668 out-of-sample days.

**Quick check.** You rebalance at the start of Monday. Does Monday's return enter the fit or the evaluation?

::: details Answer
It enters the evaluation. Including it in the fit would use information that was unavailable when the weights were chosen.
:::

### Is the Sharpe difference larger than its uncertainty?

First deduct trading costs on the rebalance dates, then subtract cash to get net excess returns. `oos` is a Boolean mask that keeps only dates from the first rebalance onward. The initial rebalance carries zero turnover in this implementation. The cost is an assumed rate applied to traded asset weights.

```python
oos = np.arange(len(df)) >= reb[0]
cost = 0.001                                                    # 10 bp per unit of weight traded: an assumption, tested below
def net_series(s, c=cost):
    r = gross[s].copy()
    for a, t in zip(reb, turn[s]):
        r[a] -= c * t
    return r[oos]
exc = {s: net_series(s) - rf[oos] for s in strats}
def ann_sharpe(x): return np.sqrt(252) * x.mean() / x.std(ddof=1)
```

Use the [block bootstrap](19-returns.html) to measure uncertainty. Resample contiguous runs of days to keep some of the local dependence. For example, from positions $0,1,2,3,4$, blocks of length three starting at $4$ and $1$ give $(4,0,1)$ and $(1,2,3)$. Join and trim them to five positions, $(4,0,1,1,2)$. The wrap at the end is what makes this a **circular** block bootstrap.

Use the same sampled dates for each strategy and equal weight. Their returns share market shocks, and pairing keeps that variation in the comparison. For each resample calculate both Sharpes and subtract them. The standard deviation of those differences estimates the standard error of the gap.

::: details Going deeper
`block_idx` draws one start per block and uses broadcasting, NumPy's rule for combining arrays with compatible shapes, to add the offsets to every start. The remainder operator `% n` wraps past position `n-1`. Reshape to one row per resample and trim each row to `n` days. Here the seeded code generates 2,000 rows and uses the first 600 for its standard errors, with a block length of 21 trading days. These errors describe resampling the realised strategy returns. The bootstrap does not refit every strategy on simulated training histories.
:::

In the output, `SE` is the standard error of each Sharpe and `SE diff` is the paired standard error of `minus EW`, the gap against equal weight. Read the paired columns together.

```python
def block_idx(n, B, blk, rng):
    nb = -(-n // blk); st = rng.integers(0, n, size=(B, nb))
    return ((st[:, :, None] + np.arange(blk)[None, None, :]) % n).reshape(B, -1)[:, :n]
bi = block_idx(oos.sum(), 2000, 21, np.random.default_rng(3))
def boot_sd(f): return np.std([f(i) for i in bi[:600]])
base = exc["equal weight"]
rows = []
for s in strats:
    x = exc[s]
    d = ann_sharpe(x) - ann_sharpe(base)
    rows.append((s, 252 * 100 * x.mean(), np.sqrt(252) * 100 * x.std(), ann_sharpe(x), boot_sd(lambda i: ann_sharpe(x[i])), d,
                 boot_sd(lambda i: ann_sharpe(x[i]) - ann_sharpe(base[i])) if s != "equal weight" else np.nan, np.mean(lev[s]), np.mean(turn[s])))
res = pd.DataFrame(rows, columns=["strategy", "excess ret %", "vol %", "Sharpe", "SE", "minus EW", "SE diff", "mean sum|w|", "turnover/month"]).set_index("strategy")
print(res.round(2).to_string())
mk = df.mkt_rf.to_numpy()[oos]
print(f"buy and hold the US market (excess): Sharpe {ann_sharpe(mk):.2f}, SE {boot_sd(lambda i: ann_sharpe(mk[i])):.2f}")
```

| Strategy | Sharpe | SE | Gap vs equal weight | Paired SE | Annual volatility |
|---|---:|---:|---:|---:|---:|
| Equal weight | 0.48 | 0.14 | — | — | 15.78% |
| Minimum variance, sample | 0.54 | 0.15 | +0.06 | 0.12 | 12.13% |
| Minimum variance, Ledoit-Wolf | 0.57 | 0.15 | +0.08 | 0.11 | 12.10% |
| Maximum Sharpe, sample | 0.07 | 0.15 | $-0.41$ | 0.18 | 4.66% |
| US market benchmark | 0.43 | 0.14 | — | — | — |

Both minimum-variance portfolios cut volatility. Their estimated Sharpe gains are each smaller than their paired standard errors. The maximum-Sharpe portfolio trails equal weight by about $0.41/0.18=2.3$ standard errors in this evaluation.

| Strategy | Mean sum of absolute asset weights | Mean monthly turnover |
|---|---:|---:|
| Equal weight | 1.00 | 2% |
| Minimum variance, sample | 2.10 | 11% |
| Minimum variance, Ledoit-Wolf | 1.95 | 10% |
| Maximum Sharpe, sample | 1.00 | 22% |

The minimum-variance portfolios have signed weights summing to one. A sum of absolute weights above one therefore means they used shorts to offset part of their long exposures. Those positions and the higher turnover are part of the comparison.

The next plot compounds each daily net return from a starting dollar. Equal vertical distances on its logarithmic axis represent equal ratios of wealth. Use it to see when performance gaps emerged. Use the paired table to assess their uncertainty.

```python hide
fig, ax = plt.subplots(figsize=(9, 4))
td = dates[oos]
for s, c in zip(strats, [C.blue, C.orange, C.aqua, C.magenta]):
    ax.plot(td, np.cumprod(1 + net_series(s)), color=c, label=s)
ax.plot(td, np.cumprod(1 + (mk + rf[oos])), color=C.muted, lw=1, label="US market")
ax.set(yscale="log", ylabel="growth of 1 dollar, after costs (log scale)", title="Estimated max-Sharpe weights lose to equal weight; min variance only cuts risk"); ax.legend(fontsize=8)
plt.show()
```

How sensitive is the ranking to the fee assumption? Rerun the return calculation at the three quoted rates. The target weights and turnover stay fixed in this cost comparison.

```python
for c in [0.0, 0.001, 0.003]:
    print(f"cost {10000*c:.0f} bp per unit traded:", {s: round(float(ann_sharpe(net_series(s, c) - rf[oos])), 2) for s in strats})
```

| Cost per unit traded | Equal weight | Minimum variance, sample | Minimum variance, Ledoit-Wolf | Maximum Sharpe, sample |
|---|---:|---:|---:|---:|
| 0 bp | 0.48 | 0.56 | 0.58 | 0.13 |
| 10 bp | 0.48 | 0.54 | 0.57 | 0.07 |
| 30 bp | 0.48 | 0.52 | 0.55 | $-0.04$ |

The ranking survives the assumed cost range. Maximum Sharpe shows the largest drop as the rate rises, consistent with its greater turnover. The rate is an input to the comparison, and the exercise uses no measured execution costs.

**Quick check.** Minimum variance with shrinkage has lower volatility and a paired Sharpe gain smaller than its standard error. Which objective does the evidence support?

::: details Answer
It reduced volatility on the evaluation period, which is the objective used to choose those weights. The Sharpe gain is uncertain.
:::

### Recap

- Fit factors to excess returns and assess the intercept using time-series uncertainty and the full set of tests.
- Compare observed correlation modes with a noise benchmark for the same window.
- Choose weights on past data, score them on later returns, and measure paired differences after costs.

| If you see this | Use this |
|---|---|
| A large alpha picked from several fits | Newey-West standard errors and a multiple-test correction |
| A large correlation eigenvalue | Marchenko-Pastur edge and a shuffled maximum for that window |
| A proposed set of optimised weights | Walk-forward evaluation against equal weight and paired Sharpe uncertainty |

## Exercises

Complete each function before opening its check and solution. Use the checks to compare return shapes, units and special cases.

### 21.1 Compute Newey-West standard errors

Given a response vector and a design matrix that already includes a constant, return the OLS coefficients and one standard error per coefficient. Use the Bartlett lag weights from the worked example.

::: details Hint
Make the residuals a column so multiplication by the design matrix scales each row. Lagged cross-products use matching slices of that row-scaled matrix. At zero lags only the same-day cross-products remain.
:::

```python exercise=21.1
def newey_west(y, X, lags):
    """OLS of y on the columns of X (include your own constant column). Return (beta, se) where se are Newey-West
    standard errors with Bartlett weights 1 - j/(lags + 1) for j = 1..lags and no small-sample correction."""
    raise NotImplementedError
```

```python check=21.1
rng = np.random.default_rng(0)
n = 400
x = rng.standard_normal(n); e = np.zeros(n)
for t in range(1, n): e[t] = 0.6 * e[t - 1] + rng.standard_normal()
y = 1.0 + 2.0 * x + e
Xm = np.column_stack([np.ones(n), x])
beta, se = newey_west(y, Xm, 5)
ref = sm.OLS(y, Xm).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
assert np.allclose(beta, ref.params, atol=1e-8), "coefficients should be the OLS ones"
assert np.allclose(se, ref.bse, rtol=1e-6), f"standard errors differ from the Bartlett Newey-West ones: {se} vs {ref.bse}"
_, se0 = newey_west(y, Xm, 0)
assert np.allclose(se0, sm.OLS(y, Xm).fit(cov_type="HC0").bse, rtol=1e-6), "with 0 lags this is the White (HC0) estimator"
print("21.1 correct")
```

```python solution=21.1
def newey_west(y, X, lags):
    y, X = np.asarray(y, float), np.asarray(X, float)
    XtXi = np.linalg.inv(X.T @ X)
    beta = XtXi @ X.T @ y
    u = X * (y - X @ beta)[:, None]
    S = u.T @ u
    for j in range(1, lags + 1):
        G = u[j:].T @ u[:-j]
        S += (1 - j / (lags + 1)) * (G + G.T)
    return beta, np.sqrt(np.diag(XtXi @ S @ XtXi))
```

### 21.2 Count modes above the noise edge

Given a return matrix with days as rows and industries as columns, return the number of sample correlation eigenvalues strictly above the Marchenko-Pastur upper edge.

::: details Hint
Read the number of days and industries from the array shape. Compute one correlation per pair of columns. The order of the eigenvalues is irrelevant for the count.
:::

```python exercise=21.2
def n_signal_modes(returns):
    """returns: array (T, N). Number of eigenvalues of the correlation matrix above the Marchenko-Pastur upper edge
    (1 + sqrt(N/T))**2."""
    raise NotImplementedError
```

```python check=21.2
rng = np.random.default_rng(1)
noise = rng.standard_normal((2000, 20))
assert n_signal_modes(noise) == 0, "independent noise has no mode above the edge"
f = rng.standard_normal((2000, 1))
one = noise + 1.5 * f @ np.ones((1, 20))
assert n_signal_modes(one) == 1, "one common factor gives one mode"
g = rng.standard_normal((2000, 1))
two = one + 1.5 * g @ np.r_[np.ones(10), -np.ones(10)][None, :]
assert n_signal_modes(two) == 2, "two orthogonal factors give two modes"
print("21.2 correct")
```

```python solution=21.2
def n_signal_modes(returns):
    A = np.asarray(returns, float)
    T, N = A.shape
    ev = np.linalg.eigvalsh(np.corrcoef(A, rowvar=False))
    return int((ev > (1 + np.sqrt(N / T)) ** 2).sum())
```

### 21.3 Find minimum-variance weights after shrinkage

Given a return matrix and a shrinkage fraction, blend the sample covariance with the scaled identity target. Return the minimum-variance weights for that blended matrix, with signed weights summing to one.

::: details Hint
Get the target variance by averaging the sample covariance diagonal. Check the two endpoints of the blend before trying an intermediate fraction.
:::

```python exercise=21.3
def shrunk_min_variance(returns, delta):
    """Minimum-variance weights (sum to one) from the covariance (1 - delta) * S + delta * mean(diag(S)) * I,
    S the sample covariance of the (T, N) array `returns`."""
    raise NotImplementedError
```

```python check=21.3
rng = np.random.default_rng(2)
A = rng.standard_normal((300, 5)) * np.array([1, 2, 3, 1, 2]) + 0.1
w = shrunk_min_variance(A, 0.0)
assert abs(w.sum() - 1) < 1e-9, "weights must sum to one"
S = np.cov(A, rowvar=False); wi = np.linalg.solve(S, np.ones(5)); wi /= wi.sum()
assert np.allclose(w, wi, atol=1e-8), "delta = 0 is the plain sample minimum-variance portfolio"
assert np.allclose(shrunk_min_variance(A, 1.0), np.full(5, 0.2), atol=1e-8), "delta = 1 is equal weight"
w5 = shrunk_min_variance(A, 0.5)
assert abs(w5.sum() - 1) < 1e-9 and np.abs(w5 - 0.2).sum() < np.abs(w - 0.2).sum(), "more shrinkage pulls the weights toward 1/N"
print("21.3 correct")
```

```python solution=21.3
def shrunk_min_variance(returns, delta):
    S = np.cov(np.asarray(returns, float), rowvar=False)
    S = (1 - delta) * S + delta * np.mean(np.diag(S)) * np.eye(len(S))
    w = np.linalg.solve(S, np.ones(len(S)))
    return w / w.sum()
```

### 21.4 Estimate a Sharpe ratio and its standard error

Given a series of daily excess returns, return its annualised Sharpe ratio and a bootstrap standard error. Use a local seeded generator and draw circular blocks as in the worked example.

::: details Hint
You need enough blocks to reach the length of the input after concatenation. Trim each draw to that length. Calculate one Sharpe per resample and use their spread for the standard error.
:::

```python exercise=21.4
def sharpe_with_se(x, block=21, B=1000, seed=0):
    """Annualised Sharpe ratio (252 days) of daily excess returns x and its standard error from a circular block bootstrap
    with blocks of `block` days. Return (sharpe, se)."""
    raise NotImplementedError
```

```python check=21.4
rng = np.random.default_rng(3)
x = 0.0004 + 0.01 * rng.standard_normal(2500)
s, se = sharpe_with_se(x)
assert abs(s - np.sqrt(252) * x.mean() / x.std(ddof=1)) < 1e-9, "the point estimate is mean / std times sqrt(252)"
theory = np.sqrt((1 + 0.5 * (x.mean() / x.std()) ** 2) * 252 / len(x))
assert 0.7 * theory < se < 1.4 * theory, f"for iid data the SE should be near {theory:.2f}, got {se:.2f}"
x4 = np.repeat(x[:625], 4)
_, se4 = sharpe_with_se(x4, block=21)
assert se4 > 1.2 * se, "each value repeated four times is strongly dependent data: the SE must be larger than for independent data"
print("21.4 correct")
```

```python solution=21.4
def sharpe_with_se(x, block=21, B=1000, seed=0):
    x = np.asarray(x, float); n = len(x)
    sh = lambda a: np.sqrt(252) * a.mean(-1) / a.std(-1, ddof=1)
    rng = np.random.default_rng(seed)
    nb = -(-n // block); st = rng.integers(0, n, size=(B, nb))
    idx = ((st[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(B, -1)[:, :n]
    return float(sh(x)), float(sh(x[idx]).std())
```

## What a company would ask

**"Our tech fund has 3% alpha. Should we pay the performance fee?"**

Report the intercept, its Newey-West standard error and the factors used. State the size of the search and compare the largest absolute test statistic with the adjusted cutoff. Show how exposure estimates vary over time and ask for later months to evaluate before setting the fee.

**"Can you build us an optimiser for the ten sectors?"**

Deliver the walk-forward comparison against equal weight with the paired standard error of the Sharpe gap. Include volatility, short exposure, turnover and the cost assumption so the pension team can judge the trade-off. Explain how sensitive maximum-Sharpe weights are to estimated means.

**"How many independent risks do we really have?"**

Report how many eigenvalues exceed the noise edge for each window. Show the loadings and market correlation that identify the first mode. Explain why changing the window can change the count.

## Interview

**Why are Newey-West standard errors used for a factor regression on daily returns?**

::: details Answer
Daily residuals can have unequal variance and dependence across nearby days. Newey-West includes weighted lagged products when estimating coefficient uncertainty. OLS still supplies the same point estimates. For high tech, the alpha standard error moved from about 118 to 122 basis points per year.
:::

**An eigenvalue of the correlation matrix is above the Marchenko-Pastur edge. Is the mode real?**

::: details Answer
An eigenvalue above the edge is evidence of shared variation relative to an independent-noise benchmark. The edge is a limiting boundary, and the comparison depends on the window. When the leading mode absorbs much of the total variance, use care when interpreting smaller modes against that same benchmark.
:::

**Why does equal weight beat optimised weights so often?**

::: details Answer
The optimiser can put too much weight on assets whose past mean was unusually high by chance. Equal-weight allocation avoids estimating means and covariances. In this test the sample maximum-Sharpe portfolio fell behind equal weight by 0.41 Sharpe units, with a paired standard error of 0.18.
:::

## Take it further

**Extension.** Repeat the walk-forward comparison with long-only minimum variance. Require each weight to be nonnegative and all weights to sum to one. This is a quadratic programme, an optimisation with a quadratic objective and linear constraints. In `scipy.optimize.minimize`, use bounds for the weights and an equality constraint for their sum. Restricting the feasible weights can dampen the effect of noisy estimates. Compare the paired Sharpe gap and turnover with those of the original strategy.

**References.**
- Eugene Fama and Kenneth French, "Common risk factors in the returns on stocks and bonds", *Journal of Financial Economics* 33 (1993).
- Whitney Newey and Kenneth West, "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix", *Econometrica* 55 (1987).
- Olivier Ledoit and Michael Wolf, "A well-conditioned estimator for large-dimensional covariance matrices", *Journal of Multivariate Analysis* 88 (2004).
- Victor DeMiguel, Lorenzo Garlappi and Raman Uppal, "Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy?", *Review of Financial Studies* 22 (2009).
