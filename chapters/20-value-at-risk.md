---
id: "20"
title: Value at risk that passes its exam
part: quant
weeks: "22"
hours: 22
data: [ff_factors]
summary: Forecast value at risk and expected shortfall strictly out of sample, and test the forecasts with Kupiec and Christoffersen tests whose null distributions and power you have checked by simulation.
---

## The problem

A trading desk needs a loss threshold each morning. Its risk committee wants a threshold that losses exceed on about one trading day in a hundred. It also wants to know how bad those losses could be. The head of the desk asks which of five methods you would put into use and how much confidence to place in a review of the last 250 trading days. Too many breaches can mean a higher capital buffer, money set aside to absorb losses.

By the end you can

- forecast value at risk and expected shortfall using only information available before each forecast day,
- check how often losses exceed the forecast and whether the breaches arrive together,
- measure how often a test raises a false alarm or detects a particular failure,
- recommend a method and explain what the review supports.

You will use [binomial probabilities and likelihood](02-probability-by-simulation.html), [simulated reference distributions](04-goodness-of-fit-1.html), [time-ordered evaluation](12-forecasting-load.html) and [returns and volatility filtering](19-returns.html).

## The data

Each row is a trading day in the Fama–French US market series from [Chapter 19](19-returns.html). Add the market excess return, `mkt_rf`, to the bill return, `rf`, to recover the market return. `np.log1p` takes the log of one plus that return. Change its sign to get a loss: a log return of $-0.02$ gives a log loss of $0.02$.

Run the setup and check the dates and the sign of the worst loss. `loss.argmax()` gives the position of the largest loss. The mean of `loss > 0` counts the fraction of days with positive losses because Python treats true as one and false as zero.

```python
import numpy as np, pandas as pd
from scipy import stats, special, signal
from numpy.lib.stride_tricks import sliding_window_view as swv
from coursekit import load, path, sql, C, style
plt = style()

ff = load("ff_factors")
ff = ff[ff.date >= "1963-07-01"].reset_index(drop=True)
r = np.log1p(ff.mkt_rf + ff.rf).values          # daily log return of the US market
dates = ff.date.values
loss = -r                                         # a loss is positive
print(len(r), "days,", ff.date.min().date(), "to", ff.date.max().date())
print("worst day:", ff.date[loss.argmax()].date(), f"{100 * loss.max():.1f}% log loss")
print("share of days with a loss:", round((loss > 0).mean(), 3))
```

| Check | Result |
|---|---|
| Trading days | 15,940 |
| Date range | 1963-07-01 to 2026-10-30 |
| Worst day | 1987-10-19, 19.1% log loss |
| Share of days with a loss | 45.2% |

The code stores losses as decimals and multiplies by 100 for display. These percentages are in log-return units. The series represents the broad market. A trading book would also need positions, costs and risks such as option exposure.

## Five ways to forecast a quantile

### Where does the tail begin, and how bad is it?

Consider five equally likely losses in percent: $-1,1,4,6,10$. To mark off the worst two outcomes, put the cutoff at 4%. That is the 60% **value at risk** (VaR) for this example. The **expected shortfall** (ES) is the mean loss in the worst 40%, $(6+10)/2=8\%$.

Write $L$ for the loss and $c$ for the confidence level. In a continuous loss model, $\mathrm{VaR}_c$ is the $c$-quantile, so $P(L>\mathrm{VaR}_c)=1-c$. Then $\mathrm{ES}_c$ is the mean loss conditional on $L>\mathrm{VaR}_c$. For a discrete distribution, define the cutoff as the smallest loss at which cumulative probability reaches $c$. If the cutoff has ties, include as much of its probability mass as needed to fill the worst $1-c$ when defining ES.

::: details Going deeper
The hand example uses the quantile of a discrete distribution. The historical forecast below uses NumPy's default sample quantile, which can interpolate between observed returns. Its ES implementation averages all returns at or below that sample cutoff. It approximates the tail mean and can include extra mass when returns tie at the cutoff.
:::

**Quick check.** If the last loss in the hand example rises from 10% to 14%, which forecast changes?

::: details Answer
The cutoff stays at 4%. ES rises to $(6+14)/2=10\%$ because it uses the sizes of the tail losses.
:::

### Which observations can today's forecast use?

With three training returns and five days, label the observations with Python indices `0, 1, 2, 3, 4`. Forecast day `3` from `r[0:3]` and day `4` from `r[1:4]`. A slice includes its start and stops before its end. Using day `3` to forecast day `3` would be **look-ahead**, using information unavailable when the forecast was issued.

For the market series, index `999` is the last row of the first training window and `1000` is the first forecast row. `swv(r, W)` makes a two-dimensional view with one window per row. Trim off the last window with `[:-1]` because there is no next observation to score it against. Row `i` of `past` then predicts day `i+W`. This is **out-of-sample** evaluation: each day's observed return is held out of its own forecast.

All five methods look for unusually low returns and flip the sign to report losses. A standard deviation measures the spread of returns around their mean. An **EWMA**, or exponentially weighted moving average, updates the variance using the latest available squared return and the previous variance, giving progressively less weight to older shocks.

| Method | How it gets tomorrow's loss threshold |
|---|---|
| Historical | Use the sample quantile of the most recent window of returns. |
| Normal | Fit the window's mean and standard deviation, then use the fitted normal quantile. |
| Student t | Fit a center, scale and degrees of freedom on the same size window. Refit every 21 trading days and carry the fit forward between refits. |
| EWMA normal | Use the current EWMA standard deviation with a zero-mean normal distribution. |
| EWMA filtered historical | Divide each historical return by its own forecast standard deviation, find a quantile of those scaled returns, then multiply by today's forecast standard deviation. |

For the EWMA methods, $h_t=\lambda h_{t-1}+(1-\lambda)r_{t-1}^2$, where $h_t$ is the forecast variance for day $t$, $r_{t-1}$ is the previous return and $\lambda=0.94$. If yesterday's variance was $1$ in squared percentage points and yesterday's return was $-3\%$, today's variance is $0.94(1)+0.06(9)=1.48$ in the same units. The forecast standard deviation $\sigma_t=\sqrt{h_t}$ puts the spread back into return units.

Run the next cell for the first four printed summaries. `axis=1` computes a quantile within each row. `stats.norm.ppf(u)` gives the standard normal quantile at cumulative probability `u`. The filter implements the variance update using the return through yesterday. Its initial variance uses the first 30 days, all inside the first training window.

```python
W, c = 1000, 0.99                       # estimation window (days), confidence level
N = len(r)
idx = np.arange(W, N)                   # forecast days: the first W days only train
past = swv(r, W)[:-1]                   # row i = r[i : i+W], the W days before day i+W

def var_hist(c):
    return -np.quantile(past, 1 - c, axis=1)

def var_normal(c):
    return -(past.mean(1) + past.std(1) * stats.norm.ppf(1 - c))

def ewma_sigma(x, lam=0.94, h0=None):
    """sigma_t known at the end of day t-1; the filter starts on the first 30 days."""
    h0 = x[:30].var() if h0 is None else h0
    h = signal.lfilter([1.0], [1.0, -lam], (1 - lam) * np.r_[h0, x[:-1] ** 2], zi=[lam * h0])[0]
    return np.sqrt(h)

sig = ewma_sigma(r)
zs = r / sig                             # standardised returns, each uses only the past
zpast = swv(zs, W)[:-1]

def var_ewma(c):
    return -sig[idx] * stats.norm.ppf(1 - c)

def var_fhs(c):
    """Filtered historical simulation: empirical quantile of past standardised returns times today's sigma."""
    return -sig[idx] * np.quantile(zpast, 1 - c, axis=1)

print("forecast days:", len(idx), "from", str(dates[W])[:10])
for name, f in [("historical", var_hist), ("normal", var_normal), ("EWMA normal", var_ewma), ("EWMA filtered hist.", var_fhs)]:
    v = f(c)
    print(f"{name:20s} mean 99% VaR {100 * v.mean():.2f}%  min {100 * v.min():.2f}%  max {100 * v.max():.2f}%")
```

The first of 14,940 forecasts is dated 1967-06-20. Compare the ranges to see what volatility updating changes.

| 99% VaR method | Mean | Minimum | Maximum |
|---|---:|---:|---:|
| Historical | 2.63% | 1.51% | 5.28% |
| Normal | 2.27% | 1.16% | 4.22% |
| EWMA normal | 2.13% | 0.73% | 12.41% |
| EWMA filtered historical | 2.55% | 0.89% | 19.81% |

The EWMA forecasts can rise sharply after large returns, as after the March 2020 crash. A larger range shows the model reacts to changing volatility. You still need to check whether the reaction comes soon enough.

Student t allows a **heavier tail**, with more probability far from its center than a normal distribution. Its degrees of freedom $\nu$ control the tail, and smaller values make it heavier. The location $\mu$ sets the center and $s$ sets the scale. The scale of a t distribution differs from its standard deviation.

The next cell adds the t forecasts and all five ES functions. Read `models` as a lookup table: each method name points to a pair of functions, VaR first and ES second. For historical ES, `np.where` keeps tail returns and fills the rest with `np.nan`, a missing-value marker that `np.nanmean` skips. The normal and t functions use formulas for the mean of their fitted tails.

::: details Going deeper
Run this cell before continuing. `past[refit]` selects the training windows at refit dates. The fitter searches a grid of $\nu$ values, then refines the choice by fitting a parabola in log $\nu$. For each candidate it iterates between updating observation weights and updating location and scale to increase likelihood, the probability density assigned to the training data. `hold` maps intervening forecast days back to the last available fit.

```python
def fit_t(X, nus=np.geomspace(2.3, 40, 14), iters=30):
    """Location-scale Student t by maximum likelihood, one fit per row (EM on a grid of nu, parabola in log nu)."""
    X = np.atleast_2d(X); B = len(X)
    mu0 = np.median(X, 1, keepdims=True); s0 = 1.4826 * np.median(np.abs(X - mu0), 1, keepdims=True)
    def em(nu, mu, s2):
        for _ in range(iters):
            w = (nu + 1) / (nu + (X - mu) ** 2 / s2)
            mu = (w * X).sum(1, keepdims=True) / w.sum(1, keepdims=True)
            s2 = (w * (X - mu) ** 2).mean(1, keepdims=True)
        return mu, s2
    def ll(nu, mu, s):
        z = (X - mu) / s
        return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(s)
                - (nu + 1) / 2 * np.log1p(z ** 2 / nu)).sum(1)
    L = np.array([ll(nu, mu, np.sqrt(s2)) for nu in nus for mu, s2 in [em(nu, mu0, s0 ** 2)]]).T
    k = np.clip(L.argmax(1), 1, len(nus) - 2); a = np.arange(B)
    y0, y1, y2 = L[a, k - 1], L[a, k], L[a, k + 1]
    curv = y0 - 2 * y1 + y2
    step = np.where(curv < 0, 0.5 * (y0 - y2) / np.where(curv < 0, curv, -1), 0.0)
    nu = np.clip(np.exp(np.log(nus[k]) + step * np.log(nus[1] / nus[0])), nus[0], nus[-1])[:, None]
    mu, s2 = em(nu, mu0, s0 ** 2)
    return mu[:, 0], np.sqrt(s2[:, 0]), nu[:, 0]

# Student t: refit every 21 days on the last W days and keep the parameters for the next 21 days
refit = np.arange(0, len(idx), 21)
mu_r, s_r, nu_r = fit_t(past[refit])
hold = np.minimum(np.arange(len(idx)) // 21, len(refit) - 1)
mu_t, s_t, nu_t = mu_r[hold], s_r[hold], nu_r[hold]

def var_t(c):
    return -(mu_t + s_t * stats.t.ppf(1 - c, nu_t))

def es_t(c):
    q = stats.t.ppf(c, nu_t)
    return -mu_t + s_t * stats.t.pdf(q, nu_t) / (1 - c) * (nu_t + q ** 2) / (nu_t - 1)

def es_normal(c):
    m, s = past.mean(1), past.std(1)
    return -m + s * stats.norm.pdf(stats.norm.ppf(c)) / (1 - c)

def es_hist(c):
    q = np.quantile(past, 1 - c, axis=1, keepdims=True)
    return -np.nanmean(np.where(past <= q, past, np.nan), axis=1)

def es_ewma(c):
    return sig[idx] * stats.norm.pdf(stats.norm.ppf(c)) / (1 - c)

def es_fhs(c):
    q = np.quantile(zpast, 1 - c, axis=1, keepdims=True)
    return -sig[idx] * np.nanmean(np.where(zpast <= q, zpast, np.nan), axis=1)

models = {"historical": (var_hist, es_hist), "normal": (var_normal, es_normal), "Student t": (var_t, es_t),
          "EWMA normal": (var_ewma, es_ewma), "EWMA filtered hist.": (var_fhs, es_fhs)}
print(f"Student t refits: nu from {nu_r.min():.1f} to {nu_r.max():.1f}, median {np.median(nu_r):.1f}")
```

The t fits give $\nu$ from 2.3 to 12.0. The median is 4.4.
:::

### What happens at a tied cutoff?

For losses of 1, 2, 2 and 6, the worst quarter consists of the 6 alone. For a tail containing one and a half observations, give the next loss half weight. The mean is $(6 + 0.5 \times 2)/1.5$. Which tied observation supplies that half makes no difference.

Sort from largest loss to smallest. Each rank gets the remaining tail mass clipped to the interval from zero to one. Compare this exact empirical convention with the earlier threshold approximation.

```python
def fractional_es(losses, confidence):
    ranked = np.sort(losses, axis=1)[:, ::-1]
    mass = (1 - confidence) * ranked.shape[1]
    weights = np.clip(mass - np.arange(ranked.shape[1]), 0, 1)
    return ranked @ weights / mass

print("hand example:", fractional_es(np.array([[1, 2, 2, 6]]), 0.625))
print("largest historical ES difference at 99%:",
      np.max(np.abs(fractional_es(-past, .99) - es_hist(.99))))
```

The first line checks the arithmetic. The largest difference in this sample is about 0.00316 log units. The second shows how much the convention matters on these windows in log loss units. The original model comparison below uses the threshold implementation throughout.

**Quick check.** Could changing only the final realised return change the VaR forecast for that day?

::: details Answer
The forecast uses the window ending the day before. The final return can change whether the forecast was exceeded.
:::

## What the exam tests

### Is the count right?

A **hit** is a day when the observed loss is strictly greater than forecast VaR. Write $I_t=1$ for a hit and $I_t=0$ otherwise. If each day's conditional hit probability given the past is $p=1-c$, the hits are independent Bernoulli trials. A Bernoulli trial has outcomes zero and one. The total $X$ in $n$ independent trials with probability $p$ has a binomial distribution and mean $np$.

The **Kupiec test** asks whether the observed hit rate differs from the target. Suppose the hits are $0,1,0,1,0$. With $n=5$, $x=2$ hits and a claimed $p=0.2$, the fitted rate is $\hat p=x/n=0.4$. The probability of that ordered sequence is $0.8^3(0.2)^2$ under the claim and $0.6^3(0.4)^2$ under the fitted rate.

The **likelihood ratio statistic** compares those probabilities on a log scale.

$$LR_{uc}=-2\ln\frac{(1-p)^{n-x}p^x}{(1-\hat p)^{n-x}\hat p^x}.$$

Read $uc$ as unconditional coverage, the overall rate of hits. In the five-day example the fitted sequence probability is $0.03456$ and the target gives $0.02048$, so the score is $2\ln(0.03456/0.02048)\approx1.05$. If the fitted and target rates coincide, the score is zero.

### Does yesterday's hit help predict today's?

The **Christoffersen independence test** compares one common hit probability with separate probabilities after a hit and after a non-hit. That alternative is a **first-order Markov chain**, a sequence whose next outcome depends on its current state.

Practise the count you will use in exercise 20.2. The sequence $0,0,1,1,0,1$ gives pairs $00,01,11,10,01$. It has five pairs from six days. Write $n_{ij}$ for the number of transitions from $i$ to $j$.

| Yesterday | Next-day outcomes | Fitted probability of a hit |
|---|---|---|
| No hit | $n_{00}=1,\ n_{01}=2$ | $2/(1+2)=2/3$ |
| Hit | $n_{10}=1,\ n_{11}=1$ | $1/(1+1)=1/2$ |
| Both pooled | Three hits in five pairs | $3/5$ |

In general $\hat\pi_{01}=n_{01}/(n_{00}+n_{01})$ and $\hat\pi_{11}=n_{11}/(n_{10}+n_{11})$. Under the common-rate model use $\hat\pi=(n_{01}+n_{11})/(n-1)$. To get the likelihood of the pairs, multiply one fitted probability per transition. For the common-rate model above that gives $(2/5)^2(3/5)^3$. For the separate-rate model it gives $(1/3)(2/3)^2(1/2)^2$. If $\ell_0$ and $\ell_1$ are the logs of those likelihoods, $LR_{ind}=2(\ell_1-\ell_0)$.

The **conditional coverage test** combines the rate and timing scores as $LR_{cc}=LR_{uc}+LR_{ind}$. A large combined score tells you to inspect both parts. The independence statistic looks only at adjacent days, so it can miss longer patterns.

Compare the scores with a **null distribution**, the scores you would get by repeating the test if its claim held. The p-value is the upper-tail probability under that reference. In large samples the usual references are $\chi^2_1$ for each separate score and $\chi^2_2$ for the sum. With few hits, those approximations can be poor.

Run the cell and read its comparison for seven hits. `h[:, :-1]` and `h[:, 1:]` align yesterday and today for every row. Use `stats.chi2.sf` for the upper tail.

```python
from scipy.special import xlogy, xlog1py

def kupiec(x, n, p):
    """Proportion-of-failures LR test. x exceedances in n forecasts, nominal exceedance probability p. Works on arrays."""
    x = np.asarray(x, dtype=float); ph = x / n
    ll0 = xlogy(n - x, 1 - p) + xlogy(x, p)
    ll1 = xlog1py(n - x, -ph) + xlogy(x, ph)
    lr = np.maximum(-2 * (ll0 - ll1), 0)
    return lr, stats.chi2.sf(lr, 1)

def christoffersen(h):
    """Independence LR and conditional-coverage LR for hit sequences (rows of a 0/1 array or one sequence)."""
    h = np.atleast_2d(h).astype(float); n = h.shape[1]
    a, b = h[:, :-1], h[:, 1:]
    n00, n01 = ((1 - a) * (1 - b)).sum(1), ((1 - a) * b).sum(1)
    n10, n11 = (a * (1 - b)).sum(1), (a * b).sum(1)
    p01 = n01 / np.maximum(n00 + n01, 1); p11 = n11 / np.maximum(n10 + n11, 1)
    pi = (n01 + n11) / (n - 1)
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    ll0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    return np.maximum(-2 * (ll0 - ll1), 0)

def cc_test(h, p):
    """Return Kupiec LR, independence LR, conditional coverage LR and their p-values for one hit sequence."""
    lu, _ = kupiec(h.sum(), len(h), p); li = christoffersen(h)[0]
    return lu, li, lu + li, stats.chi2.sf(lu, 1), stats.chi2.sf(li, 1), stats.chi2.sf(lu + li, 2)

# sanity check: the LR is twice the log-likelihood ratio of the observed rate against the nominal one
lr7, p7 = kupiec(7, 250, 0.01)
direct = 2 * (stats.binom.logpmf(7, 250, 7 / 250) - stats.binom.logpmf(7, 250, 0.01))
print(f"Kupiec, 7 exceedances in 250 at 1%: LR = {lr7:.3f} (direct {direct:.3f}), p = {p7:.4f}")
```

The two ways of computing the rate statistic agree at 5.497. The approximate p-value is 0.0190.

::: details Going deeper
In a log likelihood a zero-count term contributes zero, even when its fitted probability is zero. `xlogy` and `xlog1py` apply this convention without computing an undefined product by hand. An empty transition row contributes zero as well. Guarding its denominator keeps the calculation finite and supplies no information about that transition probability.
:::

### How often does the exam flag a correct model?

The **size** of a test is its actual false-alarm probability under the null. A nominal 5% rule promises a threshold for the reported p-value. Its actual size depends on whether the reference distribution fits this sample size.

The next cell draws binomial counts from correct models. The mean of `pv < 0.05` is the simulated size. For the exact size, `grid` lists every possible count, and the code adds the binomial probability of each count that crosses the chi-square cutoff.

```python
rng = np.random.default_rng(20)
B = 20000
crit = stats.chi2.ppf(0.95, 1)
rows = []
for n_, p_ in [(250, 0.01), (250, 0.05), (1000, 0.01), (1000, 0.05), (4000, 0.01)]:
    x = rng.binomial(n_, p_, size=B)
    lr, pv = kupiec(x, n_, p_)
    grid = np.arange(n_ + 1)
    exact_size = (stats.binom.pmf(grid, n_, p_) * (kupiec(grid, n_, p_)[0] >= crit)).sum()   # no simulation needed
    rows.append((n_, p_, n_ * p_, np.mean(pv < 0.05), exact_size))
print(pd.DataFrame(rows, columns=["n", "p", "expected hits", "simulated size", "exact size"]).round(3).to_string(index=False))
```

| Days | Target hit rate | Simulated size | Exact size |
|---:|---:|---:|---:|
| 250 | 1% | 9.5% | 9.5% |
| 250 | 5% | 5.6% | 5.9% |
| 1,000 | 1% | 5.4% | 5.5% |
| 1,000 | 5% | 5.2% | 5.1% |
| 4,000 | 1% | 5.7% | 5.6% |

Contrast seven hits with zero hits. At 250 days and a 1% target, the expected count is $250(0.01)=2.5$. Zero has probability $0.99^{250}\approx0.081$ and gives $-2(250)\ln(0.99)\approx5.02$. That score exceeds the 5% chi-square cutoff of 3.84, so zero hits account for most of the false alarms.

**Quick check.** Can a VaR with zero hits fail the rate test and get an independence statistic of zero?

::: details Answer
Yes. Zero hits can be evidence that the threshold is too high. Every adjacent pair is $00$, so allowing separate probabilities gives no improvement in likelihood.
:::

## Out-of-sample exceedances

Use the same forecast days for every method. The next cell builds `V` for VaR, `E` for ES and `H` for hits. The nested lookups select a method first and a confidence level second. An array comparison makes one true/false value per day, and `astype(int)` turns those values into zeros and ones.

Read the columns in sequence: count, then timing, then severity. For severity, `l[h == 1]` selects realised losses on hit days. The code divides each loss by that day's ES and then averages those ratios. A mean above one says realised losses were larger relative to forecast ES on the selected days. Because the days are selected by the model's own VaR, this is a diagnostic and supplies neither a formal ES test nor a comparison on identical tail days.

```python
L = loss[idx]; yr = pd.DatetimeIndex(dates[idx]).year.values
V = {k: {cc_: f(cc_) for cc_ in (0.95, 0.99)} for k, (f, _) in models.items()}
E = {k: {cc_: g(cc_) for cc_ in (0.95, 0.99)} for k, (_, g) in models.items()}
H = {k: {cc_: (L > V[k][cc_]).astype(int) for cc_ in (0.95, 0.99)} for k in models}

def backtest_row(h, p, v=None, e=None, l=None):
    lu, li, lcc, pu, pi_, pcc = cc_test(h, p)
    row = {"exceed": int(h.sum()), "expected": round(p * len(h), 1), "rate %": round(100 * h.mean(), 2),
           "Kupiec p": pu, "indep. p": pi_, "cond. cov. p": pcc}
    if e is not None:
        row["mean loss / ES on exceed."] = round(float((l[h == 1] / e[h == 1]).mean()), 2) if h.sum() else np.nan
    return row

for c_ in (0.99, 0.95):
    tab = pd.DataFrame({k: backtest_row(H[k][c_], 1 - c_, V[k][c_], E[k][c_], L) for k in models}).T
    print(f"--- {int(100 * c_)}% VaR, {len(L)} out-of-sample days ---")
    print(tab.to_string(float_format=lambda v: f"{v:.3g}"))
```

| Method | 99% hits (rate) | Rate p-value | Timing p-value | Mean loss / ES on hits | 95% hits |
|---|---:|---:|---:|---:|---:|
| Historical | 218 (1.46%) | $1.30\times10^{-7}$ | $1.11\times10^{-13}$ | 1.06 | 807 |
| Normal | 327 (2.19%) | $1.66\times10^{-36}$ | $1.91\times10^{-16}$ | 1.30 | 777 |
| Student t | 237 (1.59%) | $3.22\times10^{-11}$ | $5.16\times10^{-13}$ | 1.05 | 958 |
| EWMA normal | 278 (1.86%) | $3.58\times10^{-21}$ | 0.000976 | 1.20 | 826 |
| EWMA filtered historical | 163 (1.09%) | 0.27 | 0.00249 | 1.03 | 765 |

The expected counts round to 149 at 99% and 747 at 95%. At 99%, only filtered historical clears the rate test at the 5% threshold. The timing test flags every method at both confidence levels. At 95%, all timing p-values are below $10^{-8}$ using the chi-square reference.

The t produced more breaches than plain historical at both levels. At 95% its rate was 6.41%. A heavy-tailed fit can put more probability far out in the tail and still give too low a cutoff at a less extreme quantile. A window with few crashes also gives limited information about the shape of the far tail.

Plot the running sum of hits minus expected hits. On a breach, the line jumps by $1-0.01$ and otherwise falls by $0.01$. A steep rise makes a spell of excess hits visible.

```python hide
fig, ax = plt.subplots(figsize=(9, 3.8))
for (k, col) in zip(models, [C.blue, C.orange, C.aqua, C.yellow, C.magenta]):
    ax.plot(dates[idx], np.cumsum(H[k][0.99] - 0.01), color=col, lw=1.6, label=k)
ax.axhline(0, color=C.muted, lw=1)
ax.set(xlabel="date", ylabel="exceedances minus expected (cumulative days)",
       title="99% VaR: unfiltered models fall behind in every crisis, filtered historical stays near zero")
ax.legend(loc="upper left", ncols=2)
plt.show()
```

Look for jumps in the unfiltered forecasts during crises. The filtered historical curve stays within about 15 hits of zero over roughly six decades, even though its timing test still flags it. A running total can hide local clusters.

Now deliberately leak future information by using one quantile from the entire evaluation period. This is **in-sample** evaluation because the same observations set the cutoff and score it.

```python
# The in-sample version of the same model: one 99% quantile of the whole evaluation period. It looks perfect by construction.
v_in = -np.quantile(r[idx], 0.01)
h_in = (L > v_in).astype(int)
print(f"in-sample constant 99% VaR = {100 * v_in:.2f}%: {h_in.sum()} exceedances against {0.01 * len(L):.0f} expected, Kupiec p = {cc_test(h_in, .01)[3]:.2f}; "
      f"its independence p = {cc_test(h_in, .01)[4]:.1e}")
```

The fitted cutoff is 2.93%. It gives 150 hits by construction, close to the 149 expected. The Kupiec p-value is 0.96, yet the independence p-value is $3.5\times10^{-9}$. The near-perfect rate gives no evidence of forecasting skill.

### The null distributions, checked

For each pair of window length and target rate, simulate independent hits with that probability. Each row of `h` is a full simulated history. Compare the fraction crossing each chi-square cutoff with the stated 5% threshold.

```python
# Independence test under the null: iid hits
B = 20000
rows = []
for n_, p_ in [(250, 0.01), (250, 0.05), (1000, 0.01), (1000, 0.05)]:
    h = (rng.uniform(size=(B, n_)) < p_).astype(int)
    li = christoffersen(h); lu, _ = kupiec(h.sum(1), n_, p_)
    rows.append((n_, p_, np.mean(li > stats.chi2.ppf(.95, 1)), np.mean(lu + li > stats.chi2.ppf(.95, 2)),
                 np.quantile(li, .95), stats.chi2.ppf(.95, 1)))
print(pd.DataFrame(rows, columns=["n", "p", "size, independence", "size, cond. coverage", "simulated 95% point (indep.)", "chi2(1) 95% point"]).round(3).to_string(index=False))
```

| Days | Target | Independence size | Conditional coverage size | Simulated independence 95th percentile |
|---:|---:|---:|---:|---:|
| 250 | 1% | 1.4% | 0.8% | 0.296 |
| 250 | 5% | 1.8% | 4.1% | 2.808 |
| 1,000 | 1% | 1.7% | 2.5% | 2.290 |
| 1,000 | 5% | 8.3% | 5.7% | 4.643 |

The usual independence cutoff is 3.841. When hits are very rare, most histories have few or no adjacent hits, and the simulated cutoff can be much lower. In other settings the approximation can err in the opposite direction.

A **Monte Carlo p-value** uses repeated simulated histories as the reference. For each score, count the simulated scores at least as large as the observed one. If that count is $k$ out of $B$ histories, the cell reports $(1+k)/(1+B)$. The added one keeps the smallest reported value positive. Match the observed window length and target hit probability before comparing scores.

```python
# Monte Carlo p-value: the null is simulable, so use it. Simulate hit sequences of the same length and p, take the LR tail.
def mc_pvalues(h, p, B=20000, seed=0):
    g = np.random.default_rng(seed); n_ = len(h)
    sim = (g.uniform(size=(B, n_)) < p).astype(int)
    lu_s = kupiec(sim.sum(1), n_, p)[0]; li_s = christoffersen(sim); cc_s = lu_s + li_s
    lu, li, lcc = cc_test(h, p)[:3]
    f = lambda obs, null: (1 + np.sum(null >= obs - 1e-9)) / (1 + len(null))
    return f(lu, lu_s), f(li, li_s), f(lcc, cc_s)

h0 = H["historical"][0.99][yr == 2008]
print("2008, historical 99%: exceedances", h0.sum(), "of", len(h0))
print("  chi2 p-values (Kupiec, indep., cond. cov.):", np.round(cc_test(h0, .01)[3:], 4))
print("  Monte Carlo p-values                      :", np.round(mc_pvalues(h0, .01), 4))
```

Historical 99% VaR had 26 hits in 253 trading days in 2008. Both references flag the rate and the combined score. For timing, the chi-square p-value is 0.8314 and Monte Carlo gives 0.4622. Neither reference flags adjacent-day dependence in this slice, and neither establishes independence. Displayed values rounded to zero stand for very small p-values.

### Regimes and years

A **regime** here means a period with different market conditions. Compare crisis years with a calm year to see what a full-period rate can hide. The next cell uses a date mask, an array of true/false values that keeps the desired year. Compare the count to expectation, then compare the two conditional coverage columns.

```python
def block_table(mask_dict, c_=0.99):
    rows = {}
    for name, m in mask_dict.items():
        for k in models:
            h = H[k][c_][m]
            rows[(name, k)] = backtest_row(h, 1 - c_)
    return pd.DataFrame(rows).T[["exceed", "expected", "Kupiec p", "indep. p", "cond. cov. p"]]

regimes = {"2008": yr == 2008, "2020": yr == 2020, "2017 (calm)": yr == 2017}
rt = block_table(regimes)
rt["MC cond. cov. p"] = [mc_pvalues(H[k][0.99][regimes[nm]], .01, B=5000)[2] for nm, k in rt.index]
print(rt.to_string(float_format=lambda v: f"{v:.3g}"))
```

| Method | Hits in 2008 | Hits in 2020 | Hits in calm 2017 |
|---|---:|---:|---:|
| Historical | 26 | 14 | 0 |
| Normal | 37 | 19 | 1 |
| Student t | 32 | 18 | 0 |
| EWMA normal | 7 | 12 | 4 |
| EWMA filtered historical | 4 | 4 | 3 |

The expectation was about 2.5 per year. In 2008 the EWMA normal and filtered historical rate p-values were 0.0203 and 0.392 respectively. In calm 2017, zero hits gave historical and t a rate p-value of about 0.025. The long window can keep thresholds high through calm periods and adjust slowly in a crisis.

In 2008, EWMA normal's combined p-value moves from 0.0554 with chi-square to 0.0178 with simulation, crossing the 5% threshold. A Monte Carlo p-value of 0.0002 in this table means none of the 5,000 simulations reached the observed score.

If hits cluster, the independence assumption behind the coverage reference fails. Use the nominal p-values as descriptive diagnostics in that case. A fixed hit count across calendar years also compares unequal exposures, including partial years. It cannot substitute for a standard fixed-window review.

Now count how often a separate yearly review would raise a flag. `yy` has one p-value per year and method. `yy < .05` marks each rate rejection. The final printed count includes years with exactly five hits, the start of the yellow zone in the 250-day traffic-light example below.

```python
years = np.unique(yr)
yy = pd.DataFrame({k: [kupiec(H[k][0.99][yr == y].sum(), (yr == y).sum(), .01)[1] for y in years] for k in models}, index=years)
print("years in which the Kupiec test rejects at 5% (99% VaR), out of", len(years))
print(pd.DataFrame({"rejected": (yy < .05).sum(), "years with zero exceedances": [int(sum(H[k][0.99][yr == y].sum() == 0 for y in years)) for k in models]}).T.to_string())
print("calendar years with at least five exceedances (including partial years):", {k: int(sum(H[k][0.99][yr == y].sum() >= 5 for y in years)) for k in models})
```

| Method | Rate rejections | Years with zero hits | Years with at least five hits |
|---|---:|---:|---:|
| Historical | 32 | 20 | 17 |
| Normal | 33 | 13 | 27 |
| Student t | 30 | 20 | 17 |
| EWMA normal | 14 | 1 | 29 |
| EWMA filtered historical | 7 | 7 | 7 |

Across 60 calendar years, even a correct model could draw roughly three to six rate flags if you use the nominal and actual test sizes as benchmarks. The exact expectation depends on the number of forecasts in each year. A count of yearly flags also hides whether the same model runs too high in calm years and too low in crises.

In the next plot, each circle marks a daily loss above its method's VaR. Compare how quickly the two thresholds move once large losses begin.

```python hide
m08 = yr == 2008
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(dates[idx][m08], 100 * L[m08], color=C.muted, lw=1, label="daily loss")
for k, col in [("historical", C.blue), ("EWMA filtered hist.", C.orange)]:
    ax.plot(dates[idx][m08], 100 * V[k][0.99][m08], color=col, lw=2, label=f"99% VaR, {k}")
    hh = H[k][0.99][m08] == 1
    ax.plot(dates[idx][m08][hh], 100 * L[m08][hh], "o", color=col, ms=5, mfc="none", mew=1.5)
ax.set(xlabel="date (2008)", ylabel="log loss or VaR (100 × log units)",
       title="2008: filtered VaR rises with the crisis, historical VaR lags (circles: exceedances)")
ax.legend(loc="upper left")
plt.show()
print("exceedances in 2008:", {k: int(H[k][0.99][m08].sum()) for k in ["historical", "EWMA filtered hist."]})
```

The historical threshold moves slowly, while filtered VaR rises as large returns feed the volatility estimate. In 2008 the two methods record 26 and 4 hits respectively.

## Power: what 250 days can tell you

### Can the test catch the wrong rate?

**Power** is the probability of rejection under a specific alternative. Keep the claimed probability at $p=0.01$ and let $q$ be the true probability. In the binomial experiment, hits still arrive independently. First find the counts the test rejects under $p$. Then add up the probabilities of those same counts under $q$.

For example, take four independent days and suppose a toy rule flags exactly three or four hits. With $q=1/2$, each ordered sequence has probability $1/16$. Four sequences have exactly three hits and one has four, so the power is $5/16$.

In the next cell, `rej` marks rejected counts. `grid[None, :]` gives a row of counts and `np.atleast_1d(q)[:, None]` gives a column of true rates. NumPy applies the binomial function to every row–column combination. Read across the 2% row to see how a longer review changes your chance of detecting the problem.

```python
rng = np.random.default_rng(5)
crit1 = stats.chi2.ppf(.95, 1)

def kupiec_power_exact(q, n, p=0.01):
    """P(Kupiec rejects at 5%) when the true exceedance probability is q: sum of binomial probabilities over the rejection region."""
    grid = np.arange(n + 1)
    rej = kupiec(grid, n, p)[0] >= crit1
    return (stats.binom.pmf(grid[None, :], n, np.atleast_1d(q)[:, None]) * rej).sum(1)

qs = np.array([0.005, 0.01, 0.015, 0.02, 0.03, 0.05])
sim_power = [np.mean(kupiec(rng.binomial(250, q, size=40000), 250, .01)[0] >= crit1) for q in qs]
pw = pd.DataFrame({f"n = {n_}": kupiec_power_exact(qs, n_) for n_ in [250, 500, 1000, 2500]}, index=[f"true rate {100*q:.1f}%" for q in qs])
pw.insert(0, "n = 250, simulated", sim_power)
print("Power of the Kupiec test at 5%, nominal exceedance probability 1%")
print(pw.round(3).to_string())
need = next(n_ for n_ in range(100, 5000, 10) if kupiec_power_exact(0.02, n_)[0] >= 0.8)
print(f"days needed for 80% power against a true rate of 2% (VaR understated by roughly a quarter): about {need}")
```

| True rate | 250 days | 500 days | 1,000 days | 2,500 days |
|---|---:|---:|---:|---:|
| 1% (size) | 9.5% | 7.1% | 5.5% | 4.4% |
| 1.5% | 10.8% | 22.7% | 33.6% | 62.0% |
| 2% | 24.3% | 54.4% | 78.2% | 98.5% |

At a true rate of 2%, the 250-day simulation gives 24.2%, close to the exact 24.3%. The search in steps of ten days reaches 80% power at about 1,070 days. At a true rate of 1.5%, the short exam rejects only slightly more often than it does under a correct model.

Plot the same calculation over a range of true rates. Read the curve at the claimed rate to get size, and away from it to get power.

```python hide
fig, ax = plt.subplots(figsize=(7.2, 3.8))
qg = np.linspace(0.002, 0.05, 120)
for n_, col in zip([250, 500, 1000, 2500], [C.blue, C.orange, C.aqua, C.magenta]):
    ax.plot(100 * qg, kupiec_power_exact(qg, n_), color=col, label=f"{n_} days")
ax.axvline(1, color=C.muted, lw=1); ax.axhline(0.05, color=C.muted, lw=1, ls=":")
ax.set(xlabel="true exceedance probability (%), model claims 1%", ylabel="probability that Kupiec rejects",
       title="At 250 days a VaR that is wrong by a factor 2 is caught one time in four")
ax.legend(title="forecast days")
plt.show()
```

At the vertical line, the heights differ across sample sizes because the allowed counts are discrete. On the low-rate side the rule can also flag a threshold that is too conservative.

**Quick check.** If the true hit probability doubles, should you multiply VaR by two?

::: details Answer
The change needed in the loss threshold depends on the shape of the loss distribution near its tail. A probability ratio does not specify a loss ratio.
:::

### Can the test catch clustered hits?

Keep the overall hit probability at 1%, but raise the chance of a hit immediately after a hit. To compensate, lower the chance after a day with no hit. This experiment isolates a timing problem while preserving the average rate.

::: details Going deeper
In a stationary sequence the probability of a hit stays $p$ at every day. It satisfies $p=(1-p)p_{01}+pp_{11}$, where $p_{01}$ is the probability of a hit after a quiet day and $p_{11}$ after a hit. Solving gives $p_{01}=p(1-p_{11})/(1-p)$. The first simulated day already draws a hit with probability $p$. Each later column uses the previous column to select its probability with `np.where`.
:::

Run the simulation and compare the row where `P(hit | hit)` is 0.30 with the first row. The first row has identical probabilities after either state, so it measures size.

```python
def markov_hits(p, p11, n, B, g):
    """Hit sequences with marginal probability p and P(hit | hit yesterday) = p11, started in the stationary law."""
    p01 = p * (1 - p11) / (1 - p)
    h = np.empty((B, n), dtype=np.int8); h[:, 0] = g.uniform(size=B) < p
    for t in range(1, n):
        h[:, t] = g.uniform(size=B) < np.where(h[:, t - 1] == 1, p11, p01)
    return h

rows = []
for p11 in [0.01, 0.10, 0.20, 0.30, 0.50]:
    row = [p11]
    for n_ in [250, 1000]:
        h = markov_hits(.01, p11, n_, 4000, rng)
        li = christoffersen(h); lu = kupiec(h.sum(1), n_, .01)[0]
        row += [np.mean(li > crit1), np.mean(lu + li > stats.chi2.ppf(.95, 2)), np.mean(lu > crit1)]
    rows.append(row)
cols = pd.MultiIndex.from_product([["250 days", "1000 days"], ["independence", "cond. coverage", "Kupiec"]])
print("Rejection rate at 5% for clustered exceedances (marginal rate stays 1%); first row is the null")
print(pd.DataFrame(rows, columns=["P(hit | hit)"] + list(cols)).set_index("P(hit | hit)").round(3).to_string())
```

| Days | Statistic | Rejection with independent hits | Rejection with $p_{11}=0.30$ |
|---:|---|---:|---:|
| 250 | Independence | 1.3% | 38.5% |
| 250 | Conditional coverage | 0.8% | 26.3% |
| 1,000 | Independence | 2.0% | 84.7% |
| 1,000 | Conditional coverage | 3.0% | 82.1% |
| 1,000 | Kupiec | 5.6% | 15.6% |

Kupiec sees only the total count. Clustering changes the variability of that count even when the marginal rate is right, so some clustered histories get flagged. Retain the timing test to see evidence about sequence order.

### What does green mean?

The Basel **traffic light** used here converts the 250-day count into a category: green for zero to four hits, yellow for five to nine, and red for ten or more. In the exercise you derive the boundaries using the cumulative distribution function, or CDF, $P(X\le x)$ under the target binomial model.

Use `stats.binom.cdf` to add the probabilities through the given count. Subtract the CDF at four from the CDF at nine to get the yellow probability. Run the code for three true rates.

```python
# What the regulator's traffic light says: 250 days at 99%
for q in [0.01, 0.02, 0.03]:
    pg = stats.binom.cdf(4, 250, q); py = stats.binom.cdf(9, 250, q) - pg
    print(f"true rate {100 * q:.0f}%: green (0-4 exceedances) {pg:.2f}, yellow (5-9) {py:.2f}, red (10+) {1 - pg - py:.2f}")
print("cumulative probability at 4 and 9 exceedances under the null:", np.round(stats.binom.cdf([4, 9], 250, .01), 4))
```

| True rate | Green | Yellow | Red |
|---:|---:|---:|---:|
| 1% | 89% | 11% | 0% (rounded) |
| 2% | 44% | 53% | 3% |
| 3% | 13% | 65% | 22% |

The rule limits how often it flags correct models, so moderate errors can stay green. With twice the target hit rate you still get green 44% of the time. Use the category alongside the plots and statistical tests.

### When the model is refitted: estimation error

What happens when you choose the correct distribution family but still have to estimate its parameters? Draw fresh independent normal returns, refit on each rolling window and score the next observation. The forecasts vary because the training samples vary. Overlapping windows can also make their errors related.

The next cell compares normal and historical forecasts on those generated returns. Read the mean hit rate and test rejection rate against the ideal line at the end.

::: details Going deeper
Each row of `X` is one simulated return history containing training and forecast days. A difference of two cumulative sums gives the sum over the preceding window. Apply the same operation to the squared returns to obtain the rolling variance. The historical function instead creates a window axis and takes the quantile over that axis. Both align each forecast with the next observation.
:::

```python
# Truth: iid normal returns. Model: normal VaR with mean and sd estimated on the last W days, then 250 forecasts. B series each.
g = np.random.default_rng(8)
zc = stats.norm.ppf(0.01)
def sim_normal(Wn, B=2000, n_fc=250):
    X = g.standard_normal((B, Wn + n_fc))
    cs = np.cumsum(np.c_[np.zeros(B), X], 1); cs2 = np.cumsum(np.c_[np.zeros(B), X ** 2], 1)
    m = (cs[:, Wn:Wn + n_fc] - cs[:, :n_fc]) / Wn
    v = (cs2[:, Wn:Wn + n_fc] - cs2[:, :n_fc]) / Wn - m ** 2
    return (X[:, Wn:] < m + np.sqrt(v) * zc).sum(1)

def sim_hist(Wn, B, n_fc=250):
    X = g.standard_normal((B, Wn + n_fc))
    q = np.quantile(swv(X, Wn, axis=1)[:, :n_fc], 0.01, axis=2)
    return (X[:, Wn:] < q).sum(1)

rows = []
for name, Wn, hits in [("normal, W=250", 250, sim_normal(250)), ("normal, W=500", 500, sim_normal(500)), ("normal, W=1000", 1000, sim_normal(1000)),
                       ("historical, W=250", 250, sim_hist(250, 400)), ("historical, W=500", 500, sim_hist(500, 200))]:
    rows.append((name, 100 * hits.mean() / 250, np.mean(kupiec(hits, 250, .01)[0] >= crit1), np.mean(hits == 0)))
print(pd.DataFrame(rows, columns=["VaR estimated on", "mean exceedance rate %", "Kupiec rejection rate", "share with zero hits"]).round(3).to_string(index=False))
print(f"(truth is exactly the model's family. Ideal: rate 1.00 %, rejection {kupiec_power_exact(0.01, 250)[0]:.3f} (the exact size at n = 250), zero hits {0.99 ** 250:.3f})")
```

| Forecast | Window | Mean hit rate | Rate-test rejection |
|---|---:|---:|---:|
| Fixed ideal threshold | — | 1.000% | 9.5% |
| Estimated normal | 250 | 1.064% | 7.9% |
| Estimated normal | 500 | 1.059% | 7.6% |
| Estimated normal | 1,000 | 1.027% | 9.0% |
| Estimated historical | 250 | 1.298% | 4.2% |
| Estimated historical | 500 | 1.264% | 9.5% |

Estimation can move the hit rate and the size of the exam in different directions. With the same 1,000-day window as the market normal forecast, the simulation gives 1.027% hits versus 2.19% on market data. That simulation produces a much smaller gap under ideal normal returns. It does not measure how much of the market historical model's gap comes from estimation, since this cell uses shorter historical windows.

## Expected shortfall, coherence and what you sign

### Does splitting a position change the risk you report?

A **coherent risk measure** turns a loss distribution into a reported loss and obeys four rules. Use amounts in dollars so you can check the units.

| Rule | What you can check |
|---|---|
| Monotonicity | If one position loses at least as much in every scenario, its reported risk is at least as large. |
| Translation invariance | Add a certain \$2 loss in every scenario and reported risk rises by \$2. |
| Positive homogeneity | Double a position and its losses, and reported risk doubles. |
| Subadditivity | Combine two positions and the reported risk can be no greater than the sum of their separate risks. |

Consider five equally likely scenarios. Position A loses \$10 only in the first and position B loses \$10 only in the second. Each position's 80% VaR is \$0 because four of its five outcomes are zero. Together only three outcomes are zero, so combined VaR is \$10. VaR fails subadditivity in this example. For ES, average the worst fifth. Each position has ES of \$10 and the combination also has ES of \$10, which is below the sum of \$20. ES satisfies all four rules when tail means exist.

ES answers a severity question and depends on observations far out in the tail. In the market comparison you measured severity with the mean loss-to-ES ratio on hit days. That ratio is worth reporting alongside the frequency test. An ES backtest needs a reference for the joint behavior of realised tail losses and forecasts.

**Quick check.** Two methods have the same hit count. What would you inspect before treating them as equally useful?

::: details Answer
Check the dates and the sizes of the losses. One method may miss in runs during crises or forecast too little severity when it misses.
:::

### What would you sign?

Choose filtered historical as the strongest candidate on these data. Its full-period 99% hit rate is closest to target, and its losses on hit days were closest to its own ES in the severity comparison. Its independence result still calls for further review. Record the lookback and forecast cutoff, the rate and timing p-values with their references, the traffic-light category for the standard window, the ES diagnostic and the crisis results. Explain that a short review has little ability to distinguish a true hit rate of 1.5% from 1%.

| If you see this | Use this |
|---|---|
| Too many or too few hits | Kupiec rate score with a reference suited to the sample size |
| Runs of hits | Christoffersen timing score and a timeline |
| A possible problem with rate or timing | Conditional coverage and its two component scores |
| Large losses on hit days | Loss-to-ES ratios and a separate ES assessment |
| A short window with a green result | Power at the departures that matter to the decision |

- VaR marks where the tail starts. ES measures the losses in the tail.
- Forecast each day with data that would have been available before it.
- Count hits, check their order and examine their size.
- Use size and power to qualify what a pass or a failure tells you.

## Exercises

**Exercise 20.1.** Write `kupiec_lr` for $x$ hits in $n$ days at target rate $p$. Return the likelihood-ratio score comparing $p$ with the fitted $x/n$, and its $\chi^2_1$ p-value. Check the boundary case $x=0$.

::: details Hint
Compute the two log likelihoods separately. At a fitted rate of zero, only the no-hit term contributes. With every day a hit, only the hit term contributes.
:::

```python exercise=20.1
def kupiec_lr(x, n, p):
    """Return (LR, p-value) for x exceedances in n forecasts with nominal exceedance probability p."""
    raise NotImplementedError
```

```python check=20.1
lr, pv = kupiec_lr(7, 250, 0.01)
ref = 2 * (stats.binom.logpmf(7, 250, 7 / 250) - stats.binom.logpmf(7, 250, 0.01))
assert abs(lr - ref) < 1e-8, f"LR = {lr:.4f}, expected {ref:.4f}"
assert abs(pv - stats.chi2.sf(ref, 1)) < 1e-10, "p-value must come from chi2 with 1 degree of freedom"
lr0, p0 = kupiec_lr(0, 250, 0.01)
assert abs(lr0 + 2 * 250 * np.log(0.99)) < 1e-8, "with zero exceedances the LR is -2 n ln(1-p); take care with 0 * log(0)"
assert kupiec_lr(250 * 0.05, 250, 0.05)[0] < 1e-9, "observed rate equal to nominal gives LR = 0"
print("20.1 correct")
```

```python solution=20.1
def kupiec_lr(x, n, p):
    ph = x / n
    ll0 = (n - x) * np.log(1 - p) + (x * np.log(p) if x > 0 else 0.0)
    ll1 = ((n - x) * np.log(1 - ph) if x < n else 0.0) + (x * np.log(ph) if x > 0 else 0.0)
    lr = max(-2 * (ll0 - ll1), 0.0)
    return lr, stats.chi2.sf(lr, 1)
```

**Exercise 20.2.** Write `christoffersen_ind` for one sequence of zeros and ones. Use adjacent pairs to fit the pooled next-day hit probability and the two probabilities conditional on yesterday. Return twice the increase in log likelihood from using the two separate rates.

::: details Hint
Align the two slices `h[:-1]` and `h[1:]`. Check the sum of the four counts before you compute any probabilities. It should be one less than the number of days. Use zero for any log-likelihood term with zero count.
:::

```python exercise=20.2
def christoffersen_ind(h):
    """LR statistic for independence of a 0/1 hit sequence against a first-order Markov chain."""
    raise NotImplementedError
```

```python check=20.2
def _xl(a, b):
    return a * np.log(b) if a > 0 else 0.0
def ref_ind(h):
    h = list(h); n = len(h)
    c = {(i, j): sum(1 for t in range(1, n) if h[t - 1] == i and h[t] == j) for i in (0, 1) for j in (0, 1)}
    p01 = c[0, 1] / max(c[0, 0] + c[0, 1], 1); p11 = c[1, 1] / max(c[1, 0] + c[1, 1], 1)
    pi = (c[0, 1] + c[1, 1]) / (n - 1)
    l1 = _xl(c[0, 0], 1 - p01) + _xl(c[0, 1], p01) + _xl(c[1, 0], 1 - p11) + _xl(c[1, 1], p11)
    l0 = _xl(c[0, 0] + c[1, 0], 1 - pi) + _xl(c[0, 1] + c[1, 1], pi)
    return max(-2 * (l0 - l1), 0.0)
g = np.random.default_rng(3)
for _ in range(5):
    h = (g.uniform(size=200) < 0.08).astype(int)
    assert abs(christoffersen_ind(h) - ref_ind(h)) < 1e-8, "does not match the transition-count formula"
clustered = np.zeros(100, dtype=int); clustered[[10, 11, 12, 50, 51, 52]] = 1
assert abs(christoffersen_ind(clustered) - ref_ind(clustered)) < 1e-8 and christoffersen_ind(clustered) > 5, "clustered hits must give a large statistic"
assert abs(christoffersen_ind(np.zeros(50, dtype=int))) < 1e-9, "no hits at all: statistic 0"
print("20.2 correct")
```

```python solution=20.2
def christoffersen_ind(h):
    h = np.asarray(h, dtype=int); n = len(h)
    a, b = h[:-1], h[1:]
    n00 = np.sum((a == 0) & (b == 0)); n01 = np.sum((a == 0) & (b == 1))
    n10 = np.sum((a == 1) & (b == 0)); n11 = np.sum((a == 1) & (b == 1))
    xl = lambda k, q: k * np.log(q) if k > 0 else 0.0
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); pi = (n01 + n11) / (n - 1)
    l1 = xl(n00, 1 - p01) + xl(n01, p01) + xl(n10, 1 - p11) + xl(n11, p11)
    l0 = xl(n00 + n10, 1 - pi) + xl(n01 + n11, pi)
    return max(-2 * (l0 - l1), 0.0)
```

**Exercise 20.3.** Write `rolling_hist_var` to return one forecast for every day from index `window` onward. For day $t$, take the negative of the $(1-c)$ sample quantile of the preceding `window` returns. Use the default `np.quantile` method.

::: details Hint
Start by writing the slice for the first forecast. Then slide both slice endpoints by one. The final forecast's training slice ends before the last return.
:::

```python exercise=20.3
def rolling_hist_var(r, window, c):
    """Array of length len(r) - window; element i is the VaR for day window + i."""
    raise NotImplementedError
```

```python check=20.3
g = np.random.default_rng(4)
x = g.standard_t(4, size=120) * 0.01
v = rolling_hist_var(x, 50, 0.95)
assert len(v) == 70, f"expected 70 forecasts, got {len(v)}"
for i in (0, 33, 69):
    assert abs(v[i] + np.quantile(x[i:i + 50], 0.05)) < 1e-12, f"forecast {i} must use x[{i}:{i + 50}] only"
x2 = x.copy(); x2[-1] = 5.0
assert np.allclose(rolling_hist_var(x2, 50, 0.95), v), "the last return changed the forecasts: look-ahead"
print("20.3 correct")
```

```python solution=20.3
def rolling_hist_var(r, window, c):
    r = np.asarray(r, dtype=float)
    return np.array([-np.quantile(r[i:i + window], 1 - c) for i in range(len(r) - window)])
```

**Exercise 20.4.** Write `basel_zone` to classify $x$ hits from $n$ forecasts at confidence $c$. Let $X$ have the binomial distribution with $n$ trials and hit probability $1-c$. Return `"green"` if $P(X\le x)<0.95$, `"yellow"` if it is below 0.9999, and `"red"` otherwise.

::: details Hint
Evaluate the CDF once at the observed count. Compare the cumulative probability with the thresholds in increasing order.
:::

```python exercise=20.4
def basel_zone(x, n=250, c=0.99):
    """'green', 'yellow' or 'red' for x exceedances."""
    raise NotImplementedError
```

```python check=20.4
assert [basel_zone(k) for k in (0, 4)] == ["green", "green"], "0 to 4 exceedances in 250 are green"
assert [basel_zone(k) for k in (5, 9)] == ["yellow", "yellow"], "5 to 9 exceedances in 250 are yellow"
assert [basel_zone(k) for k in (10, 25)] == ["red", "red"], "10 or more are red"
cdf = stats.binom.cdf(np.arange(0, 41), 500, 0.025)
for k in (0, 10, 12, 20, 25, 40):
    exp = "green" if cdf[k] < .95 else "yellow" if cdf[k] < .9999 else "red"
    assert basel_zone(k, 500, 0.975) == exp, f"zone for x={k}, n=500, c=0.975"
print("20.4 correct")
```

```python solution=20.4
def basel_zone(x, n=250, c=0.99):
    cum = stats.binom.cdf(x, n, 1 - c)
    return "green" if cum < 0.95 else ("yellow" if cum < 0.9999 else "red")
```

**Exercise 20.5.** Write `es_student_t` for a loss $-(\mu+sT)$, where $T$ is a standard Student t variable with $\nu>1$, $\mu$ is the return location and $s$ the scale. By symmetry, large losses use the upper tail of a standard t after the location shift and scaling. If $q$ is the $c$-quantile and $f_\nu$ is the density, compute

$$\mathrm{ES}_c=-\mu+s\,\frac{f_\nu(q)}{1-c}\,\frac{\nu+q^2}{\nu-1}.$$

::: details Hint
Use `stats.t.ppf` for the quantile and `stats.t.pdf` for the density there. For the check that ES exceeds VaR, compare both quantities on the loss scale.
:::

```python exercise=20.5
def es_student_t(c, nu, mu=0.0, s=1.0):
    """Expected shortfall (as a positive loss) of a return mu + s * t_nu at confidence c."""
    raise NotImplementedError
```

```python check=20.5
from scipy import integrate
for c_, nu_, mu_, s_ in [(0.99, 4.0, 0.0005, 0.01), (0.975, 6.5, 0.0, 1.0), (0.95, 3.0, -0.001, 0.02)]:
    num = (integrate.quad(lambda u: stats.t.ppf(u, nu_), c_, 1 - 1e-12, limit=200)[0] / (1 - c_)) * s_ - mu_
    assert abs(es_student_t(c_, nu_, mu_, s_) - num) < 5e-4 * abs(num) + 1e-6, f"c={c_}, nu={nu_}: expected {num:.5f}, got {es_student_t(c_, nu_, mu_, s_):.5f}"
assert es_student_t(0.99, 30) > es_student_t(0.99, 30) * 0 + stats.t.ppf(0.99, 30), "ES must exceed VaR"
print("20.5 correct")
```

```python solution=20.5
def es_student_t(c, nu, mu=0.0, s=1.0):
    q = stats.t.ppf(c, nu)
    return -mu + s * stats.t.pdf(q, nu) / (1 - c) * (nu + q ** 2) / (nu - 1)
```

## What a company would ask

**1. "Back-test our VaR for the last two years and tell us if the regulator will be happy."** Deliver the hit count, the traffic-light result for the applicable window, rate and timing tests with Monte Carlo p-values, and a chart of daily losses with hits marked. Under independent hits, a 500-day rate test catches a doubling of the hit probability about half the time.

**2. "Our model passed. Can we cut the capital buffer?"** Keep the buffer decision open while you inspect the power curve, the crisis results and the dates of the hits. Explain which failures the test could miss.

**3. "Choose between historical simulation and a GARCH or EWMA model."** Evaluate all candidates on the same forecast days. Here filtering reduced the overall hit count from 218 to 163 and the 2008 count from 26 to 4. Report the remaining timing problem and the work of monitoring the volatility model.

## Interview

**A bank's 99% VaR had 7 exceedances in 250 days. Reject it?**

::: details Answer
The chi-square Kupiec p-value is 0.019, so that 5% rule rejects. Its actual size here is 9.5%. The one-sided exact binomial probability $P(X\ge7)$ is about 1.4% and answers how surprising seven or more hits would be. The traffic light is yellow. Inspect the dates to see if the problem concentrates in a short period or persists across the year.
:::

**Why is a backtest with 250 days weak?**

::: details Answer
You expect only 2.5 hits. Under independent hits, the 5% Kupiec rule has about 24% power against a true rate of 2% and 11% against 1.5%. About 1,070 days give 80% power against a doubling in this calculation.
:::

**Why is ES preferred to VaR in the Basel framework, and what is the cost?**

::: details Answer
ES measures the size of losses in the tail and respects subadditivity, so combining positions cannot raise ES above the sum of their individual ES values. Estimates rely on scarce tail data, and backtesting requires information about severity as well as frequency. Among hits at 99%, the normal model's mean loss-to-ES ratio was 1.30.
:::

## Take it further

Fit the [GARCH(1,1)-t model from Chapter 19](19-returns.html) in a rolling window. Refit it every 21 days and compare it with filtered historical on matching dates. Then try the McNeil–Frey ES test, which compares realised tail losses with forecast severity using a bootstrap reference distribution obtained by resampling.

References:

- Paul Kupiec, "Techniques for verifying the accuracy of risk measurement models", Journal of Derivatives 3 (1995), 73-84.
- Peter Christoffersen, "Evaluating interval forecasts", International Economic Review 39 (1998), 841-862.
- Alexander McNeil and Rudiger Frey, "Estimation of tail-related risk measures for heteroscedastic financial time series", Journal of Empirical Finance 7 (2000), 271-300.
