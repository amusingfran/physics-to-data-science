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

The risk committee of a trading desk wants a one-day 99% value at risk every morning: a loss that should be exceeded on one day in a hundred. Five methods are on the table. The regulator will look at the last 250 days, count the exceedances and, if the count is high, raise the capital the desk must hold. The head of the desk asks two questions. Which method? And if the model passes a 250-day exam, is it right?

The second question is the interesting one. A test with few expected events has little power, and the textbook null distributions are asymptotic. You will check both by simulation before you trust a verdict.

## The data

The series of the previous chapter: the daily log return of the US market from 1963-07-01 to 2026-10-30, 15,940 days, from the Fama-French file. A loss is minus the return. It is an index, not a trading book, so there are no positions, costs or option risks. The first 1,000 days only train the models; every later forecast uses past data only.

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
print("worst day:", ff.date[loss.argmax()].date(), f"{100 * loss.max():.1f}% loss")
print("share of days with a loss:", round((loss > 0).mean(), 3))
```

The worst day is 19 October 1987, a 19.1% loss. Losses occur on 45.2% of days.

## Five ways to forecast a quantile

Value at risk at confidence $c$ is the loss exceeded with probability $1-c$. Expected shortfall (ES) is the average loss on the days it is exceeded. Five forecasts, each for day $t$ from information up to $t-1$:

- **Historical:** the empirical quantile of the last 1,000 returns.
- **Normal:** mean and standard deviation of the last 1,000 returns.
- **Student t:** the same window, location, scale and $\nu$ by maximum likelihood, refitted every 21 days.
- **EWMA normal:** $\sigma_t$ from the EWMA filter ($\lambda=0.94$) times the normal quantile.
- **EWMA filtered historical:** divide past returns by their own $\sigma$, take the empirical quantile of the last 1,000 standardised returns, multiply by today's $\sigma_t$.

Row $i$ of `past` holds exactly the 1,000 returns before day $i+1000$, and the EWMA volatility for $t$ uses returns to $t-1$. The mean 99% VaR is 2.63% (historical), 2.27% (normal), 2.13% (EWMA normal) and 2.55% (filtered). The EWMA-based forecasts move a lot: up to 12.4% and 19.8% after the March 2020 crash.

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

The refitted t has $\nu$ between 2.3 and 12.0, median 4.4.

## What the exam tests

Define the hit $I_t = 1\{\text{loss}_t > \text{VaR}_t\}$. A correct 99% VaR means the $I_t$ are independent Bernoulli(0.01), which is two claims. Kupiec tests the rate: with $x$ hits in $n$ days and $\hat p = x/n$, $LR_{uc} = -2\ln\frac{(1-p)^{n-x}p^x}{(1-\hat p)^{n-x}\hat p^x}$, asymptotically $\chi^2_1$. Christoffersen tests independence against a first-order Markov chain with $\pi_{01}=P(\text{hit}\mid\text{no hit yesterday})$ and $\pi_{11}$, giving $LR_{ind}$ with a $\chi^2_1$ null; $LR_{cc}=LR_{uc}+LR_{ind}$ has a $\chi^2_2$ null. This is the goodness-of-fit recipe again. The trap is that the $\chi^2$ nulls were derived for many events, and here events are rare.

The code is vectorised and treats $0\ln 0=0$. Seven hits in 250 days at 1% gives $LR=5.50$, $p=0.019$, equal to a direct computation. The Kupiec null is discrete and can be written down exactly, so simulate it and compare with the exact rejection probability.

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

At 1,000 days and 1% the nominal 5% test rejects 5.4% of correct models (exact 5.5%), at 4,000 days 5.7%. At 250 days and 1% it rejects **9.5%**; simulation and exact agree. Zero hits has probability $0.99^{250}=0.081$ and gives $LR=5.02>3.84$: the test rejects a VaR that is never exceeded. A VaR that is too safe is a failure too, but you should know that most of the 9.5% comes from here.

## Out-of-sample exceedances

The exam on the real data: 14,940 forecast days, hits counted, both tests applied. The last column compares the average loss on exceedance days with the model's own ES.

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

At 99% (149 exceedances expected) the five models give 218 (historical, 1.46%), 327 (normal, 2.19%), 237 (t, 1.59%), 278 (EWMA normal, 1.86%) and 163 (filtered historical, 1.09%). Only the last passes Kupiec ($p = 0.27$). The normal's ES is also too low: losses on exceedance days average 1.30 times its forecast, against 1.03 for the filtered model. The t, refitted monthly on four years of data, does not beat the plain historical quantile: a window with few crashes cannot estimate a tail index well.

At 95% (747 expected) the counts are 807, 777, 958, 826 and 765. The t is the loser here, 6.41%: with $\nu\approx4$ it puts too much probability far out and too little in the shoulder. The independence $p$-values are below $10^{-8}$ for every model at 95% and between $10^{-16}$ and 0.0025 at 99%. No model, not even the filtered one, produces independent hits.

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

The figure shows exceedances minus expectation, cumulatively. The unfiltered models gain a step in every crisis and never recover; the filtered model stays within about 15 days of zero over 60 years.

```python
# The in-sample version of the same model: one 99% quantile of the whole evaluation period. It looks perfect by construction.
v_in = -np.quantile(r[idx], 0.01)
h_in = (L > v_in).astype(int)
print(f"in-sample constant 99% VaR = {100 * v_in:.2f}%: {h_in.sum()} exceedances against {0.01 * len(L):.0f} expected, Kupiec p = {cc_test(h_in, .01)[3]:.2f}; "
      f"its independence p = {cc_test(h_in, .01)[4]:.1e}")
```

An in-sample 99% VaR, one fixed quantile of the whole evaluation period, has 150 exceedances against 149 expected, Kupiec $p=0.96$. It passes by construction, and its independence $p$-value is $3.5\times10^{-9}$ because hits cluster in crises. In-sample backtests prove nothing.

## The null distributions, checked

Under iid hits, simulate the independence and conditional-coverage statistics and compare their rejection rates at 5% with the nominal value.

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

The $\chi^2$ nulls are poor here. At 250 days and 1% the independence test rejects 1.4% and conditional coverage 0.8% of correct models; the simulated 95% point of $LR_{ind}$ is 0.30, not 3.84. At 1,000 days and 5% the independence test rejects 8.3%. The cause is the handful of events in the transition counts. Since the null is simulable, use it: simulate hit sequences of the same length and probability, compute the statistics, take the tail.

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

For 2008 the historical model has 26 exceedances in 253 days, and Kupiec and conditional coverage reject either way. The independence $p$-value moves from 0.83 ($\chi^2$) to 0.46 (Monte Carlo). The verdict is the same (no clustering inside the year: the VaR was simply too low all the time) but the numbers differ.

## Regimes and years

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

In 2008 the unfiltered models have 26 to 37 exceedances in 253 days instead of 2.5; EWMA normal has 7 ($p=0.020$) and filtered historical 4 ($p=0.39$). In 2020 the unfiltered ones have 14 to 19, EWMA normal 12, filtered 4. In calm 2017 the historical and t models have no exceedance and Kupiec rejects them for being too safe ($p=0.025$). A long window is too conservative in calm years and too bold in crises. A Monte Carlo $p$-value of 0.0002 means that none of the simulated samples was as extreme.

```python
years = np.unique(yr)
yy = pd.DataFrame({k: [kupiec(H[k][0.99][yr == y].sum(), (yr == y).sum(), .01)[1] for y in years] for k in models}, index=years)
print("years in which the Kupiec test rejects at 5% (99% VaR), out of", len(years))
print(pd.DataFrame({"rejected": (yy < .05).sum(), "years with zero exceedances": [int(sum(H[k][0.99][yr == y].sum() == 0 for y in years)) for k in models]}).T.to_string())
print("years with exceedances above 5 (Basel 'yellow' or worse):", {k: int(sum(H[k][0.99][yr == y].sum() >= 5 for y in years)) for k in models})
```

Tested year by year over 60 calendar years, Kupiec at 5% rejects the historical model in 32 years, the normal in 33, the t in 30, EWMA normal in 14 and the filtered historical in 7. A correct model would be rejected in roughly 3 to 6 years by chance (nominal 5%, but 9.5% at this length). Years with at least 5 exceedances (Basel yellow zone or worse): 17, 27, 17, 29 and 7.

```python hide
m08 = yr == 2008
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(dates[idx][m08], 100 * L[m08], color=C.muted, lw=1, label="daily loss")
for k, col in [("historical", C.blue), ("EWMA filtered hist.", C.orange)]:
    ax.plot(dates[idx][m08], 100 * V[k][0.99][m08], color=col, lw=2, label=f"99% VaR, {k}")
    hh = H[k][0.99][m08] == 1
    ax.plot(dates[idx][m08][hh], 100 * L[m08][hh], "o", color=col, ms=5, mfc="none", mew=1.5)
ax.set(xlabel="date (2008)", ylabel="loss or VaR (% of portfolio value)",
       title="2008: filtered VaR rises with the crisis, historical VaR lags (circles: exceedances)")
ax.legend(loc="upper left")
plt.show()
print("exceedances in 2008:", {k: int(H[k][0.99][m08].sum()) for k in ["historical", "EWMA filtered hist."]})
```

In 2008 the historical VaR is a flat line that follows the crisis a step behind; the filtered VaR rises before the large losses (26 exceedances against 4).

## Power: what 250 days can tell you

If the true exceedance rate is $q$ and the model claims 1%, the Kupiec power is the probability that $x$ lands in the rejection region. It can be computed exactly from the binomial and checked by simulation (first column).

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

At 250 days a VaR that is wrong by a factor two (true rate 2%) is detected 24% of the time; a true rate of 1.5% is detected 11% of the time, hardly more than the 9.5% false-alarm rate of a correct model. The power against 2% is 54% at 500 days, 78% at 1,000 and 98% at 2,500; about 1,070 days give 80%. Simulation and exact calculation agree (24.2% against 24.3%).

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

The minimum of each curve sits near 1% and equals the size of the test. Independence needs separate treatment. The next simulation keeps the marginal hit rate at 1% and makes hits cluster, with probability $\pi_{11}$ of a hit after a hit.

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

At 250 days a strong clustering ($\pi_{11}=0.30$, thirty times the base rate) is found by the independence test 38% of the time and by conditional coverage 26%. At 1,000 days the figures are 85% and 82%. Kupiec alone sees it only 16% of the time at 1,000 days, because the marginal rate is right. At 250 days the null row shows the conservative size again (1.3% and 0.8%).

```python
# What the regulator's traffic light says: 250 days at 99%
for q in [0.01, 0.02, 0.03]:
    pg = stats.binom.cdf(4, 250, q); py = stats.binom.cdf(9, 250, q) - pg
    print(f"true rate {100 * q:.0f}%: green (0-4 exceedances) {pg:.2f}, yellow (5-9) {py:.2f}, red (10+) {1 - pg - py:.2f}")
print("cumulative probability at 4 and 9 exceedances under the null:", np.round(stats.binom.cdf([4, 9], 250, .01), 4))
```

The Basel traffic light turns this into zones. With a true rate of 1% a correct model is green 89% of the time and yellow 11%. At 2% it is green 44%, yellow 53%, red 3%. At 3% it is still green 13% of the time. The zones are built to avoid punishing correct models, so they miss many bad ones.

## When the model is refitted: estimation error

The tests assume the VaR is known. It is estimated, and estimation noise raises the exceedance rate even when the model family is exactly right. Simulate iid normal returns, estimate VaR on a rolling window and run the 250-day exam.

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

Even with the right family, a normal VaR fitted on 250 days has an exceedance rate of 1.06% and a historical VaR on 250 days has 1.30% (a quantile from 250 points is noisy). Both are far below the real-data excess: 1.46% (historical) and 2.19% (normal). Estimation error does not explain the failures.

## Expected shortfall, coherence and what you sign

A risk measure is coherent if it is monotone, translation invariant, positively homogeneous and subadditive. VaR is not subadditive, so diversification can raise it; ES is coherent. ES is harder to backtest: there is no exceedance count, only the ratio of realised tail losses to the forecast, the last column of the table.

A risk manager who signs a VaR model should be able to state: the window and method; the out-of-sample exceedances with Kupiec and Christoffersen p-values from the simulated null; the Basel zone; the ES ratio; the results in the two worst regimes; and the power of the exam ("250 days cannot tell 1% from 1.5%"). Here only the filtered historical model passes the rate test, and it still fails independence.

## Exercises

**Exercise 20.1.** Write the Kupiec proportion-of-failures statistic: $LR_{uc} = -2\ln\frac{(1-p)^{n-x}p^x}{(1-\hat p)^{n-x}\hat p^x}$ with $\hat p = x/n$, and its p-value from $\chi^2_1$. It must work for $x=0$.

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

**Exercise 20.2.** Write the Christoffersen independence statistic for one 0/1 hit sequence. Count transitions $n_{ij}$ (from state $i$ yesterday to $j$ today), estimate $\hat\pi_{01}=n_{01}/(n_{00}+n_{01})$, $\hat\pi_{11}=n_{11}/(n_{10}+n_{11})$ and $\hat\pi=(n_{01}+n_{11})/(n-1)$, and return $-2(\ell_0-\ell_1)$. Define $0\ln 0=0$.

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

**Exercise 20.3.** Write a historical-simulation VaR forecaster that cannot look ahead: the forecast for day $t$ is minus the empirical $(1-c)$ quantile (`np.quantile`, default method) of the `window` returns before day $t$. Return one forecast for each day from index `window` to the end.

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

**Exercise 20.4.** The Basel traffic light for $n$ forecasts at confidence $c$: with $X \sim \text{Binomial}(n, 1-c)$, the zone is green if $P(X \le x) < 0.95$, yellow if it is below 0.9999, and red otherwise. Return the string.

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

**Exercise 20.5.** For a loss $-(\mu + sT)$ with $T \sim t_\nu$ ($\nu>1$), the expected shortfall at level $c$ is $-\mu + s\,\frac{f_\nu(q)}{1-c}\,\frac{\nu+q^2}{\nu-1}$ with $q$ the $c$-quantile of $t_\nu$ and $f_\nu$ its density. Write it.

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

**1. "Back-test our VaR for the last two years and tell us if the regulator will be happy."** Deliver the exceedance count with the traffic-light zone, Kupiec and Christoffersen with Monte Carlo p-values, a plot of VaR and losses with the exceedances marked, and one sentence on power: with 500 days the exam finds a doubling of the true rate about half the time.

**2. "Our model passed. Can we cut the capital buffer?"** No, without more evidence. Show the power curve, the regime table (calm years are not the test) and the clustering of hits.

**3. "Choose between historical simulation and a GARCH or EWMA model."** Compare out of sample on the same days with the same tests; here volatility filtering cut 99% exceedances from 218 to 163 (expected 149) and the 2008 count from 26 to 4. State that it needs a volatility model to maintain.

## Interview

**A bank's 99% VaR had 7 exceedances in 250 days. Reject it?**

::: details Answer
Kupiec gives $LR=5.50$, $p=0.019$, so at 5% yes, but with 2.5 expected the $\chi^2$ approximation is poor and the test's true size at this length is 9.5%. Exact binomial: $P(X\ge 7)$ is about 1.4%. The Basel zone is yellow. Look at the dates: seven hits in one month point to a missing volatility filter, seven spread over a year to a level problem.
:::

**Why is a backtest with 250 days weak?**

::: details Answer
With 2.5 expected events the count is nearly Poisson. Against a true rate of 2% the Kupiec test has 24% power, against 1.5% about 11%, and the statistic rejects a model with zero exceedances. About 1,070 days are needed for 80% power against a doubling.
:::

**Why is ES preferred to VaR in the Basel framework, and what is the cost?**

::: details Answer
VaR ignores the size of losses beyond the quantile and is not subadditive; ES averages the tail and is coherent. The cost is estimation: ES depends on the far tail, where data are scarce, and its backtests are less direct. Here the normal model's realised tail losses were 1.30 times its ES.
:::

## Take it further

Fit the GARCH(1,1)-t of the previous chapter in a rolling window (refit every 21 days) and add it as a sixth model. Does it match the filtered historical model? Then test the ES forecasts with the ratio test of McNeil and Frey, using a bootstrap null.

References:

- Paul Kupiec, "Techniques for verifying the accuracy of risk measurement models", Journal of Derivatives 3 (1995), 73-84.
- Peter Christoffersen, "Evaluating interval forecasts", International Economic Review 39 (1998), 841-862.
- Alexander McNeil and Rudiger Frey, "Estimation of tail-related risk measures for heteroscedastic financial time series", Journal of Empirical Finance 7 (2000), 271-300.
