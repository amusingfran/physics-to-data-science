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

A fund that holds mostly technology shares reports 3% a year "alpha" and asks for a performance fee. Separately, a colleague wants to replace the equal-weight mix of ten industries in a pension sleeve with the "optimal" weights from a mean-variance optimiser. You have daily returns for ten US industries and the Fama-French factors since 1963. Two decisions: does the alpha survive honest standard errors and a count of how many funds you could have looked at, and do estimated optimal weights beat 1/N on days they have not seen? This is education about method, not investment advice, and nothing here is a recommendation to hold anything.

## The data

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
df = ff.merge(ind, on="date")
df = df[df.date >= "1963-07-01"].reset_index(drop=True)      # Fama-French start for the three-factor era; momentum is complete well before
names = ["nodur", "durbl", "manuf", "enrgy", "hitec", "telcm", "shops", "hlth", "utils", "other"]
X = df[["mkt_rf", "smb", "hml", "mom"]]
R = df[names].sub(df.rf, axis=0)                              # industry returns in excess of the risk-free rate, decimals per day
print(len(df), "days from", df.date.min().date(), "to", df.date.max().date())
print("annualised mean excess return (%) and volatility (%):")
print(pd.DataFrame({"mean": 252 * R.mean() * 100, "vol": np.sqrt(252) * R.std() * 100}).round(1).T.to_string())
```

A row is one US trading day. The numbers come from Kenneth French's data library: three factors (market minus risk-free, size SMB, value HML), momentum, and ten value-weighted industry portfolios. The two files share the same 26,360 dates. Momentum is missing for the first 101 days, which is why the analysis starts in July 1963: that leaves 15,940 days. Subtract the risk-free rate before regressing, or alpha absorbs the interest rate. Annualised excess returns run from 5.2% (telecom) to 9.4% (high tech), with volatility from 14% to 25%.

## Regression on factors: alpha, beta and honest errors

The model is $r_{i,t} - r_{f,t} = \alpha_i + \beta_i^\top f_t + \varepsilon_{i,t}$. Alpha is what is left after the exposures are paid for. Take high tech as the "fund".

```python
def factor_fit(y, X, lags=5):
    m = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return m
m = factor_fit(R["hitec"], X)
print(m.summary().tables[1])
plain = sm.OLS(R["hitec"], sm.add_constant(X)).fit()
print("alpha, annualised: %.2f%%; t plain %.2f, t Newey-West %.2f; R2 %.3f" % (252 * 100 * m.params["const"], plain.tvalues["const"], m.tvalues["const"], m.rsquared))
```

The high-tech portfolio has alpha of 3.15% a year, $t = 2.58$ with Newey-West errors (2.67 with plain ones), a market beta of 1.18 and a value loading of $-0.57$: it is a growth portfolio, and the regression says so. $R^2$ is 0.83. A single alpha with $t = 2.6$ looks good until you ask how many you looked at.

```python
rows = []
for n in names:
    f = factor_fit(R[n], X)
    rows.append((n, 252 * 1e4 * f.params["const"], f.tvalues["const"], *f.params[["mkt_rf", "smb", "hml", "mom"]], f.rsquared))
tab = pd.DataFrame(rows, columns=["industry", "alpha bp/yr", "t (NW)", "beta mkt", "smb", "hml", "mom", "R2"]).set_index("industry")
print(tab.round(2).to_string())
print("t statistics beyond 1.96:", int((tab["t (NW)"].abs() > 1.96).sum()), "of 10;  Bonferroni threshold for 10 tests:", round(stats.norm.isf(0.05 / 20), 2))
```

Four of ten industries have $|t| > 1.96$. With ten independent tests the chance of at least one such value under no alpha is 40% (1 minus $0.95^{10}$), and none passes the Bonferroni threshold of 2.81 for ten tests. The tech alpha is suggestive and not established.

How far can you trust the standard errors? Look at what is left of the residuals.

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

The residuals are not white noise: Ljung-Box at 10 lags gives $Q = 99$, and on squared residuals $Q = 4372$, so volatility clusters (chapter 19). Excess kurtosis is 6.0. Newey-West is built for this: the alpha standard error moves only from 118 to 122 basis points a year, and to 120 with 21 lags, so the conclusion does not hinge on the lag choice. A constant beta is a stronger assumption than any of these.

```python
def rolling_beta(y, x, window):
    """Slope of y on x (with intercept) in each trailing window of `window` observations; NaN until the window is full."""
    y, x = pd.Series(np.asarray(y, float)), pd.Series(np.asarray(x, float))
    return (y.rolling(window).cov(x) / x.rolling(window).var()).to_numpy()

b = {n: rolling_beta(R[n], X["mkt_rf"], 252) for n in ["hitec", "utils", "enrgy"]}
print("market beta, 252-day window, range over time:", {k: (round(float(np.nanmin(v)), 2), round(float(np.nanmax(v)), 2)) for k, v in b.items()})
```

```python hide
fig, ax = plt.subplots(figsize=(9, 4))
for (k, v), c in zip(b.items(), [C.blue, C.orange, C.aqua]):
    ax.plot(df.date, v, color=c, label=k, lw=1.2)
ax.axhline(1, color=C.muted, lw=1)
ax.set(ylabel="market beta (252-day window)", title="Betas are not constants: sector market betas drift by a unit or more"); ax.legend()
plt.show()
```

Over 252-day windows the market beta of high tech ranges from 0.90 to 2.14, utilities from 0.04 to 1.04 and energy from $-0.50$ to 1.52. A full-sample beta is an average over very different regimes.

## Normal modes of the industries

A covariance matrix of returns is a matrix of couplings between ten coordinates, exactly like the dynamical matrix of ten coupled oscillators. Its eigenvectors are the normal modes and its eigenvalues say how much variance each mode carries. The analogy breaks on noise: a matrix estimated from $T$ days of data has random eigenvalues even if the true assets were independent. For $N$ assets and $T$ days, with $q = N/T$, the eigenvalues of the sample correlation matrix of independent unit-variance series fall inside the Marchenko-Pastur band, whose upper edge is $(1+\sqrt{q})^2$. That is a null distribution: an eigenvalue above the edge is evidence of structure. The edge depends on the window, so the number of "real" modes does too.

```python
def mp_edges(n_assets, n_obs):
    q = n_assets / n_obs
    return (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2

def corr_eigs(A):
    return np.linalg.eigvalsh(np.corrcoef(A, rowvar=False))[::-1]

rng = np.random.default_rng(21)
Rv = R.to_numpy()
for label, lo, T in [("last 6 months", -126, 126), ("last 5 years", -1260, 1260), ("whole sample", 0, len(Rv))]:
    A = Rv[lo:] if lo else Rv
    ev = corr_eigs(A)
    null = np.array([corr_eigs(np.column_stack([rng.permutation(A[:, j]) for j in range(10)])).max() for _ in range(300)])
    print(f"{label:>13}: T = {T:5d}, MP upper edge {mp_edges(10, T)[1]:.2f}, shuffled-data 95% point of the largest {np.quantile(null, .95):.2f}; eigenvalues above the MP edge: {(ev > mp_edges(10, T)[1]).sum()}; top three {np.round(ev[:3], 2)}")
```

The count depends on the window. In the last six months (126 days) the edge is 1.64 and two eigenvalues (2.97 and 2.30) exceed it. In the last five years the edge is 1.19 and the second eigenvalue, 1.25, only just exceeds it. In the whole sample (15,940 days) the edge is 1.05 and only the first, 6.96, is above it. Shuffling each column independently gives a largest eigenvalue whose 95th percentile (1.59, 1.17, 1.05) is close to the theoretical edge, so the edge is a fair null.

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

```python
ev_w, V = np.linalg.eigh(np.corrcoef(Rv, rowvar=False)); order = ev_w.argsort()[::-1]; ev_w, V = ev_w[order], V[:, order]
V = V * np.sign(V.sum(0))                                  # sign convention: loadings sum to positive
print("share of variance in the first mode:", round(ev_w[0] / 10, 3), "| first mode loadings:", dict(zip(names, np.round(V[:, 0], 2).tolist())))
print("second mode (contrast between sectors):", dict(zip(names, np.round(V[:, 1], 2).tolist())))
print("market factor against the first mode (correlation):", round(np.corrcoef(Rv @ V[:, 0], X.mkt_rf)[0, 1], 3))
```

The first mode carries 69.6% of the variance, every industry loads on it with the same sign (0.27 to 0.36), and the projection on it has correlation 0.984 with the market factor: it is the market. The second mode separates energy (0.53) and utilities (0.59) from high tech ($-0.41$) and durables ($-0.35$). Its eigenvalue in the whole sample is 0.72, below the edge: the independence null is too crude once one mode has taken 70% of the trace, so a mode under the edge is not shown to be absent.

## Markowitz, and why it fails out of sample

Mean-variance weights solve $w \propto \Sigma^{-1}\mu$ for maximum Sharpe, or $w \propto \Sigma^{-1}\mathbf{1}$ for minimum variance. Both use estimates $\hat\Sigma$ and $\hat\mu$, and the optimiser puts the largest weights where the estimate is most wrong: it is an error-maximiser. The mean is the worst offender, because the standard error of a mean return over five years is nearly as large as the mean itself, while the covariance is estimated far better. The test is a walk forward. On the first trading day of each month, estimate on the previous 1260 days (five years) and nothing later, hold the weights for the month, let them drift, pay 10 basis points (0.1%) of the weight traded at each rebalance, and compare with equal weight. Shorting is allowed for the minimum-variance and maximum-Sharpe portfolios; the maximum-Sharpe weights are scaled so that absolute weights sum to one, with any remainder in cash.

```python
def mv_weights(S):
    """Minimum-variance weights summing to one (shorting allowed)."""
    w = np.linalg.solve(S, np.ones(len(S)))
    return w / w.sum()

def ms_weights(S, mu):
    """Maximum-Sharpe (tangency) direction, scaled so that the absolute weights sum to one (no leverage)."""
    w = np.linalg.solve(S, mu)
    return w / np.abs(w).sum()

TR = df[names].to_numpy(); rf = df.rf.to_numpy(); dates = df.date
month = dates.dt.to_period("M")
first_of_month = np.flatnonzero((month != month.shift()).to_numpy())
reb = [i for i in first_of_month if i >= 1260]               # rebalance on the first trading day of a month with 5 years of history
reb_end = reb[1:] + [len(df)]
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

Out of sample from August 1968 to October 2026 there are 14,668 days and 699 monthly rebalances.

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

Annualised Sharpe ratios of excess returns after costs, with block-bootstrap standard errors (21-day blocks): equal weight 0.48 (SE 0.14), minimum variance 0.54 (0.15), minimum variance with Ledoit-Wolf shrinkage 0.57 (0.15), maximum Sharpe 0.07 (0.15). The US market itself is 0.43 (0.14). Against equal weight the differences are +0.06 (SE 0.12) and +0.08 (SE 0.11) for the two minimum-variance versions: no evidence of a gain, although their volatility is 12.1% against 15.8%, which is what minimising variance is for. The maximum-Sharpe portfolio loses 0.41 (SE 0.18) against equal weight, 2.3 standard errors. The minimum-variance portfolios hold shorts: the average of the absolute weights is 2.10 and 1.95, against 1 for equal weight, and they trade about 11% and 10% of the portfolio a month against 2%.

```python hide
fig, ax = plt.subplots(figsize=(9, 4))
td = dates[oos]
for s, c in zip(strats, [C.blue, C.orange, C.aqua, C.magenta]):
    ax.plot(td, np.cumprod(1 + net_series(s)), color=c, label=s)
ax.plot(td, np.cumprod(1 + (mk + rf[oos])), color=C.muted, lw=1, label="US market")
ax.set(yscale="log", ylabel="growth of 1 dollar, after costs (log scale)", title="Estimated max-Sharpe weights lose to equal weight; min variance only cuts risk"); ax.legend(fontsize=8)
plt.show()
```

Costs matter little to the ranking because the turnover is low: at 30 basis points the Sharpe ratios are 0.48 (equal weight), 0.52, 0.55 and $-0.04$. The costs are an assumption.

```python
for c in [0.0, 0.001, 0.003]:
    print(f"cost {10000*c:.0f} bp per unit traded:", {s: round(float(ann_sharpe(net_series(s, c) - rf[oos])), 2) for s in strats})
```

## Exercises

Four exercises. 21.1: Newey-West standard errors by hand. 21.2: count the modes above the Marchenko-Pastur edge. 21.3: shrunk minimum-variance weights. 21.4: a Sharpe ratio with a block-bootstrap standard error.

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

**"Our tech fund has 3% alpha. Should we pay the performance fee?"** A good answer reports alpha with a Newey-West standard error from a factor regression that includes the right factors, says how many funds or sectors were looked at (here 4 of 10 industries have |t| above 1.96 and none passes the Bonferroni threshold of 2.81), shows that betas move over time, and asks for out-of-sample months before the fee is set.

**"Can you build us an optimiser for the ten sectors?"** A good answer delivers the walk-forward comparison against equal weight with a standard error on the Sharpe difference, states the cost assumption, and warns that estimated means should not drive the weights.

**"How many independent risks do we really have?"** A good answer gives the eigenvalue count against a noise band for the window used, says that the answer changes with the window, and names the first mode as the market.

## Interview

**Why are Newey-West standard errors used for a factor regression on daily returns?**

::: details Answer
Residuals are heteroskedastic and, for many portfolios, mildly autocorrelated; ordinary standard errors assume neither. Newey-West weights the sample autocovariances of the score with Bartlett weights so the errors stay valid for both. Here it changed the alpha standard error for the tech portfolio only from 118 to 122 basis points a year, but the residuals were far from white (Ljung-Box p near 1e-16), so you check rather than assume.
:::

**An eigenvalue of the correlation matrix is above the Marchenko-Pastur edge. Is the mode real?**

::: details Answer
It is evidence of correlation beyond what independent series would give, for the window you used. The edge is the null distribution for independent series only. A mode below the edge is not proved absent: in the whole sample the second mode had eigenvalue 0.72 against an edge of 1.05, because the market mode had already taken 70% of the trace. And the count changed from two modes in six months to one in 63 years.
:::

**Why does equal weight beat optimised weights so often?**

::: details Answer
Optimal weights contain estimation error that is largest exactly where the optimiser leans. Equal weight has no estimated parameters, so no estimation error. In this chapter the maximum-Sharpe weights lost 0.41 of Sharpe ratio to equal weight (standard error 0.18), while minimum variance with shrinkage gained 0.08 (standard error 0.11), which is statistically nothing, although its volatility was a quarter lower.
:::

## Take it further

**Extension.** Add a long-only constraint to the minimum-variance portfolio (a quadratic programme, `scipy.optimize.minimize` with bounds) and repeat the walk forward. Constraints act as shrinkage; see whether the Sharpe gap over equal weight changes and what happens to turnover.

**References.**
- Eugene Fama and Kenneth French, "Common risk factors in the returns on stocks and bonds", *Journal of Financial Economics* 33 (1993).
- Whitney Newey and Kenneth West, "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix", *Econometrica* 55 (1987).
- Olivier Ledoit and Michael Wolf, "A well-conditioned estimator for large-dimensional covariance matrices", *Journal of Multivariate Analysis* 88 (2004).
- Victor DeMiguel, Lorenzo Garlappi and Raman Uppal, "Optimal versus naive diversification: how inefficient is the 1/N portfolio strategy?", *Review of Financial Studies* 22 (2009).
