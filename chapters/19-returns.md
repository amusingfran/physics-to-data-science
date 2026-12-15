---
id: "19"
title: Returns are not normal
part: quant
weeks: "21"
hours: 22
data: [ff_factors]
summary: Test whether daily returns are normal with a null distribution that respects fitted parameters and serial dependence, then model the volatility clustering that breaks the test.
---

## The problem

You join a risk team. Every limit and capital number in the firm assumes that daily market returns are normal with constant volatility. Your manager asks whether that is good enough and, if not, what replaces it. The answer decides the distribution and volatility model for the value-at-risk work of the next chapter.

One count shows the stakes. At the market's average volatility, a normal model expects about one day in 63 years beyond four standard deviations. The data contain 92. You have to show how the model fails, with a test whose null distribution is right for fitted parameters, and say what serial dependence does to that test.

## The data

A row is one US trading day, from the Fama-French daily factor file (Ken French's data library). `mkt_rf` is the value-weighted return of all US stocks minus the Treasury bill rate and `rf` is the daily bill rate; their sum is the simple total return of the market. The second dataset is Bitcoin hourly candles from the Binance archive, 2020 to 2025.

Dirt: the momentum column has early gaps (unused here), a "daily" return after a weekend covers three calendar days, and before 1952 the exchange traded on Saturdays.

```python
import numpy as np, pandas as pd
from scipy import stats, special, optimize, signal
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.numdiff import approx_hess
from coursekit import load, path, sql, C, style
plt = style()

ff = load("ff_factors")
ff["r"] = ff.mkt_rf + ff.rf          # simple daily return of the US market, decimal
print(ff.shape, ff.date.min().date(), ff.date.max().date())
print(ff.isna().sum().to_dict())
print("gap between rows (days):", ff.date.diff().dt.days.value_counts().sort_index().to_dict())
print(ff.assign(date=ff.date.dt.date).nsmallest(5, "r")[["date", "r"]].to_string(index=False))
```

The file has 26,360 rows from 1926-07-01 to 2026-10-30. The worst day is 19 October 1987 at -17.4%, then 16 March 2020 at -12.0%. I keep the modern period from 1963-07-01 (15,940 days), a date chosen before running any test.

```python
d = ff[ff.date >= "1963-07-01"].reset_index(drop=True)
r = d.r.values
lr = np.log1p(r)
n = len(r)
print(n, "days from", d.date.min().date(), "to", d.date.max().date())
print("annualised vol, whole sample:", round(100 * lr.std() * np.sqrt(252), 1), "%")
vol_year = d.groupby(d.date.dt.year).r.std() * np.sqrt(252) * 100
print("annualised vol by calendar year: min", vol_year.idxmin(), round(vol_year.min(), 1), "max", vol_year.idxmax(), round(vol_year.max(), 1))
```

The whole-sample volatility is 16.2% a year, but calendar years run from 5.0% (1964) to 40.0% (2008), a factor of eight. A constant sigma cannot describe this, and that factor is the main character of the chapter.

## Log and simple returns

The simple return is $r_t = P_t/P_{t-1} - 1$, the log return $\ell_t = \ln(1+r_t)$. Log returns add over time, $\sum_t \ell_t = \ln(P_T/P_0)$. Simple returns add across assets in a portfolio.

::: note Physics bridge
Velocities do not add in relativity, rapidities do. The log return is the rapidity: additive along the time axis. The analogy breaks when money is involved, because nobody pays you in rapidity.
:::

```python
tab = pd.DataFrame({"simple": r, "log": lr}).agg(["mean", "std", "skew", "kurt", "min", "max"]).T
tab["mean"] *= 1e4; tab["std"] *= 1e4; tab["min"] *= 100; tab["max"] *= 100
print(tab.round(2).rename(columns={"mean": "mean (bp)", "std": "std (bp)", "kurt": "excess kurt", "min": "min (%)", "max": "max (%)"}))
print()
print("1987-10-19: simple", round(100 * r[d.date == "1987-10-19"][0], 2), "%, log", round(100 * lr[d.date == "1987-10-19"][0], 2), "%")
cagr = np.exp(lr.sum() * 252 / n) - 1
print(f"annual return: arithmetic mean of simple x252 = {100*r.mean()*252:.2f}%, log mean x252 = {100*lr.mean()*252:.2f}%, compound growth = {100*cagr:.2f}%")
print(f"sigma^2/2 x252 = {100*0.5*lr.var()*252:.2f}%")
print("sum of log returns equals log of the compounded product:", np.isclose(lr.sum(), np.log(np.prod(1 + r))))
```

The choice changes the shape statistics: skewness goes from -0.49 to -0.77 and excess kurtosis from 15.6 to 18.1, because the logarithm stretches large losses (1987 is -17.4% simple, -19.1% log). Say which return you use when you quote a kurtosis. I use log returns from here on.

The mean is the other trap. The daily mean times 252 is 11.60% for simple and 10.28% for log returns. The difference, 1.32%, is $\sigma^2/2$ per year, and the compound growth rate of 10.83% is $e^{10.28\%}-1$.

## How normal are daily returns?

Look first. A QQ plot sorts the standardised returns and plots them against normal quantiles; a good model follows the diagonal. The usual second try is the Student t, whose tails fall as a power law with exponent $\nu$. The helper fits its location, scale and $\nu$ by maximum likelihood, many samples at once so that the bootstrap below is fast. On one sample it agrees with `scipy.stats.t.fit` (2.97 against 2.95).

```python
def fit_t(X, nus=np.geomspace(2.2, 80, 24), iters=40):
    """Maximum likelihood for a location-scale Student t, one fit per row of X, all rows at once.
    EM for location and scale on a grid of degrees of freedom, then a parabola in log(nu) and a final EM."""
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
    L = np.array([ll(nu, *(lambda m, s2: (m, np.sqrt(s2)))(*em(nu, mu0, s0 ** 2))) for nu in nus]).T
    k = np.clip(L.argmax(1), 1, len(nus) - 2); a = np.arange(B)
    y0, y1, y2 = L[a, k - 1], L[a, k], L[a, k + 1]
    curv = y0 - 2 * y1 + y2
    step = np.where(curv < 0, 0.5 * (y0 - y2) / np.where(curv < 0, curv, -1), 0.0)
    dl = np.log(nus[1] / nus[0])
    nu = np.clip(np.exp(np.log(nus[k]) + step * dl), nus[0], nus[-1])[:, None]
    mu, s2 = em(nu, mu0, s0 ** 2)
    return mu[:, 0], np.sqrt(s2)[:, 0], nu[:, 0]

def ad_stat(u):
    """Anderson-Darling A^2 from probability integral transform values, one statistic per row."""
    u = np.clip(np.sort(u, axis=-1), 1e-12, 1 - 1e-12)
    m = u.shape[-1]; i = np.arange(1, m + 1)
    return -m - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[..., ::-1])), axis=-1)

mu_t, s_t, nu_t = fit_t(lr)
mu_t, s_t, nu_t = mu_t[0], s_t[0], nu_t[0]
print(f"Student t fit: nu = {nu_t:.2f}, scale = {1e4*s_t:.1f} bp, location = {1e4*mu_t:.1f} bp")
print("scipy.stats.t.fit for comparison:", np.round(stats.t.fit(lr)[0], 2))
```

The fit gives $\nu = 2.97$, a scale of 62 basis points and a location of 7 basis points a day.

```python hide
z = (lr - lr.mean()) / lr.std()
fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
q = (np.arange(1, n + 1) - 0.5) / n
zs = np.sort(z)
ax[0].plot(stats.norm.ppf(q), zs, ".", ms=3, color=C.blue)
ax[0].plot([-8, 8], [-8, 8], color=C.muted, lw=1)
ax[0].set(xlabel="normal quantile (standard deviations)", ylabel="observed daily log return (standard deviations)",
          title="Normal: the tails are far too long")
tq = stats.t.ppf(q, nu_t, mu_t, s_t)
ax[1].plot((tq - lr.mean()) / lr.std(), zs, ".", ms=3, color=C.orange)
ax[1].plot([-8, 8], [-8, 8], color=C.muted, lw=1)
ax[1].set(xlabel=f"Student t quantile, nu = {nu_t:.1f} (standard deviations)", title="Student t: closer, still not exact")
plt.show()
```

The normal (left) fails in both tails; the largest loss sits near -19 standard deviations. The t (right) follows the data over most of the range. The table counts days beyond $k$ standard deviations.

```python
rows = []
for k in [3, 4, 5, 6, 8]:
    rows.append((k, int((np.abs(z) > k).sum()), n * 2 * stats.norm.sf(k),
                 n * 2 * stats.t.sf(k * lr.std() / s_t, nu_t)))
print(pd.DataFrame(rows, columns=["|z| >", "observed days", "expected, normal", "expected, Student t"]).round(2).to_string(index=False))
z4 = np.sort(z ** 4)[::-1]
print(f"share of the fourth-moment sum from the largest day: {z4[0] / z4.sum():.2f}, from the 10 largest: {z4[:10].sum() / z4.sum():.2f}")
```

The normal expects 43 days beyond 3 standard deviations and the data have 228; beyond 4 it expects one and the data have 92; beyond 5, 6 and 8 it expects essentially none and the data have 48, 24 and 13. The fitted t expects 263, 119, 63, 37 and 16: close, slightly generous in the far tail. One day, 19 October 1987, carries 37% of the fourth-moment sum and ten days carry 62%. With $\nu \approx 3$ the t has no finite fourth moment, so a sample kurtosis of 18 is not an estimate of a fixed number: it counts the crashes that happened to be in the sample. Remember this when you read Jarque-Bera, which is built from skewness and kurtosis.

### Testing normality with the right null

The Anderson-Darling statistic $A^2$ compares the fitted and empirical CDFs with weights that grow in the tails. The null distribution (step 3) depends on what you fitted. For a normal with fitted mean and sd the null is the same for every true mean and sd, so one simulation serves all data. It sits well below the table for a fixed model: the 5% point is 0.75 with fitted parameters (Stephens' table agrees) and 2.47 with parameters fixed in advance. Using the second for a fitted model gives p-values that are too large.

I test the ordinary decade 2010 to 2019 (2,516 days) so that the result is not only the sample size speaking, and then everything.

```python
rng = np.random.default_rng(19)
def normal_ad(x):
    x = np.asarray(x)
    return ad_stat(stats.norm.cdf((x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)))

# Normal with fitted mean and sd: the null of A^2 does not depend on the true mean or sd, so one simulation serves all data.
def normal_null(m, B=4000):
    return normal_ad(rng.standard_normal((B, m)))

sub = lr[(d.date >= "2010-01-01") & (d.date <= "2019-12-31")]
ns = len(sub)
null_s = normal_null(ns)
a_s = normal_ad(sub)
print(f"2010-2019, n = {ns}, vol {100 * sub.std() * np.sqrt(252):.1f} % a year: A2 = {a_s:.1f}; null 95% point = {np.quantile(null_s, .95):.3f}; p = {(1 + (null_s >= a_s).sum()) / (1 + len(null_s)):.4f}")
print(f"Jarque-Bera on the same days: {stats.jarque_bera(sub)[0]:.0f}, chi2(2) p = {stats.jarque_bera(sub)[1]:.1e}")
gf = stats.goodness_of_fit(stats.norm, sub, statistic="ad", n_mc_samples=999, rng=np.random.default_rng(1))
print(f"scipy.stats.goodness_of_fit (refits every time): A2 = {gf.statistic:.1f}, p = {gf.pvalue:.3f}")
print("Stephens' tabulated 5% point for A^2 with fitted mean and sd, large n: 0.752")
null_full = ad_stat(rng.uniform(size=(4000, ns)))
print(f"5% point if mean and sd had been fixed in advance: {np.quantile(null_full, .95):.2f}")
```

Over 2010 to 2019, $A^2 = 36.1$ against a 95% point of 0.75; none of 4,000 simulated normal samples comes close, so $p < 0.0003$. Jarque-Bera gives 2,265 on $\chi^2_2$, with $p$ below machine precision. `scipy.stats.goodness_of_fit`, which refits in each of its 999 simulations, agrees ($p = 0.001$, its smallest value).

For the t the null is not pivotal: it depends on $\nu$. So do the parametric bootstrap properly. Fit the t, simulate samples of the same size from the fit, refit all three parameters on each, compute $A^2$, read the tail.

```python
def t_ad_bootstrap(x, B=300, seed=0):
    """Parametric bootstrap for 'x is a Student t with fitted location, scale and nu'. Refits every simulated sample."""
    g = np.random.default_rng(seed)
    mu, s, nu = (v[0] for v in fit_t(x))
    stat = lambda X, m, sc, v: ad_stat(stats.t.cdf((X - m[:, None]) / sc[:, None], v[:, None]))
    a = stat(np.asarray(x)[None, :], np.array([mu]), np.array([s]), np.array([nu]))[0]
    X = mu + s * g.standard_t(nu, size=(B, len(x)))
    nulls = stat(X, *fit_t(X))
    return a, nulls, (mu, s, nu)

a_t, null_t, par_s = t_ad_bootstrap(sub, B=300)
print(f"2010-2019 Student t: nu = {par_s[2]:.2f}, A2 = {a_t:.2f}, bootstrap 95% point = {np.quantile(null_t, .95):.2f}, p = {(1 + (null_t >= a_t).sum()) / (1 + len(null_t)):.3f}")
a_f, null_f, par_f = t_ad_bootstrap(lr, B=200)
print(f"1963-2026 Student t: nu = {par_f[2]:.2f}, A2 = {a_f:.2f}, bootstrap 95% point = {np.quantile(null_f, .95):.2f}, p = {(1 + (null_f >= a_f).sum()) / (1 + len(null_f)):.3f}")
a_n = normal_ad(lr); null_n = normal_null(n, 2000)
print(f"1963-2026 normal: A2 = {a_n:.0f} against a null whose largest of 2000 draws is {null_n.max():.2f}")
```

For 2010 to 2019 the fitted t has $\nu = 2.87$ and $A^2 = 2.39$ against a bootstrap 95% point of 0.68; none of 300 refitted simulations exceeds it ($p < 0.004$). On all the data, $\nu = 2.97$ and $A^2 = 7.14$ against 0.68 ($p < 0.006$, 200 simulations), where the normal had 260. The t is a vast improvement and is still rejected: one fixed shape cannot describe a mixture of calm and wild years, and these p-values assume independent days, which is false. Both points come back below.

## Adding days up

If daily returns were independent with finite variance, the central limit theorem would make the excess kurtosis of an $h$-day sum fall like $1/h$. Compare the data with the same returns in random order, which keeps the distribution and destroys the dependence.

```python
def excess_kurtosis(x):
    x = np.asarray(x); return ((x - x.mean()) ** 4).mean() / x.var() ** 2 - 3

def block_sums(x, h):
    m = len(x) // h
    return x[: m * h].reshape(m, h).sum(1)

rng = np.random.default_rng(21)
rows = []
for h in [1, 5, 21, 63, 252]:
    s_real = block_sums(lr, h)
    shuffled = [excess_kurtosis(block_sums(rng.permutation(lr), h)) for _ in range(100)]
    jb = stats.jarque_bera(s_real)
    rows.append((h, len(s_real), excess_kurtosis(s_real), np.mean(shuffled), excess_kurtosis(lr) / h, stats.skew(s_real), jb.pvalue))
agg = pd.DataFrame(rows, columns=["days h", "blocks", "kurt, real", "kurt, shuffled days", "iid theory kurt/h", "skew, real", "JB p-value"])
print(agg.round(3).to_string(index=False))
```

The shuffled days follow theory almost exactly (3.59 against 3.61 at $h=5$, 0.82 against 0.86 at $h=21$). Real returns do not: 5.57 at five days, 4.25 at 21 days (0.82 shuffled) and 1.27 at 63 days (0.22 shuffled). Skewness stays negative at every horizon (-1.02 for 21-day sums). Monthly returns, 759 of them, are clearly non-normal. Jarque-Bera stops rejecting only at $h=252$ ($p=0.217$), but 63 yearly points give it almost no power, so this is not evidence of normality.

```python hide
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot(agg["days h"], agg["kurt, real"], "o-", color=C.blue, label="real returns")
ax.plot(agg["days h"], agg["kurt, shuffled days"], "s--", color=C.orange, label="same days in random order")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(agg["days h"]); ax.set_xticklabels(agg["days h"])
ax.set(xlabel="horizon h (trading days added up)", ylabel="excess kurtosis of h-day log return",
       title="Adding days up helps, but real returns stay fat-tailed longer than iid ones")
ax.legend()
plt.show()
```

The gap between the lines is dependence in the size of moves: the CLT needs independent summands and large moves arrive in bunches.

## Memory in size, none in direction

The autocorrelation $\rho_k$ is the correlation of the series with itself $k$ days later. For white noise each $\hat\rho_k$ has standard deviation $1/\sqrt{n}$, which gives the grey band ($\pm 0.0155$). Ljung-Box combines the first $h$ lags, $Q = n(n+2)\sum_{k=1}^{h}\hat\rho_k^2/(n-k)$, and under no autocorrelation $Q \sim \chi^2_h$ (minus the number of fitted ARMA parameters, if any).

```python
def acf(x, nlags):
    x = np.asarray(x) - np.mean(x)
    c = np.correlate(x, x, "full")[len(x) - 1 : len(x) + nlags] / len(x)
    return c[1:] / c[0]

def ljung_box(x, h):
    """Q = n(n+2) sum_k rho_k^2 / (n-k) for k = 1..h; returns Q and the chi2(h) p-value."""
    m = len(x); rho = acf(x, h)
    Q = m * (m + 2) * np.sum(rho ** 2 / (m - np.arange(1, h + 1)))
    return Q, stats.chi2.sf(Q, h)

band = 1.96 / np.sqrt(n)
for name, series in [("r", lr), ("r^2", lr ** 2), ("|r|", np.abs(lr))]:
    Q, p = ljung_box(series, 10)
    print(f"{name:4s} rho_1 = {acf(series, 1)[0]:.3f}   Ljung-Box(10) Q = {Q:8.1f}   p = {p:.1e}")
print("statsmodels agrees:", np.isclose(acorr_ljungbox(lr, lags=[10]).lb_stat.iloc[0], ljung_box(lr, 10)[0]))
print(f"95% band for white noise: +-{band:.4f}")
```

```python hide
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for a, series, ttl, col in [(ax[0], lr, "Returns: almost no memory", C.blue), (ax[1], lr ** 2, "Squared returns: long memory", C.orange)]:
    rho = acf(series, 40)
    a.bar(np.arange(1, 41), rho, color=col, width=0.7)
    a.axhspan(-band, band, color=C.muted, alpha=0.25)
    a.set(xlabel="lag (trading days)", title=ttl)
ax[0].set_ylabel("autocorrelation")
plt.show()
```

The first-lag autocorrelation of returns is 0.016, at the edge of the band. Ljung-Box over ten lags finds it ($Q = 30.6$, $p = 7\times10^{-4}$), but 0.016 explains 0.03% of tomorrow's variance. For squared returns the first lag is 0.206 ($Q = 6{,}568$) and for absolute returns 0.262 ($Q = 12{,}429$), decaying over months. Direction is nearly unpredictable, size is highly predictable.

Distrust even the small p-value for returns: the Ljung-Box null assumes no dependence in the squares. In the simulation at the end, series with no linear memory fail this test 53% of the time.

### EWMA volatility

The cheapest model is the exponentially weighted moving average, $h_t = \lambda h_{t-1} + (1-\lambda)e_{t-1}^2$, here with the RiskMetrics $\lambda = 0.94$. It uses returns up to $t-1$ for day $t$ and has nothing to fit. It is a linear filter, so there is no Python loop.

```python
def ewma_var(x, lam=0.94, init=None):
    """h_t = lam h_{t-1} + (1-lam) x_{t-1}^2: variance known at the end of day t-1 for day t."""
    x = np.asarray(x); h0 = x[:30].var() if init is None else init
    inp = (1 - lam) * np.r_[h0, x[:-1] ** 2]
    return signal.lfilter([1.0], [1.0, -lam], inp, zi=[lam * h0])[0]

h_ewma = ewma_var(lr - lr.mean())
print("EWMA sigma, annualised: min", round(100 * np.sqrt(252 * h_ewma.min()), 1), "% max", round(100 * np.sqrt(252 * h_ewma.max()), 1), "%")
e = lr - lr.mean()
zz = e / np.sqrt(h_ewma)
print("EWMA standardised returns: std", round(zz.std(), 3), "excess kurtosis", round(excess_kurtosis(zz), 2), " Ljung-Box(10) of z^2: p =", f"{ljung_box(zz ** 2, 10)[1]:.2f}")
```

The EWMA volatility ranges from 3.3% to 84.9% a year. Dividing by it, $z_t = e_t/\sqrt{h_t}$, cuts the excess kurtosis from 18.1 to 3.6. The standard deviation of $z$ is 1.054, so the fixed $\lambda$ underestimates variance a little, and the squares of $z$ still show autocorrelation ($p < 0.005$).

## GARCH(1,1) fitted by hand

GARCH(1,1) is EWMA with a floor: $h_t = \omega + \alpha e_{t-1}^2 + \beta h_{t-1}$, with $e_t = \sqrt{h_t}\,\varepsilon_t$ and unit-variance $\varepsilon_t$. EWMA is the case $\omega=0$, $\alpha=1-\lambda$, $\beta=\lambda$. The negative log-likelihood is $\sum_t \tfrac12[\ln(2\pi h_t) + e_t^2/h_t]$ for normal $\varepsilon$, with a t density as the alternative. The recursion is a linear filter again, so a likelihood evaluation costs about a millisecond. I work in percent so the parameters are of order one, and take standard errors from a numerical Hessian.

```python
def garch_var(e, omega, alpha, beta, h0=None):
    """h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}, as a linear filter. Starts at the sample variance."""
    h0 = np.var(e) if h0 is None else h0
    inp = omega + alpha * np.r_[h0, e[:-1] ** 2]
    return signal.lfilter([1.0], [1.0, -beta], inp, zi=[beta * h0])[0]

def garch_nll(theta, y, dist):
    mu, omega, alpha, beta = theta[:4]
    e = y - mu; h = garch_var(e, omega, alpha, beta)
    if dist == "normal":
        return 0.5 * np.sum(np.log(2 * np.pi * h) + e ** 2 / h)
    nu = theta[4]
    return -np.sum(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
                   - 0.5 * np.log(h) - (nu + 1) / 2 * np.log1p(e ** 2 / (h * (nu - 2))))

def garch_fit(y, dist):
    y = np.asarray(y)
    x0 = [y.mean(), 0.05 * y.var(), 0.08, 0.90] + ([6.0] if dist == "t" else [])
    bounds = [(None, None), (1e-9, None), (1e-4, 0.5), (0.5, 0.9999)] + ([(2.2, 100)] if dist == "t" else [])
    cons = [{"type": "ineq", "fun": lambda th: 0.9999 - th[2] - th[3]}]
    res = optimize.minimize(garch_nll, x0, args=(y, dist), method="SLSQP", bounds=bounds, constraints=cons,
                            options={"maxiter": 500, "ftol": 1e-10})
    return res

y = 100 * lr                       # percent per day: keeps the optimiser well scaled
fits = {dist: garch_fit(y, dist) for dist in ["normal", "t"]}
names = ["mu", "omega", "alpha", "beta", "nu"]
out = {}
for dist, res in fits.items():
    se = np.sqrt(np.diag(np.linalg.inv(approx_hess(res.x, garch_nll, args=(y, dist)))))
    out[dist] = pd.Series({f"{nm}": f"{v:.4f} ({s:.4f})" for nm, v, s in zip(names, res.x, se)}
                          | {"log-likelihood": f"{-res.fun:.1f}", "converged": res.success})
print(pd.DataFrame(out).fillna("-").loc[names + ["log-likelihood", "converged"]].to_string())
for dist, res in fits.items():
    mu_, om, al, be = res.x[:4]
    print(f"{dist:6s} persistence alpha+beta = {al + be:.4f}, half-life of a shock = {np.log(0.5) / np.log(al + be):.0f} days, "
          f"long-run vol = {np.sqrt(252 * om / (1 - al - be)):.1f} % a year")
print("AIC normal", round(2 * 4 + 2 * fits["normal"].fun, 1), " AIC t", round(2 * 5 + 2 * fits["t"].fun, 1))
```

Normal innovations give $\hat\alpha = 0.102$, $\hat\beta = 0.888$ (standard errors 0.005); t innovations give $\hat\alpha = 0.095$, $\hat\beta = 0.902$ and $\hat\nu = 6.6 \pm 0.3$. The t adds 400 to the log-likelihood for one parameter (AIC 39,267 down to 38,469). Note that $\nu$ is now 6.6, not 3: once volatility moves, the innovations need much lighter tails. The unconditional law is a mixture of normals of different widths, like the energy distribution of a gas whose temperature wanders slowly. Persistence $\alpha+\beta$ is 0.990 (shock half-life 69 days) for the normal and 0.997 (209 days) for the t.

::: note A doubt about the long-run level
The implied long-run volatility is 17.7% a year for the normal model, near the sample's 16.2%, but 24.1% for the t model. With $\alpha+\beta = 0.997$ the denominator $1-\alpha-\beta$ is 0.0033 and the level is poorly determined. Use the conditional volatility, not the long-run level.
:::

```python hide
mu_g, om_g, al_g, be_g, nu_g = fits["t"].x
h_g = garch_var(y / 100 - mu_g / 100, om_g / 1e4, al_g, be_g)
vol_g = np.sqrt(252 * h_g) * 100
vol_e = np.sqrt(252 * h_ewma) * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(d.date, vol_g, color=C.blue, lw=1, label="GARCH(1,1), Student t innovations")
ax.plot(d.date, vol_e, color=C.orange, lw=1, label="EWMA, lambda = 0.94")
ax.set_yscale("log"); ax.set_yticks([5, 10, 20, 40, 80]); ax.set_yticklabels(["5", "10", "20", "40", "80"])
ax.set(xlabel="date", ylabel="conditional volatility (% per year, log scale)",
       title="Volatility clusters: calm for years, then 1987, 2008, 2020")
ax.legend(loc="upper left")
plt.show()
print("correlation of the two volatility paths:", round(np.corrcoef(vol_g, vol_e)[0, 1], 3))
```

The two paths correlate at 0.984 and both reach about 85% in October 1987 and March 2020. For daily use GARCH buys little over EWMA; it matters at horizons of weeks, because GARCH reverts to a mean and EWMA does not.

## Standardised residuals, tested again

A volatility model claims that $z_t = e_t/\sqrt{h_t}$ is an independent sequence from one distribution. Test that: is anything left in $z$ and $z^2$ (Ljung-Box, with 2 fewer degrees of freedom for $z^2$ for the fitted $\alpha$ and $\beta$), and does $z$ have the assumed law?

```python
def std_resid(res, dist):
    mu_, om, al, be = res.x[:4]
    e = (y - mu_) / 100
    h = garch_var(e, om / 1e4, al, be)
    return e / np.sqrt(h)

rows = []
for name, zr in [("raw returns", (lr - lr.mean()) / lr.std()), ("EWMA", zz), ("GARCH normal", std_resid(fits["normal"], "normal")),
                 ("GARCH t", std_resid(fits["t"], "t"))]:
    lb1 = acorr_ljungbox(zr ** 2, lags=[10], model_df=2 if "GARCH" in name else 0).lb_pvalue.iloc[0]
    lb0 = acorr_ljungbox(zr, lags=[10]).lb_pvalue.iloc[0]
    rows.append((name, zr.std(), stats.skew(zr), excess_kurtosis(zr), lb0, lb1))
print(pd.DataFrame(rows, columns=["series", "std", "skew", "excess kurt", "LB(10) p, z", "LB(10) p, z^2"]).round(3).to_string(index=False))
```

The clustering is gone: the Ljung-Box $p$ for $z^2$ is 0.29 (normal) and 0.10 (t), where it was zero for raw returns and EWMA. Excess kurtosis drops from 18.1 to 2.8 and 3.0. Two things remain. The $p$ for $z$ rounds to zero, so a constant mean leaves a tiny autocorrelation that $n = 15{,}940$ detects. And skewness is -0.55 and -0.57: bad days are more extreme than good days even after scaling.

```python
z_t = std_resid(fits["t"], "t")
nu_gt = fits["t"].x[4]
# Does z look like a Student t? Same parametric bootstrap, refitting location, scale and nu on every simulated sample.
a_z, null_z, par_z = t_ad_bootstrap(z_t, B=200, seed=5)
print(f"GARCH-t residuals: nu from the residuals alone = {par_z[2]:.2f} (from the joint fit {nu_gt:.2f}); "
      f"A2 = {a_z:.2f}, bootstrap 95% point = {np.quantile(null_z, .95):.2f}, p = {(1 + (null_z >= a_z).sum()) / (1 + len(null_z)):.3f}")
z_n = std_resid(fits["normal"], "normal")
print(f"GARCH-normal residuals vs normal: A2 = {normal_ad(z_n):.1f}; null 95% point {np.quantile(null_n, .95):.2f}; p-value below {1 / (1 + len(null_n)):.4f}")
```

The normal-GARCH residuals are rejected ($A^2 = 50.3$ against 0.75). So are the t-GARCH residuals: a t refitted on them gives $\nu = 6.75$ (6.59 in the joint fit) and $A^2 = 10.06$ against a bootstrap 95% point of 0.52, with none of 200 simulations above it. The likely culprit is the skewness of -0.57, which a symmetric t cannot reproduce; falling prices raise volatility more than rising prices lower it, and GJR or EGARCH models add that. The bootstrap holds the GARCH parameters fixed and ignores their estimation error, which matters little at $n=15{,}940$ when $A^2$ is twenty times its critical value.

In short: GARCH-t removes the clustering and most of the tail weight, is far better than the normal, and is still not the true law.

## A second market: Bitcoin by the hour

The same tools on a market that never closes: 52,577 hourly candles. Thirty-one hours are missing and I do not fill them; returns and blocks that span a gap are dropped.

```python
btc = load("btc_hourly")
grid = pd.date_range(btc.ts.min(), btc.ts.max(), freq="h")
px = btc.set_index("ts").close.reindex(grid)
lh = np.log(px).diff()                       # NaN for a return that spans a missing hour
print(f"{len(btc)} hourly candles from {btc.ts.min().date()} to {btc.ts.max().date()}; {len(grid) - len(btc)} hours missing, {int(lh.isna().sum())} returns lost")
xb = lh.dropna().values
print(f"annualised volatility {100 * xb.std() * np.sqrt(24 * 365):.0f} %, largest hourly move {100 * np.abs(xb).max():.1f} %")
rows = []
for h in [1, 24, 168]:
    a = lh.values[: len(lh) // h * h].reshape(-1, h)
    sums = a[~np.isnan(a).any(1)].sum(1)           # only blocks with no missing hour
    nu_b = fit_t(sums)[2][0]
    rows.append((h, len(sums), excess_kurtosis(sums), stats.skew(sums), nu_b))
print(pd.DataFrame(rows, columns=["hours h", "blocks", "excess kurt", "skew", "Student t nu"]).round(2).to_string(index=False))
by_hour = lh.dropna().groupby(lh.dropna().index.hour).std()
print(f"std of the hourly return by UTC hour: quietest {1e4 * by_hour.min():.0f} bp (hour {by_hour.idxmin()}), busiest {1e4 * by_hour.max():.0f} bp (hour {by_hour.idxmax()})")
for name, series in [("r", xb), ("r^2", xb ** 2)]:
    print(f"hourly {name:4s} Ljung-Box(24): p = {ljung_box(series, 24)[1]:.1e}")
```

Annualised volatility is 63%, four times the stock market's, and the largest hourly move is 20.1%. Hourly excess kurtosis is 54. The fitted $\nu$ is 2.2, the lowest value the search allows, so it is a boundary and not a measurement. Adding hours up works as for days: excess kurtosis is 27.7 for daily and 3.0 for weekly sums, with $\nu$ rising to 2.6 and 4.2. Volatility has a daily rhythm: 52 basis points at 05:00 UTC, 87 at 14:00 UTC. Hourly returns fail Ljung-Box over 24 lags far more strongly ($p = 6\times10^{-27}$) than daily stocks did, and their squares fail it completely.

## What dependence does to these tests

Every bootstrap above simulated independent samples. Real returns cluster, so a statistic computed on them has a smaller effective sample than $n$. Each simulation below uses 2,516 days, 1,000 replications and a 5% nominal level (standard error of a rejection rate: 0.7 points). In (a) the marginal is exactly normal and only the level has memory (Gaussian AR(1)). In (b) a GARCH(1,1) with normal innovations and the fitted parameters has no linear memory and normal conditional laws.

```python
rng = np.random.default_rng(7)
B, m = 1000, 2516
null_m = normal_null(m, 4000)
crit = np.quantile(null_m, .95)

# (a) Normal marginal exactly, but with memory in the level: Gaussian AR(1)
rows = []
for rho in [0.0, 0.3, 0.6]:
    eps = rng.standard_normal((B, m)) * np.sqrt(1 - rho ** 2)
    X = signal.lfilter([1.0], [1.0, -rho], eps, axis=1)
    rows.append((f"AR(1), rho = {rho}", np.mean(normal_ad(X) > crit)))

# (b) GARCH(1,1) with normal innovations, fitted values; no linear memory at all
mu_n, om_n, al_n, be_n = fits["normal"].x
def garch_sim(om, al, be, size, g, burn=300, innov=None):
    Bn, T = size
    h = np.full(Bn, om / (1 - al - be)); out = np.empty((Bn, T))
    for t in range(T + burn):
        e = np.sqrt(h) * (g.standard_normal(Bn) if innov is None else innov(Bn))
        h = om + al * e ** 2 + be * h
        if t >= burn:
            out[:, t - burn] = e
    return out
G = garch_sim(om_n / 1e4, al_n, be_n, (B, m), rng)
rows.append(("GARCH-normal: AD normal test", np.mean(normal_ad(G) > crit)))
jb = np.array([stats.jarque_bera(g).pvalue for g in G])
rows.append(("GARCH-normal: Jarque-Bera", np.mean(jb < 0.05)))
lbp = np.array([ljung_box(g, 10)[1] for g in G])
rows.append(("GARCH-normal: Ljung-Box(10) on returns", np.mean(lbp < 0.05)))
print(pd.DataFrame(rows, columns=["data generated as", "rejection rate at nominal 5%"]).round(3).to_string(index=False))
print("excess kurtosis of the simulated GARCH-normal series: median", round(np.median([excess_kurtosis(g) for g in G]), 2))
```

(a) With $\rho = 0$ the test rejects 5.6% of the time, as it should; with $\rho = 0.3$, 6.0%; with $\rho = 0.6$, 10.6%. The series is exactly normal, but memory makes the statistic fluctuate more than the iid null allows. (b) Conditionally normal GARCH data are declared non-normal in 99.9% of runs by Anderson-Darling and by Jarque-Bera, and Ljung-Box on returns, which have zero autocorrelation by construction, rejects 53% of the time.

Two lessons. Rejecting unconditional normality cannot tell fat-tailed innovations from moving volatility, so test the standardised residuals. And the simulated normal GARCH has median excess kurtosis 2.06 against 18.1 in the data: clustering alone does not make the tails, the innovations need fat tails as well.

```python
# (c) How uncertain is a kurtosis estimate? iid bootstrap against moving-block bootstrap, 2010-2019.
rng = np.random.default_rng(3)
def block_boot_kurt(x, block, B=1000):
    m = len(x); nb = int(np.ceil(m / block))
    starts = rng.integers(0, m - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :m]
    X = x[idx]
    return ((X - X.mean(1, keepdims=True)) ** 4).mean(1) / X.var(1) ** 2 - 3
k_iid = block_boot_kurt(sub, 1)
k_blk = block_boot_kurt(sub, 20)
print(f"2010-2019 excess kurtosis {excess_kurtosis(sub):.2f}; bootstrap 90% interval, iid: [{np.quantile(k_iid, .05):.1f}, {np.quantile(k_iid, .95):.1f}], "
      f"20-day blocks: [{np.quantile(k_blk, .05):.1f}, {np.quantile(k_blk, .95):.1f}]")
```

(c) A moving-block bootstrap resamples runs of 20 days so that clusters stay together. The 90% interval for the 2010 to 2019 excess kurtosis (4.54) widens from [3.1, 6.3] to [2.5, 6.8]. Dependence makes statistics noisier than the iid formula says, and iid bootstrap p-values too small. The normal tests here are far from borderline ($A^2$ is 50 to 350 times its critical value). The t tests are less extreme (4 to 20 times), and I would still call them rejections, but a fit at $p = 0.03$ should be re-tested with a block bootstrap.

## Exercises

The exercises are the chapter's tools: the AD statistic, EWMA, the GARCH likelihood, a parametric bootstrap test and Ljung-Box.

```python exercise=19.1
def anderson_darling(u):
    """A^2 for a 1-D array of PIT values in (0, 1)."""
    raise NotImplementedError
```

```python check=19.1
assert abs(anderson_darling(np.array([0.5])) - (2 * np.log(2) - 1)) < 1e-9, "one observation at 0.5 gives 2 ln 2 - 1"
g = np.random.default_rng(0)
u = g.uniform(size=7)
us = np.sort(u); ref = -7 - sum((2 * i - 1) * (np.log(us[i - 1]) + np.log(1 - us[7 - i])) for i in range(1, 8)) / 7
assert abs(anderson_darling(u) - ref) < 1e-9, "does not match the formula; sort first and pair u_(i) with u_(n+1-i)"
assert abs(anderson_darling(u[::-1]) - ref) < 1e-9, "the order of the input must not matter"
m = np.mean([anderson_darling(g.uniform(size=50)) for _ in range(3000)])
assert abs(m - 1) < 0.06, f"for a fully specified model the mean of A^2 is 1, you got {m:.3f}"
print("19.1 correct")
```

```python solution=19.1
def anderson_darling(u):
    u = np.sort(np.asarray(u, dtype=float))
    m = len(u)
    i = np.arange(1, m + 1)
    return -m - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1])))
```

**Exercise 19.2.** Write the EWMA variance $h_t = \lambda h_{t-1} + (1-\lambda)x_{t-1}^2$ with $h_0$ given. The value for day $t$ may only use returns up to day $t-1$.

```python exercise=19.2
def ewma_variance(x, lam, h0):
    """Array of h_0 ... h_{T-1}; h_t uses only x_0 ... x_{t-1}."""
    raise NotImplementedError
```

```python check=19.2
x = np.array([0.01, -0.02, 0.03, 0.0, -0.01])
h = ewma_variance(x, 0.9, 1e-4)
assert len(h) == 5 and abs(h[0] - 1e-4) < 1e-15, "h[0] must be h0"
assert abs(h[1] - (0.9 * 1e-4 + 0.1 * 0.01 ** 2)) < 1e-15, "h[1] = lam h0 + (1-lam) x0^2"
ref = [1e-4]
for t in range(1, 5):
    ref.append(0.9 * ref[-1] + 0.1 * x[t - 1] ** 2)
assert np.allclose(h, ref, rtol=1e-12), "recursion differs from the definition"
x2 = x.copy(); x2[-1] = 0.5
assert np.allclose(ewma_variance(x2, 0.9, 1e-4), h), "the last return must not change any of the h values (look-ahead)"
print("19.2 correct")
```

```python solution=19.2
def ewma_variance(x, lam, h0):
    x = np.asarray(x, dtype=float)
    h = np.empty(len(x)); h[0] = h0
    for t in range(1, len(x)):
        h[t] = lam * h[t - 1] + (1 - lam) * x[t - 1] ** 2
    return h
```

**Exercise 19.3.** Write the Gaussian GARCH(1,1) log-likelihood of a series $y$ with mean $\mu$, starting the recursion at $h_0 = $ the variance of $e = y-\mu$ (as in the chapter, with $e_{-1}^2$ replaced by $h_0$).

```python exercise=19.3
def garch_loglik(y, mu, omega, alpha, beta):
    """Sum over t of log N(e_t; 0, h_t) with h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}."""
    raise NotImplementedError
```

```python check=19.3
g = np.random.default_rng(1)
y = g.standard_normal(60) * 0.01 + 0.0003
mu, om, al, be = 0.0003, 2e-6, 0.08, 0.9
e = y - mu; h0 = e.var(); hh = h0; ll = 0.0; prev2 = h0
for t in range(60):
    hh = om + al * prev2 + be * hh
    ll += -0.5 * (np.log(2 * np.pi * hh) + e[t] ** 2 / hh)
    prev2 = e[t] ** 2
assert abs(garch_loglik(y, mu, om, al, be) - ll) < 1e-8, "log-likelihood differs from the loop; the first h uses h0 for both e_{-1}^2 and h_{-1}"
assert garch_loglik(y, mu, om, al, be) > garch_loglik(y, mu, om, 0.5, 0.45) - 50, "sanity"
print("19.3 correct")
```

```python solution=19.3
def garch_loglik(y, mu, omega, alpha, beta):
    e = np.asarray(y, dtype=float) - mu
    h0 = e.var()
    h = np.empty(len(e)); prev_h, prev_e2 = h0, h0
    for t in range(len(e)):
        h[t] = omega + alpha * prev_e2 + beta * prev_h
        prev_h, prev_e2 = h[t], e[t] ** 2
    return -0.5 * np.sum(np.log(2 * np.pi * h) + e ** 2 / h)
```

**Exercise 19.4.** Write a parametric bootstrap p-value for "this sample is normal" using the Anderson-Darling statistic with the mean and standard deviation refitted on each simulated sample. Return $(1 + \#\{A^2_b \ge A^2\})/(1+B)$.

```python exercise=19.4
def normal_ad_pvalue(x, B=499, seed=0):
    """Parametric-bootstrap p-value of the AD test of normality (mean and sd fitted, refitted for every simulated sample)."""
    raise NotImplementedError
```

```python check=19.4
g = np.random.default_rng(11)
p_norm = [normal_ad_pvalue(g.standard_normal(100) * 3 + 5, B=199, seed=i) for i in range(150)]
rate = np.mean(np.array(p_norm) < 0.05)
assert 0.005 <= rate <= 0.12, f"on truly normal samples about 5% of p-values should be below 0.05, you got {rate:.3f}"
assert abs(np.mean(p_norm) - 0.5) < 0.08, f"p-values under the null should average 0.5, you got {np.mean(p_norm):.2f}"
p_t = normal_ad_pvalue(g.standard_t(3, size=500), B=199, seed=0)
assert p_t < 0.02, f"a t(3) sample of 500 must be rejected, p = {p_t:.3f}"
assert normal_ad_pvalue(np.arange(1.0, 30.0), B=99) >= 0.01
print("19.4 correct")
```

```python solution=19.4
def normal_ad_pvalue(x, B=499, seed=0):
    x = np.asarray(x, dtype=float)
    def a2(X):
        z = (X - X.mean(-1, keepdims=True)) / X.std(-1, keepdims=True)
        u = np.clip(np.sort(stats.norm.cdf(z), axis=-1), 1e-15, 1 - 1e-15)
        m = X.shape[-1]; i = np.arange(1, m + 1)
        return -m - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[..., ::-1])), axis=-1)
    obs = a2(x)
    sims = a2(np.random.default_rng(seed).standard_normal((B, len(x))))
    return (1 + np.sum(sims >= obs)) / (1 + B)
```

**Exercise 19.5.** Write the Ljung-Box statistic $Q = n(n+2)\sum_{k=1}^{h}\hat\rho_k^2/(n-k)$ and its p-value. Use $\chi^2_{h}$ unless `model_df` fitted parameters have been used, in which case use $h$ minus `model_df` degrees of freedom.

```python exercise=19.5
def ljung_box_q(x, h, model_df=0):
    """Return (Q, p-value) for lags 1..h."""
    raise NotImplementedError
```

```python check=19.5
from statsmodels.stats.diagnostic import acorr_ljungbox as _lb
g = np.random.default_rng(2)
x = g.standard_normal(300); x[1:] += 0.3 * x[:-1]
Q, p = ljung_box_q(x, 8)
ref = _lb(x, lags=[8])
assert abs(Q - ref.lb_stat.iloc[0]) < 1e-8, f"Q = {Q:.4f}, expected {ref.lb_stat.iloc[0]:.4f}"
assert abs(p - ref.lb_pvalue.iloc[0]) < 1e-8, "p-value differs"
Q2, p2 = ljung_box_q(x, 8, model_df=2)
assert abs(Q2 - Q) < 1e-10 and abs(p2 - stats.chi2.sf(Q, 6)) < 1e-8, "with model_df=2 the degrees of freedom are 6"
print("19.5 correct")
```

```python solution=19.5
def ljung_box_q(x, h, model_df=0):
    x = np.asarray(x, dtype=float) - np.mean(x)
    m = len(x)
    c0 = np.sum(x * x)
    rho = np.array([np.sum(x[k:] * x[:-k]) / c0 for k in range(1, h + 1)])
    Q = m * (m + 2) * np.sum(rho ** 2 / (m - np.arange(1, h + 1)))
    return Q, stats.chi2.sf(Q, h - model_df)
```

## What a company would ask

**1. "Our VaR assumes normal returns. Is that a problem?"** Deliver one page: a QQ plot of the firm's own returns, observed against expected days beyond 3, 4 and 5 standard deviations, a test whose null respects the fitted parameters, and a sentence on dependence. Propose t or volatility-filtered returns and promise the out-of-sample exam of the next chapter.

**2. "Which volatility should size our positions: a 20-day standard deviation, EWMA or GARCH?"** Compare forecasts of tomorrow's squared return using only past data, on a period not used to choose $\lambda$ or fit GARCH. Here EWMA and GARCH correlate at 0.98, so the practical gap is small; GARCH should do better at horizons of weeks; this chapter does not test that.

**3. "Does the GARCH model pass its tests?"** Report that the clustering is gone, the residuals are not normal, and a symmetric t is rejected because of leftover asymmetry. Show the size of the misfit, not only the p-value.

## Interview

**You fit a Student t to returns and run `kstest` with the fitted parameters. What is wrong?**

::: details Answer
The KS null is for a model fixed before seeing the data. Fitted parameters pull the model toward the data, the statistic comes out smaller, and the standard p-values are too large. For a location-scale family such as the normal the null is the same for every true mean and sd, so one simulation gives correct critical values. For the t it depends on $\nu$, so simulate from the fit, refit every time and recompute. Here the right 5% point of $A^2$ was 0.75, against 2.47 for fixed parameters.
:::

**Returns pass Ljung-Box but squared returns fail badly. What does that mean?**

::: details Answer
Direction is almost unpredictable (first-lag autocorrelation 0.016 here), so there is no simple strategy. Size is predictable (0.21 at lag 1, decaying over months), so a risk manager needs a conditional volatility model such as EWMA or GARCH. Also, Ljung-Box on returns is itself unreliable under clustering: it rejected 53% of the time on simulated returns without autocorrelation.
:::

**Monthly returns are sums of 21 daily ones. Why does the CLT not make them normal?**

::: details Answer
The CLT needs independent summands with finite variance. Daily tails have $\nu \approx 3$ and, more importantly, the sizes are dependent. Shuffling the days makes the 21-day excess kurtosis 0.82, as theory says; in the real order it is 4.25. With 759 monthly points a test sees the difference.
:::

## Take it further

Add asymmetry: fit a GJR-GARCH by hand, $h_t = \omega + (\alpha + \gamma\,\mathbb{1}[e_{t-1}<0])e_{t-1}^2 + \beta h_{t-1}$, with the same filter trick, and repeat the residual tests. Does the skewness of $z$ move from -0.57 toward zero, and does the t bootstrap stop rejecting? Try it on daily Bitcoin as well.

References:

- Rama Cont, "Empirical properties of asset returns: stylized facts and statistical issues", Quantitative Finance 1 (2001), 223-236.
- Tim Bollerslev, "Generalized autoregressive conditional heteroskedasticity", Journal of Econometrics 31 (1986), 307-327.
- Alexander McNeil, Rudiger Frey and Paul Embrechts, Quantitative Risk Management, Princeton University Press (2nd edition, 2015).
