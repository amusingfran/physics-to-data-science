---
id: "17"
title: Extreme rain and insurance
part: satellite
weeks: "18"
hours: 22
data: [rain_daily]
summary: Fit a generalised extreme value and a Pareto tail to 86 years of daily rain, test whether the tails hold with a parametric bootstrap, give return levels with honest error bars, and price a rain-trigger insurance policy knowing that the data smooth the very storms you insure.
---

## The problem

A cement company in Monterrey wants a policy that pays USD 1 million if daily rain reaches a trigger. The payment depends on the recorded rainfall index, so the insurer can pay without sending a loss adjuster to assess damage. This is **parametric insurance**, introduced in [Chapter 15](15-reservoir-from-space.html). Which rainfall record should define the trigger, and how much should the insurer charge?

By the end, you can:

- Build a sample of annual maxima and a sample of storm peaks.
- Estimate a rainfall level for a specified annual exceedance probability.
- Check tail fit by simulation and assess sensitivity to the threshold and the period of record.
- Price the trigger and explain how the price depends on what measures the rain.

Bring the survival function and maximum likelihood from [Chapter 02](02-probability-by-simulation.html), simulation with refitting from [Chapter 04](04-goodness-of-fit-1.html), and the weather-data context from [Chapter 16](16-solar-and-weather.html).

## The data

Each row gives total precipitation in millimetres for a city and day. The source is ERA5, a **reanalysis** that reconstructs past weather by combining observations with a weather model. The value represents a grid area near the city. Local storms can be more intense than the grid value suggests.

Load the daily table and extract the calendar year with `r.date.dt.year`. Group by city and year and take the largest observed daily value. `unstack(0)` moves the city labels into columns, leaving one row per year in `am`.

```python
import numpy as np, pandas as pd
from scipy import stats, optimize
from coursekit import load, path, sql, C, style
plt = style()

r = load("rain_daily")
r["year"] = r.date.dt.year
print(r.shape, r.date.min().date(), "to", r.date.max().date(), "| cities:", r.city.unique().tolist())
print("missing rain:", r[r.precipitation_sum.isna()][["date", "city"]].assign(date=lambda d: d.date.dt.date).to_dict("records")[:4])
print("days per city:", r.groupby("city").size().unique().tolist(), "| years:", r.year.nunique())
am = r.groupby(["city", "year"]).precipitation_sum.max().unstack(0)
g = r.groupby("city").precipitation_sum
print(pd.DataFrame({"wet days %": 100 * g.apply(lambda s: (s >= 1).mean()), "annual mean mm": r.groupby("city").precipitation_sum.sum() / 86,
                    "median annual max": am.median(), "largest day": g.max()}).round(1).to_string())
print(r.loc[g.idxmax(), ["city", "date", "precipitation_sum"]].assign(date=lambda d: d.date.dt.date).to_string(index=False))
```

Try two years by hand. If the first has recorded daily amounts of 0, 10 and 40 mm and the second has 5, 25 and 30 mm, the annual maxima are 40 and 30 mm. If a day is missing, the maximum of the observed days is a lower bound on the true maximum for that year.

The output covers 1940–2025. All four cities are missing 1 January 1940. The code skips that day in the maximum and uses all recorded rows in the wet-day denominator. A **wet day** here has at least 1 mm of rain.

| City | Wet days (%) | Mean annual rain (mm) | Median annual maximum (mm) | Largest recorded day (mm) | Date |
|---|---:|---:|---:|---:|---|
| Acapulco | 41.3 | 1603.7 | 106.6 | 306.2 | 1974-06-27 |
| Mexico City | 38.3 | 932.6 | 29.0 | 61.1 | 1976-10-08 |
| Monterrey | 22.6 | 586.9 | 51.2 | 185.3 | 1943-09-24 |
| Villahermosa | 50.9 | 1678.2 | 52.5 | 316.3 | 1973-08-21 |

Monterrey is the driest city in this table. Its record day was early in the series. You will check later whether the early record changes the answer.

## Block maxima and the GEV

### How high must the trigger be for a given annual probability?

A **block maximum** is the largest observation in a fixed span, here one calendar year. The **return level** $z_T$ is the amount with annual exceedance probability $1/T$, and $T$ is its **return period** in years. A 10-year level has a 10% chance of being exceeded in any one year under a stable model. Even with independent years, the chance of two successive exceedances is $0.1\times0.1=0.01$.

With maxima of 30, 40, 60 and 90 mm, only one exceeds 60 mm, so the observed exceedance fraction there is $1/4$. To estimate smaller probabilities than the record resolves directly, fit a distribution and solve $F(z_T)=1-1/T$, where the **cumulative distribution function** (CDF) $F(z)$ is the probability that the annual maximum is at most $z$. Its complement $1-F(z)$ is the survival function.

You want to estimate a level that even the wettest year in your record might never have reached. As you take maxima over longer blocks, their distribution can approach a stable shape after shifting and scaling. A nondegenerate limit means the spread survives that transformation instead of collapsing to one point.

The **generalised extreme value** family (GEV) describes possible nondegenerate limits of suitably rescaled maxima under tail conditions and independence or suitable weak dependence. Its use for a finite annual block is an approximation. The fitted model here treats the annual maxima as independent draws from a common distribution.

$$F(z)=\exp\left\{-\left[1+\xi\frac{z-\mu}{\sigma}\right]^{-1/\xi}\right\}.$$

Here $z$ is daily rainfall in mm, $\mu$ is a location in mm, $\sigma>0$ sets the scale in mm, and $\xi$ is the dimensionless shape. The **support**, the range where the model can assign density, requires $1+\xi(z-\mu)/\sigma>0$ when $\xi\ne0$.

| Shape | Upper tail |
|---|---|
| $\xi>0$ | Heavy tail, with no upper limit and polynomial decay |
| $\xi=0$ | Gumbel limit, with exponential decay in the upper tail |
| $\xi<0$ | Finite upper endpoint $\mu-\sigma/\xi$ |

Solving for the return level gives
$$z_T=\mu+\frac{\sigma}{\xi}\left[(-\ln(1-1/T))^{-\xi}-1\right].$$
At $\xi=0$, the limit is $\mu-\sigma\ln[-\ln(1-1/T)]$. For a Gumbel model with $\mu=40$ mm, $\sigma=10$ mm and $T=10$ years, this is $40-10\ln[-\ln(0.9)]\approx62.5$ mm.

Fit the Monterrey annual maxima by maximum likelihood, choosing parameters that give the observed sample the highest joint density. `fit` returns SciPy's shape `c`, then location and scale. In `genextreme`, $c=-\xi$. Read the sign after converting it.

```python
x = am["Monterrey"].to_numpy()                     # 86 annual maxima, mm
n = len(x)
c, loc, scale = stats.genextreme.fit(x)
xi = -c
print(f"scipy: c = {c:.3f}, loc = {loc:.2f}, scale = {scale:.2f}  ->  shape xi = -c = {xi:.3f}")
```

The fitted shape is $\xi=0.286$, which suggests a heavy tail.

::: details Going deeper
Check the sign with a direct negative log-likelihood and a simulation. The negative log-likelihood adds the negative log densities, so minimizing it is equivalent to maximizing likelihood. The optimizer assigns infinite cost to parameter values that put data outside the support. `nnlf` evaluates SciPy’s negative log-likelihood at its fit.

```python
def nll(p, x):                                      # GEV negative log likelihood in the usual xi convention
    xi_, mu, sg = p
    if sg <= 0: return np.inf
    z = (x - mu) / sg
    if abs(xi_) < 1e-8:
        return np.sum(np.log(sg) + z + np.exp(-z))
    t = 1 + xi_ * z
    if np.any(t <= 0): return np.inf
    return np.sum(np.log(sg) + (1 + 1 / xi_) * np.log(t) + t ** (-1 / xi_))

opt = optimize.minimize(nll, [0.1, np.median(x), x.std()], args=(x,), method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
print("own ML:", opt.x.round(3), "| nll", round(opt.fun, 4), "| scipy nnlf at its fit", round(stats.genextreme.nnlf((c, loc, scale), x), 4))
sim = stats.genextreme.rvs(-0.3, loc=50, scale=15, size=5000, random_state=1)
print("simulated with xi = +0.3 (c = -0.3): scipy refit gives c =", round(stats.genextreme.fit(sim)[0], 3), "| the maximum is", round(sim.max()), "mm against", round(sim.mean() + 6 * sim.std()), "for a normal six sigma")
```

The two implementations give the same negative log-likelihood to four decimal places. For a simulated $\xi=0.3$, SciPy gives $c=-0.279$.

| Upper-tail illustration | Rainfall (mm) |
|---|---:|
| Largest of 5,000 simulated GEV draws | 743 |
| Simulation mean plus six simulation standard deviations | 262 |

The six-standard-deviation value is a Gaussian-style benchmark built from the simulation, with no role as a physical upper bound.
:::

How much could the fitted shape move with another record? In a **parametric bootstrap**, you simulate a fresh sample from the fitted model and refit it, as in [Chapter 04](04-goodness-of-fit-1.html). Repeat at the original record length for each city. The central 68% span divided by two gives a robust estimate of the spread of fitted shapes. `isf` inverts the survival function to find an amount for a given upper-tail probability.

```python
def gev_fit(v):
    cc, l, s = stats.genextreme.fit(v)
    return -cc, l, s                                 # xi, mu, sigma

rng = np.random.default_rng(17)
rows = {}
for city in am:
    v = am[city].dropna().to_numpy()
    xi_, mu_, sg_ = gev_fit(v)
    bx = np.array([gev_fit(stats.genextreme.rvs(-xi_, mu_, sg_, size=len(v), random_state=rng))[0] for _ in range(100)])
    rows[city] = dict(xi=xi_, se_xi=(np.quantile(bx, .84) - np.quantile(bx, .16)) / 2, mu=mu_, sigma=sg_, rl100=stats.genextreme.isf(.01, -xi_, mu_, sg_), largest=v.max())
print(pd.DataFrame(rows).T.round(2).to_string())
```

Read `se_xi` as typical sampling variation under the fitted model. The spreads are around 0.1. Twice that is a rough uncertainty scale of 0.2, with no guarantee of 95% coverage. Extreme refits can be hidden by a central spread.

| City | Fitted shape | 100-year level (mm) | Largest observed day (mm) |
|---|---:|---:|---:|
| Acapulco | 0.07 | 353 | 306 |
| Mexico City | 0.13 | 69 | 61 |
| Monterrey | 0.29 | 216 | 185 |
| Villahermosa | 0.62 | 479 | 316 |

Acapulco's shape is close to the Gumbel case on this uncertainty scale. Villahermosa's extrapolation is large relative to its record and needs more evidence before you use it to price a policy.

**Quick check.** SciPy reports a positive `c` for a GEV. Does its upper tail have an endpoint?

::: details Answer
Yes. A positive `c` gives negative $\xi$, so the upper endpoint is $\mu-\sigma/\xi$.
:::

## Above a threshold: the Pareto tail

### How can you keep several large storms from one year?

Use **peaks over threshold**, which keeps one peak per storm above a high cutoff. **Declustering** groups nearby exceedances into events. Here a storm is a run of consecutive days strictly above the cutoff. The resulting peaks are treated as approximately independent. A longer storm interrupted by a day below the cutoff could still be split, and missing days break runs in this analysis.

Take daily values $0,31,40,0,35$ mm and cutoff $u=30$ mm. The run with 31 and 40 mm contributes just 40 mm. The isolated 35 mm contributes the second peak. Subtract $u$ before fitting, giving excesses of 10 and 5 mm.

The **generalised Pareto distribution** (GPD) approximates the high-threshold excess distribution. If $x$ is a storm peak, $y=x-u>0$ is its excess. Its survival function is
$$P(Y>y)=(1+\xi y/\tilde\sigma)^{-1/\xi},$$
where $\tilde\sigma>0$ is the threshold-specific scale in mm. The support requires $1+\xi y/\tilde\sigma>0$. The zero-shape limit is $\exp(-y/\tilde\sigma)$. Under a common limiting extreme-value model the GPD and GEV share a shape, but separate estimates can differ.

Let $\lambda$ be the observed number of storm peaks above $u$ per year. For independent Poisson arrivals at a stable rate, the expected annual count above a higher level $z$ is $m(z)=\lambda P(Y>z-u)$. The probability of at least one is $1-e^{-m(z)}$, from the zero-event Poisson probability. For rare events this is close to $m(z)$. For example an annual rate of 0.1 gives probability $1-e^{-0.1}\approx0.095$.

The code sets $m(z)=1/T$, giving the rare-event approximation
$$z_T\approx u+\frac{\tilde\sigma}{\xi}\left[(\lambda T)^\xi-1\right].$$
At $\xi=0$ this becomes $u+\tilde\sigma\ln(\lambda T)$. To use the exact annual probability under the Poisson model, set $m(z)=-\ln(1-1/T)$ instead. These formulas target levels in the fitted tail.

Scan consecutive true entries in `above` and keep each run's maximum. Fit `genpareto` to the excess array, with `floc=0` fixing the start at zero. Here SciPy's `c` equals $\xi$. Repeat across thresholds and resample the observed excesses with replacement to estimate the spread of fitted shapes.

```python
def peaks(v, u):
    """Maximum of each run of consecutive days above u (one storm = one peak)."""
    v = np.nan_to_num(v, nan=0.0)
    above = v > u
    out, i = [], 0
    while i < len(v):
        if above[i]:
            j = i
            while j + 1 < len(v) and above[j + 1]:
                j += 1
            out.append(v[i:j + 1].max()); i = j + 1
        else:
            i += 1
    return np.array(out)

mon = r[r.city == "Monterrey"].precipitation_sum.to_numpy()
yrs = 86
def gpd_fit(exc):
    cc, _, s = stats.genpareto.fit(exc, floc=0)
    return cc, s                                      # for GPD scipy's c IS xi
def gpd_rl(u, xi_, sg, lam, T):
    return u + sg / xi_ * ((lam * T) ** xi_ - 1)

ths = [15, 20, 25, 30, 35, 40, 50, 60]
rows = []
for u in ths:
    pk = peaks(mon, u); exc = pk - u; xi_, sg = gpd_fit(exc); lam = len(pk) / yrs
    bs = [gpd_fit(rng.choice(exc, len(exc)))[0] for _ in range(150)]
    rows.append(dict(u=u, peaks=len(pk), xi=xi_, se=np.std(bs), rl100=gpd_rl(u, xi_, sg, lam, 100)))
tabu = pd.DataFrame(rows).set_index("u")
print(tabu.round(2).to_string())
```

In the table, `peaks` counts retained storms, `se` is the resampling standard deviation of shape, and `rl100` is the extrapolated level. From 25 to 50 mm the fitted shape stays near 0.2. Across that range, the 100-year level stays between 189 and 192 mm.

At a cutoff of 15 mm the level is about 264 mm. This sensitivity is a reason to move the cutoff higher. At the high end, few storms remain and shape becomes much less precise.

Plot the shape and return level against the cutoff. The error bars show about two resampling standard errors each side, using 1.96 as a normal approximation.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].errorbar(tabu.index, tabu.xi, 1.96 * tabu.se, fmt="o", color=C.blue, capsize=3, label="GPD shape, 95% interval")
ax[0].axhline(xi, color=C.orange, label="GEV shape on annual maxima")
ax[0].set_xlabel("threshold u (mm per day)"); ax[0].set_ylabel("shape xi")
ax[0].set_title("Shape near 0.2 from 25 mm up, then wide intervals"); ax[0].legend()
ax[1].plot(tabu.index, tabu.rl100, "o-", color=C.blue, label="GPD, declustered peaks")
ax[1].axhline(stats.genextreme.isf(.01, c, loc, scale), color=C.orange, label="GEV on annual maxima")
ax[1].axhline(x.max(), color=C.muted, ls="--", label="largest day in 86 years")
ax[1].set_xlabel("threshold u (mm per day)"); ax[1].set_ylabel("100-year daily rain (mm)")
ax[1].set_title("100-year level steadies near 190 mm above 25 mm"); ax[1].legend()
plt.show()
```

Choose 30 mm within the stable region. It retains 167 peaks, about 1.94 storms per year. The shape estimates from the two methods differ, but the difference is modest relative to their estimated spread.

**Quick check.** Your first storm peak was 40 mm and the cutoff was 30 mm. Which number goes into the GPD fit and which determines the event count?

::: details Answer
The input to the fit is 10 mm. The original peak crosses 30 mm, so the storm adds one to the count.
:::

## Check the fit and the extrapolation

### Would a record from the fitted tail look like this?

Use the probability integral transform from [Chapter 02](02-probability-by-simulation.html), applying the model CDF to observations. If the continuous model is correct and fixed in advance, the resulting probabilities are uniform. The **Kolmogorov–Smirnov** distance (KS) is the largest gap between the sample and model cumulative fractions. **Anderson–Darling** ($A^2$) emphasizes tail gaps, as in [Chapter 05](05-goodness-of-fit-2.html).

::: details Going deeper
Sort the $n$ observations as $x_{(1)},\ldots,x_{(n)}$. With model CDF $F$, pair the lower rank $i$ with the upper rank $n+1-i$:
$$A^2=-n-\frac{1}{n}\sum_{i=1}^n(2i-1)\left[\ln F(x_{(i)})+\ln(1-F(x_{(n+1-i)}))\right].$$
For sorted model probabilities $0.25,0.50,0.75$, the pairs inside the logs are $(0.25,0.25)$, $(0.50,0.50)$ and $(0.75,0.75)$. The rank weights are 1, 3 and 5. In NumPy, `p[::-1]` reverses the array to form the upper-rank terms.
:::

Fitting parameters to the observations helps the fitted distribution follow those observations. Use the same opportunity to fit in the reference experiment. Simulate records from the fitted model, refit each one, then score against its own fit. This gives an approximate **null distribution**, the distribution of the score under the fitted model and the same fitting procedure.

Count scores at least as large as the observed one. If three simulated scores are $0.1,0.3,0.4$ and the observed score is $0.3$, adding the observed score to numerator and denominator gives $(2+1)/(3+1)=0.75$. In general, divide one plus the number of simulated scores at least as large by one plus the number of simulations.

Define both scores using sorted model probabilities. In `ks_stat`, the empirical cumulative fraction jumps from $(i-1)/n$ to $i/n$ at rank $i$, so check the distance on both sides of that jump.

```python
def ad_stat(v, cdf):
    p = np.sort(cdf(np.sort(v))); m = len(v); i = np.arange(1, m + 1)
    return -m - np.mean((2 * i - 1) * (np.log(p) + np.log(1 - p[::-1])))
def ks_stat(v, cdf):
    p = np.sort(cdf(np.sort(v))); m = len(v); i = np.arange(1, m + 1)
    return max((i / m - p).max(), (p - (i - 1) / m).max())
```

These definitions produce no printed output. `ad_stat` combines the log terms described above. `ks_stat` checks the cumulative gaps just below and just above each observed value. Use both functions on the observations and on each simulated record.

```python
def gev_gof(v, B, seed):
    rg = np.random.default_rng(seed)
    xi_, mu_, sg_ = gev_fit(v)
    obs = (ad_stat(v, lambda t: stats.genextreme.cdf(t, -xi_, mu_, sg_)), ks_stat(v, lambda t: stats.genextreme.cdf(t, -xi_, mu_, sg_)))
    sa, sk, rl, ex = [], [], [], []
    for _ in range(B):
        s = stats.genextreme.rvs(-xi_, mu_, sg_, size=len(v), random_state=rg)
        x2, m2, g2 = gev_fit(s)
        cdf = lambda t: stats.genextreme.cdf(t, -x2, m2, g2)
        sa.append(ad_stat(s, cdf)); sk.append(ks_stat(s, cdf))
        rl.append(stats.genextreme.isf(1 / np.array([10, 50, 100, 200]), -x2, m2, g2))
    return dict(fit=(xi_, mu_, sg_), obs=obs, ad=np.array(sa), ks=np.array(sk), rl=np.array(rl), n=len(v))

res = {"Monterrey": gev_gof(x, 400, 1)}
for city in ["Acapulco", "Villahermosa", "Mexico City"]:
    res[city] = gev_gof(am[city].dropna().to_numpy(), 150, 2)
tab = pd.DataFrame({c_: dict(A2=g["obs"][0], p_boot_AD=(1 + (g["ad"] >= g["obs"][0]).sum()) / (1 + len(g["ad"])),
                             KS=g["obs"][1], p_boot_KS=(1 + (g["ks"] >= g["obs"][1]).sum()) / (1 + len(g["ks"]))) for c_, g in res.items()}).T
print(tab.round(3).to_string())
```

The table gives one observed score and bootstrap p-value for each test and city. The simulations also save their return levels for the uncertainty calculation below. For Monterrey, compare the fitted-model bootstrap with the fixed-parameter KS reference and with SciPy’s own refit procedure.

```python
g = res["Monterrey"]
naive_p = stats.kstwo.sf(g["ks"], n)
print(f"Monterrey: naive KS p for the observed D = {stats.kstwo.sf(g['obs'][1], n):.3f}, bootstrap p = {tab.loc['Monterrey', 'p_boot_KS']:.3f}")
print(f"under the fitted model, naive KS p-values fall below 0.05 in {100 * (naive_p < .05).mean():.1f} % of {len(naive_p)} simulated samples, and below 0.5 in {100 * (naive_p < .5).mean():.0f} %")
print("critical KS (95%): naive", round(stats.kstwo.isf(.05, n), 3), "| bootstrap", round(np.quantile(g["ks"], .95), 3))
sg_chk = stats.goodness_of_fit(stats.genextreme, x, known_params=None, statistic="ad", n_mc_samples=150, rng=np.random.default_rng(3))
print(f"scipy.stats.goodness_of_fit (150 refits): A2 = {sg_chk.statistic:.3f}, p = {sg_chk.pvalue:.2f}")
```

| Monterrey diagnostic | Fixed-parameter KS reference | Bootstrap with refits |
|---|---:|---:|
| Observed KS p-value | 0.910 | 0.519 |
| KS cutoff for an upper 5% test | 0.144 | 0.088 |

In 400 repetitions the fixed-parameter KS p-value falls below 0.05 only 1.5% of the time. It falls below 0.5 only 6% of the time. Using the table here makes it harder to reject a poor fit.

Monterrey's observed Anderson–Darling score is 0.267 with bootstrap p-value 0.546. The p-value is the estimated probability of seeing a score at least as large under the null experiment. The SciPy repetition gives p-value 0.60 with 150 refits. Different simulation draws can change the estimate.

For the other cities, both tests give p-values above 0.05. Villahermosa and Mexico City have the smallest KS p-values, 0.119 and 0.073. These are individual diagnostics across eight tests with no multiplicity adjustment. Compatibility with observed maxima leaves open substantial uncertainty about unobserved extremes.

A **QQ plot** pairs model quantiles with observed values of corresponding rank. Plot those pairs and an envelope from fixed-model simulations for each rank. Then plot estimated return levels against the return period, with intervals from fits to simulated samples.

```python hide
xi_, mu_, sg_ = g["fit"]
xs = np.sort(x); pp = (np.arange(1, n + 1) - .5) / n
model_q = stats.genextreme.ppf(pp, -xi_, mu_, sg_)
rg = np.random.default_rng(4)
simq = np.sort(stats.genextreme.rvs(-xi_, mu_, sg_, size=(1000, n), random_state=rg), axis=1)
env = np.quantile(simq, [.05, .95], axis=0)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
ax[0].fill_between(model_q, env[0], env[1], color=C.blue, alpha=.2, label="90% of samples from the fit")
ax[0].plot(model_q, xs, "o", color=C.orange, ms=4, label="annual maxima")
ax[0].plot([0, 260], [0, 260], color=C.muted, lw=1)
ax[0].set_xlabel("GEV quantile (mm)"); ax[0].set_ylabel("observed quantile (mm)"); ax[0].set_title("QQ plot: the top point is the fit's worry"); ax[0].legend(loc="upper left")
Tg = np.geomspace(1.5, 500, 60)
rls = g["rl"]
T4 = np.array([10, 50, 100, 200])
ax[1].plot(Tg, stats.genextreme.isf(1 / Tg, -xi_, mu_, sg_), color=C.blue, label="GEV fit")
lo, hi = np.quantile(g["rl"], [.05, .95], axis=0)
ax[1].fill_between(T4, lo, hi, color=C.blue, alpha=.2, label="90% bootstrap interval")
ax[1].plot((n + 1) / np.arange(n, 0, -1), xs, "o", color=C.orange, ms=4, label="observed (Weibull plotting position)")
ax[1].set_xscale("log"); ax[1].set_xlabel("return period (years)"); ax[1].set_ylabel("daily rain (mm)")
ax[1].set_title("Return level plot, Monterrey"); ax[1].legend(loc="upper left")
plt.show()
```

In the QQ plot, the values track the diagonal up to about 100 mm. The largest observed value is about 185 mm, below the model quantile of about 257 mm for that rank, but inside the simulated envelope. This envelope describes variation at individual ranks. The return-level panel describes estimation uncertainty instead.

Now repeat the Anderson–Darling refit check for the threshold excesses. In the code, the `lambda` expressions make short functions that evaluate a CDF at the parameters of the current fit.

```python
u0 = 30
pk = peaks(mon, u0); exc = pk - u0; xg, sgg = gpd_fit(exc); lam = len(pk) / yrs
cdf_g = lambda t, a, b: stats.genpareto.cdf(t, a, scale=b)
obs_ad = ad_stat(exc, lambda t: cdf_g(t, xg, sgg))
rg = np.random.default_rng(5); sa = []
for _ in range(300):
    s = stats.genpareto.rvs(xg, scale=sgg, size=len(exc), random_state=rg); a2_, b2_ = gpd_fit(s)
    sa.append(ad_stat(s, lambda t: cdf_g(t, a2_, b2_)))
print(f"{len(pk)} storms above {u0} mm ({lam:.2f} per year); GPD xi = {xg:.3f}, sigma = {sgg:.1f} mm; A2 = {obs_ad:.3f}, bootstrap p = {(1 + (np.array(sa) >= obs_ad).sum()) / 301:.2f}")
```

The GPD bootstrap p-value is 0.94. The observed score is small compared with most refitted simulations. A high p-value is compatible with the fitted model. It leaves uncertainty about assumed storm independence and the probabilities far beyond the data.

**Quick check.** Why estimate a new shape in each simulated record?

::: details Answer
The observed score was computed after adjusting the shape to those observations. Repeating that adjustment makes the simulated scores comparable.
:::

### How far beyond the record can you quote a level?

Read down the next table to compare more and less extreme targets. The 5th and 95th percentiles of the refitted levels form a central 90% bootstrap interval under the GEV procedure. The GPD column is a second set of point estimates, and the separate city table gives medians of the refitted GEV levels.

```python
Ts = np.array([10, 50, 100, 200])
lv = stats.genextreme.isf(1 / Ts, -xi_, mu_, sg_)
lo, hi = np.quantile(res["Monterrey"]["rl"], [.05, .95], axis=0)
out = pd.DataFrame({"GEV level (mm)": lv, "5%": lo, "95%": hi, "GPD level (mm)": [gpd_rl(u0, xg, sgg, lam, T) for T in Ts]}, index=pd.Index(Ts, name="return period (years)"))
print(out.round(0).astype(int).to_string())
print("largest observed day:", round(x.max(), 1), "mm in", int(am.index[np.argmax(x)]), "| return period of that day under the GEV fit:", round(1 / stats.genextreme.sf(x.max(), -xi_, mu_, sg_)), "years")
c100 = pd.DataFrame({k: dict(level=np.quantile(v["rl"][:, 2], .5), lo=np.quantile(v["rl"][:, 2], .05), hi=np.quantile(v["rl"][:, 2], .95)) for k, v in res.items()}).T
print("100-year level, bootstrap median and 90% interval:\n", c100.round(0).astype(int).to_string())
```

| Return period (years) | GEV level (mm) | GEV bootstrap interval (mm) | GPD level (mm) |
|---:|---:|---:|---:|
| 10 | 100 | 85–118 | 100 |
| 50 | 173 | 128–240 | 159 |
| 100 | 216 | 149–330 | 191 |
| 200 | 269 | 170–451 | 228 |

The GPD estimates fall within the displayed GEV intervals. As you go farther out, different fitted shapes translate into much larger spreads in rainfall. These intervals condition on the fitted model and omit uncertainty about the weather reconstruction.

The record day of 185.3 mm corresponds to about a 62-year return period under the fitted GEV. That comparison comes from evaluating its survival probability and taking the reciprocal.

| City | 100-year bootstrap median (mm) | Central 90% interval (mm) |
|---|---:|---:|
| Acapulco | 355 | 275–94,275,912 |
| Mexico City | 69 | 56–87 |
| Monterrey | 218 | 149–330 |
| Villahermosa | 498 | 271–1091 |

Treat the Acapulco interval as a diagnostic failure. Some Acapulco refits produced enormous shape estimates. With one default fit per sample, we cannot separate optimisation failures from sampling variation. Before using this interval or its fit tests, repeat those fits from several starting shapes, require positive scale and valid support for every observation, compare log likelihoods and report how often the estimated tail changes. The upper endpoint signals unstable extrapolation from this fitting procedure and has no credible interpretation as a rainfall forecast.

## Check whether the annual distribution is stable

**Stationarity** here means a common probability distribution across years. Could the typical annual maximum have shifted? Fit a second GEV in which only location changes with time. For a slope of 1 mm per decade, relative to its value in 1983, the location is 1 mm lower in 1973 and 1 mm higher in 1993.

$$\mu(t)=\mu_0+\mu_1(t-1983)/10.$$

Here $t$ is calendar year, $\mu_0$ is location in the reference year, and $\mu_1$ is the location change in mm per decade. Compare twice the gain in maximized log-likelihood with an approximate chi-square distribution with one degree of freedom, for the one extra coefficient under regularity conditions. This is the likelihood-ratio test from [Chapter 05](05-goodness-of-fit-2.html). It only checks the specified location trend.

Run the two fits for each city. Read the slope in mm per decade alongside the p-value, and use the split-period means as descriptive context.

::: details Going deeper
The optimizer starts at the constant-location fit with zero slope, holds shape and scale common across years and checks positive support at each year. The trend likelihood as written uses nonzero shape. The chi-square approximation depends on regular likelihood behaviour, so a result from an unstable fit would warrant simulation and refitting before use.

```python
t_all = np.arange(1940, 2026)
def nll_trend(p, v, t):
    xi_, m0, m1, sg = p
    return nll_vec(xi_, m0 + m1 * (t - 1983) / 10, sg, v)
def nll_vec(xi_, mu_, sg, v):
    if sg <= 0: return np.inf
    z = (v - mu_) / sg; tt = 1 + xi_ * z
    if np.any(tt <= 0): return np.inf
    return np.sum(np.log(sg) + (1 + 1 / xi_) * np.log(tt) + tt ** (-1 / xi_))

lrt = {}
for city in am:
    v = am[city].to_numpy()
    x0, m0, s0 = gev_fit(v)
    f1 = optimize.minimize(nll_trend, [x0, m0, 0.0, s0], args=(v, t_all), method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-9, maxiter=6000))
    f0 = nll(np.array([x0, m0, s0]), v)
    lr_ = 2 * (f0 - f1.fun)
    pre, post = v[t_all < 1979], v[t_all >= 1979]
    lrt[city] = dict(slope_mm_per_decade=f1.x[2], LR=lr_, p=stats.chi2.sf(lr_, 1), mean_pre1979=pre.mean(), mean_since=post.mean(), sd_pre=pre.std(ddof=1), sd_since=post.std(ddof=1))
print(pd.DataFrame(lrt).T.round(3).to_string())
```

:::

| City | Location slope (mm per decade) | Likelihood-ratio score | Approximate p-value |
|---|---:|---:|---:|
| Acapulco | 2.908 | 2.568 | 0.109 |
| Mexico City | 1.235 | 19.034 | <0.001 |
| Monterrey | 0.468 | 0.603 | 0.437 |
| Villahermosa | 0.884 | 4.372 | 0.037 |

The Monterrey result provides little evidence for this trend. Mexico City's annual maxima average 28.7 mm before 1979 and 35.2 mm since. Its fitted location also rises. With four cities tested, a result like Villahermosa's deserves caution.

A change in the atmosphere, urban development or the observations assimilated by ERA5 could contribute to a trend. The observing system changes over the record, including the availability of satellite radiances. The grid can also smooth local storms. The rainfall file alone cannot separate these explanations.

Plot Monterrey and Mexico City through time. The straight lines summarize changes in the observed maxima by least squares. The dashed boundary marks the split used for the satellite-era comparison.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
for a_, city, col in zip(ax, ["Monterrey", "Mexico City"], [C.blue, C.orange]):
    v = am[city].to_numpy()
    a_.plot(t_all, v, "o", color=col, ms=4, label="annual maximum")
    a_.axvline(1979, color=C.muted, ls="--", label="start of the satellite era")
    a_.plot(t_all, np.poly1d(np.polyfit(t_all, v, 1))(t_all), color=C.muted, label="straight line")
    a_.set_ylim(top=1.5 * v.max()); a_.set_xlabel("year"); a_.set_ylabel("largest daily rain (mm)"); a_.set_title(f"{city}: " + ("no trend" if city == "Monterrey" else "a rise that is hard to trust")); a_.legend(loc="upper center", ncol=3, fontsize=7)
plt.show()
```

Use the scatter around the lines to judge how much annual variation remains. Now fit Monterrey again using only the later years. Compare return levels and use the share of zero-rain days by decade as a separate check on whether the early record behaves differently.

```python
pos = (t_all >= 1979)
xs_ = am["Monterrey"].to_numpy()
for name, v in [("all 86 years", xs_), ("1979-2025 only", xs_[pos])]:
    a2_, m2_, s2_ = gev_fit(v)
    print(f"Monterrey, {name}: xi = {a2_:.2f}, 100-year level {stats.genextreme.isf(.01, -a2_, m2_, s2_):.0f} mm, 20-year {stats.genextreme.isf(.05, -a2_, m2_, s2_):.0f} mm")
w = r[r.city == "Monterrey"].assign(dec=lambda d: d.year // 10 * 10).groupby("dec").precipitation_sum
print("share of days with 0 mm by decade, Monterrey:", (100 * w.apply(lambda s: (s == 0).mean())).round(0).astype(int).to_dict())
```

| Monterrey sample | Shape | 20-year level (mm) | 100-year level (mm) |
|---|---:|---:|---:|
| Full record | 0.29 | 127 | 216 |
| 1979–2025 | 0.28 | 125 | 210 |

The later-only fit gives similar levels. Zero rainfall occurs on 49% of rows in the 1940s versus 53–61% in subsequent decades. Retain the full Monterrey record for the example, with uncertainty about changes in the underlying data in addition to the bootstrap spread. For Mexico City, investigate the source of the change before quoting a stationary return level.

## A rain-trigger policy and its price

### What annual probability belongs in the price?

Assume an annual contract pays USD 1 million once if the annual maximum in the Monterrey grid cell reaches 100 mm. The **fair premium** is the expected payout, $pL$, where $p$ is the annual trigger probability and $L$ is the fixed payout. A **loading** is an amount charged above the fair premium. With proportional loading $a$, the charged price is $(1+a)pL$.

For example, a 10% chance of a USD 1,000 payout gives a fair premium of USD 100. With a 30% loading, the price is $1.30\times100=130$ dollars.

Count years at or above the trigger and compare that observed fraction with the model survival function `sf`. For a continuous fit, reaching and strictly exceeding the trigger have the same probability. To see how estimation uncertainty affects the price, refit simulated records and compute the trigger probability for each refit.

```python
trig, pay, load = 100.0, 1_000_000, 0.30
emp = (x >= trig).mean()
p_hat = stats.genextreme.sf(trig, -xi_, mu_, sg_)
rg = np.random.default_rng(6); pb = []
for _ in range(300):
    s = stats.genextreme.rvs(-xi_, mu_, sg_, size=n, random_state=rg); a3, m3, s3 = gev_fit(s)
    pb.append(stats.genextreme.sf(trig, -a3, m3, s3))
pb = np.array(pb)
print(f"years with at least {trig:.0f} mm: {int((x >= trig).sum())} of {n} (empirical {100 * emp:.1f} %) | GEV fit: {100 * p_hat:.2f} % per year, 90% interval {100 * np.quantile(pb, .05):.2f} to {100 * np.quantile(pb, .95):.2f} %")
for name, p in [("empirical", emp), ("GEV fit", p_hat), ("GEV upper 95%", np.quantile(pb, .95))]:
    print(f"  {name:14s} fair premium USD {p * pay:8,.0f}   with {100 * load:.0f}% loading USD {p * pay * (1 + load):8,.0f}")
```

The record reaches the trigger in 10 of 86 years.

| Probability estimate | Annual probability (%) | Fair premium (USD) | With 30% loading (USD) |
|---|---:|---:|---:|
| Observed fraction | 11.6 | 116,279 | 151,163 |
| GEV fit | 9.89 | 98,932 | 128,611 |
| GEV bootstrap 95th percentile | 13.84 | 138,380 | 179,894 |

The central 90% bootstrap interval for annual probability runs from 6.27% to 13.84%. Pricing at the upper endpoint lifts the loaded price by about 40% relative to pricing at the fitted probability. The loading and the choice of probability are business assumptions.

### What changes when you replace the grid with a gauge?

ERA5 represents an area roughly 25 km across. As an illustration, a local storm that drops 150 mm at a plant could appear as 80 mm in the grid product. **Basis risk** is the risk that the index payout differs from the loss the customer experiences. A grid-index contract can be internally consistent and still miss a damaging local storm.

Suppose a gauge reads $k$ times the ERA5 value on extreme days. Then a gauge trigger $h$ is equivalent in this scenario to a grid trigger $h/k$. For $h=100$ mm and $k=1.25$, divide to get 80 mm, which is crossed more often. The values of $k$ are sensitivity assumptions because this file contains no collocated gauge record.

Evaluate the survival function at the converted trigger. Read the last column as the price divided by the price for the ERA5-index contract with the same loading.

```python
rows = {}
for k in (1.0, 1.2, 1.4):
    p = stats.genextreme.sf(trig / k, -xi_, mu_, sg_)
    rows[f"gauge reads {k:.1f} x ERA5"] = dict(annual_prob_pct=100 * p, fair_premium=p * pay, premium_with_load=p * pay * (1 + load), x_vs_ERA5_price=p / p_hat)
print(pd.DataFrame(rows).T.round(2).to_string())
print("the same 100 mm trigger read as an ERA5 value, its return period is", round(1 / stats.genextreme.sf(trig, -xi_, mu_, sg_)), "years;", "at k = 1.4 it is", round(1 / stats.genextreme.sf(trig / 1.4, -xi_, mu_, sg_)), "years")
```

| Assumed gauge/grid ratio | Annual probability (%) | Loaded premium (USD) |
|---:|---:|---:|
| 1.0 | 9.89 | 128,611 |
| 1.2 | 15.97 | 207,631 |
| 1.4 | 23.25 | 302,201 |

At $k=1.4$ the loaded premium is 2.35 times the grid price. The 100 mm trigger corresponds to roughly a 10-year return period on the grid and roughly four years in that gauge scenario.

Write the data product or gauge, location and day boundary into the contract and estimate the probability for that same index.

**Quick check.** If plants flood below the grid trigger, will raising the premium fix the mismatch?

::: details Answer
The premium changes what the customer pays. The mismatch remains until the index or trigger better tracks the loss the contract is intended to cover.
:::

### Before you practise

| If you need to | Use |
|---|---|
| Estimate an annual exceedance from yearly maxima | GEV and its survival function |
| Retain several storms in a year | Declustered peaks and a GPD fit to excesses |
| Compare an observed fit score with a reference | Simulate, refit and score |
| Price an annual fixed payout | Match the index, then multiply probability by payout |

## Exercises

Exercise 17.1. Write `gev_level(c, loc, scale, T)`: the $T$-year return level for scipy's shape `c` (remember $\xi = -c$), from the formula, without calling scipy's distribution. Handle $\xi$ close to 0 with the Gumbel limit.

```python exercise=17.1
def gev_level(c, loc, scale, T):
    """T-year return level of a GEV given in scipy's convention (c = -xi)."""
    raise NotImplementedError
```

```python check=17.1
import numpy as np
from scipy import stats
for c_, T in [(-0.286, 100), (0.2, 50), (-0.05, 10)]:
    ref = stats.genextreme.isf(1 / T, c_, 41.9, 18.3)
    assert abs(gev_level(c_, 41.9, 18.3, T) - ref) < 1e-6 * abs(ref), f"wrong level for c = {c_}: mind the sign, xi = -c"
g0 = gev_level(0.0, 10.0, 2.0, 100)
assert abs(g0 - (10 - 2 * np.log(-np.log(1 - 0.01)))) < 1e-9, "c = 0 is the Gumbel case"
assert np.allclose(gev_level(-0.3, 40, 15, np.array([10, 100])), stats.genextreme.isf([0.1, 0.01], -0.3, 40, 15)), "should accept arrays of T"
print("17.1 correct")
```

```python solution=17.1
def gev_level(c, loc, scale, T):
    xi = -c
    y = -np.log(1 - 1 / np.asarray(T, dtype=float))
    if abs(xi) < 1e-9:
        return loc - scale * np.log(y)
    return loc + scale / xi * (y ** (-xi) - 1)
```

Exercise 17.2. Write `ad_statistic(x, cdf)`, the Anderson-Darling $A^2$ of a sample against a distribution function, using the formula in the folded explanation under “Would a record from the fitted tail look like this?”

```python exercise=17.2
def ad_statistic(x, cdf):
    """Anderson-Darling A2 of the sample x against the distribution function cdf."""
    raise NotImplementedError
```

```python check=17.2
import numpy as np
assert abs(ad_statistic([0.5], lambda t: t) - (-1 + 2 * np.log(2))) < 1e-9, "one point at 0.5 gives -1 + 2 ln 2"
want = -2 - 0.5 * (2 * np.log(0.25) + 6 * np.log(0.75))
assert abs(ad_statistic([0.75, 0.25], lambda t: t) - want) < 1e-9, "the sample must be sorted first"
u = np.random.default_rng(0).uniform(size=200)
assert ad_statistic(u, lambda t: t) < 3, "a uniform sample against the uniform has a small A2"
assert ad_statistic(u ** 3, lambda t: t) > 10, "a clearly wrong model has a large A2"
print("17.2 correct")
```

```python solution=17.2
def ad_statistic(x, cdf):
    p = np.sort(cdf(np.sort(np.asarray(x, float))))
    m = len(p); i = np.arange(1, m + 1)
    return -m - np.mean((2 * i - 1) * (np.log(p) + np.log(1 - p[::-1])))
```

The check calls `cdf` on arrays, so use a function that evaluates an entire array at once.

Exercise 17.3. Write `boot_pvalue(obs, sims)`: the parametric-bootstrap p-value for a statistic that grows with misfit, counting the observed value among the simulated ones.

```python exercise=17.3
def boot_pvalue(obs, sims):
    """Fraction of statistics at least as large as obs, with obs itself counted among them."""
    raise NotImplementedError
```

```python check=17.3
import numpy as np
s = np.arange(999) / 998
assert abs(boot_pvalue(0.5, s) - 0.5) < 0.01, "the median of the simulations gives about 0.5"
assert 0 < boot_pvalue(10.0, s) < 0.01, "an extreme value gives a tiny but positive p-value"
assert boot_pvalue(-1.0, s) > 0.99, "a value below all simulations gives about 1"
print("17.3 correct")
```

```python solution=17.3
def boot_pvalue(obs, sims):
    sims = np.asarray(sims)
    return (1 + np.sum(sims >= obs)) / (1 + len(sims))
```

Exercise 17.4. Write `decluster(values, u)`: the maximum of each run of consecutive values above `u`, as an array in time order. Treat a NaN (missing value) as below the threshold.

```python exercise=17.4
def decluster(values, u):
    """Maxima of runs of consecutive entries strictly above u."""
    raise NotImplementedError
```

```python check=17.4
import numpy as np
v = np.array([0, 31, 40, 0, 35, np.nan, 50, 60, 55, 10, 30, 31.0])
r = decluster(v, 30)
assert list(r) == [40, 35, 60, 31], f"got {list(r)}: 30 is not above 30, and NaN breaks a run"
assert len(decluster(np.zeros(5), 1)) == 0
print("17.4 correct")
```

```python solution=17.4
def decluster(values, u):
    v = np.nan_to_num(np.asarray(values, float), nan=-np.inf)
    out, run = [], []
    for z in v:
        if z > u:
            run.append(z)
        elif run:
            out.append(max(run)); run = []
    if run:
        out.append(max(run))
    return np.array(out)
```

Exercise 17.5. Write `premium_for_trigger(trigger, k, load, payout, c, loc, scale)`: the premium (payout times annual probability times one plus the loading) of a policy that pays when the true daily maximum reaches `trigger`, where the data follow a GEV (scipy's `c`) and the truth is `k` times the data on extreme days. Use the GEV survival function.

```python exercise=17.5
def premium_for_trigger(trigger, k, load, payout, c, loc, scale):
    """Premium for a policy paying when the true daily maximum reaches trigger, if the data (GEV c, loc, scale, scipy's c) read k times smaller than the truth."""
    raise NotImplementedError
```

```python check=17.5
from scipy import stats
a = premium_for_trigger(100, 1.0, 0.3, 1e6, -0.286, 41.9, 18.3)
assert abs(a - 1.3e6 * stats.genextreme.sf(100, -0.286, 41.9, 18.3)) < 1e-3, "premium = payout x probability x (1 + load)"
b = premium_for_trigger(100, 1.4, 0.3, 1e6, -0.286, 41.9, 18.3)
assert abs(b - 1.3e6 * stats.genextreme.sf(100 / 1.4, -0.286, 41.9, 18.3)) < 1e-3, "if the truth is k times the data, the trigger in data units is trigger / k"
assert b > a
print("17.5 correct")
```

```python solution=17.5
def premium_for_trigger(trigger, k, load, payout, c, loc, scale):
    return payout * (1 + load) * stats.genextreme.sf(trigger / k, c, loc, scale)
```

## What a company would ask

**“How often will this trigger pay?”** Name the exact index. Give the fitted annual probability of 9.89% and its bootstrap interval in a small table. Include the observed count so the pricing team can see how much direct evidence the record provides.

**“Can we use this for a 500-year flood in our capital model?”** Show the 170–451 mm range already present at a 200-year return period. The data measure daily rain, and a flood estimate also needs a model of how that rain produces flooding. Use scenarios if the decision requires numbers beyond the record.

**“Is the rain getting worse?”** Give the Monterrey trend test and the comparison with Mexico City. Explain why changes in the observing system complicate the interpretation and request a gauge series to check the trend.

## Interview

**When would you choose block maxima or peaks over threshold?**

::: details Answer
Block maxima are practical when only annual summaries are available. With daily records, peaks over threshold can retain multiple storms per year and improve precision if the threshold is high enough and the retained peaks are approximately independent. Check both the choice of cutoff and the way runs are grouped.
:::

**Why refit before computing each simulated KS score?**

::: details Answer
The original fit used the same observations that were scored. The fixed-parameter reference omits that adjustment. In the Monterrey simulation, it rejects only 1.5% of the time at a nominal 5% cutoff. Refitting makes the simulated and observed scores reflect the same procedure.
:::

**Does the wide Monterrey return-level interval show a poor fit?**

::: details Answer
The fit checks address the observed record. The interval reflects the large uncertainty in extending the fitted tail beyond it, especially uncertainty in shape. Report the range and the second tail fit before choosing a pricing assumption.
:::

## Take it further

Fit a shared GPD shape across cities with a different scale for each city. Compare uncertainty and 100-year levels with separate fits. Alternatively, find paired daily gauge and ERA5 values near Monterrey. For the 20 wettest days in the gauge record, compute the paired ratios and check how variable they are before using a single $k$.

- Stuart Coles, *An Introduction to Statistical Modeling of Extreme Values*, Springer.
- Hersbach et al., “The ERA5 global reanalysis”, *Quarterly Journal of the Royal Meteorological Society*, 2020.
