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

A cement company has plants in Monterrey and wants a policy that pays USD 1 million, quickly and without a loss adjuster, whenever one day of rain at the site is extreme enough to stop the plant. A reinsurer asks two things: how often does that happen, and how sure are you? "Once every ten years" and "once every thirty" differ by a factor of three in the premium.

You have 86 years of daily rain from a reanalysis. That is enough to see the rare days but not enough to pin down their rate, and the very rare days are the ones the contract pays for. This chapter fits the tail of the distribution in the two standard ways, tests whether the fit holds with a bootstrap that is honest about fitted parameters, puts error bars on return levels, asks whether the climate (or the data) changed during the 86 years, and prices the policy while saying what a smoothed data set does to the price.

## The data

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

Monterrey is the dry one: rain falls on 22.6% of days, 587 mm a year, against 41% and 1604 mm in Acapulco and 51% and 1678 mm in Villahermosa. Its median annual maximum is 51 mm. The four missing values are the same day, 1 January 1940, one per city. What surprised me: the largest day of each city is in 1943 (Monterrey, 185 mm) or between 1973 and 1976 (the other three). None is recent. Keep that in mind for the stationarity section.

## Block maxima and the GEV

The maximum of many independent values, suitably scaled, follows a generalised extreme value (GEV) distribution, whatever the parent distribution. It has a location $\mu$, a scale $\sigma$ and a shape $\xi$:

$$F(z) = \exp\left\{-\left[1 + \xi\,\frac{z-\mu}{\sigma}\right]^{-1/\xi}\right\}$$

Here $\xi > 0$ is a heavy tail with no upper limit, $\xi = 0$ is the Gumbel case (a tail like the exponential) and $\xi < 0$ has a finite upper end. The $T$-year return level is the value exceeded with probability $1/T$ in a year, $z_T = \mu + \frac{\sigma}{\xi}\left[(-\ln(1-1/T))^{-\xi} - 1\right]$. The blocks here are calendar years. The first day of the file (1 January 1940) is missing in all four cities, which is harmless for a maximum.

::: note Sign of the shape
scipy's `genextreme` uses $c = -\xi$. The textbook shape and the one reported by R's `evd` or `extRemes` is $\xi$. If you forget, a heavy tail looks like a bounded one. The block below checks the sign three ways: against our own likelihood written with $\xi$, against `nnlf` at the fit, and on simulated data with a known $\xi = +0.3$. For the Pareto distribution of the next section scipy's `genpareto` uses $c = \xi$, so the two conventions meet in the same script.
:::

```python
x = am["Monterrey"].to_numpy()                     # 86 annual maxima, mm
n = len(x)
c, loc, scale = stats.genextreme.fit(x)
xi = -c
print(f"scipy: c = {c:.3f}, loc = {loc:.2f}, scale = {scale:.2f}  ->  shape xi = -c = {xi:.3f}")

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

Monterrey has $\xi = 0.286$, a heavy tail. Our likelihood and scipy's agree to four decimals, and the simulation recovers $c = -0.279$ for a true $-0.3$, with a maximum of 743 mm in 5000 draws where a normal curve would stop near 262. The fits for the four cities, with a robust standard error for the shape (half the 16-84% range of 100 parametric-bootstrap refits; a few refits run away, so the plain standard deviation would be misleading):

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

The robust standard errors are all about 0.1, so each shape is uncertain by roughly plus or minus 0.2 at 95%. Mexico City (0.13) and Monterrey (0.29) look like moderately heavy tails, Acapulco (0.07) like an exponential one. Villahermosa's 0.62 is the odd one: its 100-year level of 479 mm is 1.5 times its largest day in 86 years (316 mm), and I would not price anything with it. The robust measure also hides something that the return-level section shows: some refits run away.

## Above a threshold: the Pareto tail

Annual maxima waste data: a wet year has several large storms and only one counts. The peaks-over-threshold method keeps every storm above a threshold $u$. The excesses $y = x - u$ follow a generalised Pareto distribution with the same $\xi$ as the GEV and a scale $\tilde\sigma$. With $\lambda$ storms per year, the $T$-year level is $u + \frac{\tilde\sigma}{\xi}\left[(\lambda T)^{\xi} - 1\right]$. Days of one storm are not independent, so a run of consecutive days above $u$ counts as one storm, represented by its largest day (declustering). The choice of $u$ is a trade of bias against variance: low and the Pareto form is wrong, high and few storms remain. Look at how the answer moves.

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

From 25 to 50 mm the shape is stable near 0.2 and the 100-year level sits between 189 and 192 mm. Below 25 mm the shape and the level rise (264 mm at 15 mm), the sign that the Pareto form no longer fits. Above 50 mm the interval on the shape is as wide as the estimate. I take $u = 30$ mm, 167 storms, 1.94 per year. The GEV on annual maxima gives a shape of 0.29, higher than 0.20 but inside both intervals, and a 100-year level of 216 mm against 191 mm.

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

## Do the tails hold? Goodness of fit

The Anderson-Darling statistic is

$$A^2 = -n - \frac{1}{n}\sum_i (2i-1)\left[\ln F(x_{(i)}) + \ln(1 - F(x_{(n+1-i)}))\right]$$

which weighs the tails more than KS does. Both go through the probability integral transform with the FITTED distribution. Their null distribution is not the textbook one, because the parameters were chosen to fit this very sample. So: simulate from the fit, refit on every simulated sample, recompute the statistic.

```python
def ad_stat(v, cdf):
    p = np.sort(cdf(np.sort(v))); m = len(v); i = np.arange(1, m + 1)
    return -m - np.mean((2 * i - 1) * (np.log(p) + np.log(1 - p[::-1])))
def ks_stat(v, cdf):
    p = np.sort(cdf(np.sort(v))); m = len(v); i = np.arange(1, m + 1)
    return max((i / m - p).max(), (p - (i - 1) / m).max())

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
g = res["Monterrey"]
naive_p = stats.kstwo.sf(g["ks"], n)
print(f"Monterrey: naive KS p for the observed D = {stats.kstwo.sf(g['obs'][1], n):.3f}, bootstrap p = {tab.loc['Monterrey', 'p_boot_KS']:.3f}")
print(f"under the fitted model, naive KS p-values fall below 0.05 in {100 * (naive_p < .05).mean():.1f} % of {len(naive_p)} simulated samples, and below 0.5 in {100 * (naive_p < .5).mean():.0f} %")
print("critical KS (95%): naive", round(stats.kstwo.isf(.05, n), 3), "| bootstrap", round(np.quantile(g["ks"], .95), 3))
sg_chk = stats.goodness_of_fit(stats.genextreme, x, known_params=None, statistic="ad", n_mc_samples=150, rng=np.random.default_rng(3))
print(f"scipy.stats.goodness_of_fit (150 refits): A2 = {sg_chk.statistic:.3f}, p = {sg_chk.pvalue:.2f}")
```

Monterrey passes: $A^2 = 0.267$ with bootstrap p = 0.55, KS with p = 0.52. The trap is in the naive KS. Its p-value for the observed distance is 0.91, because it compares the data with a curve fitted to them. Simulating from the fitted model, naive KS p-values fall below 0.05 in only 1.5% of 400 samples, not 5%, and below 0.5 in 6% of them, not 50%. The 95% critical distance is 0.144 for the naive table and 0.088 when the refit is included, so with the naive table you could reject nothing. `scipy.stats.goodness_of_fit` does the same refitting and agrees (p = 0.60 with 150 samples). The other cities pass too, with Villahermosa and Mexico City nearest to rejection (KS p = 0.12 and 0.07). That is eight tests without correction, and a small p-value for Mexico City is not a surprise given the next section.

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

The QQ plot is the picture behind the numbers. The points follow the line to about 100 mm. The largest day, 185 mm, is far below the 257 mm that the fit gives for the top point, but still inside the band. A sample of 86 maxima from the fitted model often has a largest value much above or much below its expected value, which is why one extreme point cannot reject a heavy-tailed fit. The return level plot shows the same fit on a log scale for the return period.

The threshold side gets the same treatment on the Pareto fit of the peaks above 30 mm, with refitting in every simulation:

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

The Pareto fit passes with a p-value of 0.94, almost too good, which is what a test with 167 points and a flexible two-parameter family should give for a correct model about as often as any other value.

## Return levels with honest intervals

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

The 100-year daily rain in Monterrey is 216 mm from the GEV, with a 90% interval of 149 to 330 mm, almost a factor of two. The GPD says 191 mm. The two methods agree inside the intervals, and the larger source of disagreement is the one the data cannot settle, the shape. The largest observed day, 185 mm in 1943 (Monterrey, 24 September), would be a 62-year event under this fit. An interval for 200 years is wide as well, 170 to 451 mm.

The same calculation for the other cities gives, for the 100-year level, 69 mm in Mexico City (56 to 87), 498 in Villahermosa (271 to 1091) and 355 in Acapulco, whose upper bound is 94 million mm. That last number is not a forecast: some bootstrap refits ran to an enormous shape, and it tells you that the fit has no upper bound that the data can see. An interval that says "anything" is an honest report.

## Is the climate the same all along? Stationarity and what ERA5 is

Return levels assume that every year is a draw from one distribution. Test it by letting the GEV location move linearly with time, $\mu(t) = \mu_0 + \mu_1 (t - 1983)/10$, and comparing the likelihoods with a $\chi^2_1$ (the extra parameter is not on a boundary).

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

Monterrey shows nothing: a slope of 0.5 mm per decade, likelihood ratio 0.60, p = 0.44. Mexico City has a clear rise, 1.2 mm per decade, LR = 19.0, p below 0.001, with the mean annual maximum going from 28.7 mm before 1979 to 35.2 mm since. Villahermosa has p = 0.037 and Acapulco 0.11. With four cities tested, one p of 0.04 is not news.

The Mexico City rise could be real (a larger city, a warmer atmosphere that holds more water), or it could be the data. ERA5 is a reanalysis: a weather model that absorbs observations. Before 1979 there were no satellite radiances, and the observations it absorbed changed over the decades, so the quality of the product, and its habit of smoothing storms, changed with them. A trend in a reanalysis extreme can be a trend in the number and kind of observations. I cannot separate the two with this file. What I can do is check how much it matters for Monterrey, and the answer is little.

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

```python
pos = (t_all >= 1979)
xs_ = am["Monterrey"].to_numpy()
for name, v in [("all 86 years", xs_), ("1979-2025 only", xs_[pos])]:
    a2_, m2_, s2_ = gev_fit(v)
    print(f"Monterrey, {name}: xi = {a2_:.2f}, 100-year level {stats.genextreme.isf(.01, -a2_, m2_, s2_):.0f} mm, 20-year {stats.genextreme.isf(.05, -a2_, m2_, s2_):.0f} mm")
w = r[r.city == "Monterrey"].assign(dec=lambda d: d.year // 10 * 10).groupby("dec").precipitation_sum
print("share of days with 0 mm by decade, Monterrey:", (100 * w.apply(lambda s: (s == 0).mean())).round(0).astype(int).to_dict())
```

Using only the satellite era moves the 100-year level for Monterrey from 216 to 210 mm and the 20-year level from 127 to 125 mm. The share of dry days is 49% in the 1940s against 53 to 61% in later decades, which is another small sign that the earliest years behave differently. For Monterrey I would use all 86 years and say that the interval is wider than it looks. For Mexico City I would not quote one fixed return level at all.

## A rain-trigger policy and its price

A parametric (index) policy pays a fixed amount when the index crosses a trigger, without a loss adjuster. Suppose it pays USD 1,000,000 if the largest daily rain of the year in the Monterrey grid cell reaches 100 mm. The fair premium is the probability times the payout. The insurer adds a loading for risk and for the uncertainty it cannot remove.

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

In 10 of 86 years the maximum reached 100 mm: 11.6% empirically, 9.9% from the fit, with a 90% interval of 6.3 to 13.8%. The fair premium is USD 98,932 from the fit and USD 116,279 empirically. With a 30% loading (an assumption, as is everything about the payout), the fit gives USD 128,611 and the upper 95% bound USD 179,894. An insurer that charges for the uncertainty charges about 40% above the central price. Which number you quote is a business decision, not a statistical one, and the chapter's job is to let you see its range.

Now the part that data cannot tell you. ERA5 is a grid-box average of about 25 km. A convective storm that drops 150 mm on one block may show as 80 mm in the box. If the contract is written on the ERA5 index and priced on the ERA5 distribution, price and payout are consistent, but the customer's flood and the index will not always match (basis risk). If instead the trigger is a number of millimetres at a rain gauge and you price it from ERA5, the probability is too low. Suppose a gauge reads $k$ times what ERA5 shows on extreme days. I have no gauge to measure $k$ here: the values are assumptions.

```python
rows = {}
for k in (1.0, 1.2, 1.4):
    p = stats.genextreme.sf(trig / k, -xi_, mu_, sg_)
    rows[f"gauge reads {k:.1f} x ERA5"] = dict(annual_prob_pct=100 * p, fair_premium=p * pay, premium_with_load=p * pay * (1 + load), x_vs_ERA5_price=p / p_hat)
print(pd.DataFrame(rows).T.round(2).to_string())
print("the same 100 mm trigger read as an ERA5 value, its 100-year return period would be", round(1 / stats.genextreme.sf(trig, -xi_, mu_, sg_)), "years;", "at k = 1.4 it is", round(1 / stats.genextreme.sf(trig / 1.4, -xi_, mu_, sg_)), "years")
```

With the trigger read as a value in the ERA5 data, the premium is consistent. With the trigger read at a gauge that sees 1.2 times what ERA5 sees on extreme days, the annual probability goes from 9.9% to 16.0%, and the premium (with loading) from USD 128,611 to 207,631. At 1.4 it is 23.3% and USD 302,201, 2.35 times the ERA5 price. The 100 mm event has a return period of 10 years in ERA5 and of 4 years if the gauge reads 1.4 times higher. ERA5 smoothing therefore makes extremes look rarer, and a price built on it too low whenever the contract refers to real ground values. A good contract defines the index (the data set, the grid cell, the day boundary) in writing, and prices the same index.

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

Exercise 17.2. Write `ad_statistic(x, cdf)`, the Anderson-Darling $A^2$ of a sample against a distribution function, using the formula above.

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

The check calls `cdf` on arrays, so use vectorised functions in your solution.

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

Exercise 17.4. Write `decluster(values, u)`: the maximum of each run of consecutive values above `u`, as an array in time order. Treat NaN as below the threshold.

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

**"How often will this trigger pay?"** A good answer gives the annual probability with its interval (here 9.9%, 6.3 to 13.8%), says how many years of data stand behind it (86, of which 10 reached the trigger), and says which data set defines the index.

**"Can we use this for the 1-in-500-year flood for our capital model?"** A good answer says no, with numbers: at 200 years the interval already runs from 170 to 451 mm. A 500-year number is an extrapolation of a shape parameter nobody knows. A short list of scenarios beats one figure.

**"Is the rain getting worse?"** A good answer reports a test and its limits: no trend in Monterrey (p = 0.44), a clear one in Mexico City whose cause the data cannot separate from changes in the reanalysis, and the recommendation to compare with a rain gauge series before pricing a trend.

## Interview

**What is the difference between block maxima and peaks over threshold, and when do you prefer each?**

::: details Answer
Block maxima keep one value per block (year) and fit a GEV. Peaks over threshold keep every independent storm above $u$ and fit a Pareto to the excesses. The second uses more data and usually gives narrower intervals, but it needs a threshold choice and declustering. With 30 or fewer years, or when only annual maxima exist, block maxima are the pragmatic choice.
:::

**Why can't you use the KS p-value from a table after fitting the GEV by maximum likelihood?**

::: details Answer
The table assumes the distribution was fixed before seeing the data. Fitted parameters make the sample look closer to the curve, so the distance is smaller than the table expects and the p-values come out too large. Here only 1.5% of simulated naive p-values fell below 0.05. The fix is to simulate from the fit, refit each time and compute the statistic again.
:::

**A reinsurer says your 100-year level has an interval from 149 to 330 mm. Is the model bad?**

::: details Answer
No, that is what 86 maxima can say about an event that is rarer than the record. The width comes mostly from the shape parameter. A model whose interval is narrow here would be claiming knowledge it does not have. What you can do is show where the interval comes from, use the peaks-over-threshold fit as a cross-check, and price the uncertainty explicitly through the loading.
:::

## Take it further

Pool the four cities' threshold excesses with a common shape and city-specific scales, and compare the 100-year level with the single-city fits, to see how much the shape interval shrinks. Or take a few years of a real rain gauge near Monterrey from the national weather service, compute the ratio of gauge to ERA5 on the 20 wettest days and turn the assumption $k$ above into a measurement.

- Stuart Coles, *An Introduction to Statistical Modeling of Extreme Values*, Springer.
- Hersbach et al., "The ERA5 global reanalysis", Quarterly Journal of the Royal Meteorological Society, 2020.
