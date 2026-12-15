---
id: "16"
title: Sun and weather for energy
part: satellite
weeks: "17"
hours: 22
data: [pv_monterrey, weather_monterrey]
summary: Turn nineteen years of simulated solar output into kilowatt-hours per kilowatt-peak, a P50 and a P90 you can defend, and an honest statement of what so few yearly totals can and cannot tell you.
---

## The problem

A small food factory in Monterrey wants to put solar panels on its roof and has asked a bank for a loan. The bank does not want to hear "about 1,600 kWh per kilowatt". It wants two numbers: the energy you expect in a normal year (P50) and the energy you can count on in nine years out of ten (P90), because the loan payments do not shrink when the year is cloudy.

You have no meter on the roof yet. You have a nineteen-year simulation of a 1 kWp array at that location, and seven years of hourly weather. This chapter turns that into units a finance person can use, gives P50 and P90 with an honest error bar, asks whether a normal curve is acceptable for nineteen yearly totals (it is not testable in any strong sense), builds a small next-day model, and ends with a payback calculation whose assumptions are on the page.

## The data

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

pv = load("pv_monterrey")
wx = load("weather_monterrey")
print(pv.shape, pv.ts.min(), "to", pv.ts.max(), "| missing:", int(pv.isna().sum().sum()))
print("minute of the stamp:", pv.ts.dt.minute.unique().tolist(), "| rows per year:", pv.groupby(pv.ts.dt.year).size().unique().tolist())
print(pv[["power_w", "irradiance", "temp_c", "wind"]].describe().round(1).loc[["min", "mean", "max"]])
print("hours with zero power:", round(100 * (pv.power_w == 0).mean(), 1), "%")
print(wx.shape, wx.ts.min(), "to", wx.ts.max(), "| missing:", int(wx.isna().sum().sum()))
```

## Watts, kilowatt-hours and kWh per kWp

Power is a rate, energy is power times time. A row in this table is the mean power over one hour, so dividing by 1000 gives kWh in that hour directly. The array is 1 kWp, the power it delivers at 1000 W/m$^2$ and 25 degC cells. Everything is then "per kWp", and a 5 MWp plant is 5000 times the numbers. The yearly total in kWh/kWp is the specific yield. Dividing it by the 8766 hours of a year gives the capacity factor, the number to compare with a gas plant.

```python
pv["kwh"] = pv.power_w / 1000            # one-hour mean power in kW times 1 h
pv["year"] = pv.ts.dt.year
pv["local"] = pv.ts - pd.Timedelta(hours=6)   # fixed UTC-6, no daylight saving
annual = pv.groupby("year").kwh.sum()
print(annual.round(0).astype(int).to_dict())
print(f"mean {annual.mean():.0f} kWh/kWp per year, capacity factor {annual.mean() / 8766:.3f}, mean power {pv.power_w.mean():.1f} W per kWp")
mon = pv.groupby(["year", pv.local.dt.month]).kwh.sum().unstack()
print("monthly mean kWh/kWp:", mon.mean().round(0).astype(int).to_dict())
```

Half the hours are exactly zero, as you would expect. Timestamps are UTC, so the figure shifts them by six hours to Monterrey standard time. The series carries no daylight saving, and neither does this clock.

```python hide
prof = pv.groupby([pv.local.dt.month, pv.local.dt.hour]).power_w.mean().unstack(0)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for m, col, lab in [(12, C.blue, "December"), (3, C.green, "March"), (6, C.orange, "June"), (9, C.magenta, "September")]:
    ax[0].plot(prof.index + 0.5, prof[m], color=col, label=lab)
ax[0].set_xlabel("local standard time, hour of day (UTC-6)"); ax[0].set_ylabel("mean power (W per kWp)")
ax[0].set_title("The day is a hump, and March has the tallest one"); ax[0].legend()
q = mon.quantile([.05, .5, .95])
ax[1].bar(q.columns, q.loc[.5], color=C.blue, label="median year")
ax[1].vlines(q.columns, q.loc[.05], q.loc[.95], color=C.orange, lw=3, label="5th to 95th percentile")
ax[1].set_xticks(range(1, 13)); ax[1].set_xlabel("month"); ax[1].set_ylabel("energy (kWh per kWp)")
ax[1].set_title("Monthly energy is nearly flat across the year"); ax[1].set_ylim(0, 200); ax[1].legend(loc="upper center", ncol=2)
plt.show()
```

The yearly total moves by about 3% (the extremes are 1527 in 2015 and 1775 in 2011), while single months move by far more: the spread bars show it. A month is a worse unit than a year for a bank.

## Performance ratio and the temperature loss

The performance ratio is energy delivered divided by the energy a perfect 1 kWp would give at the same light, $\mathrm{PR} = E / (H / 1\,\mathrm{kW/m^2})$, with $H$ the in-plane irradiation. It removes the sun and leaves the plant. Here it is 0.76, between 0.753 and 0.764 in every year. Note what this number is: PVGIS already applied a flat 14% system loss, so the best PR it could return is 0.86. The remaining gap is temperature, and a small low-light penalty that I did not separate.

To measure the temperature part, regress power per unit irradiance on the cell temperature, using hours above 600 W/m$^2$ to stay clear of the low-light region. The cell temperature is not in the table. I rebuilt it from air temperature, irradiance and wind with the Faiman model, whose coefficients (26.9 and 6.2) I took from the literature and did not fit. A different module model moves the answer.

```python
H = pv.groupby("year").irradiance.sum() / 1000          # kWh/m2 on the tilted plane
pr = annual / H                                           # per kWp, 1 kW/m2 reference
print("in-plane irradiation kWh/m2:", round(H.mean()), "| performance ratio", round(pr.mean(), 3), "min", round(pr.min(), 3), "max", round(pr.max(), 3))
pv["tcell"] = pv.temp_c + pv.irradiance / (26.9 + 6.2 * pv.wind)     # Faiman cell-temperature model, coefficients assumed
b = pv[pv.irradiance > 600]
X = np.column_stack([np.ones(len(b)), b.tcell, b.irradiance])
y = (b.power_w / b.irradiance).to_numpy()
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
res = y - X @ beta
se = np.sqrt(np.diag(res.var(ddof=3) * np.linalg.inv(X.T @ X)))
ref = beta @ [1, 25, 800]
print(f"{len(b)} hours above 600 W/m2. d(ratio)/d(Tcell) = {100 * beta[1] / ref:.3f} +- {100 * se[1] / ref:.4f} % per degC")
rel = beta[1] / ref
w_t = np.average(pv.tcell, weights=pv.power_w)
loss = 1 - pv.power_w.sum() / (pv.power_w / (1 + rel * (pv.tcell - 25))).sum()
print(f"energy-weighted cell temperature {w_t:.1f} degC; yield lost against cells held at 25 degC: {100 * loss:.1f} %")
```

```python hide
b = b.assign(tb=(b.tcell // 3) * 3 + 1.5)
g = b.groupby("tb").apply(lambda d: pd.Series({"ratio": (d.power_w / d.irradiance).mean(), "n": len(d)}), include_groups=False)
g = g[g.n > 200]
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(g.index, g.ratio, "o", color=C.blue, label="mean in 3 degC bins")
tt = np.array([g.index.min(), g.index.max()])
ax.plot(tt, beta[0] + beta[1] * tt + beta[2] * b.irradiance.mean(), color=C.orange, label="regression with irradiance")
ax.set_xlabel("cell temperature (degC, modelled)"); ax.set_ylabel("power / irradiance (W per W/m2, 1 kWp)")
ax.set_title("Hot hours convert less light into power"); ax.legend()
plt.show()
```

The loss is 0.447% of the output per degree of cell temperature, in the range of datasheets for silicon modules (a figure of about 0.4% is typical). The standard error prints as 0.0003 % because the series is itself a model output with no noise: the regression is recovering PVGIS's own formula, not discovering physics. Cells average 41.3 degC when weighted by energy, so against cells held at 25 degC the plant loses 7.5% of its yield to heat.

## Reanalysis against reanalysis

The task list asks for a comparison of reanalysis radiation with satellite radiation. That is not possible here. PVGIS has no satellite database for Mexico in this service, so the only choice was PVGIS-ERA5, and the weather file is ERA5 as well. Both come from the same atmospheric model. Their agreement tells you the pipelines are consistent, not that either is right. What does the comparison show, for the five overlapping years?

```python
key = pv.set_index(pv.ts + pd.Timedelta(minutes=30))        # hour ending, like Open-Meteo
m = wx.set_index("ts").join(key[["irradiance", "temp_c", "power_w"]], how="inner")
for shift in (-1, 0, 1):
    mm = wx.set_index("ts").shortwave_radiation.to_frame().join(key.irradiance.shift(shift), how="inner").dropna()
    print("shift", shift, "h: correlation of hourly irradiance", round(mm.corr().iloc[0, 1], 3))
cmp_ = (m.groupby(m.index.year)[["shortwave_radiation", "irradiance"]].sum() / 1000).round(0)
cmp_["ratio"] = (cmp_.irradiance / cmp_.shortwave_radiation).round(3)
print(cmp_.loc[2019:2023].to_string())
dly = (m[["shortwave_radiation", "irradiance"]].groupby((m.index - pd.Timedelta(hours=7)).normalize()).sum())
print("daily sums, 1826 days: correlation", round(dly.corr().iloc[0, 1], 3), "| hourly:", round(m[["shortwave_radiation", "irradiance"]].corr().iloc[0, 1], 3))
dt = m.temperature_2m - m.temp_c
print(f"temperature, Open-Meteo minus PVGIS: mean {dt.mean():.2f}, sd {dt.std():.2f} degC")
```

The hourly correlation is 0.953 when the PVGIS stamp (:30) is moved to the end of the hour, as Open-Meteo labels it, and falls to 0.936 or 0.865 with a shift of one hour either way. So the clocks are understood. The in-plane irradiation is 12 to 15% above the horizontal one, which is what a 25 degree tilt towards the south should give. Temperatures differ by 1.9 degC on average with a spread of 1.9 degC, a gap I did not chase.

The surprise is the daily sums. Over 1826 days the correlation between the two sources is only 0.748, against 0.953 by the hour. The hourly figure is mostly the shared day and night cycle, which any two models reproduce. What a bank cares about is whether a given day was cloudy, and the two ERA5 products often disagree on that: on 7 March 2021 (UTC day), for example, PVGIS gives 3838 Wh/m$^2$ in the plane and Open-Meteo 2132 on the horizontal.

To validate on site you need a pyranometer (or the inverter log, as a poor man's version) for at least one full year, ideally in the plane of the array. Compare monthly sums with this model, correct the model by the ratio, and keep the leftover scatter as an uncertainty. This is called measure-correlate-predict. One year of measurements cannot tell you the year-to-year spread, which is why the nineteen reanalysis years are still needed.

## One year, nineteen years, and the P90

Yearly totals are what the loan depends on. The mean is 1643 kWh/kWp and the standard deviation 52.6 (3.2%). The P50 is the median, 1646, essentially the mean. The P90 is the level exceeded in 90% of years, so it is the 10th percentile. With a normal curve it is $\mu - 1.2816\,\sigma$, which gives 1576, 4.1% under the mean. The empirical 10th percentile of the 19 values is 1590.

Two uncertainties hide in those lines. The mean has a 95% half-width of 25 kWh/kWp. The standard deviation, estimated from 19 values, has a 95% interval of 39.7 to 77.8, almost a factor of two wide. A bootstrap of the P90 gives 1551 to 1607 at 90% confidence. The P90 is known to about plus or minus 28, which is half the standard deviation. There is no trend in the series: 0.66 plus or minus 2.26 kWh/kWp per year, p = 0.77.

::: note Physics bridge
Estimating a variance from 19 samples is like estimating a temperature from the fluctuations of 19 atoms. The relative error of $s$ is about $1/\sqrt{2(n-1)}$, here 17%. A tail percentile is worse, because it multiplies that error by 1.28.
:::

```python
x = annual.to_numpy(); n = len(x)
mu, sd = x.mean(), x.std(ddof=1)
z90 = stats.norm.isf(0.10)
p50, p90n, p90e = np.median(x), mu - z90 * sd, np.quantile(x, 0.10)
print(f"mean {mu:.0f}, sd {sd:.1f} ({100 * sd / mu:.1f} %), median {p50:.0f}")
print(f"P90 (exceeded in 9 years of 10): normal {p90n:.0f} ({100 * (p90n / mu - 1):.1f} % of mean), empirical 10th percentile {p90e:.0f}")
rng = np.random.default_rng(16)
bs = rng.choice(x, (20000, n)); bp90 = bs.mean(1) - z90 * bs.std(1, ddof=1)
print("bootstrap 90% interval for the normal-theory P90:", np.quantile(bp90, [.05, .95]).round(0).tolist())
lo, hi = sd * np.sqrt((n - 1) / stats.chi2.ppf([.975, .025], n - 1))
print(f"95% interval for sd: {lo:.1f} to {hi:.1f} kWh/kWp; for the mean: +- {stats.t.ppf(.975, n - 1) * sd / np.sqrt(n):.0f}")
lr = stats.linregress(annual.index, x)
print(f"trend {lr.slope:.2f} +- {lr.stderr:.2f} kWh/kWp per year, p = {lr.pvalue:.2f}")
```

## Is a normal curve acceptable for 19 numbers?

The P90 above assumed normality. The Shapiro-Wilk test gives p = 0.67. Do not stop there, and do not run `kstest` on the fitted curve either. Estimating the mean and sd from the same 19 numbers makes the data look closer to the curve than they are. The naive KS p-value is 0.95. With the null distribution simulated while refitting on every simulated sample (see [GoF](gof.html)), KS has p = 0.74 and Anderson-Darling (A$^2$ = 0.335) p = 0.48. All tests agree: nothing against normality. The code writes the refit by hand: simulate normal samples of 19, standardise each by its own mean and sd, compute the statistic, and read the tail.

A pass of a test with 19 points means very little. Draw samples of 19 from other shapes, with the same mean and spread, and count how often each test rejects.

```python
def a2(zs):                           # Anderson-Darling A2 for sorted standardised values, rows
    nn = zs.shape[1]; p = stats.norm.cdf(zs); i = np.arange(1, nn + 1)
    return -nn - np.mean((2 * i - 1) * (np.log(p) + np.log(1 - p[:, ::-1])), axis=1)

def ks(zs):
    nn = zs.shape[1]; p = stats.norm.cdf(zs); i = np.arange(1, nn + 1)
    return np.maximum((i / nn - p).max(1), (p - (i - 1) / nn).max(1))

def std_sorted(s):                    # fit mean and sd on every row, then standardise: the refit
    return np.sort((s - s.mean(1, keepdims=True)) / s.std(1, ddof=1, keepdims=True), axis=1)

z0 = std_sorted(x[None, :])
sims = std_sorted(np.random.default_rng(1).normal(size=(20000, n)))
a_obs, k_obs = a2(z0)[0], ks(z0)[0]
p_a, p_k = (a2(sims) >= a_obs).mean(), (ks(sims) >= k_obs).mean()
naive = stats.kstest(x, stats.norm(mu, x.std(ddof=1)).cdf)
print(f"Shapiro-Wilk p = {stats.shapiro(x).pvalue:.2f}")
print(f"KS = {k_obs:.3f}: naive p = {naive.pvalue:.2f}, bootstrap p = {p_k:.2f} | Anderson-Darling A2 = {a_obs:.3f}, bootstrap p = {p_a:.2f}")
crit_a, crit_k = np.quantile(a2(sims), .95), np.quantile(ks(sims), .95)
print(f"95% critical values at n = {n}: A2 {crit_a:.2f}, KS {crit_k:.3f}")
```

```python
def power(draw, B=6000, seed=2):
    s = np.random.default_rng(seed)
    out = {}
    z = std_sorted(draw(s, (B, n)))
    out["Shapiro-Wilk"] = np.mean([stats.shapiro(r).pvalue < .05 for r in z[:2000]])
    out["Anderson-Darling"] = (a2(z) > crit_a).mean()
    out["KS"] = (ks(z) > crit_k).mean()
    return out

alts = {"normal (the null)": lambda s, sh: s.normal(size=sh),
        "gamma, skewness 1": lambda s, sh: s.gamma(4, size=sh),
        "lognormal, sigma 0.5": lambda s, sh: s.lognormal(0, .5, size=sh),
        "Student t, 3 df": lambda s, sh: s.standard_t(3, size=sh),
        "uniform": lambda s, sh: s.uniform(size=sh)}
pw = pd.DataFrame({k: power(f) for k, f in alts.items()}).T
print((100 * pw).round(0).astype(int).rename_axis("true distribution, n = 19").to_string())
q10 = {"normal": -z90, "gamma, skewness 1": (stats.gamma.ppf(.10, 4) - 4) / 2, "lognormal, sigma 0.5": None}
sk = stats.lognorm(.5); q10["lognormal, sigma 0.5"] = (sk.ppf(.10) - sk.mean()) / sk.std()
print("P90 position in standard deviations from the mean:", {k: round(v, 3) for k, v in q10.items()})
print("P90 with our mean and sd under each:", {k: round(mu + v * sd) for k, v in q10.items()})
```

```python hide
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
zz = np.sort((x - mu) / sd); th = stats.norm.ppf((np.arange(1, n + 1) - .5) / n)
env = np.quantile(sims, [.025, .975], axis=0)
ax[0].fill_between(th, env[0], env[1], color=C.blue, alpha=.18, label="95% of normal samples of 19")
ax[0].plot(th, zz, "o", color=C.orange, label="yearly totals")
ax[0].plot(th, th, color=C.muted, lw=1)
ax[0].set_xlabel("normal quantile"); ax[0].set_ylabel("standardised yearly total")
ax[0].set_title("The 19 totals sit inside the band"); ax[0].legend(loc="upper left")
cols = [C.blue, C.orange, C.green]
pw2 = pw.drop(index="normal (the null)")
xx = np.arange(len(pw2))
for j, (c, col) in enumerate(zip(pw2.columns, cols)):
    ax[1].bar(xx + (j - 1) * .27, 100 * pw2[c], .27, color=col, label=c)
ax[1].set_xticks(xx, [s.replace(", ", "\n") for s in pw2.index]); ax[1].set_ylabel("chance the test rejects (%)")
ax[1].set_ylim(0, 100); ax[1].axhline(5, color=C.muted, lw=1)
ax[1].set_title("With 19 points, a wrong shape usually passes"); ax[1].legend()
plt.show()
```

Even a lognormal with a skewness near 1.75 is caught only about half the time, a gamma with skewness 1 about a quarter of the time. This is the low power of a small sample: not rejected is not correct. The useful question is whether the choice changes the decision. Under the three shapes the P90 comes out at 1576 (normal), 1584 (gamma) and 1591 (lognormal): a difference of under 1%, far smaller than the 28 kWh/kWp bootstrap uncertainty. So for P90 the normal assumption is acceptable, not because we proved it, but because the alternatives do not matter. For P99 the same exercise would give a wider spread and you should repeat it.

## A next-day model, and why the weather forecast is the whole game

A grid operator or a plant with storage needs tomorrow's energy. Let $k_d = E_d / E^{\mathrm{clear}}_d$ be the day's energy divided by a clear-day envelope, here the 90th percentile of that calendar day over 2005-2020 (smoothed). Fit on 2005-2020 and test on 2021-2023, 1095 days. Mean daily energy in the test is 4.58 kWh/kWp with an sd of 1.05.

```python
pv["day"] = pv.local.dt.normalize()
dd = pv.groupby("day").agg(e=("kwh", "sum"), g=("irradiance", "sum")).reset_index()
dd["doy"] = dd.day.dt.day_of_year.clip(upper=365); dd["year"] = dd.day.dt.year
tr = dd[dd.year <= 2020]

def smooth(s, w=15):                          # circular moving average over day of year
    v = s.reindex(range(1, 366)).interpolate().to_numpy()
    return pd.Series(np.convolve(np.r_[v[-w:], v, v[:w]], np.ones(2 * w + 1) / (2 * w + 1), "valid"), index=range(1, 366))

env = smooth(tr.groupby("doy").e.quantile(.9))     # a clear-day envelope
clim = smooth(tr.groupby("doy").e.mean())
dd["env"], dd["clim"] = dd.doy.map(env), dd.doy.map(clim)
dd["k"] = dd.e / dd.env
dd["k1"], dd["k7"] = dd.k.shift(1), dd.k.rolling(7).mean().shift(1)
dd["persist"] = dd.e.shift(1)
dd = dd.dropna().reset_index(drop=True)
tr, te = dd[dd.year <= 2020], dd[dd.year >= 2021]
A = np.column_stack([np.ones(len(tr)), tr.k1, tr.k7]); coef, *_ = np.linalg.lstsq(A, tr.k, rcond=None)
te = te.assign(model=te.env * (np.column_stack([np.ones(len(te)), te.k1, te.k7]) @ coef))
mae = {name: np.abs(te.e - te[col]).mean() for name, col in [("climatology (mean of that calendar day)", "clim"), ("persistence: today = yesterday", "persist"), ("climatology + yesterday and last week", "model")]}
print({k: round(v, 3) for k, v in mae.items()}, "kWh/kWp per day, test 2021-2023,", len(te), "days")
print("regression k = %.2f + %.2f k1 + %.2f k7" % tuple(coef), "| daily energy mean", round(te.e.mean(), 2), "sd", round(te.e.std(), 2))
base = mae["climatology (mean of that calendar day)"]
print({k.split(" (")[0].split(":")[0]: f"{100 * (1 - v / base):.0f} %" for k, v in mae.items()}, "skill against climatology")
# an oracle: what we would get if tomorrow's radiation were known
wd = wx.assign(day=(wx.ts - pd.Timedelta(hours=7)).dt.normalize())     # hour ending at ts covers ts-1h, local day = UTC-6
wd = wd.groupby("day").shortwave_radiation.sum().div(1000).rename("ghi").reset_index()
o = dd.merge(wd, on="day")
oa, ob = o[o.year <= 2021], o[o.year >= 2022]
c2 = np.polyfit(oa.ghi, oa.e, 1)
print("if tomorrow's horizontal radiation were known: MAE", round(np.abs(ob.e - np.polyval(c2, ob.ghi)).mean(), 3),
      "against climatology", round(np.abs(ob.e - ob.clim).mean(), 3), "on", len(ob), "days (2022-2023)")
```

Mean absolute error in kWh/kWp per day: climatology (the mean of that calendar day) 0.785, persistence 0.681, and the regression $k = 0.32 + 0.46\,k_1 + 0.16\,k_7$ on yesterday and the last week 0.642. That is 13% and 18% better than climatology. Weather persistence has a modest effect: tomorrow resembles today only a little.

The last line asks what a perfect forecast of tomorrow's horizontal radiation would give, using the Open-Meteo values of 2022-2023 as that forecast. The mean absolute error falls to 0.634 against 0.794 for climatology. That is only 20% better, and it is not a limit of the idea: it is the disagreement from the previous section. A real forecast would be an independent product, and its skill would be tested on data it never saw. Reanalysis values are not forecasts: they contain the observations that arrived later, so using them as tomorrow's weather is a leak.

## Payback, with the assumptions written down

A payback calculation is a function of numbers that are not in the data. The code puts every one of them at the top. The assumptions (mine, replace them): installed cost USD 1000 per kWp, each kWh saves USD 0.12, degradation 0.5% per year, operation and maintenance 1% of the cost each year, discount rate 8%, 25 years.

```python
def payback(capex, e1, price, degr=0.005, om=0.01, years=25, rate=0.08):
    """Years until cumulative savings cover capex (linear inside the year), and NPV over the horizon. Per kWp."""
    t = np.arange(1, years + 1)
    cash = e1 * (1 - degr) ** (t - 1) * price - om * capex
    cum = np.cumsum(cash)
    hit = np.argmax(cum >= capex) if (cum >= capex).any() else None
    pb = np.inf if hit is None else hit + (capex - (cum[hit - 1] if hit else 0)) / cash[hit]
    return pb, np.sum(cash / (1 + rate) ** t) - capex

capex, price = 1000, 0.12
rows = {"P50": mu, "P90 (normal)": p90n, "worst year seen": x.min(), "best year seen": x.max()}
tab = pd.DataFrame({k: payback(capex, v, price) for k, v in rows.items()}, index=["payback (years)", "NPV (USD per kWp)"]).T
print(f"assumptions: capex USD {capex}/kWp, savings USD {price}/kWh, degradation 0.5 %/year, O&M 1 % of capex per year, discount 8 %, 25 years")
print(tab.round(1).to_string())
sens = pd.DataFrame({f"capex {c}": {f"price {p}": round(payback(c, mu, p)[0], 1) for p in (0.08, 0.12, 0.16)} for c in (800, 1000, 1200)})
print(sens.to_string())
```

Payback is 5.4 years at the P50 yield and 5.7 years at the P90, with an NPV of USD 914 and USD 832 per kWp. The worst year seen (1527) gives 5.8 and the best 5.0. The weather matters little here. Price and cost matter a lot: the grid of the last table runs from 3.2 to 10.3 years. Tell the owner to spend their time on the tariff and the quote, not on the nineteenth decimal of the irradiance.

## Exercises

Exercise 16.1. Write `annual_yield(ts, power_w, kwp=1.0)`: the yearly energy in kWh per kWp, as a pandas Series indexed by calendar year, from hourly mean power in W.

```python exercise=16.1
def annual_yield(ts, power_w, kwp=1.0):
    """Energy per calendar year, kWh per kWp, from hourly mean power in W."""
    raise NotImplementedError
```

```python check=16.1
import numpy as np, pandas as pd
ts = pd.date_range("2020-01-01 00:30", "2021-12-31 23:30", freq="h")
r = annual_yield(pd.Series(ts), np.full(len(ts), 1000.0), kwp=2.0)
assert abs(r.loc[2020] - 8784 / 2) < 1e-6 and abs(r.loc[2021] - 8760 / 2) < 1e-6, "1000 W for every hour of 2 kWp is 0.5 kWh per kWp per hour; 2020 has 8784 hours"
assert list(r.index) == [2020, 2021]
print("16.1 correct")
```

```python solution=16.1
def annual_yield(ts, power_w, kwp=1.0):
    s = pd.Series(np.asarray(power_w, dtype=float) / 1000 / kwp, index=pd.DatetimeIndex(ts))
    return s.groupby(s.index.year).sum()
```

Exercise 16.2. Write `p_level(totals, p)`: the yield exceeded with probability `p` (so `p = 0.9` is the P90), using a normal curve with the sample sd (ddof 1).

```python exercise=16.2
def p_level(totals, p):
    """Normal-theory level exceeded with probability p."""
    raise NotImplementedError
```

```python check=16.2
import numpy as np
x = np.array([1500., 1600., 1700., 1650., 1550.])
assert abs(p_level(x, 0.5) - 1600) < 1e-9, "P50 is the mean"
assert abs(p_level(x, 0.9) - (1600 - 1.2815516 * x.std(ddof=1))) < 1e-4, "P90 is mean minus 1.2816 sd, ddof=1"
assert p_level(x, 0.99) < p_level(x, 0.9), "a higher exceedance probability is a lower level"
print("16.2 correct")
```

```python solution=16.2
def p_level(totals, p):
    x = np.asarray(totals, float)
    return x.mean() + stats.norm.ppf(1 - p) * x.std(ddof=1)
```

Exercise 16.3. Write `perf_ratio(energy_kwh, irradiation_kwh_m2, kwp=1.0)`.

```python exercise=16.3
def perf_ratio(energy_kwh, irradiation_kwh_m2, kwp=1.0):
    """Performance ratio of a plant of kwp kWp."""
    raise NotImplementedError
```

```python check=16.3
assert abs(perf_ratio(1643, 2164, 1) - 0.7592) < 1e-3
assert abs(perf_ratio(8215, 2164, 5) - 0.7592) < 1e-3, "energy must be divided by kwp"
print("16.3 correct")
```

```python solution=16.3
def perf_ratio(energy_kwh, irradiation_kwh_m2, kwp=1.0):
    return energy_kwh / (kwp * irradiation_kwh_m2)
```

Exercise 16.4. Write `temp_coefficient(tcell, ratio)`: the slope of `ratio` against `tcell`, as a percentage of the fitted ratio at 25 degC, per degC.

```python exercise=16.4
def temp_coefficient(tcell, ratio):
    """Relative slope in % per degC at 25 degC, by straight-line least squares."""
    raise NotImplementedError
```

```python check=16.4
import numpy as np
t = np.linspace(20, 60, 50)
assert abs(temp_coefficient(t, 0.85 * (1 - 0.004 * (t - 25))) + 0.4) < 1e-6, "a line losing 0.4 % per degC from 25 degC"
rng = np.random.default_rng(0)
assert abs(temp_coefficient(t, 0.8 * (1 - 0.005 * (t - 25)) + rng.normal(0, 1e-3, 50)) + 0.5) < 0.05
print("16.4 correct")
```

```python solution=16.4
def temp_coefficient(tcell, ratio):
    slope, icpt = np.polyfit(tcell, ratio, 1)
    return 100 * slope / (icpt + 25 * slope)
```

Exercise 16.5. Write `payback_years(capex, annual_kwh, price, degr=0.005)`: years until cumulative savings cover the capex, with linear interpolation inside the year. Ignore maintenance and discounting. Return `inf` if it never happens in 40 years.

```python exercise=16.5
def payback_years(capex, annual_kwh, price, degr=0.005):
    """Years to recover capex from savings annual_kwh * price, falling by degr per year."""
    raise NotImplementedError
```

```python check=16.5
import numpy as np
assert abs(payback_years(1000, 1000, 0.5, 0.0) - 2.0) < 1e-9, "500 per year recovers 1000 in 2 years"
assert abs(payback_years(750, 1000, 0.5, 0.0) - 1.5) < 1e-9, "interpolate inside the year"
a = payback_years(1000, 1000, 0.5, 0.05)
assert 2.0 < a < 2.2, "degradation lengthens the payback a little"
assert payback_years(1e6, 1000, 0.1) == np.inf, "never pays back"
print("16.5 correct")
```

```python solution=16.5
def payback_years(capex, annual_kwh, price, degr=0.005):
    t = np.arange(1, 41)
    cash = annual_kwh * price * (1 - degr) ** (t - 1)
    cum = np.cumsum(cash)
    if cum[-1] < capex:
        return np.inf
    k = int(np.argmax(cum >= capex))
    return k + (capex - (cum[k - 1] if k else 0)) / cash[k]
```

## What a company would ask

**"Give us the P50 and P90 for our 800 kWp roof."** A good answer multiplies the per-kWp numbers by 800, states the data source and the period, adds the losses the simulation does not contain (soiling, inverter and grid downtime, any shading) as explicit percentages, and gives the P90 with its interval. It says the interval comes from 19 years of a model and not from measurements.

**"Can we trust ERA5 radiation?"** A good answer says that it is a model of the atmosphere, that its error on cloudy days is largest, and that two ERA5-based products disagreed on daily sums here. It proposes a year of on-site data and a correction factor, and says what that factor would change.

**"Will it pay back in under six years?"** A good answer gives the payback as a table against price and cost, as above, and says which of the two inputs the company can check this week.

## Interview

**What is the difference between P50 and P90?**

::: details Answer
P50 is the yield exceeded in half of the years, P90 the yield exceeded in nine years of ten, so it is the 10th percentile of yearly energy. A bank sizes debt on P90 because it must be repaid in the bad years too.
:::

**A test says the yearly totals are normal, p = 0.7. Is the normal P90 right?**

::: details Answer
No conclusion follows from that p-value. With 19 points a skewed alternative passes the test more than half the time. What can be said is that the plausible alternatives move the P90 by under 1%, so the choice does not matter for P90.
:::

**Why do you refit the parameters inside the bootstrap when testing for normality?**

::: details Answer
The fitted mean and sd were chosen to follow this sample, so the sample looks closer to the curve than a fresh one would. The null distribution must include that effect, and the only way to include it is to fit again on every simulated sample.
:::

## Take it further

Replace the flat 14% loss with a modelled one: soiling (a dry, dusty city, so assume a rate and washing dates), inverter clipping with a DC to AC ratio of 1.2, and hourly temperature. Report how the P50 changes. Then ask what two years of inverter data would do to the uncertainty.

- Duffie and Beckman, *Solar Engineering of Thermal Processes*, Wiley.
- PVGIS user manual, European Commission Joint Research Centre (online).
