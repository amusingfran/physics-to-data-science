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

A food factory in Monterrey is considering rooftop solar and needs to decide how much it can borrow. Loan payments continue in cloudy years. The lender wants a typical year and a low-yield year for its planning. The factory also wants to know whether tomorrow's production is predictable and how long the investment would take to recover.

Start with energy generated per unit of installed capacity. That ratio lets you compare roofs of different sizes. Estimating the bill saving takes another step because the value of a unit of electricity can depend on when the factory uses it. By the end you can

- compute specific yield and performance ratio from hourly values,
- estimate a low annual yield and show how uncertain it is,
- compare next-day forecasts using only information available when they are issued,
- calculate payback and discounted value under stated price and cost assumptions.

Review [least squares](03-least-squares-nist.html), [power and refitted tests](04-goodness-of-fit-1.html), and [time-based forecast evaluation](12-forecasting-load.html).

## The data

Both files have one row per hour. PVGIS simulates a 1 kWp array. **kWp**, or kilowatt-peak, measures rated power under reference sunlight of 1 kW/m² and cell temperature of 25 °C. Open-Meteo supplies hourly weather. Both use ERA5 **reanalysis**, a reconstruction of past weather that combines measurements with an atmospheric model.

| Table | Time stamp in UTC | What to inspect |
|---|---|---|
| `pv` | Middle of the hour | Simulated power in W, sunlight on the tilted array in W/m², air temperature and wind |
| `wx` | End of the hour for the accumulated radiation interval | Horizontal sunlight and weather near the same site |

Read both tables. The `.dt` accessor exposes calendar quantities on a pandas time column. Use it to inspect the minute of the PV timestamp and count hours per year.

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

The PV simulation covers 2005–2023, while the weather file covers 2019–2025. The hourly counts include leap days. Half the PV hours have zero power, consistent with nighttime. These are simulations and weather estimates. An inverter or radiation sensor at the site would provide an independent observation.

## Watts, kilowatt-hours and kWh per kWp

How much energy does one row represent? In exercise 16.1 an hour averaging 1,000 W on a 2 kWp system contributes $(1000/1000)\times1/2=0.5$ kWh/kWp. Two such hours contribute 1 kWh/kWp.

For each interval, the **specific yield** is $Y=(P/1000)\Delta t/S$, where $P$ is average power in W, $\Delta t$ is interval length in hours, and $S$ is rated power in kWp. Sum these row values for the year. To scale a suitable per-kWp model to the same design at 5 MWp, multiply by 5,000. **Capacity factor** divides energy by the amount that continuous rated power would deliver over the same period.

Convert power to energy first. Group annual totals by UTC year. Make a separate local timestamp by subtracting six hours, a fixed standard-time clock with no daylight saving. The monthly summary here groups by local month within UTC year. Daily forecasting below uses local dates throughout.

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

The mean annual yield is 1,643 kWh/kWp. Dividing by the approximate average hours in a year gives a capacity factor of 0.187, or 18.7% of continuous rated output. This puts time-averaged use of rated capacity on a common scale across plant types.

Plot the power by local time for several months and the spread of monthly totals across years. The vertical bars span the 5th to 95th percentiles of each month's totals.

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

March has the tallest average daytime hump in the plot. Monthly totals have substantial year-to-year ranges even though their typical values are similar across months. Annual yields range from 1,527 kWh/kWp in 2015 to 1,775 in 2011. Use annual totals for annual loan scenarios, and keep monthly totals for seasonal cash planning.

**Quick check.** Would the same watts-to-energy calculation work for data recorded every half hour?

::: details Answer
Include the half-hour duration. Dividing watts by 1,000 converts to kW. Multiplying by the duration converts kW to kWh.
:::

## Performance, temperature and the weather inputs

### Performance ratio and the temperature loss

How much of the reference output does the simulated plant deliver at the sunlight it receives? **Irradiance** is incoming power per area. **Irradiation** integrates that rate over time. Use irradiation on the tilted panel plane for the **performance ratio**, which compares specific yield with equivalent hours of reference sunlight.

$$
\mathrm{PR}=\frac{E/S}{H/I_{\mathrm{ref}}}.
$$

Here $E$ is delivered energy, $S$ is rated capacity, $H$ is panel-plane irradiation in kWh/m², and $I_{\mathrm{ref}}=1$ kW/m². For $E=3$ kWh, $S=2$ kWp and $H=2$ kWh/m², specific yield is $3/2$ and reference sunlight gives $2/1$ equivalent hours. The ratio is $0.75$.

To isolate the modelled effect of temperature, look at power divided by irradiance during bright hours. The **cell temperature** is estimated from air temperature, sunlight and wind. Use a regression, a fitted relationship with multiple inputs, to compare temperatures while holding irradiance fixed.

::: details Going deeper
The Faiman model estimates temperature as air temperature plus irradiance divided by $26.9+6.2u$, where $u$ is wind speed in m/s. These coefficients are assumed. An alternative module or mounting design can change the result. The regression uses a constant, estimated cell temperature and irradiance as its design matrix columns. It computes the coefficient standard errors from the ordinary least-squares covariance formula in [Chapter 3](03-least-squares-nist.html). Those standard errors describe scatter under the regression assumptions.
:::

Compute the ratio by year, fit on rows above 600 W/m², and divide the temperature coefficient by the fitted ratio at 25 °C and 800 W/m². This expresses the slope as a percentage of the reference ratio. The last calculation compares total output with modelled output if the cells were held at the reference temperature.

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

The mean performance ratio is 0.76, ranging from 0.753 to 0.764 in the annual printout. PVGIS already includes a flat 14% system loss, so the corresponding loss-only reference is 0.86. Temperature and a low-light penalty contribute to the remaining gap.

The regression estimates a decrease of 0.447% per degree, comparable to about 0.4% per degree on typical silicon-module datasheets. The printed standard error of 0.0003% per degree comes from fitting simulated responses. Field uncertainty also includes weather and module assumptions. The energy-weighted cell temperature is 41.3 °C, and the estimate of heat-related yield loss is 7.5% relative to cells held at the reference temperature.

Group bright hours into temperature intervals and compare their mean power-to-irradiance ratio with the line evaluated at mean irradiance.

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

The downward slope shows how simulated hot cells convert less power per unit of sunlight. The grouped means can also reflect changes in irradiance across temperature bins.

**Quick check.** A colleague divides the yield by horizontal irradiation. Is that the performance ratio above?

::: details Answer
Use irradiation on the tilted plane. The horizontal denominator also folds the geometry of the array into the ratio.
:::

### Reanalysis against reanalysis

What does agreement between two sources establish? PVGIS has no satellite-based series for Mexico in this service. Both files use ERA5, so this comparison checks clocks and processing. Independent validation requires a different measurement source.

Match the middle-of-hour stamp to the end-of-hour stamp before joining. A PV stamp of 12:30 and a weather stamp of 13:00 describe 12:00–13:00 UTC. For local days, subtract six hours and move the end stamp back into its covered hour. For example, an interval ending at 06:00 UTC belongs to the previous local day.

Try a shift in either direction and compare correlations, which measure linear co-movement. Sum each source by year and by local day. Compare paired air temperatures too.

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

| Check | Result |
|---|---|
| Hourly, −1 h test shift | 0.865 correlation |
| Hourly, aligned | 0.953 correlation |
| Hourly, +1 h test shift | 0.936 correlation |
| Daily sums, 1,826 days | 0.748 correlation |
| Tilted versus horizontal annual irradiation | About 12–15% higher on the tilted plane |
| Open-Meteo minus PVGIS temperature | Mean 1.90 °C, standard deviation 1.89 °C |

The aligned hours agree most closely. A south-facing 25° tilt is consistent with the larger panel-plane total. Shared day and night cycles raise the hourly correlation even when cloud estimates disagree at daily scale. For the UTC day of 7 March 2021, the original comparison recorded 3,838 Wh/m² on the panel plane and 2,132 Wh/m² on the horizontal. The source and geometry both differ.

A **pyranometer** measures incoming radiation. Use one on the panel plane for at least a full year, or use inverter energy logs as a proxy with plant losses included. **Measure–correlate–predict** uses overlapping site measurements to adjust the long weather history. For example, compare monthly totals, apply the observed-to-model ratio, and keep the residual scatter as an uncertainty. The short site record anchors the level. The longer record still supplies the variation between years.

## Annual yield and the P90

### One year, nineteen years, and the P90

Which side of the distribution matters to the lender? Imagine ten equally likely years ordered from lowest to highest yield, with the first three at 1,500, 1,550 and 1,600 kWh/kWp. A threshold between the lowest two is exceeded in nine of the ten years. The **P90** is the yield exceeded with probability 90%, so it is the lower 10th percentile. The **P50** is exceeded in half of years, so it is the median.

Estimate the lower percentile from the sorted observations (**empirical percentile**) or from a fitted probability curve. For a normal curve the P90 estimate is $\hat\mu-z_{0.90}s$. Here $\hat\mu$ is the sample mean, $s$ is the sample standard deviation, and $z_{0.90}=1.2816$ is the standard normal's 90th percentile. With mean 1,600 and spread 50, subtracting $1.2816\times50$ gives about 1,536 kWh/kWp.

Compute both estimates. `ddof=1` divides the variance by $n-1$ for $n$ annual totals. `isf` returns the value with the requested probability above it. To see how much the fitted P90 changes with the sample, draw rows of years with replacement and recompute the P90 on each row. This [percentile bootstrap](02-probability-by-simulation.html) treats years as interchangeable repeats.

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

| Annual quantity | Result (kWh/kWp unless noted) |
|---|---:|
| Mean and sample median | 1,643 and 1,646 |
| Standard deviation | 52.6, or 3.2% of the mean |
| Normal P90 | 1,576, or 4.1% below the mean |
| Empirical P90 | 1,590 |
| Bootstrap 90% interval for normal-theory P90 | 1,551 to 1,607 |
| Normal-theory 95% interval for the standard deviation | 39.7 to 77.8 |
| 95% confidence half-width for the mean | 25 |

The P90 interval spans about 56 kWh/kWp, or a half-width of about 28. It describes sampling variation of the estimated level under the analysis assumptions. It leaves out site measurement error and future changes in climate or equipment.

The fitted trend is 0.66 kWh/kWp per year with a standard error of 2.26 in the same units. With $p=0.77$, the data give little evidence of a linear trend and allow slopes in either direction.

::: details Going deeper
Under independent normal sampling, the relative standard error of $s$ is approximately $1/\sqrt{2(n-1)}$, about 17% for these data. The normal P90 includes this estimate multiplied by the normal cutoff as well as uncertainty in the mean. The printed intervals for the standard deviation and mean use chi-square and Student t references, respectively.
:::

**Quick check.** Which value is lower, P90 or P99?

::: details Answer
P99. A lower energy threshold is exceeded more often.
:::

### Can the normal curve support the decision?

Recall [goodness of fit for a fitted distribution](05-goodness-of-fit-2.html). The KS statistic measures the largest difference between cumulative probabilities in the sample and model. Anderson–Darling gives more weight to the tails. Shapiro–Wilk measures how well ordered observations align with the pattern expected under normal sampling. Their p-values describe extremeness under the reference model, with small values raising evidence of misfit.

With only 19 annual totals, refit the simulated samples just as you fit the observed values. For the KS and Anderson–Darling checks, standardise each row by its own mean and standard deviation, then sort it. The observed row uses the same procedure. `x[None, :]` makes the annual series a one-row array.

::: details Going deeper
The test functions operate on all simulated rows at once. Their normal CDF values are computed at each sorted observation. KS compares them with both sides of each empirical jump. Anderson–Darling pairs the low-tail probabilities with reversed high-tail probabilities and uses logs to emphasise extreme ranks.
:::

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

| Test | Statistic | p-value |
|---|---:|---:|
| Shapiro–Wilk | See test definition | 0.67 |
| KS with naive fixed-curve reference | 0.113 | 0.95 |
| KS with refit | 0.113 | 0.74 |
| Anderson–Darling with refit | 0.335 | 0.48 |

The naive KS reference gives the fitted sample an advantage because it leaves the reference curve fixed. With refitting, the simulated 95th-percentile cutoffs are 0.196 for KS and 0.72 for Anderson–Darling. The observed statistics do not reach those cutoffs. To judge what that tells you, ask how often these tests can detect departures you care about.

**Power** is the rejection probability for a specified alternative. Simulate samples of the observed length from several shapes, fit and test each, and count rejections. Standardising within rows makes the simulated tests about shape. The gamma and lognormal are right-skewed, with longer upper tails. The Student t example is symmetric with heavier tails, and the uniform has bounded support and constant density. Also compute the P90 of selected shapes at the same mean and spread as the observed totals.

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

Read the normal row as the simulated false rejection rate, close to 5%. For the gamma with skewness 1, Shapiro–Wilk and Anderson–Darling flag only about a quarter of samples. Shapiro–Wilk flags about half of the lognormal samples, even though this alternative has skewness near 1.75. Skewness measures distribution asymmetry on a standardised scale.

Plot the ordered observed values against normal quantiles in a **QQ plot** and compare test rejection rates. The shaded band covers the middle 95% of simulated values at each separate rank. It is a pointwise reference.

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

The observed values sit inside the displayed band, and the power bars explain why that can happen under a wrong shape too.

| Shape at the observed mean and spread | Lower-tail position in standard deviations | P90 (kWh/kWp) |
|---|---:|---:|
| Normal | −1.282 | 1,576 |
| Gamma | −1.128 | 1,584 |
| Lognormal | −1.004 | 1,591 |

The range across these shapes is under 1% of the estimated yield, smaller than the bootstrap half-width. That comparison supports the normal curve as a working choice for this P90 among the tested shapes. A more extreme P99 requires a separate sensitivity check because the models can diverge farther in the tail.

## A next-day model, and why the weather forecast is the whole game

If tomorrow is usually sunnier than today because of season, how much can today's weather help? First account for the seasonal pattern. **Climatology** forecasts the historical mean for that calendar day. **Persistence** forecasts yesterday's energy. For the model, also estimate a clear-day envelope from past upper-percentile energy and divide by it to compare days across seasons.

Suppose yesterday produced 3 kWh/kWp with envelope 5. Its normalised yield is $3/5=0.6$. If you predicted a normalised yield of 0.6 for tomorrow with envelope 4, the energy forecast would be $0.6\times4=2.4$ kWh/kWp.

Write $k_d=E_d/E_d^{\mathrm{clear}}$, with daily energy $E_d$ and envelope $E_d^{\mathrm{clear}}$. The envelope is the smoothed historical 90th percentile for that day of year. Fit a least-squares line for $k_d$ using yesterday's $k_1$ and the mean $k_7$ of the previous seven days. Multiply by tomorrow's envelope to recover the forecast in energy units.

::: details Going deeper
Estimate the day-of-year curves from training years only. The original comparison clips day 366 to 365. This combines two December dates in leap years and shifts the matching dates after February. It also keeps partial days at the file edges. It pads each curve with days from the other end before averaging neighbouring values, so the smoothing window wraps at New Year.
:::

Aggregate by local date and build the lagged inputs. `shift(1)` moves past values to the row you are predicting. Train on 2005–2020 and evaluate on 2021–2023 with **mean absolute error** (MAE), the mean magnitude of the per-day misses. As a separate retrospective experiment, estimate error if you could use the future day's reanalysis irradiation. This uses a later training cutoff and should be read against its own climatology baseline.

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

| Forecast, 1,095 test days | MAE (kWh/kWp per day) | Improvement over climatology |
|---|---:|---:|
| Climatology | 0.785 | 0% |
| Persistence | 0.681 | 13% |
| Lagged regression | 0.642 | 18% |

The daily test yields have mean 4.58 and standard deviation 1.05 kWh/kWp. The fitted relationship is $k=0.32+0.46k_1+0.16k_7$. The previous day's normalised yield gets the larger coefficient.

Using the later Open-Meteo reanalysis gives MAE 0.634 against 0.794 for climatology on the 2022–2023 subset, about a 20% improvement. This retrospective input differs from panel-plane irradiation and cannot establish how a genuine weather forecast would perform. Reanalysis uses later observations. Using those values at forecast time would be **leakage**, the use of information unavailable when the prediction must be made.

### Would a consistent calendar change the comparison?

Repeat the lagged forecast with complete local dates only. This example uses a fixed offset, so each complete date has 24 hourly readings. Map each month and day to the leap year 2000 to keep March aligned across years. Compute the lags on the complete sequence before taking the test period.

```python
def aligned_check(frame):
    daily = frame.groupby("day").kwh.agg(["sum", "count"])
    energy = daily.loc[daily["count"] == 24, "sum"]
    assert energy.index.to_series().diff().dropna().eq(pd.Timedelta(days=1)).all()
    key = pd.Series(energy.index.map(lambda d: d.replace(year=2000).dayofyear), index=energy.index)
    train = energy.index.year <= 2020
    profile = energy[train].groupby(key[train])
    def curve(s):
        values = s.reindex(range(1, 367)).interpolate().to_numpy()
        wrapped = np.pad(values, 15, mode="wrap")
        return key.map(pd.Series(np.convolve(wrapped, np.ones(31)/31, "valid"), index=range(1,367)))
    envelope = curve(profile.quantile(.9))
    ratio = energy / envelope
    design = pd.DataFrame({"offset": 1., "lag": ratio.shift(), "week": ratio.shift().rolling(7).mean()})
    fit = train & design.notna().all(axis=1)
    weights = np.linalg.lstsq(design[fit], ratio[fit], rcond=None)[0]
    predictions = pd.DataFrame({"calendar": curve(profile.mean()), "previous": energy.shift(),
                                "lagged": envelope * (design @ weights)})
    return (~train).sum(), predictions.sub(energy, axis=0).abs()[~train].mean().round(3)
print(aligned_check(pv))
```

There are 1,094 complete test days. The lagged model still gives 0.642 kWh/kWp per day at this precision. Compare the three errors in kWh/kWp per day with the earlier table. Small differences can disappear at the displayed precision. Use the aligned calculation for calendar comparisons.

**Quick check.** Could you issue the retrospective model's prediction tomorrow morning as written?

::: details Answer
The reanalysis for tomorrow is only available later. For a deployable model, use weather forecasts as they were issued at the decision time and evaluate on later dates.
:::

## Payback, with the assumptions written down

**Payback** is how long cumulative net savings take to cover the initial installed cost, also called capital expenditure or capex. If the upfront cost is USD 750 and the system saves USD 500 each year, there is USD 250 left after the first year. At the same rate, break-even is $1+250/500=1.5$ years.

**Net present value** (NPV) counts all future net savings in today's dollars, then subtracts the initial cost. At an 8% discount rate a USD 108 payment in one year has present value $108/1.08=100$ dollars. In the model,

$$
C_t=Y_1(1-d)^{t-1}p-mK,
\qquad
\mathrm{NPV}=\sum_{t=1}^{T}\frac{C_t}{(1+r)^t}-K.
$$

Here $Y_1$ is first-year yield per kWp, $p$ is savings per kWh, $d$ is the annual fractional decline in yield, and $K$ is installed cost per kWp. The annual operations and maintenance cost is $mK$. The discount rate is $r$, and $T$ is the number of years evaluated.

| Scenario input | Assumed value |
|---|---:|
| Installed cost | USD 1,000/kWp |
| Savings rate | USD 0.12/kWh |
| Annual yield degradation | 0.5% |
| Annual operations and maintenance | 1% of installed cost |
| Discount rate | 8% |
| Horizon | 25 years |

Accumulate the yearly cash flows with `np.cumsum`. In the first year where cumulative savings cover cost, divide the shortfall entering that year by its savings. Payback interpolates within that year. Next change the installed cost and the savings per kWh to see which combinations cross the owner's deadline.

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

| First-year yield scenario | Payback (years) | NPV (USD/kWp) |
|---|---:|---:|
| Normal-model P50 (the mean) | 5.4 | 914.4 |
| Normal-model P90 | 5.7 | 831.5 |
| Worst year seen | 5.8 | 771.9 |
| Best year seen | 5.0 | 1,076.0 |

The P90 row starts a multi-year scenario at the low annual yield and then applies degradation. It gives a conditional payback, with no probability attached to the payback itself.

The tariff and cost grid spans 3.2 to 10.3 years. At the baseline cost, changing the assumed savings rate from USD 0.12 to USD 0.08 per kWh takes payback from 5.4 to 8.4 years. This can change an under-six-year decision even with the same weather assumptions.

**Quick check.** Two projects recover cost in the same year. Can one have a higher NPV?

::: details Answer
Yes. Savings after payback still contribute to NPV, and the timing of each payment affects its value.
:::

### Before you practise

Convert each hour to energy and divide by rated power. Use tilted-plane irradiation for PR. Read P90 in the lower tail and report sampling uncertainty. Keep forecasts time-ordered. State cost and tariff assumptions next to payback.

| If the decision is about | Use |
|---|---|
| A low annual yield | P90 plus an interval and a shape sensitivity check |
| Tomorrow's schedule | Held-out forecast error with inputs available at issue time |
| Recovering cash versus valuing the project | Payback and discounted NPV |

## Exercises

Exercise 16.1. Write `annual_yield(ts, power_w, kwp=1.0)`: the yearly energy in kWh per kWp, as a pandas Series indexed by calendar year, from hourly mean power in W. Use the calendar year of each supplied timestamp and include every hour in the group.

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

Exercise 16.2. Write `p_level(totals, p)`: the yield exceeded with probability `p` (so `p = 0.9` is the P90), using a normal curve with the sample standard deviation (\`ddof=1\`). Start by converting exceedance probability to cumulative probability.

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

Exercise 16.5. Write `payback_years(capex, annual_kwh, price, degr=0.005)`: years until cumulative savings cover the capex, with linear interpolation inside the year. For this exercise set maintenance and discounting aside. Compute cumulative savings, then interpolate within the first year that covers the cost. Return `inf` if it never happens in 40 years.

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

**"Give us the P50 and P90 for our 800 kWp roof."** Scale comparable per-kWp estimates by 800. State the source, period and assumptions about soiling (dirt on panels), shading and inverter or grid downtime. Give a P90 interval based on the 19 simulated years and specify which site losses it leaves outside.

**"Can we trust ERA5 radiation?"** A good answer says that it is a model of the atmosphere, that its error on cloudy days is largest, and that two ERA5-based products disagreed on daily sums here. It proposes a year of on-site data and a correction factor, and says what that factor would change.

**"Will it pay back in under six years?"** A good answer gives the payback as a table against price and cost, as above, and says which of the two inputs the company can check this week.

## Interview

**What is the difference between P50 and P90?**

::: details Answer
P50 is the yield exceeded in half of the years, P90 the yield exceeded in nine years of ten, so it is the 10th percentile of yearly energy. A bank sizes debt on P90 because it must be repaid in the bad years too.
:::

**A normality test gives p = 0.7 for yearly totals. What does that tell you about P90?**

::: details Answer
The p-value gives little evidence against the fitted normal model. With 19 points even a skewed alternative can often pass. Here the tested shapes move the P90 by under 1%, so report the normal P90 with the sensitivity comparison and its uncertainty.
:::

**Why do you refit the parameters inside the bootstrap when testing for normality?**

::: details Answer
The fitted mean and sd were chosen to follow this sample, so the sample looks closer to the curve than a fresh one would. The null distribution must include that effect, so the parametric bootstrap repeats the fit on every simulated sample.
:::

## Take it further

Replace the flat 14% loss with a modelled one: soiling (a dry, dusty city, so assume a rate and washing dates), inverter clipping with a DC to AC ratio of 1.2, and hourly temperature. Report how the P50 changes. Then ask what two years of inverter data would do to the uncertainty.

- Duffie and Beckman, *Solar Engineering of Thermal Processes*, Wiley.
- PVGIS user manual, European Commission Joint Research Centre (online).
