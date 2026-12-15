---
id: "B08"
title: The estimate for the bank
part: clients
weeks: "17"
hours: 14
data: [pv_monterrey]
summary: A developer needs a P50 and P90 energy estimate for a 5 MW solar plant near Monterrey for a bank loan. Give numbers, assumptions and what would change them.
client: a small solar project developer
sector: industry
budget: 12 to 16 hours, USD 900 to 1,400 (an assumption, see the last section)
---

## The message

> **Subject:** estimate for the bank
>
> Hi, we are closing financing on a 5 MW plant just north of Monterrey. The bank's technical adviser wants a yearly energy estimate, P50 and P90, before the credit committee on the 20th. We do not have measurements of the site. We used a free tool and got something around 8,000 MWh, but the adviser said "that is a P50 with no uncertainty" and I did not know what to answer. Can you give us the numbers and tell us what could make them wrong? Short, please, the committee will not read ten pages.
>
> Daniela

## What you have

Which energy figure should the bank use for its downside case? By the end you can scale an hourly simulation to plant yield, apply extra losses, compute P90 for two horizons, and show what changes when an assumption moves. Review [quantiles and the bootstrap](02-probability-by-simulation.html) and [solar yield](16-solar-and-weather.html).

Each row is an hour of simulated power for 1 kWp of silicon modules at 25.67° N, 100.31° W, with a tilt of 25°. A kWp is one kilowatt of module peak power on the DC side. The source is PVGIS v5.3 (European Commission JRC), driven by Copernicus ERA5 weather from 2005 to 2023. ERA5 is a reanalysis, a reconstruction of past weather that combines observations with a model. The site, layout and equipment of the client are fictional. You have 14 hours and no site measurements.

To convert a one-hour average of 500 W, multiply by one hour and divide by 1,000 to get 0.5 kWh. For three example hours at 500, 800 and 200 W, add the corresponding energies to get $0.5+0.8+0.2=1.5$ kWh per kWp. The real code follows the same steps for every year's hours. `.dt.year` extracts the year from each timestamp. `groupby("year")` collects the rows of a year so `.sum()` can add their energy.

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

pv = load("pv_monterrey")
pv["year"] = pv.ts.dt.year
pv["kwh"] = pv.power_w / 1000
print(pv.shape, pv.ts.min(), "to", pv.ts.max(), "| missing:", int(pv.isna().sum().sum()))
annual = pv.groupby("year").kwh.sum()
print("1 kWp, kWh per year: min", round(annual.min()), "mean", round(annual.mean()), "max", round(annual.max()))
print("5000 kWp x mean yield:", round(5000 * annual.mean() / 1000), "MWh per year, at the plant's DC rating")
```

The preview reports no missing values. The mean yield across the simulated years is about 1,643 kWh per kWp. To get plant MWh, multiply the unrounded yield by 5,000 kWp and divide by 1,000 kWh per MWh. The output is 8,217 MWh per year before the additional losses. The series already includes the configured 14% system loss.

## Before you start

::: details Does 5 MW refer to modules or export capacity?
Ask for module DC capacity and the inverter AC rating. If the modules could deliver more than the inverters can convert, the excess is clipped. A 5 MWp DC array behind 4 MW of inverters may lose energy at peaks. The reference assumes 5 MWp DC and no additional clipping.
:::

::: details Which losses are already in the simulation?
The configured loss stands for effects such as cable and inverter losses, module mismatch and generic soiling (dirt on modules). Confirm what it covers. Ask the engineering, procurement and construction contractor about plant downtime, local dust and site shading. Ask the grid operator about outages and curtailment, limits on export even when the plant could generate.
:::

::: details Which period does the bank want?
Ask whether debt service, the scheduled loan payments, depends on energy in a single year or on average annual energy over a longer period. A sequence of good and bad weather years can partly average out. A persistent error in the site's estimated sunlight affects both periods.
:::

::: details How would you check the sunlight estimate?
Irradiance is incoming solar power per unit area. A pyranometer measures it at the site. Compare a quality-checked site series with the matching ERA5 estimates before revising the assumed error. Ask who will confirm the measurements and what counts as an improvement.
:::

::: details Is the lower tail of the yearly sample enough?
The simulated years give a weather-only spread. With 19 years, that spread and the quantile inferred from it have sampling uncertainty. The spread also leaves out shared errors in irradiance and the plant model.
:::

::: details A small example before you commit to a method
An annual P90 is an output level the model says a single year should meet or exceed with 90% probability. For a ten-year average, first build a distribution of ten-year averages. Weather varies across years, a short sample leaves the percentile uncertain, and an unknown permanent loss can affect every year in the same direction.
:::

## Deliverable

Report two P90 horizons separately. One is for a single year. The other is for average annual output over ten years.

Give Daniela a one-page note in Word or PDF plus a rerunnable notebook. Put the MWh per year in a small table. Label the plant rating and each time horizon. List the loss and uncertainty assumptions with their owners, and name three changes with the potential to matter most.

Score two points each for clearly labelled P50 and both P90 horizons, assumptions and who can confirm them, weather spread with its sampling uncertainty, a sensitivity table that changes one assumption at a time, and a clear description of the simulation and what site measurements could test.

## Reference solution

### Which side of the distribution is P90?

Imagine five equally likely annual yields of 80, 90, 100, 110 and 120 MWh. The middle value is 100. A cutoff at 110 would be reached only twice out of five. A cutoff reached nine times out of ten has to be at the low end.

P50 is the median, or middle of the yield distribution. A percentile is a cutoff with a stated share of the distribution at or below it. In a continuous model, P90 is the lower tenth percentile. The energy forecast equals or exceeds that cutoff with probability 90% under the stated model. The five-value example shows the direction of the tail. It is too coarse to estimate that tail precisely.

Start with weather alone. Use a normal distribution to approximate the annual yields. Its median equals its mean $\mu$. If $s$ is the standard deviation of annual yield, the weather-only estimate is $\mu-z_{90}s$, where $z_{90}$ is the standard normal cutoff with 10% above it. It is about 1.28, as returned by `stats.norm.isf(0.10)`. In a hand calculation with $\mu=100$ and $s=10$ MWh, P90 is about $100-1.28\times10=87.2$ MWh.

Convert `annual` to an array of year totals and use `ddof=1` for the sample standard deviation. For the bootstrap, draw new sets of years with replacement. Each row of `bs` holds one set, so `mean(1)` averages within a set. Compute a weather-only P90 from each set. The interval spans the middle 90% of those estimates.

```python
x = annual.to_numpy(); n = len(x)
mu, sd = x.mean(), x.std(ddof=1)
z90 = stats.norm.isf(0.10)
rng = np.random.default_rng(8)
bs = rng.choice(x, (20000, n))
p90_w = bs.mean(1) - z90 * bs.std(1, ddof=1)
print(f"per kWp: mean {mu:.0f}, sd {sd:.1f} ({100 * sd / mu:.1f} %), weather-only P90 {mu - z90 * sd:.0f} (bootstrap 90% interval {np.quantile(p90_w, .05):.0f} to {np.quantile(p90_w, .95):.0f})")
print("Shapiro-Wilk p-value of the 19 totals:", round(stats.shapiro(x).pvalue, 2), "(with 19 points this tells you almost nothing)")
```

The yearly standard deviation is 52.6 kWh per kWp, or 3.2% of the mean. The estimated weather-only P90 is 1,576 kWh per kWp. Its bootstrap interval is 1,551 to 1,607 kWh per kWp. This interval describes the uncertainty in estimating the cutoff from a short record. P90 itself describes the variability of yearly yield.

::: details Going deeper
The Shapiro–Wilk test asks if the yearly values are inconsistent with a normal distribution. The p-value is 0.67. With only 19 totals, the test can miss departures in the lower tail. The bootstrap also treats years as exchangeable. If nearby years are related or the climate shifts, resampling years independently misses that structure.
:::

### Which assumptions change the centre, and which widen the range?

Apply additional losses as retained fractions. If an example plant starts at 100 MWh and loses 10% to downtime and then 5% to extra dirt, it retains $100\times0.90\times0.95=85.5$ MWh. Use the same multiplication on the series with built-in losses already applied. The product of the retained fractions is `factor`.

| Additional loss or uncertainty | Value | How to check it |
|---|---:|---|
| Plant downtime | 1.5% loss | Contractor's availability guarantee |
| Grid outages and curtailment | 1.0% loss | Grid operator's export and outage records |
| Extra soiling | 1.0% loss | Site and cleaning plan |
| ERA5 irradiance error shared across years | 4% standard deviation | Matched site measurements |
| Loss and model error shared across years | 2% standard deviation | Contractor's design and operating evidence |
| Year-to-year weather | 3.2% standard deviation | Computed from the simulated years |

Call the three fractional standard deviations $w$ for weather, $u$ for irradiance and $v$ for losses and model error. Assuming the sources are uncorrelated, the one-year fractional variance is $w^2+u^2+v^2$. For the ten-year average it is $w^2/10+u^2+v^2$ if the weather deviations are independent across years and the other errors stay fixed across years. Averaging ten independent deviations divides their variance by ten. The standard deviation is the square root of the variance.

For either horizon, use $P90=P50(1-z_{90}\sigma)$, where $\sigma$ is the fractional standard deviation for that horizon. In the next block, `np.prod` multiplies the retained fractions and `np.sqrt` turns variances back into standard deviations. The last lines apply a separate degradation scenario, the annual decline in output as equipment ages. They average the retained output from year indices 0 through 9.

```python
kwp = 5000
loss = {"plant availability": 0.015, "grid availability and curtailment": 0.010, "extra soiling (dry, dusty site)": 0.010}
factor = np.prod([1 - v for v in loss.values()])
unc = {"interannual (from the 19 years)": sd / mu, "irradiance data (ERA5 against a pyranometer)": 0.04, "loss and model assumptions": 0.02}
sig1 = np.sqrt(sum(v ** 2 for v in unc.values()))
sig10 = np.sqrt((sd / mu) ** 2 / 10 + unc["irradiance data (ERA5 against a pyranometer)"] ** 2 + unc["loss and model assumptions"] ** 2)
p50 = mu * factor * kwp / 1000                      # MWh, first year
p90_1 = p50 * (1 - z90 * sig1)
p90_10 = p50 * (1 - z90 * sig10)
print(f"extra losses {100 * (1 - factor):.1f} %  ->  P50 {p50:,.0f} MWh/year (first year, 5 MWp)")
print(f"total uncertainty: one year {100 * sig1:.1f} %, ten-year mean {100 * sig10:.1f} %")
print(f"P90, one year: {p90_1:,.0f} MWh | P90, ten-year average: {p90_10:,.0f} MWh | P99, one year: {p50 * (1 - stats.norm.isf(0.01) * sig1):,.0f} MWh")
deg = 0.005
avg10 = np.mean((1 - deg) ** np.arange(10))
print(f"with 0.5 %/year degradation the ten-year average is {100 * avg10:.1f} % of the first year: P50 {p50 * avg10:,.0f} MWh, P90 (ten-year) {p90_10 * avg10:,.0f} MWh")
```

The additional losses total about 3.5%. Total fractional uncertainty falls from 5.5% for one year to 4.6% for the ten-year average. Shared errors account for the gap that remains.

| Forecast at 5 MWp DC | MWh per year |
|---|---:|
| P50, first year or ten-year mean under unchanged output assumptions | 7,932 |
| P90, one year | 7,373 |
| P90, ten-year annual average | 7,466 |
| P50, ten-year average with assumed 0.5% annual degradation | 7,756 |
| P90, ten-year average with that same degradation | 7,300 |

Adding variances assumes uncorrelated errors. Modelling the combined yield as normal is an additional assumption. Multiplying the ten-year cutoff by mean retention approximates degradation. For a weighted calculation, apply each year’s retention before averaging. Independent weather variances then receive squared weights, while a shared bias scales with mean retention.

Confirm the degradation assumption with the module supplier. The computed one-year P99 is 6,918 MWh under the same normal approximation. The data give little direct evidence for such a far tail, so keep it out of the financing headline.

**Quick check.** If irradiance uncertainty falls but the expected irradiance stays fixed, what moves?

::: details Answer
P50 stays fixed. P90 rises toward it because there is less downside spread. A measured bias could move P50 as well.
:::

**Quick check.** Would a ten-year average cancel a persistent overestimate of site sunlight?

::: details Answer
No. Every year inherits the same signed error. Only the independent year-to-year weather deviations get the full averaging benefit used here.
:::

### How sensitive is the number in the memo?

`p_levels` takes the base inputs as defaults. Each call in `rows` overrides one input, so you can compare its return values with the base case. Notice the distinction between `shift`, a signed change in expected yield, and `d_irr`, a change in uncertainty.

```python
def p_levels(f=factor, d_irr=0.04, d_mod=0.02, shift=0.0):
    s1 = np.sqrt((sd / mu) ** 2 + d_irr ** 2 + d_mod ** 2)
    m = mu * (1 + shift) * f * kwp / 1000
    return m, m * (1 - z90 * s1)
rows = {"base case": p_levels(), "yield shifted down 5 %": p_levels(shift=-0.05), "yield shifted up 5 %": p_levels(shift=0.05),
        "no extra losses": p_levels(f=1.0), "availability 97 % (3 % loss)": p_levels(f=factor / (1 - 0.015) * 0.97),
        "irradiance uncertainty 2 % (measured year)": p_levels(d_irr=0.02), "irradiance uncertainty 6 %": p_levels(d_irr=0.06)}
sens = pd.DataFrame(rows, index=["P50 MWh", "P90 MWh"]).T
sens["P90 change vs base %"] = 100 * (sens["P90 MWh"] / sens.loc["base case", "P90 MWh"] - 1)
print(sens.round(1).to_string())
mon = pv.assign(m=pv.ts.dt.month).groupby(["year", "m"]).kwh.sum().unstack()
mt = pd.DataFrame({"P50 (MWh)": mon.median() * factor * kwp / 1000, "10th percentile (MWh)": mon.quantile(.10) * factor * kwp / 1000})
print(mt.round(0).astype(int).T.to_string())
```

A 5% downward yield correction drops P50 to 7,535.8 MWh and P90 to 7,004.7 MWh. A change in irradiance uncertainty from 4% to 2% raises one-year P90 by 1.7% in this scenario. That is an assumed improvement. A measured year could reveal a bias in either direction and may support a different uncertainty.

::: details Monthly detail
The second table first adds energy by year and calendar month. `unstack()` places months in columns. The result gives a median and a lower tenth percentile for each month from its own history. These are weather-only month summaries scaled by the extra losses. Use them to flag months when lower generation could squeeze cash available for loan payments. Combining monthly quantiles does not give the annual P90.
:::

Plot the month table and compare the dots with the bars. The dashed line divides the one-year P90 into equal monthly amounts for comparison only.

```python
fig, ax = plt.subplots(figsize=(7.2, 4))
ax.bar(range(1, 13), mt["P50 (MWh)"], color=C.blue, label="median month")
ax.plot(range(1, 13), mt["10th percentile (MWh)"], "o", color=C.orange, label="10th percentile month")
ax.axhline(p90_1 / 12, color=C.muted, ls="--", label="one-year P90 divided by 12")
ax.set_xticks(range(1, 13)); ax.set_xlabel("month"); ax.set_ylabel("energy (MWh, 5 MWp)")
ax.set_title("A bad month is 6 to 17% below the median"); ax.set_ylim(0, 1000); ax.legend(loc="upper center", ncol=3, fontsize=8)
plt.show()
```

The historical tenth percentile varies by month. The gap from the median is roughly 6% to 17%, depending on the month. An equal monthly budget obscures both the seasonal level and its downside.

::: details Memo to the client
**To Daniela — Energy estimate for the credit committee**

Use the following planning estimates for 5 MWp DC, assuming no additional inverter clipping. The free tool's roughly 8,000 MWh is close to the 8,217 MWh simulated mean before additional losses.

| Forecast | MWh per year |
|---|---:|
| First-year P50 | 7,932 |
| One-year P90 | 7,373 |
| P90 of the ten-year average, before degradation | 7,466 |

These figures come from 19 simulated weather years in PVGIS and ERA5. The simulation includes a 14% system loss. We added 1.5% for plant downtime, 1% for grid outages and curtailment, and 1% for extra dust. Please confirm those inputs with your contractor and grid operator.

The main changes to check are solar data bias, plant availability and inverter clipping. We assume 4% irradiance uncertainty and 2% for losses and model assumptions. If site measurements supported cutting the irradiance uncertainty to 2% with no change in expected yield, one-year P90 would rise 1.7%. A site campaign can also shift the expected yield if it reveals a bias.

Give the adviser the assumption and monthly tables alongside the annual figures. Ask the supplier to confirm the separate 0.5% annual degradation scenario for planning over the loan term.
:::

## What to charge and what to say no to

Quote an assumed USD 900 to 1,400 fixed fee for the note, notebook and sensitivity table, based on roughly 12 to 16 hours at USD 60 to 90 an hour. Scope a site-data update separately.

Decline a bankable or certified opinion within this scope. An independent technical review can require a site visit, shading analysis and a validated yield model. Decline to present P99 as an established planning figure or to extrapolate to 25 years of cash flows without degradation and tariff terms, the price or contract rate for exported energy.
