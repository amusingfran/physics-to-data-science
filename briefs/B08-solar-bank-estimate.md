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

Real data, not real clients: the series is PVGIS v5.3 with the ERA5 reanalysis database (European Commission JRC, radiation and weather from Copernicus ERA5), hourly 2005 to 2023, for 1 kWp of silicon modules at 25.67 N, 100.31 W, tilt 25 degrees, with a 14% system loss already applied. It is a simulation, not a meter. The site, the layout and the equipment of the client are invented. You have 14 hours and no other data.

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

## Before you start

Ask before you compute. Open each box for what a professional would find out.

::: details Is "5 MW" the DC peak or the AC export limit?
The series is per kWp of module (DC). If the plant is 5 MWp of modules behind 4 MW of inverters, peaks are clipped, and the energy is a few percent lower. Ask for the DC/AC ratio. In this estimate I assume the 5 MW is DC and the inverters do not clip, and say so.
:::

::: details What is already inside the 14% loss, and what is not?
PVGIS applies one lump for cables, inverter, mismatch and generic soiling. It does not include plant downtime, grid outages, curtailment, extra dust, shading by the site or degradation over the loan. Those are separate lines, each with a stated percentage the client can confirm.
:::

::: details Does the bank want one year or the average of ten?
A debt is paid over many years. A "P90, one year" is the level a single year beats 9 times in 10. A "P90, ten years" is the level the ten-year average beats 9 times in 10. Interannual weather averages out over ten years, the systematic errors (data bias, losses) do not. Give both, and name which is which.
:::

::: details Is this tool measuring or modelling the radiation?
Modelling. ERA5 is an atmospheric model, not a pyranometer. Its error is a systematic uncertainty that does not shrink with more years. I do not have a measured value for this site, so I will state an assumed 4% with the reason, and the client can replace it with a measured one.
:::

::: details Trap: P90 from the 19 yearly totals alone
Nineteen totals give an interannual standard deviation known to within a factor of two. The P90 computed from them is wrong in a systematic way if you forget that part, and too optimistic if you also forget the other uncertainties.
:::

## Deliverable

A one-page note to Daniela (Word or PDF, in plain language) and the notebook with it. The note has the numbers in a small table, the list of assumptions as percentages, and three things that could change the result. Scoring:

1. The P50 and P90 are given in MWh per year, for the stated rating, and one-year and ten-year P90 are not mixed up (2 points).
2. Each assumption that is not in the data (availability, extra soiling, degradation, data uncertainty) is named with its value and who should confirm it (2 points).
3. The interannual spread comes from the 19 years and its own uncertainty is reported (2 points).
4. A sensitivity table shows the effect of each assumption on P50 and P90 (2 points).
5. The note says it is a reanalysis simulation, not a measurement, and what an on-site year of data would do (2 points).

## Reference solution

First the yearly numbers from the 19 years and the uncertainty of the P90 that comes only from the weather.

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

Now the loss budget and the other uncertainties. Every value in this block is an assumption.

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

What could change the number, one assumption at a time, and the monthly view a bank uses to check debt service.

```python
def p_levels(f=factor, d_irr=0.04, d_mod=0.02, shift=0.0):
    s1 = np.sqrt((sd / mu) ** 2 + d_irr ** 2 + d_mod ** 2)
    m = mu * (1 + shift) * f * kwp / 1000
    return m, m * (1 - z90 * s1)
rows = {"base case": p_levels(), "irradiance data 5 % too high": p_levels(shift=-0.05), "irradiance data 5 % too low": p_levels(shift=0.05),
        "no extra losses": p_levels(f=1.0), "availability 97 % (3 % loss)": p_levels(f=factor / (1 - 0.015) * 0.97),
        "irradiance uncertainty 2 % (measured year)": p_levels(d_irr=0.02), "irradiance uncertainty 6 %": p_levels(d_irr=0.06)}
sens = pd.DataFrame(rows, index=["P50 MWh", "P90 MWh"]).T
sens["P90 change vs base %"] = 100 * (sens["P90 MWh"] / sens.loc["base case", "P90 MWh"] - 1)
print(sens.round(1).to_string())
mon = pv.assign(m=pv.ts.dt.month).groupby(["year", "m"]).kwh.sum().unstack()
mt = pd.DataFrame({"P50 (MWh)": mon.median() * factor * kwp / 1000, "10th percentile (MWh)": mon.quantile(.10) * factor * kwp / 1000})
print(mt.round(0).astype(int).T.to_string())
```

```python
fig, ax = plt.subplots(figsize=(7.2, 4))
ax.bar(range(1, 13), mt["P50 (MWh)"], color=C.blue, label="median month")
ax.plot(range(1, 13), mt["10th percentile (MWh)"], "o", color=C.orange, label="10th percentile month")
ax.axhline(p90_1 / 12, color=C.muted, ls="--", label="one-year P90 divided by 12")
ax.set_xticks(range(1, 13)); ax.set_xlabel("month"); ax.set_ylabel("energy (MWh, 5 MWp)")
ax.set_title("A bad month is 6 to 17% below the median"); ax.set_ylim(0, 1000); ax.legend(loc="upper center", ncol=3, fontsize=8)
plt.show()
```

::: details Memo to the client
**To:** Daniela. **Re:** energy estimate for the bank.

For 5 MWp of modules (DC), first year, with the losses below, I estimate a P50 of **7,932 MWh** and a one-year P90 of **7,373 MWh**. For the ten-year average the P90 is **7,466 MWh**. Your free tool's figure of about 8,000 MWh is close to the 8,217 MWh I get before the extra losses, and it carries no uncertainty.

What stands behind it: 19 years of simulated hourly output (PVGIS with the ERA5 reanalysis), which already contain a 14% system loss. I added three losses that the tool does not include: plant availability 1.5%, grid and curtailment 1.0%, extra dust 1.0%. Please confirm them with your EPC contract and the grid operator. Weather changes the yearly energy by 3.2% from year to year. The larger part of the uncertainty is the radiation data itself, which I assume is 4% off with no measurement to check it. That is why the P90 is 6 to 7% below the P50 and not the 4% the weather alone would give.

What could change the number most: the radiation bias (5% too high lowers the P50 by 5%), plant availability, and the DC/AC ratio if the inverters clip. A year of on-site pyranometer data would cut the 4% to about 2% and raise the one-year P90 by about 1.7%. Degradation (0.5% a year) is not in these figures. I recommend you give the bank the table, the assumptions and the monthly view, and offer to update after a year of measurement.
:::

## What to charge and what to say no to

Twelve to sixteen hours at USD 60 to 90 an hour is USD 900 to 1,400 (an assumption). A fixed price for this note is reasonable because the scope is small and the data are given.

Say no to a "bankable" or "certified" statement. A bank's technical adviser usually requires an independent report with site visit, shading study and a validated database, and that is a different job with professional liability. Say no to extrapolating to P99 or to 25 years of cash flows without being told the degradation and tariff. Offer instead an update when a year of site data exists, and a sensitivity table the client can reuse.
