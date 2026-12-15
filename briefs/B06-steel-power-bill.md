---
id: "B06"
title: Our power bill keeps going up
part: clients
weeks: "14"
hours: 14
data: [steel_energy]
summary: A steel plant's electricity bill is rising and nobody knows why. Find when the energy goes, what is waste, and which days to ask about.
client: a small steel-coil processing plant
sector: industry
budget: 12 to 16 hours, USD 700 to 1,100 (an assumption, see the last section)
---

## The message

> **Subject:** the electricity bill
>
> Hello, the power bill at our plant goes up every few months and my manager says it is "the market". I do not fully believe him. Last year we fitted a meter on the main supply and it logged every 15 minutes; the file is attached. Can you tell me when the energy goes, what is simply wasted, and whether we pay penalties we could avoid? I am not an engineer. I need one page I can take to the board next month and a list of days the shift managers should explain. We cannot stop production to test anything.
>
> Thanks, the plant manager

## What you have

The UCI “Steel Industry Energy Consumption” file has 35,040 quarter-hour readings from a steel-products plant in South Korea in 2018. The client in the message is fictional. Each row has active energy (kWh), lagging and leading reactive energy (kvarh), power-factor percentages, a CO2 field and a load-type label. Active energy is measured in kWh. A device drawing 1 kW for one hour uses 1 kWh. Reactive energy, measured in kvarh, tracks the back-and-forth exchange with equipment such as motors and capacitors. Think of a motor using energy to turn a shaft while also drawing current to maintain its magnetic field. Power factor is the ratio of active to apparent power, expressed here as a percentage. A lower factor means more current is needed to deliver the same active power at the same voltage.

An interval timestamp marks the start or end of one measurement window. Here the raw stamp is intended to mark the end of a quarter-hour. Demand is average power in kW during that window, and peak demand is the highest eligible reading in a billing period. Low-use intervals are the readings below the meter-based cutoff fitted later. A tariff sets the utility's prices and billing rules. The file supplies measured energy. The dollar amounts below depend on hypothetical operating changes and tariff assumptions because the bills, prices and tariff are missing. The file also lacks production counts, weather and a previous year. Budget 12 to 16 hours and deliver in ten days.

By the end you can

- repair interval timestamps and reconcile energy totals,
- use the load pattern to identify low-use intervals and unusual days,
- estimate conditional savings from energy, peak demand and power-factor rules,
- turn each finding into a question for the board or shift managers.

Review [grouped tables](01-python-for-julia-users.html), [SQL summaries](08-sql-1-chinook.html) and [patterns by hour](12-forecasting-load.html). Load the file and rename the meter columns for readability. `diff()` subtracts the previous timestamp in file order. Read the slice around midnight alongside the counts of time differences.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()

raw = load("steel_energy").rename(columns={
    "usage_kwh": "kwh", "lagging_current_reactive_power_kvarh": "lag_kvarh", "leading_current_reactive_power_kvarh": "lead_kvarh",
    "co2_tco2": "co2_t", "lagging_current_power_factor": "pf_lag", "leading_current_power_factor": "pf_lead"})
print(raw.shape, raw.date.min(), "to", raw.date.max())
print("rows per calendar day:", raw.groupby(raw.date.dt.date).size().value_counts().to_dict())
print(raw.date.diff().value_counts().head(3).to_string())
print(raw.iloc[93:97][["date", "kwh", "nsm"]].to_string())
print("rows labelled Light_Load that used more than 20 kWh:", int(((raw.load_type == "Light_Load") & (raw.kwh > 20)).sum()))
```

There are 96 rows per displayed day, yet the clock steps backward at midnight. The row after 23:45 is stamped 00:00 on the same displayed date. Read their sequence before grouping by day. Also notice that 1,684 rows labelled `Light_Load` use more than 20 kWh. Use the meter readings to define your low-use group.

## Before you start

::: details Does an increasing bill mean increasing use?
Ask for bills and the tariff. Compare energy use within 2018 first. The bill can also change with energy prices, charges for peak interval power and power-factor penalties. The single year of measurements cannot establish a trend across years.
:::

::: details When does a midnight reading belong to the prior day?
Ask whether the stamp marks the beginning or end of the measurement. Here the 00:00 entry ends the final interval of the preceding operating day. Verify the repair against the order in the raw file.
:::

::: details Does low use establish waste?
The meter lets you compare low-use intervals with each other and estimate a scenario for a lower floor. Some low-use equipment may be needed for safety or operations. Output in tons and records of equipment use would help assess production efficiency and what could be switched off.
:::

::: details What should a shift manager get?
Give dates, the rule that flagged them and a question to investigate. Start with the shift schedule, production volumes and maintenance logs. The meter can show where to ask and how unusual the pattern was.
:::

## Deliverable

Before opening the solution, trace one row across midnight. Decide which table columns sum energy, which report average power, and which take a monthly maximum. List the tariff assumptions separately from the readings.

1. `memo.md`, a one-page board note with an action first and price assumptions named.
2. `monthly.csv`, with energy, idle night power, lagging power factor and peak power by month.
3. `days_to_ask_about.csv`, with possible closures, long runs and unusual ordinary days, plus their flag rules.
4. A chart of average power by hour and weekday for the shift managers.
5. `assumptions.md`, with prices, thresholds, units and where they enter the calculation.

Scoring (10 points):

- **2** Fix the clock and reconcile energy by at least two routes.
- **2** Define low and high use and report both groups' energy shares.
- **2** Quantify reactive energy and peak demand under explicit billing rules.
- **2** Start the memo with actions and explain the limits of each savings estimate.
- **2** Give the flagged dates and rules, and leave causes for investigation.

## Reference solution

### Which day owns this energy?

Read these four rows in file order. The third raw stamp jumps backward because its end is labelled with the operating date. Move this midnight end forward one day, then subtract 15 minutes from each corrected end to find the interval start. Group by the start date.

| Raw end stamp | Corrected end | Interval start | Day assigned |
|---|---|---|---|
| 1 Jan 23:30 | 1 Jan 23:30 | 1 Jan 23:15 | 1 Jan |
| 1 Jan 23:45 | 1 Jan 23:45 | 1 Jan 23:30 | 1 Jan |
| 1 Jan 00:00 | 2 Jan 00:00 | 1 Jan 23:45 | 1 Jan |
| 2 Jan 00:15 | 2 Jan 00:15 | 2 Jan 00:00 | 2 Jan |

To compare load across intervals, divide energy by elapsed time. For readings of 3 and 8 kWh over intervals of 0.25 hour, average power is 12 and 32 kW. In $P=E/\Delta t$, $E$ is kWh and $\Delta t$ is hours. Sum kWh for energy and use the largest interval-average kW for peak demand under the stated tariff.

The code adds one day where `nsm`, the recorded seconds since midnight, is zero. Sort by corrected end, compute the start and use `normalize()` to get its date at midnight. Check the time steps again before totalling energy. The cell also checks the power-factor field and fits a straight line to the CO2 column.

```python
s = raw.copy()
s["end"] = s.date + pd.to_timedelta((s.nsm == 0).astype(int), unit="D")      # the 00:00 row belongs to the next day
s = s.sort_values("end").reset_index(drop=True)
s["start"] = s.end - pd.Timedelta("15min")
s["day"], s["month"], s["hour"] = s.start.dt.normalize(), s.start.dt.month, s.start.dt.hour
s["kw"] = s.kwh * 4                                                           # kWh in 15 min -> average kW
print("after the fix:", s.end.diff().value_counts().to_dict(), "| last stamp", s.end.max())

tot_sql = sql("SELECT SUM(usage_kwh) AS k, SUM(lagging_current_reactive_power_kvarh) AS r FROM steel_energy")
monthly = s.groupby("month").kwh.sum()
print(f"total kWh: pandas {s.kwh.sum():,.2f} | SQL {tot_sql.k[0]:,.2f} | sum of months {monthly.sum():,.2f}")
pf_back = 100 * s.kwh / np.hypot(s.kwh, s.lag_kvarh)
print("power factor recomputed on positive-kWh readings, max abs gap (percentage points):", round((pf_back - s.pf_lag)[s.kwh > 0].abs().max(), 3))
print("tCO2 per MWh from a straight-line fit:", round(1000 * np.polyfit(s.kwh, s.co2_t, 1)[0], 3))
h1, h2 = monthly.loc[1:6].sum(), monthly.loc[7:12].sum()
print(f"first half {h1:,.0f} kWh, second half {h2:,.0f} kWh, change {100 * (h2 / h1 - 1):.1f}%; January alone {100 * monthly[1] / monthly.sum():.1f}% of the year")

```

Every corrected step is 15 minutes. The final interval ends at midnight on 1 January 2019, so grouping by start keeps it in the 2018 total. Summing the pandas table, summing in SQL and adding the corrected monthly totals each give 959,636.71 kWh. This checks that the timestamp repair preserves the readings.

| Check | Cached result |
|---|---:|
| First half of 2018 | 521,200 kWh |
| Second half of 2018 | 438,437 kWh |
| Change from first half to second | −15.9% |
| January's share of annual energy | 13.2% |
| Maximum lagging power-factor reconstruction gap on positive-kWh readings | 0.005 percentage points |
| Fitted slope of the CO2 field against energy | 0.477 metric tons CO2 per MWh |

The second half used less energy. To explain a higher bill you need prices and billing rules. The CO2 slope describes the file's fields and does not independently verify emissions.

### When does the main load occur?

Use `pivot_table` to average kW for each hour and weekday. The heat map displays that table as a grid, with darker cells marking higher average power. Read Monday to Friday first and compare the cells above and below noon. Then compare evenings and weekends.

```python
s["weekday"] = s.start.dt.day_of_week
grid = s.pivot_table(index="hour", columns="weekday", values="kw", aggfunc="mean")
fig, ax = plt.subplots(figsize=(7.2, 4.6))
im = ax.imshow(grid.values, aspect="auto", origin="upper", cmap="Blues")
ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.set_yticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
ax.grid(False)
fig.colorbar(im, ax=ax, label="average power (kW)")
ax.set_title("Weekday meter load is higher from 08:00 to 21:00, with a noon dip")
plt.show()
share_wd = s[s.weekday < 5].kwh.sum() / s.kwh.sum()
print(f"weekdays carry {100 * share_wd:.1f}% of the kWh; Saturday {100 * s[s.weekday == 5].kwh.sum() / s.kwh.sum():.1f}%, Sunday {100 * s[s.weekday == 6].kwh.sum() / s.kwh.sum():.1f}%")
noon = grid.loc[12, :4].mean(), grid.loc[11, :4].mean()
print(f"weekday average at 12:00-13:00 {noon[0]:.0f} kW against {noon[1]:.0f} kW at 11:00-12:00")
eve = grid.loc[18:20]
print("18:00-21:00 average kW by weekday:", eve.mean().round(0).astype(int).to_dict())
```

The main weekday band runs from about 08:00 through 21:00 with a dip at noon. Average weekday power drops from 274 kW in the preceding hour to 32 kW at noon. The timing suggests a question about breaks for the shift manager.

| Day group | Share of annual energy |
|---|---:|
| Weekdays | 87.8% |
| Saturday | 8.3% |
| Sunday | 3.9% |

The printed evening averages let you check differences inside the weekday band too. Wednesday evenings draw less on average than Thursday evenings.

### How much energy sits in the low-use group?

Picture four quarter-hour readings of 3, 5, 20 and 32 kWh. A split between 5 and 20 puts half the intervals in the low-use group. Their energy share is $(3+5)/(3+5+20+32)=8/60$, about 13%. Equal-duration intervals make their count share a time share.

The code fits a Gaussian mixture, a distribution built from weighted normal components, to logged interval energy. It uses the fitted split to label intervals below the threshold as low-use (called idle in the code) and those at or above it as active. Treat these as meter-based labels. Use the two rows of results to compare how long each group lasts and how much energy it uses.

```python
from sklearn.mixture import GaussianMixture

x = np.log(s.kwh.clip(lower=1)).to_numpy().reshape(-1, 1)
gm = GaussianMixture(2, n_init=3, random_state=0).fit(x)
low = int(np.argmin(gm.means_.ravel()))
grid_x = np.linspace(0, np.log(160), 4000).reshape(-1, 1)
cut = float(np.exp(grid_x[np.argmin(np.abs(gm.predict_proba(grid_x)[:, low] - 0.5)), 0]))
s["active"] = s.kwh >= cut
fig, ax = plt.subplots()
ax.hist(s.kwh, bins=np.geomspace(1, 160, 70), color=C.blue)
ax.axvline(cut, color=C.orange)
ax.set_xscale("log")
ax.set_xlabel("energy in 15 minutes (kWh, log scale)")
ax.set_ylabel("intervals")
ax.set_title(f"Low-use below {cut:.1f} kWh, active at or above")
plt.show()
share = s.groupby("active").kwh.agg(["size", "sum"])
print(f"cut at {cut:.2f} kWh per 15 min ({4 * cut:.0f} kW)")
print("share of intervals: low-use {:.1f}%, active {:.1f}%".format(*(100 * share["size"] / share["size"].sum())))
print("share of energy:    low-use {:.1f}%, active {:.1f}%".format(*(100 * share["sum"] / share["sum"].sum())))
print("low-use power overall:", round(s[~s.active].kw.mean(), 1), "kW")
```

| Meter group | Share of time | Share of energy |
|---|---:|---:|
| Low-use | 59.6% | 8.0% |
| Active | 40.4% | 92.0% |

The cut is 9.72 kWh per quarter-hour, about 39 kW. Average idle power is 14.8 kW. Long idle periods use a small part of the total, so production records matter if the board wants to investigate the bulk of the energy.

::: details Going deeper
The model transforms `log(max(kwh, 1))` and uses `reshape(-1, 1)` to give scikit-learn one feature per row. It evaluates the fitted probability of the low-use component on a grid and chooses the grid point closest to equal membership probabilities. `exp` converts the split back to kWh. The fitted components describe this distribution. A physical operating mode would need confirmation from plant records.
:::

### What could a lower idle floor save?

Start with the low-use intervals between 02:00 and 06:00. The bars show monthly average power for that subset. For the savings estimate, use all idle intervals. Take the unweighted mean of the three smallest monthly mean idle readings as the target.

If an example month averages 5 kWh in each idle interval, the target is 3 kWh and there are four idle intervals, the change is $(5-3)\times4=8$ kWh. At USD 0.10 per kWh that is USD 0.80. In the code, multiply each month's mean difference by its interval count and add the signed differences. This allows negative contributions from months already below the target.

```python
night = s[s.hour.between(2, 5) & ~s.active]
night_kw = night.groupby("month").kw.mean()
fig, ax = plt.subplots()
ax.bar(night_kw.index, night_kw.values, color=[C.orange if m in (1, 2) else C.blue for m in night_kw.index])
ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
ax.set_xlabel("month of 2018")
ax.set_ylabel("average power, 02:00-06:00 (kW)")
ax.set_title("In January and February the night floor is well above summer")
plt.show()
PRICE = 0.10      # USD per kWh, an assumption: replace with the plant's own average from the bill
idle = s[~s.active]
by_m = idle.groupby("month").kwh.agg(["mean", "size"])
floor = by_m["mean"].nsmallest(3).mean()          # the three best months set the target
excess_kwh = ((by_m["mean"] - floor) * by_m["size"]).sum()
print(f"January-February night floor is {100 * (night_kw[[1, 2]].mean() / night_kw[[8, 9]].mean() - 1):.0f}% above August-September")
print(f"night floor: January {night_kw[1]:.1f} kW, February {night_kw[2]:.1f} kW, September {night_kw[9]:.1f} kW")
print(f"idle energy in the year: {idle.kwh.sum():,.0f} kWh = {100 * idle.kwh.sum() / s.kwh.sum():.1f}% of the total, USD {idle.kwh.sum() * PRICE:,.0f}")
print(f"idle energy above the three best months' level: {excess_kwh:,.0f} kWh = {100 * excess_kwh / s.kwh.sum():.1f}% of the year, USD {excess_kwh * PRICE:,.0f}")
```

| Night-only comparison | Average idle power |
|---|---:|
| January | 18.0 kW |
| February | 19.5 kW |
| September | 11.5 kW |

The January–February night average is 63% above August–September. Across all idle intervals the meter records 77,176 kWh, about USD 7,718 at the assumed price. The target scenario removes 10,398 kWh, worth USD 1,040 at that rate. Find out what stays on and why before treating that amount as achievable.

### How does the tariff treat reactive energy?

For this lagging-only rule, sum the active energy $E$ in kWh and the lagging reactive energy $Q$ in kvarh. Monthly power factor in percent is $100E/\sqrt{E^2+Q^2}$. This is the active share of the magnitude formed from those two totals.

Suppose one interval has $(E,Q)=(3,4)$ and another has $(9,0)$. The interval power factors are 60% and 100%, an average of 80%. Aggregating gives $100\times12/\sqrt{12^2+4^2}\approx94.9\%$. A tariff can define its own aggregation and treatment of leading energy, so confirm the contract.

`groupby("month").agg(...)` sums the named fields. `np.hypot` computes the square root of the sum of their squares. The penalty applies 0.2% of the energy charge for each percentage point below 90%. Under that rule, 88% on a USD 1,000 energy charge costs $(90-88)\times0.002\times1{,}000=4$ dollars.

```python
mon = s.groupby("month").agg(kwh=("kwh", "sum"), lag=("lag_kvarh", "sum"), lead=("lead_kvarh", "sum"))
mon["pf_month"] = 100 * mon.kwh / np.hypot(mon.kwh, mon.lag)
mean_of_15min = s.groupby("month").pf_lag.mean()
print("monthly lagging power factor (%):", mon.pf_month.round(1).to_dict())
print("mean of the 15-minute values for October:", round(mean_of_15min[10], 1), "against", round(mon.pf_month[10], 1), "from the sums")
by_hour = s.groupby("hour")[["lag_kvarh", "lead_kvarh"]].mean()
fig, ax = plt.subplots()
ax.plot(by_hour.index, by_hour.lag_kvarh, color=C.blue, label="lagging (inductive)")
ax.plot(by_hour.index, by_hour.lead_kvarh, color=C.orange, label="leading (capacitive)")
ax.set_xlabel("hour of day (start of interval)")
ax.set_ylabel("reactive energy per 15 min (kvarh)")
ax.set_title("Average leading and lagging reactive energy by start hour")
ax.legend()
plt.show()
quiet = by_hour.loc[[12, 21]]
quiet.index = [f"{hour:02d}:00–{hour:02d}:59" for hour in quiet.index]
print("mean leading kvarh per 15 min by interval start band:", quiet.lead_kvarh.round(1).to_dict(),
      "| lagging:", quiet.lag_kvarh.round(1).to_dict())
PEN = 0.002       # assumed rule: 0.2% of the energy charge per point below 90% (check the tariff)
penalty = ((90 - mon.pf_month).clip(lower=0) * PEN * mon.kwh * PRICE)
print("months below 90%:", [int(m) for m in mon.index[mon.pf_month < 90]], "| assumed penalty for the year: USD", round(penalty.sum()))
print(f"leading reactive energy is {100 * s.lead_kvarh.sum() / s.lag_kvarh.sum():.0f}% of the lagging one over the year")
```

October shows 73.7% by averaging intervals and 86.3% from the monthly sums. The sum-based measure falls below 90% from May through November, yielding a USD 155 annual penalty under the assumed rule.

| Start-time band for quarter-hour readings | Mean leading energy (kvarh) | Mean lagging energy (kvarh) |
|---|---:|---:|
| 12:00–12:59 | 17.9 | 0.5 |
| 21:00–21:59 | 17.4 | 0.9 |

These leading readings suggest asking an electrician about capacitive equipment during low-load periods. Annual leading reactive energy is 30% of the lagging total. Bill treatment of leading energy depends on the tariff.

### What would shaving the peak change?

A demand charge prices the highest eligible interval-average power each month. Suppose a month's sample has readings of 80, 100 and 120 kW. If you can bring the highest reading down to 100 kW and keep every interval at or below that level, the peak drops by 20 kW. At USD 8 per kW for that month, the saving is $20\times8=160$ dollars.

Use `max()` to find each monthly peak. The scenario takes each month's 99.5th percentile as a target, a level exceeded by about 0.5% of its readings. Sum the differences between peak and target across months, then multiply by the assumed demand rate.

```python
peak = s.groupby("month").kw.max()
near = s.groupby("month").kw.quantile(0.995)         # level that is exceeded in 0.5% of the intervals
top = s.loc[s.kw.nlargest(5).index, ["start", "kw"]]
print("monthly peak kW:", peak.round(0).astype(int).to_dict())
print("highest 15-minute readings (interval start, kW):", [(str(a)[:16], round(b)) for a, b in top.itertuples(index=False)])
DEMAND = 8.0      # USD per kW per month, an assumption: take it from the bill, or set it to 0 if there is no demand charge
cut_kw = (peak - near).sum()
print(f"clipping each month's peak down to its 99.5th percentile removes {cut_kw:,.0f} kW-months = USD {cut_kw * DEMAND:,.0f} at the assumed rate")
```

The largest reading is 629 kW averaged over the interval starting at 09:30 on 22 November. Three of the five highest readings occur between 09:00 and 11:00. The scenario removes about 794 kW-months for USD 6,349 at the assumed price. The meter gives the scale of the opportunity. A feasible change needs a review of equipment and production.

**Quick check.** The bill has no demand charge. Which estimate goes to zero?

::: details Answer
The USD 6,349 peak-demand saving goes to zero when you set `DEMAND` to zero. The energy-floor and power-factor calculations depend on their own rules.
:::

### Which dates should a shift manager review?

Convert the number of active quarter-hours to hours by dividing by four. Start with weekdays under two active hours and days with at least 22 active hours. The first group might include closures or short shifts. The second might include unusually long runs.

For ordinary weekdays with 8 to 14 active hours, compare average active power with a local reference. For example, with eligible-day readings of 80, 100 and 170 kW the median is 100 kW, and the highest reading is $170/100-1=70\%$ above it. Use a rolling median, the middle value within a moving window, so one very high day has little influence on the reference.

The cell groups by start date and uses the active rows to compute `act_kw`. The reference window spans up to 21 eligible days, centered on each day with at least eight observations required. It can span more than three calendar weeks. Later eligible days enter this retrospective comparison.

```python
d = s.groupby("day").agg(kwh=("kwh", "sum"), act=("active", "sum"))
d["act_h"] = d.act / 4
d["act_kw"] = s[s.active].groupby("day").kw.mean()          # average power in active intervals
d["idle_kw"] = s[~s.active].groupby("day").kw.mean()
d["weekday"] = d.index.day_of_week

closed = d[(d.act_h < 2) & (d.weekday < 5)]
print(f"{len(closed)} weekdays with fewer than two active hours:", [str(i.date())[5:] for i in closed.index])
print("their average idle power:", round(closed.idle_kw.mean(), 1), "kW, against", round(d[d.act_h < 2].idle_kw.mean(), 1), "kW across all days with fewer than two active hours")
long_run = d[d.act_h >= 22]
print(f"{len(long_run)} days with at least 22 active hours:", [str(i.date())[5:] for i in long_run.index],
      f"= {100 * long_run.kwh.sum() / d.kwh.sum():.1f}% of the year's kWh")

normal = d[(d.weekday < 5) & d.act_h.between(8, 14)].copy()   # weekdays with 8–14 active hours
ref = normal.act_kw.rolling(21, center=True, min_periods=8).median()
rel = normal.act_kw / ref - 1                                   # relative difference from the local reference
scale = 1.4826 * (rel - rel.median()).abs().median()
normal["rel_pct"], normal["z"] = 100 * rel, (rel - rel.median()) / scale
print(f"{len(normal)} eligible weekdays; typical day-to-day spread {100 * scale:.0f}% of the norm; days beyond 3 robust SD: {(normal.z.abs() > 3).sum()}")
print(normal.nlargest(4, "z")[["kwh", "act_h", "act_kw", "rel_pct", "z"]].round(1).to_string())
```

| Flag | Result | What to ask |
|---|---|---|
| Low active time on a weekday | 13 dates, idle power averaging 12.9 kW versus 13.4 kW across all days under two active hours | Was the plant closed or was the shift shortened? |
| Long active time | Seven dates from 18–26 January, 4.3% of annual energy | What ran through the usual idle periods? |
| Ordinary shift with unusual active power | Two dates, 6 July (+64.5%) and 4 September (+57.4%) | What was different in output, mix or equipment use? |

The ordinary-shift comparison has 216 eligible days and a robust spread of about 19%. Read the printed date lists as leads. A rounded score of 3.0 in the preview can be below the strict cutoff in the underlying values.

::: details Going deeper
The median absolute deviation is the median distance from the sample median. The score subtracts the median relative difference and divides by 1.4826 times this deviation. That factor makes the scale comparable to a standard deviation for normal data. The code flags absolute scores strictly above three. This is a screening rule, so the threshold does not assign a cause or a calibrated probability to an individual date.
:::

**Quick check.** Can you call 6 July inefficient from this table?

::: details Answer
You can say it drew unusually high power during its active intervals compared with nearby eligible days. Check tonnage, product mix, equipment and shift records before judging efficiency.
:::

For the handoff, join `mon`, `night_kw` and `peak` on the month index. For the date export, use the indices from `closed`, `long_run` and the rows where `normal.z.abs() > 3`. Include the measured value, unit and reason for each flag.

::: details The memo to the client
**First, check the bills.** Please send 24 months of bills and the tariff. We have only 2018 meter readings. Energy fell 15.9% in the second half compared with the first. A rising bill could reflect prices or other charges.

| Where to look | Action and conditional annual amount |
|---|---|
| Peak power | Verify whether you pay a demand charge. Capping each monthly peak at the proposed target would be worth about USD 6,349 at USD 8 per kW-month. |
| Idle equipment | Walk the plant at 03:00 in winter and identify loads that can safely be reduced. Bringing all idle months to the low-use benchmark comes to about USD 1,040 at USD 0.10 per kWh. |
| Reactive energy | Have the electrician review the capacitor bank and the tariff's treatment of leading energy. The assumed lagging rule, 0.2% of energy charges per point below 90%, gives USD 155. |

**Where the energy goes.** Use is concentrated on weekdays with a midday dip. The low-use group represents 8% of energy. Investigating efficiency during higher-use periods requires output in tons and records of what was running.

**Which days to review.** Ask about the 13 low-use weekdays and the seven January days with at least 22 active hours. Check 6 July and 4 September for unusually high loads within ordinary-length shifts. Use shift records to establish the cause.

**Meter checks.** We corrected midnight stamps and reconciled energy three ways. The low-use classification came from the energy readings. Confirm operating states with the shift managers before changing equipment schedules.
:::

## What to charge and what to say no to

Quote USD 700 to 1,100 for 12 to 16 hours as an assumed fixed price based on a rate of USD 55 to 70 per hour. Include one round of questions. Use the time for clock repair and reconciliation, the idle split, billing scenarios, unusual dates and the board handoff.

Keep the scope to evidence and conditional estimates. Equipment design and purchases belong with an electrician or energy engineer. A forecast for next year's bill needs the bills and a separate scope. Price quarterly updates or a reusable reporting script separately.
