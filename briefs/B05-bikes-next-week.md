---
id: "B05"
title: How many bikes next week?
part: clients
weeks: "12"
hours: 14
data: [bike_hourly]
summary: A bike-sharing start-up wants to know how many rentals to expect each hour next week, with a safe upper number, and how many people to put on shift.
client: Dockside Bikes, a city bike-sharing start-up
sector: small business
budget: 12 to 16 hours, USD 600 to 1,000 (an assumption, see the last section)
---

## The message

> **Subject:** planning next week
>
> Hello, we are small and we plan the week by feel. Some days we have too many people standing around, and last autumn there were hours when the line was out the door and bikes ran out. I would like a number for each hour of next week: how many rentals, how many bikes to have ready, how many people at the desk. And I do not want a number that is right on average and wrong when it matters.
>
> One person at the desk handles about 40 rentals an hour, a ride lasts about 45 minutes, a desk hour costs me about 12 dollars. Please keep it simple enough that I can run it myself on Sunday night.
>
> Cheers, Mia

## What you have

The UCI “Bike Sharing Dataset” records hourly rentals from Capital Bikeshare in Washington, D.C., from 1 January 2011 through 31 December 2012. The owner and start-up in this brief are fictional. A row contains counts of rentals, calendar fields and weather observed during that hour.

The file lacks station inventories, ride lengths, prices and weather forecasts. Use Mia's desk capacity, wage and ride duration from the message. Assume a lost margin of USD 3 per unserved rental, the contribution Mia would have kept from serving that rental. You have ten days and 12 to 16 hours of work.

By the end you can

- make an hourly forecast, an estimate of future rentals, using information available when the plan is issued,
- compare a fitted model with the same hour last week and the average of that hour over the previous four weeks,
- check exceedances, the hours when actual rentals rise above the planning bound,
- turn forecasts into staffing and bike estimates with explicit cost assumptions.

Review [baselines](07-magic-signal-background.html) and [forecast backtests](12-forecasting-load.html). Run the cells in order. First make one timestamp per row by adding the hour to its date. `date_range` builds the complete hourly index, and `difference` finds hours on that index that have no row.

```python
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from coursekit import load, path, sql, C, style
plt = style()

b = load("bike_hourly")
b["ts"] = b.dteday + pd.to_timedelta(b.hr, unit="h")
full = pd.date_range(b.ts.min(), b.ts.max(), freq="h")
gaps = full.difference(pd.DatetimeIndex(b.ts))
print(len(b), "rows from", b.ts.min(), "to", b.ts.max(), "| hours that should exist but do not:", len(gaps))
print("missing hours by hour of day (night hours dominate):", pd.Series(gaps.hour).value_counts().sort_index().head(8).to_dict())
print("days with the most missing hours:", {str(k): int(v) for k, v in pd.Series(gaps.date).value_counts().head(3).items()})
print("average rentals per hour, 2011:", round(b.cnt[b.yr == 0].mean()), "| 2012:", round(b.cnt[b.yr == 1].mean()))
```

There are 165 missing hours. Many fall before dawn, but 29 October 2012 alone has 23. A gap could mean zero rentals, a closure or missing reporting. The reference fills historical gaps with zeros and carries that assumption into its error and cost estimates.

## Before you start

::: details What will you know at the forecast origin?
The forecast origin is the time you issue the prediction. Fix it at Sunday night after the latest rentals are recorded. Next week's calendar and prior rental counts are available. Use actual weather from those future hours only in a separate diagnostic.
:::

::: details What is a good spreadsheet comparison?
A baseline is a rule the model has to beat. The training cutoff is the time before which the model can use observed counts to learn. Try the same hour a week ago and the average of the same hour in the previous four weeks. Compare all rules on the same later hours. Keep the spreadsheet option if a more complex method gives too little improvement.
:::

::: details What does rent out of bikes mean for this analysis?
The recorded count is the number of rentals that took place. If customers gave up before renting, the count can understate demand. The file also lacks the station inventories and return patterns needed to explain stockouts.
:::

::: details Is an hourly bound the same as a staffing promise?
The bound is a planning number you expect actual rentals to exceed in a small share of hours. Staff come in whole people. Their rounded capacity can still cover an hour whose count passes the bound.
:::

## Deliverable

Assume the desk opens at 06:00 and closes at 22:00. Include the hour starting at 21:00. Rentals measure demand served. Without station stocks and trips you cannot infer a unique number of physical bikes.

Before opening the solution, put fit dates, error dates and test dates on one timeline. Decide what the two spreadsheet rules know on Sunday. Write down how you will turn the bound into whole people and how you will charge for shortages.

1. Give Mia an hourly plan and a daily table with the point-forecast peak, its upper bound, and the maximum bikes and staff needed during opening hours.
2. Give her a staffing rule she can rerun and show how it compares with “same as last week.”
3. Write a one-page note that opens with the action and explains cost, errors and limits.
4. Deliver rerunnable code with the time split visible.

Scoring (10 points):

- **2** Test later weeks, compare both baselines and explain the random-split diagnostic.
- **2** Inspect missing hours and document the fill assumption.
- **2** Measure exceedances on held-out weeks.
- **2** Compare staffing rules in desk hours and money under stated assumptions.
- **2** Give a clear action and discuss weather, holidays and growth.

## Reference solution

### What can the week ahead borrow from previous weeks?

Suppose the same hour over the last four weeks had 40, 60, 80 and 100 rentals, in that order. The same-hour-last-week rule predicts 100. The four-week rule predicts $(40+60+80+100)/4=70$. Each earlier count is a lag, a value observed at a fixed time before the target.

In the cell, `reindex` adds one row for each missing historical hour and seven future days. Fill historic counts only. `shift(168)` brings forward the corresponding hour one week earlier because $7\times24=168$. The rolling level averages the 168 hours ending one week before the target hour. It gives the model a recent demand level even for a noisy individual hour.

Measure mean absolute error (MAE), the average distance between actual and predicted counts. For actual counts 40 and 70 and predictions 50 and 65, the MAE is $(|40-50|+|70-65|)/2=7.5$ rentals per hour. In general, average $|y_i-\hat y_i|$ across the test hours $i$, with $y_i$ observed and $\hat y_i$ forecast.

```python
df = b.set_index("ts").reindex(pd.date_range(b.ts.min(), b.ts.max() + pd.Timedelta(days=7), freq="h"))
future = df.index > b.ts.max()
df.loc[~future, "cnt"] = df.loc[~future, "cnt"].fillna(0)          # gaps: assumed no rentals
cal = b.groupby("dteday")[["holiday", "workingday"]].max()
day = pd.Series(df.index.normalize(), index=df.index)
df["hour"], df["dow"], df["month"] = df.index.hour, df.index.day_of_week, df.index.month
df["holiday"] = day.map(cal.holiday).fillna(0).to_numpy()
df["workingday"] = day.map(cal.workingday).fillna(((df.dow < 5)).astype(int)).to_numpy()
df.loc["2013-01-01", ["holiday", "workingday"]] = [1, 0]            # our assumption for next week: New Year's Day
for L in (168, 336, 504, 672):
    df[f"lag{L}"] = df.cnt.shift(L)
df["lagmean"] = df[["lag168", "lag336", "lag504", "lag672"]].mean(axis=1)
df["lvl"] = df.cnt.rolling(168).mean().shift(168)
F = ["hour", "dow", "month", "holiday", "workingday", "lag168", "lag336", "lag504", "lag672", "lagmean", "lvl"]
past = df[~future].dropna(subset=["lag672", "lvl"])
split = pd.Timestamp("2012-10-01")                                   # a Monday
train, test = past[past.index < split], past[past.index >= split]
print(f"train {len(train):,} hours, test {len(test):,} hours ({test.index.min().date()} to {test.index.max().date()})")
mae = lambda p: float(np.abs(test.cnt - p).mean())
print(f"mean demand in test: {test.cnt.mean():.0f} rentals per hour")
print(f"MAE same hour last week: {mae(test.lag168):.1f} | average of last four weeks: {mae(test.lagmean):.1f}")
```

The October split leaves 14,664 training hours and 2,208 later hours. The test average is 215 rentals per hour. Read the two printed errors as the starting comparison for the model.

### How much does the model improve the forecast?

Rentals vary from quiet nights to rush hours. Fit on $\log(1+y)$, where $y$ is the hourly count. Adding one allows zero rentals. For example, if equally likely counts are 0 and 8, their mean is 4. Their average on the transformed scale is $(\log 1+\log 9)/2=\log 3$, which back-transforms to 2. Treat the back-transformed prediction as a typical count for planning. The output column later called `expected` uses that prediction.

The code fits small trees in sequence to reduce prediction error, a method called gradient boosting. Read the first `fit` as learning from the earlier rows and `predict` as scoring later rows. `log1p` and `expm1` carry the counts to the transformed scale and back. Clipping keeps the forecast nonnegative.

```python
gb = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
model = gb().fit(train[F], np.log1p(train.cnt))
pred = np.expm1(model.predict(test[F])).clip(0)
print(f"MAE model, time split: {mae(pred):.1f}")
rng = np.random.default_rng(0)
mask = rng.random(len(past)) < 0.8
rs = gb().fit(past[mask][F], np.log1p(past.cnt[mask]))
rs_mae = np.abs(past.cnt[~mask] - np.expm1(rs.predict(past[~mask][F])).clip(0)).mean()
print(f"MAE of the same model on a random 20% of hours: {rs_mae:.1f} (too good to be true)")
W = ["weathersit", "temp", "hum", "windspeed"]
wm = gb().fit(train[F + W], np.log1p(train.cnt))
print(f"MAE if next week's observed weather were known (it is not): {np.abs(test.cnt - np.expm1(wm.predict(test[F + W])).clip(0)).mean():.1f}")
```

| Forecast or diagnostic | MAE (rentals per hour) |
|---|---:|
| Same hour last week | 75.9 |
| Same hour, average of last four weeks | 63.7 |
| Model fitted through September | 59.3 |
| Model evaluated on randomly held-out hours | 42.1 |
| October split with realized weather | 46.3 |

The model beats the four-week rule by 4.4 rentals per hour on the forward split. The random split puts nearby hours and later dates in training. It also leaks held-out rental counts into training because later training rows can include those counts in lag and rolling features. The test hours cover a different mix of periods. Its lower error does not estimate what Mia can expect on future weeks.

::: details Going deeper
The weather comparison keeps the forward split and adds actual weather in the scored hour. The reduction shows the potential value of weather information. Measuring the value of a real Sunday forecast requires archived forecasts available at that cutoff. The random split also changes the mix of test hours, so the difference in MAE cannot isolate the effect of the split alone.
:::

**Quick check.** When you issue the whole week at once, can Friday use Thursday's actual rentals from that same week?

::: details Answer
They arrive after the forecast origin. Last week's Thursday rentals are already available, as are calendar features for the coming Friday.
:::

### How far above the forecast should you plan?

Look at recent underpredictions for similar hours. With a forecast of 19 and an observed count of 29, the transformed error is $\log(30)-\log(20)=\log(1.5)$. If the chosen error cutoff were $q=\log(1.5)$, a future forecast of 39 would get an upper bound of $(1+39)\times1.5-1=59$.

In general the bound is $\exp[\log(1+\hat y)+q]-1$. Here $\hat y$ is the forecast and $q$ is a quantile of recent transformed errors, a cutoff with a specified fraction of errors at or below it. A 90% cutoff aims for about 10% exceedances, hours when observed counts go above the bound.

| Job | Time used |
|---|---|
| First point forecast and baseline comparison | Fit through September. Score October through December. |
| Weekly upper-bound backtest | Fit a separate model through July. From August onward, save transformed errors. Use only the previous eight weeks of errors for each October–December test week. |
| Final plan | Fit through December. Reuse recent errors from the model fitted through July. Predict 1–7 January. |

The backtest replays decisions with the information available at each forecast origin. One fitted model stays fixed after July for this comparison. `np.select` puts hours in separate groups, such as overnight and morning rush. In `add_bounds`, `hist` supplies the earlier errors and `cur` supplies the hours to plan. `map` looks up the cutoff for each row's group.

```python
fit_end = pd.Timestamp("2012-08-01")
m1 = gb().fit(past[past.index < fit_end][F], np.log1p(past.cnt[past.index < fit_end]))
ev = past[past.index >= fit_end].copy()
ev["pred"] = np.expm1(m1.predict(ev[F])).clip(0)
ev["err"] = np.log1p(ev.cnt) - np.log1p(ev.pred)
ev["band"] = np.select([ev.hour < 6, ev.hour < 10, ev.hour < 16, ev.hour < 20], [0, 1, 2, 3], 4)
def add_bounds(week_start, level=0.9):
    hist = ev[(ev.index < week_start) & (ev.index >= week_start - pd.Timedelta(weeks=8))]
    cur = ev[(ev.index >= week_start) & (ev.index < week_start + pd.Timedelta(weeks=1))].copy()
    q = {k: np.quantile(hist.err[hist.band == k], level) for k in range(5)}
    for lv in (0.9, 0.95):
        qq = {k: np.quantile(hist.err[hist.band == k], lv) for k in range(5)}
        cur[f"up{int(lv * 100)}"] = np.expm1(np.log1p(cur.pred) + cur.band.map(qq))
    return cur
t = pd.concat([add_bounds(w) for w in pd.date_range(split, test.index.max(), freq="7D")])
print(f"test weeks: {t.index.normalize().nunique() // 7}; MAE of this model: {np.abs(t.cnt - t.pred).mean():.1f}")
for lv in (90, 95):
    print(f"upper bound {lv}%: exceeded in {100 * (t.cnt > t[f'up{lv}']).mean():.1f}% of hours (target {100 - lv}%)")
print("share of rush hours (7-9 and 16-19) above the 90% bound:", f"{100 * (t.cnt > t.up90)[t.hour.isin([7, 8, 9, 16, 17, 18, 19])].mean():.1f}%")

fig, ax = plt.subplots(figsize=(9, 3.8))
w = t["2012-10-22":"2012-11-04"]
ax.fill_between(w.index, 0, w.up90, color=C.blue, alpha=.15, label="Up to the 90% upper bound")
ax.plot(w.index, w.pred, color=C.blue, lw=1.2, label="Forecast")
ax.plot(w.index, w.cnt, color=C.orange, lw=1.2, label="Rental counts (gaps filled with zero)")
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.set_ylabel("Rentals per hour"); ax.set_xlabel("Day (22 Oct to 4 Nov 2012)")
ax.set_title("Forecasts and rental counts around the late-October disruption")
ax.legend(loc="upper left", ncol=3)
plt.show()
```

The fixed July model has MAE 60.9 on the replay. Compare exceedances with their targets.

| Bound and hours | Observed exceedance | Overall target |
|---|---:|---:|
| 90%, all test hours | 9.1% | 10% |
| 95%, all test hours | 4.7% | 5% |
| 90%, morning and evening rush hours | 7.0% | 10% |

These are averages across the replay periods. Look at the late-October disruption separately. Counts far below the forecast can leave a costly excess of staff while still counting as successful coverage.

::: details Going deeper
The plot shades from zero to the upper bound. Crossing the top is the exceedance counted in the table. The shaded region is one-sided. Changes in season and unusual events can shift future exceedance rates. The check below measures what happens when the forecast model is refitted at each origin.
:::

### What happens when the forecast model is refitted at issue time?

Replay the January procedure on the 13 complete Monday-start weeks from October through December. At each cutoff, refit on all earlier hours and use the same eight-week window of errors from the fixed July model that the January plan uses. Each week gets its own cutoffs by hour band. The final Monday is outside this complete-week comparison.

```python
refitted_weeks = []
week = pd.Timedelta(weeks=1)
for start in pd.date_range(split, test.index.max() + pd.Timedelta(hours=1) - week, freq="7D"):
    earlier = past[past.index < start]
    cur = ev[(ev.index >= start) & (ev.index < start + week)].copy()
    refit = gb().fit(earlier[F], np.log1p(earlier.cnt))
    cur["pred"] = np.expm1(refit.predict(cur[F])).clip(0)
    errors = ev.loc[ev.index < start]
    recent = errors.loc[errors.index.max() - 8 * week:]
    for level in (90, 95):
        cutoff = recent.groupby("band").err.quantile(level / 100)
        cur[f"up{level}"] = np.expm1(np.log1p(cur.pred) + cur.band.map(cutoff))
    refitted_weeks.append(cur)
refitted = pd.concat(refitted_weeks)
fixed_same_weeks = t.loc[refitted.index]
for label, hours in (("fixed July fit", fixed_same_weeks), ("refit at issue time", refitted)):
    print(f"{label}: {len(hours)} hours, MAE {np.abs(hours.cnt - hours.pred).mean():.1f}, "
          f"90% exceedance {100 * (hours.cnt > hours.up90).mean():.1f}%, "
          f"95% exceedance {100 * (hours.cnt > hours.up95).mean():.1f}%")
```

| Replay on 2,184 hours | MAE | Above 90% bound | Above 95% bound |
|---|---:|---:|---:|
| Original fixed July procedure on the same weeks | 60.7 | 8.9% | 4.6% |
| January-style refit at each cutoff | 61.1 | 11.8% | 6.5% |

The refit replay exceeded both targets. It matches the January calibration window, including the error at its lower endpoint, which adds one hour relative to the original fixed-fit window. These are historical rates over complete Monday-start weeks. The January plan starts on Tuesday and includes New Year's Day.

### How much does one more person cost?

Suppose the bound is 85 rentals, staff can each serve 40 and the observed count is 105. Round $85/40$ up to three staff, with capacity 120, so the hour has an exceedance and zero unserved rentals. Two staff could handle 80, leaving 25 unserved. At Mia's wages and the assumed lost margin, three cost $3\times12=36$ dollars. Two would cost $2\times12+25\times3=99$ dollars including lost margin.

For a planning count $b$ in an open hour, set staff to $s=\max(1,\lceil b/40\rceil)$, where the ceiling rounds up to a whole person. An hour with $y$ observed rentals has $u=\max(0,y-40s)$ unserved under the desk-capacity assumption. Compare costs of $12s+\ell u$, where $\ell$ is lost margin per rental.

In the cell, the open-hour mask selects 06:00 through the hour starting at 21:00. `np.ceil` rounds up and `clip` enforces the minimum. The cost calculation reports weekly averages. There are 13 full weeks plus the final Monday in the scored hours, so the code divides by the corresponding fractional number of weeks.

```python
PER, WAGE, LOSS = 40, 12, 3
open_h = t[(t.hour >= 6) & (t.hour <= 21)]
rules = {"same as last week": open_h.lag168, "forecast": open_h.pred, "90% upper bound": open_h.up90, "95% upper bound": open_h.up95}
rows = {}
for k, v in rules.items():
    staff = np.ceil(v / PER).clip(lower=1)
    unserved = (open_h.cnt - PER * staff).clip(lower=0)
    weeks = len(open_h) / (16 * 7)
    rows[k] = {"desk hours per week": staff.sum() / weeks, "hours short of staff, %": 100 * (unserved > 0).mean(),
               "rentals lost, % of all": 100 * unserved.sum() / open_h.cnt.sum(),
               "cost per week, USD": (WAGE * staff.sum() + LOSS * unserved.sum()) / weeks}
res = pd.DataFrame(rows).T
print(res.round(1).to_string())
for loss in (0, 1, 3, 5):
    c = {k: (WAGE * np.ceil(v / PER).clip(lower=1).sum() + loss * (open_h.cnt - PER * np.ceil(v / PER).clip(lower=1)).clip(lower=0).sum()) / weeks
         for k, v in rules.items()}
    print(f"lost margin {loss} USD per rental: cheapest rule is {min(c, key=c.get)} ({min(c.values()):,.0f} USD per week)")

fig, ax = plt.subplots()
ax.bar(res.index, res["cost per week, USD"], color=[C.muted, C.orange, C.blue, C.aqua])
ax.set_ylabel("Desk wages plus lost margin (USD per week)")
ax.set_title("Staffing for the upper bound costs least")
plt.show()
```

| Staffing rule | Desk hours/week | Open hours short | Rentals unserved | USD/week at USD 3 lost margin |
|---|---:|---:|---:|---:|
| Same as last week | 964.1 | 32.5% | 10.5% | 22,132.9 |
| Point forecast | 927.7 | 40.1% | 8.9% | 20,042.2 |
| 90% upper bound | 1,259.9 | 4.6% | 0.7% | 15,822.8 |
| 95% upper bound | 1,369.7 | 2.6% | 0.4% | 16,844.7 |

The 90% rule costs least at the stated USD 3 margin. The output also checks USD 0, 1 and 5: the point forecast wins at 0 and 1, and the 90% rule still wins at 5.

**Quick check.** Why might Mia prefer a rule with more shortages?

::: details Answer
If the contribution from each rental is small, paying for extra desk hours can cost more than the margin those hours save. At the tested USD 1 per unserved rental, the point forecast is cheapest.
:::

### How much do assumed zeros affect the scores?

Repeat the fixed-fit scoring with and without hours whose counts were filled, both overall and on 29–30 October, when 36 of 48 hourly records are missing. The code keeps the same forecasts, bounds and staffing rules so the comparison isolates treating a missing outcome as zero. Cost is per scored open hour in this check so both denominators are explicit. Wages for excluded hours would still be owed if the desk were open and staffed.

```python
for period, hours in (("full replay", t), ("29–30 October", t.loc["2012-10-29":"2012-10-30"])):
    recorded = hours.loc[~hours.index.isin(gaps)]
    for label, scored in (("zero-filled outcomes", hours), ("recorded outcomes", recorded)):
        print(f"{period}, {label}: {len(scored)} hours, MAE {np.abs(scored.cnt - scored.pred).mean():.1f}, "
              f"90% exceedance {100 * (scored.cnt > scored.up90).mean():.1f}%, "
              f"95% exceedance {100 * (scored.cnt > scored.up95).mean():.1f}%")
        scored_open = scored[scored.hour.between(6, 21)]
        cost = {}
        for rule, planning_counts in rules.items():
            staff = np.ceil(planning_counts.loc[scored_open.index] / PER).clip(lower=1)
            unserved = (scored_open.cnt - PER * staff).clip(lower=0)
            cost[rule] = round(float((WAGE * staff + LOSS * unserved).mean()), 2)
        print(f"  USD per scored open hour ({len(scored_open)} hours):", cost)
```

Across the full replay, removing the 40 filled outcomes lowers MAE from 60.9 to 58.3 and moves the 90% exceedance rate from 9.1% to 9.2%. The 90% rule still has the lowest cost at USD 3 lost margin, about USD 141 per scored open hour. On 29–30 October, MAE rises from 226.2 to 238.2 and there are zero exceedances among the 12 recorded hours. The point forecast is cheapest on the nine recorded open hours in that window. The check leaves zeros in the model's training counts, lag inputs and calibration errors. The missing demand and the reason for each gap remain unknown.

### What goes on the schedule?

For this file, the next seven dates start on Tuesday 1 January after the final Monday's data. That is a different forecast origin from Mia's recurring Sunday routine. Set New Year's Day in the calendar, refit on the full history, and apply recent error quantiles from the July model.

The bike calculation treats an hour's starts as evenly spread and each bike as busy for about $45/60=0.75$ hours. Multiply the upper bound by 0.75 and round up. This approximates the number of serviceable bikes to have available to support concurrent rides at a steady rate. At a planning count of 41 rentals per hour, the rule calls for two desk staff and 31 bikes, since $\lceil41\times0.75\rceil=31$. Station shortages, clustered starts and bikes still out from the previous hour can change inventory needs.

The `groupby(...).pred.idxmax()` call finds the timestamp of the largest point forecast each day. The first table displays those rows. The second reports daily capacity maxima over open hours, which can fall at a different hour. Use the hourly plan in `nxt` to schedule shifts.

```python
final = gb().fit(past[F], np.log1p(past.cnt))
nxt = df[future].copy()
nxt["pred"] = np.expm1(final.predict(nxt[F])).clip(0)
nxt["band"] = np.select([nxt.hour < 6, nxt.hour < 10, nxt.hour < 16, nxt.hour < 20], [0, 1, 2, 3], 4)
hist = ev[ev.index >= ev.index.max() - pd.Timedelta(weeks=8)]
q90 = {k: np.quantile(hist.err[hist.band == k], 0.9) for k in range(5)}
nxt["up90"] = np.expm1(np.log1p(nxt.pred) + nxt.band.map(q90))
nxt["bikes"] = np.ceil(nxt.up90 * 0.75)                  # a ride lasts about 45 minutes
nxt["staff"] = np.ceil(nxt.up90 / PER).clip(lower=1)
pk = nxt.loc[nxt.groupby(nxt.index.date).pred.idxmax()]
out = pd.DataFrame({"day": pk.index.strftime("%a %d %b"), "point peak hour": pk.hour.to_numpy(), "expected": pk.pred.round().astype(int).to_numpy(),
                    "upper bound": pk.up90.round().astype(int).to_numpy(), "bikes ready": pk.bikes.astype(int).to_numpy(), "people at desk": pk.staff.astype(int).to_numpy()})
print(out.to_string(index=False))
next_open = nxt[nxt.hour.between(6, 21)]
daily_capacity = next_open.groupby(next_open.index.strftime("%a %d %b"), sort=False).agg(
    max_bikes=("bikes", "max"), max_staff=("staff", "max")
).astype(int)
print("Daily capacity maxima during opening hours")
print(daily_capacity.to_string())
print("desk hours next week, 6 to 21:", int(next_open.staff.sum()))
```

Tuesday's point peak is at 17:00 with a displayed bound of 468 rentals. Tuesday's open-hour maxima are 351 bikes and 12 staff. The full week totals 980 desk hours during opening hours. Treat the holiday row with care because Christmas weeks supply some of its history.

::: details Memo to the client
**What to do.** For this first plan, use the 1–7 January schedule. Put one person on the desk per 40 rentals in the upper number, rounded up, with at least one person during opening hours. The schedule has 980 desk hours. Use the bike column as a starting estimate and check it against your fleet.

**What it costs.** At USD 12 per desk hour and USD 3 of margin lost per rental you cannot serve, the replay costs about USD 15,800 a week with this rule, versus USD 22,100 with last week's count. At USD 1 of lost margin, the plain forecast costs least among the tested rules.

**How often it falls short.** In the fixed July replay, rentals exceeded the upper number in 9.1% of hours and staffing fell short in 4.6% of open hours. When we replayed the January refit procedure on 13 complete weeks, rentals exceeded the 90% bound in 11.8% of hours. Overstaffing is possible during disruptions such as late October.

**What to check each Sunday.** Forecast the coming week using the calendar and recent rentals. The file lacks weather forecasts, station inventories and actual ride durations. We treated missing past hours as zero. Holiday schedules and rapid growth can change the error pattern. Average recorded hourly rentals rose from 144 to 235 between the two years, about 63% using the rounded averages.
:::

## What to charge and what to say no to

A fixed USD 600 to 1,000 for 12 to 16 hours is an assumed hours-times-rate quote. Include a sheet or script Mia can run each Sunday. Price a recurring forecast review separately.

Offer an hourly estimate, its upper bound and the measured exceedance rate. Storms and special events need information at the time of issue, and realized future weather belongs only in the diagnostic. A live feed is a separate project.
