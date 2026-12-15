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

Hourly rentals for two years, 1 January 2011 to 31 December 2012: total, casual and registered users, plus the calendar (hour, weekday, holiday, working day) and the weather in each hour. The data is real, from the Capital Bikeshare system in Washington D.C. (UCI "Bike Sharing Dataset"); the company and the owner are invented. The weather columns are what happened, not what was forecast.

What it does not have: bike counts per station, ride length, prices, or a weather forecast. Mia's 45-minute ride, 40 rentals per desk hour and 12-dollar desk hour are her numbers. The 3-dollar margin lost per rental that cannot be served is our assumption.

Budget: 12 to 16 hours. Deadline: ten days, in time for the January schedule.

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

## Before you start

::: details What exactly is being forecast, and for when?
Rentals starting in each hour of the next seven days, made on Sunday night. That fixes what you may use: the calendar, and the demand of the weeks before. It does not include the weather of next week, because nobody has it. Say what the weather would add if somebody gave it to you.
:::

::: details Why not a random 80/20 split?
Neighbouring hours are nearly copies of each other, and demand grew by 63% from 2011 to 2012. A random split lets the model peek at the hours around every test hour. Test on the last weeks, as if you were forecasting them. Show how optimistic a random split is.
:::

::: details What is the baseline to beat?
"Same hour last week" and "average of the last four weeks, same hour". If a model does not beat them clearly, use them. Mia can run them in a spreadsheet.
:::

::: details What is a gap in the file?
Hours with no rows are mostly night hours, where no rental is plausible. They also cluster on a few days, such as the end of October 2012. Decide what they are before you fill them, and say what you filled with.
:::

::: details What does a "number that is right when it matters" mean?
Mia cares about busy hours, so the useful figure is an upper bound that is exceeded rarely, not the average. Say what share of hours exceed it, and check that share on weeks the model has not seen.
:::

## Deliverable

1. **A table for next week**: for each day, the peak hour, the expected rentals, an upper bound, the bikes to have ready, the people at the desk.
2. **A staffing rule** Mia can apply herself, with the evidence that it beats her current habit (same as last week) on weeks that were held out.
3. **A one-page note** in plain English: what to do on Sunday night, what it costs, how often it will be wrong, what you do not know.
4. **The code**, runnable from the raw file, with the time split visible.

Scoring (10 points):

- **2** The split is by time, a baseline is beaten or honestly kept, and a random split is shown to be optimistic.
- **2** The gaps in the file are examined and handled on purpose.
- **2** The upper bound is checked on held-out weeks and its real exceedance rate is reported.
- **2** The staffing rule is compared with Mia's current habit in hours and in money, with the assumptions written down.
- **2** The note starts with the action, has no jargon, and says what is not known (weather, holidays, growth).

## Reference solution

Fill the gaps with zero rentals (and say so), add the calendar, and build features that exist on Sunday night: the same hour one to four weeks earlier, and the level of the week before that.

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

A first model on the log scale (counts vary by orders of magnitude between night and rush hour), and what a random split would have told us.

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

Intervals. Weather is the big unknown, so the errors change from season to season. Fit the model to the end of July, measure its errors in each of the eight weeks before every test week, and use those errors to build the upper bound. The error pattern depends on the time of day, so the bands are by hour group.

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
ax.plot(w.index, w.cnt, color=C.orange, lw=1.2, label="Actual rentals")
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.DayLocator(interval=2)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax.set_ylabel("Rentals per hour"); ax.set_xlabel("Day (22 Oct to 4 Nov 2012)")
ax.set_title("A storm week breaks any forecast; the bound covers normal days")
ax.legend(loc="upper left", ncol=3)
plt.show()
```

The staffing rule: staff for the upper bound, one person per 40 rentals, at least one person in the open hours (6 to 21). Compare with Mia's habit, "same as last week", on the held-out weeks. The wage and the lost margin are assumptions.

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

Next week: 1 to 7 January 2013. The model is refitted on everything up to 31 December, and the error quantiles come from the last eight weeks of the check above.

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
out = pd.DataFrame({"day": pk.index.strftime("%a %d %b"), "peak hour": pk.hour.to_numpy(), "expected": pk.pred.round().astype(int).to_numpy(),
                    "upper bound": pk.up90.round().astype(int).to_numpy(), "bikes ready": pk.bikes.astype(int).to_numpy(), "people at desk": pk.staff.astype(int).to_numpy()})
print(out.to_string(index=False))
print("desk hours next week, 6 to 21:", int(nxt[(nxt.hour >= 6) & (nxt.hour <= 21)].staff.sum()))
```

::: details Memo to the client
**What to do on Sunday night.** Staff each hour of next week by the table: one person for every 40 rentals in the upper bound, at least one person from 6 to 21. For next week that is 980 desk hours. Have ready, at the rush hours, the number of bikes in the table. Do not use "same as last week": it is the most expensive of the rules we tried.

**Why.** We replayed the last 13 weeks of 2012 as if we were planning them each Sunday. The habit "same as last week" leaves the desk short in 32.5% of open hours and loses 10.5% of rentals. Staffing for the upper bound is short in 4.6% of hours and loses 0.7%. With your 12-dollar desk hour and an assumed 3 dollars of margin lost per rental that cannot be served, that is about 15,800 dollars a week against 22,100 for the habit. If a lost rental costs you 1 dollar or less, staffing for the plain forecast is cheaper; at 3 dollars or more the upper bound wins.

**How often will it be wrong?** The upper bound was built to be exceeded in about 10% of hours. On the weeks we held out it was exceeded in 9.1% of hours. That is on average. The week of the late-October storm was far below any forecast, and weeks with an unusual holiday are much less reliable. New Year's Day is a holiday, and the weeks before it were Christmas weeks, so treat Tuesday 1 January with extra care.

**The model against the simple rules.** The model is off by about 61 rentals an hour on average, against 76 for "same hour last week" and 64 for "average of the last four weeks". That is better, not magic: the average hour has 215 rentals. If somebody could tell us next week's weather, the error would fall to about 46. The weather forecast is the biggest thing we cannot give you.

**What is not known.** We do not know how many bikes you own, how long a ride really lasts, or what a lost rental costs you. We filled missing hours with zero rentals. We have two years of history, so the winter that is coming has only one earlier winter to learn from. If your business grows the way this one did in 2012 (63% more rentals than in 2011), check the forecast against reality every Monday and tell us when it drifts.
:::

## What to charge and what to say no to

These figures are assumptions to adapt, not market facts. 12 to 16 hours is about USD 600 to 1,000 (an assumption: hours x your rate), fixed, including a sheet or short script Mia can run each Sunday. A weekly check of the forecast against reality could be a small monthly fee.

Say no to:

- **"Exact" numbers per hour.** Give the expected value and the upper bound, and say how often the bound fails.
- **Promising to forecast storms and special events.** The file has none of that information.
- **Using next week's observed weather in the model.** In real life nobody has it. Say how much a forecast would add, and leave it there.
- **A live system.** A script she runs on Sunday is the deliverable. A live feed is a separate project.
