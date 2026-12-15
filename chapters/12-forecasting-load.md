---
id: "12"
title: Forecasting electricity load
part: industry
weeks: "12"
hours: 24
data: [eu_load, weather_madrid]
summary: Forecast Spain's hourly electricity load a day ahead, validate it with an expanding-window backtest, test whether its intervals are honest, and compare it with the grid operator's own forecast.
---

## The problem

An electricity retailer buys energy before its customers use it. Buying too little means paying the balancing price to cover the gap. Buying too much means selling the surplus, possibly at a lower price. You need a forecast for every hour and a buying rule that accounts for both costs.

Use Spain's national load as a worked example. By the end you can

- audit which inputs exist at the time a forecast is issued,
- compare a model with a weekly baseline and the grid operator on the same hours,
- measure the uncertainty in that comparison without splitting up days,
- check a forecast band and choose an order quantity under unequal costs.

You will use [indexed tables](01-python-for-julia-users.html), [quantiles and bootstrap resampling](02-probability-by-simulation.html), and [boosting and leakage](07-magic-signal-background.html).

## The data

Madrid gives a single weather proxy for a country with many climates. It cannot capture every regional heat wave. Picture issuing a forecast at noon for tomorrow. Yesterday’s readings are available, this evening’s load is still unknown and tomorrow’s observed weather arrives too late. Draw that line before choosing any input.

**Load** is power demanded, in megawatts (MW). Energy is power integrated over time, in megawatt-hours (MWh). An average load of 20 MW for an hour uses 20 MWh. If the next hour averages 30 MW, the two hours use $20+30=50$ MWh.

Each row in `eu_load` is one hour for one country. Actual load, the operator's day-ahead forecast and solar generation come from ENTSO-E via Open Power System Data. The Madrid weather table comes from ERA5 via Open-Meteo. ERA5 is a **reanalysis**, a reconstruction of historical weather from observations and a model. One city's weather is a coarse proxy for a whole country's conditions.

Start by indexing Spain's rows by timestamp. Then `reindex(full)` aligns the table to every expected UTC hour, adding missing values where records are absent. To find consecutive gaps, compare the missing-value flag with its previous value using `shift()`. The cumulative sum of changes labels each run so `groupby` can count the missing hours in it.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from dateutil.easter import easter
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from statsmodels.stats.diagnostic import acorr_ljungbox

raw, wx = load("eu_load"), load("weather_madrid")
es = raw[raw["country"] == "ES"].set_index("ts")
print(raw["country"].unique(), "| ES rows:", len(es), "|", es.index.min(), "to", es.index.max())
print(es[["load_mw", "load_forecast_mw", "solar_mw"]].describe().loc[["count", "min", "max"]].round(0))
full = pd.date_range("2015-01-01", "2020-09-30 23:00", freq="h")
es = es.reindex(full)
print("hours:", len(full), "| missing load:", es["load_mw"].isna().sum(), "| missing operator forecast:", es["load_forecast_mw"].isna().sum())
gap = es["load_mw"].isna(); runs = gap.groupby((gap != gap.shift()).cumsum()).sum()
print("longest run of missing load (hours):", int(runs.max()), "| weather rows:", len(wx), "| wind_mw all missing for ES:", es["wind_mw"].isna().all())
```

The raw Spain slice includes an extra boundary timestamp before the chosen grid. Read the gap counts on the regular grid, which runs from January 2015 through September 2020.

| What to inspect | Result |
|---|---:|
| Hours on regular grid | 50,400 |
| Recorded load range (MW) | 16,575–41,015 |
| Missing load hours on grid | 22 |
| Longest run of missing load | 8 hours |
| Missing operator forecast hours on grid | 2 |
| Weather rows | 50,400 |

Spain's wind column is empty in this release. In the worked analysis, **linear interpolation** fills short gaps by drawing a line between observed neighbours. If the values are 10, missing, 14, it fills in 12. That uses the following observation and can leak information across the issue time. Flag these rows when designing a live evaluation.

## Time is the first bug: UTC, local time and daylight saving

UTC is the continuous time scale used for the hourly index. The local clock tells you when people wake up or go to work. Around the daylight-saving change, consecutive UTC rows can have local clock labels such as 01:00, 03:00, 04:00. The elapsed steps are still one hour.

`tz_localize("UTC")` tells pandas what time zone the original timestamp labels mean. `tz_convert` expresses those same instants in Madrid time. Group ones by local date to count how many rows each date received.

```python
local = full.tz_localize("UTC").tz_convert("Europe/Madrid")
days = pd.Series(1, index=local).groupby(local.date).sum(); days.index = pd.to_datetime(days.index)
print("local days:", len(days), "| with 23 hours:", int((days == 23).sum()), "| with 25 hours:", int((days == 25).sum()))
print(days[days != 24].loc["2019-01-01":"2019-12-31"])
```

In the 2019 output, the spring transition has 23 hourly rows and the autumn transition has 25. The full file has seven dates counted at 23 hours and five at 25. One of the short dates is the first date, because the file starts at 01:00 local.

Does electricity demand follow the shift? Compare average Tuesday-to-Thursday profiles on either side of the spring change. The `hours` argument lets the same function group by UTC or Madrid clock labels. The morning **ramp** is the rise in demand. The code estimates its timing by finding the crossing halfway between the day's minimum and maximum and interpolating between neighbouring hours.

```python
s = es["load_mw"].interpolate(limit=12)
def midweek_profile(a, b, hours):
    x = s.loc[a:b]; x = x[x.index.day_of_week.isin([1, 2, 3])]
    return x.groupby(hours(x.index)).mean()
utc_h = lambda i: i.hour
loc_h = lambda i: i.tz_localize("UTC").tz_convert("Europe/Madrid").hour
before, after = ("2019-03-11", "2019-03-24 23:00"), ("2019-04-01", "2019-04-14 23:00")
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for a, (name, f) in zip(ax, [("UTC hour", utc_h), ("Madrid local hour", loc_h)]):
    a.plot(midweek_profile(*before, f), color=C.blue, label="two weeks before the clock change")
    a.plot(midweek_profile(*after, f), color=C.orange, label="two weeks after")
    a.set_xlabel(name)
ax[0].set_ylabel("mean load Tue-Thu (MW)"); ax[0].legend(fontsize=8)
fig.suptitle("Load follows the local clock, not UTC: the daily curve moves in UTC when clocks change", x=0.01, ha="left", fontweight="bold", fontsize=11)
plt.show()
def ramp_hour(p):
    """Hour at which the morning rise crosses halfway between the night minimum and the day maximum."""
    p = p.to_numpy(); mid = (p.min() + p.max()) / 2; i = int(np.argmin(p[:12]))
    j = i + int(np.argmax(p[i:] >= mid)); return j - 1 + (mid - p[j - 1]) / (p[j] - p[j - 1])
for name, f in [("UTC", utc_h), ("local", loc_h)]:
    r0, r1 = ramp_hour(midweek_profile(*before, f)), ramp_hour(midweek_profile(*after, f))
    print(f"morning ramp in {name} hours: {r0:.2f} before, {r1:.2f} after, shift {r1 - r0:+.2f} h")
```

Compare the morning rise across the two panels. It moved by $-1.15$ hours in UTC and $-0.15$ hours in local time. The local labels align the rise better. Changes in sunrise or in the mix of days could contribute to the remaining difference.

**Quick check.** Does going back 24 UTC rows always land on the same Madrid clock hour the day before?

::: details Answer
Across a daylight-saving change it can land an hour away. Use UTC for elapsed time and local labels for calendar features. When the decision needs yesterday's same clock hour, define a rule for skipped and repeated hours.
:::

## Features, baselines and a backtest

### Which inputs exist when you buy?

A **feature** is an input to the model. A **lag** is an observation from a specified number of time steps earlier. The **forecast origin** is when you issue the forecast, and the **horizon** is the time from that origin to the target.

Suppose you buy at midnight at the start of local day $D-1$ for delivery on day $D$. Consider noon on $D$, away from a clock change.

| Input for the noon forecast | Observation time | Available at issue? |
|---|---|---|
| Load lagged 24 hours | Noon on $D-1$ | No |
| Load lagged 48 hours | Noon on $D-2$ | Yes, if reported on time |
| Load lagged 168 hours | Noon a week earlier | Yes, if reported on time |
| Target-hour temperature and radiation | Noon on $D$ | Observations arrive later |

Using inputs that arrive after issue is **look-ahead leakage**. The code below retains the historical experiment so you can reproduce its comparisons. Treat its scores as retrospective. To replay a fixed-origin purchase, audit every hour against the same issue time and use only inputs available by then.

### Why divide by a recent level?

Suppose recent loads were 18 and 22 MW, and the target is 24 MW. The recent mean is 20 MW, so the target is $24/20=1.2$ times that level. If the model predicts the same ratio when the recent mean is 25 MW, it predicts $1.2\times25=30$ MW. A tree predicts from learned groups of values and has limited ability to extrapolate their levels. Predicting a ratio lets the MW forecast move with the recent level.

Build the feature table. `shift(24).rolling(168).mean()` first moves the load series down by a day of UTC hours, then averages a trailing week's worth of rows. At target time $t$, `m7` includes rows from $t-191$ through $t-24$, with offsets in hours. The endpoint moves with each target. The shorter `dm1r` uses a trailing day of shifted rows. Both it and the individual load lags divide by `m7`, as does the target.

```python
def holidays(years):
    out = set()
    for y in years:
        out |= {pd.Timestamp(y, m, d) for m, d in [(1, 1), (1, 6), (5, 1), (8, 15), (10, 12), (11, 1), (12, 6), (12, 8), (12, 25)]}
        e = pd.Timestamp(easter(y)); out |= {e - pd.Timedelta(days=3), e - pd.Timedelta(days=2)}
    return out

def make_frame(raw, wx):
    es = raw[raw["country"] == "ES"].set_index("ts").reindex(pd.date_range("2015-01-01", "2020-09-30 23:00", freq="h"))
    w = wx.set_index("ts")
    d = pd.DataFrame({"y": es["load_mw"].interpolate(limit=12), "op": es["load_forecast_mw"].interpolate(limit=12),
                      "temp": w["temperature_2m"], "rad": w["shortwave_radiation"]})
    lt = d.index.tz_localize("UTC").tz_convert("Europe/Madrid")
    d["hour"], d["dow"], d["doy"] = lt.hour, lt.day_of_week, lt.day_of_year
    d["hol"] = pd.DatetimeIndex(lt.date).isin(holidays(range(2014, 2022))).astype(int)
    d["wk"] = ((d["dow"] >= 5) | (d["hol"] == 1)).astype(int)
    d["m7"] = d["y"].shift(24).rolling(168).mean()          # trailing 168-hour mean ending 24 hours before each target
    for k in (24, 48, 168):
        d[f"l{k}r"] = d["y"].shift(k) / d["m7"]
    d["dm1r"] = d["y"].shift(24).rolling(24).mean() / d["m7"]
    d["t24m"] = d["temp"].rolling(24).mean()
    d["target"] = d["y"] / d["m7"]
    return d.dropna(subset=["y", "m7", "l168r"])

d = make_frame(raw, wx)
FEATURES = ["hour", "dow", "doy", "hol", "wk", "l24r", "l48r", "l168r", "dm1r", "temp", "t24m", "rad"]
print(d.shape, d.index.min(), "to", d.index.max())
print("holidays flagged in 2019:", d.loc["2019", "hol"].groupby(d.loc["2019"].index.date).max().sum(), "days")
```

The resulting frame has 50,208 rows, beginning on 9 January 2015 after the initial window fills. Use the holiday count as a diagnostic. The code extracts local dates to set `hol`, which marks selected fixed national holidays plus Holy Thursday and Good Friday. The printed 21 counts **UTC dates touched** by those flags in 2019, since the final grouping uses the UTC index. `wk` treats flagged holidays like weekends.

**Quick check.** If you remove observed weather, can you call this a backtest of the fixed midnight purchase?

::: details Answer
You still need to check the issue time of the lagged loads and the moving averages. The 24-hour lag reaches past the cutoff in the noon example. Interpolation can also use a later endpoint.
:::

### Fit on earlier dates and compare on common hours

Start with a **seasonal naive** forecast, which repeats the observation one seasonal period earlier. Here the period is a week of UTC hours. A second baseline uses calendar and temperature. It gives each hour and day type an indicator column (one when the category matches, zero otherwise), uses smooth annual terms, and lets high and low temperatures have different slopes. **Ridge regression** fits a linear model while penalizing the sum of squared coefficients, which discourages large weights.

A **backtest** replays past predictions and compares them with what happened. In an **expanding-window backtest**, each test block is preceded by all the training history available before that block. Here the six test blocks start in January 2018 and end in September 2020. The training labels respect those block boundaries. The feature availability problems above still apply within blocks.

Set the test boundaries. The gradient boosting model adds trees in stages to reduce the training loss, as in [Chapter 7](07-magic-signal-background.html). Define one fit per interval and then a wrapper to repeat it across the test dates.

```python
FOLDS = pd.DatetimeIndex(["2018-01-01", "2018-07-01", "2019-01-01", "2019-07-01", "2020-01-01", "2020-07-01", "2020-10-01"])
test = d.loc["2018-01-01":]
y = test["y"]

def fit_predict(d, start, end, quantile=None, features=FEATURES, max_iter=60):
    tr = d.loc[: start - pd.Timedelta(hours=1)].dropna(subset=features + ["target"])
    te = d.loc[start: end - pd.Timedelta(hours=1)]
    kw = {} if quantile is None else {"loss": "quantile", "quantile": quantile}
    m = HistGradientBoostingRegressor(max_iter=max_iter, learning_rate=0.15, random_state=0, **kw)
    m.fit(tr[features], tr["target"])
    return pd.Series(m.predict(te[features]) * te["m7"], index=te.index)

def backtest(d, quantile=None, **kw):
    return pd.concat([fit_predict(d, a, b, quantile, **kw) for a, b in zip(FOLDS[:-1], FOLDS[1:])])
```

In the fit function, check that the last training row is one hour before the test starts. Predictions return in MW after multiplication by the target hour’s `m7`. The wrapper uses `zip` to pair boundary dates and `pd.concat` to join the resulting series.

Now define the calendar baseline on the same windows. Use indicator columns for hour and day type, plus the annual and temperature terms. Keep the same column order in training and test.

```python
def calendar_design(df):
    X = pd.get_dummies((df["wk"] * 24 + df["hour"]).astype(str), prefix="h").astype(float)
    for k in (1, 2, 3):
        X[f"s{k}"], X[f"c{k}"] = np.sin(2 * np.pi * k * df["doy"] / 365.25), np.cos(2 * np.pi * k * df["doy"] / 365.25)
    X["hdd"], X["cdd"] = (18 - df["temp"]).clip(lower=0), (df["temp"] - 22).clip(lower=0)
    return X

def calendar_backtest(d):
    out = []
    for a, b in zip(FOLDS[:-1], FOLDS[1:]):
        tr, te = d.loc[: a - pd.Timedelta(hours=1)], d.loc[a: b - pd.Timedelta(hours=1)]
        X = calendar_design(tr)
        m = Ridge(alpha=1.0).fit(X, tr["target"])
        out.append(pd.Series(m.predict(calendar_design(te).reindex(columns=X.columns, fill_value=0)) * te["m7"], index=te.index))
    return pd.concat(out)
```

The baseline also returns MW. Its calendar and weather features can describe the expected shape of a week. It has the recent scale but no direct input for what happened at the matching hour a day or week earlier.

::: details Going deeper
The calendar baseline uses sine and cosine pairs with one, two and three cycles per year, called annual harmonics. The heating column is positive only below 18 °C, and the cooling column is positive only above 22 °C. `clip(lower=0)` implements that rule. When the test design matrix is reindexed to the training columns, an absent indicator is filled with zero.
:::

### How large is a miss?

Take actuals of 10 and 20 MW and forecasts of 8 and 24 MW. The signed errors $e_t=y_t-f_t$, actual minus forecast at hour $t$, have opposite signs. Measure magnitude first.

| Metric | Calculation in the hand example |
|---|---|
| Mean absolute error (MAE) | $(2+4)/2=3$ MW |
| Mean absolute percentage error (MAPE) | $(2/10+4/20)/2=20\%$ |
| Bias, mean forecast minus actual | $(-2+4)/2=1$ MW |

MAPE divides each miss by the actual before averaging. It gives more weight to equal-sized misses at low load and is unstable near zero. **Mean absolute scaled error** (MASE) divides test MAE by the seasonal naive MAE measured on training data. If that training scale is 2 MW, this example's MASE is $3/2=1.5$. Below one means below the **training** scale. To tell whether a method beats the weekly baseline on test hours, compare their test MAEs directly.

Build the four prediction series with a shared index, then score them. In the scale calculation, the two NumPy slices pair training observations separated by the seasonal period. In the score table, `.T` puts one method on each row.

```python
def mase(y, f, y_train, m=168):
    scale = np.mean(np.abs(np.asarray(y_train)[m:] - np.asarray(y_train)[:-m]))
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))) / scale)

preds = {"seasonal naive (week)": test["y"].shift(0) * 0 + d["y"].shift(168).loc[test.index],
         "calendar + temperature": calendar_backtest(d),
         "gradient boosting": backtest(d),
         "operator (ENTSO-E)": test["op"]}
train_y = d.loc[:"2017-12-31", "y"]
def table(preds, mask=slice(None)):
    rows = {}
    for k, p in preds.items():
        e = (y - p).loc[mask]
        rows[k] = {"MAE MW": e.abs().mean(), "MAPE %": (e.abs() / y.loc[mask]).mean() * 100,
                   "MASE": mase(y.loc[mask], p.loc[mask], train_y), "bias MW": -e.mean()}
    return pd.DataFrame(rows).T.round(2)
print(table(preds))
```

| Forecast | MAE (MW) | MAPE | MASE | Bias (MW) |
|---|---:|---:|---:|---:|
| Same UTC hour last week | 1,284.93 | 4.52% | 0.97 | 4.68 |
| Calendar + temperature | 1,168.41 | 4.24% | 0.88 | −9.26 |
| Gradient boosting | 538.13 | 1.92% | 0.41 | −7.41 |
| Operator | 290.99 | 1.03% | 0.22 | 3.52 |

Compare the MAE column first. The model with load lags improves on both course baselines. Its MAE remains about 1.85 times the operator's. The comparison uses matching test hours, but the operator could use actual weather forecasts and operational knowledge that our model lacks.

Plot one common test week to see what a lower MAE looks like. The graph divides MW by 1,000 to label load in gigawatts (GW).

```python hide
wk = slice("2019-12-02", "2019-12-08 23:00")
loc_idx = y.loc[wk].index.tz_localize("UTC").tz_convert("Europe/Madrid").tz_localize(None)
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(loc_idx, y.loc[wk] / 1000, color=C.ink, label="actual")
ax.plot(loc_idx, preds["operator (ENTSO-E)"].loc[wk] / 1000, color=C.orange, label="operator")
ax.plot(loc_idx, preds["gradient boosting"].loc[wk] / 1000, color=C.blue, label="gradient boosting")
ax.set_ylabel("load (GW)"); ax.set_xlabel("local time, Monday 2 to Sunday 8 December 2019")
import matplotlib.dates as mdates
ax.xaxis.set_major_formatter(mdates.DateFormatter("%a")); ax.xaxis.set_major_locator(mdates.DayLocator())
ax.set_title("The model has the shape of the week; the operator has the details")
ax.legend(ncols=3); plt.show()
```

Follow the daily peaks and valleys. Both forecasts trace the weekly pattern. The operator follows the smaller daily changes more closely in this example.

## Two threats: the weather leak and the spring of 2020

### How much do the models gain from weather?

The fitted model uses temperature and radiation at the very hour being predicted. At issue time, those observations are still in the future. An archived weather forecast would give the values actually issued at the time. Without that archive, compare dropping weather with adding simulated temperature errors.

A forecast can run warm for several successive hours. **Autocorrelation** measures the association of a series with its own lagged values. For example, add a fresh error of $-0.1$ to $0.9$ times the previous error of $1.0$ and you get $0.8$. This recurrence keeps much of the previous hour's error.

```python
rng = np.random.default_rng(12)
def noisy(d, sd=1.5, rho=0.9):
    e = np.zeros(len(d)); z = rng.normal(0, sd * np.sqrt(1 - rho**2), len(d))
    for i in range(1, len(d)):
        e[i] = rho * e[i - 1] + z[i]
    d2 = d.copy(); d2["temp"] = d["temp"] + e
    d2["t24m"] = d2["temp"].rolling(24).mean(); return d2

no_weather = [f for f in FEATURES if f not in ("temp", "t24m", "rad")]
variants = {"observed temperature and radiation (leak)": preds["gradient boosting"],
            "temperature with a 1.5 degC forecast error": backtest(noisy(d)),
            "no weather at all": backtest(d, features=no_weather)}
rows = {k: {"MAE MW": (y - p).abs().mean(), "MAPE %": (y - p).abs().div(y).mean() * 100} for k, p in variants.items()}
leak = pd.DataFrame(rows).T.round(2); print(leak)
print("share of the weather gain that survives a 1.5 degC error:",
      round((leak.iloc[2, 0] - leak.iloc[1, 0]) / (leak.iloc[2, 0] - leak.iloc[0, 0]), 2))
```

The simulation assumes a long-run error standard deviation of 1.5 °C and a lag-one autocorrelation of 0.9. These are modelling choices. The noisy run still uses observed radiation and applies noisy temperature in both fit and test. It is a sensitivity check, not a replay of archived forecasts.

| Weather inputs | MAE (MW) | MAPE |
|---|---:|---:|
| Observed temperature and radiation | 538.13 | 1.92% |
| Simulated noisy temperature, observed radiation | 540.58 | 1.92% |
| No weather | 550.72 | 1.96% |

The observed inputs improve MAE by about 2.3% relative to the no-weather run. The noisy run retains 81% of that measured gain. Recent load already reflects some recent weather. All three runs keep the same load features, so the comparison leaves their timing issues unresolved.

**Quick check.** Did the noisy run simulate the inputs you would actually have at issue?

::: details Answer
No. It perturbed the reconstructed temperature, kept same-hour observed radiation and used the same load lags. Use the exercise to measure sensitivity to one assumed error process.
:::

### What happens when the demand pattern changes?

A **regime change** is a sustained shift in how the data behave. Spain declared a state of alarm on 14 March 2020. Keep that period in the evaluation to see how forecasts respond when past routines stop being reliable.

Group absolute errors by UTC week for the plot. A comparison of matching date windows then separates the lockdown weeks from the same dates a year earlier.

```python
wk_ix = y.index.to_period("W")
cmp = pd.DataFrame({"gradient boosting": (y - preds["gradient boosting"]).abs(), "operator": (y - preds["operator (ENTSO-E)"]).abs(),
                    "seasonal naive": (y - preds["seasonal naive (week)"]).abs()})
weekly = cmp.groupby(wk_ix).mean(); weekly.index = weekly.index.start_time
w20 = weekly.loc["2020-01-01":]
fig, ax = plt.subplots(figsize=(9, 3.8))
for c, col in zip(["seasonal naive", "gradient boosting", "operator"], [C.muted, C.blue, C.orange]):
    ax.plot(w20.index, w20[c], color=col, label=c)
ax.axvline(pd.Timestamp("2020-03-14"), color=C.red, ls="--"); ax.text(pd.Timestamp("2020-03-16"), w20.max().max() * 0.95, "state of alarm", color=C.red, fontsize=9)
ax.set_ylabel("MAE of the week (MW)"); ax.set_xlabel("week starting")
ax.set_title("The operator usually stays ahead during lockdown"); ax.legend(); plt.show()
lk = (y.index >= "2020-03-14") & (y.index < "2020-05-11"); pre = (y.index >= "2019-03-14") & (y.index < "2019-05-11")
print("MAE in the 58 days from 14 March:   ", {k: round(v) for k, v in cmp[lk].mean().items()})
print("MAE in the same weeks of 2019:      ", {k: round(v) for k, v in cmp[pre].mean().items()})
print("load in those weeks, 2020 vs 2019:", round(y[lk].mean() / y[pre].mean() - 1, 3))
print("weeks of 2020 in which our MAE is above the operator's:", int((w20["gradient boosting"] > w20["operator"]).sum()), "of", len(w20))
```

Mean load in the 58-day window from 14 March through 10 May was 14.1% lower than in the comparison window. That percentage describes a window average, so it gives no estimate of how fast the fall occurred.

| Forecast | 2019 MAE (MW) | 2020 MAE (MW) | Change |
|---|---:|---:|---:|
| Gradient boosting | 586 | 725 | +24% |
| Operator | 268 | 556 | +107% |
| Weekly naive | 1,458 | 1,392 | |

Our model's error rose, even as the ratio to the operator narrowed from about 2.2 to 1.3. The operator still had lower MAE in 37 of the 39 plotted weeks. Follow levels and ratios together when monitoring a model. Two models can both deteriorate even when the gap closes.

The moving level `m7` catches up after roughly a week at a new level. That could explain some of the model's relative performance, but this experiment does not isolate the effect or reveal the operator's method.

## Is the gap real? Uncertainty on the comparison

Would a different mix of easy and difficult days erase the gap? Errors within a day can move together. A **block bootstrap** extends the [bootstrap](02-probability-by-simulation.html) by resampling groups with replacement and keeping their contents together. Pair the models when you sample so both get the same easy or difficult dates.

Suppose ours and the operator's daily MAEs are $(6,3)$ on one day and $(8,5)$ on another. With one of each day the ratio is $(6+8)/(3+5)=1.75$. If you draw the first day twice, the ratio is $(6+6)/(3+3)=2$. Repeating this calculation gives a distribution of ratios.

Reduce each Madrid date to one mean per forecast. Each row of `idx` is a list of sampled day positions. Apply that same row to both arrays. The middle 95% of the bootstrap ratios gives the **percentile interval**.

```python
local_day = y.index.tz_localize("UTC").tz_convert("Europe/Madrid").date
def day_blocks(e):
    return e.abs().groupby(local_day).mean().to_numpy()
ours = day_blocks(y - preds["gradient boosting"]); theirs = day_blocks(y - preds["operator (ENTSO-E)"])
rng = np.random.default_rng(5)
idx = rng.integers(0, len(ours), (2000, len(ours)))
ratio = ours[idx].mean(1) / theirs[idx].mean(1)
print(f"days: {len(ours)} | MAE ratio ours/operator: {ours.mean() / theirs.mean():.2f}, 95% interval {np.percentile(ratio, 2.5):.2f} to {np.percentile(ratio, 97.5):.2f}")
share = (ours < theirs).mean(); print(f"days on which our MAE is lower than the operator's: {share:.1%}")
pre20 = np.array([dd.year < 2020 for dd in pd.unique(local_day)])
print(f"before 2020 only: ratio {ours[pre20].mean() / theirs[pre20].mean():.2f}")
```

Across 1,005 local dates, the paired ratio is 1.85. Its 95% interval is 1.77 to 1.93, well above parity, the ratio of one. The model still has lower MAE on 14.7% of dates. The pre-2020 ratio is 1.97.

Each date has equal weight here. [Chapter 13](13-ship-it.html) uses day sums so each hour has equal weight. The day bootstrap retains within-day dependence but treats dates as exchangeable. Dependence across days and changes like lockdown can weaken that approximation. Longer blocks are a useful sensitivity check, and archived weather forecasts or richer regional calendars are candidates for improving the model.

**Quick check.** Why use the same day positions for both forecasts?

::: details Answer
The models faced the same demand on each date. Separate draws would compare forecasts on different mixes of difficult days and discard the pairing.
:::

## Quantiles, coverage and a cost

### Which side of a miss matters?

A forecast **quantile** at level $q$ is a threshold that the outcome should fall at or below with probability $q$, given the inputs. See [Chapter 2](02-probability-by-simulation.html) for the distribution version. The median has $q=0.5$.

Suppose actual load is 10 MW and you are comparing forecasts of 8 and 12 MW at $q=0.75$. The miss is 2 MW in either case. The low forecast pays $0.75\times2=1.5$ and the high forecast pays $0.25\times2=0.5$. **Pinball loss** assigns that unequal weight to the two sides. For actual $y$ and forecast $f$, the per-hour score is

$$L_q(y,f)=\max\big(q(y-f),(q-1)(y-f)\big).$$

One term is nonnegative. It is the first when you forecast too low and the second when you forecast too high. Averaging this loss gives a score whose expected value is minimized by a true $q$-quantile.

Fit the same expanding windows separately at each level in `QS`. In `pinball`, `np.maximum` compares the two terms element by element. The code then counts which actuals fall inside the band and computes a second coverage estimate using equal weight per local day.

```python
QS = [0.05, 0.25, 0.5, 0.75, 0.95]
qpred = {q: backtest(d, q) for q in QS}
def pinball(y, f, q):
    diff = np.asarray(y) - np.asarray(f); return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
below = pd.Series({q: float((y < qpred[q]).mean()) for q in QS})
pb = pd.Series({q: pinball(y, qpred[q], q) for q in QS})
print(pd.DataFrame({"share of hours below": below, "pinball loss": pb.round(1)}).round(3))
inside = (y >= qpred[0.05]) & (y <= qpred[0.95])
by_year = inside.groupby(y.index.year).mean()
print("inside the 90% band:", round(inside.mean(), 3), "| by year:", by_year.round(3).to_dict(), "| in the lockdown weeks:", round(inside[lk].mean(), 3))
cover_days = inside.groupby(local_day).mean().to_numpy()
bs = cover_days[np.random.default_rng(8).integers(0, len(cover_days), (2000, len(cover_days)))].mean(1)
print(f"90% band coverage with day-block 95% interval: {cover_days.mean():.3f} ({np.percentile(bs, 2.5):.3f} to {np.percentile(bs, 97.5):.3f})")
```

A **prediction band** gives a lower and upper forecast for the realised load. Its **coverage** is the fraction of actuals inside it in this evaluation. The range between the 5th and 95th percentiles targets 90% coverage. In a hand example with actuals 8, 10, 12 and a band from 9 to 12, two of the three actuals are inside, including the endpoint.

| Hours scored | Observed coverage |
|---|---:|
| All test hours | 85.7% |
| 2018 | 86.1% |
| 2019 | 86.7% |
| 2020 | 83.7% |
| Lockdown window | 77.7% |

The day-weighted estimate is 85.6% with a 95% interval of 84.4% to 86.8%. Under the block-resampling approximation, random day selection alone is a poor explanation for the shortfall. A band can miss more often on certain days even if its overall rate looks acceptable.

### Are the misses in the tails?

**Calibration** here means that forecasts hit their stated frequencies over repeated predictions. The reliability plot pairs each intended quantile level with the observed fraction below it. Compare that point with the diagonal, where intended and observed fractions agree.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
ax[0].plot([0, 1], [0, 1], color=C.muted, ls="--", label="perfect")
ax[0].plot(QS, below.values, "o-", color=C.blue, label="quantile model")
ax[0].set_xlabel("nominal level"); ax[0].set_ylabel("share of hours below the forecast"); ax[0].legend()
ax[0].set_title("Reliability: the tails are too thin")
edges = [0] + QS + [1]
cdf = pd.concat([(y < qpred[q]).astype(int).rename(q) for q in QS], axis=1)
counts = np.diff(np.r_[0, cdf.sum().values, len(y)]) / len(y)
ax[1].bar(range(6), counts, color=C.blue, label="observed"); ax[1].plot(range(6), np.diff(edges), "o", color=C.orange, label="expected if calibrated")
ax[1].set_xticks(range(6)); ax[1].set_xticklabels(["<5", "5-25", "25-50", "50-75", "75-95", ">95"])
ax[1].set_xlabel("adjacent nominal percentiles"); ax[1].set_ylabel("change in cumulative fraction")
ax[1].set_title("Differences in marginal coverage"); ax[1].set_ylim(0, 0.32); ax[1].legend(ncols=2, loc="upper center"); plt.show()
print("sum of marginal tail rates:", round(counts[0] + counts[-1], 3), "expected 0.10")
```

The upper and lower quantiles allow too little variation on these test hours. The sum of the two marginal tail rates is 14.3%, against a target of 10%. One repair is to measure errors on a separate calibration period, use them to widen the band, and then check coverage on later untouched dates.

Does every hour have a well-ordered set of forecasts? Compare neighbouring columns within each row. Count crossings, then sort each row as a separate diagnostic. A crossing means a nominally lower percentile exceeds a higher one.

```python
forecast_grid = np.column_stack([qpred[q] for q in QS])
crossing = (np.diff(forecast_grid, axis=1) < 0).any(axis=1)
print("hours with at least one crossing:", crossing.sum(), "of", len(crossing))
ordered_grid = np.sort(forecast_grid, axis=1)
slice_id = (y.to_numpy()[:, None] >= ordered_grid).sum(axis=1)
print("shares after sorting each row:", np.bincount(slice_id, minlength=6) / len(slice_id))
```

The right-hand bars above subtract marginal fractions. With crossings, they cannot count membership in mutually exclusive intervals. The second line assigns every hour to exactly one interval after sorting. Sorting changes the forecasts, so evaluate that rule separately before using it.

::: details Going deeper
The **probability integral transform** (PIT) evaluates the forecast cumulative distribution at the realised value. For continuous, correctly specified forecast distributions the resulting values should be uniform. With five ordered quantiles we can estimate how often each slice was hit by differencing cumulative counts. The comparison dots show the slice widths, so the expected bars differ in height. Separate quantile fits can cross, so check ordering before interpreting the differences as bin counts.
:::

**Quick check.** If a band covers the right fraction when pooled over the year, will it necessarily cover that fraction in lockdown?

::: details Answer
No. The pooled fraction averages different conditions. Check coverage within periods where decisions or levels differ.
:::

### Do the errors carry over?

Compare an error sequence with earlier copies of itself. Errors $2,3,4,5$ keep increasing, so adjacent errors tend to move together. A **lag-one autocorrelation** summarizes that association one step back. With hourly forecasts, several hours can miss in the same direction. Ask whether that dependence persists after averaging to a daily error.

The **Ljung–Box test** combines autocorrelations through a chosen lag and checks them against a reference for zero autocorrelation. Run it on median forecast errors, then on daily mean errors. `iloc[0]` selects the first result by row position.

```python
e_med = y - qpred[0.5]
daily = e_med.groupby(local_day).mean()
lb_h = acorr_ljungbox(e_med.to_numpy(), lags=[24], model_df=0)
lb_d = acorr_ljungbox(daily.to_numpy(), lags=[7], model_df=0)
print("hourly errors, lag 24: Q =", round(lb_h["lb_stat"].iloc[0]), "p =", float(lb_h["lb_pvalue"].iloc[0]))
print("daily mean errors, 7 lags: Q =", round(lb_d["lb_stat"].iloc[0], 1), "p =", round(float(lb_d["lb_pvalue"].iloc[0]), 4))
print("lag-1 autocorrelation of hourly errors:", round(e_med.autocorr(1), 2), "| of daily mean errors:", round(daily.autocorr(1), 2))
```

| Error series | Lag-one autocorrelation | Last lag included | Ljung–Box $Q$ | Printed p-value |
|---|---:|---:|---:|---:|
| Hourly | 0.87 | 24 | 114,300 | 0.0 |
| Daily means | 0.35 | 7 | 180.6 | 0.0 |

The p-values are extremely small at the displayed precision. The hourly test mainly confirms the dependence you would expect within days. The daily result suggests that errors persist across days too. Test whether a **known-at-issue** recent error helps on fresh dates before including it as a feature.

::: details Going deeper
For $n$ errors and lag $k$, let $r_k$ be the sum of products of mean-centred errors $k$ steps apart divided by the sum of squared centred errors. For the hand series above, the centred values are $-1.5,-0.5,0.5,1.5$, so $r_1=(0.75-0.25+0.75)/5=0.25$. This sample definition uses a common denominator, unlike the Pearson calculation in pandas `autocorr`, which correlates the overlapping slices. Ljung–Box uses

$$Q=n(n+2)\sum_{k=1}^{L}\frac{r_k^2}{n-k},$$

where $L$ is the last lag included. For the hand series at $L=1$, $Q=4(4+2)(0.25)^2/(4-1)=0.5$. Such a short series illustrates the statistic only. The p-value uses the upper tail of an approximate chi-square reference, with $L$ degrees of freedom here because the diagnostic uses `model_df=0`. For fitted time-series models that use a degrees-of-freedom adjustment, subtract the number of fitted terms accounted for by that adjustment. See [Chapter 4](04-goodness-of-fit-1.html) for the role of reference distributions.
:::

### How much should you buy?

Suppose shortages cost 60 EUR/MWh and surpluses cost 20 EUR/MWh. These are assumptions. If actual hourly load is 10 MW and you buy for 8, the shortage costs $2\times60=120$ EUR. If you buy for 13, the surplus costs $3\times20=60$ EUR.

Consider one more small unit of energy. It saves $c_\mathrm{short}$ per unit if you would have been short and adds $c_\mathrm{long}$ per unit if you would have had a surplus. If $q$ is the chance that demand is at or below your current order, balance $c_\mathrm{short}(1-q)$ against $c_\mathrm{long}q$. Solving gives the **critical quantile**, the cost-minimizing level for linear shortage and surplus penalties, also called the newsvendor rule.

$$q^*=\frac{c_\mathrm{short}}{c_\mathrm{short}+c_\mathrm{long}}=\frac{60}{60+20}=0.75.$$

Compute total cost for four purchase rules. The operator adjustment adds the critical quantile of historical signed errors, actual minus published forecast. `np.maximum` makes the shortage and surplus nonnegative separately. Each difference is hourly average power, so multiplying by one hour converts it to MWh before pricing.

```python
c_under, c_over = 60.0, 20.0          # EUR per MWh short and long: assumptions, not market prices
q_star = c_under / (c_under + c_over)
def cost(f, y=y):
    return float((np.maximum(y - f, 0) * c_under + np.maximum(f - y, 0) * c_over).sum()) / 1e6
shift = (d.loc["2015-01-01":"2017-12-31", "y"] - d.loc["2015-01-01":"2017-12-31", "op"]).quantile(q_star)
if q_star not in qpred:
    raise ValueError("Fit the requested quantile before comparing costs")
options = {"our median": qpred[0.5], f"our quantile {q_star:.2f}": qpred[q_star], "operator as published": test["op"],
           f"operator + its past {q_star:.2f} error quantile ({shift:.0f} MW)": test["op"] + shift}
bill = pd.Series({k: cost(v) for k, v in options.items()}).round(1)
print("cost in million EUR over 2018-01 to 2020-09 for the whole Spanish load"); print(bill)
print("critical quantile:", q_star, "| share of hours the actual exceeded the selected forecast:", round(float((y > qpred[q_star]).mean()), 3))
```

| Quantity bought | Cost over January 2018–September 2020 (million EUR) |
|---|---:|
| Model median | 536.7 |
| Model's 0.75 quantile | 435.1 |
| Published operator forecast | 278.8 |
| Operator forecast + historical error quantile | 229.4 |

The operator adjustment is 228 MW, estimated on 2015–2017 errors. It reduces this historical bill by about 18% relative to the published forecast under the assumed penalties. A retailer with a uniform 1% share and the same unit costs would pay one hundredth of these totals. Check a retailer's actual load and costs before applying that scaling.

The actual exceeded our model's 0.75 quantile on 29% of hours, above the target 25%. That is a calibration problem. The historical bill suggests a decision worth testing with the published forecast as a starting point. Check when the published value was available, and test the margin on data that were held back from choosing it.

**Quick check.** Why use earlier errors to set the margin, even though you have the test-period errors in memory?

::: details Answer
A buyer could not know realised test-period errors before ordering. Choosing the margin with them and scoring it on the same hours could overstate its value.
:::

## Exercises

Check input availability at the forecast origin. Compare forecasts on matching hours.
Use paired day blocks for uncertainty. Check coverage before relying on a band.
Use the actual shortage and surplus costs to choose a purchase quantile.

| If you need to measure | Use |
|---|---|
| Size of a typical miss | MAE, or MASE for a stated training scale |
| Accuracy of a specified quantile | Pinball loss and observed fraction below it |
| Uncertainty with neighbouring hours that move together | Whole-day resampling |
| Dependence left across several lags | Ljung–Box and the lag-specific correlations |

**Exercise 12.1.** Write `mase`, the scaled error used in the table. The scale is the in-sample MAE of the seasonal naive forecast with period `m`.

```python exercise=12.1
def mase(y, f, y_train, m=168):
    """Mean absolute scaled error: MAE of forecast f against y, divided by the MAE of the
    seasonal naive forecast (value m steps earlier) over y_train."""
    raise NotImplementedError
```

```python check=12.1
y_tr = np.array([10., 12., 14., 11., 13., 15., 12., 14., 16.])
s = np.mean(np.abs(y_tr[3:] - y_tr[:-3]))
assert abs(s - 1.0) < 1e-12
v = mase([5., 6.], [4., 8.], y_tr, m=3)
assert abs(v - 1.5) < 1e-9, f"MAE is 1.5 and the naive scale is 1.0, MASE should be 1.5, got {v}"
assert abs(mase([1., 2.], [1., 2.], y_tr, m=3)) < 1e-12, "a perfect forecast has MASE 0"
assert abs(mase([2.], [1.], [0., 1., 3.], m=1) - 1 / 1.5) < 1e-12, "with m=1 the scale is the mean absolute step of y_train: 1.5"
print("12.1 correct")
```

```python solution=12.1
def mase(y, f, y_train, m=168):
    y_train = np.asarray(y_train, float)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(f, float))) / scale)
```

**Exercise 12.2.** Write the pinball loss. Your check will confirm that its minimum over constants is the quantile.

```python exercise=12.2
def pinball(y, f, q):
    """Mean pinball (quantile) loss of forecasts f for the q-quantile of y."""
    raise NotImplementedError
```

```python check=12.2
assert abs(pinball([10.], [8.], 0.9) - 1.8) < 1e-12, "under-forecast by 2 at q=0.9 costs 0.9*2"
assert abs(pinball([10.], [12.], 0.9) - 0.2) < 1e-12, "over-forecast by 2 at q=0.9 costs 0.1*2"
assert abs(pinball([1., 3.], [2., 2.], 0.5) - 0.5) < 1e-12, "at q=0.5 it is half the MAE"
x = np.random.default_rng(1).normal(size=20000)
grid = np.linspace(-1.5, 1.5, 121)
best = grid[np.argmin([pinball(x, g, 0.8) for g in grid])]
assert abs(best - stats.norm.ppf(0.8)) < 0.1, f"the loss must be minimised near the 0.8 quantile ({stats.norm.ppf(0.8):.2f}), got {best:.2f}"
print("12.2 correct")
```

```python solution=12.2
def pinball(y, f, q):
    diff = np.asarray(y, float) - np.asarray(f, float)
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))
```

**Exercise 12.3.** Write the newsvendor calculation: the critical quantile and the total cost of a forecast under the two unit costs.

```python exercise=12.3
def newsvendor(y, f, c_under, c_over):
    """Return (critical_quantile, total_cost). Cost per unit is c_under when the forecast f is below the
    actual y (short) and c_over when above (long). Arrays y and f have equal length."""
    raise NotImplementedError
```

```python check=12.3
q, c = newsvendor([10., 10., 10.], [8., 10., 13.], 60., 20.)
assert abs(q - 0.75) < 1e-12, f"critical quantile is 60/(60+20) = 0.75, got {q}"
assert abs(c - (2 * 60 + 0 + 3 * 20)) < 1e-9, f"cost should be 180, got {c}"
q2, _ = newsvendor([1.], [1.], 10., 90.)
assert abs(q2 - 0.1) < 1e-12, "when being long is 9 times costlier, order the 0.1 quantile"
x = np.random.default_rng(2).lognormal(size=20000)
costs = {g: newsvendor(x, np.full_like(x, np.quantile(x, g)), 3., 1.)[1] for g in (0.5, 0.75, 0.9)}
assert min(costs, key=costs.get) == 0.75, "with costs 3:1 the 0.75 quantile must be cheapest of these"
print("12.3 correct")
```

```python solution=12.3
def newsvendor(y, f, c_under, c_over):
    y, f = np.asarray(y, float), np.asarray(f, float)
    cost = np.sum(np.maximum(y - f, 0) * c_under + np.maximum(f - y, 0) * c_over)
    return c_under / (c_under + c_over), float(cost)
```

**Exercise 12.4.** Return the fraction of hours inside the band and its percentile interval. Resample whole blocks. If block lengths differ, add the inside counts and the hour counts separately before dividing, so each hour gets equal weight.

```python exercise=12.4
def coverage_ci(inside, block_ids, n_boot=2000, seed=0):
    """Coverage (mean of the boolean array `inside`) with a 95% block-bootstrap interval.
    block_ids gives the block (e.g. the day) of each element; resample whole blocks with replacement.
    Return (coverage, low, high)."""
    raise NotImplementedError
```

```python check=12.4
rng = np.random.default_rng(3)
blocks = np.repeat(np.arange(200), 24)
day_p = rng.uniform(0.6, 1.0, 200)
inside = rng.uniform(size=4800) < np.repeat(day_p, 24)
c, lo, hi = coverage_ci(inside, blocks)
assert abs(c - inside.mean()) < 1e-12, "the first value is the plain coverage"
assert lo < c < hi, "the interval must contain the estimate"
iid_se = np.sqrt(c * (1 - c) / len(inside))
assert (hi - lo) / 3.92 > 1.5 * iid_se, "with correlated hours, blocks must give a wider interval than treating hours as independent"
c2, lo2, hi2 = coverage_ci(np.ones(240, bool), np.repeat(np.arange(10), 24))
assert c2 == 1 and lo2 == 1 and hi2 == 1, "all hours inside gives the degenerate interval 1, 1"
print("12.4 correct")
```

```python solution=12.4
def coverage_ci(inside, block_ids, n_boot=2000, seed=0):
    inside = np.asarray(inside, float)
    per = pd.Series(inside).groupby(np.asarray(block_ids)).agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(per), (n_boot, len(per)))
    boot = per[pick, 0].sum(1) / per[pick, 1].sum(1)
    return float(inside.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
```

**Exercise 12.5.** Implement the Ljung–Box formula from the worked example, using its common denominator for the sample autocorrelations. Return the statistic and the upper-tail probability with the requested adjustment for fitted terms.

```python exercise=12.5
def ljung_box(x, lags, model_df=0):
    """Ljung-Box statistic Q = n(n+2) sum_{k=1}^{lags} r_k^2 / (n-k) with r_k the sample autocorrelation
    (mean removed). Return (Q, p) with p from chi-square with lags - model_df degrees of freedom."""
    raise NotImplementedError
```

```python check=12.5
from statsmodels.stats.diagnostic import acorr_ljungbox as _lb
x = np.random.default_rng(4).normal(size=300)
x[1:] += 0.4 * x[:-1]
Q, p = ljung_box(x, 10)
ref = _lb(x, lags=[10], model_df=0)
assert abs(Q - ref["lb_stat"].iloc[0]) < 1e-6, f"Q should be {ref['lb_stat'].iloc[0]:.3f}, got {Q:.3f}"
assert abs(p - ref["lb_pvalue"].iloc[0]) < 1e-9, "p-value from chi-square with 10 dof"
Q2, p2 = ljung_box(x, 10, model_df=2)
assert abs(p2 - stats.chi2.sf(Q2, 8)) < 1e-12 and p2 < p, "subtracting fitted terms lowers the dof and the p-value is smaller"
w = np.random.default_rng(5).normal(size=2000)
assert ljung_box(w, 20)[1] > 0.01, "white noise should pass"
print("12.5 correct")
```

```python solution=12.5
def ljung_box(x, lags, model_df=0):
    x = np.asarray(x, float) - np.mean(x)
    n = len(x)
    acf = np.array([np.sum(x[k:] * x[:n - k]) / np.sum(x * x) for k in range(1, lags + 1)])
    Q = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags + 1)))
    return float(Q), float(stats.chi2.sf(Q, lags - model_df))
```

## What a company would ask

**Can you beat the grid operator?** Give the two models the same test hours and report their ratio with the paired interval. Include a feature availability table so the recipient can distinguish this retrospective result from a fixed-origin test. Archived weather forecasts and regional calendars would support a stronger follow-up comparison.

**What does a wrong purchase cost?** Ask for both unit penalties. Show the bill for the unadjusted operator forecast and the bill after adding a margin estimated from earlier errors. Repeat with plausible cost ratios, since the retailer's costs determine the order level.

**How will you know when performance changes?** Monitor weekly MAE against the operator and coverage against the band target. Agree with operations on an alert threshold and a fallback, such as a published forecast plus a reviewed margin.

## Interview

**Why split forecast data by time?**

::: details Answer
A random split puts later labels into training and can give the model neighbouring hours before scoring an earlier hour. Fit on earlier labels and test in time order. Separately check when each test feature was available and whether interpolation crosses that cutoff.
:::

**How do MAE, MAPE and MASE differ?**

::: details Answer
MAE measures average error magnitude in MW. MAPE divides each absolute error by the actual first, so small actuals can dominate. MASE uses a common training baseline scale. Report MAE and a clearly specified MASE for accuracy, plus cost when the business supplies unit penalties.
:::

**What would you do if a 90% band covered about 86% of actuals?**

::: details Answer
Quantify uncertainty with blocks, then check coverage across seasons and demand regimes. Estimate a repair from separate past errors and check the repaired band on untouched later dates.
:::

## Take it further

Start with the published forecast and fit a correction using calendar features and the most recent operator error known at issue. A 24-hour lag still needs a cutoff check. Compare with the published number using paired day blocks. Then try **split conformal prediction**, which uses a separate set of prediction errors to adjust a band. Start with the last 90 available error days for calibration and check the result on later dates. Usual coverage guarantees rely on assumptions about how calibration and future errors relate. A regime change can break those assumptions.

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd edition, free at otexts.com/fpp3.
- Gneiting and Raftery (2007), “Strictly proper scoring rules, prediction, and estimation”, *Journal of the American Statistical Association*.
- Hong et al. (2016), “Probabilistic electric load forecasting: a tutorial review”, *International Journal of Forecasting*.
