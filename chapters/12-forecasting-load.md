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

A company buys electricity for its customers the day before it delivers it. Every morning it must say how many megawatt-hours it will need in each of the 24 hours of tomorrow. If it buys too little, it covers the gap at the balancing price. If it buys too much, it sells the surplus cheaply. Either way the cost grows with the size of the error, and it is not symmetric.

You are asked for that forecast for Spain, hour by hour, and for something harder: a statement of how wrong it might be. There is a catch. The grid operator already publishes its own day-ahead forecast, built with real weather forecasts and decades of expert knowledge. Your model has to be compared with it honestly, and you should expect to lose. The useful question is by how much, where, and what is still worth doing with a model that loses.

## The data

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

One row is one hour of one country. The load and the operator's day-ahead forecast come from the ENTSO-E transparency platform through Open Power System Data. The weather is ERA5 reanalysis for Madrid from Open-Meteo. Both are in UTC, and the clock matters in a moment.

The file covers 50,400 hours for Spain, from 1 January 2015 to 30 September 2020. Load runs from 16,575 to 41,015 MW. 22 hours of load and 2 of the operator forecast are missing, in runs of at most 8 hours, so linear interpolation over at most 12 hours is harmless and we do not drop rows. The wind column is empty for Spain in this release. We also use only one city's weather for a whole country, which is crude: Madrid is in the middle, but the coast is warmer.

The surprise is the lockdown. Spain declared a state of alarm on 14 March 2020, and in the 8 weeks that followed the load fell by 14% compared with the same weeks of 2019. No model trained on the earlier years has seen anything like it. We keep those months in the test set on purpose, because production data will do the same to you.

## Time is the first bug: UTC, local time and daylight saving

```python
local = full.tz_localize("UTC").tz_convert("Europe/Madrid")
days = pd.Series(1, index=local).groupby(local.date).sum(); days.index = pd.to_datetime(days.index)
print("local days:", len(days), "| with 23 hours:", int((days == 23).sum()), "| with 25 hours:", int((days == 25).sum()))
print(days[days != 24].loc["2019-01-01":"2019-12-31"])
```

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

In 2019 the Madrid day of 31 March has 23 hours and the day of 27 October has 25. Over the whole file there are 7 days with 23 hours, six spring clock changes plus the first day, because our file starts at 01:00 local, and 5 with 25. A model that uses "hour of the day" must use the **local** hour: people switch the lights on when the clock says so.

The figure shows it. In UTC, the midweek curve two weeks after the change sits about an hour earlier than before. In local time the two curves nearly coincide. Measured by the hour at which the morning rise crosses halfway between night minimum and day maximum, the shift is -1.15 hours in UTC and -0.15 in local time. The small remainder is real: sunrise moved too.

::: note Physics bridge
This is a change of reference frame. The signal is fixed to the local clock, so a basis in UTC mixes two frames twice a year. Unlike a rotation, though, the transformation is not smooth: an hour is created or deleted. One local day has 23 or 25 samples, so "24 rows ago" is not always "yesterday at the same hour". We use 24-row lags on a UTC index, and on the two clock-change days a lag is off by one hour. That affects 2 of 365 days; the exercise of removing it is left to you.
:::

## Features, baselines and a backtest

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
    d["m7"] = d["y"].shift(24).rolling(168).mean()          # mean of the 7 days that end at midnight before the target day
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

The rule for every feature: it must be known when the forecast is made. We forecast the 24 hours of day D at midnight local time of D-1, so the latest load we may use is that of the hour before midnight. A lag of 24 hours is fine, a lag of 1 hour is not.

The features are: local hour, day of week, day of the year, a holiday flag (fixed national holidays plus Holy Thursday and Good Friday, flagged on 21 days of 2019, some of them on weekends), the load 24, 48 and 168 hours earlier, the mean of the previous day, and the weather. One trick matters more than the rest. Instead of predicting the load in megawatts, we predict **the load divided by `m7`**, the mean of the last 7 days that end at midnight. Trees cannot extrapolate: if the level falls to a value never seen in training, a tree predicts the lowest value it knows. A ratio to the recent level stays inside the range it has seen even when the level moves, which is what a lockdown does. The lags are divided by the same level.

We lose the first week of 2015 to the rolling mean, which leaves 50,208 rows. The weather columns are observed values, and in production that is not what you would have. We come back to this.

### Baselines, then a model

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

Every forecast is tested the same way: **expanding window**. For each half-year from January 2018 to September 2020, fit on everything before it and predict the half-year. There are 6 refits and nothing from the future is used. A random split would let the model see Tuesday and predict the Monday around it.

Four forecasts, scored on the same test hours. MAE is in megawatts. MAPE is the mean absolute percentage error, easy to read and unfair to low-load hours. MASE divides the MAE by that of the weekly seasonal naive forecast in the training years: below 1 beats "same hour last week". Bias is mean forecast minus mean actual.

The seasonal naive has an MAE of 1,285 MW (MAPE 4.52%). The calendar and temperature regression only reaches 1,168 MW: it knows the shape of the week, the season and the temperature, and it scales by the recent level, but it has no memory of yesterday's and last week's hour-by-hour pattern. Gradient boosting with lags is at 538 MW (1.92%, MASE 0.41). The operator is at 291 MW (1.03%, MASE 0.22). Our model has 1.85 times the operator's error.

That is what the honest comparison looks like. The week below shows where the difference comes from: the model draws the right week, and the operator is closer to the actual line in the details of each day.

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

## Two threats: the weather leak and the spring of 2020

### The leak: observed temperature is not a forecast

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

The model above used the temperature **observed** at the hour being forecast. In production you only have a temperature forecast, which has errors, and the operator has a better one than you. Using observed values flatters the model. How much?

We cannot download historical weather forecasts here, so we simulate one: observed temperature plus an error with standard deviation 1.5 degC, correlated from hour to hour (autocorrelation 0.9). The 1.5 degC is an assumption, not a measurement. The result is plain. With no weather the MAE is 551 MW, with observed weather 538 MW, with the noisy forecast 541 MW. Weather adds only 2.3% accuracy here, and 81% of that survives the simulated error.

Weather matters less than you would expect because the previous day's load already contains yesterday's weather, and weather is persistent. The lesson is not that the leak is small. It is that you must measure it, and that if the weather helped a lot, the honest model would be the one trained on archived forecasts. If you ever see a forecasting result that depends strongly on same-hour weather, assume it is leaking until shown otherwise.

### The spring of 2020: a regime change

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
ax.set_title("The lockdown breaks every forecast, the operator's the least"); ax.legend(); plt.show()
lk = (y.index >= "2020-03-14") & (y.index < "2020-05-11"); pre = (y.index >= "2019-03-14") & (y.index < "2019-05-11")
print("MAE in the 8 weeks from 14 March:   ", {k: round(v) for k, v in cmp[lk].mean().items()})
print("MAE in the same weeks of 2019:      ", {k: round(v) for k, v in cmp[pre].mean().items()})
print("load in those weeks, 2020 vs 2019:", round(y[lk].mean() / y[pre].mean() - 1, 3))
print("weeks of 2020 in which our MAE is above the operator's:", int((w20["gradient boosting"] > w20["operator"]).sum()), "of", len(w20))
```

From 14 March 2020 the load fell by 14% in a few days. In the 8 weeks from that date, the model's MAE was 725 MW against 586 MW in the same weeks of 2019, a rise of 24%. The operator's went from 268 MW to 556 MW, a rise of 107%. The gap between us shrank from 2.2 times to 1.3 times. The seasonal naive forecast is at 1,392 MW, against 1,458 MW in 2019.

A plausible reason, which I did not isolate, is the ratio target. After a week of lockdown the level `m7` has caught up and the model works with the shape of the day, which changed less than the level. I cannot see inside the operator's method, but a forecast built on how similar days behaved in the past will suffer when for weeks no day is similar.

Do not take too much comfort. We still lose in 37 of the 39 weeks of 2020 in the figure. And the lockdown also tells you what to monitor. Compare the recent error with the error in the past: if it doubles, tell someone before the invoice does.

## Is the gap real? Uncertainty on the comparison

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

Is a ratio of 1.85 real, or did it come from a few strange days? The hours are not independent, so a bootstrap over hours would give a falsely narrow interval. We resample **whole days** instead: 1,005 days, 2,000 resamples. The MAE ratio is 1.85, with a 95% interval from 1.77 to 1.93. Our model has the lower error on 14.7% of days. Before 2020 the ratio is 1.97, so the lockdown narrows the gap and does not widen it.

The gap is real. It would take a better model, not more days, to close it. What would help is what the operator has: archived weather forecasts and a longer list of calendar effects (regional holidays, school terms, bridges between a holiday and a weekend).

## Quantiles, coverage and a cost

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
ax[1].set_xlabel("which slice of our forecast distribution the actual fell in (%)"); ax[1].set_ylabel("share of hours")
ax[1].set_title("Coarse PIT histogram"); ax[1].set_ylim(0, 0.32); ax[1].legend(ncols=2, loc="upper center"); plt.show()
print("share in the outer slices (<5 and >95):", round(counts[0] + counts[-1], 3), "expected 0.10")
```

A forecast without a range is a guess. We fitted gradient boosting with the pinball loss for five quantiles (0.05, 0.25, 0.5, 0.75, 0.95). The pinball loss for quantile $q$ is $\max(q\,(y-f),\,(q-1)(y-f))$ and its minimum is the true quantile, so it is the proper score for this job.

Now the goodness-of-fit question: if a band says 90%, does it contain 90%? The 5% to 95% band contains the actual load in 85.7% of hours: 86.1% in 2018, 86.7% in 2019, 83.7% in 2020, and 77.7% in the lockdown weeks. With days as blocks the 95% interval for the overall coverage is 84.4% to 86.8%, so the shortfall is not noise. The left panel shows the reliability curve: each quantile is a little off, and the tails are the worst. The right panel is a coarse probability-integral-transform histogram: if the forecast distribution were right, the actual would fall in each of the six slices as often as the orange dots say. 14.3% fall in the two outer slices against 10% expected. The distribution is too narrow, most of all in the tails.

A likely reason, which I did not test, is that a model fitted on past errors meets larger errors on new data, so a band that suits the past is too narrow for the future. The usual repairs are to widen the band using errors measured out of sample, or to use conformal prediction (see the references).

```python
e_med = y - qpred[0.5]
daily = e_med.groupby(local_day).mean()
lb_h = acorr_ljungbox(e_med.to_numpy(), lags=[24], model_df=0)
lb_d = acorr_ljungbox(daily.to_numpy(), lags=[7], model_df=0)
print("hourly errors, lag 24: Q =", round(lb_h["lb_stat"].iloc[0]), "p =", float(lb_h["lb_pvalue"].iloc[0]))
print("daily mean errors, 7 lags: Q =", round(lb_d["lb_stat"].iloc[0], 1), "p =", round(float(lb_d["lb_pvalue"].iloc[0]), 4))
print("lag-1 autocorrelation of hourly errors:", round(e_med.autocorr(1), 2), "| of daily mean errors:", round(daily.autocorr(1), 2))
```

One more check of the median forecast: is anything left in the errors? The Ljung-Box statistic sums squared autocorrelations over a set of lags and is compared with a chi-square with lags minus fitted terms as degrees of freedom (here no terms were fitted, so `model_df=0`). On hourly errors it is nonsense: the errors of consecutive hours are strongly correlated (lag-1 autocorrelation 0.87) and a day-ahead forecast is built that way, so Q is 114,300 and p is zero without telling us anything. The sharper test uses one error per day, the mean over the 24 hours. Its lag-1 autocorrelation is 0.35, and Q over 7 lags is 180.6 with p effectively zero. Yesterday's mistake still predicts today's: the model corrects for last week's level but not for last night's surprise. A model that used yesterday's error as a feature would remove part of it.

```python
c_under, c_over = 60.0, 20.0          # EUR per MWh short and long: assumptions, not market prices
q_star = c_under / (c_under + c_over)
def cost(f, y=y):
    return float((np.maximum(y - f, 0) * c_under + np.maximum(f - y, 0) * c_over).sum()) / 1e6
shift = (d.loc["2015-01-01":"2017-12-31", "y"] - d.loc["2015-01-01":"2017-12-31", "op"]).quantile(q_star)
options = {"our median": qpred[0.5], f"our quantile {q_star:.2f}": qpred[0.75], "operator as published": test["op"],
           f"operator + its past {q_star:.2f} error quantile ({shift:.0f} MW)": test["op"] + shift}
bill = pd.Series({k: cost(v) for k, v in options.items()}).round(1)
print("cost in million EUR over 2018-01 to 2020-09 for the whole Spanish load"); print(bill)
print("critical quantile:", q_star, "| share of hours the actual exceeded our 0.75 forecast:", round(float((y > qpred[0.75]).mean()), 3))
```

Now money. Suppose being short costs 60 EUR per MWh and being long costs 20 EUR per MWh. These are assumptions to make the arithmetic concrete, not market prices. The newsvendor result says the best amount to buy is not the median but the quantile $q^* = c_\mathrm{short}/(c_\mathrm{short}+c_\mathrm{long}) = 0.75$: buy more than you expect, because running short hurts three times as much.

Over the test period, summed for the whole Spanish load, buying our median costs 536.7 million EUR, and buying our 0.75 quantile costs 435.1 million. The operator's own number costs 278.8 million. The cheapest option is the operator's forecast plus a shift: the 0.75 quantile of the operator's errors in 2015 to 2017 is 228 MW, and adding it gives 229.4 million, 18% below the operator's number as published. A retailer with 1% of the market pays one hundredth of those sums. The share of hours in which the actual exceeded our 0.75 forecast is 29%, not 25%, which is the same under-dispersion again.

This is the practical conclusion of the chapter, and it is not the one you hoped for. Your model does not beat the operator. But a quantile of the operator's own error distribution, computed in an afternoon, saves 18% of the bill. If your job is to buy energy and not to win a forecasting contest, start there.

## Exercises

Five exercises. Each one is a piece of the evaluation above, written as a function you can reuse.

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

**Exercise 12.4.** Write the coverage with a block-bootstrap interval, resampling whole days.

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

**Exercise 12.5.** Write the Ljung-Box statistic by hand and its p-value, with the correction for fitted terms.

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

**"Can you beat the grid operator's forecast?"** Not with the data in this chapter, and the answer is a number: 1.85 times its MAE, with an interval of 1.77 to 1.93. A good reply says what would be needed (archived weather forecasts, regional calendars) and proposes the cheaper win: using the operator's forecast as the starting point and correcting its bias and spread to your cost ratio.

**"What does a wrong forecast cost us?"** The reply is in money, with the assumptions written: at 60 and 20 EUR per MWh for short and long, buying the 0.75 quantile of the operator's error distribution saved 18% against buying the published forecast, over 2018 to 2020. Give the range too: the saving depends on the ratio of the two costs, and the company knows it better than you do.

**"How will you tell us when it stops working?"** A weekly report of the MAE against the operator and of the share of hours inside the band, with a threshold. In March 2020 the MAE doubled within a week. Say how you would have known and what the fallback is, for instance switching to the operator's number plus a margin.

## Interview

**Why is a random train/test split wrong for load forecasting?**

::: details Answer
Neighbouring hours are almost copies of each other: the lag-1 autocorrelation of the errors alone is 0.87. A random split puts the hour before and the hour after a test hour in the training set, so the model can interpolate. In production you forecast a day that has no neighbours after it. Use an expanding or rolling window, and leave a gap if a feature looks further back than the forecast horizon.
:::

**What is the difference between MAE, MAPE and MASE, and which do you report?**

::: details Answer
MAE is in the unit of the data and easy to turn into money. MAPE is a percentage but overweights hours with low load and cannot be used when the actual is near zero. MASE divides by the error of a naive forecast, so it is unit-free and says whether you beat the naive method. Report MAE in MW and MASE against a stated naive baseline, and the money if the cost is known.
:::

**Your 90% interval contains 86% of the actuals. What do you do?**

::: details Answer
First, check whether the shortfall is larger than noise: use blocks (days) for the interval, not hours. Here it is. Then find where: by year, by season, by regime. Then repair it: widen the interval with quantiles of out-of-sample errors, or use conformal prediction. Re-check coverage on data that played no part in the repair. And tell the user that the interval is narrower than it says.
:::

## Take it further

Try to beat the operator by combining with it: add the operator's forecast and its error 24 hours earlier as features, and see whether the model improves on the published number, with a day-block interval on the difference. Then correct the coverage problem with split conformal prediction, using the last 90 days of errors as calibration.

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, 3rd edition, free at otexts.com/fpp3.
- Gneiting and Raftery (2007), "Strictly proper scoring rules, prediction, and estimation", *Journal of the American Statistical Association*.
- Hong et al. (2016), "Probabilistic electric load forecasting: a tutorial review", *International Journal of Forecasting*.
