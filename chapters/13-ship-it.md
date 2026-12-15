---
id: "13"
title: Ship it
part: industry
weeks: "13"
hours: 22
data: [eu_load, weather_madrid]
summary: Turn the forecasting notebook into a small repository with functions, tests that catch leaks, honest metrics with uncertainty, an app people can click, and a README that earns the interview.
---

## The problem

A colleague wants to see what happens to tomorrow's electricity purchase when covering a shortage gets more expensive. They need a tool they can run, a way to verify its inputs and a clear account of the risks. Your notebook from [Chapter 12](12-forecasting-load.html) gives you the forecast experiment. Here you turn it into a small application with a reproducible evaluation.

By the end you can

- move forecasting code into functions and verify that it gives the same results,
- write a test that detects a deliberate timing mistake and specify a data contract,
- report forecast error with uncertainty using paired day blocks,
- trace a cost change through the app and write a handoff someone else can follow.

You will use [Python functions, imports and Git](01-python-for-julia-users.html) and [forecast windows, time zones and error metrics](12-forecasting-load.html).

## The data

Start with [the load experiment](12-forecasting-load.html). In this course checkout use `apps/load_app.py` and `tests/test_load_app.py`. The standalone layout below is a suggested reorganisation. Any score that uses observed future weather describes a retrospective experiment and cannot validate a live forecast.

The inputs are hourly Spanish load and the operator forecast from ENTSO-E via Open Power System Data, plus Madrid's ERA5 reanalysis from Open-Meteo. One row is an hour. The app keeps actual load in `y` and the published operator value in `op`, both in MW. Spain's wind column is empty in this release.

Import `apps/load_app.py` under the alias `la`. `sys.path.insert` adds the course's `apps` folder to the list of places Python searches for modules. Call `make_frame` with the two tables. The missing-value expression counts missing entries by column, then keeps only counts above zero.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
import sys, subprocess, inspect, time
from pathlib import Path
from scipy import stats
sys.path.insert(0, "apps")
import load_app as la

eu, wx = load("eu_load"), load("weather_madrid")
d = la.make_frame(eu, wx)
print(d.shape, "| from", d.index.min(), "to", d.index.max())
print("columns:", list(d.columns))
print("missing after cleaning:", d[la.FEATURES + ["y", "op"]].isna().sum()[lambda s: s > 0].to_dict())
print("the operator forecast is in the frame as 'op'; ES wind is empty in this release; eu_load is not redistributable (licence unclear)")
```

The cleaned table has 50,208 rows and the selected columns have no remaining missing entries. Missing load and operator values were interpolated, and the first rows lack the history needed by the rolling features. As in [Chapter 12](12-forecasting-load.html), interpolation can use an observation after issue. A live rule could carry forward a past value for an approved short gap and flag that value as filled.

The course does not redistribute `eu_load` because the licence is unclear. Your handoff should give retrieval instructions and list the expected data release and columns.

## From notebook to repository

### Give callers an explicit input and output

**Refactoring** means changing how code is organized while preserving its intended behaviour. A module is a file of Python code you can import. Put the model logic in a module so that a test, an app or a notebook can call the same function. The app reads a date, calls the model and draws a chart. Training and scoring can run without the app.

The following directory sketch is for a standalone repository. It is shown as a file tree and is not run. In the course checkout the app and functions live together in `apps/load_app.py`.

```bash norun
load-forecast/
  README.md              first sentence = the decision and what it is worth
  pyproject.toml         dependencies with versions; one command installs them
  src/loadforecast/      the code that is imported: features.py, models.py, metrics.py
  app/streamlit_app.py   thin: reads inputs, calls the package, draws
  tests/                 pytest: unit tests plus a planted-leak test
  data/README.md         where the data come from and how to fetch them (never the data themselves)
  notebooks/             the exploration, with outputs cleared or frozen
  .gitignore             data/raw, .venv, __pycache__, secrets, model files
```

When a colleague needs to rerun the model, the README gives the commands, `pyproject.toml` declares the Python dependencies, and `data/README.md` tells them how to acquire the files. The test folder gives them a way to verify that the installation works.

Read this sketch of a notebook cell beside a function signature. It is shown and not run because the notebook fragment relies on prior cell state and the signature omits the implementation.

```python norun
# Before: everything in cells, state in globals, hard to test in isolation (this block is shown, not run)
d = pd.read_parquet("eu_load.parquet")
d = d[d.country == "ES"]
d["m7"] = d.load_mw.shift(24).rolling(168).mean()
split = "2019-07-01"
model = HistGradientBoostingRegressor().fit(d[d.ts < split][FEATURES], d[d.ts < split].target)
print((d[d.ts >= split].load_mw - model.predict(d[d.ts >= split][FEATURES])).abs().mean())

# After: a function with inputs and outputs, explicit inputs and a return value
def fit_predict(d, start, end, quantile=0.5, features=FEATURES, max_iter=60) -> pd.Series: ...
```

In the first sketch you have to find which cells created the features and target. In the function call, you can pass a table and time window directly. A **docstring** is the text immediately inside a function definition that describes how to call it. `fit_predict` also checks for a nonempty forecast slice and at least a year's worth of usable hourly training rows.

A **data contract** states what makes an input acceptable and what to do if it violates those rules. A contract here might require sorted, unique timestamps, an hourly grid and positive power values within a plausible range. Checking history length and window size at the function boundary prevents some bad requests from reaching the model.

::: details Going deeper
Inspect the module through Python. `inspect.getmembers` lists names and objects. The comprehension keeps functions defined in `load_app` whose names do not start with an underscore, a convention for internal names. `inspect.signature` shows the arguments and defaults.

```python
public = [n for n, f in inspect.getmembers(la, inspect.isfunction) if f.__module__ == "load_app" and not n.startswith("_")]
print(public)
print(inspect.signature(la.fit_predict))
print(inspect.getdoc(la.pinball))
```

Find `make_frame`, `fit_predict` and `day_window_utc` in the printed list. They handle table preparation, modelling and conversion of the app's chosen date. Only `main` needs Streamlit. The displayed `pd.Series` return annotation documents the output type.
:::

### Verify the forecast after the move

What should stay the same when you refactor? Suppose the actual at one hour is 10 MW. A mean forecast of 8 and a median forecast of 9 have different absolute errors. Compare the old and new mean forecasts with each other. Compare the medians separately.

Use the same chronological folds as Chapter 12. Passing `None` for the quantile selects squared-error loss for the mean model. Passing `0.5` selects pinball loss for the median. `pd.concat` joins the pieces. The last step aligns actual and operator values to the prediction index.

```python
FOLDS = pd.DatetimeIndex(["2018-01-01", "2018-07-01", "2019-01-01", "2019-07-01", "2020-01-01", "2020-07-01", "2020-10-01"])
t0 = time.time()
def backtest(q):
    return pd.concat([la.fit_predict(d, a, b, q) for a, b in zip(FOLDS[:-1], FOLDS[1:])])
mean_fc, med = backtest(None), backtest(0.5)
y, op = d.loc[med.index, "y"], d.loc[med.index, "op"]
print(f"app functions, {len(med)} hours: MAE of the mean model {np.abs(y - mean_fc).mean():.2f} MW | of the median model {np.abs(y - med).mean():.2f} MW | operator {np.abs(y - op).mean():.2f} MW | {time.time() - t0:.0f} s")
print("MASE of the mean model:", round(la.mase(y, mean_fc, d.loc[:"2017-12-31", "y"]), 3), "| pinball loss of the median model at q=0.5:", round(la.pinball(y, med, 0.5), 1))
```

| Forecast or score | Result |
|---|---:|
| Mean model MAE (MW) | 538.13 |
| Mean model MASE | 0.406 |
| Median model MAE (MW) | 553.01 |
| Median model pinball loss | 276.5 |
| Operator MAE (MW) | 290.99 |

The mean model reproduces the Chapter 12 MAE on 24,096 hours. The median pinball score reproduces the Chapter 12 quantile result. The higher MAE of the median belongs to a different fit. For a stricter refactor check, compare output indexes and values as well as matching summary scores.

**Quick check.** After a code move the MAE changes from the mean result to the median result. What do you inspect first?

::: details Answer
Check which loss and quantile each version used and whether their target hours match. Once those match, check the predictions hour by hour.
:::

## Tests that can fail

### Choose tests that establish different things

A test makes a claim about a small computation or behaviour, then fails if the claim is false. Use known answers for arithmetic, properties for behaviour across inputs, and deliberate bad cases for failure detection.

| Test type | What you can ask |
|---|---|
| Known answer | Do the costs of 60 and 20 give the critical quantile $60/(60+20)=0.75$? Is Good Friday in the holiday calendar? |
| Property | Does pinball loss reach its minimum near the target quantile? Is MASE one when the errors scored are the baseline errors used for the scale? |
| Guard | Does the fit reject too little history? Is a returned forecast in a plausible range? |
| Planted fault | Does a deliberate look-ahead cause the comparison to fail? |

`pytest` is the test runner. The next block launches the course tests using the same Python interpreter as the chapter and prints one status line per test.

```python
r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_load_app.py", "-v", "-p", "no:cacheprovider"], capture_output=True, text=True)
lines = r.stdout.splitlines()
for l in lines:
    if "PASSED" in l or "FAILED" in l:
        print(l.split("::")[1].split(" ")[0], "->", "PASSED" if "PASSED" in l else "FAILED")
print(lines[-1])
```

The cached run reports nine passes. Read the test names for the behaviours checked, especially the two time-boundary tests and the test of the deliberate failure.

::: details Going deeper
`subprocess.run` launches another program. `sys.executable` supplies the current Python binary, and `capture_output=True` holds the process output for the chapter to print. The loop extracts readable names from pytest's verbose output. A continuous integration job should use the process exit status to decide whether tests passed.
:::

### Change the future and try to move a feature

Recall **look-ahead leakage** from [Chapter 12](12-forecasting-load.html). A **planted fault** is a deliberate mistake you use to check that a test can catch it. Take loads 10, 12, 14 and let the cutoff be the third position. A trailing mean that uses only the first two stays at 11 if you replace 14 with 100. A window centred on the second position changes from $36/3=12$ to $122/3$ because it includes the third position.

Predict which columns will move in the next experiment. `moved_columns` copies the raw load file, substitutes a sentinel value of 1,000,000 MW from the cutoff onwards, and rebuilds both tables. A **sentinel** is a deliberately conspicuous value for the test. `np.allclose` compares numbers with a tolerance, and `equal_nan=True` treats matching missing entries as equal. `leaky_make` adds a centred moving average, whose window includes both earlier and later rows.

```python
def moved_columns(make, eu, wx, first_hour_utc, cols):
    """Corrupt all load from first_hour_utc on, rebuild, and return the columns that changed in the next 24 hours."""
    bad = eu.copy()
    bad.loc[(bad["country"] == "ES") & (bad["ts"] >= first_hour_utc), "load_mw"] = 1e6
    a, b = make(eu, wx), make(bad, wx)
    rows = slice(first_hour_utc, first_hour_utc + pd.Timedelta(hours=23))
    return [c for c in cols if not np.allclose(a.loc[rows, c], b.loc[rows, c], equal_nan=True)]

def leaky_make(eu, wx):
    out = la.make_frame(eu, wx)
    out["m7_centred"] = out["y"].rolling(168, center=True, min_periods=1).mean()   # the plausible mistake
    return out

t = pd.Timestamp("2019-06-11 22:00")
print("honest features that moved:", moved_columns(la.make_frame, eu, wx, t, [c for c in la.FEATURES if c not in ("temp", "t24m", "rad")]))
print("leaky features that moved: ", moved_columns(leaky_make, eu, wx, t, ["m7_centred", "l24r"]))
```

No tested base feature moved, and `m7_centred` moved while `l24r` stayed fixed. The separate fit test checks whether changing later values affects the training calculation. These are two distinct boundaries. A training set can end on time even when a test feature uses future data.

The demonstrated cutoff is 22:00 UTC, the start of 12 June 2019 in Madrid, and the comparison covers the next 24 UTC hours. A 24-hour lag can pass that check. A forecast for those hours issued a day earlier has a different cutoff. To audit that product, perturb from the earlier issue time and compare the later target rows. Tests at ordinary dates also leave gap-related leakage open, since interpolation can read a following value when a gap straddles the cutoff.

The comparison changes only load and leaves observed `temp`, `t24m` and `rad` outside the tested columns. To audit weather, check the time when each historical forecast was issued. Include the distinction between observed and forecast weather in the handoff.

**Quick check.** Can a one-hour load lag pass for the first target and still leak during the forecast window?

::: details Answer
Yes. At the cutoff it uses the previous hour. At the next target it uses the value at the cutoff, which the test overwrote. Compare every target in the window.
:::

### Define a gap before writing its test

There are two ways to lose an hourly value. A timestamp can be present with a missing load, or the timestamp itself can be absent. Align to the expected hourly grid before counting gaps if you want to catch both. Exercise 13.4 receives the grid as rows and tests runs of missing load values there.

Mark missing load as true and compare each flag with the previous row's flag. For values 10, missing, missing, 12, missing, the missing runs have lengths two and one. Give each change a new run label with a cumulative sum as in [Chapter 12](12-forecasting-load.html). Then count missing values per run and report a problem if any run exceeds the allowed length. Check duplicates and ordering before accepting the grid.

## Metrics with uncertainty

### Weight hours and resample dates

Recall the [paired day bootstrap](12-forecasting-load.html). Each draw gives both models the same local dates. Here the reported quantity is an average over **hours**, so keep the sums of absolute errors and the count of hours for every date.

In a small example, day A has hourly errors 2 and 4 MW and day B has one error of 9 MW. A draw containing both days gives $(2+4+9)/3=5$ MW. Averaging the daily means would give $(3+9)/2=6$ MW. The difference matters whenever days contribute different numbers of hours.

For draw $b$, let $S_{A,b}$ and $S_{B,b}$ be the sums of absolute errors for our model and the operator over its sampled days. Let $N_b$ be the sum of their common hour counts. Then

$$\mathrm{MAE}_{A,b}=\frac{S_{A,b}}{N_b},\qquad R_b=\frac{S_{A,b}}{S_{B,b}}.$$

The hour count cancels in the ratio. In the block below, each row of `per_day` holds two sums and one count. Indexing that table with `pick` selects a whole set of paired dates for each draw. `sum(1)` adds over the sampled dates within a draw.

```python
local_day = d.loc[med.index].index.tz_localize("UTC").tz_convert("Europe/Madrid").date
e_ours, e_op = np.abs(y - mean_fc), np.abs(y - op)
per_day = pd.DataFrame({"ours": e_ours.groupby(local_day).sum(), "op": e_op.groupby(local_day).sum(), "n": e_ours.groupby(local_day).size()})
pick = np.random.default_rng(13).integers(0, len(per_day), (2000, len(per_day)))
tot = per_day.to_numpy()[pick].sum(1)
ratio = tot[:, 0] / tot[:, 1]
mae_boot = tot[:, 0] / tot[:, 2]
lo, hi = np.percentile(ratio, [2.5, 97.5])
print(f"days: {len(per_day)} | MAE {e_ours.mean():.0f} MW, 95% interval {np.percentile(mae_boot, 2.5):.0f} to {np.percentile(mae_boot, 97.5):.0f}")
print(f"MAE ratio ours/operator: {e_ours.mean() / e_op.mean():.2f}, 95% interval {lo:.2f} to {hi:.2f}")
```

| Metric | Estimate | Day-block 95% interval |
|---|---:|---:|
| Mean model MAE (MW) | 538 | 515–561 |
| Mean model MAE divided by operator MAE | 1.85 | 1.78–1.93 |

Chapter 12 equally weights daily means and uses a different random seed. Its ratio interval starts at 1.77 and ends at 1.93. Here we give each hour equal weight and keep the different lengths of local dates. Both procedures assume the selected local dates are exchangeable. Dependence across dates can affect the intervals.

Plot the 2,000 ratios. The vertical reference is equal MAE for the two models.

```python hide
fig, ax = plt.subplots()
ax.hist(ratio, bins=40, color=C.blue)
ax.axvline(1, color=C.red, ls="--"); ax.text(1.005, ax.get_ylim()[1] * 0.9, "parity with the operator", color=C.red, fontsize=9)
ax.set_xlabel("MAE of our model divided by the operator's, 2000 resamples of days"); ax.set_ylabel("resamples")
ax.set_title("The gap to the operator is not noise"); plt.show()
```

The resampled ratios lie well above parity. In the README, give the score, the reference forecast and the test period alongside the interval. The interval describes uncertainty under the day-resampling scheme. It is not a bound on a future regime.

**Quick check.** If the same short day is drawn twice, what do you add twice?

::: details Answer
Add both models' absolute error sums and the short day's actual hour count twice. The date is the sampling unit and the hour remains the unit of the MAE.
:::

## The app

### Follow one change from input to chart

Streamlit turns a Python script into a page with **widgets**, interactive inputs such as the date picker and numeric cost boxes. Change the shortage cost and follow the flow.

1. The widget supplies shortage and surplus costs to `critical_quantile`. Raising the shortage cost from 60 to 100 with surplus cost 20 changes the target from 0.75 to $100/(100+20)\approx0.83$.
2. The app asks `forecasts` for the selected month and quantile. A **cache** stores results for equivalent inputs so a widget change can reuse previous work. Changing costs can get a new order forecast while reusing the median and band for that month.
3. The app converts the local date to two UTC endpoints, selects the hours, and plots the new order line. It scores the order, the median and the operator against actual load with the current costs.

A date is a calendar label. On 11 June in Madrid, midnight occurs at 22:00 UTC on 10 June, and the next midnight occurs at 22:00 UTC on 11 June. Convert both once you have chosen the local dates. Add one local calendar day before converting the end, so the window can cover 23 or 25 hours when clocks change. The code drops the UTC zone metadata after conversion because the stored index uses UTC labels without an attached zone.

**Quick check.** Does a UTC prediction slice starting at midnight on 1 June cover the entire first Madrid day of June?

::: details Answer
No. The local day starts on the previous UTC date. That can leave the first local hours absent from the cached forecast, so indexing by the day's full set of hours can fail. A month-based cache needs forecast boundaries that include the entire local month, plus fitting boundaries consistent with those issue times.
:::

For a production variant, compute each local month boundary separately. Convert local midnight on its first day and on the first day of the next month to UTC using `day_window_utc`. Use the first element of each returned pair for the two bounds. Pass the exact critical quantile to the forecast function, rounding only for display. With costs of 1 and 1,000, rounding the fraction $1/1001$ to two decimals would give zero. A quantile regressor requires a value strictly between zero and one. The replay below preserves the original implementation for comparison.

The model refits before the selected UTC month and uses the retrospective features from Chapter 12. The warning about observed weather is part of the display. The listing's lag docstring describes an intended availability property. Audit the actual calls to `shift`, `rolling` and interpolation against the issue time. The code also rounds the buying quantile to two decimal places for the forecast call. With sufficiently unequal positive costs that can produce 0 or 1. A production interface needs an explicit policy for those endpoints and a trace of the quantile actually used.

::: details Going deeper
Open the full `apps/load_app.py` listing and follow `critical_quantile`, `forecasts`, `day_window_utc` and then the plot. The listing is shown without execution because the test below loads the actual file.

```python norun
"""Day-ahead load forecast for Spain: the app of chapter 13 (model of chapter 12).

Run from the course folder:

    uv run streamlit run apps/load_app.py

Pick a day, see the actual load, the operator's day-ahead forecast and our own forecast with a 90% band,
and set the cost of being short or long to get the quantile a buyer should actually order.
The model is refitted on data strictly before the first day of the chosen month.
The functions above main() have no Streamlit in them, so tests can import them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TZ = "Europe/Madrid"
FEATURES = ["hour", "dow", "doy", "hol", "wk", "l24r", "l48r", "l168r", "dm1r", "temp", "t24m", "rad"]
FIXED_HOLIDAYS = [(1, 1), (1, 6), (5, 1), (8, 15), (10, 12), (11, 1), (12, 6), (12, 8), (12, 25)]


def holidays(years) -> set:
    """National Spanish holidays that fall on the same date every year, plus Holy Thursday and Good Friday."""
    out = set()
    for y in years:
        out |= {pd.Timestamp(y, m, d) for m, d in FIXED_HOLIDAYS}
        e = pd.Timestamp(easter(y))
        out |= {e - pd.Timedelta(days=3), e - pd.Timedelta(days=2)}
    return out


def make_frame(raw: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Hourly UTC frame with y (load), op (operator forecast), temp, rad and every feature.

    Every lag-based feature uses only hours up to the end of the previous day, which is the information
    available when the day-ahead forecast is made. temp and rad are OBSERVED values: see chapter 12.
    """
    es = raw[raw["country"] == "ES"].set_index("ts")
    idx = pd.date_range("2015-01-01", "2020-09-30 23:00", freq="h")
    es = es.reindex(idx)
    wx = weather.set_index("ts")
    d = pd.DataFrame({"y": es["load_mw"].interpolate(limit=12), "op": es["load_forecast_mw"].interpolate(limit=12),
                      "temp": wx["temperature_2m"], "rad": wx["shortwave_radiation"]})
    local = d.index.tz_localize("UTC").tz_convert(TZ)
    d["hour"], d["dow"], d["doy"] = local.hour, local.day_of_week, local.day_of_year
    d["hol"] = pd.DatetimeIndex(local.date).isin(holidays(range(2014, 2022))).astype(int)
    d["wk"] = ((d["dow"] >= 5) | (d["hol"] == 1)).astype(int)
    d["m7"] = d["y"].shift(24).rolling(168).mean()
    for k in (24, 48, 168):
        d[f"l{k}r"] = d["y"].shift(k) / d["m7"]
    d["dm1r"] = d["y"].shift(24).rolling(24).mean() / d["m7"]
    d["t24m"] = d["temp"].rolling(24).mean()
    d["target"] = d["y"] / d["m7"]
    return d.dropna(subset=["y", "m7", "l168r"])


def fit_predict(d: pd.DataFrame, start, end, quantile: float = 0.5, features=FEATURES,
                max_iter: int = 60) -> pd.Series:
    """Fit on rows strictly before `start`, predict [start, end). Returns MW."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    tr = d.loc[: start - pd.Timedelta(hours=1)].dropna(subset=features + ["target"])
    te = d.loc[start: end - pd.Timedelta(hours=1)]
    if len(tr) < 24 * 365 or te.empty:
        raise ValueError("need at least a year of history and a non-empty forecast window")
    loss = "squared_error" if quantile is None else "quantile"
    kw = {} if quantile is None else {"quantile": quantile}
    m = HistGradientBoostingRegressor(loss=loss, max_iter=max_iter, learning_rate=0.15, random_state=0, **kw)
    m.fit(tr[features], tr["target"])
    return pd.Series(m.predict(te[features]) * te["m7"], index=te.index)


def pinball(y, q_pred, q) -> float:
    """Mean pinball loss of a forecast of the q-quantile."""
    y, q_pred = np.asarray(y, float), np.asarray(q_pred, float)
    diff = y - q_pred
    return float(np.mean(np.maximum(q * diff, (q - 1) * diff)))


def critical_quantile(c_under: float, c_over: float) -> float:
    """Newsvendor: order the quantile c_under / (c_under + c_over)."""
    if c_under <= 0 or c_over <= 0:
        raise ValueError("both costs must be positive")
    return c_under / (c_under + c_over)


def mase(y, f, y_train, m: int = 168) -> float:
    """MAE of f divided by the in-sample MAE of the seasonal naive forecast with period m."""
    y_train = np.asarray(y_train, float)
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(f, float))) / scale)


def day_window_utc(day) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start (inclusive) and end (exclusive) in tz-naive UTC of a local calendar day in Madrid.
    The window has 23 hours on the day clocks go forward and 25 on the day they go back."""
    t0 = pd.Timestamp(day).normalize()
    to_utc = lambda t: t.tz_localize(TZ).tz_convert("UTC").tz_localize(None)
    return to_utc(t0), to_utc(t0 + pd.Timedelta(days=1))


def main() -> None:
    import matplotlib.pyplot as plt
    import streamlit as st
    from coursekit import load

    st.set_page_config(page_title="Spain day-ahead load", layout="wide")
    st.title("Spain: day-ahead electricity load")
    st.caption("Data: ENTSO-E via Open Power System Data (load and operator forecast), ERA5 via Open-Meteo "
               "(Madrid weather, observed, not a forecast). Educational model; the operator wins.")

    @st.cache_data(show_spinner=False)
    def frame():
        return make_frame(load("eu_load"), load("weather_madrid"))

    @st.cache_data(show_spinner="Fitting the model on data before this month ...")
    def forecasts(month_start: str, q: float):
        d = frame()
        a = pd.Timestamp(month_start)
        b = min(a + pd.offsets.MonthBegin(1), pd.Timestamp("2020-10-01"))
        return fit_predict(d, a, b, q)

    d = frame()
    day = st.sidebar.date_input("Day to forecast", value=pd.Timestamp("2020-04-08"),
                                min_value=pd.Timestamp("2018-01-01"), max_value=pd.Timestamp("2020-09-30"))
    c_under = st.sidebar.number_input("Cost per MWh of being short (EUR)", 1.0, 1000.0, 60.0)
    c_over = st.sidebar.number_input("Cost per MWh of being long (EUR)", 1.0, 1000.0, 20.0)
    q_star = critical_quantile(c_under, c_over)
    st.sidebar.write(f"Quantile to order: **{q_star:.2f}**")

    t0 = pd.Timestamp(day)
    start_utc, end_utc = day_window_utc(t0)
    month = str(t0.replace(day=1).date())
    med, lo, hi, order = (forecasts(month, q) for q in (0.5, 0.05, 0.95, round(q_star, 2)))
    sel = d.loc[start_utc: end_utc - pd.Timedelta(hours=1)]
    local_idx = sel.index.tz_localize("UTC").tz_convert(TZ)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(local_idx, lo.loc[sel.index], hi.loc[sel.index], color="#257de0", alpha=0.18, label="our 90% band")
    ax.plot(local_idx, sel["y"], color="#191919", label="actual")
    ax.plot(local_idx, sel["op"], color="#f47230", label="operator forecast")
    ax.plot(local_idx, med.loc[sel.index], color="#257de0", label="our median")
    ax.plot(local_idx, order.loc[sel.index], color="#6a4ce2", ls="--", label=f"order quantile {q_star:.2f}")
    ax.set_ylabel("load (MW)"); ax.set_xlabel(f"local time on {day}")
    ax.legend(ncols=3, frameon=False)
    st.pyplot(fig)

    mae = lambda f: float(np.mean(np.abs(sel["y"] - f.loc[sel.index])))
    cost = lambda f: float(np.mean(np.maximum(sel["y"] - f.loc[sel.index], 0) * c_under
                                   + np.maximum(f.loc[sel.index] - sel["y"], 0) * c_over)) * len(sel)
    rows = pd.DataFrame({"MAE (MW)": [mae(sel["op"]), mae(med)],
                         "inside our 90% band": [np.nan, float(((sel["y"] >= lo.loc[sel.index]) & (sel["y"] <= hi.loc[sel.index])).mean())]},
                        index=["operator", "our median"]).round(2)
    st.dataframe(rows)
    st.write(f"Cost of this day if you buy the quantile {q_star:.2f}: **{cost(order):,.0f} EUR** if you bought for the whole system; "
             f"buying our median costs {cost(med):,.0f}, buying the operator's number {cost(sel['op']):,.0f}.")
    st.caption("The 2020 lockdown began on 14 March: choose April 2020 and see what a regime change does to a band "
               "fitted on the past.")


if __name__ == "__main__":
    main()
```

The `if __name__ == "__main__"` guard calls `main` when the file is run as a script. Importing the module gives the tests its functions without opening an app.
:::

### Check the widget and the display

`AppTest` runs the Streamlit script without a browser. Start at its default date and read the output table. Then use `set_value(...).run()` to emulate a cost edit. Check for script exceptions before and after it.

```python
import logging
from streamlit.testing.v1 import AppTest
for name in ("streamlit", "streamlit.runtime.scriptrunner_utils.script_run_context"):
    logging.getLogger(name).setLevel(logging.ERROR)   # silence a harmless warning about running outside the server
t0 = time.time()
at = AppTest.from_file(str(Path("apps/load_app.py").resolve()), default_timeout=180).run()
print(f"first run {time.time() - t0:.0f} s | exceptions: {len(at.exception)} | tables: {len(at.dataframe)} | sidebar inputs: {len(at.sidebar.number_input)}")
print(at.dataframe[0].value.round(2).to_string())
at.sidebar.number_input[0].set_value(100.0).run()
print("critical quantile after changing the cost of being short to 100:", [m.value for m in at.sidebar.markdown][-1])
print("exceptions after the change:", len(at.exception))
```

| What the cached app test reports | Result |
|---|---:|
| Exceptions on first run | 0 |
| Tables on first run | 1 |
| Sidebar numeric inputs | 2 |
| Target quantile after entering 100 EUR/MWh shortage cost | 0.83 |
| Exceptions after edit | 0 |

This checks one widget path at the default date. The original walkthrough also started the Streamlit server on port 8599 and verified an HTTP response. Opening a server, exercising a script without a browser, and verifying a browser deployment cover different behaviours.

Now reproduce the default day's chart from the app functions. The shaded region is the band between the two fitted quantiles. As in Chapter 12, the vertical axis uses GW.

```python hide
day = pd.Timestamp("2020-04-08"); s_utc, e_utc = la.day_window_utc(day)
a, b = pd.Timestamp("2020-04-01"), pd.Timestamp("2020-05-01")
lo_, md_, hi_ = (la.fit_predict(d, a, b, q) for q in (0.05, 0.5, 0.95))
sel = d.loc[s_utc: e_utc - pd.Timedelta(hours=1)]
lt = sel.index.tz_localize("UTC").tz_convert("Europe/Madrid").tz_localize(None)
fig, ax = plt.subplots()
ax.fill_between(lt, lo_.loc[sel.index] / 1000, hi_.loc[sel.index] / 1000, color=C.blue, alpha=0.18, label="our 90% band")
ax.plot(lt, sel["y"] / 1000, color=C.ink, label="actual"); ax.plot(lt, sel["op"] / 1000, color=C.orange, label="operator")
ax.plot(lt, md_.loc[sel.index] / 1000, color=C.blue, label="our median")
ax.set_ylabel("load (GW)"); ax.set_xlabel("local time, 8 April 2020")
ax.set_title("What the app draws: our median runs high on a lockdown day"); ax.legend(ncols=4, fontsize=8); plt.show()
inside = ((sel["y"] >= lo_.loc[sel.index]) & (sel["y"] <= hi_.loc[sel.index])).mean()
print(f"that day: MAE ours {np.abs(sel['y'] - md_.loc[sel.index]).mean():.0f} MW, operator {np.abs(sel['y'] - sel['op']).mean():.0f} MW, hours inside the band {inside:.0%}")
```

On 8 April 2020 the actual curve often sits below the model median. Use the printed summary to see whether that matters for the buying decision.

| Default-day result | Value |
|---|---:|
| Operator MAE (MW) | 214 |
| Model median MAE (MW) | 561 |
| Hours inside model band | 79% |

Compare the operator and median using the MAE column of the app's table. The inside-band column describes only our model's nominal 90% band. A single day is a demonstration of the failure mode. The backtest measures how frequent it was.

### Hand off a repository someone can run

A **README** is the starting document for a repository. Give it a decision, a reproducible run command, data retrieval, test instructions, measured results and known failures. For the course checkout, the local app entry point is `uv run streamlit run apps/load_app.py`. The earlier standalone directory sketch uses `app/streamlit_app.py` as an example path.

::: details Going deeper
**Deployment** means putting the app on a host that others can access. Streamlit Community Cloud needs a GitHub repository, branch, entry point and dependencies. If the host puts idle apps to sleep, expect the first load to take longer. This sample dependency listing and hosting walkthrough are shown without execution because they need an account and a repository ready for deployment.

```bash norun
# requirements.txt for the deployed app (one line per package, versions you tested with)
streamlit
pandas
numpy
scikit-learn
python-dateutil
matplotlib
pyarrow

# On Streamlit Community Cloud: sign in with GitHub, "Create app", pick the repository,
# branch main and the file apps/load_app.py, then Deploy. Not run here: it needs your account.
```

Pin the versions you tested. The example relies on the course's `coursekit` loader. Include a supported retrieval path and check the licence before distributing any extract. Verify which folders and credentials the host can access.
:::

Read this standalone README sketch as prose. It is shown without execution because it documents an example repository layout.

```markdown norun
# Day-ahead electricity load for Spain: a model that loses to the operator, and what is still worth doing

**Decision.** A retailer must buy tomorrow's energy today. Buying the operator's published forecast plus a
margin taken from its own past errors cost 18% less than buying the published number alone over 2018-2020
(assumed 60 EUR/MWh short, 20 EUR/MWh long). My own model has 1.85 times the operator's error.

## Run it
    uv sync
    uv run pytest
    uv run streamlit run app/streamlit_app.py

## Data
ENTSO-E load via Open Power System Data (2020-10-06 release) and ERA5 weather via Open-Meteo.
Not redistributed: `data/README.md` says how to fetch them.

## Method
Gradient boosting on the ratio of load to its 7-day level, target-relative lags, expanding-window
backtest in six half-year blocks, compared with a weekly naive forecast and with the operator.

## Results
MAE, MASE and the day-block 95% interval, in a table. One figure. The cost table with its assumptions.

## Where it fails
The 2020 lockdown. The 90% band holds 86% of hours. This retrospective experiment uses observed weather and target-relative lags. Audit both at the intended issue time.

## Next
Archived weather forecasts, regional holidays, conformal calibration of the band.
```

A new reader should be able to identify the benchmark, fetch the data and run the tests before looking at the notebook. In your own README, also include the actual test hours, the distinction between daily and hourly weighting, and the issue-time caveats.

## Exercises

Import the model as functions and compare like-for-like forecasts after a refactor.
Plant a timing mistake to check that the test detects it.
Keep paired days together when estimating uncertainty.
Give the app a run command, a data contract and a candid account of its limits.

| If you need to check | Use |
|---|---|
| A local date near a clock change | Convert both local midnights to UTC |
| Forecast inputs after issue | Overwrite future cells and compare the whole prediction window |
| A metric with dependent hours | Paired resampling of complete dates |
| A broken input file | Timestamp, range and gap checks before fitting |

**Exercise 13.1.** Implement a reusable version of the app’s local-day conversion with a configurable time zone. Include the lower endpoint and exclude the upper endpoint. Account for clock changes by converting each midnight separately.

```python exercise=13.1
def day_window_utc(day, tz="Europe/Madrid"):
    """Start (inclusive) and end (exclusive), as tz-naive UTC timestamps, of the local calendar day `day`.
    The window is 23 hours long on the day the clocks go forward and 25 on the day they go back."""
    raise NotImplementedError
```

```python check=13.1
s, e = day_window_utc("2019-06-11")
assert s == pd.Timestamp("2019-06-10 22:00") and e == pd.Timestamp("2019-06-11 22:00"), f"summer time is UTC+2, got {s} to {e}"
s, e = day_window_utc("2019-01-15")
assert s == pd.Timestamp("2019-01-14 23:00") and (e - s) == pd.Timedelta(hours=24), "winter time is UTC+1"
s, e = day_window_utc("2019-03-31"); assert (e - s) == pd.Timedelta(hours=23), "the day clocks go forward has 23 hours"
s, e = day_window_utc("2019-10-27"); assert (e - s) == pd.Timedelta(hours=25), "the day clocks go back has 25 hours"
s, e = day_window_utc(pd.Timestamp("2019-06-11 15:30")); assert s == pd.Timestamp("2019-06-10 22:00"), "a time of day is ignored"
s, e = day_window_utc("2019-06-11", tz="UTC"); assert s == pd.Timestamp("2019-06-11") and (e - s) == pd.Timedelta(hours=24)
print("13.1 correct")
```

```python solution=13.1
def day_window_utc(day, tz="Europe/Madrid"):
    t0 = pd.Timestamp(day).normalize()
    to_utc = lambda t: t.tz_localize(tz).tz_convert("UTC").tz_localize(None)
    return to_utc(t0), to_utc(t0 + pd.Timedelta(days=1))
```

**Exercise 13.2.** Given a feature function for an indexed series, return whether its output changes anywhere in the forecast window after replacing all source values at or after the issue position. Keep the original series available for the comparison.

```python exercise=13.2
def leaks(feature_fn, y, t, horizon=24):
    """Planted-leak test. feature_fn maps a Series to a Series of features of the same index.
    Return True if the features at positions t .. t+horizon-1 change when every value of y from position t on is
    replaced by 1e6 (they should depend on y[:t] only when each feature looks back at least `horizon` steps)."""
    raise NotImplementedError
```

```python check=13.2
y = pd.Series(np.random.default_rng(0).normal(size=300).cumsum())
assert leaks(lambda s: s.shift(24), y, 150) is False, "a 24-step lag does not leak at horizon 24"
assert leaks(lambda s: s.shift(24).rolling(48).mean(), y, 150) is False, "a rolling mean of lagged values does not leak"
assert leaks(lambda s: s.rolling(5, center=True, min_periods=1).mean(), y, 150) is True, "a centred rolling mean looks forward"
assert leaks(lambda s: s.shift(-1), y, 150) is True, "a lead looks forward"
assert leaks(lambda s: s.shift(1), y, 150) is True, "a 1-step lag is not available 24 hours ahead"
assert leaks(lambda s: s - s.mean(), y, 150) is True, "the global mean uses the future"
print("13.2 correct")
```

```python solution=13.2
def leaks(feature_fn, y, t, horizon=24):
    y2 = y.copy()
    y2.iloc[t:] = 1e6
    a, b = feature_fn(y).iloc[t:t + horizon], feature_fn(y2).iloc[t:t + horizon]
    return bool(not np.allclose(a.to_numpy(), b.to_numpy(), equal_nan=True))
```

**Exercise 13.3.** Return the ratio of two MAEs over the same hours and a percentile interval. Keep the block draws paired and use the sums of absolute errors within each block.

```python exercise=13.3
def mae_ratio_ci(err_a, err_b, blocks, n_boot=2000, seed=0):
    """Ratio of mean absolute errors of A and B with a 95% block-bootstrap interval.
    err_a, err_b: errors of the two forecasts on the same hours; blocks: block id (e.g. the day) of each hour.
    Resample whole blocks with replacement. Return (ratio, low, high)."""
    raise NotImplementedError
```

```python check=13.3
rng = np.random.default_rng(1)
blocks = np.repeat(np.arange(150), 24)
scale = np.repeat(rng.uniform(0.5, 2.0, 150), 24)
a = np.abs(rng.normal(size=3600)) * scale * 2
b = np.abs(rng.normal(size=3600)) * scale
r, lo, hi = mae_ratio_ci(a, b, blocks)
assert abs(r - np.abs(a).mean() / np.abs(b).mean()) < 1e-12, "first value is the plain ratio of mean absolute errors"
assert lo < r < hi and 1.6 < r < 2.4, f"ratio should be near 2, got {r:.2f}"
assert lo > 1.0, "with 150 days and a twofold gap, parity must be outside the interval"
r2, lo2, hi2 = mae_ratio_ci(a, a, blocks)
assert r2 == 1 and lo2 == 1 and hi2 == 1, "identical forecasts give the degenerate interval 1, 1"
_, l1, h1 = mae_ratio_ci(a, b, blocks, seed=0); _, l2, h2 = mae_ratio_ci(a, b, blocks, seed=0)
assert (l1, h1) == (l2, h2), "same seed, same interval"
print("13.3 correct")
```

```python solution=13.3
def mae_ratio_ci(err_a, err_b, blocks, n_boot=2000, seed=0):
    a, b, blocks = np.abs(np.asarray(err_a, float)), np.abs(np.asarray(err_b, float)), np.asarray(blocks)
    g = pd.DataFrame({"a": a, "b": b}).groupby(blocks).sum().to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), (n_boot, len(g)))
    tot = g[pick].sum(1)
    boot = tot[:, 0] / tot[:, 1]
    return float(a.mean() / b.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
```

**Exercise 13.4.** Return one message per type of contract violation found in the supplied rows. Allow short runs of missing load as specified, and check duplicate timestamps separately from their order.

```python exercise=13.4
def validate_load(df, max_mw=60000, max_gap_hours=12):
    """Data contract for a frame with columns ts (hourly timestamps) and load_mw. Return a list of strings, one per
    problem found, empty if the frame is clean. Problems to detect: duplicated timestamps, timestamps not in
    increasing order, negative or zero load, load above max_mw, and a run of missing load longer than max_gap_hours."""
    raise NotImplementedError
```

```python check=13.4
ts = pd.date_range("2020-01-01", periods=200, freq="h")
good = pd.DataFrame({"ts": ts, "load_mw": 25000 + 1000 * np.sin(np.arange(200) / 5)})
assert validate_load(good) == [], "a clean frame returns an empty list"
def planted(col, rows, value):
    x = good.copy(); x.loc[rows, col] = value; return validate_load(x)
assert len(planted("ts", 50, ts[49])) >= 1, "duplicate timestamp"
rev = good.copy(); rev["ts"] = rev["ts"].iloc[::-1].to_numpy()
assert len(validate_load(rev)) >= 1, "decreasing order"
assert len(planted("load_mw", 10, -5.0)) >= 1, "negative load"
assert len(planted("load_mw", 10, 158000.0)) >= 1, "158,000 MW is the glitch seen in the French data"
assert len(planted("load_mw", slice(20, 40), np.nan)) >= 1, "21 missing hours in a row"
assert planted("load_mw", slice(20, 25), np.nan) == [], "a short gap is allowed"
print("13.4 correct")
```

```python solution=13.4
def validate_load(df, max_mw=60000, max_gap_hours=12):
    problems = []
    if df["ts"].duplicated().any():
        problems.append("duplicated timestamps")
    if not df["ts"].is_monotonic_increasing:
        problems.append("timestamps not in increasing order")
    x = df["load_mw"]
    if (x <= 0).any():
        problems.append("zero or negative load")
    if (x > max_mw).any():
        problems.append(f"load above {max_mw} MW")
    gap = x.isna()
    run = gap.groupby((gap != gap.shift()).cumsum()).transform("sum").where(gap, 0)
    if (run > max_gap_hours).any():
        problems.append(f"missing run longer than {max_gap_hours} hours")
    return problems
```

## What a company would ask

**Can the team run this?** Deliver the run command, README, tests and a link once it has been deployed. Specify who owns the feed, how to check its format and how operators should respond to a violated data contract.

**How do we know the model can make a forecast at the deadline?** Deliver a feature availability table with actual release times, a planted-fault result at the real cutoff and a plan for getting archived weather forecasts. Include interpolation and monthly boundary behaviour in the scenarios you test.

**Can you brief the board?** Start with the purchase decision. Show a benchmark, an error interval, the cost assumptions and the observed change in the retrospective bill. Give the next operational decision and its main risk.

## Interview

**What does a leakage test look like?**

::: details Answer
Fix the issue time and the forecast window. Change the unavailable observations and compare the feature rows for each hour you intend to forecast. Plant a deliberate look-ahead and check that this same test finds it. Repeat for the data sources and boundary cases the product uses.
:::

**Why keep entire dates when resampling errors?**

::: details Answer
Neighbouring hours can miss together. Drawing hours independently loses that dependence. Drawing common dates for both models preserves the within-date pattern and the comparison on the same hours.
:::

**What would you hand to a team with no data engineers?**

::: details Answer
A repository with install and run commands, verified data retrieval, tests, contract checks and an explanation of the app's decision and limits. Give the feed an owner and include a monitoring threshold and fallback for when performance slips.
:::

## Take it further

Write the portfolio headline and a three-minute talk. Use the rubric on [the career page](career.html) and publish only after scoring at least 70 out of 100.

For the headline, name the purchase decision and the operator adjustment supported by the historical results. Put test dates, metrics and penalties next to it in a small results table.

| Evidence to give the audience | Value |
|---|---|
| Historical evaluation | January 2018 to September 2020 |
| Mean model MAE | 538 MW, day-block 95% interval 515–561 MW |
| Operator MAE | 291 MW |
| Reduction in retrospective error cost from adding the past-error margin to the operator forecast | 18% |
| Assumed unit penalties for the bill | 60 EUR/MWh short, 20 EUR/MWh long |

| Three-minute talk | Seconds |
|---|---:|
| Decision | 30 |
| Data and validation | 60 |
| Result and uncertainty | 45 |
| Failure mode | 30 |
| Next step | 15 |

- Wilson et al. (2017), “Good enough practices in scientific computing”, *PLOS Computational Biology*.
- The pytest documentation, docs.pytest.org.
- The Streamlit documentation on app testing, docs.streamlit.io.
