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

You have a notebook that forecasts Spain's electricity load. It works on your laptop, in the order you ran the cells, with a file in a folder only you know about. A colleague who opens it cannot tell whether it is right, cannot run it a year from now, and cannot click anything. A recruiter will not open it at all.

The decision at stake is yours: whether this work can be shown to a stranger. In this chapter you turn chapter 12 into a small repository: functions instead of cells, tests that can fail, metrics with an interval, an app, and a README whose first sentence says what decision it improves. The model is the same one. Nothing here makes it more accurate. It makes it checkable, which is what an employer is really buying.

## The data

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

The data are those of chapter 12: hourly Spanish load, the operator's day-ahead forecast and Madrid weather, from 2015 to September 2020. After the cleaning in `make_frame` there are 50,208 rows and no missing value in any column the model uses, because the 22 missing load hours are interpolated. That interpolation looks at the next value as well as the previous one. For 22 hours in 50,400 it does no harm here, but it is a forward-looking operation inside a forecasting pipeline, and in a system that runs live you would carry the last value forward instead.

One practical fact will matter at the end. The load file is not ours to redistribute: its licence is not stated clearly. So the repository must contain the code to fetch it, never the data.

## From notebook to repository

A repository for a forecast has one rule: **what you import is separate from what you run**. The logic lives in functions in a package, with inputs and outputs and no global state. The app, the notebook and the tests are three ways of calling them. Here is the layout we will follow. In this course folder the code is one file, `apps/load_app.py`, because it is small; in a real repository it would be split as shown.

The next block shows what changes when you refactor. It is shown and not run, because the "before" code depends on variables that only exist in a notebook, which is the whole point.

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

```python norun
# Before: everything in cells, state in globals, impossible to test (this block is shown, not run)
d = pd.read_parquet("eu_load.parquet")
d = d[d.country == "ES"]
d["m7"] = d.load_mw.shift(24).rolling(168).mean()
split = "2019-07-01"
model = HistGradientBoostingRegressor().fit(d[d.ts < split][FEATURES], d[d.ts < split].target)
print((d[d.ts >= split].load_mw - model.predict(d[d.ts >= split][FEATURES])).abs().mean())

# After: a function with inputs and outputs, no globals, a refusal for bad input, a docstring
def fit_predict(d, start, end, quantile=0.5, features=FEATURES, max_iter=60) -> pd.Series: ...
```

```python
public = [n for n, f in inspect.getmembers(la, inspect.isfunction) if f.__module__ == "load_app" and not n.startswith("_")]
print(public)
print(inspect.signature(la.fit_predict))
print(inspect.getdoc(la.pinball))
```

The file has eight public functions: `holidays`, `make_frame`, `fit_predict`, `pinball`, `critical_quantile`, `mase`, `day_window_utc` and `main`. Only the last one knows Streamlit exists. The others can be imported by a test, a notebook or a scheduled job. Each has a docstring that says what goes in and what comes out, and `fit_predict` refuses to run with less than a year of history. A function that stops loudly on input it cannot handle is part of being testable.

::: note Physics bridge
This is the difference between a derivation in a notebook and a function in a library. The derivation is right once, for the numbers you wrote on the page. The function is right for every input, and its tests are your checks of limiting cases: the answer for a constant forecast, the case where a known value must come out.
:::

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


A refactor must change nothing. We check that. The backtest of chapter 12 used a squared-error loss and gave an MAE of 538.13 MW over 24,096 hours. Running the same six half-year folds through the functions of the app gives 538.13 MW to the last digit, with a MASE of 0.406 (0.41 in chapter 12). The app's default forecast is the median, fitted with the pinball loss: its MAE is 553.01 MW and its pinball loss at 0.5 is 276.5, the number in the quantile table of chapter 12. The operator is at 290.99 MW. If a refactor moves one of these numbers, you broke something, and you want to find out before a user does.

## Tests that can fail

```python
r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_load_app.py", "-v", "-p", "no:cacheprovider"], capture_output=True, text=True)
lines = r.stdout.splitlines()
for l in lines:
    if "PASSED" in l or "FAILED" in l:
        print(l.split("::")[1].split(" ")[0], "->", "PASSED" if "PASSED" in l else "FAILED")
print(lines[-1])
```

Nine tests pass in a few seconds. Three kinds of test are here, and a project needs all three.

- **Known answers:** the pinball loss of a simple case, the critical quantile 60/(60+20) = 0.75, Good Friday 2019 in the holiday list. These are small and fast.
- **Properties:** the pinball loss is smallest at the true quantile; the MASE of the naive forecast against itself is 1.
- **A planted fault:** `test_frame_features_use_only_the_past` overwrites every load value from midnight of a given day with 1,000,000 MW and checks that the features of that day do not move. `test_fit_predict_ignores_everything_after_start` does the same with the training window. If someone later adds a feature that looks ahead, one of them fails.

There is also a test of the test, `test_the_test_can_fail`: a centred rolling mean must change when the future is corrupted, so the method does detect a look-ahead. A test that cannot fail tells you nothing.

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

Here the same idea is written out so you can see it work. The helper corrupts the future load, rebuilds the frame and lists the columns that changed in the next 24 hours. For the real features it returns an empty list. We then add one plausible mistake, a 7-day level computed with a **centred** window (a common default), and the helper finds it at once. The mistake is easy to make and hard to see: the forecasts get better, and nothing crashes.

What the test does not cover is weather. The `temp`, `t24m` and `rad` columns are observed at the forecast hour, which is a leak in the sense of chapter 12 and is excluded from the test on purpose. The README must say so. A test suite proves what it tests, nothing more.

## Metrics with uncertainty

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

```python hide
fig, ax = plt.subplots()
ax.hist(ratio, bins=40, color=C.blue)
ax.axvline(1, color=C.red, ls="--"); ax.text(1.005, ax.get_ylim()[1] * 0.9, "parity with the operator", color=C.red, fontsize=9)
ax.set_xlabel("MAE of our model divided by the operator's, 2000 resamples of days"); ax.set_ylabel("resamples")
ax.set_title("The gap to the operator is not noise"); plt.show()
```

A single MAE is a number without a width. The days are the unit that matters, so we resample days, as in chapter 12. The MAE of the model is 538 MW with a 95% interval of 515 to 561 MW. The ratio to the operator's MAE is 1.85, with an interval of 1.78 to 1.93 (chapter 12 gives 1.77 to 1.93, because it resamples day averages instead of day sums). Parity, a ratio of 1, is nowhere near. The figure shows 2,000 resampled ratios.

Put numbers like these in the README with their interval. "538 MW (515 to 561)" tells the reader you know that the number moves. It also lets them see that you lost to the operator and by how much, which is worth more than a claim that you won.

## The app

The app below is the real file `apps/load_app.py`, pasted without change. The part above `main()` imports nothing from Streamlit. Inside `main()` there are four things: a sidebar with a date and two costs, a cached function that fits the model on data before the month, a chart of the actual load, the operator's forecast, our median and band, and a line of cost.

Two design choices are worth copying. The model is fitted on data strictly before the first day of the chosen month, so the training data never includes the day being forecast. The weather inputs are still observed values, so the app's forecast is not strictly day-ahead (see chapter 12). And the app tells the user in its caption that the operator wins. A tool that hides its weakest number is not trusted twice.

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

We did not trust ourselves on this one, so the app was run for real in two ways. `streamlit.testing.v1.AppTest` runs the script without a browser, as above: no exceptions at the first run, one table, two numeric inputs, and when the cost of being short rises from 60 to 100 EUR the quantile to order becomes 0.83, as 100/(100+20) says. The same file was also started with `uv run streamlit run apps/load_app.py --server.headless true --server.port 8599`, answered over HTTP, and was stopped afterwards. That last command is the one to put in your README. For 8 April 2020 the app shows what chapter 12 found: the operator's MAE is 214 MW, ours 561 MW, and 79% of the hours fall inside our 90% band.

**Deploying.** Streamlit Community Cloud runs an app from a GitHub repository. You give it the repository, the branch and the path of the file, plus a `requirements.txt`. Apps may be put to sleep when nobody uses them, so the first visitor can wait. The block below is shown and not run, because it needs your account. There is a catch that the code above does not show: the app loads `eu_load` through the course tools, and that data is not redistributable. In your own repository, either fetch the file from the source when the app starts and cache it, or commit a small extract after checking the licence. Do not commit a file whose terms you have not read.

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
Gradient boosting on the ratio of load to its 7-day level, lags that exist at midnight, expanding-window
backtest in six half-year blocks, compared with a weekly naive forecast and with the operator.

## Results
MAE, MASE and the day-block 95% interval, in a table. One figure. The cost table with its assumptions.

## Where it fails
The 2020 lockdown. The 90% band holds 86% of hours. Observed weather is used as if it were a forecast.

## Next
Archived weather forecasts, regional holidays, conformal calibration of the band.
```

## Exercises

Four exercises, each taken from the repository you have just built. The first extracts a function from the app, the second writes the planted-leak test in general form, the third gives a metric its interval, the fourth is a data contract.

**Exercise 13.1.** `main` computed the UTC window of a local day inline. Write it as a function that a test can call, including the days with 23 and 25 hours.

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

**Exercise 13.2.** Write the planted-leak test in general form: a function that says whether a feature builder looks into the future.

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

**Exercise 13.3.** Write the ratio of two mean absolute errors with a block-bootstrap interval, the calculation behind the "1.85 (1.78 to 1.93)" above.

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

**Exercise 13.4.** Write a data contract for the load file: return the list of problems found.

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

**"Can you put this where the team can use it?"** A good answer delivers a link, one command to run it locally, the README, and a list of what the app does not do. It names who maintains the data feed and what happens when the file changes format. It does not promise that the forecast is better than the one they already use.

**"How do we know it is not leaking the future?"** Show the test: corrupt everything after midnight and show that the features do not move, plus the list of features with the time at which each becomes available. Then say which one is not safe (observed weather) and what it costs to fix.

**"Can you present it to the board on Friday?"** Three minutes, one slide, one sentence of result, one number with its interval, one risk, one decision. The structure is below.

## Interview

**What does a test for data leakage look like?**

::: details Answer
Change the future and see whether the past moves. Take a feature builder, overwrite every value from time $t$ onwards with an absurd number, rebuild, and compare the features of the rows you will forecast against the original. If any differ, they used information from $t$ or later. Pair it with a test that a deliberately leaky feature does trip it, otherwise the test might be checking nothing.
:::

**Why do you report the interval of the MAE by resampling days instead of hours?**

::: details Answer
Hours inside a day are strongly correlated: here the lag-1 autocorrelation of the hourly forecast errors is 0.87. Resampling hours as if independent would claim far more information than 24,096 correlated hours hold, and the interval would be too narrow. Whole days are closer to independent, so resampling them keeps the dependence inside the blocks.
:::

**You have to deploy a model to a team with no data engineers. What do you hand over?**

::: details Answer
A repository that installs with one command and runs with another, tests that pass, a README with the decision and the limits, a data contract that fails loudly, a log, and a note saying who updates the data and how often. Plus a way of knowing it has stopped working: a weekly error against a simple benchmark, with a threshold.
:::

## Take it further

Write the one-sentence result and the three-minute talk for this project, then score it with the rubric on [the career page](career.html), out of 100, and publish only from 70. A result sentence has the form: *on this data, over this period, my model does this, compared with this simple rule, which is worth this much under these assumptions.* For this project: over 2018 to September 2020, our model's MAE is 538 MW (95% interval 515 to 561) against the operator's 291 MW, and buying the operator's forecast plus a margin from its own errors cut the cost of errors by 18% under an assumed 60/20 EUR price. The talk has five parts: the decision (30 seconds), the data and the validation (60), the result and its interval (45), where it fails (30), what you would do next (15).

- Wilson et al. (2017), "Good enough practices in scientific computing", *PLOS Computational Biology*.
- The pytest documentation, docs.pytest.org.
- The Streamlit documentation on app testing, docs.streamlit.io.
