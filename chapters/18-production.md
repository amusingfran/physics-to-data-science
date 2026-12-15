---
id: "18"
title: "Production: it runs every Monday"
part: production
weeks: "19-20"
hours: 40
data: [bike_hourly]
summary: Turn a forecasting notebook into a command that validates its data, trains, forecasts, tests itself and tells you when the world has changed, and learn which alarms to trust.
---

## The problem

Every Monday, an analyst at a bike-share operator opens a notebook, changes a date, and emails an hourly forecast to the person assigning bikes to docks. One week the file never arrived because the analyst was on holiday. Another week the forecast was wrong because humidity arrived in percent while the model expected a fraction. A **job** here means one scheduled run of the forecast command. If a timeout hides a successful delivery, running it again should leave a single consistent forecast for that date. This property is called **idempotence**.

You need a job the team can retry, and a way to tell when a changed input deserves investigation or a missed forecast needs action.

By the end, you can:

- Read a command's status, result and log separately.
- Enforce a data contract, test a safe retry and check which data were available at forecast time.
- Use input drift and forecast errors to route alarms.
- Compare two text classifiers evaluated on the same cases.

Bring the time split from [Chapter 12](12-forecasting-load.html), data contracts and planted faults from [Chapter 13](13-ship-it.html), and the monitoring ideas from [Chapter 14](14-sensors-hydraulic.html).

## The data

Each row represents an observed hour in the Capital Bikeshare system in Washington, D.C. The UCI data give the calendar, weather and the count of bike rentals `cnt`. Some hours are missing. `yr` codes 2011 as 0 and 2012 as 1.

The weather fields describe the same hour as the rentals. Using observed future weather in a historical forecast leaks information that was unavailable at issue time. The chapter keeps those columns to study the pipeline. In an operational forecast you need weather predictions available on Monday and an evaluation based on those predictions.

Compare the row count with a complete hourly calendar. Then compute **lag-one autocorrelation**, the correlation between a series and itself shifted by one row. Here it compares successive observed rows, which can straddle a missing hour. See [Chapter 12](12-forecasting-load.html) for correlations over time.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
bike = load("bike_hourly")
print(bike.shape, bike["dteday"].min().date(), bike["dteday"].max().date())
full = pd.date_range("2011-01-01", "2012-12-31 23:00", freq="h")
print("hours in the two years:", len(full), "| rows:", len(bike), "| missing hours:", len(full) - len(bike))
print("lag-1 autocorrelation of hourly temp:", round(bike["temp"].autocorr(), 3), "| of cnt:", round(bike["cnt"].autocorr(), 3))
y = bike.groupby("yr")["cnt"].agg(["sum", "mean"])
print(y.round(1))
print("2012 / 2011 total rentals:", round(y.loc[1, "sum"] / y.loc[0, "sum"], 3))
```

The calendar has 17,544 hours and the file is short by 165. Successive rows have autocorrelation 0.992 for temperature and 0.844 for rentals. Tests that treat every row as independent will miss this dependence.

Plot mean rentals per observed hour by week and year. `dt.isocalendar().week` gives the ISO week number, and `clip(upper=52)` places any week beyond 52 in the final displayed group. `unstack(0)` gives one column for each year.

```python hide
w = bike.assign(week=bike["dteday"].dt.isocalendar().week.clip(upper=52))
w = w.groupby(["yr", "week"])["cnt"].mean().unstack(0)
fig, ax = plt.subplots()
ax.plot(w.index, w[0], color=C.blue, label="2011")
ax.plot(w.index, w[1], color=C.orange, label="2012")
ax.set_xlabel("week of the year"); ax.set_ylabel("mean rentals per hour")
ax.set_title("Same seasons, much higher level: demand grew between the two years")
ax.legend(); plt.show()
```

The seasonal pattern remains visible, but the totals differ. The 2012 total is 1.649 times the 2011 total. A model that learned last year's demand level can miss systematically even if it learned the shape of the year.

## From a notebook to a command

A **pipeline** is an ordered set of steps that takes inputs and produces outputs. In `apps/pipeline.py`, `validate` checks the input, `monitor` compares recent data with a reference, and `run` validates, trains, forecasts, monitors and writes files. The date passed with `--as-of` specifies when you issue the forecast. The target window is the following week starting on that date. This replay scores historical weeks where the hourly inputs and outcomes already exist.

Import the file as a Python module. `sys.path.insert` puts the local `apps` directory first on the module search path for these examples. The printed list is an inventory of public callables, objects such as functions or classes you can invoke by name.

```python
import sys, subprocess, os, json, hashlib, shutil, tempfile
from pathlib import Path
sys.path.insert(0, "apps")
import pipeline as pl
print([n for n in dir(pl) if callable(getattr(pl, n)) and getattr(getattr(pl, n), "__module__", "") == "pipeline" and not n.startswith("_")])
```

Look for `validate`, `train` and `predict` in the inventory. The notebook can call them directly for focused checks, while a scheduled run starts a separate Python process.

A command returns an **exit code**, an integer that tells its caller whether it succeeded. It also has two text streams. **Standard output** carries the command result. **Standard error** carries diagnostic messages. For example, if a job returns code 0, writes a result to standard output, and logs a missing-hour warning to standard error, the caller can accept the result and record the warning.

The helper uses `subprocess.run` to launch the same interpreter as the notebook. `*args` unpacks the command arguments into the list passed to it.

```python
def cli(*args):
    r = subprocess.run([sys.executable, "apps/pipeline.py", *args], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr
```

The helper returns three values and prints nothing on its own. Call `validate` and inspect the exit code and its text result. Code 0 means success. The standalone validator returns 1 if it finds an error. The full run returns 2 if enforcing the contract fails and 3 for a request such as forecasting with too little history.

```python
code, out, err = cli("validate")
print("exit code", code); print(out)
```

Validation succeeds despite a missing-hours warning. Now run a historical Monday and inspect the exit status and log.

```python
code, out, err = cli("run", "--as-of", "2012-06-04")
print("exit code", code)
for line in err.splitlines():
    if "wrote" not in line:
        print(line.split(" ", 2)[2])
```

The log reports the training and forecast row counts. Pass standard output to `json.loads` to turn the machine-readable JSON result into a Python dictionary, then inspect the forecast metrics.

```python
rep = json.loads(out)
print({k: rep[k] for k in ["as_of", "training_rows", "forecast_rows", "mae_next_week", "bias_next_week", "alarms"]})
```

The dictionary includes a humidity alarm and the realised forecast metrics for this historical week. List the dated output directory to see which files were published.

```python
print(sorted(p.name for p in Path("data/output/pipeline/2012-06-04").iterdir()))
```

The dated directory contains a forecast CSV, a saved model and a report JSON. The week’s **mean absolute error** (MAE) is 28.96 rentals per hour, the average size of an hourly miss. The **bias ratio** is 0.965, meaning the week's actual total divided by the forecast total. You will compare these forecast diagnostics with the input alarm below.

Run the project's test suite for the pipeline. `-m pytest` runs the test runner in the same Python interpreter. The notebook prints the final lines of its captured output.

```python
r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_pipeline.py", "-q", "--color=no", "-p", "no:cacheprovider"], capture_output=True, text=True)
print("\n".join(r.stdout.strip().splitlines()[-4:]))
```

The cached run reports 15 passing tests. They check the contract, time split, drift statistics against hand calculations, the saved model, retries and exit codes. One **planted fault** changes all rental counts from forecast time onward and checks that the historical demand feature is unaffected. This tests for a specific kind of leakage.

## Contracts, retries and the forecast clock

### Which inputs should stop a run?

A **data contract** specifies acceptable inputs and how to handle violations, as in [Chapter 13](13-ship-it.html). If casual and registered riders are 2 and 3, total rentals must be $2+3=5$. Humidity recorded as 70 violates a contract expecting 0 to 1, even when the intended value is 0.70. Missing hours can be reported as warnings when the job can still use the available rows.

The notebook first raises the log threshold so the fault demonstration can print its own concise messages. This affects the process used by the notebook.

```python
import logging
logging.getLogger("pipeline").setLevel(logging.CRITICAL)
```

This setup has no printed result. Now copy the table for each planted fault, set one cell with `loc`, and collect the names of error rules returned by `validate`. The final call uses `try` and `except` to show the contract failure from `run`.

```python
rows = []
for name, col, val in [("hour 24", "hr", 24), ("humidity 1.4", "hum", 1.4), ("weather code 7", "weathersit", 7), ("negative count", "cnt", -3)]:
    bad = bike.copy()
    bad.loc[100, col] = val
    rows.append({"planted": name, "caught": [f"{i.rule}" for i in pl.validate(bad) if i.level == "error"]})
print(pd.DataFrame(rows).to_string(index=False))
print([(i.level, i.rule, i.rows) for i in pl.validate(bike)])
bad = bike.copy(); bad.loc[7, "cnt"] = -5
try:
    pl.run("2012-05-07", Path(tempfile.mkdtemp()), df=bad)
except pl.ContractError as e:
    print("run stopped:", e)
```

Each bad cell triggers the intended rule. The negative count also breaks the rider-total identity. The original file has a warning for missing hours. The deliberately invalid call stops at validation, before the job publishes a forecast.

**Quick check.** If a provider starts reporting humidity in percent, why flag it even if the model still returns a number?

::: details Answer
The model interprets the value using the training scale. A forecast numeric enough to write to a file can still be wrong because a column changed meaning.
:::

### What should a retry leave behind?

**Idempotence** means repeating a job on the same inputs leaves the same state without duplicate effects. If a report has forecast rows for hours A and B, rerunning it should leave one row for A and one for B. Appending the same report would leave two of each, so any sum would double.

The pipeline uses the forecast date as the output directory and leaves wall-clock timestamps in logs. It writes to a temporary file and renames it into place, an **atomic replacement** that keeps readers from seeing a partially written file. This operates on individual files. The demonstration runs two sequential jobs in one temporary directory and does not establish safety for concurrent writers or consistent publication of all files together.

Compute a **hash**, a fingerprint of file bytes, for the CSV and JSON files after each run. Separately load the stored model with `joblib`, which saves and loads Python objects, and compare its predictions with a fresh fit on the same history. `np.array_equal` checks equality element by element.

```python
def digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(Path(folder).iterdir()) if p.suffix in (".csv", ".json")}

tmp = Path(tempfile.mkdtemp())
pl.run("2012-05-07", tmp); first = digest(tmp / "2012-05-07")
pl.run("2012-05-07", tmp); second = digest(tmp / "2012-05-07")
print(first); print("identical after the second run:", first == second)
```

The fingerprints agree for both text files. Now reload the saved model and compare predictions directly with a new fit on the same history.

```python
df = pl.add_level(pl.with_time(bike))
history, week, as_of = pl.split_as_of(df, "2012-05-07")
model = pl.train(history)
again, meta = pl.load_model(tmp / "2012-05-07" / "model.joblib")
print(meta)
print("saved model gives the same forecast:", np.array_equal(model.predict(week[pl.FEATURES]), again.predict(week[pl.FEATURES])))
shutil.rmtree(tmp)
```

The CSV and JSON fingerprints match on retry. The reloaded model also produces the same predictions as the in-memory fit on this week. The model check compares predictions, while the retry checks compare fingerprints of the two text artifacts. The saved metadata records the date, training row count and input fingerprint so the forecast has a traceable data version.

### What can the model know on Monday?

The **level feature** is an input giving mean rentals per observed hour over the 28 days before the forecast starts. It lets the model learn demand relative to a recent baseline. In the data, average rentals per hour rose from about 144 to 235. A tree model split into regions of past inputs cannot infer that growth from the calendar and weather alone.

For a hand example, shorten the window to two days. Suppose observed counts at the same hour on Friday, Saturday, Sunday and Monday are 200, 30, 50 and 900. The start of the window is Saturday at midnight and the end is Monday at midnight. The mean of the included counts is $(30+50)/2=40$. Friday is too early, and Monday is at or after the forecast cutoff.

In code, `ts` holds timestamps, `pd.Timedelta(days=days)` represents the window length, and the bounds are `ts >= monday - duration` and `ts < monday`. Join the conditions with `&` for element-by-element AND. Hold the result fixed for all hours of the forecast week.

::: details Going deeper
Write the expected count as $Lr$, where $L$ is the observed recent level and $r$ is a modelled relative rate. A Poisson model for the count then has log mean $\ln L + \ln r$. The first term is an **offset**, a known input to the log mean with a fixed coefficient of one during training. The implementation fits count divided by $L$ with sample weight $L$, which gives the same Poisson objective up to terms independent of the fitted rate. The level itself is estimated from noisy demand and can lag a real shift by up to a month.
:::

**Quick check.** Why change Monday's outcome in a test if the prediction is made before Monday?

::: details Answer
The outcome is already in the historical replay table. Changing it gives the test a way to detect accidental access to it. A Monday forecast should have the same level after that change.
:::

## Drift: what changed, and does it matter?

### Did the input distribution move?

**Drift** is a change in the distribution of observed inputs or outcomes over time. Compare the current data with a **reference window**, the baseline period. `training` uses history before the current window, `previous` uses the immediately preceding window, and `year_ago` shifts the window back 364 days to compare the same weekdays near the same season.

The **population stability index** (PSI) from [Chapter 11](11-credit-risk.html) measures changes in shares across fixed reference bins. Take reference values $1,2,3,4$ and current values $1,3,4,5$. Split both samples at 2.5. The reference shares are $(1/2,1/2)$ and the current shares are $(1/4,3/4)$.

$$\mathrm{PSI}=\sum_i(q_i-p_i)\ln(q_i/p_i).$$

Here $p_i$ is the reference fraction in bin $i$ and $q_i$ is the current fraction in that same bin. The hand example gives $-\frac{1}{4}\ln(1/2)+\frac{1}{4}\ln(3/2)=\frac{1}{4}\ln 3$. The pipeline uses reference deciles, cutoffs at successive tenths of the reference sample, with a small positive floor for the shares to keep logarithms finite. Values below 0.1 or above 0.25 are often read as small or large changes in credit monitoring. These cutoffs are conventions.

The two-sample **Kolmogorov–Smirnov test** measures the largest gap between the two empirical cumulative distribution functions, the fractions of each sample at or below each value. Its p-value uses a reference for samples from the same distribution. The code applies **Benjamini–Hochberg** (BH) across columns, using adjusted p-values `q`. This is the procedure from [Chapter 05](05-goodness-of-fit-2.html) that controls the expected false share among rejections under suitable dependence conditions and valid p-values.

Filter the timestamped table to two June windows. The lower endpoints are included and the upper endpoints are excluded. Compare `psi`, `ks`, `q` and the final `alarm` flag for each column.

```python
jun11 = df[(df["ts"] >= "2011-06-01") & (df["ts"] < "2011-07-01")]
jun12 = df[(df["ts"] >= "2012-06-01") & (df["ts"] < "2012-07-01")]
print(len(jun11), len(jun12))
print(pl.drift_table(jun11, jun12).round(3).to_string(index=False))
```

| June comparison | PSI | KS distance | Adjusted p-value | Alarm |
|---|---:|---:|---:|---|
| Rentals | 0.290 | 0.186 | <0.001 | Yes |
| Temperature | 0.229 | 0.153 | <0.001 | No |
| Humidity | 0.081 | 0.101 | 0.002 | No |

Rentals have the largest shift by PSI, consistent with growth in demand. Humidity clears the adjusted p-value threshold but has a much smaller shift by PSI. The two samples have 720 rows each, and consecutive observations are correlated. The usual KS calibration assumes independent observations within samples. Treat these p-values as screening scores in this replay.

**Quick check.** At BH level 0.05, what happens to sorted p-values $0.02,0.03,0.04$?

::: details Answer
The rank cutoffs are $0.05/3$, $2(0.05)/3$ and $0.05$. The last p-value is below its cutoff, so the step-up rule rejects all three even though the first misses its own cutoff.
:::

### Has the forecast become expensive to use?

Fit two models on the earlier year and freeze their fitted parameters. Predict each week of the later year, once with raw rental counts as the target and once using the recent level as a baseline. A **backtest** replays past predictions to evaluate them on later outcomes. This replay still uses same-hour observed weather, so it measures the comparison under that shared assumption.

Use hourly MAE to measure the typical miss and the bias ratio to measure the size and direction of the total error. For actual counts of 30 and 60 with forecasts of 40 and 40, the MAE is $(10+20)/2=15$ rentals per hour, and the ratio is $(30+60)/(40+40)=1.125$. The ratio reveals underforecasting.

In the loop, slice each forecast week and save its error and both totals. `groupby("model")` then averages weekly MAEs and pools the totals for the bias ratio.

```python
# One forecast per week of 2012 from two models fitted on 2011 only: with and without the level feature.
train11 = df[df["ts"] < "2012-01-01"]
models = {"no level": pl.train(train11, use_level=False), "level": pl.train(train11, use_level=True)}
mondays = pd.date_range("2012-01-02", "2012-12-24", freq="W-MON")
wk = []
for m in mondays:
    w = df[(df["ts"] >= m) & (df["ts"] < m + pd.Timedelta(days=7))]
    for name, mdl in models.items():
        f = pl.predict(mdl, w)
        wk.append({"monday": m, "model": name, "mae": pl.mae(f), "actual": f["actual"].sum(), "forecast": f["forecast"].sum()})
wk = pd.DataFrame(wk)
s = wk.groupby("model").agg(mae=("mae", "mean"), actual=("actual", "sum"), forecast=("forecast", "sum"))
s["bias"] = s["actual"] / s["forecast"]
print(s[["mae", "bias"]].round(2))
```

| Model | Mean weekly MAE (rentals/hour) | Total actual / forecast |
|---|---:|---:|
| Without recent level | 87.91 | 1.55 |
| With recent level | 44.48 | 0.95 |

The baseline brings the total forecast much closer to realised demand in the replay. You can now ask which alarms would have identified the model with the larger errors.

Compare three input rules under each reference choice. Separately, flag a bias ratio outside 0.8–1.2 over the previous four completed weeks. That band is a chosen tolerance for this exercise. It should reflect the operational cost of a miss in a real job.

```python
# Alarm rules, run every Monday from 30 January 2012. Covariate rules compare the last 28 days with a reference window.
mon = mondays[mondays >= "2012-01-30"]
alarms = []
for m in mon:
    hist = df[df["ts"] < m]
    row = {"monday": m}
    for ref_mode in ["training", "previous", "year_ago"]:
        t = pl.monitor(hist, m, ref_mode)
        row[f"any p<0.05 | {ref_mode}"] = bool((t["p"] < 0.05).any())
        row[f"BH q<0.01 | {ref_mode}"] = bool((t["q"] < 0.01).any())
        row[f"PSI>0.25 and q<0.01 | {ref_mode}"] = bool(t["alarm"].any())
    for name in ["no level", "level"]:
        last4 = wk[(wk["model"] == name) & (wk["monday"] >= m - pd.Timedelta(days=28)) & (wk["monday"] < m)]
        b = last4["actual"].sum() / last4["forecast"].sum()
        row[f"bias outside 0.8-1.2 | {name}"] = not (0.8 <= b <= 1.2)
        row[f"bias {name}"] = b
    alarms.append(row)
alarms = pd.DataFrame(alarms).set_index("monday")
print("Mondays where the level model's bias alarm rang:", [str(d.date()) for d in alarms.index[alarms["bias outside 0.8-1.2 | level"]]])
rules = [c for c in alarms.columns if "|" in c]
print(f"{len(alarms)} Mondays")
print(alarms[rules].sum().to_string())
```

| Rule | Training history | Previous window | Same season |
|---|---:|---:|---:|
| Any KS p-value below 0.05 | 48 | 48 | 48 |
| Any BH q-value below 0.01 | 48 | 48 | 48 |
| PSI above 0.25 and q below 0.01 for the same column | 48 | 45 | 43 |

These are counts of flagged Mondays out of 48. Even with season matching, input alarms fire so often that an operator has little guidance on when to act. Input alarms use the same data for both models and therefore cannot distinguish their forecast errors.

Could testing several columns explain the alarm frequency by itself? Under independent null tests with a 5% chance of a flag per test, five columns give $1-0.95^5$ as the chance of at least one flag. Simulate independent normal samples with equal distributions and compare this calculation with the frequencies before and after BH.

```python
from scipy import stats
rng = np.random.default_rng(18)
n_weeks, n_cols, n = 400, 5, 700
pv = np.array([[stats.ks_2samp(rng.normal(size=n), rng.normal(size=n)).pvalue for _ in range(n_cols)] for _ in range(n_weeks)])
q = np.array([pl.benjamini_hochberg(r) for r in pv])
print("no drift at all, 400 simulated Mondays, 5 columns each")
print("  weeks with any p < 0.05 :", np.mean((pv < 0.05).any(axis=1)).round(3), "| theory 1 - 0.95^5 =", round(1 - 0.95**5, 3))
print("  weeks with any BH q < 0.05:", np.mean((q < 0.05).any(axis=1)).round(3))
```

| Independent no-drift simulation | Mondays with at least one flag (%) |
|---|---:|
| Raw, 5% cutoff per column | 21.8 |
| Independent-test calculation | 22.6 |
| BH-adjusted, 5% cutoff | 2.8 |

BH reduces false alarms in this controlled example. The bike data also contain actual changes and correlated observations. Adjusting multiple tests cannot tell you how much a forecast miss costs or restore a reference distribution that ignores time dependence.

Plot the rolling ratios and put the bias-rule counts beside the season-matched input-rule counts. Look at which rules distinguish the two models.

```python hide
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axs[0]
ax.axhspan(0.8, 1.2, color=C.grid, zorder=0)
ax.plot(alarms.index, alarms["bias no level"], color=C.orange, label="trend-blind model")
ax.plot(alarms.index, alarms["bias level"], color=C.blue, label="model with level feature")
ax.axhline(1, color=C.muted, lw=1)
ax.set_ylabel("actual / forecast, last 4 weeks"); ax.set_xlabel("Monday in 2012")
ax.set_title("Bias tells you the model is hurt"); ax.legend(); ax.tick_params(axis="x", rotation=30)
ax = axs[1]
pick = ["any p<0.05 | year_ago", "BH q<0.01 | year_ago", "PSI>0.25 and q<0.01 | year_ago", "bias outside 0.8-1.2 | no level", "bias outside 0.8-1.2 | level"]
lab = ["any KS p<0.05", "KS with BH, q<0.01", "PSI>0.25 and q<0.01", "bias alarm, trend-blind", "bias alarm, level model"]
ax.barh(lab[::-1], alarms[pick].sum().to_numpy()[::-1], color=[C.blue, C.blue, C.blue, C.orange, C.orange][::-1])
ax.set_xlabel(f"Mondays with an alarm (of {len(alarms)})"); ax.set_title("Input alarms ring every week; bias alarm separates")
plt.show()
```

The bias rule flags all 48 Mondays for the model without the level and four for the level model. The latter underforecasts on 30 January and on 6 and 13 February, and overforecasts on 26 November. These are dates to investigate. The replay does not identify the causes.

| Signal | Route |
|---|---|
| Humidity shift, with forecast performance within the operating tolerance | Record it in the weekly monitoring report and check units and source |
| Sustained demand outside the bias band | Notify the person responsible for forecast performance and investigate the weeks involved |

For 4 June, the pipeline reports a humidity alarm alongside the week's 0.965 bias ratio. Use the input report to diagnose possible changes. Use sustained realised error to decide when someone needs to act.

**Quick check.** Both models run on the same features and only one consistently underforecasts. Which monitor can tell them apart?

::: details Answer
The performance monitor uses each model's actual errors and can distinguish them. The input monitor sees the same input distributions in both cases.
:::

## Scheduling, serving and Spark

A weekly forecast file needs a scheduler, a service that launches the command at a designated time. A separate service can be useful if another system needs to request a forecast for a single hour. In either case, the examples here replay a historical table. To generate a genuine future week, supply its calendar and available weather forecasts separately from historical outcomes, and compute the level from history. A date with no matching future rows in the source table cannot output a full week.

::: details Going deeper
These deployment sketches are shown without execution. **Cron** is a scheduler that reads minute, hour, day of month, month and day of week in that order. The example launches on Mondays at 06:00 in the host's time zone. Read `>>` as appending to the log and `2>&1` as sending standard error to the same destination as standard output.

```bash
# crontab -e   (minute hour day-of-month month day-of-week) : every Monday at 06:00
0 6 * * 1  cd /srv/course && /usr/local/bin/uv run python apps/pipeline.py run --as-of $(date -d "today" +\%F) >> logs/pipeline.log 2>&1
```

The log receives messages and command output together. For automation that reads JSON directly, keep the two streams separate as in the earlier process example.

This is a scheduling template for a replay. Running it with today’s date against the historical file cannot supply next week’s inputs. For live use, require issued weather forecasts covering every target hour and reject missing hours before publication.

Retries here run one at a time. Concurrent writers can share a temporary name or leave files from different runs together. Use a separate directory per run and switch one pointer to the validated set.

GitHub Actions is a hosted job runner. The YAML example requests a scheduled or manual run, checks out the project, installs the environment, runs the tests and saves the forecast files as downloadable artifacts. It is shown without running on a GitHub host.

```yaml
# .github/workflows/monday.yml -- not run here: needs a GitHub repository and its secrets
name: monday-forecast
on:
  schedule: [{cron: "0 6 * * 1"}]
  workflow_dispatch: {}
jobs:
  run:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uv sync
      - run: uv run pytest tests/test_pipeline.py -q
      - run: uv run python apps/pipeline.py run --as-of $(date +%F)
      - uses: actions/upload-artifact@v4
        with: {name: forecast, path: data/output/pipeline}
```

The tests run before the forecast command, so a failing test can stop publication. Check the scheduler's time zone and the meaning of `date` on the runner before relying on the date argument.

An **API** is an interface another program can call. This FastAPI sketch takes one hour of inputs over HTTP, including a positive recent level. It validates each field before predicting and returns rentals and the model date. The example is shown without execution because FastAPI is absent from the course environment.

```python norun
# apps/serve.py -- NOT RUN: FastAPI is not installed in this course environment.
from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd, pipeline as pl

app = FastAPI()
model, meta = pl.load_model("data/output/pipeline/2012-06-04/model.joblib")   # loaded once, at start

class Hour(BaseModel):
    hr: int = Field(ge=0, le=23); weekday: int = Field(ge=0, le=6); workingday: int = Field(ge=0, le=1)
    holiday: int = Field(ge=0, le=1); weathersit: int = Field(ge=1, le=4)
    temp: float = Field(ge=0, le=1); atemp: float = Field(ge=0, le=1); hum: float = Field(ge=0, le=1)
    windspeed: float = Field(ge=0, le=1); level: float = Field(gt=0)

@app.post("/forecast")
def forecast(h: Hour):
    x = pd.DataFrame([h.model_dump()])
    return {"rentals": float(model.predict(x[pl.FEATURES])[0] * h.level), "trained_as_of": meta["as_of"]}
```

The app loads one saved model at startup. This sketch assumes a model trained with the level feature, so the relative rate is multiplied by the supplied level to recover rentals per hour. The caller has to supply information available at forecast time.

A **container** packages a program and its runtime environment so it can start with the same dependencies on another host. In the Docker sketch, `COPY` moves files into the image and `CMD` starts the forecast service. The example is shown without execution because Docker is unavailable here.

```dockerfile
# Dockerfile -- NOT RUN: Docker is not available in this environment.
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn scikit-learn pandas pyarrow joblib scipy
COPY apps/ apps/
COPY coursekit/ coursekit/
COPY data/output/pipeline/2012-06-04/model.joblib model.joblib
CMD ["uvicorn", "apps.serve:app", "--host", "0.0.0.0", "--port", "8000"]
```

The container copies the model to `/app/model.joblib`, while the service opens `data/output/pipeline/2012-06-04/model.joblib`. Make those locations agree before deployment, and make the `pipeline` module importable inside the image. Both sketches assume a model already exists from a fitted historical run.
:::

### When would you move an aggregation to Spark?

The bike file has 17,379 rows, so a local engine is adequate. **Spark** can distribute work across machines for larger data. Databricks is a managed environment where teams often use Spark with notebooks and a scheduler.

First run the monthly summary in DuckDB, then compute it again in pandas. Use the year and month as group keys. Sum counts for total rentals and average them for rentals per observed hour. The comparison checks equality of totals and uses `allclose` to allow small floating-point differences in means.

```python
q_monthly = """
SELECT yr, mnth, SUM(cnt) AS rentals, ROUND(AVG(cnt), 1) AS per_hour
FROM bike_hourly GROUP BY yr, mnth ORDER BY yr, mnth
"""
duck = sql(q_monthly)
pand = bike.groupby(["yr", "mnth"])["cnt"].agg(rentals="sum", per_hour="mean").round({"per_hour": 1}).reset_index()
print(duck.head(3).to_string(index=False))
print("DuckDB equals pandas:", bool((duck["rentals"].to_numpy() == pand["rentals"].to_numpy()).all() and np.allclose(duck["per_hour"], pand["per_hour"])))
```

The printed result confirms that the two local summaries agree. The same grouping, aggregation and ordering operations apply in Spark.

::: details Going deeper
The PySpark sketch opens a Parquet table, a column-oriented data file, and shows the first three sorted groups of the same result. The example is shown without execution because PySpark and Java are absent.

```python norun
# NOT RUN: PySpark is not installed here. The same query on a Spark cluster, for example in a Databricks notebook.
from pyspark.sql import SparkSession, functions as F
spark = SparkSession.builder.getOrCreate()
bike = spark.read.parquet("/mnt/data/bike_hourly.parquet")
(bike.groupBy("yr", "mnth")
     .agg(F.sum("cnt").alias("rentals"), F.round(F.avg("cnt"), 1).alias("per_hour"))
     .orderBy("yr", "mnth")
     .show(3))
```

A cluster changes where the data live and how computation is divided. For this table the calculation and the checks on its meaning stay the same.
:::

## Where a language model helps, and how to know

### How precisely have you measured accuracy?

A language model can route a free-text support request, extract a date from an email or draft a reply for human review. A field already available in a table can be queried directly. To evaluate text classification, draw a sample from actual traffic, have people label the correct categories, and set those items aside before tuning. **Accuracy** is the fraction of labels the classifier gets right.

If a classifier gets 3 of 4 items right, its observed accuracy is 0.75. That estimate could move substantially with a different sample. The **Wilson interval** introduced in [Chapter 07](07-magic-signal-background.html) finds success probabilities compatible with the count under a binomial score test. It is useful when the sample is small or accuracy is near an endpoint.

Let $k$ count correct labels, $n$ count labelled items and $p=k/n$ be observed accuracy. Let $z$ be the standard normal cutoff for the chosen confidence, about 1.96 for a central 95% interval. Define $d=1+z^2/n$. The interval is $c-h$ to $c+h$, with
$$c=\frac{p+z^2/(2n)}{d},\qquad
h=\frac{z\sqrt{p(1-p)/n+z^2/(4n^2)}}{d}.$$
For the hand example, put $p=3/4$ and $n=4$ into the two expressions. This gives about $[0.30,0.95]$. The width represents uncertainty from observing only four independent items.

Evaluate the same observed accuracy over increasingly large sample sizes. `round(0.86 * n)` turns the fraction back into a success count.

```python
def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return centre - half, centre + half

for n in [50, 100, 200, 500, 1000]:
    lo, hi = wilson(round(0.86 * n), n)
    print(f"n = {n:5d}: 86% correct, interval {lo:.3f} to {hi:.3f}, width {hi - lo:.3f}")
```

| Items | Wilson interval at 86% observed accuracy |
|---:|---:|
| 50 | 0.738–0.930 |
| 100 | 0.779–0.915 |
| 200 | 0.805–0.901 |
| 500 | 0.827–0.888 |
| 1000 | 0.837–0.880 |

For this example, start planning at around 200 randomly selected items. The smallest accuracy difference worth acting on should guide the eventual sample size. When tickets are duplicated or clustered by customer, account for that dependence in the evaluation.

### Did one classifier improve on the other?

Score both on the same items. For five items, suppose A alone is correct twice, B alone is correct once, and they agree in correctness twice. Only the three unequal pairs tell you which model did better. An **exact paired test** compares the count of A's wins with a binomial distribution conditional on the number of unequal pairs. Under equal chances of winning an unequal pair and independent items, that distribution has success probability 0.5.

Use `binomtest` on the illustrative number of A-only wins and total unequal pairs. The Wilson calls still summarize each overall accuracy. This block uses invented counts to show the arithmetic. No language model was run.

```python
# Two prompts judged on the SAME 200 labelled items. These counts are invented to show the arithmetic: no model was run.
only_a, only_b = 18, 7        # items where only prompt A / only prompt B is right
print("exact paired test, p =", round(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue, 4))
print("A correct 172/200:", np.round(wilson(172, 200), 3), "| B correct 161/200:", np.round(wilson(161, 200), 3))
```

| Quantity | Prompt A | Prompt B |
|---|---:|---:|
| Correct out of 200 items | 172 | 161 |
| Wilson interval | 0.805–0.901 | 0.745–0.854 |
| Correct when the other is wrong | 18 | 7 |

The paired p-value is 0.0433. It comes from the unequal pairs even though the individual intervals overlap. Repeat on fresh items before acting on a borderline result, and check whether the improvement justifies the per-ticket cost and response time. After deployment, periodically label and score a fresh sample to see whether accuracy has changed.

**Quick check.** Which cases contribute to the paired test if both prompts give different labels but both labels are wrong?

::: details Answer
Neither prompt wins that item. The paired test counts cases where exactly one prompt is correct.
:::

### Before you practise

| If you need to | Use |
|---|---|
| Know whether the job succeeded | Exit code, with JSON for results and logs for diagnostics |
| Prevent bad inputs and test a retry | Contract checks, a date-keyed directory and comparison of outputs |
| Keep future outcomes out of a feature | An inclusive start and exclusive forecast cutoff |
| Decide who should respond | Input drift for investigation, sustained forecast error for action |
| Compare classifiers on the same cases | Wilson intervals for each accuracy and a paired test for the difference |

## Exercises

Use the worked examples above to predict the result on a small input before reading the checks. Each check exercises one piece of the pipeline.

**18.1.** Write `psi(ref, cur, bins=10)`: cut the reference at its deciles (`np.quantile`), open the two outer edges to minus and plus infinity, compute the fractions of each sample per bin, clip them below at `1e-4`, and return $\sum (q_i - p_i)\ln(q_i/p_i)$.

```python exercise=18.1
def psi(ref, cur, bins=10):
    """Population stability index of cur against ref, with bins from the deciles of ref."""
    raise NotImplementedError
```

```python check=18.1
rng = np.random.default_rng(1)
a = rng.normal(size=100_000)
assert abs(psi(a, a)) < 1e-9, "psi of a sample against itself must be 0"
assert psi(a, rng.normal(size=100_000)) < 0.01, "two samples of the same distribution should give a tiny PSI"
shift = psi(a, rng.normal(1.0, 1.0, size=100_000))
assert 0.8 < shift < 1.05, f"a shift of one standard deviation should give about 0.9, got {shift:.3f}"
half = psi(a, rng.normal(0.5, 1.0, size=100_000))
assert 0.18 < half < 0.30, f"a shift of 0.5 should give about 0.24, got {half:.3f}"
assert psi(a, a + 3) > psi(a, a + 1), "a bigger shift must give a bigger PSI"
print("18.1 correct")
```

```python solution=18.1
def psi(ref, cur, bins=10):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(ref, edges)[0] / len(ref), 1e-4, None)
    q = np.clip(np.histogram(cur, edges)[0] / len(cur), 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))
```

**18.2.** Write `bad_rows(df)`, a boolean Series with `True` for every row that breaks the contract: `hr` outside 0 to 23, `hum` outside 0 to 1, or `cnt` different from `casual + registered`. Null values count as bad too.

```python exercise=18.2
def bad_rows(df):
    """True for rows that violate the contract."""
    raise NotImplementedError
```

```python check=18.2
good = pd.DataFrame({"hr": [0, 12, 23], "hum": [0.0, 0.5, 1.0], "casual": [1, 2, 3], "registered": [4, 5, 6], "cnt": [5, 7, 9]})
assert not bad_rows(good).any(), "valid rows must not be flagged (the limits themselves are valid)"
t = good.copy(); t.loc[1, "hr"] = 24
u = good.copy(); u.loc[0, "hum"] = 1.01
v = good.copy(); v.loc[2, "cnt"] = 10
w = good.copy(); w.loc[1, "hum"] = np.nan
for frame, row in [(t, 1), (u, 0), (v, 2), (w, 1)]:
    flags = np.asarray(bad_rows(frame), bool)
    assert flags.sum() == 1 and flags[row], f"expected exactly row {row} flagged, got {flags}"
assert len(bad_rows(good)) == 3
print("18.2 correct")
```

```python solution=18.2
def bad_rows(df):
    return (~df["hr"].between(0, 23) | ~df["hum"].between(0, 1)
            | (df["cnt"] != df["casual"] + df["registered"]) | df[["hr", "hum", "cnt", "casual", "registered"]].isna().any(axis=1))
```

**18.3.** Write `level_before(df, monday, days=28)`: the mean of `cnt` over the rows of `df` whose `ts` is at or after `monday - pd.Timedelta(days=days)` and strictly before `monday`. Include the first hour of the window and exclude any hour at or after the forecast cutoff.

```python exercise=18.3
def level_before(df, monday, days=28):
    """Mean cnt in [monday - days, monday)."""
    raise NotImplementedError
```

```python check=18.3
ts = pd.date_range("2012-01-01", periods=24 * 60, freq="h")
d = pd.DataFrame({"ts": ts, "cnt": np.arange(len(ts), dtype=float)})
m = pd.Timestamp("2012-02-13")
expected = d.loc[(d["ts"] >= m - pd.Timedelta(days=28)) & (d["ts"] < m), "cnt"].mean()
assert abs(level_before(d, m) - expected) < 1e-9, "wrong window"
d2 = d.copy(); d2.loc[d2["ts"] >= m, "cnt"] = 1e9
assert abs(level_before(d2, m) - expected) < 1e-9, "the future leaked into the level"
d3 = d.copy(); d3.loc[d3["ts"] == m - pd.Timedelta(days=28), "cnt"] += 1000
assert level_before(d3, m) > expected, "the first hour of the window must be included"
assert abs(level_before(d, m, days=7) - d.loc[(d["ts"] >= m - pd.Timedelta(days=7)) & (d["ts"] < m), "cnt"].mean()) < 1e-9
print("18.3 correct")
```

```python solution=18.3
def level_before(df, monday, days=28):
    monday = pd.Timestamp(monday)
    window = (df["ts"] >= monday - pd.Timedelta(days=days)) & (df["ts"] < monday)
    return float(df.loc[window, "cnt"].mean())
```

**18.4.** Write `bh_reject(p, alpha=0.05)`, the Benjamini-Hochberg procedure by hand. Sort the p-values, find the largest $k$ with $p_{(k)} \le \alpha k/m$, and reject the $k$ smallest. Return a boolean array in the original order. Note that earlier p-values may fail their own threshold and still be rejected.

```python exercise=18.4
def bh_reject(p, alpha=0.05):
    """Boolean array: True where the Benjamini-Hochberg procedure rejects."""
    raise NotImplementedError
```

```python check=18.4
p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
r = np.asarray(bh_reject(p), bool)
assert r.tolist() == [True, True] + [False] * 8, f"textbook example should reject two, got {r}"
r = np.asarray(bh_reject([0.04, 0.02, 0.03]), bool)
assert r.all(), "step-up: p=0.02 fails its own threshold 0.0167 but 0.04 <= 0.05, so all three are rejected"
r = np.asarray(bh_reject([0.9, 0.8, 0.7]), bool)
assert not r.any(), "nothing should be rejected"
rng = np.random.default_rng(0)
x = rng.uniform(size=200)
assert np.asarray(bh_reject(x, 0.1), bool).sum() >= np.asarray(bh_reject(x, 0.01), bool).sum()
print("18.4 correct")
```

```python solution=18.4
def bh_reject(p, alpha=0.05):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    ok = p[order] <= alpha * np.arange(1, m + 1) / m
    out = np.zeros(m, bool)
    if ok.any():
        k = np.max(np.nonzero(ok)[0])
        out[order[: k + 1]] = True
    return out
```

**18.5.** Write `wilson_interval(k, n, conf=0.95)` with the Wilson formula, using `scipy.stats.norm.ppf` for the critical value. It must work for $k = 0$ and $k = n$.

```python exercise=18.5
def wilson_interval(k, n, conf=0.95):
    """Wilson score interval (low, high) for k successes in n trials."""
    raise NotImplementedError
```

```python check=18.5
lo, hi = wilson_interval(172, 200)
assert abs(lo - 0.805) < 0.002 and abs(hi - 0.901) < 0.002, f"172/200 should give about (0.805, 0.901), got ({lo:.3f}, {hi:.3f})"
lo0, hi0 = wilson_interval(0, 50)
assert lo0 == 0 or abs(lo0) < 1e-12, "with no successes the lower end is 0"
assert 0.05 < hi0 < 0.10, f"0/50: the upper end should be about 0.071, got {hi0:.3f}"
lo1, hi1 = wilson_interval(50, 50)
assert abs(hi1 - 1) < 1e-12 and 0.9 < lo1 < 0.95
l99, h99 = wilson_interval(172, 200, conf=0.99)
assert l99 < lo and h99 > hi, "a 99% interval must be wider than a 95% one"
print("18.5 correct")
```

```python solution=18.5
def wilson_interval(k, n, conf=0.95):
    from scipy import stats
    z = stats.norm.ppf(0.5 + conf / 2)
    p = k / n
    d = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / d
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return max(0.0, centre - half), min(1.0, centre + half)
```

## What a company would ask

**“Can you run our notebook every night and tell us if it breaks?”** Deliver a command with exit codes, a contract that identifies failed rules, a scheduled job with failure notifications and tests for bad data and future leakage. Include a short runbook, the instructions for the person responding to an alarm. Document which changes in a column's meaning could still satisfy the checks.

**“Our model used to be accurate. Is it drift?”** Compare recent forecasts with actuals by week. Give the bias ratio, the uncertainty of the error estimate and the cost of waiting. Check changes in level, mix and field definitions before deciding whether a feature change or a retrain addresses the problem.

**“Should we classify support tickets with a language model?”** Have the ticket team label a random sample of 200 or more items, and evaluate both systems on the same items. Compare against the current baseline, such as keywords or a linear model using TF-IDF, which weights terms by frequency in a document and discounts terms common across documents. Report accuracy, intervals, the paired comparison, cost per ticket and response time. Agree on the smallest improvement worth the cost, and send uncertain cases to a person.

## Interview

**How do you make a data job idempotent?**

::: details Answer
Use a key derived from the input, such as the forecast date. Keep execution timestamps in logs and write temporary files before replacing each published file. For database outputs, insert a new key or update the existing record under the same key. Test a retry on identical input and check for duplicate effects.
:::

**Your drift monitor rings every week. What do you do?**

::: details Answer
Decide what harm merits action and monitor that outcome. Use input shifts in the diagnostic report, compare seasonally aligned windows, account for autocorrelation and check how many columns are tested. Review the frequency and consequences of alarms with the person who responds to them.
:::

**Two classifiers have overlapping accuracy intervals on the same labelled items. What evidence would let you compare them?**

::: details Answer
Count the items where only one classifier is right and test the split of those wins. The individual intervals measure uncertainty about each accuracy. They omit the pairwise agreement structure, which affects uncertainty about their difference. For independent samples of 200 items per model, illustrative scores of 86% and 80% give a difference of 6 percentage points and a standard error of about 3.7 points, from the square root of the sum of the two estimated binomial variances of the proportions. With paired items, the standard error depends on the pairwise results.
:::

## Take it further

Add an experiment that retrains only after two consecutive Monday bias alarms. Log each trigger, compare total forecast error over 2012 with always retraining and never retraining, and state an assumed cost per retrain.

- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), deployment and monitoring chapters.
- D. Sculley and others, “Hidden Technical Debt in Machine Learning Systems”, NeurIPS 2015.
- Joao Gama and others, “A survey on concept drift adaptation”, *ACM Computing Surveys* 46(4), 2014.
