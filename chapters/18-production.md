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

A bike-share operator has a notebook that forecasts hourly rentals. Every Monday an analyst opens it, changes a date, runs the cells and e-mails a CSV to the person who plans how many bikes go to which dock. Last month the analyst was on holiday and nobody sent the file. The month before, humidity arrived in percent and the forecast was nonsense for a week.

You are asked to make Monday boring. The job must run without a person, refuse bad data loudly, give the same answer when run twice, and say when the world has moved away from what the model learned. Most teams fail at the last part by having five alarms that ring every week. You will end with a tested command-line program and a view on which alarm deserves a phone call.

## The data

One row is one hour of the Capital Bikeshare system in Washington D.C., with calendar fields, weather and the number of rentals, over 2011 and 2012. It comes from the UCI repository. Some hours are missing. Weather is the measurement at the same hour, so using it assumes a perfect weather forecast: a leak that this chapter keeps and names. The surprise is the one a production system must survive: the business grew by about two thirds.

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

The file has 165 missing hours out of 17,544. Rentals in 2012 are 1.65 times those of 2011 and the shape of the year is the same: the whole curve moved up. Note the autocorrelations, 0.992 for temperature and 0.844 for rentals. Consecutive hours are nearly copies, so 700 rows in a month carry far fewer than 700 independent observations. That matters when we test.

## From a notebook to a command

A pipeline is a set of functions with one job each, one file that calls them in order, and a way to run that file without opening anything. This one is `apps/pipeline.py`. It reads the data, checks a contract, trains a model, forecasts the 168 hours from a given Monday, compares recent weeks with a reference, and writes three files. Its commands are `validate`, `monitor`, and `run`, which does everything. Here are its functions, then the real program, run as a separate process the way cron will.

```python
import sys, subprocess, os, json, hashlib, shutil, tempfile
from pathlib import Path
sys.path.insert(0, "apps")
import pipeline as pl
print([n for n in dir(pl) if callable(getattr(pl, n)) and getattr(getattr(pl, n), "__module__", "") == "pipeline" and not n.startswith("_")])
```

```python
def cli(*args):
    r = subprocess.run([sys.executable, "apps/pipeline.py", *args], capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr

code, out, err = cli("validate")
print("exit code", code); print(out)
code, out, err = cli("run", "--as-of", "2012-06-04")
print("exit code", code)
for line in err.splitlines():
    if "wrote" not in line:
        print(line.split(" ", 2)[2])
rep = json.loads(out)
print({k: rep[k] for k in ["as_of", "training_rows", "forecast_rows", "mae_next_week", "bias_next_week", "alarms"]})
print(sorted(p.name for p in Path("data/output/pipeline/2012-06-04").iterdir()))
```

The log goes to standard error, the result to standard output, and the exit code is 0. Schedulers read the exit code: 2 means the data contract failed, 3 a bad argument such as too little history. For the week of 4 June 2012 the forecast was off by 29 rentals per hour on average and total demand came in at 96.5% of it. The drift check raised one alarm, on humidity. Hold that thought. Outputs go to `data/output/pipeline/<Monday>/`, which git ignores. Now the tests in `tests/test_pipeline.py`, run for real.

```python
r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_pipeline.py", "-q", "--color=no", "-p", "no:cacheprovider"], capture_output=True, text=True)
print("\n".join(r.stdout.strip().splitlines()[-4:]))
```

Fifteen tests pass. They cover the contract, the split, PSI and Benjamini-Hochberg against hand computations, the saved model, idempotence and the exit codes. One is worth copying into every forecasting project: it overwrites all rows from the Monday onwards with absurd values and checks that the `level` feature of that week does not move. It is a six-line leak detector.

## Contracts, idempotence and a model you can reload

A data contract is a list of statements that must be true of the input, checked first. Errors stop the run; warnings are logged and put in the report. The point is to fail at 06:01 on Monday with a clear message, not on Friday with a strange forecast. In the notebook we silence the logger to keep the output short.

```python
import logging
logging.getLogger("pipeline").setLevel(logging.CRITICAL)
```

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

The real file passes with one warning, the missing hours. Each planted fault is caught by name; the negative count trips two rules because it also breaks the sum of casual and registered riders. A run on broken data raises before it writes anything. Missing hours are a warning because you can forecast with holes; a humidity of 1.4 is an error because a unit probably changed and everything downstream is suspect.

Idempotence means running the same command twice leaves the same state. Without it a retry after a crash can double-count and you cannot compare runs. Three habits give it here: the output folder is named by the Monday, not the clock; files are written under a temporary name and renamed, so a crash leaves no half file; and the output has no timestamp, since time goes only to the log. The model is saved with `joblib` and loaded back inside the same run, so what is forecast is what was saved.

```python
def digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12] for p in sorted(Path(folder).iterdir()) if p.suffix in (".csv", ".json")}

tmp = Path(tempfile.mkdtemp())
pl.run("2012-05-07", tmp); first = digest(tmp / "2012-05-07")
pl.run("2012-05-07", tmp); second = digest(tmp / "2012-05-07")
print(first); print("identical after the second run:", first == second)

df = pl.add_level(pl.with_time(bike))
history, week, as_of = pl.split_as_of(df, "2012-05-07")
model = pl.train(history)
again, meta = pl.load_model(tmp / "2012-05-07" / "model.joblib")
print(meta)
print("saved model gives the same forecast:", np.array_equal(model.predict(week[pl.FEATURES]), again.predict(week[pl.FEATURES])))
shutil.rmtree(tmp)
```

The two runs give byte-identical forecast and report, and the reloaded model forecasts exactly like the one in memory. The saved metadata records the training rows and a hash of the input, so you can tell later which data a forecast came from.

::: note The level feature, and why it exists
A first version had only calendar and weather features. In 2012 it was wrong by half, for a reason physics students know: a tree model is a lookup table, and a lookup table cannot extrapolate. It had learned from a year in which the average hour had 144 rentals and was now asked about hours that average 235. The fix is to model demand relative to what it was recently: the target is rentals divided by the mean of the previous 28 days, weighted by that mean, which is a Poisson model with the log of the level as an offset. Like an offset in a fit, it carries the part you know so that the model learns only the rest. The analogy breaks in one place: here the level is estimated, noisy, and lags a real change by up to a month.
:::

## Drift: what changed, and does it matter

Drift means the data now differ from the data the model learned from. Two numbers are standard. The population stability index (PSI) bins the reference into deciles and sums $(q_i - p_i)\ln(q_i/p_i)$, where $p_i$ and $q_i$ are the reference and current fractions in bin $i$. Credit teams read below 0.1 as stable and above 0.25 as a big shift: convention, not a test. The two-sample Kolmogorov-Smirnov test gives a p-value for "same distribution", as in chapter 5. Over several columns you correct the p-values with Benjamini-Hochberg. First, June 2011 against June 2012.

```python
jun11 = df[(df["ts"] >= "2011-06-01") & (df["ts"] < "2011-07-01")]
jun12 = df[(df["ts"] >= "2012-06-01") & (df["ts"] < "2012-07-01")]
print(len(jun11), len(jun12))
print(pl.drift_table(jun11, jun12).round(3).to_string(index=False))
```

Rentals drifted most (PSI 0.29, KS 0.19): the growth from the first figure. Temperature follows with PSI 0.23, under the 0.25 line. For humidity the KS test rejects (q = 0.002) while PSI is only 0.08. Both months have 720 rows, but they are autocorrelated hours, so the effective sample is much smaller and the p-values are too small. Read them as a ranking of suspicion.

What should ring a bell? Fit two models on 2011 alone, one without the level feature and one with it, freeze them, and forecast every week of 2012.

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

Without the level feature the mean absolute error is 87.9 rentals per hour and demand came in 1.55 times the forecast. With it, the error is 44.5 and the bias 0.95. Same data, same algorithm. The trend-blind model is badly broken, and a monitor ought to say so. Which alarm does?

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

Take the input rules first. Against all earlier data, all three ring on 48 of 48 Mondays. With a reference from one year earlier, the PSI-and-q rule rings on 43 and the other two on 48. Weather differs from year to year, demand grew, and with hundreds of correlated rows every difference is significant. An alarm that rings every week is no alarm: people mute it, and the one real signal goes with it.

The bias rule asks whether total rentals over the last four weeks were within 20% of the forecast, a statement about the cost of being wrong. For the trend-blind model it rings on 48 of 48 Mondays, and it should. For the level model it rings on 4. The input rules ring identically for both models because they never look at the model. Is multiple testing the problem? Simulate no drift at all.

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

With five columns and no drift, 21.8% of weeks show an alarm at the 5% level, near the theoretical 22.6%. Benjamini-Hochberg brings it to 2.8%. So correcting is necessary but not enough: in the real data the alarms come from real differences, mostly harmless ones. A p-value says that a difference exists, never whether it matters. Here "matters" has a definition (forecast bias above 20%), so use it.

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

The left panel is what you page someone for: the trend-blind model sits at 1.4 to 1.8 all year, the level model wanders inside the band and leaves it on only four Mondays: 30 January, 6 and 13 February (demand more than 20% above forecast in the first winter weeks) and 26 November (below 0.8). I did not investigate those weeks further; in practice you would. The right panel is the whole argument: statistical alarms on the inputs are cheap and tell you the world changed, an alarm on the error is the one that tells you to act. Keep both, but route them differently: covariate drift into a weekly report that nobody has to read, the bias alarm into the channel that someone does.

::: note One more trap
The pipeline's own `run` raised an alarm on humidity for 4 June 2012, as we saw. The week it then forecast was fine: error 29 rentals per hour and bias 0.965. Whether a humidity shift of that size matters is exactly what an input alarm cannot tell you. If you were woken for it, you would stop reading the alarms by July.
:::

## Scheduling, serving and Spark

The blocks in this section are shown, not run: they need a server, a Git host or a container engine that this environment lacks. Scheduling is one line. In cron the fields are minute, hour, day of month, month, day of week, so `0 6 * * 1` is Monday 06:00:

```bash
# crontab -e   (minute hour day-of-month month day-of-week) : every Monday at 06:00
0 6 * * 1  cd /srv/course && /usr/local/bin/uv run python apps/pipeline.py run --as-of $(date -d "today" +\%F) >> logs/pipeline.log 2>&1
```

GitHub Actions does the same in someone else's machine, and gives you logs and e-mail on failure. The file below was not run here:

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

A forecast file once a week needs no server. If another system must ask for a forecast of one hour at a time, you put the model behind an API. This FastAPI sketch was not run: FastAPI is not installed here. Note the validation on the inputs, which is the data contract again, now applied to every request.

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

A container makes "works on my machine" into "works on the same Linux as production". Not run: Docker is not available here.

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

Spark is for data that does not fit in one machine. Bike data is 17,379 rows, which DuckDB aggregates in milliseconds on a laptop, so Spark would be silly here; you meet it because employers use it (often as Databricks, a managed Spark with notebooks and a scheduler). The query is the same idea in both. First DuckDB, run, checked against pandas.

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

The DuckDB and pandas answers agree. The PySpark version below was not run, since PySpark and a Java runtime are not installed. The code differs in syntax, not in thought: group, aggregate, order. What changes is where the data lives and how long the job takes.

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

## Where a language model helps, and how to know

A language model is good at turning messy text into a label or a short summary: routing a message, extracting a date from an e-mail, drafting a reply for a person to edit. It is a poor choice when a column and a SQL query would do, and it must not be the only judge of its own output. The discipline is the one you have: a labelled set, a metric, an interval. For a proportion of $k$ right out of $n$, use the Wilson interval, which behaves better near 0 and 1 than $\hat p \pm 1.96\sqrt{\hat p(1-\hat p)/n}$.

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

At 86% correct, 50 items give 0.74 to 0.93; 200 give 0.81 to 0.90, about 10 points wide; 1000 give 4 points. "86% accurate" on 50 examples says almost nothing. Label at least 200 items drawn at random from real traffic, and freeze that set before you tune the prompt. Comparing two prompts has a trap: the intervals can overlap and the prompts still differ, because both are judged on the same items. Test only the items where they disagree.

```python
# Two prompts judged on the SAME 200 labelled items. These counts are invented to show the arithmetic: no model was run.
only_a, only_b = 18, 7        # items where only prompt A / only prompt B is right
print("exact paired test, p =", round(stats.binomtest(only_a, only_a + only_b, 0.5).pvalue, 4))
print("A correct 172/200:", np.round(wilson(172, 200), 3), "| B correct 161/200:", np.round(wilson(161, 200), 3))
```

These counts are invented to show the arithmetic: no model was run. A is right on 172 of 200 and B on 161, with overlapping intervals. Of the 25 items where they disagree, A wins 18 and B wins 7, and an exact binomial test gives p = 0.043. With a p-value this close to 0.05, repeat on fresh items before acting. Drift applies here too: re-score a small fresh sample every month and plot the interval.

## Exercises

Five short functions, each a piece of this pipeline. The checks accept any correct implementation.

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

**18.3.** Write `level_before(df, monday, days=28)`: the mean of `cnt` over the rows of `df` whose `ts` is at least `days` days before `monday` and strictly before `monday`. Rows at or after the Monday must never count.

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

**"Can you make our forecasting notebook run every night and tell us if it breaks?"** A good answer delivers a repository with the functions, a command with exit codes, a data contract that stops the job and names the rule, tests including one planted leak, a scheduled run with failure e-mail, and a one-page runbook: what the alarms mean, who gets which one, what to do. Say what it will not catch: a silent change in the meaning of a column that still passes the checks.

**"Our model accuracy was fine last year and now the business is unhappy. Is it drift?"** Do not start with PSI. Start with the error: compare recent forecasts with what happened, by week, with a bias and an interval. Then look for what changed: level, mix, a new product, a changed definition. Report the cost of waiting in their units. A good answer also proposes the cheapest fix, which here was a feature, not a retrain.

**"Should we use a language model to classify support tickets?"** Ask for 200 or more tickets labelled by the people who do the job, drawn at random. Score the baseline you already have (keywords, a linear model on TF-IDF) and the language model on the same set, report both with intervals and the paired test, then add the cost per ticket and the latency. Recommend with a stated threshold: "use it if it is at least 5 points better and costs under X". Put a human in the loop for the low-confidence cases and keep scoring a fresh sample monthly.

## Interview

**What does idempotent mean for a data job, and how do you get it?**

::: details Answer
Running it twice with the same inputs leaves the same outputs and no extra side effects. You get it by deriving the output location and any random seeds from the inputs (the run date, not the wall clock), writing atomically (temporary file, then rename), upserting instead of appending, and keeping timestamps out of results. It lets you retry after a failure and compare runs.
:::

**Your drift monitor rings every week. What do you do?**

::: details Answer
First ask what it is protecting. Define the harm (forecast bias, calibration, lost revenue) and alarm on that. Keep the input-drift tests as diagnostics, not pages. Correct for multiple columns (Benjamini-Hochberg), use effect sizes such as PSI beside the p-value because large samples reject trivial differences, account for autocorrelation, and compare with a seasonally matched window. Review alarm counts monthly: an alarm that was never acted on should be removed or downgraded.
:::

**Two models score 86% and 80% on 200 labelled examples, with overlapping 95% intervals. Is the first better?**

::: details Answer
Not necessarily, and not necessarily not. If both were scored on the same items, use a paired test on the items where they disagree: overlapping marginal intervals do not decide it. If they were scored on different items, the difference of 6 points has a standard error of about 3.7 points at this size, so you cannot tell. Label more items, or compare on the same ones.
:::

## Take it further

Add a retrain trigger to `apps/pipeline.py`: refit the model only when the bias alarm has fired two Mondays running, log the reason, and compare the total error over 2012 with always retraining and with never retraining. Count the cost of each retrain as a number you choose and state.

- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022), chapters on deployment and monitoring.
- D. Sculley and others, "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015.
- Joao Gama and others, "A survey on concept drift adaptation", ACM Computing Surveys 46(4), 2014.
