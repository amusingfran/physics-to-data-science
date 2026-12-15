"""Weekly bike-demand pipeline: the file chapter 18 of the course runs.

Every Monday it does five things, each one a plain function you can test:

    validate  check the data contract, stop if it is broken
    train     fit a model on everything before the Monday and save it
    predict   forecast the 168 hours of the coming week
    monitor   compare the last four weeks with a reference window (PSI, KS)
    run       all of the above, writing files under data/output/pipeline/<as-of>/

Examples (from the course folder):

    uv run python apps/pipeline.py validate
    uv run python apps/pipeline.py run --as-of 2012-06-04
    uv run python apps/pipeline.py monitor --as-of 2012-09-03 --reference previous

Running the same command twice gives byte-identical forecast.csv and report.json.
Timestamps go to the log, never to the output files, so that this holds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

log = logging.getLogger("pipeline")
OUTPUT = ROOT / "data" / "output" / "pipeline"   # the only place this file writes to

FEATURES = ["hr", "weekday", "workingday", "holiday", "weathersit", "temp", "atemp", "hum", "windspeed"]
TARGET = "cnt"
MONITORED = ["temp", "hum", "windspeed", "weathersit", "cnt"]
COLUMNS = ["instant", "dteday", "season", "yr", "mnth", "hr", "holiday", "weekday", "workingday",
           "weathersit", "temp", "atemp", "hum", "windspeed", "casual", "registered", "cnt"]
MIN_HISTORY_DAYS = 90


# ---------------------------------------------------------------- data contract
@dataclass
class Issue:
    level: str       # "error" stops the run, "warn" is logged and reported
    rule: str
    rows: int


class ContractError(Exception):
    def __init__(self, issues):
        self.issues = issues
        super().__init__("; ".join(f"{i.rule} ({i.rows} rows)" for i in issues if i.level == "error"))


def validate(df: pd.DataFrame) -> list[Issue]:
    """Return every problem found. Errors mean the data cannot be used; warnings mean look at it."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return [Issue("error", f"missing columns {missing}", len(df))]
    out: list[Issue] = []

    def check(level, rule, bad):
        n = int(bad.sum())
        if n:
            out.append(Issue(level, rule, n))

    check("error", "null values", df[COLUMNS].isna().any(axis=1))
    check("error", "hr outside 0..23", ~df["hr"].between(0, 23))
    check("error", "duplicate (dteday, hr)", df.duplicated(["dteday", "hr"], keep=False))
    check("error", "cnt != casual + registered", df["cnt"] != df["casual"] + df["registered"])
    check("error", "negative count", df["cnt"] < 0)
    check("error", "temp, atemp or hum outside 0..1",
          ~(df["temp"].between(0, 1) & df["atemp"].between(0, 1) & df["hum"].between(0, 1)))
    check("error", "weathersit not in 1..4", ~df["weathersit"].isin([1, 2, 3, 4]))
    check("error", "workingday or holiday not 0/1", ~(df["workingday"].isin([0, 1]) & df["holiday"].isin([0, 1])))
    ts = _timestamp(df)
    if len(ts) > 1 and ts.notna().all():
        full = pd.date_range(ts.min(), ts.max(), freq="h")
        gap = len(full) - ts.nunique()
        if gap > 0:
            out.append(Issue("warn", "missing hours inside the range", gap))
        check("warn", "count above 1000 in one hour", df["cnt"] > 1000)
    return out


def enforce(df: pd.DataFrame) -> list[Issue]:
    issues = validate(df)
    for i in issues:
        (log.error if i.level == "error" else log.warning)("contract: %s (%d rows)", i.rule, i.rows)
    if any(i.level == "error" for i in issues):
        raise ContractError(issues)
    return issues


# ---------------------------------------------------------------- data and features
def _timestamp(df: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h")


def read_raw() -> pd.DataFrame:
    from coursekit import load
    return load("bike_hourly")


def with_time(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ts"] = _timestamp(df)
    return df.sort_values("ts").reset_index(drop=True)


def data_hash(df: pd.DataFrame) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(df[COLUMNS], index=False).values.tobytes()).hexdigest()[:12]


def split_as_of(df: pd.DataFrame, as_of: pd.Timestamp):
    """History = everything strictly before the Monday; week = the 168 hours that start on it."""
    as_of = pd.Timestamp(as_of).normalize()
    if as_of.day_of_week != 0:
        log.warning("%s is not a Monday", as_of.date())
    history = df[df["ts"] < as_of]
    week = df[(df["ts"] >= as_of) & (df["ts"] < as_of + pd.Timedelta(days=7))]
    if len(history) == 0 or (as_of - history["ts"].min()).days < MIN_HISTORY_DAYS:
        raise ValueError(f"need at least {MIN_HISTORY_DAYS} days of history before {as_of.date()}")
    return history, week, as_of


# ---------------------------------------------------------------- model
LEVEL_DAYS = 28


def add_level(df: pd.DataFrame, days: int = LEVEL_DAYS) -> pd.DataFrame:
    """Add `level`: mean hourly rentals over the `days` days before the Monday of each row's week.

    It is what the forecaster knows on Monday morning, so it is the same number for the 168 hours of
    the week. Trees cannot extrapolate growth; this lets the model say "twice as much as usual"."""
    df = df.copy()
    monday = df["ts"].dt.normalize() - pd.to_timedelta(df["ts"].dt.day_of_week, unit="D")
    ts, cnt = df["ts"].to_numpy(), df[TARGET].to_numpy(float)
    cum = np.concatenate([[0.0], np.cumsum(cnt)])
    lo = np.searchsorted(ts, (monday - pd.Timedelta(days=days)).to_numpy())
    hi = np.searchsorted(ts, monday.to_numpy())
    n = hi - lo
    df["level"] = np.where(n >= days * 12, (cum[hi] - cum[lo]) / np.maximum(n, 1), np.nan)
    return df


def train(history: pd.DataFrame, use_level: bool = True) -> HistGradientBoostingRegressor:
    """Poisson gradient boosting. With use_level the target is cnt / level and level is the weight,
    which is a Poisson model with log(level) as offset."""
    model = HistGradientBoostingRegressor(loss="poisson", max_iter=200, learning_rate=0.08, max_leaf_nodes=24,
                                          early_stopping=False, random_state=0)
    if not use_level:
        model.uses_level = False
        return model.fit(history[FEATURES], history[TARGET])
    h = history.dropna(subset=["level"])
    model.uses_level = True
    return model.fit(h[FEATURES], h[TARGET] / h["level"], sample_weight=h["level"])


def save_model(model, path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump({"model": model, "features": FEATURES, "meta": meta}, tmp)
    os.replace(tmp, path)


def load_model(path: Path):
    blob = joblib.load(path)
    if blob["features"] != FEATURES:
        raise ValueError("saved model was trained on other features")
    return blob["model"], blob["meta"]


def predict(model, week: pd.DataFrame) -> pd.DataFrame:
    out = week[["ts"]].copy()
    raw = model.predict(week[FEATURES])
    out["forecast"] = np.round(raw * week["level"].to_numpy() if getattr(model, "uses_level", False) else raw, 2)
    if TARGET in week:
        out["actual"] = week[TARGET].to_numpy()
    return out


def mae(forecast: pd.DataFrame) -> float | None:
    if "actual" not in forecast or forecast.empty:
        return None
    return float(np.mean(np.abs(forecast["forecast"] - forecast["actual"])))


def bias(forecast: pd.DataFrame) -> float | None:
    """Total actual over total forecast: 1.0 is unbiased, 1.3 means demand came in 30% above the forecast."""
    if "actual" not in forecast or forecast.empty:
        return None
    return float(forecast["actual"].sum() / forecast["forecast"].sum())


# ---------------------------------------------------------------- drift
def psi(ref, cur, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index with bins from the reference quantiles."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        edges = np.unique(np.concatenate([edges, [edges[0] - 0.5, edges[-1] + 0.5]]))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def benjamini_hochberg(p) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.minimum(q, 1)
    return out


def drift_table(ref: pd.DataFrame, cur: pd.DataFrame, columns=MONITORED, psi_limit=0.25, q_limit=0.01) -> pd.DataFrame:
    """One row per column: PSI, two-sample KS p-value, its Benjamini-Hochberg q, and the alarm.

    The alarm needs both: a big shift (PSI) and one that is not noise (q). Either alone is too noisy."""
    rows = []
    for c in columns:
        k = stats.ks_2samp(ref[c], cur[c])
        rows.append({"column": c, "psi": psi(ref[c], cur[c]), "ks": k.statistic, "p": k.pvalue})
    t = pd.DataFrame(rows)
    t["q"] = benjamini_hochberg(t["p"])
    t["alarm"] = (t["psi"] > psi_limit) & (t["q"] < q_limit)
    return t


def reference_window(history: pd.DataFrame, as_of: pd.Timestamp, days: int = 28, mode: str = "year_ago"):
    """The window the last `days` days are compared with.

    year_ago:  the same calendar window one year earlier (bike demand is seasonal)
    previous:  the `days` days just before the current window
    training:  everything in the history before the current window"""
    start = as_of - pd.Timedelta(days=days)
    if mode == "year_ago":
        lo, hi = start - pd.Timedelta(days=364), as_of - pd.Timedelta(days=364)
    elif mode == "previous":
        lo, hi = start - pd.Timedelta(days=days), start
    elif mode == "training":
        lo, hi = history["ts"].min(), start
    else:
        raise ValueError(f"unknown reference mode {mode!r}")
    ref = history[(history["ts"] >= lo) & (history["ts"] < hi)]
    cur = history[history["ts"] >= start]
    return ref, cur


def monitor(history: pd.DataFrame, as_of: pd.Timestamp, mode: str = "year_ago", days: int = 28):
    ref, cur = reference_window(history, as_of, days, mode)
    if len(ref) < 200 or len(cur) < 200:
        log.warning("monitor: not enough rows (%d reference, %d current), skipped", len(ref), len(cur))
        return None
    return drift_table(ref, cur)


# ---------------------------------------------------------------- one run
def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def run(as_of, out_root: Path = OUTPUT, reference: str = "year_ago", df: pd.DataFrame | None = None) -> dict:
    df = read_raw() if df is None else df
    issues = enforce(df)
    df = add_level(with_time(df))
    history, week, as_of = split_as_of(df, as_of)
    out = out_root / str(as_of.date())
    log.info("as of %s: %d training rows, %d rows in the coming week", as_of.date(), len(history), len(week))

    model = train(history)
    save_model(model, out / "model.joblib", {"as_of": str(as_of.date()), "rows": len(history), "data_hash": data_hash(df)})
    reloaded, _ = load_model(out / "model.joblib")
    forecast = predict(reloaded, week)
    forecast.to_csv(out / "forecast.csv.tmp", index=False)
    os.replace(out / "forecast.csv.tmp", out / "forecast.csv")

    drift = monitor(history, as_of, reference)
    report = {
        "as_of": str(as_of.date()),
        "data_hash": data_hash(df),
        "training_rows": int(len(history)),
        "forecast_rows": int(len(forecast)),
        "warnings": [f"{i.rule} ({i.rows})" for i in issues],
        "mae_next_week": None if mae(forecast) is None else round(mae(forecast), 2),
        "bias_next_week": None if bias(forecast) is None else round(bias(forecast), 3),
        "reference": reference,
        "drift": None if drift is None else drift.round(4).to_dict("records"),
        "alarms": [] if drift is None else drift.loc[drift["alarm"], "column"].tolist(),
    }
    _write_atomic(out / "report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    log.info("wrote %s", out)
    return report


# ---------------------------------------------------------------- command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="check the data contract and print the issues")
    for name in ("run", "monitor"):
        p = sub.add_parser(name)
        p.add_argument("--as-of", required=True, help="a Monday, YYYY-MM-DD")
        p.add_argument("--reference", default="year_ago", choices=["year_ago", "previous", "training"])
    sub.choices["run"].add_argument("--out", type=Path, default=OUTPUT)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.cmd == "validate":
            issues = validate(read_raw())
            for i in issues:
                print(f"{i.level:5s} {i.rule}: {i.rows} rows")
            print("contract ok" if not any(i.level == "error" for i in issues) else "contract BROKEN")
            return 1 if any(i.level == "error" for i in issues) else 0
        if args.cmd == "run":
            print(json.dumps(run(args.as_of, args.out, args.reference), indent=2, sort_keys=True))
        else:
            df = add_level(with_time(read_raw()))
            history, _, as_of = split_as_of(df, pd.Timestamp(args.as_of))
            t = monitor(history, as_of, args.reference)
            print("not enough data" if t is None else t.round(4).to_string(index=False))
        return 0
    except ContractError as e:
        log.error("stopped: %s", e)
        return 2
    except ValueError as e:
        log.error("%s", e)
        return 3


if __name__ == "__main__":
    sys.exit(main())
