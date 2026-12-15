"""Tests for apps/pipeline.py. Run from the course folder: uv run pytest tests/test_pipeline.py"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "apps"))
import pipeline as pl  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return pl.read_raw()


def test_real_data_passes_the_contract_with_gaps_as_warning(raw):
    issues = pl.validate(raw)
    assert not [i for i in issues if i.level == "error"]
    assert any("missing hours" in i.rule for i in issues)


@pytest.mark.parametrize("column, value, rule", [
    ("hr", 24, "hr outside"),
    ("hum", 1.4, "outside 0..1"),
    ("weathersit", 7, "weathersit"),
    ("cnt", -1, "negative"),
])
def test_contract_catches_planted_errors(raw, column, value, rule):
    bad = raw.copy()
    bad.loc[bad.index[10], column] = value
    errors = [i.rule for i in pl.validate(bad) if i.level == "error"]
    assert any(rule in r for r in errors), errors


def test_contract_catches_duplicates_nulls_and_missing_columns(raw):
    dup = pd.concat([raw, raw.iloc[[5]]], ignore_index=True)
    assert any("duplicate" in i.rule for i in pl.validate(dup))
    nul = raw.copy()
    nul.loc[3, "temp"] = np.nan
    assert any("null" in i.rule for i in pl.validate(nul))
    assert pl.validate(raw.drop(columns=["temp"]))[0].rule.startswith("missing columns")
    with pytest.raises(pl.ContractError):
        pl.enforce(nul)


def test_split_has_no_overlap_and_needs_history(raw):
    df = pl.add_level(pl.with_time(raw))
    history, week, as_of = pl.split_as_of(df, "2012-06-04")
    assert history["ts"].max() < as_of <= week["ts"].min()
    assert len(week) <= 168
    with pytest.raises(ValueError):
        pl.split_as_of(df, "2011-02-07")


def test_level_uses_only_the_past(raw):
    df = pl.with_time(raw)
    monday = pd.Timestamp("2012-06-04")
    changed = df.copy()
    changed.loc[changed["ts"] >= monday, "cnt"] = 10_000        # the future moves, the level must not
    a, b = pl.add_level(df), pl.add_level(changed)
    week = a["ts"].between(monday, monday + pd.Timedelta(days=6, hours=23))
    assert a.loc[week, "level"].nunique() == 1
    assert np.allclose(a.loc[week, "level"], b.loc[week, "level"])


def test_psi_is_zero_for_same_data_and_grows_with_a_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert pl.psi(a, a) == pytest.approx(0, abs=1e-9)
    assert pl.psi(a, rng.normal(size=5000)) < 0.05
    assert pl.psi(a, rng.normal(1.0, 1, size=5000)) > 0.25


def test_benjamini_hochberg_matches_hand_computation():
    q = pl.benjamini_hochberg([0.01, 0.04, 0.03, 0.20])
    assert q == pytest.approx([0.04, 0.0533333, 0.0533333, 0.20], abs=1e-6)


def test_model_roundtrip_gives_identical_predictions(raw, tmp_path):
    df = pl.add_level(pl.with_time(raw))
    history, week, _ = pl.split_as_of(df, "2012-03-05")
    model = pl.train(history)
    pl.save_model(model, tmp_path / "m.joblib", {"x": 1})
    again, meta = pl.load_model(tmp_path / "m.joblib")
    assert meta == {"x": 1}
    assert np.array_equal(model.predict(week[pl.FEATURES]), again.predict(week[pl.FEATURES]))


def _digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())
            if p.name in ("forecast.csv", "report.json")}


def test_run_is_idempotent(raw, tmp_path):
    r1 = pl.run("2012-05-07", tmp_path, df=raw)
    first = _digest(tmp_path / "2012-05-07")
    r2 = pl.run("2012-05-07", tmp_path, df=raw)
    assert r1 == r2
    assert first == _digest(tmp_path / "2012-05-07") and len(first) == 2


def test_forecast_is_sane(raw, tmp_path):
    report = pl.run("2012-05-07", tmp_path, df=raw)
    f = pd.read_csv(tmp_path / "2012-05-07" / "forecast.csv")
    assert len(f) == report["forecast_rows"] > 150
    assert (f["forecast"] >= 0).all()
    assert report["mae_next_week"] < f["actual"].mean()   # better than forecasting zero


def test_broken_data_stops_the_run_before_any_output(raw, tmp_path):
    bad = raw.copy()
    bad.loc[7, "cnt"] = -5
    with pytest.raises(pl.ContractError):
        pl.run("2012-05-07", tmp_path, df=bad)
    assert not any(tmp_path.iterdir())


def test_command_line_exit_codes(tmp_path):
    cmd = [sys.executable, str(ROOT / "apps" / "pipeline.py")]
    ok = subprocess.run(cmd + ["run", "--as-of", "2012-05-07", "--out", str(tmp_path)], capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert json.loads(ok.stdout)["as_of"] == "2012-05-07"
    early = subprocess.run(cmd + ["run", "--as-of", "2011-02-07", "--out", str(tmp_path)], capture_output=True, text=True)
    assert early.returncode == 3
