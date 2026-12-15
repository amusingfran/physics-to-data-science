"""Tests for apps/load_app.py. Run from the course folder: uv run pytest tests/test_load_app.py"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "apps"))
sys.path.insert(0, str(ROOT))
import load_app as la  # noqa: E402
from coursekit import load  # noqa: E402


@pytest.fixture(scope="module")
def raw():
    return load("eu_load"), load("weather_madrid")


@pytest.fixture(scope="module")
def frame(raw):
    return la.make_frame(*raw)


def test_critical_quantile():
    assert la.critical_quantile(60, 20) == pytest.approx(0.75)
    assert la.critical_quantile(1, 1) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        la.critical_quantile(0, 5)


def test_pinball_known_values_and_minimum():
    assert la.pinball([10.0], [8.0], 0.9) == pytest.approx(1.8)
    assert la.pinball([10.0], [12.0], 0.9) == pytest.approx(0.2)
    x = np.random.default_rng(0).normal(size=5000)
    grid = np.linspace(-1, 2, 61)
    best = grid[np.argmin([la.pinball(x, g, 0.8) for g in grid])]
    assert abs(best - 0.84) < 0.1


def test_mase_is_one_for_the_naive_forecast_itself():
    y = np.random.default_rng(1).normal(size=400).cumsum()
    assert la.mase(y[10:], y[:-10], y, m=10) == pytest.approx(1.0, rel=0.05)


def test_easter_holidays():
    h = la.holidays([2019])
    assert pd.Timestamp("2019-04-19") in h and pd.Timestamp("2019-04-18") in h
    assert pd.Timestamp("2019-12-25") in h and pd.Timestamp("2019-07-04") not in h


def test_frame_features_use_only_the_past(raw):
    """Planted-leak test: corrupt every load value from the start of a local day and check that the
    features of the 24 hours of that day do not move."""
    eu, wx = raw
    day_utc = pd.Timestamp("2019-06-11 22:00")          # 00:00 local on 12 June 2019 (UTC+2)
    bad = eu.copy()
    bad.loc[(bad["country"] == "ES") & (bad["ts"] >= day_utc), "load_mw"] = 1e6
    f_ok, f_bad = la.make_frame(eu, wx), la.make_frame(bad, wx)
    rows = slice(day_utc, day_utc + pd.Timedelta(hours=23))
    cols = [c for c in la.FEATURES if c not in ("temp", "t24m", "rad")]
    pd.testing.assert_frame_equal(f_ok.loc[rows, cols], f_bad.loc[rows, cols])


def test_the_test_can_fail():
    """A feature that looks forward must be caught by the same method."""
    y = pd.Series(np.arange(200, dtype=float))
    leaky = y.rolling(5, center=True, min_periods=1).mean()
    y2 = y.copy(); y2.iloc[100:] = 1e6
    leaky2 = y2.rolling(5, center=True, min_periods=1).mean()
    assert not np.allclose(leaky.iloc[100:124], leaky2.iloc[100:124])


def test_fit_predict_ignores_everything_after_start(frame):
    start, end = pd.Timestamp("2019-07-01"), pd.Timestamp("2019-07-03")
    a = la.fit_predict(frame, start, end)
    corrupted = frame.copy()
    corrupted.loc[start:, "target"] = 99.0
    b = la.fit_predict(corrupted, start, end)
    pd.testing.assert_series_equal(a, b)


def test_fit_predict_refuses_too_little_history(frame):
    with pytest.raises(ValueError):
        la.fit_predict(frame, "2015-06-01", "2015-06-02")


def test_a_forecast_is_plausible(frame):
    p = la.fit_predict(frame, "2019-07-01", "2019-07-08")
    assert len(p) == 7 * 24 and p.between(10_000, 50_000).all()
    mae = (frame.loc[p.index, "y"] - p).abs().mean()
    assert mae < 1500
