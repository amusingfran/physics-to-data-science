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
