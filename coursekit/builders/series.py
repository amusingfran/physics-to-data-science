"""Time-series and raster datasets: energy, weather, PV, reservoir imagery, finance, rates, crypto."""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from coursekit.data import RAW, dataset, download, path

OPEN_METEO_LICENCE = (
    "CC BY 4.0: \"API data are offered under Attribution 4.0 International (CC BY 4.0)\" "
    "(open-meteo.com/en/licence). Contains modified Copernicus Climate Change Service (ERA5) information."
)


def _fetch(url: str, filename: str, retries: int = 2):
    """download() with a retry. Two servers need a workaround: FRED rejects the default User-Agent, and the PVGIS server
    sends an incomplete certificate chain (Python cannot verify it, the system curl can fetch the missing intermediate).
    In both cases we fall back to the system curl, with certificate verification left ON."""
    import subprocess
    out = RAW / filename
    for k in range(retries + 1):
        try:
            if "fred.stlouisfed.org" in url or "re.jrc.ec.europa.eu" in url:
                if not out.exists():
                    RAW.mkdir(parents=True, exist_ok=True)
                    tmp = out.with_suffix(out.suffix + ".part")
                    subprocess.run(["curl", "-sS", "--fail", "--http1.1", "-m", "300", "-o", str(tmp), url], check=True)
                    tmp.rename(out)
                return out
            return download(url, filename)
        except Exception:
            out.unlink(missing_ok=True)
            if k == retries:
                raise
            time.sleep(10 * (k + 1))


def _cached_json(url: str, filename: str, retries: int = 2) -> dict:
    return json.loads(_fetch(url, filename, retries).read_text())


# ---------------------------------------------------------------- energy
_OPSD_COLS = {
    "load_mw": "load_actual_entsoe_transparency",
    "load_forecast_mw": "load_forecast_entsoe_transparency",
    "solar_mw": "solar_generation_actual",
    "wind_mw": "wind_generation_actual",
}


@dataset(
    "eu_load",
    source="https://data.open-power-system-data.org/time_series/2020-10-06/",
    licence="Not stated for the data in the package metadata (the OPSD repository's MIT licence covers its code/notebooks); "
            "underlying ENTSO-E Transparency Platform data. Cite Open Power System Data 2020-10-06 and ENTSO-E.",
    ship=False,
    about="Hourly electricity load (actual and ENTSO-E day-ahead forecast), solar and wind generation for DE, ES, FR, PT, "
          "2014-12-31 23:00..2020-09-30 23:00 UTC. Long table, one row per hour and country, all in MW. ts is tz-naive UTC (hour start). "
          "NaN means the source has no value: ES and FR have no wind column in this OPSD release, so wind_mw is NaN there; "
          "nothing was dropped or filled. Known oddity: one FR load value (2020-07-07 17:00, 158000 MW) is a source glitch, left as is.",
)
def eu_load():
    f = download("https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv",
                 "opsd_time_series_60min_singleindex_2020-10-06.csv")
    countries = ["DE", "ES", "FR", "PT"]
    want = {f"{c}_{v}": (c, k) for c in countries for k, v in _OPSD_COLS.items()}
    header = pd.read_csv(f, nrows=0).columns
    use = ["utc_timestamp"] + [c for c in header if c in want]
    raw = pd.read_csv(f, usecols=use)
    ts = pd.to_datetime(raw["utc_timestamp"], utc=True).dt.tz_localize(None)
    parts = []
    for c in countries:
        d = pd.DataFrame({"ts": ts, "country": c})
        for k, v in _OPSD_COLS.items():
            col = f"{c}_{v}"
            d[k] = raw[col].astype("float64") if col in raw else np.nan
        parts.append(d)
    return pd.concat(parts, ignore_index=True).sort_values(["country", "ts"]).reset_index(drop=True)


# ---------------------------------------------------------------- weather (Open-Meteo)
_HOURLY = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "shortwave_radiation", "precipitation"]


def _openmeteo_hourly(lat, lon, start, end, filename):
    q = dict(latitude=lat, longitude=lon, start_date=start, end_date=end, hourly=",".join(_HOURLY),
             timezone="GMT", wind_speed_unit="ms")
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q)
    j = _cached_json(url, filename)
    h = pd.DataFrame(j["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    return h.rename(columns={"time": "ts"})


_WX_ABOUT = ("Hourly ERA5-based reanalysis (Open-Meteo archive API), tz-naive UTC. temperature_2m in degC, "
             "relative_humidity_2m in %, wind_speed_10m in m/s, shortwave_radiation in W/m2 (mean of the preceding hour), "
             "precipitation in mm per hour. Reanalysis at ~0.25 degree grid, not station data.")


@dataset("weather_madrid", source="https://open-meteo.com/en/docs/historical-weather-api", licence=OPEN_METEO_LICENCE,
         ship=True, about="Madrid (40.42N, -3.70E) 2015-01-01..2020-09-30 to pair with eu_load ES. " + _WX_ABOUT)
def weather_madrid():
    return _openmeteo_hourly(40.4168, -3.7038, "2015-01-01", "2020-09-30", "openmeteo_madrid_hourly.json")


@dataset("weather_monterrey", source="https://open-meteo.com/en/docs/historical-weather-api", licence=OPEN_METEO_LICENCE,
         ship=True, about="Monterrey (25.69N, -100.32E) 2019-01-01..2025-12-31. " + _WX_ABOUT)
def weather_monterrey():
    return _openmeteo_hourly(25.6866, -100.3161, "2019-01-01", "2025-12-31", "openmeteo_monterrey_hourly.json")


_CITIES = {"Monterrey": (25.6866, -100.3161), "Acapulco": (16.8531, -99.8237),
           "Villahermosa": (17.9892, -92.9475), "Mexico City": (19.4326, -99.1332)}


@dataset("rain_daily", source="https://open-meteo.com/en/docs/historical-weather-api", licence=OPEN_METEO_LICENCE, ship=True,
         about="Daily precipitation_sum (mm) and temperature_2m_max (degC) for Monterrey, Acapulco, Villahermosa and "
               "Mexico City, 1940-01-01..2025-12-31. ERA5 reanalysis on a ~0.25 degree grid, NOT a rain gauge: it smooths "
               "convective storms and underestimates extremes. date is the local calendar day (America/Mexico_City), tz-naive.")
def rain_daily():
    out = []
    for city, (lat, lon) in _CITIES.items():
        q = dict(latitude=lat, longitude=lon, start_date="1940-01-01", end_date="2025-12-31",
                 daily="precipitation_sum,temperature_2m_max", timezone="America/Mexico_City")
        url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q)
        d = pd.DataFrame(_cached_json(url, f"openmeteo_rain_{city.replace(' ', '_').lower()}.json")["daily"])
        d["date"] = pd.to_datetime(d.pop("time"))
        d.insert(1, "city", city)
        out.append(d[["date", "city", "precipitation_sum", "temperature_2m_max"]])
        time.sleep(2)
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- PV
@dataset("pv_monterrey", source="https://re.jrc.ec.europa.eu/pvg_tools/en/",
         licence="PVGIS (European Commission JRC), (c) European Union; reuse conditions not verified from the PVGIS pages, "
                 "so not redistributed. Radiation/meteo from ERA5 (Copernicus licence). Cite PVGIS.",
         ship=False,
         about="PVGIS v5.3 hourly series, PVGIS-ERA5 database (the only one covering Mexico here; SARAH3 does not, NSRDB is not "
               "offered), 2005-2023, 1 kWp fixed c-Si, 14% losses, optimal tilt/azimuth (25 deg, -13 deg) at 25.67N -100.31E. "
               "power_w in W, irradiance = in-plane G(i) in W/m2, temp_c = 2 m temperature degC, wind = 10 m wind m/s. "
               "ts is tz-naive UTC and sits at minute :30 of each hour, as delivered by PVGIS.")
def pv_monterrey():
    q = dict(lat=25.67, lon=-100.31, raddatabase="PVGIS-ERA5", peakpower=1, loss=14, pvcalculation=1,
             optimalangles=1, outputformat="json", startyear=2005, endyear=2023)
    url = "https://re.jrc.ec.europa.eu/api/v5_3/seriescalc?" + urllib.parse.urlencode(q)
    j = _cached_json(url, "pvgis_era5_monterrey_2005_2023.json")
    h = pd.DataFrame(j["outputs"]["hourly"])
    h["ts"] = pd.to_datetime(h["time"], format="%Y%m%d:%H%M")
    return h.rename(columns={"P": "power_w", "G(i)": "irradiance", "T2m": "temp_c", "WS10m": "wind"})[
        ["ts", "power_w", "irradiance", "temp_c", "wind"]]


# ---------------------------------------------------------------- reservoir (Sentinel-2)
STAC = "https://earth-search.aws.element84.com/v1"
BOX = (448000.0, 2751000.0, 462000.0, 2761000.0)   # EPSG:32614, left, bottom, right, top (14 x 10 km)
PIXEL_M = 20
BANDS = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "B11": "swir16"}
NODATA = -32768
SCENES = [  # lowest processing baseline available per date; spans baselines 00.01 .. 05.11
    "S2B_14RMN_20180120_0_L2A", "S2A_14RMN_20191206_0_L2A", "S2A_14RMN_20201001_0_L2A", "S2A_14RMN_20210409_0_L2A",
    "S2A_14RMN_20211225_0_L2A", "S2B_14RMN_20220218_0_L2A", "S2B_14RMN_20220718_0_L2A", "S2B_14RMN_20221026_0_L2A",
    "S2B_14RMN_20231210_0_L2A", "S2B_14RMN_20240617_0_L2A", "S2A_14RMN_20240702_0_L2A", "S2A_14RMN_20241010_0_L2A",
    "S2C_14RMN_20250408_0_L2A", "S2B_14RMN_20251219_0_L2A",
]


def _stac_items():
    body = json.dumps({"collections": ["sentinel-2-l2a"], "ids": SCENES, "limit": len(SCENES)}).encode()
    for k in range(3):
        try:
            req = urllib.request.Request(f"{STAC}/search", body, {"Content-Type": "application/json"})
            feats = json.load(urllib.request.urlopen(req, timeout=60))["features"]
            break
        except Exception:
            if k == 2:
                raise
            time.sleep(5)
    by = {f["id"]: f for f in feats}
    missing = [s for s in SCENES if s not in by]
    if missing:
        raise RuntimeError(f"STAC items not found: {missing}")
    return [by[s] for s in SCENES]


def _needs_offset(props) -> bool:
    """Baseline >= 04.00 adds +1000 to DN (BOA_ADD_OFFSET = -1000). Earth Search sets
    earthsearch:boa_offset_applied=True when it already removed it from the COG; absent/False means DN still holds +1000."""
    major = int(props["s2:processing_baseline"].split(".")[0])
    return major >= 4 and not props.get("earthsearch:boa_offset_applied", False)


def _read(href, win, shape, resampling):
    import rasterio
    for k in range(3):
        try:
            with rasterio.open(href) as ds:
                return ds.read(1, window=win, out_shape=shape, resampling=resampling, boundless=False)
        except Exception:
            if k == 2:
                raise
            time.sleep(3)


@dataset(
    "reservoir",
    file="reservoir.npz",
    source="https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a",
    licence="Copernicus Sentinel data (2018-2025), free, full and open (Regulation (EU) No 1159/2013 / Copernicus Sentinel "
            "Data Terms): redistribution allowed with attribution 'Contains modified Copernicus Sentinel data'.",
    ship=True,   # licence allows it, but the prepared file is 38 MB (> 15 MB)
    about="Sentinel-2 L2A over the Cerro Prieto reservoir (Linares, Nuevo Leon), 14 clear dates 2018-2025 inside a fixed "
          "14 x 10 km box (EPSG:32614, 20 m pixels, 700 x 500). Arrays: reflectance (date, band, y, x) int16 = surface "
          "reflectance x 10000, nodata -32768, bands B02,B03,B04,B08,B11 (10 m bands averaged to 20 m); scl (date, y, x) uint8 "
          "scene classification; dates; bands; pixel_m; bounds (left,bottom,right,top); crs; scale (=1e-4). The +1000 processing-"
          "baseline offset was removed where the STAC item says Earth Search had not done it, so all dates are comparable. "
          "Negative reflectances can occur on offset-corrected scenes. Also item_ids, cloud_cover, baseline, boa_offset_applied, "
          "offset_removed_here. Contains modified Copernicus Sentinel data.",
)
def reservoir(out):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    left, bottom, right, top = BOX
    ny, nx = int((top - bottom) / PIXEL_M), int((right - left) / PIXEL_M)
    items = _stac_items()
    refl = np.full((len(items), len(BANDS), ny, nx), NODATA, dtype=np.int16)
    scl = np.zeros((len(items), ny, nx), dtype=np.uint8)
    removed = []
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", AWS_NO_SIGN_REQUEST="YES", GDAL_HTTP_MAX_RETRY="3"):
        for i, it in enumerate(items):
            p = it["properties"]
            assert p["proj:epsg"] == 32614
            need = _needs_offset(p)
            removed.append(need)
            for b, (band, asset) in enumerate(BANDS.items()):
                href = it["assets"][asset]["href"]
                with rasterio.open(href) as ds:
                    res = ds.res[0]
                    t = ds.transform
                col0, row0 = round((left - t.c) / res), round((t.f - top) / res)
                win = Window(col0, row0, round((right - left) / res), round((top - bottom) / res))
                dn = _read(href, win, (ny, nx), Resampling.average).astype(np.int32)
                if res == 10:
                    pass  # average over 2x2 on a pixel-aligned window; rounded by the int cast below
                valid = dn > 0
                v = dn - 1000 if need else dn
                refl[i, b] = np.where(valid, v, NODATA).astype(np.int16)
            with rasterio.open(it["assets"]["scl"]["href"]) as ds:
                t = ds.transform
            win = Window(round((left - t.c) / 20), round((t.f - top) / 20), nx, ny)
            scl[i] = _read(it["assets"]["scl"]["href"], win, (ny, nx), Resampling.nearest)
            # sanity: no band can have its dark end far above 0 once the offset is handled
            ok = np.isin(scl[i], [4, 5, 6, 7]) & (refl[i, 0] != NODATA)
            p01 = np.percentile(refl[i, 0][ok] / 1e4, 0.5)
            if not -0.05 < p01 < 0.08:
                raise RuntimeError(f"{it['id']}: 0.5th percentile of blue = {p01:.3f}; offset handling looks wrong")
            print(f"  {it['id']} baseline {p['s2:processing_baseline']} offset_removed_here={need} blue_p0.5={p01:.4f}")
    dates = np.array([it["properties"]["datetime"][:10] for it in items])
    np.savez_compressed(
        out, reflectance=refl, scl=scl, dates=dates, bands=np.array(list(BANDS)), pixel_m=np.array(PIXEL_M),
        bounds=np.array(BOX), crs=np.array("EPSG:32614"), scale=np.array(1e-4), nodata=np.array(NODATA),
        item_ids=np.array([it["id"] for it in items]),
        cloud_cover=np.array([it["properties"]["eo:cloud_cover"] for it in items]),
        baseline=np.array([it["properties"]["s2:processing_baseline"] for it in items]),
        boa_offset_applied=np.array([bool(it["properties"].get("earthsearch:boa_offset_applied", False)) for it in items]),
        offset_removed_here=np.array(removed),
    )


@dataset("reservoir_scenes", source="https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a",
         licence="Copernicus Sentinel data, free, full and open; attribution 'Contains modified Copernicus Sentinel data'.",
         ship=True,
         about="One row per scene in the reservoir cube: date, STAC item id, tile-wide cloud_cover (%), processing_baseline, "
               "boa_offset_applied (STAC flag), offset_removed_here, clear_fraction inside the box (SCL not nodata/saturated/"
               "cloud shadow/cloud/cirrus/snow), scl_water_km2 (SCL class 6) and ndwi_water_km2 (NDWI=(B03-B08)/(B03+B08)>0 on "
               "clear pixels, 400 m2 each; a lower bound when clear_fraction < 1).")
def reservoir_scenes():
    z = np.load(path("reservoir"))
    refl, scl = z["reflectance"].astype("float32"), z["scl"]
    bands = list(z["bands"])
    g, n = refl[:, bands.index("B03")], refl[:, bands.index("B08")]
    clear = ~np.isin(scl, [0, 1, 3, 8, 9, 10, 11])
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = (g - n) / (g + n)
    water = (ndwi > 0) & clear & (g != NODATA) & (n != NODATA)
    px_km2 = float(z["pixel_m"]) ** 2 / 1e6
    return pd.DataFrame({
        "date": pd.to_datetime(z["dates"]), "item_id": z["item_ids"], "cloud_cover": z["cloud_cover"],
        "processing_baseline": z["baseline"], "boa_offset_applied": z["boa_offset_applied"],
        "offset_removed_here": z["offset_removed_here"], "clear_fraction": clear.mean(axis=(1, 2)),
        "scl_water_km2": (scl == 6).sum(axis=(1, 2)) * px_km2, "ndwi_water_km2": water.sum(axis=(1, 2)) * px_km2,
    })


# ---------------------------------------------------------------- finance
_FF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
_FF_LICENCE = ("No licence text; free for research use, 'Copyright Eugene F. Fama and Kenneth R. French' in the file footer. "
               "Not redistributed.")


def _french_block(zipname: str) -> pd.DataFrame:
    """First data block of a Ken French CSV zip: header line starts with ',', ends at the first blank line. Percent -> decimal."""
    z = zipfile.ZipFile(download(_FF + zipname, zipname))
    lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(","))
    end = next((i for i in range(start + 1, len(lines)) if not lines[i].strip()), len(lines))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:end])), index_col=0, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df.index = pd.to_datetime(df.index.astype(str).str.strip(), format="%Y%m%d")
    df = df.astype("float64").where(lambda x: ~x.isin([-99.99, -999.0]))
    return (df / 100).rename_axis("date").reset_index()


@dataset("ff_factors", source="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
         licence=_FF_LICENCE, ship=False,
         about="Fama-French daily 3 factors (mkt_rf, smb, hml, rf) plus momentum (mom), as decimals (0.01 = 1%), from "
               "1926-07-01; mom starts 1927-01-03 so earlier rows are NaN. Missing codes -99.99/-999 became NaN. "
               "Dates are US trading days.")
def ff_factors():
    f = _french_block("F-F_Research_Data_Factors_daily_CSV.zip")
    m = _french_block("F-F_Momentum_Factor_daily_CSV.zip")
    f.columns = ["date", "mkt_rf", "smb", "hml", "rf"]
    m.columns = ["date", "mom"]
    out = f.merge(m, on="date", how="outer").sort_values("date").reset_index(drop=True)
    return out[["date", "mkt_rf", "smb", "hml", "mom", "rf"]]


@dataset("ff_industries", source="https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html",
         licence=_FF_LICENCE, ship=False,
         about="Fama-French 10 industry portfolios, daily value-weighted returns (first block of the file only), decimals. "
               "Columns nodur, durbl, manuf, enrgy, hitec, telcm, shops, hlth, utils, other. Missing codes became NaN.")
def ff_industries():
    d = _french_block("10_Industry_Portfolios_daily_CSV.zip")
    d.columns = [c.lower() for c in d.columns]
    return d


@dataset("fred_rates", source="https://fred.stlouisfed.org/",
         licence="FRED data: series from the Federal Reserve Board (DGS*, DEXMXUS) and Cboe (VIXCLS, copyrighted by Cboe); "
                 "see fred.stlouisfed.org/legal. Not redistributed.",
         ship=False,
         about="Daily FRED series, wide: dgs3mo, dgs2, dgs10 (Treasury constant maturity yields, percent), vixcls (VIX index "
               "level), dexmxus (MXN per USD). Business days with no publication are NaN (FRED '.'), nothing filled.")
def fred_rates():
    ids = ["DGS3MO", "DGS2", "DGS10", "VIXCLS", "DEXMXUS"]
    out = None
    for s in ids:
        f = _fetch(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", f"fred_{s}.csv")
        d = pd.read_csv(f, na_values=["."], parse_dates=["observation_date"])
        d.columns = ["date", s.lower()]
        out = d if out is None else out.merge(d, on="date", how="outer")
    return out.sort_values("date").reset_index(drop=True)


# ---------------------------------------------------------------- crypto
@dataset("btc_hourly", source="https://data.binance.vision/?prefix=data/spot/monthly/klines/BTCUSDT/1h/",
         licence="Binance public data archive; no licence text found on the archive, check Binance terms. Not redistributed.",
         ship=False,
         about="BTCUSDT spot 1h klines 2020-01..2025-12 from the Binance monthly archive. ts = candle open time, tz-naive UTC "
               "(2025 files use microseconds, converted). volume in BTC. Missing hours are not filled.")
def btc_hourly():
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume", "trades", "tb_base", "tb_quote", "ignore"]
    parts = []
    for y in range(2020, 2026):
        for m in range(1, 13):
            name = f"BTCUSDT-1h-{y}-{m:02d}.zip"
            f = download(f"https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1h/{name}", name)
            with zipfile.ZipFile(f) as z:
                d = pd.read_csv(z.open(z.namelist()[0]), header=None, names=cols)
            d = d[pd.to_numeric(d["open_time"], errors="coerce").notna()].copy()  # drop a header row if present
            d["open_time"] = d["open_time"].astype("int64")
            us = d["open_time"] > 10**14   # 2025 files: microseconds
            d["ts"] = pd.to_datetime(np.where(us, d["open_time"], d["open_time"] * 1000), unit="us")
            parts.append(d[["ts", "open", "high", "low", "close", "volume"]])
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("ts").reset_index(drop=True)
