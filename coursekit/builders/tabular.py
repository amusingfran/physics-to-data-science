"""Tabular datasets. One builder per dataset; each returns a tidy DataFrame (or writes a file).

Rule of thumb: snake_case names, real datetimes, no index column, and no silently dropped rows.
Missing values, cancellations and duplicates are kept on purpose: cleaning them is part of the course.
"""
from __future__ import annotations

import io
import re
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import dataset, download


def _snake(name: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", str(name)).strip("_").lower()


def _snake_all(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = [_snake(c) for c in df.columns]
    return df


# --------------------------------------------------------------------------------------------
# NIST StRD nonlinear regression: Gauss3, Misra1a, Thurber
# --------------------------------------------------------------------------------------------
NIST_DAT = "https://www.itl.nist.gov/div898/strd/nls/data/LINKS/DATA/{}.dat"
NIST_PAGE = "https://www.itl.nist.gov/div898/strd/nls/data/{}.shtml"
NIST_MAIN = "https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml"
NIST_LICENCE = "Public domain (NIST Statistical Reference Datasets)"


def _nist_parse(problem: str):
    """Return (data DataFrame with y, x; certified rows) for one NIST .dat file.

    Line ranges come from the header ("Data (lines 61 to 310)" etc.), not from guessed offsets.
    """
    raw = download(NIST_DAT.format(problem), f"{problem}.dat")
    lines = raw.read_text(encoding="latin-1").splitlines()
    text = "\n".join(lines)

    def line_range(label: str) -> tuple[int, int]:
        m = re.search(rf"^\s*{label}[^\n(]*\(lines\s+(\d+)\s+to\s+(\d+)\)", text, re.M)
        if not m:
            raise ValueError(f"{problem}: no '{label}' line range in header")
        return int(m.group(1)), int(m.group(2))

    def scalar(pattern: str) -> str:
        m = re.search(pattern, text, re.M)
        if not m:
            raise ValueError(f"{problem}: header field {pattern!r} not found")
        return m.group(1)

    n_obs = int(scalar(r"Number of Observations:\s+(\d+)"))
    n_par = int(scalar(r"^\s*(\d+) Parameters"))
    res_ss = float(scalar(r"Residual Sum of Squares:\s+(\S+)"))
    res_sd = float(scalar(r"Residual Standard Deviation:\s+(\S+)"))
    dof = int(scalar(r"Degrees of Freedom:\s+(\d+)"))

    a, b = line_range("Data")
    pairs = [ln.split() for ln in lines[a - 1 : b]]
    assert all(len(p) == 2 for p in pairs), f"{problem}: data block is not two columns"
    assert len(pairs) == n_obs, f"{problem}: {len(pairs)} data lines, header says {n_obs}"
    vals = np.array(pairs, dtype=float)
    data = pd.DataFrame({"y": vals[:, 0], "x": vals[:, 1]})

    ca, cb = line_range("Certified Values")
    cert = []
    for ln in lines[ca - 1 : cb]:
        m = re.match(r"\s*b(\d+)\s*=\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*$", ln)
        if m:
            cert.append({
                "problem": problem,
                "parameter": f"b{m.group(1)}",
                "start1": float(m.group(2)),
                "start2": float(m.group(3)),
                "certified": float(m.group(4)),
                "certified_sd": float(m.group(5)),
                "residual_ss": res_ss,
                "residual_sd": res_sd,
                "dof": dof,
            })
    assert len(cert) == n_par, f"{problem}: parsed {len(cert)} parameters, header says {n_par}"
    assert dof == n_obs - n_par, f"{problem}: dof {dof} != {n_obs} - {n_par}"
    return data, cert


@dataset(
    "nist_gauss3",
    source=NIST_PAGE.format("gauss3"),
    licence=NIST_LICENCE,
    ship=True,
    about="One row per simulated observation of the NIST Gauss3 problem: a response y at predictor x, "
          "two blended Gaussian peaks on an exponential baseline with added noise.",
)
def nist_gauss3() -> pd.DataFrame:
    return _nist_parse("Gauss3")[0]


@dataset(
    "nist_misra1a",
    source=NIST_PAGE.format("misra1a"),
    licence=NIST_LICENCE,
    ship=True,
    about="One row per observation in the NIST Misra1a dental adsorption study: volume y measured at pressure x.",
)
def nist_misra1a() -> pd.DataFrame:
    return _nist_parse("Misra1a")[0]


@dataset(
    "nist_thurber",
    source=NIST_PAGE.format("thurber"),
    licence=NIST_LICENCE,
    ship=True,
    about="One row per observation in the NIST Thurber semiconductor study: electron mobility y against log density x.",
)
def nist_thurber() -> pd.DataFrame:
    return _nist_parse("Thurber")[0]


@dataset(
    "nist_certified",
    source=NIST_MAIN,
    licence=NIST_LICENCE,
    ship=True,
    about="One row per parameter of each NIST problem (Gauss3, Misra1a, Thurber), with start values, "
          "certified estimates and the certified residual summary.",
)
def nist_certified() -> pd.DataFrame:
    rows = []
    for problem in ("Gauss3", "Misra1a", "Thurber"):
        rows += _nist_parse(problem)[1]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# UCI datasets (all CC BY 4.0 on the UCI pages)
# --------------------------------------------------------------------------------------------
UCI = "https://archive.ics.uci.edu/static/public/{}/{}.zip"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/{}/{}"
UCI_LICENCE = "CC BY 4.0 (UCI Machine Learning Repository)"


@dataset(
    "magic",
    source=UCI_PAGE.format(159, "magic+gamma+telescope"),
    licence=UCI_LICENCE,
    ship=True,
    about="One row per simulated telescope event, with ten image-shape features and is_gamma (1 gamma signal, 0 hadron background).",
)
def magic() -> pd.DataFrame:
    cols = ["f_length", "f_width", "f_size", "f_conc", "f_conc1", "f_asym",
            "f_m3_long", "f_m3_trans", "f_alpha", "f_dist"]
    with zipfile.ZipFile(download(UCI.format(159, "magic+gamma+telescope"), "magic.zip")) as zf:
        df = pd.read_csv(zf.open("magic04.data"), header=None, names=cols + ["class"])
    df["is_gamma"] = (df.pop("class") == "g").astype("int64")
    return df


@dataset(
    "credit_default",
    source=UCI_PAGE.format(350, "default+of+credit+card+clients"),
    licence=UCI_LICENCE,
    ship=True,
    about="One row per credit card client, with demographics, six months of repayment status, bills and payments, and whether they defaulted next month.",
)
def credit_default() -> pd.DataFrame:
    with zipfile.ZipFile(download(UCI.format(350, "default+of+credit+card+clients"), "credit.zip")) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".xls"))
        df = pd.read_excel(io.BytesIO(zf.read(name)), header=1, engine="xlrd")
    df = _snake_all(df).rename(columns={"default_payment_next_month": "default", "pay_0": "pay_1"})
    return df


@dataset(
    "online_retail",
    source=UCI_PAGE.format(502, "online+retail+ii"),
    licence=UCI_LICENCE,
    ship=True,
    about="One row per line item on a customer invoice from a UK online retailer, including cancelled invoices (invoice starts with C).",
)
def online_retail() -> pd.DataFrame:
    with zipfile.ZipFile(download(UCI.format(502, "online+retail+ii"), "retail.zip")) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".xlsx"))
        sheets = pd.read_excel(io.BytesIO(zf.read(name)), sheet_name=None,
                               dtype={"Invoice": str, "StockCode": str, "Description": str})
    df = pd.concat(list(sheets.values()), ignore_index=True)
    df = df.rename(columns={"Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
                            "Quantity": "quantity", "InvoiceDate": "invoice_date", "Price": "price",
                            "Customer ID": "customer_id", "Country": "country"})
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["customer_id"] = pd.to_numeric(df["customer_id"]).astype("Int64")  # raises if not whole numbers
    return df[["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country"]]


# ---- hydraulic test rig ----
HYD_ZIP = UCI.format(447, "condition+monitoring+of+hydraulic+systems")
HYD_PAGE = UCI_PAGE.format(447, "condition+monitoring+of+hydraulic+systems")
HYD_SENSORS = {  # samples per 60 s cycle
    "CE": 60, "CP": 60, "SE": 60, "TS1": 60, "TS2": 60, "TS3": 60, "TS4": 60, "VS1": 60,
    "FS1": 600, "FS2": 600,
    "PS1": 6000, "PS2": 6000, "PS3": 6000, "PS4": 6000, "PS5": 6000, "PS6": 6000, "EPS1": 6000,
}


def _hyd_matrix(zf: zipfile.ZipFile, sensor: str) -> np.ndarray:
    arr = pd.read_csv(io.BytesIO(zf.read(f"{sensor}.txt")), sep="\t", header=None).to_numpy(dtype=float)
    assert arr.shape == (2205, HYD_SENSORS[sensor]), (sensor, arr.shape)
    return arr


@dataset(
    "hydraulic",
    source=HYD_PAGE,
    licence=UCI_LICENCE,
    ship=True,
    about="One row per 60-second operating cycle of a hydraulic test rig, with summary statistics and slope of every sensor plus the cooler, valve, pump, accumulator and stability labels.",
)
def hydraulic() -> pd.DataFrame:
    with zipfile.ZipFile(download(HYD_ZIP, "hydraulic.zip")) as zf:
        prof = pd.read_csv(io.BytesIO(zf.read("profile.txt")), sep="\t", header=None,
                           names=["cooler", "valve", "pump_leak", "accumulator", "stable"])
        assert len(prof) == 2205
        out = {"cycle": np.arange(1, len(prof) + 1)}  # cycles counted from 1
        out.update({c: prof[c].to_numpy() for c in prof.columns})
        for sensor in HYD_SENSORS:
            arr = _hyd_matrix(zf, sensor)
            n = arr.shape[1]
            t = np.arange(n) * (60.0 / n)           # seconds within the cycle
            tc = t - t.mean()
            s = sensor.lower()
            out[f"{s}_mean"] = arr.mean(axis=1)
            out[f"{s}_std"] = arr.std(axis=1, ddof=1)
            out[f"{s}_min"] = arr.min(axis=1)
            out[f"{s}_max"] = arr.max(axis=1)
            out[f"{s}_slope"] = (arr @ tc) / (tc @ tc)  # least-squares slope, units per second
            del arr
    return pd.DataFrame(out)


@dataset(
    "hydraulic_ps1",
    source=HYD_PAGE,
    licence=UCI_LICENCE,
    ship=True,
    about="One row per 0.1-second sample of pressure sensor PS1 for every 20th 60-second cycle, after averaging down to 10 Hz.",
)
def hydraulic_ps1() -> pd.DataFrame:
    with zipfile.ZipFile(download(HYD_ZIP, "hydraulic.zip")) as zf:
        ps1 = _hyd_matrix(zf, "PS1")
    cyc = np.arange(1, ps1.shape[0] + 1)
    keep = cyc % 20 == 0
    sel = ps1[keep]                                   # (cycles, 6000) at 100 Hz
    down = sel.reshape(sel.shape[0], -1, 10).mean(axis=2)  # (cycles, 600) at 10 Hz
    n = down.shape[1]
    return pd.DataFrame({
        "cycle": np.repeat(cyc[keep], n),
        "t": np.round(np.tile(np.arange(n) / 10.0, sel.shape[0]), 1),
        "ps1": down.ravel(),
    })


@dataset(
    "bike_hourly",
    source=UCI_PAGE.format(275, "bike+sharing+dataset"),
    licence=UCI_LICENCE,
    ship=True,
    about="One row per hour of bike rentals in the Capital Bikeshare system in Washington D.C. (2011-2012), with weather, calendar and rental counts.",
)
def bike_hourly() -> pd.DataFrame:
    with zipfile.ZipFile(download(UCI.format(275, "bike+sharing+dataset"), "bike.zip")) as zf:
        df = pd.read_csv(zf.open("hour.csv"))
    df["dteday"] = pd.to_datetime(df["dteday"], format="%Y-%m-%d")
    return df


@dataset(
    "secom",
    source=UCI_PAGE.format(179, "secom"),
    licence=UCI_LICENCE,
    ship=True,
    about="One row per semiconductor production entity, with 590 process sensor readings (some missing), a fail flag and a timestamp.",
)
def secom() -> pd.DataFrame:
    feats = [f"f{i:03d}" for i in range(590)]
    with zipfile.ZipFile(download(UCI.format(179, "secom"), "secom.zip")) as zf:
        X = pd.read_csv(zf.open("secom.data"), sep=r"\s+", header=None, names=feats)
        labels = zf.read("secom_labels.data").decode().splitlines()
    assert len(labels) == len(X) == 1567
    lab = [ln.split(None, 1)[0] for ln in labels]
    ts = [ln.split('"')[1] for ln in labels]
    return X.assign(
        fail=(np.array(lab, dtype=int) == 1).astype("int64"),
        timestamp=pd.to_datetime(ts, format="%d/%m/%Y %H:%M:%S"),
    )


@dataset(
    "steel_energy",
    source=UCI_PAGE.format(851, "steel+industry+energy+consumption"),
    licence=UCI_LICENCE,
    ship=True,
    about="One row per 15-minute interval of electricity use at a steel plant, with energy, reactive power, power factor and load-type readings.",
)
def steel_energy() -> pd.DataFrame:
    with zipfile.ZipFile(download(UCI.format(851, "steel+industry+energy+consumption"), "steel.zip")) as zf:
        df = pd.read_csv(zf.open("Steel_industry_data.csv"), encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")  # day first
    df = df.rename(columns={"WeekStatus": "week_status", "NSM": "nsm"})
    return _snake_all(df)


# --------------------------------------------------------------------------------------------
# Marketing e-mail experiment (Hillstrom, 2008)
# --------------------------------------------------------------------------------------------
@dataset(
    "hillstrom",
    source="https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html",
    licence="Free to use, no explicit licence",
    ship=False,
    about="One row per customer in a randomised e-mail marketing experiment, with pre-treatment history, the e-mail segment assigned, and the visit, conversion and spend outcomes.",
)
def hillstrom() -> pd.DataFrame:
    url = ("http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_"
           "DataMiningChallenge_2008.03.20.csv")
    return pd.read_csv(download(url, "hillstrom.csv"))


# --------------------------------------------------------------------------------------------
# Card fraud and motor insurance (OpenML)
# --------------------------------------------------------------------------------------------
@dataset(
    "card_fraud",
    source="https://www.openml.org/d/1597",
    licence="OpenML licence 'Public' (no explicit open licence)",
    ship=False,
    about="One row per credit card transaction from September 2013, with 28 PCA features, the amount, elapsed time and a fraud label.",
)
def card_fraud() -> pd.DataFrame:
    df = pd.read_parquet(download("https://data.openml.org/datasets/0000/1597/dataset_1597.pq", "card_fraud.pq"))
    df = _snake_all(df)
    df["class"] = df["class"].astype("int64")  # 1 = fraud, stored as a category in the OpenML parquet
    return df


@dataset(
    "motor_freq",
    source="https://www.openml.org/d/41214",
    licence="CC0 (OpenML)",
    ship=True,
    about="One row per motor third-party liability policy, with rating factors, exposure and the number of claims.",
)
def motor_freq() -> pd.DataFrame:
    df = pd.read_parquet(download("https://data.openml.org/datasets/0004/41214/dataset_41214.pq", "motor_freq.pq"))
    df = df.rename(columns={"IDpol": "id_pol", "ClaimNb": "claim_nb", "Exposure": "exposure", "Area": "area",
                            "VehPower": "veh_power", "VehAge": "veh_age", "DrivAge": "driv_age",
                            "BonusMalus": "bonus_malus", "VehBrand": "veh_brand", "VehGas": "veh_gas",
                            "Density": "density", "Region": "region"})
    df["id_pol"] = df["id_pol"].astype("int64")
    return df


@dataset(
    "motor_sev",
    source="https://www.openml.org/d/41215",
    licence="CC0 (OpenML)",
    ship=True,
    about="One row per motor insurance claim with its amount; id_pol links it to the policy in motor_freq.",
)
def motor_sev() -> pd.DataFrame:
    df = pd.read_parquet(download("https://data.openml.org/datasets/0004/41215/dataset_41215.pq", "motor_sev.pq"))
    return df.rename(columns={"IDpol": "id_pol", "ClaimAmount": "claim_amount"})


# --------------------------------------------------------------------------------------------
# Chinook sample database (file dataset: the builder writes the SQLite file itself)
# --------------------------------------------------------------------------------------------
@dataset(
    "chinook",
    file="chinook.sqlite",
    source="https://github.com/lerocha/chinook-database",
    licence="MIT",
    ship=True,
    about="The Chinook sample music-store database as one SQLite file: artists, albums, tracks, customers, employees and invoices as separate tables.",
)
def chinook(out: Path) -> None:
    shutil.copyfile(download("https://raw.githubusercontent.com/lerocha/chinook-database/master/"
                             "ChinookDatabase/DataSources/Chinook_Sqlite.sqlite", "chinook.sqlite"), out)


@dataset("cern_dimuon", source="https://opendata.cern.ch/record/545", licence="CC0 (CMS Open Data)", ship=True,
         about="One proton collision recorded by CMS in 2011 with two muons; m is the pair's invariant mass in GeV.")
def cern_dimuon():
    # The CERN portal is often down, so this reads the copy kept by the CMS open-data education team.
    f = download("https://raw.githubusercontent.com/cms-opendata-education/cms-jupyter-materials-english/master/Data/Dimuon_DoubleMu.csv",
                 "Dimuon_DoubleMu.csv")
    df = pd.read_csv(f)
    df.columns = [c.strip().lower() for c in df.columns]
    return df
