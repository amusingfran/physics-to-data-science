"""Real public datasets, downloaded once and cached.

load("name")  -> DataFrame
path("name")  -> Path of a file dataset (SQLite, GeoTIFF...)
sql("SELECT ...") -> DataFrame; every tabular dataset is a table you can query by name
info()        -> table with source, licence and size
"""
from __future__ import annotations

import importlib
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, PREPARED = ROOT / "data" / "raw", ROOT / "data" / "prepared"
REGISTRY: dict[str, "Dataset"] = {}


@dataclass
class Dataset:
    name: str
    build: Callable
    source: str        # human page
    licence: str
    ship: bool         # licence allows committing the prepared file to the public repo
    about: str
    file: str | None = None   # None = parquet table; otherwise file name in data/prepared


def dataset(name, *, source, licence, ship, about, file=None):
    """Decorator. A table builder returns a DataFrame; a file builder receives the target Path and writes it."""
    def deco(fn):
        REGISTRY[name] = Dataset(name, fn, source, licence, ship, about, file)
        return fn
    return deco


def download(url: str, filename: str) -> Path:
    """Fetch url into data/raw once."""
    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / filename
    if not out.exists():
        tmp = out.with_suffix(out.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "python-course/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(out)
    return out


def _get(name) -> Dataset:
    for mod in ("tabular", "series"):
        importlib.import_module(f"coursekit.builders.{mod}")
    if name not in REGISTRY:
        raise KeyError(f"Unknown dataset {name!r}. Available: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name]


def path(name) -> Path:
    d = _get(name)
    PREPARED.mkdir(parents=True, exist_ok=True)
    out = PREPARED / (d.file or f"{name}.parquet")
    if not out.exists():
        print(f"Preparing {name} from {d.source} ...")
        if d.file:
            d.build(out)
        else:
            d.build().to_parquet(out, index=False)
    return out


def load(name) -> pd.DataFrame:
    if _get(name).file:
        raise TypeError(f"{name} is a file dataset: use path({name!r})")
    return pd.read_parquet(path(name))


def sql(query: str, **tables) -> pd.DataFrame:
    """DuckDB over the datasets named in the query, plus any DataFrames passed as keywords."""
    import duckdb
    _get("nist_gauss3") if not REGISTRY else None
    with duckdb.connect() as con:
        for k, df in tables.items():
            con.register(k, df)
        for n, d in REGISTRY.items():
            if n not in tables and not d.file and re.search(rf"\b{n}\b", query):
                con.execute(f"CREATE VIEW {n} AS SELECT * FROM read_parquet('{str(path(n)).replace(chr(39), chr(39) * 2)}')")
        return con.execute(query).df()


def info() -> pd.DataFrame:
    _get(next(iter(REGISTRY), "nist_gauss3"))
    return pd.DataFrame([{"name": d.name, "about": d.about, "licence": d.licence, "in_repo": d.ship, "source": d.source}
                         for d in sorted(REGISTRY.values(), key=lambda d: d.name)])
