---
id: "SQL"
title: SQL gym
part: industry
weeks: "3-26"
hours: 20
data: [chinook, online_retail, credit_default, bike_hourly, hydraulic]
summary: Twenty-four graded SQL queries on five real data sets, from a first GROUP BY to gaps and islands, each checked against pandas.
---

## The problem

You can read SQL after chapters 8 and 9, but writing it under time pressure is a different skill, and it is the one that technical screens test. This page is a gym: 24 queries in three levels, each on real data, each with a precise output and an automatic check. A good result is not a query that runs, but a table that matches the reference in columns and values.

Work in order within a level. Write the query in the stub, run it with the call named in the task, then run the check. Use the solution only after a real attempt, and compare it with yours: the interesting differences are usually in how the joins and the grain are chosen.

## The data

Five data sets, all used in other chapters. Chinook (the music store, 11 tables) comes through the helper below as DataFrames, so run its queries with `sql(q, **CH)`. The other four are plain tables that `sql()` finds by name: `online_retail` (a million invoice lines), `credit_default` (30,000 clients), `bike_hourly` (hourly rentals, 2011-2012) and `hydraulic` (one row per machine cycle). Run those with `sql(q)`.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
```

```python
import sqlite3

def chinook():
    """Read the eleven Chinook tables from the SQLite file into DataFrames, with real dates."""
    con = sqlite3.connect(path("chinook"))
    names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    tables = {n: pd.read_sql(f"SELECT * FROM {n}", con) for n in names}
    con.close()
    tables["Invoice"]["InvoiceDate"] = pd.to_datetime(tables["Invoice"]["InvoiceDate"])
    for col in ("BirthDate", "HireDate"):
        tables["Employee"][col] = pd.to_datetime(tables["Employee"][col])
    return tables

CH = chinook()
rt, cd, bk, hy = (load(n) for n in ["online_retail", "credit_default", "bike_hourly", "hydraulic"])
print({n: len(d) for n, d in [("online_retail", rt), ("credit_default", cd), ("bike_hourly", bk), ("hydraulic", hy)]})
```

```python hide
def run(q, **tables):
    """Run a student query and turn any DuckDB error into a short, readable message."""
    try:
        return sql(q, **tables)
    except Exception as e:
        raise AssertionError("Your query did not run: " + (str(e).strip().splitlines() or ["empty query"])[0]) from None

def same_table(got, want, ordered=False, rtol=1e-6, atol=1e-6):
    """Compare two result tables by value: any column order, any row order unless ordered=True."""
    got, want = got.copy(), want.copy()
    got.columns, want.columns = [str(c).lower() for c in got.columns], [str(c).lower() for c in want.columns]
    assert set(got.columns) == set(want.columns) and len(got.columns) == len(want.columns), \
        f"Wrong columns. Expected {list(want.columns)}, got {list(got.columns)}."
    got = got[list(want.columns)]
    assert len(got) == len(want), f"Expected {len(want)} rows, got {len(got)}."
    def norm(df):
        for c in df.columns:
            s = df[c]
            if pd.api.types.is_datetime64_any_dtype(s) or (s.dtype == object and len(s) and s.map(lambda v: hasattr(v, "year")).all()):
                df[c] = pd.to_datetime(s)
            elif pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                df[c] = s.astype(float)
        return df
    got, want = norm(got), norm(want)
    if ordered:
        got, want = got.reset_index(drop=True), want.reset_index(drop=True)
    else:
        keys = [c for c in want.columns if want[c].dtype.kind != "f"] + [c for c in want.columns if want[c].dtype.kind == "f"]
        got, want = (df.sort_values(keys, kind="stable", ignore_index=True) for df in (got, want))
    for c in want.columns:
        a, b = got[c], want[c]
        bad = ~np.isclose(a.astype(float), b, rtol=rtol, atol=atol, equal_nan=True) if b.dtype.kind == "f" else ~((a == b) | (a.isna() & b.isna()))
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise AssertionError(f"Column '{c}' differs in row {i}: your result has {a.iloc[i]!r}, expected {b.iloc[i]!r}. "
                                 f"({int(bad.sum())} of {len(bad)} rows differ{'' if ordered else '; rows were sorted before comparing'}.)")
    return True

# reference: valid sale lines of online_retail
_ok = (~rt["invoice"].str.startswith("C")) & (rt["quantity"] > 0) & (rt["price"] > 0) & rt["stock_code"].str.match(r"^[0-9]{5}")
valid = rt[_ok].assign(revenue=lambda d: d["quantity"] * d["price"], month=lambda d: d["invoice_date"].dt.to_period("M").dt.to_timestamp())
```

```python
print(f"valid sale lines: {len(valid):,} of {len(rt):,}; revenue {valid['revenue'].sum():,.2f}")
```

The checks use a hidden helper `same_table(got, want)`. It ignores column order and, unless the task says ORDER BY, row order. It compares numbers with a tolerance and tells you which column and row differ. `run(q)` runs your query and turns a database error into a short message. The data sets use DuckDB SQL. Where PostgreSQL or BigQuery differ in a way that matters here, a task says so.

## Easy

Eight warm-ups. One table, or one join, and a clear answer. If you need more than five minutes for any of them, go back to chapter 8.

**Query 1.** Chinook. Customers in Brazil: `FirstName`, `LastName`, `City`, ordered by `LastName` then `FirstName`. Run it with `sql(q_1, **CH)`.

```python exercise=SQL.1
q_1 = """-- write your query"""
```

```python check=SQL.1
got = run(q_1, **CH)
c = CH["Customer"]; want = c[c["Country"] == "Brazil"].sort_values(["LastName", "FirstName"])[["FirstName", "LastName", "City"]]
same_table(got, want, ordered=True)
print("SQL.1 correct")
```

```python solution=SQL.1
q_1 = """
SELECT FirstName, LastName, City FROM Customer WHERE Country = 'Brazil' ORDER BY LastName, FirstName
"""
```

**Query 2.** Chinook. Tracks of 10 minutes or longer (`Milliseconds >= 600000`) per genre: `genre`, `long_tracks`. Genres without such tracks are not listed. Run it with `sql(q_2, **CH)`.

```python exercise=SQL.2
q_2 = """-- write your query"""
```

```python check=SQL.2
got = run(q_2, **CH)
t = CH["Track"].merge(CH["Genre"], on="GenreId", suffixes=("", "_g")); t = t[t["Milliseconds"] >= 600000]
want = t.groupby("Name_g").size().reset_index(); want.columns = ["genre", "long_tracks"]
same_table(got, want)
print("SQL.2 correct")
```

```python solution=SQL.2
q_2 = """
SELECT g.Name AS genre, COUNT(*) AS long_tracks FROM Track t JOIN Genre g USING (GenreId) WHERE t.Milliseconds >= 600000 GROUP BY g.Name
"""
```

**Query 3.** Chinook. The five billing countries with the highest revenue (sum of `Invoice.Total`): `country`, `revenue`, highest first. Run it with `sql(q_3, **CH)`.

```python exercise=SQL.3
q_3 = """-- write your query"""
```

```python check=SQL.3
got = run(q_3, **CH)
want = CH["Invoice"].groupby("BillingCountry")["Total"].sum().nlargest(5).reset_index(); want.columns = ["country", "revenue"]
same_table(got, want, ordered=True)
print("SQL.3 correct")
```

```python solution=SQL.3
q_3 = """
SELECT BillingCountry AS country, SUM(Total) AS revenue FROM Invoice GROUP BY 1 ORDER BY revenue DESC LIMIT 5
"""
```

**Query 4.** Chinook. How many tracks were never sold? One row, one column `n_unsold`. Run it with `sql(q_4, **CH)`.

```python exercise=SQL.4
q_4 = """-- write your query"""
```

```python check=SQL.4
got = run(q_4, **CH)
want = pd.DataFrame({"n_unsold": [int((~CH["Track"]["TrackId"].isin(CH["InvoiceLine"]["TrackId"])).sum())]})
same_table(got, want)
print("SQL.4 correct")
```

```python solution=SQL.4
q_4 = """
SELECT COUNT(*) AS n_unsold FROM Track t LEFT JOIN InvoiceLine il USING (TrackId) WHERE il.InvoiceLineId IS NULL
"""
```

**Query 5.** Credit default. Clients and default rate (mean of `default`) by `sex`: `sex`, `clients`, `default_rate`. Run it with `sql(q_5)`.

```python exercise=SQL.5
q_5 = """-- write your query"""
```

```python check=SQL.5
got = run(q_5)
want = cd.groupby("sex").agg(clients=("default", "size"), default_rate=("default", "mean")).reset_index()
same_table(got, want)
print("SQL.5 correct")
```

```python solution=SQL.5
q_5 = """
SELECT sex, COUNT(*) AS clients, AVG("default") AS default_rate FROM credit_default GROUP BY sex
"""
```

**Query 6.** Credit default. Ten-year age bands (`age_band` = 20, 30, ...): `age_band`, `clients`, `default_rate`, only for bands with at least 1000 clients. Run it with `sql(q_6)`.

```python exercise=SQL.6
q_6 = """-- write your query"""
```

```python check=SQL.6
got = run(q_6)
w = cd.assign(age_band=(cd["age"] // 10) * 10).groupby("age_band").agg(clients=("default", "size"), default_rate=("default", "mean")).reset_index()
same_table(got, w[w["clients"] >= 1000])
print("SQL.6 correct")
```

```python solution=SQL.6
q_6 = """
SELECT FLOOR(age / 10) * 10 AS age_band, COUNT(*) AS clients, AVG("default") AS default_rate FROM credit_default GROUP BY 1 HAVING COUNT(*) >= 1000
"""
```

**Query 7.** Bike sharing. Total rentals (`cnt`) per year: `year` (2011 for `yr = 0`, 2012 for `yr = 1`), `rentals`. Run it with `sql(q_7)`.

```python exercise=SQL.7
q_7 = """-- write your query"""
```

```python check=SQL.7
got = run(q_7)
want = bk.assign(year=2011 + bk["yr"]).groupby("year")["cnt"].sum().reset_index(); want.columns = ["year", "rentals"]
same_table(got, want)
print("SQL.7 correct")
```

```python solution=SQL.7
q_7 = """
SELECT 2011 + yr AS year, SUM(cnt) AS rentals FROM bike_hourly GROUP BY yr
"""
```

**Query 8.** Hydraulic rig. Cycles and mean of `ps1_mean` by valve condition (`valve`): `valve`, `cycles`, `avg_ps1`. Run it with `sql(q_8)`.

```python exercise=SQL.8
q_8 = """-- write your query"""
```

```python check=SQL.8
got = run(q_8)
want = hy.groupby("valve").agg(cycles=("cycle", "size"), avg_ps1=("ps1_mean", "mean")).reset_index()
same_table(got, want)
print("SQL.8 correct")
```

```python solution=SQL.8
q_8 = """
SELECT valve, COUNT(*) AS cycles, AVG(ps1_mean) AS avg_ps1 FROM hydraulic GROUP BY valve
"""
```

## Medium

Joins that can multiply rows, CASE, conditional aggregates and reconciliation. Several tasks ask you to define a clean set of lines first: do it in a CTE, as in chapter 9. Dialects: `COUNT(*) FILTER (WHERE ...)` is `COUNTIF(...)` in BigQuery, and `regexp_matches` is `~` in PostgreSQL and `REGEXP_CONTAINS` in BigQuery.

**Query 9.** Chinook. Revenue per genre (invoice lines through `Track` and `Genre`): `genre`, `revenue`. Reconcile it: the column must sum to 2328.60. Run it with `sql(q_9, **CH)`.

```python exercise=SQL.9
q_9 = """-- write your query"""
```

```python check=SQL.9
got = run(q_9, **CH)
m = CH["InvoiceLine"].merge(CH["Track"], on="TrackId").merge(CH["Genre"], on="GenreId", suffixes=("", "_g"))
want = m.assign(a=m["UnitPrice_x"] * m["Quantity"]).groupby("Name_g")["a"].sum().reset_index(); want.columns = ["genre", "revenue"]
same_table(got, want); assert abs(got["revenue"].sum() - 2328.60) < 0.01, "revenue per genre must add up to 2328.60"
print("SQL.9 correct")
```

```python solution=SQL.9
q_9 = """
SELECT g.Name AS genre, SUM(il.UnitPrice * il.Quantity) AS revenue FROM InvoiceLine il JOIN Track t USING (TrackId) JOIN Genre g USING (GenreId) GROUP BY g.Name
"""
```

**Query 10.** Chinook. For each sales support rep (`Customer.SupportRepId` joined to `Employee`): `employee` (first and last name joined by one space), `customers` (distinct), `revenue` (sum of `Invoice.Total`). Beware of fan-out. Run it with `sql(q_10, **CH)`.

```python exercise=SQL.10
q_10 = """-- write your query"""
```

```python check=SQL.10
got = run(q_10, **CH)
m = CH["Invoice"].merge(CH["Customer"], on="CustomerId").merge(CH["Employee"], left_on="SupportRepId", right_on="EmployeeId", suffixes=("", "_e"))
m["employee"] = m["FirstName_e"] + " " + m["LastName_e"]
want = m.groupby("employee").agg(customers=("CustomerId", "nunique"), revenue=("Total", "sum")).reset_index()
same_table(got, want)
print("SQL.10 correct")
```

```python solution=SQL.10
q_10 = """
SELECT e.FirstName || ' ' || e.LastName AS employee, COUNT(DISTINCT c.CustomerId) AS customers, SUM(i.Total) AS revenue FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId JOIN Invoice i ON i.CustomerId = c.CustomerId GROUP BY 1
"""
```

**Query 11.** Online retail. Define a valid sale line as: invoice not starting with `C`, `quantity > 0`, `price > 0`, and a stock code starting with five digits. Monthly revenue (quantity times price) of valid lines: `month` (first day of the month), `revenue`. Run it with `sql(q_11)`.

```python exercise=SQL.11
q_11 = """-- write your query"""
```

```python check=SQL.11
got = run(q_11)
want = valid.groupby("month")["revenue"].sum().reset_index()
same_table(got, want, rtol=1e-6, atol=0.01)
print("SQL.11 correct")
```

```python solution=SQL.11
q_11 = """
SELECT date_trunc('month', invoice_date) AS month, SUM(quantity * price) AS revenue FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') GROUP BY 1
"""
```

**Query 12.** Online retail, valid lines as in the previous task. Among valid lines with a customer id, the share of revenue that comes from the ten customers with the highest revenue. One row, one column `top10_share`. Run it with `sql(q_12)`.

```python exercise=SQL.12
q_12 = """-- write your query"""
```

```python check=SQL.12
got = run(q_12)
r = valid[valid["customer_id"].notna()].groupby("customer_id")["revenue"].sum()
want = pd.DataFrame({"top10_share": [r.nlargest(10).sum() / r.sum()]})
same_table(got, want, rtol=1e-6, atol=1e-6)
print("SQL.12 correct")
```

```python solution=SQL.12
q_12 = """
WITH c AS (SELECT customer_id, SUM(quantity * price) AS rev FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') AND customer_id IS NOT NULL GROUP BY 1) SELECT (SELECT SUM(rev) FROM (SELECT rev FROM c ORDER BY rev DESC LIMIT 10)) / SUM(rev) AS top10_share FROM c
"""
```

**Query 13.** Credit default. Group `pay_1` into `on_time` (at most 0), `late_1_2` (1 or 2) and `late_3_plus` (3 or more): `status`, `clients`, `default_rate`. Run it with `sql(q_13)`.

```python exercise=SQL.13
q_13 = """-- write your query"""
```

```python check=SQL.13
got = run(q_13)
st = np.where(cd["pay_1"] <= 0, "on_time", np.where(cd["pay_1"] <= 2, "late_1_2", "late_3_plus"))
want = cd.groupby(st).agg(clients=("default", "size"), default_rate=("default", "mean")).reset_index(); want.columns = ["status", "clients", "default_rate"]
same_table(got, want)
print("SQL.13 correct")
```

```python solution=SQL.13
q_13 = """
SELECT CASE WHEN pay_1 <= 0 THEN 'on_time' WHEN pay_1 <= 2 THEN 'late_1_2' ELSE 'late_3_plus' END AS status, COUNT(*) AS clients, AVG("default") AS default_rate FROM credit_default GROUP BY 1
"""
```

**Query 14.** Bike sharing. Mean hourly rentals by hour of day: `hr`, `workday_avg` (working days, `workingday = 1`), `other_avg` (all other days). One row per hour, 24 rows. Run it with `sql(q_14)`.

```python exercise=SQL.14
q_14 = """-- write your query"""
```

```python check=SQL.14
got = run(q_14)
want = pd.DataFrame({"workday_avg": bk[bk["workingday"] == 1].groupby("hr")["cnt"].mean(), "other_avg": bk[bk["workingday"] == 0].groupby("hr")["cnt"].mean()}).reset_index()
same_table(got, want)
print("SQL.14 correct")
```

```python solution=SQL.14
q_14 = """
SELECT hr, AVG(cnt) FILTER (WHERE workingday = 1) AS workday_avg, AVG(cnt) FILTER (WHERE workingday = 0) AS other_avg FROM bike_hourly GROUP BY hr
"""
```

**Query 15.** Hydraulic rig. The correlation between `ps1_mean` and `eps1_mean` inside each valve condition: `valve`, `corr`. Run it with `sql(q_15)`.

```python exercise=SQL.15
q_15 = """-- write your query"""
```

```python check=SQL.15
got = run(q_15)
want = hy.groupby("valve").apply(lambda d: d["ps1_mean"].corr(d["eps1_mean"]), include_groups=False).reset_index(); want.columns = ["valve", "corr"]
same_table(got, want, rtol=1e-6, atol=1e-6)
print("SQL.15 correct")
```

```python solution=SQL.15
q_15 = """
SELECT valve, corr(ps1_mean, eps1_mean) AS corr FROM hydraulic GROUP BY valve
"""
```

**Query 16.** Chinook. Customers who bought tracks of more than 5 different genres: `CustomerId`, `n_genres`. Run it with `sql(q_16, **CH)`.

```python exercise=SQL.16
q_16 = """-- write your query"""
```

```python check=SQL.16
got = run(q_16, **CH)
m = CH["Invoice"].merge(CH["InvoiceLine"], on="InvoiceId").merge(CH["Track"], on="TrackId")
w = m.groupby("CustomerId")["GenreId"].nunique().reset_index(); w.columns = ["CustomerId", "n_genres"]
want = w[w["n_genres"] > 5]; assert len(want) > 0
same_table(got, want)
print("SQL.16 correct")
```

```python solution=SQL.16
q_16 = """
SELECT i.CustomerId, COUNT(DISTINCT t.GenreId) AS n_genres FROM Invoice i JOIN InvoiceLine il USING (InvoiceId) JOIN Track t USING (TrackId) GROUP BY i.CustomerId HAVING COUNT(DISTINCT t.GenreId) > 5
"""
```

## Interview level

The queries that interviewers ask: top n per group, gaps and islands, running totals, retention, median, sessionisation, deduplication and month over month. Each has a pandas check that you should be able to write too. Dialects: the median is `percentile_cont(0.5) WITHIN GROUP (ORDER BY x)` in PostgreSQL and `PERCENTILE_CONT(x, 0.5) OVER ()` in BigQuery, and `INTERVAL 30 DAY` arithmetic on timestamps becomes `TIMESTAMP_DIFF` in BigQuery.

**Query 17.** Top n per group. Chinook. The three customers with the highest total spend (sum of `Invoice.Total`) in each customer country (`Customer.Country`). Columns `country`, `CustomerId`, `spend`. Countries with fewer than three customers show all of them. Break ties by the lower `CustomerId`. Run it with `sql(q_17, **CH)`.

```python exercise=SQL.17
q_17 = """-- write your query"""
```

```python check=SQL.17
got = run(q_17, **CH)
m = CH["Invoice"].merge(CH["Customer"][["CustomerId", "Country"]], on="CustomerId")
s = m.groupby(["Country", "CustomerId"])["Total"].sum().reset_index(); s["r"] = s["Total"].round(2)
want = s.sort_values(["Country", "r", "CustomerId"], ascending=[True, False, True]).groupby("Country").head(3)[["Country", "CustomerId", "Total"]]
want.columns = ["country", "CustomerId", "spend"]
same_table(got, want)
print("SQL.17 correct")
```

```python solution=SQL.17
q_17 = """
WITH s AS (SELECT c.Country AS country, c.CustomerId, SUM(i.Total) AS spend FROM Customer c JOIN Invoice i USING (CustomerId) GROUP BY 1, 2), r AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY country ORDER BY ROUND(spend, 2) DESC, CustomerId) AS rn FROM s) SELECT country, CustomerId, spend FROM r WHERE rn <= 3
"""
```

**Query 18.** Gaps and islands. Hydraulic rig, cycles in order. A run is a maximal block of consecutive cycles with the same `valve` value. Columns `valve`, `first_cycle`, `last_cycle`, `cycles` (length of the run), one row per run. Run it with `sql(q_18)`.

```python exercise=SQL.18
q_18 = """-- write your query"""
```

```python check=SQL.18
got = run(q_18)
h = hy.sort_values("cycle"); grp = (h["valve"] != h["valve"].shift()).cumsum()
want = h.groupby(grp).agg(valve=("valve", "first"), first_cycle=("cycle", "min"), last_cycle=("cycle", "max"), cycles=("cycle", "size")).reset_index(drop=True)
assert len(want) > 1
same_table(got, want)
print("SQL.18 correct")
```

```python solution=SQL.18
q_18 = """
WITH g AS (SELECT cycle, valve, cycle - ROW_NUMBER() OVER (PARTITION BY valve ORDER BY cycle) AS grp FROM hydraulic) SELECT valve, MIN(cycle) AS first_cycle, MAX(cycle) AS last_cycle, COUNT(*) AS cycles FROM g GROUP BY valve, grp
"""
```

**Query 19.** Running total. Online retail, valid lines as defined above. `month`, `revenue`, `cumulative` (running total of revenue up to and including the month), ordered by month. Run it with `sql(q_19)`.

```python exercise=SQL.19
q_19 = """-- write your query"""
```

```python check=SQL.19
got = run(q_19)
want = valid.groupby("month")["revenue"].sum().reset_index(); want["cumulative"] = want["revenue"].cumsum()
same_table(got, want, ordered=True, atol=0.01)
print("SQL.19 correct")
```

```python solution=SQL.19
q_19 = """
WITH m AS (SELECT date_trunc('month', invoice_date) AS month, SUM(quantity * price) AS revenue FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') GROUP BY 1) SELECT month, revenue, SUM(revenue) OVER (ORDER BY month) AS cumulative FROM m ORDER BY month
"""
```

**Query 20.** Retention. Online retail, valid lines with a customer id. A customer's cohort is the month of their first valid purchase. For every cohort except the last month in the data: `cohort` (first day of the month), `cohort_size`, `returned` (customers who bought again in the next calendar month) and `rate` (returned / cohort_size). Run it with `sql(q_20)`.

```python exercise=SQL.20
q_20 = """-- write your query"""
```

```python check=SQL.20
got = run(q_20)
v = valid[valid["customer_id"].notna()][["customer_id", "month"]].drop_duplicates()
first = v.groupby("customer_id")["month"].min().rename("cohort")
v = v.join(first, on="customer_id")
nxt = v[v["month"] == v["cohort"] + pd.DateOffset(months=1)].groupby("cohort").size().rename("returned")
want = first.groupby(first).size().rename("cohort_size").to_frame().join(nxt).fillna({"returned": 0}).reset_index(names="cohort")
want = want[want["cohort"] < v["month"].max()]; want["rate"] = want["returned"] / want["cohort_size"]
same_table(got, want)
print("SQL.20 correct")
```

```python solution=SQL.20
q_20 = """
WITH a AS (SELECT customer_id, date_trunc('month', invoice_date) AS m FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') AND customer_id IS NOT NULL GROUP BY 1, 2), f AS (SELECT customer_id, MIN(m) AS cohort FROM a GROUP BY 1) SELECT f.cohort, COUNT(*) AS cohort_size, COUNT(a2.customer_id) AS returned, COUNT(a2.customer_id) * 1.0 / COUNT(*) AS rate FROM f LEFT JOIN a a2 ON a2.customer_id = f.customer_id AND a2.m = f.cohort + INTERVAL 1 MONTH WHERE f.cohort < (SELECT MAX(m) FROM a) GROUP BY f.cohort
"""
```

**Query 21.** Median. Credit default. The median `limit_bal` by `education`: `education`, `median_limit`. Run it with `sql(q_21)`.

```python exercise=SQL.21
q_21 = """-- write your query"""
```

```python check=SQL.21
got = run(q_21)
want = cd.groupby("education")["limit_bal"].median().reset_index(); want.columns = ["education", "median_limit"]
same_table(got, want)
print("SQL.21 correct")
```

```python solution=SQL.21
q_21 = """
SELECT education, quantile_cont(limit_bal, 0.5) AS median_limit FROM credit_default GROUP BY education
"""
```

**Query 22.** Sessionisation. Online retail, valid lines with a customer id. The time of an invoice is its earliest `invoice_date`. For each customer, order the invoices by time; an invoice starts a new session when it is more than 30 days after the previous invoice of that customer (the first invoice always starts one). Return customers with at least 4 sessions: `customer_id`, `sessions`. Run it with `sql(q_22)`.

```python exercise=SQL.22
q_22 = """-- write your query"""
```

```python check=SQL.22
got = run(q_22)
v = valid[valid["customer_id"].notna()].groupby(["customer_id", "invoice"])["invoice_date"].min().reset_index().sort_values(["customer_id", "invoice_date", "invoice"])
gap = v.groupby("customer_id")["invoice_date"].diff()
v["new"] = gap.isna() | (gap > pd.Timedelta(days=30))
want = v.groupby("customer_id")["new"].sum().reset_index(); want.columns = ["customer_id", "sessions"]
want = want[want["sessions"] >= 4]; assert len(want) > 0
same_table(got, want)
print("SQL.22 correct")
```

```python solution=SQL.22
q_22 = """
WITH inv AS (SELECT customer_id, invoice, MIN(invoice_date) AS t FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') AND customer_id IS NOT NULL GROUP BY 1, 2), g AS (SELECT *, t - LAG(t) OVER (PARTITION BY customer_id ORDER BY t, invoice) AS gap FROM inv) SELECT customer_id, COUNT(*) FILTER (WHERE gap IS NULL OR gap > INTERVAL 30 DAY) AS sessions FROM g GROUP BY customer_id HAVING COUNT(*) FILTER (WHERE gap IS NULL OR gap > INTERVAL 30 DAY) >= 4
"""
```

**Query 23.** Deduplication. Online retail, all lines. Lines identical in all eight columns (null equals null) are duplicates; the first copy is kept. One row: `removed_rows` (number of extra copies) and `removed_revenue` (their total quantity times price). Run it with `sql(q_23)`.

```python exercise=SQL.23
q_23 = """-- write your query"""
```

```python check=SQL.23
got = run(q_23)
d = rt.duplicated(keep="first")
want = pd.DataFrame({"removed_rows": [int(d.sum())], "removed_revenue": [(rt.loc[d, "quantity"] * rt.loc[d, "price"]).sum()]})
same_table(got, want, atol=0.01)
print("SQL.23 correct")
```

```python solution=SQL.23
q_23 = """
WITH f AS (SELECT quantity * price AS rev, ROW_NUMBER() OVER (PARTITION BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country ORDER BY invoice) AS rn FROM online_retail) SELECT COUNT(*) AS removed_rows, SUM(rev) AS removed_revenue FROM f WHERE rn > 1
"""
```

**Query 24.** Month over month. Bike sharing, rentals (`cnt`) per calendar month: `year`, `month`, `rentals`, `mom_pct` (percent change against the previous month, NULL for the first month), ordered by year and month. Run it with `sql(q_24)`.

```python exercise=SQL.24
q_24 = """-- write your query"""
```

```python check=SQL.24
got = run(q_24)
w = bk.assign(year=bk["dteday"].dt.year, month=bk["dteday"].dt.month).groupby(["year", "month"])["cnt"].sum().reset_index(); w.columns = ["year", "month", "rentals"]
w["mom_pct"] = 100 * w["rentals"].pct_change()
same_table(got, w, ordered=True)
print("SQL.24 correct")
```

```python solution=SQL.24
q_24 = """
WITH m AS (SELECT year(dteday) AS year, month(dteday) AS month, SUM(cnt) AS rentals FROM bike_hourly GROUP BY 1, 2) SELECT year, month, rentals, 100.0 * (rentals / LAG(rentals) OVER (ORDER BY year, month) - 1) AS mom_pct FROM m ORDER BY year, month
"""
```
