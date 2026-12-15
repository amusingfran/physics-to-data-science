---
id: "08"
title: "SQL I: one shop, eleven tables"
part: industry
weeks: "7"
hours: 22
data: [chinook]
summary: Answer business questions from a relational database with SELECT, joins, CASE, subqueries and CTEs, and reconcile every total.
---

## The problem

Chinook is a small online music store. Its owner has a database of eleven tables and three questions before the next round of licence renewals. Which countries pay the bills? Which genres earn the money? How much of the catalogue has never sold a single track? Each answer is a number that someone will act on: where to advertise, which labels to keep paying, what to drop.

The numbers must also agree with the till. The invoice header says one total, the invoice lines say another, and a join written carelessly can make revenue nine times too large without raising an error. In this chapter you will write SQL for these questions, compare each result with pandas, and reconcile every total before you trust it.

## The data

Chinook ships as one SQLite file with eleven tables: `Artist`, `Album`, `Track`, `Genre`, `MediaType`, `Playlist`, `PlaylistTrack`, `Customer`, `Employee`, `Invoice` and `InvoiceLine`. A row of `InvoiceLine` is one track bought on one invoice, a row of `Invoice` is one purchase with its total, and the other tables describe tracks, people and playlists. The tables link through numeric keys such as `TrackId` and `CustomerId`.

DuckDB can attach a SQLite file directly, but that needs a download of an extension, so the course takes a shorter route. One helper reads each table into a DataFrame, and `sql()` then lets you query the DataFrames by name:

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
print({name: len(t) for name, t in CH.items()})
```

The `**CH` in every query expands the dictionary into keyword arguments, so `Customer`, `Invoice` and the rest are visible as tables. SQLite stores dates as text; the helper converts them so that date functions work. A first look at one table:

```python
sql("SELECT * FROM Customer LIMIT 3", **CH)
```

The helper below, folded away, compares two result tables for the exercises: it ignores column and row order unless a task asks for an ORDER BY, and it tolerates floating-point noise.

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
```

Before any analysis, count what is there. These two queries give the size of the sales data and its known gaps.

```python
sql("""
SELECT COUNT(*) AS invoices, COUNT(DISTINCT CustomerId) AS customers,
       MIN(InvoiceDate) AS first_day, MAX(InvoiceDate) AS last_day, SUM(Total) AS revenue
FROM Invoice
""", **CH)
```

```python
sql("""
SELECT COUNT(*) AS tracks, COUNT(Composer) AS with_composer,
       (SELECT COUNT(*) FROM Customer) AS customers, (SELECT COUNT(Company) FROM Customer) AS with_company,
       (SELECT COUNT(State) FROM Customer) AS with_state,
       (SELECT COUNT(DISTINCT Quantity) FROM InvoiceLine) AS distinct_quantities
FROM Track
""", **CH)
```

The store has 412 invoices from 59 customers, between 2021-01-01 and 2025-12-22, adding up to 2328.60 dollars. That figure is the one every later total must hit. The dirt is mild and typical. The composer is missing for 977 of 3503 tracks, only 10 of 59 customers have a company, and `State` is filled for 30 customers because most countries have no states. Every invoice line has quantity 1, so a line is one unit. This version of the file also has its dates shifted to 2021-2025; the original Chinook dates are from 2009 to 2013, so do not compare with older tutorials.

## From SELECT to HAVING

A query is written in one order and evaluated in another. You write `SELECT ... FROM ... WHERE ... GROUP BY ... HAVING ... ORDER BY ... LIMIT`. The engine evaluates `FROM` (and joins) first, then `WHERE` on single rows, then `GROUP BY`, then `HAVING` on the groups, then `SELECT`, `ORDER BY` and `LIMIT`. This explains three common errors: `WHERE` cannot use an aggregate because no groups exist yet, `HAVING` is where you filter on aggregates, and a column alias from `SELECT` can be used in `ORDER BY` but not in `WHERE`.

Revenue by billing country is the first question, and pandas gives the same table with `groupby`:

```python
sql("""
SELECT BillingCountry AS country, COUNT(*) AS invoices, SUM(Total) AS revenue
FROM Invoice
GROUP BY BillingCountry
ORDER BY revenue DESC
LIMIT 6
""", **CH)
```

```python
inv = CH["Invoice"]
by_country = (inv.groupby("BillingCountry")
                  .agg(invoices=("InvoiceId", "size"), revenue=("Total", "sum"))
                  .sort_values("revenue", ascending=False).head(6))
by_country
```

The two tables agree: the USA brings 523.06 dollars from 91 invoices, followed by Canada (303.96), France (195.10), Brazil (190.10), Germany (156.48) and the United Kingdom (112.86). The USA has 22% of the revenue (figure below). Now the same question for 2024 and later, keeping only countries with at least 8 invoices. `WHERE` removes the old invoices before grouping, `HAVING` removes the small countries after:

```python
sql("""
SELECT BillingCountry AS country, COUNT(*) AS invoices, SUM(Total) AS revenue
FROM Invoice
WHERE InvoiceDate >= DATE '2024-01-01'
GROUP BY BillingCountry
HAVING COUNT(*) >= 8
ORDER BY revenue DESC
""", **CH)
```

Germany, fifth in the full period, drops out because it has fewer than 8 invoices in 2024-2025.

::: note Dialects
`LIMIT 6` is DuckDB, PostgreSQL and BigQuery; SQL Server writes `SELECT TOP 6`. `DATE '2024-01-01'` works in all three. Counting with a condition is `COUNT(*) FILTER (WHERE ...)` in DuckDB and PostgreSQL and `COUNTIF(...)` in BigQuery.
:::

```python hide
top = sql("""
SELECT BillingCountry AS country, SUM(Total) AS revenue
FROM Invoice GROUP BY 1 ORDER BY revenue DESC LIMIT 10
""", **CH)
fig, ax = plt.subplots()
ax.barh(top["country"][::-1], top["revenue"][::-1], color=C.blue)
ax.set_xlabel("Revenue 2021-2025 (USD)")
ax.set_title(f"The USA brings {top['revenue'].iloc[0] / inv['Total'].sum():.0%} of all revenue")
plt.show()
```

## Joins, and the fan-out trap

To get revenue by genre you must walk from the sale to the genre: `InvoiceLine` to `Track` to `Genre`. Every `JOIN ... ON` glues rows whose keys match. An inner join keeps only matches, a `LEFT JOIN` keeps every row of the left table and fills NULL where nothing matches. `USING (col)` is a shorthand when both tables name the key the same way.

```python
sql("""
SELECT g.Name AS genre, SUM(il.UnitPrice * il.Quantity) AS revenue, COUNT(DISTINCT t.TrackId) AS tracks_sold
FROM InvoiceLine il
JOIN Track t ON t.TrackId = il.TrackId
JOIN Genre g ON g.GenreId = t.GenreId
GROUP BY g.Name
ORDER BY revenue DESC
LIMIT 5
""", **CH)
```

Rock earns 826.65 dollars from 745 different tracks, Latin 382.14, Metal 261.36, Alternative and Punk 241.56, and TV Shows 93.53 from only 43 tracks. A table like this is only useful if it adds up. Three independent totals should be equal: the sum of the invoice headers, the sum of the invoice lines and the sum over genres.

```python
by_genre = sql("""
SELECT g.Name AS genre, SUM(il.UnitPrice * il.Quantity) AS revenue
FROM InvoiceLine il JOIN Track t USING (TrackId) JOIN Genre g USING (GenreId)
GROUP BY g.Name
""", **CH)
total_header = CH["Invoice"]["Total"].sum()
total_lines = (CH["InvoiceLine"]["UnitPrice"] * CH["InvoiceLine"]["Quantity"]).sum()
print(f"invoice headers {total_header:.2f} | invoice lines {total_lines:.2f} | sum over genres {by_genre['revenue'].sum():.2f}")
assert np.isclose(total_header, total_lines) and np.isclose(total_header, by_genre["revenue"].sum())
```

All three are 2328.60, and the assertion would stop the chapter if they were not. Now the failure that this check exists to catch. An invoice header has one `Total`, and an invoice has several lines. Joining the two repeats the header total once per line, so summing it counts each invoice as many times as it has lines. This is the fan-out:

```python
sql("""
SELECT SUM(i.Total) AS naive_revenue, COUNT(*) AS rows_after_join
FROM Invoice i
JOIN InvoiceLine il ON il.InvoiceId = i.InvoiceId
""", **CH)
```

The query returns 20848.62 dollars on 2240 rows: almost nine times the true 2328.60, with no error and a plausible-looking number. The rule is to ask what one row of the joined result is. After this join it is one invoice line, so only line-level amounts can be summed. A second example hides in a join that looks harmless. A track can be on several playlists, so joining lines to `PlaylistTrack` multiplies them:

```python
sql("""
SELECT COUNT(*) AS rows_after_join, SUM(il.UnitPrice * il.Quantity) AS revenue
FROM InvoiceLine il
JOIN PlaylistTrack pt ON pt.TrackId = il.TrackId
""", **CH)
```

The 2240 lines became 5572 rows and revenue became 5738.28. Revenue per playlist is a fair question, but then the same sale is counted in every playlist that holds the track, and the playlist totals will not add up to 2328.60. Two habits prevent most fan-out. Aggregate to the grain you need before joining, and compare the total after every join with the total before.

Reconciling header and lines is itself a query. It lists the invoices whose header differs from the sum of their lines by more than half a cent:

```python
sql("""
SELECT i.InvoiceId, i.Total AS header_total, SUM(il.UnitPrice * il.Quantity) AS lines_total
FROM Invoice i JOIN InvoiceLine il USING (InvoiceId)
GROUP BY i.InvoiceId, i.Total
HAVING ABS(i.Total - SUM(il.UnitPrice * il.Quantity)) > 0.005
""", **CH)
```

The result has no rows, so all 412 invoices are consistent. Now the owner's third question, the tracks that were never bought. This is an anti-join: a `LEFT JOIN` followed by a filter for the rows where the right side is NULL.

```python
sql("""
SELECT COUNT(*) AS never_sold
FROM Track t
LEFT JOIN InvoiceLine il ON il.TrackId = t.TrackId
WHERE il.InvoiceLineId IS NULL
""", **CH)
```

```python
tr, il = CH["Track"], CH["InvoiceLine"]
merged = tr.merge(il[["TrackId", "InvoiceLineId"]], on="TrackId", how="left")
print("pandas never sold:", int(merged["InvoiceLineId"].isna().sum()), "| tracks:", len(tr))
```

1519 of 3503 tracks, 43% of the catalogue, never appeared on an invoice. pandas gets the same count with `merge(how="left")` and `isna()`. Be aware of two differences when you move between the tools. A pandas merge matches NaN keys to NaN keys, while SQL never joins NULL to NULL. A pandas `groupby` drops NaN keys by default, while SQL `GROUP BY` keeps NULL as its own group; the next section shows the consequence.

```python hide
g = by_genre.sort_values("revenue", ascending=False).head(10)
fig, ax = plt.subplots()
ax.barh(g["genre"][::-1], g["revenue"][::-1], color=C.aqua)
ax.set_xlabel("Revenue 2021-2025 (USD)")
ax.set_title(f"Rock alone brings {g['revenue'].iloc[0] / total_lines:.0%} of revenue")
plt.show()
```

## NULLs, CASE and dates

NULL means unknown, not zero and not an empty string. Any comparison with NULL is itself unknown, and `WHERE` keeps only rows where the condition is true. So `Company = NULL` never matches anything, even for customers with no company. The test is `IS NULL`:

```python
sql("""
SELECT COUNT(*) AS customers,
       COUNT(Company) AS with_company,
       COUNT(*) FILTER (WHERE Company = NULL) AS equals_null,
       COUNT(*) FILTER (WHERE Company IS NULL) AS is_null
FROM Customer
""", **CH)
```

Zero rows match `= NULL`, and 49 match `IS NULL`. A worse version of the same problem is `NOT IN`. We want the employees who manage nobody, so we ask for the employees whose id is not in the list of `ReportsTo` values. The general manager has `ReportsTo = NULL`, and the list therefore contains an unknown, so `NOT IN` cannot say that anything is outside it:

```python
sql("""
SELECT EmployeeId, FirstName, LastName, ReportsTo FROM Employee
WHERE EmployeeId NOT IN (SELECT ReportsTo FROM Employee)
""", **CH)
```

The result is empty, silently. `NOT EXISTS` asks the question correctly and finds five employees, numbers 3, 4, 5, 7 and 8:

```python
sql("""
SELECT EmployeeId, FirstName, LastName FROM Employee e
WHERE NOT EXISTS (SELECT 1 FROM Employee x WHERE x.ReportsTo = e.EmployeeId)
ORDER BY EmployeeId
""", **CH)
```

Aggregates also skip NULL: `COUNT(Composer)` counts the 2526 filled values while `COUNT(*)` counts all 3503 rows, and `AVG` divides by the filled values only. `GROUP BY` goes the other way and keeps NULL as a group. In pandas, `groupby("State")` loses the customers without a state, and SQL keeps them as one group:

```python
print("pandas groupby('State') sees", int(CH["Customer"].groupby("State").size().sum()), "of", len(CH["Customer"]), "customers")
sql("SELECT State, COUNT(*) AS customers FROM Customer GROUP BY State ORDER BY customers DESC, State LIMIT 3", **CH)
```

pandas sees 30 of 59 customers, and the largest SQL group is the 29 with a NULL state.

`CASE` is the if-else of SQL, and it turns a number into classes. Here the tracks are binned by length, and the query also shows how many in each class have a composer.

```python
sql("""
SELECT CASE WHEN Milliseconds < 180000 THEN 'under 3 min'
            WHEN Milliseconds < 360000 THEN '3 to 6 min'
            WHEN Milliseconds < 600000 THEN '6 to 10 min'
            ELSE 'over 10 min' END AS length_class,
       COUNT(*) AS tracks,
       COUNT(Composer) AS with_composer,
       ROUND(AVG(UnitPrice), 2) AS avg_price,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM Track), 1) AS pct_of_tracks
FROM Track
GROUP BY length_class
ORDER BY MIN(Milliseconds)
""", **CH)
```

The last class is odd: 260 tracks longer than 10 minutes cost 1.80 dollars on average instead of 0.99, and only 41 of them have a composer. Which genres are they?

```python
sql("""
SELECT g.Name AS genre, COUNT(*) AS long_tracks
FROM Track t JOIN Genre g USING (GenreId)
WHERE t.Milliseconds >= 600000
GROUP BY g.Name ORDER BY long_tracks DESC LIMIT 4
""", **CH)
```

Mostly video: TV Shows (93 tracks), Drama (62) and Sci Fi and Fantasy (26), with 38 long Rock songs in between. The surprise is that the `Track` table mixes music and video, so any per-track or per-minute statistic over the whole table mixes both.

Dates in SQL are real values. `year()` extracts the year and `date_trunc('month', ...)` rounds a timestamp down to the first of its month, which is the usual way to build a monthly table:

```python
sql("""
SELECT year(InvoiceDate) AS year, COUNT(*) AS invoices, SUM(Total) AS revenue,
       MIN(InvoiceDate) AS first_day, MAX(InvoiceDate) AS last_day
FROM Invoice GROUP BY 1 ORDER BY 1
""", **CH)
```

The store has exactly 83 invoices in each of 2021 to 2024, and 80 in 2025, which ends on 22 December. Real shops are not that regular, so this file looks like generated sample data, and the lesson is about method, not about the music business. Revenue per year is 449.46, 481.45, 469.58, 477.53 and 450.58 dollars.

```python
monthly = sql("""
SELECT date_trunc('month', InvoiceDate) AS month, SUM(Total) AS revenue
FROM Invoice GROUP BY 1 ORDER BY 1
""", **CH)
print(len(monthly), "months; mean", round(monthly["revenue"].mean(), 2), "min", monthly["revenue"].min(), "max", monthly["revenue"].max())
mode = monthly["revenue"].round(2).mode().iloc[0]
print("most common monthly revenue:", mode, "in", int((monthly["revenue"].round(2) == mode).sum()), "months")
```

There are 60 months with a mean of 38.81 dollars, a minimum of 23.76 and a maximum of 52.62. The chart shows no trend, and something odder: 43 of the 60 months have exactly 37.62 dollars. Real demand does not behave like that, which confirms that this is generated sample data. The method transfers, the business conclusions do not.

::: note Dialects
`year(x)` is DuckDB (and MySQL). PostgreSQL and BigQuery write `EXTRACT(YEAR FROM x)`. `date_trunc('month', x)` exists in DuckDB and PostgreSQL, and BigQuery reverses the arguments and writes `DATE_TRUNC(x, MONTH)`. In DuckDB `/` between two integers is a true division; PostgreSQL gives an integer result, which is why the queries above multiply by `100.0` before dividing.
:::

```python hide
fig, ax = plt.subplots()
ax.plot(monthly["month"], monthly["revenue"], color=C.blue, marker="o", ms=3)
ax.axhline(monthly["revenue"].mean(), color=C.muted, lw=1, ls="--")
ax.set_ylim(0, None)
ax.set_xlabel("Month")
ax.set_ylabel("Revenue per month (USD)")
ax.set_title(f"Revenue is flat: about ${monthly['revenue'].mean():.0f} a month, no trend")
plt.show()
```

## Subqueries and CTEs

A subquery is a query inside a query. A scalar subquery returns one value and can sit wherever a number can, such as in `WHERE total_spend > (SELECT AVG(...))`. A common table expression (CTE, `WITH name AS (...)`) names an intermediate table so that the main query reads top to bottom. Use a CTE when the same intermediate table is used twice, as the average and the filter are used here.

```python
sql("""
WITH spend AS (
    SELECT CustomerId, SUM(Total) AS total_spend
    FROM Invoice
    GROUP BY CustomerId
)
SELECT COUNT(*) AS above_average, ROUND(AVG(total_spend), 2) AS their_mean_spend,
       (SELECT ROUND(AVG(total_spend), 2) FROM spend) AS all_customers_mean
FROM spend
WHERE total_spend > (SELECT AVG(total_spend) FROM spend)
""", **CH)
```

Of 59 customers, 22 spend more than the average of 39.47 dollars, and their own mean is 42.35. The distribution is narrow: nobody spends less than 36.64 or more than 49.62, so "above average" is not a real segment here. The second query chains two CTEs: lines, then customers, then countries. It rebuilds customer revenue from the lines, so it also serves as a reconciliation:

```python
sql("""
WITH lines AS (
    SELECT i.CustomerId, il.UnitPrice * il.Quantity AS amount
    FROM Invoice i JOIN InvoiceLine il USING (InvoiceId)
),
per_customer AS (
    SELECT CustomerId, SUM(amount) AS spend FROM lines GROUP BY CustomerId
)
SELECT c.Country, COUNT(*) AS customers, ROUND(SUM(p.spend), 2) AS revenue,
       ROUND(AVG(p.spend), 2) AS revenue_per_customer
FROM per_customer p JOIN Customer c USING (CustomerId)
GROUP BY c.Country
ORDER BY revenue DESC
LIMIT 5
""", **CH)
```

The 13 customers in the USA spend 40.24 dollars each on average and the 8 in Canada 37.99. The country revenues are the same as the invoice-header sums. A last check against pandas closes the loop:

```python
cust_total = CH["Invoice"].groupby("CustomerId")["Total"].sum()
print("customers:", len(cust_total), "| sum of customer totals:", round(cust_total.sum(), 2), "| above the mean:", int((cust_total > cust_total.mean()).sum()),
      "| min and max spend:", round(cust_total.min(), 2), round(cust_total.max(), 2))
```

The 59 customer totals sum to 2328.6 and the 22 above the mean match the SQL. Whatever route you take, the same number keeps appearing: 2328.60.

## Exercises

Each exercise gives you a variable `q_k` that holds a SQL string. Run it with `sql(q_k, **CH)` to see the result, then run the check. A check compares your result table with a pandas calculation of the same question and tells you where it differs.


**Exercise 8.1.** Write `q_1`: for each customer country (`Customer.Country`) with at least 3 customers, return `country`, `customers` (distinct customers) and `revenue` (sum of `Invoice.Total`).

```python exercise=8.1
q_1 = """-- write your query"""
```

```python check=8.1
got = run(q_1, **CH)
m = CH["Invoice"].merge(CH["Customer"][["CustomerId", "Country"]], on="CustomerId")
want = m.groupby("Country").agg(customers=("CustomerId", "nunique"), revenue=("Total", "sum")).reset_index()
want = want[want["customers"] >= 3].rename(columns={"Country": "country"})
same_table(got, want)
print("8.1 correct")
```

```python solution=8.1
q_1 = """
SELECT c.Country AS country, COUNT(DISTINCT c.CustomerId) AS customers, SUM(i.Total) AS revenue
FROM Customer c JOIN Invoice i USING (CustomerId)
GROUP BY c.Country
HAVING COUNT(DISTINCT c.CustomerId) >= 3
"""
```

**Exercise 8.2.** Write `q_2`: the ten artists with the highest revenue, from invoice lines through `Track`, `Album` and `Artist`. Columns `artist` and `revenue`, ordered by revenue descending.

```python exercise=8.2
q_2 = """-- write your query"""
```

```python check=8.2
got = run(q_2, **CH)
m = (CH["InvoiceLine"].merge(CH["Track"], on="TrackId").merge(CH["Album"], on="AlbumId")
     .merge(CH["Artist"], on="ArtistId", suffixes=("", "_artist")))
m["amount"] = m["UnitPrice_x"] * m["Quantity"]
want = m.groupby("Name_artist")["amount"].sum().sort_values(ascending=False).head(10).reset_index()
want.columns = ["artist", "revenue"]
same_table(got, want, ordered=True)
print("8.2 correct")
```

```python solution=8.2
q_2 = """
SELECT ar.Name AS artist, SUM(il.UnitPrice * il.Quantity) AS revenue
FROM InvoiceLine il
JOIN Track t USING (TrackId)
JOIN Album al USING (AlbumId)
JOIN Artist ar USING (ArtistId)
GROUP BY ar.Name
ORDER BY revenue DESC
LIMIT 10
"""
```

**Exercise 8.3.** Write `q_3`: the albums none of whose tracks was ever sold. Columns `AlbumId` and `Title`.

```python exercise=8.3
q_3 = """-- write your query"""
```

```python check=8.3
got = run(q_3, **CH)
sold = set(CH["InvoiceLine"]["TrackId"])
t = CH["Track"].assign(sold=lambda d: d["TrackId"].isin(sold))
unsold_albums = t.groupby("AlbumId")["sold"].any()
ids = unsold_albums[~unsold_albums].index
want = CH["Album"][CH["Album"]["AlbumId"].isin(ids)][["AlbumId", "Title"]]
assert len(want) > 0
same_table(got, want)
print("8.3 correct")
```

```python solution=8.3
q_3 = """
SELECT al.AlbumId, al.Title
FROM Album al
WHERE NOT EXISTS (
    SELECT 1 FROM Track t JOIN InvoiceLine il USING (TrackId) WHERE t.AlbumId = al.AlbumId
)
"""
```

**Exercise 8.4.** Write `q_4`: the employees who manage nobody (nobody has their `EmployeeId` in `ReportsTo`). Column `EmployeeId`. Watch the NULL in `ReportsTo`.

```python exercise=8.4
q_4 = """-- write your query"""
```

```python check=8.4
got = run(q_4, **CH)
e = CH["Employee"]
want = e[~e["EmployeeId"].isin(e["ReportsTo"].dropna())][["EmployeeId"]]
assert len(got) > 0, "Your query returned no rows. Is a NULL in ReportsTo emptying a NOT IN?"
same_table(got, want)
print("8.4 correct")
```

```python solution=8.4
q_4 = """
SELECT EmployeeId FROM Employee
WHERE EmployeeId NOT IN (SELECT ReportsTo FROM Employee WHERE ReportsTo IS NOT NULL)
"""
```

**Exercise 8.5.** Write `q_5` with a CTE: the customers whose total spend is above the average total spend per customer. Columns `CustomerId` and `total_spend`.

```python exercise=8.5
q_5 = """-- write your query"""
```

```python check=8.5
got = run(q_5, **CH)
s = CH["Invoice"].groupby("CustomerId")["Total"].sum()
want = s[s > s.mean()].reset_index()
want.columns = ["CustomerId", "total_spend"]
same_table(got, want)
print("8.5 correct")
```

```python solution=8.5
q_5 = """
WITH spend AS (SELECT CustomerId, SUM(Total) AS total_spend FROM Invoice GROUP BY CustomerId)
SELECT CustomerId, total_spend FROM spend
WHERE total_spend > (SELECT AVG(total_spend) FROM spend)
"""
```


## What a company would ask

**"Which countries should we advertise in?"** A good answer is a table of revenue, customers and revenue per customer by country, with the check that it sums to the till, and a sentence of caution. With 59 customers in total, outside the five largest countries each has only a few, so differences of a few dollars per customer are noise. The USA, with 13 customers and 22% of revenue, is the only clear conclusion.

**"Which part of the catalogue can we drop?"** Deliver the 1519 unsold tracks, grouped by genre and album, and say what "never sold" means: never sold in these 412 invoices over five years. Warn that a track sold once is not very different from one never sold, and that the long video tracks are priced differently.

**"Can you give me a number for the board?"** Then you owe the reconciliation: total from the headers, total from the lines, and the query that lists any invoice where they differ (none here). Put the definitions in the answer, such as which dates and whether tax or refunds are included.

## Interview

**What is the difference between WHERE and HAVING?**

::: details Answer
`WHERE` filters rows before grouping and cannot use aggregates. `HAVING` filters groups after aggregation and can. Putting a row-level condition in `WHERE` is also faster, because fewer rows reach the grouping.
:::

**You join orders to order lines and sum the order total. The result is too large. Why, and how do you fix it?**

::: details Answer
The order total is repeated once per line after the join (fan-out). Sum at the grain of the table where the amount lives, for example `SUM(unit_price * quantity)` over lines, or aggregate the lines to one row per order before joining. Then reconcile the new total with the total before the join.
:::

**Why does `NOT IN (subquery)` return nothing when the subquery has a NULL?**

::: details Answer
`x NOT IN (a, b, NULL)` means `x <> a AND x <> b AND x <> NULL`, and the last term is unknown, so the whole condition is never true. Filter the NULLs out of the subquery, or use `NOT EXISTS`, which does not have the problem.
:::

## Take it further

Write a query that for each customer lists the genres they bought, and find the customers whose purchases are all in one genre. Then repeat it in pandas with `groupby` and `nunique` and compare the two answers. The deliberate point is how much longer the pandas version is for a question with two levels of grouping.

- Anthony Molinaro, *SQL Cookbook* (O'Reilly), recipes for joins, NULLs and dates.
- Markus Winand, *SQL Performance Explained*, and its free web version at use-the-index-luke.com.
- The DuckDB documentation at duckdb.org/docs, especially the SQL introduction and the friendly SQL page.
