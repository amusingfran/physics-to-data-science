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

A music store asks which genres earn the most. Your query runs and gives a plausible ranking. Can you send it? Check that the genre totals add up to the shop's sales first. A join can silently count the same money more than once.

By the end you can

- specify what one output row represents, which columns it needs and how to order it,
- join tables and reconcile totals by checking independent calculations for the same sales,
- compare ordered rows to find ranks, runs and changes over time,
- trace failed checks to the input rows that contribute to a result.

Use the joins and grouping from [Chapter 8](08-sql-1-chinook.html) and the ordered calculations and cohorts from [Chapter 9](09-sql-2-messy-retail.html). Try each query before opening its solution.

## The data

Run the setup cell first. In a function call, `**CH` passes each table in the dictionary under its own name. Open the solutions on the web page after trying each query.

The default rate is the fraction of clients with `default = 1`. Pearson correlation measures linear association. It divides covariance by the product of the two standard deviations. It is undefined when either variable is constant.

A table's **grain** is what one row represents. Chinook stores the amount for a whole bill in `Invoice.Total` and records its tracks in `InvoiceLine`. Start from the lines when you need to assign sales to individual tracks.

| Source | What one row represents | Size |
|---|---|---:|
| Chinook, a sample music store | Each table has its own grain. `Track` describes a recording and `Genre` a music category. `Customer` describes a buyer and `Employee` a staff member. `Invoice` is one bill and `InvoiceLine` one item on a bill. | 11 tables |
| UCI Online Retail II, `online_retail` | One item line on a UK retailer's invoice. `invoice` identifies the bill, `invoice_date` gives its timestamp and `stock_code` identifies the item. Some lines are cancellations or have missing customer IDs. | 1,067,371 lines |
| UCI Credit Card Default, `credit_default` | One card client. `default` is one for a default the following month and zero otherwise. Default means failing to meet the payment obligation under the dataset's definition. | 30,000 clients |
| UCI Bike Sharing, `bike_hourly` | One recorded hour in Washington, D.C. `cnt` counts rentals, `hr` gives hour of day and `dteday` gives the date. | 17,379 hours |
| UCI Hydraulic Systems, `hydraulic` | One test-rig cycle. `cycle` gives its position in the sequence, `valve` labels the condition and `ps1_mean` and `eps1_mean` average sensor readings within the cycle. | 2,205 cycles |

Run the first cell to load the course helpers.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
```

The imports display no output. The next cell reads Chinook from SQLite, a database stored in a file, and loads the other datasets for the checks. A pandas DataFrame is a Python table with named columns and a row index.

DuckDB is the engine that runs your SQL. `sql(q, **CH)` passes the Chinook tables by name so DuckDB can find tables such as `Track`. For the other datasets, `sql(q)` finds the tables named in the query.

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

The output counts rows at the input grain. If you get a missing table error for Chinook, check that you passed `**CH` even though these counts printed successfully.

The next cell prepares the checks and the retail sale rule. A valid line has an invoice number that does not start with `C`, positive quantity and unit price, and a stock code beginning with five digits. A suffix after those digits is allowed. Keep repeated valid lines and lines with missing customer IDs unless a task narrows the scope.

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

The setup cell saves `valid` without printing it. Multiply units by unit price to get line revenue, the sales value of that line. Run the next cell to count the lines the rule keeps and sum their revenue.

```python
print(f"valid sale lines: {len(valid):,} of {len(rt):,}; revenue {valid['revenue'].sum():,.2f}")
```

The rule keeps 1,036,877 lines and yields £20,108,995.40 in sales value. That total includes valid lines with no identified customer.

::: details Going deeper
`run(q)` shows the first line of a DuckDB error. `same_table(got, want)` compares your result with a pandas reference, a table computed independently in Python. It ignores column order and letter case in column names. It ignores row order unless the task asks for explicit sorting. It allows small numerical differences due to rounding and matches missing values in corresponding positions.
:::

### If you see this, use this

Write down the output grain and required columns. Choose the input rows. Check the keys that match tables. Group rows before ranking totals. State any required sort order.

| If you see this | Use this |
|---|---|
| One result per group | `GROUP BY` with a count, sum or other calculation that reduces each group to a value |
| Left rows with no match | An anti-join, such as `LEFT JOIN` followed by a missing right-hand key test |
| A calculation using only some rows in a group | `FILTER` on that calculation |
| A calculation using neighbouring rows | An ordered window, which computes across related rows while keeping each row |
| A failed check | Fix SQL errors, then check columns, row count, required order and individual values |

## Easy

Start with the rows to keep. `WHERE` filters input rows and `ORDER BY` sorts the output. When two rows share the first sort value, the second sort key decides their order. Write the query between the triple quotes and run the cell to save the string.

Take tracks of 4 and 11 minutes in Jazz and 12 minutes in Rock. Keeping tracks at least 10 minutes long leaves one in each genre. Group the surviving rows and count them. A genre with no surviving rows has no group.

**Quick check.** How many rows does `COUNT(*)` count for values `4, NULL, 7`?

::: details Answer
Three. `NULL` marks a missing or unknown value. `COUNT(column)` would count only the two rows with known values.
:::

**Query 1.** Who lives in Brazil? Return one row per matching Chinook customer with `FirstName`, `LastName` and `City`. Sort by `LastName`, then `FirstName`. Use the customer's `Country`.

::: details Hint
Use a single-quoted string for the country value. Put the filter before the sort.
:::

Write the query in the stub and inspect its result with `sql(q_1, **CH)`.

```python exercise=SQL.1
q_1 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.1 correct` or read the first discrepancy.

```python check=SQL.1
got = run(q_1, **CH)
c = CH["Customer"]; want = c[c["Country"] == "Brazil"].sort_values(["LastName", "FirstName"])[["FirstName", "LastName", "City"]]
same_table(got, want, ordered=True)
print("SQL.1 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.1
q_1 = """
SELECT FirstName, LastName, City FROM Customer WHERE Country = 'Brazil' ORDER BY LastName, FirstName
"""
```

Check the order within repeated last names as well as the country filter.

**Query 2.** Which genres have tracks of at least ten minutes? Convert the cutoff to milliseconds as `10 × 60 × 1000` and compare with `Track.Milliseconds`. Return one row per genre with `genre` and `long_tracks`. Leave out genres with no qualifying tracks.

::: details Hint
Join `Track` to `Genre` by `GenreId`. A join pairs rows on a key, a field that identifies or matches records. After filtering, count the surviving rows by genre.
:::

Write the query in the stub and inspect its result with `sql(q_2, **CH)`.

```python exercise=SQL.2
q_2 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.2 correct` or read the first discrepancy.

```python check=SQL.2
got = run(q_2, **CH)
t = CH["Track"].merge(CH["Genre"], on="GenreId", suffixes=("", "_g")); t = t[t["Milliseconds"] >= 600000]
want = t.groupby("Name_g").size().reset_index(); want.columns = ["genre", "long_tracks"]
same_table(got, want)
print("SQL.2 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.2
q_2 = """
SELECT g.Name AS genre, COUNT(*) AS long_tracks FROM Track t JOIN Genre g USING (GenreId) WHERE t.Milliseconds >= 600000 GROUP BY g.Name
"""
```

Check that the counts represent qualifying tracks and the labels are genre names.

**Query 3.** Which five billing countries account for the most revenue? Sum `Invoice.Total` by `BillingCountry`, the country on the bill. Return `country` and `revenue`, highest first.

::: details Hint
Get one total per country before applying the row limit. Use `AS` to name an output expression.
:::

Write the query in the stub and inspect its result with `sql(q_3, **CH)`.

```python exercise=SQL.3
q_3 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.3 correct` or read the first discrepancy.

```python check=SQL.3
got = run(q_3, **CH)
want = CH["Invoice"].groupby("BillingCountry")["Total"].sum().nlargest(5).reset_index(); want.columns = ["country", "revenue"]
same_table(got, want, ordered=True)
print("SQL.3 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.3
q_3 = """
SELECT BillingCountry AS country, SUM(Total) AS revenue FROM Invoice GROUP BY 1 ORDER BY revenue DESC LIMIT 5
"""
```

Check that the largest value appears first. A limit without sorting can pick arbitrary rows.

**Query 4.** How many Chinook tracks have never sold? Return one row with `n_unsold`, counting tracks whose `TrackId` has no match in `InvoiceLine`.

::: details Hint
Keep every catalogue row with a `LEFT JOIN`. For an unsold track, the joined `InvoiceLineId` is `NULL`.
:::

Write the query in the stub and inspect its result with `sql(q_4, **CH)`.

```python exercise=SQL.4
q_4 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.4 correct` or read the first discrepancy.

```python check=SQL.4
got = run(q_4, **CH)
want = pd.DataFrame({"n_unsold": [int((~CH["Track"]["TrackId"].isin(CH["InvoiceLine"]["TrackId"])).sum())]})
same_table(got, want)
print("SQL.4 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.4
q_4 = """
SELECT COUNT(*) AS n_unsold FROM Track t LEFT JOIN InvoiceLine il USING (TrackId) WHERE il.InvoiceLineId IS NULL
"""
```

Check that the count covers only unmatched catalogue rows.

**Query 5.** How does the share of clients who defaulted vary across recorded `sex` categories? Return one row per category with `sex`, `clients` and `default_rate`.

::: details Hint
The sum of a zero-or-one outcome counts events. Its mean divides that count by the number of observations. Double quotes in `"default"` tell DuckDB that this is a column name, since the unquoted word is a SQL keyword.
:::

Write the query in the stub and inspect its result with `sql(q_5)`.

```python exercise=SQL.5
q_5 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.5 correct` or read the first discrepancy.

```python check=SQL.5
got = run(q_5)
want = cd.groupby("sex").agg(clients=("default", "size"), default_rate=("default", "mean")).reset_index()
same_table(got, want)
print("SQL.5 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.5
q_5 = """
SELECT sex, COUNT(*) AS clients, AVG("default") AS default_rate FROM credit_default GROUP BY sex
"""
```

Check that `clients` counts all clients in the group and that the rate is a fraction. The results describe the recorded clients.

**Query 6.** Which ten-year age bands have at least 1,000 clients? Use the lower edge as `age_band`, so age 27 belongs to band 20. Return `age_band`, `clients` and `default_rate` for qualifying bands.

::: details Hint
Divide age by ten, take the floor (round down to an integer) and multiply back. `HAVING` filters groups after counting them.
:::

Write the query in the stub and inspect its result with `sql(q_6)`.

```python exercise=SQL.6
q_6 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.6 correct` or read the first discrepancy.

```python check=SQL.6
got = run(q_6)
w = cd.assign(age_band=(cd["age"] // 10) * 10).groupby("age_band").agg(clients=("default", "size"), default_rate=("default", "mean")).reset_index()
same_table(got, w[w["clients"] >= 1000])
print("SQL.6 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.6
q_6 = """
SELECT FLOOR(age / 10) * 10 AS age_band, COUNT(*) AS clients, AVG("default") AS default_rate FROM credit_default GROUP BY 1 HAVING COUNT(*) >= 1000
"""
```

Check the cutoff. A band with exactly the required count belongs in the output.

**Query 7.** How many rentals were recorded in each year? Decode `yr` using the table below, then sum `cnt` by year. Return `year` and `rentals`.

| `yr` | Calendar year |
|---:|---:|
| 0 | 2011 |
| 1 | 2012 |

::: details Hint
Group by the stored year code and label each result with its calendar year.
:::

Write the query in the stub and inspect its result with `sql(q_7)`.

```python exercise=SQL.7
q_7 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.7 correct` or read the first discrepancy.

```python check=SQL.7
got = run(q_7)
want = bk.assign(year=2011 + bk["yr"]).groupby("year")["cnt"].sum().reset_index(); want.columns = ["year", "rentals"]
same_table(got, want)
print("SQL.7 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.7
q_7 = """
SELECT 2011 + yr AS year, SUM(cnt) AS rentals FROM bike_hourly GROUP BY yr
"""
```

Check that each output sums rentals. Counting rows would measure recorded hours.

**Query 8.** How many hydraulic cycles belong to each valve condition, and what is the mean of their cycle-level `ps1_mean` readings? Return `valve`, `cycles` and `avg_ps1`.

::: details Hint
Start with one row per cycle. Give each cycle equal weight in its valve group.
:::

Write the query in the stub and inspect its result with `sql(q_8)`.

```python exercise=SQL.8
q_8 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.8 correct` or read the first discrepancy.

```python check=SQL.8
got = run(q_8)
want = hy.groupby("valve").agg(cycles=("cycle", "size"), avg_ps1=("ps1_mean", "mean")).reset_index()
same_table(got, want)
print("SQL.8 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.8
q_8 = """
SELECT valve, COUNT(*) AS cycles, AVG(ps1_mean) AS avg_ps1 FROM hydraulic GROUP BY valve
"""
```

Check that the cycle counts together cover the entire table.

## Medium

A join can **fan out** when one input row has several matches. Suppose one invoice for 12 dollars has lines worth 2, 4 and 6 dollars. Joining its header to those lines repeats the invoice total, so summing the header values gives `12 + 12 + 12 = 36`. Summing the lines gives `2 + 4 + 6 = 12`.

A **conditional aggregate** computes a value using only rows that meet a condition. Suppose at one hour of day, two workdays have 4 and 8 rentals and another day has 3. Compute the workday mean as `(4 + 8) / 2` and the other mean as `3 / 1`. Each mean gets its own denominator.

**Quick check.** If one customer has bills worth 4, 6 and 7 dollars, what does that customer contribute to a representative's customer and revenue totals?

::: details Answer
One customer and 17 dollars. Count the customer ID once and include every bill.
:::

::: details Going deeper
For conditional row counts, BigQuery uses `COUNTIF(...)` in place of `COUNT(*) FILTER (WHERE ...)`. For regular-expression matching, PostgreSQL uses `~` and BigQuery uses `REGEXP_CONTAINS` in place of `regexp_matches`.
:::

**Query 9.** How much revenue did each Chinook genre earn? Return `genre` and `revenue`. Add the genre values to reconcile against the independently computed invoice total of $2,328.60 from [Chapter 8](08-sql-1-chinook.html).

::: details Hint
Start from `InvoiceLine`. Use the purchase price `InvoiceLine.UnitPrice` times `Quantity`, and look up the genre through `Track`.
:::

Write the query in the stub and inspect its result with `sql(q_9, **CH)`.

```python exercise=SQL.9
q_9 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.9 correct` or read the first discrepancy.

```python check=SQL.9
got = run(q_9, **CH)
m = CH["InvoiceLine"].merge(CH["Track"], on="TrackId").merge(CH["Genre"], on="GenreId", suffixes=("", "_g"))
want = m.assign(a=m["UnitPrice_x"] * m["Quantity"]).groupby("Name_g")["a"].sum().reset_index(); want.columns = ["genre", "revenue"]
same_table(got, want); assert abs(got["revenue"].sum() - 2328.60) < 0.01, "revenue per genre must add up to 2328.60"
print("SQL.9 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.9
q_9 = """
SELECT g.Name AS genre, SUM(il.UnitPrice * il.Quantity) AS revenue FROM InvoiceLine il JOIN Track t USING (TrackId) JOIN Genre g USING (GenreId) GROUP BY g.Name
"""
```

If the sum is off, look for dropped lines, repeated lines or use of the catalogue price.

**Query 10.** How many buying customers and how much invoice revenue does each Chinook sales support representative account for? Match `Customer.SupportRepId` to `Employee.EmployeeId`. Return `employee` (first and last name with one space between them), `customers` (distinct buyers) and `revenue` (sum of `Invoice.Total`).

::: details Hint
Join at invoice grain so each bill contributes once. Count unique customer IDs within each representative's rows. The `||` operator joins text strings.
:::

Write the query in the stub and inspect its result with `sql(q_10, **CH)`.

```python exercise=SQL.10
q_10 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.10 correct` or read the first discrepancy.

```python check=SQL.10
got = run(q_10, **CH)
m = CH["Invoice"].merge(CH["Customer"], on="CustomerId").merge(CH["Employee"], left_on="SupportRepId", right_on="EmployeeId", suffixes=("", "_e"))
m["employee"] = m["FirstName_e"] + " " + m["LastName_e"]
want = m.groupby("employee").agg(customers=("CustomerId", "nunique"), revenue=("Total", "sum")).reset_index()
same_table(got, want)
print("SQL.10 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.10
q_10 = """
SELECT e.FirstName || ' ' || e.LastName AS employee, COUNT(DISTINCT c.CustomerId) AS customers, SUM(i.Total) AS revenue FROM Employee e JOIN Customer c ON c.SupportRepId = e.EmployeeId JOIN Invoice i ON i.CustomerId = c.CustomerId GROUP BY 1
"""
```

Check that a customer with multiple bills counts once and that every matched invoice contributes its full value.

**Query 11.** How much did the retailer sell in each calendar month? Apply the valid-line rule from setup. Return `month`, the first day of the calendar month, and `revenue`, the sum of quantity times price.

::: details Hint
`date_trunc('month', invoice_date)` maps each timestamp to the start of its month. A regular expression describes a text pattern. In `^[0-9]{5}`, `^` anchors the start and `[0-9]{5}` requires five digits there.
:::

Write the query in the stub and inspect its result with `sql(q_11)`.

```python exercise=SQL.11
q_11 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.11 correct` or read the first discrepancy.

```python check=SQL.11
got = run(q_11)
want = valid.groupby("month")["revenue"].sum().reset_index()
same_table(got, want, rtol=1e-6, atol=0.01)
print("SQL.11 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.11
q_11 = """
SELECT date_trunc('month', invoice_date) AS month, SUM(quantity * price) AS revenue FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') GROUP BY 1
"""
```

Check that your monthly values cover the valid-line total, including sales with missing customer IDs.

**Query 12.** What fraction of identified-customer revenue comes from the ten highest-spending customers? Use valid lines with a known `customer_id` throughout. Return one row with `top10_share`.

::: details Hint
Sum by customer first. Divide the sum for the ten highest customer totals by the sum across all identified customers. A CTE (common table expression) uses `WITH` to name an intermediate query result so you can use it twice.
:::

Write the query in the stub and inspect its result with `sql(q_12)`.

```python exercise=SQL.12
q_12 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.12 correct` or read the first discrepancy.

```python check=SQL.12
got = run(q_12)
r = valid[valid["customer_id"].notna()].groupby("customer_id")["revenue"].sum()
want = pd.DataFrame({"top10_share": [r.nlargest(10).sum() / r.sum()]})
same_table(got, want, rtol=1e-6, atol=1e-6)
print("SQL.12 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.12
q_12 = """
WITH c AS (SELECT customer_id, SUM(quantity * price) AS rev FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') AND customer_id IS NOT NULL GROUP BY 1) SELECT (SELECT SUM(rev) FROM (SELECT rev FROM c ORDER BY rev DESC LIMIT 10)) / SUM(rev) AS top10_share FROM c
"""
```

Check that the numerator and denominator come from the same population of identified customers.

**Query 13.** How does the default rate vary with recent repayment status? Use the most recent status code, `pay_1`. Return `status`, `clients` and `default_rate` using the labels below.

| `pay_1` | Output label |
|---|---|
| At most 0 | `on_time` |
| 1 or 2 | `late_1_2` |
| 3 or more | `late_3_plus` |

::: details Hint
`CASE` assigns the label from its first matching condition. Test the lowest category first. Here `on_time` is the exercise label for all source codes at or below zero.
:::

Write the query in the stub and inspect its result with `sql(q_13)`.

```python exercise=SQL.13
q_13 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.13 correct` or read the first discrepancy.

```python check=SQL.13
got = run(q_13)
st = np.where(cd["pay_1"] <= 0, "on_time", np.where(cd["pay_1"] <= 2, "late_1_2", "late_3_plus"))
want = cd.groupby(st).agg(clients=("default", "size"), default_rate=("default", "mean")).reset_index(); want.columns = ["status", "clients", "default_rate"]
same_table(got, want)
print("SQL.13 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.13
q_13 = """
SELECT CASE WHEN pay_1 <= 0 THEN 'on_time' WHEN pay_1 <= 2 THEN 'late_1_2' ELSE 'late_3_plus' END AS status, COUNT(*) AS clients, AVG("default") AS default_rate FROM credit_default GROUP BY 1
"""
```

Check that each client belongs to one category. These rates describe past outcomes and cannot establish the effect of late payment.

**Query 14.** How do rental counts at the same hour of day compare on working days and other days? Return 24 rows, one per `hr`, with `workday_avg` for `workingday = 1` and `other_avg` for `workingday = 0`.

::: details Hint
Group by hour only. Add a separate `FILTER (WHERE ...)` to each average so it sees only rows for that type of day.
:::

Write the query in the stub and inspect its result with `sql(q_14)`.

```python exercise=SQL.14
q_14 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.14 correct` or read the first discrepancy.

```python check=SQL.14
got = run(q_14)
want = pd.DataFrame({"workday_avg": bk[bk["workingday"] == 1].groupby("hr")["cnt"].mean(), "other_avg": bk[bk["workingday"] == 0].groupby("hr")["cnt"].mean()}).reset_index()
same_table(got, want)
print("SQL.14 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.14
q_14 = """
SELECT hr, AVG(cnt) FILTER (WHERE workingday = 1) AS workday_avg, AVG(cnt) FILTER (WHERE workingday = 0) AS other_avg FROM bike_hourly GROUP BY hr
"""
```

Check that the two means share an hour label but use separate counts of recorded hours.

**Query 15.** How closely do the two sensor averages move together within each valve condition? Return `valve` and `corr`, the Pearson correlation between `ps1_mean` and `eps1_mean` across cycles in that condition. [Chapter 3](03-least-squares-nist.html) uses correlation to express how strongly two quantities vary together on a linear scale.

::: details Hint
Use one pair of sensor averages per cycle and apply DuckDB's `corr(x, y)` within each valve group.
:::

Write the query in the stub and inspect its result with `sql(q_15)`.

```python exercise=SQL.15
q_15 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.15 correct` or read the first discrepancy.

```python check=SQL.15
got = run(q_15)
want = hy.groupby("valve").apply(lambda d: d["ps1_mean"].corr(d["eps1_mean"]), include_groups=False).reset_index(); want.columns = ["valve", "corr"]
same_table(got, want, rtol=1e-6, atol=1e-6)
print("SQL.15 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.15
q_15 = """
SELECT valve, corr(ps1_mean, eps1_mean) AS corr FROM hydraulic GROUP BY valve
"""
```

Check that each result describes one valve condition. Correlation alone cannot establish that one sensor drives the other.

**Query 16.** Which Chinook customers bought tracks in more than five different genres? Return `CustomerId` and `n_genres`. Repeated purchases of the same genre count once for each customer.

::: details Hint
Follow `Invoice` to `InvoiceLine` by `InvoiceId`, then match `Track` by `TrackId` to get `GenreId`. Count distinct genre IDs per customer and filter the grouped result.
:::

Write the query in the stub and inspect its result with `sql(q_16, **CH)`.

```python exercise=SQL.16
q_16 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.16 correct` or read the first discrepancy.

```python check=SQL.16
got = run(q_16, **CH)
m = CH["Invoice"].merge(CH["InvoiceLine"], on="InvoiceId").merge(CH["Track"], on="TrackId")
w = m.groupby("CustomerId")["GenreId"].nunique().reset_index(); w.columns = ["CustomerId", "n_genres"]
want = w[w["n_genres"] > 5]; assert len(want) > 0
same_table(got, want)
print("SQL.16 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.16
q_16 = """
SELECT i.CustomerId, COUNT(DISTINCT t.GenreId) AS n_genres FROM Invoice i JOIN InvoiceLine il USING (InvoiceId) JOIN Track t USING (TrackId) GROUP BY i.CustomerId HAVING COUNT(DISTINCT t.GenreId) > 5
"""
```

Check that the smallest qualifying count is greater than five.

## Interview level

In [Chapter 9](09-sql-2-messy-retail.html), a window calculates across related rows and attaches a value to each row. Its partition says where the calculation starts over. The order inside the window says which rows precede which. The final sort controls display order.

Decide what one row should represent when the window runs. Rank customers after summing invoices, compare months after summing sales, and measure shopping gaps after collapsing lines into invoices. Inspect that intermediate table when a check fails.

**Quick check.** An invoice has three lines at the same time. How many events does it supply to the session calculation?

::: details Answer
One event at the invoice timestamp. Three lines can belong to the same bill.
:::

::: details Going deeper
PostgreSQL expresses the continuous median as `percentile_cont(0.5) WITHIN GROUP (ORDER BY x)`. BigQuery offers `PERCENTILE_CONT(x, 0.5) OVER ()` for the whole input. Partition by education for Query 21 and select one row per category.

For invoice gaps, BigQuery offers `TIMESTAMP_DIFF`. Use a precision that preserves the strict boundary, such as microseconds for timestamps with that precision. A difference in whole days can treat a gap just over the cutoff as exactly 30 days.
:::

**Query 17.** Who are the three highest-spending buyers in each Chinook customer country? Group invoice totals by `Customer.Country` and customer. Compare spend rounded to cents when ranking, break ties with the lower `CustomerId`, and report `country`, `CustomerId` and summed `spend`. Include all buyers when a country has fewer than three.

For one country, suppose buyers 8 and 3 both spend 20.10 after rounding to cents. Buyer 3 ranks first among them. A buyer in another country starts a separate ranking.

::: details Hint
Build customer totals before ranking. `ROW_NUMBER()` gives each row a distinct position in its window. `PARTITION BY country` restarts numbering in each country. Order by rounded spend descending, then ID ascending.
:::

Write the query in the stub and inspect its result with `sql(q_17, **CH)`.

```python exercise=SQL.17
q_17 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.17 correct` or read the first discrepancy.

```python check=SQL.17
got = run(q_17, **CH)
m = CH["Invoice"].merge(CH["Customer"][["CustomerId", "Country"]], on="CustomerId")
s = m.groupby(["Country", "CustomerId"])["Total"].sum().reset_index(); s["r"] = s["Total"].round(2)
want = s.sort_values(["Country", "r", "CustomerId"], ascending=[True, False, True]).groupby("Country").head(3)[["Country", "CustomerId", "Total"]]
want.columns = ["country", "CustomerId", "spend"]
same_table(got, want)
print("SQL.17 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.17
q_17 = """
WITH s AS (SELECT c.Country AS country, c.CustomerId, SUM(i.Total) AS spend FROM Customer c JOIN Invoice i USING (CustomerId) GROUP BY 1, 2), r AS (SELECT *, ROW_NUMBER() OVER (PARTITION BY country ORDER BY ROUND(spend, 2) DESC, CustomerId) AS rn FROM s) SELECT country, CustomerId, spend FROM r WHERE rn <= 3
"""
```

Check the customers at the cutoff. Cent rounding determines rank and the output still gives the original sum.

**Query 18.** Where does the rig switch valve conditions? In **gaps and islands**, an island is a consecutive run and a gap separates runs. Return one row per uninterrupted block of the same `valve` in cycle order, with `valve`, `first_cycle`, `last_cycle` and `cycles`, the run length.

For cycles numbered 1 through 5, suppose the valves are A, A, B, A, A. Numbering only the A rows gives positions 1 through 4. Subtract those positions from the A cycle numbers to get `0, 0, 1, 1`. The two values separate the two runs of A.

**Quick check.** What goes wrong if you group by valve alone?

::: details Answer
Both A runs merge even though a cycle with valve B separates them. The output would conceal a switch away from A and a switch back.
:::

::: details Hint
Pair the valve label with the difference between cycle number and row number within that valve. The difference stays constant inside each run because the cycle IDs increase by one. If IDs skip, decide whether missing cycles break a run before choosing a method.
:::

Write the query in the stub and inspect its result with `sql(q_18)`.

```python exercise=SQL.18
q_18 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.18 correct` or read the first discrepancy.

```python check=SQL.18
got = run(q_18)
h = hy.sort_values("cycle"); grp = (h["valve"] != h["valve"].shift()).cumsum()
want = h.groupby(grp).agg(valve=("valve", "first"), first_cycle=("cycle", "min"), last_cycle=("cycle", "max"), cycles=("cycle", "size")).reset_index(drop=True)
assert len(want) > 1
same_table(got, want)
print("SQL.18 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.18
q_18 = """
WITH g AS (SELECT cycle, valve, cycle - ROW_NUMBER() OVER (PARTITION BY valve ORDER BY cycle) AS grp FROM hydraulic) SELECT valve, MIN(cycle) AS first_cycle, MAX(cycle) AS last_cycle, COUNT(*) AS cycles FROM g GROUP BY valve, grp
"""
```

Check that a return to an earlier valve condition starts a separate output row.

**Query 19.** How much revenue has the retailer earned through each month? Group valid lines by month, then add each monthly total to all earlier totals. Return `month`, `revenue` and `cumulative`, sorted by month.

For monthly revenues of 4, 3 and 5, enumerate the running totals as `4, 4 + 3, 4 + 3 + 5`. Each total includes the current month.

::: details Hint
Once there is one row per month, use `SUM(revenue) OVER (ORDER BY month)` to keep each row and add the revenue up to that row. Use a separate final sort for display.
:::

Write the query in the stub and inspect its result with `sql(q_19)`.

```python exercise=SQL.19
q_19 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.19 correct` or read the first discrepancy.

```python check=SQL.19
got = run(q_19)
want = valid.groupby("month")["revenue"].sum().reset_index(); want["cumulative"] = want["revenue"].cumsum()
same_table(got, want, ordered=True, atol=0.01)
print("SQL.19 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.19
q_19 = """
WITH m AS (SELECT date_trunc('month', invoice_date) AS month, SUM(quantity * price) AS revenue FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') GROUP BY 1) SELECT month, revenue, SUM(revenue) OVER (ORDER BY month) AS cumulative FROM m ORDER BY month
"""
```

Check that the last cumulative value equals the sum of the monthly values.

**Query 20.** What share of each group of new retail buyers returns in the next calendar month? Use valid lines with known customers. A **cohort** groups customers by their first observed valid purchase month. Return `cohort` (start date of that month), `cohort_size`, `returned` and `rate` (returned divided by cohort size). Exclude the last observed month among valid lines with known customers because there is no next month to measure. November buyers have only a partial December 2011 for follow-up. Keep them for this query and flag that shorter window when comparing rates.

Suppose A buys in January and twice in February, B buys only in January, and C first buys in February. January has A and B in its denominator. Only A returns, so January's next-month retention is `1/2`.

**Quick check.** What happens to B if you use an inner join to find the next month's purchases?

::: details Answer
B has no match and disappears. That also removes B from the denominator, so the January rate would be too high.
:::

::: details Hint
Reduce the lines to one row per customer and month. Find each customer's first month, then left-join on the same customer and the next calendar month. Count all cohort members in the denominator and only matched customer IDs in the numerator.
:::

Write the query in the stub and inspect its result with `sql(q_20)`.

```python exercise=SQL.20
q_20 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.20 correct` or read the first discrepancy.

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

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.20
q_20 = """
WITH a AS (SELECT customer_id, date_trunc('month', invoice_date) AS m FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') AND customer_id IS NOT NULL GROUP BY 1, 2), f AS (SELECT customer_id, MIN(m) AS cohort FROM a GROUP BY 1) SELECT f.cohort, COUNT(*) AS cohort_size, COUNT(a2.customer_id) AS returned, COUNT(a2.customer_id) * 1.0 / COUNT(*) AS rate FROM f LEFT JOIN a a2 ON a2.customer_id = f.customer_id AND a2.m = f.cohort + INTERVAL 1 MONTH WHERE f.cohort < (SELECT MAX(m) FROM a) GROUP BY f.cohort
"""
```

Check that a cohort with no returners stays at rate zero if its next month can be observed. The data may omit purchases before the observation period.

**Query 21.** What is the middle credit limit in each reported education category? Return `education` and `median_limit` for `limit_bal`, the credit limit. The **median** is the halfway quantile, the middle of the ordered values. For limits of 10, 20, 30 and 90 in common units, it is `(20 + 30) / 2 = 25`.

::: details Hint
`quantile_cont` at probability one-half takes the middle value for an odd count and averages the middle pair for an even count.
:::

Write the query in the stub and inspect its result with `sql(q_21)`.

```python exercise=SQL.21
q_21 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.21 correct` or read the first discrepancy.

```python check=SQL.21
got = run(q_21)
want = cd.groupby("education")["limit_bal"].median().reset_index(); want.columns = ["education", "median_limit"]
same_table(got, want)
print("SQL.21 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.21
q_21 = """
SELECT education, quantile_cont(limit_bal, 0.5) AS median_limit FROM credit_default GROUP BY education
"""
```

Check that every median uses just its education group. It can lie between two observed limits.

**Query 22.** Which customers have at least four shopping sessions? **Sessionisation** groups ordered events by a rule for starting a new session. Use valid lines with known customers and take the earliest valid line timestamp per customer and invoice. The first invoice starts a session. A later invoice starts one when the gap from the preceding invoice exceeds 30 days. Return `customer_id` and `sessions` for qualifying customers.

Take invoice times at days 0, 30 and 61, all at the same time of day. The gap of exactly 30 days stays within the first session. The following gap of 31 days opens a new one.

::: details Hint
Reduce lines to invoices first. Order each customer's invoices by timestamp and invoice ID. Use `LAG` to read the preceding timestamp and subtract it from the current one. Count missing first gaps and gaps greater than the interval.
:::

Write the query in the stub and inspect its result with `sql(q_22)`.

```python exercise=SQL.22
q_22 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.22 correct` or read the first discrepancy.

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

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.22
q_22 = """
WITH inv AS (SELECT customer_id, invoice, MIN(invoice_date) AS t FROM online_retail WHERE invoice NOT LIKE 'C%' AND quantity > 0 AND price > 0 AND regexp_matches(stock_code, '^[0-9]{5}') AND customer_id IS NOT NULL GROUP BY 1, 2), g AS (SELECT *, t - LAG(t) OVER (PARTITION BY customer_id ORDER BY t, invoice) AS gap FROM inv) SELECT customer_id, COUNT(*) FILTER (WHERE gap IS NULL OR gap > INTERVAL 30 DAY) AS sessions FROM g GROUP BY customer_id HAVING COUNT(*) FILTER (WHERE gap IS NULL OR gap > INTERVAL 30 DAY) >= 4
"""
```

Check that a gap of exactly 30 days keeps the session open. Count session starts per customer before filtering customers.

**Query 23.** What happens if you remove exact duplicate retail lines? Use all lines, including cancellations and invalid lines. Lines are duplicates only when all eight columns agree, with missing values grouped together. Keep the first copy and return one row with `removed_rows` and `removed_revenue`, the sum of quantity times price across extra copies.

Suppose three identical lines are worth £4 apiece and another line is worth £7. Keeping the first identical line removes two rows and £8. The line for £7 stays.

::: details Hint
Rank rows within each group of exact copies. Keep one and count the rest. Since identical copies have the same values, the choice of physical row has no effect on either output.
:::

Write the query in the stub and inspect its result with `sql(q_23)`.

```python exercise=SQL.23
q_23 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.23 correct` or read the first discrepancy.

```python check=SQL.23
got = run(q_23)
d = rt.duplicated(keep="first")
want = pd.DataFrame({"removed_rows": [int(d.sum())], "removed_revenue": [(rt.loc[d, "quantity"] * rt.loc[d, "price"]).sum()]})
same_table(got, want, atol=0.01)
print("SQL.23 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.23
q_23 = """
WITH f AS (SELECT quantity * price AS rev, ROW_NUMBER() OVER (PARTITION BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country ORDER BY invoice) AS rn FROM online_retail) SELECT COUNT(*) AS removed_rows, SUM(rev) AS removed_revenue FROM f WHERE rn > 1
"""
```

Check that the sum uses just the removed copies and preserves the sign of quantity times price. Identical records can represent separate real items, so the query measures the effect of a rule.

**Query 24.** How much did rentals change from one calendar month to the next? Sum `cnt` by calendar year and month from `dteday`. Return `year`, `month`, `rentals` and `mom_pct`, sorted by year and month. Return `NULL` for the first month, which has no observed predecessor.

For three consecutive monthly counts of 80, 100 and 90, the second is up `100 × (100 / 80 − 1) = 25%`. The third is down `100 × (90 / 100 − 1) = −10%`. Each change uses its own preceding month's count.

**Quick check.** Is the first month’s change zero?

::: details Answer
The first change is `NULL` because the preceding total is unknown. A zero change would mean two successive months had the same total.
:::

::: details Hint
Group before applying `LAG`. Order across the entire monthly table so January can look back to December. The series is consecutive here, so the previous row is the previous calendar month.
:::

Write the query in the stub and inspect its result with `sql(q_24)`.

```python exercise=SQL.24
q_24 = """-- write your query"""
```

Run the check on the saved query. Look for `SQL.24 correct` or read the first discrepancy.

```python check=SQL.24
got = run(q_24)
w = bk.assign(year=bk["dteday"].dt.year, month=bk["dteday"].dt.month).groupby(["year", "month"])["cnt"].sum().reset_index(); w.columns = ["year", "month", "rentals"]
w["mom_pct"] = 100 * w["rentals"].pct_change()
same_table(got, w, ordered=True)
print("SQL.24 correct")
```

After your attempt, open the reference query and compare its steps with yours.

```python solution=SQL.24
q_24 = """
WITH m AS (SELECT year(dteday) AS year, month(dteday) AS month, SUM(cnt) AS rentals FROM bike_hourly GROUP BY 1, 2) SELECT year, month, rentals, 100.0 * (rentals / LAG(rentals) OVER (ORDER BY year, month) - 1) AS mom_pct FROM m ORDER BY year, month
"""
```

Check for a missing change at the start of the series and a computed change at the turn of the year.
