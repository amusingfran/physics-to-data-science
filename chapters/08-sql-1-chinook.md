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

Before renewing its music licences, the Chinook shop has to decide where to advertise and which parts of the catalogue to keep. Which billing countries bring in the most sales? Which genres earn that money? Which tracks have no recorded sale? A query can give a plausible answer even after counting the same purchase several times.

By the end you can

- say what each row represents and choose the fields that link tables,
- filter both individual purchases and groups of purchases,
- bring sale and catalogue information together and reconcile the totals,
- find catalogue items without sales and handle missing values safely.

You will use [DataFrames and dictionaries](01-python-for-julia-users.html). You can start here without knowing SQL.

## The data

Use the notebook setup cell to locate the database file. Python includes the SQLite reader. The later exercises use a common table expression (CTE), a temporary name for the result of a query inside a larger statement.

Chinook comes as a SQLite file. SQLite stores and reads tables in a local database file. A **relational database** stores related facts in separate tables and links them by **keys**, fields that identify rows or match them across tables. For example, `InvoiceId` identifies an invoice header and appears on each of its purchase lines.

The **grain** tells you what one row represents. In `Invoice` it is one purchase with its total. In `InvoiceLine` it is one purchase line for a track, with a unit price and quantity. In `PlaylistTrack` it is one track's membership in a playlist.

| Related tables | What they describe |
|---|---|
| `Artist`, `Album`, `Track`, `Genre`, `MediaType` | The catalogue |
| `Playlist`, `PlaylistTrack` | Playlists and their membership |
| `Customer`, `Employee` | People |
| `Invoice`, `InvoiceLine` | Purchases and their lines |

Import the course helpers. Here `path` locates the file, `sql` runs queries in DuckDB, and `style` prepares the plotting interface. This setup produces no table.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
```

Read the SQLite tables into a dictionary of DataFrames. DuckDB can attach SQLite with an extension. The helper below takes a local route through pandas and converts date text to date and time values.

::: details Going deeper
The loader asks SQLite's catalogue, `sqlite_master`, for table names. It reads each named table with `pd.read_sql`, closes the connection, and parses the date columns with `pd.to_datetime`.
:::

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

The printed dictionary gives row counts. The count for `InvoiceLine` is larger than the count for `Invoice`, as you would expect when one purchase can have several lines.

What does a customer row look like? `FROM` names the input table, `SELECT *` requests all its columns, and `LIMIT` caps the number of rows returned. Without `ORDER BY`, the preview has no guaranteed order. Python's `**CH` passes each dictionary entry as a named argument, so DuckDB can resolve `Customer` and the other tables.

```python
sql("SELECT * FROM Customer LIMIT 3", **CH)
```

Read across a row to see which fields belong to the customer. A blank or `NaN` in the display can represent SQL `NULL`, the marker for missing or unknown information.

The folded setup defines `run`, which reports a short query error, and `same_table`, which compares your answer with an expected table. It allows small rounding differences from floating-point arithmetic. These definitions produce no visible output.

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

What total should later queries recover? Here **revenue** means sales value summed over the stated transactions and period. An **aggregate** reduces a group of rows to one value. Without a grouping clause, these aggregates use the full input. `COUNT(*)` counts rows, `COUNT(DISTINCT CustomerId)` counts different known buyers, and `SUM` adds the invoice totals. `MIN` and `MAX` find the earliest and latest dates. `AS` gives an output column a name, called an alias.

```python
sql("""
SELECT COUNT(*) AS invoices, COUNT(DISTINCT CustomerId) AS customers,
       MIN(InvoiceDate) AS first_day, MAX(InvoiceDate) AS last_day, SUM(Total) AS revenue
FROM Invoice
""", **CH)
```

The file records 412 invoices from 59 buyers. The dates run from 2021-01-01 to 2025-12-22. Use \$2,328.60 as the control total for full-store revenue. This sample shifts Chinook's original 2009–2013 dates to 2021–2025.

Now check coverage. `COUNT(column)` counts filled values, so subtract it from `COUNT(*)` to get the missing count. A **subquery** is a query nested inside a query. Each parenthesised count below returns a single value, so it is a **scalar subquery**.

```python
sql("""
SELECT COUNT(*) AS tracks, COUNT(Composer) AS with_composer,
       (SELECT COUNT(*) FROM Customer) AS customers, (SELECT COUNT(Company) FROM Customer) AS with_company,
       (SELECT COUNT(State) FROM Customer) AS with_state,
       (SELECT COUNT(DISTINCT Quantity) FROM InvoiceLine) AS distinct_quantities
FROM Track
""", **CH)
```

| Coverage check | Result |
|---|---:|
| Tracks without a composer | 3,503 − 2,526 = 977 |
| Customers with a company | 10 of 59 |
| Customers with a state | 30 |
| Distinct line quantities | 1 |

The quantity is one unit on every line in this file. Keep the quantity in the revenue calculation so the method also works on sales of multiple units.

## From SELECT to HAVING

### Which billing countries bring in the most revenue?

Put invoices with the same billing country in one group and add their totals. For invoice amounts of \$2 and \$5 billed to one country and \$3 billed to another, the first group has revenue \$2 + \$5 = \$7. The second has \$3. Each output row now describes a country. Use `Invoice.BillingCountry` to answer this question. `Customer.Country` describes the customer's address on file.

Use `GROUP BY` to choose the field defining the groups. `ORDER BY revenue DESC` sorts largest first, then `LIMIT` takes the leading rows.

```python
sql("""
SELECT BillingCountry AS country, COUNT(*) AS invoices, SUM(Total) AS revenue
FROM Invoice
GROUP BY BillingCountry
ORDER BY revenue DESC
LIMIT 6
""", **CH)
```

Look at the first row. The USA leads with \$523.06 across 91 invoices. The remaining rows show Canada, France, Brazil, Germany and the United Kingdom in revenue order.

Recreate the same result in pandas. As in [Chapter 1](01-python-for-julia-users.html), `groupby` forms groups. In `.agg`, each pair gives the source column and the operation. Here `size` counts rows and `sum` adds money.

```python
inv = CH["Invoice"]
by_country = (inv.groupby("BillingCountry")
                  .agg(invoices=("InvoiceId", "size"), revenue=("Total", "sum"))
                  .sort_values("revenue", ascending=False).head(6))
by_country
```

Compare country order, invoice counts and revenue with SQL. The values agree, although pandas displays the group label as a row index.

### Which countries qualify in a recent period?

Imagine four invoices. Country A has two recent invoices and one old invoice. Country B has one recent invoice. Remove the old invoice first, then apply a minimum of two invoices per country. A passes and B drops out.

Read a query in logical order. `FROM` supplies the rows. `WHERE` keeps qualifying rows before `GROUP BY` forms groups. `HAVING` filters those groups after you can compute their aggregates. `SELECT` shapes the output, `ORDER BY` sorts it, and `LIMIT` takes a prefix of that order.

In the store data, keep invoices on or after the start of 2024, then require at least eight in a billing country. `DATE '2024-01-01'` is a date literal, a date written directly in the query.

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

Germany was fifth across the full file. It drops out because its recent invoice count is below the cutoff.

**Quick check.** Where would you put the rule “total revenue of at least \$100”?

::: details Answer
Use `HAVING SUM(Total) >= 100`. The total exists only after the invoices have been grouped.
:::

::: details Going deeper
DuckDB, PostgreSQL and BigQuery support `LIMIT` and typed `DATE` literals. SQL Server uses `TOP` for this kind of limit. `ORDER BY` can refer to a `SELECT` alias. DuckDB also supports some alias references in `WHERE`. For portable filtering, use input columns there. A conditional count uses `COUNT(*) FILTER (WHERE ...)` in DuckDB and PostgreSQL and `COUNTIF(...)` in BigQuery.
:::

Plot the leading billing countries and divide the largest total by all invoice revenue.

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

The USA accounts for 22% of the total. The bar measures recorded sales value, so it does not show the gain an advertising campaign would produce.

## Joins, and the fan-out trap

### How does a line acquire a genre?

An invoice line has a track key. The track has a genre key. A **join** pairs rows across tables using a matching rule. `JOIN ... ON` here is an **inner join**, so only pairs that satisfy the key comparison survive. Short table aliases such as `il` let you identify the source of a column as `il.TrackId`.

Suppose one line buys two units at \$3 each and a second buys one at \$4. If both tracks are Rock, their contribution is $2\times3+1\times4=10$ dollars. In general, genre revenue is $\sum_i p_i q_i$, where $i$ indexes lines for that genre, $p_i$ is the unit price and $q_i$ the quantity. Each line should find one track and each track one genre.

Follow the keys and group by genre name. `COUNT(DISTINCT t.TrackId)` counts different tracks sold, even if one title sold repeatedly.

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

Rock leads with \$826.65 across 745 distinct tracks sold. TV Shows also appears among the leaders. The catalogue includes video.

### Can you recover the till total three ways?

**Reconciliation** means comparing independently computed totals for the same scope and investigating any difference. Here the three paths are invoice headers, invoice lines, and genre totals from those lines. `USING (TrackId)` is shorthand for equating the same-named key in the two input tables.

The next cell computes all genre totals and compares the three paths. `np.isclose` allows for floating-point rounding. An `assert` stops execution if the condition fails.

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

All three paths give \$2,328.60. Agreement supports the totals. A dropped row and an extra row with equal value could still cancel, so also check row counts and key coverage.

### How can a successful query invent revenue?

Take one \$10 invoice with \$6 and \$4 lines. After joining the header to the lines, both result rows carry the same \$10 header. Adding that repeated column gives \$10 + \$10 = \$20. Adding the line amounts gives \$6 + \$4 = \$10. **Fan-out** repeats an input row when it has multiple matches.

Run the faulty calculation on purpose. Count the output rows alongside the sum of the repeated header values.

```python
sql("""
SELECT SUM(i.Total) AS naive_revenue, COUNT(*) AS rows_after_join
FROM Invoice i
JOIN InvoiceLine il ON il.InvoiceId = i.InvoiceId
""", **CH)
```

The joined result has 2,240 rows at line grain.

The faulty sum is \$20,848.62, almost nine times the control total. SQL evaluated the request as written.

A line can also find several playlist memberships for its track. Join the lines to those memberships and test whether line grain still holds.

```python
sql("""
SELECT COUNT(*) AS rows_after_join, SUM(il.UnitPrice * il.Quantity) AS revenue
FROM InvoiceLine il
JOIN PlaylistTrack pt ON pt.TrackId = il.TrackId
""", **CH)
```

The result expands to 5,572 rows and the sum becomes \$5,738.28. With full credit to every matching playlist, the same sale can contribute to several playlists. The playlist sums answer a different question from total store sales.

Before each join, identify which keys can repeat on each side. If you need to compare amounts at invoice grain, first sum the lines per invoice. Compare row counts and comparable totals before and after the join.

### Can discrepancies hide in an overall total?

Yes. One invoice can be too high by the same amount that another is too low. Compare header and line totals within each invoice. `ABS` takes the absolute difference, and `HAVING` keeps discrepancies greater than half a cent.

```python
sql("""
SELECT i.InvoiceId, i.Total AS header_total, SUM(il.UnitPrice * il.Quantity) AS lines_total
FROM Invoice i JOIN InvoiceLine il USING (InvoiceId)
GROUP BY i.InvoiceId, i.Total
HAVING ABS(i.Total - SUM(il.UnitPrice * il.Quantity)) > 0.005
""", **CH)
```

The result has no rows. No matched invoice exceeds the tolerance. This inner join would miss a header without any lines, so check key coverage separately if the source can contain orphan records.

### Which tracks have no sale?

A `LEFT JOIN` keeps each left row. When no right row matches, the right columns are filled with `NULL`. For tracks 21 and 22 and a sale of track 21 on line 7, the result contains pairs (21, 7) and (22, NULL). An **anti-join** keeps just the left rows with no match. Test a right-side field such as `InvoiceLineId` that is always filled on a real match.

Run the anti-join and count the surviving tracks. `IS NULL` tests for a missing value.

```python
sql("""
SELECT COUNT(*) AS never_sold
FROM Track t
LEFT JOIN InvoiceLine il ON il.TrackId = t.TrackId
WHERE il.InvoiceLineId IS NULL
""", **CH)
```

There are 1,519 such tracks. Reproduce that count in pandas with `merge(how="left")` and `isna()`. Take care when the keys themselves can be missing, since the tools handle those keys differently.

```python
tr, il = CH["Track"], CH["InvoiceLine"]
merged = tr.merge(il[["TrackId", "InvoiceLineId"]], on="TrackId", how="left")
print("pandas never sold:", int(merged["InvoiceLineId"].isna().sum()), "| tracks:", len(tr))
```

pandas gives the same count. Dividing 1,519 by the 3,503 catalogue tracks gives about 43%. “Never sold” refers to the invoices in this file.

::: details Going deeper
pandas may match missing merge keys to each other. An ordinary SQL equality join does not match two NULL keys. For grouping, pandas drops missing group labels by default, while SQL retains a NULL group.
:::

**Quick check.** One track on an album has never sold, and another track has a sale. Should the album appear in a list of albums with zero sales?

::: details Answer
No. At album grain any sale anywhere on the album counts as a match. Find the album keys represented in sales, then look for catalogue albums absent from that set.
:::

Plot the leading genres using the reconciled full genre table. Read the title as Rock's share of all sales.

```python hide
g = by_genre.sort_values("revenue", ascending=False).head(10)
fig, ax = plt.subplots()
ax.barh(g["genre"][::-1], g["revenue"][::-1], color=C.aqua)
ax.set_xlabel("Revenue 2021-2025 (USD)")
ax.set_title(f"Rock alone brings {g['revenue'].iloc[0] / total_lines:.0%} of revenue")
plt.show()
```

Rock makes up about 35.5% of recorded revenue, from \$826.65 divided by the store total. The plot describes sales value by genre and leaves licence costs out.

## NULLs, CASE and dates

### How do you test for a missing value?

Suppose the company entries in three rows are `'A'`, `''` and `NULL`. Only the third satisfies `IS NULL`. An empty string is a known value. Equality against NULL yields unknown, and `WHERE` accepts only true conditions.

Compare the tests in one query. `FILTER (WHERE ...)` restricts the rows used by the attached count.

```python
sql("""
SELECT COUNT(*) AS customers,
       COUNT(Company) AS with_company,
       COUNT(*) FILTER (WHERE Company = NULL) AS equals_null,
       COUNT(*) FILTER (WHERE Company IS NULL) AS is_null
FROM Customer
""", **CH)
```

Equality to NULL selects zero customers. `IS NULL` finds 49 with no recorded company.

What about employees who manage nobody? If the reporting list is `2, 4, NULL`, asking whether employee 3 is outside it requires checking that 3 differs from every entry. The comparison with NULL is unknown. Try the `NOT IN` version on the employee table, where the general manager has no `ReportsTo` value.

```python
sql("""
SELECT EmployeeId, FirstName, LastName, ReportsTo FROM Employee
WHERE EmployeeId NOT IN (SELECT ReportsTo FROM Employee)
""", **CH)
```

The result is empty. Instead use `NOT EXISTS` to ask whether the inner query finds any matching report for the current employee. The inner query refers to `e.EmployeeId` from the outer query. That reference makes it a **correlated subquery**. `SELECT 1` supplies a placeholder, since the test cares only whether a row exists.

```python
sql("""
SELECT EmployeeId, FirstName, LastName FROM Employee e
WHERE NOT EXISTS (SELECT 1 FROM Employee x WHERE x.ReportsTo = e.EmployeeId)
ORDER BY EmployeeId
""", **CH)
```

Five employees have no recorded direct reports. Use the IDs in the result to see who they are.

Grouping has its own missing-value rule. SQL puts missing state values together, then `COUNT(*)` counts all rows in that group. `AVG(column)` instead averages only filled values, as `COUNT(column)` counts only filled values. Compare the SQL state counts with pandas grouping.

```python
print("pandas groupby('State') sees", int(CH["Customer"].groupby("State").size().sum()), "of", len(CH["Customer"]), "customers")
sql("SELECT State, COUNT(*) AS customers FROM Customer GROUP BY State ORDER BY customers DESC, State LIMIT 3", **CH)
```

pandas counts 30 of the 59 customers under its default grouping rules. The largest SQL group consists of the 29 customers whose state is missing. Here `dropna=False` would keep that group in pandas.

### What happens at a class boundary?

`CASE` returns the result for its first true `WHEN`, using `ELSE` if none is true. Think of it as `if` and `elif` in Python. Test durations of 2, 3, 6 and 10 minutes against cutoffs of 3, 6 and 10 minutes. Equality fails a strict “less than” test, so a track of exactly 3 minutes enters the second class.

Apply the rules in milliseconds. The scalar subquery supplies the full catalogue count. Multiplying each class count by 100 and dividing by the catalogue count gives its percentage. The label `over 10 min` includes the boundary of exactly 10 minutes.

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

The longest class averages \$1.80, compared with \$0.99 in the other classes.

That class also has low composer coverage. Only 41 of its 260 tracks have a composer recorded.

Check the genre composition of that class to see what the duration is picking up.

```python
sql("""
SELECT g.Name AS genre, COUNT(*) AS long_tracks
FROM Track t JOIN Genre g USING (GenreId)
WHERE t.Milliseconds >= 600000
GROUP BY g.Name ORDER BY long_tracks DESC LIMIT 4
""", **CH)
```

The leading rows contain TV Shows, Drama and Sci Fi & Fantasy, alongside Rock. A statistic per track or per minute over the full catalogue mixes music and video.

### How do you compare months?

`year()` extracts a calendar year. `date_trunc('month', ...)` maps every timestamp in the same month to its first day. For example, April 2 and April 28 both become April 1, while May 1 becomes May 1. Group on the full truncated date to keep April of different years separate.

Start with a yearly table and use the first and last observations to see how far each year is covered.

```python
sql("""
SELECT year(InvoiceDate) AS year, COUNT(*) AS invoices, SUM(Total) AS revenue,
       MIN(InvoiceDate) AS first_day, MAX(InvoiceDate) AS last_day
FROM Invoice GROUP BY 1 ORDER BY 1
""", **CH)
```

The yearly output has 83 invoices in each of the first four years and 80 in the last. The unusually regular counts are a clue that this is a sample store. Read the annual revenue values from the output.

Now make a monthly table. In pandas, rounding revenue to cents before calling `.mode()` lets you count repeated amounts without splitting them over floating-point noise. A mode is a most frequent value.

```python
monthly = sql("""
SELECT date_trunc('month', InvoiceDate) AS month, SUM(Total) AS revenue
FROM Invoice GROUP BY 1 ORDER BY 1
""", **CH)
print(len(monthly), "months; mean", round(monthly["revenue"].mean(), 2), "min", monthly["revenue"].min(), "max", monthly["revenue"].max())
mode = monthly["revenue"].round(2).mode().iloc[0]
print("most common monthly revenue:", mode, "in", int((monthly["revenue"].round(2) == mode).sum()), "months")
```

| Monthly summary | Value |
|---|---:|
| Months | 60 |
| Mean | \$38.81 |
| Minimum | \$23.76 |
| Maximum | \$52.62 |
| Most frequent revenue | \$37.62 |
| Months at that amount | 43 |

::: details Going deeper
DuckDB and MySQL use `year(x)`. PostgreSQL and BigQuery support `EXTRACT(YEAR FROM x)`. DuckDB and PostgreSQL accept `date_trunc('month', x)`, while BigQuery puts the value first in `DATE_TRUNC(x, MONTH)`. DuckDB's integer division with `/` returns a fractional result. In PostgreSQL, two integer operands truncate, so use a decimal operand such as `100.0`.
:::

Plot the months on one axis, with the mean as a dashed reference.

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

The plot shows no clear trend. The repeated monthly totals make this useful for practising the method, with little basis for forecasting a real shop.

**Quick check.** Would grouping by month number alone give a chronological sales series?

::: details Answer
No. It combines every January, every February and so on across the years. Group by the first date of each distinct month.
:::

## Subqueries and CTEs

### What does it mean to spend more than the average customer?

Suppose A has invoices of \$2 and \$4, B has one of \$3, and C has one of \$9. Their total spends are \$6, \$3 and \$9. The customer mean is $(6+3+9)/3=6$ dollars, so C alone spends strictly above it. Averaging the four invoices instead gives $18/4=4.50$, a mean per invoice.

A **common table expression**, or **CTE**, names an intermediate query result within a statement. Use `WITH spend AS (...)` to build a table at customer grain. Then use its mean in a scalar subquery and select the customers above that mean.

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

The overall customer mean is \$39.47, and 22 customers exceed it.

The mean of that selected group is \$42.35. A cutoff near the middle of this sample's narrow spend range does not identify customers with very different purchasing habits.

Rebuild customer totals from lines in stages. The first CTE calculates an amount for each invoice line, the second sums those amounts per customer, and the outer query attaches customer country and aggregates again. Read each stage by stating its grain.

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

The USA has 13 customers averaging \$40.24.

Canada has eight averaging \$37.99. The leading country revenues agree with the billing-country sums here. Keep the country definitions explicit in a report, since the two fields can answer different questions.

Check the one-row-per-customer result in pandas and compare both the sum and the count above the mean.

```python
cust_total = CH["Invoice"].groupby("CustomerId")["Total"].sum()
print("customers:", len(cust_total), "| sum of customer totals:", round(cust_total.sum(), 2), "| above the mean:", int((cust_total > cust_total.mean()).sum()),
      "| min and max spend:", round(cust_total.min(), 2), round(cust_total.max(), 2))
```

The 59 customer totals sum to \$2,328.60. The count above the mean agrees with SQL.

The smallest and largest customer totals are \$36.64 and \$49.62.

**Quick check.** If you average invoice totals directly, which kind of customer contributes more observations?

::: details Answer
A customer with more invoices contributes more observations. Group by customer first to give each customer one value in the mean.
:::

### If you see this, use this

State the grain before you count or sum. Filter rows before grouping and totals after grouping. Reconcile sums over the same scope. Use a missing-match test when asking what never occurred.

| If you see this | Use this |
|---|---|
| A date cutoff and a minimum group count | `WHERE` for dates, `HAVING` for counts |
| Totals inflate after adding detail | Check key multiplicity and sum at the right grain |
| Missing matches or missing values | `NOT EXISTS` or a left join with `IS NULL` |
| An average over customer totals | A customer-grain CTE followed by a scalar mean |

## Exercises

Write each SQL query in the named string. Preview your answer with `sql(q_k, **CH)` and run the check. Check the result's grain and column names before opening the solution.

**Exercise 8.1.** Write `q_1`: for each customer country (`Customer.Country`) with at least 3 distinct customers who have an invoice, return `country`, `customers` (distinct customers) and `revenue` (sum of `Invoice.Total`).

::: details Hint
Start with the customer key and ask whether to count invoices or people. Check the threshold after grouping by the address on the customer table.
:::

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

::: details Hint
Draw the path of keys from one sale line to one artist. Identify the amount that belongs to the line before joining.
:::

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

::: details Hint
Avoid selecting albums just because one of their tracks is unsold. Ask whether any track on each album has a matching sale.
:::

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

::: details Hint
Look for the absence of a matching report for each employee. The same table can appear under two aliases.
:::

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

::: details Hint
Build the customer totals first and compare each with the mean of that intermediate table.
:::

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

**"Which countries should we advertise in?"** Deliver country-level revenue, number of customers and revenue per customer. Name the country field you used and reconcile the full totals. The USA leads in recorded sales, but a few dollars' difference in revenue per customer can be unstable in countries with few buyers. To estimate the impact of advertising, compare outcomes after varying who receives it.

**"Which part of the catalogue can we drop?"** List the 1,519 unsold tracks by genre and album. Define the observation window so the owner can distinguish “absent from recorded sales” from any claim about demand. Identify albums with zero sales at album grain. Account for video and music having different prices and consider licence costs before recommending removals.

**"Can you give me a number for the board?"** State the period, currency and inclusion rules, including how tax and refunds are treated if those data are available. Include revenue from the headers and from the lines, along with the invoice-level check and its tolerance.

## Interview

**What is the difference between WHERE and HAVING?**

::: details Answer
`WHERE` can remove individual invoice rows before the groups exist. `HAVING` can remove a billing country after you count its qualifying invoices. Filtering rows early can reduce how much work grouping has to do.
:::

**You join orders to order lines and sum the order total. The result is too large. Why, and how do you fix it?**

::: details Answer
Each matching line repeats the header amount. Sum the price times quantity at line grain, or first sum lines to one row per order and then join. Reconcile the new total against the one computed at header grain.
:::

**Why does `NOT IN (subquery)` return nothing when the subquery has a NULL?**

::: details Answer
To accept an ID as absent, SQL would have to establish that it differs from every returned value. The comparison with NULL is unknown. Eliminate NULLs from the subquery or ask whether a matching row exists with `NOT EXISTS`.
:::

## Take it further

Find customers who bought tracks in exactly one genre. Begin with a customer and genre pair for every purchase line, then count distinct genres per customer. Reproduce the result using pandas grouping and `.nunique()`, which counts distinct filled values. Compare the returned IDs and check that both methods started from the same purchase lines. Continue with the [SQL practice chapter](90-sql-gym.html).

- Anthony Molinaro, *SQL Cookbook* (O'Reilly), recipes for joins, NULLs and dates.
- Markus Winand, *SQL Performance Explained*, and its free web version at use-the-index-luke.com.
- The DuckDB documentation at duckdb.org/docs, especially the SQL introduction and the friendly SQL page.
