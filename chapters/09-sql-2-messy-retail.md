---
id: "09"
title: "SQL II: messy retail data"
part: industry
weeks: "8"
hours: 24
data: [online_retail]
summary: Clean a million-line retail log with a documented waterfall, then use window functions, cohorts and RFM to describe customers, and know what the engine does with your query.
---

## The problem

A UK retailer selling gifts and homeware wants a sales figure for finance and a list of customers the sales team should call. The invoice export contains postage, cancellations and repeated lines. Some purchases have no customer identifier. Which rows belong in the sales figure, and which can tell you whether a specific buyer returned?

By the end you can

- reconcile the sales figure with the raw export and show how cleaning choices affect it,
- compare months and rank products within countries,
- measure repeat buying for groups with comparable follow-up,
- describe customers by how recently and often they buy and how much they spend,
- read a query plan and distinguish estimates from measured row counts.

You will use [grain, grouping, CASE, NULL, joins and named intermediate query results](08-sql-1-chinook.html).

## The data

A reconciliation waterfall tracks how each cleaning choice changes a starting total. The final customer view uses RFM, short for recency, frequency and monetary value.

Online Retail II from the UCI repository records a real UK retailer. The grain is one invoice line. `invoice` identifies the order, `stock_code` identifies an item, and `invoice_date` records the purchase date and time. `price` is per unit in pounds sterling (GBP). Multiply it by `quantity` to get the signed value of the line. A negative value lowers the raw sum. `customer_id` identifies known buyers and `country` records the country in the export.

Import the helpers for tables and queries. The `time` module is for the timing comparison near the end. This cell produces no table.

```python
import time
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
```

Define the folded exercise helpers. `run` shortens error messages and `same_table` compares query results, allowing small rounding differences. These definitions produce no visible output.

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

Load the file as a DataFrame for pandas. DuckDB can also query the course table `online_retail`. In the preview, read across a line to find the quantity and the unit price. In the printed summary, `.nunique()` counts distinct filled identifiers, so the count of known customers excludes missing IDs.

```python
retail = load("online_retail")
print(f"{len(retail):,} lines, {retail['invoice'].nunique():,} invoices, {retail['customer_id'].nunique():,} customers")
print(retail["invoice_date"].min(), "to", retail["invoice_date"].max())
print(f"gross value of all lines: {(retail['quantity'] * retail['price']).sum():,.2f}")
retail.head(3)
```

| Raw export check | Result |
|---|---:|
| Lines | 1,067,371 |
| Distinct invoices | 53,628 |
| Distinct known customers | 5,942 |
| First timestamp | 2009-12-01 07:45 |
| Last timestamp | 2011-12-09 12:50 |
| Signed sum of all lines | GBP 19,287,250.57 |

The last timestamp is the first thing to check before making a month-to-month claim. Group by the start of the month as in [Chapter 8](08-sql-1-chinook.html), then sort latest first to see how much of the most recent period is present.

```python
sql("""
SELECT date_trunc('month', invoice_date) AS month, COUNT(*) AS lines, COUNT(DISTINCT invoice) AS invoices
FROM online_retail
GROUP BY 1 ORDER BY 1 DESC LIMIT 4
""")
```

December 2011 has 25,526 lines and November has 84,711. December stops on the ninth. A full-month comparison needs the rest of December, or you can explicitly compare equal spans of the two months.

## Cleaning as a waterfall

### Which lines belong in product sales?

Start with rules you can explain to finance. A **flag** is a true-or-false column that marks an observation meeting a condition.

| Flag | Rule and purpose |
|---|---|
| Cancellation | Invoice starts with `C`. Report these reversal records separately. |
| Non-product | Stock code lacks five opening digits. This rule screens for postage, charges, manual adjustments, vouchers and other exceptional codes. |
| Bad quantity | Quantity is zero or negative. The kept sales measure requires positive units. |
| Bad price | Unit price is zero or negative. The kept measure requires a positive price. |
| Exact duplicate | Every field matches an earlier line under the chosen rule. Keep one copy. |
| Anonymous | Customer ID is missing. Keep otherwise qualifying sales and omit them from customer histories. |

The code pattern is a rule for this export. An unusual code could still be a real product, and matching fields alone cannot establish that a line was recorded twice by mistake.

### How can you count extra copies and keep the rows?

Consider three lines with the same invoice and item, with quantities 2, 2 and 3 and the same unit price. If all other fields also agree, the first two lines belong to one group of exact matches. Number them 1 and 2. The line with quantity 3 is in a different group and gets number 1. Flag the row numbered 2 as a duplicate.

A **window function** calculates something for each row while retaining the input rows. `OVER` describes how the function sees the rows. `PARTITION BY` splits them into groups called **partitions**. `ROW_NUMBER()` numbers the rows within each partition, starting at 1. `ORDER BY` gives the order within the partition. Here all fields tie within an exact-match partition, so any copy can come first and their values are identical.

Flag the raw lines. `LIKE 'C%'` checks for an initial C followed by any suffix. A **regular expression** describes a text pattern. In `'^[0-9]{5}'`, `^` means the start of the code, `[0-9]` means a digit, and `{5}` requires five. pandas adds up each flag, treating true as one and false as zero. `.loc` selects the corresponding lines for each revenue sum.

```python
flagged = sql("""
SELECT *, quantity * price AS revenue,
       invoice LIKE 'C%'                          AS is_cancellation,
       NOT regexp_matches(stock_code, '^[0-9]{5}') AS is_non_product,
       quantity <= 0                              AS is_bad_quantity,
       price <= 0                                 AS is_bad_price,
       ROW_NUMBER() OVER (PARTITION BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country
                          ORDER BY invoice) > 1   AS is_duplicate,
       customer_id IS NULL                        AS is_anonymous
FROM online_retail
""")
rules = ["is_cancellation", "is_non_product", "is_bad_quantity", "is_bad_price", "is_duplicate"]
alone = pd.DataFrame({"lines": flagged[rules].sum(), "revenue": [flagged.loc[flagged[r], "revenue"].sum() for r in rules]})
alone.round(2)
```

The flag totals overlap. For example, a cancellation with quantity −2 and price GBP 3 contributes −6 to the cancellation total and −6 to the bad-quantity total. Adding both entries would count the same −6 twice.

### Which number goes in the sales report?

A **waterfall** assigns each row to the first applicable rule in a stated order. For a cancellation worth −6, a postage line worth 4 and a kept product line worth 10, the signed raw sum is $-6+4+10=8$. The kept sum is 10. The cancellation always goes to the cancellation row, even though it also fails the quantity rule.

Use `CASE` to assign one reason per line, followed by `COUNT(*)` and `SUM(revenue)` for each reason. Here `GROUP BY 1` groups by the first output expression, the reason. Inspect both columns in the resulting waterfall.

```python
waterfall = sql("""
SELECT CASE WHEN is_cancellation  THEN '1 cancellation'
            WHEN is_non_product   THEN '2 non-product code'
            WHEN is_bad_quantity  THEN '3 quantity <= 0'
            WHEN is_bad_price     THEN '4 price <= 0'
            WHEN is_duplicate     THEN '5 exact duplicate'
            ELSE '6 kept' END AS reason,
       COUNT(*) AS lines, SUM(revenue) AS revenue
FROM flagged
GROUP BY 1 ORDER BY 1
""", flagged=flagged)
waterfall["revenue"] = waterfall["revenue"].round(2)
waterfall
```

The cancellations remove GBP 1,526,667.86 of negative value, while excluded non-product lines account for GBP 704,923.03 of positive value. The kept sum is higher than the raw sum because the negative value removed is larger in magnitude than the positive exclusions combined. The quantity and price buckets have zero total at this stage. The earlier rules have already claimed rows that may carry nonzero amounts.

**Quick check.** If a line is both non-product and a cancellation, which bucket changes?

::: details Answer
Only the cancellation bucket. The earlier rule wins, so the non-product bucket describes lines that survived the cancellation rule.
:::

Reconcile all reasons to the raw count and signed value. Then repeat in pandas using `.duplicated(keep="first")` to mark extra copies and `np.select` to take the first true rule. The comparison uses `.to_numpy()` to compare the values by position after both tables put the reasons in the same order.

```python
gross = (retail["quantity"] * retail["price"]).sum()
print(f"sum of all steps {waterfall['revenue'].sum():,.2f} | gross value in pandas {gross:,.2f}")
assert np.isclose(waterfall["revenue"].sum(), gross, atol=0.05) and waterfall["lines"].sum() == len(retail)

# the same waterfall in pandas, as an independent check
r = retail.assign(rev=retail["quantity"] * retail["price"])
dup = r.duplicated(keep="first")
reason = np.select([r["invoice"].str.startswith("C"), ~r["stock_code"].str.match(r"^[0-9]{5}"), r["quantity"] <= 0, r["price"] <= 0, dup],
                   ["1 cancellation", "2 non-product code", "3 quantity <= 0", "4 price <= 0", "5 exact duplicate"], "6 kept")
pd_wf = r.groupby(reason).agg(lines=("rev", "size"), revenue=("rev", "sum"))
assert (pd_wf["lines"].to_numpy() == waterfall["lines"].to_numpy()).all()
assert np.allclose(pd_wf["revenue"].to_numpy(), waterfall["revenue"].to_numpy(), atol=0.01)
print("pandas waterfall matches SQL line for line and to the cent")
```

The count across the waterfall is 1,067,371 and the signed sum is GBP 19,287,250.57, as in the raw file. The reason counts agree with pandas. The printed “to the cent” describes the displayed agreement. The code allows an absolute tolerance plus NumPy's default relative tolerance, which grows with the amounts. For a strict penny reconciliation, use integer pence with an explicit rounding policy, or set the relative tolerance to zero and choose the absolute tolerance for that policy.

::: details Going deeper
DuckDB uses `regexp_matches` for the pattern here. PostgreSQL can use its `~` operator and BigQuery uses `REGEXP_CONTAINS`. DuckDB offers `GROUP BY ALL` to group by selected expressions that are outside aggregates and `SELECT * EXCLUDE (...)` to omit named columns. Check the equivalent syntax before moving a query between engines.
:::

### Which rows can contribute to which answers?

Create `sales` from the lines with no exclusion flag. `.any(axis=1)` asks whether any rule is true across the columns of a row. The tilde `~` reverses that mask, a true-or-false selector. Read the clean total, the anonymous portion and the cancellation total separately.

```python
sales = flagged[~flagged[rules].any(axis=1)].drop(columns=rules + ["is_anonymous"])
sales = sales.sort_values(["invoice_date", "invoice", "stock_code", "quantity", "price"], kind="stable", ignore_index=True)
print(f"kept {len(sales):,} lines, revenue {sales['revenue'].sum():,.2f}")
print(f"of which without customer id: {sales['customer_id'].isna().sum():,} lines, {sales.loc[sales['customer_id'].isna(), 'revenue'].sum():,.2f}")
print(f"returns (cancellations): {waterfall.loc[0, 'revenue']:,.2f} = {-waterfall.loc[0, 'revenue'] / sales['revenue'].sum():.1%} of clean sales")
sales.head(3)
```

| Report scope | Lines | Signed value (GBP) |
|---|---:|---:|
| Kept product sales | 1,003,214 | 19,642,692.15 |
| Of those, missing customer ID | 226,637 | 2,574,124.18 |
| Cancellations, reported separately | 19,494 | −1,526,667.86 |

Keep otherwise qualifying anonymous purchases in sales. Exclude them when measuring repeat buying, since the file cannot link their purchase histories. The cancellation magnitude is 7.8% of clean sales. Report it separately because a cancellation may refer to a purchase in another month.

How sensitive is the headline to removing duplicate lines? Recalculate with every other exclusion still active and keep all identical copies.

```python
no_dedup = flagged[~flagged[["is_cancellation", "is_non_product", "is_bad_quantity", "is_bad_price"]].any(axis=1)]
print(f"if duplicates were kept: {no_dedup['revenue'].sum():,.2f}, i.e. {no_dedup['revenue'].sum() / sales['revenue'].sum() - 1:+.1%}")
```

Keeping the copies raises the figure to GBP 20,108,995.40, an increase of 2.4%. This quantifies the effect of a policy decision. Confirming whether to remove copies requires evidence such as a unique original line identifier or a source ledger.

## Window functions

### How much did revenue change since the previous month?

Aggregate to one row per month first. With monthly revenues of 100, 120 and 90, the previous values are NULL, 100 and 120. The relative change is $R_t/R_{t-1}-1$, where $R_t$ is the current month's revenue and $R_{t-1}$ the previous month's. The second month has $120/100-1=0.20$ and the third has $90/120-1=-0.25$. The running totals are 100, 220 and 310.

`LAG(revenue)` retrieves the previous row's value in the window's order. The order must be chronological and the rows must already represent months. It steps back a row, so a missing calendar month would require a calendar table with explicit rows for missing periods. Here the month keys are unique. `SUM(revenue) OVER (ORDER BY month)` adds values through the current month.

The first query creates the monthly rows and counts distinct invoices. The second uses windows over those rows to attach previous revenue, change and the running total. `.tail(5)` shows the end of the series.

```python
monthly = sql("""
SELECT date_trunc('month', invoice_date) AS month, SUM(revenue) AS revenue, COUNT(DISTINCT invoice) AS invoices
FROM sales GROUP BY 1 ORDER BY 1
""", sales=sales)
mom = sql("""
SELECT month, revenue,
       LAG(revenue) OVER (ORDER BY month)                     AS prev_revenue,
       revenue / LAG(revenue) OVER (ORDER BY month) - 1       AS change,
       SUM(revenue) OVER (ORDER BY month)                     AS running_total
FROM monthly ORDER BY month
""", monthly=monthly)
mom.tail(5).round({"revenue": 0, "prev_revenue": 0, "change": 3, "running_total": 0})
```

September 2011 is up 42.0% from August. December shows a change of −57.7%, but the measured window is only part of that month. The arithmetic compares the recorded rows. A full-month claim would require comparable coverage.

Check in pandas. `.pct_change()` computes the fractional row-to-row change, and `.cumsum()` accumulates the amounts in order. Compare changes against SQL and compare the final running total with clean sales.

```python
pdm = monthly.assign(change=monthly["revenue"].pct_change(), running_total=monthly["revenue"].cumsum())
assert np.allclose(pdm["change"].fillna(0), mom["change"].fillna(0)) and np.isclose(mom["running_total"].iloc[-1], sales["revenue"].sum())
print("last running total equals clean revenue:", round(mom["running_total"].iloc[-1], 2))
print("months:", len(monthly), "| peak month:", monthly.loc[monthly["revenue"].idxmax(), "month"].strftime("%Y-%m"), round(monthly["revenue"].max(), 2))
```

The final running total is GBP 19,642,692.15, the clean sales figure.

November 2011 has the highest recorded revenue of the 25 reported months. The output identifies the peak and gives its amount to the penny.

Plot the monthly amounts and mark the partial December in grey. The vertical axis is in thousands of pounds.

```python hide
fig, ax = plt.subplots()
colors = [C.blue] * (len(monthly) - 1) + [C.muted]
ax.bar(monthly["month"], monthly["revenue"] / 1e3, width=22, color=colors)
ax.set_xlabel("Month")
ax.set_ylabel("Clean sales (thousand GBP)")
ax.set_title("Sales peak in the autumn; the grey bar is a partial month")
ax.annotate("data end on 9 Dec", (monthly["month"].iloc[-1], monthly["revenue"].iloc[-1] / 1e3),
            xytext=(pd.Timestamp("2011-03-20"), 1250), color=C.muted, arrowprops=dict(arrowstyle="->", color=C.muted))
plt.show()
```

The plot locates the largest observed month and leaves the incomplete one visible. The observed autumn peaks suggest a seasonal question to test with more comparable years.

**Quick check.** What does `LAG(revenue)` mean if you apply it to invoice lines sorted by date?

::: details Answer
It gives the previous line's revenue in that order. Aggregate to month grain before asking for the previous month's amount.
:::

### How can you select one leading product per country?

If A has two products with revenues 40 and 40 and B has one with 55, a global sort would choose B's product first. A window partitioned by country starts the numbering over for B. Within A use a **tie-break**, a second sort field that gives a consistent order when revenues are equal. The lower stock code wins here.

The first common table expression, or CTE, selects the countries with largest total sales. The next groups by country and stock code, then uses `ROW_NUMBER` on those product totals. Filter to the first row of each partition in the outer query, because the same query level's `WHERE` runs before the window result exists.

```python
top_products = sql("""
WITH country_rev AS (
    SELECT country, SUM(revenue) AS country_revenue FROM sales GROUP BY country ORDER BY country_revenue DESC LIMIT 5
),
product_rev AS (
    SELECT s.country, s.stock_code, MAX(s.description) AS description, SUM(s.revenue) AS revenue,
           ROW_NUMBER() OVER (PARTITION BY s.country ORDER BY SUM(s.revenue) DESC, s.stock_code) AS rn
    FROM sales s JOIN country_rev USING (country)
    GROUP BY s.country, s.stock_code
)
SELECT country, stock_code, description, ROUND(revenue, 2) AS revenue FROM product_rev WHERE rn = 1
ORDER BY revenue DESC
""", sales=sales)
top_products
```

Stock code 22423 leads by sales value in the UK, Ireland (labelled EIRE) and Germany. The Netherlands and France have different leaders, shown in the result. `MAX(description)` attaches one label to each code, since descriptions can vary in spelling. Grouping by both code and description could split a product.

::: details Going deeper
Windows can use the groups left by `WHERE`, `GROUP BY` and `HAVING`. A CTE lets you filter their results at the next query level. DuckDB and BigQuery also offer `QUALIFY` to filter after window calculations. PostgreSQL uses an outer query for this pattern. If you want every tied first place, use `RANK` with the revenue order alone.
:::

## Cohorts and retention

### Who was active a month after their first recorded purchase?

A **cohort** here groups customers by their first observed purchase month. **Retention** at age $k$ is the share of a cohort that buys in the calendar month $k$ months after that first month. A buyer can return at age 2 even after skipping age 1.

Suppose A buys twice in January and once in March, and B buys once in January and once in February. Keep four distinct customer-month pairs: A in January and March, B in January and February. Both customers belong to the January cohort. Its age-zero size is 2. February and March each have retention $1/2$, with different returning customers.

In general $r_{c,k}=a_{c,k}/n_c$, where $a_{c,k}$ counts distinct active customers of cohort $c$ at age $k$, and $n_c$ is its size. Exclude anonymous sales so a returning customer can be identified. Build one row per customer and active month, find the first month per customer, then join it back and count rows per cohort and age. `date_diff('month', ...)` computes that age from the two month starts.

In pandas, `.pivot()` puts cohort months down the rows and ages across the columns. A's March purchase in the example contributes one count to January's age-2 cell. `.div(size, axis=0)` divides each row by its own cohort size.

```python
cohorts = sql("""
WITH active AS (
    SELECT customer_id, date_trunc('month', invoice_date) AS month
    FROM sales WHERE customer_id IS NOT NULL GROUP BY 1, 2
),
first_month AS (SELECT customer_id, MIN(month) AS cohort FROM active GROUP BY 1)
SELECT f.cohort, date_diff('month', f.cohort, a.month) AS k, COUNT(*) AS active
FROM active a JOIN first_month f USING (customer_id)
GROUP BY 1, 2 ORDER BY 1, 2
""", sales=sales)
table = cohorts.pivot(index="cohort", columns="k", values="active")
size = table[0]
retention = table.div(size, axis=0)
print(f"{len(size)} cohorts, {int(size.sum()):,} customers; Dec 2009 cohort: {int(size.iloc[0]):,}; median cohort: {int(size.median())}")
pd.DataFrame({"size": size, "m1": retention[1], "m3": retention[3], "m6": retention[6], "m12": retention[12]}).iloc[[0, 1, 6, 12, 18]].round(3)
```

There are 25 cohorts with 5,852 tracked buyers.

The difference from the raw customer count is $5{,}942-5{,}852=90$ identifiers with no qualifying purchase.

December 2009 has 951 buyers versus the median cohort size of 188. It can include established customers whose earlier purchases predate the file.

Read a blank cell in light of coverage. An age that has yet to occur has no observation. A cohort that has reached an age and has no purchases at that age should contribute a zero. This pivot alone can display either case as missing. December 2011 also has partial follow-up, even where the month exists.

### Which cohorts belong in a pooled comparison?

To **pool** cohorts, add their active customer counts and divide by the sum of their starting sizes. This gives each customer equal weight. The code uses `.notna()` on the pivot to select visible cells for each age. In a reusable report, derive eligibility from calendar coverage and fill missing eligible counts with zero. A blank eligible cell otherwise drops a whole cohort from the denominator.

December 2011 covers only part of a month. Any group measured then had less time to return. For comparable full months, end follow-up in November and recompute eligibility for each age.

Read the first output line as two age-specific summaries. Then read the second line, which uses the same older cohorts for both ages and checks the effect of the first cohort.

```python
def pooled(k, cohorts):
    """Share of the customers in these cohorts who are active k months after their first purchase."""
    return table.loc[cohorts, k].sum() / size[cohorts].sum()

seen_m1, seen_m12 = table[1].notna(), table[12].notna()
m1 = pooled(1, seen_m1)
print(f"active the next month: {m1:.1%} over {seen_m1.sum()} cohorts | active 12 months later: {pooled(12, seen_m12):.1%} over {seen_m12.sum()} cohorts")
print(f"same {seen_m12.sum()} cohorts, month 1: {pooled(1, seen_m12):.1%}, month 12: {pooled(12, seen_m12):.1%}; without the Dec 2009 cohort: "
      f"{pooled(1, seen_m12 & (size.index > size.index[0])):.1%} and {pooled(12, seen_m12 & (size.index > size.index[0])):.1%}")
```

| Cohorts used | Active at age 1 | Active at age 12 |
|---|---:|---:|
| Visible at each age separately | 23.0% across 24 cohorts | 22.4% across 13 cohorts |
| Same 13 cohorts at both ages | 23.3% | 22.4% |
| Same group excluding December 2009 | 19.9% | 18.1% |

Even after aligning cohorts, the rates can be close when different customers buy at the two ages. A spike near a year can suggest seasonal reordering. To test whether the same customers returned, track individual buyers across both ages.

Draw the cohort matrix as a heatmap, where colour encodes the fraction active. Move horizontally to follow one cohort as it ages.

```python hide
fig, ax = plt.subplots(figsize=(7.2, 4.6))
im = ax.imshow(retention.to_numpy(), aspect="auto", vmin=0, vmax=0.6, cmap="Blues")
ax.set_yticks(range(0, len(size), 4), [d.strftime("%Y-%m") for d in size.index[::4]])
ax.set_xticks(range(0, retention.shape[1], 3))
ax.set_xlabel("Months since first purchase")
ax.set_ylabel("Cohort (month of first purchase)")
ax.set_title(f"Only {m1:.0%} of customers buy again the next month")
ax.grid(False)
fig.colorbar(im, ax=ax, label="Share of cohort active", shrink=0.85)
plt.show()
```

The observable region narrows toward the newest cohorts. Blank cells need the coverage check above. Dark cells near ages 11 and 12 in some early rows are consistent with a holiday-shopping pattern.

**Quick check.** Can a June 2011 cohort contribute to age 12 in a file ending in December 2011?

::: details Answer
No. Its age-12 month is June 2012, outside the file. Exclude its size from that age's denominator.
:::

## RFM

### Which buyers used to order often and have gone quiet?

RFM describes a buyer at a **reference date**, the cutoff used to measure how long ago they bought. **Recency** is days since the last qualifying purchase, **frequency** is the count of distinct qualifying invoices, and **monetary value** is total qualifying spend. Use 2011-12-10, the day after the last day recorded.

For a buyer with two invoices of GBP 12 and GBP 8 whose latest purchase was three days before the reference date, RFM is three days, two orders and GBP 20. Several lines on one invoice still count as one order.

To turn each measure into a score, `NTILE(5)` divides the ordered customers into five groups as equal in size as possible. Sort recency days descending so the smaller, more recent values get higher scores. Sort frequency and spending ascending so higher values receive higher scores. Equal values can fall on opposite sides of a bucket boundary. Sorting tied customers by `customer_id` gives reproducible assignments. For operational segments where ties should get the same treatment, define common thresholds.

Build one row per known customer. `::DATE` converts the timestamp to a date, so `date_diff('day', ...)` counts calendar days. The printed reconciliation compares monetary totals with clean sales after subtracting anonymous value.

```python
rfm = sql("""
WITH base AS (
    SELECT customer_id,
           date_diff('day', MAX(invoice_date)::DATE, DATE '2011-12-10') AS recency_days,
           COUNT(DISTINCT invoice) AS frequency,
           SUM(revenue) AS monetary
    FROM sales WHERE customer_id IS NOT NULL GROUP BY customer_id
)
SELECT *, NTILE(5) OVER (ORDER BY recency_days DESC, customer_id) AS r,
          NTILE(5) OVER (ORDER BY frequency, customer_id)         AS f,
          NTILE(5) OVER (ORDER BY monetary, customer_id)          AS m
FROM base
""", sales=sales)
print(f"{len(rfm):,} customers; revenue with customer id {rfm['monetary'].sum():,.2f}; reconciles:",
      np.isclose(rfm["monetary"].sum(), sales["revenue"].sum() - sales.loc[sales["customer_id"].isna(), "revenue"].sum()))
rfm[["recency_days", "frequency", "monetary"]].describe().round(1).loc[["min", "25%", "50%", "75%", "max"]]
```

| Customer summary | Recency (days) | Frequency (invoices) | Monetary (GBP) |
|---|---:|---:|---:|
| Median of each measure | 96 | 3 | 856 |
| Maximum of each measure | 739 | 373 | 580,987 |

Each column is summarised separately, so these rows need not describe any single buyer. Monetary value sums to GBP 17,068,567.97 across 5,852 known buyers, agreeing with the recorded sales from customers with IDs.

### How do you turn scores into a call list?

A **segment** is a group defined by a business rule. High frequency and low recency scores describe buyers who used to purchase often but have been quiet. The code labels them “at risk”. The label describes recorded behaviour. It does not estimate their probability of returning.

Use `CASE` to assign the labels. This choice uses recency and frequency scores, with monetary value used to report each group's revenue contribution. After the `GROUP BY`, `SUM(...) OVER ()` adds across all segment rows, giving the denominator for a share. With segment counts 20 and 80, the first segment has share $20/(20+80)=20\%$.

```python
segments = sql("""
WITH s AS (
    SELECT *, CASE WHEN r >= 4 AND f >= 4 THEN 'champions'
                   WHEN r <= 2 AND f >= 4 THEN 'at risk'
                   WHEN r >= 4 AND f <= 2 THEN 'new or occasional'
                   WHEN r <= 2 AND f <= 2 THEN 'lost'
                   ELSE 'middle' END AS segment
    FROM rfm)
SELECT segment, COUNT(*) AS customers, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_customers,
       ROUND(100.0 * SUM(monetary) / SUM(SUM(monetary)) OVER (), 1) AS pct_revenue,
       ROUND(AVG(recency_days)) AS avg_recency_days, ROUND(AVG(frequency), 1) AS avg_orders
FROM s GROUP BY segment ORDER BY pct_revenue DESC
""", rfm=rfm)
segments
```

The champions account for 25.0% of tracked buyers and 68.9% of their recorded revenue.

The at-risk segment contains 360 buyers who have been inactive for about 343 days on average. Use the table to compare order frequency and revenue contribution before deciding whom to contact.

Plot each segment's share of known customers beside its share of identified-customer revenue. Both bars use percent on the same axis.

```python hide
seg = segments.set_index("segment")
x = np.arange(len(seg))
fig, ax = plt.subplots()
ax.bar(x - 0.2, seg["pct_customers"], width=0.4, color=C.blue, label="share of customers")
ax.bar(x + 0.2, seg["pct_revenue"], width=0.4, color=C.orange, label="share of revenue")
ax.set_xticks(x, seg.index)
ax.set_ylabel("Percent")
ax.set_xlabel("RFM segment")
ax.set_title(f"{seg.loc['champions', 'pct_customers']:.0f}% of customers bring {seg.loc['champions', 'pct_revenue']:.0f}% of revenue")
ax.legend()
plt.show()
```

The gap between those bars for champions shows concentration of historical sales. The at-risk group is a candidate for outreach. Evidence that calling changes sales would require a comparison of outcomes with and without outreach.

**Quick check.** Two customers last bought 5 and 50 days ago. Which gets the higher recency score if they fall in different buckets?

::: details Answer
The customer who bought 5 days ago. Sorting days descending puts more recent buyers later in the order, where the bucket numbers are higher.
:::

## DuckDB, pandas and the query plan

### Which tool fits the next step?

Time two operations on the same data: grouping sales by country and counting exact duplicates. `best_of` runs each operation three times and keeps its shortest time. The checks compare duplicate counts and revenue by country. The code uses `lambda` to pass each operation as a callable so the timer decides when to run it.

::: details Going deeper
`time.perf_counter()` measures elapsed time. A minimum across a few runs shows what happened in the fastest repeat on this machine. It depends on hardware, data already in memory and work included in the timed function. SQL can query files directly and DuckDB can handle some workloads larger than memory. pandas is useful when the next step is a plot or model.
:::

```python
def best_of(f, n=3):
    times = []
    for _ in range(n):
        t0 = time.perf_counter(); out = f(); times.append(time.perf_counter() - t0)
    return min(times), out

tasks = {
    "revenue, customers and invoices per country": (
        lambda: sales.groupby("country").agg(revenue=("revenue", "sum"), customers=("customer_id", "nunique"), invoices=("invoice", "nunique")),
        lambda: sql("SELECT country, SUM(revenue) AS revenue, COUNT(DISTINCT customer_id) AS customers, COUNT(DISTINCT invoice) AS invoices FROM sales GROUP BY country", sales=sales)),
    "count of exact duplicate lines": (
        lambda: int(retail.duplicated().sum()),
        lambda: sql("SELECT SUM(c - 1) AS n FROM (SELECT COUNT(*) AS c FROM retail GROUP BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country)", retail=retail)),
}
rows = []
for name, (f_pd, f_db) in tasks.items():
    t_pd, a = best_of(f_pd); t_db, b = best_of(f_db)
    rows.append((name, round(t_pd, 3), round(t_db, 3)))
    if isinstance(a, int):
        assert a == int(b["n"].iloc[0])
    else:
        assert np.allclose(a["revenue"].sort_index().to_numpy(), b.set_index("country")["revenue"].sort_index().to_numpy())
pd.DataFrame(rows, columns=["task", "pandas seconds", "DuckDB seconds"])
```

Both tasks complete in fractions of a second in the cached run. Use the timings as measurements of these operations on this setup. The table is too narrow a basis for selecting a tool across different data and workloads.

### What work does the query actually ask the engine to do?

A **query plan** lists the operations the engine chooses to produce the requested rows. `EXPLAIN` shows the plan without executing the underlying data query. Start at the bottom and follow the data upward. A **scan** reads the source. A **projection** selects columns or calculates expressions. An **aggregate** then combines values within groups.

Inspect the plan for a date filter followed by a country total. The separate `COUNT(*)` query actually applies the same filter so you can check the estimated number of surviving rows against a measurement.

```python
plan = sql("""
EXPLAIN SELECT country, SUM(quantity * price) AS revenue
FROM online_retail WHERE invoice_date >= TIMESTAMP '2011-06-01' GROUP BY country
""").iloc[0, 1]
print("\n".join(l for l in plan.splitlines() if l.strip(" │╭╮╰╯─┬┴├┤")))
print("rows the filter really keeps:", sql("SELECT COUNT(*) AS n FROM online_retail WHERE invoice_date >= TIMESTAMP '2011-06-01'").iloc[0, 0])
```

In the scan, the projection list gives the columns needed for the output calculation. The date filter also appears at the scan. Above it, the projection multiplies price by quantity, then the hash aggregate groups by country using a lookup structure keyed by country.

The scan estimates 213,474 surviving rows. The measured count is 332,881. A large estimate error is worth investigating when it affects an expensive step, for example a join chosen under the assumption that one input is small.

::: details Going deeper
Parquet stores columns separately, so the reader can often skip columns unused in the result and the filter. **Filter pushdown** means applying a filter as close to the source as possible. If a block's stored date range is entirely outside the filter, the engine may be able to skip it. The plan shows the filter in the scan, but it does not measure how many blocks were skipped. A function around the date can make a direct range test harder to push down.

To diagnose a slow query, check bytes read, row growth at joins and memory for groups, distinct counts and sorts. Different window orders, like the three RFM scores, can require different sorts. `EXPLAIN ANALYZE` executes the query and reports measured work. PostgreSQL also has this command with its own plan and cost conventions. BigQuery shows an execution graph and bytes processed, which matter for billing under on-demand pricing.
:::

**Quick check.** Which output would you quote for the number of rows that meet the date filter?

::: details Answer
Quote the separate `COUNT(*)` result. The number prefixed by `~` in the plan is an estimate.
:::

### If you see this, use this

Give each raw line one reason and reconcile signed values and counts. Aggregate to the grain you want before applying windows. Check calendar coverage before comparing periods or customer return rates. Treat segment rules and plan estimates as choices and predictions you can inspect.

| If you see this | Use this |
|---|---|
| Overlapping flags | An ordered `CASE` waterfall |
| Previous month's value or the top product per country | `LAG` at month grain or `ROW_NUMBER` within country |
| Different follow-up by first purchase month | A cohort table with calendar eligibility |
| Buyers to prioritise by past behaviour | RFM at a stated reference date |
| Slow scans or suspicious row estimates | `EXPLAIN` and a measured count |

## Exercises

Write each query in the named SQL string and use the table specified in the task. Revenue is quantity times unit price. Run the check, then inspect the folded solution if a row or value still differs.

**Exercise 9.1.** Write `q_1`, the waterfall as a query over `online_retail`. Give every line the first reason that applies, in this order: `cancellation` (invoice starts with `C`), `non_product` (stock code does not start with five digits), `bad_quantity` (quantity at most 0), `bad_price` (price at most 0), `duplicate` (an identical line in all eight columns appears earlier), else `kept`. Columns `reason`, `lines`, `revenue`, one row per reason.

::: details Hint
Number exact matches before you assign the first applicable reason. Include the kept rows when reconciling the totals.
:::

```python exercise=9.1
q_1 = """-- write your query"""
```

```python check=9.1
got = run(q_1)
labels = ["cancellation", "non_product", "bad_quantity", "bad_price", "duplicate", "kept"]
want = pd_wf.reset_index(drop=True).assign(reason=labels)[["reason", "lines", "revenue"]]
same_table(got, want, atol=0.01)
print("9.1 correct")
```

```python solution=9.1
q_1 = """
WITH f AS (
    SELECT *, quantity * price AS revenue,
           ROW_NUMBER() OVER (PARTITION BY invoice, stock_code, description, quantity, invoice_date, price, customer_id, country
                              ORDER BY invoice) AS rn
    FROM online_retail
)
SELECT CASE WHEN invoice LIKE 'C%' THEN 'cancellation'
            WHEN NOT regexp_matches(stock_code, '^[0-9]{5}') THEN 'non_product'
            WHEN quantity <= 0 THEN 'bad_quantity'
            WHEN price <= 0 THEN 'bad_price'
            WHEN rn > 1 THEN 'duplicate'
            ELSE 'kept' END AS reason,
       COUNT(*) AS lines, SUM(revenue) AS revenue
FROM f GROUP BY 1
"""
```

**Exercise 9.2.** Write `q_2` over the clean DataFrame `sales` (run it with `sql(q_2, sales=sales)`). One row per calendar month: `month` (first day of the month), `revenue`, `prev_revenue` (revenue of the previous month, NULL for the first) and `change` (revenue divided by prev_revenue minus 1). Order by month.

::: details Hint
Give the window one row per month. Check the previous-revenue column first, then use it as your denominator.
:::

```python exercise=9.2
q_2 = """-- write your query"""
```

```python check=9.2
got = run(q_2, sales=sales)
want = monthly.assign(prev_revenue=monthly["revenue"].shift(1), change=monthly["revenue"].pct_change())[["month", "revenue", "prev_revenue", "change"]]
same_table(got, want, ordered=True)
print("9.2 correct")
```

```python solution=9.2
q_2 = """
WITH m AS (
    SELECT date_trunc('month', invoice_date) AS month, SUM(revenue) AS revenue FROM sales GROUP BY 1
)
SELECT month, revenue,
       LAG(revenue) OVER (ORDER BY month) AS prev_revenue,
       revenue / LAG(revenue) OVER (ORDER BY month) - 1 AS change
FROM m ORDER BY month
"""
```

**Exercise 9.3.** Write `q_3` over `sales`: for each of the five countries with the highest total revenue, the single product (stock code) with the highest revenue in that country. Columns `country`, `stock_code`, `revenue`. Break ties by the lower `stock_code`.

::: details Hint
Choose the five countries by their overall sales first. Rank the product totals inside each of those countries and break product ties by stock code.
:::

```python exercise=9.3
q_3 = """-- write your query"""
```

```python check=9.3
got = run(q_3, sales=sales)
top5 = sales.groupby("country")["revenue"].sum().nlargest(5).index
p = sales[sales["country"].isin(top5)].groupby(["country", "stock_code"], as_index=False)["revenue"].sum()
want = p.sort_values("revenue", ascending=False).groupby("country").head(1)
same_table(got, want)
print("9.3 correct")
```

```python solution=9.3
q_3 = """
WITH top_countries AS (
    SELECT country FROM sales GROUP BY country ORDER BY SUM(revenue) DESC LIMIT 5
),
p AS (
    SELECT country, stock_code, SUM(revenue) AS revenue,
           ROW_NUMBER() OVER (PARTITION BY country ORDER BY SUM(revenue) DESC, stock_code) AS rn
    FROM sales WHERE country IN (SELECT country FROM top_countries)
    GROUP BY country, stock_code
)
SELECT country, stock_code, revenue FROM p WHERE rn = 1
"""
```

**Exercise 9.4.** Write `q_4` over `sales`. For every cohort (month of a customer's first purchase, customers with an id only) except the last month of the data, return `cohort` (first day of the month), `cohort_size`, `returned` (customers of the cohort who bought in the following calendar month) and `rate` (returned divided by cohort_size).

::: details Hint
Build one row per active customer and month. Keep a customer in the denominator even when the following-month join finds no purchase.
:::

```python exercise=9.4
q_4 = """-- write your query"""
```

```python check=9.4
got = run(q_4, sales=sales)
t = table.iloc[:-1]
want = pd.DataFrame({"cohort": t.index, "cohort_size": t[0].to_numpy(), "returned": t[1].fillna(0).to_numpy()})
want["rate"] = want["returned"] / want["cohort_size"]
same_table(got, want)
print("9.4 correct")
```

```python solution=9.4
q_4 = """
WITH active AS (
    SELECT customer_id, date_trunc('month', invoice_date) AS month
    FROM sales WHERE customer_id IS NOT NULL GROUP BY 1, 2
),
firsts AS (SELECT customer_id, MIN(month) AS cohort FROM active GROUP BY 1)
SELECT f.cohort, COUNT(*) AS cohort_size, COUNT(a.customer_id) AS returned,
       COUNT(a.customer_id) * 1.0 / COUNT(*) AS rate
FROM firsts f
LEFT JOIN active a ON a.customer_id = f.customer_id AND a.month = f.cohort + INTERVAL 1 MONTH
WHERE f.cohort < (SELECT MAX(month) FROM active)
GROUP BY f.cohort
"""
```

**Exercise 9.5.** Use the positive purchase totals in the cleaned table. If your own data include refunds, separate them first so cumulative revenue cannot decrease. Write `q_5` over the DataFrame `rfm` (run it with `sql(q_5, rfm=rfm)`): the smallest number of customers who together account for at least half of the total `monetary` value. One row, one column `customers`. Use a running total over customers ordered by `monetary` descending, then `customer_id`.

::: details Hint
Order contributions from largest to smallest. For each row, compare the total just before that row with half the full total, so the row that crosses halfway is counted.
:::

```python exercise=9.5
q_5 = """-- write your query"""
```

```python check=9.5
got = run(q_5, rfm=rfm)
m = np.sort(rfm["monetary"].to_numpy())[::-1]
want = pd.DataFrame({"customers": [int(np.searchsorted(np.cumsum(m), 0.5 * m.sum())) + 1]})
same_table(got, want)
print("9.5 correct")
```

```python solution=9.5
q_5 = """
WITH ranked AS (
    SELECT monetary, SUM(monetary) OVER (ORDER BY monetary DESC, customer_id) AS running, SUM(monetary) OVER () AS total
    FROM rfm
)
SELECT COUNT(*) AS customers FROM ranked WHERE running - monetary < 0.5 * total
"""
```

## What a company would ask

**"What were our sales last year, and why does finance say a different number?"** Confirm whether “last year” means a calendar year or another reporting period. Deliver a waterfall for that period, with signed values and row counts. Mark incomplete December 2011 and specify how you handle returns. The full-export comparison shows that keeping duplicate lines increases clean sales by 2.4%. Recompute that comparison for the period finance requests.

**"Are our customers loyal?"** Give the cohort matrix and compare the same observed cohorts at the ages finance cares about. Explain which buyers have no ID and which cohorts have limited follow-up or may include existing buyers. Similar rates at the two ages leave open whether the same individuals returned.

**"Who should the sales team call first?"** Start with the at-risk segment as a candidate list. Give the last order date, order count and recorded revenue so the team can check the rule and choose whom to call. This group averaged 7.6 orders and about 343 days since its last order. The rule identifies past buyers who have gone quiet, and a trial can measure whether outreach helps.

## Interview

**What is the difference between ROW_NUMBER, RANK and DENSE_RANK?**

::: details Answer
Sort three products with sales of 50, 50 and 40. `ROW_NUMBER` assigns 1, 2 and 3, with a tie-break needed to choose consistently between the first two. `RANK` assigns 1, 1 and 3. `DENSE_RANK` assigns 1, 1 and 2. Select row number 1 for exactly one product in each country. Select rank 1 by sales alone to keep every tied leader.
:::

**Your cohort table shows that retention gets worse for newer cohorts. What do you check before you believe it?**

::: details Answer
Compare cohorts at the same age and check how much of each follow-up month is covered. The first cohort can include existing customers, and customers starting near a holiday can behave differently. Also check that customer IDs mean the same thing over time, since a change in ID assignment can disconnect successive orders.
:::

**A query is slow. What do you look at first?**

::: details Answer
Read the plan to see how much data the scan reads and whether it applies the filter early. Compare row estimates with measured counts. Then look for fan-out at joins, repeated sorts or memory-heavy groupings. The expensive operation tells you which change to try.
:::

## Take it further

Track RFM segments as of each month-end. Generate a table of reference dates and consider only purchases available by each date. Count customers per segment, then match each customer's segment to the segment at the preceding month-end to see how customers move. Reconcile each month's segment counts with the number of known customers observed by that date. Decide whether to hold scoring thresholds fixed across months so movements represent changes against the same cutoffs.

- Cathy Tanimura, *SQL for Data Analysis* (O'Reilly, 2021), chapters on cohort analysis and customer segmentation.
- The DuckDB documentation on window functions, duckdb.org/docs, and its page on `EXPLAIN`.
- Daqing Chen, Sai Liang Sain, Kun Guo, "Data mining for the online retail industry", *Journal of Database Marketing and Customer Strategy Management* 19 (2012), the paper behind the original Online Retail data set.
