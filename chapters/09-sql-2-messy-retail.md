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

A UK online shop sells gifts and homeware, mostly to trade buyers. The finance director asks two plain questions: how much did we sell, and are customers coming back? The log of every invoice line answers both, but it is a raw export. It contains cancellations, postage, bank charges, test products, lines with no customer and the same line twice.

The choice of what to count moves the answer by hundreds of thousands of pounds, and nobody will remember your choices in six months. So the cleaning has to be written down as queries, with a count and a revenue figure for every rule, and the pieces must add up to the raw total. Only then do cohorts and customer segments mean anything. This chapter does the cleaning first, then the analysis.

## The data

Each row is one line of one invoice: a product, a quantity, a unit price in pounds, a time, a customer and a country. The file is the Online Retail II data set from the UCI repository. It covers a real UK retailer from December 2009 to December 2011. The raw sum of quantity times price is only a starting point, as the next sections show.

```python
import time
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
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
```

Load it once as a DataFrame for the pandas checks. The SQL queries read the same data as the table `online_retail`.

```python
retail = load("online_retail")
print(f"{len(retail):,} lines, {retail['invoice'].nunique():,} invoices, {retail['customer_id'].nunique():,} customers")
print(retail["invoice_date"].min(), "to", retail["invoice_date"].max())
print(f"gross value of all lines: {(retail['quantity'] * retail['price']).sum():,.2f}")
retail.head(3)
```

The file has 1,067,371 lines on 53,628 invoices from 5,942 customers, between 2009-12-01 and 2011-12-09 12:50. The sum of quantity times price over every line is 19,287,250.57 pounds. Notice the end date: the data stop on 9 December 2011, so the last month is not a month.

```python
sql("""
SELECT date_trunc('month', invoice_date) AS month, COUNT(*) AS lines, COUNT(DISTINCT invoice) AS invoices
FROM online_retail
GROUP BY 1 ORDER BY 1 DESC LIMIT 4
""")
```

## Cleaning as a waterfall

December 2011 has 25,526 lines against 84,711 in November. Any "sales fell in December" statement from this table is false until the missing three weeks are accounted for.

The cleaning rules come from looking at the data, and each one is a SQL expression. A line is a cancellation if its invoice number starts with `C`. It is a non-product line if the stock code does not start with five digits: postage, bank charges, manual adjustments, samples, gift vouchers, test products. It is a bad quantity or bad price if either is zero or negative. It is an exact duplicate if an identical line (all eight columns) appears earlier. It is anonymous if there is no customer id. First, flag every line with a window function and count what each rule catches on its own:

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

The rules overlap. Quantity at or below zero flags 22,950 lines, but 19,493 of those are the cancellations already counted in the first row. Adding the rows of this table would count lines twice, so the counts alone cannot be reconciled. A waterfall fixes this by giving every line to the first rule it breaks, in a stated order. Each line then falls in exactly one row, and the rows must add up to everything.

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

The sum of all steps is the raw total, 19,287,250.57 pounds, and the line counts add up to 1,067,371. Cancellations remove 19,494 lines worth minus 1,526,667.86 pounds. The non-product codes remove 4,884 lines worth plus 704,923.03, mostly postage, so removing them lowers revenue by 0.7 million pounds. The 3,426 lines with quantity at or below zero and the 2,690 with price at or below zero carry exactly 0.00 pounds: they are stock adjustments, harmless in a sum and harmful in an average. Exact duplicates are 33,663 lines worth 466,303.25 pounds, and 1,003,214 lines are kept, worth 19,642,692.15 pounds.

The kept total is higher than the raw one, because the cleaning removes more negative value (cancellations) than it removes positive value. This is why you must not describe cleaning as "removing bad rows" and assume revenue falls. The assertion below compares the SQL waterfall with an independent pandas version, line for line and to the cent:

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

::: note Dialects
`regexp_matches(x, '^[0-9]{5}')` is DuckDB. PostgreSQL writes `x ~ '^[0-9]{5}'` and BigQuery `REGEXP_CONTAINS(x, r'^[0-9]{5}')`. `GROUP BY ALL` and `SELECT * EXCLUDE (...)` are DuckDB conveniences with no PostgreSQL equivalent.
:::

Now the working table. `sales` keeps the lines that break no rule. Two judgements are visible in the numbers:

```python
sales = flagged[~flagged[rules].any(axis=1)].drop(columns=rules + ["is_anonymous"])
sales = sales.sort_values(["invoice_date", "invoice", "stock_code", "quantity", "price"], kind="stable", ignore_index=True)
print(f"kept {len(sales):,} lines, revenue {sales['revenue'].sum():,.2f}")
print(f"of which without customer id: {sales['customer_id'].isna().sum():,} lines, {sales.loc[sales['customer_id'].isna(), 'revenue'].sum():,.2f}")
print(f"returns (cancellations): {waterfall.loc[0, 'revenue']:,.2f} = {-waterfall.loc[0, 'revenue'] / sales['revenue'].sum():.1%} of clean sales")
sales.head(3)
```

The kept lines still include 226,637 without a customer id, worth 2,574,124.18 pounds. They are real sales, so they stay in revenue, but they cannot enter any customer analysis. Cancellations equal 7.8% of clean sales and are reported as returns and not netted off, because a cancellation can refer to a sale in an earlier month. The least obvious decision is the duplicates. Two identical lines can be a double scan or a customer who really bought the same item twice on one invoice, and the data cannot tell you which:

```python
no_dedup = flagged[~flagged[["is_cancellation", "is_non_product", "is_bad_quantity", "is_bad_price"]].any(axis=1)]
print(f"if duplicates were kept: {no_dedup['revenue'].sum():,.2f}, i.e. {no_dedup['revenue'].sum() / sales['revenue'].sum() - 1:+.1%}")
```

## Window functions

A window function computes an aggregate or a rank for every row without collapsing the rows. The clause `OVER (PARTITION BY a ORDER BY b)` says which rows belong to the window and in what order. `ROW_NUMBER()` numbers the rows, `LAG(x)` looks at the previous row, and `SUM(x) OVER (ORDER BY b)` is a running total. Windows are evaluated after `WHERE`, `GROUP BY` and `HAVING`, so you cannot filter on a window result in the same query level. Wrap the query in a CTE and filter outside. DuckDB and BigQuery also offer `QUALIFY`, which filters on a window directly; PostgreSQL does not have it.

Start with monthly sales, then month-over-month change and the running total:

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

The pandas equivalents are `pct_change()` and `cumsum()`, and the next cell checks that they agree. The last running total is 19,642,692.15 pounds, the clean revenue, and the table has 25 months. The peak is November 2011 with 1,452,112.69 pounds, and September 2011 jumped 42.0% over August. December 2011 shows minus 57.7%, which is only the nine days of data, so the last bar in the figure is grey.

```python
pdm = monthly.assign(change=monthly["revenue"].pct_change(), running_total=monthly["revenue"].cumsum())
assert np.allclose(pdm["change"].fillna(0), mom["change"].fillna(0)) and np.isclose(mom["running_total"].iloc[-1], sales["revenue"].sum())
print("last running total equals clean revenue:", round(mom["running_total"].iloc[-1], 2))
print("months:", len(monthly), "| peak month:", monthly.loc[monthly["revenue"].idxmax(), "month"].strftime("%Y-%m"), round(monthly["revenue"].max(), 2))
```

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

`ROW_NUMBER` solves the "top one per group" problem. Rank the products inside each country by revenue, then keep rank 1. Here it finds the best product in each of the five largest countries:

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

The Regency cakestand (code 22423) is the best product in the United Kingdom (277,783.12 pounds), in Ireland (15,497.25) and in Germany (13,548.90). The Netherlands prefer the woodland snack boxes (13,315.10) and France a rabbit night light (7,277.20). The `description` is attached with `MAX` because one stock code can carry several spellings, and a query that groups by description would split the product.

## Cohorts and retention

A cohort is a group of customers defined by when they first bought. Retention asks what share of each cohort is still buying k months later. The query finds each customer's first month, then counts the distinct customers active in each later month. Two cautions. The youngest cohorts have fewer months to observe, which gives the triangle in the figure. And the file starts on 1 December 2009, so the December 2009 cohort includes every customer who already existed: those are not new customers.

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

Pooling the cohorts gives one number per month. It matters which cohorts you pool: a cohort contributes to month 12 only if it is at least 12 months old.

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

There are 25 cohorts and 5,852 customers; the other 90 of the 5,942 never made a clean purchase. The December 2009 cohort has 951 customers, a typical cohort 188. In the next month 23.0% of the customers of each cohort buy again, pooled over the 24 cohorts that can be observed. After twelve months, 22.4% are active, pooled over the 13 cohorts old enough. This is not a clean comparison, so the second line repeats it on the same 13 cohorts: 23.3% at month 1 and 22.4% at month 12, or 19.9% and 18.1% without the December 2009 cohort. For a trade customer base retention is a plateau, not a slow decay. Customers either stop in the first month or two, or they keep ordering, and the dark cells near months 11 and 12 in the top rows suggest that many of the first customers reorder for the next Christmas.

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

## RFM

RFM describes each customer with three numbers: recency (days since the last purchase), frequency (number of invoices) and monetary value (revenue). The reference date is the day after the data end, 2011-12-10. `NTILE(5)` cuts each measure into five equal-sized groups, so a score of 5 is the best fifth. Then simple rules name the segments.

One trap is worth knowing before you use it. `NTILE` must cut equal-sized groups, so customers with the same value (many have a single order) are split across groups, and which of them goes where depends on the row order the engine happens to use. Without a tiebreak the segment counts change from run to run, a real production bug and a good interview point, so every `OVER (ORDER BY ...)` here ends with `customer_id`. Even so, the scores only name segments; in production, fix the thresholds from business rules.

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

The median customer last bought 96 days ago, has placed 3 orders and has spent 856 pounds. The extremes are very different: one customer has 373 invoices and 580,987 pounds. The money with a customer id is 17,068,567.97 pounds, which equals clean sales minus the anonymous lines, so the reconciliation holds.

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

The champions, 1,463 customers or 25.0% of the total, bring 68.9% of revenue. They last bought 21 days before the end of the data and have an average of 15.6 orders. The lost customers are 25.8% of the base, bring 3.6% of revenue and last bought 457 days ago on average. The "at risk" group is the one to call first: 360 customers who used to buy often (7.6 orders on average) and are 343 days silent, together 6.1% of revenue.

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

## DuckDB, pandas and the query plan

SQL does not tell the engine how to run a query, only what you want. The engine chooses the plan. You do not need to be a database engineer, but you must be able to read two things: whether the machine reads more data than it needs, and whether its row estimates are close to the truth.

First, the comparison with pandas on the same million rows. Two tasks, timed three times each, best time kept:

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

At this size the two tools answer in a fraction of a second, and the factor between them in the table is small. Do not pick a tool from this benchmark. DuckDB pays off when the data do not fit in memory, when you join several large tables, or when the data sit in files and you do not want to load them first. pandas pays off when the next step is a plot or a model. Plenty of good work reads from DuckDB and finishes in pandas, as this chapter does.

`EXPLAIN` shows the plan without running the query. The box at the bottom is the first step, the box at the top the last:

```python
plan = sql("""
EXPLAIN SELECT country, SUM(quantity * price) AS revenue
FROM online_retail WHERE invoice_date >= TIMESTAMP '2011-06-01' GROUP BY country
""").iloc[0, 1]
print("\n".join(l for l in plan.splitlines() if l.strip(" │╭╮╰╯─┬┴├┤")))
print("rows the filter really keeps:", sql("SELECT COUNT(*) AS n FROM online_retail WHERE invoice_date >= TIMESTAMP '2011-06-01'").iloc[0, 0])
```

Read it from the bottom. The scan of the Parquet file lists `Projections: quantity, price, country`: of the eight columns, only three are read, because Parquet stores each column separately. The date filter is inside the scan, where the file's per-block minimum and maximum let the engine skip blocks without decoding them. A `SELECT *` would defeat the first saving, and a function wrapped around `invoice_date` in the filter would usually defeat the second. The scan feeds a hash aggregate that groups by country. The `~213,474 rows` is the optimizer's estimate, and the count printed after the plan is the truth, 332,881. Estimates come from statistics and are often off by a factor of two. A plan is bad when the error is a factor of a thousand, because then the engine picks the wrong join order or the wrong algorithm.

The cost of a query is roughly the bytes scanned plus the work of the widest operator. Filter early, select only the columns you need, and expect `COUNT(DISTINCT ...)` and wide `GROUP BY` clauses to need memory proportional to the groups. Each distinct `OVER (ORDER BY ...)` is a sort, so the three `NTILE` calls in the RFM query sort the customers three times. `EXPLAIN ANALYZE` runs the query and adds the real time per operator, and PostgreSQL uses the same name with its own cost units. BigQuery has no `EXPLAIN` of this kind; its console shows an execution graph and the bytes billed, and bytes scanned is what you pay for.

## Exercises

Each exercise gives a variable `q_k` that holds a SQL string. Run it with the tables named in the task, then run the check. Revenue is always `quantity * price`.

**Exercise 9.1.** Write `q_1`, the waterfall as a query over `online_retail`. Give every line the first reason that applies, in this order: `cancellation` (invoice starts with `C`), `non_product` (stock code does not start with five digits), `bad_quantity` (quantity at most 0), `bad_price` (price at most 0), `duplicate` (an identical line in all eight columns appears earlier), else `kept`. Columns `reason`, `lines`, `revenue`, one row per reason.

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

**Exercise 9.5.** Write `q_5` over the DataFrame `rfm` (run it with `sql(q_5, rfm=rfm)`): the smallest number of customers who together account for at least half of the total `monetary` value. One row, one column `customers`. Use a running total over customers ordered by `monetary` descending, then `customer_id`.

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

**"What were our sales last year, and why does finance say a different number?"** Deliver the waterfall table, not a single figure. State the headline (clean sales, returns shown apart), then the sensitivity: here, keeping the duplicate lines adds 2.4%. Say which month is incomplete. A good answer lets finance find their number inside your table.

**"Are our customers loyal?"** Give the cohort triangle and two sentences. About 23% of a cohort buy in the next month, and the share who are still active a year later is almost as high, so the base splits into customers who leave early and customers who stay. Add the cautions: the first cohort is not new customers, and the youngest cohorts are not yet observable.

**"Who should the sales team call first?"** The "at risk" segment: 360 customers who ordered 7.6 times on average and have been silent for about 343 days, 6.1% of revenue. Give the list with last order date, orders and revenue, and say that the segment rules are a choice that can be changed.

## Interview

**What is the difference between ROW_NUMBER, RANK and DENSE_RANK?**

::: details Answer
All three number rows inside a window. `ROW_NUMBER` gives each row a unique number even when the sort values tie, `RANK` gives tied rows the same number and then skips (1, 1, 3), and `DENSE_RANK` does not skip (1, 1, 2). For "top 1 per group" `ROW_NUMBER` returns exactly one row per group, so you must add a tie-break to the order, while `RANK` can return several.
:::

**Your cohort table shows that retention gets worse for newer cohorts. What do you check before you believe it?**

::: details Answer
Whether the cohorts are comparable: the oldest cohort may include customers who already existed before the data start; younger cohorts have fewer months observed, so pooled averages mix different ages; seasonality shifts the cohort mix (customers acquired in November behave differently); and a change in how customer ids are assigned can break the link between purchases.
:::

**A query is slow. What do you look at first?**

::: details Answer
The plan. How much data does the scan read, and could a filter or a narrower column list reduce it? Are the row estimates close to the actual counts? Is there a join that multiplies rows, a sort for each window, or a function around a filtered column that prevents the filter from being pushed down? Only then do you think about indexes, partitions or a bigger machine.
:::

## Take it further

Turn the RFM segments into a monthly table: how many customers are in each segment at the end of every month, and how do customers move between segments? This needs the RFM query to run once per month-end, which is a good use of a CTE with a list of dates. Check that the segment counts add up to the number of customers seen so far each month.

- Cathy Tanimura, *SQL for Data Analysis* (O'Reilly, 2021), chapters on cohort analysis and customer segmentation.
- The DuckDB documentation on window functions, duckdb.org/docs, and its page on `EXPLAIN`.
- Daqing Chen, Sai Liang Sain, Kun Guo, "Data mining for the online retail industry", *Journal of Database Marketing and Customer Strategy Management* 19 (2012), the paper behind the original Online Retail data set.
