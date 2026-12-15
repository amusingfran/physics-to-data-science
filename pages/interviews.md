# Interviews

An interviewer gives you a result and asks whether to act on it. Practise by naming the decision, doing a small calculation aloud and explaining what could change your answer. Use the folded answers to check your reasoning, then answer again in your own words.

By the end you can

- trace SQL and pandas operations and test an edge case,
- defend a statistical test and explain the assumptions behind its result,
- choose a model metric that fits a decision,
- give a conditional case recommendation and score a timed mock interview.

Review [Python tables](01-python-for-julia-users.html), [probability](02-probability-by-simulation.html), [least squares](03-least-squares-nist.html), [fits to curves and counts](04-goodness-of-fit-1.html) and [distribution checks](05-goodness-of-fit-2.html). For applied rounds, revisit [classification](07-magic-signal-background.html), [SQL](08-sql-1-chinook.html), [retail data](09-sql-2-messy-retail.html), [experiments](10-experiments.html), [credit risk](11-credit-risk.html) and [forecasting](12-forecasting-load.html). Bring one project you can describe from your own work.

## How the rounds work

Read the prompt aloud. Give your answer, trace or run the example, and name a case where your answer would fail. Then open the fold.

**What rounds should you expect?**

A recruiter offers you a technical screen and a case. What would you ask to learn how to prepare for each?

::: details Answer
Formats vary by company, so ask the recruiter for the list at the first call. A common sequence is a recruiter screen (motivation, logistics, salary range), a technical screen (SQL and Python, live or in a shared document), a take-home test or a case study, and then a loop of 3 to 5 interviews: statistics, machine learning, a case, a project deep dive and a behavioural round. Do not assume a fixed order; some companies skip the take-home or put the case first.
:::

**What do interviewers score?**

::: details Answer
Correctness, but also how you reach it. Interviewers look for four things: that you clarify the problem before you compute anything, that you reason out loud and say which assumption you are making, that you know the limits of your method, and that you say "I do not know, here is how I would check" instead of guessing. A correct answer with no reasoning scores lower than a partly correct answer with clear reasoning.
:::

**How should you prepare for each round?**

::: details Answer
Practise the round, not only the topic. For SQL and Python, write the code on a blank page with a timer, without autocomplete, and then run it on small made-up data. For statistics, explain each concept aloud in two sentences, without formulas. For cases, use the structure in the Case studies section and practise on a real product you use.
:::

## SQL

Each SQL answer uses the same made-up schema, so you can run it yourself with DuckDB on small tables:

- `customers(customer_id, name, country, signup_date)`: one row per customer.
- `orders(order_id, customer_id, order_date, amount, status)`: one row per order; `status` is `paid`, `refunded` or `cancelled`.
- `order_items(order_id, product_id, quantity, unit_price)`: one row per product line of an order.
- `products(product_id, name, category)`: one row per product.
- `loans(loan_id, customer_id, origination_date, amount, defaulted)`: one row per loan; `defaulted` is a boolean.

State the **grain** before you join. Grain means what one row represents. Here each paid order contributes its amount once to revenue. `NULL` marks a missing or unknown SQL value.

Run this practice setup in an empty DuckDB database. Notice the refund in a month with no paid sales.

```sql
CREATE TABLE customers AS
SELECT * FROM (VALUES
  (1, 'Ada', 'MX', DATE '2025-01-01'),
  (2, 'Bo',  'MX', DATE '2025-01-01'),
  (3, 'Cy',  'US', DATE '2025-01-01')
) AS t(customer_id, name, country, signup_date);

CREATE TABLE orders AS
SELECT * FROM (VALUES
  (10, 1, DATE '2025-01-10', 40, 'paid'),
  (11, 2, DATE '2025-02-15', 90, 'refunded'),
  (12, 1, DATE '2025-03-10', 60, 'paid'),
  (13, 2, DATE '2026-01-10', 20, 'paid'),
  (14, 2, DATE '2026-02-10', 30, 'paid')
) AS t(order_id, customer_id, order_date, amount, status);

CREATE TABLE order_items AS
SELECT * FROM (VALUES
  (10, 1, 1, 10), (10, 2, 1, 10), (10, 3, 1, 20),
  (12, 1, 1, 60)
) AS t(order_id, product_id, quantity, unit_price);

CREATE TABLE products AS
SELECT * FROM (VALUES (1, 'Pen', 'Office'), (2, 'Pad', 'Office'),
                      (3, 'Folder', 'Office')) AS t(product_id, name, category);

CREATE TABLE loans AS
SELECT * FROM (VALUES
  (101, 1, DATE '2025-01-01', 500, TRUE),
  (102, 1, DATE '2025-02-01', 800, FALSE),
  (103, 2, DATE '2025-03-01', 700, FALSE)
) AS t(loan_id, customer_id, origination_date, amount, defaulted);
```

For a larger comparison, [SQL gym](sql-gym.html) reports 1,036,877 valid sale lines and revenue of 20,108,995.40 under its retail cleaning rules. Its grain is a sale line. Check the inclusion rule before comparing totals.

**Revenue: who are the three biggest paying customers in 2025?**

Cross out the ineligible order IDs before adding. What if fewer than three customers qualify?

::: details Answer
Keep paid orders from the start of 2025 up to the start of 2026. This half-open interval includes every time on 31 December. `GROUP BY` produces one sum per customer and `LIMIT` keeps up to three rows after sorting.

```sql
SELECT c.customer_id, c.name, SUM(o.amount) AS revenue_2025
FROM customers AS c
JOIN orders AS o ON o.customer_id = c.customer_id
WHERE o.status = 'paid'
  AND o.order_date >= DATE '2025-01-01'
  AND o.order_date < DATE '2026-01-01'
GROUP BY c.customer_id, c.name
ORDER BY revenue_2025 DESC
LIMIT 3;
```

Only Ada qualifies, with $40+60=100$. For a reproducible ranking when revenues tie, add `c.customer_id` to `ORDER BY`.
:::

**Which customers never placed an order?**

Mark who appears in `orders`, including refunds. Would a status filter change the answer?

::: details Answer
A `LEFT JOIN` keeps every customer and fills the order columns with `NULL` when there is no match. Test a column guaranteed to be present on real order rows, here `order_id`. `NOT EXISTS` is another way to express this. `NOT IN` can give unknown when the subquery contains `NULL`.

```sql
SELECT c.customer_id, c.name
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id
WHERE o.order_id IS NULL;
```

Look for Cy only. A status filter changes which activity counts as an order.
:::

**How do you get monthly paid revenue and its month-over-month growth?**

Trace January through March 2025. What happens if February has no paid rows? What if the prior month has zero revenue?

::: details Answer
Make one row per calendar month before looking back. A common table expression (CTE) names a result inside a query. `LAG` reads the previous row in the specified order. A calendar makes that row the previous month. This query assumes a complete feed and known amounts for every paid order. In production, verify feed completeness independently for each month and check paid amounts before treating a month with no paid rows as zero. Keep revenue as `NULL` for incomplete months or months with missing paid amounts, using those checks before computing `LAG` and growth.

```sql
WITH calendar AS (
  SELECT month
  FROM generate_series(DATE '2025-01-01', DATE '2025-03-01',
                       INTERVAL '1 month') AS months(month)
),
paid AS (
  SELECT date_trunc('month', order_date) AS month, SUM(amount) AS revenue
  FROM orders
  WHERE status = 'paid'
  GROUP BY 1
),
monthly AS (
  SELECT c.month, COALESCE(p.revenue, 0) AS revenue
  FROM calendar AS c
  LEFT JOIN paid AS p ON p.month = c.month
),
with_previous AS (
  SELECT month, revenue, LAG(revenue) OVER (ORDER BY month) AS previous_revenue
  FROM monthly
)
SELECT month, revenue, revenue - previous_revenue AS change,
       revenue / NULLIF(previous_revenue, 0) - 1 AS growth
FROM with_previous
ORDER BY month;
```

Set both reporting bounds in `generate_series`. Under those assumptions, `COALESCE` gives zero when a month has no paid rows. Read January to March as 40, 0 and 60. February growth is $(0-40)/40=-1$. `NULLIF` makes March growth `NULL` because the denominator is zero. January has no prior month in the reporting window.
:::

**How do you find the latest order for each customer?**

Circle each customer’s last order. What if two orders have the same date?

::: details Answer
`ROW_NUMBER` numbers rows within each customer group. Sort newest first and use `order_id` to break ties. The outer query keeps the first row of each group.

```sql
SELECT customer_id, order_id, order_date, amount
FROM (
  SELECT o.*,
         ROW_NUMBER() OVER (
           PARTITION BY customer_id
           ORDER BY order_date DESC, order_id DESC
         ) AS rn
  FROM orders AS o
) AS ranked
WHERE rn = 1;
```

Look for orders 12 and 14. Check whether the business uses a more precise event timestamp to break ties.
:::

**What is the default rate by quarter of origination, from the loans table?**

Convert the flags to ones and zeros. Could you compare this quarter to loans with less time to miss a payment?

::: details Answer
Default is failure to pay under a stated rule. Origination is when a loan starts. Group by start quarter to form a vintage, then average the indicator equal to one for default and zero otherwise. Count loans beside the rate.

```sql
SELECT date_trunc('quarter', origination_date) AS cohort,
       COUNT(*) AS loans,
       AVG(CASE WHEN defaulted THEN 1.0 ELSE 0.0 END) AS default_rate
FROM loans
GROUP BY 1
ORDER BY 1;
```

The example gives $1/3$. The query assumes known flags. Recent loans can be right-censored, meaning follow-up ends before the event time is known. Compare vintages at the same age and check that follow-up is complete.
:::

**Your query joins orders to order_items and sums orders.amount. The total is too large. Why, and how do you fix it?**

Write down the amounts after the join. How often does order 10 contribute?

::: details Answer
The grain moves from order to product line. This is join fan-out, where multiple matches repeat an input row. `EXISTS` tests for any matching line and keeps each eligible order once. You can also aggregate lines to order grain before joining.

```sql
-- Wrong: each order is counted once per product line
SELECT SUM(o.amount)
FROM orders AS o
JOIN order_items AS i ON i.order_id = o.order_id;

-- Right: each order is counted once
SELECT SUM(o.amount)
FROM orders AS o
WHERE EXISTS (
  SELECT 1 FROM order_items AS i WHERE i.order_id = o.order_id
);
```

The first sum is $40+40+40+60=180$. The second is $40+60=100$. Both include only orders with lines. To count every order, sum at order grain without the item filter.
:::

**Which customers ordered in both January and February 2026?**

Would two January orders and no February orders pass a test that counts rows?

::: details Answer
Keep the two months and count distinct months within each customer. `HAVING` filters customer groups after the count.

```sql
SELECT customer_id
FROM orders
WHERE order_date >= DATE '2026-01-01'
  AND order_date < DATE '2026-03-01'
GROUP BY customer_id
HAVING COUNT(DISTINCT date_trunc('month', order_date)) = 2;
```

Only Bo qualifies. Two January orders would contribute one distinct month.
:::

**Which orders are larger than that customer's average order?**

Compute Ada’s average by hand. What happens to order-level rows if you use ordinary `GROUP BY`?

::: details Answer
A window function calculates across related rows while keeping the original rows. `AVG(amount) OVER (PARTITION BY customer_id)` attaches the customer mean to each order. The outer `WHERE` can then filter on it.

```sql
SELECT order_id, customer_id, amount
FROM (
  SELECT order_id,
         customer_id,
         amount,
         AVG(amount) OVER (PARTITION BY customer_id) AS customer_avg
  FROM orders
) AS t
WHERE amount > customer_avg;
```

Ada’s average is $(40+60)/2=50$, so order 12 qualifies. Bo’s refunded order also qualifies. Ask whether to filter first if the metric is paid spend.
:::

## Python and pandas

Copy each example into a fresh notebook cell and run it yourself. The page displays the code without executing it. An `assert` stops execution if its condition fails. The last example in this section also checks that the pooled bins account for every simulated observation.

**How do you total spend per customer, largest first?**

Add the amounts for customer 1 before running the code. What if two totals are equal?

::: details Answer
A pandas DataFrame is a labelled table. Group rows by customer, sum the amount column and sort from largest to smallest. `as_index=False` leaves the customer key as a column. `reset_index(drop=True)` restores consecutive row labels after sorting.

```python
import pandas as pd

orders = pd.DataFrame({
    "customer_id": [1, 2, 1, 3, 2, 1],
    "amount": [120.0, 35.5, 80.0, 10.0, 64.5, 15.0],
})
top = (orders.groupby("customer_id", as_index=False)["amount"].sum()
       .sort_values("amount", ascending=False)
       .reset_index(drop=True))
print(top)
assert top.loc[0, "customer_id"] == 1
assert abs(top.loc[0, "amount"] - 215.0) < 1e-9
```

Check the top row against $120+80+15=215$. Add a second sort key if ties need a fixed order.
:::

**How do you find missing values, and how do you fill them without leaking information?**

Find the median of the observed ages by hand. When would using every row for the median contaminate your evaluation?

::: details Answer
Count missing entries with `isna().sum()`, which uses true as one. Fill missing ages with the median, the middle value of the sorted ages. This demo uses a single table. In a model evaluation, split first, learn the median on the training rows, then reuse it on held-out rows. Leakage occurs when evaluation uses information unavailable at the intended prediction or fitting step.

```python
import numpy as np
import pandas as pd

df = pd.DataFrame({
    "age": [34, np.nan, 51, 29, np.nan],
    "city": ["Merida", None, "Puebla", "Merida", "Toluca"],
})
print(df.isna().sum())
median_age = df["age"].median()  # in a real project, compute this on the training split only
df["age"] = df["age"].fillna(median_age)
assert df["age"].isna().sum() == 0
assert df.loc[1, "age"] == median_age
```

Look for two missing ages and one missing city. Ages 29, 34 and 51 give a fill value of 34. The city column needs its own rule.
:::

**How do you join orders to customers and check that the join did what you expect?**

Predict which order has no customer match. What should happen if the customer table repeats a key?

::: details Answer
A merge matches two tables on a key. Use a left merge to retain orders and `validate="many_to_one"` to require one customer row per key on the right. `indicator=True` labels how each row matched.

```python
import pandas as pd

customers = pd.DataFrame({"customer_id": [1, 2, 3], "country": ["MX", "MX", "US"]})
orders = pd.DataFrame({
    "order_id": [10, 11, 12, 13],
    "customer_id": [1, 1, 2, 4],
    "amount": [100, 50, 70, 20],
})
merged = pd.merge(orders, customers, on="customer_id", how="left",
                  validate="many_to_one", indicator=True)
print(merged["_merge"].value_counts())
unmatched = merged.loc[merged["_merge"] == "left_only", "order_id"].tolist()
assert unmatched == [13]
assert len(merged) == len(orders)
```

Order 13 appears as `left_only`. The other three matched. The row-count check catches unexpected loss or duplication, while validation catches a repeated key even before you inspect the output.
:::

**How do you keep only the latest record per customer?**

Pick the latest record for customer 2. Would it work to keep the last row in the table as given?

::: details Answer
Convert times with `pd.to_datetime` so you can sort by actual timestamps. Sort ascending and use `drop_duplicates` with `keep="last"` on the customer key. If timestamps tie, agree on a second ordering key.

```python
import pandas as pd

events = pd.DataFrame({
    "customer_id": [1, 1, 2, 2, 2],
    "updated_at": pd.to_datetime(["2026-01-03", "2026-02-10", "2026-01-15",
                                  "2026-01-20", "2026-01-18"]),
    "plan": ["basic", "pro", "basic", "basic", "pro"],
})
latest = (events.sort_values("updated_at")
                .drop_duplicates(subset="customer_id", keep="last")
                .sort_values("customer_id")
                .reset_index(drop=True))
print(latest)
assert latest.loc[latest["customer_id"] == 2, "plan"].item() == "basic"
```

Look for `basic` on 20 January for customer 2. Its row comes before an older record in the input. `.item()` extracts the single remaining value for the assertion.
:::

**How do you write the Kolmogorov-Smirnov statistic by hand and check it against SciPy?**

Use three sorted points where the model cumulative probabilities are 0.1, 0.4 and 0.8. Where can the largest gap occur?

::: details Answer
The model cumulative distribution function (CDF) is the probability of a value at or below a threshold. The sample CDF jumps at each observation. For sorted point $x_{(i)}$ at rank $i$ out of $n$, compare $F(x_{(i)})$ with both $(i-1)/n$ just before the jump and $i/n$ just after. In the hand example the largest gap is $2/3-0.4$ at the second point. A check on only one side can miss the largest gap.
:::

::: details Worked code
In the code, `np.arange` makes the ranks and the divisions produce arrays of jump heights. `np.max` finds the largest gap on each side.

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(42)
x = np.sort(rng.normal(size=200))
n = len(x)
cdf = stats.norm.cdf(x)
i = np.arange(1, n + 1)
d_plus = np.max(i / n - cdf)
d_minus = np.max(cdf - (i - 1) / n)
d_manual = max(d_plus, d_minus)
d_scipy = stats.kstest(x, "norm").statistic
print(round(d_manual, 6), round(d_scipy, 6))
assert abs(d_manual - d_scipy) < 1e-12
```

The two fixed-model KS statistics both round to 0.064593. Agreement checks the statistic calculation. Validity of the p-value is a separate question if you fit the model to the sample.
:::

**How do you pool bins until every expected count is at least 5, and then compute the Pearson statistic?**

Combine a bin with observed and expected counts of 2 and 3 with a neighbour with counts of 8 and 7. What is the merged bin’s contribution?

::: details Answer
The combined counts are $O=10$ observed and $E=10$ expected, so the contribution is $(O-E)^2/E=0$. Add that contribution over bins to get Pearson chi-square. Choose bins using expected counts so the observed noise does not guide the merges. Five expected events is a rule of thumb for the approximation.
:::

::: details Worked code
`np.histogram` counts observations between the edges. `np.diff` subtracts neighbouring model CDF values to get the probabilities for the bins. The loop merges the least populated bin by expectation into a neighbour, adding the observed and expected totals separately. For this fixed-total simulation with a fixed model, degrees of freedom equal the pooled bin count minus one.

```python
import numpy as np
from scipy import stats

rng = np.random.default_rng(7)
x = rng.normal(0, 1, size=300)
edges = np.array([-np.inf, -3, -2, -1, 0, 1, 2, 3, np.inf])
observed, _ = np.histogram(x, bins=edges)
expected = np.diff(stats.norm.cdf(edges)) * len(x)

def pool(obs, exp, min_exp=5.0):
    obs, exp = list(map(float, obs)), list(map(float, exp))
    while min(exp) < min_exp and len(exp) > 1:
        i = int(np.argmin(exp))
        j = i + 1 if i + 1 < len(exp) else i - 1
        lo, hi = min(i, j), max(i, j)
        obs[lo] += obs[hi]
        exp[lo] += exp[hi]
        del obs[hi]
        del exp[hi]
    return np.array(obs), np.array(exp)

obs_p, exp_p = pool(observed, expected)
chi2 = np.sum((obs_p - exp_p) ** 2 / exp_p)
dof = len(obs_p) - 1
p_value = stats.chi2.sf(chi2, dof)
print(obs_p, exp_p.round(1), round(chi2, 2), dof, round(p_value, 3))
assert np.all(exp_p >= 5)
assert obs_p.sum() == len(x)
```

The statistic is 8.18 with 5 degrees of freedom. The upper-tail p-value rounds to 0.147. Check the smallest expected count and the total observed count before interpreting it.
:::

## Statistics and goodness of fit

Start by stating the data-generating assumptions. For a goodness-of-fit question, explain which departures the test can detect and whether the reference repeats the fitting step. [Chapter 04](04-goodness-of-fit-1.html) develops tests for curves and counts, and [chapter 05](05-goodness-of-fit-2.html) compares tests for whole distributions.

### General statistics

**What is a p-value, and what is it not?**

Your score is 6 and the null scores are 2, 4, 6 and 9. Count the tie. Could the tail fraction describe how large the effect is?

::: details Answer
The null hypothesis states the reference scenario. The p-value is the probability, under that scenario, of a test statistic at least as extreme as the observed one. In the example, $2/4$ of the simulated scores reach 6. For $p=0.03$, about 3% of null repeats would be at least as extreme. The calculation conditions on the null and leaves both the probability of the hypothesis and the practical size of the effect unanswered.
:::

**What is the difference between a 95 percent confidence interval and a credible interval?**

Imagine repeating the experiment with a fixed true value. Which interval statement describes long-run repeats?

::: details Answer
A 95% confidence interval comes from a procedure designed to cover the true value in 95% of repeats under its assumptions. A 95% Bayesian credible interval contains 95% of posterior probability for the parameter, where the posterior updates the prior distribution using the observed data and a model. Check how the interval changes under plausible priors.
:::

**What is power, and why does it matter before you collect data?**

A test detects a specified shift in three of four simulated experiments. What would you tell someone who saw no detection?

::: details Answer
Power is the probability of rejecting the null under a specified alternative. The hand estimate is $3/4$. It depends on the significance level, meaning the target false rejection rate, as well as the effect size, variance and sample size. Choose the smallest effect that would matter before deciding how much data you need. A miss can occur even under a real effect.

In [chapter 04](04-goodness-of-fit-1.html), power at the same one-standard-deviation bend rose from 21.6% with 10 points to 53.2% with 160. This is a simulation of a specific departure under a specific noise model.
:::

**Why use Welch's t test instead of the pooled t test?**

Compare groups with sample sizes 10 and 30 and variances 9 and 1. Which variance belongs with which sample size?

::: details Answer
Welch estimates the variance of the difference between independent means as $s_1^2/n_1+s_2^2/n_2$, where $s_j^2$ and $n_j$ are group $j$’s sample variance and sample size. Here the contributions are $9/10$ and $1/30$. Welch uses those separate contributions to approximate the degrees of freedom of its t reference. The pooled test uses one common variance and can give misleading p-values when unequal sizes accompany unequal variances. Welch usually costs little when variances agree.
:::

**You run ten tests at the 5 percent level, and one is significant. What is wrong?**

Find the probability that none of the ten tests rejects. What assumption allows multiplication?

::: details Answer
For ten independent tests with true nulls and exact 5% false rejection rates, the probability of at least one false rejection is $1-0.95^{10}$, about 40%. Dependence changes that calculation. One significant result alone gives weak evidence when it was selected from the group. Bonferroni uses the family threshold divided by the test count to bound the chance of any false rejection. Benjamini–Hochberg controls the expected false fraction among rejections under independence or suitable positive dependence.
:::

**What is the bootstrap, and when does it fail?**

From 2, 4 and 6, can a bootstrap resample be 2, 2 and 6? What happens to the maximum over repeated resamples?

::: details Answer
Yes. Sampling with replacement means each draw can reuse an observation. The example resample mean is $10/3$. Draw many such samples and recompute the same statistic to estimate its sampling variation. Small samples may represent the population poorly, and resampling a maximum cannot generate a value beyond the observed maximum. For dependent data such as a time series, consider a block bootstrap, which resamples adjacent observations together.
:::

**Why does the standard error shrink like $1/\sqrt{n}$?**

If the observation standard deviation is 6, compare samples of sizes 4 and 16. What assumption lets you add variances?

::: details Answer
Standard error is the standard deviation of an estimate across repeated samples. For $n$ independent observations with common variance $\sigma^2$, the sum has variance $n\sigma^2$. Divide the sum by $n$ to get the mean, so its variance is $\sigma^2/n$ and its standard error is $\sigma/\sqrt{n}$. The examples give $6/2=3$ and $6/4=1.5$. Dependence can change the rate.
:::

### Goodness of fit

**Your model gives an expected count in each of 10 bins, and you fitted two parameters to the same histogram. What is the null distribution of the Pearson chi-square?**

First subtract the constraint from the fixed total. Then ask which data were used to fit the two parameters.

::: details Answer
For a regular model fitted by maximum likelihood to the same fixed-total grouped counts, Pearson’s statistic has an approximate chi-square reference with $k-1-p$ degrees of freedom. Here $k=10$ counts bins and $p=2$ counts independently fitted parameters, giving $10-1-2=7$. The approximation needs adequate expected counts. Pool sparse neighbours using a stated rule and simulate the fitting procedure when accuracy matters.
:::

**Why is the number of degrees of freedom $k - 1 - p$ and not $k - 1$?**

Three bins have counts 4, 3 and 5. How many can move independently if the total stays fixed? What might fitting remove?

::: details Answer
The last count must equal $12$ minus the other two, leaving two independent directions before fitting. Each regular, independent parameter fitted to the same grouped counts uses one more direction that otherwise could show misfit. Using $k-1$ after such fitting gives a reference with too much spread toward larger scores, making the test too lenient. If fitting used the raw observations instead, check the reference by simulating that actual fit.
:::

::: details Going deeper
The fixed total constrains the count differences to sum to zero. Regular grouped maximum likelihood uses additional independent directions to estimate parameters. If parameters are at a boundary, some directions are unidentified, or the fit and test use different data summaries, the textbook subtraction needs justification. Preserve the actual fitting and binning rules when you simulate the test.
:::

**You fit a normal distribution to 50 points and run a KS test with the fitted mean and standard deviation. The p-value is 0.20. Should you believe it?**

If you let the normal curve follow the observed sample, should it also follow each simulated sample? Would a fixed-model KS p-value answer that question?

::: details Answer
Fitting to the data tends to shrink the KS gap compared with the reference for a fixed normal. The usual p-value is therefore too large for this fitted-normal procedure. Use a parametric bootstrap: simulate from the fitted normal, refit on each simulated sample with the same estimator, then compare the simulated gaps with the observed gap.
:::

::: details Worked code
The code uses a separate example with 100 simulated Student t observations and a fixed seed. `ddof=1` means the sample standard deviation uses a variance divisor of $n-1$. `ks_fitted_normal` fits and scores each sample. The final comparison counts ties as exceedances and adds one to the numerator and denominator.

```python
import numpy as np
from scipy import stats

def ks_fitted_normal(x):
    mu, sd = x.mean(), x.std(ddof=1)
    return stats.kstest(x, stats.norm(mu, sd).cdf).statistic

rng = np.random.default_rng(1)
x = rng.standard_t(df=5, size=100)  # heavier tails than the normal model
d_obs = ks_fitted_normal(x)
naive_p = stats.kstest(x, stats.norm(x.mean(), x.std(ddof=1)).cdf).pvalue

B = 2000
d_sim = np.array([
    ks_fitted_normal(rng.normal(x.mean(), x.std(ddof=1), size=x.size))
    for _ in range(B)
])
boot_p = (1 + np.sum(d_sim >= d_obs)) / (1 + B)
print(f"naive p = {naive_p:.3f}, bootstrap p = {boot_p:.3f}")
assert 0 < boot_p <= 1
```

The fixed-model calculation gives 0.631 and the bootstrap gives 0.190 for this simulation. The prompt’s sample is unavailable, so it needs its own refit check. A bootstrap probability also has Monte Carlo error from the finite simulation count.
:::

**Which test is better for misfit in the tails, KS or Anderson-Darling?**

Compare equal CDF gaps near model probabilities 0.1 and 0.5. Where does a tail-weighted statistic put more emphasis?

::: details Answer
KS uses the largest absolute cumulative gap. Anderson–Darling accumulates squared gaps with weight $1/[F(1-F)]$, where $F$ is the model CDF at the comparison point. The weight is larger at 0.1 than at 0.5, so Anderson–Darling is often more sensitive to tail departures. Choose according to the departure you care about. If you use both as rejection rules, account for the combined testing procedure.
:::

**A reduced chi-square is 0.6 with 40 degrees of freedom. What do you say?**

Convert the reduced statistic back to chi-square before judging it. Could correlated errors alter the reference?

::: details Answer
Reduced chi-square is $\chi^2/\nu$, where $\nu$ is residual degrees of freedom. The reference mean is one and its standard deviation is $\sqrt{2/40}\approx0.22$ here. A value of 0.6 sits about $0.4/0.22\approx1.8$ standard deviations below one. Check the actual lower tail if making a formal decision. Check overstated uncertainties, effective fit flexibility and error correlations before diagnosing the cause.
:::

**What is a QQ plot, and what should a pull distribution look like?**

Suppose the reference quantiles are 2, 4 and 6 and the data quantiles are 3, 5 and 7. What does the offset tell you?

::: details Answer
A QQ plot pairs quantiles, values at the same cumulative fractions. These points lie one unit above the identity line, suggesting a location shift. Curvature can show shape differences. A pull is a residual divided by its quoted uncertainty. With independent Gaussian measurement errors and the right mean and scale, pulls against the true mean should resemble a standard normal. Pulls against an estimated fit may be correlated and narrower. A width of 1.5 suggests uncertainties too small by about that factor if the mean, reference and noise assumptions hold.
:::

**Two million events reject your model at $p = 0.001$, but the residuals look within 0.5 percent of the model. What do you do?**

Name a decision that could be sensitive to a small residual. Would that decision care most about the average gap or where it occurs?

::: details Answer
A large sample can detect small departures. Report the size and location of residuals and compare them with the tolerance for the decision. For example, a small bias at an operating limit can matter more than a larger gap far from it. Inspect residual structure and compare fits to the same observations if useful. AIC and BIC rank models by fit with a penalty for the number of fitted parameters. The p-value measures incompatibility with the null and leaves practical impact to the residual and decision analysis.
:::

## Machine learning

**Why keep a separate test set?**

You compare two models using their test scores and keep the winner. What data could still evaluate your choice?

::: details Answer
Use training data to learn coefficients and validation data to choose the model and its settings, called hyperparameters. Then use an untouched test set to evaluate the frozen choice on data representative of deployment. If data are scarce, nested cross-validation uses inner splits to choose and outer splits to evaluate.
:::

**What is the bias-variance trade-off?**

An observation has true mean 4. Repeated training runs predict 2 and 2, or 2 and 6. Which model has consistent error and which varies more?

::: details Answer
A prediction’s bias is its mean over training samples minus the target mean. Here the first model has bias $2-4=-2$. The second averages to 4 but varies across training samples. Expected squared prediction error decomposes into squared bias, prediction variance and irreducible noise, the variation left even with the true mean. Select complexity on held-out observations.
:::

**What does $k$-fold cross-validation estimate, and why is it wrong for time series?**

With January, February and March observations, which months could you use to validate a March forecast?

::: details Answer
In $k$-fold cross-validation, divide observations into $k$ groups called folds. Fit on the other folds and score the held-out fold in turn. For a time series, random folds can allow later records to influence earlier predictions. For March, fit on January and February. A rolling origin repeats this process at successive forecast dates using either a fixed-width or expanding training window.
:::

**What does L1 regularisation do differently from L2?**

Compare coefficients 2 and −1. What do you add for each penalty if its multiplier is one?

::: details Answer
Regularisation adds a penalty to the loss, the quantity a model minimises when fitting. L1 adds $\lambda \sum_j |\beta_j|$ and L2 adds $\lambda \sum_j \beta_j^2$, where $\beta_j$ are coefficients and $\lambda$ sets penalty strength. The example gives L1 of $2+1=3$ and L2 of $4+1=5$. L1, used by the lasso, can set coefficients exactly to zero and may select unstable representatives of correlated inputs. L2, used by ridge, shrinks coefficients and can share weight across correlated inputs.
:::

**What does logistic regression output, and why use log-loss to fit it?**

A model gives the outcome that occurred probability 0.9 or 0.1. Which prediction incurs the bigger penalty?

::: details Answer
Logistic regression forms a linear score $z=\beta^T x$, the sum of feature values in $x$ weighted by coefficients in $\beta$, including an intercept. The logistic function $1/(1+e^{-z})$ turns that score into a probability. The score is the log of the event odds, $p/(1-p)$. Log-loss averages the negative log probability assigned to the observed class. A wrong confident prediction costs $-\log(0.1)$ versus $-\log(0.9)$ for the confident correct one. Minimising this loss maximises likelihood, and its expected value is minimised by reporting the true probabilities.
:::

**A fraud model has 99.5 percent accuracy. Is it good?**

What accuracy would you get if you flagged nothing and the fraud share were 0.5%?

::: details Answer
Class prevalence is the fraction of all cases that actually belong to the positive class, $(TP+FN)/N$. With 0.5% fraud, flagging nothing gives 99.5% accuracy and catches no fraud. Compare against this baseline, a reference rule. Report precision and recall at the score cutoff you could operate, and estimate the cost of missed fraud and false alarms within review capacity.
:::

**What do precision and recall measure, and how do you pick a threshold?**

A system flags three cases, two of which are fraud. There are four fraud cases in all. Which fraction should the review team use to describe its queue?

::: details Answer
Precision is $TP/(TP+FP)=2/3$, the fraction of flags confirmed as fraud. Recall is $TP/(TP+FN)=2/4$, the fraction of actual fraud flagged. $TP$ counts correct flags, $FP$ false alarms and $FN$ missed positives. A threshold is the score cutoff for a flag. Compare available thresholds on a precision–recall curve and choose based on the cost of misses, the cost of false alarms and the review capacity.
:::

**What does ROC AUC mean, and when does it mislead?**

Positive scores are 0.9 and 0.4. Negative scores are 0.4 and 0.1. Count all four positive–negative comparisons, with half credit for a tie.

::: details Answer
ROC AUC is area under the curve of true-positive rate versus false-positive rate as the threshold moves. It equals the probability a random positive outranks a random negative, counting ties as half. Here the result is $(3+0.5)/4$. It measures ranking across thresholds. Even if the class-conditional score distributions stay fixed, lower prevalence can make precision at the operating threshold poor. For rare events, also use the precision–recall curve.
:::

**What is data leakage, and can you give an example?**

You predict cancellations today using next month’s support tickets. Draw the prediction time and the time the tickets arrive.

::: details Answer
A feature is an input available at decision time. A label records the observed outcome. Those tickets arrive after the prediction, so including them is leakage. Check when every feature is available and fit transformations such as scaling and missing-value fill rules inside each training fold.
:::

**How does a random forest differ from gradient boosting?**

If several trees make errors in different directions, what can averaging do? How might the next tree instead help repair earlier errors?

::: details Answer
A random forest averages trees trained on samples drawn with replacement and using random subsets of features at splits. Averaging helps reduce prediction variance. Gradient boosting adds trees in sequence, fitting each new tree in a direction that reduces the current loss. Boosting can reduce bias and score better after tuning. Compare both under the same validation because defaults and overfitting depend on the data.
:::

**What is calibration, and why is accuracy not enough?**

Five applications get probability 0.2. How many events would match that probability in this small group, and what would you need to judge it reliably?

::: details Answer
Calibration means observed frequencies agree with the assigned probabilities over comparable cases. One event out of five agrees with 0.2, but a group that small can vary substantially. A reliability diagram compares mean predictions with observed fractions across probability ranges. If needed, learn a probability adjustment on held-out predictions, for example Platt scaling, which fits a logistic curve, or isotonic regression, which fits a nondecreasing mapping.

In [credit risk](11-credit-risk.html), the boosting model and its Platt-adjusted version both had ROC AUC 0.7847 on the test set. Their log-losses were 0.4250 and 0.4249. Stable ranking alone leaves probability quality unanswered.
:::

**What is concept drift, and how do you detect it?**

A new product changes the customer mix. Later, default becomes more common among otherwise similar customers. Which change can you see before payment labels arrive?

::: details Answer
Input drift is a change in the distribution of features. Concept drift is a change in the outcome distribution given those features. Monitor input changes as they arrive and check outcomes when labels are available, using groups with comparable follow-up. Retrain when evidence and an agreed performance threshold call for it.
:::

**When does feature scaling matter?**

One feature is measured in pesos and another in thousands of pesos. Which models might change if you convert units?

::: details Answer
Feature scaling changes the numerical units. Distance-based methods such as nearest neighbours and many support vector machines can change when one feature dominates the distances. Regularised linear models can penalise features unevenly, and neural network training can be sensitive to scale. Tree splits depend on order and are generally insensitive to a strictly increasing rescale. Fit scaling on the training data only.
:::

## Case studies

Case questions are open-ended. The interviewer wants to see how you structure a vague problem, what you ask first, and whether you end with a decision. Use the same three questions for each case: what you ask first, how you structure the answer, and what you recommend. Keep the numbers the interviewer gives you and invent none; if you need a number, say which data would give it.

### Case 1: the default rate rose 20 percent

The monthly default rate on consumer loans went up by 20 percent compared with last quarter. The head of risk asks what is happening and what to do.

**What do you ask before you start?**

Which numerator, denominator and follow-up window would you ask for?

::: details Answer
Definition of default (30, 60 or 90 days past due, and whether restructured loans count). Which product, region and channel. Whether the rise is in the cohorts that were originated recently or in the whole book. When the change started and whether a policy, a score cut-off or a marketing campaign changed around then. Whether the data pipeline or the reporting calendar changed, since a late write-off batch can look like a rise.
:::

**How do you structure the answer?**

Try a mix calculation. If two segments have default rates of 1% and 5%, what happens to the total if their weights go from 50/50 to 25/75?

::: details Answer
1. Confirm the measurement: the same definition, the same window, and the same population in both periods.
2. Compare default rates at matched ages by vintage, segment and sales channel, the route by which a customer came in. In the hand example, the weighted rate goes from $0.5(1\%)+0.5(5\%)=3\%$ to $0.25(1\%)+0.75(5\%)=4\%$. Segment rates stayed fixed. Composition alone raised the total.
3. Generate hypotheses and check each against data: macro shock, a looser cut-off, a new channel, fraud, a data change, or seasonality. Note which data would separate them.
4. Estimate the impact in expected loss, not only in default count.
5. Propose the action that is reversible first.
:::

**What is your closing recommendation?**

Give one action that follows only if the new channel accounts for the change.

::: details Answer
"Example wording, with hypothetical findings: "The rise is concentrated in the 2025 vintages from the new online channel, and most of it is a mix effect from a looser cut-off introduced in March. I recommend restoring the previous cut-off for that channel now, keeping the other segments unchanged, and reviewing the vintage curves again in three months. I would not change the whole portfolio until the segment result is confirmed in a second data cut." Replace the specifics with what the data show, and say what would change your mind.
:::

### Case 2: 200 fraud alerts a day

The fraud team gets about 200 alerts a day from a rule engine, and analysts can review only some of them. The head of operations asks which alerts to review.

**What do you ask before you start?**

Ask which is scarce: analyst time, reliable labels or both.

::: details Answer
How many alerts an analyst can review per day, and how long each review takes. What a confirmed fraud loss costs on average, and what a customer experiences when a good transaction is blocked. What the current precision is, meaning the fraction of alerts that are fraud. How long it takes to get labels, since confirmation can take weeks. Whether there are existing scores or only rules.
:::

**How do you structure the answer?**

Compare an alert with a 10% fraud chance and 100 at risk with one at 5% and 400 at risk. Assume equal review time and that review prevents the full loss.

::: details Answer
1. Set the objective as expected loss avoided per review hour, not "catch more fraud".
2. Estimate fraud probability using eligible historical alerts with resolved fraud and nonfraud outcomes. Use a representative review sample with sufficient follow-up or a design that accounts for selective review and delayed labels. Estimate the amount at risk for each alert.
3. Rank by expected preventable loss per review hour, accounting for how effective review is. At equal times and full prevention, the hand example gives $0.10(100)=10$ and $0.05(400)=20$. Review the second alert first. Choose the cutoff that fits the team’s capacity.
4. Measure precision and capacity each week, because the alert mix changes.
5. Only then consider a model, if labels are enough, and compare it with the rules on the same time window.
:::

**What is your closing recommendation?**

Name the ranking rule you would try and one outcome you would track.

::: details Answer
"Rank alerts by expected preventable loss per review hour, using reliable fraud rates by rule, amounts at risk, the share of loss review can prevent and expected review times. Send the top alerts to analysts up to their daily capacity. Track precision and estimated loss avoided each week. When enough fraud and nonfraud outcomes have resolved, test a simple model against the ranking on a recent held-out month."
:::

### Case 3: the forecast missed a heat wave

A demand forecast for electricity missed a three-day heat wave by 15 percent. The operations director asks why and how to prevent it.

**What do you ask before you start?**

Which temperature did the team know when it issued the forecast?

::: details Answer
What the forecast predicts, at what resolution and for what horizon. Whether the weather forecast was an input, and whether the model saw the forecast or only past weather. How the error was measured and whether the miss was in peak hours, in one region or in all of them. Whether the temperatures during the heat wave were inside the range seen in the training data. Whether an override was applied by a planner.
:::

**How do you structure the answer?**

Draw a time line from forecast issuance to the hottest hour. Mark which data a replay can use.

::: details Answer
1. Check the inputs first: was the temperature forecast available and current when the prediction was made?
2. Check the model: with other inputs held fixed, a standard constant-leaf tree model predicts a flat value beyond its outermost temperature split. This can cause underprediction if demand keeps rising there.
3. Check the evaluation: error by temperature bin, not only the average error, which hides the tail.
4. Check the process: was there a manual override that moved the forecast in the wrong direction?
5. Propose a fix that works for the next extreme event, not only the last one.
:::

**What is your closing recommendation?**

Offer a response for the next extreme day and name the evidence that would support it.

::: details Answer
"If the model used only past temperatures and a replay shows that omitting the available weather forecast contributed to the miss, I recommend adding the weather forecast as an input, evaluating the error separately on the hottest 5 percent of days, and reporting a prediction interval so planners see the risk. If historical replays support an interim adjustment for forecast temperatures above the historical range, document it for planners."
:::

### Case 4: an A/B test with a sample ratio mismatch

An A/B test on a checkout page was planned as a 50/50 split. The dashboard shows 52,410 users in control and 48,190 in treatment. The product manager asks for the result this afternoon.

**What do you ask before you start?**

Before testing, state what a row represents. Would assigning by device and counting users affect your reference?

::: details Answer
How users are assigned: by user, by session or by device, and at what point in the funnel. Whether assignment happens before or after eligibility filters such as "reached the payment page". Whether logging or bot filtering differs between the arms. Whether the test was changed while it was running. What the planned split was and whether the traffic allocation settings were correct.
:::

**How do you structure the answer?**

Calculate the expected counts and one contribution to the Pearson statistic. Can the result identify a logging bug?

::: details Answer
1. Run a **sample ratio mismatch** check, a comparison of recorded counts against the planned allocation. The total is $52{,}410+48{,}190=100{,}600$, so each arm expects $50{,}300$ users. Each arm is an assigned condition.
2. The Pearson statistic is $2(2{,}110)^2/50{,}300\approx177.02$. With one degree of freedom, its upper-tail p-value is about $2.17\times10^{-40}$ under independent 50/50 assignment and complete recording. The data are highly inconsistent with that reference. The test leaves the cause open.
3. Find the cause before reading any effect: assignment after a filter that depends on the treatment, redirects that drop users, bot traffic removed from one arm, or a logging bug.
4. Check whether the cause changes which outcomes are represented in either arm. A higher rate of random record loss in one arm can leave the difference of means unbiased if loss is independent of outcomes within each arm.
5. Plan the fix and a rerun, with the sample size fixed in advance.
:::

**What is your closing recommendation?**

State the discrepancy and the next decision in one sentence. Keep the cause conditional.

::: details Answer
“Control has 52.10% of the recorded users against the planned 50%. I would pause the effect readout and trace assignment, eligibility and logging with engineering. Once we identify and resolve the cause, I would confirm the planned sample size for the rerun and report the allocation check with the effect estimate.”
:::

### Case 5: the satellite index says the reservoir doubled

A water utility's dashboard shows a satellite water index for a reservoir that doubled in the last month. The planning team asks whether to announce more water available for irrigation.

**What do you ask before you start?**

Draw a chain from satellite index to irrigable volume. Which links need independent evidence?

::: details Answer
Which index and which sensor, and at what resolution. How clouds, shadows and the seasonal baseline are handled. What "doubled" means: the area of water, the level, or the volume. Whether independent sources exist, such as gauge levels, rainfall or another satellite. What decision depends on it, and how wrong the team can afford to be. When the reading was taken relative to a storm.
:::

**How do you structure the answer?**

What would you check if the index rose while the gauge level stayed flat?

::: details Answer
1. Check the measurement: cloud masking, the threshold used to separate water from land, and whether a storm or a shadow changed the classified area.
2. Compare with independent data: gauge levels and rainfall over the same period, and another sensor if available.
3. Estimate volume with a calibrated relationship. Bathymetry maps underwater depth. A stage–area curve relates gauge height to surface area and can be integrated over height to estimate the change in volume. Report the uncertainty of the conversion.
4. Separate the physical change from the measurement change.
5. Recommend what can be announced now and what needs more evidence.
:::

**What is your closing recommendation?**

Say which evidence could justify an announcement.

::: details Answer
"Hold the announcement until we verify the change. If a storm preceded the image and cloud or shadow obscured the shoreline, the classified water area may be unreliable. Check gauge levels and rainfall for the same dates and compare with a second sensor. If the gauge confirms a rise, use the calibrated stage–area curve to estimate the volume change and its uncertainty. Announce extra irrigation water only if the estimate and operating constraints support it."
:::

## Your project in three minutes

**Tell me about a project you worked on.**

::: details Answer
Use this structure and fill in only true facts. Replace every bracket with your own words, and if you do not know a number, say so or leave it out. Practise it aloud with a timer until it fits in three minutes.

- **Context (20 seconds):** [the problem, who had it, and why it mattered, in one sentence].
- **Data (30 seconds):** [what a row was, where it came from, and one problem with it that you handled].
- **Your part (60 seconds):** [the specific steps you did yourself, such as the model, the query, or the validation; name the tools you used].
- **Result (40 seconds):** [the measured result, with the number and what it is compared with; say how you measured it].
- **Limits and what you would do next (30 seconds):** [one honest limit, and one concrete next step].

Use only true facts. If a result is not yours to share, say "I can share a range" or describe the method without the number. Do not claim work that a team did if you did one part of it; say which part was yours.
:::

**What do I do if I have no industry project?**

::: details Answer
Use a project from the course or from your own research, and describe it with the same structure. Be exact about what you did, what data you used and how you checked your results. Interviewers respect a small, honest project with a clear validation step more than a large one they cannot follow. Mention the physics work only if you can state the data, the method and the result in the same way.
:::

## Take-home tests

**How long should a take-home take?**

::: details Answer
Follow the time limit in the instructions, and say in your submission what you did in that time and what you would do with more time. If the test is open-ended, pick a time box, for example a working day, and stick to it. Going far over the limit is a signal you may not be able to work to a schedule.
:::

**What do reviewers look for in a take-home?**

::: details Answer
A clear question you answer, data checks before modelling, one or two sensible baselines, an honest validation, and a short write-up that a non-expert can read. They also look for whether you noticed the data issues the task hid on purpose, and whether your conclusion says what the data can and cannot support.
:::

**Should I submit a notebook or a script?**

::: details Answer
Follow the instructions. If none are given, submit a notebook that runs from top to bottom with a short introduction and clear sections, and move reusable functions into a module. Include a one-paragraph summary at the top with the answer and the main caveat. Make sure the notebook runs in a clean environment before you send it.
:::

## Questions about leaving physics

**Why did you leave physics?**

::: details Answer
Give your true reason in one or two sentences, and tie it to the work you want to do now. For example: "[your true reason, such as the problem that attracted you in the lab]. I want to apply modelling to decisions that people make with data, and I have been building that skill with [the specific projects or courses you did]." Do not criticise physics or the people you worked with. Interviewers hear bitterness as a risk.
:::

**Does a physics background help a data science role?**

::: details Answer
Yes, for specific things: error analysis, fitting models to noisy data, designing measurements, and working with uncertainties that most candidates have not handled. Be honest about the gaps, which are usually production software, SQL and applied statistics, and show what you have done to close them. A candidate who says "I know my gaps and here is my plan" is easier to hire than one who claims to know everything.
:::

**What if the interviewer says you have no software engineering experience?**

::: details Answer
Agree with what is true and show evidence of what you can do: a repository you can share, a script that runs from the start, tests you wrote, and a model you put into a scheduled run. Then say what you would need to learn for this role and how quickly you learn it, with an example. Do not argue about the label.
:::

## Mock interview script

Before you start, state the row grain, check what information would be available at decision time, and say what the result would change. In the case round, separate observed facts from explanations you still need to test.

Use this script with a partner or with yourself, recording the session. Each block has a time limit. The partner reads the lines in bold and scores you with the score sheet.

1. **Introduction (5 minutes).** "Tell me about yourself and why you want this role." Answer with the three-minute project structure, then the reason for the role.
2. **SQL (10 minutes).** "Here are two tables, orders and customers. Return the customers who ordered in the last 30 days but spent less than 100." Write the query aloud, then run it on five rows.
3. **Python (15 minutes).** "Here is a DataFrame with duplicate customer records. Keep the most recent one per customer and report how many were removed." Write it, then check the count with an assertion.
4. **Statistics (15 minutes).** "A colleague fitted a Gaussian to our measurements and the KS test says it is fine. What would you check before you agree?" Answer in two minutes, then take follow-up questions on the bootstrap and the degrees of freedom.
5. **Case (15 minutes).** "Our conversion rate dropped 8 percent last week. What do you do?" Ask at least three clarifying questions before you give a structure.
6. **Your questions (5 minutes).** Ask two questions about the team's data, the tools they use and how they measure success.

After the session, score each area on the sheet below and write down the one answer you would change.

**Quick check.** For the SQL round, use the practice orders and an as-of date of 1 March 2026, exclusive. Use the preceding 30 calendar days and agree that spend means paid revenue. For the Python round, predict the number of removed rows in the practice `events` table.

::: details Answer
The SQL window starts on 30 January, inclusive. Filter the orders first, group by customer and keep groups with `SUM(amount) < 100`. Bo qualifies with order 14 for 30. Without the order filter and grouping, a customer with zero purchases could enter the result.

For Python, subtract the number of customers retained from the original row count. The practice table starts with five rows and keeps two, so assert that the removed count is three.
:::

**Explain a p-value to a product manager in two sentences.**

::: details Answer
If the proposed model held, the p-value is how often we would see a discrepancy score at least as extreme as ours. To decide what to do, we also need to know how large the discrepancy is and what it would cost us.
:::

## Score sheet

Score each criterion from 1 (weak) to 5 (strong). Write one line of evidence for each score.

| Criterion | 1 (weak) | 3 (adequate) | 5 (strong) |
|---|---|---|---|
| Clarifies the problem before computing | Starts computing at once | Asks one question | Asks several, states assumptions |
| SQL correctness | Query fails or answers the wrong question | Runs, with one trap missed | Runs, handles NULLs, ties and fan-out |
| Python correctness | Code fails or uses the wrong object | Runs, but leaks or mis-orders data | Runs, checks results with asserts |
| Statistical reasoning | Confuses p-value with probability of hypothesis | Correct definitions, weak on dof or power | Explains dof, power, multiple tests and bootstrap |
| Goodness-of-fit judgement | Judges fit by eye | Uses a test, not the fitted-parameter correction | Corrects for fitted parameters and checks the size of the misfit |
| Machine learning judgement | Reports accuracy only | Knows the metrics, misses leakage | Chooses metrics from costs, checks leakage and drift |
| Communication and honesty | Long, unclear, or overclaims | Clear, some hedging missing | Short answers, states limits, says "I do not know" when true |

Total out of 35. A total below 20 means practise that round again before a real interview.

## En español

Calcula el primer ejemplo a mano antes de abrir la respuesta. En las otras preguntas, practica con una frase que puedas defender con tus propios datos.

Estas son las cinco preguntas que más probablemente harán en español en empresas mexicanas. Las respuestas son modelos para adaptar con tus datos reales.

**¿Cómo calcularías la pérdida esperada de un crédito?**

::: details Answer
La pérdida esperada es $EL = PD \times LGD \times EAD$. La PD es la probabilidad de incumplimiento en el horizonte, por ejemplo 12 meses; la LGD es la fracción del saldo que se pierde si hay incumplimiento; y la EAD es la exposición en el momento del incumplimiento, que para líneas no dispuestas se estima con un factor de conversión. Ejemplo: PD de 2 %, LGD de 45 % y EAD de 10,000 MXN dan $EL = 0.02 \times 0.45 \times 10000 = 90$ MXN. En una cartera se calcula por préstamo y después se suma.
:::

**¿Qué es una cosecha y para qué sirve?**

Dos grupos se otorgaron en enero y en marzo. ¿Qué meses del calendario compararías para ver su mora a un mes del otorgamiento?

::: details Answer
Una cosecha (en inglés, cohort o vintage) es el grupo de créditos otorgados en el mismo periodo, por ejemplo el mismo mes. Se sigue su morosidad mes a mes desde el otorgamiento, lo que da la curva de maduración. Sirve para comparar cosechas nuevas con anteriores a la misma edad. Para comparar la mora un mes después del otorgamiento, usa febrero para la cosecha de enero y abril para la de marzo, si ambas tienen seguimiento completo. Una comparación en el mismo mes del calendario puede sesgar la lectura, porque una morosidad total baja puede ocultar que las cosechas recientes empeoran y todavía no han madurado.
:::

**¿Qué es el KS en un modelo de score de crédito y qué valor es bueno?**

::: details Answer
El KS (Kolmogorov-Smirnov) es la máxima distancia, a lo largo del score, entre las distribuciones acumuladas de buenos y malos. Mide qué tanto separa el modelo a quienes pagan de quienes incumplen. No hay un umbral universal: depende del producto y de la población. En la práctica, muchas áreas de crédito consideran razonables valores de 30 a 40 %, pero lo importante es compararlo contra el modelo vigente en una muestra fuera de tiempo y vigilar su estabilidad.
:::

**¿Por qué dejaste la física?**

::: details Answer
Responde con tu motivo real, en una o dos frases. Por ejemplo: "[tu motivo verdadero, por ejemplo el problema que te atrajo del trabajo con datos]. Quiero aplicar modelado a decisiones que se toman con datos, y he practicado eso con [los proyectos o cursos que hiciste]." No critiques la física ni a las personas con las que trabajaste. Conecta el motivo con el puesto y con algo que ya sabes hacer, como el análisis de errores o el manejo de datos experimentales.
:::

**¿Cuál es tu expectativa salarial?**

::: details Answer
Investiga antes el rango del puesto y de tu nivel en fuentes públicas y con personas del sector. Responde con un rango en pesos mexicanos, y aclara si es bruto o neto: "Mi expectativa está entre [rango investigado] MXN brutos al mes, y estoy abierto a conversar según el paquete completo." Si puedes, pregunta primero por el rango que el empleador tiene asignado al puesto. No inventes una cifra que no puedas justificar.
:::
