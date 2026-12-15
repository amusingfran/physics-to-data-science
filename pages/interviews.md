# Interviews

This page prepares you for data science interviews after the course, written for a physicist who knows Julia and Mathematica, is new to Python, and is rusty in statistics. Every answer is a model answer you should rephrase in your own words and check against your own experience.

## How the rounds work

**What rounds should you expect?**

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

**Revenue: who are the three biggest paying customers in 2025?**

::: details Answer
Filter to paid orders in 2025 before you aggregate, then sort and take the top three. Use a half-open date range, so that orders on 31 December are kept and orders on 1 January 2026 are not.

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
:::

**Which customers never placed an order?**

::: details Answer
Use a LEFT JOIN and keep the rows where the order side is NULL. `NOT EXISTS` gives the same result and is often clearer to read; `NOT IN` is a trap when the subquery can return NULL.

```sql
SELECT c.customer_id, c.name
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id
WHERE o.order_id IS NULL;
```
:::

**How do you get monthly paid revenue and its month-over-month growth?**

::: details Answer
Aggregate to months in a CTE, then use `LAG` over the months in order. The first month has no previous value, so its growth is NULL.

```sql
WITH monthly AS (
  SELECT date_trunc('month', order_date) AS month, SUM(amount) AS revenue
  FROM orders
  WHERE status = 'paid'
  GROUP BY 1
)
SELECT month,
       revenue,
       revenue - LAG(revenue) OVER (ORDER BY month) AS change,
       revenue / LAG(revenue) OVER (ORDER BY month) - 1 AS growth
FROM monthly
ORDER BY month;
```
:::

**How do you find the latest order for each customer?**

::: details Answer
Number the orders per customer with `ROW_NUMBER`, newest first, and keep number 1. Add `order_id` to the sort so that ties give a deterministic result.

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
:::

**What is the default rate by quarter of origination, from the loans table?**

::: details Answer
Group by the quarter of origination and average an indicator that is 1 for a default. Count the loans next to the rate, because a rate over three loans means very little. Note that recent quarters are right-censored: their loans have not had time to default, so check the observation window before reading them as good news.

```sql
SELECT date_trunc('quarter', origination_date) AS cohort,
       COUNT(*) AS loans,
       AVG(CASE WHEN defaulted THEN 1.0 ELSE 0.0 END) AS default_rate
FROM loans
GROUP BY 1
ORDER BY 1;
```
:::

**Your query joins orders to order_items and sums orders.amount. The total is too large. Why, and how do you fix it?**

::: details Answer
An order with three product lines appears three times after the join, so its `amount` is added three times. This is join fan-out. Either filter the orders with `EXISTS`, which does not multiply rows, or aggregate `order_items` to the order level before joining.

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
:::

**Which customers ordered in both January and February 2026?**

::: details Answer
Restrict to the two months, count the distinct months per customer and keep the customers where that count is 2. Counting rows instead of distinct months would give the wrong answer for a customer with two orders in January.

```sql
SELECT customer_id
FROM orders
WHERE order_date >= DATE '2026-01-01'
  AND order_date < DATE '2026-03-01'
GROUP BY customer_id
HAVING COUNT(DISTINCT date_trunc('month', order_date)) = 2;
```
:::

**Which orders are larger than that customer's average order?**

::: details Answer
A window function can compute the average per customer, but it cannot appear in a `WHERE` clause of the same query. Compute it in a subquery and filter in the outer query.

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
:::

## Python and pandas

The answers below run with pandas, NumPy and SciPy. They are shown here, not run by the course builder; each one has an `assert` so you can check your own version.

**How do you total spend per customer, largest first?**

::: details Answer
Group by the customer, sum, and sort. `as_index=False` keeps `customer_id` as a column, which is easier to join later.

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
:::

**How do you find missing values, and how do you fill them without leaking information?**

::: details Answer
Count the missing values per column with `isna().sum()`. Compute the fill value, here the median, on the training data only, and then apply it to the test data. Computing it on the full data before splitting leaks information from the test set.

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
:::

**How do you join orders to customers and check that the join did what you expect?**

::: details Answer
Pass `validate="many_to_one"` so pandas raises an error if the customer key is not unique, and `indicator=True` to see which orders found no customer. Silent row duplication is the most common bug in pandas work.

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
:::

**How do you keep only the latest record per customer?**

::: details Answer
Sort by the timestamp, then drop duplicates on the key while keeping the last row. Sorting first is the step people forget.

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
:::

**How do you write the Kolmogorov-Smirnov statistic by hand and check it against SciPy?**

::: details Answer
With the sorted sample $x_{(1)} \le \dots \le x_{(n)}$ and the model CDF $F$, the statistic is the larger of $\max_i (i/n - F(x_{(i)}))$ and $\max_i (F(x_{(i)}) - (i-1)/n)$. Both sides are needed because the empirical CDF jumps at each point.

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
:::

**How do you pool bins until every expected count is at least 5, and then compute the Pearson statistic?**

::: details Answer
Pool the bin with the smallest expected count into its neighbour, repeat until no expected count is below 5, and then compute $\chi^2 = \sum (O-E)^2/E$. Here the model is fully specified, so no parameter was fitted and the degrees of freedom are the number of pooled bins minus 1.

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
:::

## Statistics and goodness of fit

The questions are split into general statistics and goodness of fit. Goodness-of-fit questions are the ones you should practise most, because the physics background helps, and the traps are specific.

### General statistics

**What is a p-value, and what is it not?**

::: details Answer
A p-value is the probability, assuming the null hypothesis is true, of a test statistic at least as extreme as the one you observed. It is not the probability that the null hypothesis is true, and it does not tell you the size of an effect. A p-value of 0.03 means the data would be unusual under the null; it does not mean there is a 97 percent chance the model is right.
:::

**What is the difference between a 95 percent confidence interval and a credible interval?**

::: details Answer
A confidence interval is a procedure that contains the true value in 95 percent of repeated experiments. A Bayesian credible interval contains the parameter with 95 percent posterior probability, given the prior and the data. The credible interval answers the question people usually want to ask, but it depends on the prior, so check sensitivity to the prior.
:::

**What is power, and why does it matter before you collect data?**

::: details Answer
Power is the probability of rejecting the null when a specified effect is real. It depends on the significance level, the effect size, the variance and the sample size. Before collecting data, a power calculation tells you the sample you need to detect the smallest effect that matters. A study with low power that finds nothing has told you almost nothing.
:::

**Why use Welch's t test instead of the pooled t test?**

::: details Answer
Welch's test does not assume equal variances or equal group sizes. It uses separate variances and an approximate degrees-of-freedom formula. When the variances really are equal, it loses very little, so it is a safe default. The pooled test can give wrong p-values when the group sizes and variances differ together.
:::

**You run ten tests at the 5 percent level, and one is significant. What is wrong?**

::: details Answer
If all ten null hypotheses are true, the chance that at least one is significant is about $1 - 0.95^{10} \approx 0.40$. One significant result out of ten is what you expect by chance. Correct for multiple testing: Bonferroni controls the chance of any false positive, and Benjamini-Hochberg controls the expected share of false discoveries among the ones you report.
:::

**What is the bootstrap, and when does it fail?**

::: details Answer
The bootstrap resamples the data with replacement, recomputes the statistic each time, and uses the spread of the results as the uncertainty. It needs no formula, but it fails when the sample is too small to represent the population, when the statistic is not smooth (such as a maximum of a few points), and when the data are dependent, such as time series, where you need block bootstrap.
:::

**Why does the standard error shrink like $1/\sqrt{n}$?**

::: details Answer
The mean of $n$ independent values has variance $\sigma^2/n$, so its standard deviation is $\sigma/\sqrt{n}$. Each additional data point helps less than the one before. To halve the uncertainty you need four times the data, which is why precision gains are expensive.
:::

### Goodness of fit

**Your model gives an expected count in each of 10 bins, and you fitted two parameters to the same histogram. What is the null distribution of the Pearson chi-square?**

::: details Answer
Approximately chi-square with $k - 1 - p$ degrees of freedom: $k = 10$ bins and $p = 2$ fitted parameters, so 7 degrees of freedom. This assumes every expected count is at least about 5; pool bins if not. The approximation is not exact, so for a serious result, confirm the p-value with a simulation.
:::

**Why is the number of degrees of freedom $k - 1 - p$ and not $k - 1$?**

::: details Answer
Each parameter fitted by maximum likelihood to the same binned data pulls the expected counts toward the observed ones, so it removes one degree of freedom from the residuals. If you forget this, the reference distribution has too many degrees of freedom, the p-value is too large, and the test is too lenient.
:::

**You fit a normal distribution to 50 points and run a KS test with the fitted mean and standard deviation. The p-value is 0.20. Should you believe it?**

::: details Answer
No, not as it stands. The fitted parameters were estimated from the same data, which makes the KS statistic smaller than it would be for a fixed model, so the standard tables give a p-value that is too large. The fix is a parametric bootstrap: simulate samples from the fitted normal, refit the mean and standard deviation in each sample, recompute the KS statistic, and count how often it is at least as large as the observed one. Here is a short version to run:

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
:::

**Which test is better for misfit in the tails, KS or Anderson-Darling?**

::: details Answer
Anderson-Darling. The KS statistic uses only the largest deviation of the CDF, which usually happens near the middle of the distribution, so it is weak in the tails. Anderson-Darling weights the squared deviation by $1/[F(1-F)]$, which grows near 0 and 1, so it is much more sensitive to tail misfit. Use both if you care about tails: KS for the bulk, Anderson-Darling for the tails.
:::

**A reduced chi-square is 0.6 with 40 degrees of freedom. What do you say?**

::: details Answer
The standard deviation of the reduced chi-square is $\sqrt{2/40} \approx 0.22$, so 0.6 lies $0.4 / 0.22 \approx 1.8$ standard deviations below 1. That is unusual enough to check. The likely explanations are overestimated error bars, or a model with too many free parameters for the data. Look at the uncertainties before celebrating a good fit.
:::

**What is a QQ plot, and what should a pull distribution look like?**

::: details Answer
A QQ plot compares the sorted data with the model quantiles; a straight line of slope 1 means the model matches the data, and curvature shows where it fails. A pull is the residual divided by its uncertainty, $(x_{\text{meas}} - x_{\text{true}})/\sigma$. If the errors are right, pulls are standard normal, with mean 0 and standard deviation 1. A pull width of 1.5 means the uncertainties are too small by about that factor.
:::

**Two million events reject your model at $p = 0.001$, but the residuals look within 0.5 percent of the model. What do you do?**

::: details Answer
Separate statistical significance from practical importance. With two million events, a 0.5 percent misfit can be significant, so the test is telling you that the model is not exactly right, not that it is useless. Report the size and shape of the misfit, check whether it matters for the decision, look for structure in the residuals, and compare with a more flexible model using AIC or BIC. Then say it plainly: the model is measurably imperfect, by this much, here, and it does or does not change the decision.
:::

## Machine learning

**Why keep a separate test set?**

::: details Answer
A test set gives an unbiased estimate of generalisation only if it was never used to choose the model or its hyperparameters. Every time you look at it to make a decision, it becomes part of the validation process. Keep it untouched until the end, or use nested cross-validation.
:::

**What is the bias-variance trade-off?**

::: details Answer
The expected squared error of a prediction splits into bias squared, variance and irreducible noise. Simple models have high bias and low variance, so they miss structure. Flexible models have low bias and high variance, so they chase noise. Model selection is choosing the complexity where the sum is smallest on data the model has not seen.
:::

**What does $k$-fold cross-validation estimate, and why is it wrong for time series?**

::: details Answer
It estimates the average out-of-sample error over $k$ train-validation splits, which you use to choose hyperparameters or compare models. For time series, random folds train on the future to predict the past, which leaks information. Use rolling-origin or expanding-window validation, where every test point comes after its training data.
:::

**What does L1 regularisation do differently from L2?**

::: details Answer
Both shrink the coefficients. L2 adds $\lambda\|\beta\|^2$ and shrinks all coefficients smoothly toward zero; it is ridge regression, and it works well with correlated predictors. L1 adds $\lambda\|\beta\|_1$; its corner at zero often sets some coefficients exactly to zero, which is why the lasso selects features. With strongly correlated predictors, the lasso picks one of them more or less arbitrarily.
:::

**What does logistic regression output, and why use log-loss to fit it?**

::: details Answer
It outputs a probability $\sigma(\beta^T x)$, with $\sigma(z) = 1/(1 + e^{-z})$, so the model is linear in the log-odds. Fitting by maximum likelihood is the same as minimising the cross-entropy, also called log-loss. Log-loss punishes confident wrong predictions heavily, and it is a proper scoring rule: its minimum is at the true probabilities.
:::

**A fraud model has 99.5 percent accuracy. Is it good?**

::: details Answer
Not necessarily. If only 0.5 percent of transactions are fraud, a model that never flags anything has the same accuracy. Report precision $TP/(TP+FP)$, recall $TP/(TP+FN)$, and the cost at the threshold you would use. Then ask how many alerts a day the team can review, because that sets the precision you can afford.
:::

**What do precision and recall measure, and how do you pick a threshold?**

::: details Answer
Precision is the fraction of flagged cases that are real; recall is the fraction of real cases that you flag. Moving the threshold trades one against the other. Pick the threshold from costs: the cost of a missed case against the cost of a false alarm, subject to a review capacity. Show the precision-recall curve so the reader sees the whole trade-off.
:::

**What does ROC AUC mean, and when does it mislead?**

::: details Answer
ROC AUC is the probability that a random positive gets a higher score than a random negative. It is independent of the threshold and of prevalence, which is its strength. It misleads for rare events: with millions of negatives, a model can have a high AUC while its precision at any useful threshold is poor. Use the precision-recall curve in that case.
:::

**What is data leakage, and can you give an example?**

::: details Answer
Leakage is information about the target that would not be available at prediction time. A classic example: a churn model with a feature "number of support tickets in the next 30 days", or a fraud model with a feature that is updated after the investigation. Validation scores look excellent and production performance collapses. Check the timestamp of every feature, and fit scalers and imputers inside each training fold.
:::

**How does a random forest differ from gradient boosting?**

::: details Answer
A random forest averages many deep trees, each trained on a bootstrap sample with random feature subsets, which mainly reduces variance. Gradient boosting builds shallow trees one after another, each fitted to the negative gradient of the loss, which mainly reduces bias. Boosting usually gives the better score with careful tuning, and the forest is harder to overfit with default settings.
:::

**What is calibration, and why is accuracy not enough?**

::: details Answer
A classifier is calibrated if events it gives probability 0.2 happen about 20 percent of the time. A model can rank well (high AUC) and still be badly calibrated, which matters when the probability is used to set prices or to compare with a threshold. Check a reliability diagram and recalibrate with Platt scaling or isotonic regression on held-out data.
:::

**What is concept drift, and how do you detect it?**

::: details Answer
Concept drift is a change in the relationship between features and target, for example after a new product or a change in customer behaviour. Input drift is a change in the feature distributions, which you can monitor without labels. Real labels are delayed, so monitor the inputs continuously and the performance on recently labelled cases each month. Retrain when the performance drops below a threshold you agreed in advance.
:::

**When does feature scaling matter?**

::: details Answer
It matters for methods that use distances or gradients: k-nearest neighbours, support vector machines, regularised linear models and neural networks. Tree-based models split on thresholds and do not care about monotone rescaling. Fit the scaler on the training data only, as with any other preprocessing step.
:::

## Case studies

Case questions are open-ended. The interviewer wants to see how you structure a vague problem, what you ask first, and whether you end with a decision. Use the same three questions for each case: what you ask first, how you structure the answer, and what you recommend. Keep the numbers the interviewer gives you and invent none; if you need a number, say which data would give it.

### Case 1: the default rate rose 20 percent

The monthly default rate on consumer loans went up by 20 percent compared with last quarter. The head of risk asks what is happening and what to do.

**What do you ask before you start?**

::: details Answer
Definition of default (30, 60 or 90 days past due, and whether restructured loans count). Which product, region and channel. Whether the rise is in the cohorts that were originated recently or in the whole book. When the change started and whether a policy, a score cut-off or a marketing campaign changed around then. Whether the data pipeline or the reporting calendar changed, since a late write-off batch can look like a rise.
:::

**How do you structure the answer?**

::: details Answer
1. Confirm the measurement: the same definition, the same window, and the same population in both periods.
2. Decompose: is it a change in mix (more risky customers) or a change in risk within each segment? Compare the default rate by vintage, segment and channel.
3. Generate hypotheses and check each against data: macro shock, a looser cut-off, a new channel, fraud, a data change, or seasonality. Note which data would separate them.
4. Estimate the impact in expected loss, not only in default count.
5. Propose the action that is reversible first.
:::

**What is your closing recommendation?**

::: details Answer
"Example wording, with hypothetical findings: "The rise is concentrated in the 2025 vintages from the new online channel, and most of it is a mix effect from a looser cut-off introduced in March. I recommend restoring the previous cut-off for that channel now, keeping the other segments unchanged, and reviewing the vintage curves again in three months. I would not change the whole portfolio until the segment result is confirmed in a second data cut." Replace the specifics with what the data show, and say what would change your mind.
:::

### Case 2: 200 fraud alerts a day

The fraud team gets about 200 alerts a day from a rule engine, and analysts can review only some of them. The head of operations asks which alerts to review.

**What do you ask before you start?**

::: details Answer
How many alerts an analyst can review per day, and how long each review takes. What a confirmed fraud loss costs on average, and what a customer experiences when a good transaction is blocked. What the current precision is, meaning how many alerts are confirmed fraud. How long it takes to get labels, since confirmation can take weeks. Whether there are existing scores or only rules.
:::

**How do you structure the answer?**

::: details Answer
1. Set the objective as expected loss avoided per review hour, not "catch more fraud".
2. Estimate for each alert the probability of fraud and the amount at risk, from historical confirmed cases.
3. Rank alerts by expected loss and choose the cut-off that matches review capacity.
4. Measure precision and capacity each week, because the alert mix changes.
5. Only then consider a model, if labels are enough, and compare it with the rules on the same time window.
:::

**What is your closing recommendation?**

::: details Answer
"Rank the alerts by expected loss, using the amount and the historical fraud rate for each rule, and send the top of the ranking to analysts up to their daily capacity. Start with the rule engine's own score so the change is small. Track precision and the loss avoided each week. When we have three months of confirmed labels, test a simple model against the ranking on the most recent month before replacing anything." Make the tone conditional on the data you actually have.
:::

### Case 3: the forecast missed a heat wave

A demand forecast for electricity missed a three-day heat wave by 15 percent. The operations director asks why and how to prevent it.

**What do you ask before you start?**

::: details Answer
What the forecast predicts, at what resolution and for what horizon. Whether the weather forecast was an input, and whether the model saw the forecast or only past weather. How the error was measured and whether the miss was in peak hours, in one region or in all of them. Whether the temperatures during the heat wave were inside the range seen in the training data. Whether an override was applied by a planner.
:::

**How do you structure the answer?**

::: details Answer
1. Check the inputs first: was the temperature forecast available and current when the prediction was made?
2. Check the model: a tree-based model cannot extrapolate beyond the largest temperature in its training data, so it will underpredict extreme days.
3. Check the evaluation: error by temperature bin, not only the average error, which hides the tail.
4. Check the process: was there a manual override that moved the forecast in the wrong direction?
5. Propose a fix that works for the next extreme event, not only the last one.
:::

**What is your closing recommendation?**

::: details Answer
"The model used past temperatures only and cannot represent temperatures above the training range, so the miss is structural. I recommend adding the weather forecast as an input, evaluating the error separately on the hottest 5 percent of days, and reporting a prediction interval so planners see the risk. Until the new version is validated on past extreme days, planners should apply a documented adjustment for forecast temperatures above the historical range." Use the actual temperature figures and error from the case data.
:::

### Case 4: an A/B test with a sample ratio mismatch

An A/B test on a checkout page was planned as a 50/50 split. The dashboard shows 52,410 users in control and 48,190 in treatment. The product manager asks for the result this afternoon.

**What do you ask before you start?**

::: details Answer
How users are assigned: by user, by session or by device, and at what point in the funnel. Whether assignment happens before or after eligibility filters such as "reached the payment page". Whether logging or bot filtering differs between the arms. Whether the test was changed while it was running. What the planned split was and whether the traffic allocation settings were correct.
:::

**How do you structure the answer?**

::: details Answer
1. Run a sample ratio mismatch check: a chi-square goodness-of-fit test of the observed counts against the planned 50/50 split. With these counts the test rejects strongly, so the mismatch is not chance.
2. Find the cause before reading any effect: assignment after a filter that depends on the treatment, redirects that drop users, bot traffic removed from one arm, or a logging bug.
3. Decide whether any result can be trusted. If the cause affects the treatment arm differently, the comparison is biased, whatever the effect looks like.
4. Plan the fix and a rerun, with the sample size fixed in advance.
:::

**What is your closing recommendation?**

::: details Answer
"I would not report a treatment effect today. The split is off by about 4 percent, and the test rejects the planned allocation, so the randomisation or logging is broken. I recommend stopping the readout, finding the cause with the engineering team, fixing it, and rerunning the test with the same planned sample size. I will report the SRM result alongside any future readout, and I can explain it to the product team in one paragraph." Check the exact numbers yourself before you say them.
:::

### Case 5: the satellite index says the reservoir doubled

A water utility's dashboard shows a satellite water index for a reservoir that doubled in the last month. The planning team asks whether to announce more water available for irrigation.

**What do you ask before you start?**

::: details Answer
Which index and which sensor, and at what resolution. How clouds, shadows and the seasonal baseline are handled. What "doubled" means: the area of water, the level, or the volume. Whether independent sources exist, such as gauge levels, rainfall or another satellite. What decision depends on it, and how wrong the team can afford to be. When the reading was taken relative to a storm.
:::

**How do you structure the answer?**

::: details Answer
1. Check the measurement: cloud masking, the threshold used to separate water from land, and whether a storm or a shadow changed the classified area.
2. Compare with independent data: gauge levels and rainfall over the same period, and another sensor if available.
3. Convert area to volume only with a valid bathymetry or stage-area curve, and report the uncertainty of that conversion.
4. Separate the physical change from the measurement change.
5. Recommend what can be announced now and what needs more evidence.
:::

**What is your closing recommendation?**

::: details Answer
"The index doubled after a storm, and the scene has cloud and shadow near the shoreline, so the reading may overstate the water area. I recommend not announcing extra irrigation water yet. We check the gauge level and the rainfall for the same dates, and we compare with a second sensor's classification. If the level confirms a real rise, we report the volume with its uncertainty, not the index alone." Adjust the specifics to what the data show.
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

Use this script with a partner or with yourself, recording the session. Each block has a time limit. The partner reads the lines in bold and scores you with the score sheet.

1. **Introduction (5 minutes).** "Tell me about yourself and why you want this role." Answer with the three-minute project structure, then the reason for the role.
2. **SQL (10 minutes).** "Here are two tables, orders and customers. Return the customers who ordered in the last 30 days but spent less than 100." Write the query aloud, then run it on five rows.
3. **Python (15 minutes).** "Here is a DataFrame with duplicate customer records. Keep the most recent one per customer and report how many were removed." Write it, then check the count with an assertion.
4. **Statistics (15 minutes).** "A colleague fitted a Gaussian to our measurements and the KS test says it is fine. What would you check before you agree?" Answer in two minutes, then take follow-up questions on the bootstrap and the degrees of freedom.
5. **Case (15 minutes).** "Our conversion rate dropped 8 percent last week. What do you do?" Ask at least three clarifying questions before you give a structure.
6. **Your questions (5 minutes).** Ask two questions about the team's data, the tools they use and how they measure success.

After the session, score each area on the sheet below and write down the one answer you would change.

**Explain a p-value to a product manager in two sentences.**

::: details Answer
A p-value is the probability of data at least as extreme as yours, if the assumed model were true. It is not the probability that the model is true, so it cannot by itself say whether a decision is right.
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

Estas son las cinco preguntas que más probablemente harán en español en empresas mexicanas. Las respuestas son modelos para adaptar con tus datos reales.

**¿Cómo calcularías la pérdida esperada de un crédito?**

::: details Answer
La pérdida esperada es $EL = PD \times LGD \times EAD$. La PD es la probabilidad de incumplimiento en el horizonte, por ejemplo 12 meses; la LGD es la fracción del saldo que se pierde si hay incumplimiento; y la EAD es la exposición en el momento del incumplimiento, que para líneas no dispuestas se estima con un factor de conversión. Ejemplo: PD de 2 %, LGD de 45 % y EAD de 10,000 MXN dan $EL = 0.02 \times 0.45 \times 10000 = 90$ MXN. En una cartera se calcula por préstamo y después se suma.
:::

**¿Qué es una cosecha y para qué sirve?**

::: details Answer
Una cosecha (en inglés, cohort o vintage) es el grupo de créditos otorgados en el mismo periodo, por ejemplo el mismo mes. Se sigue su morosidad mes a mes desde el otorgamiento, lo que da la curva de maduración. Sirve para comparar cosechas nuevas con anteriores a la misma edad, porque una morosidad total baja puede ocultar que las cosechas recientes empeoran y todavía no han madurado.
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
