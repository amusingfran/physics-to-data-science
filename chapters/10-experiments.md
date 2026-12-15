---
id: "10"
title: "Experiments: did the e-mail work?"
part: industry
weeks: "9"
hours: 22
data: [hillstrom]
summary: Check that a randomised e-mail test was healthy, measure its effect with honest uncertainty, and turn it into a decision in money.
---

## The problem

A clothing retailer has room for one campaign. Should it send an e-mail about men's merchandise, one about women's merchandise, or neither? Some customers would buy anyway. To estimate the sales the campaign adds, the retailer assigns customers at random to one of three **arms**, or experimental groups. The **control** arm receives no e-mail. The other arms each receive one campaign.

By the end you can

- check the recorded assignment before using the outcomes,
- estimate incremental visits, purchases and spend with uncertainty,
- plan sample size, comparisons and when to stop,
- assess whether the evidence supports targeting a subgroup,
- turn the estimates into a profit recommendation that states its assumptions.

Recall [bootstrap and simulated tails](02-probability-by-simulation.html), [test size and power](04-goodness-of-fit-1.html), [permutation tests and multiple comparisons](05-goodness-of-fit-2.html), and [odds](07-magic-signal-background.html).

## The data

Each row is a customer who had bought in the preceding twelve months. Kevin Hillstrom published the data as a public challenge in 2008. The retailer is unnamed. The file provides sales amounts and leaves product margins and mailing costs unknown.

| When recorded | Fields |
|---|---|
| Before assignment | `recency` is months since last purchase. `history` is last year's spend in dollars, and `history_segment` groups that spend into ranges. |
| Before assignment | `mens` and `womens` flag prior purchases in those merchandise categories. `zip_code` is the area type, `newbie` flags new customers, and `channel` records the customer's prior channel. |
| At assignment | `segment` is the assigned arm. |
| In the following two weeks | `visit` records whether the customer visited the site. `conversion` records whether they bought. `spend` records dollars spent. |

Load the table and look at a few customer records. As in [Chapter 1](01-python-for-julia-users.html), `.shape` gives rows then columns and `.T` turns the preview sideways.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from scipy import stats

h = load("hillstrom")
arms = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
print(h.shape, "missing values:", int(h.isna().sum().sum()))
print(h.head(3).T.to_string())
```

The file has 64,000 customers and no missing values. Keep the source label “Surburban” when grouping. It identifies the suburban category.

Next, group by `segment` and average each outcome within its arm. The mean of a zero-or-one column is the share of customers with a one. Keep every customer in the spend mean, then inspect buyers separately to understand the shape of spend.

```python
tab = h.groupby("segment")[["visit", "conversion", "spend"]].agg(["mean"]).loc[arms]
tab.columns = ["visit rate", "conversion rate", "spend per customer"]
tab.insert(0, "customers", h.segment.value_counts().loc[arms])
print(tab.round(4).to_string())
buyers = h[h.spend > 0]
print("share of customers with spend > 0:", round((h.spend > 0).mean(), 4))
print("spend among buyers: median", buyers.spend.median(), " mean", round(buyers.spend.mean(), 1), " max", buyers.spend.max())
print("buyers with conversion == 0:", int(((h.spend > 0) & (h.conversion == 0)).sum()), "; conversion without spend:", int(((h.spend == 0) & (h.conversion == 1)).sum()))
```

Only 0.9% of customers spent anything. The buyer summary shows how far the upper end stretches. In this file every conversion has positive spend, and every positive spend comes with a conversion.

**Quick check.** Why keep the zeros in spend per customer?

::: details Answer
You pay to mail customers whether they buy or not. Averaging only over buyers answers how much a buyer spent and omits the campaign's effect on how often customers bought.
:::

## Check the experiment before reading the effects

### Are the arms the expected size?

Suppose a campaign planned an even split but recorded 60 customers in one arm and 40 in the other. A split of 50 each is the centre of the range you expect from random assignment. The gaps are equal and opposite. By squaring them, you let both contribute to a single score.

With observed counts $O_j$ and expected counts $E_j$ in arm $j$, Pearson's count statistic from [Chapter 4](04-goodness-of-fit-1.html) is

$$\chi^2=\sum_j\frac{(O_j-E_j)^2}{E_j}
=\frac{(60-50)^2}{50}+\frac{(40-50)^2}{50}=4.$$

Compute each expected count by multiplying the total by the planned share. With $k$ arms and a fixed total, there are $k-1$ degrees of freedom: once you know the other counts, the last is fixed. A **sample ratio mismatch** is a discrepancy large enough to flag at a chosen threshold. Here the null says the recorded counts follow the planned shares. The p-value is the upper-tail probability of the score under that null.

The retailer planned one third per arm. Put the counts in campaign order with `.loc[arms]`, then call `stats.chisquare`, which uses equal expected shares when you omit the expected counts.

```python
counts = h.segment.value_counts().loc[arms].to_numpy()
c2, p_srm = stats.chisquare(counts)
print("arm sizes", counts, " chi2 = %.3f  p = %.3f" % (c2, p_srm))
```

The count statistic is 0.203 and the p-value is 0.904. This split gives no count-based reason to pause. Errors that preserve the arm sizes can still pass this check.

How often would the check raise a false alarm? Simulate healthy experiments with the same total. A multinomial draw allocates that total across the arms using the specified probabilities. In `sim_counts` each row is a simulated experiment, so `sum(axis=1)` adds the contributions across arms.

```python
rng = np.random.default_rng(10)
sim_counts = rng.multinomial(counts.sum(), [1/3]*3, size=20000)
exp = counts.sum() / 3
sim_p = stats.chi2.sf(((sim_counts - exp)**2 / exp).sum(axis=1), 2)
print("simulated p-values below 0.05: %.4f   KS distance to uniform: %.4f" % ((sim_p < .05).mean(), stats.kstest(sim_p, "uniform").statistic))
```

With a threshold of 0.05, the simulation flags 5.10% of healthy splits. This agreement is **calibration** of the test. The KS distance, the largest gap between the cumulative p-value distribution and the uniform reference, is 0.0086.

Now ask about **power**, the chance of flagging a specified problem. Model a logging bug that drops 2% of one arm. In the simulation, hold the recorded total fixed and divide the surviving arm weights by their sum to get probabilities.

```python
# power of the check: one arm loses 2% of its customers (a logging bug)
bad = rng.multinomial(counts.sum(), np.array([1, 1, .98]) / 2.98, size=5000)
bad_p = stats.chi2.sf(((bad - exp)**2 / exp).sum(axis=1), 2)
print("chance that the check catches a 2%% loss in one arm: %.2f" % (bad_p < .05).mean())
```

The check flags 57% of the simulated bugs. Investigate assignment, delivery and logging if the counts raise a flag. A quiet check can miss a bug of this size.

### Did the arms start with similar customers?

A **covariate** here is a customer characteristic measured before assignment. Random assignment makes each characteristic comparable across arms on average. For any one experiment, you still expect some differences. For example, if the two arms have ten customers each and six customers in total are new, you expect three new customers per arm. A split of four and two can happen by chance.

Make a table for each characteristic, with a row per category and a column per arm. Under independence, the expected count for a cell is the row total times the column total divided by the grand total. The first part of the code uses `pd.factorize` to give each distinct value a category number. The function compares the observed and expected counts using the count statistic above.

```python
seg = pd.Categorical(h.segment, categories=arms).codes
covs = {"recency": h.recency, "history band": h.history_segment, "men's merchandise": h.mens,
        "women's merchandise": h.womens, "zip code": h.zip_code, "newbie": h.newbie, "channel": h.channel}
codes = {k: pd.factorize(v)[0] for k, v in covs.items()}

def balance_p(code, seg):
    t = np.bincount(code * 3 + seg).reshape(-1, 3).astype(float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return stats.chi2.sf(((t - e)**2 / e).sum(), (t.shape[0] - 1) * 2)

obs = pd.Series({k: balance_p(c, seg) for k, c in codes.items()})
print(obs.round(3).to_string())
```

Look at the size of differences in the underlying shares when you investigate a small p-value. Here the lowest p-value is 0.358, for prior spend band.

Now take the smallest p-value across the checks in each simulated repeat. Read this calculation as an illustration of what happens when you search several columns. The code draws a fresh label shuffle for each covariate inside a repeat.

```python
perm_min = np.array([min(balance_p(c, rng.permutation(seg)) for c in codes.values()) for _ in range(2000)])
print("smallest of the 7 p-values: observed %.3f; fraction smaller under independent shuffles = %.3f" % (obs.min(), (perm_min <= obs.min()).mean()))
print("share of independent-shuffle repeats with at least one p < 0.05 among the 7: %.3f" % (perm_min < .05).mean())
```

About 31% of these repeats show a p-value below 0.05. A joint shuffle would reuse one assignment across all columns in each repeat. That would preserve dependence among their test statistics and would be the right simulation for calibrating a joint balance alarm.

Use the plots to compare p-values from one planned check with the minimum from a search.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
ax[0].hist(sim_p, bins=20, range=(0, 1), color=C.blue, edgecolor="white")
ax[0].axhline(len(sim_p) / 20, color=C.orange, lw=1.5)
ax[0].set(xlabel="p-value of the arm-size check", ylabel="simulated experiments (of 20 000)", title="A healthy split gives uniform p-values")
ax[1].hist(perm_min, bins=30, range=(0, .6), color=C.blue, edgecolor="white")
ax[1].axvline(obs.min(), color=C.orange, lw=2, label="our experiment: %.3f" % obs.min())
ax[1].axvline(.05, color=C.muted, lw=1.2, ls="--", label="0.05")
ax[1].set(xlabel="smallest of 7 balance p-values", ylabel="shuffled experiments (of 2000)", title="Seven checks: one small p is normal")
ax[1].legend()
plt.show()
```

The left histogram is close to flat. In the right histogram, many minima fall to the left of the dashed line. One small balance p-value calls for context, including which characteristic moved and by how much.

**Quick check.** Would a large assignment p-value rescue a test in which the control arm got the campaign by mistake?

::: details Answer
No. The count check sees how many records have each label. You need delivery records to catch that error.
:::

## Estimate what the campaign added

### From customer records to an effect

Suppose three mailed customers spend \$0, \$0 and \$12, and three controls spend \$0, \$3 and \$0. The arm means are \$4 and \$1, so the estimated gain is \$3 per customer. It is a gain relative to what controls did during the same period.

For a mailed arm and the control, write the estimate as $\hat d=\bar y_1-\bar y_0$, where $\bar y_1$ and $\bar y_0$ are the corresponding means. Random assignment makes this difference unbiased for the average effect of assignment on the customers in the test, assuming each customer's outcome depends only on their own assignment. For a rate, multiply the difference by 100 to express it in **percentage points**. A move from 5% to 6% adds one point and is a 20% relative gain, because $1/5=0.20$.

How much would that estimate move if you repeated the assignment? The **standard error** (SE) measures the spread of the estimator across repeats. The calculation treats each arm as contributing its own sampling variance:

$$\mathrm{SE}=\sqrt{s_1^2/n_1+s_0^2/n_0},\qquad
\text{interval}=\hat d\ \pm\ 1.96\,\mathrm{SE}.$$

Here $s_j^2$ is the sample variance and $n_j$ is the number of customers in arm $j$. In the hand example the variances are 48 and 3, so the SE is $\sqrt{48/3+3/3}=\sqrt{17}$ dollars. It is large relative to the estimate. The example illustrates the calculation. Three sparse observations per arm give little reason to trust the normal approximation.

The interval uses the middle 95% of a standard normal distribution to set its width. **Coverage** is the share of repeated intervals that contain the true effect. In `effect`, `ddof=1` divides each sum of squared deviations by the arm size minus one to estimate its variance. The last value returned is the SE. The p-value compares $|\hat d/\mathrm{SE}|$ with the normal reference and counts both tails.

```python
def effect(y1, y0):
    """Difference of means, 95% interval and p-value (normal approximation, unpooled variance)."""
    d = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return d, d - 1.96 * se, d + 1.96 * se, 2 * stats.norm.sf(abs(d / se)), se
```

Now apply that function to each e-mail against the same control. The dictionary `y` holds one table per arm. Each row of the output describes one **contrast**, a comparison of two arm means.

```python
y = {a: h[h.segment == a] for a in arms}
rows = []
for out in ["visit", "conversion", "spend"]:
    for a in arms[1:]:
        d, lo, hi, p, _ = effect(y[a][out], y["No E-Mail"][out])
        rows.append((out, a.split()[0], y["No E-Mail"][out].mean(), d, lo, hi, p))
res = pd.DataFrame(rows, columns=["outcome", "e-mail", "control mean", "difference", "low", "high", "p"])
print(res.round(4).to_string(index=False))
```

| Outcome | Control mean | Men's gain (95% interval) | Women's gain (95% interval) |
|---|---:|---:|---:|
| Visit | 10.62% | 7.66 pp (7.00, 8.32) | 4.52 pp (3.89, 5.16) |
| Conversion | 0.57% | 0.68 pp (0.50, 0.86) | 0.31 pp (0.15, 0.47) |
| Spend per customer | \$0.6528 | \$0.7698 (\$0.4851, \$1.0545) | \$0.4244 (\$0.1690, \$0.6799) |

Both e-mails have positive estimates on all three outcomes. Each interval describes one contrast at a time. A later section checks the evidence across the full set. In the output, a printed p-value of zero means the display rounded it down.

If you can send only one campaign, compare the two directly on spend. Also calculate the planning sample size for a future trial at the observed difference, using the spread in each campaign arm. We will unpack the sample-size calculation in the next section.

```python
d, lo, hi, p, _ = effect(y["Mens E-Mail"].spend, y["Womens E-Mail"].spend)
print("Mens minus Womens, spend: %.3f  [%.3f, %.3f]  p = %.3f" % (d, lo, hi, p))
sd_m, sd_w = y["Mens E-Mail"].spend.std(), y["Womens E-Mail"].spend.std()
n_mw = (stats.norm.ppf(.975) + stats.norm.ppf(.8))**2 * (sd_m**2 + sd_w**2) / d**2
print("Bonferroni p over 3 contrasts: %.3f;  customers per arm to detect the observed men-women spend difference with 80%% power: %d" % (min(1, 3 * p), n_mw))
```

The direct spend difference is \$0.345 per customer with a 95% interval of \$0.033 to \$0.658. A two-sided test of this contrast gives $p=0.030$.

If this contrast belongs to a family of three spend comparisons, Bonferroni multiplies its p-value by three, capping the result at one. The adjusted value is 0.091. The planning calculation prints 35,767 customers per arm at 80% target power. It assumes the observed difference and variances carry over. An unusually large observed difference can make that plan too small.

### Do the intervals cope with rare purchases?

Spend has a spike at zero and a long right tail. The **central limit theorem** says that under suitable conditions, including finite variance, the sampling distribution of the mean tends toward normality as the sample grows. It leaves the individual spends skewed. Check how much the interval depends on the normal approximation by estimating sampling variation a different way.

Recall the [bootstrap](02-probability-by-simulation.html). Resample customers with replacement within each arm, then subtract the resampled means. For example, from `[0, 0, 12]` you could draw `[0, 0, 0]`, so the next replicate can have a different mean. The bootstrap interval takes the 2.5th and 97.5th percentiles of the replicate differences.

```python
def boot_diff(a, b, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for s in range(0, n_boot, 250):
        count = min(250, n_boot - s)
        ia = rng.integers(0, len(a), (count, len(a)))
        ib = rng.integers(0, len(b), (count, len(b)))
        out[s:s + 250] = a[ia].mean(1) - b[ib].mean(1)
    return out
```

`boot_diff` returns one difference for each replicate. The function is ready to use once the arm arrays are available.

::: details Going deeper
Each row of `ia` or `ib` is a list of customer indices. Applying that array gathers a batch of resamples at once. `mean(1)` averages within each resample. The final batch can be shorter. The implementation uses batches of up to 250, and the chapter's two choices for `n_boot` are both multiples of that size.
:::

A [permutation test](05-goodness-of-fit-2.html) asks a different question. Under a null of no assignment effect on any customer's spend, shuffle assignments while keeping the arm sizes fixed. Then count differences at least as large in magnitude as the observed one. The two-sided comparison uses absolute values. Adding one to the count and denominator includes the observed assignment in the reference calculation.

```python
def perm_p(a, b, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    pooled, n = np.concatenate([a, b]), len(a)
    obs = a.mean() - b.mean()
    cnt = 0
    for _ in range(n_perm):
        q = rng.permutation(pooled)
        cnt += abs(q[:n].mean() - q[n:].mean()) >= abs(obs)
    return (cnt + 1) / (n_perm + 1)
```

With 5,000 random shuffles the smallest p-value this calculation can report is $1/(5000+1)$, about 0.0002. This is a limit of the simulation's resolution.

Run both checks for the men's campaign against control. Read the interval endpoints side by side and then read the permutation p-value.

```python
a, b = y["Mens E-Mail"].spend.to_numpy(), y["No E-Mail"].spend.to_numpy()
bd = boot_diff(a, b)
print("Mens vs control, spend per customer: difference %.3f" % (a.mean() - b.mean()))
print("  normal interval    [%.3f, %.3f]" % effect(y["Mens E-Mail"].spend, y["No E-Mail"].spend)[1:3])
print("  bootstrap interval [%.3f, %.3f]" % tuple(np.percentile(bd, [2.5, 97.5])))
print("  permutation p = %.4f   Welch p = %.4f" % (perm_p(a, b), effect(y["Mens E-Mail"].spend, y["No E-Mail"].spend)[3]))
```

| Method | Result for extra spend per customer |
|---|---|
| Normal interval | \$0.485 to \$1.055 |
| Bootstrap interval | \$0.492 to \$1.043 |
| Permutation test | $p=0.0002$ |

The intervals agree closely at this sample size. The code labels its other p-value “Welch p”. Here it uses the unpooled standard error associated with Welch's test, with a normal reference in place of a $t$ reference.

Would the agreement survive a much smaller trial? Simulate 300 customers per arm with known buying probabilities. A simulated buyer draws an amount from the observed positive spends. Everyone else gets zero. The true difference is the gap in buying probabilities times the mean positive amount.

```python
# Does the normal interval deserve trust when spend is mostly zeros? Simulate a world where the truth is known.
pos = buyers.spend.to_numpy()
p0, p1, n_arm = 0.0057, 0.0125, 300
truth = (p1 - p0) * pos.mean()
rng = np.random.default_rng(11)
cover_n = cover_b = 0
n_rep = 400
for r in range(n_rep):
    x0 = np.where(rng.random(n_arm) < p0, rng.choice(pos, n_arm), 0.0)
    x1 = np.where(rng.random(n_arm) < p1, rng.choice(pos, n_arm), 0.0)
    with np.errstate(all="ignore"):                      # both arms can have zero variance, so suppress warnings from dividing by zero
        d, lo, hi, _, _ = effect(pd.Series(x1), pd.Series(x0))
    cover_n += lo <= truth <= hi
    bb = boot_diff(x1, x0, n_boot=500, seed=r)
    cover_b += np.percentile(bb, 2.5) <= truth <= np.percentile(bb, 97.5)
print("true difference %.3f; %d customers per arm; nominal coverage 95%%" % (truth, n_arm))
print("coverage of the normal interval: %.3f   of the bootstrap interval: %.3f" % (cover_n / n_rep, cover_b / n_rep))
```

| Simulation setting or result | Value |
|---|---:|
| Buying probabilities, control and treatment | 0.57%, 1.25% |
| True extra spend per customer | \$0.791 |
| Target coverage | 95% |
| Normal interval coverage | 90.5% |
| Bootstrap interval coverage | 86.5% |

There are only a few buyers per arm in a typical repeat. If a resample contains few buyers, it can only repeat the positive amounts it already saw. Both interval procedures fall short here. For a sparse spend outcome, plan for enough buyers across arms.

Plot the six contrasts. Each panel keeps its own units. A point shows the estimated effect and its bar shows the single-contrast interval.

```python hide
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
for k, (out, lab, f) in enumerate([("visit", "Visit rate, difference (percentage points)", 100),
                                   ("conversion", "Conversion rate, difference (percentage points)", 100),
                                   ("spend", "Spend per customer, difference (USD)", 1)]):
    for j, a_ in enumerate(["Mens", "Womens"]):
        r = res[(res.outcome == out) & (res["e-mail"] == a_)].iloc[0]
        col = [C.blue, C.orange][j]
        ax[k].errorbar(r["difference"] * f, 1 - j * .4, xerr=[[(r["difference"] - r["low"]) * f], [(r["high"] - r["difference"]) * f]],
                       fmt="o", color=col, capsize=4, label=a_ + " e-mail")
    ax[k].axvline(0, color=C.muted, lw=1)
    ax[k].set(xlabel=lab, yticks=[], ylim=(.4, 1.4), xlim=(-0.05 * ax[k].get_xlim()[1], None))
    ax[k].set_title(out.capitalize())
ax[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Both e-mails beat no e-mail; the men's point estimate is higher on all three (95% intervals)", x=0.01, ha="left", fontsize=11, fontweight="bold")
plt.show()
```

Compare each bar with the zero line. To answer whether one campaign beats the other, return to the direct contrast and its uncertainty.

**Quick check.** Which method above generates data in which the assignment has no effect?

::: details Answer
The permutation test. The bootstrap keeps each observation in its original arm and measures how the estimated contrast varies when you resample within those arms.
:::

## Plan the sample, the stopping rule and the comparisons

### How much change could you detect?

Decide what gain would justify changing the campaign, then ask whether your trial is large enough to detect it. The **minimum detectable effect** (MDE) is the true effect size that gives your target power for a planned test. Smaller effects can still be detected, but less often.

Suppose the purchase rate is 10% and you care about a 20% relative lift. That is a move to 12%, or two percentage points. Plug the absolute difference, 0.02, into the planning calculation. Under a fixed variance assumption, doubling precision by halving the MDE takes four times as many customers per arm.

For a difference of proportions, an approximate MDE is

$$\delta=(z_{1-\alpha/2}+z_{1-\beta})\sqrt{\frac{2p_0(1-p_0)}{n}}.$$

Here $p_0$ is the control rate, $n$ is the number of customers per arm, and $\alpha$ is the target false positive probability for one two-sided test. The target power is $1-\beta$. The standard normal quantile $z_q$ has probability $q$ to its left. The two quantiles describe how far the shifted distribution must move past the testing threshold to reach the target power. The square root is the approximate SE when both arms have variance $p_0(1-p_0)$. For spend, substitute the control spend variance for that binary variance.

Compute the approximate MDE using the Hillstrom control rate and control spend spread. `stats.norm.ppf` returns the quantile for a given cumulative probability.

```python
za, zb = stats.norm.ppf(.975), stats.norm.ppf(.8)
p0 = y["No E-Mail"].conversion.mean(); n = len(y["No E-Mail"])
mde_conv = (za + zb) * np.sqrt(2 * p0 * (1 - p0) / n)
sd_spend = y["No E-Mail"].spend.std()
mde_spend = (za + zb) * np.sqrt(2) * sd_spend / np.sqrt(n)
print("control conversion %.4f, n = %d per arm" % (p0, n))
print("MDE conversion: %.4f absolute = %.0f%% of the base rate" % (mde_conv, 100 * mde_conv / p0))
print("control spend sd %.1f; MDE spend: %.3f USD = %.0f%% of the base mean %.3f" % (sd_spend, mde_spend, 100 * mde_spend / y["No E-Mail"].spend.mean(), y["No E-Mail"].spend.mean()))
```

| Outcome | Control value used | MDE at 21,306 customers per arm |
|---|---|---|
| Conversion | 0.57% buys | 0.0020 absolute, 36% of the base rate |
| Spend | \$11.6 standard deviation, \$0.653 mean | \$0.315 per customer, 48% of the base mean |

The conversion MDE is about 0.20 percentage points. Compare that with the smallest gain worth acting on before deciding how many customers to enrol.

Now simulate arm counts at specified true effects. With `rng.binomial`, each draw counts purchases in one arm at a given probability. The printed power is the share of tests that clear the two-sided cutoff.

```python
rng = np.random.default_rng(12)
sims = 20000
def power_sim(delta):
    x0 = rng.binomial(n, p0, sims) / n; x1 = rng.binomial(n, p0 + delta, sims) / n
    z = (x1 - x0) / np.sqrt(x0 * (1 - x0) / n + x1 * (1 - x1) / n)
    return (z > za).mean() + (z < -za).mean()

# the closed form uses the control variance for both arms; the treated arm is noisier, so solve with both variances
from scipy.optimize import brentq
se_both = lambda d: np.sqrt(p0 * (1 - p0) / n + (p0 + d) * (1 - p0 - d) / n)
mde_exact = brentq(lambda d: d / se_both(d) - (za + zb), 1e-5, .02)
print("simulated power: closed-form MDE %.4f -> %.3f;  MDE with both variances %.4f -> %.3f;  half of it -> %.3f" % (
      mde_conv, power_sim(mde_conv), mde_exact, power_sim(mde_exact), power_sim(mde_exact / 2)))
```

| Planning effect on conversion | Absolute difference | Simulated power |
|---|---:|---:|
| Same variance in both arms | 0.0020 | 0.744 |
| Each arm gets its own variance | 0.0022 | 0.803 |
| Half the second difference | 0.0022 divided by 2 | 0.311 |

At this low base rate, the variance rises in the treated arm as the purchase rate rises. Using the same variance in both arms understates the effect needed for 80% power.

::: details Going deeper
`se_both(d)` recomputes the planning SE from the control rate $p_0$ and the treated rate $p_0+d$. `brentq` is a root finder. It finds the value of $d$ within the given interval where $d/\mathrm{SE}$ equals the sum of the two normal quantiles.
:::

Invert the original planning formula to estimate the sample size for several relative lifts. Convert each lift to an absolute difference before squaring it in the denominator.

```python
for lift in [.5, .2, .1]:
    d = lift * p0
    print("customers per arm to detect a %3.0f%% relative lift in conversion: %9d" % (100 * lift, 2 * (za + zb)**2 * p0 * (1 - p0) / d**2))
```

| Relative conversion lift | Approximate customers per arm |
|---:|---:|
| 50% | 10,902 |
| 20% | 68,143 |
| 10% | 272,574 |

Halving the target gain from 20% to 10% roughly quadruples the sample. These are approximate planning values using control variance in both arms.

### Can you stop as soon as the p-value is small?

**Peeking** means repeatedly checking outcomes and using what you see to decide when to stop. Imagine that the same campaign yields z-statistics of 1.3, 2.1 and 0.8 at successive looks. A **z-statistic** is a difference in units of its estimated SE. The second look crosses the usual cutoff of 1.96, although the last one stays inside it. The rule that stops at the first crossing and the rule that tests once at the end have different false positive probabilities.

Simulate **A/A tests**, trials with the same purchase probability in both arms. Each simulated row tracks one trial across looks. `np.cumsum` builds the running purchase counts across batches. For each trial, take the maximum absolute z across looks, since any crossing would trigger a winner.

```python
def peeking(n_total, p, looks, sims, seed):
    """A/A test (no real difference): share of experiments with |z| > 1.96 at any look, and the max |z| per experiment."""
    rng = np.random.default_rng(seed)
    m = n_total // looks
    a = np.cumsum(rng.binomial(m, p, (sims, looks)), 1); b = np.cumsum(rng.binomial(m, p, (sims, looks)), 1)
    k = m * np.arange(1, looks + 1)
    pool = (a + b) / (2 * k)
    z = ((a - b) / k) / np.sqrt(2 * pool * (1 - pool) / k)
    return z

ks = [1, 2, 3, 5, 10, 20]
fp = {K: (np.abs(peeking(21000, .0057, K, 10000, K)).max(1) > 1.96).mean() for K in ks}
print("false positive rate in A/A tests, by number of looks:", {K: round(float(v), 3) for K, v in fp.items()})
z10 = np.abs(peeking(21000, .0057, 10, 40000, 99)).max(1)
crit = np.quantile(z10, .95)
print("critical |z| that keeps 5%% over 10 looks: %.2f (Bonferroni: %.2f; single look: 1.96)" % (crit, stats.norm.ppf(1 - .05 / 20)))
```

| Scheduled looks | False positive probability with the single-look cutoff |
|---:|---:|
| 1 | 0.049 |
| 2 | 0.083 |
| 3 | 0.108 |
| 5 | 0.141 |
| 10 | 0.193 |
| 20 | 0.240 |

For ten planned looks, the simulated cutoff is 2.55 at an overall 5% false positive probability under this setup. Bonferroni would use 2.81. You can also precommit to a single final test at a fixed sample size.

Plot a few individual trial paths, then compare the false positive rates across schedules.

```python hide
zs = peeking(21000, .0057, 10, 6, 5)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
for r in zs:
    ax[0].plot(np.arange(1, 11), r, lw=1.4, alpha=.9)
ax[0].axhspan(-1.96, 1.96, color=C.grid, alpha=.6, zorder=0)
ax[0].set(xlabel="look (every 2100 customers per arm)", ylabel="z statistic", title="Six A/A tests, no true effect", xticks=range(1, 11))
ax[1].plot(list(fp), list(fp.values()), "o-", color=C.orange)
ax[1].axhline(.05, color=C.muted, ls="--", lw=1.2)
ax[1].set(xlabel="number of looks at the data", ylabel="share of A/A tests declared a winner", title="Each extra look raises the error rate", ylim=(0, .4), xticks=[1, 5, 10, 15, 20])
plt.show()
```

Each path reuses the earlier customers as the trial accumulates data, so consecutive z-statistics are dependent. The right panel measures the error of the whole stopping rule.

**Quick check.** Which statistic would you calibrate to allow stopping early on either a large drop or a large gain?

::: details Answer
Use the maximum absolute z-statistic over the planned looks. It records a crossing in either direction.
:::

### How many chances have you given noise?

Each campaign is compared with the control on three outcomes. A **family** is the set of tests considered together for a decision. If every null in a family is true, what is the chance of rejecting at least one? For two independent tests at 5%, the chance both stay quiet is $0.95\times0.95$. Subtract that from one to get the chance of any false alarm. This is the **family-wise error rate**, which in general counts the chance of at least one false rejection among the true nulls.

[Bonferroni](05-goodness-of-fit-2.html) divides the error budget across the tests, so the cutoff is $0.05/6$ for the six comparisons. **Holm** sorts the p-values and compares each with the family budget divided by the number of tests still under consideration. It stops rejecting at the first failed comparison. For sorted p-values 0.01, 0.03 and 0.04, the first clears $0.05/3$. The next fails $0.05/2$, so only the first is rejected.

**Benjamini–Hochberg** (BH) instead controls the expected false share among declared discoveries under suitable dependence conditions. With $m$ tests, find the largest rank $i$ whose sorted p-value is at most $i\alpha/m$, then reject through that rank. In the same example BH at 5% rejects through the last rank, since $0.04\leq0.05$. Use Holm when any false claim is costly. BH suits screening when you can tolerate some false leads and verify candidates later.

Use `multipletests` to compute adjusted p-values. The item at index `[1]` holds those values in the original row order. Compare each with the family threshold of 0.05.

```python
from statsmodels.stats.multitest import multipletests
pv = res.p.to_numpy()
res["Holm"] = multipletests(pv, method="holm")[1]
res["BH"] = multipletests(pv, method="fdr_bh")[1]
print(res[["outcome", "e-mail", "p", "Holm", "BH"]].round(5).to_string(index=False))
```

Women's spend has the largest raw p-value, 0.00113. All six comparisons against the control pass both procedures. The head-to-head campaign comparison belongs to a separately stated set of spend contrasts above.

The outcomes share customers, so independent tests give an imperfect benchmark. Shuffle the labels once per repeat and reuse them for all six tests. The minimum p-value tells you whether the repeat produced any result under the threshold.

```python
# family-wise error of these six tests, estimated by shuffling the arm labels (no effect exists by construction)
Y = {o: h[o].to_numpy(float) for o in ["visit", "conversion", "spend"]}
def zscores(lab):
    zs = []
    n_ = np.bincount(lab, minlength=3)
    for o, v in Y.items():
        s1 = np.bincount(lab, v, 3); s2 = np.bincount(lab, v * v, 3)
        m = s1 / n_; var = (s2 - n_ * m**2) / (n_ - 1)
        for j in (1, 2):
            zs.append((m[j] - m[0]) / np.sqrt(var[j] / n_[j] + var[0] / n_[0]))
    return np.array(zs)
rng = np.random.default_rng(13)
Z = np.array([zscores(rng.permutation(seg)) for _ in range(3000)])
P = 2 * stats.norm.sf(np.abs(Z))
print("six tests, no true effect: P(at least one p < 0.05) = %.3f   (independent tests would give %.3f)" % ((P.min(1) < .05).mean(), 1 - .95**6))
print("with the Holm/Bonferroni rule (p < 0.05/6): %.3f" % (P.min(1) < .05 / 6).mean())
```

| Rule or reference under no assignment effect | Probability of at least one rejection |
|---|---:|
| Unadjusted, if the six tests were independent | $1-0.95^6=0.265$ |
| Unadjusted, using the joint label shuffle | 0.214 |
| First Holm cutoff (also the Bonferroni cutoff), using the shuffle | 0.045 |

The adjustment brings the simulated chance of any false claim close to the chosen family budget.

**Quick check.** If you search six outcomes and report only the smallest p-value, how many outcomes belong in the search you account for?

::: details Answer
All six. The reported outcome had six chances to be selected.
:::

## Use customer history to improve precision and assess targeting

### Can history make the comparison more precise?

Suppose two customers had prior spend of \$10 and \$30, and their outcome spends are \$5 and \$15. Their average prior spend is \$20. If every extra prior dollar predicts half an outcome dollar, subtract half of each customer's prior spend deviation from the average. Both adjusted outcomes are \$10 in this example.

This is **CUPED**, a precision adjustment for controlled experiments using pre-experiment data. Subtract the part of the outcome that a pre-treatment measure predicts. With random assignment, any fixed adjustment based on that measure has the same expected value in each arm. The adjusted outcomes are tools for estimating the difference. Keep the original dollars when describing how much customers actually spent.

$$y^*=y-\theta(x-\bar x),\qquad \theta=\frac{\mathrm{cov}(x,y)}{\mathrm{var}(x)}.$$

Here $y$ is the outcome, $x$ is the pre-treatment measure and $\bar x$ is its overall mean. The slope $\theta$ is the change in predicted outcome per unit of $x$. Covariance measures how two variables vary together and variance measures one variable's spread on a squared scale. With the optimal linear slope, the fraction of outcome variance left is $1-\rho^2$, where $\rho$ is the correlation between $x$ and $y$.

First simulate outcomes with different correlations. `np.cov` returns a covariance matrix. Entry `[0, 1]` is the covariance of the two variables.

```python
def cuped(y, x):
    """Remove from y the part explained by a pre-experiment covariate x. Mean of y is unchanged."""
    theta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    return y - theta * (x - x.mean())

rng = np.random.default_rng(14)
n_sim = 2000
x = rng.normal(size=n_sim)
for rho in [0.2, 0.5, 0.8]:
    yy = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=n_sim)
    print("rho = %.1f: variance ratio after CUPED %.3f, predicted 1 - rho^2 = %.3f" % (rho, cuped(yy, x).var() / yy.var(), 1 - rho**2))
```

| Correlation set in the simulation | Observed fraction of variance left | Predicted fraction |
|---:|---:|---:|
| 0.2 | 0.969 | 0.960 |
| 0.5 | 0.733 | 0.750 |
| 0.8 | 0.363 | 0.360 |

The largest saving comes from the strongest predictor. The simulated ratios vary because the measured correlation in a finite sample varies around the value used to generate it.

::: details Going deeper
The adjusted variance is $\mathrm{var}(y)-2\theta\mathrm{cov}(x,y)+\theta^2\mathrm{var}(x)$. Substituting the slope above leaves $\mathrm{var}(y)-\mathrm{cov}(x,y)^2/\mathrm{var}(x)$. Divide by $\mathrm{var}(y)$ to see the fraction $1-\rho^2$.
:::

Next, for each Hillstrom outcome, fit a linear score from pre-treatment columns. `pd.get_dummies` turns a category into indicator columns. The fit combines those columns into a single prediction per customer. Compare the effect estimates and their standard errors with and without subtracting that score.

```python
# does it help here? Predict the outcome from every pre-treatment column and keep the fitted score as the covariate.
X = pd.get_dummies(h[["recency", "history", "mens", "womens", "newbie", "zip_code", "channel"]], drop_first=True).astype(float)
X1 = np.c_[np.ones(len(h)), (X - X.mean()) / X.std()]
rows = []
for out in ["visit", "conversion", "spend"]:
    yv = h[out].to_numpy(float)
    score = X1 @ np.linalg.lstsq(X1, yv, rcond=None)[0]
    adj = cuped(yv, score)
    e0 = effect(pd.Series(yv[seg == 1]), pd.Series(yv[seg == 0]))
    e1 = effect(pd.Series(adj[seg == 1]), pd.Series(adj[seg == 0]))
    rows.append((out, np.corrcoef(score, yv)[0, 1]**2, e0[4], e1[4], e0[0], e1[0]))
print(pd.DataFrame(rows, columns=["outcome", "R2", "se raw", "se CUPED", "effect raw", "effect CUPED"]).round(5).to_string(index=False))
```

| Outcome | Variance explained ($R^2$) | SE before | SE after | Effect before | Effect after |
|---|---:|---:|---:|---:|---:|
| Visit | 2.669% | 0.00339 | 0.00334 | 0.07659 | 0.07601 |
| Conversion | 0.192% | 0.00092 | 0.00092 | 0.00681 | 0.00677 |
| Spend | 0.093% | 0.14525 | 0.14516 | 0.76983 | 0.76635 |

Read $R^2$ here as the fraction of outcome variance explained by the fitted linear score in these data. The spend SE barely moves. A pre-period measure of the same outcome, such as last month's spend, could help if it predicts spend during the trial. This demonstration fits the score on the same outcomes used for the comparison. In a planned analysis, prespecify how you will fit the adjustment and how you will account for that fit in the uncertainty.

**Quick check.** Can you use a website visit that occurred after sending the e-mail as the CUPED predictor for spend?

::: details Answer
No. The e-mail can cause the visit. Subtracting its predicted contribution can remove part of the campaign effect you are trying to measure.
:::

### Does the effect vary across customer groups?

Marketing wants to know whether some groups respond more than others. Suppose two groups have visit rates of 10% and 20% under control, and 15% and 25% with the campaign. Both groups gain five percentage points. The first has a larger relative gain because its starting rate is lower. An **interaction** means the treatment effect varies by group on a specified scale.

Start by estimating the men's campaign's visit effect within each group. `groupby` lets you repeat the same calculation by new customer status, purchase channel, area type and prior spend band. `diff`, `lo` and `hi` are displayed in percentage points.

```python
sub = h[h.segment != "Womens E-Mail"].copy()
sub["treat"] = (sub.segment == "Mens E-Mail").astype(int)
sub["hist_band"] = sub.history_segment.str[:1]
for col in ["newbie", "channel", "zip_code", "hist_band"]:
    sub[col] = sub[col].astype(str)          # strings become categories in a formula
parts = {"newbie": "newbie", "channel": "channel", "zip_code": "zip_code", "hist_band": "hist_band"}

def subgroup_table(data, out):
    r = []
    for var in parts:
        for g, d in data.groupby(var):
            e = effect(d[out][d.treat == 1], d[out][d.treat == 0])
            r.append((var, str(g), len(d), e[0], e[1], e[2], e[3]))
    return pd.DataFrame(r, columns=["by", "group", "n", "diff", "lo", "hi", "p"])

st = subgroup_table(sub, "visit")
print(st.assign(diff=lambda d: 100 * d["diff"], lo=lambda d: 100 * d.lo, hi=lambda d: 100 * d.hi).round(3).to_string(index=False))
```

The subgroup table contains positive estimates across the groups examined. These are group averages with separate intervals. Individual customers can respond differently, and an interval excluding zero within a group gives no direct comparison with another group's effect.

Now test whether allowing a different treatment effect by group improves the fit. One model compares changes in rates on an additive scale. The other compares **odds ratios**, where odds at probability $p$ are $p/(1-p)$ and the odds ratio divides the treated odds by the control odds. In the hand example the ratios are $(15/85)/(10/90)\approx1.59$ and $(25/75)/(20/80)\approx1.33$. Equal changes in points can yield different odds ratios.

::: details Going deeper
In these model formulas, `treat + var` fits a common treatment term and different baselines. The `treat * var` formula adds treatment-by-group terms. The linear probability model fits rates by least squares and uses the model comparison's F test here. The logistic model fits log odds and compares twice the improvement in log-likelihood with a chi-square reference. Treat these p-values as model-based approximations.
:::

```python
import statsmodels.formula.api as smf
lpm, lgt = {}, {}
for var in parts:
    a0 = smf.ols(f"visit ~ treat + {var}", sub).fit(); a1 = smf.ols(f"visit ~ treat * {var}", sub).fit()
    lpm[var] = float(a1.compare_f_test(a0)[1])                      # does the effect in percentage points differ by group?
    m0 = smf.logit(f"visit ~ treat + {var}", sub).fit(disp=0); m1 = smf.logit(f"visit ~ treat * {var}", sub).fit(disp=0)
    lgt[var] = float(stats.chi2.sf(2 * (m1.llf - m0.llf), m1.df_model - m0.df_model))   # does the odds ratio differ?
print(pd.DataFrame({"effect differs, additive scale": lpm, "effect differs, odds-ratio scale": lgt}).round(4).to_string())
```

The additive F comparison assumes equal error variance. With binary outcomes the variance depends on the visit probability, so treat that column as exploratory. Before acting, test the interaction coefficients jointly with a heteroskedasticity-robust covariance estimate, which allows different groups to have different variances.

| Grouping variable | Interaction p-value, additive scale | Interaction p-value, odds-ratio scale |
|---|---:|---:|
| New customer | 0.7080 | 0.0005 |
| Channel | 0.7768 | 0.0994 |
| Area type | 0.7213 | 0.0277 |
| Prior spend band | 0.1148 | 0.5252 |

The new-customer odds result is compatible with similar gains in points because the groups start at different rates. Additive gains speak directly to how many extra visits a rollout might generate. For a money decision, you also need the subgroup's incremental spend.

Shuffle the treatment labels and repeat the visit subgroup scan. Under the no-effect reference this counts how often a whole search produces a nominally significant group result.

```python
# How many of the 15 subgroup effects look significant when the e-mail does nothing?
lab_all = sub.treat.to_numpy(); v = sub.visit.to_numpy(float)
keys = {var: pd.factorize(sub[var])[0] for var in parts}
def sub_z(lab):
    zs = []
    for var, kk in keys.items():
        G = kk.max() + 1
        cnt = np.bincount(kk * 2 + lab, minlength=2 * G).reshape(G, 2)
        s = np.bincount(kk * 2 + lab, v, 2 * G).reshape(G, 2)
        m = s / cnt; var_ = m * (1 - m)
        zs.extend((m[:, 1] - m[:, 0]) / np.sqrt(var_[:, 1] / cnt[:, 1] + var_[:, 0] / cnt[:, 0]))
    return np.array(zs)
rng = np.random.default_rng(15)
Zs = np.array([sub_z(rng.permutation(lab_all)) for _ in range(2000)])
nsig = (np.abs(Zs) > 1.96).sum(1)
print("subgroup effects:", Zs.shape[1], "; with a useless e-mail, mean number with p < 0.05: %.2f; P(at least one) = %.2f" % (nsig.mean(), (nsig > 0).mean()))
print("smallest and largest subgroup effect, percentage points: %.1f and %.1f" % (100 * st["diff"].min(), 100 * st["diff"].max()))
```

Among the 15 effects, the estimated visit gains range from 6.1 to 9.9 percentage points. Under the shuffle, the average number of subgroup p-values below 0.05 is 0.73, and 47% of repeats give at least one. Treat patterns you find by searching as candidates for a new test.

Plot the group estimates against the overall men's campaign estimate, shown by the orange line.

```python hide
fig, ax = plt.subplots(figsize=(7.2, 4.6))
lab = [f"{r.by}: {r.group}" for r in st.itertuples()]
yy = np.arange(len(st))[::-1]
ax.errorbar(100 * st["diff"], yy, xerr=[100 * (st["diff"] - st.lo), 100 * (st.hi - st["diff"])], fmt="o", color=C.blue, capsize=3)
ax.axvline(100 * (sub.visit[sub.treat == 1].mean() - sub.visit[sub.treat == 0].mean()), color=C.orange, lw=1.5, label="all customers")
ax.set(yticks=yy, yticklabels=lab, xlabel="Men's e-mail minus no e-mail, visit rate (percentage points)",
       title="Estimated visit gains across customer groups")
ax.legend(loc="upper right")
plt.show()
```

The bars for smaller groups can be wide. The interaction tests address differences among group effects directly. The plot shows the size and precision of each estimated gain.

**Quick check.** One group's interval excludes zero and another's includes it. What would you test to claim different responses?

::: details Answer
Test the difference between the group effects on the scale that matters to the decision. Each original interval compares that group's effect with zero.
:::

## Move from experimental evidence to a decision

### What if marketing chose whom to mail?

Suppose returning customers spend \$4 on average and new customers spend \$1, with no e-mail effect. If the mailed group is three-quarters returning customers and the unmailed group is one-quarter returning, their means are \$3.25 and \$1.75. The apparent \$1.50 gain comes from the mix of customers.

This is **confounding**. A common influence, here customer status, affects both who is mailed and how much they spend. **Stratifying** means comparing customers within groups defined by that influence, then combining the within-group differences with weights. In the example both differences are zero, so their weighted mean is zero too.

Construct a selected version of the Hillstrom data. Keep 90% of mailed returning customers and 20% of mailed new customers in expectation. Reverse those probabilities for the controls. The original assignment provides a randomised estimate to use as a benchmark. In each selected sample, `np.average` weights the within-group differences by the number of selected customers in each group.

```python
# An "observational" version of the same data: marketing mailed returning customers more often than newbies.
base = h[h.segment.isin(["No E-Mail", "Mens E-Mail"])].copy()
base["treat"] = (base.segment == "Mens E-Mail").astype(int)
truth = base.spend[base.treat == 1].mean() - base.spend[base.treat == 0].mean()

def observational(seed):
    rng = np.random.default_rng(seed)
    keep_p = np.where(base.treat == 1, np.where(base.newbie == 0, .9, .2), np.where(base.newbie == 0, .2, .9))
    return base[rng.random(len(base)) < keep_p]

def stratified(d):
    w, e = [], []
    for g, dd in d.groupby("newbie"):
        w.append(len(dd)); e.append(dd.spend[dd.treat == 1].mean() - dd.spend[dd.treat == 0].mean())
    return np.average(e, weights=w)

naive, adj = [], []
for s in range(200):
    d = observational(s)
    naive.append(d.spend[d.treat == 1].mean() - d.spend[d.treat == 0].mean()); adj.append(stratified(d))
d0 = observational(0)
print("randomised estimate: %.3f" % truth)
print("selected data (%d rows): newbie share among mailed %.2f, among not mailed %.2f" % (len(d0), d0.newbie[d0.treat == 1].mean(), d0.newbie[d0.treat == 0].mean()))
print("200 selections: naive difference mean %.3f (sd %.3f); stratified by newbie mean %.3f (sd %.3f)" % (np.mean(naive), np.std(naive), np.mean(adj), np.std(adj)))
```

| Quantity | Result |
|---|---:|
| Example selected sample size | 23,490 |
| New customer share, mailed | 18% |
| New customer share, unmailed | 82% |
| Original randomised spend estimate | \$0.770 |
| Unadjusted mean estimate across 200 selections (SD) | \$1.004 (\$0.091) |
| Stratified mean estimate across 200 selections (SD) | \$0.770 (\$0.218) |

The unadjusted mean estimate is about 30% above the randomised benchmark. Stratifying recovers that benchmark on average in this constructed example, where the selection mechanism is known. SD is the standard deviation across selections. It is larger after adjustment because the selected data have relatively few mailed new customers and unmailed returning customers. In a sales database, the influences that drove mailing may be unrecorded. Randomising breaks the systematic link to those influences at assignment.

### What if you observe both groups before and after?

Suppose spend averages 10 before and 12 after for the control, and 15 before and 18.5 after for the treated group. The treated rise of 3.5 mixes a general rise with the treatment effect. The gap at the end also includes the gap that was there at the start. Subtract the control's rise from the treated rise.

$$\hat d_{\mathrm{DiD}}=(T_{\mathrm{after}}-T_{\mathrm{before}})-(C_{\mathrm{after}}-C_{\mathrm{before}})=(18.5-15)-(12-10)=1.5.$$

This is **difference in differences** (DiD). The symbols $T$ and $C$ denote the treated and control group means at the two times. For a causal interpretation, the design needs **parallel trends**. Without treatment, the treated group mean would have to change by the same amount as the control. Earlier periods can help judge whether that is plausible, but the treated group's untreated trajectory after intervention is unobserved.

Hillstrom gives prior spending history but no matching before period for the trial outcome. Use a simulated **panel**, with the same units observed before and after, to compare methods when you know the true effect. The first scenario has a common trend. The second gives treated units an extra unrelated rise.

```python
# Difference in differences on a simulated two-period panel (the Hillstrom file has no "before" period).
def did_world(rng, trend_gap=0.0, n=300, effect=1.5):
    pre_c = rng.normal(10, 3, n); pre_t = rng.normal(15, 3, n)          # treated units start higher
    post_c = pre_c + 2 + rng.normal(0, 1, n)                              # common trend +2
    post_t = pre_t + 2 + trend_gap + effect + rng.normal(0, 1, n)
    before_after = post_t.mean() - pre_t.mean()
    cross = post_t.mean() - post_c.mean()
    did = (post_t.mean() - pre_t.mean()) - (post_c.mean() - pre_c.mean())
    return before_after, cross, did
rng = np.random.default_rng(16)
out = {}
for gap in [0.0, 1.0]:
    r = np.array([did_world(rng, gap) for _ in range(2000)])
    out["trend gap %.1f" % gap] = r.mean(0)
print(pd.DataFrame(out, index=["before-after", "treated vs control, after", "difference in differences"]).round(2).T.assign(truth=1.5).to_string())
```

| Untreated trend gap | Treated before–after | Treated minus control after | Difference in differences | True effect |
|---:|---:|---:|---:|---:|
| 0.0 | 3.50 | 6.49 | 1.50 | 1.50 |
| 1.0 | 4.50 | 7.50 | 2.50 | 1.50 |

DiD removes the starting gap and the common rise. When the untreated trends differ, it attributes the extra rise to treatment. Use the method where a randomised test is unavailable and the trend assumption is credible.

**Quick check.** Does a higher starting level in the treated group by itself violate parallel trends?

::: details Answer
No. The assumption is about the change each group would have experienced without treatment. Starting levels can differ.
:::

### Does extra spend cover the cost?

Start with **incremental revenue**, the extra dollars per customer compared with the control. **Gross margin** is the fraction of revenue left after product costs. Apply that fraction to the extra revenue and subtract the cost of each e-mail. In a hand example, \$0.50 in extra spend with a margin of 30% leaves \$0.15 for each customer. An e-mail costing \$0.01 then leaves \$0.14 in incremental profit.

$$\Pi_N=N(m\,d-c).$$

Here $N$ is the number of customers mailed, $m$ is the assumed gross margin, $d$ is the estimated difference in spend per customer and $c$ is the mailing cost per customer. **Break-even** means $\Pi_N=0$. At a fixed margin the break-even cost is $md$. At a fixed cost the break-even margin is $c/d$ for a positive $d$.

Print the scenario assumptions first. The margin and cost are illustrative. Use the same formula on each spend interval endpoint to carry sampling uncertainty into the profit estimate.

```python
assump = pd.DataFrame({"assumption": ["Gross margin on extra revenue", "Cost per e-mail sent", "Outcome window", "Customers mailed per campaign"],
                       "value": ["30%", "USD 0.01", "2 weeks", "1000 (all results are per 1000)"],
                       "where from": ["invented, typical for apparel retail", "invented, typical for bulk e-mail", "the file", "unit of reporting"]})
print(assump.to_string(index=False))

MARGIN, COST = .30, .01
up = {a: effect(y[a].spend, y["No E-Mail"].spend) for a in arms[1:]}
for a, (d, lo, hi, p, se) in up.items():
    f = lambda u: 1000 * (MARGIN * u - COST)
    print("%-14s extra revenue per customer %.3f [%.3f, %.3f] -> profit per 1000 e-mails: %6.0f [%6.0f, %6.0f]" % (a, d, lo, hi, f(d), f(lo), f(hi)))
dm = up["Mens E-Mail"]; dw = up["Womens E-Mail"]
print("break-even cost per e-mail at 30%% margin: men %.3f, women %.3f" % (MARGIN * dm[0], MARGIN * dw[0]))
print("break-even margin at 0.01 per e-mail: men %.1f%%, women %.1f%%" % (100 * COST / dm[0], 100 * COST / dw[0]))
```

| Campaign | Extra revenue per customer (95% interval) | Profit per 1,000 e-mails (95% interval) | Break-even cost at 30% margin | Break-even margin at \$0.01 per e-mail |
|---|---:|---:|---:|---:|
| Men's | \$0.770 (\$0.485 to \$1.055) | \$221 (\$136 to \$306) | \$0.231 | 1.3% |
| Women's | \$0.424 (\$0.169 to \$0.680) | \$117 (\$41 to \$194) | \$0.127 | 2.4% |

Both estimates are profitable at the stated assumptions. The intervals reflect sampling uncertainty in extra spend conditional on the chosen margin and cost. They provide no allowance for uncertainty about costs, margins, longer-term purchases or unsubscribes.

Vary the assumptions on a grid using `np.meshgrid`, which pairs each margin with each mailing cost. The contour lines connect points where estimated profit is zero. The dashed line uses the lower endpoint of the men's spend interval.

```python
mg, cs = np.linspace(.05, .6, 120), np.linspace(0, .4, 120)
M, K = np.meshgrid(mg, cs)
prof = lambda u: 1000 * (M * u - K)
fig, ax = plt.subplots(figsize=(7.2, 4.2))
im = ax.pcolormesh(M * 100, K, prof(dm[0]), cmap="Blues", shading="auto")
ax.contour(M * 100, K, prof(dm[0]), [0], colors=[C.ink], linewidths=2)
ax.contour(M * 100, K, prof(dm[1]), [0], colors=[C.ink], linewidths=1.5, linestyles="--")
ax.contour(M * 100, K, prof(dw[0]), [0], colors=[C.orange], linewidths=2)
ax.plot(30, .01, "o", color=C.red, ms=8)
ax.annotate("our assumptions", (30, .01), (36, .05), color=C.red, arrowprops=dict(arrowstyle="-", color=C.red))
ax.plot([], [], color=C.ink, lw=2, label="men's e-mail breaks even")
ax.plot([], [], color=C.ink, lw=1.5, ls="--", label="men's, low end of its 95% interval")
ax.plot([], [], color=C.orange, lw=2, label="women's e-mail breaks even")
ax.set(xlabel="gross margin on extra revenue (%)", ylabel="cost per e-mail (USD)", title="At 30% margin the men's e-mail pays until it costs 23 cents")
fig.colorbar(im, label="men's e-mail: profit per 1000 sent (USD)")
ax.legend(loc="upper left", fontsize=8)
plt.show()
```

The marked scenario lies on the profitable side of both estimated break-even lines. If cost rises to \$0.15 while margin stays at 30%, the women's point estimate turns negative and the men's stays positive.

**Quick check.** To find the highest mailing cost the men's campaign could bear at the lower endpoint of its interval, which revenue figure goes into $md$?

::: details Answer
Use \$0.485, the lower endpoint for extra spend per customer. At a 30% margin the corresponding ceiling is $0.485\times0.30=0.1455$ dollars per e-mail.
:::

::: details Memo to marketing
**Recommendation.** At the stated economics, choose the men's campaign for customers like those in the trial who bought in the preceding year. Confirm the assumed margin and mailing cost with finance before rollout.

**Evidence.** The checks found no clear discrepancy in recorded assignment or measured customer mix. Over the next two weeks, the men's campaign raised conversion from 0.57% to 1.25%. Both campaigns' spend gains survive the correction across the six comparisons against no e-mail.

**Money.** At the assumed costs the men's campaign has the larger estimated incremental profit. The profit table gives the estimates, their sampling intervals and the break-even points.

**Decision limit.** The direct spend comparison has an unadjusted p-value of 0.030 and a Bonferroni-adjusted p-value of 0.091 across the three spend contrasts. The test covers recent buyers and a two-week outcome window. It leaves effects on older customers and later purchases or unsubscribes uncertain.

**Next test.** If deciding between campaigns warrants another trial, the head-to-head calculation suggests about 36,000 customers per arm for 80% power at the observed spend gap. A smaller true difference would need a larger sample. Plan around the smallest difference worth acting on.
:::

| If you need to decide… | Use… |
|---|---|
| Whether assignment warrants investigation | Planned versus recorded shares, delivery records and pre-treatment balance |
| How much a campaign added | A treatment-minus-control mean with its interval, counting all assigned customers |
| How long to run or which claims to make | A sample-size target, a stopping rule and a declared family of tests |
| Whether a segment responds differently | An interaction test on a stated scale |
| Whether a rollout pays | Incremental spend, margin, cost and break-even sensitivity |

Check assignment first. Estimate the gain with uncertainty, account for the search, then ask whether the gain covers costs.

## Exercises

**10.1 Sample ratio mismatch.** Implement `srm_pvalue(counts, probs)`. Use the planned shares to calculate expected counts. Return the upper-tail chi-square p-value for any number of arms with positive expected counts.

::: details Hint
Work through 60 and 40 against equal shares. Once you fix the total, only one count can vary freely.
:::

```python exercise=10.1
def srm_pvalue(counts, probs):
    """p-value of the chi-square test that arm sizes follow the planned shares."""
    raise NotImplementedError
```

Use the checks to compare exact balance with departures from the planned shares.

```python check=10.1
assert abs(srm_pvalue([50, 50], [.5, .5]) - 1) < 1e-9, "equal arms against 50/50 should give p = 1"
assert abs(srm_pvalue([60, 40], [.5, .5]) - 0.0455) < 1e-3, "chi2 = 4 with 1 dof gives p = 0.0455"
assert srm_pvalue([700, 300], [.5, .5]) < 1e-6, "a 70/30 split of 1000 against 50/50 must be rejected"
assert srm_pvalue([700, 200, 100], [.7, .2, .1]) > .99, "counts exactly as planned: p close to 1"
assert abs(srm_pvalue([21306, 21307, 21387], [1/3] * 3) - 0.904) < 2e-3, "the Hillstrom arms give p = 0.904"
print("10.1 correct")
```

The unequal-share example checks that your function uses `probs`. Compare your calculation with the worked solution after attempting it.

```python solution=10.1
def srm_pvalue(counts, probs):
    counts = np.asarray(counts, float)
    exp = counts.sum() * np.asarray(probs, float)
    return float(stats.chi2.sf(((counts - exp)**2 / exp).sum(), len(counts) - 1))
```

The expected counts use the planned shares and the total number of customers. The degrees of freedom come from the number of arms.

**10.2 An interval.** Implement `diff_interval(a, b)`. Return the difference of means in the order `a - b`, followed by the lower and upper endpoints of the 95% normal interval. Estimate each arm's variance with `ddof=1`.

::: details Hint
Divide each sample variance by its own arm size before adding. Then take the square root.
:::

```python exercise=10.2
def diff_interval(a, b):
    """95% normal interval for mean(a) - mean(b), unpooled variances."""
    raise NotImplementedError
```

Run the checks for the centre, width and coverage across repeated simulated samples.

```python check=10.2
a = np.array([1, 0, 0, 1, 1, 0, 1, 1, 0, 1.]); b = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0.])
d, lo, hi = diff_interval(a, b)
se = np.sqrt(a.var(ddof=1) / 10 + b.var(ddof=1) / 10)
assert abs(d - 0.4) < 1e-9, "the difference of means is 0.6 - 0.2 = 0.4: a minus b"
assert abs((hi - lo) / 2 - 1.96 * se) < 0.005, "half-width should be 1.96 standard errors"
assert lo < d < hi
rng = np.random.default_rng(0)
cover = np.mean([(lambda r: r[1] <= 0 <= r[2])(diff_interval(rng.normal(size=200), rng.normal(size=200))) for _ in range(400)])
assert 0.91 < cover < 0.99, "a 95% interval should cover the true difference (0) about 95% of the time, got %.2f" % cover
print("10.2 correct")
```

Compare how the worked solution computes the width and centres the interval.

```python solution=10.2
def diff_interval(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d - 1.96 * se, d + 1.96 * se
```

The width uses both arms' variances. Swapping the arms reverses the sign of the estimate and reflects the interval about zero.

**10.3 A permutation test.** Implement `perm_test(a, b, n_perm=4000, seed=0)`. Keep the two arm sizes fixed and count shuffled differences at least as large in absolute value as the observed difference. Return `(count + 1) / (n_perm + 1)`.

::: details Hint
Pool the observations and shuffle the pooled array. Use the original size of `a` to split it after each shuffle.
:::

```python exercise=10.3
def perm_test(a, b, n_perm=4000, seed=0):
    """Two-sided permutation p-value for mean(a) - mean(b)."""
    raise NotImplementedError
```

Run the checks, including the constant samples where every permutation ties the observation.

```python check=10.3
rng = np.random.default_rng(3)
same1, same2 = rng.normal(size=60), rng.normal(size=60)
far1, far2 = rng.normal(1, 1, 60), rng.normal(0, 1, 60)
assert perm_test(same1, same2) > .05, "two samples from one distribution should not be rejected (this seed)"
assert perm_test(far1, far2) < .01, "a shift of one standard deviation with n = 60 should be rejected"
assert abs(perm_test(np.ones(5), np.ones(5)) - 1) < 1e-9, "identical constant samples: every shuffle is as extreme, p = 1"
p_t = stats.ttest_ind(far1[:30], far2[:30], equal_var=False).pvalue
assert abs(perm_test(far1[:30], far2[:30]) - p_t) < 0.03, "for near-normal data the permutation and t-test p-values agree"
print("10.3 correct")
```

Compare your tie rule with the worked version.

```python solution=10.3
def perm_test(a, b, n_perm=4000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    pooled, n = np.concatenate([a, b]), len(a)
    obs = abs(a.mean() - b.mean())
    cnt = 0
    for _ in range(n_perm):
        q = rng.permutation(pooled)
        cnt += abs(q[:n].mean() - q[n:].mean()) >= obs - 1e-12
    return (cnt + 1) / (n_perm + 1)
```

The small numerical tolerance in the solution keeps floating-point rounding from excluding a tie.

**10.4 Minimum detectable effect.** Implement `mde(p0, n, alpha=0.05, power=0.8)` for the equal-variance approximation. Return an absolute probability difference. Here `n` counts customers in each arm.

::: details Hint
The quantile for the test uses one tail of a two-sided error budget. The quantile for power uses the requested power directly.
:::

```python exercise=10.4
def mde(p0, n, alpha=0.05, power=0.8):
    """Minimum detectable absolute difference in a proportion, n per arm."""
    raise NotImplementedError
```

Check the Hillstrom example and how the answer moves when you change the sample size, power or test level.

```python check=10.4
assert abs(mde(.1, 1000) - 0.03758) < 2e-4, "p0 = 0.1, n = 1000 should give about 0.0376"
assert abs(mde(.0057, 21306) - 0.0020) < 1e-4, "Hillstrom control arm: about 0.0020"
assert mde(.1, 4000) < mde(.1, 1000) * 0.51 and mde(.1, 4000) > mde(.1, 1000) * 0.49, "4 times the customers halves the MDE"
assert mde(.1, 1000, power=.9) > mde(.1, 1000), "more power asks for a bigger effect"
assert mde(.1, 1000, alpha=.01) > mde(.1, 1000), "a stricter alpha asks for a bigger effect"
print("10.4 correct")
```

Use the worked version to verify where each quantile enters the calculation.

```python solution=10.4
def mde(p0, n, alpha=0.05, power=0.8):
    return (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * np.sqrt(2 * p0 * (1 - p0) / n)
```

The sample size enters under a square root. This is what makes small effects expensive to detect.

**10.5 CUPED.** Implement `cuped_variance_ratio(y, x)`. Return the variance of the adjusted outcome divided by the variance of the original outcome. Use a pre-experiment predictor with nonzero variance and outcomes with nonzero variance.

::: details Hint
Centre `x`, estimate the slope from covariance divided by variance, then subtract the predicted deviation from `y`.
:::

```python exercise=10.5
def cuped_variance_ratio(y, x):
    """Variance of the CUPED-adjusted y divided by the variance of y."""
    raise NotImplementedError
```

Run the checks for predictors with different correlations. The expected ratio uses the correlation measured in the sample.

```python check=10.5
rng = np.random.default_rng(5)
x = rng.normal(size=5000)
for rho in (0, .6, .9):
    y = 3 + rho * x + np.sqrt(1 - rho**2) * rng.normal(size=5000)
    r = cuped_variance_ratio(y, x)
    emp = np.corrcoef(x, y)[0, 1]
    assert abs(r - (1 - emp**2)) < 1e-6, "the ratio should equal 1 - r^2 = %.4f, got %.4f" % (1 - emp**2, r)
assert abs(cuped_variance_ratio(rng.normal(size=100), np.arange(100.)) - 1) < .1, "an unrelated covariate gains almost nothing"
print("10.5 correct")
```

Compare how the worked version uses the same variance convention in both parts of the ratio.

```python solution=10.5
def cuped_variance_ratio(y, x):
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    adj = y - theta * (x - x.mean())
    return float(adj.var(ddof=1) / y.var(ddof=1))
```

A ratio near one means the adjustment saved little outcome variance.

## What a company would ask

**“Is B better than A?”** Check the recorded assignment and customer mix. Give the direct B-minus-A difference with an interval, state which comparisons were considered, and translate the result into money per 1,000 customers under stated assumptions.

**“It is already significant. Can we stop?”** Ask how the stopping rule was chosen. In the simulation, checking ten times at the single-look cutoff produced a 19.3% false positive rate. For the next trial, specify the sample size for one final test or calibrate a cutoff to the planned schedule.

**“Which customers should get it?”** Give the average effect and explain how many groups you searched. Report the interaction test and its scale. To confirm a targeting rule, plan a follow-up that randomises campaign assignment within the relevant groups.

## Interview

**Why check the arm sizes before looking at the effect?**

::: details Answer
An unexpected split can indicate assignment or logging problems that distort the comparison. Choose an investigation threshold in advance. A strict cutoff such as 0.001 limits false alarms at the cost of lower power. In this chapter's simulation at a 0.05 cutoff, the test caught 57% of cases with a 2% loss in one arm.
:::

**One of ten segments is significant at 0.04. What do you tell the product owner?**

::: details Answer
With ten true nulls and a 5% threshold, the expected number of false flags is $10\times0.05=0.5$. If the tests are independent, the chance of at least one is $1-0.95^{10}\approx40\%$. Check the entire search and test the difference between group effects. Confirm a promising segment in a new trial.
:::

**Why not compare mailed and unmailed customers in the sales database?**

::: details Answer
Marketing may select customers who already tend to spend more. In the chapter's constructed example, favouring returning customers inflated the unadjusted estimate by about 30%. Adjustment requires observing the influences needed to make the groups comparable. Random assignment makes the groups comparable on average even on characteristics you did not measure.
:::

## Take it further

Fit an **uplift model**, a model that predicts how a customer's outcome changes under treatment. Fit spend separately in the treated and control arms using pre-experiment variables. Subtract the two predictions for each customer. On customers held out from fitting, compare the randomised treatment effect for high-ranked customers with the effect for other customers. The interaction results give little reason to expect strong targeting gains on the additive visit scale. The brief “Who gets the e-mail?” builds on this approach.

- Ron Kohavi, Diane Tang, Ya Xu, *Trustworthy Online Controlled Experiments* (Cambridge University Press, 2020).
- Alex Deng, Ya Xu, Ron Kohavi, Toby Walker, “Improving the sensitivity of online controlled experiments by utilizing pre-experiment data”, WSDM 2013 (CUPED).
- Joshua Angrist, Jörn-Steffen Pischke, *Mostly Harmless Econometrics* (Princeton University Press, 2009).
