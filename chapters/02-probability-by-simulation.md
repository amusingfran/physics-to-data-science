---
id: "02"
title: Probability by simulation
part: lab
weeks: "2"
hours: 12
data: [cern_dimuon]
summary: Use a random number generator to answer probability questions, check every property you rely on by simulation, and learn the one fact that powers every goodness-of-fit test.
---

## The problem

A fraud system catches most fraudulent transactions. Should you hire a team to review all its alerts? You need the fraction of alerts that actually lead to fraud cases. In a counting experiment, you face a different decision. Can you justify reporting an excess, given that background events fluctuate even when there is no signal?

By the end you can

- simulate how a statistic varies across repeated samples,
- estimate the fraud share among alerts,
- compute a tail probability and check a test's false rejection rate,
- estimate an event rate when some events occur after follow-up,
- measure how often an interval contains its target.

You will use [masks, array axes, loops, grouped counts and standard errors](01-python-for-julia-users.html). Run the blocks in order so the random draws are reproducible.

## The data

Run the setup cell and the data cells in order in the [course environment](guide.html). The web chapter contains the folded solutions.

You will generate most of the data from specified probability models. This gives you a known answer to compare against. At the end you will use measured masses from the CMS dimuon file, which [Chapter 6](06-cern-find-a-particle.html) examines in detail. Each row is a recorded proton collision in which CMS found two muons. The column `m` is their invariant mass in GeV.

Load the table, group by the run identifier and use `.size()` to count rows in each group. The mask made by `.between()` keeps masses in the window from 2.9 to 3.3 GeV around the J/psi resonance, including the boundaries even though the printed label uses strict inequalities.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from scipy import stats

dimuon = load("cern_dimuon")
print(len(dimuon), "collisions,", dimuon.run.nunique(), "runs; mass range %.1f to %.1f GeV" % (dimuon.m.min(), dimuon.m.max()))
runs = dimuon.groupby("run").size()
print("events per run: min %d, median %d, max %d" % (runs.min(), runs.median(), runs.max()))
window = dimuon.m[dimuon.m.between(2.9, 3.3)]
print("events with 2.9 <= m <= 3.3 GeV:", len(window), " median %.4f GeV" % window.median())
```

| What you inspected | Value |
|---|---:|
| Selected collisions | 100,000 |
| Runs, or separate periods of data collection | 15 |
| Mass range (GeV) | 0.3–299.2 |
| Fewest events in a run | 603 |
| Median events per run | 7,122 |
| Most events in a run | 16,867 |
| Events in the mass window | 8,015 |

The recorded counts vary substantially between runs. The file has no integrated luminosity, the measure of collision opportunity accumulated in each run. Use the pooled masses for the window statistic. Comparing rates across runs would require accounting for the different collision opportunities.

## Random variables, the law of large numbers and the central limit theorem

### Will the running mean settle?

Suppose you record an event count in each equal time interval. The count is a **random variable**, a numerical outcome of a random process. Its **distribution** specifies the probabilities of different outcomes. **Independent** draws give you fresh outcomes whose probabilities are unchanged by knowing the other draws.

The **expectation** is the probability-weighted average of possible outcomes. The population **variance** averages squared distances from that expectation using the same weights. For example, if counts 1, 2 and 3 each have probability $1/3$, their expectation is $(1+2+3)/3=2$. Their variance is $[(1-2)^2+(2-2)^2+(3-2)^2]/3=2/3$.

A **Poisson distribution** models counts over a fixed interval in a process with independent arrivals at a constant rate. Its mean and variance both equal the expected count. Use a mean of 4 and compare the simulated mean and variance with that target. A **seed** initializes a reproducible random stream. **Monte Carlo** uses repeated random draws to estimate a quantity.

```python
rng = np.random.default_rng(2)
lam = 4.0
x = rng.poisson(lam, 200_000)
print("Poisson(4): mean %.3f, variance %.3f (both should be 4)" % (x.mean(), x.var()))
```

The simulated mean is 4.003 and the variance is 4.000 to the printed precision. `x.var()` uses the number of draws as the divisor, which makes sense here when treating the draws as a numerical approximation to the whole distribution.

Now ask what you would have seen if you had stopped earlier. For draws $2,4,0$, the running means are $2/1=2$, $(2+4)/2=3$ and $(2+4+0)/3=2$. The **law of large numbers** says that for independent draws from the same distribution with finite expected absolute value, the running mean approaches the expectation as the sample grows.

Try this with an **exponential distribution**, a model for nonnegative waiting times between arrivals in a constant-rate Poisson process. Then try a **Cauchy distribution**, a symmetric law with such heavy tails that its expectation is undefined. The tail is the part of a distribution far from its centre.

The generator uses a shape of `(3, n)`, with experiments as rows and successive draws as columns. `np.cumsum(v, axis=1)` adds across each row as it goes. Dividing by `steps` gives every running mean, and the index `i - 1` selects the result after `i` draws because Python starts at zero.

```python
# Law of large numbers: running means of an exponential (mean 1) and of a Cauchy
n = 100_000
steps = np.arange(1, n + 1)
paths = {"exponential": rng.exponential(1, (3, n)), "Cauchy": rng.standard_cauchy((3, n))}
rm = {k: np.cumsum(v, axis=1) / steps for k, v in paths.items()}
for k, v in rm.items():
    print(k, "running mean at n = 100, 10 000, 100 000:", [np.round(v[:, i - 1], 2).tolist() for i in (100, 10_000, 100_000)])
```

Each row of this table puts the three experiments side by side at a single stopping point. The exponential means settle close to their target. The Cauchy trajectories can move substantially even after a long run.

| Draws per experiment | Exponential running means | Cauchy running means |
|---:|---|---|
| 100 | 1.04, 1.01, 0.99 | 2.54, −0.22, −4.20 |
| 10,000 | 1.01, 0.99, 1.01 | −6.79, 9.84, −4.07 |
| 100,000 | 1.00, 1.00, 1.00 | −0.78, −4.41, −1.38 |

Plot both sets of running means. The horizontal axis uses a logarithmic scale so equal steps correspond to equal factors in the number of draws.

```python hide
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), sharex=True)
for ax, (k, v) in zip(axs, rm.items()):
    for i in range(3):
        ax.plot(steps, v[i], lw=1.2, color=[C.blue, C.orange, C.aqua][i])
    ax.set_xscale("log")
    ax.set_xlabel("number of draws n")
axs[0].axhline(1, color=C.muted, lw=1, ls="--")
axs[0].set_ylabel("running mean"); axs[0].set_title("Exponential: converges to 1")
axs[1].set_title("Cauchy: never settles")
axs[1].set_ylim(-30, 30)
plt.show()
```

Follow one colour from left to right. A large Cauchy draw can move the running mean abruptly even late in the experiment.

### How does the mean vary across experiments?

The **sampling distribution** of a statistic describes its values across repeated samples. A statistic is a number computed from a sample, such as its mean. To see how the distribution of the mean changes shape as you collect more data, measure each mean in units of its own [standard error](01-python-for-julia-users.html), the standard deviation of the means across experiments.

Suppose independent draws have expectation $\mu=2$ and standard deviation $\sigma=2$. For four draws $2,2,4,4$, the mean is $\bar x=3$ and the standard error of a mean of this size is $2/\sqrt{4}=1$. The observed mean is one standard error above its target. In general the **standard score** is

$$z=\frac{\bar x-\mu}{\sigma/\sqrt{n}},$$

where $n$ counts draws in one sample. For independent draws from the same distribution with finite positive variance, the **central limit theorem** says the distribution of $z$ approaches the **standard normal**, the Gaussian law centred at zero with standard deviation one. The theorem describes the standardised means. The individual observations retain their original distribution.

For each sample size, generate a new array and compute a mean per row with `.mean(1)`. Read **skewness** as the average cubed distance from the mean after rescaling to standard deviation one. Positive skewness can indicate a longer right tail.

```python
# Central limit theorem: standardised mean of n exponential(1) draws
rows = []
for m in [1, 2, 10, 100, 1000]:
    means = rng.exponential(1, (20_000, m)).mean(1)
    z = (means - 1) * np.sqrt(m)
    rows.append({"n": m, "std of z": z.std(), "skewness": stats.skew(z), "theory skew 2/sqrt(n)": 2 / np.sqrt(m),
                 "P(|z|>1.96)": np.mean(np.abs(z) > 1.96)})
print(pd.DataFrame(rows).set_index("n").round(3))
```

The standard deviation of $z$ is near one throughout, as it should be after rescaling. The useful change is in skewness. Compare the estimates with the exponential prediction $2/\sqrt n$. At $n=1$ the probability beyond either of the cutoffs $\pm1.96$ happens to be near the normal value, but the lower tail contributes nothing because $z\geq-1$.

To compare the spread of Cauchy means, use the **interquartile range** (IQR), the difference between the 75th and 25th percentiles. These quantiles mark the edges of the middle half of a distribution. `stats.iqr` computes the gap without using an expectation or variance.

```python
# Where it fails: the spread of the mean of n standard Cauchy draws, measured by the interquartile range
iqr = {m: stats.iqr(rng.standard_cauchy((5000, m)).mean(1)) for m in [1, 10, 1000]}
print("Cauchy, IQR of the mean of n draws:", {k: round(float(v), 2) for k, v in iqr.items()})
```

| Cauchy draws per mean | IQR of the means |
|---:|---:|
| 1 | 2.06 |
| 10 | 2.07 |
| 1,000 | 1.96 |

The means of standard Cauchy samples have the same distribution as individual draws. The variation in the table comes from estimating that same IQR on different simulated samples.

::: note Physics bridge
An ideal Breit–Wigner line in the Cauchy form has the same difficulty. For that ideal model, the median or a fit to the line shape can estimate the centre. Real mass spectra also involve background, resolution and selection. The ideal line alone cannot tell you what the average of the recorded masses estimates.
:::

**Quick check.** Does collecting more exponentially distributed observations make a histogram of the raw times look Gaussian?

::: details Answer
The raw times still follow the exponential law. A histogram of standardised means from many independent experiments approaches the Gaussian shape as the number of draws per experiment grows.
:::

## How the standard distributions connect, and Bayes

### From trials to counts

How many atoms decay in a fixed window? If each of $n$ atoms decays independently with the same probability $p$, the count has a **binomial distribution**. Its expectation is $np$ and its variance is $np(1-p)$. For three atoms with $p=1/2$, the expected count is $3/2$ and the variance is $3/4$, even though actual counts can only be $0,1,2,3$.

Hold the expected count $\lambda=np$ fixed and make $n$ large. Then each trial probability gets smaller and the binomial distribution approaches the Poisson distribution of mean $\lambda$. For either distribution, the **probability mass function** (PMF) gives the probability of each integer count.

::: details Going deeper
**Total variation distance** is half the sum of absolute differences between corresponding point probabilities. For two laws on $0,1,2$ with probabilities $(0.2,0.5,0.3)$ and $(0.3,0.5,0.2)$ it is $(0.1+0+0.1)/2=0.1$. The code sums on a finite grid of counts, which captures the relevant mass for the expected count here.
:::

Compare the two PMFs with `.pmf()`, then draw repeated binomial counts for one of the settings. `np.arange(0, 80)` supplies the integers from zero up to, but excluding, the stop.

```python
# Binomial -> Poisson: n atoms, each decays in the interval with probability lam/n
k = np.arange(0, 80)
tv = {m: 0.5 * np.abs(stats.binom.pmf(k, m, lam / m) - stats.poisson.pmf(k, lam)).sum() for m in [10, 100, 1000, 10_000]}
print("total variation distance, Binomial(n, 4/n) vs Poisson(4):", {m: round(float(v), 4) for m, v in tv.items()})
decays = rng.binomial(1000, 0.004, 100_000)
print("1000 atoms, p = 0.004: mean %.3f, variance %.3f (Poisson would say 4, binomial says %.3f)" % (decays.mean(), decays.var(), 1000 * 0.004 * 0.996))
```

| Number of trials at expected count 4 | Distance between the laws |
|---:|---:|
| 10 | 0.1267 |
| 100 | 0.0102 |
| 1,000 | 0.0010 |
| 10,000 | 0.0001 |

At 1,000 trials the simulated variance is 3.963 and the binomial target is 3.984. The Poisson variance is 4. The gap between the two theoretical variances grows as the per-trial probability grows at fixed mean.

### From waits to counts

If you know the rate $r$ of a Poisson process, you can simulate that process using independent exponential gaps. The generator takes the **scale**, the mean gap $1/r$, in units of time. For gaps of $0.2,0.5,0.6$ seconds the cumulative arrivals are at $0.2,0.7,1.3$ seconds. That gives two arrivals in the first second and one in the next.

The **survival function** $P(G>t)$ gives the probability that the waiting time $G$ exceeds $t$. For exponential gaps it equals $e^{-rt}$. At rate $r=3$ per second, the chance of waiting longer than half a second is $e^{-1.5}$. If you have already waited half a second, the chance of waiting another half is the same. This is the **memoryless** property, since $P(G>a+b\mid G>a)=e^{-r(a+b)}/e^{-ra}=e^{-rb}$ for elapsed time $a$ and extra time $b$.

Generate gaps, sum them in order and retain arrival times before the end of the observation window. For nonnegative times `.astype(int)` drops the fractional part. `np.bincount` counts how many arrivals have each integer second label.

```python
# Exponential waiting times <-> Poisson counts: a process with rate 3 per second
rate = 3.0
gaps = rng.exponential(1 / rate, 600_000)
times = np.cumsum(gaps)
counts = np.bincount(times[times < 100_000].astype(int))
print("counts per 1 s window: mean %.3f, variance %.3f (rate 3)" % (counts.mean(), counts.var()))
print("P(gap > 0.5) = %.4f;  P(gap > 1.0 | gap > 0.5) = %.4f;  exp(-1.5) = %.4f"
      % ((gaps > 0.5).mean(), (gaps[gaps > 0.5] > 1.0).mean(), np.exp(-1.5)))
```

The counts have mean 3.000 and variance 3.002, close to the common Poisson target. In the last line, compare the first two columns. The conditional calculation counts only gaps already past half a second.

| Waiting-time probability | Value |
|---|---:|
| Longer than half a second, simulated | 0.2230 |
| Another half second after the first, simulated | 0.2240 |
| Either probability under the model | 0.2231 |

### Approximate an integer cutoff

For a large expected count, a Poisson count can be approximated by a normal variable with the same mean and variance. The **cumulative distribution function** (CDF) at $x$ gives $P(X\leq x)$. A normal distribution spreads probability continuously, so to include the full integer count at 90, let its cell span 89.5 to 90.5. The shift to the right edge is the **continuity correction**. A **density** measures probability per unit of the horizontal axis, so a cell's probability comes from integrating the density across its width.

Evaluate the exact CDF and both approximations. The third argument of `stats.norm.cdf` is the standard deviation, which is $\sqrt{100}=10$ for this approximation.

```python
# Poisson -> normal for a large mean
print("Poisson(100): P(X <= 90) = %.4f; normal(100, 10) with continuity correction %.4f, without %.4f"
      % (stats.poisson.cdf(90, 100), stats.norm.cdf(90.5, 100, 10), stats.norm.cdf(90, 100, 10)))
```

| Probability of at most 90 | Value |
|---|---:|
| Poisson with mean 100 | 0.1714 |
| Normal at 90.5 | 0.1711 |
| Normal at 90 | 0.1587 |

For this cutoff the corrected approximation is much closer. Check the exact distribution when the mean is small or the decision depends on a very small tail probability.

### Which alerts are worth reviewing?

You need a **conditional probability**, the chance of an outcome within a specified group. The **base rate** is the fraction of all transactions that are fraud. **Sensitivity** is the fraction of fraudulent transactions that raise an alarm. The **false alarm rate** here is the fraction of legitimate transactions that raise an alarm. In this example the rates are assumptions.

Imagine 200,000 transactions at a base rate of 0.5%. With sensitivity 90% and false alarm rate 3%, the expected counts are

| Transaction type | Transactions | Alarms |
|---|---:|---:|
| Fraud | $200{,}000(0.005)=1{,}000$ | $1{,}000(0.90)=900$ |
| Legitimate | $200{,}000-1{,}000=199{,}000$ | $199{,}000(0.03)=5{,}970$ |

Among the alarms, the expected fraud share is $900/(900+5{,}970)$. **Bayes' theorem** gives that calculation in probabilities. Write $p$ for the base rate, $s$ for sensitivity and $f$ for the false alarm rate. The two rows contribute fractions $sp$ and $f(1-p)$ to all transactions, so the alarm share that is fraud is

$$P(\mathrm{fraud}\mid\mathrm{alarm})=\frac{sp}{sp+f(1-p)}.$$

Draw uniform values, which have equal probabilities for equal-length subintervals of $[0,1]$. A comparison with `prev` marks fraud. `np.where` chooses the applicable alarm outcome for each row using the fraud mask.

```python
prev, sens, fpr = 0.005, 0.90, 0.03
exact = sens * prev / (sens * prev + fpr * (1 - prev))
N = 2_000_000
fraud = rng.random(N) < prev
alarm = np.where(fraud, rng.random(N) < sens, rng.random(N) < fpr)
print("Bayes: %.4f   simulated: %.4f   (%d alarms, %d of them fraud)" % (exact, fraud[alarm].mean(), alarm.sum(), (alarm & fraud).sum()))
```

| From the simulation | Value |
|---|---:|
| Alarms | 68,544 |
| Alarms that were fraud | 9,024 |
| Fraud share among alarms | 0.1317 |
| Bayes calculation | 0.1310 |

Most alerts go to legitimate transactions despite high sensitivity. You need to budget review effort for both rows of the table.

Vary the base rate while holding sensitivity fixed. The dictionary stores a Bayes curve for each false alarm rate. Then simulate points along the curve for the middle rate.

```python
prevs = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
curves = {f: sens * prevs / (sens * prevs + f * (1 - prevs)) for f in (0.10, 0.03, 0.01)}
print("share of alarms that are fraud at a 0.5 percent base rate, by false alarm rate:", {f: round(float(v[3]), 3) for f, v in curves.items()})
sim_pts = []
for q in prevs:
    fr = rng.random(400_000) < q
    al = np.where(fr, rng.random(400_000) < sens, rng.random(400_000) < 0.03)
    sim_pts.append(fr[al].mean())
```

At a 0.5% base rate, fewer false alarms substantially increase the expected fraud share among alerts.

| False alarm rate | Fraud share among alerts |
|---:|---:|
| 10% | 0.043 |
| 3% | 0.131 |
| 1% | 0.311 |

Plot the calculated curves and the simulated points together.

```python hide
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for f, col in zip(curves, [C.orange, C.blue, C.aqua]):
    ax.plot(prevs, curves[f], color=col, label="false alarm rate %d%%" % round(100 * f))
ax.plot(prevs, sim_pts, "o", color=C.ink, ms=4, label="simulation (3%)")
ax.set_xscale("log")
ax.set_xlabel("share of transactions that are fraud (base rate)")
ax.set_ylabel("share of alarms that are fraud")
ax.set_title("At a 0.5% base rate, 13% of alarms are fraud")
ax.legend(loc="upper left")
plt.show()
```

Read across a vertical slice of the plot to compare alarm rules at the same base rate. The same accounting applies to screening. In a search across many locations, background has many chances to produce an alert, and the fraction of alerts due to real signals also depends on how common signals are.

**Quick check.** If the alarm rates within each category stay fixed and fraud becomes rarer, what happens to the fraud share among alerts?

::: details Answer
It falls. Expected hits shrink with the fraud group while the legitimate group still generates false alarms.
:::

## Empirical distributions, p-values and the uniform null

### Compare observed and expected cumulative fractions

How much of your sample lies below a given cutoff? In $1,2,2,3$, three of the four values are at or below 2, so the cumulative fraction there is $3/4$. The **empirical CDF** (ECDF) is the step function

$$\hat F(x)=\frac{\#\{x_i\le x\}}{n},$$

where $x_i$ is observation $i$, $x$ is the cutoff and $n$ is the sample size. Include ties at the cutoff. Just below 2 the fraction in the hand example is $1/4$.

Define a helper that returns the sorted values and their ranks divided by the sample size. For a tied value, read the ECDF at the last occurrence, which includes all the ties. The simulated distributions used with this helper are continuous.

```python
def ecdf(sample):
    xs = np.sort(sample)
    return xs, np.arange(1, len(xs) + 1) / len(xs)
```

The returned arrays are coordinates for drawing a staircase. For the hand example the last copy of 2 pairs with $3/4$.

### Turn values into probabilities and back

Under a proposed model, where would each observation rank? Apply the model CDF $F$ to a draw $X$. This **probability integral transform** (PIT) produces $U=F(X)$. If $F$ is continuous and is the true CDF, $U$ is uniform. For instance, the first, second and third quartiles of a continuous model map to $1/4,1/2,3/4$. Count distributions have jumps, so their unadjusted PIT values fall on steps.

You can reverse the calculation to generate data. For an exponential with rate $\lambda$, its CDF is $F(x)=1-e^{-\lambda x}$ for a nonnegative wait $x$. Solve $F(x)=u$ for the wait and obtain $x=-\log(1-u)/\lambda$, where $u$ is a uniform draw. The median corresponds to $u=1/2$, giving $x=\log 2/\lambda$.

Before running the check, decide what counts as a mismatch. A **discrepancy** is a statistic that measures disagreement. The **Kolmogorov–Smirnov (KS) statistic** is the largest absolute gap between the ECDF and the proposed CDF, considering both sides of the sample jumps. The **null hypothesis** specifies the reference scenario, here independent draws from the stated exponential. The **null distribution** describes the discrepancy across repeated samples from that scenario.

A **p-value** is the probability under the null of a discrepancy at least as extreme as the observed one. For a gap, more extreme means larger. If four simulated gaps are $0.1,0.2,0.3,0.4$ and yours is $0.3$, two simulated gaps reach or exceed yours. That tail count tells you how unusual the gap is under the model. To assign probabilities to competing models you would need additional assumptions.

Generate exponential waits using the inverse formula. `np.log1p(-u)` evaluates $\log(1-u)$ accurately even for small $u$. `stats.kstest` compares the cumulative curves, using a fixed exponential reference with starting point zero and scale $1/2$.

```python
# Inverse transform: if U is uniform on (0, 1), then -log(1 - U)/rate is exponential
u = rng.random(50_000)
x_inv = -np.log1p(-u) / 2.0
print("inverse-transform sample vs Exp(rate 2): KS p-value %.3f, mean %.4f (theory 0.5)" % (stats.kstest(x_inv, "expon", args=(0, 0.5)).pvalue, x_inv.mean()))
```

The KS p-value is 0.246, so gaps this large are ordinary under the reference. The simulated mean is 0.5015, close to the model mean of $1/2$. These are checks on two different features, the cumulative shape and the average wait.

### How far can the entire ECDF wander?

The **Dvoretzky–Kiefer–Wolfowitz (DKW) band** bounds the ECDF error simultaneously over all cutoffs for independent observations from the same distribution. A band with target probability $1-\alpha$ allows error up to

$$\epsilon=\sqrt{\frac{\log(2/\alpha)}{2n}},$$

where $n$ is sample size and $\alpha$ is the allowed probability that the band misses somewhere. A band can have a high probability of containing the true CDF at one cutoff and still miss somewhere across the whole curve. DKW controls the latter event.

Compute the half-width and repeat the same sample experiment. Read the last percentage as the fraction for which the checked points were inside the band.

```python
# The DKW band: with probability 95% the ECDF stays within eps of the truth everywhere
n20 = 20
eps = np.sqrt(np.log(2 / 0.05) / (2 * n20))
inside = np.mean([np.max(np.abs(ecdf(d)[1] - stats.expon.cdf(ecdf(d)[0]))) < eps for d in rng.exponential(1, (4000, n20))])
print("DKW half-width for n = 20: %.3f;  the right edges stayed inside in %.1f%% of 4000 samples" % (eps, 100 * inside))
```

The half-width is 0.304 and the printed fraction is 97.5%. The code checks the ECDF at the right side of each jump only. The gap just before a jump can be larger, so this percentage cannot verify the simultaneous guarantee. [Chapter 5](05-goodness-of-fit-2.html) compares both edges.

::: details Going deeper
A simultaneous check can use the same sorted values with two sets of fractions. Compare the model CDF at the $i$th sorted value to $(i-1)/n$ just before that jump and $i/n$ just after it for continuous samples. Between jumps the ECDF is constant and the CDF is monotone, so the extremes of the difference occur at the edges.
:::

Now apply the PIT forward. Use the same sample for a matching exponential and one with a faster rate. The exponential CDF expects scale, so pass the reciprocal of each rate.

```python
# PIT: apply the model's CDF to the data. Right model -> uniform. Wrong model -> not.
data = rng.exponential(1.0, 5000)
pit_right, pit_wrong = stats.expon.cdf(data, scale=1.0), stats.expon.cdf(data, scale=1 / 1.4)
print("PIT KS p-values: right model %.3f, wrong rate (1.4 instead of 1) %.1e" % (stats.kstest(pit_right, "uniform").pvalue, stats.kstest(pit_wrong, "uniform").pvalue))
```

| Rate used in PIT | KS p-value against uniform |
|---|---:|
| True rate, 1 | 0.175 |
| Faster rate, 1.4 | $2.6\times10^{-81}$ |

A faster model assigns higher cumulative probabilities to the same waits. If you estimate the rate from these same waits, the reference distribution for the test must account for that fitting step.

Plot the ECDF and its comparison band, then the two PIT histograms. Each histogram counts how many transformed values land in each probability interval.

```python hide
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.2))
d20 = rng.exponential(1, n20)
xs_, ys_ = ecdf(d20)
grid = np.linspace(0, 4, 300)
axs[0].step(xs_, ys_, where="post", color=C.blue, label="ECDF, n = 20")
axs[0].plot(grid, stats.expon.cdf(grid), color=C.ink, lw=1.2, label="true CDF")
axs[0].fill_between(grid, np.clip(stats.expon.cdf(grid) - eps, 0, 1), np.clip(stats.expon.cdf(grid) + eps, 0, 1), color=C.blue, alpha=0.15, label="95% band")
axs[0].set_xlabel("waiting time x (s)"); axs[0].set_ylabel("cumulative probability")
axs[0].set_ylim(0, 1.05); axs[0].set_title("ECDF inside its band"); axs[0].legend(fontsize=7, loc="lower right")
for ax, v, t in [(axs[1], pit_right, "Right model: flat"), (axs[2], pit_wrong, "Wrong rate: tilted")]:
    ax.hist(v, bins=10, range=(0, 1), color=C.blue if v is pit_right else C.orange, edgecolor="white")
    ax.axhline(500, color=C.ink, lw=1, ls="--")
    ax.set_xlabel("PIT value F(x)"); ax.set_title(t); ax.set_ylim(0, 1100)
axs[1].set_ylabel("count of 5000")
plt.show()
```

Compare the PIT panels. In the faster model, more transformed values are near one. This locates a direction of disagreement that the KS p-value alone cannot show.

**Quick check.** If the model rate is too low, which direction do PIT values move?

::: details Answer
Toward zero. For a given positive wait $x$, lowering the rate lowers $1-e^{-\lambda x}$.
:::

### Would background alone give this count?

Use the upper tail for a search in which only excesses count as evidence against background. For 9 observed events and expected background 3.2, compute $P(N\geq9)$ under the Poisson background law, where $N$ is the random count. The survival function is strict, so ask SciPy for $P(N>8)$.

For an exchangeable observed score and simulated null scores, meaning their joint distribution is unchanged by reordering, use the Monte Carlo p-value

$$p_{\mathrm{MC}}=\frac{1+\#\{T_b\geq T_{\mathrm{obs}}\}}{1+B}.$$

Here $T_{\mathrm{obs}}$ is the observed discrepancy, $T_b$ is the discrepancy from repeat $b$ and $B$ is the number of simulations. Include ties and give the observation its own place in the ranking. The four gaps above would give $(1+2)/(1+4)=3/5$. The adjustment also gives a finite resolution of $1/(B+1)$.

Compute the exact survival probability and estimate it by counting simulated values at or above the observation. The printed standard error measures the variation from using finitely many simulations.

```python
# 1. A counting experiment: background expectation 3.2 events, 9 observed
bkg, obs = 3.2, 9
p_exact = stats.poisson.sf(obs - 1, bkg)
sims = rng.poisson(bkg, 1_000_000)
p_mc = (1 + np.sum(sims >= obs)) / (1 + len(sims))
print("P(N >= 9 | 3.2): exact %.5f, Monte Carlo %.5f +- %.5f" % (p_exact, p_mc, np.sqrt(p_exact * (1 - p_exact) / len(sims))))
```

| Upper tail for 9 or more events | Value |
|---|---:|
| Exact | 0.00571 |
| Monte Carlo | 0.00556 |
| Standard error of the simulation estimate | 0.00008 |

The tail probability is about 0.6%, equivalent to roughly $2.5$ standard deviations in the upper tail of a standard normal. This calculation applies to a single specified search. If you examined 20 locations and reported the largest excess, use the distribution of the largest excess from repeating that whole search.

### How often will your test raise a false alarm?

The **significance level** is the target upper bound on the chance of rejecting a true null. To check that a rule achieves its target, repeat the entire testing procedure with data generated under the null. For an exact continuous null reference the p-values are uniform, so the probability of going below any specified cutoff equals that cutoff. Integer counts and Monte Carlo ranks give stepped p-values. A **conservative test** stays at or below the target false rejection probability, even with steps.

First simulate the **z test**, which measures the sample mean in standard error units under a known normal model. Multiply each mean by 5 because its standard error is $1/\sqrt{25}$. Use both tails by doubling the upper-tail probability of the absolute score.

```python
# 2. The drill. Run many experiments in which the null hypothesis is TRUE and collect their p-values.
n_exp = 20_000
# (a) z test of "mean = 0" on 25 normal values, exact null distribution
z = rng.normal(0, 1, (n_exp, 25)).mean(1) * 5
p_a = 2 * stats.norm.sf(np.abs(z))
```

This block leaves one p-value per experiment in `p_a`. The next blocks will compare these with p-values from tests that use different reference distributions.

For the next test, absolute skewness measures how far the sample departs from symmetry in either direction. Simulate its null distribution from normal samples. In the sorted reference, `np.searchsorted(..., side="left")` finds the first place the observed score could go. All entries at that position or later count toward the tail, including ties. The `lambda` expression defines a short function of the observed score.

```python
# (b) |skewness| of 30 values as the discrepancy, null distribution found by simulation
null_stat = np.abs(stats.skew(rng.normal(0, 1, (100_000, 30)), axis=1))
null_sorted = np.sort(null_stat)
mc_p = lambda t: (1 + (len(null_sorted) - np.searchsorted(null_sorted, t, side="left"))) / (1 + len(null_sorted))
p_b = mc_p(np.abs(stats.skew(rng.normal(0, 1, (n_exp, 30)), axis=1)))
```

The array `p_b` holds the results for newly simulated normal samples. It applies the reference built from the earlier, separate set of normal draws.

Now apply the skewness test to exponential samples instead. **Power** is the probability of rejecting under a specified alternative, here exponential data with the stated sample size. Also run the count test under its Poisson null and print the comparison across all four settings.

```python
# (c) the same test when the data are NOT normal (exponential)
p_c = mc_p(np.abs(stats.skew(rng.exponential(1, (n_exp, 30)), axis=1)))
# (d) the Poisson counting test above, with no signal present
p_d = stats.poisson.sf(rng.poisson(bkg, n_exp) - 1, bkg)
rows = {"(a) z test, exact null": p_a, "(b) |skew|, simulated null": p_b, "(c) |skew|, exponential data": p_c, "(d) Poisson count, no signal": p_d}
print(pd.DataFrame({k: {"P(p<0.05)": np.mean(v < 0.05), "P(p<0.5)": np.mean(v < 0.5), "KS vs uniform": stats.kstest(v, "uniform").statistic} for k, v in rows.items()}).T.round(3))
```

| Simulation setting | Fraction below 0.05 | Fraction below 0.5 | KS distance from uniform |
|---|---:|---:|---:|
| Normal data, exact z reference | 0.050 | 0.504 | 0.008 |
| Normal data, simulated skewness reference | 0.052 | 0.494 | 0.007 |
| Exponential data, same skewness reference | 0.881 | 0.997 | 0.842 |
| Poisson counts, exact count reference | 0.047 | 0.404 | 0.216 |

The first two rows come close to the target false rejection rate. The third row measures power and depends on this particular alternative. The fourth illustrates why the check is about rejection rates as well as histogram shape.

Plot the four sets of p-values. The dashed line is the uniform density for comparison.

```python hide
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8))
cols = [C.blue, C.aqua, C.orange, C.violet]
titles = ["(a) z test, true null: flat", "(b) simulated null, true null: flat", "(c) skewed data: piles up near 0", "(d) discrete counts: not flat"]
for ax, (k, v), col, t in zip(axs.flat, rows.items(), cols, titles):
    ax.hist(v, bins=20, range=(0, 1), density=True, color=col, edgecolor="white")
    ax.axhline(1, color=C.ink, lw=1, ls="--")
    ax.set_title(t, fontsize=10)
for ax in axs[1]:
    ax.set_xlabel("p-value")
for ax in axs[:, 0]:
    ax.set_ylabel("density")
plt.show()
```

Notice how the discrete reference leaves empty bins even under the correct null. In the alternative panel the concentration near zero reflects the tendency of the skewness score to flag these exponential samples. [Chapters 4](04-goodness-of-fit-1.html) and [5](05-goodness-of-fit-2.html) use this same repeated-experiment check for goodness-of-fit tests, which assess a model's agreement with data.

**Quick check.** Would a null rejection fraction below the target, by itself, tell you the test has high power?

::: details Answer
Power is measured under an alternative. A rule that practically never rejects can have a low false rejection rate and low power at the same time.
:::

## Maximum likelihood, censoring and the bootstrap

### Estimate a rate from complete waits

Suppose you watch three independent events complete after $1,2,3$ seconds. A higher rate gives more short waits and fewer long ones. Which rate best supports these observations? For each candidate rate $\lambda$, multiply the densities at the observed waits. This expression as a function of $\lambda$ is the **likelihood**. For discrete data use probability masses instead of densities. The **maximum likelihood estimate** (MLE) is the parameter value that maximises the likelihood.

The exponential density at wait $t_i$ is $\lambda e^{-\lambda t_i}$. For $n$ complete waits, the log-likelihood, the natural logarithm of that product, is

$$\ell(\lambda)=n\log\lambda-\lambda\sum_i t_i.$$

It is maximised where its slope $n/\lambda-\sum_i t_i$ is zero. Thus $\hat\lambda=n/\sum_i t_i=1/\bar t$. For the three waits above, that is $3/(1+2+3)=1/2$ per second.

The estimate is **consistent**, meaning it approaches its target as the sample grows, by the law of large numbers for $\bar t$. It can still be [biased](01-python-for-julia-users.html) at a fixed sample size. In this case taking a reciprocal makes unusually short sample means particularly influential. Compare the usual estimator with the correction $(n-1)/\sum_i t_i$ for complete exponential waits.

```python
# Maximum likelihood for an exponential: lambda_hat = 1 / mean. It is biased for small n.
lam_true, n10 = 2.0, 10
est = 1 / rng.exponential(1 / lam_true, (200_000, n10)).mean(1)
print("n = 10: mean of lambda_hat %.3f; theory lam * n/(n-1) = %.3f; corrected (n-1)/sum(t): %.3f"
      % (est.mean(), lam_true * n10 / (n10 - 1), (est * (n10 - 1) / n10).mean()))
```

| Rate estimate or reference at sample size 10 | Value |
|---|---:|
| Average of the usual estimate | 2.220 |
| Its theoretical expectation $\lambda n/(n-1)$ | 2.222 |
| Average after correction | 1.998 |
| True rate | 2.000 |

### Keep the information from survivors

Suppose two nuclei decay at 1 and 2 seconds, and two more are still intact when you stop at 3 seconds. **Right censoring** means the event time is known only to exceed the end of its follow-up. Each survivor contributes 3 seconds at risk. The **exposure** is the total observed time at risk, $1+2+3+3=9$ seconds, and there are two decays.

An observed decay at time $t_i$ contributes its density. A survivor at the cutoff $T$ contributes the survival probability $e^{-\lambda T}$. If $d$ is the number of decays and $S=\sum_i\min(t_i,T)$ is total exposure, the log-likelihood is

$$\ell(\lambda)=d\log\lambda-\lambda S.$$

For $d>0$ the maximiser is $\hat\lambda=d/S$, or $2/9$ per second in the example. It counts the information about the rate from every observed second, while counting only real decays as events.

In the simulation you follow 300 nuclei for up to 8 seconds. Their half-life is 5 seconds. `np.minimum(t, T)` clips each true decay time at the cutoff, and `event` records which nuclei decayed by then. Compare the two shortcuts with the estimate that uses exposure.

```python
# Radioactive decay observed for a limited time. Half-life 5 s, 300 nuclei, watched for T = 8 s.
lam0, N0, T = np.log(2) / 5, 300, 8.0
def experiment(rng):
    t = rng.exponential(1 / lam0, N0)
    event = t <= T
    return np.minimum(t, T), event          # a nucleus still intact at T is censored at T

def estimators(t, event):
    return {"mean of observed times": 1 / t.mean(), "drop the survivors": 1 / t[event].mean(), "MLE: decays / exposure": event.sum() / t.sum()}

sims = pd.DataFrame([estimators(*experiment(rng)) for _ in range(4000)])
print("true lambda = %.4f /s (half-life 5.00 s)" % lam0)
print(pd.DataFrame({"mean": sims.mean(), "sd": sims.std(), "half-life from mean (s)": np.log(2) / sims.mean()}).round(4))
```

| Estimator | Mean rate (1/s) | SD (1/s) | Half-life from mean rate (s) |
|---|---:|---:|---:|
| Treat survivors as decays at cutoff | 0.2070 | 0.0072 | 3.3491 |
| Drop survivors | 0.3059 | 0.0147 | 2.2660 |
| Count decays and use all exposure | 0.1387 | 0.0100 | 4.9964 |

The true rate is 0.1386 per second. The first shortcut invents events at the cutoff. The second keeps only the quicker decays. In a portfolio of loans, **default** means failure to meet the loan's payment obligations under its default rule. A loan still current at the reporting date can contribute observed time at risk to a time-to-default model in the same way. The analogy stops at the constant-rate assumption, which needs evidence for actual loans.

**Quick check.** What changes if one more nucleus survives to the cutoff?

::: details Answer
Add its full observed time to exposure. The event count stays the same, so the estimated rate decreases if there were observed decays.
:::

### Check an interval by repeating the experiment

A **confidence interval** is a range from a procedure designed to contain the true parameter at a stated long-run rate. **Coverage** is the probability of that event. For example, if the fixed target is $0.20$ and repeated data give intervals $(0.10,0.30)$, $(0.21,0.31)$ and $(0.15,0.22)$, the observed coverage is $2/3$. After one experiment you have one interval. The coverage statement refers to the procedure over repeats.

A **Wald interval** adds and subtracts a multiple of the estimated standard error around $\hat\lambda$. Here the estimated standard error is $\hat\lambda/\sqrt d$. A **likelihood-ratio interval** retains candidate rates whose log-likelihood drops from the maximum by no more than a chosen amount. A **likelihood ratio** compares how strongly two parameter values support the observations. Taking its logarithm turns the ratio into a difference of log-likelihoods.

The **chi-square distribution** with $\nu$ degrees of freedom describes the sum of squares of $\nu$ independent standard normal variables. Here the large-sample reference uses one degree of freedom because one rate is being tested. For a 95% likelihood-ratio interval keep rates with $2[\ell(\hat\lambda)-\ell(\lambda)]\leq\chi^2_{1,0.95}$, where the right side is the 95th percentile. Equivalently the allowed log-likelihood drop is about 1.92. For a 95% Wald interval the standard normal multiplier is about 1.96.

Define the two procedures. `.ppf()` goes from a cumulative probability to its quantile. `brentq` finds a rate at which the log-likelihood reaches the cutoff by searching each side of the peak.

```python
# Likelihood for one experiment; the censored exponential log-likelihood is d log(lam) - lam * total exposure
from scipy.optimize import brentq
def interval(d, S, level=0.95):
    ll = lambda lam: d * np.log(lam) - lam * S
    lam_hat = d / S
    crit = ll(lam_hat) - stats.chi2.ppf(level, 1) / 2
    lo = brentq(lambda l: ll(l) - crit, lam_hat / 5, lam_hat)
    hi = brentq(lambda l: ll(l) - crit, lam_hat, lam_hat * 5)
    se = lam_hat / np.sqrt(d)
    zq = stats.norm.ppf(0.5 + level / 2)
    return (lo, hi), (lam_hat - zq * se, lam_hat + zq * se)
```

The helper returns two pairs of rates. The likelihood-ratio endpoints need not sit equally far from the estimate because the likelihood can be asymmetric.

::: details Going deeper
The brackets in this example suit its simulated event counts. With no events, the maximum is at zero and these formulas and brackets require different handling. The chi-square cutoff is itself an approximation, so even a likelihood-ratio interval needs a coverage check in sparse settings.
:::

Use a separate seeded generator for one example and print the observed count, exposure, estimate and both intervals.

```python
t1, e1 = experiment(np.random.default_rng(11))
(lr_lo, lr_hi), (w_lo, w_hi) = interval(e1.sum(), t1.sum())
print("one experiment: %d decays among 300, exposure %.0f s, lambda_hat = %.4f" % (e1.sum(), t1.sum(), e1.sum() / t1.sum()))
print("95%% interval: likelihood ratio (%.4f, %.4f), Wald (%.4f, %.4f)" % (lr_lo, lr_hi, w_lo, w_hi))
```

| One experiment | Value |
|---|---:|
| Decays among 300 nuclei | 208 |
| Total exposure (s) | 1,398 |
| Estimated rate (1/s) | 0.1488 |
| Likelihood-ratio interval (1/s) | (0.1295, 0.1699) |
| Wald interval (1/s) | (0.1286, 0.1690) |

Now repeat the experiment. The nested comprehension makes one row of two true-or-false results per experiment. Taking `.mean(0)` down the rows gives the fraction of intervals that contain the true rate for each method.

```python
cover = np.array([[lo <= lam0 <= hi for (lo, hi) in interval(e.sum(), t.sum())] for t, e in (experiment(rng) for _ in range(4000))])
print("coverage over 4000 experiments: likelihood ratio %.3f, Wald %.3f" % tuple(cover.mean(0)))
```

Both procedures cover in 95.2% of the simulated experiments. With many observed decays the likelihood near its peak can be close to quadratic, giving intervals similar to the Wald approximation. With as few as five decays, check coverage again before relying on either method. The likelihood-ratio interval can follow an asymmetric likelihood, while a Wald interval can even extend to negative rates.

### Resample the measured masses

How much could the median mass in the CMS window move if you collected another sample? The **bootstrap** estimates sampling variation by drawing new samples from the observed values with replacement. Each draw can pick any original observation, even one already picked. From $1,2,3$, one resample could be $1,1,3$, with median 1 instead of 2. Keep the resample size equal to the original size.

Repeat the calculation and take the middle part of the resulting estimates. A **percentile bootstrap interval** at level 95% uses the 2.5th and 97.5th percentiles of those estimates. The uncertainty here is for the median of the selected events.

Convert the window to an array, draw with `rng.choice`, and compute a median per resample. `np.percentile` takes probabilities on a scale from zero to a hundred.

```python
# The bootstrap on real data: the J/psi mass from the median of the dimuon mass near the peak
w = window.values
boot = np.array([np.median(rng.choice(w, len(w))) for _ in range(5000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print("median of %d events: %.4f GeV; bootstrap 95%% interval (%.4f, %.4f), sd %.4f GeV" % (len(w), np.median(w), lo, hi, boot.std()))
```

| Median calculation for the selected mass window | Value |
|---|---:|
| Observed median (GeV) | 3.0922 |
| 95% percentile interval (GeV) | (3.0913, 3.0931) |
| Bootstrap standard deviation (GeV) | 0.0005 |

Check the same interval procedure in a model where you know the median. For exponential waits of scale one, solving $1-e^{-x}=1/2$ gives median $\log 2$. For each new sample, form a bootstrap interval and check whether it contains that value.

```python
# Does the percentile bootstrap deserve trust? Samples of 40 exponentials, true median ln 2
cov = 0
for _ in range(1000):
    smp = rng.exponential(1, 40)
    bs = np.median(rng.choice(smp, (500, 40)), axis=1)
    cov += np.percentile(bs, 2.5) <= np.log(2) <= np.percentile(bs, 97.5)
print("coverage of the 95%% bootstrap interval for the median, n = 40: %.3f" % (cov / 1000))
```

For samples of size 40 the simulated interval covers in 94.2% of repeats, close to the 95% target in this setting. Coverage can be worse in smaller samples or with statistics like the maximum. Resampling cannot generate an observation above the original maximum.

Plot the decay log-likelihood and the distribution of resampled medians. The line on the mass panel gives the Particle Data Group (PDG) reference mass.

```python hide
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
lg = np.linspace(0.08, 0.2, 300)
d1, S1 = e1.sum(), t1.sum()
ll = d1 * np.log(lg) - lg * S1
axs[0].plot(lg, ll - ll.max(), color=C.blue)
axs[0].axhline(-stats.chi2.ppf(0.95, 1) / 2, color=C.muted, lw=1, ls="--")
axs[0].axvline(lam0, color=C.orange, lw=1.2, label="true value")
axs[0].axvspan(lr_lo, lr_hi, color=C.blue, alpha=0.12, label="95% interval")
axs[0].set_xlabel("decay constant lambda (1/s)"); axs[0].set_ylabel("log-likelihood minus its maximum")
axs[0].set_title("Likelihood, censored decay"); axs[0].legend(fontsize=8, loc="lower center"); axs[0].set_ylim(-4, 0.3)
axs[1].hist(boot, bins=np.arange(3.0900, 3.0975, 0.0002), color=C.aqua, edgecolor="white")
axs[1].axvline(3.0969, color=C.red, lw=1.5, label="PDG J/psi mass 3.0969")
axs[1].set_xlabel("median mass in the 2.9 to 3.3 GeV window (GeV)"); axs[1].set_ylabel("bootstrap replicates")
axs[1].set_title("Bootstrap sd 0.0005; PDG is 0.0047 away"); axs[1].legend(fontsize=8, loc="upper left")
plt.show()
```

Look for the likelihood crossing the horizontal cutoff on both sides of the peak. In the mass panel, the PDG reference of 3.0969 GeV sits 0.0047 GeV above the observed median. That is roughly nine bootstrap standard deviations. The histogram measures the precision of the window median. A sloping background changes that median, so identifying it with the resonance mass can introduce a discrepancy much larger than the sampling uncertainty. [Chapter 6](06-cern-find-a-particle.html) fits the peak and the background together.

**Quick check.** If you collect more events and the window median becomes more precise, must it approach the resonance mass?

::: details Answer
It approaches the median of the selected distribution. Where background shifts that distribution, collecting more data can make the median more precise while the gap to the resonance mass remains.
:::

### Before the exercises

Simulate whole experiments to measure how a statistic varies. Count hits and false alarms before conditioning on alerts. Compare a test with its own null reference. Keep the exposure from survivors. Check interval coverage against a known target when you can simulate repeats.

| If you see this | Use this |
|---|---|
| A rare condition and an imperfect alarm | A table of expected hits and false alarms |
| An unusually large score under a specified model | An inclusive upper-tail p-value |
| Sample fractions up to a cutoff | The ECDF, including ties |
| Follow-up ends before some events happen | Event counts and observed exposure |
| Sampling uncertainty of a window median | A percentile bootstrap of the selected observations |

## Exercises

Implement each function in its stub, then run the check to see which properties it tests. Read the folded solution after trying the checks.

### 2.1 Count the simulated tail

Return the Monte Carlo p-value when large statistics are extreme. The final check uses simulated continuous scores. The rank p-values from a finite set of draws are stepped, so it checks approximate agreement at the specified cutoff.

```python exercise=2.1
def mc_pvalue(observed, null_stats):
    """Monte Carlo p-value for a statistic where large means extreme: (1 + #{null >= observed}) / (1 + N)."""
    raise NotImplementedError
```
```python check=2.1
null = np.arange(1, 101)
assert abs(mc_pvalue(96, null) - 6 / 101) < 1e-12, "96 or more: 5 null values (96..100), so (1 + 5)/(1 + 100)"
assert abs(mc_pvalue(1000, null) - 1 / 101) < 1e-12, "never exactly zero: the observed data count as one outcome"
assert mc_pvalue(0, null) == 1.0, "everything is at least as extreme as 0"
r = np.random.default_rng(0)
p = np.array([mc_pvalue(t, r.normal(size=999)) for t in r.normal(size=3000)])
assert abs(np.mean(p <= 0.05) - 0.05) < 0.012, "under the null the p-values must be uniform: P(p <= 0.05) = 0.05"
print("2.1 correct")
```
```python solution=2.1
def mc_pvalue(observed, null_stats):
    null_stats = np.asarray(null_stats)
    return (1 + np.sum(null_stats >= observed)) / (1 + len(null_stats))
```

A score larger than every simulated value still gets a positive p-value from its own place in the ranking.

### 2.2 Find the fraud share among alarms

Return the conditional probability for either a scalar base rate or an array of base rates. Work with fractions of all transactions first, then divide by the fraction that raises an alarm.

```python exercise=2.2
def p_fraud_given_alarm(prevalence, sensitivity, false_alarm_rate):
    """P(fraud | alarm) by Bayes' theorem. Must work with numpy arrays for prevalence."""
    raise NotImplementedError
```
```python check=2.2
assert abs(p_fraud_given_alarm(0.005, 0.9, 0.03) - 0.1310) < 5e-4, "0.5% base rate, 90% sensitivity, 3% false alarms gives about 13.1%"
assert abs(p_fraud_given_alarm(0.5, 0.9, 0.1) - 0.9) < 1e-9, "with equal priors it is sens / (sens + fpr)"
v = np.asarray(p_fraud_given_alarm(np.array([0.001, 0.01, 0.1]), 0.9, 0.03))
assert v.shape == (3,) and np.all(np.diff(v) > 0), "more fraud in the base means more of the alarms are fraud"
r = np.random.default_rng(1); f = r.random(400_000) < 0.02
a = np.where(f, r.random(400_000) < 0.8, r.random(400_000) < 0.05)
assert abs(f[a].mean() - p_fraud_given_alarm(0.02, 0.8, 0.05)) < 0.01, "agrees with a simulation"
print("2.2 correct")
```
```python solution=2.2
def p_fraud_given_alarm(prevalence, sensitivity, false_alarm_rate):
    prevalence = np.asarray(prevalence, float)
    hit = sensitivity * prevalence
    return hit / (hit + false_alarm_rate * (1 - prevalence))
```

The two groups in the denominator account for every alarm. The array check confirms that each base rate produces its own answer.

### 2.3 Estimate a censored exponential rate

Use all observed times and count only the rows where an event occurred. The simulation assertion checks that average bias is small at the given sample size. Its message says “unbiased,” but the check does not establish exact unbiasedness.

```python exercise=2.3
def censored_exp_rate(t, event):
    """MLE of the rate of an exponential when event[i] is False for observations censored at time t[i]."""
    raise NotImplementedError
```
```python check=2.3
assert abs(censored_exp_rate([1, 2, 3, 3], [True, True, False, False]) - 2 / 9) < 1e-12, "2 events over 9 units of exposure"
r = np.random.default_rng(4)
est = []
for _ in range(300):
    tt = r.exponential(1 / 0.3, 200); ev = tt <= 5
    est.append(censored_exp_rate(np.minimum(tt, 5), ev))
est = np.array(est)
assert abs(est.mean() - 0.3) < 0.01, "should be unbiased for 200 observations: mean %.4f" % est.mean()
assert abs(censored_exp_rate(np.array([2.0, 4.0]), np.array([1, 1])) - 1 / 3) < 1e-12, "no censoring: 1 / mean"
print("2.3 correct")
```
```python solution=2.3
def censored_exp_rate(t, event):
    t, event = np.asarray(t, float), np.asarray(event, bool)
    return event.sum() / t.sum()
```

With all flags true, the estimate reduces to the reciprocal of the mean observed time.

### 2.4 Find a percentile bootstrap interval

Generate `B` resamples with the supplied seed. Apply the passed function `stat` once per resample and cut off equal fractions of the results from each tail.

```python exercise=2.4
def bootstrap_ci(x, stat, B=2000, level=0.95, seed=0):
    """Percentile bootstrap interval (lo, hi) of stat(x): resample x with replacement B times."""
    raise NotImplementedError
```
```python check=2.4
r = np.random.default_rng(7)
x = r.normal(5, 2, 200)
lo, hi = bootstrap_ci(x, np.mean)
se = x.std(ddof=1) / np.sqrt(200)
assert lo < x.mean() < hi, "the interval contains the estimate"
assert abs((hi - lo) - 2 * 1.96 * se) < 0.15 * 2 * 1.96 * se, "for a mean the width should match the textbook 3.92 se"
lo5, hi5 = bootstrap_ci(x, np.mean, level=0.5)
assert (hi5 - lo5) < 0.5 * (hi - lo), "a 50% interval is much narrower"
l1, h1 = bootstrap_ci(x, np.median, seed=3); l2, h2 = bootstrap_ci(x, np.median, seed=3)
assert (l1, h1) == (l2, h2), "the seed must make it reproducible"
print("2.4 correct")
```
```python solution=2.4
def bootstrap_ci(x, stat, B=2000, level=0.95, seed=0):
    x = np.asarray(x)
    r = np.random.default_rng(seed)
    vals = np.array([stat(r.choice(x, len(x))) for _ in range(B)])
    a = (1 - level) / 2
    return tuple(np.percentile(vals, [100 * a, 100 * (1 - a)]))
```

A lower confidence level keeps a smaller central fraction of the resampled statistics, so its interval narrows.

### 2.5 Evaluate the ECDF

Return the fraction of the sample at or below each requested cutoff. Accept either a scalar or an array of cutoffs. If you sort first, ask for the insertion point to the right of any ties.

```python exercise=2.5
def ecdf_at(sample, t):
    """Empirical CDF of `sample` evaluated at each value of t (array or scalar): the fraction of sample values <= t."""
    raise NotImplementedError
```
```python check=2.5
got = np.asarray(ecdf_at([1, 2, 2, 3], np.array([0, 1, 2, 2.5, 3, 4])))
assert np.allclose(got, [0, .25, .75, .75, 1, 1]), "the step function must jump at each observation, and include ties: got %s" % got
assert abs(float(ecdf_at(np.random.default_rng(0).normal(size=100_000), 0.0)) - 0.5) < 0.01, "a normal sample has ECDF 0.5 at zero"
print("2.5 correct")
```
```python solution=2.5
def ecdf_at(sample, t):
    xs = np.sort(np.asarray(sample))
    return np.searchsorted(xs, t, side="right") / len(xs)
```

At a repeated value the ECDF includes all observations equal to the cutoff. Between observations it stays constant.

## What a company would ask

**“Our fraud model alerts on 2% of transactions. Is that good?”** Ask how common fraud is, how sensitive the rule is and how much a review costs. Report expected true alerts and reviews per fraud caught across plausible base rates. Use transactions with verified outcomes to check your assumptions before using the figures to set staffing.

**“How long do our customers stay with us?”** Tenure is time as a customer. Customers still active when follow-up ends contribute censored tenure. Deliver a survival curve, the fraction expected to remain active at each duration, with uncertainty. Kaplan–Meier estimates this curve by reducing survival at each departure according to the proportion departing among those still at risk. Compare with the average tenure among departed customers so the team can see the effect of excluding active customers.

**“We measured a 3% lift in an A/B test. Is it real?”** An A/B test randomly assigns people to two versions. Lift is improvement against a baseline, so ask whether this means percentage points or a relative percentage. Give an interval for the change and use a **permutation test** for a null of no treatment effect by reassigning labels according to the original randomisation rule. Check the false rejection rate with simulated experiments with no true lift. [Chapter 10](10-experiments.html) works through an experiment.

## Interview

**What can make p-values nonuniform when the null is true?**

::: details Answer
A discrete score can yield a stepped distribution with valid conservative rejection rates. In the Poisson example, 4.7% fell below 0.05. If rejection is more frequent than the target, inspect whether the reference accounts for fitting parameters and for dependencies among observations. [Chapter 5](05-goodness-of-fit-2.html) shows how fitting changes the reference.
:::

**Why does the Cauchy mean fail to settle, and what would you use instead?**

::: details Answer
The Cauchy distribution lacks an expectation and the average has the same law as one draw. Estimate its centre with a median or a fitted location parameter. A QQ plot pairs sample and model quantiles so you can see whether the sample tails stretch farther than the proposed model predicts.
:::

**You watch 300 components for 8 hours and 92 are still working. How do you estimate the failure rate?**

::: details Answer
You observed $300-92=208$ failures. Under an exponential lifetime model divide that count by the sum of the observed failure times plus $92\times8$ component-hours for the survivors. You still need the failure times to calculate the rate. Report uncertainty from an interval procedure suited to the amount of follow-up and the number of failures.
:::

## Take it further

Replace the exponential lifetime with a Weibull model. Its **hazard**, the instantaneous event rate among those still at risk, can rise or fall over time. Fit both models to each censored sample and compare their maximum likelihoods. How often does a likelihood-ratio test reject the exponential when it generated the observations? How often does it reject when the Weibull shape is 1.5? Vary the number of nuclei and compare the rejection fractions at a common significance level.

- Bradley Efron and Robert Tibshirani, *An Introduction to the Bootstrap*, Chapman and Hall, 1993.
- Larry Wasserman, *All of Statistics*, Springer, 2004, for the bootstrap, likelihood and the DKW inequality.
- Glen Cowan, *Statistical Data Analysis*, Oxford University Press, 1998, for a physics treatment of statistical inference.
