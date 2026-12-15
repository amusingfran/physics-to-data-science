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

Two people bring you a number. A fraud analyst says the alarm "catches 90% of fraud", and wants a team of ten to chase every alarm. An experimentalist saw 9 events where the background predicts 3.2, and wants to know whether to call it a discovery. Each number is only half an answer. How many alarms will be false? How often would background alone give 9 or more?

Algebra answers both in textbook cases and fails the moment a detail changes. A random number generator answers both in every case, and you can use it to check any property you were about to take on trust. The whole chapter has one method: write the model as a few lines of code, run it many times, count. It also ends on the one fact behind every goodness-of-fit test in this course.

## The data

Probability questions need a known truth, so most of this chapter uses data we generate. The real data is the CMS dimuon file from chapter 6, used at the start and the end. One row is a proton collision recorded by the CMS detector in 2011 in which two muons were found, with the pair's invariant mass `m` in GeV. The file has 100 000 collisions from 15 runs.

The dirt: the runs differ a lot in length (603 to 16 867 events, median 7 122) and there is no luminosity column, so counts per run are not comparable and we will not use them. The mass distribution falls steeply with a few narrow peaks. Near 3.1 GeV there is the J/psi resonance, and we use the 2.9 to 3.3 GeV window around it.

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
print("events with 2.9 < m < 3.3 GeV:", len(window), " median %.4f GeV" % window.median())
```

## Random variables, the law of large numbers and the central limit theorem

A random variable is a number produced by a random process. Its expectation is the long-run average and its variance is the long-run mean squared distance from that average. The simplest check is to draw many values and compute both. For a Poisson variable with parameter 4, mean and variance should both be 4.

```python
rng = np.random.default_rng(2)
lam = 4.0
x = rng.poisson(lam, 200_000)
print("Poisson(4): mean %.3f, variance %.3f (both should be 4)" % (x.mean(), x.var()))

# Law of large numbers: running means of an exponential (mean 1) and of a Cauchy
n = 100_000
steps = np.arange(1, n + 1)
paths = {"exponential": rng.exponential(1, (3, n)), "Cauchy": rng.standard_cauchy((3, n))}
rm = {k: np.cumsum(v, axis=1) / steps for k, v in paths.items()}
for k, v in rm.items():
    print(k, "running mean at n = 100, 10 000, 100 000:", [np.round(v[:, i - 1], 2).tolist() for i in (100, 10_000, 100_000)])
```

The **law of large numbers** says the average of $n$ independent draws converges to the expectation. The exponential running means above settle at 1.00 by $n = 10^5$ in all three runs. The Cauchy ones, at -0.78, -4.41 and -1.38, are not converging, and the figure shows why: every so often a draw so large arrives that it drags the average away. The Cauchy distribution has no expectation, so there is nothing to converge to.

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

The **central limit theorem** says more: for a distribution with finite variance, the standardised mean $z = (\bar{x} - \mu)\sqrt{n}/\sigma$ approaches a standard normal. It says nothing about how fast. The table checks it for the exponential, which is skewed. The standard deviation of $z$ is 1.00 at every $n$, as it must be. The skewness is what decays, tracking $2/\sqrt{n}$ (1.96 at $n=1$, 0.64 at 10, 0.18 at 100). The two-sided tail probability beyond 1.96 sits near 0.05 for all $n$ here, but at $n=1$ that is partly luck: the tail is entirely on one side, so look at the skewness before trusting normal tails for a small sample.

```python
# Central limit theorem: standardised mean of n exponential(1) draws
rows = []
for m in [1, 2, 10, 100, 1000]:
    means = rng.exponential(1, (20_000, m)).mean(1)
    z = (means - 1) * np.sqrt(m)
    rows.append({"n": m, "std of z": z.std(), "skewness": stats.skew(z), "theory skew 2/sqrt(n)": 2 / np.sqrt(m),
                 "P(|z|>1.96)": np.mean(np.abs(z) > 1.96)})
print(pd.DataFrame(rows).set_index("n").round(3))

# Where it fails: the spread of the mean of n standard Cauchy draws, measured by the interquartile range
iqr = {m: stats.iqr(rng.standard_cauchy((5000, m)).mean(1)) for m in [1, 10, 1000]}
print("Cauchy, IQR of the mean of n draws:", {k: round(float(v), 2) for k, v in iqr.items()})
```

The last line shows where the theorem fails. The interquartile range of the mean of $n$ standard Cauchy draws is 2.06, 2.07 and 1.96 for $n = 1, 10, 1000$. Averaging a thousand values is no better than taking one.

::: note Physics bridge
A resonance line shape, the Breit-Wigner, is a Cauchy distribution. If you estimate the mass of a resonance by averaging event-by-event values with no background and perfect resolution, you gain nothing from more events. The cure is not a bigger sample but a better estimator: the median, or a fit to the shape, as in chapter 6. Real detectors cut the tails with resolution and acceptance, which is the only reason the average ever worked for you.
:::

## How the standard distributions connect, and Bayes

Four distributions do most of the work in this course, and they are four views of one process. Take $n$ atoms, each of which decays in a short interval with probability $p$. The number of decays is binomial. Make $n$ large and $p$ small with $np = \lambda$ fixed and it is Poisson. Watch one atom, and the waiting time to decay is exponential. Add up many independent counts, or let $\lambda$ be large, and the normal takes over. We verify each link.

```python
# Binomial -> Poisson: n atoms, each decays in the interval with probability lam/n
k = np.arange(0, 80)
tv = {m: 0.5 * np.abs(stats.binom.pmf(k, m, lam / m) - stats.poisson.pmf(k, lam)).sum() for m in [10, 100, 1000, 10_000]}
print("total variation distance, Binomial(n, 4/n) vs Poisson(4):", {m: round(float(v), 4) for m, v in tv.items()})
decays = rng.binomial(1000, 0.004, 100_000)
print("1000 atoms, p = 0.004: mean %.3f, variance %.3f (Poisson would say 4, binomial says %.3f)" % (decays.mean(), decays.var(), 1000 * 0.004 * 0.996))

# Exponential waiting times <-> Poisson counts: a process with rate 3 per second
rate = 3.0
gaps = rng.exponential(1 / rate, 600_000)
times = np.cumsum(gaps)
counts = np.bincount(times[times < 100_000].astype(int))
print("counts per 1 s window: mean %.3f, variance %.3f (rate 3)" % (counts.mean(), counts.var()))
print("P(gap > 0.5) = %.4f;  P(gap > 1.0 | gap > 0.5) = %.4f;  exp(-1.5) = %.4f"
      % ((gaps > 0.5).mean(), (gaps[gaps > 0.5] > 1.0).mean(), np.exp(-1.5)))

# Poisson -> normal for a large mean
print("Poisson(100): P(X <= 90) = %.4f; normal(100, 10) with continuity correction %.4f, without %.4f"
      % (stats.poisson.cdf(90, 100), stats.norm.cdf(90.5, 100, 10), stats.norm.cdf(90, 100, 10)))
```

The binomial-to-Poisson distance falls from 0.127 at $n=10$ to 0.010 at $n=100$ and 0.0001 at $n=10\,000$. The variance of the 1000-atom decay count is 3.963 against the binomial 3.984; Poisson would say 4, a small difference that matters only when $p$ is not small. A process with rate 3 per second gives counts per second with mean 3.000 and variance 3.002, and gaps for which $P(\text{gap} > 0.5) = 0.2230$. Given that you have already waited 0.5 s, the probability to wait another 0.5 s is 0.2240, within noise of $e^{-1.5} = 0.2231$. That is the memoryless property: an atom that has not decayed is no older than a new one. For Poisson(100) the normal approximation needs the continuity correction: 0.1711 with it against the exact 0.1714, and 0.1587 without.

A fraud alarm is a conditional probability problem. The numbers here are assumed for illustration, not measured: 0.5% of transactions are fraud, the alarm fires on 90% of frauds, and also on 3% of honest transactions. Bayes' theorem gives $P(\text{fraud}\mid\text{alarm})$. The simulation does the same thing by counting.

```python
prev, sens, fpr = 0.005, 0.90, 0.03
exact = sens * prev / (sens * prev + fpr * (1 - prev))
N = 2_000_000
fraud = rng.random(N) < prev
alarm = np.where(fraud, rng.random(N) < sens, rng.random(N) < fpr)
print("Bayes: %.4f   simulated: %.4f   (%d alarms, %d of them fraud)" % (exact, fraud[alarm].mean(), alarm.sum(), (alarm & fraud).sum()))

prevs = np.array([0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
curves = {f: sens * prevs / (sens * prevs + f * (1 - prevs)) for f in (0.10, 0.03, 0.01)}
print("share of alarms that are fraud at a 0.5 percent base rate, by false alarm rate:", {f: round(float(v[3]), 3) for f, v in curves.items()})
sim_pts = []
for q in prevs:
    fr = rng.random(400_000) < q
    al = np.where(fr, rng.random(400_000) < sens, rng.random(400_000) < 0.03)
    sim_pts.append(fr[al].mean())
```

Of 68 544 alarms, 9024 were fraud: 13.2%, matching Bayes' 13.1%. A 90% sensitive alarm is wrong about 87% of the time because fraud is rare: per million transactions the 3% false alarms on 995 000 honest ones outnumber the 90% hits on 5000 frauds. The curves show that the base rate matters at least as much as the quality of the alarm. At a 0.5% base rate even a 1% false alarm rate gives only 31% of alarms that are fraud. The same reasoning applies to a screening test and to a $3\sigma$ excess in a search with many places to look.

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

## Empirical distributions, p-values and the uniform null

The empirical CDF (ECDF) of a sample, $\hat{F}(x) = \#\{x_i \le x\}/n$, is the data's own estimate of the distribution. It needs no model. The **probability integral transform** (PIT) is the reason it is useful for testing: if $X$ has continuous CDF $F$, then $U = F(X)$ is uniform on $(0,1)$. Run backwards, it generates samples: $-\log(1-U)/\lambda$ is exponential. Run forwards on data, it tests a model: apply the model's CDF and check that the result is flat.

```python
def ecdf(sample):
    xs = np.sort(sample)
    return xs, np.arange(1, len(xs) + 1) / len(xs)

# Inverse transform: if U is uniform on (0, 1), then -log(1 - U)/rate is exponential
u = rng.random(50_000)
x_inv = -np.log1p(-u) / 2.0
print("inverse-transform sample vs Exp(rate 2): KS p-value %.3f, mean %.4f (theory 0.5)" % (stats.kstest(x_inv, "expon", args=(0, 0.5)).pvalue, x_inv.mean()))

# The DKW band: with probability 95% the ECDF stays within eps of the truth everywhere
n20 = 20
eps = np.sqrt(np.log(2 / 0.05) / (2 * n20))
inside = np.mean([np.max(np.abs(ecdf(d)[1] - stats.expon.cdf(ecdf(d)[0]))) < eps for d in rng.exponential(1, (4000, n20))])
print("DKW half-width for n = 20: %.3f;  the ECDF stayed inside in %.1f%% of 4000 samples" % (eps, 100 * inside))

# PIT: apply the model's CDF to the data. Right model -> uniform. Wrong model -> not.
data = rng.exponential(1.0, 5000)
pit_right, pit_wrong = stats.expon.cdf(data, scale=1.0), stats.expon.cdf(data, scale=1 / 1.4)
print("PIT KS p-values: right model %.3f, wrong rate (1.4 instead of 1) %.1e" % (stats.kstest(pit_right, "uniform").pvalue, stats.kstest(pit_wrong, "uniform").pvalue))
```

The inverse-transform sample passes (KS p-value 0.246, mean 0.5015 against 0.5). The Dvoretzky-Kiefer-Wolfowitz (DKW) band, $\hat F \pm \sqrt{\ln(2/\alpha)/2n}$, has half-width 0.304 at $n = 20$ and the ECDF stayed inside in 97.5% of 4000 samples: the guarantee is "at least 95%", and it is conservative. The PIT histogram shows how a model fails. With the right rate it is flat and the KS p-value is 0.175. With a rate 1.4 instead of 1, the histogram tilts and the p-value is $2.6\times10^{-81}$.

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

A **p-value** is the probability, if the model is true, of a discrepancy at least as large as the one observed. When you cannot compute it, simulate: generate many data sets from the model, compute the same discrepancy on each, and count. The estimate is $(1 + \#\{T^* \ge T\})/(1 + N)$. The 1 in numerator and denominator counts the observed data as one of the possible outcomes, and it keeps the p-value from ever being zero.

The key drill follows. Run many experiments in which the null hypothesis is true. If the test is built correctly, the p-values must be uniform on $(0,1)$: 5% of them below 0.05, 50% below 0.5. A p-value is only a number between 0 and 1 until you know its distribution under the null, and uniformity is the property that makes "p < 0.05" mean "a 5% false alarm rate". Every goodness-of-fit test in chapters 4 and 5 will be checked this way.

```python
# 1. A counting experiment: background expectation 3.2 events, 9 observed
bkg, obs = 3.2, 9
p_exact = stats.poisson.sf(obs - 1, bkg)
sims = rng.poisson(bkg, 1_000_000)
p_mc = (1 + np.sum(sims >= obs)) / (1 + len(sims))
print("P(N >= 9 | 3.2): exact %.5f, Monte Carlo %.5f +- %.5f" % (p_exact, p_mc, np.sqrt(p_exact * (1 - p_exact) / len(sims))))

# 2. The drill. Run many experiments in which the null hypothesis is TRUE and collect their p-values.
n_exp = 20_000
# (a) z test of "mean = 0" on 25 normal values, exact null distribution
z = rng.normal(0, 1, (n_exp, 25)).mean(1) * 5
p_a = 2 * stats.norm.sf(np.abs(z))
# (b) |skewness| of 30 values as the discrepancy, null distribution found by simulation
null_stat = np.abs(stats.skew(rng.normal(0, 1, (100_000, 30)), axis=1))
null_sorted = np.sort(null_stat)
mc_p = lambda t: (1 + (len(null_sorted) - np.searchsorted(null_sorted, t, side="left"))) / (1 + len(null_sorted))
p_b = mc_p(np.abs(stats.skew(rng.normal(0, 1, (n_exp, 30)), axis=1)))
# (c) the same test when the data are NOT normal (exponential)
p_c = mc_p(np.abs(stats.skew(rng.exponential(1, (n_exp, 30)), axis=1)))
# (d) the Poisson counting test above, with no signal present
p_d = stats.poisson.sf(rng.poisson(bkg, n_exp) - 1, bkg)
rows = {"(a) z test, exact null": p_a, "(b) |skew|, simulated null": p_b, "(c) |skew|, exponential data": p_c, "(d) Poisson count, no signal": p_d}
print(pd.DataFrame({k: {"P(p<0.05)": np.mean(v < 0.05), "P(p<0.5)": np.mean(v < 0.5), "KS vs uniform": stats.kstest(v, "uniform").statistic} for k, v in rows.items()}).T.round(3))
```

For the counting experiment, the exact $P(N \ge 9 \mid 3.2) = 0.00571$ and the Monte Carlo estimate from $10^6$ simulations is 0.00556, with a standard error of 0.00008. That is a p-value of 0.6%, a $2.5\sigma$ one-sided effect and not a discovery in physics terms, and certainly not one if you looked in 20 places.

In the table, (a) a z test with an exact null and (b) a test whose null distribution we simulated both give 5.0% and 5.2% of p-values below 0.05, 50.4% and 49.4% below 0.5, and a KS distance from uniform of 0.008 and 0.007, which is what 20 000 draws from a uniform distribution give. Both are valid. In (c) the data are exponential, not normal, and 88.1% of the p-values fall below 0.05: the test has power, and p-values pile up near zero as the discrepancy appears. In (d) the Poisson count with no signal is not uniform. The statistic takes only integer values, so the p-values come in steps: 4.7% below 0.05, but only 40.4% below 0.5. A discrete test is conservative, not wrong, and it is a reason to read "p = 0.05" on counts with some care.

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

## Maximum likelihood, censoring and the bootstrap

The likelihood is the probability of the observed data viewed as a function of the parameters. Maximum likelihood chooses the parameters that make the data most probable. For $n$ exponential waiting times $t_i$ with rate $\lambda$ it gives $\hat\lambda = n/\sum t_i = 1/\bar t$. It is consistent but biased for small samples, which you can see by simulating.

```python
# Maximum likelihood for an exponential: lambda_hat = 1 / mean. It is biased for small n.
lam_true, n10 = 2.0, 10
est = 1 / rng.exponential(1 / lam_true, (200_000, n10)).mean(1)
print("n = 10: mean of lambda_hat %.3f; theory lam * n/(n-1) = %.3f; corrected (n-1)/sum(t): %.3f"
      % (est.mean(), lam_true * n10 / (n10 - 1), (est * (n10 - 1) / n10).mean()))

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

For $n = 10$ the mean of $\hat\lambda$ is 2.220 against the predicted $\lambda n/(n-1) = 2.222$, and the corrected estimator $(n-1)/\sum t_i$ averages 1.998 against the true 2.

Now the realistic case. You watch 300 nuclei with half-life 5 s for 8 s. By then some have decayed and some have not. The survivors tell you something: they lasted *at least* 8 s. This is **censoring**. A nucleus contributes $\lambda e^{-\lambda t}$ to the likelihood if it decayed at $t$ and $e^{-\lambda T}$ if it survived to $T$. The log-likelihood is $d\log\lambda - \lambda\sum_i \min(t_i, T)$, where $d$ is the number of decays, so $\hat\lambda = d/\sum_i \min(t_i,T)$: decays divided by total exposure time.

Two natural shortcuts fail. Averaging the observed times and treating survivors as if they decayed at $T$ gives a decay constant of 0.207 per second, a half-life of 3.35 s. Dropping the survivors and averaging only the decays gives 0.306, a half-life of 2.27 s, because you kept only the quick ones. The MLE gives 0.1387 with a standard deviation of 0.0100, half-life 4.996 s. The true value is 0.1386. Replace "nucleus" by "loan" and "decay" by "default" and this is a time-to-default model: a loan book watched for a limited time is censored, and the average time to default of the defaulters is biased the same way.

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

t1, e1 = experiment(np.random.default_rng(11))
(lr_lo, lr_hi), (w_lo, w_hi) = interval(e1.sum(), t1.sum())
print("one experiment: %d decays among 300, exposure %.0f s, lambda_hat = %.4f" % (e1.sum(), t1.sum(), e1.sum() / t1.sum()))
print("95%% interval: likelihood ratio (%.4f, %.4f), Wald (%.4f, %.4f)" % (lr_lo, lr_hi, w_lo, w_hi))
cover = np.array([[lo <= lam0 <= hi for (lo, hi) in interval(e.sum(), t.sum())] for t, e in (experiment(rng) for _ in range(4000))])
print("coverage over 4000 experiments: likelihood ratio %.3f, Wald %.3f" % tuple(cover.mean(0)))
```

For one experiment, 208 of the 300 nuclei decayed in 1398 s of total exposure, $\hat\lambda = 0.1488$. The likelihood-ratio interval, where the log-likelihood falls by $\chi^2_{1,0.95}/2 = 1.92$, is (0.1295, 0.1699); the Wald interval $\hat\lambda \pm 1.96\hat\lambda/\sqrt d$ is (0.1286, 0.1690). Over 4000 repeated experiments both cover the true value in 95.2% of cases. They agree here because $d \approx 200$ is large. With 5 decays they would not, and the likelihood interval is the one to trust.

The **bootstrap** replaces "draw new data from the model" with "draw new data from the sample": resample with replacement, recompute, and read the spread. It needs no formula. Here it gives the statistical error of a quantity whose sampling distribution is awkward, the median.

```python
# The bootstrap on real data: the J/psi mass from the median of the dimuon mass near the peak
w = window.values
boot = np.array([np.median(rng.choice(w, len(w))) for _ in range(5000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print("median of %d events: %.4f GeV; bootstrap 95%% interval (%.4f, %.4f), sd %.4f GeV" % (len(w), np.median(w), lo, hi, boot.std()))

# Does the percentile bootstrap deserve trust? Samples of 40 exponentials, true median ln 2
cov = 0
for _ in range(1000):
    smp = rng.exponential(1, 40)
    bs = np.median(rng.choice(smp, (500, 40)), axis=1)
    cov += np.percentile(bs, 2.5) <= np.log(2) <= np.percentile(bs, 97.5)
print("coverage of the 95%% bootstrap interval for the median, n = 40: %.3f" % (cov / 1000))
```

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

The median of the 8015 dimuon events in the window is 3.0922 GeV, with a bootstrap 95% interval (3.0913, 3.0931) and standard deviation 0.0005 GeV. Does the percentile bootstrap deserve trust? In 1000 samples of 40 exponentials, whose true median is $\ln 2$, the 95% interval covered the truth 94.2% of the time. That is close to nominal for $n = 40$, and it gets worse for smaller samples and for statistics like the maximum.

The PDG value of the J/psi mass is 3.0969 GeV, 0.0047 above our median, about nine bootstrap standard deviations. The bootstrap is not wrong. It measures statistical noise only, and the window median is not the peak position: the background is asymmetric and slopes through the window. Chapter 6 fits peak and background together. The lesson to take away is that a small interval says the estimate is precise, not that it is right.

## Exercises

Five short functions. Each exercise checks properties, so any correct implementation passes.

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

## What a company would ask

**"Our fraud model alerts on 2% of transactions. Is that good?"** The answer is not a percentage. Ask for the base rate, the sensitivity and the cost of a review, then deliver the share of alerts that are real and the cost per fraud caught, as a small table over plausible base rates. A good answer says clearly that these numbers come from assumptions until they are measured on labelled alerts.

**"How long do our customers stay with us?"** Customers who have not left yet are censored. A good answer fits a censored exponential or, better, a Kaplan-Meier curve, reports the interval, and says what the average tenure of customers who left would have been (biased low) so the reader sees why the shortcut fails.

**"We measured a 3% lift in an A/B test. Is it real?"** The deliverable is a p-value and an interval from a method whose null distribution you have checked: permutation or bootstrap, with a simulation showing that on data with no true lift, 5% of experiments come out below 0.05.

## Interview

**What does it mean if the p-values from a test are not uniform when the null hypothesis is true?**

::: details Answer
The test does not have the false alarm rate it claims. If more than 5% of the p-values fall under 0.05, the test over-rejects; if fewer, it is conservative and has less power than it could. A discrete statistic gives a conservative test, as in our Poisson example: 4.7% below 0.05 and 40.4% below 0.5. The usual causes of a wrong null distribution are a parameter that was estimated from the same data, as chapter 5 shows, and observations that are not independent.
:::

**Why does the sample mean of Cauchy data not converge, and what do you use instead?**

::: details Answer
The Cauchy distribution has tails so heavy that its expectation does not exist, so the law of large numbers does not apply. The mean of $n$ draws has the same distribution as one draw. The interquartile range was 2.06, 2.07 and 1.96 for $n=1,10,1000$. Use the median or a maximum likelihood fit of the location, and check for heavy tails with a QQ plot before averaging anything.
:::

**You watch 300 components for 8 hours and 92 are still working. How do you estimate the failure rate?**

::: details Answer
Treat the survivors as censored at 8 hours. If the lifetime is exponential, the MLE is the number of failures divided by the total time on test, failures over the sum of $\min(t_i, 8)$. Averaging only the failure times is biased low, and averaging with survivors set to 8 hours is biased too. In our simulation these gave half-lives of 2.27 s and 3.35 s for a true value of 5 s. Report an interval from the likelihood or the bootstrap.
:::

## Take it further

Replace the exponential by a Weibull, whose hazard can rise or fall with time, and fit it by maximum likelihood to the same censored simulation. Does the likelihood ratio test prefer it over the exponential when the data are exponential? When the true shape is 1.5? How many nuclei do you need?

References:

- Bradley Efron and Robert Tibshirani, *An Introduction to the Bootstrap*, Chapman and Hall, 1993.
- Larry Wasserman, *All of Statistics*, Springer, 2004: chapters on the bootstrap, likelihood and the DKW inequality.
- Glen Cowan, *Statistical Data Analysis*, Oxford University Press, 1998: a physicist's treatment of the same ground.
