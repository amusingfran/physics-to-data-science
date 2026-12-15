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

A mail-order retailer of men's and women's clothing wants to know whether e-mail marketing pays. Marketing runs a test: a third of a sample of customers get a men's-merchandise e-mail, a third get a women's one, a third get nothing. Two weeks later you count who visited the site, who bought and how much they spent. The decision: send a campaign to the whole list, send a different one, or do nothing.

The statistics are not simple. The split must really be random, a purchase is a rare event, spend is mostly zeros, and six comparisons are made at once. You check the experiment before you read it, measure the effect with intervals you can defend, and end with a memo in dollars.

## The data

A row is one customer. The file is a public challenge published in 2008 by Kevin Hillstrom: 64,000 customers who had bought in the previous twelve months. Before the experiment we know `recency` (months since the last purchase), `history` (dollars spent in the last year) and its band, whether they bought men's or women's items, `zip_code` type, `newbie` and `channel`. Then comes `segment`, the arm, and three outcomes over two weeks: `visit`, `conversion` and `spend`. The retailer is not named and no margins are given, so every money figure rests on assumptions declared in one table near the end.

Nothing is missing. The zip code column spells "Surburban" with a typo; leave it, but be consistent. What surprised me is that `conversion` and `spend` agree exactly: no purchase has zero dollars.

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

h = load("hillstrom")
arms = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
print(h.shape, "missing values:", int(h.isna().sum().sum()))
print(h.head(3).T.to_string())
```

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

## Was the randomisation healthy?

The first thing you test is not the e-mail but the experiment.

**Sample ratio mismatch.** The plan was one third per arm. A chi-square test of the three counts asks whether that is believable: the null is "nothing went wrong", with $\chi^2$ on $k-1=2$ degrees of freedom. The arms hold 21,306, 21,307 and 21,387 customers, $\chi^2=0.20$, $p=0.904$.

To show the test is calibrated I simulate 20,000 experiments with a perfect split. The share with $p<0.05$ is 0.051 and the KS distance of the p-values from uniform is 0.009 (left panel). The same simulation gives the power: if a bug dropped 2% of the customers of one arm, the test would catch it only 57% of the time. When it does fire, find the cause before you read any outcome.

**Balance.** Randomisation should make the arms alike on everything measured before the e-mail. I test seven pre-experiment columns against the arm. The smallest p-value is 0.358. But do not learn the wrong rule: with seven tests, a p-value of 0.04 is normal. Shuffling the arm labels 2,000 times shows that 31% of perfectly randomised experiments have at least one of the seven below 0.05 (right panel). Look at the size of an imbalance, not only at its p-value.

```python
counts = h.segment.value_counts().loc[arms].to_numpy()
c2, p_srm = stats.chisquare(counts)
print("arm sizes", counts, " chi2 = %.3f  p = %.3f" % (c2, p_srm))

rng = np.random.default_rng(10)
sim_counts = rng.multinomial(counts.sum(), [1/3]*3, size=20000)
exp = counts.sum() / 3
sim_p = stats.chi2.sf(((sim_counts - exp)**2 / exp).sum(axis=1), 2)
print("simulated p-values below 0.05: %.4f   KS distance to uniform: %.4f" % ((sim_p < .05).mean(), stats.kstest(sim_p, "uniform").statistic))

# power of the check: one arm loses 2% of its customers (a logging bug)
bad = rng.multinomial(counts.sum(), np.array([1, 1, .98]) / 2.98, size=5000)
bad_p = stats.chi2.sf(((bad - exp)**2 / exp).sum(axis=1), 2)
print("chance that the check catches a 2%% loss in one arm: %.2f" % (bad_p < .05).mean())
```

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

perm_min = np.array([min(balance_p(c, rng.permutation(seg)) for c in codes.values()) for _ in range(2000)])
print("smallest of the 7 p-values: observed %.3f; P(a smaller one under randomisation) = %.3f" % (obs.min(), (perm_min <= obs.min()).mean()))
print("share of randomised experiments with at least one p < 0.05 among the 7: %.3f" % (perm_min < .05).mean())
```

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

## What did the e-mail change?

The effect of an e-mail on an outcome is the difference of means against the control. Because assignment was random, it is an unbiased estimate of the average effect on these customers, with no model. For a 0/1 outcome the mean is a rate, so the difference is in percentage points.

Both e-mails raised every outcome. The men's e-mail raised the visit rate by 7.66 points (95% interval 7.00 to 8.32) from 10.62%, conversion by 0.68 points (0.50 to 0.86) from 0.57%, and spend per customer by 0.77 dollars (0.49 to 1.05) from 0.65. The women's e-mail gave 4.52 points, 0.31 points and 0.42 dollars. Between the two, men's is ahead on spend by 0.35 dollars (0.03 to 0.66), $p=0.030$, one contrast among several.

**Spend is not a nice variable.** Only 0.9% of customers spent anything. The distribution is a spike at zero and a long tail, so why trust a normal interval? With 21,000 customers per arm the central limit theorem works on the mean, and you can check: the bootstrap interval for the men's effect is 0.49 to 1.04, against 0.49 to 1.05 from the formula. A permutation test (5,000 shuffles of the arm labels) gives $p=0.0002$, the smallest value 5,000 shuffles can report.

The theorem has a price when the sample is small. I simulated a world where the truth is known (real purchase amounts, conversion 0.57% against 1.25%) with 300 customers per arm, two or three buyers each. The normal interval covers the truth 90.5% of the time, the bootstrap only 86.5%. The bootstrap resamples what you have, and with three buyers that is little. A sparse experiment needs more customers, not a cleverer interval.

```python
def effect(y1, y0):
    """Difference of means, 95% interval and p-value (normal approximation, unpooled variance)."""
    d = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return d, d - 1.96 * se, d + 1.96 * se, 2 * stats.norm.sf(abs(d / se)), se

y = {a: h[h.segment == a] for a in arms}
rows = []
for out in ["visit", "conversion", "spend"]:
    for a in arms[1:]:
        d, lo, hi, p, _ = effect(y[a][out], y["No E-Mail"][out])
        rows.append((out, a.split()[0], y["No E-Mail"][out].mean(), d, lo, hi, p))
res = pd.DataFrame(rows, columns=["outcome", "e-mail", "control mean", "difference", "low", "high", "p"])
print(res.round(4).to_string(index=False))
d, lo, hi, p, _ = effect(y["Mens E-Mail"].spend, y["Womens E-Mail"].spend)
print("Mens minus Womens, spend: %.3f  [%.3f, %.3f]  p = %.3f" % (d, lo, hi, p))
sd_m, sd_w = y["Mens E-Mail"].spend.std(), y["Womens E-Mail"].spend.std()
n_mw = (stats.norm.ppf(.975) + stats.norm.ppf(.8))**2 * (sd_m**2 + sd_w**2) / d**2
print("Bonferroni p over 3 contrasts: %.3f;  customers per arm to detect the observed men-women spend difference with 80%% power: %d" % (min(1, 3 * p), n_mw))
```

```python
def boot_diff(a, b, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for s in range(0, n_boot, 250):
        ia = rng.integers(0, len(a), (250, len(a)))
        ib = rng.integers(0, len(b), (250, len(b)))
        out[s:s + 250] = a[ia].mean(1) - b[ib].mean(1)
    return out

def perm_p(a, b, n_perm=5000, seed=0):
    rng = np.random.default_rng(seed)
    pooled, n = np.concatenate([a, b]), len(a)
    obs = a.mean() - b.mean()
    cnt = 0
    for _ in range(n_perm):
        q = rng.permutation(pooled)
        cnt += abs(q[:n].mean() - q[n:].mean()) >= abs(obs)
    return (cnt + 1) / (n_perm + 1)

a, b = y["Mens E-Mail"].spend.to_numpy(), y["No E-Mail"].spend.to_numpy()
bd = boot_diff(a, b)
print("Mens vs control, spend per customer: difference %.3f" % (a.mean() - b.mean()))
print("  normal interval    [%.3f, %.3f]" % effect(y["Mens E-Mail"].spend, y["No E-Mail"].spend)[1:3])
print("  bootstrap interval [%.3f, %.3f]" % tuple(np.percentile(bd, [2.5, 97.5])))
print("  permutation p = %.4f   Welch p = %.4f" % (perm_p(a, b), effect(y["Mens E-Mail"].spend, y["No E-Mail"].spend)[3]))
```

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
    with np.errstate(all="ignore"):                      # an arm with no buyer has zero variance: the interval is empty and misses
        d, lo, hi, _, _ = effect(pd.Series(x1), pd.Series(x0))
    cover_n += lo <= truth <= hi
    bb = boot_diff(x1, x0, n_boot=500, seed=r)
    cover_b += np.percentile(bb, 2.5) <= truth <= np.percentile(bb, 97.5)
print("true difference %.3f; %d customers per arm; nominal coverage 95%%" % (truth, n_arm))
print("coverage of the normal interval: %.3f   of the bootstrap interval: %.3f" % (cover_n / n_rep, cover_b / n_rep))
```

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

## Power and the minimum detectable effect

Before you run a test, ask the smallest effect it can detect. With $n$ customers per arm, level $\alpha$ and power $1-\beta$, the minimum detectable effect on a proportion is about

$$\delta = (z_{1-\alpha/2} + z_{1-\beta})\sqrt{\frac{2p_0(1-p_0)}{n}}.$$

With $n=21{,}306$ and control conversion 0.57%, $\delta=0.0020$, 36% of the base rate. For spend, with a control standard deviation of 11.6 dollars, it is 0.315 dollars, 48% of the base mean. A 20% relative gain in conversion needs 68,143 customers per arm, and 10% needs 272,574.

I do not trust a formula without a simulation. With a true difference equal to this $\delta$, 20,000 simulated experiments give power 0.744, not 0.80. The formula uses the control variance for both arms and the treated arm is noisier. Solving with both variances gives 0.0022 and simulated power 0.803; at half that effect, 0.311.

**Peeking.** Marketing will want to check every day and stop when $p<0.05$. In A/A tests (no effect exists) with $K$ equally spaced looks, a winner is declared if $|z|>1.96$ at any look. The false positive rate is 0.049 with 1 look, 0.083 with 2, 0.141 with 5, 0.193 with 10 and 0.240 with 20. A z-statistic is a random walk, and you wait for it to leave the band (left panel). For 10 looks, a critical value of $|z|=2.55$ keeps the overall rate at 5% (found by simulation; Bonferroni would use 2.81). Or fix the sample size in advance and look once.

```python
za, zb = stats.norm.ppf(.975), stats.norm.ppf(.8)
p0 = y["No E-Mail"].conversion.mean(); n = len(y["No E-Mail"])
mde_conv = (za + zb) * np.sqrt(2 * p0 * (1 - p0) / n)
sd_spend = y["No E-Mail"].spend.std()
mde_spend = (za + zb) * np.sqrt(2) * sd_spend / np.sqrt(n)
print("control conversion %.4f, n = %d per arm" % (p0, n))
print("MDE conversion: %.4f absolute = %.0f%% of the base rate" % (mde_conv, 100 * mde_conv / p0))
print("control spend sd %.1f; MDE spend: %.3f USD = %.0f%% of the base mean %.3f" % (sd_spend, mde_spend, 100 * mde_spend / y["No E-Mail"].spend.mean(), y["No E-Mail"].spend.mean()))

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
for lift in [.5, .2, .1]:
    d = lift * p0
    print("customers per arm to detect a %3.0f%% relative lift in conversion: %9d" % (100 * lift, 2 * (za + zb)**2 * p0 * (1 - p0) / d**2))
```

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

## Many outcomes, many arms

There are six comparisons (three outcomes, two e-mails). If nothing worked, how often would one look significant at 5%? For independent tests, $1-0.95^6=0.265$. The outcomes here are correlated, so I shuffled the arm labels 3,000 times (null true by construction) and ran all six tests: at least one has $p<0.05$ in 21.4% of the shuffles. Requiring $p<0.05/6$ gives 4.5%.

Here the correction changes nothing: the largest of the six p-values is 0.0011 (women's e-mail, spend), and it survives Holm and Benjamini-Hochberg. It would matter with ten segments or three subject lines. Use Holm when one error is expensive, BH when you screen many cheap candidates.

```python
from statsmodels.stats.multitest import multipletests
pv = res.p.to_numpy()
res["Holm"] = multipletests(pv, method="holm")[1]
res["BH"] = multipletests(pv, method="fdr_bh")[1]
print(res[["outcome", "e-mail", "p", "Holm", "BH"]].round(5).to_string(index=False))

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

## Using what you knew before: CUPED

Customers who spent a lot before tend to spend a lot after, whatever the e-mail. That part of the variance is noise for our purpose. CUPED (controlled experiment using pre-experiment data) replaces $y$ by

$$y^{*} = y - \theta\,(x - \bar{x}), \qquad \theta = \frac{\mathrm{cov}(x,y)}{\mathrm{var}(x)},$$

with $x$ measured before the experiment. It does not bias the difference of means, because $x$ is the same in every arm on average, and it cuts the variance by $1-\rho^2$. It is like subtracting a known background from a signal, and it helps only if the background correlates with what you measure.

By simulation, $\rho=0.2$, 0.5, 0.8 leave 0.969, 0.733 and 0.363 of the variance, against predictions 0.960, 0.750 and 0.360. On the real data I build a linear score from every pre-experiment column. It explains 2.7% of the variance of visit, 0.19% of conversion and 0.09% of spend. The standard error of the visit effect falls from 0.00339 to 0.00334, and that of spend from 0.14525 to 0.14516. The history in this file barely predicts two weeks of purchases, so CUPED is sound and useless here. It pays when the pre-period measures the same quantity, such as last month's spend.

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

## Who responds? Heterogeneous effects

"Does it work better for some customers?" is where most false findings are made. I split the men's e-mail against the control by newbie, channel, zip code and history band: 15 groups. The effect on visits ranges from 6.1 to 9.9 points and all 15 intervals exclude zero, because the e-mail works for everyone.

To see how easy it is to find a segment that is not there, I shuffled the treatment 2,000 times (the e-mail does nothing). On average 0.73 of the 15 groups look significant, and in 47% of the shuffles at least one does.

The honest question is one interaction test per variable. Asked in percentage points (a linear model), the p-values are 0.708 for newbie, 0.777 for channel, 0.721 for zip code and 0.115 for history band: no evidence. Asked on the odds-ratio scale (a logistic model), newbie gives 0.0005. Both tests are right and ask different things: newbies have a lower base rate, so the same gain in points is a larger relative change. A money decision lives in additive units, so state your scale. Segments found this way are hypotheses for the next experiment.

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

import statsmodels.formula.api as smf
lpm, lgt = {}, {}
for var in parts:
    a0 = smf.ols(f"visit ~ treat + {var}", sub).fit(); a1 = smf.ols(f"visit ~ treat * {var}", sub).fit()
    lpm[var] = float(a1.compare_f_test(a0)[1])                      # does the effect in percentage points differ by group?
    m0 = smf.logit(f"visit ~ treat + {var}", sub).fit(disp=0); m1 = smf.logit(f"visit ~ treat * {var}", sub).fit(disp=0)
    lgt[var] = float(stats.chi2.sf(2 * (m1.llf - m0.llf), m1.df_model - m0.df_model))   # does the odds ratio differ?
print(pd.DataFrame({"effect differs, additive scale": lpm, "effect differs, odds-ratio scale": lgt}).round(4).to_string())
```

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

```python hide
fig, ax = plt.subplots(figsize=(7.2, 4.6))
lab = [f"{r.by}: {r.group}" for r in st.itertuples()]
yy = np.arange(len(st))[::-1]
ax.errorbar(100 * st["diff"], yy, xerr=[100 * (st["diff"] - st.lo), 100 * (st.hi - st["diff"])], fmt="o", color=C.blue, capsize=3)
ax.axvline(100 * (sub.visit[sub.treat == 1].mean() - sub.visit[sub.treat == 0].mean()), color=C.orange, lw=1.5, label="all customers")
ax.set(yticks=yy, yticklabels=lab, xlabel="Men's e-mail minus no e-mail, visit rate (percentage points)",
       title="Every subgroup gains; no clear difference between them")
ax.legend(loc="upper right")
plt.show()
```

## Confounding and difference in differences

Suppose marketing had mailed by its usual rule, which favours returning customers, and you only had the outcomes. I built such data from the file: keep 90% of mailed returning customers and 20% of mailed newbies, the reverse for controls. In the 23,490 rows, 18% of the mailed are newbies against 82% of the unmailed. Newbies spend less, so the naive difference in spend averages 1.004 dollars over 200 selections, against the randomised 0.770: 30% too high. Stratifying by newbie, the variable that drove the selection, returns 0.770 (sd 0.218, larger than the naive 0.091 because few mailed newbies remain). This works only because the cause of selection was in the data. That is the reason to randomise.

**Difference in differences** removes what is constant within a group and what moves both groups together. The Hillstrom file has no before period for the outcome, so I use a simulated panel where the true effect is 1.5. Treated units start higher (15 against 10) and all rise by 2. Before-after gives 3.5, treated versus control after gives 6.49, and the difference in differences gives 1.5. If the treated units also drift up by 1 for other reasons, it gives 2.5. The assumption of parallel trends cannot be tested afterwards, only made plausible with earlier periods. It is for when you cannot randomise, not an alternative to doing so.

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

## From estimate to decision

A decision needs money, and money needs assumptions that are not in the file. They are all in this table.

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

Extra revenue is the spend of the mailed minus that of the control, since some would have bought anyway. At 30% margin and one cent per e-mail, the men's e-mail earns 221 dollars of profit per 1000 e-mails (136 to 306, sampling uncertainty only) and the women's 117 (41 to 194). Break-even is far away: the men's e-mail loses money only above 0.231 dollars per e-mail, or below a 1.3% margin at one cent.

The figure moves the two assumptions I invented. The dashed line uses the low end of the men's interval. What changes the answer is a real cost per mailing: if each e-mail costs USD 0.15, the women's e-mail loses at 30% margin and the men's still pays.

::: details Memo to marketing (assumptions in the table above)
**Recommendation.** Send the men's e-mail to customers like those in the test (bought in the last twelve months).

**Evidence.** In a randomised test of 64,000 customers, arm sizes and customer mix match the plan. Over two weeks the men's e-mail raised the share who bought from 0.57% to 1.25% and spend per customer by 0.77 dollars (95% interval 0.49 to 1.05). The women's e-mail raised spend by 0.42 dollars (0.17 to 0.68). Both survive correction for six comparisons.

**Money.** At 30% margin and one cent per e-mail: 221 dollars of profit per 1000 men's e-mails (136 to 306), 117 for women's (41 to 194). The men's e-mail pays unless an e-mail costs more than 23 cents, or the margin is below 1.3%.

**Not known.** Whether men's beats women's: 0.35 dollars, $p=0.030$ for one contrast, 0.091 with a Bonferroni correction for three contrasts. Anything beyond two weeks, such as later purchases or unsubscribes. Customers who have not bought for a year. Margin and cost are assumptions: replace them with finance's numbers.

**Next test.** To resolve men's against women's, plan for about 36,000 customers per arm, which assumes the observed difference of 0.35 dollars is the true one. Observed differences are optimistic when you plan on them, so treat this as a minimum.
:::

## Exercises

**10.1 Sample ratio mismatch.** Write `srm_pvalue(counts, probs)`: the chi-square p-value of observed arm sizes against planned shares, for any number of arms.

```python exercise=10.1
def srm_pvalue(counts, probs):
    """p-value of the chi-square test that arm sizes follow the planned shares."""
    raise NotImplementedError
```

```python check=10.1
assert abs(srm_pvalue([50, 50], [.5, .5]) - 1) < 1e-9, "equal arms against 50/50 should give p = 1"
assert abs(srm_pvalue([60, 40], [.5, .5]) - 0.0455) < 1e-3, "chi2 = 4 with 1 dof gives p = 0.0455"
assert srm_pvalue([700, 300], [.5, .5]) < 1e-6, "a 70/30 split of 1000 against 50/50 must be rejected"
assert srm_pvalue([700, 200, 100], [.7, .2, .1]) > .99, "counts exactly as planned: p close to 1"
assert abs(srm_pvalue([21306, 21307, 21387], [1/3] * 3) - 0.904) < 2e-3, "the Hillstrom arms give p = 0.904"
print("10.1 correct")
```

```python solution=10.1
def srm_pvalue(counts, probs):
    counts = np.asarray(counts, float)
    exp = counts.sum() * np.asarray(probs, float)
    return float(stats.chi2.sf(((counts - exp)**2 / exp).sum(), len(counts) - 1))
```

**10.2 An interval.** Write `diff_interval(a, b)` returning `(difference, low, high)`: the 95% normal interval for `mean(a) - mean(b)`, unpooled variances (`ddof=1`).

```python exercise=10.2
def diff_interval(a, b):
    """95% normal interval for mean(a) - mean(b), unpooled variances."""
    raise NotImplementedError
```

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

```python solution=10.2
def diff_interval(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a.mean() - b.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return d, d - 1.96 * se, d + 1.96 * se
```

**10.3 A permutation test.** Write `perm_test(a, b, n_perm=4000, seed=0)`: the two-sided permutation p-value for the difference of means, as `(count + 1) / (n_perm + 1)`.

```python exercise=10.3
def perm_test(a, b, n_perm=4000, seed=0):
    """Two-sided permutation p-value for mean(a) - mean(b)."""
    raise NotImplementedError
```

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

**10.4 Minimum detectable effect.** Write `mde(p0, n, alpha=0.05, power=0.8)` using the formula of the chapter: $(z_{1-\alpha/2}+z_{\mathrm{power}})\sqrt{2p_0(1-p_0)/n}$.

```python exercise=10.4
def mde(p0, n, alpha=0.05, power=0.8):
    """Minimum detectable absolute difference in a proportion, n per arm."""
    raise NotImplementedError
```

```python check=10.4
assert abs(mde(.1, 1000) - 0.03758) < 2e-4, "p0 = 0.1, n = 1000 should give about 0.0376"
assert abs(mde(.0057, 21306) - 0.0020) < 1e-4, "Hillstrom control arm: about 0.0020"
assert mde(.1, 4000) < mde(.1, 1000) * 0.51 and mde(.1, 4000) > mde(.1, 1000) * 0.49, "4 times the customers halves the MDE"
assert mde(.1, 1000, power=.9) > mde(.1, 1000), "more power asks for a bigger effect"
assert mde(.1, 1000, alpha=.01) > mde(.1, 1000), "a stricter alpha asks for a bigger effect"
print("10.4 correct")
```

```python solution=10.4
def mde(p0, n, alpha=0.05, power=0.8):
    return (stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)) * np.sqrt(2 * p0 * (1 - p0) / n)
```

**10.5 CUPED.** Write `cuped_variance_ratio(y, x)`: the variance of the CUPED-adjusted outcome divided by the variance of $y$.

```python exercise=10.5
def cuped_variance_ratio(y, x):
    """Variance of the CUPED-adjusted y divided by the variance of y."""
    raise NotImplementedError
```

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

```python solution=10.5
def cuped_variance_ratio(y, x):
    y, x = np.asarray(y, float), np.asarray(x, float)
    theta = np.cov(x, y)[0, 1] / np.var(x, ddof=1)
    adj = y - theta * (x - x.mean())
    return float(adj.var(ddof=1) / y.var(ddof=1))
```

## What a company would ask

**"Is B better than A?"** The director sends a spreadsheet. A good answer says whether the test was healthy (arm sizes, balance), gives the difference with an interval and not a verdict, states how many comparisons were made, and reports money per 1000 customers with the assumptions in a table.

**"It is already significant, can we stop?"** A good answer explains that stopping at the first $p<0.05$ gives 19% false positives at ten looks, and offers a fixed sample size or a larger critical value chosen in advance.

**"Which customers should get it?"** A good answer separates the average effect from subgroups, reports the interaction test and the number of subgroups examined, and proposes a follow-up in which the segment is randomised.

## Interview

**Why check the arm sizes before looking at the effect?**

::: details Answer
A sample ratio mismatch means assignment or logging departed from the plan, so the groups are probably not comparable and no effect estimate can be trusted. The chi-square on the counts is cheap, and a p-value below about 0.001 should stop the analysis. Its power for small losses is limited: a 2% loss in one arm was caught 57% of the time here.
:::

**One of ten segments is significant at 0.04. What do you tell the product owner?**

::: details Answer
That with ten segments of a useless e-mail you expect half a p-value below 5% by luck, and the chance of at least one is about 40%. A segment found by searching is a hypothesis: confirm it in a new test, or correct for the number examined and report the interaction test.
:::

**Why not compare mailed and unmailed customers in the sales database?**

::: details Answer
The mailed were chosen, probably by something related to how much they buy anyway. In the simulation here, mailing returning customers more often inflated the effect by 30%. Adjusting works only for variables you measured; randomising covers those you did not think of.
:::

## Take it further

**Extension.** The data can say who to mail, not only whether. Fit an uplift model: spend on covariates separately in treated and control, take the difference of the predictions, and check on held-out customers that the high-ranked gain more. Expect little signal, as the interaction tests suggest. The brief "Who gets the e-mail?" builds on this.

**References.**
- Ron Kohavi, Diane Tang, Ya Xu, *Trustworthy Online Controlled Experiments* (Cambridge University Press, 2020).
- Alex Deng, Ya Xu, Ron Kohavi, Toby Walker, "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data", WSDM 2013 (CUPED).
- Joshua Angrist, Jörn-Steffen Pischke, *Mostly Harmless Econometrics* (Princeton University Press, 2009).
