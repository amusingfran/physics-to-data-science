---
id: "05"
title: "Goodness of fit II: whole distributions"
part: lab
weeks: "4"
hours: 24
data: [magic]
summary: Test whether a whole sample follows a distribution, avoid the fitted-parameter trap, and read p-values next to effect sizes, model rankings and many tests at once.
---

## The problem

Your team uses a normal distribution in a simulator that estimates how often a signal crosses a threshold. You fit the mean and standard deviation from a sample. Before the simulator goes into service, you need to decide whether its probability at that threshold is reliable.

By the end you can

- locate distribution errors on four diagnostic plots,
- choose a discrepancy score and reproduce its reference distribution after fitting,
- judge the size of a departure and rank competing models,
- compare two samples and choose an error guarantee for many tests.

You will use [cumulative probabilities and likelihood](02-probability-by-simulation.html), [fitted models](03-least-squares-nist.html) and [tests with refitting](04-goodness-of-fit-1.html).

## The data

Run the setup cell and the data cells in order in the [course environment](guide.html). The web chapter contains the folded solutions.

The MAGIC gamma-ray telescope dataset contains simulated events, with one row per image. A **feature** is a measured or derived variable. Each row has ten image-shape features and the label `is_gamma`, with 1 for gamma-ray signal and 0 for hadron background. The class proportions reflect the sample design and give no estimate of proportions in the sky. The course uses the UCI Machine Learning Repository copy under CC BY 4.0. [MAGIC Gamma Telescope dataset](https://archive.ics.uci.edu/dataset/159/magic+gamma+telescope)

Use the label as a [Boolean mask](01-python-for-julia-users.html). `value_counts()` counts rows in each class.
```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from scipy import stats, special, optimize

magic = load("magic")
had = magic[magic.is_gamma == 0]
gam = magic[magic.is_gamma == 1]
print(magic.is_gamma.value_counts().rename({0: "hadron", 1: "gamma"}).to_string())
```

The table shows 12,332 gamma events and 6,688 hadron events. Start with the hadrons. Later you will compare the classes and fit models to `f_length`, a measure of image length.

The telescope file already stores the base-ten logarithm of total light in `f_size`. Take its natural logarithm as a second transformation. Throughout this chapter the transformed size means `ln(f_size)`. Skewness measures asymmetry. **Excess kurtosis** is the fourth central moment divided by the fourth power of the standard deviation, minus three. The normal benchmark is zero.
```python
x = np.log(had.f_size.values)          # natural log of the recorded feature of each hadron image
print(f"n = {len(x)}, mean {x.mean():.3f}, sd {x.std(ddof=1):.3f}, skewness {stats.skew(x):.2f}, excess kurtosis {stats.kurtosis(x):.2f}")
```

The transformed size is right-skewed, with skewness 0.54. Excess kurtosis is 0.04. The plots will show how that asymmetry appears at the two ends.

## Where does the model miss?

How many points does your model put below a threshold? Recall the [cumulative distribution function](02-probability-by-simulation.html), $F(x)=P(X\leq x)$, and the empirical CDF, $F_n(x)$, the fraction of the $n$ observations at or below $x$. Plot both curves on the measurement axis to compare probabilities at the same cutoff.

Try a uniform model on 0 to 10 and observations 2, 4 and 9. At 4 the model predicts $4/10=0.4$ and the sample fraction is $2/3$. The sample puts more observations at or below the cutoff than the model predicts.

Let $x_{(i)}$ be the $i$th smallest observation. The plotting position $r_i=(i-1/2)/n$ lies halfway up its rank step. The middle observation has $r_2=(2-1/2)/3=0.5$. The model quantile $F^{-1}(r_i)$ is the value at which the model reaches that probability.

| View | Horizontal axis | Vertical axis | Read the hand example |
|---|---|---|---|
| ECDF and model CDF | Value $x$ | Cumulative probability | At 4, compare $2/3$ with 0.4 |
| Quantile–quantile (QQ) plot | Model quantile $F^{-1}(r_i)$ | Sample quantile $x_{(i)}$ | Model median 5 meets sample median 4 |
| Probability–probability (PP) plot | Rank fraction $r_i$ | Model probability $F(x_{(i)})$ | The middle point compares 0.5 with 0.4 |
| Probability integral transform (PIT) histogram | Model probability, grouped into bins | Count | Bin $2/10$, $4/10$ and $9/10$ |

The QQ and PP plots show departures from the diagonal in different units. QQ measures discrepancies in the units of your variable, so it helps you check extreme quantiles. PP measures them on the probability scale.

Recall the [PIT](02-probability-by-simulation.html). Values drawn from a continuous CDF become uniform when passed through that CDF. Equal-width bins then have equal expected counts. A short first bar means the model expected more points at its low end than the sample provides.

Treat the shaded PP region as a visual guide because the parameters were fitted here. Plot the four views for a normal fitted to hadron transformed size. `cdf` maps values to probabilities and `ppf` maps probabilities to quantiles. The [DKW band](02-probability-by-simulation.html) bounds sampling variation around a fixed CDF. With a fitted CDF, use the shading as a visual guide.
```python hide
n = len(x)
mu, sd = x.mean(), x.std(ddof=1)
xs = np.sort(x)
u = stats.norm.cdf(xs, mu, sd)                       # probability integral transform of the sorted sample
rank = (np.arange(1, n + 1) - .5) / n
eps = np.sqrt(np.log(2 / .05) / (2 * n))             # DKW band: 95% of ECDFs of a true model stay within eps

fig, ax = plt.subplots(1, 4, figsize=(11, 3.2))
ax[0].step(xs, np.arange(1, n + 1) / n, color=C.blue, label="ECDF")
ax[0].plot(xs, stats.norm.cdf(xs, mu, sd), color=C.orange, label="fitted normal")
ax[0].set(xlabel="log f_size", ylabel="cumulative probability", title="ECDF"); ax[0].legend(fontsize=8)
ax[1].plot(stats.norm.ppf(rank, mu, sd), xs, ".", ms=2, color=C.blue)
lim = [xs[0], xs[-1]]; ax[1].plot(lim, lim, color=C.ink, lw=1)
ax[1].set(xlabel="normal quantile", ylabel="sample quantile", title="QQ")
ax[2].plot(rank, u, ".", ms=2, color=C.blue); ax[2].plot([0, 1], [0, 1], color=C.ink, lw=1)
ax[2].fill_between([0, 1], [-eps, 1 - eps], [eps, 1 + eps], color=C.grid, alpha=.7, zorder=0)
ax[2].set(xlabel="expected probability", ylabel="model probability of the point", title="PP, fixed-CDF guide")
ax[3].hist(u, bins=20, range=(0, 1), color=C.blue)
ax[3].axhline(n / 20, color=C.orange)
ax[3].set(xlabel="PIT value", ylabel="points", title="PIT histogram")
plt.show()
print(f"largest gap between ECDF and fitted normal: {np.max(np.abs(np.arange(1, n + 1) / n - u)):.3f}; DKW half-width {eps:.3f}")
```

The curves look close on the full ECDF scale. At the ends of the QQ plot the upper sample quantiles extend farther and the lower sample quantiles extend less far than the normal quantiles. The PIT histogram shows a shortage in the first bin and an excess in the last.

The printed gap at a right edge of the ECDF is 0.061 and the band has a half-width of 0.017. The test below checks both edges of every ECDF jump.

**Quick check.** Which plot shows the gap between sample and model quantiles in transformed size units?

::: details Answer
QQ. Both axes show transformed size, so you can read the vertical gap from the diagonal in the original units of the transformed variable.
:::

## Which discrepancy should you measure?

### Largest gap, whole curve or tails

The **Kolmogorov–Smirnov distance** (KS) records the largest cumulative gap. **Cramér–von Mises** (CvM) adds squared gaps across the whole probability range. **Anderson–Darling** (AD) also adds squared gaps but gives more weight to the two ends.

For the three observations above, the sorted PIT values are $0.2,0.4,0.9$. At the middle jump, the ECDF goes from $1/3$ to $2/3$ while the model stays at 0.4. The right gap is $2/3-0.4=4/15$, larger than the left gap $0.4-1/3=1/15$. At the first jump, the left gap $0.2-0$ exceeds the right gap $1/3-0.2$. Checking every edge gives $D=4/15$.

With $u_i=F(x_{(i)})$ and $n$ observations, you can check just the edges because the ECDF is constant between jumps and the model CDF is nondecreasing.
$$D=\max_i\left\{\frac{i}{n}-u_i,\ u_i-\frac{i-1}{n}\right\}.$$

Compute both gaps. `shape[-1]` gives the last dimension and `max(-1)` reduces along that dimension, so a matrix with one sample per row gives one score per row.
```python
def ks_stat(u):
    """KS distance of sorted PIT values u (rows): largest gap between the ECDF and the uniform CDF."""
    n = u.shape[-1]; i = np.arange(1, n + 1)
    return np.maximum((i / n - u).max(-1), (u - (i - 1) / n).max(-1))
```

The two maxima are the greatest gaps in opposite directions. `np.maximum` picks the larger for each sample.

For whole-curve scores, $G(u)$ is the ECDF of the PIT values and the uniform reference CDF is $u$ at cutoff $u$. The integration variable $u$ runs across the probability scale.
$$W^2=n\int_0^1(G(u)-u)^2\,du,\qquad A^2=n\int_0^1\frac{(G(u)-u)^2}{u(1-u)}\,du.$$

Below 0.2 in the hand example, $G(u)=0$. This segment contributes $3(0.2)^3/3=0.008$ to CvM. AD weights the squared gap at 0.2 by $1/(0.2\cdot0.8)=6.25$, compared with $1/(0.5\cdot0.5)=4$ at the middle. The denominator $u(1-u)$ is the variance of the indicator for falling at or below $u$ when the model holds.

Integrate between jumps and add to get $W^2=1/(12n)+\sum_i(u_i-r_i)^2$. Use the same rank midpoints $r_i$ as in the PP plot.
```python
def cvm_stat(u):
    n = u.shape[-1]; i = np.arange(1, n + 1)
    return 1 / (12 * n) + ((u - (2 * i - 1) / (2 * n))**2).sum(-1)
```

Each squared departure contributes to the CvM score even if the largest gap stays the same.

::: details Going deeper
Integrating the AD weight gives the following statistic.

$$
A^2=-n-\sum_{i=1}^n(2i-1)[\ln(u_i)+\ln(1-u_{n+1-i})]/n
$$

The index $n+1-i$ counts in reverse and `u[..., ::-1]` reverses the last axis. `np.log1p(z)` computes $\ln(1+z)$ accurately near zero. CDF values can round to exactly 0 or 1, so clipping keeps the logarithms finite.
:::

Evaluate the AD expression for each sample. SciPy's `anderson` covers specific fitted cases. Here you need a score for a fully specified CDF.
```python
def ad_stat(u):
    n = u.shape[-1]; i = np.arange(1, n + 1)
    u = np.clip(u, 1e-15, 1 - 1e-15)                  # a point deep in the tail can reach 0 or 1 in floating point
    return -n - ((2 * i - 1) * (np.log(u) + np.log1p(-u[..., ::-1]))).sum(-1) / n
```

Keep each AD score for comparison with AD scores from the reference experiment.

### What counts as large?

A **fully specified** null gives the distribution family and parameters in advance. Independent draws from that continuous distribution give independent uniform PIT values. At a given sample size each score therefore has the same [null distribution](04-goodness-of-fit-1.html) across all fully specified continuous models.

Simulate the uniform reference directly. Then generate samples from normal, exponential and Cauchy models and apply each model's own CDF. Compare 95th percentiles, which leave about 5% of null scores above the cutoff. Each `lambda` defines a drawing function without giving it a separate name.
```python
rng = np.random.default_rng(1)
n = 50
U = np.sort(rng.random((40000, n)), axis=1)
null = {"KS": ks_stat(U), "CvM": cvm_stat(U), "AD": ad_stat(U)}

# is the null the same whatever the model is? push samples from three different models through their own CDF
fam = {"normal": (lambda s: rng.normal(size=s), stats.norm.cdf), "exponential": (lambda s: rng.exponential(size=s), stats.expon.cdf),
       "Cauchy": (lambda s: rng.standard_cauchy(size=s), stats.cauchy.cdf)}
rows = []
for name, (draw, cdf) in fam.items():
    Uf = np.sort(cdf(draw((20000, n))), axis=1)
    rows.append({"true model": name, **{k + " 95th pct": np.quantile(f(Uf), .95) for k, f in zip(null, (ks_stat, cvm_stat, ad_stat))}})
rows.append({"true model": "uniform (reference)", **{k + " 95th pct": np.quantile(v, .95) for k, v in null.items()}})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

The normal KS cutoff is 0.188 and the uniform reference gives 0.189. Small differences are expected when you estimate the same cutoff from different random draws. The other columns show similar agreement across models.

Now compare one standard normal sample with SciPy. `statistic` gives the score and `pvalue` gives its reference tail. In the simulated reference, count scores at least as large as the observation.
```python
# agreement with scipy on one sample
s = np.sort(rng.normal(size=n)); us = stats.norm.cdf(s)
r_ks, r_cv = stats.kstest(s, "norm"), stats.cramervonmises(s, "norm")
print(f"KS: mine {ks_stat(us):.5f}, scipy {r_ks.statistic:.5f}   CvM: mine {cvm_stat(us):.5f}, scipy {r_cv.statistic:.5f}")
print(f"p-values: KS scipy {r_ks.pvalue:.3f} vs simulated {(null['KS'] >= ks_stat(us)).mean():.3f};  CvM scipy {r_cv.pvalue:.3f} vs simulated {(null['CvM'] >= cvm_stat(us)).mean():.3f}")
```

Both KS and CvM match the displayed SciPy scores. The two ways to estimate the tail also agree closely.

| Score | SciPy p-value | Simulated p-value |
|---|---:|---:|
| KS | 0.926 | 0.924 |
| CvM | 0.954 | 0.953 |

### Can you detect the error you care about?

Recall [power](04-goodness-of-fit-1.html), the chance of rejecting under a specified alternative. Compare a unit-variance Student $t$ with five degrees of freedom, which changes the tail shape, with a normal shifted by 0.3 standard deviations. The null is a fixed standard normal.

For each sample size, generate the null cutoffs first. Then draw from each alternative, apply the null CDF and count scores above the matching cutoff. Read each table column as one experiment at a fixed sample size.
```python hide
rng = np.random.default_rng(2)
ns = [25, 50, 100, 200, 400]
crit = {}
for n_ in ns:
    Un = np.sort(rng.random((20000, n_)), axis=1)
    crit[n_] = {k: np.quantile(f(Un), .95) for k, f in zip(("KS", "CvM", "AD"), (ks_stat, cvm_stat, ad_stat))}

def power(draw, n_, reps=4000):
    xs_ = np.sort(draw((reps, n_)), axis=1)
    u_ = stats.norm.cdf(xs_)
    return {k: (f(u_) > crit[n_][k]).mean() for k, f in zip(("KS", "CvM", "AD"), (ks_stat, cvm_stat, ad_stat))}

alts = {"tails: Student t, 5 dof, scaled to unit variance": lambda s: rng.standard_t(5, size=s) * np.sqrt(3 / 5),
        "centre: normal shifted by 0.3": lambda s: rng.normal(.3, 1, size=s)}
res = {a: pd.DataFrame([power(d, n_) for n_ in ns], index=ns) for a, d in alts.items()}
for a, r in res.items():
    print(a); print(r.round(2).T.to_string())
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
for a_, (name, r) in zip(ax, res.items()):
    for col, k in zip([C.blue, C.orange, C.aqua], r.columns):
        a_.plot(ns, r[k], "o-", color=col, label=k)
    a_.set(xscale="log", xlabel="sample size n", title=name.split(":")[0].capitalize() + " departure"); a_.set_xticks(ns, ns); a_.minorticks_off()
ax[0].set_ylabel("fraction rejected at 5%"); ax[0].legend()
plt.show()
```

At a sample size of 100, all three tests have low power against the tail alternative. With 400 points, AD detects it in 53% of repeats. Tail weighting helps in this experiment and still leaves many misses. Other tail departures can produce different power rankings.

For the shift in the centre, both whole-curve scores outperform KS at a sample size of 100. Choose a score for the departure you care about and estimate its power under that departure.

**Quick check.** Several gaps grow but none exceeds the original maximum. Which tests can register the change?

::: details Answer
CvM and AD can increase because they sum contributions across the curve. KS only tracks the largest gap.
:::

## How do you test after fitting?

### Let the reference samples fit too

Suppose your question allows any normal mean and standard deviation. After you estimate them, the fitted CDF can absorb part of the sample's random variation. The fixed-parameter reference gives samples no opportunity to adjust the curve. It typically expects larger gaps and gives overly large KS p-values for this normality procedure.

With observations $2,4,6$, the fitted mean is $(2+4+6)/3=4$ and the sample standard deviation is $\sqrt{(4+0+4)/(3-1)}=2$. The standardized values $-1,0,1$ sum to zero. Values standardized with a known population mean have no such constraint.

First reproduce the shortcut on normal draws. `keepdims=True` keeps row means and standard deviations as columns so that broadcasting applies each fit to its row. Pass the fitted CDF as a **callable**, a function SciPy can call on new values. In the course's SciPy environment this avoids the `TypeError` seen with the distribution name and fitted `args`.
```python
rng = np.random.default_rng(3)
n, R = 50, 20000
X = rng.normal(size=(R, n))
Xs = np.sort(X, axis=1)
Z = (Xs - X.mean(1, keepdims=True)) / X.std(1, ddof=1, keepdims=True)         # fit mean and sd on each sample
D_fit = ks_stat(stats.norm.cdf(Z))
p_naive = stats.kstwo.sf(D_fit, n)                   # what kstest(x, "norm", args=(mean, sd)) reports
print("scipy kstest with fitted parameters on sample 0:",
      round(stats.kstest(X[0], stats.norm(X[0].mean(), X[0].std(ddof=1)).cdf).pvalue, 4), " mine:", round(float(p_naive[0]), 4))
print(f"naive p-values: mean {p_naive.mean():.3f} (uniform: 0.5), fraction below 0.05: {(p_naive < .05).mean():.4f}, above 0.95: {(p_naive > .95).mean():.3f}")
```

The shortcut rejects 0.01% of true normals at a nominal 5% threshold. The actual false rejection probability is called **test size**. Falling well below the intended size makes this test conservative and can cost power.

Use a **Lilliefors** reference, the KS distribution with parameters re-estimated in every repeat. For a normal sample, the true mean and scale cancel in the standardization, so simulations from the standard normal suffice. `searchsorted(..., side="left")` finds the first sorted score at least as large as the observed one. Count from there to include ties.
```python
# Lilliefors: the null of D when the fit is repeated every time. It does not depend on the true mean and sd, so one simulation serves all.
Xn = rng.normal(size=(R, n))                          # a second, independent simulation builds the null
D_null = np.sort(ks_stat(stats.norm.cdf(np.sort((Xn - Xn.mean(1, keepdims=True)) / Xn.std(1, ddof=1, keepdims=True), axis=1))))
p_lil = 1 - np.searchsorted(D_null, D_fit, side="left") / R
from statsmodels.stats.diagnostic import lilliefors
print("statsmodels lilliefors on sample 0:", round(lilliefors(X[0], dist="norm")[1], 3), " simulated:", round(float(p_lil[0]), 3))
print(f"Lilliefors p-values: fraction below 0.05 {(p_lil < .05).mean():.4f}")
```

The refitted reference rejects 5.3% of the simulated normals. On the first sample, the Statsmodels table gives 0.305 and simulation gives 0.295.

### Refit the family you propose

Use the [parametric bootstrap](04-goodness-of-fit-1.html) when you lack a ready-made reference. Fit and score the observed sample. Draw new samples of the same size from that fit. Estimate parameters separately for each draw and score each against its own fit.

For an exponential with lower endpoint fixed at zero, the scale is the mean. Observations $1,2,3$ give $(1+2+3)/3=2$. A draw of $1,2,6$ from that fit gets its own scale, $(1+2+6)/3=3$, before scoring.

If $K$ of $B$ simulated scores reach or exceed the observed one, report $(K+1)/(B+1)$. The extra count includes the observed statistic, so the smallest reportable value is $1/(B+1)$. For observed score 6 and simulated scores $2,4,6,9$, the estimate is $(2+1)/(4+1)=3/5$. Using a fitted model for the draws generally gives an approximate reference.

Define the exponential procedure with a switch to compare refitting and holding the scale fixed. The conditional expression for `s_` chooses one fitted scale per row or the original shared scale.
```python
def boot_p(x, B, rng, refit=True):
    """Parametric bootstrap p-value of the Anderson-Darling statistic for an exponential model.
    Fit the scale, simulate B samples of the same size from the fit, refit each one, compute the statistic."""
    n = len(x); scale = x.mean()
    stat = ad_stat(np.sort(stats.expon.cdf(x, scale=scale)))
    sim = rng.exponential(scale, size=(B, n))
    s_ = sim.mean(1, keepdims=True) if refit else scale
    stat_sim = ad_stat(np.sort(stats.expon.cdf(sim, scale=s_), axis=1))
    return (1 + (stat_sim >= stat).sum()) / (B + 1)
```

The return value estimates the tail for one observed sample. The refit switch changes the reference scores going into that estimate.

Now draw repeated datasets from a true exponential using the unit-scale gamma with shape one. On each dataset, apply both versions of the procedure. Compare their false rejection fractions.
```python
rng = np.random.default_rng(4)
n, outer, B = 40, 1500, 400
datasets = rng.gamma(1.0, 1.0, size=(outer, n))        # the model is true: exponential
p_norefit = np.array([boot_p(d, B, rng, refit=False) for d in datasets])
p_refit = np.array([boot_p(d, B, rng, refit=True) for d in datasets])
print(f"bootstrap WITHOUT refit: mean p {p_norefit.mean():.3f}, fraction below 0.05: {(p_norefit < .05).mean():.4f}")
print(f"bootstrap WITH refit:    mean p {p_refit.mean():.3f}, fraction below 0.05: {(p_refit < .05).mean():.4f}")
```

Skipping the refit rejects 0.2% of datasets. With refits, the rate rises to about 4.1%, much closer to the target.

Next let `scipy.stats.goodness_of_fit` fit and refit a normal model using AD. The list comprehension repeats the analysis on rows from the earlier normal simulation, with a seed for each call.
```python
# scipy does the same, for any distribution it can fit
t0 = np.array([stats.goodness_of_fit(stats.norm, X[i, :n], statistic="ad", n_mc_samples=199, rng=i).pvalue for i in range(600)])
print(f"scipy.stats.goodness_of_fit, normal, 600 samples of {n}: mean p {t0.mean():.3f}, fraction below 0.05: {(t0 < .05).mean():.3f}")
```

The rejection rate is 5.0% in this run. Here the true distribution is known by construction, so the fraction estimates how often this procedure produces a false alarm.

Plot the p-values to see how the two shortcuts affect the whole distribution. Under a calibrated continuous null with a continuous statistic, exact p-values are uniform. Finite simulation puts estimated p-values on a grid, so use the horizontal line as a guide.
```python hide
fig, ax = plt.subplots(2, 3, figsize=(9, 5), sharey=False)
panels = [(p_naive, "kstest after fitting (normal)", C.red), (p_lil, "Lilliefors", C.blue),
          (p_norefit, "bootstrap, no refit (exponential)", C.red), (p_refit, "bootstrap, refit by hand", C.blue),
          (t0, "scipy goodness_of_fit (normal)", C.blue)]
for a, (p, t, col) in zip(ax.flat, panels):
    a.hist(p, bins=20, range=(0, 1), color=col); a.axhline(len(p) / 20, color=C.ink, ls=":", lw=1)
    a.set_title(t, fontsize=10); a.set_xlabel("p-value")
a = ax.flat[5]
a.hist(D_fit, bins=40, density=True, color=C.blue, alpha=.6, label="D with refit (Lilliefors null)")
t_ = np.linspace(0, .3, 200); a.plot(t_, np.gradient(stats.kstwo.cdf(t_, n), t_), color=C.orange, label="D, parameters known")
a.set_title("The null of D moves left", fontsize=10); a.set_xlabel("D"); a.legend(fontsize=7)
ax[0, 0].set_ylabel("data sets"); ax[1, 0].set_ylabel("data sets")
plt.show()
```

Skipping refits shifts the p-values toward one. With refits the histograms are closer to flat. In the bottom-right panel the fitted KS histogram uses samples of size 50 and the known-parameter curve uses the later value `n = 40`. Use the matched-size p-value experiment above to isolate the effect of fitting.

### Return to the hadron sample

Apply fitted-normal KS and AD to all the hadron transformed size observations. The ordinary KS call shows the uncalibrated shortcut for comparison. Draw subsets without replacement to see what happens when each test has less information.
```python
# the real sample: is log f_size of hadrons normal?
res_ad = stats.goodness_of_fit(stats.norm, x, statistic="ad", n_mc_samples=999, rng=5)
res_ks = stats.goodness_of_fit(stats.norm, x, statistic="ks", n_mc_samples=999, rng=5)
naive = stats.kstest(x, stats.norm(x.mean(), x.std(ddof=1)).cdf)
print(f"n = {len(x)}  KS D = {res_ks.statistic:.4f}; naive kstest p = {naive.pvalue:.2e}; bootstrap p (KS) = {res_ks.pvalue:.3f}; AD = {res_ad.statistic:.1f}, bootstrap p = {res_ad.pvalue:.3f}")
sub = [stats.goodness_of_fit(stats.norm, np.random.default_rng(i).choice(x, 20, replace=False), statistic="ad", n_mc_samples=199, rng=i).pvalue for i in range(200)]
print(f"200 random subsamples of 20 hadrons: fraction rejecting normality at 5%: {(np.array(sub) < .05).mean():.3f}")
```

| Procedure | Score | Reported p-value |
|---|---:|---:|
| KS, fixed reference after fitting | 0.0614 | $2.44\times10^{-22}$ |
| KS, with refitting | 0.0614 | 0.001 |
| AD, with refitting | 39.9 | 0.001 |

Both refitted tests reject normality. Their p-values land at the simulation floor, $1/(999+1)=0.001$. A longer run would be needed to resolve a smaller tail probability.

With 20 observations per subset, AD rejects in 16.0% of the random subsets. In the other subsets the test has too little evidence to reject. The subsets come from one table, so the fraction describes this subsampling experiment.

**Quick check.** Your observed data get a fitted scale. What scale should you use to score a bootstrap draw?

::: details Answer
For drawing, use the scale from the observed data. For scoring, estimate and use the scale from that bootstrap sample.
:::

## How much does the departure matter?

### Put the size of the gap beside the p-value

If a detector alarms above a threshold, how different could the alarm probabilities be? An **effect size** measures the magnitude of a departure. Here $D$ bounds the difference between the sample and model CDF at every cutoff. The same bound applies to sample versus model fractions above a cutoff, because taking both complements preserves the gap. Sampling uncertainty still matters if you want a bound for the population.

For observations $2,4,9$ and the uniform model, two of the three observations are at or below 4, against the model's fraction $4/10$. The model therefore predicts an exceedance fraction $1-4/10$ compared with the observed $1-2/3$. The gap is $4/15$ either way. To decide whether it matters, ask what the difference in alarm counts would cost and how precisely you can estimate it.

Compare two unit-variance Student distributions with the fixed standard normal. The $t$ with 30 degrees of freedom departs less than the $t$ with three. The large-sample KS cutoff for a 5% test is approximately $1.358/\sqrt{n}$, where $n$ is sample size. Follow the median gap and the fraction of simulations that reject as you increase $n$.
```python hide
rng = np.random.default_rng(6)
def ks_p(D, n):
    return stats.kstwo.sf(D, n) if n <= 2000 else stats.kstwobign.sf(np.sqrt(n) * D)
alts = {"t, 30 dof": lambda s: rng.standard_t(30, size=s) * np.sqrt(28 / 30), "t, 3 dof": lambda s: rng.standard_t(3, size=s) / np.sqrt(3)}
sizes = [20, 100, 1000, 10000, 100000]
rows = []
for n_ in sizes:
    reps = {20: 3000, 100: 3000, 1000: 1500, 10000: 300, 100000: 60}[n_]
    row = {"n": n_}
    for name, draw in alts.items():
        Dv = np.array([ks_stat(np.sort(stats.norm.cdf(draw(n_)))) for _ in range(reps)])
        row[f"{name}: rejected"] = (ks_p(Dv, n_) < .05).mean(); row[f"{name}: median D"] = np.median(Dv)
    row["5% critical D"] = 1.358 / np.sqrt(n_)
    rows.append(row)
tab = pd.DataFrame(rows)
print(tab.round(3).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for name, col in zip(alts, [C.blue, C.orange]):
    ax[0].plot(tab.n, tab[f"{name}: rejected"], "o-", color=col, label=name)
    ax[1].plot(tab.n, tab[f"{name}: median D"], "o-", color=col, label=name)
ax[1].plot(tab.n, tab["5% critical D"], color=C.ink, ls="--", label="5% critical value")
ax[0].set(xscale="log", xlabel="sample size n", ylabel="fraction rejected at 5%", title="Both are rejected given enough data"); ax[0].legend()
ax[1].set(xscale="log", yscale="log", xlabel="sample size n", ylabel="KS distance D", title="D levels off at the size of the misfit"); ax[1].legend()
plt.show()
```

The milder departure rejects in 4.7% of repeats at a sample size of 20 and in every repeat at 100,000. At the largest size the median gap is about 0.006. Whether that gap matters depends on the relevant threshold and the cost of a probability error there.

The heavier-tailed alternative rejects in about half the repeats at a sample size of 100. Its median gap settles near 0.09. In the right panel the critical value keeps shrinking while each median approaches the gap between the underlying distributions.

**Quick check.** A large sample gives a small p-value and a small $D$. What else would you ask for before changing a threshold?

::: details Answer
Ask for the probability error and its uncertainty near that threshold, then compare them with the tolerance for the decision. The p-value measures evidence of a departure.
:::

### Does a larger model earn its extra parameters?

Recall [nested models](04-goodness-of-fit-1.html): restricting the larger model recovers the smaller one. The likelihood-ratio statistic asks how much better the larger model fits. If the maximized log-likelihoods are $-100$ and $-98$, doubling the gain gives $2[-98-(-100)]=4$.

$$q=2(\ell_1-\ell_0).$$

Here $\ell_0$ and $\ell_1$ are the maximized log-likelihoods of the smaller and larger models on the same sample. **Wilks' theorem** gives a large-sample $\chi^2_k$ reference in regular cases, with $k$ the number of extra independent parameters. It requires identifiable parameters, a smooth likelihood with nondegenerate information, and a true parameter in the interior of the allowed range.

The gamma family includes the exponential at shape one, an interior value of the positive shape parameter. Simulate exponential data and fit both families. Compare $q$ with the one-degree-of-freedom reference.
::: details Going deeper
`gamma_lr` fits gamma shape $a$ by Newton iteration on $\ln a-\psi(a)-s=0$. Here $s$ is the log of the sample mean minus the mean of the log observations, $\psi$ is the derivative of log gamma, and `polygamma(1, a)` is the derivative of $\psi$. The fitted scale is the sample mean divided by $a$. The iteration updates all rows at once.
:::
```python
rng = np.random.default_rng(7)
# Wilks: exponential (shape 1) nested in gamma (free shape). Maximum likelihood shape solved by Newton's method for all samples at once.
def gamma_lr(X):
    n = X.shape[1]; m = X.mean(1); s = np.log(m) - np.log(X).mean(1)
    a = (3 - s + np.sqrt((s - 3)**2 + 24 * s)) / (12 * s)
    for _ in range(30):
        a = a - (np.log(a) - special.digamma(a) - s) / (1 / a - special.polygamma(1, a))
    l1 = (a - 1) * np.log(X).sum(1) - n * a - n * a * np.log(m / a) - n * special.gammaln(a)
    l0 = -n * np.log(m) - n
    return 2 * (l1 - l0)
LR = gamma_lr(rng.exponential(size=(20000, 100)))
print(f"Wilks, 20000 samples of 100: mean LR {LR.mean():.3f} (chi2 1 dof: 1), 95th percentile {np.quantile(LR, .95):.3f} (3.841), rejected at 5%: {(LR > 3.841).mean():.4f}")
```

The simulated mean of $q$ is 1.029 and the nominal 5% test rejects 5.4% of true exponentials. The simulation is close to the large-sample reference at this sample size.

What if zero signal is an edge of the allowed range? A **boundary** is such an edge. For a peak with known shape and Gaussian noise, normalize the shape so that the unconstrained amplitude estimate has unit standard deviation. Under zero signal it is standard normal. With the restriction $A\ge 0$, negative fitted amplitudes are set to zero. For unconstrained fits $-2,0,1,2$, the gains $q$ are $0,0,1,4$.

In this example $q=\max(\hat A,0)^2$, with $\hat A$ the unconstrained normalized estimate. Half the null probability is at zero and the other half follows a $\chi^2_1$ law. For positive $q$, halve the chi-square upper tail. At $q=0$, the probability of a score at least as large is one.

Simulate the boundary case. The `@` operator projects each noise row onto the normalized shape. Compare the simulated positive tails with both references.
```python
# Boundary: amplitude A >= 0 of a peak with known position and width in 20 bins of unit Gaussian noise
shape = stats.norm.pdf(np.arange(20), 10, 2); shape /= np.sqrt((shape**2).sum())
Y = rng.normal(size=(200000, 20))
A_hat = Y @ shape                                    # least-squares amplitude, sd 1
q = np.where(A_hat > 0, A_hat**2, 0.0)               # LR statistic with the constraint A >= 0
print(f"boundary: fraction with q exactly 0: {(q == 0).mean():.4f} (theory 0.5)")
rows = [{"q": c, "simulated P(q > c)": (q > c).mean(), "chi2 1 dof": stats.chi2.sf(c, 1), "half chi2 1 dof": .5 * stats.chi2.sf(c, 1)} for c in (1, 2.71, 3.84, 6.63, 9)]
print(pd.DataFrame(rows).round(4).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
t = np.linspace(0, 10, 200)
ax[0].hist(LR, bins=50, range=(0, 10), density=True, color=C.blue, alpha=.6, label="simulated LR")
ax[0].plot(t[1:], stats.chi2.pdf(t[1:], 1), color=C.orange, label="chi2, 1 dof"); ax[0].set_ylim(0, 1.2)
ax[0].set(xlabel="likelihood ratio statistic", ylabel="density", title="Interior parameter: Wilks holds"); ax[0].legend()
ax[1].plot(t, [(q > c).mean() for c in t], color=C.blue, label="simulated")
ax[1].plot(t, stats.chi2.sf(t, 1), color=C.orange, ls="--", label="chi2, 1 dof")
ax[1].plot(t, .5 * stats.chi2.sf(t, 1), color=C.aqua, ls=":", lw=3, label="half chi2, 1 dof")
ax[1].set(yscale="log", xlabel="q", ylabel="P(statistic > q)", title="Boundary parameter: half the tail"); ax[1].legend()
plt.show()
```

The simulated fraction at zero is 0.4995. At the positive cutoffs in the table, the half-chi-square tail tracks the simulation. Using the plain chi-square tail would double the positive-score p-value and cost power.

If peak position is free, it has no meaning at zero amplitude and the half-rule need not hold. Repeat the whole peak search under the null, as in [Chapter 6](06-cern-find-a-particle.html).

### Which candidate ranks first?

For several candidate families, rank fits on the same observations with a penalty for extra parameters. The **Akaike information criterion** (AIC) and **Bayesian information criterion** (BIC) both start with negative twice the maximized log-likelihood. They charge different amounts per fitted parameter.

$$\mathrm{AIC}=2k-2\ell,\qquad \mathrm{BIC}=k\ln n-2\ell.$$

Here $k$ counts all fitted parameters, $n$ counts observations and $\ell$ is the maximized log-likelihood. Lower ranks first. If $n=100$ and fits with $k=2,3$ have $\ell=-100,-98$, their AIC scores are $4+200=204$ and $6+196=202$. Their BIC scores are $200+2\ln100$ and $196+3\ln100$, so BIC prefers the smaller fit because $\ln100>4$.

Fit five families to hadron image lengths, allowing location to vary. The candidates are the normal, lognormal, gamma, Weibull and logistic. A lognormal describes a positive variable whose logarithm is normal before adding a location shift. Weibull is a positive-support family before shifting, often used for lifetimes. Logistic is symmetric like the normal and has heavier tails. A location parameter shifts the distribution along the measurement axis. `dist.fit` returns the fitted parameters, unpacked by `*par`. Sum log densities for the log-likelihood of independent observations. Read `dAIC` as the gap above the smallest AIC.
```python
f_len = had.f_length.values
cands = {"normal": stats.norm, "lognormal": stats.lognorm, "gamma": stats.gamma, "Weibull": stats.weibull_min, "logistic": stats.logistic}
rows, fits = [], {}
for name, dist in cands.items():
    par = dist.fit(f_len); fits[name] = par
    ll = dist.logpdf(f_len, *par).sum(); k = len(par)
    rows.append({"model": name, "parameters": k, "log-lik": ll, "AIC": 2*k - 2*ll, "BIC": k*np.log(len(f_len)) - 2*ll})
tab = pd.DataFrame(rows).sort_values("AIC")
tab["dAIC"] = tab.AIC - tab.AIC.min()
print(tab.round(1).to_string(index=False))
best = tab.model.iloc[0]
```

The lognormal ranks first. Its AIC is 388.7 below gamma's and BIC gives the same ordering. A relative ranking leaves open how well any candidate describes the tail you need.

Check absolute fit of the selected family using AD with refits. The reference repeats the lognormal fit, treating the selected family as fixed for this diagnostic.
```python
gof = stats.goodness_of_fit(cands[best], f_len, statistic="ad", n_mc_samples=199, rng=8)
print(f"winner by AIC: {best}; Anderson-Darling with parametric bootstrap: AD = {gof.statistic:.1f}, p = {gof.pvalue:.3f}")
```

The AD score is 61.1 and the reported p-value is 0.005, the floor $1/(199+1)$. The test gives evidence against a lognormal description. The diagnostic tests that family and gives no verdict on every other candidate.

**Quick check.** Can a candidate rank first even when its fit misses the high quantile you care about?

::: details Answer
Yes. The criteria compare penalized likelihoods within the candidate list. Check the relevant quantile on a QQ plot and use an absolute fit diagnostic for the selected family.
:::

## How do you compare groups and screen many features?

### Which labels could have landed anywhere?

Do gamma and hadron transformed size observations follow the same distribution? The **two-sample KS distance** is $\max_x|F_a(x)-F_b(x)|$, with $F_a$ and $F_b$ the two ECDFs. The test compares their maximum gap with gaps that arise when both groups have the same distribution.

Try groups $(1,4)$ and $(2,3)$. At 1 the ECDFs are $1/2$ and zero, giving a gap of $1/2$. At 2 both are $1/2$, so the gap is zero. Checking the other jumps leaves a largest gap of $1/2$. One reassignment, $(1,2)$ and $(3,4)$, gives a gap of one at 2.

A [permutation test](02-probability-by-simulation.html) pools the values, rearranges the labels with group sizes fixed and recomputes the statistic. The hand reassignment is one possible reference outcome. This requires **exchangeability** under the null: allowed label rearrangements preserve the joint distribution. Independent draws from a common distribution satisfy this requirement. Ordered sensor readings and hourly rental counts may depend on their neighbours, so unrestricted shuffles can miscalibrate the test.

Compare random gamma and hadron samples of 300 points each. SciPy's two-sample KS call supplies a reference p-value. The permutation test uses KS distance as the score in a short `lambda` function. Use the upper tail since large distances indicate disagreement.
```python
rng = np.random.default_rng(9)
xg, xh = np.log(gam.f_size.values), x
# a real difference: gammas against hadrons, 300 of each
a, b = rng.choice(xg, 300, replace=False), rng.choice(xh, 300, replace=False)
ks = stats.ks_2samp(a, b)
perm = stats.permutation_test((a, b), lambda u, v: stats.ks_2samp(u, v).statistic, permutation_type="independent",
                              n_resamples=4999, alternative="greater", rng=10)
print(f"gamma vs hadron: KS D = {ks.statistic:.3f}, exact p = {ks.pvalue:.2e}; permutation p = {perm.pvalue:.4f} (smallest possible 0.0002)")
```

| Result | Value |
|---|---:|
| KS distance | 0.183 |
| Exact KS p-value under the continuous null | $8.02\times10^{-5}$ |
| Permutation p-value | 0.0002 |

Use the permutation result for inference. Repeated measurements in the pooled sample violate the continuous reference assumed by the exact KS calculation. Shuffling labels keeps those ties intact when labels are exchangeable. The permutation estimate is at its floor, $1/(4999+1)$, which limits the comparison of the two tails.

Now make repeated random splits from the same pool of hadrons. `np.split(..., 2)` gives two groups, and the leading `*` passes them as separate arguments. Use this experiment to check size when labels are assigned at random within one class.
```python
# size: split the hadrons at random into two groups of 300, many times
ps = np.array([stats.ks_2samp(*np.split(rng.choice(xh, 600, replace=False), 2)).pvalue for _ in range(3000)])
print(f"300 vs 300 from the same population: KS rejects {(ps < .05).mean():.3f} of the time; mean p {ps.mean():.3f}")
```

The test rejects in 3.6% of splits, below the 5% target. With finite group sizes, KS has a discrete set of possible distances. An exact test based on this grid can be conservative. The split experiment does not establish calibration for correlated readings.

**Quick check.** Would you shuffle individual hourly readings across two months to test for a shift?

::: details Answer
First check what can be exchanged under the null. Neighbouring readings can move together and demand can depend on hour or day. Unrestricted shuffles would break that structure. Use a design or reference that preserves the dependence and relevant conditions.
:::

### Which error can your team tolerate?

If every null is true, 100 tests at a 5% threshold give an expected $100\cdot0.05=5$ false rejections when each test has size 5%. A **family** is the set of tests behind one reporting decision. The **family-wise error rate** is the probability of any false rejection in that family. **Bonferroni** divides the family budget $\alpha$ among $m$ tests, rejecting at $\alpha/m$. The probability of any false rejection is at most the sum of the per-test probabilities, even if the tests depend on each other.

For screening you may prefer the **false discovery rate** (FDR), the expected fraction of false rejections among all rejections. For instance, one false rejection among four gives a false discovery proportion of $1/4$ in that run. Count it as zero in a run with no rejections, then average across runs to get FDR.

**Benjamini–Hochberg** (BH) limits FDR for valid p-values with independent tests or suitable positive dependence. Sort the p-values in increasing order and find the last rank $k$ satisfying $p_{(k)}\leq\alpha k/m$, where $p_{(k)}$ is the p-value at rank $k$. Reject all tests through that rank. The guarantee is an average over repeats. A single family can have a larger false share.

Try the p-values from exercise 5.4 in their original order: $0.01,0.04,0.03,0.2$. With $\alpha=0.06$ and $m=4$, compare each sorted p-value with its rank cutoff.

| Rank | Sorted p-value | BH cutoff | Meets cutoff? |
|---:|---:|---:|---|
| 1 | 0.01 | 0.015 | Yes |
| 2 | 0.03 | 0.030 | Yes |
| 3 | 0.04 | 0.045 | Yes |
| 4 | 0.20 | 0.060 | No |

BH rejects the first three in sorted order. Bonferroni uses $0.06/4=0.015$ for every test and rejects only the smallest. Check every rank. For the distinct sorted values $0.01,0.031,0.04,0.2$, rank two misses but rank three meets its cutoff. Rank two is still rejected.

An **adjusted p-value** is the smallest family target at which that hypothesis would be rejected by the procedure. For BH, compute each rank's candidate target $mp_{(j)}/j$. All ranks at or after yours can qualify you for rejection, so use the minimum of those candidates, capped at one. In the first hand example the candidates are $0.04,0.06,0.16/3,0.20$. The minima in sorted order are $0.04,0.16/3,0.16/3,0.20$. Return them to the order of the input before attaching them to the tests.

::: details Going deeper
`argsort` returns the indices that put values in increasing order. To take a minimum over the ranks at or after each position, reverse the candidates, apply `np.minimum.accumulate` and reverse back. Assign through the sort indices to restore input order.
:::

Write the adjustment once and use it to make decisions after each simulated family.
```python
def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(adj, 1); return out
```

The result has one adjusted value per input p-value, in input order. You can apply the same cutoff to those values that you would use on the family target.

Simulate families of 100 independent comparisons, with 20 shifted by 0.8 standard deviations. The two-sample $t$ test scores the mean difference relative to its estimated standard error. For each run count $V$, the number of false rejections, and $S$, the number of true departures detected. Record whether $V>0$, the false share $V/(V+S)$ with zero for an empty list, and the fraction of real effects detected.
```python
rng = np.random.default_rng(11)
m, n_per, m_real, shift, reps = 100, 30, 20, 0.8, 600
rows = {"uncorrected": [], "Bonferroni": [], "Benjamini-Hochberg": []}
for r in range(reps):
    A = rng.normal(size=(m, n_per)); Bm = rng.normal(size=(m, n_per)); Bm[:m_real] += shift       # first 20 tests are real effects
    p = stats.ttest_ind(A, Bm, axis=1).pvalue
    for name, rej in [("uncorrected", p < .05), ("Bonferroni", p < .05 / m), ("Benjamini-Hochberg", bh_adjust(p) < .05)]:
        V, S = rej[m_real:].sum(), rej[:m_real].sum()
        rows[name].append((V > 0, V / max(V + S, 1), S / m_real))
out = pd.DataFrame({k: np.mean(v, axis=0) for k, v in rows.items()}, index=["P(any false positive)", "false discovery proportion", "power"]).T
print(out.round(3).to_string())
print("matches scipy:", np.allclose(bh_adjust(p), stats.false_discovery_control(p)))
```

| Procedure | Runs with any false rejection | Mean false share | Power |
|---|---:|---:|---:|
| Uncorrected | 98.5% | 18.0% | 86.5% |
| Bonferroni | 3.8% | 0.7% | 28.8% |
| BH | 36.7% | 3.5% | 60.7% |

BH detects more true shifts than Bonferroni in this experiment. Its low mean false share can coexist with a substantial probability of at least one false rejection. The adjusted values also match SciPy's calculation for the last run.

Plot the last run's sorted p-values, the horizontal Bonferroni cutoff and the increasing BH cutoffs. Locate the last point on or below the BH line.
```python
fig, ax = plt.subplots(figsize=(6.4, 3.6))
o = np.sort(p); k = np.arange(1, m + 1)
ax.plot(k, o, ".", color=C.blue, label="sorted p-values (last data set)")
ax.plot(k, .05 * k / m, color=C.orange, label="BH line, q = 0.05")
ax.plot(k, np.full(m, .05 / m), color=C.aqua, ls="--", label="Bonferroni, 0.05 / m")
ax.set(xlim=(0, 40), ylim=(0, .12), xlabel="rank", ylabel="p-value", title="Benjamini-Hochberg: the last point under the line"); ax.legend()
plt.show()
```

Read the cutoff as a rank. Every point through that rank is rejected by BH, including earlier points that may sit above the line.

**Quick check.** You need a short list to investigate changes in many sensors. When might BH be appropriate?

::: details Answer
Use BH if an average false share is the relevant guarantee and the dependence assumptions fit your tests. If a single erroneous claim would be costly, consider Bonferroni after checking that the individual tests give valid p-values.
:::

### If you see this, use this

Plot first to locate the error. Reproduce every fit inside the reference experiment. Report the size of the discrepancy at the cutoff that matters.

| If you see this | Use this |
|---|---|
| A continuous model fixed in advance | PIT-based KS, CvM or tail-weighted AD |
| Parameters estimated on the tested sample | Lilliefors or a parametric bootstrap with refits |
| Nested models with a regular interior null | Likelihood ratio with the large-sample chi-square reference |
| Competing models on the same observations | AIC or BIC for rank, then plots and an absolute fit check |
| Exchangeable group labels | Two-sample KS or a permutation test |
| Many claims from one family | Bonferroni for any false rejection, BH for the expected false share |

A ranking always has a winner, even when every candidate misses the tail that matters. Check the winning model against the data before using it.

## Exercises

Implement each stub before opening the solution. The check tests its result and prints confirmation when the assertions pass.

**5.1** Write `ks_statistic(x, cdf)` for a fully specified model. Supply the CDF as a function that accepts an array. Compare the CDF at each sorted value with both edges of the empirical step.

```python exercise=5.1
def ks_statistic(x, cdf):
    """Kolmogorov-Smirnov distance between the ECDF of x and a fully specified model cdf (a callable).
    Remember the ECDF jumps: check the gap on both sides of each step."""
    raise NotImplementedError
```

```python check=5.1
r = np.random.default_rng(0)
s = r.normal(size=40)
assert abs(ks_statistic(s, stats.norm.cdf) - stats.kstest(s, "norm").statistic) < 1e-10, "must equal scipy's statistic"
e = r.exponential(size=60)
assert abs(ks_statistic(e, stats.norm.cdf) - stats.kstest(e, "norm").statistic) < 1e-10, "also when the model is wrong"
assert abs(ks_statistic([0.5], lambda v: np.clip(v, 0, 1)) - 0.5) < 1e-12, "one point at 0.5 against uniform: the gap is 0.5"
print("5.1 correct")
```

```python solution=5.1
def ks_statistic(x, cdf):
    u = np.sort(cdf(np.asarray(x, float))); n = len(u); i = np.arange(1, n + 1)
    return float(max((i / n - u).max(), (u - (i - 1) / n).max()))
```

**5.2** Write `lilliefors_normal(x, B, seed)`: the KS statistic with fitted mean and standard deviation and its p-value by parametric bootstrap with refitting. Use the same sample size and standard-deviation convention for every draw. Count ties in the simulated tail.

```python exercise=5.2
def lilliefors_normal(x, B=2000, seed=0):
    """KS test of normality with mean and sd fitted from x. Return (D, p) where p comes from a parametric
    bootstrap: simulate B normal samples of the same size from the fit, REFIT each, compute D."""
    raise NotImplementedError
```

```python check=5.2
from statsmodels.stats.diagnostic import lilliefors as _lf
r = np.random.default_rng(1)
s = r.normal(5, 2, size=60)
D, p = lilliefors_normal(s)
Dsm, psm = _lf(s, dist="norm")
assert abs(D - Dsm) < 1e-9, "D uses the fitted mean and sd (ddof=1 for sd)"
assert abs(p - psm) < 0.08, f"p should be close to the Lilliefors p-value {psm:.3f}, got {p:.3f}"
e = r.exponential(size=80)
assert lilliefors_normal(e)[1] < 0.01, "an exponential sample is clearly not normal"
ps = np.array([lilliefors_normal(np.random.default_rng(1000 + i).normal(size=30), B=500, seed=i)[1] for i in range(400)])
assert 0.02 < (ps < .05).mean() < 0.09, f"under the null about 5% of p-values should fall below 0.05, got {(ps < .05).mean():.3f}"
print("5.2 correct")
```

```python solution=5.2
def lilliefors_normal(x, B=2000, seed=0):
    x = np.asarray(x, float); n = len(x)
    def stat(a):
        z = (np.sort(a, axis=-1) - a.mean(-1, keepdims=True)) / a.std(-1, ddof=1, keepdims=True)
        u = stats.norm.cdf(z); i = np.arange(1, n + 1)
        return np.maximum((i / n - u).max(-1), (u - (i - 1) / n).max(-1))
    D = float(stat(x))
    sim = stat(np.random.default_rng(seed).normal(size=(B, n)))
    return D, float((1 + (sim >= D).sum()) / (B + 1))
```

**5.3** Write `lr_pvalue(loglik0, loglik1, df, boundary)` for the likelihood-ratio test, with the half-$\chi^2$ rule for the single nonnegative amplitude case. Count all null scores when the observed score is zero. If numerical error gives a slightly negative gain, treat it as zero.

```python exercise=5.3
def lr_pvalue(loglik0, loglik1, df=1, boundary=False):
    """Likelihood-ratio p-value. q = 2 (loglik1 - loglik0). With boundary=True (df must be 1) the null
    distribution is half chi2 with 0 dof (a point mass at 0) and half chi2 with 1 dof."""
    raise NotImplementedError
```

```python check=5.3
assert abs(lr_pvalue(-100, -98.0, 1) - stats.chi2.sf(4.0, 1)) < 1e-12, "q = 4, one dof"
assert abs(lr_pvalue(-100, -98.0, 1, boundary=True) - 0.5 * stats.chi2.sf(4.0, 1)) < 1e-12, "boundary halves the tail"
assert abs(lr_pvalue(-100, -97.0, 3) - stats.chi2.sf(6.0, 3)) < 1e-12, "three dof"
assert lr_pvalue(-100, -100.0, 1, boundary=True) == 1.0, "q = 0 on the boundary: p = 1"
assert lr_pvalue(-100, -100.3, 1) == 1.0 or abs(lr_pvalue(-100, -100.3, 1) - 1) < 1e-9, "negative q (optimiser noise) should give p = 1, not an error"
print("5.3 correct")
```

```python solution=5.3
def lr_pvalue(loglik0, loglik1, df=1, boundary=False):
    q = max(2 * (loglik1 - loglik0), 0.0)
    if q == 0:
        return 1.0
    p = stats.chi2.sf(q, df)
    return float(0.5 * p if boundary else p)
```

**5.4** Write `bh_adjusted(p)` for Benjamini–Hochberg adjusted p-values. Trace the running minima in sorted order first, then return the values in input order.

```python exercise=5.4
def bh_adjusted(p):
    """Benjamini-Hochberg adjusted p-values, in the original order: sort, multiply by m / rank,
    take the running minimum from the largest down, cap at 1."""
    raise NotImplementedError
```

```python check=5.4
r = np.random.default_rng(2)
p = np.concatenate([r.random(70), r.random(30) * 0.01])
assert np.allclose(bh_adjusted(p), stats.false_discovery_control(p)), "must match the standard BH adjustment"
q = bh_adjusted([0.01, 0.04, 0.03, 0.2])
assert np.allclose(q, [0.04, 0.0533333333, 0.0533333333, 0.2]), f"hand example: got {q}"
assert (bh_adjusted(p) <= 1).all() and (bh_adjusted(p) >= p - 1e-12).all(), "adjusted values lie between p and 1"
print("5.4 correct")
```

```python solution=5.4
def bh_adjusted(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(adj, 1.0)
    return out
```

**5.5** Write `ad_statistic(x, cdf)` for the Anderson–Darling statistic of a fully specified model. Start with the sorted PIT values and pair the lowest with the highest in the logarithm sum. The supplied examples keep model probabilities inside the unit interval.

```python exercise=5.5
def ad_statistic(x, cdf):
    """Anderson-Darling statistic A2 = -n - (1/n) sum_{i=1}^n (2i-1) [ln u_(i) + ln(1 - u_(n+1-i))],
    where u_(1) <= ... <= u_(n) are the sorted model CDF values of the sample."""
    raise NotImplementedError
```

```python check=5.5
r = np.random.default_rng(3)
s = r.normal(size=25)
u = np.sort(stats.norm.cdf(s)); n = 25
ref = -n - sum((2*(i+1) - 1) * (np.log(u[i]) + np.log(1 - u[n-1-i])) for i in range(n)) / n
assert abs(ad_statistic(s, stats.norm.cdf) - ref) < 1e-9, f"expected {ref:.5f}"
assert ad_statistic(r.normal(1.5, 1, size=200), stats.norm.cdf) > 10, "a shifted sample gives a large A2"
assert ad_statistic(r.normal(size=2000), stats.norm.cdf) < 6, "a correct model gives A2 of order 1"
print("5.5 correct")
```

```python solution=5.5
def ad_statistic(x, cdf):
    u = np.sort(cdf(np.asarray(x, float))); n = len(u); i = np.arange(1, n + 1)
    return float(-n - np.sum((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1]))) / n)
```

## What a company would ask

**“Our simulator assumes Gaussian noise. Can we use it for rare alarms?”** Deliver QQ and PIT plots, an AD test with refits and a table of observed and predicted exceedance rates at the operating threshold. State the uncertainty in the observed rate and which departures your sample could plausibly detect.

**“Twelve sensors changed between two months. Which should we investigate?”** Ask how many sensors were tested and how measurements depend on earlier readings. Once individual p-values are valid, use BH for a screening list and give adjusted p-values alongside shifts in sensor units. Agree on the cost of a false lead before setting the family target. [The sensor case](14-sensors-hydraulic.html) applies distribution checks to changing measurements.

**“Which distribution should we use for repair costs?”** Fit the candidates to the same costs. Give their AIC and BIC, check the leading fit with a QQ plot and a refitted test, and show how the estimated high percentile affects the amount the team would set aside.

## Interview

**Why are the usual KS p-values too large after fitting a normal on the same sample?**

::: details Answer
The fit absorbs some sampling variation. The fixed reference expects larger gaps than the refitted-normal reference and overestimates the tail area. Use the Lilliefors reference or simulate and refit each draw.
:::

**A normality test rejects on a million rows. What do you do?**

::: details Answer
Locate the departure with QQ and PIT plots. Report the KS distance or the error at the cutoff you use. Compare the magnitude and its uncertainty with the tolerance for operating decisions.
:::

**AIC picks the best of five models. Can you sign off on the winner?**

::: details Answer
Check the fit of the leading candidate with plots and an absolute fit diagnostic. In this example, the lognormal led by 388.7 AIC units and still failed its refitted AD test.
:::

## Take it further

Choose the lognormal or gamma family and simulate samples from it. Repeat `scipy.stats.goodness_of_fit` with 199 and 999 simulations per sample. For p-values near 0.05, change the seed on the same sample to see how much the decision depends on Monte Carlo noise. Compare that variation with the rejection fraction across fresh samples.

References

- Lilliefors, “On the Kolmogorov–Smirnov test for normality with mean and variance unknown”, Journal of the American Statistical Association 62 (1967).
- Benjamini and Hochberg, “Controlling the false discovery rate”, Journal of the Royal Statistical Society B 57 (1995).
- Cowan, *Statistical Data Analysis*, Oxford University Press (1998).
- Burnham and Anderson, *Model Selection and Multimodel Inference*, Springer (2002).
