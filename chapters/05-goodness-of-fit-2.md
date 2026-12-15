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

Your team has a sample of 6688 measurements and a simulation that assumes they are normal. Someone fits a mean and a standard deviation, calls `kstest`, and gets a comfortable p-value. The simulation goes into production. Months later a risk number built on the tails is off, and the p-value that blessed the model turns out to have been too large from the start, because the parameters were fitted from the very sample being tested.

In this chapter you test whole distributions. You verify each null distribution by simulation, you watch the fitted-parameter trap push p-values the wrong way and then fix it by refitting, and you learn to read a p-value next to the size of the misfit, to rank models without confusing ranking with testing, and to correct for running many tests.

## The data

The `magic` table has one row per simulated event in the MAGIC gamma-ray telescope: ten image-shape features and `is_gamma`, 1 for a gamma-ray signal (12 332 rows) and 0 for hadron background (6688 rows). Features are simulated, not measured, and the class ratio is not the one in the sky; for this chapter the rows are just samples.

The main sample is the logarithm of `f_size`, the total light in the image, for the hadrons. It is mildly skewed, as the output shows, and it is large enough to show every effect of sample size. `f_length` for the hadrons serves as a second sample for model ranking. Subsamples of 20 or 300 events give the small-sample cases.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from scipy import stats, special, optimize

magic = load("magic")
had = magic[magic.is_gamma == 0]
gam = magic[magic.is_gamma == 1]
print(magic.is_gamma.value_counts().rename({0: "hadron", 1: "gamma"}).to_string())
x = np.log(had.f_size.values)          # log of the total light of each hadron image
print(f"n = {len(x)}, mean {x.mean():.3f}, sd {x.std(ddof=1):.3f}, skewness {stats.skew(x):.2f}, excess kurtosis {stats.kurtosis(x):.2f}")
```

## Looking at a distribution first

Before any test, draw the sample against the model. Four pictures, all made from the same two ingredients: the sorted data and the model CDF $F$.

- The **ECDF** $F_n(x)$ is the fraction of points at or below $x$. It is the data's own cumulative curve.
- The **QQ plot** puts sample quantiles against model quantiles. A straight line on the diagonal means agreement; curvature at the ends means different tails.
- The **PP plot** puts the model probability $F(x_{(i)})$ of each sorted point against $(i - 1/2)/n$. It is the ECDF seen through the model.
- The **probability integral transform** (PIT): if $X$ follows $F$ then $F(X)$ is uniform on 0 to 1. A histogram of $F(x_i)$ should be flat. This is the same fact as in chapter 2, and it is the reason one table of critical values can serve every continuous model.

The figure uses the fitted normal. Because the parameters were fitted on this sample, the grey 95% band is only a guide.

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
ax[2].set(xlabel="expected probability", ylabel="model probability of the point", title="PP, with 95% band")
ax[3].hist(u, bins=20, range=(0, 1), color=C.blue)
ax[3].axhline(n / 20, color=C.orange)
ax[3].set(xlabel="PIT value", ylabel="points", title="PIT histogram")
plt.show()
print(f"largest gap between ECDF and fitted normal: {np.max(np.abs(np.arange(1, n + 1) / n - u)):.3f}; DKW half-width {eps:.3f}")
```

The ECDF and the fitted normal look close, which is why the ECDF alone is a poor diagnostic. The other three panels say how it fails: the QQ plot bends away from the line at both ends, with the upper tail heavier and the lower tail lighter than a normal, and the PIT histogram has too few points in the first bin and too many in the last. That is the right skew of 0.54 seen from three angles. The largest gap between ECDF and model is 0.061, well above the 0.017 half-width of the band.

## Tests with a fully specified null

Three statistics turn "the ECDF is far from $F$" into a number. With $u_{(i)} = F(x_{(i)})$ the sorted PIT values:

- **Kolmogorov-Smirnov**: $D = \max_x |F_n(x) - F(x)|$, the largest gap.
- **Cramér-von Mises**: $W^2 = n\int (F_n - F)^2\,dF$, the squared gap summed over the whole curve.
- **Anderson-Darling**: $A^2 = n\int (F_n - F)^2 / [F(1-F)]\,dF$, the same with a weight that blows up in the tails.

Each is a function of the PIT values only, so when $F$ is fully specified in advance the null distribution is the same for every continuous $F$. The code writes the three by hand, checks that claim by simulation with three very different models, and compares with scipy. (`scipy.stats.anderson` only covers a few distributions with fitted parameters, so the fully specified Anderson-Darling has to be your own.)

```python
def ks_stat(u):
    """KS distance of sorted PIT values u (rows): largest gap between the ECDF and the uniform CDF."""
    n = u.shape[-1]; i = np.arange(1, n + 1)
    return np.maximum((i / n - u).max(-1), (u - (i - 1) / n).max(-1))

def cvm_stat(u):
    n = u.shape[-1]; i = np.arange(1, n + 1)
    return 1 / (12 * n) + ((u - (2 * i - 1) / (2 * n))**2).sum(-1)

def ad_stat(u):
    n = u.shape[-1]; i = np.arange(1, n + 1)
    u = np.clip(u, 1e-15, 1 - 1e-15)                  # a point deep in the tail can reach 0 or 1 in floating point
    return -n - ((2 * i - 1) * (np.log(u) + np.log1p(-u[..., ::-1]))).sum(-1) / n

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

# agreement with scipy on one sample
s = np.sort(rng.normal(size=n)); us = stats.norm.cdf(s)
r_ks, r_cv = stats.kstest(s, "norm"), stats.cramervonmises(s, "norm")
print(f"KS: mine {ks_stat(us):.5f}, scipy {r_ks.statistic:.5f}   CvM: mine {cvm_stat(us):.5f}, scipy {r_cv.statistic:.5f}")
print(f"p-values: KS scipy {r_ks.pvalue:.3f} vs simulated {(null['KS'] >= ks_stat(us)).mean():.3f};  CvM scipy {r_cv.pvalue:.3f} vs simulated {(null['CvM'] >= cvm_stat(us)).mean():.3f}")
```

The 95th percentiles agree across a normal, an exponential and a Cauchy model and with the uniform reference: 0.188, 0.187, 0.188 against 0.189 for $D$, and likewise for the other two. My statistics reproduce scipy's to five digits, and the simulated p-values match scipy's exact ones (0.924 against 0.926 for KS, 0.953 against 0.954 for CvM). The null is verified.

Now power. The null is a standard normal; the alternatives are a $t$ distribution with 5 degrees of freedom rescaled to unit variance, which differs from the normal mainly in the tails, and a normal shifted by 0.3, which differs in the centre. Critical values come from the simulation above, for each $n$.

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

For the tail departure all three tests are weak: at $n = 100$ they reject 7% to 9% of the time, barely above the 5% of a true model. At $n = 400$ KS rejects 42%, CvM 40% and AD 53%. Anderson-Darling wins because its weight looks at the tails. For the shifted centre at $n = 100$ KS reaches 74%, CvM 82% and AD 83%: KS, the gap at a single point, is the least powerful there, and the tests that use the whole curve do better. If you suspect the tails, use Anderson-Darling, and expect to need hundreds of points.

## The trap: parameters fitted from the same sample

Now the situation you meet in practice: the model is "a normal", not "a normal with mean 1.05 and sd 0.158". You estimate $\mu$ and $\sigma$ from the sample and then test the sample against that fit. The fitted curve has been pulled toward the data, so the gap is smaller than it would be for a fixed model. The null distribution for fixed parameters is therefore the wrong one, and it errs in a known direction: its p-values are too large and bad models pass.

Simulation, 20 000 samples of 50 points from a true normal. Each sample gets its own fitted mean and sd, then $D$ and the p-value from the fixed-parameter distribution, which is exactly what `kstest` computes if you hand it the fitted values. Then the Lilliefors null: simulate $D$ with the fit repeated on every simulated sample. For a normal the result does not depend on the true $\mu$ and $\sigma$, so one simulation suffices.

A note for your own code: with scipy 1.18.1 the call `stats.kstest(x, "norm", args=(mu, sd))` fails with a `TypeError`, while passing a callable such as `stats.norm(mu, sd).cdf` works. The code below uses the callable.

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

# Lilliefors: the null of D when the fit is repeated every time. It does not depend on the true mean and sd, so one simulation serves all.
Xn = rng.normal(size=(R, n))                          # a second, independent simulation builds the null
D_null = np.sort(ks_stat(stats.norm.cdf(np.sort((Xn - Xn.mean(1, keepdims=True)) / Xn.std(1, ddof=1, keepdims=True), axis=1))))
p_lil = 1 - np.searchsorted(D_null, D_fit, side="left") / R
from statsmodels.stats.diagnostic import lilliefors
print("statsmodels lilliefors on sample 0:", round(lilliefors(X[0], dist="norm")[1], 3), " simulated:", round(float(p_lil[0]), 3))
print(f"Lilliefors p-values: fraction below 0.05 {(p_lil < .05).mean():.4f}")
```

With the fixed-parameter null the p-values pile up near 1: their mean is 0.783 instead of 0.5, 22.9% exceed 0.95, and only 0.01% fall below 0.05. A test meant to reject 5% of true models almost never rejects. With the Lilliefors null the rate is 5.3% and the histogram is flat. On sample 0 statsmodels gives 0.305 and my simulation 0.295.

Lilliefors tables exist only for a few families. The general tool is the **parametric bootstrap**, written here by hand for an exponential model with the Anderson-Darling statistic:

1. Fit the model to the data and compute the statistic.
2. Simulate $B$ samples of the same size from the fitted model.
3. **Refit** the model on each simulated sample and compute the statistic with that refit.
4. The p-value is the fraction of simulated statistics at least as large as the observed one.

Step 3 is the step people skip. The code runs the procedure on 1500 samples that really are exponential, with and without the refit.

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

rng = np.random.default_rng(4)
n, outer, B = 40, 1500, 400
datasets = rng.gamma(1.0, 1.0, size=(outer, n))        # the model is true: exponential
p_norefit = np.array([boot_p(d, B, rng, refit=False) for d in datasets])
p_refit = np.array([boot_p(d, B, rng, refit=True) for d in datasets])
print(f"bootstrap WITHOUT refit: mean p {p_norefit.mean():.3f}, fraction below 0.05: {(p_norefit < .05).mean():.4f}")
print(f"bootstrap WITH refit:    mean p {p_refit.mean():.3f}, fraction below 0.05: {(p_refit < .05).mean():.4f}")

# scipy does the same, for any distribution it can fit
t0 = np.array([stats.goodness_of_fit(stats.norm, X[i, :n], statistic="ad", n_mc_samples=199, rng=i).pvalue for i in range(600)])
print(f"scipy.stats.goodness_of_fit, normal, 600 samples of {n}: mean p {t0.mean():.3f}, fraction below 0.05: {(t0 < .05).mean():.3f}")
```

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

Without the refit the mean p-value is 0.703 and 0.2% of data sets fall below 0.05: the same disease as `kstest` after fitting. With the refit the mean is 0.504 and 4.1% fall below 0.05, flat to within the noise of 1500 data sets. `scipy.stats.goodness_of_fit` does steps 1 to 4 for any distribution it can fit; on 600 normal samples its rejection rate is 5.0% and the mean p-value 0.491. The bottom right panel shows why the naive null is wrong: the distribution of $D$ moves to the left when the fit is repeated every time.

Now the real sample, with all 6688 hadrons and the test for normality. The next block gives the verdict.

```python
# the real sample: is log f_size of hadrons normal?
res_ad = stats.goodness_of_fit(stats.norm, x, statistic="ad", n_mc_samples=999, rng=5)
res_ks = stats.goodness_of_fit(stats.norm, x, statistic="ks", n_mc_samples=999, rng=5)
naive = stats.kstest(x, stats.norm(x.mean(), x.std(ddof=1)).cdf)
print(f"n = {len(x)}  KS D = {res_ks.statistic:.4f}; naive kstest p = {naive.pvalue:.2e}; bootstrap p (KS) = {res_ks.pvalue:.3f}; AD = {res_ad.statistic:.1f}, bootstrap p = {res_ad.pvalue:.3f}")
sub = [stats.goodness_of_fit(stats.norm, np.random.default_rng(i).choice(x, 20, replace=False), statistic="ad", n_mc_samples=199, rng=i).pvalue for i in range(200)]
print(f"200 random subsamples of 20 hadrons: fraction rejecting normality at 5%: {(np.array(sub) < .05).mean():.3f}")
```

The naive `kstest` p-value is $2\times 10^{-22}$ and the bootstrap p-values are 0.001, the smallest a run of 999 simulations can give; $D = 0.061$ and $A^2 = 39.9$. The log of `f_size` is not normal. That agrees with the plots, and it is also a statement about 6688 points. Draw 200 random subsamples of 20 hadrons and the same test rejects normality only 16.0% of the time. **What to conclude from each:** "rejected" says the normal is not the exact distribution; "not rejected at $n = 20$" says only that 20 points cannot tell.

## Sample size, likelihood ratios and model choice

Is the rejection above important? The p-value cannot say, because it mixes the size of the misfit with the sample size. The experiment uses a fully specified $N(0,1)$ null and two alternatives scaled to unit variance: a Student $t$ with 30 degrees of freedom, a trivial departure from normal, and a $t$ with 3 degrees of freedom, a heavy-tailed one. For $n$ from 20 to 100 000 it records the rejection rate and the median $D$.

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

The trivial departure is rejected 4.7% of the time at $n = 20$ and 6.4% at 1000, but at $n = 10^5$ it is rejected in every simulation. The heavy tail is accepted 93% of the time at $n = 20$ and rejected 51.5% at 100 and always from 1000 on. Look at the median $D$ (right panel): for the heavy tail it settles near 0.09, the real largest gap between the two CDFs; for the trivial departure it settles near 0.006. The p-value moves because the critical value, $1.358/\sqrt{n}$, shrinks past the fixed $D$. So report $D$ beside the p-value. It has a direct reading: no cumulative probability is wrong by more than $D$. A $D$ of 0.006 will not change a decision; 0.09 may.

Next, **likelihood ratios** for nested models. For nested models with $k$ extra parameters the statistic $q = 2(\ell_1 - \ell_0)$ follows $\chi^2_k$ (Wilks' theorem) if the extra parameters are interior to their range and the sample is large. Test it: samples of 100 from an exponential, compared with a gamma with free shape (the exponential is shape 1, so $k = 1$). The shape is solved by Newton iteration for all samples at once. Then the case Wilks does not cover: an amplitude $A \ge 0$ of a peak at a known position and width in 20 bins of unit noise, tested against $A = 0$. The value zero sits on the boundary, so half of the data sets have a best fit at $A = 0$ and give $q = 0$.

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

Wilks holds in the interior: the mean of $q$ is 1.029 and the test at the $\chi^2_1$ 5% level rejects 5.4% of true exponentials, a small excess at $n = 100$. On the boundary, exactly 49.95% of data sets have $q = 0$, and the tail is half of $\chi^2_1$: $P(q > 2.71)$ is 0.0496 where $\chi^2_1$ gives 0.0997 and half of it 0.0499; at $q = 6.63$ it is 0.0051 against 0.0100. Using the plain $\chi^2_1$ doubles your p-value and costs you power. If the peak position is also free, even the half rule fails, because the position is not defined when $A = 0$; that case needs toys (chapter 6).

**Ranking models.** AIC $= 2k - 2\ell$ and BIC $= k\ln n - 2\ell$ rank models by fit with a penalty for parameters. They are not tests. Five candidate distributions for the hadron `f_length`, fitted by `scipy` with location free, give the ranking in the table.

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
gof = stats.goodness_of_fit(cands[best], f_len, statistic="ad", n_mc_samples=199, rng=8)
print(f"winner by AIC: {best}; Anderson-Darling with parametric bootstrap: AD = {gof.statistic:.1f}, p = {gof.pvalue:.3f}")
```

The lognormal wins by 388.7 in AIC over the gamma, and BIC ranks the models the same way. Yet the Anderson-Darling bootstrap on the winner rejects it: $A^2 = 61.1$, $p = 0.005$ (the floor for 199 simulations). The best of five bad models is still a bad model. AIC says which of the candidates is closest, never whether the closest is close enough; ask the test as well.

## Comparing samples, and testing many things at once

To ask whether two samples come from the same distribution you can use the two-sample KS test, which needs no model, or a **permutation test**: pool the samples, shuffle the labels many times, recompute the statistic and read the tail. Permutation works with any statistic. Here the statistic is the KS distance itself, for 300 gammas against 300 hadrons, and the test is then checked for size on pure-hadron splits.

```python
rng = np.random.default_rng(9)
xg, xh = np.log(gam.f_size.values), x
# a real difference: gammas against hadrons, 300 of each
a, b = rng.choice(xg, 300, replace=False), rng.choice(xh, 300, replace=False)
ks = stats.ks_2samp(a, b)
perm = stats.permutation_test((a, b), lambda u, v: stats.ks_2samp(u, v).statistic, permutation_type="independent",
                              n_resamples=4999, alternative="greater", rng=10)
print(f"gamma vs hadron: KS D = {ks.statistic:.3f}, exact p = {ks.pvalue:.2e}; permutation p = {perm.pvalue:.4f} (smallest possible 0.0002)")

# size: split the hadrons at random into two groups of 300, many times
ps = np.array([stats.ks_2samp(*np.split(rng.choice(xh, 600, replace=False), 2)).pvalue for _ in range(3000)])
print(f"300 vs 300 from the same population: KS rejects {(ps < .05).mean():.3f} of the time; mean p {ps.mean():.3f}")
```

The two classes differ: $D = 0.183$, exact p = $8\times 10^{-5}$, permutation p = 0.0002, the smallest value 4999 shuffles can give. The permutation test agrees with the exact one. Splitting the hadrons at random into two groups of 300, the KS test rejects 3.6% of the time, with a mean p-value of 0.522: slightly conservative, as the exact KS test is because $D$ takes only discrete values. A caution that the simulation does not cover: both tests need exchangeable points. Hourly bike counts or sensor readings in time order are not, and the p-value will be too small.

**Many tests.** Run 100 tests at 5% and about five are "significant" even if nothing is going on. The simulation below runs 100 two-sample comparisons, 80 with no difference and 20 with a shift of 0.8 standard deviations, 600 times. **Bonferroni** rejects only below $0.05/m$. **Benjamini-Hochberg** (BH) controls the expected share of false discoveries among the rejections: sort the p-values, find the largest $k$ with $p_{(k)} \le 0.05\,k/m$, and reject the first $k$.

```python
def bh_adjust(p):
    """Benjamini-Hochberg adjusted p-values (q-values)."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m); out[o] = np.minimum(adj, 1); return out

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

fig, ax = plt.subplots(figsize=(6.4, 3.6))
o = np.sort(p); k = np.arange(1, m + 1)
ax.plot(k, o, ".", color=C.blue, label="sorted p-values (last data set)")
ax.plot(k, .05 * k / m, color=C.orange, label="BH line, q = 0.05")
ax.plot(k, np.full(m, .05 / m), color=C.aqua, ls="--", label="Bonferroni, 0.05 / m")
ax.set(xlim=(0, 40), ylim=(0, .12), xlabel="rank", ylabel="p-value", title="Benjamini-Hochberg: the last point under the line"); ax.legend()
plt.show()
```

Uncorrected, 98.5% of the runs contain at least one false positive and 18.0% of the declared discoveries are false. Bonferroni almost never errs (3.8% of runs, 0.7% false discoveries) but finds 28.8% of the real effects. BH finds 60.7% with 3.5% of discoveries false, under its 5% target. BH does not control the chance of any false positive (36.7% of runs here), and a single run can exceed 5%: the guarantee is on average. Choose it when you are screening many features and can tolerate a few false leads, as in sensor drift in chapter 14, and Bonferroni when one false claim is costly. The hand-written `bh_adjust` matches `scipy.stats.false_discovery_control`.

## Exercises

Five exercises, each with a stub that fails its check.

**5.1** Write `ks_statistic(x, cdf)` for a fully specified model.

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

**5.2** Write `lilliefors_normal(x, B, seed)`: the KS statistic with fitted mean and standard deviation and its p-value by parametric bootstrap with refitting.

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

**5.3** Write `lr_pvalue(loglik0, loglik1, df, boundary)` for the likelihood-ratio test, with the half-$\chi^2$ rule for a boundary parameter.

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

**5.4** Write `bh_adjusted(p)` for Benjamini-Hochberg adjusted p-values.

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

**5.5** Write `ad_statistic(x, cdf)` for the Anderson-Darling statistic of a fully specified model.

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

**"Our simulator assumes Gaussian noise. Prove it."** Plot first (QQ and PIT), test with Anderson-Darling and a parametric bootstrap that refits, and report the effect size ($D$, or the tail probability the simulator gets wrong) next to the p-value. Say what the sample size could and could not detect. Deliver the plots, one table and one paragraph: what is wrong, how much it matters for the decision.

**"We compared 200 sensors between two months. Twelve are 'significantly' different."** Ask how many tests were run, apply BH, and report which sensors survive with their adjusted p-values and shifts. Warn that readings in time order are not exchangeable.

**"Which of these five distributions should we use for repair costs?"** Rank by AIC and BIC, check the winner with a bootstrap test, plot the QQ, and say honestly if all five fail and what that means for the quantity the business needs, such as a high percentile.

## Interview

**Why are p-values from `kstest` too large when the parameters are fitted from the same data?**

::: details Answer
The fitted distribution is closer to the sample than the true one, so the KS distance is smaller than the fixed-parameter null expects. In the simulation the mean p-value was 0.78 and only 0.01% fell below 0.05. Fix it with the Lilliefors null or with a parametric bootstrap that refits every simulated sample.
:::

**You have a million rows and the normality test rejects. What do you do?**

::: details Answer
Expect it. Look at QQ and PIT plots and report an effect size such as the KS distance or the probability error in the tail that matters. Decide whether that size changes the decision. Rejection with a huge sample proves a departure exists, not that it matters.
:::

**AIC picks the best model among five. Is the model good?**

::: details Answer
Not necessarily. AIC ranks, it does not test. Check the winner with a goodness-of-fit test and plots. In the example the lognormal beat the next model by 388.7 in AIC and was still rejected.
:::

## Take it further

Optional: extend the bootstrap for the lognormal or gamma family with `scipy.stats.goodness_of_fit` and measure, by repeating it on simulated samples, how many of the 199 or 999 simulations you need for a stable p-value near 0.05.

References:

- Lilliefors, "On the Kolmogorov-Smirnov test for normality with mean and variance unknown", Journal of the American Statistical Association 62 (1967).
- Benjamini and Hochberg, "Controlling the false discovery rate", Journal of the Royal Statistical Society B 57 (1995).
- Cowan, *Statistical Data Analysis*, Oxford University Press (1998).
- Burnham and Anderson, *Model Selection and Multimodel Inference*, Springer (2002).
