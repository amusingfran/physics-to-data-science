---
id: "04"
title: "Goodness of fit I: curves and counts"
part: lab
weeks: "3"
hours: 24
data: [nist_gauss3, nist_misra1a, nist_certified, cern_dimuon, bike_hourly]
summary: Decide whether a fitted curve or a histogram agrees with the data, with a null distribution you have checked by simulation instead of trusted.
---

## The problem

A spectrometer group wants to put a curve into its analysis software. The curve tracks the scan, but several neighbouring channels sit above it. Would you sign off? You need to know how often noise alone would leave a pattern like that after fitting.

By the end you can

- simulate a reference for a fit and measure how often it misses a bend,
- locate a missing peak and check where the quoted uncertainty came from,
- choose a test for a histogram with few events,
- check whether a rental forecast allows enough variation between similar hours.

You will use [array axes and grouped tables](01-python-for-julia-users.html), [simulated tails and likelihood](02-probability-by-simulation.html) and [fitted residuals](03-least-squares-nist.html).

**Quick check.** If you fit the scan, should you also fit each simulated scan?

::: details Answer
Yes. Fitting lets the curve absorb some noise. Give the simulated curve the same opportunity.
:::

## The data

Start with the two curves from [Chapter 3](03-least-squares-nist.html). Each row pairs a position $x$ with a response $y$. Look for a column giving the standard deviation of repeated measurements at the same position, which we will call $\sigma$.

Load the tables and inspect the ranges. Each `.shape` gives rows first, then columns. `.T` turns the short adsorption table sideways so you can read each pair down a column.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from scipy import stats, optimize

g, misra, cert = load("nist_gauss3"), load("nist_misra1a"), load("nist_certified")
dimu, bike = load("cern_dimuon"), load("bike_hourly")
print(g.shape, misra.shape, dimu.shape, bike.shape)
print(g.describe().loc[["min", "max"]].round(2).to_string())
print(misra.T.round(2).to_string())
print(dimu.m.describe().round(2).to_string())
print(bike[["dteday", "hr", "cnt"]].head(3).to_string())
```

Gauss3 has 250 channels. NIST generated the scan from two Gaussian peaks on an exponential baseline plus noise, so we can deliberately leave out a peak and see what catches it.

Misra1a has 14 real adsorption measurements. Neither table supplies $\sigma$. The separate `nist_certified` table gives reference parameter values and a noise estimate derived from each fit.

For counts, distinguish the last two previews.

| Table | One row | What to watch |
|---|---|---|
| `cern_dimuon` | A CMS collision with two muons, pair mass `m` in GeV | The detector trigger selected these events. Our conclusions concern that selection. |
| `bike_hourly` | One recorded hour in Washington, D.C., in 2011 or 2012 | `cnt` counts rentals. The expected count can change with `hr`, the hour of day. |

**Quick check.** Which table needs a histogram before you can count events by mass?

::: details Answer
`cern_dimuon` records individual events. Choose mass intervals and count the rows in each. The bike table already contains counts.
:::

## What a p-value says, and what it does not

### What would noise alone do?

Choose the score before looking for a discrepancy. If you search for the worst of several scores, repeat that search in each simulation too.

Suppose a larger score means a worse fit. Your score is 6. In a hand example, repeating the experiment under the proposed model gives scores 2, 4, 6 and 9. Count the tie too. The fraction at least as large as yours is $2/4=1/2$.

The **null hypothesis** is the claim you put on trial. Here the proposed curve describes the mean response and the specified random noise accounts for the scatter. The **null distribution** describes how often each score would occur if that claim held and you repeated the entire analysis.

The **p-value** is the probability, under that claim, of a score at least as extreme as the observed one. For a score $T$ that grows with disagreement, use its upper tail, $P(T\geq T_{\mathrm{obs}})$, where $T_{\mathrm{obs}}$ is your observed score. The hand calculation estimates that probability with very few repeats.

A colleague reads $p=0.3$ as a probability that the curve is right. Read it in the other direction. Under the proposed model and noise, about three in ten repeats would score at least that high.

### What should the score measure?

Recall the **residual** $r_i=y_i-f_i$ from [least squares](03-least-squares-nist.html), the observation minus the fitted response at point $i$. A **pull** divides that difference by the noise standard deviation $\sigma_i$ for the measurement. This gives less weight to discrepancies at noisy points.

For residuals $2,-2,0$ with common $\sigma=2$, the pulls are $1,-1,0$. Squaring before adding prevents cancellation. The **chi-square statistic** is

$$\chi^2=\sum_{i=1}^{n}(r_i/\sigma_i)^2=1^2+(-1)^2+0^2=2.$$

Here $n$ counts observations. How many independent contributions survive fitting? Fit a constant to $2,4,6$. The mean is 4 and the residuals are $-2,0,2$. Once you know the first two, you must choose the last to make their sum zero.

**Degrees of freedom** (dof) count the independent directions left for noise to vary. Fitting a line by least squares with equal errors forces both $\sum_i r_i=0$ and $\sum_i x_i r_i=0$. With distinct positions these constraints are independent. Ten points leave $10-2=8$ directions.

For a linear model with $p$ independent fitted coefficients and independent Gaussian noise of known standard deviations, correctly weighted least squares leaves $\nu=n-p$ such directions. Here $p$ counts coefficients. In a test result we use $p$ for the p-value.

Try the offsets in exercise 4.1. Divide their magnitudes $0.5,0.5,1,1,0,2$ by $0.5$ to get pull magnitudes $1,1,2,2,0,4$. Their score is $1+1+4+4+0+16=26$. Fitting two independent coefficients would leave $6-2=4$ directions.

The distribution $\chi^2_\nu$ describes a sum of squares of $\nu$ independent standard normal variables. It gives the exact reference in this linear case. Individual residuals can depend on each other even when the original errors were independent.

### Can the test catch a bend?

Choose a rejection rule before seeing the data. Here you flag a fit if its p-value falls below 5%. The **size** of the test is its actual probability of flagging a true model. A test calibrated at this threshold gives about one false alarm in twenty.

**Power** is the probability of flagging a specific departure from the model. To measure it, keep fitting a line but generate a curved mean. The largest departure of the bend from the line is `d` noise standard deviations.

Open the accompanying notebook and run its setup cell first. In the web lesson, expand the folded code if you want to see how the simulation works.

First simulate independent Gaussian errors with $\sigma=1$. Each row is a scan. `line_chi2` fits each row and returns its score. `stats.chi2.sf(score, dof)` gives the upper-tail probability. Compare the simulated mean and variance with the reference.

```python hide
rng = np.random.default_rng(4)

def line_chi2(n, d, reps):
    """chi-square of a straight-line fit to data whose truth bends by d sigma. Fully vectorised."""
    x = np.linspace(-1, 1, n)
    X = np.column_stack([np.ones(n), x])
    # X holds a constant and a slope column. Subtract the projection onto both
    # so each simulated scan loses its own fitted line. @ multiplies matrices.
    M = np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)      # residual maker
    q = x**2 - (x**2).mean(); q = q / np.abs(q).max()      # the bend, scaled to peak at 1
    y = d * q + rng.normal(size=(reps, n))
    return (((y @ M)**2).sum(1))

c0 = line_chi2(10, 0, 40000)
p0 = stats.chi2.sf(c0, 8)
p1 = stats.chi2.sf(line_chi2(10, 1, 20000), 8)
print(f"null: mean {c0.mean():.3f}, variance {c0.var():.2f}  (chi2 with 8 dof: 8 and 16)")
print(f"fraction of true-model data sets rejected at 5%: {(p0 < .05).mean():.4f}")
```

The simulated mean is 8.007 and the variance is 16.05. Both agree closely with the printed predictions. The false alarm rate is 5.01%, close to the chosen threshold.

Now vary the bend and the number of points. In the code, comparing an array with `.05` produces true or false for each scan. Taking the mean counts true as one and false as zero, giving the fraction flagged.

```python hide
ds = np.linspace(0, 1.5, 16)
power = {n: [(stats.chi2.sf(line_chi2(n, d, 6000), n - 2) < .05).mean() for d in ds] for n in (10, 40, 160)}
print("power at a 1-sigma bend:", {n: round(float(power[n][10]), 3) for n in power})

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
ax[0].hist(p0, bins=20, range=(0, 1), color=C.blue, label="model true")
ax[0].hist(p1, bins=20, range=(0, 1), histtype="step", color=C.orange, lw=2, label="truth bends by 1 sigma")
ax[0].set(xlabel="p-value", ylabel="simulated data sets", title="Flat when true, piled left when wrong"); ax[0].legend()
for (n, pw), col in zip(power.items(), [C.blue, C.orange, C.aqua]):
    ax[1].plot(ds, pw, color=col, label=f"{n} points")
ax[1].axhline(.05, color=C.muted, ls=":")
ax[1].set(xlabel="size of the bend (sigma)", ylabel="fraction rejected at 5%", title="The same bend is easier to see with more points"); ax[1].legend()
plt.show()
```

Read the left panel first. Under this continuous null, equal-width p-value intervals should have equal probabilities. The blue bars look roughly flat. A bend shifts more results toward zero.

On the right, follow the curves at a bend of one $\sigma$.

| Points | Power |
|---:|---:|
| 10 | 21.6% |
| 40 | 26.4% |
| 160 | 53.2% |

With ten points you miss the bend about four times in five. A large p-value leaves room for an important defect. To see where the curve fails, return to the signed residuals.

::: details Going deeper
`X` has a column of ones for the intercept and a column of positions for the slope. `M` subtracts the fitted line in one matrix operation. Python's `@` multiplies matrices, so `y @ M` gives residuals for every row at once. The symmetric grid and subtraction of the mean keep the quadratic bend `q` perpendicular to both columns. Adding a true straight line would leave the same residuals.
:::

**Quick check.** A test gives the intended false alarm rate. Does that tell you how often it detects a missing peak?

::: details Answer
No. Generate scans with the peak present, fit the model that omits it and measure how often the test flags that particular omission.
:::

## Curves: residuals, runs and chi-square

### Where does the fit miss?

Fit Gauss3 twice. `gauss3` has the baseline and both peaks. `gauss2` drops one peak. `p0` supplies starting guesses to `curve_fit` and `*p_full` passes the fitted values as separate arguments. Compare the sum of squared residuals with the certified value.

```python
x, y = g.x.values, g.y.values
cg = cert[cert.problem == "Gauss3"]
sigma = cg.residual_sd.iloc[0]           # NIST's own noise estimate, from the full model

def gauss3(x, b1, b2, b3, b4, b5, b6, b7, b8):
    return b1*np.exp(-b2*x) + b3*np.exp(-(x-b4)**2/b5**2) + b6*np.exp(-(x-b7)**2/b8**2)

def gauss2(x, b1, b2, b3, b4, b5):       # one Gaussian too few
    return b1*np.exp(-b2*x) + b3*np.exp(-(x-b4)**2/b5**2)

p_full, _ = optimize.curve_fit(gauss3, x, y, p0=cg.start2.values)
p_few, _ = optimize.curve_fit(gauss2, x, y, p0=[100, .01, 100, 110, 25])
r_full, r_few = y - gauss3(x, *p_full), y - gauss2(x, *p_few)
for name, r, npar in [("one Gaussian too few", r_few, 5), ("full model", r_full, 8)]:
    print(f"{name:22s} sum of squares {np.sum(r**2):9.1f}   residual SD {r.std():.3f}   parameters {npar}")
print("NIST certified sum of squares:", round(cg.residual_ss.iloc[0], 1), "  sigma:", round(sigma, 4))
```

The full fit reproduces 1244.5. Omitting the peak raises the sum to 10694.8. The printed `residual SD` uses `r.std()`, which measures scatter about the residual mean.

The scatter rises from 2.231 to 6.536.

For the plot, divide both sets of residuals by the same NIST estimate, $\sigma=2.2677$ rounded. It comes from the full fit, so treat it as a common scale for comparison.

Look at the curves first, then scan each lower panel from left to right. The shaded strip extends two noise units either side of zero.

```python hide
fig = plt.figure(figsize=(8.5, 5.6))
gs = fig.add_gridspec(2, 2)
a0 = fig.add_subplot(gs[0, :])
a0.plot(x, y, ".", ms=4, color=C.muted, label="Gauss3 data")
a0.plot(x, gauss3(x, *p_full), color=C.blue, label="full model")
a0.plot(x, gauss2(x, *p_few), color=C.orange, label="one Gaussian too few")
a0.set(xlabel="x (channel)", ylabel="y (counts)", title="The wrong curve is not wrong by much, to the eye"); a0.legend()
for j, (r, name, col) in enumerate([(r_few, "too few", C.orange), (r_full, "full model", C.blue)]):
    a = fig.add_subplot(gs[1, j])
    a.plot(x, r / sigma, ".", ms=4, color=col); a.axhline(0, color=C.ink, lw=1)
    a.axhspan(-2, 2, color=C.grid, alpha=.6, zorder=0)
    a.set(xlabel="x (channel)", ylabel="pull (residual / sigma)", title=f"Pulls: {name}")
plt.show()
```

The orange curve follows the broad shape. Near the peaks its pulls swing from roughly $-7$ to $+7$ in waves. The full fit leaves much less visible structure.

### Do neighbouring residuals share a sign?

A **run** is an uninterrupted stretch of one sign. Mark `++ / −− / +` as three runs because the first stretch counts too.

The sequence `+ + + − − −` has two runs. Rearrange it as `+ − + − + −` and you get six, with exactly the same squared pulls if you only move the measurements.

Under random ordering with $n_1$ positive and $n_2$ nonpositive entries, the expected run count is

$$\mu=1+\frac{2n_1n_2}{n_1+n_2}.$$

For the same signs, expect $1+2(3)(3)/6=4$ runs. The first sign starts a run and each change starts another.

::: details Going deeper
Write $N=n_1+n_2$. Each adjacent pair has probability $2n_1n_2/[N(N-1)]$ of switching signs. Summing over the $N-1$ pairs gives the expected number of changes. The pairs overlap and the sign totals are fixed, so their indicators are dependent. Accounting for their covariances gives the variance used below, $(\mu-1)(2n_1n_2-N)/[N(N-1)]$.
:::

Here a zero residual joins the nonpositive group because the code tests `r > 0`. With rounded measurements, decide how to handle ties before testing.

The **runs test** measures the distance of the observed count $R$ from $\mu$ in standard deviations of the random count. This gives the score $z=(R-\mu)/\sqrt{\mathrm{var}}$, where `var` is the random-order variance computed below. With enough of both signs, approximate $z$ by a standard normal.

Use both tails because long stretches and excessive alternation both matter. `s[1:] != s[:-1]` compares each sign with its predecessor. Read the observed and expected counts side by side.

```python
def runs_test(r):
    """Wald-Wolfowitz runs test on the signs of residuals: returns (runs, expected, z, two-sided p)."""
    s = r > 0
    n1, n2 = s.sum(), (~s).sum()
    runs = 1 + np.sum(s[1:] != s[:-1])
    mu = 1 + 2*n1*n2/(n1 + n2)
    var = 2*n1*n2*(2*n1*n2 - n1 - n2) / ((n1 + n2)**2 * (n1 + n2 - 1))
    z = (runs - mu) / np.sqrt(var)
    return runs, mu, z, 2 * stats.norm.sf(abs(z))

for name, r in [("one Gaussian too few", r_few), ("full model", r_full)]:
    runs, mu, z, p = runs_test(r)
    print(f"{name:22s} runs {runs:3d}  expected {mu:6.1f}  z {z:6.2f}  p {p:.2g}")
```

| Fit | Runs | Expected | $z$ | Two-sided $p$ |
|---|---:|---:|---:|---:|
| One peak missing | 52 | 125.4 | −9.35 | $9.1\times10^{-21}$ |
| Full | 137 | 125.9 | 1.40 | 0.16 |

The missing peak leaves unusually long stretches. Excessive alternation would suggest negative dependence between neighbours. The test ignores the sizes of the residuals.

Check the approximation by shuffling the full residuals. `rng.permutation` keeps their values and randomizes their order. Compare the spread of $z$ with one and the fraction beyond $\pm1.96$ with 5%.

```python
# null distribution of the runs statistic: shuffle the residuals of the full model
rng = np.random.default_rng(1)
z_null = np.array([runs_test(rng.permutation(r_full))[2] for _ in range(4000)])
print(f"shuffled residuals: sd of z {z_null.std():.3f} (theory 1), fraction |z| > 1.96: {(abs(z_null) > 1.96).mean():.3f}")
```

The spread is 0.979 and the fraction is 4.8%. This supports the approximation around the usual cutoff under random ordering. Fitting itself can induce dependence. Shuffling alone cannot verify the extreme tail or reproduce those fitting constraints.

### Can you use the fit to measure its own noise?

Suppose the residual sum of squares $S$ is 18 and $\nu=2$. Estimating the noise variance as $S/\nu$ gives 9. Dividing the same sum by that estimate gives $18/9=2$, exactly the degrees of freedom.

The **reduced chi-square** divides the score by $\nu$. For any positive $S$, using $\hat{\sigma}^2=S/\nu$ forces

$$\frac{\chi^2}{\nu}=\frac{S}{\nu\hat{\sigma}^2}=1.$$

Compare the two fits using the full fit's noise estimate. Predict which row must give one before running the code.

```python
n, p_few_n, p_full_n = len(x), 5, 8
chi_few, chi_full = np.sum(r_few**2) / sigma**2, np.sum(r_full**2) / sigma**2
print(f"too few:    chi2 {chi_few:8.1f}  dof {n-p_few_n}  reduced {chi_few/(n-p_few_n):6.2f}  p {stats.chi2.sf(chi_few, n-p_few_n):.2g}")
print(f"full model: chi2 {chi_full:8.1f}  dof {n-p_full_n}  reduced {chi_full/(n-p_full_n):6.2f}  p {stats.chi2.sf(chi_full, n-p_full_n):.3f}")
```

| Fit | $\chi^2$ | dof | Reduced | Nominal $p$ |
|---|---:|---:|---:|---:|
| One peak missing | 2079.7 | 245 | 8.49 | $1.2\times10^{-287}$ |
| Full | 242.0 | 242 | 1.00 | 0.488 |

“Nominal” means calculated as if the reference assumptions held. The full row's p-value carries no evidence about fit. The incomplete curve misses by a large amount relative to the full fit's scatter, but the shared estimate also prevents treating its tail probability as independently calibrated.

### Does the extra peak help?

Do the three extra parameters explain much more variation per parameter than remains per residual degree of freedom? The **extra-sum-of-squares F statistic** divides the improvement per extra parameter by the full fit's residual variance estimate. It needs no external noise scale.

```python
F = (np.sum(r_few**2) - np.sum(r_full**2)) / 3 / (np.sum(r_full**2) / (n - p_full_n))
print(f"extra-sum-of-squares F test (3 extra parameters): F {F:.1f}, p {stats.f.sf(F, 3, n-p_full_n):.2g}")
```

The ratio is 612.6. The printed reference gives $p=1.1\times10^{-112}$. The usual F distribution is exact for nested linear models with independent equal-variance Gaussian errors, where the smaller model is a restriction of the larger one.

Here the curves are nonlinear. When the extra peak has zero amplitude, its centre and width have no effect. Treat the ratio as evidence of a large improvement and the quoted probability as nominal. To calibrate this comparison, simulate under the smaller model and repeat the entire search for a peak in each fit.

### Does subtracting fitted parameters work for a nonlinear curve?

For a nonlinear model, $n-p$ is an approximation. Test it on Misra1a. The curve $a(1-\exp(-bx))$ approaches level $a$ at a rate set by $b$. With 14 measurements and two fitted parameters, compare 12 remaining directions with the original 14.

Use the certified parameters to generate the mean and set the simulation noise to the NIST estimate, about 0.1019. This makes the noise known **in the simulation**. Refit each of 3000 samples while keeping that noise scale fixed.

Watch which curve follows the histogram. The Kolmogorov–Smirnov (KS) distance is the largest gap between simulated and predicted fractions at or below the same score. Smaller means closer.

```python hide
mis = cert[cert.problem == "Misra1a"]
sm, th = mis.residual_sd.iloc[0], mis.certified.values
xm = misra.x.values
def misra_f(x, a, b): return a * (1 - np.exp(-b * x))
mu_m = misra_f(xm, *th)

def chi2_of_fit(yy, s=sm):
    p, _ = optimize.curve_fit(misra_f, xm, yy, p0=mis.start2.values, sigma=np.full(len(xm), s), absolute_sigma=True)
    return np.sum(((yy - misra_f(xm, *p)) / s)**2)

rng = np.random.default_rng(2)
c_sim = np.array([chi2_of_fit(mu_m + sm * rng.normal(size=14)) for _ in range(3000)])
dof = 14 - 2
print(f"3000 simulated Misra1a data sets, refitted each time: mean chi2 {c_sim.mean():.2f}, variance {c_sim.var():.1f}")
print(f"chi2 with {dof} dof: mean {dof}, variance {2*dof};   chi2 with 14 dof would give mean 14, variance 28")
print("KS distance to chi2(12):", round(stats.kstest(c_sim, "chi2", args=(12,)).statistic, 3),
      "  to chi2(14):", round(stats.kstest(c_sim, "chi2", args=(14,)).statistic, 3))

fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
t = np.linspace(0, 40, 300)
ax[0].hist(c_sim, bins=40, range=(0, 40), density=True, color=C.blue, alpha=.55, label="simulated, refitted")
ax[0].plot(t, stats.chi2.pdf(t, 12), color=C.blue, label="chi2, 12 dof (n - p)")
ax[0].plot(t, stats.chi2.pdf(t, 14), color=C.orange, ls="--", label="chi2, 14 dof (n)")
ax[0].set(xlabel="chi2 of the fit", ylabel="density", title="The fit removes two degrees of freedom"); ax[0].legend()
ax[1].hist(stats.chi2.sf(c_sim, 12), bins=20, range=(0, 1), color=C.blue)
ax[1].set(xlabel="p-value from chi2 with 12 dof", ylabel="simulated data sets", title="Flat: the test is honest")
plt.show()
```

| Reference | Mean | Variance | KS distance |
|---|---:|---:|---:|
| Refitted simulations | 11.97 | 23.9 | |
| $\chi^2_{12}$ | 12 | 24 | 0.010 |
| $\chi^2_{14}$ | 14 | 28 | 0.170 |

The smaller distance and roughly flat p-values support subtracting both parameters for this curve at this noise level. The real measurement uncertainty remains unknown.

### How close to one?

A $\chi^2_\nu$ variable has mean $\nu$ and variance $2\nu$. Dividing by $\nu$ gives a mean of one and standard deviation $\sqrt{2/\nu}$. At eight degrees of freedom that is $\sqrt{2/8}=0.5$.

Compare simulated widths with theory. `ppf` returns the score below which a specified fraction falls. Leaving 2.5% in each tail gives a central 95% band.

```python
rng = np.random.default_rng(3)
rows = []
for nu in (5, 12, 50, 242, 5000):
    red = rng.chisquare(nu, 200000) / nu
    lo, hi = stats.chi2.ppf([.025, .975], nu) / nu
    rows.append({"dof": nu, "sd theory": np.sqrt(2/nu), "sd simulated": red.std(), "95% band low": lo, "95% band high": hi})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

A reduced score of 1.2 lies inside the band at 50 degrees of freedom. At 5000 the upper edge is only 1.040. The same score now deserves investigation.

At five degrees of freedom the band is visibly asymmetric. A score far below the band also deserves attention. Check for inflated errors or extra flexibility in the fit that the stated degrees of freedom ignore.

**Quick check.** Would multiplying every uncertainty for the incomplete fit by $\sqrt{8.49}$ remove the waves?

::: details Answer
No. The reduced score would become one to rounding precision. Every residual would keep its sign, so the runs count would stay the same.
:::

## When the errors are wrong

### Is the curve wrong or is the scale wrong?

A residual of 3 contributes $3^2/1^2=9$ if you quote one noise unit. Quote two and its contribution falls to $9/4$. Changing the denominator alone can change the decision.

Keep the Misra1a mean correct. Generate 2000 samples per scenario and refit each. Read the multipliers in the output as **actual noise divided by quoted noise**. The last two rows keep that ratio at one and change the correlation $\rho$ between neighbouring errors.

```python hide
rng = np.random.default_rng(5)
def ar1(rho, reps, n=14):
    e = np.empty((reps, n)); e[:, 0] = rng.normal(size=reps)
    for i in range(1, n):
        e[:, i] = rho * e[:, i-1] + np.sqrt(1 - rho**2) * rng.normal(size=reps)
    return e

R = 2000
scen = {"errors right": rng.normal(size=(R, 14)),
        "actual / quoted = 1.5": 1.5 * rng.normal(size=(R, 14)),
        "actual / quoted = 0.6": 0.6 * rng.normal(size=(R, 14)),
        "correlated, rho = +0.8": ar1(.8, R),
        "correlated, rho = -0.5": ar1(-.5, R)}
pv, rows = {}, []
for name, e in scen.items():
    c = np.array([chi2_of_fit(mu_m + sm * ei) for ei in e])
    pv[name] = stats.chi2.sf(c, 12)
    rows.append({"scenario": name, "mean reduced chi2": c.mean() / 12, "rejected (p<0.05)": (pv[name] < .05).mean(),
                 "too good (p>0.95)": (pv[name] > .95).mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

| Actual noise or correlation | Mean reduced score | $p<0.05$ | $p>0.95$ |
|---|---:|---:|---:|
| As quoted, independent | 1.001 | 4.8% | 4.4% |
| 1.5 times quoted | 2.209 | 65.9% | 0.1% |
| 0.6 times quoted | 0.364 | 0% | 71.0% |
| $\rho=+0.8$ | 0.439 | 0.5% | 62.0% |
| $\rho=-0.5$ | 1.096 | 11.4% | 6.4% |

Understating the noise makes a correct curve fail in nearly two thirds of these trials. Overstating it can hide defects. A pile of p-values near one deserves attention too.

Positive correlation produces smooth stretches that this curve can partly absorb. Negative correlation encourages alternation and increases false alarms here. A rejection challenges the combined assumptions about the mean and errors.

::: details Going deeper
`ar1` generates a sequence in which each error uses the previous one. It multiplies the old error by $\rho$ and fresh independent standard normal noise by $\sqrt{1-\rho^2}$. The variance stays at $\rho^2+(1-\rho^2)=1$, so the experiment isolates dependence.
:::

### What happens if you force a pass?

Fit a straight line to the curved simulated mean plus noise. Compare the known simulation scale with a fresh estimate from each line's own residuals. Look for any variation in the second set of p-values.

```python hide
# the wrong model with errors rescaled until reduced chi2 = 1
n = 14
X = np.column_stack([np.ones(n), xm / xm.max()])
M = np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)          # a straight line cannot follow the Misra curve
Rm = (mu_m + sm * rng.normal(size=(R, n))) @ M
c_quoted = (Rm**2).sum(1) / sm**2
c_scaled = (Rm**2).sum(1) / ((Rm**2).sum(1) / (n - 2))     # sigma-hat taken from the residuals themselves
p_quoted, p_scaled = stats.chi2.sf(c_quoted, n - 2), stats.chi2.sf(c_scaled, n - 2)
print(f"straight line, quoted errors: median p {np.median(p_quoted):.1e}")
print(f"straight line, errors rescaled: p between {p_scaled.min():.4f} and {p_scaled.max():.4f} in all {R} data sets")
```

The fixed-scale median underflows. The positive tail probabilities are too small for this floating-point calculation. Rescaling gives 0.4457 in every trial. The cancellation you saw for Gauss3 works even for a wrong line.

Compare the first five panels with the flat histogram you would expect under a calibrated continuous test. In the last panel the vertical line marks all the rescaled results.

```python hide
fig, axs = plt.subplots(2, 3, figsize=(8.5, 5), sharey=True)
for a, (name, p) in zip(axs.flat, pv.items()):
    a.hist(p, bins=20, range=(0, 1), color=C.blue if name == "errors right" else C.orange)
    a.set_title(name, fontsize=10); a.set_xlabel("p-value")
a = axs.flat[5]
a.hist(p_quoted, bins=20, range=(0, 1), color=C.red, label="quoted errors")
a.axvline(p_scaled[0], color=C.ink, lw=2, label="errors rescaled")
a.set_title("Wrong model, two ways", fontsize=10); a.set_xlabel("p-value"); a.legend(fontsize=8)
axs[0, 0].set_ylabel("data sets"); axs[1, 0].set_ylabel("data sets")
plt.show()
```

The single line shows why this procedure has no power at the chosen threshold. Estimating a common scale can be appropriate for parameter uncertainties when you trust the model. `curve_fit` uses that convention when `absolute_sigma=False`. It cannot supply an independent check of the same fit.

### Can repeats supply a noise estimate?

Measure at the same setting more than once. These **replicates** share the same fitted value, so changing the curve cannot change the spread within that setting. This spread measures **pure error**.

At one setting suppose the readings are 4 and 6. Their mean is 5, so the within-setting sum of squares is $1+1=2$. If the curve predicts 4, its residual sum is $0+4=4$. The difference $4-2=2$ measures the contribution from missing the group mean.

Across all settings call the total residual sum $SS_{\mathrm{res}}$ and the within-setting sum $SS_{\mathrm{pe}}$. The difference measures **lack of fit**, the variation left in the group means around the curve.

$$SS_{\mathrm{lof}}=SS_{\mathrm{res}}-SS_{\mathrm{pe}},\qquad
F=\frac{SS_{\mathrm{lof}}/(L-p)}{SS_{\mathrm{pe}}/(N-L)}.$$

With $N$ measurements at $L$ distinct settings, estimating one mean per setting leaves $N-L$ directions for pure error. Fitting $p$ independent coefficients to those means leaves $L-p$ for lack of fit.

Under a correct linear model with independent Gaussian errors of common variance, these two sums divided by their degrees of freedom independently estimate the same variance. Their ratio follows the F distribution with numerator and denominator degrees of freedom in that order. Large ratios flag lack of fit.

Neither scan provides replicates. Simulate four readings at each of eight positions. The code adds `bend` times $x^2-0.5$ in noise units, so `bend` measures the change in curvature contribution from centre to edge. Compare the no-bend row with the others.

```python hide
def lof_sim(bend, reps, levels=8, k=4):
    """Straight-line fit to `levels` x values with k replicates each, truth bent by `bend` (in sigma of one point)."""
    xl = np.repeat(np.linspace(-1, 1, levels), k); N = len(xl)
    X = np.column_stack([np.ones(N), xl])
    M = np.eye(N) - X @ np.linalg.solve(X.T @ X, X.T)
    Y = bend * (xl**2 - .5) + rng.normal(size=(reps, N))
    sse = ((Y @ M)**2).sum(1)
    grp = Y.reshape(reps, levels, k)
    sspe = ((grp - grp.mean(2, keepdims=True))**2).sum((1, 2))          # pure error, from replicates only
    F = ((sse - sspe) / (levels - 2)) / (sspe / (N - levels))
    return F, N, levels

rng = np.random.default_rng(7)
rows = []
for bend in (0, 1, 2):
    F, N, L = lof_sim(bend, 20000)
    rows.append({"bend (sigma)": bend, "F test rejects": (stats.f.sf(F, L-2, N-L) < .05).mean(),
                 "F mean (null: %.3f)" % ((N-L)/(N-L-2)): F.mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
print(f"F distribution used: F({L-2}, {N-L}); 95th percentile {stats.f.ppf(.95, L-2, N-L):.2f}")
```

The reference is $F(8-2,32-8)=F(6,24)$. Its upper 5% cutoff, or **critical value**, is 2.51.

The simulated null mean of 1.086 agrees closely with $24/22$.

| Bend coefficient | Fraction flagged |
|---:|---:|
| 0 | 5.0% |
| 1 | 23.5% |
| 2 | 81.6% |

Power increases because bending the mean leaves the within-setting scatter alone.

**Quick check.** A vendor reports reduced chi-square exactly one. What evidence would let you judge the fit?

::: details Answer
Ask for the source of the noise scale, the degrees of freedom and the ordered residuals. If the scale came from those residuals, request independent calibration measurements or replicates for a lack-of-fit test.
:::

## Counts and histograms

### Which count is already determined?

Suppose a plan allocates 12 orders equally among three categories. If the first two counts are 6 and 4, the last must be $12-6-4=2$. A **multinomial** model allocates a fixed total of independent orders using the same category probabilities each time.

Each category expects 4 orders. The first contributes $(6-4)^2/4=1$ to **Pearson's statistic**. The middle contributes zero and the last contributes one, giving $X^2=2$.

$$X^2=\sum_{j=1}^{k}\frac{(O_j-E_j)^2}{E_j}.$$

Here $k$ counts bins, $O_j$ is the observed count in bin $j$ and $E_j$ is its expected count, total times probability. The denominator is the Poisson variance for that expectation. With a fixed total the bins depend on each other, and the total removes one direction. With probabilities specified in advance and enough events, use $\chi^2_{k-1}$ as an approximation.

How many events are enough? Draw 20000 histograms per row with 20 equally likely bins. `rng.multinomial` fixes the total for each row of the simulated array. `.sum(1)` adds the contributions across bins within each histogram.

```python
rng = np.random.default_rng(8)
k = 20
rows = []
for mu_bin in (0.5, 1, 2, 5, 10, 30):
    cnt = rng.multinomial(int(mu_bin * k), np.full(k, 1/k), size=20000)
    st = ((cnt - mu_bin)**2 / mu_bin).sum(1)
    rows.append({"expected per bin": mu_bin, "estimated size of the nominal 5% test": (stats.chi2.sf(st, k-1) < .05).mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

At half an expected event per bin the test rejects only 2.9% of true models. Sparse counts leave gaps between attainable scores, so a continuous cutoff can miss its target and cost power.

These rates estimate rejection frequencies from repeated simulations. From five expected onward the rates here range from 4.9% to 5.1%. Five **expected** events is a guideline. Combine meaningful neighbouring bins using expectations or simulate the test. Exercise 4.4 applies the merging rule only to the last bin, so check the interior separately.

### Where did the fitted probabilities come from?

If you estimate $m$ independent parameters by maximum likelihood from those same bin counts, the usual large-sample reference under regular conditions is $\chi^2_{k-1-m}$. With four bins and one fitted scale that leaves $4-1-1=2$ directions.

Fitting the individual measurements uses information lost in binning. In this example the resulting reference can fall between the two chi-square choices. Check both by drawing 500 exponential observations per sample and using fixed bins with equal probabilities at the generating scale.

First form the bins and fit the raw measurements. `xs.mean(1)` estimates one exponential scale per sample. `bin_probs` converts each scale into probabilities by subtracting survival probabilities at successive edges.

```python
rng = np.random.default_rng(9)
kb, n = 4, 500
e = np.append(-np.log(1 - np.arange(kb) / kb), np.inf)    # edges of 4 bins, equiprobable under Exp(1)

def bin_probs(theta):
    return np.diff(np.exp(-e[None, :] / np.atleast_1d(theta)[:, None]), axis=1) * -1

def pearson_rows(cnt, prob):
    return ((cnt - n * prob)**2 / (n * prob)).sum(1)

xs = rng.exponential(size=(4000, n))
idx = np.minimum((kb * (1 - np.exp(-xs))).astype(int), kb - 1)
cnt = np.stack([np.bincount(r, minlength=kb) for r in idx])
st_unb = pearson_rows(cnt, bin_probs(xs.mean(1)))                 # parameter fitted on the raw sample
```

`st_unb` now holds one Pearson score per sample. For the grouped fit, use only the counts and choose the scale that maximizes their likelihood. The code minimizes the negative log likelihood over log scale so the scale stays positive. Compare both rejection columns.

```python hide
def binned_mle(c):
    nll = lambda lt: -(c * np.log(bin_probs(np.exp(lt))[0])).sum()
    return np.exp(optimize.minimize_scalar(nll, bounds=(-3, 3), method="bounded").x)
th_b = np.array([binned_mle(c) for c in cnt[:1500]])
st_bin = pearson_rows(cnt[:1500], bin_probs(th_b))                # parameter fitted on the counts
rows = []
for name, st in [("fitted on raw sample", st_unb), ("fitted on binned counts", st_bin)]:
    rows.append({"how the parameter was fitted": name, "mean statistic": st.mean(),
                 "size, dof k-1-m = 2": (stats.chi2.sf(st, kb-2) < .05).mean(),
                 "size, dof k-1 = 3": (stats.chi2.sf(st, kb-1) < .05).mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

| Scale fitted from | Mean score | Size using 2 dof | Size using 3 dof |
|---|---:|---:|---:|
| Raw observations | 2.305 | 6.2% | 2.5% |
| Bin counts | 1.996 | 4.7% | 1.7% |

Subtracting the parameter works well for the grouped fit. For the raw fit one choice flags too often and the other too rarely. When the decision matters, simulate the actual estimation procedure.

### What if the total can vary?

Look above the Z peak in the CMS data. Count events from 110 to 300 GeV in bins of width 5 GeV. Model the bins as independent Poisson counts, so the total can fluctuate.

Fit a power law to the expected count $\mu$ at bin centre $m$ in GeV. In $\log\mu=a+b\log(m/150)$, $a$ is the log expected count at the reference mass and $b$ controls how fast counts fall. Here $m$ denotes mass. The two fitted coefficients cost two directions. There is no additional fixed-total constraint.

Besides Pearson's score, ask how much better you could fit by giving every bin its own mean. The **deviance** is twice that gain in log likelihood. For Poisson counts it is

$$2\sum_j[O_j\log(O_j/E_j)-(O_j-E_j)].$$

An empty bin still matters. For $O_j=0$ and $E_j=2$, the log term contributes zero by its limiting value. The deviance contribution is $2[0-(0-2)]=4$, while Pearson gives $4/2=2$. At large counts near expectation the two agree closely.

Fit the histogram by Poisson maximum likelihood. Look at how many fitted expectations fall below five before choosing a reference.

```python hide
# a real histogram with low counts: the dimuon spectrum above the Z, 110 to 300 GeV in 5 GeV bins
edges = np.arange(110, 305, 5.)
cnt_d, _ = np.histogram(dimu.m, edges)
ctr = (edges[:-1] + edges[1:]) / 2
kd = len(cnt_d)
Xd = np.column_stack([np.ones(kd), np.log(ctr / 150)])         # log mu = a + b log(m / 150): a power law

def poisson_fit(Y, X, iters=40):
    """Poisson regression with a log link by iteratively reweighted least squares, for many histograms at once."""
    Y = np.atleast_2d(Y).astype(float)
    b = np.linalg.lstsq(X, np.log(Y + .5).T, rcond=None)[0].T
    for _ in range(iters):
        eta = np.clip(b @ X.T, -30, 30); mu = np.exp(eta); z = eta + (Y - mu) / mu
        A = np.einsum("rk,ki,kj->rij", mu, X, X); B = np.einsum("rk,ki->ri", mu * z, X)
        b = np.linalg.solve(A, B[..., None])[..., 0]
    return b, np.exp(np.clip(b @ X.T, -30, 30))

def pearson_deviance(Y, mu):
    pear = ((Y - mu)**2 / mu).sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(Y > 0, Y * np.log(Y / mu), 0.)
    return pear, 2 * (t - (Y - mu)).sum(1)

b_d, mu_d = poisson_fit(cnt_d, Xd)
pear_obs, dev_obs = (v[0] for v in pearson_deviance(np.atleast_2d(cnt_d), mu_d))
print(f"{cnt_d.sum()} events in {kd} bins, bins with fewer than 5 expected: {(mu_d[0] < 5).sum()}; power-law index {b_d[0,1]:.2f}")
print(f"Pearson {pear_obs:.1f}, deviance {dev_obs:.1f}, degrees of freedom {kd-2}")
```

There are 127 events across 38 bins.

The fitted index is −5.71 and 30 bins have fewer than five expected events. That makes the usual chi-square approximation worth checking.

::: details Going deeper
`poisson_fit` processes one histogram per row. It starts with a line fitted to log counts after adding half a count to avoid taking the log of zero. Each iteration updates the line using a corrected response `z` and weights equal to current fitted means. `np.einsum` forms the weighted sums for all rows and `solve` finds each pair of coefficients. The half count affects initialization only.
:::

Generate Poisson histograms from the fitted means, refit each histogram and score it against its own new means. This is a **parametric bootstrap**, developed further in [Chapter 5](05-goodness-of-fit-2.html). `isf` finds the cutoff with the specified probability above it.

```python
rng = np.random.default_rng(10)
Ysim = rng.poisson(mu_d[0], size=(20000, kd))
Ysim = Ysim[Ysim.sum(1) > 0]
_, mu_sim = poisson_fit(Ysim, Xd)                                 # refit every simulated histogram
pear_sim, dev_sim = pearson_deviance(Ysim, mu_sim)
crit = stats.chi2.isf(.05, kd - 2)
print(f"             p from chi2    p from simulation    estimated size of the nominal 5% test")
print(f"Pearson      {stats.chi2.sf(pear_obs, kd-2):10.3f}    {(pear_sim >= pear_obs).mean():14.3f}    {(pear_sim > crit).mean():22.3f}")
print(f"deviance     {stats.chi2.sf(dev_obs, kd-2):10.3f}    {(dev_sim >= dev_obs).mean():14.3f}    {(dev_sim > crit).mean():22.3f}")
```

First ask how unusual the measured histogram looks. Count simulated scores at least as large as the observed one.

| Score | Observed | $p$ from $\chi^2_{36}$ | $p$ from refits |
|---|---:|---:|---:|
| Pearson | 31.2 | 0.695 | 0.634 |
| Deviance | 27.7 | 0.838 | 0.779 |

Now ask how often the textbook cutoff would flag a true model at the fitted parameters. The denominator is still the number of simulations, but the cutoff has changed.

| Score | Target | Simulated false alarms |
|---|---:|---:|
| Pearson | 5% | 7.6% |
| Deviance | 5% | 1.2% |

These simulated rejection rates apply at the fitted Poisson means. Changing the generating parameters can change both rates.

Plot the fitted spectrum and compare the simulated distributions with the dashed textbook curve. The dotted lines mark the observed scores.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.6))
ax[0].stairs(cnt_d, edges, color=C.blue, label="events")
ax[0].plot(ctr, mu_d[0], color=C.orange, label="power-law fit")
ax[0].set(xlabel="dimuon mass (GeV)", ylabel="events per 5 GeV", title="Few events per bin"); ax[0].legend()
t = np.linspace(10, 70, 300)
ax[1].hist(pear_sim, bins=50, range=(10, 70), density=True, histtype="step", color=C.blue, lw=2, label="Pearson, simulated")
ax[1].hist(dev_sim, bins=50, range=(10, 70), density=True, histtype="step", color=C.orange, lw=2, label="deviance, simulated")
ax[1].plot(t, stats.chi2.pdf(t, kd - 2), color=C.ink, ls="--", label=f"chi2, {kd-2} dof")
ax[1].axvline(pear_obs, color=C.blue, ls=":"); ax[1].axvline(dev_obs, color=C.orange, ls=":")
ax[1].set(xlabel="statistic", ylabel="density", title="Neither follows chi2 exactly"); ax[1].legend(fontsize=8)
plt.show()
```

The textbook cutoff flags too often for Pearson and too rarely for deviance. Neither simulated tail gives a reason to reject the power law. With so few events, other smooth tails could also fit.

**Quick check.** Why would comparing each simulated histogram with the original fitted means change the test?

::: details Answer
The observed histogram got to adjust its slope and normalization. Holding both fixed for simulations denies them that adjustment and changes the score distribution.
:::

## Counts that vary too much: the bike data

### Do similar hours have similar demand?

Would a Poisson forecast give a rental operator enough room for busy hours? For independent counts at a common Poisson rate the variance equals the mean. **Overdispersion** means the conditional variance exceeds what the model allows, even after accounting for the conditions you use to predict demand.

Try counts $0,2,4$. The mean is 2 and the sample variance is $(4+0+4)/(3-1)=4$. The variance-to-mean ratio is $4/2=2$. Multiply by the remaining degrees of freedom to get $D=(3-1)2=4$.

$$D=\frac{(n-1)s^2}{\bar{x}}=\sum_i\frac{(x_i-\bar{x})^2}{\bar{x}}.$$

Here $x_i$ is one count, $n$ counts hours, $\bar{x}$ is their positive mean and $s^2$ their sample variance. Estimating one shared rate leaves $n-1$ directions. Use the upper tail of $\chi^2_{n-1}$ as an approximation for excess scatter.

Check that approximation with 30 counts per simulated sample. `ddof=1` makes NumPy divide by the sample size minus one. Compare the mean score and the rejection fraction across rates.

```python
rng = np.random.default_rng(11)
rows = []
for lam in (0.5, 3, 20, 200):
    x = rng.poisson(lam, size=(20000, 30))
    D = 29 * x.var(1, ddof=1) / x.mean(1)
    ok = x.mean(1) > 0
    rows.append({"true mean": lam, "mean of D (theory 29)": D[ok].mean(), "rejects at 5% (upper tail)": (stats.chi2.sf(D[ok], 29) < .05).mean()})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

The scores average close to 29. The rejection fractions range from 4.9% to 5.3%. This supports the approximation for these simulated conditions.

### What changes when you compare like hours?

Pooling rush hours with quiet nights mixes different rates. Group the observations into **cells**, each containing hours with the same values for the chosen predictors. Keep cells with at least ten hours.

Read `yr` as year, `hr` as hour of day, `workingday` as workday status and `weathersit` as weather category. `groupby(keys)` forms the cells and `agg` computes one mean, variance and sample size per cell. Follow the median ratio as you add information.

```python
def dispersion_test(x):
    """Variance-to-mean test for Poisson counts: D = (n-1) s^2 / mean, chi2 with n-1 dof. Returns (D, upper-tail p)."""
    x = np.asarray(x, float)
    D = (len(x) - 1) * x.var(ddof=1) / x.mean()
    return D, stats.chi2.sf(D, len(x) - 1)

levels = [["yr"], ["hr", "workingday"], ["yr", "hr", "workingday"], ["yr", "hr", "workingday", "season", "weathersit"]]
rows = []
for keys in levels:
    cells = bike.groupby(keys).cnt.agg(["mean", "var", "size"])
    cells = cells[cells["size"] >= 10]
    p = stats.chi2.sf((cells["size"] - 1) * cells["var"] / cells["mean"], cells["size"] - 1)
    rows.append({"counts grouped by": "+".join(keys), "cells": len(cells), "median variance/mean": (cells["var"] / cells["mean"]).median(),
                 "cells rejecting Poisson": (p < .05).mean()})
print(f"all {len(bike)} hours: variance/mean = {bike.cnt.var() / bike.cnt.mean():.1f}")
print(pd.DataFrame(rows).round(2).to_string(index=False))
```

Across all 17379 hours the ratio is 173.7. Every tested cell in the three coarser groupings rejects the common-rate Poisson model at the chosen cutoff.

The finest grouping retains 609 cells.

Even there the median ratio is 10.95 and 93% of cells reject. These are descriptive summaries of many tests. Neighbouring hours may be dependent, so the simulated independent-hour calibration need not transfer exactly.

### How much extra variation should you allow?

A **quasi-Poisson** model multiplies the mean by a constant factor to get the variance. A **negative binomial** count model can let the ratio grow with demand. Its variance here is $\mu+\mu^2/k$, where $\mu$ is expected rentals per hour and a smaller positive $k$ means more extra variation.

Plot one point per cell. On these logarithmic axes a constant variance-to-mean ratio would give a line parallel to the dashed Poisson line. Look for a widening gap instead.

```python hide
cells = bike.groupby(levels[-1]).cnt.agg(["mean", "var", "size"])
cells = cells[cells["size"] >= 10]
k_nb = np.sum(cells["mean"]**4) / np.sum(cells["mean"]**2 * (cells["var"] - cells["mean"]))   # least squares for var = mean + mean^2 / k
fig, ax = plt.subplots(figsize=(6.2, 4))
ax.scatter(cells["mean"], cells["var"], s=10, color=C.blue, alpha=.6, label="one point per cell")
t = np.logspace(0, 3, 50)
ax.plot(t, t, color=C.ink, ls="--", label="Poisson: variance = mean")
ax.plot(t, t + t**2 / k_nb, color=C.orange, label=f"variance = mean + mean$^2$/{k_nb:.1f}")
ax.set(xscale="log", yscale="log", xlabel="mean rentals per hour in the cell", ylabel="variance of rentals per hour",
       title="Same year, hour, day type, season and weather: still not Poisson"); ax.legend()
plt.show()
print(f"{len(cells)} cells; fitted k = {k_nb:.1f}")
```

The orange curve gives $k=24.9$. The extra standard deviation relative to the mean is $1/\sqrt{24.9}$, about 20% of the mean. The extra variance adds to the Poisson variance.

::: details Going deeper
The plot fits the variance curve by least squares. For each cell, use the squared mean as predictor and variance minus mean as response. The slope through zero estimates $1/k$. High-mean cells have strong influence. This descriptive fit does not establish a negative binomial distribution.
:::

A Poisson forecast would understate the standard deviation by a factor of about $\sqrt{10.95}=3.3$ in the median cell. This comparison concerns the spread of counts. Interval widths for a fitted forecast also depend on estimation and time dependence.

Temperature, wind and events could change rates within a cell. Dispersion alone cannot identify the cause or show that the predicted mean is wrong. Compare candidate intervals on later hours by checking how often they contain the actual rentals.

**Quick check.** If the pooled ratio is large but falls near one within each hour of day, what would you change first?

::: details Answer
Include hour of day in the mean forecast and check the remaining variation. Mixing different rates can produce a large pooled ratio on its own.
:::

### If you see this, use this

Choose a score before examining the result. Reproduce the fit and the noise assumptions in the reference experiment. Check false alarms and power separately. Use ordered residuals to locate failures.

| If you see this | Use this |
|---|---|
| Curve with independently calibrated errors | Ordered pulls, runs and weighted chi-square |
| Noise estimated from the same fit | External calibration or a replicate lack-of-fit F test |
| Fixed total and planned category shares | Pearson with the total constraint |
| Sparse Poisson bins with fitted means | Simulate, refit and compare score tails |
| Counts from different operating conditions | Group comparable observations and check dispersion |

## Exercises

Use the checks below each exercise to see the expected return type and precision. Assume positive uncertainties and expected counts, both signs present for runs, and positive degrees of freedom after merging. If any condition fails in a real analysis, stop and review the test before computing a probability.

**4.1** Write `chi2_test(y, yfit, sigma, n_par)` returning the chi-square, the degrees of freedom and the upper-tail p-value.

```python exercise=4.1
def chi2_test(y, yfit, sigma, n_par):
    """Chi-square goodness of fit of a fitted curve.
    y, yfit: data and fitted values; sigma: standard deviation of each point (scalar or array);
    n_par: number of fitted parameters. Return (chi2, dof, p) with p the upper-tail probability."""
    raise NotImplementedError
```

```python check=4.1
y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
yf = y + np.array([0.5, -0.5, 1.0, -1.0, 0.0, 2.0])
c, d, p = chi2_test(y, yf, 0.5, 2)
assert abs(c - 26.0) < 1e-9, f"chi2 should be 26 for these pulls (sum of squared pulls), got {c}"
assert d == 4, f"dof is n - p = 4, got {d}"
assert abs(p - stats.chi2.sf(26.0, 4)) < 1e-9, "p must be the upper tail of chi2 with dof degrees of freedom"
c2, d2, p2 = chi2_test(y, yf, np.full(6, 0.5), 2)
assert abs(c2 - 26.0) < 1e-9 and d2 == 4, "sigma may also be an array"
print("4.1 correct")
```

```python solution=4.1
def chi2_test(y, yfit, sigma, n_par):
    y, yfit = np.asarray(y, float), np.asarray(yfit, float)
    chi2 = float(np.sum(((y - yfit) / sigma)**2))
    dof = len(y) - n_par
    return chi2, dof, float(stats.chi2.sf(chi2, dof))
```

**4.2** Write `runs_test(resid)`: the number of runs, the $z$ score and the two-sided p-value from the normal approximation.

```python exercise=4.2
def runs_test(resid):
    """Runs test on the signs of residuals (positive = above zero).
    Return (n_runs, z, p) with z = (runs - expected) / sd using the normal approximation and p two-sided."""
    raise NotImplementedError
```

```python check=4.2
alt = np.array([1., -1.] * 50)
n_runs, z, p = runs_test(alt)
assert n_runs == 100, f"strictly alternating signs make 100 runs, got {n_runs}"
assert z > 5 and p < 1e-6, "too many runs is also a failure: z should be large and positive"
n_runs, z, p = runs_test(np.sort(np.random.default_rng(0).normal(size=100)))
assert n_runs == 2 and z < -5 and p < 1e-6, "sorted residuals have two runs: z very negative"
zs = [runs_test(np.random.default_rng(s).normal(size=100))[1] for s in range(40)]
assert abs(np.std(zs) - 1) < 0.3 and abs(np.mean(zs)) < 0.4, "for independent residuals z should be about standard normal"
assert 0 <= runs_test(np.random.default_rng(1).normal(size=100))[2] <= 1, "p is a probability"
print("4.2 correct")
```

```python solution=4.2
def runs_test(resid):
    s = np.asarray(resid) > 0
    n1, n2 = s.sum(), (~s).sum()
    runs = int(1 + np.sum(s[1:] != s[:-1]))
    mu = 1 + 2*n1*n2/(n1 + n2)
    var = 2*n1*n2*(2*n1*n2 - n1 - n2) / ((n1 + n2)**2 * (n1 + n2 - 1))
    z = (runs - mu) / np.sqrt(var)
    return runs, float(z), float(2 * stats.norm.sf(abs(z)))
```

**4.3** Write `reduced_chi2_band(dof, coverage)`: the interval in which the reduced chi-square should fall when everything is right, from the exact $\chi^2$ distribution.

```python exercise=4.3
def reduced_chi2_band(dof, coverage=0.95):
    """Central interval (low, high) that reduced chi-square = chi2/dof should fall in
    when the model and the errors are right. Use the exact chi2 distribution, not 1 +- sqrt(2/dof)."""
    raise NotImplementedError
```

```python check=4.3
lo, hi = reduced_chi2_band(50)
assert abs(lo - 0.6) < 0.05 and abs(hi - 1.4) < 0.06, f"for 50 dof the 95% band is about 0.65 to 1.4, got {lo:.3f}, {hi:.3f}"
lo, hi = reduced_chi2_band(5000)
assert abs(lo - 0.961) < 0.005 and abs(hi - 1.039) < 0.005, "for 5000 dof the band is narrow: about 0.96 to 1.04"
lo, hi = reduced_chi2_band(12, coverage=0.5)
assert lo < 1 < hi + 0.2 and hi - lo < 0.7, "a 50% band is narrower than a 95% band"
x = np.random.default_rng(3).chisquare(30, 20000) / 30
lo, hi = reduced_chi2_band(30)
assert abs(((x > lo) & (x < hi)).mean() - 0.95) < 0.01, "the band should contain 95% of simulated reduced chi-squares"
print("4.3 correct")
```

```python solution=4.3
def reduced_chi2_band(dof, coverage=0.95):
    a = (1 - coverage) / 2
    lo, hi = stats.chi2.ppf([a, 1 - a], dof) / dof
    return float(lo), float(hi)
```

**4.4** Write `pearson_merged(obs, exp, n_fitted, min_exp)`: merge the last bin into its neighbour while its expected count is below `min_exp`, then return the statistic, the degrees of freedom and the p-value.

```python exercise=4.4
def pearson_merged(obs, exp, n_fitted=0, min_exp=5.0):
    """Pearson chi-square of binned counts. First merge bins: while the LAST bin has expected count below min_exp,
    add it to the bin before it (counts and expectations). Then return (stat, dof, p), dof = bins - 1 - n_fitted."""
    raise NotImplementedError
```

```python check=4.4
obs = np.array([30, 24, 22, 9, 7, 4, 2, 1, 1])
exp = np.array([28., 25., 20., 10., 8., 4., 2.5, 1.5, 1.0])
stat, dof, p = pearson_merged(obs, exp, n_fitted=1)
# by hand: 1.0 is below 5, so it joins 1.5 (2.5), which is still below 5, so it joins the next 2.5 (5.0): stop
obs_m = np.array([30, 24, 22, 9, 7, 4, 4]); exp_m = np.array([28., 25., 20., 10., 8., 4., 5.0])
ref = np.sum((obs_m - exp_m)**2 / exp_m)
assert abs(stat - ref) < 1e-9, f"statistic should be {ref:.4f} after merging the last three bins into one, got {stat:.4f}"
assert dof == 7 - 1 - 1, f"7 bins left, one parameter fitted: dof 5, got {dof}"
assert abs(p - stats.chi2.sf(ref, 5)) < 1e-9, "p from chi2 with dof"
s2, d2, _ = pearson_merged(np.array([10, 10, 10]), np.array([10., 10., 10.]))
assert s2 == 0 and d2 == 2, "nothing to merge here"
print("4.4 correct")
```

```python solution=4.4
def pearson_merged(obs, exp, n_fitted=0, min_exp=5.0):
    obs, exp = list(map(float, obs)), list(map(float, exp))
    while len(exp) > 1 and exp[-1] < min_exp:
        o, e = obs.pop(), exp.pop()
        obs[-1] += o; exp[-1] += e
    obs, exp = np.array(obs), np.array(exp)
    stat = float(np.sum((obs - exp)**2 / exp))
    dof = len(obs) - 1 - n_fitted
    return stat, dof, float(stats.chi2.sf(stat, dof))
```

**4.5** Assume at least two nonnegative counts with a strictly positive sample mean. An all-zero sample would leave the dispersion ratio undefined. Write `dispersion_test(x)`: the statistic $D$ and the upper-tail p-value.

```python exercise=4.5
def dispersion_test(x):
    """Variance-to-mean test for Poisson counts. Return (D, p) with D = (n-1) s^2 / mean and p the
    upper-tail probability of chi2 with n-1 degrees of freedom (small p means overdispersion)."""
    raise NotImplementedError
```

```python check=4.5
r = np.random.default_rng(12)
D, p = dispersion_test(r.poisson(8, 200))
assert 140 < D < 270 and p > 0.001, f"Poisson counts should give D near n-1 = 199, got {D:.1f}, p {p:.4f}"
D, p = dispersion_test(r.negative_binomial(4, 0.33, 200))
assert D > 400 and p < 1e-6, "overdispersed counts must give a tiny upper-tail p"
D, p = dispersion_test([5, 5, 5, 5, 5, 5, 5, 5])
assert D == 0 and abs(p - 1) < 1e-12, "identical counts: no variance at all, upper-tail p = 1"
print("4.5 correct")
```

```python solution=4.5
def dispersion_test(x):
    x = np.asarray(x, float)
    D = (len(x) - 1) * x.var(ddof=1) / x.mean()
    return float(D), float(stats.chi2.sf(D, len(x) - 1))
```

## What a company would ask

For each request, list the evidence you would need before signing off. The requests deliberately omit information.

**“The sensor vendor reports reduced chi-square 1.05. Can we sign off?”**

Ask for the noise calibration and degrees of freedom. If the vendor estimated noise from the same residuals, request replicates. Deliver a one-page assessment with the ordered pulls, runs test, score, reference band and a p-value if justified. State what size of defect could go undetected.

**“Our daily support ticket intervals are too narrow. What should change?”**

Compare variance with mean within weekday and month groups. Try quasi-Poisson or negative binomial intervals. Report coverage, the fraction of days set aside for evaluation whose counts fell inside the forecast intervals.

**“Does our order mix across five product categories match the plan?”**

Compute expected counts from the planned shares. Use Pearson's statistic and show each signed contribution before squaring, $(O_j-E_j)/\sqrt{E_j}$, so the team can locate the difference. Combine related sparse categories toward five expected orders or simulate with the original categories intact.

## Interview

**A fit has reduced chi-square 1.3. Is it good?**

::: details Answer
Check the source of the noise estimate first. With independent calibrated Gaussian errors and a correct linear fit, the standard deviation is $\sqrt{2/\nu}$. At eight degrees of freedom it is 0.5, so this result is ordinary.

At 8000 degrees of freedom the width is about 0.016. The same score now calls for investigating the curve and the error model.
:::

**Why $n-p$ degrees of freedom, and when is it wrong?**

::: details Answer
Fitting independent coefficients removes one direction per coefficient. The chi-square reference is exact for a correctly weighted linear fit with known independent Gaussian errors. Check nonlinear fits by simulation and refitting.

Fixed-total counts lose one direction to the total. Subtract fitted parameters from the remaining directions for a regular maximum likelihood fit to the bins. For a raw-data fit, simulate the binning and fitting procedure.
:::

**A colleague rescales the errors until reduced chi-square is one and reports a p-value near half. What is wrong?**

::: details Answer
For fixed degrees of freedom the score is now constant. The upper-tail test cannot detect a defect at the usual threshold. Use external calibration or replicates for absolute fit. A larger nested model can address the narrower question of improvement.
:::

## Take it further

Repeat the Misra1a simulation with Student $t$ errors with five degrees of freedom. Multiply each standard $t$ draw by $\sqrt{(5-2)/5}$ to bring its variance from $5/(5-2)$ to one, then multiply by the simulation noise scale. Compare the upper-tail rejection rate with the wrong-scale experiment.

**Quick check.** Why standardize the draws first?

::: details Answer
This keeps the noise variance fixed so you can isolate the effect of heavier tails.
:::

For reduced chi-square, see Andrae, Schulze-Hartung and Melchior, “Dos and don'ts of reduced chi-squared”, arXiv:1012.3754 (2010).

For fitting and count tests, see Cowan, *Statistical Data Analysis*, Oxford University Press (1998), and Agresti, *Categorical Data Analysis*, Wiley.

- *Numerical Recipes*, chapter on modelling of data.
