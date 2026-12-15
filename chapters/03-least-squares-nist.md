---
id: "03"
title: Least squares with certified answers
part: lab
weeks: "2"
hours: 12
data: [nist_misra1a, nist_gauss3, nist_thurber, nist_certified]
summary: Fit linear and nonlinear models by least squares, reproduce NIST's certified digits from two starts, and report parameter errors and bands you can defend.
---

## The problem

You will fit curves to data for the rest of this course, and every later chapter trusts the result. Before that, you should know whether your tools return the right numbers. The US National Institute of Standards and Technology (NIST) published datasets for exactly this purpose: nonlinear regression problems whose parameters were computed once, in 128-bit arithmetic, and are certified to 11 digits. If your fitting routine cannot reproduce them from the recommended starting points, it cannot be trusted on a problem where nobody knows the answer.

The decision at stake is practical. A colleague hands you a fit with parameter errors and says "the software did it". You need to know which digits to believe, which errors are real, and what to do when the optimiser reports success at a wrong answer. This chapter gives you the checks.

## The data

Three problems from the NIST Statistical Reference Datasets, in three sizes. A row is one measurement `(x, y)`.

- **Misra1a** (14 rows): volume of adsorbed gas against pressure, from a dental materials study. Model $y = b_1(1-e^{-b_2 x})$. NIST rates it lower difficulty.
- **Gauss3** (250 rows): two overlapping Gaussian peaks on an exponential baseline, with simulated noise. Eight parameters. Average difficulty.
- **Thurber** (37 rows): electron mobility of a semiconductor against log density, fitted with a ratio of two cubics. Seven parameters. Higher difficulty.

`nist_certified` has one row per parameter with the two NIST starting values, the certified estimate and its certified standard error. The dirt here is the opposite of the usual kind: the data are clean and the answers are known. What can be wrong is your software, your starting point, and your reading of the output.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from scipy.optimize import curve_fit, minimize
from scipy import stats

cert = load("nist_certified")
misra, gauss, thurber = load("nist_misra1a"), load("nist_gauss3"), load("nist_thurber")
print({"Misra1a": misra.shape, "Gauss3": gauss.shape, "Thurber": thurber.shape})
print(misra.describe().round(2).T[["min","max","mean"]])
print(cert.groupby("problem")[["residual_ss", "residual_sd", "dof"]].first())
cert[cert.problem == "Misra1a"]
```

Misra1a has pressures from 77.6 to 760 and volumes from 10.07 to 81.78. Its certified residual standard deviation is 0.10, and with 14 points and 2 parameters it has 12 degrees of freedom. The two starting values are deliberately different in quality: start 1 is far from the answer, start 2 is close. A good solver should reach the certified values from both.

## Linear least squares, conditioning and likelihood

For a model linear in its parameters, $y = X\beta + \varepsilon$, least squares minimises $\|y - X\beta\|^2$. The textbook solution is the normal equations, $\hat{\beta} = (X^TX)^{-1}X^Ty$. In floating point they are a bad way to compute it, because forming $X^TX$ squares the condition number. The robust route is a QR or SVD factorisation of $X$ itself, which is what `numpy.linalg.lstsq` and every serious library does.

To see the difference you need a reference answer. The decimals in the file are exact rational numbers, so Python's `fractions` module can solve the normal equations without any rounding. We fit polynomials of degree 2 to 5 in the raw pressure to the Misra1a data, a deliberately poor parametrisation, and count the correct digits.

```python
def exact_ls(x, y, deg):
    """Exact rational arithmetic: the decimals in the file are converted without rounding."""
    from fractions import Fraction as F
    X = [[F(str(xi)) ** j for j in range(deg + 1)] for xi in x]
    Y = [F(str(v)) for v in y]
    n = deg + 1
    A = [[sum(r[i] * r[j] for r in X) for j in range(n)] for i in range(n)]
    b = [sum(r[i] * v for r, v in zip(X, Y)) for i in range(n)]
    for i in range(n):
        for k in range(i + 1, n):
            f = A[k][i] / A[i][i]
            for j in range(i, n):
                A[k][j] -= f * A[i][j]
            b[k] -= f * b[i]
    sol = [0] * n
    for i in reversed(range(n)):
        sol[i] = (b[i] - sum(A[i][j] * sol[j] for j in range(i + 1, n))) / A[i][i]
    return np.array([float(s) for s in sol])

def digits(est, ref):
    """Log relative error: the number of correct significant digits of the worst coefficient."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    return float(np.min(-np.log10(np.abs(est - ref) / np.abs(ref) + 1e-17)))

rows = []
for deg in range(2, 6):
    X = np.vander(misra.x, deg + 1, increasing=True)
    ref = exact_ls(misra.x, misra.y, deg)
    normal = np.linalg.solve(X.T @ X, X.T @ misra.y)
    q, r = np.linalg.qr(X)
    qr = np.linalg.solve(r, q.T @ misra.y)
    rows.append({"degree": deg, "cond(X)": np.linalg.cond(X), "cond(X'X)": np.linalg.cond(X.T @ X),
                 "digits normal eq.": digits(normal, ref), "digits QR": digits(qr, ref)})
pd.DataFrame(rows).set_index("degree").round(1)
```

The condition number of $X$ grows from $9\times10^5$ at degree 2 to $1.8\times10^{15}$ at degree 5, close to the reciprocal of machine precision ($2\times10^{-16}$). The normal equations see the square, $2\times10^{27}$, and at degree 5 they keep 8.5 digits where QR keeps 12.5. Neither is catastrophic here only because 14 points and a gentle model are forgiving. The lesson is that the damage comes from the parametrisation: powers of a variable that runs from 77 to 760 are nearly parallel columns. Centre and scale $x$ and the same model is well conditioned.

::: note Physics bridge
Ill-conditioning is a near-degenerate eigenvalue problem. $X^TX$ has eigenvalues spanning 27 orders of magnitude, like a Hamiltonian with levels that are almost degenerate: small perturbations (rounding, noise) mix the states that are close. In both cases the cure is to change basis, not to buy more digits.
:::

### Least squares is maximum likelihood

If the errors are independent Gaussians with the same standard deviation $\sigma$, the log-likelihood is $-n\log\sigma - \frac{1}{2\sigma^2}\sum_i (y_i - f(x_i;\beta))^2$ plus a constant. For any $\sigma$ it is largest where the sum of squares is smallest. Least squares is therefore maximum likelihood under that assumption, linear model or not. Below, a general-purpose optimiser maximises the likelihood directly, with $\sigma$ as a third parameter, and reproduces the least-squares fit.

```python
f_misra = lambda x, b1, b2: b1 * (1 - np.exp(-b2 * x))
c = cert[cert.problem == "Misra1a"]
p, pcov = curve_fit(f_misra, misra.x, misra.y, p0=c.start2.values)
res = misra.y - f_misra(misra.x, *p)
n, k = len(misra), 2

def nll(theta):  # theta = (b1, b2 in units of 1e-4, log sigma)
    b1, b2s, ls = theta
    r = misra.y - f_misra(misra.x, b1, b2s * 1e-4)
    return n * ls + 0.5 * np.sum(r ** 2) / np.exp(2 * ls)

ml = minimize(nll, [p[0], p[1] * 1e4, np.log(res.std())], method="Nelder-Mead",
              options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000, "maxfev": 20000})
print("least squares  :", p, " s^2 = RSS/(n-p) =", round(res @ res / (n - k), 5))
print("max likelihood :", ml.x[:2] * [1, 1e-4], " sigma^2 = RSS/n    =", round(np.exp(2 * ml.x[2]), 5))
```

The parameters agree to 8 digits, the limit of the Nelder-Mead tolerance. The variance estimates do not: maximum likelihood gives $\hat\sigma^2 = \mathrm{RSS}/n = 0.0089$, least squares reports $s^2 = \mathrm{RSS}/(n-p) = 0.01038$. The first is biased low because the fit has already used two degrees of freedom to chase the noise. We check that with a simulation in the section on bands: the average of $\mathrm{RSS}/n$ comes out at 0.856 of the true variance, against the predicted $(n-p)/n = 0.857$. Always report $s^2$.

## Nonlinear least squares and the certified digits

A nonlinear model has no closed-form solution. The standard recipe is to linearise: at the current $\beta$, replace $f$ by $f + J\,\delta$ with $J_{ij} = \partial f(x_i)/\partial\beta_j$, solve the linear problem for the step $\delta$, and repeat. That is Gauss-Newton. Levenberg-Marquardt, which `curve_fit` uses by default, damps the step when the linearisation is poor. Below is plain Gauss-Newton on Misra1a from both NIST starts, with the number of correct digits after each iteration.

```python
def gauss_newton(f, jac, p0, x, y, n_iter=10):
    """Repeat: linearise the model at p, solve the linear least-squares problem for the step."""
    p = np.array(p0, float)
    for _ in range(n_iter):
        step = np.linalg.lstsq(jac(x, *p), y - f(x, *p), rcond=None)[0]
        p = p + step
    return p

jac_misra = lambda x, b1, b2: np.column_stack([1 - np.exp(-b2 * x), b1 * x * np.exp(-b2 * x)])
ref = c.certified.values
for start in ["start1", "start2"]:
    out = [digits(gauss_newton(f_misra, jac_misra, c[start].values, misra.x.values, misra.y.values, m), ref)
           for m in range(1, 9)]
    print(start, "digits after 1..8 iterations:", np.round(out, 1))
```

From start 2 the error shrinks roughly as the square of the previous one: 2.1, 4.9, 7.6, 10.1 digits, then 11.1 and no further, which is the limit of double precision for this problem. From start 1 the first two steps make things worse (digits -1.2 and 0.0), the third finally improves, and the iteration then converges at the same quadratic rate, reaching 10.7 digits at step 8. The undamped method works here, but it makes no promise to; that is why practical solvers add damping.

Now all three problems, from both starts, through `curve_fit`. For each we count the correct digits in the worst parameter, compare the standard errors with the certified ones, and check that the residual sum of squares equals the certified value.

```python
def f_gauss(x, b1, b2, b3, b4, b5, b6, b7, b8):
    return b1 * np.exp(-b2 * x) + b3 * np.exp(-(x - b4) ** 2 / b5 ** 2) + b6 * np.exp(-(x - b7) ** 2 / b8 ** 2)

def f_thurber(x, b1, b2, b3, b4, b5, b6, b7):
    return (b1 + b2 * x + b3 * x ** 2 + b4 * x ** 3) / (1 + b5 * x + b6 * x ** 2 + b7 * x ** 3)

problems = {"Misra1a": (f_misra, misra), "Gauss3": (f_gauss, gauss), "Thurber": (f_thurber, thurber)}
fits, rows = {}, []
for name, (f, df) in problems.items():
    cc = cert[cert.problem == name]
    for start in ["start1", "start2"]:
        row = {"problem": name, "start": start}
        for label, kw in [("default", {}), ("tight", {"xtol": 1e-15, "ftol": 1e-15, "gtol": 1e-15})]:
            po, pc = curve_fit(f, df.x, df.y, p0=cc[start].values, method="lm", maxfev=100000, **kw)
            row[f"digits {label}"] = digits(po, cc.certified.values)
            if label == "default":
                fits[name, start] = (po, pc)
                row["worst se deviation"] = np.max(np.abs(np.sqrt(np.diag(pc)) / cc.certified_sd.values - 1))
                rss = np.sum((df.y - f(df.x, *po)) ** 2)
                row["RSS / certified"] = rss / cc.residual_ss.iloc[0]
        rows.append(row)
table = pd.DataFrame(rows)
table[["problem", "start", "digits default", "digits tight", "worst se deviation", "RSS / certified"]].round(
    {"digits default": 1, "digits tight": 1, "worst se deviation": 6, "RSS / certified": 9})
```

Three results.

1. **Misra1a and Gauss3 match 7.7 to 9.2 digits** from either start, and the residual sum of squares equals the certified value to the printed precision. The standard errors agree with the certified ones to a relative $3\times10^{-6}$ or better.
2. **Thurber stops at 4.5 digits** with default settings. The sum of squares is already at its minimum, because near a minimum it is flat in every direction in which the parameters are poorly determined. The default stopping rule (a relative change of about $1.5\times10^{-8}$) is met long before the parameters settle. Tightening the tolerances to $10^{-15}$ gives 7.8 and 8.2 digits.
3. The standard errors of Thurber, even at 4.5 digits, are within $2.2\times10^{-4}$ (relative) of the certified ones. Errors need fewer digits than values, so the loose fit was still good enough to report them.

The lesson is not that `curve_fit` is weak. It is that "converged" means "the stopping rule was met", and you choose the rule.

```python hide
fig, ax = plt.subplots(figsize=(7.2, 3.4))
lab = [f"{r.problem}, {r.start[-1]}" for r in table.itertuples()]
y = np.arange(len(table))
ax.barh(y + 0.2, table["digits default"], height=0.38, color=C.blue, label="curve_fit defaults")
ax.barh(y - 0.2, table["digits tight"], height=0.38, color=C.orange, label="tolerances at 1e-15")
ax.set_yticks(y, lab)
ax.invert_yaxis()
ax.axvline(6, color=C.muted, lw=1, ls="--")
ax.text(6.1, 5.55, "6 digits", color=C.muted, fontsize=9)
ax.set_xlabel("correct significant digits (worst parameter)")
ax.set_title("Thurber gives 4.5 digits by default, 8 with tight tolerances")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
plt.show()
```

## Errors, correlations and bands

At the solution, `curve_fit` linearises the model and uses the linear-regression formula $\mathrm{cov}(\hat{\beta}) = s^2 (J^TJ)^{-1}$. It is exact for a linear model with Gaussian errors and an approximation otherwise. Its square-rooted diagonal is what you quote as the parameter errors, and the off-diagonal elements tell you which parameters trade against each other.

```python
po, pc = fits["Gauss3", "start1"]
cc = cert[cert.problem == "Gauss3"]
sd = np.sqrt(np.diag(pc))
corr = pc / np.outer(sd, sd)
off = np.abs(corr[np.triu_indices(8, 1)])
print("Gauss3: largest |correlation| between parameters:", off.max().round(3), " number above 0.9:", int((off > 0.9).sum()))
pm, pcm = fits["Misra1a", "start2"]
sdm = np.sqrt(np.diag(pcm))
print("Misra1a: correlation b1,b2:", (pcm[0, 1] / sdm.prod()).round(4))
J = jac_misra(misra.x.values, *pm)
print("Misra1a Jacobian condition number: raw %.1e, columns scaled to unit length %.1f"
      % (np.linalg.cond(J), np.linalg.cond(J / np.linalg.norm(J, axis=0))))
print("Misra1a: b1 = %.2f +- %.2f (%.1f%%),  b2 = %.4g +- %.2g (%.1f%%)" % (pm[0], sdm[0], 100 * sdm[0] / pm[0], pm[1], sdm[1], 100 * sdm[1] / pm[1]))
```

```python hide
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"width_ratios": [1, 1.25]})
im = axs[0].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
axs[0].set_xticks(range(8), [f"b{i}" for i in range(1, 9)])
axs[0].set_yticks(range(8), [f"b{i}" for i in range(1, 9)])
axs[0].grid(False)
axs[0].set_title("Correlations up to 0.93")
fig.colorbar(im, ax=axs[0], shrink=0.8, label="correlation")
xs = np.linspace(gauss.x.min(), gauss.x.max(), 300)
axs[1].plot(gauss.x, gauss.y, ".", ms=3, color=C.muted, label="data")
axs[1].plot(xs, f_gauss(xs, *po), color=C.blue, label="fit")
axs[1].plot(xs, po[0] * np.exp(-po[1] * xs), color=C.orange, lw=1.2, label="baseline")
axs[1].plot(xs, po[2] * np.exp(-(xs - po[3]) ** 2 / po[4] ** 2), color=C.aqua, lw=1.2, label="peak 1")
axs[1].plot(xs, po[5] * np.exp(-(xs - po[6]) ** 2 / po[7] ** 2), color=C.magenta, lw=1.2, label="peak 2")
axs[1].set_xlabel("x (index)"); axs[1].set_ylabel("y (arbitrary units)")
axs[1].set_title("Two blended peaks on a decaying baseline")
axs[1].legend(fontsize=8)
plt.show()
```

Gauss3 has 8 parameters but only one pair correlated above 0.9 (0.925), so for its size it is well determined. Misra1a, with two parameters, has a correlation of $-0.9988$ between $b_1$ and $b_2$. This is the long curved valley in the last figure of this chapter: a larger asymptote $b_1$ can be paired with a smaller rate $b_2$ and the curve through the data barely changes. The individual errors are about 1.1% for $b_1$ and 1.3% for $b_2$, but the curve is known much better than either, because the errors cancel in the combination that matters. Quoting parameter errors without the correlation hides this.

The raw Jacobian has a condition number of $7.5\times10^6$, but only because $b_1$ is in the hundreds and $b_2$ is $5.5\times10^{-4}$. Scale its columns to unit length and it drops to 40. Scaling changes the number, not the problem: the correlation is unit-free and is the honest measure of degeneracy.

Two bands answer two different questions. The **confidence band** is the uncertainty of the curve $f(x)$: how well the fit has located the mean. The **prediction band** is the uncertainty of one new measurement at $x$: the curve plus the noise of a single reading. With $G$ the gradient of the model at $x$, the variances are $G\,\mathrm{cov}(\hat\beta)\,G^T$ and $s^2 + G\,\mathrm{cov}(\hat\beta)\,G^T$, with a Student $t$ quantile on $n-p$ degrees of freedom. The delta method is a linear approximation, so test it: simulate data from the fitted model, refit each time, and count how often the intervals contain the truth.

```python
def bands(f, jac, p, pcov, rss, n, xs, level=0.95):
    """Half-widths of the confidence band for the curve and of the prediction band for a new observation."""
    dof = n - len(p)
    t = stats.t.ppf(0.5 + level / 2, dof)
    G = jac(xs, *p)
    var_curve = np.einsum("ij,jk,ik->i", G, pcov, G)
    return t * np.sqrt(var_curve), t * np.sqrt(var_curve + rss / dof)

rss_m = res @ res
xs = np.linspace(60, 780, 241)
ci, pi = bands(f_misra, jac_misra, pm, pcm, rss_m, n, xs)
i300 = np.argmin(np.abs(xs - 300))
print("at x = %.0f: curve %.2f +- %.3f   new observation +- %.3f" % (xs[i300], f_misra(xs[i300], *pm), ci[i300], pi[i300]))

# Simulation: the model is true by construction (parameters = the fit, noise = its s), so coverage must be 95% if the recipe is right.
rng = np.random.default_rng(1)
s2 = rss_m / (n - 2)
x0, N, t = 300.0, 4000, stats.t.ppf(0.975, n - 2)
mu0 = f_misra(x0, *pm)
hit, rss_sim = np.zeros(4), []
for _ in range(N):
    y = f_misra(misra.x, *pm) + rng.normal(0, np.sqrt(s2), n)
    q, qc = curve_fit(f_misra, misra.x, y, p0=pm)
    r = y - f_misra(misra.x, *q)
    rss_sim.append(r @ r)
    se = np.sqrt(np.diag(qc))
    g = jac_misra(np.array([x0]), *q)[0]
    vm = g @ qc @ g
    hit += [abs(q[0] - pm[0]) < t * se[0], abs(q[1] - pm[1]) < t * se[1],
            abs(f_misra(x0, *q) - mu0) < t * np.sqrt(vm),
            abs(mu0 + rng.normal(0, np.sqrt(s2)) - f_misra(x0, *q)) < t * np.sqrt(r @ r / (n - 2) + vm)]
print("coverage of the 95%% interval, %d simulated data sets:" % N)
print(pd.Series(hit / N, index=["b1", "b2", "curve at x=300", "new observation at x=300"]).round(3).to_string())
print("residual signs by increasing x:", "".join("+" if v > 0 else "-" for v in res))
from itertools import combinations
signs = (res.values > 0).astype(int)
runs = lambda v: 1 + int(np.sum(v[1:] != v[:-1]))
all_runs = [runs(np.isin(np.arange(n), idx).astype(int)) for idx in combinations(range(n), int((signs == 0).sum()))]
print("runs observed: %d; share of all %d sign arrangements with that few runs or fewer: %.4f"
      % (runs(signs), len(all_runs), np.mean(np.array(all_runs) <= runs(signs))))
print("mean RSS/n over mean s^2 = %.3f   (theory (n-p)/n = %.3f)" % (np.mean(rss_sim) / n / s2, (n - 2) / n))
```

At $x = 300$ the fitted curve is 36.35 with a confidence half-width of 0.080 (0.2%). A new reading will fall within 0.236 of it. The noise alone accounts for 0.222 of that, so no amount of data would bring the prediction band below about 0.22. In 4000 simulated data sets the 95% intervals covered the truth 95.0% of the time for $b_1$, 94.8% for $b_2$, 95.4% for the curve at $x=300$ and 95.1% for a new observation. With 4000 trials the standard error of a coverage near 0.95 is 0.003, so these are all within about one standard error of the nominal value: the linearisation is good for this model and sample size.

The simulation also contains a warning. It draws data from the model, so the model is true there by construction. The real residuals are not like that: of the 14, the signs by increasing $x$ are seven plus, five minus, two plus, three runs. Of the 2002 ways to place five minus signs among 14 residuals, 0.7% give three runs or fewer. The certified fit is the best fit of this curve, not a proof that the curve is the right one, and the real coverage is therefore not guaranteed to be 95%. Telling whether such a pattern is more than chance is the subject of chapter 4.

```python hide
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
res_x = misra.y - f_misra(misra.x, *pm)
axs[0].fill_between(xs, -pi, pi, color=C.blue, alpha=0.15, label="95% prediction band")
axs[0].fill_between(xs, -ci, ci, color=C.blue, alpha=0.45, label="95% confidence band")
axs[0].plot(misra.x, res_x, "o", color=C.ink, ms=4, label="14 residuals")
axs[0].axhline(0, color=C.muted, lw=1)
axs[0].set_xlabel("pressure x"); axs[0].set_ylabel("data minus fit (volume units)")
axs[0].set_title("Residuals come in runs of one sign")
axs[0].legend(fontsize=8, loc="lower left")
axs[1].plot(xs, pi, color=C.blue, label="new observation")
axs[1].plot(xs, ci, color=C.orange, label="curve")
ts = stats.t.ppf(0.975, n - 2) * np.sqrt(rss_m / (n - 2))
axs[1].axhline(ts, color=C.muted, lw=1, ls="--")
axs[1].text(330, ts - 0.025, "noise alone: %.3f" % ts, color=C.muted, fontsize=8)
axs[1].set_ylim(0, 0.3)
axs[1].set_xlabel("pressure x"); axs[1].set_ylabel("half-width (volume units)")
axs[1].set_title("Curve band vs new-point band")
axs[1].legend(fontsize=8, loc="center right")
plt.show()
```

## When the start is bad

Every method so far started close enough. Now start badly. We also ask `curve_fit` for its `ier` flag, which `curve_fit` itself treats as success for values 1 to 4.

```python
import warnings
def run(p0, f=f_misra, df=misra):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        po, pc, info, msg, ier = curve_fit(f, df.x, df.y, p0=p0, method="lm", maxfev=5000, full_output=True)
    rss = np.sum((df.y - f(df.x, *po)) ** 2)
    return po, rss, ier, sorted({str(x.message)[:34] for x in w})

for p0 in [(500, 1e-4), (1, 1e-5), (1, 1), (1000, 1)]:
    po_, rss_, ier_, w_ = run(p0)
    print(p0, "->", np.array2string(po_, precision=5), " RSS = %.4g  ier = %d  warnings: %s" % (rss_, ier_, w_))
print("certified RSS:", c.residual_ss.iloc[0], "   y.var() * n =", round(float(misra.y.var(ddof=0) * n), 1))
```

Two of four starts end at $b_1 = 43.34$, $b_2 = 1$ with a sum of squares of 6762, about 54000 times the certified 0.1246. The value 43.34 is the mean of $y$, and 6762 is $n$ times the variance of $y$: the solver has fitted a constant. At $b_2 = 1$ the factor $e^{-b_2 x}$ is below $10^{-33}$ for every $x \ge 77.6$, so the model no longer depends on $b_2$, its derivative is zero, and the solver has no direction to move in. `curve_fit` returned normally, with `ier` equal to 2 and 3, which it counts as success. The only sign was a warning that the covariance could not be estimated. The surface below shows the trap as the pale plateau at large $b_2$, and the valley the good fits lie in.

```python hide
b1g, b2g = np.linspace(-20, 600, 300), np.logspace(-5, 0.3, 300)
B1, B2 = np.meshgrid(b1g, b2g)
R = ((misra.y.values[None, None, :] - B1[..., None] * (1 - np.exp(-B2[..., None] * misra.x.values))) ** 2).sum(-1)
fig, ax = plt.subplots(figsize=(7.2, 3.8))
cs = ax.contourf(B1, B2, np.log10(R), levels=18, cmap="Blues_r")
fig.colorbar(cs, label="log10 of the sum of squares")
ax.set_yscale("log")
for (a, b), lab_, col in [((500, 1e-4), "start 1", C.orange), ((250, 5e-4), "start 2", C.aqua), ((1, 1), "bad start", C.red)]:
    ax.plot(a, b, "o", color=col, mec="white")
    ax.annotate(lab_, (a, b), xytext=(8, 6), textcoords="offset points", color=col, fontsize=9, fontweight="bold")
ax.plot(*pm, "*", color=C.yellow, ms=14, mec="black", label="certified minimum")
ax.set_xlabel("b1 (volume units)"); ax.set_ylabel("b2 (1 / pressure unit)")
ax.set_title("Where b2 is large the model is a constant: a plateau with no slope")
ax.legend(loc="upper right")
plt.show()
```

```python
start = cert[cert.problem == "Gauss3"].start1.values
swapped = start.copy()
swapped[[2, 3, 4, 5, 6, 7]] = start[[5, 6, 7, 2, 3, 4]]
pa, rssa, _, _ = run(start, f_gauss, gauss)
pb, rssb, _, _ = run(swapped, f_gauss, gauss)
print("normal order :", pa[2:].round(2), "RSS %.4f" % rssa)
print("peaks swapped:", pb[2:].round(2), "RSS %.4f" % rssb)
```

The other failure is not a failure. Starting Gauss3 with the two peaks exchanged gives the same sum of squares to four decimals, 1244.4846, with the parameters of peak 1 and peak 2 swapped. The model is symmetric under relabelling its peaks, so there are two equivalent minima. This is the same freedom as labelling two identical modes, and it matters when you compare fits across data sets: sort the peaks by position before you compare parameters.

A checklist for any nonlinear fit:

- Start from physically sensible values and from at least one different point. If the answers differ, find out why.
- Look at the model on the data with the starting values before fitting. If the start is far from the data the optimiser is only guessing.
- Check the status flag and the warnings, not just that a number came back.
- Compare the sum of squares with the noise you expect. A constant model has a sum of squares near $n\sigma_y^2$.
- Rescale parameters so that they are of order one.

## Exercises

Write `lre` first: it is the ruler for everything else.

```python exercise=3.1
def lre(estimate, certified):
    """Log relative error: the number of correct significant digits of the WORST component.
    -log10(|estimate - certified| / |certified|), minimum over components, capped at 15."""
    raise NotImplementedError
```

```python check=3.1
assert abs(lre([1.0001], [1.0]) - 4.0) < 0.01, "1.0001 against 1.0 has 4 correct digits"
assert abs(lre(np.array([1.0, 2.00002]), np.array([1.0, 2.0])) - 5.0) < 0.01, "the worst component decides"
assert abs(lre([238.94, 0.00055], [238.942129, 0.000550156]) - 3.55) < 0.1, "relative, not absolute: b2 is the worst here"
assert lre([3.0, 4.0], [3.0, 4.0]) == 15, "an exact match is capped at 15"
print("3.1 correct")
```

```python solution=3.1
def lre(estimate, certified):
    est, ref = np.asarray(estimate, float), np.asarray(certified, float)
    err = np.abs(est - ref) / np.abs(ref)
    with np.errstate(divide="ignore"):
        d = -np.log10(err)
    return float(min(15.0, np.min(d)))
```

The standard errors that `curve_fit` returns come from the Jacobian at the solution: $\mathrm{cov}(\hat{\beta}) = s^2 (J^T J)^{-1}$ with $s^2 = \mathrm{RSS}/(n-p)$.

```python exercise=3.2
def std_errors(J, rss):
    """Standard errors of the parameters from the n x p Jacobian J at the solution and the residual sum of squares."""
    raise NotImplementedError
```

```python check=3.2
x = np.linspace(0, 10, 25); rng_ = np.random.default_rng(0)
y = 2 + 0.5 * x + rng_.normal(0, 0.3, 25)
line = lambda x, a, b: a + b * x
po_, pc_ = curve_fit(line, x, y)
r_ = y - line(x, *po_)
J_ = np.column_stack([np.ones_like(x), x])
se = np.asarray(std_errors(J_, r_ @ r_))
assert se.shape == (2,), "return one standard error per parameter"
assert np.allclose(se, np.sqrt(np.diag(pc_)), rtol=1e-6), "compare with sqrt(diag(pcov)); remember to divide RSS by n - p, not n"
s_ = np.sqrt(r_ @ r_ / 23)
assert abs(se[1] - s_ / np.sqrt(np.sum((x - x.mean()) ** 2))) < 1e-9, "slope error is s / sqrt(Sxx)"
print("3.2 correct")
```

```python solution=3.2
def std_errors(J, rss):
    n, p = J.shape
    s2 = rss / (n - p)
    return np.sqrt(s2 * np.diag(np.linalg.inv(J.T @ J)))
```

Now the solver itself. Your function receives the model, its Jacobian, a start and a number of iterations, and returns the final parameters.

```python exercise=3.3
def my_gauss_newton(f, jac, p0, x, y, n_iter):
    """Gauss-Newton: p <- p + argmin_step || (y - f(x, p)) - J step ||, repeated n_iter times. Return p."""
    raise NotImplementedError
```

```python check=3.3
x_ = np.linspace(0, 5, 20)
y_ = 1.5 + 2.0 * x_ + np.random.default_rng(1).normal(0, 0.2, 20)
lin = lambda x, a, b: a + b * x
jlin = lambda x, a, b: np.column_stack([np.ones_like(x), x])
pl = my_gauss_newton(lin, jlin, [0.0, 0.0], x_, y_, 1)
assert np.allclose(pl, np.polyfit(x_, y_, 1)[::-1], atol=1e-8), "a linear model is solved exactly in one step"
cm = cert[cert.problem == "Misra1a"]
pn = my_gauss_newton(f_misra, jac_misra, cm.start2.values, misra.x.values, misra.y.values, 8)
assert digits(pn, cm.certified.values) > 8, "from start 2, eight iterations should give more than 8 digits"
print("3.3 correct")
```

```python solution=3.3
def my_gauss_newton(f, jac, p0, x, y, n_iter):
    p = np.array(p0, float)
    for _ in range(n_iter):
        step, *_ = np.linalg.lstsq(jac(x, *p), y - f(x, *p), rcond=None)
        p = p + step
    return p
```

Last, the bands. Given the gradient of the model at the new points, you can price a single new measurement.

```python exercise=3.4
def prediction_halfwidth(G, pcov, s2, dof, level=0.95):
    """Half-width of the prediction interval for ONE new observation at each of the m points whose
    gradient rows (d model / d parameters) are in G (m x p). pcov is the parameter covariance, s2 = RSS/dof."""
    raise NotImplementedError
```

```python check=3.4
x = np.linspace(0, 10, 25); y = 2 + 0.5 * x + np.random.default_rng(5).normal(0, 0.4, 25)
po_, pc_ = curve_fit(lambda x, a, b: a + b * x, x, y)
r_ = y - (po_[0] + po_[1] * x); s2_ = r_ @ r_ / 23
x0 = np.array([0.0, 5.0, 12.0])
hw = np.asarray(prediction_halfwidth(np.column_stack([np.ones(3), x0]), pc_, s2_, 23))
want = stats.t.ppf(0.975, 23) * np.sqrt(s2_ * (1 + 1 / 25 + (x0 - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)))
assert hw.shape == (3,), "one half-width per point"
assert np.allclose(hw, want, rtol=1e-6), "textbook line: t * s * sqrt(1 + 1/n + (x0 - xbar)^2 / Sxx)"
assert np.all(np.asarray(prediction_halfwidth(np.column_stack([np.ones(3), x0]), pc_, s2_, 23, level=0.5)) < hw), "a lower level gives a narrower interval"
print("3.4 correct")
```

```python solution=3.4
def prediction_halfwidth(G, pcov, s2, dof, level=0.95):
    t = stats.t.ppf(0.5 + level / 2, dof)
    var_curve = np.einsum("ij,jk,ik->i", G, pcov, G)
    return t * np.sqrt(s2 + var_curve)
```

## What a company would ask

**"Our instrument software fits calibration curves. Can you check that it is right?"** A good answer is a table, as above: certified problems, both starts, digits matched, and the tolerance settings that produced them. Include the problems where the software fails and what it reports when it does. Say which NIST difficulty level it passes.

**"Give the customer a number for a new sample, with an uncertainty."** The customer reads a single new measurement, so the interval they need is the prediction band, not the confidence band. Deliver the band, state the confidence level, and say that it assumes the model form is right. Add the residual plot if it shows runs, as Misra1a's does.

**"The nightly fit gives different parameters on some days."** Ask for the starting values and the optimiser status for the bad days. Typical causes are a start in a flat region, a relabelling symmetry, or tolerances loose enough to stop early. A good deliverable is a multi-start wrapper that fits from several starts, reports the best sum of squares, and flags days when the answers disagree.

## Interview

**Why not solve the normal equations $(X^TX)\beta = X^Ty$ directly?**

::: details Answer
Forming $X^TX$ squares the condition number of $X$, so the solve loses about twice as many digits. In the chapter, at degree 5 the condition number of $X$ was $1.8\times10^{15}$ and the normal equations kept 8.5 digits against 12.5 for QR. Use QR or the SVD (`numpy.linalg.lstsq`), and centre and scale the columns.
:::

**`curve_fit` returns a covariance matrix. What does it assume and when can it be wrong?**

::: details Answer
It assumes the model is linear enough near the solution, the errors are independent with constant variance, and the model form is right. It estimates $s^2$ from the residuals, so it does not need your error bars unless you pass `sigma` (and `absolute_sigma=True` if they are true standard deviations). It is wrong with strong nonlinearity and small $n$, correlated errors, or a misspecified model. Check by simulating from the fit and refitting, as we did: coverage close to 95% supports it.
:::

**What is the difference between a confidence band and a prediction band?**

::: details Answer
The confidence band is the uncertainty of the fitted mean curve and shrinks as data accumulate. The prediction band adds the noise of one new observation and cannot shrink below $t\,s$. In the Misra1a fit at $x = 300$ the half-widths were 0.080 and 0.236, of which 0.222 is noise alone.
:::

## Take it further

Write a Levenberg-Marquardt step yourself, with a damping parameter $\lambda$ that you increase when the sum of squares goes up and decrease when it goes down, and rerun the bad-start experiment. Does damping rescue the start at $b_2 = 1$? (Hint: it cannot move if the gradient is exactly zero; try $b_2 = 0.1$ first.) Then compute a profile-likelihood interval for $b_2$ and compare it with the linearised one.

References:

- NIST Statistical Reference Datasets, Nonlinear Regression section, https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml: the data, starting values and certified values used here.
- Jorge Nocedal and Stephen Wright, *Numerical Optimization*, Springer: Gauss-Newton and Levenberg-Marquardt in chapter 10.
- Douglas Bates and Donald Watts, *Nonlinear Regression Analysis and Its Applications*, Wiley, 1988: curvature, profiles and the limits of linearised intervals.
