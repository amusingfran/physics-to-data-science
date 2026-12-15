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

A colleague wants to use a pressure-to-volume curve to report measurements to customers. The software says the fit succeeded and returns a set of parameters with error bars. You have to decide whether to trust the calculation and what range to give a customer who will take one new reading. Start with datasets for which you already have a reference answer. Then check whether the curve describes the measurements well enough for the interval you want to report.

By the end you can

- fit a linear model and choose a numerical method when the coefficients are sensitive,
- fit a nonlinear model from different starts and audit the result against certified values,
- report uncertainty for either the mean response or a new observation,
- recognize when a successful solver status hides a poor fit or a change of labels.

You will use [array shapes and labelled tables](01-python-for-julia-users.html), [likelihood and simulation](02-probability-by-simulation.html), matrix products and first derivatives.

## The data

Run the setup cell and the data cells in order in the [course environment](guide.html). The web chapter contains the folded solutions.

Each row in the measurement tables gives an input $x$ and a response $y$. The US National Institute of Standards and Technology (NIST) publishes these Statistical Reference Datasets so you can check a fit against values calculated in 128-bit arithmetic and certified to 11 significant digits.

| Problem | Rows | What $x$ and $y$ represent | Curve and NIST difficulty |
|---|---:|---|---|
| Misra1a | 14 | Pressure and volume of adsorbed gas in a dental materials study | A curve that levels off, lower |
| Gauss3 | 250 | Position and simulated signal with noise | An exponential baseline plus two overlapping Gaussian peaks, average |
| Thurber | 37 | Log density and electron mobility in a semiconductor | A ratio of cubic polynomials, higher |

Run the setup to make the numerical and plotting tools available. SciPy's `curve_fit` fits a specified curve, `minimize` minimizes a function and `stats` supplies probability distributions. This cell prepares names for the next step.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from scipy.optimize import curve_fit, minimize
from scipy import stats
```

Now load the observations and the reference table. Read `.shape` as rows then columns. The preview transposes the summary with `.T` so the ranges sit next to each variable. Filtering with `cert.problem == "Misra1a"` keeps only rows for that problem.

```python
cert = load("nist_certified")
misra, gauss, thurber = load("nist_misra1a"), load("nist_gauss3"), load("nist_thurber")
print({"Misra1a": misra.shape, "Gauss3": gauss.shape, "Thurber": thurber.shape})
print(misra.describe().round(2).T[["min","max","mean"]])
print(cert.groupby("problem")[["residual_ss", "residual_sd", "dof"]].first())
cert[cert.problem == "Misra1a"]
```

| Misra1a column | Minimum | Maximum |
|---|---:|---:|
| Pressure | 77.60 | 760.00 |
| Volume | 10.07 | 81.78 |

The reference table gives one row per parameter, with two **starts**, the initial guesses supplied to a solver. In Misra1a, `start2` is closer to the certified coefficients than `start1`. Compare each start to `certified` within the same row.

The table also gives a **standard error** for each parameter, the standard deviation of its estimate across repeated samples. Read `residual_sd` as a different quantity, the estimated scatter of individual observations around the curve. For Misra1a that scatter is about 0.102 in volume units. The next section explains how the fit estimates it and what the `residual_ss` and `dof` columns count.

## Linear least squares, conditioning and likelihood

### Which curve leaves the smallest discrepancies?

Suppose you fit the constant 2 to observations $1,2,3$. Subtract the fit from each observation to get $-1,0,1$. These discrepancies are **residuals**. Their sum is zero, so use the squared gaps to measure their size. The **residual sum of squares**, or RSS, is $1+0+1=2$.

For observation $i$ at input $x_i$, write the measured response as $y_i$ and the model response as $f(x_i;\beta)$, where $\beta$ is the vector of coefficients. **Least squares** chooses $\hat\beta$ to minimize

$$\mathrm{RSS}(\beta)=\sum_{i=1}^{n}\left[y_i-f(x_i;\beta)\right]^2.$$

Here $n$ is the number of observations. At $\hat\beta$ each bracket is a fitted residual. The underlying **error** is the observation minus its true mean, which is generally unknown.

A polynomial can bend in $x$ and still be linear in its coefficients. At $x=0,1,2$, the columns for a quadratic are $(1,1,1)$, $(0,1,2)$ and $(0,1,4)$. Stack them to make the **design matrix** $X$, one row per observation and one column per coefficient. With $\beta=(1,0,2)$, the row for $x=2$ predicts $1\cdot1+2\cdot0+4\cdot2=9$. The vector of predictions is $X\beta$.

### Will the arithmetic keep the coefficients you need?

At a least-squares solution the residual vector is perpendicular to every design column. Otherwise you could move along that column to reduce RSS. In matrix form, $X^T(y-X\hat\beta)=0$, where $X^T$ is the transpose and $y$ collects the observations. Rearranging gives the **normal equations**, $(X^TX)\hat\beta=X^Ty$.

Nearly redundant columns let the coefficients change substantially while the fitted curve changes little. The **condition number** measures numerical sensitivity. For a matrix with independent columns, it is the largest singular value divided by the smallest, where singular values are the factors by which the matrix stretches its principal directions. Forming $X^TX$ squares those factors and hence squares the condition number in exact arithmetic.

**QR factorization** writes $X=QR$ with perpendicular unit columns in $Q$ and an upper triangular $R$. You can solve $R\hat\beta=Q^Ty$ directly. A **singular value decomposition**, or SVD, separates perpendicular directions from their stretch factors and is another way to solve least squares on $X$ itself.

Use the Misra1a decimal measurements to construct a reference for polynomial fits. The folded helper uses exact fractions so rounding in the normal equations cannot contaminate the reference. This cell defines a function for the comparison below.

```python hide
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
```

::: details Going deeper
`Fraction` turns a decimal string into a rational number. The helper builds the normal equations with fractions, eliminates entries below the diagonal and solves for the coefficients from the last row upwards. Only the return value converts to floating point.
:::

Compare coefficients by their **log relative error**. If a reference is $2$ and the estimate is $2.02$, their gap is $0.02$ and the relative error is $0.02/2=10^{-2}$. Take its negative base-ten logarithm to get about two correct digits. Across coefficients, report the smallest digit count so a good coefficient cannot hide a bad one.

Define that comparison now. `np.asarray` gives the estimate and reference the same array interface. The helper assumes nonzero references and adds a tiny floor to the relative error so an exact match has a finite score. The exercise later uses an explicit cap.

```python
def digits(est, ref):
    """Log relative error: the number of correct significant digits of the worst coefficient."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    return float(np.min(-np.log10(np.abs(est - ref) / np.abs(ref) + 1e-17)))
```

Fit polynomial degrees 2 through 5 in the raw pressure. `np.vander(..., increasing=True)` builds the power columns starting with ones. Python's `@` multiplies matrices or vectors, and `np.linalg.solve` solves a square system without explicitly forming an inverse. Compare the two digit columns on the same row.

```python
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

At degree 5, the normal equations retain 8.5 digits and QR retains 12.5. The fit still has many useful digits here. How many survive depends on the matrix and the data, so the condition number gives a sensitivity warning, not a digit count for a particular solve.

| Degree | Condition number of $X$ | Computed condition number of $X^TX$ |
|---:|---:|---:|
| 2 | $9.16\times10^5$ | $8.38\times10^{11}$ |
| 3 | $1.08\times10^9$ | $1.17\times10^{18}$ |
| 4 | $1.37\times10^{12}$ | $9.68\times10^{23}$ |
| 5 | $1.76\times10^{15}$ | $2.12\times10^{27}$ |

At high degree the raw power columns span very different scales and their combinations can nearly cancel. The last condition number is itself sensitive to rounding. Centering pressure by subtracting a typical value and scaling it by a typical spread gives a better basis for the same family of curves.

**Quick check.** Does using centered pressure remove any degree-five curves you could fit before?

::: details Answer
No. Expanding a polynomial in the centered and scaled variable gives a polynomial of the same degree in the original pressure. You change the coefficients and the numerical sensitivity while keeping the available fitted curves.
:::

### When does least squares maximize likelihood?

Recall from [Chapter 2](02-probability-by-simulation.html) that likelihood measures how much probability density the model assigns the observed data as you vary its parameters. With independent Gaussian errors of common standard deviation $\sigma$, a larger residual makes a point less likely. For the constant-fit example, a fit of 1 would leave $0,1,2$, with RSS $0+1+4=5$. At a fixed $\sigma$ the fit of 2 assigns the data a higher likelihood because it leaves less squared discrepancy.

Taking the logarithm of the product of the individual normal densities gives, up to a constant,

$$\ell(\beta,\sigma)=-n\log\sigma-\frac{\mathrm{RSS}(\beta)}{2\sigma^2}.$$

For any fixed positive $\sigma$, the highest $\ell$ comes from the smallest RSS. This argument works for the nonlinear curve as well. It depends on the independent, equal-variance Gaussian error model. Unequal known variances, for example, give different weights to different squared residuals.

Fit the Misra1a curve $f(x;b_1,b_2)=b_1(1-e^{-b_2x})$. Here $b_1$ is the volume approached at high pressure and $b_2$ sets the rate of approach. A `lambda` defines a short function from one expression, like an anonymous function in Julia. `p0` passes the start and `*p` unpacks the fitted vector into separate arguments. Keep the fitted residuals for the variance calculation.

```python
f_misra = lambda x, b1, b2: b1 * (1 - np.exp(-b2 * x))
c = cert[cert.problem == "Misra1a"]
p, pcov = curve_fit(f_misra, misra.x, misra.y, p0=c.start2.values)
res = misra.y - f_misra(misra.x, *p)
n, k = len(misra), 2
```

The fit is in `p`, with one residual per measurement in `res`. The next cell defines the **negative log-likelihood** because `minimize` searches for a minimum. The second parameter is expressed in units of $10^{-4}$ to reduce differences in numerical scale. Taking the exponential of the fitted log scale keeps $\sigma$ positive.

```python
def nll(theta):  # theta = (b1, b2 in units of 1e-4, log sigma)
    b1, b2s, ls = theta
    r = misra.y - f_misra(misra.x, b1, b2s * 1e-4)
    return n * ls + 0.5 * np.sum(r ** 2) / np.exp(2 * ls)
```

Now run the likelihood optimization. Use `res @ res` to add the squares and read the two denominators in the output.

```python
ml = minimize(nll, [p[0], p[1] * 1e4, np.log(res.std())], method="Nelder-Mead",
              options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000, "maxfev": 20000})
print("least squares  :", p, " s^2 = RSS/(n-p) =", round(res @ res / (n - k), 5))
print("max likelihood :", ml.x[:2] * [1, 1e-4], " sigma^2 = RSS/n    =", round(np.exp(2 * ml.x[2]), 5))
```

| Calculation | Noise variance estimate | What divides RSS |
|---|---:|---|
| Maximum likelihood | 0.00890 | $n$ |
| Residual variance | 0.01038 | $n-p$ |

The fitted coefficients agree to about eight digits. The difference in variance is a choice of denominator.

Fit a constant to $1,2,3$ again. Once the first two residuals $-1,0$ are known, the last must be $1$ so that their sum is zero. The fit has used one direction of variation to estimate the mean.

The residual variance divides $2$ by $3-1$, giving $1$. The likelihood estimate divides the same sum by $3$, giving $2/3$.

**Residual degrees of freedom** count the independent directions left for noise to vary after fitting. With $p$ independent fitted coefficients in a linear model, $\nu=n-p$. Under a correct linear model with independent errors of common variance, $s^2=\mathrm{RSS}/\nu$ estimates $\sigma^2$ without bias, meaning its average over repeated samples equals the true variance. Dividing by $n$ gives a lower average because fitting absorbs some of the noise. The analogous correction in a nonlinear model is local and approximate.

**Quick check.** If a line with distinct inputs fits its intercept and slope to the same three observations, how many residual degrees of freedom remain?

::: details Answer
One. The two independent design columns give two constraints on the three residuals, leaving $3-2=1$ direction.
:::

::: details Going deeper
The likelihood cell uses Nelder–Mead, a search method based on function values. `xatol` and `fatol` control how small the differences in locations and objective values must become before it stops. The iteration and evaluation limits cap the work. Agreement at the printed precision is an empirical comparison of the solutions.
:::

## Nonlinear least squares and the certified digits

### How do you choose the next step?

A change in a nonlinear parameter can have very different effects depending on where you start. Approximate the curve near the current guess by using its derivatives. The **Jacobian** $J$ holds one derivative per observation and parameter, $J_{ij}=\partial f(x_i;\beta)/\partial\beta_j$. For a small parameter step $\delta$, the prediction changes by about $J\delta$.

Try $f(x;b)=b^2 x$ with inputs $(1,2)$ and responses $(4,8)$. Start at $b=1$. Then the residual vector is $(3,6)$ and the Jacobian column is $(2,4)$. The linear problem fits the residuals exactly with $\delta=3/2$. Add the step to get $b=2.5$, then recompute the original residuals. The first prediction is now $6.25$, so the true residual there is $4-6.25=-2.25$.

**Gauss–Newton** repeats this calculation. Find the $\delta$ that minimizes $\|r-J\delta\|^2$, the sum of squares of the residuals predicted by the local approximation. Replace $\beta$ with $\beta+\delta$, then recalculate both $r$ and $J$.

Read the loop as one cell for that update. `np.linalg.lstsq` solves the linear subproblem directly, and `[0]` selects the estimated step from its return values. `rcond=None` asks NumPy to use its default rule for deciding which singular values count as numerically zero. `np.column_stack` places one derivative vector in each column.

```python
def gauss_newton(f, jac, p0, x, y, n_iter=10):
    """Repeat: linearise the model at p, solve the linear least-squares problem for the step."""
    p = np.array(p0, float)
    for _ in range(n_iter):
        step = np.linalg.lstsq(jac(x, *p), y - f(x, *p), rcond=None)[0]
        p = p + step
    return p

jac_misra = lambda x, b1, b2: np.column_stack([1 - np.exp(-b2 * x), b1 * x * np.exp(-b2 * x)])
```

Now measure the worst coefficient digit count after each iteration from both NIST starts. Compare the first steps and the last entries before deciding whether the same iteration limit is enough for both runs.

```python
ref = c.certified.values
for start in ["start1", "start2"]:
    out = [digits(gauss_newton(f_misra, jac_misra, c[start].values, misra.x.values, misra.y.values, m), ref)
           for m in range(1, 9)]
    print(start, "digits after 1..8 iterations:", np.round(out, 1))
```

Start 2 gains digits quickly and then levels off at 11.1 on this reference comparison. Start 1 begins with an error larger than the reference in at least one component, indicated by the negative digit count. It takes until iteration 8 to reach 10.7 digits.

The roughly steady digit gains late in these traces indicate a roughly constant factor of improvement per step there. The plateau reflects the precision reached in this calculation. Far from the solution the linear approximation can suggest a step that increases RSS.

**Levenberg–Marquardt** adds **damping**, which limits the update when the local approximation is unreliable. The method used in the next comparison is selected by `method="lm"`.

**Quick check.** Why does solving the local least-squares problem exactly leave a residual in the original $b^2x$ example?

::: details Answer
The step predicts the change using the derivative at $b=1$. The squared parameter changes faster than that tangent as you move away. Recompute the residual and Jacobian after the update.
:::

### How many digits did the fitted curve earn?

Define the remaining benchmark curves. In Gauss3, each peak has an amplitude, a center and a width parameter. Thurber has a cubic numerator and a cubic denominator whose constant term is fixed at one. These functions evaluate predictions at the inputs you give them.

```python
def f_gauss(x, b1, b2, b3, b4, b5, b6, b7, b8):
    return b1 * np.exp(-b2 * x) + b3 * np.exp(-(x - b4) ** 2 / b5 ** 2) + b6 * np.exp(-(x - b7) ** 2 / b8 ** 2)

def f_thurber(x, b1, b2, b3, b4, b5, b6, b7):
    return (b1 + b2 * x + b3 * x ** 2 + b4 * x ** 3) / (1 + b5 * x + b6 * x ** 2 + b7 * x ** 3)
```

Fit each model from each certified start with the default and tighter **tolerances**, numerical thresholds used to stop the search. The dictionary `fits` keeps default results under a key consisting of the problem and start. Each result stores the coefficients and their covariance matrix, which describes how the estimates vary together.

```python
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

Read `RSS / certified` first. Every row rounds to one at the printed precision. Next look at the worst parameter digits. Misra1a and Gauss3 give 7.7 to 9.2 digits at the defaults. For those two, even the largest relative standard-error discrepancy is about $3\times10^{-6}$.

Thurber's default runs give 4.5 digits. Near the solution, some combinations of coefficients can move with little effect on RSS. A small change in the objective can satisfy a stopping rule while those coefficients still differ from the reference.

| Thurber start | Digits with tighter tolerances | Maximum relative standard-error discrepancy with defaults |
|---|---:|---:|
| Start 1 | 7.8 | 0.000222 |
| Start 2 | 8.2 | 0.000196 |

Tighter tolerances improve Thurber's coefficients in this run. Its default standard errors are already close enough for modest rounding. Choose a reporting precision by checking the quantity you will report.

Plot the two digit counts side by side. Look for the pair of bars with the largest separation.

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

The largest separation is for Thurber. A successful stop tells you that the solver met its stopping rule. Use the certified parameters and RSS to judge the answer on this benchmark.

::: details Going deeper
`ftol` limits relative changes in RSS, `xtol` controls movement in parameter space and `gtol` uses the angle between residuals and Jacobian columns to check near stationarity. This run compares defaults, whose change thresholds `ftol` and `xtol` are about $1.5\times10^{-8}$, with settings of $10^{-15}$. Tighter settings may add work without improving a result when rounding dominates.
:::

## Errors, correlations and bands

### Which coefficients can move together?

Imagine two equally likely pairs of coefficient deviations, $(1,-1)$ and $(-1,1)$. Each coefficient varies and each has mean deviation zero. The average product of their deviations is $(-1-1)/2=-1$. Their sum is unchanged. To estimate uncertainty in a sum, you need information about this joint movement as well as the spread in each coefficient.

**Covariance** is the mean product of two variables' deviations from their means. The **covariance matrix** $V$ of the fitted coefficients has a variance on each diagonal entry and a covariance off the diagonal. **Correlation** divides covariance by the two standard deviations, $V_{ij}/\sqrt{V_{ii}V_{jj}}$. It is unit-free and ranges from minus one to one. The hand example gives perfect negative correlation.

At the fitted solution, replace the nonlinear model locally by its Jacobian. For common noise variance estimated from the residuals, SciPy uses the approximation

$$\hat V=s^2(J^TJ)^{-1},\qquad s^2=\frac{\mathrm{RSS}}{n-p}.$$

Here $J$ is evaluated at the fitted parameters and must have independent columns for the inverse to exist. For a correct linear model with independent, equal-variance errors, the covariance has this form with true $\sigma^2$ in place of $s^2$. Substituting $s^2$ estimates it. The nonlinear formula relies on the tangent being a good description across the range of plausible parameters.

Start with Gauss3. `np.diag` extracts the variances and `np.sqrt` gives the standard errors. `np.outer(sd, sd)` makes the matrix of all products of pairs of standard errors. Read the largest off-diagonal correlation in magnitude. The code selects one triangular half, since each pair appears twice.

```python
po, pc = fits["Gauss3", "start1"]
cc = cert[cert.problem == "Gauss3"]
sd = np.sqrt(np.diag(pc))
corr = pc / np.outer(sd, sd)
off = np.abs(corr[np.triu_indices(8, 1)])
print("Gauss3: largest |correlation| between parameters:", off.max().round(3), " number above 0.9:", int((off > 0.9).sum()))
```

Only one pair has absolute correlation above 0.9, and that pair reaches 0.925. This check identifies the strongest pairwise trade-off. Several coefficients could still trade off together.

Now compare Misra1a's correlation and the conditioning of its Jacobian before and after scaling each column to length one. `axis=0` takes the norm down each column, producing one scale for each parameter.

```python
pm, pcm = fits["Misra1a", "start2"]
sdm = np.sqrt(np.diag(pcm))
print("Misra1a: correlation b1,b2:", (pcm[0, 1] / sdm.prod()).round(4))
J = jac_misra(misra.x.values, *pm)
print("Misra1a Jacobian condition number: raw %.1e, columns scaled to unit length %.1f"
      % (np.linalg.cond(J), np.linalg.cond(J / np.linalg.norm(J, axis=0))))
print("Misra1a: b1 = %.2f +- %.2f (%.1f%%),  b2 = %.4g +- %.2g (%.1f%%)" % (pm[0], sdm[0], 100 * sdm[0] / pm[0], pm[1], sdm[1], 100 * sdm[1] / pm[1]))
```

The raw condition number is $7.5\times10^6$. With unit-length columns it drops to 40.4. Scaling reduces the influence of the parameter units on the condition number, and the remaining sensitivity reflects how close the column directions are.

| Misra1a parameter | Estimate | Standard error | Relative standard error |
|---|---:|---:|---:|
| $b_1$ | 238.94 | 2.71 | 1.1% |
| $b_2$ | 0.0005502 | $7.3\times10^{-6}$ | 1.3% |

Their correlation is $-0.9988$. Increasing the limiting volume while decreasing the rate gives a similar curve in the measured range. Quoting the two standard errors on their own would hide that trade-off.

View the Gauss3 correlation grid alongside the curve. Read each colored square as the signed correlation for the parameters on its row and column. Compare regions where components overlap on the right.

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

The two peaks share part of the input range. A close fit to their sum can still admit uncertainty about each component.

### How wide a range should you report?

At a specified pressure, are you reporting the mean response or one future reading? An interval for the mean reflects uncertainty in the curve. A prediction interval also allows for the noise of a single reading. Plot either interval at many inputs to get a **pointwise band**. Its stated coverage applies at each fixed input separately. Covering an entire mean curve at once would require a simultaneous band.

Use the earlier coefficient deviations to predict a sum. Each variance is 1 and the covariance is $-1$, so the variance of the sum is $1+1+2(-1)=0$. If a new reading also has independent noise with standard deviation 2, its prediction variance becomes $0+2^2=4$. The noise remains even if you know the mean perfectly.

For a general curve, let $g$ be the row of derivatives with respect to the parameters at the chosen input, evaluated at the fit. This is the **gradient** there. A coefficient shift $\delta$ changes the prediction by about $g\delta$. The **delta method** propagates uncertainty through that local linear approximation. The estimated mean variance is $g\hat Vg^T$. The estimated prediction variance is $g\hat Vg^T+s^2$ for an independent reading with the same noise variance.

Take the square root of the chosen variance to get the standard deviation and multiply by a **Student $t$ quantile**. The Student $t$ distribution allows for estimating the noise scale from the data. Its tails are heavier than a standard normal's, especially with few residual degrees of freedom. For a central interval covering a fraction $L$, use the quantile at $(1+L)/2$, with $\nu=n-p$ degrees of freedom. This is exact under the stated Gaussian assumptions for a linear fit and approximate here.

Define a function to calculate both half-widths, the distances from the fitted value to either end of each interval. `stats.t.ppf` returns the quantile. `G` stacks one gradient row per requested input.

```python
def bands(f, jac, p, pcov, rss, n, xs, level=0.95):
    """Half-widths of the confidence band for the curve and of the prediction band for a new observation."""
    dof = n - len(p)
    t = stats.t.ppf(0.5 + level / 2, dof)
    G = jac(xs, *p)
    var_curve = np.einsum("ij,jk,ik->i", G, pcov, G)
    return t * np.sqrt(var_curve), t * np.sqrt(var_curve + rss / dof)
```

::: details Going deeper
`np.einsum("ij,jk,ik->i", G, pcov, G)` forms one quadratic product per input without a Python loop. Index $i$ labels the input. For each $i$, the expression sums over coefficient indices $j,k$, giving the product of gradient entries $G_{ij}G_{ik}$ weighted by covariance $V_{jk}$.
:::

Evaluate the intervals on a pressure grid. `np.argmin` finds the index of the smallest distance to pressure 300 so the output shows the two widths for the same point.

```python
rss_m = res @ res
xs = np.linspace(60, 780, 241)
ci, pi = bands(f_misra, jac_misra, pm, pcm, rss_m, n, xs)
i300 = np.argmin(np.abs(xs - 300))
print("at x = %.0f: curve %.2f +- %.3f   new observation +- %.3f" % (xs[i300], f_misra(xs[i300], *pm), ci[i300], pi[i300]))
```

At pressure 300 the fitted volume is 36.35. Read the widths in volume units.

| Target at pressure 300 | Half-width |
|---|---:|
| Mean response | 0.080 |
| One new reading | 0.236 |
| New-reading noise alone, using the current $t$ multiplier | 0.222 |

The mean half-width is about $100(0.080/36.35)\%=0.2\%$ of the fitted volume. The prediction interval aims to include a future reading at the stated long-run rate under the model assumptions. As you collect more data at a fixed noise level, uncertainty in the mean can shrink, but new-reading noise remains. The $t$ multiplier can also change with the sample size.

**Quick check.** The customer will take one reading. Which half-width do you report, and why?

::: details Answer
Use 0.236. It accounts for uncertainty in the fitted mean and scatter around that mean in the new reading.
:::

### Does the interval recipe work under its own assumptions?

Recall that [coverage](02-probability-by-simulation.html) is the fraction of repeated intervals that contain their target. To estimate it, use the fitted curve as the known truth. Generate a noisy dataset at the original inputs and **refit**, meaning estimate the coefficients again on that dataset. In every repetition check whether the intervals include the known coefficients, the known mean at the chosen pressure, and an independently generated future reading.

Run the simulation for 4,000 datasets. `hit` stores a count for each target. Adding a Boolean counts true as one and false as zero. Compare the fractions `hit / N` to the nominal coverage, the 95% rate requested when constructing the intervals.

```python hide
# Use the fitted curve and noise scale as the truth so each interval has a known target.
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
```

| Target | Simulated coverage |
|---|---:|
| $b_1$ | 95.0% |
| $b_2$ | 94.8% |
| Mean at pressure 300 | 95.4% |
| New reading at pressure 300 | 95.1% |

For $N$ independent repetitions with coverage $c$, the standard error of the observed fraction is $\sqrt{c(1-c)/N}$. Here $\sqrt{0.95(1-0.95)/4000}\approx0.0034$. The simulated coverage is close to the requested rate at that precision. This supports the local approximation for this simulated model and design.

Next check the assumptions on the real measurements. A **run** is a consecutive stretch of residuals with the same sign. For $+,+,-,-,+$, there are three runs. Count the initial stretch and one new run for each sign change. An overlay of observations and the fitted line can be hard to read at the scale of these discrepancies.

Read the signs in pressure order and compare the run count with all arrangements that keep the observed number of each sign. The code uses `combinations` to choose the locations of the negative signs. This gives a reference for uniformly shuffled signs.

```python hide
print("residual signs by increasing x:", "".join("+" if v > 0 else "-" for v in res))
from itertools import combinations
signs = (res.values > 0).astype(int)
runs = lambda v: 1 + int(np.sum(v[1:] != v[:-1]))
all_runs = [runs(np.isin(np.arange(n), idx).astype(int)) for idx in combinations(range(n), int((signs == 0).sum()))]
print("runs observed: %d; share of all %d sign arrangements with that few runs or fewer: %.4f"
      % (runs(signs), len(all_runs), np.mean(np.array(all_runs) <= runs(signs))))
```

| Ordered feature | Observed |
|---|---:|
| Positive residuals at the beginning | 7 |
| Negative residuals in the middle | 5 |
| Positive residuals at the end | 2 |
| Runs | 3 |
| Arrangements with the same sign totals | 2,002 |
| Arrangements with this few runs or fewer | 0.7% |

The fitted curve misses in the same direction for neighbouring inputs. The shuffled reference describes how unusual this pattern would be under uniform sign arrangements. Fitting links residuals, so that reference is a diagnostic comparison and need not give an exact test of the curve. The simulation above assumed the fitted curve generated the data. The real sign pattern puts that assumption in question, so the simulation cannot establish coverage for the experiment. [Chapter 4](04-goodness-of-fit-1.html) studies reference distributions for checking fits.

**Quick check.** Would coverage near 95% in this simulation make you ignore the pattern in the real residuals?

::: details Answer
Keep investigating the pattern. The simulated data follow the assumed mean curve by construction, so they check the interval calculation under that assumption. The ordered residuals give evidence about the measured data.
:::

Finally use the stored RSS in the simulated fits to compare the likelihood estimate $\mathrm{RSS}/n$ with the variance that generated the noise.

```python
print("mean RSS/n over generating s^2 = %.3f   (theory (n-p)/n = %.3f)" % (np.mean(rss_sim) / n / s2, (n - 2) / n))
```

In the printed ratio, $s^2$ is the fixed generating variance. The average likelihood estimate is 0.856 of that variance. In the linear calculation the expected fraction is $(n-p)/n=0.857$. Their agreement illustrates the degrees-of-freedom correction in this nearly linear regime.

Plot the residuals and both bands in residual coordinates. On the left, zero is the fitted curve. On the right, compare the prediction half-width to the dashed line for new-reading noise alone.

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

The prediction width stays near the dashed line in this range. On the left you can still see the runs. A wide enough band to contain individual readings can coexist with a systematic error in the mean.

## When the start is bad

### Can the solver stop on a plateau?

If $b_2x$ is large and positive throughout the data, then $e^{-b_2x}$ is tiny everywhere. Try $b_1=10$ and subtract each exponential value from one before multiplying by $b_1$.

| Exponential value | Predicted volume |
|---:|---:|
| 0.001 | 9.99 |
| 0.0001 | 9.999 |
| 0.00001 | 9.9999 |

As the exponential gets smaller, the predictions all approach the same constant and the sensitivity to $b_2$ disappears. A solver looking for a downhill step can stop on this **plateau**, a region where the objective hardly changes in a direction.

Define a helper that returns more than the fitted parameters. With `full_output=True`, SciPy also gives a termination code `ier` and a message. It classifies codes 1 through 4 as successful termination. The `with` block records warnings locally so you can read them alongside the code.

```python
import warnings
def run(p0, f=f_misra, df=misra):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        po, pc, info, msg, ier = curve_fit(f, df.x, df.y, p0=p0, method="lm", maxfev=5000, full_output=True)
    rss = np.sum((df.y - f(df.x, *po)) ** 2)
    return po, rss, ier, sorted({str(x.message)[:34] for x in w})
```

Try four starts and compare their RSS to the certified RSS and to a fit of a constant. A constant least-squares fit predicts the mean of $y$. Its RSS is $n$ times the variance computed with denominator $n$, requested with `ddof=0`.

```python
for p0 in [(500, 1e-4), (1, 1e-5), (1, 1), (1000, 1)]:
    po_, rss_, ier_, w_ = run(p0)
    print(p0, "->", np.array2string(po_, precision=5), " RSS = %.4g  ier = %d  warnings: %s" % (rss_, ier_, w_))
print("certified RSS:", c.residual_ss.iloc[0], "   y.var() * n =", round(float(misra.y.var(ddof=0) * n), 1))
```

| Output | Starts reaching the valley | Starts on the plateau |
|---|---:|---:|
| Starting $(b_1,b_2)$ | $(500,10^{-4})$, $(1,10^{-5})$ | $(1,1)$, $(1000,1)$ |
| Fitted $b_1$ | 238.94 | 43.34 |
| Fitted $b_2$ | 0.0005502 | 1 |
| RSS | 0.1246 | 6,762 |
| Termination code | 1 | 2 or 3 |
| Covariance warning | None | Present |

The plateau RSS is about $6762/0.1246\approx54{,}000$ times the reference value. The returned $b_1$ is the mean of $y$. At $b_2=1$, even at the smallest observed pressure the exponential is $e^{-77.6}<10^{-33}$. The derivative with respect to $b_2$ is too small for the solver to detect useful movement at these starts.

Draw the objective surface. Each color represents RSS at a pair of coefficients on a logarithmic scale. Locate the bad start, the benchmark starts and the certified minimum.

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

The bad start lies on the broad plateau. Near the certified fit, the low-RSS valley extends along combinations of high $b_1$ with low $b_2$. That direction explains the negative correlation measured earlier.

### Can different coefficients describe the same curve?

Try two peaks whose contributions at one input are 3 and 5. Their sum is 8 whichever peak you call first. This is a **relabelling symmetry**: swapping the two whole peak parameter groups gives identical predictions at every input.

Fit Gauss3 again after exchanging the two triples in the starting vector. `.copy()` keeps the original array intact during the swap. Compare the output as triples of amplitude, center and width parameter, and use `_` for return values you do not need.

```python
start = cert[cert.problem == "Gauss3"].start1.values
swapped = start.copy()
swapped[[2, 3, 4, 5, 6, 7]] = start[[5, 6, 7, 2, 3, 4]]
pa, rssa, _, _ = run(start, f_gauss, gauss)
pb, rssb, _, _ = run(swapped, f_gauss, gauss)
print("normal order :", pa[2:].round(2), "RSS %.4f" % rssa)
print("peaks swapped:", pb[2:].round(2), "RSS %.4f" % rssb)
```

The two triples exchange positions and both fits give RSS 1244.4846 to the shown precision. These are equivalent minima. Sort peaks by their centers before comparing fitted coefficients across datasets.

**Quick check.** Two fits both return success. One is flat with a large RSS. The other differs from a reference only in the order of the peaks. Which needs a new start?

::: details Answer
Retry the flat fit from a plausible region where the curve varies with the input. For the peak fit, align the labels and compare the curves and RSS.
:::

### If you see this, use this

Inspect the starting curve, try distinct plausible starts and compare RSS with the scatter you expect. Check warnings and termination codes. Use a centered basis or comparable parameter scales to improve numerical sensitivity.

| If you need to | Use |
|---|---|
| Solve for linear coefficients with poorly scaled columns | Center or scale the inputs and solve on $X$ by QR or SVD |
| Verify a nonlinear solution | Compare RSS, worst relative digits and standard errors from both benchmark starts |
| Investigate a flat successful fit | Compare with the constant-fit RSS and inspect the Jacobian and starts |
| Report uncertainty at a fixed input | Use the covariance for the mean and add new-reading variance for prediction |

## Exercises

**3.1** Implement `lre` for nonzero reference values. Compute each relative error, use the worst digit count and cap the answer at 15. Start with the function below, then run the check. A passing check confirms the worst component controls the result even when the absolute errors have different scales.

::: details Hint
Use the largest relative error or the smallest digit count. An exactly matching component has zero relative error and should never lower the digit count.
:::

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

**3.2** Given a full-rank Jacobian and RSS, return one standard error per coefficient. Use the shape of the array to get the number of observations and fitted coefficients. The check compares with SciPy's covariance output and with the slope error for a line.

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

**3.3** Run the earlier cells that load `cert` and `misra` and define `digits`, `f_misra` and `jac_misra`. Return the final parameter vector after the requested Gauss–Newton iterations. The check uses a linear model, where the tangent is exact in one step, and a nonlinear model that needs repeated updates.

::: details Hint
Recompute both the model and its Jacobian inside the loop. Add the fitted step to the current parameters before the next iteration.
:::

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

**3.4** Return one prediction half-width for each row of `G`. Combine the mean variance at that input with the noise variance before taking the square root. Use the requested central coverage to compute the multiplier. The check compares with the linear prediction formula and verifies that a lower coverage request gives narrower intervals.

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

**“Can we approve the software that fits our instrument curves?”**

Test the supported types of curves against references of relevant difficulty. Deliver a table with starting values, tolerances, worst coefficient digits, RSS and any warnings. Report which cases fail and whether the software detected those failures.

**“What uncertainty should we quote a customer for a new sample?”**

Report a prediction interval for one reading at the stated input. Include its nominal coverage, its units and the conditions under which that coverage is expected. If ordered residuals show structure, include the plot and explain what it suggests about the mean curve.

**“Why do some overnight fits give different parameters?”**

Collect the starts, fitted curves, RSS, termination codes and warnings for the affected days. Automate fits from several plausible starts, record the best RSS, and flag unresolved disagreements after aligning equivalent labels.

## Interview

**Why would you use QR or SVD for an ill-conditioned least-squares problem?**

::: details Answer
The normal equations square the condition number by forming $X^TX$. QR and SVD work with $X$ and avoid that extra loss of numerical sensitivity. Centering and scaling can also make the chosen basis better behaved.
:::

**What assumptions are behind the covariance from `curve_fit`?**

::: details Answer
The Jacobian should describe changes in the model near the estimate well enough for the intended uncertainty calculation. The unweighted formula here assumes a correct mean model and independent errors of common variance. Strong local curvature, small samples, correlated errors and a misspecified mean can undermine the result.

With independently known noise standard deviations, pass them as `sigma` and set `absolute_sigma=True` so they set the scale. A simulation with refitting checks how the interval procedure works for the generating model you chose.
:::

**When do you choose a confidence interval for the mean, and when do you choose a prediction interval?**

::: details Answer
Use the mean interval to report the expected response at a fixed input. Use prediction when the target is one future observation, since that reading varies around its own mean even when the curve is known.
:::

## Take it further

Implement a damped step by solving $(J^TJ+\lambda I)\delta=J^Tr$, where $I$ is the identity matrix and $\lambda>0$ sets the damping strength. On a trial step that increases RSS, reject the step and increase $\lambda$. After an accepted improvement, decrease $\lambda$. Try the Misra1a plateau again. Start with $b_2=0.1$ before trying $b_2=1$. If $J^Tr$ is zero numerically, damping alone cannot create a direction.

Then compute a **profile-likelihood interval** for $b_2$. Fix it at a grid of candidate values and maximize the likelihood over the other parameters at every candidate. Use a likelihood-drop cutoff around the maximum to form the interval. Compare it to the interval from the local standard error to see whether the likelihood changes differently on the two sides of the estimate.

NIST Statistical Reference Datasets, [Nonlinear Regression](https://www.itl.nist.gov/div898/strd/nls/nls_main.shtml), supplies the data, starts and certified values.

Jorge Nocedal and Stephen Wright, *Numerical Optimization*, Springer, chapter 10, covers Gauss–Newton and Levenberg–Marquardt.

Douglas Bates and Donald Watts, *Nonlinear Regression Analysis and Its Applications*, Wiley, 1988, covers curvature, profiles and limits of linearized intervals.
