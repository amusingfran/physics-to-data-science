---
id: "06"
title: Find a particle in CERN data
part: lab
weeks: "5"
hours: 20
data: [cern_dimuon]
summary: Recompute invariant masses, fit a peak on a background with a binned Poisson likelihood, judge the fit by pulls and deviance, and say how significant a bump is once you admit you looked in many places.
---

## The problem

A payments analyst spots a bump in the number of transactions per minute. Should the team investigate? If the analyst searched the whole night and reported the biggest bump, the chance of seeing an excess somewhere is part of the decision. A **local p-value** asks how often noise would produce a bump at least this large at one preselected minute. A **global p-value** asks how often the largest bump in a whole simulated night would reach that size. Every simulation has to repeat the search.

You can practice this reasoning on CMS collisions, where known particles give you peaks to check your work against.

By the end you can

- check the mass column against the measured momenta and energies,
- fit the expected signal and background counts in each mass bin,
- diagnose a bad fit and test whether a mass offset survives changes in the analysis,
- report how surprising the strongest bump is across a search.

Use [arrays](01-python-for-julia-users.html), [Poisson sampling and likelihood](02-probability-by-simulation.html), [fit curvature](03-least-squares-nist.html), [count diagnostics](04-goodness-of-fit-1.html) and [likelihood ratios](05-goodness-of-fit-2.html).

## The data

Each row is one selected 2011 CMS collision with two muons. The CMS education team distributes this copy of the open data. Each muon has energy, momentum components, transverse momentum `pt`, pseudorapidity `eta` (an angular coordinate relative to the beam), azimuth and charge. The column `m` is pair mass in GeV.

Muon 1 is always global, reconstructed using the tracker and muon system. Muon 2 can also be tracker-only. The table gives no row-level uncertainties. The fits below model variation in event counts and account for detector smearing through the peak shape.

Load the sample. `value_counts()` counts rows by category and `describe()` summarises ranges, with `50%` giving the median.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
d = load("cern_dimuon")
print(d.shape)
print(d.type2.value_counts().to_dict(), "| q1*q2 values:", (d.q1 * d.q2).unique(), "| missing:", int(d.isna().sum().sum()))
print(d[["e1", "pt1", "eta1", "e2", "pt2", "m"]].describe().round(2).loc[["min", "50%", "max"]])
```

The file contains 100,000 events and no missing values. Every charge product is negative, so these are opposite-charge pairs. The mass range reaches from 0.30 to 299.20 GeV.

## Mass from energy and momentum

Could you reconstruct the mass from the exported columns? Add the two four-momenta before taking the invariant. In units with $c=1$, two muons with energies 2 and 2 and opposite $x$ momenta 1 and $-1$ give $m=\sqrt{4^2-0^2}=4$ in those same units.

$$m^2=(E_1+E_2)^2-|\vec p_1+\vec p_2|^2.$$

Here $E_j$ and $\vec p_j$ are the energy and three-momentum of muon $j$. Define the calculation first. `np.maximum(m2, 0)` clips each value before the square root. Clipping keeps the calculation real and can conceal a negative mass squared, so inspect discrepancies against the stored mass.

```python
def invariant_mass(e1, px1, py1, pz1, e2, px2, py2, pz2):
    """Invariant mass in GeV of a pair, in natural units (c = 1)."""
    m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    return np.sqrt(np.maximum(m2, 0))
```

The function now accepts scalars or whole arrays. Pass one array per input column. The `*` expands the list of arrays into separate arguments, in the order of `cols`. Then compare absolute and relative differences, and use `pd.cut` to group the relative differences into mass intervals.

```python
cols = ["e1", "px1", "py1", "pz1", "e2", "px2", "py2", "pz2"]
m_calc = invariant_mass(*[d[c].to_numpy() for c in cols])
diff = np.abs(m_calc - d.m.to_numpy())
print("abs difference, GeV: median %.1e, 99.9%% %.1e, max %.2f" % (np.median(diff), np.quantile(diff, .999), diff.max()))
rel = diff / d.m.to_numpy()
print("relative difference > 1e-3:", int((rel > 1e-3).sum()), "events; of those with m > 20 GeV:", int(((rel > 1e-3) & (d.m > 20)).sum()))
i = int(np.argmax(diff))
print(d.loc[i, ["m", "e1", "e2", "pt1", "pt2"]].to_dict(), "recomputed:", round(float(m_calc[i]), 4))
print(pd.Series(rel).groupby(pd.cut(d.m, [0, 1, 3, 10, 30, 300])).median().rename("median relative difference").map("{:.1e}".format).to_string())
mu_mass = np.sqrt(np.maximum(d.e2 ** 2 - d.px2 ** 2 - d.py2 ** 2 - d.pz2 ** 2, 0))
print("sqrt(E^2 - p^2) of the second muon: median %.4f GeV (muon mass 0.1057)" % mu_mass.median())
```

| Check | Result |
|---|---:|
| Median absolute gap | $7.6\times10^{-5}$ GeV |
| 99.9th percentile of the absolute gap | 0.013 GeV |
| Largest absolute gap | 0.83 GeV |
| Relative gap above 0.1% | 5,294 events |
| Of those, above 20 GeV | 1 event |
| Median relative gap at or below 1 GeV | $2.6\times10^{-3}$ |
| Median relative gap above 30 GeV | $10^{-6}$ |

The second muon's median reconstructed mass is 0.1057 GeV, consistent with the muon mass. For the worst pair, the second muon carries high energy. Subtracting nearly equal squares amplifies input rounding at low pair mass. This is consistent with the pattern, and the exact cause of the worst row remains unverified. Use the stored `m` for the fits.

Where are the peaks? Use a histogram, which counts events between successive edges. If two bins each contain 6 events and their widths are 1 and 2 GeV, their heights per unit mass are 6 and 3 events per GeV. Divide each count by its own width to compare them.

Plot the event density on logarithmic axes. `np.geomspace` creates edges with a constant ratio, giving wider bins at higher mass. `np.diff` subtracts successive edges.

```python hide
fig, ax = plt.subplots()
edges = np.geomspace(0.3, 300, 241)
cnt, _ = np.histogram(d.m, edges); dens = cnt / np.diff(edges)
ax.step(edges[:-1], dens, where="post", color=C.blue, lw=1.3)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.03, 4e6)
for x, lab, dy, dx, ha in [(0.78, "rho, omega", 8, .75, "right"), (1.02, "phi", 8, 1.3, "left"), (3.097, "J/psi", 14, .75, "right"), (3.686, "psi(2S)", 6, 1.2, "left"), (9.46, "Upsilon", 14, 1.25, "left"), (91.19, "Z", 8, 1, "center")]:
    y = dens[(edges[:-1] > x * 0.97) & (edges[:-1] < x * 1.03)].max()
    ax.annotate(lab, (x, y), (x * dx, y * dy), ha=ha, fontsize=9, color=C.muted, arrowprops=dict(arrowstyle="-", color=C.muted, lw=.8))
ax.set_xlabel("dimuon invariant mass m (GeV)")
ax.set_ylabel("events per GeV")
ax.set_title("Three decades of mass, and known particles stand out")
plt.show()
```

Look for rho/omega, phi, J/psi, psi(2S), the Upsilon family and Z in order of increasing mass. The smooth contribution beneath them is the continuum. It falls by roughly four orders of magnitude in the plot. The shelf and rise at low mass may reflect the detector trigger, which selects events for recording, or other muon selection rules. This plot alone cannot identify their cause.

**Quick check.** If you compare counts directly, which of two equally dense bins tends to look larger?

::: details Answer
The wider bin has more events. Divide by the width when displaying events per unit mass. Keep the counts when fitting a Poisson model.
:::

## A peak on a falling background

How many of the events near J/psi belong to the peak? Give each bin an expected signal count and an expected background count. The **yield** is the expected number of signal events for the whole peak. The **resolution** is the spread added by measurement. For J/psi that spread dominates its intrinsic, or natural, width of 93 keV.

For a hand example, give the signal a yield of 20 and put one quarter of its probability in one bin. That bin expects $20/4=5$ signal events. Add 3 expected background events to get 8 in total.

$$\mu_i=N\,P_i(m_0,\sigma)+B_i.$$

Here $\mu_i$ is the expected count in bin $i$, $N$ is the yield, $P_i$ is the Gaussian probability between the bin edges, $m_0$ is its centre and $\sigma$ its standard deviation. Approximate $B_i$ by the bin width times the background density $\exp(b_0+b_1(m_i-c))$ at the midpoint $m_i$. The coefficients $b_0,b_1$ set the level and slope on a log scale, and $c$ is a fixed reference mass.

Define `counts` to return edges and counts, then `gauss_bins` to subtract the cumulative Gaussian probabilities at each pair of edges. `bkg` returns a matching array of expected background counts. `voigt_bins` prepares for the Z fit, where the measured profile combines the natural line shape with Gaussian smearing.

```python
from scipy import optimize, stats, special
m = d.m.to_numpy()

def counts(lo, hi, w):
    edges = np.arange(lo, hi + w / 2, w)
    return edges, np.histogram(m, edges)[0]

def gauss_bins(e, mu, s):
    return np.diff(stats.norm.cdf(e, mu, s))             # exact integral over each bin

def voigt_bins(e, mu, s, g, sub=5):                      # Gaussian resolution x natural width
    w = np.diff(e); x = e[:-1, None] + w[:, None] * (np.arange(sub) + .5) / sub
    return special.voigt_profile(x - mu, s, g).mean(1) * w

def bkg(e, c, b):                                        # exp of a polynomial in (m - c), integrated as width * value at the centre
    x = (e[1:] + e[:-1]) / 2 - c
    return np.diff(e) * np.exp(np.polyval(np.asarray(b)[::-1], x))
```

Each array of bin totals has one fewer element than its edge array. A unit-yield signal gives probabilities, so multiplying by the yield gives events per bin.

Which fit makes those counts plausible? The **binned Poisson likelihood** multiplies the Poisson probabilities for the independent bin counts at their model means. Minimising its negative logarithm picks the best fit. Dropping terms constant in the parameters gives

$$-\log L=\sum_i(\mu_i-n_i\log\mu_i),$$

where $n_i$ is the observed count. Even when $n_i=0$, the term $\mu_i$ penalises a large prediction. Least squares with observed $\sqrt{n_i}$ error bars gives zero estimated variance in an empty bin and can bias sparse-count fits.

Define the negative log-likelihood and the numerical minimiser. The curvature helper estimates the Hessian, the matrix of second derivatives, and inverts it to approximate parameter covariance as in [Chapter 3](03-least-squares-nist.html). A returned parameter vector can still come from a failed optimisation. Inspect the result’s `success` and `message`, retry with different starting points and compare objective values. Before reporting curvature errors, check that the Hessian has positive eigenvalues and that the errors remain stable when you vary the step size. Treat the errors below as local approximations.

The last helper computes the Poisson deviance, the fit discrepancy used in the next section.

```python

def nll(t, f, e, n):                                     # Poisson negative log-likelihood, constants dropped
    u = np.clip(f(t, e), 1e-12, None)
    return np.sum(u - n * np.log(u))

def fit(f, t0, e, n):
    r = optimize.minimize(nll, t0, args=(f, e, n), method="Nelder-Mead", options=dict(maxiter=20000, xatol=1e-9, fatol=1e-10))
    return optimize.minimize(nll, r.x, args=(f, e, n), method="BFGS")

def hessian_cov(f, t, e, n, h=1e-4):                     # covariance from the curvature of the NLL
    k = len(t); H = np.zeros((k, k)); s = h * np.maximum(np.abs(t), 1)
    for i in range(k):
        for j in range(k):
            def g(a, b):
                x = np.array(t, float); x[i] += a * s[i]; x[j] += b * s[j]; return nll(x, f, e, n)
            H[i, j] = (g(1, 1) - g(1, -1) - g(-1, 1) + g(-1, -1)) / (4 * s[i] * s[j])
    return np.linalg.inv(H)

def hessian_err(f, t, e, n):
    return np.sqrt(np.diag(hessian_cov(f, t, e, n)))

def deviance(n, u):                                      # 2 * sum( n ln(n/u) - (n - u) ), with 0 ln 0 = 0
    return 2 * np.sum(np.where(n > 0, n * np.log(np.where(n > 0, n, 1) / u), 0) - (n - u))
```

These helpers return either a scalar score or a fit result. The statistical standard error comes from the covariance diagonal. It describes repeated-sample variation under the fitted model.

Should the peak have one width? Compare one Gaussian with two sharing a centre. The second model lets a narrow core and a wider component share the yield. Define both models and the routine that fits a selected window. Exponentiating a log-width or log-yield keeps the corresponding quantity positive.

```python
def make_model(shape, c, deg=1):
    """Signal (one or two Gaussians sharing a mean, or a Voigt) plus exp(polynomial of degree deg)."""
    nb = deg + 1
    def f(t, e):
        b = bkg(e, c, t[3:3 + nb])
        if shape == "1G":
            sig = gauss_bins(e, t[1], np.exp(t[2]))
        elif shape == "2G":                              # core + wider Gaussian with the same mean
            fr = 1 / (1 + np.exp(-t[3 + nb])); s2 = np.exp(t[2]) * (1 + np.exp(t[4 + nb]))
            sig = fr * gauss_bins(e, t[1], np.exp(t[2])) + (1 - fr) * gauss_bins(e, t[1], s2)
        else:                                            # "V": Voigt with the natural width of the Z fixed
            sig = voigt_bins(e, t[1], np.exp(t[2]), 2.4952 / 2)
        return np.exp(t[0]) * sig + b
    return f

def run(shape, lo, hi, w, deg=1, c=None, start=None):
    e, n = counts(lo, hi, w); c = c if c is not None else (lo + hi) / 2
    f = make_model(shape, c, deg)
    if start is None and shape == "2G":                  # warm start: the two-Gaussian fit begins at the one-Gaussian solution
        start = list(run("1G", lo, hi, w, deg, c)["t"]) + [0.4, 0.4]
    if start is None:
        base = np.median(n) / w
        start = [np.log(max(n.sum() - np.median(n) * len(n), 10)), (e[:-1] + w / 2)[np.argmax(n)], np.log(0.012 * c), np.log(base)] + [0] * deg
        if shape == "2G": start += [0.4, 0.4]
    r = fit(f, start, e, n)
    u = f(r.x, e); k = len(r.x)
    return dict(shape=shape, e=e, n=n, u=u, f=f, t=r.x, nll=r.fun, dev=deviance(n, u), dof=len(n) - k,
                mu=r.x[1], mu_err=hessian_err(f, r.x, e, n)[1], N=np.exp(r.x[0]))

```

`run` returns a dictionary, so you can retrieve the fitted mass and count predictions by key. When fitting two Gaussians it starts from the simpler fit. This warm start helps the optimiser find a better minimum.

Now fit both shapes over the same window. The Particle Data Group (PDG) masses provide reference values for later comparison.

```python
PDG = {"J/psi": 3.0969, "Upsilon(1S)": 9.4603, "Z": 91.19}
j1 = run("1G", 2.6, 3.6, 0.02, c=3.1)
j2 = run("2G", 2.6, 3.6, 0.02, c=3.1)
for r in (j1, j2):
    print("%s: mass %.4f +- %.4f GeV, yield %.0f, deviance %.1f for %d dof, p = %.3g" % (
        r["shape"], r["mu"], r["mu_err"], r["N"], r["dev"], r["dof"], stats.chi2.sf(r["dev"], r["dof"])))
t = j2["t"]; fr = 1 / (1 + np.exp(-t[5]))
print("2G: core sigma %.1f MeV (%.0f%% of the peak), wide sigma %.1f MeV" % (1e3 * np.exp(t[2]), 100 * fr, 1e3 * np.exp(t[2]) * (1 + np.exp(t[6]))))
print("PDG %.4f: fitted mass is off by %+.1f MeV (%+.2f%%)" % (PDG["J/psi"], 1e3 * (j2["mu"] - PDG["J/psi"]), 100 * (j2["mu"] / PDG["J/psi"] - 1)))
```

| J/psi fit, 2.6–3.6 GeV in 20 MeV bins | Mass (GeV) | Yield (events) | Deviance / degrees of freedom |
|---|---:|---:|---:|
| One Gaussian | 3.0927 | 6,650 | 156.1 / 45 |
| Two Gaussians | 3.0927 | 6,824 | 51.9 / 43 |

The wider component assigns more events to the peak. The fitted core standard deviation is 23.8 MeV and the wide standard deviation is 48.4 MeV. The core carries 60% of the signal. Use the next section to decide whether the lower deviance is enough.

## Pulls, deviance and a null you can trust

Where does the model miss? A **pull**, as in [Chapter 4](04-goodness-of-fit-1.html), divides the residual by its modelled noise scale. For Poisson counts it is $(n_i-\mu_i)/\sqrt{\mu_i}$. A bin with 8 observed and 4 expected has pull $(8-4)/2=2$. Look for runs of positive or negative pulls across neighbouring bins, especially when expected counts are large enough for the pulls to be roughly normal.

To summarise the disagreement, compare with a **saturated model**, which fits every bin separately at its observed count. The **Poisson deviance** is twice the improvement in log-likelihood from that flexibility.

$$D=2\sum_i[n_i\log(n_i/\mu_i)-(n_i-\mu_i)].$$

For the first bin of exercise 6.2, take $n_i=0$ and $\mu_i=1$. The logarithm term tends to zero, leaving $2[0-(0-1)]=2$. With large expected counts and a regular fit, deviance is approximately chi-square. The degrees of freedom, the number of independent directions left after fitting, are the number of bins minus the number of fitted parameters here.

Plot the fitted counts above their pulls. The displayed count error bars represent $\sqrt{n_i}$ for visual orientation. The pulls use the fitted Poisson noise scale.

```python hide
fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(7.2, 5.2), gridspec_kw=dict(height_ratios=[3, 1.4]))
e, n = j1["e"], j1["n"]; x = (e[:-1] + e[1:]) / 2
a.errorbar(x, n, np.sqrt(n), fmt="o", ms=3, color=C.ink, label="data, 20 MeV bins")
a.plot(x, j1["u"], color=C.orange, label="one Gaussian + exponential")
a.plot(x, j2["u"], color=C.blue, label="two Gaussians + exponential")
a.set_ylabel("events per 20 MeV"); a.legend()
a.set_title("One Gaussian is not enough for the J/psi")
for r, col in ((j1, C.orange), (j2, C.blue)):
    b.plot(x, (r["n"] - r["u"]) / np.sqrt(r["u"]), "o-", ms=3, lw=1, color=col)
b.axhline(0, color=C.muted, lw=1); b.axhspan(-2, 2, color=C.grid, alpha=.5)
b.set_ylabel("pull"); b.set_xlabel("dimuon invariant mass m (GeV)")
plt.show()
```

Follow the orange pulls from the centre into the shoulders. Positive pulls at the top mean the model predicts too few counts there. The weaker pattern for the two-component fit is consistent with resolution tails, for example if momentum precision varies across events.

Would noise produce the observed deviance? Use the **parametric bootstrap** from [Chapter 4](04-goodness-of-fit-1.html). Each **toy** is an entire simulated histogram analysed like the data. Draw the bin counts at the fitted means and refit each toy before calculating deviance.

```python
rng = np.random.default_rng(6)
def toy_deviances(r, n_toys=200):
    out = []
    for _ in range(n_toys):
        nn = rng.poisson(r["u"])
        rr = optimize.minimize(nll, r["t"], args=(r["f"], r["e"], nn), method="BFGS")   # refit every time
        out.append(deviance(nn, r["f"](rr.x, r["e"])))
    return np.array(out)
td1, td2 = toy_deviances(j1), toy_deviances(j2)
for name, r, td in (("1G", j1, td1), ("2G", j2, td2)):
    print("%s: toys mean %.1f (dof %d), sd %.1f (chi2 gives %.1f); share of toys above the data %.3f; chi2 p = %.3g" % (
        name, td.mean(), r["dof"], td.std(), np.sqrt(2 * r["dof"]), (td >= r["dev"]).mean(), stats.chi2.sf(r["dev"], r["dof"])))
print("largest |pull|, 1G: %.1f, 2G: %.1f" % tuple(np.abs((r["n"] - r["u"]) / np.sqrt(r["u"])).max() for r in (j1, j2)))
```

| Model | Toy mean | Toy SD (chi-square SD) | Toy tail fraction | Chi-square p-value | Largest absolute pull |
|---|---:|---:|---:|---:|---:|
| One Gaussian | 44.5 | 9.6 (9.5) | 0 of 200 | $3.51\times10^{-14}$ | 4.8 |
| Two Gaussians | 42.7 | 8.9 (9.3) | 0.145 | 0.165 | 2.4 |

The one-Gaussian discrepancy is larger than all the simulated ones. A zero count of exceedances leaves the tail probability unresolved at this simulation size. For the two-Gaussian fit, the data are compatible with the simulated reference, and chi-square gives a similar decision. The Monte Carlo standard error of 0.145 is about 0.025, from $\sqrt{0.145(1-0.145)/200}$.

**Quick check.** Why refit each toy?

::: details Answer
Fitting absorbs some variation. The observed deviance benefited from fitting, so give each simulated data set the same opportunity.
:::

## Is the mass right?

What would change if you used narrower bins or a different window? Keep the two-Gaussian shape and repeat the fit. Vary the window, the bin width and the background degree, the highest power in its log-density polynomial.

```python
rows = []
for lo, hi, w, deg in [(2.6, 3.6, .02, 1), (2.7, 3.5, .02, 1), (2.8, 3.4, .02, 1), (2.6, 3.6, .01, 1), (2.6, 3.6, .04, 1), (2.6, 3.6, .02, 2), (2.7, 3.5, .02, 2)]:
    r = run("2G", lo, hi, w, deg, c=3.1)
    rows.append(dict(window=f"{lo}-{hi}", bin_MeV=round(w * 1e3), bkg_degree=deg, mass_GeV=round(r["mu"], 4), err_MeV=round(1e3 * r["mu_err"], 2),
                     shift_MeV=round(1e3 * (r["mu"] - PDG["J/psi"]), 1), dev_over_dof=f'{r["dev"]:.0f}/{r["dof"]}'))
print(pd.DataFrame(rows).to_string(index=False))
```

Look down `shift_MeV` first. Across the seven variants the offsets from the PDG reference range from $-4.2$ to $-3.9$ MeV. The standard errors span 0.43 to 0.46 MeV. A shift that large relative to those standard errors warrants checking the calibration, the mapping from detector readings to physical momenta. Stability across these choices does not isolate the cause. An analysis intended to measure masses would calibrate and quantify systematic uncertainties using known peaks.

Compare `dev_over_dof` separately. The 40 MeV bins give 34/18 and the 10 MeV bins give 110/93. The goodness-of-fit decision can change with binning even when the fitted mass barely moves. Choose a default binning before reviewing the results.

::: details Going deeper
A local minimum can fit the centre while fitting the rest poorly. Compare objective values across starts. The current helper starts the harder fit from the simpler one.
:::

**Quick check.** Does a small statistical error make the PDG offset a precise estimate of a detector fault?

::: details Answer
It tells you that sampling variation under the fit is too small to explain the shift comfortably. Finding the cause requires a separate calibration and a study of model and detector uncertainties.
:::

## The Upsilon family and the Z

When should you change the shape? Near Upsilon, three states contribute overlapping peaks. Give each an ordered centre and its own yield. Tie their standard deviations to a common fraction of the mass, and allow a curved log-background through a quadratic term. Near Z, the natural width is comparable to the resolution. A **Voigt profile** is the convolution of the intrinsic Breit–Wigner line shape and the Gaussian measurement error.

Fit the Upsilon states from several starting values and keep the fit with the lowest objective. The mass errors propagate the fit covariance through the ordered-centre calculation.

```python
def ups_masses(t):                                       # ordered by construction: 1S < 2S < 3S
    return np.array([t[1], t[1] + np.exp(t[2]), t[1] + np.exp(t[2]) + np.exp(t[3])])

def ups_model(t, e):
    mu = ups_masses(t); out = bkg(e, 10, t[7:10])
    for k in range(3):
        out = out + np.exp(t[4 + k]) * gauss_bins(e, mu[k], np.exp(t[0]) * mu[k] / mu[0])
    return out

eu, nu = counts(8.5, 11.5, 0.05)
best = None
for b0 in (3, 4, 5):                                     # a few starting points, keep the best
    r = fit(ups_model, [np.log(.09), 9.44, np.log(.56), np.log(.33), np.log(2100), np.log(650), np.log(500), b0, 0, 0], eu, nu)
    best = r if best is None or r.fun < best.fun else best
tu = best.x; uu = ups_model(tu, eu); cov = hessian_cov(ups_model, tu, eu, nu)
mu_u = ups_masses(tu)
jac = np.array([(ups_masses(tu + 1e-6 * np.eye(len(tu))[i]) - mu_u) / 1e-6 for i in range(len(tu))])   # d mass / d parameter
err_u = np.sqrt(np.diag(jac.T @ cov @ jac))
pdg_u = np.array([9.4603, 10.0233, 10.3552])
for name, mm, ee, pp, yy in zip(["1S", "2S", "3S"], mu_u, err_u, pdg_u, np.exp(tu[4:7])):
    print("Upsilon(%s): mass %.4f +- %.4f GeV, PDG %.4f, shift %+.1f MeV (%+.2f%%), yield %.0f" % (name, mm, ee, pp, 1e3 * (mm - pp), 100 * (mm / pp - 1), yy))
print("1S resolution: %.0f MeV; deviance %.1f for %d dof, p = %.3f" % (1e3 * np.exp(tu[0]), deviance(nu, uu), len(nu) - len(tu), stats.chi2.sf(deviance(nu, uu), len(nu) - len(tu))))

```

| State | Mass (GeV) | Standard error (GeV) | Yield | Shift from PDG |
|---|---:|---:|---:|---:|
| 1S | 9.4434 | 0.0032 | 2,095 | $-16.9$ MeV ($-0.18\%$) |
| 2S | 10.0097 | 0.0096 | 656 | $-13.6$ MeV ($-0.14\%$) |
| 3S | 10.3334 | 0.0127 | 497 | $-21.8$ MeV ($-0.21\%$) |

The 1S resolution is 88 MeV. Deviance is 64.4 for 50 degrees of freedom, giving the approximate chi-square p-value of 0.083. The fractional shifts are of a similar order to the J/psi shift of $-0.13\%$.

Compare the Z Gaussian with a Voigt of fixed natural width. Use the same window and binning in both fits.

```python
zg = run("1G", 70, 115, 1.0, c=90); zv = run("V", 70, 115, 1.0, c=90)
for r, name in ((zg, "Gaussian"), (zv, "Voigt (natural width 2.495 GeV)")):
    print("Z, %s: mass %.3f +- %.3f GeV, shift %+.2f GeV (%+.2f%%), deviance %.0f for %d dof" % (
        name, r["mu"], r["mu_err"], r["mu"] - PDG["Z"], 100 * (r["mu"] / PDG["Z"] - 1), r["dev"], r["dof"]))
print("Z Gaussian resolution in the Voigt fit: %.2f GeV" % np.exp(zv["t"][2]))
```

| Z model | Mass (GeV) | Standard error (GeV) | Deviance / degrees of freedom | Shift from PDG |
|---|---:|---:|---:|---:|
| Gaussian | 90.752 | 0.042 | 324 / 40 | $-0.44$ GeV ($-0.48\%$) |
| Voigt | 90.760 | 0.039 | 109 / 40 | $-0.43$ GeV ($-0.47\%$) |

The Voigt fit uses a 2.495 GeV natural width and estimates a 1.33 GeV Gaussian resolution. Plot both Z fits alongside the Upsilon fit. The dotted markers are reference masses.

```python hide
fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.6))
xu = (eu[:-1] + eu[1:]) / 2
a.errorbar(xu, nu, np.sqrt(nu), fmt="o", ms=2.5, color=C.ink, label="data")
a.plot(xu, uu, color=C.blue, label="3 Gaussians + background")
a.plot(xu, bkg(eu, 10, tu[7:10]), color=C.muted, ls="--", label="background")
for v in pdg_u: a.axvline(v, color=C.orange, lw=1, ls=":")
a.set_xlabel("m (GeV)"); a.set_ylabel("events per 50 MeV"); a.set_title("Upsilon 1S, 2S, 3S", fontsize=11); a.legend(fontsize=8)
xz = (zv["e"][:-1] + zv["e"][1:]) / 2
b.errorbar(xz, zv["n"], np.sqrt(zv["n"]), fmt="o", ms=2.5, color=C.ink, label="data")
b.plot(xz, zg["u"], color=C.orange, label="Gaussian")
b.plot(xz, zv["u"], color=C.blue, label="Voigt")
b.axvline(PDG["Z"], color=C.orange, lw=1, ls=":")
b.set_xlabel("m (GeV)"); b.set_ylabel("events per GeV"); b.set_title("Z boson", fontsize=11); b.legend(fontsize=8)
fig.suptitle("Fitted masses sit below the PDG lines (dotted)", x=0.01, ha="left", fontweight="bold", fontsize=12)
plt.show()
```

The Voigt helps considerably. Its deviance still gives an approximate chi-square tail probability near $3\times10^{-8}$. Radiation can move reconstructed masses into a low-mass tail and measurement errors can depart from Gaussian. These are explanations to test. An asymmetric tail can also pull a fitted centre down. The larger fractional Z shift makes a single common scale correction doubtful.

**Quick check.** Does a large decrease in deviance make the Z model adequate?

::: details Answer
The decrease ranks the two models. To check adequacy, compare the remaining discrepancy with what that model predicts under repetition.
:::

## How significant is a bump, and where did you look?

How much does a peak improve the fit? Compare the best background-only fit with the best background-plus-peak fit to the same counts. Use $q=2(\ell_1-\ell_0)$, where $\ell_1$ and $\ell_0$ are their maximised log-likelihoods. For example, with negative log-likelihoods of 8 without the peak and 6 with it, $q=2(8-6)=4$.

Compute this gain for the known J/psi region, using the fitted two-Gaussian peak from above. The centre was fitted within the window.

```python
eb, nb_ = counts(2.6, 3.6, 0.02)
r0 = fit(lambda t, e: bkg(e, 3.1, t), [np.log(80 / .02), -1], eb, nb_)
q_jpsi = 2 * (r0.fun - j2["nll"])
print("J/psi: q = 2 (NLL_background_only - NLL_with_peak) = %.0f, sqrt(q) = %.0f" % (q_jpsi, np.sqrt(q_jpsi)))
```

The score is 18,313 and its square root is 135. This is a large likelihood gain. An exact tail probability would require calibration for that fit.

What does background alone produce at a **fixed** trial mass? An upward fluctuation can give a positive yield. A downward one tends to put the yield at zero, the boundary of the allowed range. Under regular large-sample conditions the fixed-position null distribution is $\tfrac12\chi^2_0+\tfrac12\chi^2_1$, where $\chi^2_0$ is a point mass at zero. The **local p-value** for $q>0$ is half the ordinary chi-square upper-tail probability. At $q=0$, every null score is at least as extreme and the p-value is one.

When you scan peaks of unknown position, position is undefined at zero yield, so the regular conditions for Wilks' theorem from [Chapter 5](05-goodness-of-fit-2.html) fail. The **look-elsewhere effect** is the extra chance for noise to produce a large score somewhere in the search. For example, if one scan gives scores $1,4,2$ at three locations, record 4 as its search score. Do the same in every null toy.

Set up the 40–75 GeV window and fit an exponential of a quadratic to the counts. `X` has one row per mass bin and stores the constant, linear and quadratic terms. `bg_fit` updates the background parameters using the likelihood slope and curvature (Newton updates).

```python
lo, hi, w = 40, 75, 0.5                                  # between the Upsilon and the Z: smooth and falling
e0, n0 = counts(lo, hi, w); x0 = (e0[:-1] + e0[1:]) / 2
X = np.column_stack([np.ones_like(x0), (x0 - 57.5) / 17.5, ((x0 - 57.5) / 17.5) ** 2])   # exp(quadratic) background

def bg_fit(n, beta=None, iters=10):
    """Poisson regression, log link, offset log(w), by Newton-Raphson."""
    if beta is None:
        beta = np.linalg.lstsq(X, np.log(n + 0.5) - np.log(w), rcond=None)[0]
    beta = beta.copy()
    for _ in range(iters):
        mu = w * np.exp(X @ beta)
        beta += np.linalg.solve(X.T @ (mu[:, None] * X), X.T @ (n - mu))
    return beta
```

The fitted background coefficients predict a mean count in each bin. Set up one Gaussian template per trial position. Then define `scan` to fit a nonnegative signal and refit the background at each position. It uses Fisher scoring, an iterative update based on the expected likelihood curvature. You can read `T` as a table with trial positions down the rows and bins across the columns.

```python
M0 = np.arange(44, 71.01, 0.5)                           # trial positions
T = np.array([gauss_bins(e0, mu, 0.012 * mu) for mu in M0])   # unit-yield Gaussian, resolution 1.2% of the mass

def scan(n, beta, iters=15):
    """q at every trial position: Fisher scoring on (N, background parameters) together, N >= 0, all positions at once."""
    P = len(M0); th = np.zeros((P, 4)); th[:, 1:] = beta
    for _ in range(iters):
        a = w * np.exp(th[:, 1:] @ X.T)                                    # background per bin, P x B
        mu = a + th[:, :1] * T
        D = np.concatenate([T[:, :, None], a[:, :, None] * X[None]], axis=2)   # d mu / d theta, P x B x 4
        g = np.einsum("pbi,pb->pi", D, n / mu - 1)
        I = np.einsum("pbi,pbj,pb->pij", D, D, 1 / mu)
        new = th + np.linalg.solve(I, g[:, :, None])[:, :, 0]
        bad = new[:, 0] < 0                                                # on the boundary: N = 0, refit only the background
        if bad.any():
            new[bad, 0] = 0
            new[bad, 1:] = th[bad, 1:] + np.linalg.solve(I[bad][:, 1:, 1:], g[bad][:, 1:, None])[:, :, 0]
        th = new
    a = w * np.exp(th[:, 1:] @ X.T); mu = a + th[:, :1] * T
    a0 = w * np.exp(X @ beta)
    return 2 * (n * np.log(mu / a0) - (mu - a0)).sum(1), th[:, 0]

```

The scan returns one $q$ and one yield per trial. Run it on the observed counts and compare the background optimiser against SciPy's general-purpose fit.

```python
beta0 = bg_fit(n0)
ref = optimize.minimize(lambda b_: np.sum(w * np.exp(X @ b_) - n0 * (X @ b_)), beta0 * 0.9, method="BFGS").x
print("background fit: Newton vs scipy differ by %.1e; deviance %.1f for %d dof" % (
    np.abs(beta0 - ref).max(), deviance(n0, w * np.exp(X @ beta0)), len(n0) - 3))
q0, N0 = scan(n0, beta0)
j = int(np.argmax(q0))
print("data: largest q = %.2f at M0 = %.1f GeV, fitted yield %.0f events" % (q0[j], M0[j], N0[j]))
```

The background deviance is 52.0 for 67 degrees of freedom. The fitted background coefficients agree to $3.3\times10^{-8}$. The observed scan picks the following candidate.

| Position | Yield | Largest $q$ |
|---:|---:|---:|
| 51.0 GeV | 21 events | 2.09 |

Before simulating many scans, compare the fast routine with the slower Nelder–Mead optimiser at the winning position of each validation toy.

```python
def exact_q(n, k):
    """Slow reference: Nelder-Mead on (N, background parameters) at one position."""
    b0_ = bg_fit(n)
    f = lambda t: np.sum(w * np.exp(X @ t[1:]) + abs(t[0]) * T[k] - n * np.log(w * np.exp(X @ t[1:]) + abs(t[0]) * T[k]))
    best = min((optimize.minimize(f, np.r_[N0_, b0_], method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-8, fatol=1e-10)) for N0_ in (1.0, 20.0)), key=lambda r: r.fun)
    return 2 * (np.sum(w * np.exp(X @ b0_) - n * np.log(w * np.exp(X @ b0_))) - best.fun)

rng = np.random.default_rng(66)
mu_null = w * np.exp(X @ beta0)
gaps = []
for _ in range(40):
    nn = rng.poisson(mu_null); qq, _ = scan(nn, bg_fit(nn, beta0)); k = int(np.argmax(qq))
    gaps.append((qq[k], exact_q(nn, k)))
gaps = np.array(gaps)
print("40 toys, at the best position: scan vs Nelder-Mead differ by at most %.3f (mean %.4f)" % (np.abs(gaps[:, 0] - gaps[:, 1]).max(), (gaps[:, 0] - gaps[:, 1]).mean()))
```

Across 40 validation toys the differences round to zero at three decimal places. This checks the implementation at those winning positions. A fixed number of iterations does not certify convergence. Before quoting a discovery, compare a longer run with these scores, check the background fit and independent optimiser for convergence, and repeat the comparison at zero signal and at interior solutions. Record failures and investigate them before trusting the simulated tail.

Now simulate background counts, refit the background and scan each toy. Save both the score at the fixed 57 GeV trial and the maximum anywhere. The two arrays answer different questions.

```python
n_toys = 3000
fixed = int(np.argmin(np.abs(M0 - 57)))
q_fixed, q_max = np.empty(n_toys), np.empty(n_toys)
for i in range(n_toys):
    nn = rng.poisson(mu_null); qq, _ = scan(nn, bg_fit(nn, beta0))
    q_fixed[i], q_max[i] = qq[fixed], qq.max()
print("fixed position: share of toys with q = 0: %.3f (theory 0.5)" % (q_fixed < 1e-6).mean())
for thr in (1.0, 2.71, 3.84, 6.63):
    print("q > %.2f: toys %.4f, 0.5*chi2_1 gives %.4f, chi2_1 gives %.4f" % (
        thr, (q_fixed > thr).mean(), 0.5 * stats.chi2.sf(thr, 1), stats.chi2.sf(thr, 1)))
```

The fixed score lands at zero in 0.511 of the toys, close to the predicted half. For positive thresholds the simulated tails are close to the half-chi-square column. The ordinary chi-square tail would double the local probability given by the mixture.

For the winner, use the **global p-value**, the null probability that the maximum score in the whole search reaches the observed maximum. With $B$ toys and $a$ maxima at least as large as the observation, use $(1+a)/(1+B)$. For toy maxima $2,3,5$ and an observed maximum of 4, the estimate is $(1+1)/(1+3)=1/2$. The plus one gives a finite minimum probability even when no toy reaches the threshold.

Use `q_max` for the global tail and the fixed-position mixture for the local tail at the winner. The **trials factor** is their ratio at the observed score.

```python
q_obs = q0.max()
p_local = 0.5 * stats.chi2.sf(q_obs, 1)
p_global = (1 + (q_max >= q_obs).sum()) / (1 + n_toys)
print("positions scanned: %d, but neighbours overlap (resolution about %.1f GeV at 57 GeV, spacing %.1f GeV)" % (len(M0), 0.012 * 57, 0.5))
print("share of toys whose best bump has q > 6.63 (a '2.6 sigma, 0.5%%' bump at a fixed place): %.3f" % (q_max > 6.63).mean())
print("data: q = %.2f, local p = %.3f, global p = %.3f (trials factor %.1f)" % (q_obs, p_local, p_global, p_global / p_local))
print("median of the best q in background-only toys: %.2f; 95th percentile %.2f" % (np.median(q_max), np.quantile(q_max, .95)))
```

| Observed bump | Result |
|---|---:|
| Local p-value | 0.074 |
| Global p-value | 0.913 |
| Trials factor | 12.3 |
| Median null maximum $q$ | 3.98 |
| 95th percentile of null maxima | 9.01 |

Background alone often produces a winner this strong somewhere. Neighbouring trial positions overlap, so the 55 trials behave differently from 55 independent tests. At $q=6.63$ about 0.5% of the fixed-position trials exceed the threshold, while 15.5% of whole toy searches do.

::: details Going deeper
For a tail fraction $p$ estimated from $B$ independent toys the standard error is roughly $\sqrt{p(1-p)/B}$. With 3,000 toys it is about 0.005 at $p=0.913$. At $p=0.02$ it is about 13% of the tail fraction itself. These errors describe simulation precision conditional on the assumed background.
:::

What happens when a peak is present? **Inject** a signal by adding simulated masses to the observed histogram. Rescan with the same settings and convert each p-value to the normal score with the same upper-tail probability. `stats.norm.isf` does that conversion.

```python
inj = rng.normal(61.3, 0.012 * 61.3, 45)
n_inj = n0 + np.histogram(inj, e0)[0]
qi, Ni = scan(n_inj, bg_fit(n_inj, beta0)); k = int(np.argmax(qi))
pl = 0.5 * stats.chi2.sf(qi[k], 1); pg = (1 + (q_max >= qi[k]).sum()) / (1 + n_toys)
print("injected 45 events at 61.3 GeV: best bump at %.1f GeV, yield %.0f, q = %.1f" % (M0[k], Ni[k], qi[k]))
print("local p = %.1e (%.1f sigma), global p = %.1e (%.1f sigma)" % (pl, stats.norm.isf(pl), pg, stats.norm.isf(pg)))
```

| Added signal | Recovered position | Fitted yield | Largest $q$ |
|---|---:|---:|---:|
| 45 events at 61.3 GeV | 61.5 GeV | 39 events | 10.6 |

| Tail | p-value | Normal score |
|---|---:|---:|
| Local | $5.6\times10^{-4}$ | $3.3\sigma$ |
| Global | $2.1\times10^{-2}$ | $2.0\sigma$ |

Plot the searches and the two reference tails together.

```python hide
fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.6))
a.plot(M0, np.sqrt(q0), color=C.blue, label="data, 40-75 GeV window")
a.plot(M0, np.sqrt(qi), color=C.orange, label="plus 45 injected events at 61.3 GeV")
a.set_xlabel("trial peak position M0 (GeV)"); a.set_ylabel("sqrt(q), local significance")
a.set_title("Scan over positions", fontsize=11); a.legend(fontsize=8, loc="upper left")
qs = np.linspace(0.1, 12, 120)
b.semilogy(qs, 0.5 * stats.chi2.sf(qs, 1), color=C.muted, ls="--", label="fixed position, theory")
b.semilogy(qs, [(q_fixed >= x).mean() + 1e-9 for x in qs], color=C.blue, label="fixed position, toys")
b.semilogy(qs, [(q_max >= x).mean() + 1e-9 for x in qs], color=C.orange, label="best of all positions, toys")
b.set_ylim(5e-4, 1.5); b.set_xlabel("q"); b.set_ylabel("fraction of toys with q at least this large")
b.set_title("Looking everywhere costs", fontsize=11); b.legend(fontsize=8)
plt.show()
```

At a given $q$, compare the simulated fixed-position and maximum tails in the right panel. Discovery claims need a stringent threshold, commonly quoted as five sigma in particle physics, and an explicit account of searches over positions, windows and selections. This injection tests the method. The null calibration is conditional on the fitted background and the scan's assumed Gaussian signal with resolution 1.2% of the trial mass. Freeing the width would also need to be reflected in each toy search.

**Quick check.** A colleague saves just the fixed-position score from each toy but reports the biggest bump in the data. What should they save?

::: details Answer
Save the maximum from every toy after repeating the same search. Use that reference for the winning bump.
:::

How sensitive is a planned count experiment? The **Asimov significance** approximates the median discovery significance by evaluating the likelihood ratio on the expected counts instead of one random sample. For known background mean $b>0$ and expected signal count $s$, set the representative count to $s+b$. For $s=10$ and $b=100$, the count is 110, compared against a background expectation of 100.

$$Z=\sqrt{2[(s+b)\log(1+s/b)-s]}.$$

This is the square root of the one-bin likelihood gain evaluated at the expected count. For the example it is $\sqrt{2[110\log(1.1)-10]}$. When $s\ll b$ it approaches $s/\sqrt b$. Estimating the background adds uncertainty and this calculation does not include a search over positions.

| If you need to | Use |
|---|---|
| Verify a mass column | Reconstruct from the four-momenta and inspect differences by mass |
| Locate a poor fit | Plot pulls and compare deviance with refitted toys |
| Judge the winning bump | Calibrate the maximum over the full search |

Check the inputs, fit counts with bin-integrated expectations and separate goodness of fit from mass accuracy. Match the null simulation to the decision rule.

## Exercises

**6.1** Write `invariant_mass` for the pair. Return one mass per pair when the energy and momentum inputs are arrays. Start by adding like components.

```python exercise=6.1
def invariant_mass(e1, px1, py1, pz1, e2, px2, py2, pz2):
    """Invariant mass in GeV of two particles from their energies and momenta (c = 1). Must work on arrays."""
    raise NotImplementedError
```

```python check=6.1
import numpy as np
z = 91.1876 / 2
assert abs(invariant_mass(z, z, 0, 0, z, -z, 0, 0) - 91.1876) < 1e-6, "two massless back-to-back particles of energy M/2 have mass M"
a = np.array([1.0, 2.0]); zero = np.zeros(2)
r = invariant_mass(a, a, zero, zero, a, a, zero, zero)
assert np.allclose(r, 0, atol=1e-6), "two parallel massless particles have zero invariant mass"
assert np.shape(r) == (2,), "should return an array"
print("6.1 correct")
```

```python solution=6.1
def invariant_mass(e1, px1, py1, pz1, e2, px2, py2, pz2):
    m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    return np.sqrt(np.maximum(m2, 0))
```

**6.2** Write `poisson_deviance(n, mu)` for arrays of observed counts and positive expected counts. Handle an empty bin before taking its logarithm.

```python exercise=6.2
def poisson_deviance(n, mu):
    """2 * sum( n ln(n/mu) - (n - mu) ) over bins, with the term for n = 0 equal to 2 mu."""
    raise NotImplementedError
```

```python check=6.2
import numpy as np
n = np.array([0, 3, 10]); mu = np.array([1.0, 2.0, 12.0])
ref = 2 * (1.0) + 2 * (3 * np.log(3 / 2) - 1) + 2 * (10 * np.log(10 / 12) + 2)
assert abs(poisson_deviance(n, mu) - ref) < 1e-9, "check the n = 0 bin: it contributes 2*mu, not nan"
assert abs(poisson_deviance(mu, mu)) < 1e-12, "a perfect fit has zero deviance"
assert np.isfinite(poisson_deviance(np.zeros(5), np.ones(5)))
print("6.2 correct")
```

```python solution=6.2
def poisson_deviance(n, mu):
    n = np.asarray(n, float); mu = np.asarray(mu, float)
    safe = np.where(n > 0, n, 1)
    return 2 * np.sum(np.where(n > 0, n * np.log(safe / mu), 0) - (n - mu))
```

**6.3** Write `local_p(q)` using the one-sided fixed-mass reference. Handle the point mass at zero separately. For positive $q$, `stats.chi2.sf(q, 1)` gives the upper tail before halving.

```python exercise=6.3
def local_p(q):
    """One-sided local p-value of q under 0.5*chi2_0 + 0.5*chi2_1."""
    raise NotImplementedError
```

```python check=6.3
from scipy import stats
assert local_p(0.0) == 1.0, "q = 0 means no excess at all: p = 1"
assert abs(local_p(2.7055) - 0.05) < 1e-3, "q = 2.7055 is the 5% point of the half-chi2 mixture"
assert abs(local_p(25.0) - 0.5 * stats.chi2.sf(25.0, 1)) < 1e-12
print("6.3 correct")
```

```python solution=6.3
def local_p(q):
    from scipy import stats
    return 1.0 if q <= 0 else 0.5 * stats.chi2.sf(q, 1)
```

**6.4** Write `global_p(q_obs, q_toys)`. Each entry in `q_toys` is the maximum of a whole scan. Include ties and use the plus-one estimate.

```python exercise=6.4
def global_p(q_obs, q_toys):
    """Global p-value: (1 + number of toys with q >= q_obs) / (1 + number of toys)."""
    raise NotImplementedError
```

```python check=6.4
import numpy as np
toys = np.arange(100.0)
assert abs(global_p(49.5, toys) - 51 / 101) < 1e-12, "50 toys are at least as extreme (50..99), plus one"
assert abs(global_p(1000, toys) - 1 / 101) < 1e-12, "never exactly zero"
assert abs(global_p(-1, toys) - 1.0) < 1e-12
print("6.4 correct")
```

```python solution=6.4
def global_p(q_obs, q_toys):
    q_toys = np.asarray(q_toys)
    return (1 + np.sum(q_toys >= q_obs)) / (1 + len(q_toys))
```

**6.5** Write `asimov_z(s, b)` for a known background mean. Check that the result increases with the expected signal at fixed background.

```python exercise=6.5
def asimov_z(s, b):
    """Median discovery significance for s signal and b background events."""
    raise NotImplementedError
```

```python check=6.5
import numpy as np
assert abs(asimov_z(10, 100) - np.sqrt(2 * (110 * np.log(1.1) - 10))) < 1e-9
assert abs(asimov_z(1, 1e6) - 1e-3) < 1e-6, "for s << b this is s / sqrt(b)"
assert asimov_z(50, 100) > asimov_z(10, 100)
print("6.5 correct")
```

```python solution=6.5
def asimov_z(s, b):
    return np.sqrt(2 * ((s + b) * np.log(1 + s / b) - s))
```

## What a company would ask

- **“Should we investigate the spike in failed logins?”** Report the fit of the baseline, the strongest excess and its global p-value. List the time windows and user groups covered by the scan and define the alarm threshold on that scale.
- **“How many weekly alerts should we expect on a quiet system?”** Replay the full rule on background-only simulations, estimate the frequency of false flags and show the sensitivity to an excess of the size the team cares about.
- **“Can you fit a seasonal baseline plus a bump to daily sales?”** State the observation unit, model the counts, show where the pulls reveal structure and give uncertainties from the fit.

## Interview

**When would you simulate the deviance reference?**

::: details Answer
Small expected counts and nonregular fits can make chi-square unreliable. Simulate from the fitted count model, repeat the fit and compare the observed deviance with the refitted values.
:::

**You searched 55 positions and the best local p-value is about 0.07. What do you report?**

::: details Answer
Report the global p-value from the same search under background alone. Here it is 0.913. The local value describes the tail for that position treated as fixed.
:::

**The fitted J/psi mass is several MeV below the tabulated value. What would you check?**

::: details Answer
Check whether the offset survives binning, window and shape changes. Then study the momentum scale and model biases using known resonances. The reported statistical error concerns repeated samples under the fit.
:::

## Take it further

Free the resolution in the look-elsewhere scan so each trial varies both the position and width. Repeat the expanded search in every toy and compare the global p-value for the injection. Try the search between 0.3 and 2 GeV and decide how known low-mass resonances should enter the null.

- Glen Cowan, Kyle Cranmer, Eilam Gross, Ofer Vitells, “Asymptotic formulae for likelihood-based tests of new physics”, Eur. Phys. J. C 71 (2011) 1554.
- Eilam Gross and Ofer Vitells, “Trial factors for the look elsewhere effect in high energy physics”, Eur. Phys. J. C 70 (2010) 525.
- Particle Data Group, Review of Particle Physics, pdg.lbl.gov (masses used here).
