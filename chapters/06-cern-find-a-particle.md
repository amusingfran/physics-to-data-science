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

A colleague at a payments company sends a plot of transactions per minute with a small bump at 3 a.m. and asks: "Is that a fraud ring, or noise?" It is the particle physicist's problem: a smooth background you do not fully know, a possible excess on top, and a cost if you are wrong either way. You must also say how many places you looked.

This chapter uses the cleanest data for it: 100,000 CMS collisions with two muons. The signals are known particles, so you can check yourself. You will recompute a mass, fit peaks with a Poisson likelihood, test the fits, compare with tabulated masses, and compute the significance of a bump you did not know where to find.

## The data

Each row is one collision with two muons: energy, momentum components, transverse momentum, pseudorapidity, azimuth and charge for each muon, plus the pair's invariant mass `m`. The data are CMS open data from 2011, in the copy kept by the CMS education team. Muon 1 is always a "global" muon (type G); muon 2 is global or tracker-only (T). The columns carry no uncertainties, so everything in this chapter is Poisson counting.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
d = load("cern_dimuon")
print(d.shape)
print(d.type2.value_counts().to_dict(), "| q1*q2 values:", (d.q1 * d.q2).unique(), "| missing:", int(d.isna().sum().sum()))
print(d[["e1", "pt1", "eta1", "e2", "pt2", "m"]].describe().round(2).loc[["min", "50%", "max"]])
```

The file is clean: no missing values, and every pair has opposite charges. The mass spans 0.30 to 299 GeV, a factor of 1000. Energies reach 8.7 TeV for a single muon.

## Mass from energy and momentum

For two particles, $m^2 = (E_1+E_2)^2 - |\vec p_1 + \vec p_2|^2$ in units where $c = 1$. You know this from atomic physics as the invariant of a four-vector. Recompute it and compare with the column.

```python
def invariant_mass(e1, px1, py1, pz1, e2, px2, py2, pz2):
    """Invariant mass in GeV of a pair, in natural units (c = 1)."""
    m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    return np.sqrt(np.maximum(m2, 0))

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

The recomputed mass agrees with the given one to 8e-5 GeV in the median, and to 0.013 GeV for 99.9% of events. The worst event is off by 0.83 GeV. The disagreement is a rounding effect that depends on the mass: the relative difference is 2.6e-3 below 1 GeV and 1e-6 above 30 GeV. At low mass, $m^2$ is a small difference of large squares, so four-decimal inputs lose digits. Only one event above 20 GeV differs by more than 0.1%. The energies are consistent with the muon mass: $\sqrt{E^2-p^2}$ has a median of 0.1057 GeV. I did not trace the single 0.83 GeV event further; it is a high-energy muon paired with a low-mass partner, where the cancellation is worst.

::: note Physics bridge
This is a propagation-of-error problem you know from spectroscopy: a small quantity computed as a difference of large ones. The fix is not statistics, it is knowing which rows to distrust. Use the given `m` and keep the recomputation as a check.
:::

Now the whole spectrum. A log-log plot with bins of constant relative width is the natural view when the range is three decades.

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

The continuum falls by four orders of magnitude, and on it sit the rho/omega region near 0.8 GeV, the phi at 1.02, the J/psi at 3.1, the psi(2S) at 3.7, the Upsilon family near 9.5 and the Z at 91. The shelf between 2 and 8 GeV and the turn-on below it most likely come from the muon selection and trigger thresholds rather than from physics. I did not verify that. It is a reminder that "background" includes your detector.

## A peak on a falling background

In a narrow window the background is smooth, and a smooth function is well described by $\exp(b_0 + b_1 (m - c))$. The signal is a peak whose width is the detector resolution, not the natural width of the J/psi (93 keV, far below anything the detector sees). So the model for the expected count in bin $i$ is $\mu_i = N\,\mathrm{P}_i(m_0,\sigma) + B_i$, where $\mathrm{P}_i$ is the Gaussian probability inside the bin.

You fit it with the binned Poisson likelihood, $-\ln L = \sum_i (\mu_i - n_i \ln \mu_i)$. Do not use least squares with $\sqrt{n}$ errors: it is biased when counts are low, and it gives zero weight to empty bins. Errors come from the curvature of $-\ln L$ at the minimum, as in chapter 3 but with Poisson instead of Gaussian noise. The block below defines everything once. It is long, but each function is a few lines.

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

Two fits of the same window (2.6 to 3.6 GeV, 20 MeV bins). A single Gaussian gives a mass of 3.0927 GeV, a yield of 6650 events and a deviance of 156.1 for 45 degrees of freedom. A core plus a wider Gaussian with the same mean gives the same mass (3.0927 GeV) and a deviance of 51.9 for 43. The core has $\sigma$ = 23.8 MeV and carries 60% of the peak; the second Gaussian has $\sigma$ = 48.4 MeV. The yield rises to 6824 because the wide component captures events the single Gaussian called background.

## Pulls, deviance and a null you can trust

The pull of a bin is $(n_i - \mu_i)/\sqrt{\mu_i}$. If the model is right, pulls are roughly standard normal and show no pattern. The deviance, $D = 2\sum_i [n_i \ln(n_i/\mu_i) - (n_i-\mu_i)]$, is the likelihood ratio against the saturated model that has one free parameter per bin. For large counts it follows $\chi^2$ with (bins minus fitted parameters) degrees of freedom. For small counts that is only approximate, so check it.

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

The pulls of the single Gaussian have the shape of a failed fit: the top of the peak is under-predicted, the shoulders alternate in sign, and the largest pull is 4.8. The two-Gaussian pulls stay within 2.4. This says the resolution function has tails, because the momentum error varies from event to event.

To trust the deviance as a statistic, simulate. Each toy is drawn from the fitted model, **refitted**, and its deviance recorded. For the single Gaussian the toys give a mean of 44.5 (dof 45) and a standard deviation of 9.6 (the $\chi^2$ value is 9.5); no toy comes close to 156. For two Gaussians the toys give a mean of 42.7 (dof 43), a standard deviation of 8.9, and 14.5% of toys lie above the data's 51.9. So the two-Gaussian fit is acceptable (p = 0.145 by toys, 0.165 by $\chi^2$), and the $\chi^2$ approximation is fine here because the bins near the peak hold hundreds of counts. With 200 toys the toy p-value has an uncertainty of about 0.025.

## Is the mass right?

The fit gives a statistical error of well under a MeV. The PDG value is outside it by many times that. Before blaming the detector, check that the result does not depend on the choices you made: window, bin width, background shape.

```python
rows = []
for lo, hi, w, deg in [(2.6, 3.6, .02, 1), (2.7, 3.5, .02, 1), (2.8, 3.4, .02, 1), (2.6, 3.6, .01, 1), (2.6, 3.6, .04, 1), (2.6, 3.6, .02, 2), (2.7, 3.5, .02, 2)]:
    r = run("2G", lo, hi, w, deg, c=3.1)
    rows.append(dict(window=f"{lo}-{hi}", bin_MeV=round(w * 1e3), bkg_degree=deg, mass_GeV=round(r["mu"], 4), err_MeV=round(1e3 * r["mu_err"], 2),
                     shift_MeV=round(1e3 * (r["mu"] - PDG["J/psi"]), 1), dev_over_dof=f'{r["dev"]:.0f}/{r["dof"]}'))
print(pd.DataFrame(rows).to_string(index=False))
```

The mass moves by at most 0.3 MeV across seven variants, from 3.0927 to 3.0930 GeV, and the shift from the PDG value stays between -3.9 and -4.2 MeV. The statistical error is 0.4 to 0.5 MeV, so the fitted mass is about ten standard errors below 3.0969 GeV, and no analysis choice moves it. That is a calibration offset (momentum scale and alignment of the 2011 data as released), not a measurement of the J/psi mass. A real analysis would calibrate on this very peak.

Two cautions from the table. The 40 MeV-bin fit has a deviance of 34 for 18 degrees of freedom (p about 0.01), the 10 MeV fit 110 for 93: the goodness-of-fit verdict depends on the binning, so choose it before you look. And my first version of the 40 MeV fit started from a generic guess and landed in a local minimum with a deviance of 104. The mass was the same, the deviance was not. Start the harder model from the solution of the simpler one, as `run` now does, and compare deviances before trusting a fit.

## The Upsilon family and the Z

The same machinery works at 9.5 GeV and 91 GeV. At the Upsilon there are three states close together, so the model has three Gaussians. Their widths scale with the mass (the resolution is a fixed fraction of it), and each has its own mass and yield. The background needs a quadratic in the exponent because the continuum there is not a straight line on a log scale.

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

zg = run("1G", 70, 115, 1.0, c=90); zv = run("V", 70, 115, 1.0, c=90)
for r, name in ((zg, "Gaussian"), (zv, "Voigt (natural width 2.495 GeV)")):
    print("Z, %s: mass %.3f +- %.3f GeV, shift %+.2f GeV (%+.2f%%), deviance %.0f for %d dof" % (
        name, r["mu"], r["mu_err"], r["mu"] - PDG["Z"], 100 * (r["mu"] / PDG["Z"] - 1), r["dev"], r["dof"]))
print("Z Gaussian resolution in the Voigt fit: %.2f GeV" % np.exp(zv["t"][2]))
```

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

The Upsilon fit gives 1S, 2S and 3S masses of 9.4434 +- 0.0032, 10.0097 +- 0.0096 and 10.3334 +- 0.0127 GeV, with yields of 2095, 656 and 497 events and a 1S resolution of 88 MeV. The deviance is 64.4 for 50 degrees of freedom (p = 0.083), acceptable. The shifts from PDG are -16.9, -13.6 and -21.8 MeV, or -0.18%, -0.14% and -0.21%, similar to the -0.13% of the J/psi.

The Z is different. A Gaussian puts it at 90.752 +- 0.042 GeV (deviance 324 for 40 dof). The Z has a natural width of 2.495 GeV, comparable to the resolution, so the line shape is a Breit-Wigner convolved with a Gaussian, a Voigt profile. With the width fixed at the PDG value, the deviance drops to 109 for 40, the mass is 90.760 +- 0.039 GeV, and the Gaussian resolution is 1.33 GeV. That is a large improvement and still a rejection: p is about 3e-8. Something is left, probably radiative tails to low mass and non-Gaussian resolution. The mass shift is -0.43 GeV, or -0.47%: larger in relative terms than at the J/psi and Upsilon, so it is not one fractional scale factor. The mean of a distribution with a low-mass tail also sits below the peak, which would push in the same direction. I did not test that.

::: note When the first model fails
Three different fixes appeared: add a Gaussian (J/psi, resolution tails), tie widths to the mass (Upsilon), use the physics line shape (Z). Choose the fix from the residuals and from what you know, not by adding components until the p-value looks good.
:::

## How significant is a bump, and where did you look?

For a known particle the question is easy. You expect a peak at 3.097 GeV, you see one, and the likelihood ratio between "background only" and "background plus peak" is enormous.

```python
eb, nb_ = counts(2.6, 3.6, 0.02)
r0 = fit(lambda t, e: bkg(e, 3.1, t), [np.log(80 / .02), -1], eb, nb_)
q_jpsi = 2 * (r0.fun - j2["nll"])
print("J/psi: q = 2 (NLL_background_only - NLL_with_peak) = %.0f, sqrt(q) = %.0f" % (q_jpsi, np.sqrt(q_jpsi)))
```

At this size the null distribution does not matter. It matters when the bump is small and you did not know where to look. Two things break the textbook result $q \sim \chi^2_1$. The yield $N \ge 0$ sits on the boundary of its range under the null, so $q = 0$ half the time and the other half follows $\chi^2_1$: a mixture $\tfrac12\chi^2_0 + \tfrac12\chi^2_1$. And if the position $M_0$ is also free, it has no meaning under the null (a peak of zero height is nowhere in particular), so Wilks' theorem does not apply at all. Both can be tested by simulation on a window where there is no particle.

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

beta0 = bg_fit(n0)
ref = optimize.minimize(lambda b_: np.sum(w * np.exp(X @ b_) - n0 * (X @ b_)), beta0 * 0.9, method="BFGS").x
print("background fit: Newton vs scipy differ by %.1e; deviance %.1f for %d dof" % (
    np.abs(beta0 - ref).max(), deviance(n0, w * np.exp(X @ beta0)), len(n0) - 3))
q0, N0 = scan(n0, beta0)
j = int(np.argmax(q0))
print("data: largest q = %.2f at M0 = %.1f GeV, fitted yield %.0f events" % (q0[j], M0[j], N0[j]))
```

The scan refits the background together with the signal at every position, all positions at once. Check it against a slow, general-purpose optimiser on toy data.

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

Now the toys. Each one is a data set drawn from the background-only fit, refitted and scanned. We record the statistic at one fixed position (the 57 GeV bin) and the largest value over all positions.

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

The J/psi has $q$ = 18313, so $\sqrt q$ = 135. The J/psi is a known particle, and the result does not need a calibrated null.

On the window with no particle, the background fit is good (deviance 52.0 for 67 dof, and my Newton routine agrees with scipy to 3e-8). The scan of 55 trial positions on the real data finds a best bump of $q$ = 2.09 at 51.0 GeV with a fitted yield of 21 events. The vectorised scan matches a slow Nelder-Mead fit to three decimals on 40 toys, which is the reason to trust it for 3000.

The fixed-position numbers agree with the half-and-half mixture, not with $\chi^2_1$: the naive p-values would be twice too large (conservative) at a position chosen in advance. Now the largest value over all positions, which is what you quote if you scan and report the best bump.

```python
q_obs = q0.max()
p_local = 0.5 * stats.chi2.sf(q_obs, 1)
p_global = (1 + (q_max >= q_obs).sum()) / (1 + n_toys)
print("positions scanned: %d, but neighbours overlap (resolution about %.1f GeV at 57 GeV, spacing %.1f GeV)" % (len(M0), 0.012 * 57, 0.5))
print("share of toys whose best bump has q > 6.63 (a '2.6 sigma, 0.5%%' bump at a fixed place): %.3f" % (q_max > 6.63).mean())
print("data: q = %.2f, local p = %.3f, global p = %.3f (trials factor %.1f)" % (q_obs, p_local, p_global, p_global / p_local))
print("median of the best q in background-only toys: %.2f; 95th percentile %.2f" % (np.median(q_max), np.quantile(q_max, .95)))
```

The numbers: for the data, local p = 0.074 but global p = 0.913, a trials factor of 12.3. In background-only toys the best bump has a median $q$ of 3.98 and a 95th percentile of 9.01, and 15.5% of toys have a best bump with $q > 6.63$, which at a fixed position would happen 0.5% of the time. With 3000 toys, a global p of 0.913 has an uncertainty of about 0.005, and a global p near 0.02 about 13% of itself.

The same machinery on a real excess. Take the same window and add 45 events of a fictitious particle at 61.3 GeV with the detector resolution. Then ask what the scan says.

```python
inj = rng.normal(61.3, 0.012 * 61.3, 45)
n_inj = n0 + np.histogram(inj, e0)[0]
qi, Ni = scan(n_inj, bg_fit(n_inj, beta0)); k = int(np.argmax(qi))
pl = 0.5 * stats.chi2.sf(qi[k], 1); pg = (1 + (q_max >= qi[k]).sum()) / (1 + n_toys)
print("injected 45 events at 61.3 GeV: best bump at %.1f GeV, yield %.0f, q = %.1f" % (M0[k], Ni[k], qi[k]))
print("local p = %.1e (%.1f sigma), global p = %.1e (%.1f sigma)" % (pl, stats.norm.isf(pl), pg, stats.norm.isf(pg)))
```
The scan finds the injected particle at 61.5 GeV with a yield of 39 events (45 were added), $q$ = 10.6. The local p-value is 5.6e-4 (3.3 sigma). The global p-value is 2.1e-2 (2.0 sigma). The look-elsewhere effect took more than a sigma away. That is why particle physics asks for 5 sigma local, and why you should state how many positions, windows and cuts you tried before you found a bump, whether in a collider or in a fraud monitor.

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

::: note Limits
The scan uses a fixed resolution of 1.2% of the mass and a fixed Gaussian shape; a free width would add another dimension to the look-elsewhere effect. The toys assume the fitted background is the truth. The injected signal is a test of the method, not a discovery.
:::

## Exercises

Five short exercises on the building blocks. Each is tested against hand-computed values.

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

The one-sided local p-value for a peak yield that cannot be negative. Under the null, $q$ is zero half the time and $\chi^2_1$ otherwise, so $p = \tfrac12 \mathrm{sf}_{\chi^2_1}(q)$ for $q > 0$ and $p = 1$ for $q = 0$.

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

You scanned many positions in simulated background-only data and kept the best $q$ of each toy. The global p-value is the share of toys at least as extreme as the data. Use the "plus one" rule so it is never zero.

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

A quick estimate before any fit: with $s$ expected signal and $b$ background events in a window, the median significance is $Z = \sqrt{2\left[(s+b)\ln(1+s/b) - s\right]}$ (Cowan et al., the Asimov formula). For $s \ll b$ it tends to $s/\sqrt{b}$.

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

- **"Is this spike in failed logins an attack?"** A good answer states the background model and its goodness of fit, the local p-value, the number of time windows and user groups examined, and the global p-value from toys. It says what the alert threshold is in global terms, not local.
- **"Our monitoring flags a dozen anomalies a week. Which are real?"** Deliver the expected number of false alarms per week for the threshold chosen, from background-only simulation, so the team can compare it with what they see. Report the expected significance of a signal of the size they care about (the Asimov formula) before collecting data.
- **"Can you fit a seasonal curve plus a bump to our daily sales?"** Fit with a count likelihood, show pulls, say when the first model fails and what fixed it, and give the parameter errors from the likelihood, not from a plot.

## Interview

**Why is the deviance not simply chi-square with n minus p degrees of freedom?**

::: details Answer
It is only asymptotically. The approximation needs large expected counts in every bin. With low counts the deviance is discrete and skewed, so you simulate from the fitted model, refit each toy, and read the p-value from the toys. In this chapter the J/psi window has hundreds of events per bin near the peak and the toys agreed with $\chi^2$ (mean 42.7 against 43 degrees of freedom).
:::

**You scanned 55 positions and the best has a local p of 0.07. What do you report?**

::: details Answer
The global p-value: the probability that background alone gives a best bump at least that large anywhere in the scan. Here the data gave a global p of 0.913, because the best bump of the toys has a median $q$ of 3.98, more than the data's 2.09. Quote the local value only if you say how many places you looked.
:::

**The fitted J/psi mass is 4 MeV below the tabulated value with a 0.4 MeV error. Is the J/psi lighter in this data?**

::: details Answer
No. The shift is stable across window, binning and background choices, so it is not a fit artefact, and the same sign appears at the Upsilon and Z. The statistical error does not include a systematic uncertainty on the momentum scale. The offset is a calibration effect, and a measurement would calibrate on known resonances first.
:::

## Take it further

Free the resolution in the look-elsewhere scan, so that each trial has a position and a width, and see how the global p-value of the injected signal changes. Then repeat the scan on the 0.3 to 2 GeV region where the rho, omega and phi lie, and ask what the null even means there.

- Glen Cowan, Kyle Cranmer, Eilam Gross, Ofer Vitells, "Asymptotic formulae for likelihood-based tests of new physics", Eur. Phys. J. C 71 (2011) 1554.
- Eilam Gross and Ofer Vitells, "Trial factors for the look elsewhere effect in high energy physics", Eur. Phys. J. C 70 (2010) 525.
- Particle Data Group, Review of Particle Physics, pdg.lbl.gov (masses used here).
