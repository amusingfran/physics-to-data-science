---
id: "15"
title: Measure a reservoir from space
part: satellite
weeks: "15-16"
hours: 40
data: [reservoir, reservoir_scenes]
summary: Turn Sentinel-2 images into a water mask and a water area per date, say how wrong each area is by computing the error instead of asserting it, and state clearly why area is not yet volume.
---


## The problem

A water utility in Nuevo León needs to know how far Cerro Prieto shrank during the drought and how quickly it recovered. A buyer of **parametric insurance**, which pays when an observable index meets a contract trigger, wants a rule both sides can reproduce. Imagine a contract that pays a fixed sum when the area of visible water falls below an agreed threshold. You can check that condition without knowing how deep the water is. You still need depth information to estimate the fraction of storage remaining.

You have free Sentinel-2 images back to 2017, with a revisit roughly every five days. The operator's gauge readings are unavailable to you.

By the end you can build a water mask from clear pixels, compare automatic and fixed thresholds, test a fitted pixel distribution, and report area sensitivity and the extra information needed for storage. Review [array indexing and masks](01-python-for-julia-users.html) and [refitted fit tests](05-goodness-of-fit-2.html).

## The data

A **scene** is a snapshot of the study box. The reflectance cube has axes for date, band, row and column. A **band** records a wavelength range. **Surface reflectance** measures the fraction of incident light reflected in that range after atmospheric correction. Sentinel-2 has 13 bands. The cube keeps these five.

| Band | Region | Approximate wavelength (nm) |
|---|---|---:|
| B02 | Blue | 490 |
| B03 | Green | 560 |
| B04 | Red | 665 |
| B08 | Near infrared (NIR) | 842 |
| B11 | Shortwave infrared | 1610 |

Load the named arrays from the archive. The **scene classification layer** (SCL) supplies the provider's per-pixel labels, such as cloud or water. The metadata has one row per date. Its **processing baseline** identifies the version of the processing rules.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
z = np.load(path("reservoir"))
refl, scl = z["reflectance"], z["scl"]
bands, dates = [str(b) for b in z["bands"]], pd.to_datetime(z["dates"])
NODATA, PIX_KM2 = -32768, (float(z["pixel_m"]) / 1000) ** 2
print("reflectance (date, band, y, x):", refl.shape, refl.dtype, "| bands", bands)
print("pixel", int(z["pixel_m"]), "m =", PIX_KM2 * 1e6, "m2 | box", (z["bounds"][2] - z["bounds"][0]) / 1e3, "x",
      (z["bounds"][3] - z["bounds"][1]) / 1e3, "km |", z["crs"])
print("nodata pixels:", int((refl == NODATA).sum()), "| negative reflectances:", int(((refl < 0) & (refl != NODATA)).sum()))
scenes = load("reservoir_scenes")
print(scenes.drop(columns=["item_id", "boa_offset_applied", "offset_removed_here"]).round({"cloud_cover": 2, "clear_fraction": 3, "scl_water_km2": 2, "ndwi_water_km2": 2}).to_string(index=False))
```

The square pixels have side 20 m and area $20^2=400$ m². The reflectance is stored as signed integers and scales by $10^{-4}$. The special no-data code represents an absent measurement and must be removed before scaling. Compare the reported cloud percentage for the original scene with the clear fraction inside the crop.

## Bands, true colour and NDWI

What makes a pixel look like water? Liquid water absorbs strongly in the near infrared, so open water often reflects more green than near infrared. Vegetation and soil often do the reverse. Shallow water, mud and haze complicate the comparison.

For green reflectance $0.10$ and NIR reflectance $0.05$, subtract and divide by the sum. The **normalised difference water index** (NDWI, McFeeters, 1996) in this example is $(0.10-0.05)/(0.10+0.05)=1/3$.

$$
\mathrm{NDWI}=\frac{\rho_{\mathrm{green}}-\rho_{\mathrm{NIR}}}{\rho_{\mathrm{green}}+\rho_{\mathrm{NIR}}}.
$$

The $\rho$ values are scaled reflectances in bands B03 and B08. A common brightness multiplier cancels. Additive offsets can shift the result. If the sum is zero, the ratio is undefined. Exercise 15.1 handles that case before dividing.

Convert missing codes to `np.nan`, the floating-point marker for an undefined value, and stack NDWI grids along the date axis. `np.isin` identifies excluded scene classes including cloud, shadow, saturation, snow and missing data. The valid mask requires both a clear label and a finite index. The **water mask** is a Boolean grid marking valid pixels above the cut.

```python
band = lambda i, b: np.where(refl[i, bands.index(b)] == NODATA, np.nan, refl[i, bands.index(b)] / 1e4).astype("float32")
# SCL classes: 0 no data, 1 saturated, 3 cloud shadow, 8-9 cloud, 10 cirrus, 11 snow are "not clear"
clear = ~np.isin(scl, [0, 1, 3, 8, 9, 10, 11])
ND = np.stack([(band(i, "B03") - band(i, "B08")) / (band(i, "B03") + band(i, "B08")) for i in range(len(dates))])
valid = clear & np.isfinite(ND)
area_ndwi = (valid & (ND > 0)).sum((1, 2)) * PIX_KM2
print("max abs difference with the table:", np.abs(area_ndwi - scenes.ndwi_water_km2).max().round(6), "km2")
print("pixels with a valid reflectance but not clear:", int((np.isfinite(ND) & ~clear).sum()))
```

Summing axes 1 and 2 leaves a pixel count for each date. The converted areas match the metadata. There are 43,024 pixels whose index is finite but whose labels exclude them.

**Quick check.** A cloud has positive NDWI. How should you count it?

::: details Answer
Keep it unknown. Its index cannot establish how much water lies below the cloud.
:::

Display B04, B03 and B02 in the red, green and blue channels. The display brightening leaves the analysis arrays unchanged.

```python hide
def true_colour(i, gain=3.2):
    rgb = np.stack([band(i, "B04"), band(i, "B03"), band(i, "B02")], -1)
    return np.clip(np.nan_to_num(rgb) * gain, 0, 1) ** (1 / 1.5)

show = {"before (2018-01-20)": 0, "drought (2022-07-18)": 6, "after (2024-10-10)": 11}
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.3), constrained_layout=True)
ext = [0, 14, 0, 10]
for ax, (lab, i) in zip(axs, show.items()):
    ax.imshow(true_colour(i), extent=ext); ax.set_title(lab, fontsize=10); ax.grid(False)
    ax.set_xlabel("east (km)")
axs[0].set_ylabel("north (km)")
fig.suptitle("The same 14 x 10 km box: full, nearly empty, full again", x=0.01, ha="left", fontweight="bold")
plt.show()
```

Compare the same box across dates. In July 2022, pale exposed ground takes the place of much of the lake. The remaining small patches warrant a closer look.

Use the provider's labels to group clear pixels by surface and plot their mean reflectance and NDWI distributions.

```python hide
cls = {"water (SCL 6)": 6, "vegetation (SCL 4)": 4, "bare soil (SCL 5)": 5}
wl = [490, 560, 665, 842, 1610]
fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
for (lab, k), col in zip(cls.items(), [C.blue, C.green, C.orange]):
    m = (scl[0] == k) & valid[0]
    a.plot(wl, [np.nanmean(band(0, bb)[m]) for bb in bands], "o-", color=col, label=lab)
    b.hist(ND[0][m], bins=np.linspace(-1, 1, 81), color=col, alpha=.75, label=lab)
a.set_xlabel("wavelength (nm)"); a.set_ylabel("mean surface reflectance"); a.set_title("Water goes dark in the near infrared")
a.legend()
b.set_yscale("log"); b.axvline(0, color=C.ink, lw=1); b.set_xlabel("NDWI = (green - NIR) / (green + NIR)")
b.set_ylabel("pixels per bin"); b.set_title("NDWI by SCL class, 2018-01-20")
plt.show()
m = (scl[0] == 6) & valid[0]
print("SCL water pixels with NDWI > 0: %.1f%%" % (100 * (ND[0][m] > 0).mean()),
      "| SCL non-water with NDWI > 0: %.2f%%" % (100 * (ND[0][~m & valid[0]] > 0).mean()))
```

Look for the water curve to drop in the near infrared and for the histograms to overlap. NDWI is positive for 97.7% of SCL water pixels and 0.23% of SCL non-water pixels. Even a small fraction of a large land class can give hundreds of disputed pixels. The rules share the image as a source of error.

## Where to cut: Otsu, a mixture, and how well it fits

### Compare the cuts

Take NDWI values $-0.6,-0.4,0.4,0.6$. A cut at zero leaves equal groups with means $-0.5$ and $0.5$. **Otsu's threshold** maximises $w_0w_1(m_0-m_1)^2$, where $w_j$ is the fraction in group $j$ and $m_j$ its mean. Here the score is $0.5\times0.5\times1^2=0.25$. Photograph-sized samples use histogram counts and bin centres.

A **Gaussian mixture** combines two normal densities with weights that sum to one. For NDWI $x$, write $p(x)=wN_1(x)+(1-w)N_2(x)$, where $N_j$ is the normal density with fitted mean $\mu_j$ and standard deviation $\sigma_j$. At one pixel, if the shares are 0.8 and 0.2 and the densities are 0.5 and 3, the weighted densities are 0.4 and 0.6. The second component's membership probability is $0.6/(0.4+0.6)$.

The code takes the first grid point where membership in the higher-mean group exceeds half. Calling that group water is an assumption about the scene.

::: details Going deeper
The mixture maximises likelihood by expectation–maximisation (EM). It alternates estimating membership fractions and updating component weights, means and spreads from those fractions. If the half-probability crossing is absent on the grid, `argmax` on the all-false comparison returns the left endpoint. Inspect boundary cuts.
:::

Compute cumulative weights and weighted sums with `np.cumsum` for Otsu's score. For the mixture, `x[:, None]` makes each pixel a row with one input. Compare the area columns for the three cut rules.

```python
def otsu(x, bins=256):
    """Threshold that maximises the between-class variance of a 1-D sample in [-1, 1]."""
    h, e = np.histogram(x, bins=bins, range=(-1, 1)); p = h / h.sum(); c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(p); m = np.cumsum(p * c)
    with np.errstate(all="ignore"):
        between = (m[-1] * w0 - m) ** 2 / (w0 * (1 - w0))
    return float(e[np.nanargmax(between) + 1])

from sklearn.mixture import GaussianMixture
from scipy import stats

def fit_mix(x, seed=0):
    """Two Gaussians by EM; returns weights, means, sds sorted by mean, and the NDWI where P(water | x) = 0.5."""
    gm = GaussianMixture(2, random_state=seed, n_init=2).fit(x[:, None]); o = np.argsort(gm.means_[:, 0])
    xs = np.linspace(-.9, .9, 3601); p = gm.predict_proba(xs[:, None])[:, o[1]]
    return gm.weights_[o], gm.means_[o, 0], np.sqrt(gm.covariances_[o, 0, 0]), float(xs[np.argmax(p > 0.5)])

rows = []
for i in range(len(dates)):
    x = ND[i][valid[i]]
    w, mu, sd, t_mix = fit_mix(x)
    rows.append(dict(date=dates[i].date(), t_otsu=otsu(x), t_mix=t_mix, w_water=w[1], area_0=(x > 0).sum() * PIX_KM2,
                     area_otsu=(x > otsu(x)).sum() * PIX_KM2, area_mix=(x > t_mix).sum() * PIX_KM2))
thr = pd.DataFrame(rows).round(3)
print(thr.to_string(index=False))
```

| Date | Zero (km²) | Otsu (km²) | Mixture (km²) |
|---|---:|---:|---:|
| 2018-01-20 | 20.09 | 19.77 | 19.49 |
| 2022-07-18 | 0.72 | 93.16 | 115.05 |
| 2024-06-17 | 3.22 | 48.47 | 139.52 |
| 2024-07-02 | 14.67 | 18.37 | 17.57 |
| 2024-10-10 | 26.77 | 27.28 | 29.50 |

Most other dates agree within about 4%. The drought mask covers about 0.5% of the box. The automatic methods split abundant land types when the target is scarce. Haze and flooded ground complicate July 2024, and the October mixture also assigns extra area. Use the zero cut for its physical band comparison, with the automatic cuts as checks.

**Quick check.** Can two sharp peaks appear when water is scarce?

::: details Answer
Yes. They can represent two land types. Map the selected pixels to check what the split means.
:::

### Test the fitted distribution

The [KS distance](05-goodness-of-fit-2.html) is the largest absolute gap between two cumulative distribution functions (CDFs). A CDF gives the fraction at or below a value. If three of four pixels lie below a cut where the model predicts one half, the gap there is $3/4-1/2=1/4$. The code checks both sides of each observed jump.

The textbook KS reference assumes independent points and a CDF fixed before seeing them. Here nearby pixels share ground conditions, and the mixture has five parameters fitted to the data. Space the pixels farther apart and simulate a reference by **parametric bootstrap**: draw from the mixture, refit, and recompute the distance on each draw.

```python
x0 = ND[0][valid[0]]
P0 = fit_mix(x0)
def mix_cdf(v, p): return sum(w * stats.norm.cdf(v, m, s) for w, m, s in zip(*p[:3]))
def ks_stat(x, p):
    xs = np.sort(x); k = len(xs); F = mix_cdf(xs, p)
    return max((np.arange(1, k + 1) / k - F).max(), (F - np.arange(k) / k).max())

D_all = ks_stat(x0, P0)
print("all %d pixels: D = %.4f, so the largest gap between data and mixture CDF is %.1f percentage points" % (len(x0), D_all, 100 * D_all))
print("naive Kolmogorov p-value at n = %d: %.0e" % (len(x0), stats.kstwo.sf(D_all, len(x0))))

# pixels 20 m apart share almost everything; every 10th pixel in each direction (200 m) is a fairer sample
thin = ND[0][::10, ::10]; thin = thin[valid[0][::10, ::10]]
Pt = fit_mix(thin); D_obs = ks_stat(thin, Pt)
rng = np.random.default_rng(15)
def draw(p, k):
    c = rng.random(k) < p[0][1]
    return np.where(c, rng.normal(p[1][1], p[2][1], k), rng.normal(p[1][0], p[2][0], k))
D_null = np.array([ks_stat(xb, fit_mix(xb)) for xb in (draw(Pt, len(thin)) for _ in range(300))])
D_norefit = np.array([ks_stat(draw(Pt, len(thin)), Pt) for _ in range(300)])
p_boot = (1 + (D_null >= D_obs).sum()) / (len(D_null) + 1)
print("thinned sample n = %d: D = %.4f | null with refit: median %.4f, 95%% %.4f | without refit: median %.4f" %
      (len(thin), D_obs, np.median(D_null), np.quantile(D_null, .95), np.median(D_norefit)))
print("parametric bootstrap p-value (300 refits): %.3f" % p_boot)
```

| Comparison | Result |
|---|---:|
| All pixels, observed KS distance | 0.0309 |
| All pixels, naive p-value | $3\times10^{-291}$ |
| Thinned grid, observed KS distance | 0.0296 |
| Refitted reference median | 0.0094 |
| Refitted reference 95th percentile | 0.0137 |
| Fixed-fit reference median | 0.0140 |

The thinned grid has 3,499 pixels at 200 m spacing. Spacing reduces dependence without establishing independence. None of the 300 refitted repeats reaches the observed distance, giving the finite-simulation tail estimate $1/(300+1)\approx0.003$. Treat it as evidence of misfit relative to the simulated reference.

::: details Going deeper
The fixed-fit simulation leaves the model parameters unchanged. It gives the simulated sample less opportunity to agree with its model and yields a wider reference here. That can let a borderline misfit pass.
:::

Plot the component densities, their sum, the QQ plot (matching data and model quantiles), and the simulated distances.

```python hide
xs = np.linspace(-1, 1, 400)
dens = lambda w, m, s: w * stats.norm.pdf(xs, m, s)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.5), constrained_layout=True)
a = axs[0]
a.hist(x0, bins=np.linspace(-1, 1, 101), density=True, color=C.muted, alpha=.35, label="pixels")
a.plot(xs, dens(P0[0][0], P0[1][0], P0[2][0]), color=C.green, label="land component")
a.plot(xs, dens(P0[0][1], P0[1][1], P0[2][1]), color=C.blue, label="water component")
a.plot(xs, dens(P0[0][0], P0[1][0], P0[2][0]) + dens(P0[0][1], P0[1][1], P0[2][1]), color=C.ink, lw=1.2, label="sum")
a.axvline(0, color=C.orange, ls="--", label="NDWI = 0")
a.axvline(otsu(x0), color=C.violet, ls=":", label="Otsu")
a.axvline(P0[3], color=C.red, ls="-.", label="mixture 50%")
a.set_yscale("log"); a.set_ylim(5e-3, 12); a.set_xlabel("NDWI"); a.set_ylabel("density"); a.set_title("Two Gaussians miss the pixels in between", fontsize=10)
a.legend(fontsize=7, loc="upper center", ncol=2)
b = axs[1]
q = np.linspace(.001, .999, 400); xq = np.quantile(x0, q)
grid = np.linspace(-1, 1, 20001); cg = mix_cdf(grid, P0); mq = np.interp(q, cg, grid)
b.plot(mq, xq, color=C.blue); b.plot([-1, 1], [-1, 1], color=C.muted, lw=1)
b.set_xlabel("mixture quantile"); b.set_ylabel("data quantile"); b.set_title("QQ: tails and the middle", fontsize=10)
c = axs[2]
c.hist(D_null, bins=30, color=C.aqua, alpha=.8, label="null, refit each time")
c.hist(D_norefit, bins=30, color=C.yellow, alpha=.6, label="null, no refit")
c.axvline(D_obs, color=C.red, label="observed"); c.set_xlabel("KS distance D (thinned, n = %d)" % len(thin)); c.set_ylabel("simulations")
c.set_title("Bootstrap p = %.3f" % p_boot, fontsize=10); c.legend(fontsize=8)
plt.show()
```

The largest practical mismatch is between the peaks. **Mixed pixels**, which cover more than one surface, can land in that region. The cumulative gap is about three percentage points. The mixture cut of 0.37 changes the area by about 3% on this date. Compare that difference with the sensitivity allowances below before deciding whether the misfit matters.

## Area per date, and how wrong it is

How much can the area move? Imagine three adjacent pixels, water, water, land. The mapped area is $2\times400=800$ m². Only the second water pixel touches land. Assigning it half water would lower that estimate by $400/2=200$ m².

| Source | What to compute |
|---|---|
| Threshold | Half the area difference between cuts at −0.1 and +0.1. The fitted peak spreads motivate the tested range. |
| Shoreline | Half the area of water pixels touching clear land above, below, left or right. |
| Shared-source disagreement | Absolute area gap against SCL. Compare also with **MNDWI**, the modified index that substitutes shortwave infrared for NIR (Xu, 2006). |
| Hidden basin | Area you cannot classify within the union of water masks from dates with more than 99% clear coverage. |

Combine the first three terms as $e=\sqrt{t^2+b^2+s^2}$ for threshold, boundary and SCL differences $t,b,s$. Allowances of $3,4,0$ would give $5$. The three allowances may move together. The resulting bar is a sensitivity estimate with no stated coverage probability.

Keep hidden area separate. If four of six visible basin pixels are wet and three are hidden, applying the visible wet fraction gives $3\times4/6=2$ additional pixels. The visibility-only upper allowance counts all three hidden pixels as wet.

::: details Going deeper
Binary dilation with a cross marks each true cell and its four direct neighbours. Intersect expanded clear land with water to find water-side edge pixels. Intersect expanded water with clear land to find the other side.
:::

Compute the basin envelope with `np.any(..., axis=0)`, which asks whether any selected date marked each pixel wet. Compare `err` with `area`, and use `up` for the estimated addition from the hidden basin.

```python
from scipy import ndimage as ndi
cross = ndi.generate_binary_structure(2, 1)

def boundary_pixels(water, valid):
    """Water pixels with a clear land neighbour, and clear land pixels with a water neighbour."""
    land = valid & ~water
    wb = water & ndi.binary_dilation(land, cross)
    lb = land & ndi.binary_dilation(water, cross)
    return wb, lb

def area_at(i, t): return (valid[i] & (ND[i] > t)).sum() * PIX_KM2
env = np.any([valid[i] & (ND[i] > 0) for i in range(14) if scenes.clear_fraction[i] > 0.99], axis=0)   # everywhere that was ever water
env_km2 = env.sum() * PIX_KM2

rows = []
for i in range(14):
    water = valid[i] & (ND[i] > 0)
    wb, lb = boundary_pixels(water, valid[i])
    a0 = water.sum() * PIX_KM2
    thr_half = (area_at(i, -0.1) - area_at(i, 0.1)) / 2
    bnd = 0.5 * wb.sum() * PIX_KM2                 # each edge pixel is somewhere between 0 and 100% water
    a_scl = (scl[i] == 6).sum() * PIX_KM2
    a_mn = (valid[i] & ((band(i, "B03") - band(i, "B11")) / (band(i, "B03") + band(i, "B11")) > 0)).sum() * PIX_KM2
    hidden = (env & ~valid[i]).sum() * PIX_KM2      # basin area we could not see
    seen_wet = (env & valid[i] & water).sum() / max((env & valid[i]).sum(), 1)
    rows.append(dict(date=dates[i].date(), area=a0, thr=thr_half, bnd=bnd, scl=abs(a0 - a_scl), area_scl=a_scl, area_mndwi=a_mn,
                     hidden=hidden, up=hidden * seen_wet))
U = pd.DataFrame(rows)
U["err"] = np.sqrt(U.thr ** 2 + U.bnd ** 2 + U.scl ** 2)
U["rel"] = U.err / U.area
print("basin envelope (ever water on a clear date): %.1f km2" % env_km2)
print(U.round(2).to_string(index=False))
```

The 28.5 km² envelope collects all observed water locations. December 2025 covers about 95% of this envelope.

| Date | Area (km²) | Sensitivity (km²) |
|---|---:|---:|
| 2018-01-20 | 20.09 | 0.54 |
| 2022-02-18 | 5.22 | 0.52 |
| 2022-07-18 | 0.72 | 0.47 |
| 2022-10-26 | 8.40 | 0.77 |
| 2023-12-10 | 5.87 | 0.48 |
| 2024-06-17 | 3.22 | 0.35 |
| 2024-07-02 | 14.67 | 6.76 |
| 2024-10-10 | 26.77 | 1.29 |
| 2025-04-08 | 26.97 | 3.04 |
| 2025-12-19 | 26.99 | 1.19 |

The July 2022 minimum represents a 96% fall from the first scene. The bar is about two thirds of the remaining extent. In April 2025 the SCL difference dominates. The original scene diagnosis identified 8,023 unclassified pixels covering 3.2 km².

Map the water-side and land-side edges and the unusable pixels.

```python hide
i_show = [0, 6, 10]
r0, r1 = np.clip(np.where(env.any(1))[0][[0, -1]] + [-15, 15], 0, 500); c0, c1 = np.clip(np.where(env.any(0))[0][[0, -1]] + [-15, 15], 0, 700)
import matplotlib.colors as mc
pal = mc.ListedColormap(["#f1f1ee", C.blue, C.orange, "#c9c9c9", "#7fb2ea"])
fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
for ax, i in zip(axs, i_show):
    water = valid[i] & (ND[i] > 0); wb, lb = boundary_pixels(water, valid[i])
    img = np.zeros(water.shape, int); img[water] = 1; img[wb] = 2; img[~valid[i]] = 3; img[lb] = 4
    ax.imshow(img[r0:r1, c0:c1], cmap=pal, vmin=0, vmax=4, interpolation="nearest",
              extent=[c0 * .02, c1 * .02, (500 - r1) * .02, (500 - r0) * .02]); ax.grid(False)
    ax.set_title("%s: %.1f km2" % (dates[i].date(), U.area[i]), fontsize=10); ax.set_xlabel("east (km)")
axs[0].set_ylabel("north (km)")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(["#f1f1ee", C.blue, C.orange, "#7fb2ea", "#c9c9c9"],
           ["land", "water", "water edge pixel", "land edge pixel", "not clear (cloud, shadow)"])], loc="outside lower center", ncol=5, fontsize=8)
plt.show()
```

The hidden patches in the storm scene cross the basin. Plot the time series with the cloud addition shown separately.

```python hide
fig, ax = plt.subplots(figsize=(10, 3.9))
t = U.date.astype("datetime64[ns]")
ax.errorbar(t, U.area, yerr=U.err, fmt="o", color=C.blue, capsize=3, label="NDWI > 0, with computed error")
ax.plot(t, U.area_scl, "x", color=C.orange, ms=6, label="SCL water class (second opinion)")
k = 10
ax.annotate("", (t[k], U.area[k] + U.up[k] + U.err[k]), (t[k], U.area[k] + U.err[k]), arrowprops=dict(arrowstyle="->", color=C.red))
ax.text(t[k] - pd.Timedelta(days=60), U.area[k] + U.err[k] + 2.5, "cloud: lower bound", ha="right", fontsize=8, color=C.red)
ax.axvline(pd.Timestamp("2024-06-20"), color=C.muted, ls="--"); ax.text(pd.Timestamp("2024-06-10"), 31, "Storm Alberto, ~20 Jun 2024", ha="right", fontsize=8, color=C.muted)
ax.set_ylim(0, 32); ax.set_ylabel("water area (km2)"); ax.set_title("From 20 km2 to almost nothing and back to 27 km2 in seven years")
ax.legend(loc="center left", fontsize=8)
plt.show()
```

The July 2024 scene is about 89% clear and shows 14.7 km² of visible classified water. Within the envelope it could hide up to 6.8 km². Applying the visible fraction adds 4.6 km², putting the scenario near 19 km². Counting all of the hidden basin puts it at 21.5 km². These are conditional visibility scenarios. The threshold term alone is 6.71 km² because haze and flooded ground affect classification. Keep the scene because it is the only one just after Storm Alberto, around 20 June.

Plot area over a grid of cuts to see where a small change near zero matters.

```python hide
ts = np.linspace(-0.3, 0.3, 61)
fig, ax = plt.subplots(figsize=(7, 3.4))
for i, col in zip([0, 6, 11], [C.blue, C.orange, C.green]):
    ax.plot(ts, [area_at(i, t) for t in ts], color=col, label=str(dates[i].date()))
ax.axvspan(-0.1, 0.1, color=C.muted, alpha=.15); ax.set_yscale("log")
ax.set_xlabel("NDWI threshold"); ax.set_ylabel("water area (km2)"); ax.set_title("Area barely moves for thresholds near zero"); ax.legend()
plt.show()
```

The shaded range is the one used in the estimate. A flat stretch near zero means small changes to the rule barely move the area for that scene.

**Quick check.** Why keep the hidden allowance separate?

::: details Answer
Hidden water can only add to the visible classification. Changes to the classification rule can move the visible estimate in either direction.
:::

## Does it make sense, and why area is not volume

### Check shape, brightness and speed

At a higher water level, a basin should usually retain the pixels that were wet at a lower level. This is **nesting**. Sort mostly clear masks by area and test overlap with the next larger mask, allowing one pixel of tolerance. Then check how the common wet core looks across processing baselines.

```python
# 1. masks should nest: a pixel under water when the reservoir is small should be wet when it is bigger
order = np.argsort(U.area.values); ok = np.array([i for i in order if scenes.clear_fraction[i] > 0.99])
wet = [valid[i] & (ND[i] > 0) for i in ok]
nest = [(a & ndi.binary_dilation(b, cross, iterations=1)).sum() / a.sum() for a, b in zip(wet[:-1], wet[1:])]
print("share of the smaller mask inside the larger one (1 px tolerance): min %.3f, median %.3f" % (min(nest), np.median(nest)))
k = int(np.argmin(nest)); print("worst pair:", dates[ok[k]].date(), "inside", dates[ok[k + 1]].date(), "| pairs below 0.95:", int((np.array(nest) < 0.95).sum()), "of", len(nest))

# 2. deep water must look the same on every date, across processing baselines
core = np.all([w for w in wet], axis=0)
print("pixels wet on all %d clear dates: %d (%.2f km2)" % (len(ok), core.sum(), core.sum() * PIX_KM2))
print(pd.DataFrame({"date": [dates[i].date() for i in ok], "baseline": scenes.processing_baseline.values[ok],
                    "green": [np.nanmedian(band(i, "B03")[core]) for i in ok], "nir": [np.nanmedian(band(i, "B08")[core]) for i in ok]}).round(4).to_string(index=False))
```

Median overlap is 0.991, with eleven of twelve pairs reaching 0.95. The drought mask overlaps the June 2024 mask by only 68%, consistent with shallow pools and wet mud in the drought classification.

| Comparison for the 1,138-pixel core (0.46 km²) | Green reflectance | NIR reflectance |
|---|---:|---:|
| Typical earlier dates | 0.09–0.13 | 0.006–0.031 |
| July 2022 | 0.22 | 0.16 |
| June 2024 | 0.28 | 0.18 |
| Baseline 05.11 dates | 0.02–0.05 | See printed values |

The bright dates are consistent with shallows or mud. The later shift coincides with a processing change, so its cause remains unresolved. The MNDWI and NDWI areas agree within about 0.1 km² through June 2024 and within 0.9 km² on subsequent nearly clear dates. The July 2024 scene needs the separate cloud and threshold assessment.

As a speed check, approximate the new surface as a strip. Divide its area by a rough shoreline length estimated from water edge pixels.

```python
# 3. how fast would the shoreline have to move during the refill?
i, j = 9, 10
dA = U.area[j] - U.area[i]; days = (dates[j] - dates[i]).days
wbj, _ = boundary_pixels(valid[j] & (ND[j] > 0), valid[j])
perim_km = wbj.sum() * 0.02
print("%s to %s (%d days): +%.1f km2 (mapped change), %.2f km2/day" % (dates[i].date(), dates[j].date(), days, dA, dA / days))
print("edge pixels on %s: %d, about %.0f km of shore if one pixel is 20 m: estimated mean advance about %.0f m (%.0f m/day)" %
      (dates[j].date(), wbj.sum(), perim_km, 1000 * dA / perim_km, 1000 * dA / perim_km / days))
```

The visible area grew by about 11.4 km² under the visible-area comparison, or 0.76 km²/day.

The 2,529 edge pixels approximate 51 km of shore.

This gives an estimated average advance of about 226 m over 15 days, or 15 m/day. Hidden pixels on either date and classification errors can change the estimated increase in either direction. The pixel count only approximates shoreline length. Neither calculation establishes a minimum. Rapid advance on gentle banks is consistent with storm inflow. Evaporation and leakage remove water.

### From area to storage

If area rises linearly from 2 to 4 m² between levels 0 and 1 m, the layer has mean area 3 m² and volume $3\times1=3$ m³. In general,

$$
V(h)=\int_{h_0}^{h}A(h')\,\mathrm{d}h'.
$$

Here $h_0$ is the reference level, $h$ the target level, and $A(h')$ the area at each intermediate level. Get the curve from the operator, a **bathymetric** survey of underwater terrain, or images paired with levels from a gauge or altimeter. Days of supply also require inflows and withdrawals.

Try the assumed relation $V/V_{\mathrm{latest}}=(A/A_{\mathrm{latest}})^\alpha$. Vertical walls give $\alpha=1$ and a cone gives $\alpha=1.5$. The code adds a third shape and labels the reference `Vfull`, meaning the latest date in this comparison.

```python
rel = (U.area / U.area.iloc[-1]).values
tab = pd.DataFrame({"date": U.date, "area / latest": rel})
for alpha in (1.0, 1.5, 2.0):
    tab["V/Vfull, a=%.1f" % alpha] = rel ** alpha
print(tab.iloc[[0, 5, 6, 9, 11, 13]].round(3).to_string(index=False))
```

The July 2022 area was 2.7% of the latest area. The scenarios give about 0.1% to 2.7% of the latest volume, a factor of 27 using the rounded endpoints. At exponent 1.5, a 10% area error implies about 15% local relative volume error even with the shape specified.

**Quick check.** What would one gauge reading and its matching mask give you?

::: details Answer
One point on the level–area curve. You need multiple paired levels or a survey to learn the curve.
:::

## Getting another site

::: details Going deeper
The cube came from Earth Search, a public **STAC** catalogue, which lists geospatial assets and metadata. The example searches by bounding box, dates and cloud cover and inspects an asset's coordinate reference system (CRS). For a local crop, transform the box to that CRS and read only the relevant window. This example was not run because it requires the network.

```python norun
import json, urllib.request
STAC = "https://earth-search.aws.element84.com/v1"
body = {"collections": ["sentinel-2-l2a"],
        "bbox": [-101.55, 25.45, -101.35, 25.55],          # lon_min, lat_min, lon_max, lat_max of YOUR site
        "datetime": "2023-01-01T00:00:00Z/2023-12-31T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 10}},
        "sortby": [{"field": "properties.datetime", "direction": "asc"}], "limit": 50}
req = urllib.request.Request(f"{STAC}/search", json.dumps(body).encode(), {"Content-Type": "application/json"})
items = json.load(urllib.request.urlopen(req))["features"]
for it in items:
    p = it["properties"]
    print(it["id"], p["datetime"][:10], p["eo:cloud_cover"], p["s2:processing_baseline"], p.get("earthsearch:boa_offset_applied"))

import rasterio                                           # then read only a window of each asset, not the whole 110 km tile
with rasterio.Env(AWS_NO_SIGN_REQUEST="YES"):
    with rasterio.open(items[0]["assets"]["green"]["href"]) as ds:
        print(ds.crs, ds.res, ds.shape)                   # 10 m, tile CRS; reproject the bbox to ds.crs before windowing
```

Inspect `processing_baseline` and `earthsearch:boa_offset_applied` before interpreting pixel values. From baseline 04.00, the stored values may carry an offset of 1000 that some items already remove. An unremoved offset changes NDWI. The cube builder checks the convention on all 14 dates.
:::

### Before you practise

Count classified water pixels using an explicit clear mask. Compare cuts and report the main source of area sensitivity for each date. Report hidden water separately. Pair area with water levels before estimating storage.

| If you see | Use |
|---|---|
| Water is scarce | A physically motivated cut and a map check |
| Many disputed shore pixels | A boundary sensitivity estimate |
| Cloud over the basin | A visibility scenario and the clear fraction |

## Exercises

Use the supplied function names. Run each check after implementing its stub, then compare the solution with your approach.

**15.1** Compute NDWI for arrays. Build a mask for finite, nonzero sums before dividing. Check that undefined pixels keep their original positions.

```python exercise=15.1
def ndwi_index(green, nir):
    """NDWI = (green - nir) / (green + nir) for arrays of reflectance, as float.
    Where green + nir is 0, or either input is NaN, return NaN (no warnings)."""
    raise NotImplementedError
```

```python check=15.1
g, n = np.array([0.1, 0.0, 0.3, np.nan]), np.array([0.05, 0.0, 0.3, 0.2])
out = ndwi_index(g, n)
assert abs(out[0] - 1 / 3) < 1e-9, "(0.1-0.05)/(0.1+0.05) is 1/3"
assert np.isnan(out[1]), "a zero denominator must give NaN"
assert out[2] == 0 and np.isnan(out[3]), "equal bands give 0; NaN in, NaN out"
assert ndwi_index(np.array([0.2]), np.array([0.0]))[0] == 1 and out.shape == (4,), "water-like pixel: 1; keep the shape"
print("15.1 correct")
```

```python solution=15.1
def ndwi_index(green, nir):
    green, nir = np.asarray(green, float), np.asarray(nir, float)
    s = green + nir
    out = np.full(s.shape, np.nan)
    ok = np.isfinite(s) & (s != 0)
    out[ok] = (green[ok] - nir[ok]) / s[ok]
    return out
```

**15.2** Return the histogram edge that maximises the Otsu score. Check where the cut goes when one class becomes rare.

```python exercise=15.2
def otsu_cut(x, bins=256):
    """Otsu threshold for a 1-D sample with values in [-1, 1]: the cut that maximises the between-class variance
    of the histogram with `bins` equal bins. Return a float."""
    raise NotImplementedError
```

```python check=15.2
r = np.random.default_rng(3)
a = np.r_[r.normal(-0.5, 0.1, 5000), r.normal(0.6, 0.1, 5000)]
assert -0.3 < otsu_cut(a) < 0.4, f"two humps at -0.5 and 0.6: the cut must lie in the gap, got {otsu_cut(a):.3f}"
b = np.r_[r.normal(-0.4, 0.08, 9500), r.normal(0.3, 0.05, 500)]
t = otsu_cut(b)
assert -0.3 < t < 0.2, f"cut must fall between the humps, got {t:.3f}"
assert -0.3 < otsu_cut(a, bins=64) < 0.4 and -0.3 < otsu_cut(a, bins=512) < 0.4, "the cut must stay in the gap for other bin counts"
print("15.2 correct")
```

```python solution=15.2
def otsu_cut(x, bins=256):
    h, e = np.histogram(x, bins=bins, range=(-1, 1)); p = h / h.sum(); c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(p); m = np.cumsum(p * c)
    with np.errstate(all="ignore"):
        between = (m[-1] * w0 - m) ** 2 / (w0 * (1 - w0))
    return float(e[np.nanargmax(between) + 1])
```

**15.3** Count area and water-side edge pixels. Check only the four sides. A pixel can touch several land neighbours and still counts once.

```python exercise=15.3
def mask_area_edges(water, pixel_m=20):
    """water: 2-D boolean array. Return (area_km2, n_edge): the water area, and the number of water pixels that have
    at least one non-water neighbour up, down, left or right. The border of the array does not count as land."""
    raise NotImplementedError
```

```python check=15.3
w = np.zeros((10, 10), bool); w[3:7, 3:7] = True
a, e = mask_area_edges(w)
assert abs(a - 16 * 400e-6) < 1e-12, f"16 pixels of 400 m2 are 0.0064 km2, got {a}"
assert e == 12, f"a 4x4 block has 12 edge pixels, got {e}"
a2, e2 = mask_area_edges(np.ones((5, 5), bool), pixel_m=10)
assert abs(a2 - 25 * 100e-6) < 1e-12 and e2 == 0, "a full image has no edge pixels and the area scales with pixel_m**2"
d = w.copy(); d[5, 5] = False
assert mask_area_edges(d)[1] == 14, "a one-pixel hole in the 4x4 block leaves 15 water pixels, of which 14 touch land"
print("15.3 correct")
```

```python solution=15.3
def mask_area_edges(water, pixel_m=20):
    water = np.asarray(water, bool)
    pad = np.pad(water, 1, constant_values=True)
    inner = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return float(water.sum() * (pixel_m / 1000) ** 2), int((water & ~inner).sum())
```

**15.4** Return areas at the central, stricter and looser cuts. Predict their order before running the check.

```python exercise=15.4
def area_range(nd, valid, t0=0.0, dt=0.1, pixel_m=20):
    """nd: NDWI array, valid: boolean array of usable pixels. Return (a, lo, hi) in km2: the area of valid pixels with
    nd > t0, with nd > t0 + dt (lo) and with nd > t0 - dt (hi)."""
    raise NotImplementedError
```

```python check=15.4
nd = np.linspace(-1, 1, 2001); v = np.ones(2001, bool)
a, lo, hi = area_range(nd, v)
px = 400e-6
assert abs(a - 1000 * px) < 2 * px and abs(lo - 900 * px) < 2 * px and abs(hi - 1100 * px) < 2 * px, f"got {a, lo, hi}"
assert lo <= a <= hi, "a higher threshold can only shrink the area"
v2 = v.copy(); v2[1500:] = False
assert abs(area_range(nd, v2)[0] - 500 * px) < 2 * px, "invalid pixels must not count"
assert abs(area_range(nd, v, t0=0.5, dt=0.2, pixel_m=10)[0] - 500 * 100e-6) < 2 * 100e-6, "t0 and pixel_m are parameters"
print("15.4 correct")
```

```python solution=15.4
def area_range(nd, valid, t0=0.0, dt=0.1, pixel_m=20):
    px = (pixel_m / 1000) ** 2
    count = lambda t: float((np.asarray(valid, bool) & (np.asarray(nd) > t)).sum() * px)
    return count(t0), count(t0 + dt), count(t0 - dt)
```

**15.5** Integrate a piecewise linear level–area curve to the requested level. For the last partial interval interpolate the area and use the average of its two endpoints.

```python exercise=15.5
def volume_from_curve(levels, areas, h):
    """levels: increasing water levels, areas: surface area at each level (linear in between).
    Return the volume between levels[0] and h as the integral of area over level, in area x level units."""
    raise NotImplementedError
```

```python check=15.5
k = 0.3; lv = np.linspace(0, 10, 101); ar = k * lv ** 2
for h in (10.0, 6.0, 3.33):
    v = volume_from_curve(lv, ar, h)
    assert abs(v / (k * h ** 3 / 3) - 1) < 0.01, f"cone: V = k h^3 / 3, h = {h}: got {v}"
assert volume_from_curve(lv, ar, 0.0) == 0, "no depth, no volume"
assert abs(volume_from_curve([2, 4], [5, 5], 3.0) - 5.0) < 1e-12, "constant area 5 over 1 unit of level"
print("15.5 correct")
```

```python solution=15.5
def volume_from_curve(levels, areas, h):
    levels, areas = np.asarray(levels, float), np.asarray(areas, float)
    grid = np.r_[levels[levels < h], h]
    return float(np.trapezoid(np.interp(grid, levels, areas), grid))
```

## What a company would ask

**A water utility** asks for a monthly extent series for its three reservoirs and an early warning. A good answer: the area per date with computed error bars, the clear fraction and the list of dates dropped, and a plain statement that percent full needs the level-area curve it already owns. Offer to calibrate against its gauge: pairs of level and area give the curve.

**A parametric insurer** wants a trigger such as "area below X km2 on the first clear image of the month". A good answer: replay the trigger over the 14 dates, including false triggers from clouds and the 66% error at small area, and propose a rule on clear dates with a fixed method. The contract names the baseline, threshold and box.

**An energy firm** with hydro or cooling water asks "how much generation can we count on next summer". A good answer: the series shows how fast the reservoir fell and recovered, and what one storm did. It says nothing about head or volume, so ask for the operator's levels first.

## Interview

**When would you distrust an Otsu threshold for water?**

::: details Answer
Otsu rewards separation weighted by group size. With 0.5% water, as in July 2022, it splits vegetation from bare soil and reports 93 km2. Zero has a physical meaning and does not depend on how much water there is.
:::

**The mixture is rejected by a bootstrap with p below 0.01. Why do you still use the area?**

::: details Answer
The test says there is a misfit, not that it matters. The largest CDF gap occurs among mixed pixels. On the first date, the area difference is 20.094 − 19.492 = 0.602 km².

That exceeds the 0.54 km² sensitivity estimate. If a payment hinges on that difference, inspect the disputed shoreline before choosing a method. Thinning reduces spatial dependence and refitting reproduces the original procedure. Remaining spatial dependence limits the p-value interpretation.
:::

**Your series says the area was 0.7 km2 in 2022. Was the reservoir 3% full?**

::: details Answer
No. That is surface, not volume. Volume depends on the basin shape, which I do not have: under a toy power law it could be 0.1% to 3% of the latest. I would need the level-area curve, and I would quote the 66% error too.
:::

## Take it further

Build a level proxy from the images alone: count on how many clear dates each pixel was wet (often wet is low ground), sort pixels by that count and plot cumulative area against it. This ranks pixels by a rough proxy for elevation. Pair several mask areas with measured levels to calibrate the proxy in metres.

References:

- S. K. McFeeters, "The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features", International Journal of Remote Sensing 17 (1996).
- H. Xu, "Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery", International Journal of Remote Sensing 27 (2006).
- N. Otsu, "A threshold selection method from gray-level histograms", IEEE Transactions on Systems, Man, and Cybernetics 9 (1979).
