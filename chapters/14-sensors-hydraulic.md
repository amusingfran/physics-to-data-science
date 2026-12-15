---
id: "14"
title: Listening to a machine
part: satellite
weeks: "14"
hours: 22
data: [hydraulic, hydraulic_ps1]
summary: Turn sensor waveforms into features, tell which sensors reveal a worn valve or cooler, and watch a machine with control charts, a Kalman filter and drift tests that you can trust.
---

## The problem

A maker of hydraulic power units wants to stop shipping a unit and hoping. It wants to know when a valve is wearing, when the oil cooler is losing efficiency, and when the pump starts to leak, from the sensors already on the machine. A new alarm must also be cheap to believe: if it cries wolf twice a week, operators will ignore it.

You have a test rig whose faults were set on purpose, 2,205 cycles of one minute each. Three things can go wrong with your analysis. The cycles come in runs of near-identical neighbours, so a random split will flatter every model. A control chart built on a calm stretch will fire on perfectly normal changes. And the tools that watch a signal, a chart or a Kalman filter, rest on assumptions you can test. You test them.

## The data

A row of `hydraulic` is one 60-second cycle of a test rig at a university lab in Germany (UCI "Condition monitoring of hydraulic systems"). Seventeen sensors record pressures, flows, temperatures, motor power, vibration and cooler figures. The course table keeps five numbers per sensor per cycle (mean, standard deviation, minimum, maximum and slope), 85 features in all, plus the true state of cooler, valve, pump leak and accumulator. `hydraulic_ps1` keeps the raw pressure PS1 at 10 Hz for every twentieth cycle: 110 cycles of 600 points.

The raw sensors run at 100 Hz (pressures, motor power), 10 Hz (flows) or 1 Hz (the rest), which is why we summarise. The data are tidy. The dirt is in the design. The rig cycles through conditions in runs of about ten cycles, and the cooler state changes only twice, at cycles 733 and 1465. Consecutive cycles are almost copies: the lag-1 correlation of `ps1_mean` is 0.716, and for the slowly warming `ts1_mean` it is above 0.999. A real plant does not hand you labelled faults, so this is easier than a plant.

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

h = load("hydraulic")
ps1 = load("hydraulic_ps1")
labels = ["cooler", "valve", "pump_leak", "accumulator"]
print(h.shape, "| raw PS1 table:", ps1.shape, "| cycles in it:", ps1.cycle.nunique())
print({c: sorted(h[c].unique().tolist()) for c in labels})
print("cycles per cooler state:", h.groupby("cooler").cycle.agg(["min", "max"]).to_dict("index"))
same = (h[labels] != h[labels].shift()).any(axis=1).cumsum()
print("median run of cycles with an unchanged condition:", int(h.groupby(same).size().median()))
print("lag-1 correlation of consecutive cycles, ps1_mean:", round(h.ps1_mean.autocorr(1), 3), "| ts1_mean:", round(h.ts1_mean.autocorr(1), 3))
```

```python hide
fig, ax = plt.subplots()
for cyc, col, lab in [(20, C.red, "cooler 3%"), (760, C.orange, "cooler 20%"), (1480, C.blue, "cooler 100%")]:
    g = ps1[ps1.cycle == cyc]
    ax.plot(g.t, g.ps1, color=col, lw=1.3, label=f"cycle {cyc}, {lab}")
ax.set_xlabel("time within the 60-second cycle (s)")
ax.set_ylabel("pressure PS1 (bar)")
ax.set_title("Every cycle repeats the same load profile")
ax.legend()
plt.show()
```

## From waveforms to features

A waveform has up to 6,000 points per cycle and the load profile repeats every minute, so the pressure trace in the figure is nearly the same in every cycle. What changes with condition is small: here the cooler at 100% lifts every plateau of PS1 by a few bar. Summaries are the standard first step. Mean, spread and slope per cycle turn a trace into a handful of numbers that a chart or a tree can use. You lose shape, so keep the raw trace for diagnosis.

Which sensors tell which fault? Rank each feature by the AUC of a single threshold (0.5 is useless, 1 or 0 is perfect; below 0.5 only means the feature goes down with the fault). The cooler is trivial: `ce_mean`, the cooling efficiency, has AUC 0.0, a perfect separation. The valve is not: the best single feature, `se_mean`, has AUC 0.218, equivalent to 0.78. The pump leak is carried by the efficiency factor and the flow, both with AUC 0.01.

::: note Physics bridge
This is a sensor survey, like finding which observable carries a parameter. The cooler removes heat, so temperatures and cooling power respond directly: a sensor close to the cause. The valve acts on dynamics, how fast pressure moves between plateaus, and a mean over 60 seconds blurs that. Slopes and spreads help, but no single number carries it.
:::

```python
feats = [c for c in h.columns if c.split("_")[-1] in ("mean", "std", "min", "max", "slope")]
from sklearn.metrics import roc_auc_score

def top_auc(y, cols=feats, n=4):
    a = pd.Series({f: roc_auc_score(y, h[f]) for f in cols})
    return a.sub(0.5).abs().sort_values(ascending=False).index[:n].map(lambda f: (f, round(a[f], 3))).tolist()

print("cooler below 100%:", top_auc((h.cooler < 100).astype(int)))
print("valve below 100%: ", top_auc((h.valve < 100).astype(int)))
print("pump leaking:     ", top_auc((h.pump_leak > 0).astype(int)))
print("sensor groups:", {s: sum(f.startswith(s + "_") for f in feats) for s in ["ce", "cp", "se", "ts1", "vs1", "fs1", "ps1", "eps1"]})
```

The cooler is easy: cooling efficiency `ce_mean` alone separates it. A baseline threshold, chosen on training blocks only, is the first thing to try.

```python
def block_fold(n, size=100, k=5):
    """fold of each row when blocks of `size` consecutive cycles stay together"""
    return (np.arange(n) // size) % k

fold = block_fold(len(h))
good = (h.cooler == 100).to_numpy()
acc = []
for k in range(5):
    tr, te = fold != k, fold == k
    thr = (h.ce_mean[tr & good].median() + h.ce_mean[tr & ~good].median()) / 2   # between the class medians
    acc.append(((h.ce_mean[te] > thr).to_numpy() == good[te]).mean())
print(f"cooler OK/not OK with one threshold on ce_mean (threshold about {thr:.1f}): accuracy per block fold", np.round(acc, 3))
print("ce_mean by cooler state:", h.groupby("cooler").ce_mean.agg(["mean", "std"]).round(2).to_dict("index"))
```

## Splits that respect blocks of cycles

The baseline for the cooler is one threshold on `ce_mean`, set midway between the medians of good and degraded cooler on the training blocks. On held-out blocks of 100 cycles it scores accuracies of 0.998, 1, 1, 1 and 1. The three cooler states sit at 19.6, 27.2 and 46.9 with standard deviations near 1: nothing needs a model.

For the valve and accumulator you do want a model. The question that decides whether you can believe its score is how you cut the data. Random folds put cycle 500 in training and cycle 501 in test, and cycle 501 is a copy of 500. Hold out whole blocks of consecutive cycles instead (`GroupKFold` with blocks of 100). The gradient-boosted model gets AUC 1.000 for the accumulator with random folds and 0.893 with blocks. For the cooler the numbers are 1.000 and 0.995, and for the valve 0.999 and 0.994.

The accumulator drops the most because its state stays the same for a median of 133 cycles at a time, longer than the neighbour effect on the others. The blocks of 100 still leave some leakage at their edges, so even 0.893 is, if anything, a little optimistic. The rule is the same as in time series: split so that what the model sees in training cannot be a near-duplicate of what you test on.

::: note When blocks are not enough
Blocks of cycles protect against neighbours. They do not protect against a different machine or a different year. A model that has seen one rig has still seen one rig.
:::

```python
from sklearn.model_selection import KFold, GroupKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier

X = h[feats]
blocks = (h.cycle - 1) // 100
targets = {"cooler < 100%": h.cooler < 100, "valve < 100%": h.valve < 100, "accumulator < 130": h.accumulator < 130}
rows = []
for name, y in targets.items():
    y = y.astype(int).to_numpy()
    for how, cv, grp in [("random", KFold(5, shuffle=True, random_state=0), None), ("blocks", GroupKFold(5), blocks)]:
        p = cross_val_predict(HistGradientBoostingClassifier(max_iter=60, random_state=0), X, y, cv=cv, groups=grp, method="predict_proba")[:, 1]
        rows.append({"target": name, "split": how, "auc": roc_auc_score(y, p)})
res = pd.DataFrame(rows).pivot(index="target", columns="split", values="auc").round(3)
print(res)
```

```python hide
fig, ax = plt.subplots()
x = np.arange(len(res))
ax.bar(x - 0.2, res["random"], 0.4, color=C.orange, label="random folds")
ax.bar(x + 0.2, res["blocks"], 0.4, color=C.blue, label="blocks of 100 cycles")
ax.set_xticks(x, res.index)
ax.set_ylim(0.8, 1.01)
ax.set_ylabel("cross-validated AUC")
ax.set_title("Random folds flatter the model, most for the accumulator")
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
plt.show()
```

## Control charts and CUSUM

A control chart asks, cycle by cycle, whether the signal still comes from the reference distribution. Estimate mean and standard deviation on a calm stretch (cycles 733 to 932, cooler at 20%, nothing else changing), then flag points more than three standard deviations away. If the reference stream were normal and nothing changed, a point would cross a given side with probability 0.00135, 0.27% for both sides. The null distribution is the normal; the discrepancy is the largest $|z|$.

We watch pressure PS3 on the next 532 cycles, which contain leaks of both levels and changes in the valve and accumulator. The reference is 1.782 bar with a standard deviation of only 0.014. Among 204 healthy-pump cycles 0 fell beyond three standard deviations, against 0.6 expected: no complaint. Among the 328 leaking cycles, 154 did, so the plain chart misses about half of them even though the leak is large: a weak leak sits between one and three standard deviations below the reference, inside the limits.

The CUSUM, $S_t=\max(0,\,S_{t-1}-z_t-k)$ with $k=0.5$ and alarm at $S_t>5$, adds the evidence. It raised the alarm at cycle 944, one cycle after the first leak at 943. Its price is the false alarm rate: a simulation of the in-control stream gives an average run length of 945 cycles, against about 741 for a one-sided three-sigma chart. In this data the shift is huge, so the extra sensitivity is not needed. It matters when the shift is a fraction of a standard deviation and builds up over hours.

::: note Physics bridge
A CUSUM is Wald's sequential probability ratio test for a shifted Gaussian mean. The threshold plays the role of the log-likelihood ratio you tolerate before you decide, and the average run length is the expected number of samples before a decision.
:::

The limits come from 200 calm cycles, which understates the variation the machine will show later. The standard deviation itself is uncertain by about 5% with 200 points. Rebuild the baseline after each service, and say how many cycles it came from.

```python
col = "ps3_mean"                      # pressure PS3, bar
ref = h[(h.cycle >= 733) & (h.cycle <= 932)][col]           # 200 stable cycles after the cooler change
mu, sd = ref.mean(), ref.std(ddof=1)
mon = h[(h.cycle >= 933) & (h.cycle <= 1464)].copy()
mon["z"] = (mon[col] - mu) / sd
mon["leak"] = mon.pump_leak > 0
beyond = mon.z.abs() > 3
print(f"reference {mu:.3f} +- {sd:.3f}; monitored cycles {len(mon)}")
print("beyond 3 sigma on healthy-pump cycles:", int((beyond & ~mon.leak).sum()), "of", int((~mon.leak).sum()),
      "| expected under a normal in-control stream:", round(0.0027 * (~mon.leak).sum(), 1))
print("beyond 3 sigma on leaking cycles:", int((beyond & mon.leak).sum()), "of", int(mon.leak.sum()))

def cusum_down(z, k=0.5, h_=5.0):
    s, out = 0.0, np.zeros(len(z))
    for i, v in enumerate(z):
        s = max(0.0, s - v - k)
        out[i] = s
    return out

mon["cusum"] = cusum_down(mon.z.to_numpy())
first_leak = int(mon.cycle[mon.leak].iloc[0])
first_alarm = int(mon.cycle[mon.cusum > 5].iloc[0])
print(f"first leak cycle {first_leak}; first CUSUM alarm at cycle {first_alarm}")
rng = np.random.default_rng(1)
def run_length(n_max=5000):
    s = 0.0
    for t in range(1, n_max + 1):
        s = max(0.0, s - rng.normal() - 0.5)
        if s > 5:
            return t
    return n_max
arl = np.mean([run_length() for _ in range(1500)])
print(f"in-control average run length of this CUSUM by simulation: {arl:.0f} cycles; for a 3-sigma chart: {1 / 0.00135:.0f} (one side)")
```

```python hide
fig, (a, b) = plt.subplots(2, 1, figsize=(7.2, 5.0), sharex=True)
a.plot(mon.cycle, mon.z, color=C.muted, lw=0.8)
a.scatter(mon.cycle[mon.leak], mon.z[mon.leak], s=5, color=C.orange, label="pump leaking", zorder=3)
a.axhline(-3, color=C.blue); a.axhline(3, color=C.blue)
a.set_ylabel("PS3, in reference SDs")
a.set_title("A leak pulls PS3 down; the CUSUM reacts to the sum, not to one point")
a.legend(loc="lower right")
b.plot(mon.cycle, mon.cusum, color=C.blue)
b.axhline(5, color=C.red)
b.set_yscale("symlog", linthresh=5); b.set_ylim(0, 1000); b.set_yticks([0, 5, 100, 1000], ["0", "5", "100", "1000"])
b.set_ylabel("lower CUSUM")
b.set_xlabel("cycle")
plt.show()
```

## A Kalman filter in one dimension

A Kalman filter keeps a belief about a hidden quantity that changes slowly and is measured with noise. The simplest version has one state, the local-level model: $x_t=x_{t-1}+w_t$ with variance $q$, and $y_t=x_t+e_t$ with variance $r$. At each step the filter predicts the state with variance $P+q$, compares the new reading with the prediction, and moves the estimate by a fraction $K=(P+q)/(P+q+r)$ of the difference. That difference is the innovation $v_t$, and its variance is $S_t=P+q+r$.

The innovation is where goodness of fit lives. If the model is right, the standardised innovations $v_t/\sqrt{S_t}$ are independent standard normal. Whatever the filter did not predict is noise. You test that in two parts: whiteness (Ljung-Box on 10 lags) and normality (Shapiro-Wilk), plus a standard deviation near 1. Fit $q$ and $r$ by maximum likelihood; each innovation adds $\tfrac12[\log S_t+v_t^2/S_t]$ to the negative log-likelihood.

Two signals from the same 200 stable cycles show the contrast. For the volume flow `fs1_mean`, the fitted $q=7.5\times10^{-6}$ and $r=2.3\times10^{-5}$ give innovations with standard deviation 1.00, Ljung-Box p = 0.602 and Shapiro p = 0.398: the model passes. For the temperature `ts1_mean`, which is the oil warming up after the cooler change, the fit pushes $r$ to zero, the innovations have SD 0.94 and both tests give p of about 0.000. The figure shows why: the first innovations are far below zero and recover slowly. A local level model tracks a plateau but lags a ramp, and that lag is a systematic pattern.

Two honest limits. Ljung-Box is exact for raw data; applied to innovations of a model with fitted parameters the null is only approximate, and a small p still means something while a borderline one does not. And a Gaussian filter that passes is not proof that the world is Gaussian. It is proof that these 200 points do not contradict it.

```python
from scipy.optimize import minimize
from statsmodels.stats.diagnostic import acorr_ljungbox

def local_level(y, q, r, m0=None, P0=1e3):
    """Kalman filter for y_t = x_t + noise(r), x_t = x_{t-1} + noise(q). Returns filtered mean, innovations, their variance."""
    m, P = (y[0] if m0 is None else m0), P0
    mean, v, S = np.empty(len(y)), np.empty(len(y)), np.empty(len(y))
    for i, yi in enumerate(y):
        Pp = P + q
        S[i], v[i] = Pp + r, yi - m
        K = Pp / S[i]
        m, P = m + K * v[i], (1 - K) * Pp
        mean[i] = m
    return mean, v, S

def fit_and_test(y):
    nll = lambda th: 0.5 * np.sum(np.log(local_level(y, *np.exp(th))[2][1:]) + (lambda v, S: v[1:] ** 2 / S[1:])(*local_level(y, *np.exp(th))[1:]))
    q, r = np.exp(minimize(nll, [0.0, 0.0], method="Nelder-Mead").x)
    mean, v, S = local_level(y, q, r)
    z = (v / np.sqrt(S))[1:]                       # drop the first, which only starts the filter
    return dict(q=q, r=r, mean=mean, z=z, sd=z.std(ddof=1), lb=acorr_ljungbox(z, lags=[10]).lb_pvalue.iloc[0], sw=stats.shapiro(z).pvalue)

win = h[(h.cycle >= 733) & (h.cycle <= 932)]
fits = {"fs1_mean": fit_and_test(win.fs1_mean.to_numpy()), "ts1_mean": fit_and_test(win.ts1_mean.to_numpy())}
for k, f in fits.items():
    print(f"{k}: q={f['q']:.3g} r={f['r']:.3g} | innovations SD {f['sd']:.2f}, Ljung-Box(10) p={f['lb']:.3f}, Shapiro p={f['sw']:.3f}")
```

```python hide
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.4))
for ax, (k, f), col in zip((a, b), fits.items(), (C.blue, C.orange)):
    ax.plot(np.arange(1, len(f["z"]) + 1), f["z"], color=col, lw=1)
    ax.axhline(0, color=C.muted, lw=0.8)
    ax.set_title(f"{k}: Ljung-Box p = {f['lb']:.2f}", fontsize=10)
    ax.set_xlabel("cycle in window")
a.set_ylabel("normalised innovation")
fig.suptitle("White innovations: flow yes, temperature no", x=0.01, ha="left", fontweight="bold")
plt.show()
```

## Drift over many sensors

With 85 features you have 85 chances to find a difference. The two-sample KS test compares distributions of one feature in two windows, and Benjamini-Hochberg (BH) controls the expected share of false discoveries among those you report. Sort the $m$ p-values, find the largest $i$ with $p_{(i)}\le qi/m$, and reject all up to it.

Start with a null you know: compare alternate blocks of ten cycles inside one stable window. No feature drifted by construction. Nothing is rejected, 0 below 0.05 and 0 under BH. But look at the distribution of the p-values: the median is 0.70 and a uniformity test rejects with p = 0.000. The p-values are too large, not uniform. Interleaved blocks come from the same slowly moving signal and look more alike than two independent samples. The KS null assumes independent draws. That does not break this check, it makes it conservative, but it means an exact "5% false positives" claim does not hold for neighbours in time.

Real contrasts are not subtle. Cooler 20% against 100%: 80 of the 85 features have p below 0.05, and BH rejects the same 80. The most different are the cooling efficiency, then temperatures TS3 and TS4, and the flow FS1. A later window with the same cooler but valve, pump and accumulator faults: 73 of 85. The lesson for monitoring is that "something changed" is never the same sentence as "the pump changed". A drift alarm on 85 sensors tells you where to look. The diagnosis comes from the labels or the physics.

::: note Multiple testing in practice
With p-values saturated near zero BH adds little, which is the case here. It earns its keep for the borderline sensors: the ones that decide whether you tell a technician to open the machine.
:::

```python
from scipy.stats import ks_2samp

def bh(p, q=0.05):
    """Benjamini-Hochberg: boolean array, True where the hypothesis is rejected at false discovery rate q."""
    p = np.asarray(p)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    k = np.flatnonzero(ok).max() + 1 if ok.any() else 0
    out = np.zeros(len(p), bool)
    out[order[:k]] = True
    return out

A = h[(h.cycle >= 733) & (h.cycle <= 932)]            # stable window, cooler 20%
B = h[(h.cycle >= 1465) & (h.cycle <= 1664)]          # stable window, cooler 100%
chunk = (np.arange(len(A)) // 10) % 2                 # alternate blocks of ten cycles inside A: no drift by construction
def ks_table(u, w):
    return pd.Series({f: ks_2samp(u[f], w[f]).pvalue for f in feats})
Cw = h[(h.cycle >= 1033) & (h.cycle <= 1232)]          # same cooler, but valve, pump and accumulator now vary
p_null, p_real, p_mid = ks_table(A[chunk == 0], A[chunk == 1]), ks_table(A, B), ks_table(A, Cw)
print(f"{len(feats)} features. Same window, alternate blocks: p<0.05 for {(p_null < 0.05).sum()}, BH rejects {bh(p_null).sum()}")
print(f"Cooler 20% vs 100%: p<0.05 for {(p_real < 0.05).sum()}, BH rejects {bh(p_real).sum()}")
print(f"Cooler 20% stable window vs 200 later cycles with other faults: p<0.05 for {(p_mid < 0.05).sum()}, BH rejects {bh(p_mid).sum()}")
print("most different sensors:", p_real.sort_values().index[:6].tolist())
print(f"null p-values: median {p_null.median():.2f}, uniformity KS p = {stats.kstest(p_null, 'uniform').pvalue:.3f}")
```

```python hide
m = len(feats)
fig, ax = plt.subplots()
for p_, col, lab in [(p_null, C.aqua, "same window, alternate blocks"), (p_mid, C.orange, "later cycles, other faults"), (p_real, C.blue, "cooler 20% vs 100%")]:
    ax.plot(np.arange(1, m + 1), np.sort(p_.values), color=col, marker="o", ms=3, lw=1, label=lab)
ax.plot(np.arange(1, m + 1), 0.05 * np.arange(1, m + 1) / m, color=C.red, lw=1.2, label="BH line, q = 0.05")
ax.set_yscale("log")
ax.set_ylim(1e-125, 2)
ax.set_xlabel("rank of the sensor feature, smallest p first")
ax.set_ylabel("two-sample KS p-value")
ax.set_title("Where a curve sits under the red line, BH calls drift")
ax.legend(fontsize=8)
plt.show()
```

## Exercises

**14.1** Write `block_folds(n, block, k)`. It returns an integer array of length `n` giving the fold (0 to `k-1`) of each row, so that rows in the same block of `block` consecutive positions share a fold and the folds are as even as possible.

```python exercise=14.1
def block_folds(n, block, k):
    """Fold id for each of n rows; consecutive blocks of `block` rows stay together."""
    raise NotImplementedError
```

```python check=14.1
f = np.asarray(block_folds(1000, 50, 5))
assert f.shape == (1000,), "return one fold id per row"
assert set(np.unique(f)) == set(range(5)), "use every fold 0..k-1"
for b in range(20):
    assert len(set(f[b * 50:(b + 1) * 50])) == 1, f"block {b} was split across folds"
sizes = np.bincount(f)
assert sizes.max() - sizes.min() <= 50, "folds should differ by at most one block"
f2 = np.asarray(block_folds(130, 10, 3))
assert all(len(set(f2[i:i + 10])) == 1 for i in range(0, 130, 10)), "a short last block must stay together too"
print("14.1 correct")
```

```python solution=14.1
def block_folds(n, block, k):
    return (np.arange(n) // block) % k
```

**14.2** Write `cusum_first_alarm(x, mu0, sigma, k=0.5, h=5.0)` for a drop in the mean. With $z_t=(x_t-\mu_0)/\sigma$ keep $S_t=\max(0,\,S_{t-1}-z_t-k)$ and return the index of the first $t$ with $S_t>h$, or $-1$.

```python exercise=14.2
def cusum_first_alarm(x, mu0, sigma, k=0.5, h=5.0):
    """Index of the first lower-CUSUM alarm, or -1."""
    raise NotImplementedError
```

```python check=14.2
x = np.r_[np.zeros(50), -2 * np.ones(20)]
assert cusum_first_alarm(x, 0.0, 1.0) == 53, "a shift of two SDs adds 1.5 per cycle, so the 4th shifted cycle crosses 5"
assert cusum_first_alarm(np.zeros(100), 0.0, 1.0) == -1, "no alarm without a shift"
assert cusum_first_alarm(np.ones(100) * 5, 0.0, 1.0) == -1, "an upward shift must not alarm the lower CUSUM"
assert cusum_first_alarm(np.r_[np.zeros(10), -10.0 * np.ones(3)] * 3 + 10, 10.0, 3.0, k=0.5, h=5.0) == 10, "a big drop alarms at once"
print("14.2 correct")
```

```python solution=14.2
def cusum_first_alarm(x, mu0, sigma, k=0.5, h=5.0):
    s = 0.0
    for i, v in enumerate(np.asarray(x, float)):
        s = max(0.0, s - (v - mu0) / sigma - k)
        if s > h:
            return i
    return -1
```

**14.3** Write `innovations(y, q, r, m0, P0)` for the local-level filter. Predict $P^-=P+q$, form the innovation $v_t=y_t-m$ with variance $S_t=P^-+r$, return the standardised innovations $v_t/\sqrt{S_t}$ for all $t$, then update with gain $K=P^-/S_t$.

```python exercise=14.3
def innovations(y, q, r, m0, P0):
    """Standardised innovations of a local-level Kalman filter."""
    raise NotImplementedError
```

```python check=14.3
z = np.asarray(innovations([1.0, 2.0], 0.5, 1.0, 0.0, 1.0))
assert np.allclose(z, [1 / np.sqrt(2.5), 1.4 / np.sqrt(2.1)], atol=1e-6), f"hand-computed values are {1 / np.sqrt(2.5):.4f} and {1.4 / np.sqrt(2.1):.4f}, you got {z}"
rng = np.random.default_rng(3)
x = np.cumsum(rng.normal(0, 0.3, 4000)); y = x + rng.normal(0, 1.0, 4000)
z = np.asarray(innovations(y, 0.09, 1.0, 0.0, 1.0))
assert abs(z.mean()) < 0.06 and abs(z.std() - 1) < 0.06, "with the true q and r the innovations should be about N(0, 1)"
assert abs(np.corrcoef(z[:-1], z[1:])[0, 1]) < 0.06, "and white"
print("14.3 correct")
```

```python solution=14.3
def innovations(y, q, r, m0, P0):
    m, P, out = m0, P0, []
    for yi in y:
        Pp = P + q
        S = Pp + r
        v = yi - m
        out.append(v / np.sqrt(S))
        K = Pp / S
        m, P = m + K * v, (1 - K) * Pp
    return np.array(out)
```

**14.4** Write `bh_reject(p, q)`: the Benjamini-Hochberg procedure. Return a boolean array in the original order that is `True` for the hypotheses rejected at false discovery rate `q`.

```python exercise=14.4
def bh_reject(p, q=0.05):
    """True where Benjamini-Hochberg rejects."""
    raise NotImplementedError
```

```python check=14.4
p = np.array([0.205, 0.001, 0.212, 0.039, 0.008, 0.216, 0.042, 0.074, 0.041, 0.06])
r = np.asarray(bh_reject(p, 0.05))
assert r.dtype == bool and r.shape == p.shape, "return a boolean array in the input order"
assert set(np.flatnonzero(r)) == {1, 4}, f"only 0.001 and 0.008 pass; got p-values {sorted(p[r])}"
from statsmodels.stats.multitest import multipletests
rng = np.random.default_rng(0)
for _ in range(20):
    pp = np.r_[rng.uniform(size=40), rng.uniform(size=10) ** 6]
    assert (np.asarray(bh_reject(pp, 0.1)) == multipletests(pp, alpha=0.1, method="fdr_bh")[0]).all(), "disagrees with statsmodels fdr_bh"
assert not np.asarray(bh_reject([0.5, 0.6], 0.05)).any(), "nothing to reject"
print("14.4 correct")
```

```python solution=14.4
def bh_reject(p, q=0.05):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ok = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    k = np.flatnonzero(ok).max() + 1 if ok.any() else 0
    out = np.zeros(len(p), bool)
    out[order[:k]] = True
    return out
```

## What a company would ask

**"Can you tell us which fault is coming from the sensors we have?"** A good answer says which faults the data carry (cooler and pump leak easily, valve with a model, accumulator weakly), gives block-split performance, and states that the test rig is easier than a plant.

**"Give us an alarm for the pump and tell us how often it will be wrong."** A good answer delivers a rule one technician can explain, the baseline procedure after each service, and the false alarm rate as an upper bound from the number of healthy cycles tested.

**"Our dashboards show 300 sensors; can you flag the ones that drifted?"** A good answer uses a two-sample test per sensor with a multiple-testing correction, lists them ranked by effect size, and warns that most of the list will be consequences of one cause.

## Interview

**Why is a random train/test split optimistic for sensor data?**

::: details Answer
Consecutive cycles are almost copies, so a random test row has a near twin in training. The model memorises the twin and its score reflects interpolation, not generalisation. Hold out blocks, or whole machines, or later time. Here the accumulator AUC falls from 1.000 to 0.893.
:::

**What do you check after fitting a Kalman filter?**

::: details Answer
The standardised innovations: mean near 0, standard deviation near 1, no autocorrelation (Ljung-Box), and approximate normality. Structure in them means the model misses dynamics, as the local level model did for the warming temperature. Also compare the average innovation variance with the one the filter predicts.
:::

**You test 85 sensors for drift and 4 have p below 0.05. What do you do?**

::: details Answer
Expect about 4 false positives from 85 independent tests at 5%, so this is no evidence. Apply Benjamini-Hochberg, look at effect sizes and plots, and check that the p-values are not saturated by correlation between neighbouring cycles. Report the sensors that survive, with the size of the shift.
:::

## Take it further

Replace the local level by a local linear trend (two states, level and slope) and refit the temperature. Do the innovations become white? Then try the raw PS1 traces: which plateau shifts first when the cooler degrades?

- Montgomery, D. C. *Introduction to Statistical Quality Control* (Wiley): control charts and CUSUM.
- Durbin, J. and Koopman, S. J. *Time Series Analysis by State Space Methods* (Oxford University Press): the filter and its diagnostics.
- Benjamini, Y. and Hochberg, Y. (1995), "Controlling the false discovery rate", *Journal of the Royal Statistical Society B* 57.
