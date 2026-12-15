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

A hydraulic-unit maker wants to detect a leaking pump with the pressure sensors already on the machine. An operator needs a warning early enough to act and infrequent enough to trust. Cycles on a test rig often resemble their neighbours. Use some cycles to train a rule and set others aside to test it. A random split can put nearly identical neighbours on opposite sides. Holding out a whole block of consecutive cycles makes that shortcut harder.

A rule that looks good on randomly held-out cycles may fail on a new machine, and a pressure change can have several causes.

By the end you can

- turn a sensor trace into features and rank them for a fault,
- compare rules on held-out blocks of cycles,
- set a sequential leak alarm and estimate its wait between false alarms,
- check the errors from a filter and prioritise changes across sensors.

Use [ROC and grouped validation](07-magic-signal-background.html), [standard scores](02-probability-by-simulation.html), [multiple tests](05-goodness-of-fit-2.html) and [serial dependence](12-forecasting-load.html).

## The data

One row of `hydraulic` is a **cycle**, one 60-second operating interval on a German university test rig. The source is UCI's “Condition monitoring of hydraulic systems”. The rig operators set the cooler, valve, pump leak and accumulator conditions, so you have labels, or known states. An accumulator stores pressurised fluid. Plant records rarely give you this level of certainty about the fault labels.

A **waveform** is the time-ordered sequence of readings within one cycle. The original pressure and motor power channels record at 100 Hz, the flow channels at 10 Hz and the other channels at 1 Hz. Hz means readings per second. The raw table `hydraulic_ps1` retains PS1 pressure at 10 Hz for every twentieth cycle.

The main table summarises 17 channels of pressure, flow, temperature, motor power, vibration and cooling. Each channel contributes five features, or inputs for analysis, per cycle. A mean describes the level, the standard deviation the spread, the minimum and maximum the extremes, and the slope the direction and rate of change.

Load both tables and check their shapes and label ranges. `shift()` lines up the previous row beside the current one. The code marks where any label changes, then uses a cumulative sum to give each unchanged run a common ID.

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

| Design check | Output |
|---|---|
| Main table | 2,205 cycles by 91 columns |
| Raw PS1 table | 66,000 rows from 110 cycles |
| Cooler transitions | Cycles 733 and 1,465 |
| Median run of the same condition | 10 cycles |
| Lag-one correlation of `ps1_mean` | 0.716 |
| Lag-one correlation of `ts1_mean` | 1.000 at printed precision |

Lag-one correlation measures how readings one cycle apart move together, as in [Chapter 12](12-forecasting-load.html). Time order matters here. Plot one raw pressure trace from each cooler setting and compare them at the same time within the cycle.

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

Find the flat sections, or plateaus, at matching times. The 100% cooler trace sits a few bar higher across them. The plot compares example cycles under different settings and leaves open what other conditions contribute.

## From waveforms to features

What survives when you average a cycle? Take pressure readings $2,4,6$ bar and compare with $6,4,2$ bar at the same equally spaced times. The means are both 4 bar and the extremes match. The slope changes sign. Here a summary keeps the level while discarding when the extremes occurred. Keep raw traces for diagnosis, especially for a valve whose wear can affect how fast pressure moves between plateaus.

Which feature orders faulty cycles ahead of healthy ones? Recall the **ROC curve** from [Chapter 7](07-magic-signal-background.html). It compares the fraction of faults you catch with the fraction of healthy cycles you flag as you vary the cutoff. The **AUC**, area under that curve, also measures the probability that a randomly chosen faulty cycle scores higher than a randomly chosen healthy cycle, counting a tie as half. A score of 0.5 gives chance-level pair ranking.

Try faulty scores $1,2$ and healthy scores $3,4$. All four faulty–healthy pairs have the faulty score lower, so the AUC is $0/4=0$. Reverse the score's sign and you win all four pairs. For the sensor survey, rank features by distance from 0.5 so that a strong decrease can stand out.

Use the suffix of each column name to select the features. `roc_auc_score` uses the binary fault label and the numeric feature as its score. The output lists the feature name and its AUC in the original direction.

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

| Fault label | Leading feature | AUC in original direction |
|---|---|---:|
| Cooler below 100% | Cooling efficiency `ce_mean` | 0.000 |
| Valve below 100% | Efficiency factor `se_mean` | 0.218 |
| Pump leaking | Efficiency factor `se_mean` and flow `fs1_mean` | 0.010 each |

Cooling efficiency is close to the physical process affected by the cooler. Flow also makes sense for the pump. For the valve, pressure dynamics that matter may occur within a cycle even when its average pressure barely changes. These rankings use the whole rig data as a sensor survey.

**Quick check.** If a leak always reduces the flow below every healthy reading, does a low raw AUC disqualify that sensor?

::: details Answer
Use lower flow as the fault score, or reverse the sign to use a higher score for leaks. The raw AUC tells you the direction of separation.
:::

## Splits that respect blocks of cycles

Would a cooler rule work on cycles held out during fitting? A **fold** is a portion held out in one round of cross-validation. Fit on the other folds and test on the held-out fold. Keep whole blocks of consecutive cycles together so that fewer near-duplicates cross the split.

For a hand example use positions $0,1,2,3,4,5$, blocks of two and two folds. Floor division `//` produces block IDs $0,0,1,1,2,2$. The remainder operator `%` cycles them through folds $0,0,1,1,0,0$. A final short block stays together.

Fit a baseline, a reference rule for comparison, using cooling efficiency alone. In each training set, take the two class medians and put the threshold halfway between them. Evaluate accuracy, the fraction correctly labelled at that threshold, on the held-out blocks. `tr & good` selects rows that are both in training and labelled healthy.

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

| Cooler setting | Mean cooling efficiency | SD |
|---|---:|---:|
| 3% | 19.57 | 1.05 |
| 20% | 27.20 | 0.60 |
| 100% | 46.93 | 0.56 |

The last fold's fitted threshold is about 33.8. Accuracy is 0.998 in one fold and 1.000 in the other four. The wide separation of cooling efficiency makes the threshold a credible baseline for this rig. Feature selection from the survey used the whole data, so evaluation on a fresh machine would also test that choice.

Some faults may need several inputs. Compare random folds with `GroupKFold`, which keeps each 100-cycle block in a single fold. The classifier uses gradient boosting, fitting a sequence of decision trees that improve the current predictions. `cross_val_predict` returns a score for every row using the model from the round when that row was held out. Pool those scores and compute AUC for each split.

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

| Target | Random folds | Held-out blocks |
|---|---:|---:|
| Accumulator below 130 | 1.000 | 0.893 |
| Cooler below 100% | 1.000 | 0.995 |
| Valve below 100% | 0.999 | 0.994 |

Plot the same scores to see which result is most sensitive to how you split the data.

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

How long can one state span the split? For readings A, A, B, B, B, the run lengths are two and three. Compare each raw accumulator label with its predecessor using `shift()`. The cumulative sum of the change flags assigns one identifier to each uninterrupted run.

```python
state_change = h.accumulator.ne(h.accumulator.shift())
state_lengths = h.groupby(state_change.cumsum()).size()
print("Median cycles per accumulator state:", state_lengths.median())
```

The median run lasts 133 cycles, longer than one block. This measures the original state labels. Combining several labels into a binary fault flag can make a run longer still.

The accumulator shows the largest drop. Its state persists in long stretches, making a randomly held-out neighbour easier to rank. Blocks reduce train/test leakage, here the sharing of near-duplicate cycles, but neighbouring blocks still meet at their edges. For a future-time or new-machine decision, use later cycles or separate machines as held-out units. This rig cannot estimate performance across machines.

**Quick check.** Would shuffling the rows before assigning consecutive blocks protect against temporal leakage?

::: details Answer
Keep the original order when you assign blocks. Shuffling first breaks the neighbouring cycles you intended to keep together.
:::

## Control charts and CUSUM

Can you detect a drop in pump pressure as it happens? A **control chart** compares a sequence of measurements with limits based on a reference process. Use PS3, a pressure channel measured in bar. Estimate its centre and spread from a calm stretch where the cooler is at 20% and the other settings are unchanged.

Write $z_t=(x_t-\mu_0)/\sigma$, with pressure $x_t$ on cycle $t$, reference mean $\mu_0$ and reference standard deviation $\sigma$. For a hand example, if the reference is 10 with SD 2, a reading of 4 gives $(4-10)/2=-3$. The rule below flags values strictly beyond either limit.

For a standard normal observation the probability of exceeding three SDs on a specified side is about 0.00135, giving 0.27% for both sides. This is a per-cycle reference. To judge whether any cycle in a window crosses a limit, the score is the maximum $|z_t|$ over that window. Its probability depends on window length and dependence.

Build the reference from cycles 733–932. Standardise the subsequent cycles through 1,464 and compare flags with the known pump labels. A **false alarm** is a flag when the target fault is absent. The code counts such flags and prints the expected count under the ideal normal reference.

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
```

| PS3 check | Result |
|---|---:|
| Reference mean and SD | 1.782 and 0.014 bar |
| Monitored cycles | 532 |
| Healthy cycles beyond the limits | 0 of 204 |
| Expected flags among healthy cycles under the normal model | 0.6 |
| Leaking cycles beyond the limits | 154 of 328 |

The point rule misses many leaking cycles. Weak leaks can move the pressure below the reference while keeping it inside the limit. Zero observed false flags gives limited evidence about the real false alarm rate. The calm baseline can also understate later variation. Under independent normal sampling, the relative standard error of the sample SD is approximately $1/\sqrt{2(n-1)}$, about 5% for the 200 reference cycles. Dependence can make that estimate too small.

What if several small drops arrive in a row? A lower **CUSUM**, short for cumulative sum, accumulates downward deviations beyond an allowance and resets to zero when evidence reverses.

$$S_t=\max(0,S_{t-1}-z_t-k).$$

Start at $S_0=0$ before reading the first cycle. A sufficiently negative $z_t$ raises the score. The allowance $k$ determines which sustained drops accumulate, and the threshold $h$ sets when the score alarms. In the example behind exercise 14.2, four successive $z_t$ values of $-2$ each add $2-0.5=1.5$. The successive scores are $1.5,3,4.5,6$, so the fourth crosses $h=5$.

Compute the running scores on the monitored cycles and extract the first labelled leak and first score above the threshold. `enumerate` supplies an array position and the corresponding reading together.

```python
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
```

The first leak is at cycle 943 and the alarm is at 944. The **detection delay** is the time from onset to the first flag, here one cycle. This episode has a strong shift. Smaller persistent drops give a better reason to test the cumulative rule.

An alarm threshold also sets the wait for a false flag. The **average run length** is the expected number of cycles before a first alarm under stated conditions. For independent readings with per-cycle alarm probability $p$, a point rule has average run length $1/p$. A CUSUM uses previous values, so simulate whole streams to estimate its wait. Here the simulated healthy stream has independent standard normal readings.

```python
rng = np.random.default_rng(1)
def run_length(n_max=5000):
    s = 0.0
    for t in range(1, n_max + 1):
        s = max(0.0, s - rng.normal() - 0.5)
        if s > 5:
            return t
    return n_max
waits = np.array([run_length() for _ in range(1500)])
arl = waits.mean()
print("Fraction reaching the cap (including any last-cycle alarms):", (waits == 5000).mean())
print(f"capped in-control mean wait for this CUSUM: {arl:.0f} cycles; for a 3-sigma chart: {1 / 0.00135:.0f} (one side)")
```

The one-sided point rule gives about 741 cycles and the lower CUSUM simulation gives 945. The simulation stops at 5,000 cycles. A stream without an alarm by then has a censored wait, meaning we only know it lasted at least that long. The average of the capped waits can underestimate the true mean. Changing the baseline, threshold or dependence changes the result. Re-estimate the baseline on verified healthy cycles after service and validate the rule on later runs.

::: details Going deeper
For independent normal readings, the log-likelihood ratio for a specified lower mean is proportional to the evidence increment $-z_t-k$ when $k$ is half the target drop in SD units. The reset lets the CUSUM accumulate evidence from an unknown onset. This is related to Wald's sequential likelihood reasoning. The simulation caps waits at 5,000 cycles, so it estimates a restricted mean and can undercount long waits.
:::

Plot the point readings and the accumulated evidence on a shared cycle axis.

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

In the lower panel, a threshold crossing marks an alarm. Values after the crossing keep accumulating in this plot. An operating procedure would specify what the operator checks and when the alarm resets.

**Quick check.** A sustained small drop clears the CUSUM allowance each cycle while staying inside the point limits. Which rule can flag it?

::: details Answer
The CUSUM adds the positive increments until it crosses its threshold. The point chart checks each cycle separately.
:::

## A Kalman filter in one dimension

Is a noisy reading evidence that the underlying level changed? A **Kalman filter** predicts a hidden state, measures how far the reading is from that prediction and updates its estimate. A **local-level model** treats the state as a level that changes by random increments, with a separate noise term for the sensor reading.

$$x_t=x_{t-1}+w_t,\qquad y_t=x_t+e_t.$$

Here $x_t$ is the hidden level, $y_t$ the observed value, $w_t$ a process increment of variance $q$, and $e_t$ a measurement error of variance $r$. The Gaussian model assumes independent, zero-mean increments and errors. Process variance describes how much the machine level moves between readings. Measurement variance describes how far the sensor reading wanders around the level.

Do the first update from exercise 14.3. Let the old estimate be $m=0$ with variance $P=1$. Take $q=0.5$, $r=1$ and a new reading $y_t=1$. Predict the same level with variance $P^-=P+q=1.5$. The **innovation** $v_t=y_t-m=1$ is the reading minus its prediction made before seeing it. Its variance is $S_t=P^-+r=2.5$.

The **gain** $K=P^-/S_t=0.6$ weights the innovation. The updated estimate is $m+Kv_t=0.6$, and the updated variance is $(1-K)P^-=0.6$. Record the standardised innovation $v_t/\sqrt{S_t}=1/\sqrt{2.5}$ before updating. Use the updated estimate and variance to predict the next cycle.

Implement that recursion. `np.empty` allocates an array whose entries the loop fills. Return the updated means, the innovations and their predicted variances in separate arrays.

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
```

Each position in the returned innovation array describes the error made before that position's update. Check this sequence for information the model missed. Under the correctly specified Gaussian model with known parameters and appropriate initialisation, the standardised innovations are independent standard normals. Look for a mean near zero and an SD near one.

Use Ljung–Box from [Chapter 12](12-forecasting-load.html) to check for autocorrelation jointly through lag 10. Use Shapiro–Wilk to check whether the distribution departs from normality. Both diagnostics flag specific departures. A p-value that stays above the rejection threshold leaves that departure unresolved. The Ljung–Box reference is approximate even for raw data and its calibration can change after fitting the model.

Fit $q,r$ by maximising the likelihood of the innovation sequence. The first reading starts the filter in this code, so exclude its innovation from fitting and diagnostics.

::: details Going deeper
The Gaussian negative log-likelihood contribution of one innovation is $\tfrac12[\log S_t+v_t^2/S_t]$ up to a constant. This charges for both a large assigned variance and an error large relative to that variance. The optimiser works with log variances, then `np.exp` maps them back to positive $q,r$. The helper reruns the filter at each candidate pair.
:::

```python
def fit_and_test(y):
    nll = lambda th: 0.5 * np.sum(np.log(local_level(y, *np.exp(th))[2][1:]) + (lambda v, S: v[1:] ** 2 / S[1:])(*local_level(y, *np.exp(th))[1:]))
    q, r = np.exp(minimize(nll, [0.0, 0.0], method="Nelder-Mead").x)
    mean, v, S = local_level(y, q, r)
    z = (v / np.sqrt(S))[1:]                       # drop the first, which only starts the filter
    return dict(q=q, r=r, mean=mean, z=z, sd=z.std(ddof=1), lb=acorr_ljungbox(z, lags=[10]).lb_pvalue.iloc[0], sw=stats.shapiro(z).pvalue)
```

The fit helper returns a dictionary with estimates and diagnostics. Apply it to flow `fs1_mean` and temperature `ts1_mean` in the same reference interval used above.

```python
win = h[(h.cycle >= 733) & (h.cycle <= 932)]
fits = {"fs1_mean": fit_and_test(win.fs1_mean.to_numpy()), "ts1_mean": fit_and_test(win.ts1_mean.to_numpy())}
for k, f in fits.items():
    print(f"{k}: q={f['q']:.3g} r={f['r']:.3g} | innovations SD {f['sd']:.2f}, Ljung-Box(10) p={f['lb']:.3f}, Shapiro p={f['sw']:.3f}")
```

| Signal | Process variance $q$ | Sensor variance $r$ | Innovation SD | Ljung–Box p | Shapiro–Wilk p |
|---|---:|---:|---:|---:|---:|
| Flow | $7.47\times10^{-6}$ | $2.31\times10^{-5}$ | 1.00 | 0.602 | 0.398 |
| Temperature | 0.0169 | $1.08\times10^{-16}$ | 0.94 | rounds to 0.000 | rounds to 0.000 |

Plot the standardised errors at successive cycles. Notice how a plausible SD can coexist with long stretches on one side of zero.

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

The flow diagnostics are compatible with the local-level model in this interval. The temperature errors start below zero and recover slowly as the oil warms following the cooler change. The fitted measurement variance is close to zero, while the errors show systematic structure. Treat that fit as a reason to revise the model before interpreting its noise estimates.

**Quick check.** When a forecast is late to follow a rising temperature, what pattern would you expect in its innovations?

::: details Answer
Repeated positive innovations indicate the observations run above the predictions. A pattern in either direction can reveal missed temperature dynamics.
:::

## Drift over many sensors

Which feature distributions changed between two time windows? A change in the distribution of a measured input is **drift**. Use the two-sample Kolmogorov–Smirnov (KS) statistic, the largest gap between the sample cumulative fractions at a common cutoff, as in [Chapter 2](02-probability-by-simulation.html). For samples $1,2$ and $3,4$, the cutoff 2 puts all of the first sample below or at it and none of the second, giving a gap of one.

One p-value per feature gives many chances to flag something by accident. Recall [Benjamini–Hochberg](05-goodness-of-fit-2.html) (BH). It aims to control the **false discovery rate**, the expected false fraction among rejections, counting zero when there are no rejections. This requires valid p-values and independence or suitable positive dependence.

Sort $m$ p-values from smallest to largest. Find the last rank $i$ for which $p_{(i)}\le qi/m$, where $p_{(i)}$ is the p-value at rank $i$ and $q$ is the target false discovery rate. Reject through that rank. For $0.010,0.025,0.20$ and $q=0.06$, the cutoffs are $0.02,0.04,0.06$. The last passing rank is the second, so flag the first two.

Define the rule. `np.argsort` returns the positions that sort the input. Use those positions to return the flags in the original feature order.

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
```

The result is a Boolean array with one flag per feature. Now compare alternating blocks within a stable reference window, a later stable window at another cooler setting and a later window where other faults vary at the same cooler setting. The first comparison checks how the procedure behaves within one labelled regime. It can still contain temporal changes.

```python
A = h[(h.cycle >= 733) & (h.cycle <= 932)]            # stable window, cooler 20%
B = h[(h.cycle >= 1465) & (h.cycle <= 1664)]          # stable window, cooler 100%
chunk = (np.arange(len(A)) // 10) % 2                 # alternate blocks of ten cycles inside A: comparison within one operating window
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

| Comparison across 85 features | Raw p below 0.05 | BH flags |
|---|---:|---:|
| Alternating blocks of the same window | 0 | 0 |
| Cooler 20% versus 100% | 80 | 80 |
| Same cooler, later cycles with other faults | 73 | 73 |

The same-window p-values have median 0.70 and the uniformity check prints 0.000 at its display precision. Nearby blocks can move together and make the two samples look more similar than independent draws. The KS reference assumes independent observations, and features on the same rig also produce dependent test results. Treat this check as descriptive evidence about calibration. The nominal BH rate may not apply to these windows.

Plot sorted p-values against the BH cutoffs. Look for the last rank at or below the red line and use the whole prefix through that rank.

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

The smallest p-values in the cooler comparison include cooling efficiency, temperatures TS3 and TS4, and flow FS1. BH changes little here because so many p-values are tiny. A list of changed features helps prioritise investigation. Check the magnitude and direction of the shifts and compare them with operating labels before attributing a cause.

**Quick check.** The cooler setting stays fixed and several features change together. What can you tell the operator?

::: details Answer
Report which readings changed and by how much. Check other machine settings, the time order and the physical pathways to diagnose the source of those changes.
:::

| If you see | Use |
|---|---|
| Neighbouring cycles with similar labels | Hold out blocks and check for similarity across edges |
| A persistent downward pressure shift | Lower CUSUM with a validated reference |
| Structure in the prediction errors | Inspect the standardised innovations and revise the state model |
| Several feature distributions changing | Rank shifts and assess the validity of the test reference |

Keep time order when you validate. Measure alarm delay and false flags separately. Use diagnostics to decide which part of a rule or model to revisit.

## Exercises

**14.1** Write `block_folds(n, block, k)` to return a fold ID from 0 to `k-1` for each of `n` rows. Keep consecutive blocks of `block` rows together, including a short final block, and distribute blocks as evenly as possible.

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

**14.2** Write `cusum_first_alarm(x, mu0, sigma, k=0.5, h=5.0)` for a drop in the mean. Standardise each reading and update the lower CUSUM. Subtract the allowance from the evidence for a drop. Check the sign by asking what a reading at the target mean should add to a score of zero. Return the zero-based position of the first value strictly above `h`, or `-1` if it never crosses.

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

**14.3** Write `innovations(y, q, r, m0, P0)` for the local-level filter. Start at mean `m0` and variance `P0`. At each step save the standardised innovation before updating the mean and variance. Return every saved value, including the first.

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

**14.4** Write `bh_reject(p, q)`. Sort the p-values, find the largest passing rank, then return the flagged prefix as a Boolean array in the original input order.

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

- **“Which faults can you identify with our sensors?”** Give results on held-out blocks and explain which faults have a direct signal. State what evidence a trial on a second machine would add.
- **“How often will the pump alarm be wrong?”** Give the rule, baseline procedure after service and observed delay. Report an upper bound on the false alarm rate from healthy exposure with the assumptions used to handle repeated cycles.
- **“Which of our dashboard sensors drifted?”** Report ranked changes with effect sizes, the windows and the multiple-testing rule. Use operating context to connect several changed readings to a possible common cause.

## Interview

**Why can a random train/test split overstate performance on sensor data?**

::: details Answer
The test fold can contain neighbours of cycles in training, with almost the same conditions and readings. Hold out contiguous blocks, later periods or whole machines, depending on where the rule will be used.
:::

**What do you check after fitting a Kalman filter?**

::: details Answer
Inspect the standardised innovations for a mean near zero, variance near one, little autocorrelation and approximate normality. Compare observed error sizes with the predicted innovation variances. Repeated structure suggests dynamics that the model missed.
:::

**Four of 85 features have p below 0.05. What do you do?**

::: details Answer
If all nulls hold and the tests have valid uniform p-values, the expected count at that cutoff is $85(0.05)=4.25$. Inspect individual p-values, effect sizes and plots. Apply a multiple-testing procedure with attention to time dependence and the validity of the p-values.
:::

## Take it further

Add a slope to the hidden state to make a **local linear trend** model. Refit the temperature and check whether its innovations lose their autocorrelation. Then inspect the raw PS1 traces to determine which plateau responds first when the cooler degrades.

- Montgomery, D. C. *Introduction to Statistical Quality Control* (Wiley).
- Durbin, J. and Koopman, S. J. *Time Series Analysis by State Space Methods* (Oxford University Press).
- Benjamini, Y. and Hochberg, Y. (1995), “Controlling the false discovery rate”, *Journal of the Royal Statistical Society B* 57.
