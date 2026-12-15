---
id: "B07"
title: The alarm nobody trusts
part: clients
weeks: "15"
hours: 14
data: [hydraulic]
summary: A press maker's pump alarm cries wolf, so operators ignore it. Build one simple alarm, say how often it will be wrong per week, and say what the data cannot promise.
client: a small maker of hydraulic presses
sector: industry
budget: 12 to 16 hours, USD 800 to 1,200 (an assumption, see the last section)
---

## The message

> **Subject:** the alarm
>
> Hi, our presses have a warning light for the hydraulic pump and the valve. It goes off for no reason so often that the operators now ignore it, and last month a pump leak ran for two days before anyone looked. I want an alarm they will believe. It has to be something a technician can explain to a new operator in one minute, not a black box. If it is wrong more than about once a week per press they will stop trusting it again. Can you do it with the sensor logs we have?
>
> Thanks, the service manager

## What you have

Would you connect the new rule to the warning light? By the end you can screen a sensor on early cycles, trace the alarm by hand, estimate how often it could be wrong, and design a silent pilot. Review [ranking scores](07-magic-signal-background.html) and [hydraulic sensor alarms](14-sensors-hydraulic.html).

A row is one 60-second operating cycle. For each of 17 sensors, the table gives its mean, standard deviation, minimum, maximum and slope during the cycle. It also records the set condition of the cooler, valve, pump and accumulator. A healthy cycle in this brief means a cycle with no pump leak. Other components can still be worn.

The 2,205 cycles come from a university test rig in Germany (UCI, *Condition monitoring of hydraulic systems*). The lab sets faults deliberately. The client and the presses are fictional. Treat the rig as a best-case test. Field sensors can be noisier and faults can develop more gradually. You have 12 to 16 hours and two weeks to deliver the analysis.

Run the setup and read the cooler table in cycle order. The comparison with `shift()` lines up each row with its predecessor. Whenever any condition changes, the cumulative sum starts a new run.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from sklearn.metrics import roc_auc_score

h = load("hydraulic")
CYCLES_PER_WEEK = 2400      # assumption: one press, one 8-hour shift, five days, one 60-second cycle a minute
print(h.shape, "| cycles per week assumed:", CYCLES_PER_WEEK)
print("pump leak levels (0 none, 1 weak, 2 severe):", h.pump_leak.value_counts().sort_index().to_dict())
print(h.groupby("cooler").cycle.agg(["min", "max", "size"]).to_string())
r = (h[["cooler", "valve", "pump_leak", "accumulator"]] != h[["cooler", "valve", "pump_leak", "accumulator"]].shift()).any(axis=1).cumsum()
print("typical run of cycles with the same condition:", int(h.groupby(r).size().median()))
```

The cooler states occupy successive blocks. A run of unchanged conditions typically lasts ten cycles. Both observations matter when you decide which rows to keep apart.

## Before you start

::: details What counts as a false alarm?
Agree on whether the client counts each cycle with the light on or each separate episode. The notebook counts alarm cycles while the pump is healthy. Ask about the duty schedule too. One cycle a minute for an eight-hour shift gives $60\times8\times5=2{,}400$ cycles per week.
:::

::: details How would a technician set the baseline?
Agree on how to verify the pump is healthy, who records the reference cycles, and when to reset. A baseline is the normal level you compare against. Check whether it changes across cooler states before choosing a fixed threshold.
:::

::: details Where do you develop and where do you test?
Use early cycles to pick a feature and threshold. Keep the final block untouched until the rule is fixed. Shuffling rows would spread nearly identical operating conditions across development and test.
:::

::: details What evidence would justify turning on the light?
Agree on a false-alarm target, a unit of counting, and how to check detection delay. A silent pilot records when the rule would fire while leaving the operator light alone. Log maintenance and confirm whether each alert came from a real pump leak.
:::

::: details Can the same approach cover the valve?
Treat it as a separate fault with separate labels. Ask whether a score technicians consult during diagnosis would be useful if a rule operators can explain is hard to find.
:::

::: details A small example before you commit to a method
Draw the alarm state after each cycle. With a two-cycle persistence rule, low, low, normal produces one trigger on the second reading. Decide when normal readings reset the alarm. Count the delay from leak onset to the first trigger and keep missed leaks separate. To bound false alarms, state how many healthy cycles the plant runs in a week and whether neighbouring alarms count as one episode.
:::

## Deliverable

Count a false activation when the warning switches from off to on while the pump is healthy. Consecutive lit cycles form one episode until the warning resets. Also report the number of lit healthy cycles so readers can distinguish the two rates.

Use early cycles to choose the rule, count healthy and leaking cycles separately, and reserve the last block for the fixed rule. Report alarm cycles and leak-run delays in their own units.

1. Write `alarm_rule.md` with the sensor, threshold, persistence requirement and reset procedure.
2. Make a chart of efficiency factor by cycle, with the threshold and known leaks marked.
3. Export one row per block to `test_report.csv` with healthy and leaking cycles, false alarms and detections.
4. Write a one-page memo that leads with the decision and gives a conditional upper limit on the false-alarm rate.
5. Specify what the pilot logs, when to review it, and what would keep the light disconnected.

Score two points each for a rule a technician can check, a final time block used only for evaluation, a weekly upper limit with the duty assumption, a baseline that accounts for cooler state, and a valve recommendation supported by its own evidence.

## Reference solution

### Which sensor gives you a usable signal?

Develop on cycles 1 to 1464. Reserve cycles 1465 to 2205, all at the final cooler state, for evaluation of the frozen rule. This also tests a change in operating state.

Use the area under the ROC curve (AUC) from [Chapter 7](07-magic-signal-background.html). It measures how often a randomly chosen leaking cycle gets a higher score than a randomly chosen healthy cycle, counting ties as half. A value near zero can be useful when the fault makes the reading fall. The code ranks features by distance from 0.5. The dictionary inside `pd.Series` associates each feature name with its score.

```python
feats = [c for c in h.columns if c.split("_")[-1] in ("mean", "std", "min", "max", "slope")]
dev = h[h.cycle <= 1464]
auc = pd.Series({f: roc_auc_score(dev.pump_leak > 0, dev[f]) for f in feats})
rank = auc.sub(0.5).abs().sort_values(ascending=False)
print("best single features for pump leak on the development part (AUC, 0.5 = useless):")
print(auc[rank.index[:4]].round(3).to_string())
```

Mean flow (`fs1_mean`) and mean efficiency factor (`se_mean`) both print as 0.013. Low readings indicate leaks for both. Carry the efficiency factor forward as the single reading the technician will track.

### How long should the drop last?

Suppose confirmed healthy readings are 60 and 62, so your baseline is 61. Try later readings of 59, 60, 59 and 59 with a threshold of 1.4 percentage points. The drops are 2, 1, 2 and 2. The second reading breaks the run. After the fourth reading you still have only two consecutive drops over the threshold.

In the rig code, `run_rule` uses the confirmed healthy cycles within the first 300 records of each block. In the field, collect the reference while the pump is known to be healthy. `.iloc` slices by row position, and `.rolling(persist).sum()` counts the true comparisons in each trailing window. The rule flags every cycle whose full window is below the line.

```python
def run_rule(start, D, ref_n=300, persist=3):
    blk = h[(h.cycle >= start) & (h.cycle < start + (732 if start < 1465 else 741))].reset_index(drop=True)
    ref = blk.iloc[:ref_n]
    base = ref[ref.pump_leak == 0].se_mean.mean()
    test = blk.iloc[ref_n:].copy()
    test["drop"] = base - test.se_mean
    test["below"] = test["drop"] > D
    test["alarm"] = test.below.rolling(persist).sum() == persist
    return base, test

base2, t2 = run_rule(733, 1.4)
healthy, leak = t2[t2.pump_leak == 0], t2[t2.pump_leak > 0]
print(f"development block (cooler 20%): baseline {base2:.2f}; largest drop on a healthy-pump cycle {healthy['drop'].max():.2f}, smallest drop on a leaking cycle {leak['drop'].min():.2f}")
D = round((healthy["drop"].max() + leak["drop"].min()) / 2, 1)
print("chosen D, the middle of the gap:", D)
```

Read the separation in the development block before looking at the final test. The largest healthy drop was 1.08 points and the smallest leak drop was 1.66. Their midpoint is $(1.08+1.66)/2=1.37$, which the code rounds to a 1.4-point threshold.

**Quick check.** If the next reading in the hand example is 59, when does the rule first fire?

::: details Answer
On that fifth reading. The last three drops are each 2 points. The earlier isolated drop has left the trailing window.
:::

### What did the fixed rule catch?

Read the block table as three different kinds of evidence. Use `res` for the CSV, including the block labels so the reader can distinguish development from final evaluation. For delay, the code groups consecutive cycles of the same recorded pump condition. On each leaking run with any alarm, `argmax()` gives the position of the first true flag, starting at zero.

```python
rows = []
for name, start in [("cooler 3%  (warning)", 1), ("cooler 20% (development)", 733), ("cooler 100% (final test)", 1465)]:
    base, t = run_rule(start, D)
    hl, lk = t[t.pump_leak == 0], t[t.pump_leak > 0]
    rows.append({"block": name, "baseline": round(base, 2), "healthy cycles": len(hl), "false alarm cycles": int(hl.alarm.sum()),
                 "leaking cycles": len(lk), "detected": int(lk.alarm.sum())})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
final = run_rule(1465, D)[1]
fh = final[final.pump_leak == 0]
others = ((fh.valve < 100) | (fh.accumulator < 130)).sum()
print(f"final test: {len(fh)} healthy-pump cycles, {others} of them with a worn valve or accumulator, false alarms: {int(fh.alarm.sum())}")
ep = final.assign(run=(final.pump_leak != final.pump_leak.shift()).cumsum())
delays = [int(g.alarm.to_numpy().argmax()) for _, g in ep[ep.pump_leak > 0].groupby("run") if g.alarm.any()]
print("cycles from the start of each leak run to the alarm:", delays, "of", ep[ep.pump_leak > 0].run.nunique(), "runs")
```

| Cooler state and role | Baseline SE (%) | False alarm cycles / healthy cycles | Flagged cycles / leaking cycles |
|---|---:|---:|---:|
| 3%, warning | 60.29 | 8 / 186 | 240 / 246 |
| 20%, development | 59.68 | 0 / 186 | 240 / 246 |
| 100%, final test | 58.93 | 0 / 195 | 240 / 246 |

In the final block, 185 of the healthy-pump cycles still had a worn valve or accumulator. The six missed leaking cycles were at the start of runs. The delay list gives the offset from each run's first recorded cycle, either zero or two cycles. A zero can occur when the window already includes low readings from a preceding leak level. An offset of two is the third cycle of the run, about three minutes from its start when timing by completed cycles.

### What does a zero count buy you?

If each of $n$ healthy cycles independently fires with constant probability $p$, the chance of zero false alarms is $(1-p)^n$. With three independent cycles and $p=1/2$, that chance is $(1/2)^3=1/8$. For a one-sided 95% upper limit, solve $(1-p)^n=0.05$, giving $1-0.05^{1/n}$. For large $n$ this is about $3/n$, the rule of three. Multiply by weekly healthy cycles to express the upper limit in alarm cycles per week.

```python
n_h = len(fh) + len(run_rule(733, D)[1].query("pump_leak == 0"))
fa_total = int(fh.alarm.sum()) + int(run_rule(733, D)[1].query("pump_leak == 0").alarm.sum())
upper = 3 / n_h
print(f"healthy cycles tested (two blocks): {n_h}, false alarms: {fa_total}")
print(f"Illustrative pooled 95% upper limit: {100 * upper:.2f}% of cycles = {upper * CYCLES_PER_WEEK:.0f} false alarms per week at {CYCLES_PER_WEEK} cycles a week")
need = CYCLES_PER_WEEK * 3
print(f"for a rule-of-three upper limit of 1 per week use {need:,} healthy cycles with no alarm, which is {need / CYCLES_PER_WEEK:.0f} weeks of silent running")
fig, ax = plt.subplots(figsize=(7.2, 3.8))
sub = h[h.cycle >= 733]
ax.plot(sub.cycle, sub.se_mean, color=C.muted, lw=0.7, label="efficiency factor")
for lvl, col, lab in [(1, C.orange, "weak leak"), (2, C.red, "severe leak")]:
    s_ = sub[sub.pump_leak == lvl]
    ax.scatter(s_.cycle, s_.se_mean, s=5, color=col, label=lab, zorder=3)
for start, end in [(733, 1464), (1465, 2205)]:
    b, _ = run_rule(start, D)
    ax.hlines(b - D, start + 300, end, color=C.blue, lw=2, label="alarm line" if start == 733 else None)
ax.set_xlabel("cycle (one per 60 s)")
ax.set_ylabel("efficiency factor SE (%)")
ax.set_title("Leaks sit below the line after service, nothing healthy does")
ax.legend(ncol=2, fontsize=8)
plt.show()
```

The printed 0.79%, or about 19 false alarm cycles a week, pools 381 healthy cycles including the block used to set the threshold. Treat it as illustrative arithmetic. Using just the final block, the same approximation gives $3/195\times2{,}400\approx37$ alarm cycles a week under independence. Neither calculation captures the dependence of consecutive cycles, whose trailing windows overlap.

Use the chart to compare drops with each service-specific line. The line is a per-cycle comparison. The actual alarm also requires persistence. The 3% cooler block gives reason to service a failing cooler before deploying the rule.

At the assumed duty rate the formula puts one alarm cycle a week near $n=3\times2{,}400=7{,}200$ independent healthy cycles with zero alarms, about three weeks' worth. Use that as a planning benchmark. Before the pilot, agree how to count episodes and compare whole shifts or operating runs so the uncertainty reflects clustering. Review field false alarms and known leak delays before wiring the light. A week with no confirmed leak contributes information about false alarms and leaves detection untested.

**Quick check.** You see zero false alarms in a full week with no known leaks. What has the week tested?

::: details Answer
It contributes healthy runtime toward the false-alarm assessment. It tells you nothing about how quickly the rule catches a leak. Check that the pump really was healthy before counting the runtime.
:::

### Should the valve light change?

Read the first valve score as a screen across the entire dataset. The tree and boosted model scores instead predict cycles from batches of 100 held out of fitting. The splits mix time periods, so they do not reproduce a forward test on a new press.

```python
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
yv = (h.valve < 100).astype(int).to_numpy()
grp = ((h.cycle - 1) // 100).to_numpy()
best1 = float(pd.Series({f: roc_auc_score(yv, h[f]) for f in feats}).sub(0.5).abs().max() + 0.5)
out = {"best single sensor feature": best1}
for name, m in [("tree, 2 questions", DecisionTreeClassifier(max_depth=2, random_state=0)),
                ("gradient boosting, 85 features", HistGradientBoostingClassifier(max_iter=100, random_state=0))]:
    p = cross_val_predict(m, h[feats], yv, cv=GroupKFold(5), groups=grp, method="predict_proba")[:, 1]
    out[name] = roc_auc_score(yv, p)
print("valve AUC (first score in sample, learned models block-held-out):", {k: round(v, 3) for k, v in out.items()})
```

| Valve score | AUC |
|---|---:|
| Best single feature screened on all rows | 0.782 |
| Tree with at most two questions per prediction | 0.845 |
| Boosted trees using 85 features | 0.995 |

A high AUC describes ranking across thresholds. The operator needs a particular threshold with tolerable false alarms and delays. Keep the boosted score as a candidate for later evaluation with technicians.

::: details Going deeper
`GroupKFold` puts an entire batch in one fold. `cross_val_predict` fits on the other folds and returns a prediction for each held-out row. The probability array has a column per class. `[:, 1]` takes the worn-valve score. Boosting builds a sequence of trees that improve the combined prediction.
:::

::: details Memo to the client
**Subject — A silent pilot for the pump-leak rule**

Pilot the pump rule with the light disconnected. In each 300-cycle calibration window the rig supplied 218 verified healthy readings. For field commissioning after cooler service, average 300 confirmed healthy cycles as a proposed protocol. Recheck the threshold under that new protocol before relying on it. Flag after three consecutive readings more than 1.4 percentage points below that baseline. Leave the valve light as it is.

The final rig block gave zero false alarm cycles out of 195 healthy-pump cycles. All six leak runs raised a flag by their third cycle. With the cooler near failure, the rule flagged 8 of 186 healthy-pump cycles. Service the cooler first.

Three weeks is a starting estimate based on the assumed shift and independent healthy cycles. Set the review date using the actual healthy runtime, clustering of alerts and evidence on detection. These faults were staged on a rig. Commission each field press separately.
:::

## What to charge and what to say no to

Allow 12 to 16 hours at an assumed USD 60 to 75 per hour. A fixed quote of USD 800 to 1,200 covers the rule, chart, test report and memo. Quote the silent pilot report separately. An example work plan is three hours on the split and baseline, four on the rule and chart, three on the valve and four on the memo and pilot plan.

Decline a zero-false-alarm promise, live tuning on the operator's light and a detection guarantee for another press. Offer silent commissioning with a baseline for each machine and service state. Scope any valve advisory score as a later test with technicians.
