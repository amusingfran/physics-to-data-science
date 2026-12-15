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

One table of 2,205 operating cycles of 60 seconds, 17 sensors each, summarised by mean, spread, minimum, maximum and slope, with the true condition of cooler, valve, pump leak and accumulator for every cycle. The data are real, from a hydraulic test rig at a university lab in Germany (UCI "Condition monitoring of hydraulic systems") where faults are set on purpose. The client and the presses are invented. A real press is noisier and fails slower, so treat every number here as a best case. Budget: 12 to 16 hours, two weeks.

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

## Before you start

::: details How many cycles does a press run per week?
You need it to turn a rate per cycle into false alarms per week. Ask. The reference uses 2,400 (one shift, one cycle a minute) and says so.
:::

::: details Which sensor, and does its normal level move?
Pick the feature on early data only. Then check whether "normal" shifts when something else changes. Check whether it does: compare the efficiency factor across the three cooler states. A fixed threshold from commissioning will be wrong after a cooler service.
:::

::: details How do you test an alarm on cycles that look alike?
Neighbouring cycles share a condition for about ten cycles at a time. Develop on the early part of the timeline and test on the last part. A random split would flatter the alarm.
:::

::: details What does "wrong once a week" mean for a finite log?
You observed a few hundred healthy cycles. Zero false alarms in them is not a rate of zero. Quote an upper limit, and say how long a silent trial would prove the target.
:::

::: details Is a one-line alarm possible for every fault?
Try the valve with the same honesty before you promise it.
:::

## Deliverable

1. `alarm_rule.md`: the rule in plain words, the numbers in it, and when to reset the baseline.
2. One chart a technician can read: efficiency factor by cycle with the alarm line and the leaks marked.
3. `test_report.csv`: per block, healthy and leaking cycles, false alarms and detections.
4. A one-page memo that starts with what to do and gives the false-alarm rate as a limit, not a promise.
5. A pilot plan: what to run silently, for how long, and what would make you change the rule.

Scoring (10 points):

- **2** The rule is a single sensor and a single number a technician can check.
- **2** The split respects time and the last block was touched only once.
- **2** False alarms per week are stated with an upper limit and the assumption behind cycles per week.
- **2** The baseline problem (cooler state) is found and handled in the rule.
- **2** The valve is not oversold.

## Reference solution

Develop on the first two thirds of the timeline (cycles 1 to 1464) and keep the last third (cooler at 100%, cycles 1465 to 2205) for one final test. Pick the sensor feature on the development part only.

```python
feats = [c for c in h.columns if c.split("_")[-1] in ("mean", "std", "min", "max", "slope")]
dev = h[h.cycle <= 1464]
auc = pd.Series({f: roc_auc_score(dev.pump_leak > 0, dev[f]) for f in feats})
rank = auc.sub(0.5).abs().sort_values(ascending=False)
print("best single features for pump leak on the development part (AUC, 0.5 = useless):")
print(auc[rank.index[:4]].round(3).to_string())
```

The rule: after each service, record about 300 cycles with a healthy pump. The baseline is their mean efficiency factor. Raise an alarm when it sits more than D below the baseline for three cycles in a row.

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

Now the final test on cycles the choice never saw, plus the first block as a warning.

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

How often will it be wrong per week? Zero false alarms in a finite sample does not mean zero. For zero events in $n$ trials the 95% upper limit on the rate is about $3/n$ (the rule of three).

```python
n_h = len(fh) + len(run_rule(733, D)[1].query("pump_leak == 0"))
fa_total = int(fh.alarm.sum()) + int(run_rule(733, D)[1].query("pump_leak == 0").alarm.sum())
upper = 3 / n_h
print(f"healthy cycles tested (two blocks): {n_h}, false alarms: {fa_total}")
print(f"95% upper limit: {100 * upper:.2f}% of cycles = {upper * CYCLES_PER_WEEK:.0f} false alarms per week at {CYCLES_PER_WEEK} cycles a week")
need = CYCLES_PER_WEEK * 3
print(f"to show fewer than 1 a week you need about {need:,} healthy cycles with no alarm, which is {need / CYCLES_PER_WEEK:.0f} weeks of silent running")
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

The valve is the harder half of the question. Test it the same honest way: whole blocks of 100 cycles held out together.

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
print("valve worn or not, AUC with blocks held out:", {k: round(v, 3) for k, v in out.items()})
```

::: details The memo to the client
**Subject: a pump-leak alarm you can explain in one minute**

**What to do.** Switch on a new pump-leak alarm, but run it silently for three weeks first, then connect it to the light. For the valve, do not change the light yet.

**The rule.** After every cooler service, record 300 cycles with a healthy pump and take the average efficiency factor (SE). Raise the alarm when SE has been more than 1.4 points below that average for three cycles in a row. Reset the baseline after any cooler service: it was 60.3 with the cooler at 3%, 59.7 at 20% and 58.9 at 100%.

**What it did on test data.** The line 1.4 sits in the gap between the worst healthy cycle (1.08 below baseline) and the mildest leak (1.66 below). On the last third of the log, which the choice never saw, it raised 0 false alarms in 195 healthy cycles, 185 of them with a worn valve or accumulator, and caught 240 of 246 leaking cycles. The six missed are the first two cycles of three of the six leak runs, so those leaks are flagged within about three minutes.

**What it cannot promise.** Over 381 healthy cycles tested we saw no false alarm, but that only limits the rate: at 2,400 cycles a week it could still be as high as 19 a week (95% limit). To show fewer than one a week you need about 7,200 clean cycles, three weeks of silent running. With a cooler near failure (3%) the rule gave 8 false alarm cycles in 186: fix the cooler first.

**The valve.** One sensor reaches an AUC of 0.78 and a two-question tree 0.85. A model using all 85 features reaches 0.995 with blocks held out, but nobody can explain it in a minute. Treat it as an advisory score in a later phase.

**Caveat.** These are lab-rig data with faults set on purpose.
:::

## What to charge and what to say no to

These figures are assumptions to adapt. A first engagement like this could be quoted as 12 to 16 hours at USD 60 to 75 an hour, so USD 800 to 1,200, fixed price, with the silent pilot report as a separate small item. Spend about three hours on the split and baseline questions, four on the rule and chart, three on the valve check, four on the memo and pilot plan.

Say no to:

- **"Zero false alarms".** Nobody can promise it from a finite log. Offer the limit and the trial.
- **A black-box valve alarm for the operators.** Offer an advisory score for technicians, after the pilot.
- **Tuning the threshold on the live light.** Run silently, then switch.
- **Guaranteeing detection on a different press.** The baseline is per machine and per service state.
