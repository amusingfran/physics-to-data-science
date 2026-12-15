---
id: "B10"
title: Use AI to predict failures
part: clients
weeks: "19"
hours: 14
data: [secom]
summary: A small chip plant wants to buy AI that predicts which units will fail. Run the honest test, then answer yes, no or not yet, and say what data would change the answer.
client: a small semiconductor plant
sector: industry
budget: 12 to 16 hours, USD 900 to 1,400 (an assumption, see the last section)
---

## The message

> **Subject:** AI for our line
>
> Hello, a vendor showed us a platform that "uses AI to predict which units will fail before they leave the line". It costs a lot and they want a decision this quarter. We have one file from our line: each unit has hundreds of sensor readings and a pass or fail result. Can you tell me if this is real for us, or whether we are wasting money? I am an owner, not an engineer, so I need yes, no or not yet, with the reason in plain words. If the answer is not yet, tell me what to do in the meantime.
>
> Regards, the owner

## What you have

One file of 1,567 production units with 590 process-sensor readings each, a pass or fail result and a timestamp, from July to October 2008. The data are real, from a semiconductor manufacturing line (the UCI SECOM data set). The plant and the owner are invented around them. There is no tool, recipe or maintenance information and the sensors are anonymous numbers.

You have no budget for new data, 12 to 16 hours, and one week. The owner needs a decision, so a clear "not yet" with a plan is a valid answer. A model that looks good and fails in production is the expensive answer.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.model_selection import StratifiedKFold, GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

d = load("secom")
cols = [c for c in d.columns if c[0] == "f" and c[1:].isdigit()]
X, y = d[cols], d.fail.to_numpy()
print(d.shape, "| failures:", int(y.sum()), f"({100 * y.mean():.1f}%) | from", d.timestamp.min().date(), "to", d.timestamp.max().date())
print("failure rate by month:", d.groupby(d.timestamp.dt.month).fail.mean().round(3).to_dict(), "| rows per month:", d.groupby(d.timestamp.dt.month).size().to_dict())
miss = X.isna().mean()
print(f"sensors: {len(cols)} | constant: {int((X.nunique() <= 1).sum())} | more than half missing: {int((miss > 0.5).sum())} | rows with at least one gap: {100 * X.isna().any(axis=1).mean():.0f}%")
print("rows in time order:", bool(d.timestamp.is_monotonic_increasing))
keep = [c for c in cols if miss[c] < 0.5 and X[c].nunique() > 1]
X = d[keep]
print("usable sensors:", len(keep))
```

## Before you start

::: details What does the owner mean by "predict a failure"?
Predict before the unit is tested, with information that exists at that moment. Check when each reading is taken. A sensor measured after the test is not a predictor.
:::

::: details How many failures are there?
Not how many rows. With 104 failures in 1,567 units, any test set has few. Everything you report needs an interval.
:::

::: details Which split matches how it will be used?
The model will be used on units not yet made. Train on the past, test on the future. Random folds mix July and October and let the model use the date as a clue.
:::

::: details What happens to missing values and to hundreds of columns?
Every unit has at least one gap and some sensors are constant. Impute and select inside each fold, never before the split. Test the pipeline on shuffled labels: it must score about 0.5.
:::

::: details Is "not yet" an acceptable answer?
Yes, if you say what evidence would change it, how much, and what to collect.
:::

## Deliverable

1. `memo.md`: one page, starting with yes, no or not yet and what to do this month.
2. `evaluation.csv`: AUC for each model and split, with the interval for the last one.
3. One chart: the same models under three ways of testing.
4. `data_to_collect.md`: the list of data that would change the answer, in order of value.
5. `pipeline_check.md`: the shuffled-label test and its result.

Scoring (10 points):

- **2** The split respects time and the final test set is used once.
- **2** The result carries an interval and a test against chance, not only a point estimate.
- **2** Selection and imputation happen inside the folds, with a shuffled-label check.
- **2** The memo opens with the answer and says what the data cannot show.
- **2** The collection plan says how many failures and which fields, and why.

## Reference solution

The failure rate falls over the three months, so time itself carries information. Check that first, and check whether the missing values are random.

```python
t = np.arange(len(d))
print("AUC of 'earlier means more likely to fail' with no sensor at all:", round(roc_auc_score(y, -t), 3))
print("AUC of the number of gaps in a row:", round(roc_auc_score(y, X.isna().sum(axis=1)), 3))
```

Three ways to score the same two models: random folds, blocks of consecutive units held out together, and the honest one for a plant, train on the first 60% of the time line and test on the last 40%.

```python
blocks = (t * 10) // len(d)                      # ten consecutive blocks of about 157 units
cut = int(0.6 * len(d))
models = {
    "logistic": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(alpha=100, max_iter=2000)),
    "random forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=0)),
}
rows, fwd = [], {}
for name, m in models.items():
    p_r = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    p_b = cross_val_predict(m, X, y, cv=GroupKFold(5), groups=blocks, method="predict_proba")[:, 1]
    m.fit(X.iloc[:cut], y[:cut])
    fwd[name] = m.predict_proba(X.iloc[cut:])[:, 1]
    rows.append({"model": name, "random folds": roc_auc_score(y, p_r), "blocks": roc_auc_score(y, p_b), "last 40% of time": roc_auc_score(y[cut:], fwd[name])})
res = pd.DataFrame(rows).set_index("model").round(3)
print(res)
print(f"training fails: {int(y[:cut].sum())} of {cut} ({100 * y[:cut].mean():.1f}%) | test fails: {int(y[cut:].sum())} of {len(d) - cut} ({100 * y[cut:].mean():.1f}%)")
```

```python
fig, ax = plt.subplots()
x = np.arange(len(res))
for i, (col, c) in enumerate(zip(res.columns, [C.orange, C.yellow, C.blue])):
    ax.bar(x + (i - 1) * 0.27, res[col], 0.27, color=c, label=col)
ax.axhline(0.5, color=C.muted, lw=1)
ax.set_xticks(x, res.index)
ax.set_ylim(0.4, 0.85)
ax.set_ylabel("AUC (0.5 = coin toss)")
ax.set_title("The more honest the test, the closer to a coin toss")
ax.legend(loc="upper right", fontsize=8)
plt.show()
```

With 28 failures in the test part, how sure are you of that last number? Bootstrap the test units for an interval, and shuffle the labels to see how often chance alone gives an AUC that large.

```python
from scipy.stats import rankdata
def auc_fast(yy, s):
    r = rankdata(s)
    n1 = yy.sum()
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(yy) - n1))

yt, st = y[cut:], fwd["random forest"]
rng = np.random.default_rng(0)
boot = []
for _ in range(2000):
    i = rng.integers(0, len(yt), len(yt))
    if yt[i].sum() > 0:
        boot.append(auc_fast(yt[i], st[i]))
perm = np.array([auc_fast(rng.permutation(yt), st) for _ in range(5000)])
obs = auc_fast(yt, st)
print(f"random forest, last 40%: AUC {obs:.3f}, 95% interval {np.percentile(boot, 2.5):.2f} to {np.percentile(boot, 97.5):.2f}")
print(f"one-sided p-value against a coin toss, by shuffling labels: {(1 + (perm >= obs).sum()) / 5001:.3f}")
top = np.argsort(-st)[: int(0.1 * len(st))]
print(f"flagging the riskiest 10% of the last 40%: {int(yt[top].sum())} of {int(yt.sum())} failures caught; a random 10% would catch {0.1 * yt.sum():.1f}")
```

A pipeline can fool you without any model being good. Shuffle the failure labels, so no sensor can carry real information, and select the best 20 sensors before cross-validation, then inside it.

```python
Xi = SimpleImputer(strategy="median").fit_transform(X)
cv5 = StratifiedKFold(5, shuffle=True, random_state=0)
leaky, honest = [], []
for seed in range(5):
    ys = np.random.default_rng(seed).permutation(y)
    Xs = StandardScaler().fit_transform(SelectKBest(f_classif, k=20).fit_transform(VarianceThreshold().fit_transform(Xi), ys))       # picks sensors with ALL labels
    leaky.append(roc_auc_score(ys, cross_val_predict(LogisticRegression(max_iter=2000), Xs, ys, cv=cv5, method="predict_proba")[:, 1]))
    pipe = make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(), StandardScaler(), SelectKBest(f_classif, k=20), LogisticRegression(max_iter=2000))
    honest.append(roc_auc_score(ys, cross_val_predict(pipe, X, ys, cv=cv5, method="predict_proba")[:, 1]))
print(f"shuffled labels, selection before the split: mean AUC {np.mean(leaky):.3f} | selection inside each fold: {np.mean(honest):.3f}")
```

How many failures would it take to see a modest signal? A normal approximation for the AUC gives the number of failures needed to tell AUC $a$ from 0.5 with 80% power at the 5% level.

```python
from scipy.stats import norm
def n_fail_needed(a, prev, alpha=0.05, power=0.8):
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    for npos in range(5, 5000):
        nneg = npos * (1 - prev) / prev
        se0 = np.sqrt((npos + nneg + 1) / (12 * npos * nneg))
        se1 = np.sqrt((a * (1 - a) + (npos - 1) * (q1 - a * a) + (nneg - 1) * (q2 - a * a)) / (npos * nneg))
        if a - 0.5 >= norm.ppf(1 - alpha) * se0 + norm.ppf(power) * se1:
            return npos
need = {a: n_fail_needed(a, y.mean()) for a in (0.60, 0.65, 0.70)}
print("failures needed in a test set, and units at the current failure rate:",
      {a: (n, int(n / y.mean())) for a, n in need.items()})
```

::: details The memo to the client
**Subject: not yet, and what to do this quarter**

**Answer: not yet. Do not buy the platform on this evidence.** Spend the quarter collecting the data that would let anyone, including the vendor, prove it works.

**Why.** I gave 446 usable sensors to a logistic model and a random forest. Tested the easy way, with units shuffled, the forest looks useful (AUC 0.75, where 0.5 is a coin toss). Tested the way you would use it, train on the first 60% of the time line and predict the last 40%, it falls to 0.56, with a 95% interval of 0.47 to 0.65. Shuffling the labels gives a score at least that high 15% of the time. If it flagged the riskiest 10% of units, it caught 1 of the 28 failures, where a random 10% would catch about 3. That is no evidence of skill.

Part of what looks like skill is the calendar. Failures fell from 22% in July to 2.9% in September, and the date alone, with no sensor, gets an AUC of 0.64.

**Is the test fair to the method?** It is large enough to see a good model: with 28 failures we could have seen an AUC of 0.65 about four times in five, and we did not. It cannot rule out a weak signal near 0.6, which needs about 57 failures. So the honest statement is: no useful prediction found, a small one not excluded.

**What to do now.**
1. Find out why failures fell from July to September. A fix on the line is worth more than a model.
2. Keep records for three to six months: tool and chamber used at each step, recipe, maintenance and sensor-replacement dates, the time each reading is taken, and one fixed definition of failure.
3. Reserve the last month of data. Nobody touches it until a model is final.
4. Ask the vendor for the same test on your data: trained on the past, scored on the future, with an interval.
5. Aim for at least 60 to 100 new failures. At today's rate that is 900 to 1,500 more units.

**What I did not do.** I did not tune models until one looked good. I did not use a method that selected sensors before splitting: on shuffled labels that mistake gave an AUC of 0.614 where the right pipeline gave 0.490.
:::

## What to charge and what to say no to

These figures are assumptions to adapt. A feasibility memo like this could be quoted as 12 to 16 hours at USD 70 to 90 an hour, so USD 900 to 1,400, fixed price. Count three hours for the data checks, four for the models and splits, two for the shuffled-label and sample-size checks, four for the memo and plan.

Say no to:

- **A "yes" you cannot defend.** A random-fold score is not a forecast.
- **Tuning until the number looks good.** Each try spends part of a small test set.
- **Evaluating the vendor's product for free.** Offer a fixed-price check of their claim with your protocol.
- **Promising a date for a working model.** It depends on failures yet to occur.
