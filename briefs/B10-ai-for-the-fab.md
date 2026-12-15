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

The owner needs a purchase decision. A useful score would move failures near the top of the inspection queue **before** the unit is tested. You have one week and 12 to 16 hours. There is no budget for new data during this brief.

By the end you can audit which sensor readings are available at decision time, compare three ways of holding out units, use two different shuffle tests, and specify the evidence needed before buying. Use [simulation and power](02-probability-by-simulation.html), [classification and pipelines](07-magic-signal-background.html), [ranking risk](11-credit-risk.html) and [sensor monitoring](14-sensors-hydraulic.html).

Each row of UCI SECOM is a production unit with a timestamp, anonymous sensor readings and a pass or fail result. The plant and its owner are fictional. The file records neither when each sensor reading became available nor which tool, chamber, recipe or maintenance conditions produced it.

Load the table. The list comprehension keeps names that start with `f` followed by digits. `X` is the table of sensor inputs and `y` is the label array, with a failure marked as one. When you take the mean of a Boolean column, true counts as one and false as zero.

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

Read the months and the row counts together. The failure rate goes from 22.2% in July to 2.9% in September and then rises in October. July has fewer observed units than the other months. The file is already in timestamp order.

Every unit has at least one gap. The cell keeps 446 sensors after screening the whole file for missing and constant columns. That screen uses no labels, but it does use future sensor values. Keep it in mind when interpreting the later split.

## Before you start

Think through each question before opening the answer.

::: details What could the inspector know at decision time?
Ask when each reading is recorded and when it reaches the system. A **feature** is an input available at decision time. A reading produced by the final test or measured only in response to a failure can leak the answer. **Leakage** means using information a real decision would lack.
:::

::: details Which units should you hold out?
Match the owner's use case. Train on earlier units and score a later, untouched period. Random folds mix earlier and later production. Holding out contiguous blocks helps probe dependence between neighbouring units, but the remaining blocks can still include units from the future.
:::

::: details What should happen to a missing reading?
**Imputation** fills missing entries using a rule learned from training data. If training readings are 2, 4 and 6, the median is 4. Fill a held-out gap with 4 even if another held-out unit reads 100. Apply the same boundary to deciding which columns to keep and to learning how to centre and scale them.
:::

::: details What would make “not yet” actionable?
Agree on the number of units inspectors can review and the improvement worth paying for. Count failures in the future test window and give an uncertainty interval. State which new fields would let you check timing and explain changes in the process.
:::

::: details A small example before you commit to a method
AUC asks how often a randomly chosen failure outranks a randomly chosen pass, giving half credit for ties. Keep the latest units separate. Learn which sensors to keep and how to fill missing values on the earlier units, then apply those same choices to later units. A list selected with all labels can leak information even if the classifier never sees a later row.
:::

## Deliverable

Group consecutive units into ten time blocks of roughly equal size. Hold whole blocks out together. Learn the sensor list on the training portion each time. Do not assume a time block corresponds to a known manufacturing batch.

Prepare the following before opening the reference solution.

1. `memo.md` gives a one-page yes, no or not yet, with an action for this month.
2. `evaluation.csv` gives the area under the ROC curve (AUC) for each model and split. AUC is the chance a failure outranks a pass, with a tie counting as half. Include the interval for the final forest score.
3. Make one chart comparing the two models across the three evaluation designs.
4. `data_to_collect.md` prioritizes fields and states how many new failures you want.
5. `pipeline_check.md` explains the shuffled-label check and records its result.

| If you need to know | Use |
|---|---|
| Whether the score works on later production | Earlier training, later testing |
| Whether an evaluation can find patterns in noise | Retraining on shuffled labels |
| Whether fixed scores beat chance on the held-out units | A fixed-score label shuffle |
| Whether a useful signal could be detected | A power calculation for that target |

Scoring (10 points, two per row)

| Check | What earns credit |
|---|---|
| Time | Protect the final period and use it once for a frozen evaluation. |
| Evidence | Give an interval and a chance comparison. |
| Preprocessing | Fit transformations within training, and report the shuffled-label result. Audit the initial screen too. |
| Memo | Lead with the decision and bound what the evidence shows. |
| Collection | Give a target failure count and explain which fields matter. |

## Reference solution

### Can the calendar rank units by itself?

AUC compares failures with passes. Suppose the failure scores are 0.8 and 0.4 and the pass scores are 0.4 and 0.2. The first failure beats both passes. The second beats one and ties the other. AUC is $(2+1+0.5)/4=0.875$. These scores need only be in rank order. Even a strong ranking can give inaccurate failure probabilities.

Use row position as a calendar-only score. `np.arange(len(d))` counts rows from zero, so negating it makes early units rank first. Also count the missing values across each row with `axis=1`.

```python
t = np.arange(len(d))
print("AUC of 'earlier means more likely to fail' with no sensor at all:", round(roc_auc_score(y, -t), 3))
print("AUC of the number of gaps in a row:", round(roc_auc_score(y, X.isna().sum(axis=1)), 3))
```

Earlier units outrank later ones enough to give AUC 0.636 across the full file. The gap count alone scores 0.462. Neither calculation establishes why the production failure rate changed, and the gap count cannot establish whether readings are missing at random.

### Which score answers the purchasing question?

A [pipeline](07-magic-signal-background.html) fits a sequence of transformations and a model together. Here the imputer learns a median per training column. The logistic pipeline then centres and scales the columns using training statistics. Logistic regression models the log of the failure odds as a linear function of the inputs. The random forest averages predictions from many decision trees fit with random variation in their training rows and candidate inputs.

A **fold** is a held-out subset, and **cross-validation** rotates the held-out fold. `cross_val_predict` puts each fold's predictions back in original row order. `[:, 1]` picks the failure probability column. The last fit uses `.iloc[:cut]` for earlier rows and scores `.iloc[cut:]` for later rows.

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
    rows.append({"model": name, "random folds": roc_auc_score(y, p_r), "blocks": roc_auc_score(y, p_b), "last 40% of units by time": roc_auc_score(y[cut:], fwd[name])})
res = pd.DataFrame(rows).set_index("model").round(3)
print(res.rename_axis(None))
print(f"training fails: {int(y[:cut].sum())} of {cut} ({100 * y[:cut].mean():.1f}%) | test fails: {int(y[cut:].sum())} of {len(d) - cut} ({100 * y[cut:].mean():.1f}%)")
```

| Split | What can the model see? | What the result tells you |
|---|---|---|
| Random folds | Earlier and later units, with roughly the same failure share in each fold | Performance when past and future are mixed |
| Block folds | Entire held-out stretches excluded, with training stretches on either side possible | Whether the score travels across held-out stretches |
| Final 40% | Only earlier units when fitting the model and the imputer | Closest replay of scoring new units, subject to the initial full-file screen |

The forest falls from 0.746 with random folds to 0.561 on later units. The logistic model also drops. The held-out period contains 28 failures, so small changes in how those units rank can matter.

Plot the columns of `res` as side-by-side bars, one group per model. The horizontal line marks chance ranking.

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

Compare the blue bar for each model with its other bars. The gap shows how much the reported ranking depends on the evaluation design. It does not isolate a cause such as a particular recipe change.

**Quick check.** In a block split, should a median for an October test unit use the rest of its held-out block?

::: details Answer
No. Fit the median on the training blocks. For a forward test, also exclude every unit at or after the cutoff from the training and column-screening steps.
:::

### How much weight should you put on the forward score?

A [bootstrap](02-probability-by-simulation.html) resamples the held-out units with replacement, keeping each score with its label. The middle 95% of the resampled AUCs gives a percentile interval. A second calculation keeps the same forest scores but shuffles which units failed. This makes a reference for chance ranking when the labels are exchangeable, meaning their joint distribution would be unchanged by reordering under the null hypothesis.

The first loop draws row indices with replacement. The permutation calculation rearranges the labels while keeping their total count. Finally, `argsort(-st)` puts the highest scores first so you can count failures at a specific inspection capacity.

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

| Forward forest question | Result |
|---|---|
| How well did it rank? | AUC 0.561, with a 95% bootstrap interval of 0.47 to 0.65 |
| How often did the shuffle reach it? | One-sided p-value 0.147 |
| What if inspection covers roughly a tenth of units? | One failure found out of 28, versus about 2.8 expected with random flags |

The p-value is a tail probability under the shuffle reference. The interval and shuffle both treat units as interchangeable for resampling. Clustering or changes in failure rates within the test period could undermine that assumption. These checks address this batch and fixed model scores.

::: details Going deeper
`rankdata` assigns tied scores their average rank. The sum of ranks for the failures includes their ranks among themselves. Subtracting $n_1(n_1+1)/2$, with $n_1$ failures, removes that contribution. Dividing by $n_1(n-n_1)$, the number of failure–pass pairs among $n$ units, gives the pairwise AUC.
:::

### Could the pipeline discover skill in shuffled labels?

Suppose two training labels and two held-out labels are both `[0, 1]` after shuffling. If a search over many sensor columns happens to find that pattern across all four units, a model using the selected column can score well on the held-out pair. The held-out labels helped choose the column.

Compare selection on all units with selection refit in every training fold. `SelectKBest` keeps the sensors with the strongest individual training associations with the label. In the second branch, `cross_val_predict` fits that choice separately for each fold.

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

Several preprocessing choices change together. The difference diagnoses the workflow as a whole. The global label-based screen reaches a mean AUC of 0.614. Fold-local selection brings it to 0.490. The experiment catches this route for leakage. The initial screen for missing and constant columns still uses future inputs, and a score near chance in this check cannot establish when sensors became available.

### How many failures would make a new test informative?

Repeat the forward comparison with a sensor list learned from earlier units alone. Keep the earlier results as a diagnostic of the original workflow.

```python
from sklearn.base import clone
early = d.iloc[:cut][cols]
usable = early.columns[(early.isna().mean() < .5) & (early.nunique() > 1)]
for label, model in models.items():
    clean_model = clone(model).fit(early[usable], y[:cut])
    clean_scores = clean_model.predict_proba(d.iloc[cut:][usable])[:, 1]
    print(label, "training-only screen, forward AUC:", roc_auc_score(y[cut:], clean_scores))
```

The forest now scores 0.521 and the logistic model 0.546. Use these scores for the forward comparison. The same training-only rule belongs inside each split if you repeat the other diagnostics. This still reuses the final period, so reserve new units before making a purchase commitment.

**Power** is the probability of rejecting the chance-ranking hypothesis when a specified real advantage exists. If eight of ten hypothetical future tests reject it when AUC is truly 0.65, estimated power is $8/10=0.8$. Power is a planning quantity. To use it, specify the smallest advantage worth detecting.

The function tries increasing numbers of failures. It converts each to an expected number of passes using the observed failure share, then stops when the normal approximation meets the power target. Read the resulting counts as requirements for the **test set**.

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
      {a: (n, int(np.ceil(n / y.mean()))) for a, n in need.items()})
```

For a second planning scenario, use the failure fraction from the later period. Divide the required failures by that fraction and round up.

```python
future_share = y[cut:].mean()
for target in need:
    required = n_fail_needed(target, future_share)
    print(target, required, "failures in about", int(np.ceil(required / future_share)), "units")
```

Compare the required unit counts. A change in prevalence can change the time needed to accumulate evidence.

The approximation calls for 26 failures at target AUC 0.65 and 57 at target AUC 0.60. The forward holdout reaches the first count under the assumed failure share and independent-unit approximation. A lower future failure share means observing more units to reach either target.

::: details Going deeper
The inequality in the loop requires $a-0.5$ to exceed $z_{1-\alpha}s_0+z_{\mathrm{power}}s_1$. Here $a$ is the target AUC. The $z$ values are normal quantiles, and $s_0$ and $s_1$ approximate the standard errors of AUC under chance and the target. A standard error is the spread of an estimate over repeated samples. The calculation treats the fitted score as fixed and omits uncertainty from retraining and temporal clustering.
:::

::: details The memo to the client
**Not yet. Spend this quarter gathering the evidence for a purchase decision.**

The forest scored 0.75 when earlier and later units were mixed. When trained on earlier units and tested on later ones it scored 0.56, where 0.50 is chance ranking. That first comparison used a sensor list screened across the whole file. Its interval includes chance. When the sensor list is also learned from earlier units alone, the forest scores 0.52. Inspecting the highest-risk tenth would have caught one failure, versus about three with random inspection.

Start by investigating why the failure rate changed. Record the tool and chamber at each step, the recipe, maintenance and sensor replacements, and when each reading becomes available. Use a consistent definition of failure.

Aim for 60 to 100 new failures. At the observed overall failure share this is roughly 900 to 1,500 units. Collect over three to six months if possible and reserve the last month for one evaluation, extending collection if too few failures fall in that period.

Ask the vendor to train and screen sensors on earlier units only, then report later performance with an interval and results at your inspection capacity. This study leaves room for a weak signal, and the initial sensor screen used information about missingness and variance from the whole file. A purchase should rest on a test that fixes that boundary and documents sensor timing.
:::

## What to charge and what to say no to

Quote USD 900 to 1,400 as an assumed fixed price for the diagnosis and memo. A planning breakdown is three hours for data checks, four for models and splits, two for the shuffled-label and sample-size checks, and four for the memo and plan.

Keep vendor evaluation as a separate paid test with the same protocol. Decline a production guarantee or a delivery date for a working predictor on this sample. If you tune a model after reading the final-period scores, reserve a new period for the next evaluation.
