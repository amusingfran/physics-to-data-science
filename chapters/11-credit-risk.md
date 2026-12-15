---
id: "11"
title: "Credit risk: who gets the loan"
part: industry
weeks: "10-11"
hours: 45
data: [credit_default]
summary: Build a credit scoring model you can defend, check that its probabilities are calibrated, and turn them into a profit-optimal approval rule with stated assumptions.
---

## The problem

A Taiwanese card issuer is reviewing existing credit lines. Keeping a line open earns interest and fees when a client pays, but can cost money when a client defaults. Here **default** means the payment failure recorded for the following month. The committee wants to know whose line to renew, how much the rule might earn and how it would detect problems after launch.

By the end you can

- audit input codes and prevent a client's outcome from leaking into their score,
- measure how well a model ranks clients and check its probability of default (PD), the estimated chance of default over a stated horizon,
- choose a renewal rule under explicit cost and revenue assumptions,
- explain an additive scorecard and compare outcomes by group,
- detect a change in the score distribution before new default outcomes arrive.

Use the [two-sample KS statistic](05-goodness-of-fit-2.html) for ranking, [classification and calibration](07-magic-signal-background.html) for probability forecasts and [decision sensitivity](10-experiments.html) to see how assumptions change a recommendation. This chapter is portfolio project 1.

## The data

The horizon here is the following month. First ask who ranks higher. Then check calibration, meaning whether a group assigned a given probability actually defaults that often. Only then turn the probability into a decision. If success earns 1 and failure costs 4, a default probability of 0.2 breaks even because $0.8(1)-0.2(4)=0$.

One row represents one existing credit card client in the data from Yeh and Lien (2009). The credit limit is the amount the issuer lets a client borrow. The file contains age, sex, education, marital status and six months each of repayment status, bills and payments. Amounts are in New Taiwan dollars (NT\$).

Read `pay_1` as September's repayment status, the most recent in the file. The outcome `default` is binary: 1 for a missed payment the next month and 0 otherwise. These histories support a **behavioural score**, a score for clients who already have accounts. New applicants may have different histories and risks.

Load the table and audit the outcome. `.shape` gives the number of rows and columns. The mean of the binary label is the default rate. `.isna()` marks missing cells and `.duplicated()` marks repeated rows.

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

d = load("credit_default")
print(d.shape, "default rate %.4f" % d.default.mean(), " duplicated rows:", int(d.duplicated().sum()), " missing:", int(d.isna().sum().sum()))
print(d[["limit_bal", "age", "bill_amt1", "pay_amt1"]].describe().round(0).to_string())
```

The table contains 30,000 rows and 25 columns. The observed next-month default rate is 22.12%. The audit finds zero missing cells and zero duplicate rows. In the summary from `.describe()`, look at the minimum bill: a negative recorded value deserves an explanation even when every cell is filled.

The file has no dates you can use to place clients on a timeline. A random split measures performance on other clients drawn from this file's population. Testing next year's renewals would require dated records and a test period after the training period.

## Look before you model: codes, order, leakage

### What does a category code mean?

A number in a category column may be a label. A one-unit change then has no consistent meaning. Before combining categories, check how many clients are in each and how often each defaults.

Use `.groupby(col)` to collect rows with the same code, then `.agg()` to count outcomes and take their mean within each group. The second part uses `pd.cut` to make ten consecutive ID ranges and `pd.crosstab` to count outcomes in each range. A chi-square test of independence, like the count tests in [Chapter 4](04-goodness-of-fit-1.html), checks whether the rates vary more than expected if default and ID range were unrelated.

```python
for col in ["education", "marriage", "pay_1"]:
    print(d.groupby(col).default.agg(n="size", rate="mean").round(3).T.to_string(), "\n")
print("clients with a negative bill in some month:", int((d[[f"bill_amt{k}" for k in range(1, 7)]] < 0).any(axis=1).sum()))
bins = pd.cut(d.id, 10)
t = pd.crosstab(bins, d.default)
print("default rate by tenth of the row order:", (t[1] / t.sum(axis=1)).round(3).tolist())
print("chi-square test of 'default is independent of row order': p = %.1e" % stats.chi2_contingency(t)[1])
```

| Field | Codes listed in the documentation | Additional codes in the file |
|---|---|---|
| Education | 1–4 | 0, 5, 6 |
| Marital status | 1–3 | 0 |
| Repayment status | −1 (paid duly), 1–9 (months late) | −2, 0 |

| Education code | Clients | Default rate |
|---|---:|---:|
| 1 | 10,585 | 19.2% |
| 2 | 14,030 | 23.7% |
| 3 | 4,917 | 25.2% |
| 4 | 123 | 5.7% |
| 5 | 280 | 6.4% |
| 6 | 51 | 15.7% |

The smaller groups have different observed rates. Small counts also make those rates uncertain. Keep the distinction in the audit and confirm the meanings with the data owner before deciding which codes to pool.

For `pay_1`, the paid-duly group (−1) defaults at 16.8%, versus 12.8% for code 0. Code 0 is interpreted as **revolving**, carrying an unpaid balance while keeping up with the required payment. A single linear coefficient for the raw code would force each one-unit increase to move the score in the same direction. Separate **indicators**, columns that equal one when a condition holds and zero otherwise, allow the codes to behave differently.

Some 1,930 clients have a negative bill in at least one month. A negative bill can represent a credit balance. Keep the recorded values in the audit and specify how you handle them when estimating money at risk.

The default rates across ID ranges run from 19.1% to 25.8%. The p-value is $5.1\times10^{-8}$. The order carries outcome information, but the file gives no basis for treating it as a timeline or as information available to a lender. Exclude `id` from the inputs.

Plot the category rates beside the group sizes, which the code writes above each bar.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
g = d.groupby("pay_1").default.agg(["mean", "size"])
ax[0].bar(g.index.astype(str), g["mean"], color=[C.blue if k <= 0 else C.orange for k in g.index])
for i, (m, n_) in enumerate(zip(g["mean"], g["size"])):
    ax[0].text(i, m + .015, f"{n_}", ha="center", fontsize=7, color=C.muted)
ax[0].set(xlabel="repayment status in September (pay_1): -2, -1, 0 = no delay; k = k months late", ylabel="share defaulting next month", title="One column carries most of the signal", ylim=(0, .9))
ax[0].xaxis.label.set_size(8)
g = d.groupby("education").default.agg(["mean", "size"])
ax[1].bar(g.index.astype(str), g["mean"], color=[C.blue if k in (1, 2, 3) else C.muted for k in g.index])
for i, (m, n_) in enumerate(zip(g["mean"], g["size"])):
    ax[1].text(i, m + .008, f"{n_}", ha="center", fontsize=7, color=C.muted)
ax[1].set(xlabel="education code (0, 4, 5, 6 are not in the documentation)", ylabel="share defaulting next month", title="Undocumented codes behave differently", ylim=(0, .35))
ax[1].xaxis.label.set_size(8)
plt.show()
```

Read the counts before comparing the heights. The late-payment bars often sit much higher, but some represent very few clients. In the education panel, the grey bars mark codes outside the three common levels. Code 4 is listed in the documentation.

### Can a client's own outcome enter their score?

**Leakage** occurs when a model or its evaluation uses information that would be unavailable at the decision. Time leakage includes using a bill posted after the decision. The stated month order makes September status plausible as an input, but check when it became available. Row-order leakage would let an arbitrary ID stand in for information about the way the file was assembled.

You can also create leakage during preprocessing, the steps that convert raw columns into model inputs. **Target encoding** replaces a category with a summary of outcomes in labelled rows. Suppose three clients with one limit-and-age pair have labels $1,0,0$. Encoding all three with $1/3$ lets the first client's default affect its own input. Hold that client out and the other two give $0/2=0$. A category with a single row exposes its entire label if that row is included in the average.

Reserve a **training set** to fit parameters, a **validation set** to choose models and rules, and a **test set** to report the chosen procedure. `stratify` preserves about the same fraction of defaults in each split. Then compare two encodings of the limit-and-age pair, which `.astype(str)` and string addition turn into a shared label.

`KFold` rotates which subset of training rows is held out. `.iloc` selects positions in the current training array, while `.map()` looks up the mean by pair. An **out-of-fold** value uses the fit from the other folds, meaning the other subsets of that training split. Read the AUC here as a ranking score that grows when defaulters appear above non-defaulters. You'll calculate it by hand in the next section.

```python
from sklearn.model_selection import train_test_split
idx_tr, idx_te = train_test_split(d.index, test_size=.2, stratify=d.default, random_state=11)
idx_tr, idx_va = train_test_split(idx_tr, test_size=.25, stratify=d.default[idx_tr], random_state=11)
print("train %d, validation %d, test %d; default rate %.3f / %.3f / %.3f" % (
      len(idx_tr), len(idx_va), len(idx_te), d.default[idx_tr].mean(), d.default[idx_va].mean(), d.default[idx_te].mean()))

# A leak you can build by accident: target-encode a many-valued column with the labels of the very rows you train on.
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
cell = (d.limit_bal.astype(int).astype(str) + "_" + d.age.astype(str))
tr_cell, va_cell, y_tr, y_va = cell[idx_tr], cell[idx_va], d.default[idx_tr], d.default[idx_va]
naive = tr_cell.map(y_tr.groupby(tr_cell).mean())
oof = pd.Series(np.nan, index=idx_tr)
fold_safe = oof.copy()
for a_, b_ in KFold(5, shuffle=True, random_state=0).split(idx_tr):
    m = y_tr.iloc[a_].groupby(tr_cell.iloc[a_]).mean()
    oof.iloc[b_] = tr_cell.iloc[b_].map(m).to_numpy()
    fold_safe.iloc[b_] = tr_cell.iloc[b_].map(m).fillna(y_tr.iloc[a_].mean()).to_numpy()
oof = oof.fillna(y_tr.mean())
from sklearn.metrics import roc_auc_score
va_enc = va_cell.map(y_tr.groupby(tr_cell).mean()).fillna(y_tr.mean())
print("distinct (limit, age) cells: %d of %d training rows" % (tr_cell.nunique(), len(tr_cell)))
print("naive encoding : AUC on its own training rows %.3f, on validation %.3f" % (roc_auc_score(y_tr, naive), roc_auc_score(y_va, va_enc)))
print("out-of-fold encoding: AUC on its own training rows %.3f (shared fallback), on validation %.3f" % (roc_auc_score(y_tr, oof), roc_auc_score(y_va, va_enc)))
```

| Split | Share | Clients |
|---|---:|---:|
| Training | 60% | 18,000 |
| Validation | 20% | 6,000 |
| Test | 20% | 6,000 |

There are 1,854 distinct pairs in training. Splitting the data first keeps validation outcomes out of the lookup. Both validation evaluations use the same mapping learned from the full training set.

| Encoding | Training AUC | Validation AUC |
|---|---:|---:|
| Include each training row in its own category mean | 0.733 | 0.578 |
| Hold its fold out of the category mean | 0.574 | 0.578 |

How much did the fallback matter? The second series fills an unseen category using only the other folds.

```python
print("training AUC with a fold-specific fallback:", roc_auc_score(y_tr, fold_safe))
```

Compare this with the shared-fallback score. The apparent advantage of the first method disappears on unseen clients. Watch the fallback in `.fillna(y_tr.mean())`. For an unseen pair in a held-out training fold, that fallback still includes the held-out labels. To make the demonstration fully out of fold, calculate the fallback from the same other folds as the category means. For validation, the full training mean is appropriate.

**Quick check.** A pair occurs once in all of training. What can you use for that row's out-of-fold encoding?

::: details Answer
Use the default rate in the other folds. Those folds have no record of the pair, so there is no held-out category mean to look up.
:::

## Two models and how well they rank

### Which client should appear higher on the review list?

Imagine the defaulters score $0.9,0.4$ and the clients who pay score $0.6,0.2$. Compare each defaulter with each client who pays. The first wins both comparisons and the second wins one. The **area under the receiver operating characteristic curve**, or **AUC**, is $3/4=0.75$ here. It measures the chance that a random defaulter ranks above a random non-defaulter, counting a tie as half a win. Recall the [ROC curve](07-magic-signal-background.html): every cutoff gives a share of defaulters flagged and a share of non-defaulters flagged. AUC is the area under that curve.

### Fit a baseline and a challenger

Start with **logistic regression**, which adds weighted inputs and turns the sum into a number between zero and one. The sum is the log of the odds of default, where odds are the default probability divided by the probability of paying. Give the regression useful inputs such as the log of the credit limit, months late, recent status indicators, age, education and marital indicators.

**Utilisation** is the billed balance divided by the credit limit. A bill of 30 against a limit of 100 gives $30/100=0.30$. The **repayment ratio** compares payments with the corresponding earlier bills. A payment of 15 on a bill of 30 gives $15/30=0.50$.

Try **gradient boosting** as the challenger. It builds small decision trees in sequence, each cutting input values into ranges and adding a correction to improve the current predictions. Histogram boosting first groups numeric input values into ranges to find splits efficiently. It uses the raw columns and stops adding trees when performance on an internal split stops improving. Both main models exclude sex and `id`.

Read the next block in two passes. `feats` makes named columns using one row per client. Then `make_pipeline` puts the scaler and regression in one object so every fit learns the input means and standard deviations from the data available to that fit. Scaling puts inputs on comparable numerical scales.

`cross_val_score` fits on each set of training folds and scores on its held-out fold. Then fit on the full training set and score validation rows. `.loc` selects by original row label. The second column of `.predict_proba()`, selected by `[:, 1]`, gives the probability assigned to class 1 for every row.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

BILL = [f"bill_amt{k}" for k in range(1, 7)]
def feats(df):
    f = pd.DataFrame(index=df.index)
    f["log_limit"] = np.log(df.limit_bal); f["age"] = df.age
    for k in range(1, 7):
        f[f"late{k}"] = df[f"pay_{k}"].clip(lower=0)               # months late; -2, -1, 0 all mean "not late"
    for v in [-2, -1, 0, 1, 2]:
        f[f"pay1_is_{v}"] = (df.pay_1 == v).astype(int)             # but keep the three codes of pay_1 apart
    f["util1"] = (df.bill_amt1 / df.limit_bal).clip(-.5, 1.5)
    f["util_mean"] = (df[BILL].mean(axis=1) / df.limit_bal).clip(-.5, 1.5)
    f["payratio1"] = (df.pay_amt1 / df.bill_amt2.clip(lower=1)).clip(0, 1.5)
    f["payratio_mean"] = (df[[f"pay_amt{k}" for k in range(1, 6)]].sum(axis=1) / df[BILL[1:]].clip(lower=0).sum(axis=1).clip(lower=1)).clip(0, 1.5)
    f["univ"] = (df.education == 1).astype(int); f["edu_other"] = df.education.isin([0, 3, 4, 5, 6]).astype(int)
    f["married"] = (df.marriage == 1).astype(int)
    return f

F = feats(d)
RAW = [c for c in d.columns if c not in ("id", "default", "sex")]     # the boosting model sees raw columns, never sex or the row id
y = d.default
lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
hgb = HistGradientBoostingClassifier(learning_rate=.05, max_iter=400, early_stopping=True, validation_fraction=.15, random_state=0)
skf = StratifiedKFold(5, shuffle=True, random_state=1)
cv_lr = cross_val_score(lr, F.loc[idx_tr], y[idx_tr], cv=skf, scoring="roc_auc")
cv_hg = cross_val_score(hgb, d.loc[idx_tr, RAW], y[idx_tr], cv=skf, scoring="roc_auc")
lr.fit(F.loc[idx_tr], y[idx_tr]); hgb.fit(d.loc[idx_tr, RAW], y[idx_tr])
p_va = {"logistic": lr.predict_proba(F.loc[idx_va])[:, 1], "boosting": hgb.predict_proba(d.loc[idx_va, RAW])[:, 1]}
print("5-fold CV AUC on train:  logistic %.3f +- %.3f   boosting %.3f +- %.3f" % (cv_lr.mean(), cv_lr.std(), cv_hg.mean(), cv_hg.std()))
print("validation AUC:          logistic %.3f           boosting %.3f   (boosting used %d trees)" % (
      roc_auc_score(y[idx_va], p_va["logistic"]), roc_auc_score(y[idx_va], p_va["boosting"]), hgb.n_iter_))
```

| Model | Mean training cross-validation AUC | Standard deviation across folds | Validation AUC |
|---|---:|---:|---:|
| Logistic regression | 0.764 | 0.007 | 0.766 |
| Boosting | 0.780 | 0.009 | 0.778 |

Boosting ranks better on validation. The spread across folds describes how the results varied across these splits. The boosting fit used 88 trees.

::: details Going deeper
`.clip()` caps extreme values. The late-month features replace negative codes with zero while the recent-status indicators retain their identity. For repayment ratios, the denominator is floored to keep division by zero from creating infinities. Those choices are part of the feature definition and should be carried over to any future data.
:::

### How far apart are the score distributions?

Keep the same four scores and scan from highest risk down. At the first score, you have flagged half the defaulters and none of the clients who pay. At the second score you have flagged half of each group. The largest absolute gap is $1/2-0=0.5$ in this example.

That gap is the **credit KS** (Kolmogorov–Smirnov) statistic. At each cutoff, divide the number flagged in each outcome group by the total number in that group, then take the maximum absolute difference. This is the [two-sample KS statistic](05-goodness-of-fit-2.html) when equal scores enter together.

Compute both statistics on the reserved test set, which has 1,327 defaulters and 4,673 non-defaulters. `np.argsort(-score)` gives positions in descending order, and `np.cumsum` counts how many members of each class you have seen at every step. For the AUC interval the code takes a **bootstrap**, repeatedly resampling client rows with replacement and recalculating AUC from the fixed predictions. It also shuffles outcomes to see the KS gaps produced when outcomes have no connection to the ranking.

```python
yt = y[idx_te].to_numpy()
p_te = {"logistic": lr.predict_proba(F.loc[idx_te])[:, 1], "boosting": hgb.predict_proba(d.loc[idx_te, RAW])[:, 1]}

def ks_credit(score, yy):
    """The credit-risk KS: the largest gap between the cumulative share of bads and goods, going down the score."""
    o = np.argsort(-score, kind="stable"); yy = yy[o]
    return np.max(np.abs(np.cumsum(yy) / yy.sum() - np.cumsum(1 - yy) / (1 - yy).sum()))

rng = np.random.default_rng(21)
for name, p in p_te.items():
    boots = [roc_auc_score(yt[i], p[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(400))]
    kst = stats.ks_2samp(p[yt == 1], p[yt == 0])
    print("%-9s test AUC %.3f (95%% bootstrap %.3f to %.3f)   KS %.3f   scipy ks_2samp statistic %.3f, p-value %.1e" % (
          name, roc_auc_score(yt, p), *np.percentile(boots, [2.5, 97.5]), ks_credit(p, yt), kst.statistic, kst.pvalue))
null = np.array([ks_credit(p_te["boosting"], rng.permutation(yt)) for _ in range(1000)])
print("KS with the labels shuffled: mean %.3f, 99th percentile %.3f, largest of 1000 %.3f" % (null.mean(), np.quantile(null, .99), null.max()))
```

| Model | Test AUC | 95% bootstrap interval | Credit KS | Two-sample KS p-value |
|---|---:|---:|---:|---:|
| Logistic regression | 0.771 | 0.755–0.786 | 0.419 | $1.4\times10^{-163}$ |
| Boosting | 0.785 | 0.769–0.796 | 0.449 | $1.3\times10^{-188}$ |

The test AUC difference is 0.014, in the same direction as the validation difference. The interval for each model reflects sampling uncertainty on this test population with the fitted model held fixed.

Over 1,000 label shuffles, most KS values are close to zero. Compare the shuffled reference with the observed boosting gap above.

| Shuffled-label KS summary | Value |
|---|---:|
| Mean | 0.027 |
| 99th percentile | 0.049 |
| Maximum | 0.066 |

The KS p-value addresses the hypothesis of identical score distributions. A large sample can produce a tiny p-value for a small difference, so give the gap as an **effect size**, a measure of separation, and add an interval if you need its precision. A KS of 0.3 to 0.5 is a credit practice rule of thumb and its value depends on the decision.

Draw the ROC curves and the two cumulative score distributions. A cumulative share at a score counts clients up to that score within the outcome group. The right panel uses the low-score end, which gives the same absolute gap when you compare complementary shares at a common boundary.

```python hide
from sklearn.metrics import roc_curve
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
for (name, p), col in zip(p_te.items(), [C.blue, C.orange]):
    fpr, tpr, _ = roc_curve(yt, p)
    ax[0].plot(fpr, tpr, color=col, label="%s, AUC %.3f" % (name, roc_auc_score(yt, p)))
ax[0].plot([0, 1], [0, 1], color=C.muted, lw=1, ls="--")
ax[0].set(xlabel="share of good clients declined", ylabel="share of defaulters declined", title="Both models rank well above chance (test)")
ax[0].legend(loc="lower right")
p = p_te["boosting"]
for lab, col, nm in [(0, C.blue, "did not default"), (1, C.orange, "defaulted")]:
    s_ = np.sort(p[yt == lab]); ax[1].plot(s_, np.arange(1, len(s_) + 1) / len(s_), color=col, label=nm)
grid = np.sort(p); gap = np.abs(np.searchsorted(np.sort(p[yt == 1]), grid) / (yt == 1).sum() - np.searchsorted(np.sort(p[yt == 0]), grid) / (yt == 0).sum())
xk = grid[gap.argmax()]
ax[1].vlines(xk, np.searchsorted(np.sort(p[yt == 1]), xk) / (yt == 1).sum(), np.searchsorted(np.sort(p[yt == 0]), xk) / (yt == 0).sum(), color=C.ink, lw=2)
ax[1].annotate("KS = %.2f" % gap.max(), (xk, .5), (xk + .12, .35))
ax[1].set(xlabel="predicted probability of default (boosting)", ylabel="cumulative share of clients", title="KS is the widest gap between two curves")
ax[1].legend(loc="lower right")
plt.show()
```

The left panel shows the trade-off as you move the risk cutoff. In the right panel, the vertical line shows the largest separation at one score. That score need not maximise profit, since the plot ignores the money gained or lost per client.

::: details Going deeper
The short implementation and the solution to exercise 11.1 step through rows one by one. If equal scores contain both outcomes, a cutoff cannot split the tied rows. In production, measure the gap only after the complete block of tied scores. Also, the standard two-sample test assumes independent observations within and between samples. Scores fitted on those same rows can violate that assumption.
:::

**Quick check.** If every predicted probability doubles while all values stay below one, what happens to AUC?

::: details Answer
It stays the same because all pairwise orders and ties stay the same. Any decision that uses the probability itself can change.
:::

## Do the probabilities mean what they say?

### How many defaults should these probabilities predict?

Suppose three clients have probabilities $0.2,0.3,0.5$. Together they predict $0.2+0.3+0.5=1$ default. If one defaults, observed and predicted counts agree in this small group. **Calibration** means that among clients assigned a similar probability, the fraction defaulting should be close to that probability over repeated samples. Lenders use this property to estimate prices and **provisions**, amounts they set aside for losses.

A **reliability curve** groups clients with similar predictions and plots the observed rate against the mean prediction. Read points above the diagonal as underprediction and points below it as overprediction. A single average across the full population can hide opposite errors in different groups.

The **Hosmer–Lemeshow (HL) statistic** combines the gaps across groups and gives more weight to discrepancies where the counts are expected to vary less.

$$H=\sum_{j=1}^{g}\frac{(O_j-E_j)^2}{n_j\bar p_j(1-\bar p_j)}.$$

Here $g$ is the number of groups, $n_j$ is the number of clients in group $j$, $O_j$ counts their defaults, $E_j$ adds their predicted probabilities and $\bar p_j=E_j/n_j$. With probabilities from the example and two defaults, this group contributes $(2-1)^2/[3(1/3)(2/3)]=1.5$. The denominator uses a common probability within the group. With independent outcomes and fixed but varying probabilities, the exact variance is the sum of each client's $p(1-p)$.

The code compares $H$ with an approximate chi-square reference with $g$ **degrees of freedom**, the number of independent count discrepancies in this approximation, for fixed predictions on fresh data ([Chapter 4](04-goodness-of-fit-1.html)). The conventional $g-2$ reference pertains to a same-data logistic fit under its own assumptions. Neither choice is universal. The simulation below checks the reference for this grouping and these fixed probabilities by drawing independent binary outcomes.

### Fit the probability corrections on validation

A **calibrator** maps a raw score to a revised probability. **Isotonic regression** learns a nondecreasing step function. **Platt scaling** here fits a logistic model on the **logit** of the raw probability. For probability $p$, the logit is $\log[p/(1-p)]$. Platt scaling learns a shift and a slope on that scale. The validation predictions come from a model fitted without the validation outcomes. Use those predictions and outcomes to fit both mappings, then apply the mappings to the test predictions. The money example uses the Platt mapping as its specified policy. The test metrics are a comparison and provide no independent evidence for selecting a new mapping on the same test rows.

Three columns measure the size of probability errors. The **Brier score** averages $(p-y)^2$, where $p$ is the predicted default probability and $y$ is the observed binary outcome. Predictions $0.25,0.50$ with outcomes $0,1$ give $(0.25^2+0.50^2)/2=0.15625$. **Brier skill** is one minus the model Brier score divided by the reference Brier score. Here the reference is a constant probability equal to the test default rate. Positive skill means smaller squared error than that reference. **Log loss** averages the negative log of the probability given to the outcome that occurred, so confident wrong predictions carry a large penalty.

Follow the block in order. `np.array_split` divides sorted positions into nearly equal groups and `stats.chi2.sf` gives the upper-tail probability. After the simulation, `.reshape(-1, 1)` makes the logit array a table with one column for the calibrator. The last fit illustrates **balanced class weights**, which give more weight to the rarer class during training. Check its mean PD as well as its AUC.

```python
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss

def hosmer_lemeshow(p, yy, g=10):
    """Groups of equal size by predicted risk. On data the model has not seen the null is chi-square with g degrees of freedom."""
    stat = 0.0
    for ix in np.array_split(np.argsort(p, kind="stable"), g):
        e = p[ix].sum(); pb = np.clip(e / len(ix), 1e-6, 1 - 1e-6)
        stat += (yy[ix].sum() - e) ** 2 / (len(ix) * pb * (1 - pb))
    return stat, stats.chi2.sf(stat, g)

# 1. Is the null distribution right? Draw outcomes from the model's own probabilities and test them.
pb_ = p_te["boosting"]
groups = np.array_split(np.argsort(pb_, kind="stable"), 10)
sims = np.random.default_rng(22).random((4000, len(pb_))) < pb_
gstat = sum((sims[:, ix].sum(1) - pb_[ix].sum()) ** 2 / (len(ix) * (pb_[ix].mean()) * (1 - pb_[ix].mean())) for ix in groups)
print("true model, 4000 simulated test sets: mean HL statistic %.2f; rejected at 5%% with 10 df: %.3f, with 8 df (the training-data rule): %.3f" % (
      gstat.mean(), (stats.chi2.sf(gstat, 10) < .05).mean(), (stats.chi2.sf(gstat, 8) < .05).mean()))

# 2. Calibrators are fitted on the validation set, never on the test set.
iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p_va["boosting"], y[idx_va])
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
platt = LogisticRegression(alpha=1e-6).fit(lg(p_va["boosting"]).reshape(-1, 1), y[idx_va])
lr_bal = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(F.loc[idx_tr], y[idx_tr])
cands = {"logistic": p_te["logistic"], "boosting": p_te["boosting"],
         "boosting + isotonic": iso.predict(p_te["boosting"]),
         "boosting + Platt": platt.predict_proba(lg(p_te["boosting"]).reshape(-1, 1))[:, 1],
         "logistic, balanced weights": lr_bal.predict_proba(F.loc[idx_te])[:, 1]}
base_brier = yt.mean() * (1 - yt.mean())
rows = []
for k, p in cands.items():
    h_, hp = hosmer_lemeshow(p, yt)
    rows.append((k, roc_auc_score(yt, p), brier_score_loss(yt, p), 1 - brier_score_loss(yt, p) / base_brier, log_loss(yt, p), p.mean(), h_, hp))
cal = pd.DataFrame(rows, columns=["model", "AUC", "Brier", "Brier skill", "log loss", "mean PD", "HL stat", "HL p"]).set_index("model")
print("observed default rate on test: %.4f" % yt.mean())
print(cal.round(4).to_string())
print("HL p-value of the boosting model by number of groups:", {g: round(float(hosmer_lemeshow(pb_, yt, g)[1]), 3) for g in (5, 10, 20, 50)})
```

| Reference for the simulated HL statistic | Rejected at nominal 5% |
|---|---:|
| 10 degrees of freedom | 4.7% |
| 8 degrees of freedom | 11.0% |

Across 4,000 simulated test sets, the mean statistic was 9.96. For this simulation, using the smaller degrees of freedom would flag well-calibrated predictions much too often.

| Test predictions | AUC | Brier skill | Mean PD | HL statistic | HL p-value |
|---|---:|---:|---:|---:|---:|
| Logistic regression | 0.7710 | 0.2066 | 0.2189 | 31.3818 | 0.0005 |
| Raw boosting | 0.7847 | 0.2289 | 0.2210 | 13.3287 | 0.2059 |
| Boosting + isotonic | 0.7830 | 0.2241 | 0.2251 | 26.8720 | 0.0027 |
| Boosting + Platt | 0.7847 | 0.2291 | 0.2249 | 12.8835 | 0.2303 |
| Logistic, balanced weights | 0.7719 | −0.0610 | 0.4354 | 1448.4789 | Rounds to 0.0000 |

On this test set the observed rate is 0.2212. Raw boosting matches that average closely, and its HL result provides little evidence of grouped discrepancies. Ordinary logistic regression has positive Brier skill even though HL flags discrepancies. A test of fit and a comparison of average squared errors answer different questions.

The flexible isotonic mapping moves the test results in the wrong direction here. Its steps can pick up noise in validation. Platt scaling changes the probabilities with essentially the same Brier skill and preserves the AUC here. The weighted logistic fit also leaves ranking almost unchanged, but its mean probability is far too high for this population. Check or recalibrate weighted predictions before using them as PDs.

Use `calibration_curve` to find groups with roughly equal counts and plot each group's two rates. The plot shows raw boosting, isotonic boosting and the weighted fit. Use the table for the other two.

```python hide
from sklearn.calibration import calibration_curve
fig, ax = plt.subplots(figsize=(6.2, 4.6))
ax.plot([0, 1], [0, 1], color=C.muted, ls="--", lw=1, label="perfect")
for (k, p), col in zip(cands.items(), [C.blue, C.orange, C.aqua, C.yellow, C.magenta]):
    if k in ("logistic", "boosting + Platt"):
        continue
    fy, fx = calibration_curve(yt, p, n_bins=10, strategy="quantile")
    ax.plot(fx, fy, "o-", color=col, ms=4, lw=1.6, label=k)
ax.set(xlim=(0, .9), ylim=(0, .9), xlabel="mean predicted probability in the bin", ylabel="observed default rate in the bin (test)", title="Raw boosting is close to the diagonal; class weights are not")
ax.legend(loc="upper left")
plt.show()
```

Trace the weighted model's points below the diagonal. The group sits below because its observed default rate falls short of its predicted rate. Raw boosting follows the diagonal more closely.

::: details Going deeper
Changing the grouping changes the discrepancies the HL test can see. Fix the number of groups before the formal check. The following sensitivity comparison uses raw boosting.

| Groups | HL p-value |
|---:|---:|
| 5 | 0.358 |
| 10 | 0.206 |
| 20 | 0.397 |
| 50 | 0.275 |
:::

**Quick check.** Can the mean PD match the observed rate if low-risk clients are overpredicted?

::: details Answer
Yes. Underprediction elsewhere can cancel that error. Examine the reliability curve and the groups where the lender has the most money at risk.
:::

## From probability to money

### How much can you lose on one line?

Think of a client with a limit of 100 and a recent bill of 50, in the same units. They have 50 left to draw. If you assume they draw 40% of that unused credit at default, 20 more is at risk. Their **exposure at default** (EAD) is $50+20=70$. The assumed fraction of unused credit drawn is the **credit conversion factor** (CCF).

**Loss given default** (LGD) is the share of the exposure you would fail to recover if the client defaulted. With LGD of 45%, the loss at default would be $0.45\times70=31.5$. If the client's PD is 10%, that gives an **expected loss** of $0.10\times31.5=3.15$. Expected loss averages the loss across outcomes, weighting by their probabilities.

$$\mathrm{EL}=\mathrm{PD}\times\mathrm{LGD}\times\mathrm{EAD}.$$

The file gives outcomes and past balances. The model estimates PD. The exercise assumes the CCF, LGD and **net yield**, the annual interest and fees after funding and servicing costs as a fraction of average balance.

| Scenario input | Base value | How to read it |
|---|---|---|
| LGD | 45% | Assumed unrecovered share |
| CCF | 40% | Assumed draw on unused credit |
| Net yield | 12% per year | Assumed revenue on a paying client's average balance |
| Horizons | One year of revenue, next-month default | Later defaults are omitted |
| Dates | Unavailable | No test on a later cohort is possible |

Because the two horizons differ, interpret the profit below as a scenario calculation. An annual renewal decision would need default and revenue estimates over compatible horizons. `money` floors negative bills at zero for this scenario. It also floors unused credit at zero so a client already over limit receives no additional draw. It averages the recorded bills after flooring each one at zero.

Compute expected loss with the validation-fitted Platt PD and compare it with the loss obtained by replacing PD with the observed zero-or-one label. `pd.qcut` forms **deciles**, groups of roughly one tenth of clients ordered by PD. The printed loss columns use NT\$ thousands.

```python
assump = pd.DataFrame({
    "assumption": ["Loss given default (LGD)", "Share of the unused limit drawn at default (CCF)", "Net yield per year on the average balance of a client who pays",
                   "Horizon", "Currency", "Default rate in the portfolio"],
    "base value": ["45% of the exposure", "40%", "12% (interest and fees minus funding and servicing)", "one year of revenue; default means the event in the file (next month)", "NT$, as in the file", "22.1%, as in the file"],
    "status": ["invented; typical range for unsecured retail 40-80%", "invented", "invented", "simplification: later defaults are ignored", "the file", "the file; a real book may differ"]})
print(assump.to_string(index=False))
print()

def money(df, lgd=.45, ccf=.40, yld=.12):
    b1 = df.bill_amt1.clip(lower=0)
    ead = b1 + ccf * (df.limit_bal - b1).clip(lower=0)                         # exposure at default
    avg_bal = df[BILL].clip(lower=0).mean(axis=1)
    return ead.to_numpy(), (yld * avg_bal).to_numpy(), lgd

ead_te, rev_te, _ = money(d.loc[idx_te]); ead_va, rev_va, _ = money(d.loc[idx_va])
pd_te = cands["boosting + Platt"]; pd_va = platt.predict_proba(lg(p_va["boosting"]).reshape(-1, 1))[:, 1]   # PD = boosting score recalibrated on validation
yv = y[idx_va].to_numpy()
el_pred = pd_te * .45 * ead_te; el_real = yt * .45 * ead_te
dec = pd.qcut(pd_te, 10, labels=False, duplicates="drop")
tab = pd.DataFrame({"mean PD": pd.Series(pd_te).groupby(dec).mean(), "observed rate": pd.Series(yt).groupby(dec).mean(),
                    "expected loss (NT$ k)": pd.Series(el_pred).groupby(dec).sum() / 1e3, "realised loss (NT$ k)": pd.Series(el_real).groupby(dec).sum() / 1e3})
print(tab.round(3).to_string())
print("test portfolio: expected loss %.0f NT$ k, realised %.0f NT$ k (ratio %.2f); EAD %.0f NT$ k" % (el_pred.sum() / 1e3, el_real.sum() / 1e3, el_pred.sum() / el_real.sum(), ead_te.sum() / 1e3))
```

| Scope | Assumed EAD (NT\$ thousands) | Expected loss (NT\$ thousands) | Outcome-based loss (NT\$ thousands) |
|---|---:|---:|---:|
| All test clients | 587,736 | 50,159 | 48,796 |
| Highest PD decile | | 14,824 | 14,903 |

The portfolio ratio of expected to outcome-based loss is 1.03. The top decile has a mean PD of 0.707. The close loss totals show agreement under the assumed exposure and recovery formula. The column labelled “realised loss” in the output uses observed defaults and assumed loss amounts. Actual draws at default and recoveries are unavailable.

### Where should you draw the line?

Set a **cutoff** $c$ and approve a renewal only when PD is below $c$. In exercise 11.4 you will see four clients, ordered by PD. An approved payer earns one unit and an approved defaulter costs one unit. A declined client contributes zero.

| Client PD | Outcome $y$ | Contribution if approved |
|---:|---:|---:|
| 0.10 | 0 | +1 |
| 0.20 | 0 | +1 |
| 0.30 | 1 | −1 |
| 0.40 | 1 | −1 |

| Trial cutoff | Approved clients | Profit |
|---:|---|---:|
| 0.05 | None | 0 |
| 0.15 | First | 1 |
| 0.25 | First two | 2 |
| 0.35 | First three | 1 |
| 0.45 | All | 0 |

For each approved client the contribution is $(1-y)R-y\,\mathrm{LGD}\,\mathrm{EAD}$, with $R$ the assumed net revenue from a payer and $y$ the observed outcome. To choose a rule for a new client using their own amounts, replace $y$ with their PD. Approve when the resulting expected profit is positive. At the same PD, clients can have different balances and limits, which can change this decision.

Scan candidate cutoffs on validation. The Boolean array `pd_ < c` acts as an approval mask: multiplying by it sets declined clients' contributions to zero. `.argmax()` returns the position of the first largest profit. Apply the saved cutoff to test clients and compare it with the no-approval and all-approval benchmarks. The **oracle** knows the outcomes in advance and is a benchmark you cannot implement.

```python
def profit(approve, yy, ead, rev, lgd):
    """Realised profit: revenue from approved clients who pay, loss on approved clients who default."""
    return float(np.sum(approve * ((1 - yy) * rev - yy * lgd * ead)))

cuts = np.linspace(.02, .9, 177)
def best_cut(pd_, yy, ead, rev, lgd):
    pr = np.array([profit(pd_ < c, yy, ead, rev, lgd) for c in cuts])
    return cuts[pr.argmax()], pr

c_star, pr_va = best_cut(pd_va, yv, ead_va, rev_va, .45)
pr_te = np.array([profit(pd_te < c, yt, ead_te, rev_te, .45) for c in cuts])
per_client = lambda pd_, ead, rev, lgd: (1 - pd_) * rev > pd_ * lgd * ead          # approve when expected profit is positive
n_te = len(yt)
print("cutoff chosen on validation: approve if PD < %.3f  (approves %.1f%% of validation clients)" % (c_star, 100 * (pd_va < c_star).mean()))
print("test profit, NT$ k per 1000 clients:")
for lab, ap in [("approve everyone", np.ones(n_te, bool)), ("approve nobody", np.zeros(n_te, bool)), ("single PD cutoff (validation)", pd_te < c_star),
                ("per-client expected-profit rule", per_client(pd_te, ead_te, rev_te, .45)), ("oracle: approve exactly the good", yt == 0)]:
    print("  %-34s approved %5.1f%%   profit %8.0f   realised default rate among approved %.3f" % (
          lab, 100 * ap.mean(), 1000 * profit(ap, yt, ead_te, rev_te, .45) / n_te / 1e3, yt[ap].mean() if ap.any() else np.nan))
print("cutoff that would have been best on the test set: %.3f (profit %.0f vs %.0f at the validation cutoff, NT$ k per 1000 clients)" % (
      cuts[pr_te.argmax()], 1000 * pr_te.max() / n_te / 1e3, 1000 * profit(pd_te < c_star, yt, ead_te, rev_te, .45) / n_te / 1e3))
```

Validation chooses PD below 0.125 and approves 40.6% there.

| Policy on test clients | Approved | Default rate among approved | Scenario profit (NT\$ thousands per 1,000 clients) |
|---|---:|---:|---:|
| Approve all | 100.0% | 22.1% | −3,926 |
| Approve none | 0.0% | Undefined | 0 |
| Validation cutoff | 39.1% | 7.6% | 724 |
| Per-client expected profit | 32.6% | 10.4% | 1,208 |
| Oracle | 77.9% | 0.0% | 4,207 |

The per-client rule earns more in this scenario even with a higher default rate among approvals. The money per client matters alongside the count of defaults. For comparison, the best cutoff in hindsight on these test rows would be 0.130 with profit 749 in the same units. That hindsight result uses test labels and cannot serve as a fresh performance estimate for a selected rule.

### Would the decision change if the assumptions changed?

Repeat the validation cutoff search at each pair of LGD and yield values. This is a **sensitivity analysis**, a check of how much the decision depends on inputs you had to assume. Read the second table at the same row and column as the first. It reports test profit for that cell's validation cutoff.

```python
lgds, ylds = [.25, .45, .65, .85], [.04, .08, .12, .16, .20]
cut_grid = np.zeros((len(lgds), len(ylds))); gain = np.zeros_like(cut_grid)
for i, lg_ in enumerate(lgds):
    for j, yl in enumerate(ylds):
        e_v, r_v, _ = money(d.loc[idx_va], lg_, .4, yl); e_t, r_t, _ = money(d.loc[idx_te], lg_, .4, yl)
        c_, _ = best_cut(pd_va, yv, e_v, r_v, lg_)
        cut_grid[i, j] = c_
        gain[i, j] = 1000 * profit(pd_te < c_, yt, e_t, r_t, lg_) / n_te / 1e3
print("optimal cutoff (chosen on validation), rows LGD, columns yield:")
print(pd.DataFrame(cut_grid, index=[f"LGD {x:.0%}" for x in lgds], columns=[f"{x:.0%}" for x in ylds]).round(2).to_string())
print("test profit with that cutoff, NT$ k per 1000 clients:")
print(pd.DataFrame(gain, index=[f"LGD {x:.0%}" for x in lgds], columns=[f"{x:.0%}" for x in ylds]).round(0).to_string())
```

Across the grid the displayed cutoffs range from 0.04 to 0.29. At the lowest yield the profits are close to the approve-none benchmark. The base scenario cutoff rounds to 0.12 in this grid and is printed to three decimals in the policy output.

| LGD | Yield | Test scenario profit per 1,000 (NT\$ thousands) |
|---:|---:|---:|
| 45% | 8% | −9 |
| 85% | 12% | −131 |

These are test losses for the selected cutoffs. Compare with approving none under each assumption. A cutoff that performed best on validation can still lose on a fresh sample. Use independent evidence about recovery and revenue before generalising the base scenario's approval rate.

Plot profit against cutoff on the left and the validation choices by LGD and yield on the right.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(cuts, 1000 * pr_va / len(yv) / 1e3, color=C.blue, label="validation (cutoff chosen here)")
ax[0].plot(cuts, 1000 * pr_te / n_te / 1e3, color=C.orange, label="test (reported)")
ax[0].axvline(c_star, color=C.ink, lw=1.2, ls="--")
ax[0].axhline(0, color=C.muted, lw=.8)
ax[0].set(xlabel="approve if predicted default probability is below", ylabel="profit (NT$ thousand per 1000 clients)", title="Profit peaks well before 'approve everyone'")
ax[0].legend(loc="lower left")
im = ax[1].imshow(cut_grid, cmap="Blues", aspect="auto", origin="lower")
ax[1].set(xticks=range(len(ylds)), xticklabels=[f"{x:.0%}" for x in ylds], yticks=range(len(lgds)), yticklabels=[f"{x:.0%}" for x in lgds],
          xlabel="net yield per year on the average balance", ylabel="loss given default", title="The optimal cutoff moves with both", )
ax[1].grid(False)
for i in range(len(lgds)):
    for j in range(len(ylds)):
        ax[1].text(j, i, "%.2f" % cut_grid[i, j], ha="center", va="center", color="white" if cut_grid[i, j] > cut_grid.mean() else C.ink, fontsize=9)
fig.colorbar(im, ax=ax[1], label="cutoff on default probability")
plt.show()
```

Read the test curve at the dashed line picked on validation. Then follow the grid along a row to see what happens as revenue rises. The cutoff responds to the price of taking risk even though the PD model stays fixed.

**Quick check.** Two clients have identical PD and revenue. One has much higher EAD. Which is harder to approve under the per-client rule?

::: details Answer
The client with higher exposure. With the same LGD and PD, they have higher expected loss and lower expected profit.
:::

## Scorecard, fairness and drift

### How do you explain a points score?

A **scorecard** gives a client base points plus points for each characteristic. Group each characteristic into **bins**, ranges or categories that share a points value. For example, if the base is 500 and three active bins contribute $18,-24,14$, the total is $500+18-24+14=508$. A higher score indicates lower risk.

To translate probability into points, use repayment odds: $(1-p)/p$ for default probability $p$. Odds of 50 good clients per bad client mean $p=1/(50+1)$. The scale assigns 600 points to those odds. **Points to double the odds** (PDO) is the increase in score when repayment odds double. With PDO of 20, 100-to-1 is worth 620 and 25-to-1 is worth 580.

$$S=S_0+\mathrm{PDO}\log_2\left(\frac{(1-p)/p}{o_0}\right).$$

Here $S$ is the score, $S_0$ is the score at the chosen base odds $o_0$, and $\log_2$ counts doublings relative to those base odds. At half the base odds the logarithm is −1, so you subtract one PDO.

Build bins for the latest repayment status, months late, utilisation, repayment ratio, limit and age. `pd.cut` assigns ranges from fixed edges. `pd.get_dummies` creates one indicator for each bin and the code drops one **reference bin** per characteristic so the other coefficients measure differences from it. Fit on the training rows, convert coefficients to points and add the selected bins for each test client. Use the negative score for AUC, since AUC here expects a larger number for greater default risk.

```python
# A scorecard: bins, a logistic regression on the bins, coefficients turned into points. No sex, marital status or education.
def bins_of(df):
    b = pd.DataFrame(index=df.index)
    b["last month"] = pd.cut(df.pay_1, [-3, -1, 0, 1, 99], labels=["paid or unused", "revolving", "1 month late", "2+ months late"]).astype(str)
    b["months late (of 6)"] = pd.cut((df[[f"pay_{k}" for k in range(1, 7)]] > 0).sum(axis=1), [-1, 0, 2, 6], labels=["0", "1-2", "3-6"]).astype(str)
    b["utilisation"] = pd.cut(df[BILL].mean(axis=1) / df.limit_bal, [-1e9, .1, .4, .7, 1, 1e9], labels=["<10%", "10-40%", "40-70%", "70-100%", ">100%"]).astype(str)
    pr = df[[f"pay_amt{k}" for k in range(1, 6)]].sum(axis=1) / df[BILL[1:]].clip(lower=0).sum(axis=1).clip(lower=1)
    b["repayment ratio"] = pd.cut(pr, [-1, .05, .2, 1, 99], labels=["<5%", "5-20%", "20-100%", ">100%"]).astype(str)
    b["limit (NT$)"] = pd.cut(df.limit_bal, [0, 50e3, 150e3, 300e3, 2e6], labels=["<50k", "50-150k", "150-300k", "300k+"]).astype(str)
    b["age"] = pd.cut(df.age, [0, 29, 39, 99], labels=["<30", "30-39", "40+"]).astype(str)
    return b

bins_of.order = {"last month": ["paid or unused", "revolving", "1 month late", "2+ months late"], "months late (of 6)": ["0", "1-2", "3-6"],
                 "utilisation": ["<10%", "10-40%", "40-70%", "70-100%", ">100%"], "repayment ratio": ["<5%", "5-20%", "20-100%", ">100%"],
                 "limit (NT$)": ["<50k", "50-150k", "150-300k", "300k+"], "age": ["<30", "30-39", "40+"]}

Bn = bins_of(d)
D = pd.get_dummies(Bn, prefix_sep="|", dtype=float)
ref = [c for c in D.columns if c.endswith(("paid or unused", "|0", "<10%", "<5%", "<50k", "<30"))]   # one reference bin per characteristic
Dm = D.drop(columns=ref)
sc = LogisticRegression(max_iter=2000).fit(Dm.loc[idx_tr], y[idx_tr])
FACTOR = 20 / np.log(2)                                  # 20 points double the odds
OFFSET = 600 - FACTOR * np.log(50)                       # 600 points = 50 good clients per bad one
pts = pd.Series(-FACTOR * sc.coef_[0], index=Dm.columns)
for c in ref:
    pts[c] = 0.0
base_pts = OFFSET - FACTOR * sc.intercept_[0]
score = lambda idx: base_pts + D.loc[idx, pts.index].to_numpy() @ pts.to_numpy()
s_te = score(idx_te)
order = [f"{ch}|{lab}" for ch, labs in bins_of.order.items() for lab in labs]
pts = pts.reindex(order)
tabp = pts.rename("points").reset_index(); tabp[["characteristic", "bin"]] = tabp["index"].str.split("|", expand=True)
print(tabp.assign(points=lambda t: t.points.round(0).astype(int))[["characteristic", "bin", "points"]].to_string(index=False))
print("base points %.0f; test AUC of the scorecard %.3f (boosting %.3f, logistic %.3f); score range %.0f to %.0f" % (
      base_pts, roc_auc_score(yt, -s_te), roc_auc_score(yt, p_te["boosting"]), roc_auc_score(yt, p_te["logistic"]), s_te.min(), s_te.max()))
```

The scorecard uses 23 bins, and scores range from 440 to 581. The latest-status bin for revolving earns 18 points while paid or unused earns zero relative to the fitting reference.

| Model | Test AUC |
|---|---:|
| Scorecard | 0.777 |
| Boosting | 0.785 |
| Logistic model from the ranking section | 0.771 |

::: details Going deeper
If the fitted log odds of default are $z=\log[p/(1-p)]$, the log odds of repayment are $-z$. To get the points, multiply each logistic coefficient by $-\mathrm{PDO}/\log 2$. Apply the same factor to the intercept, the log odds when all reference bins are active, then add the offset $S_0-(\mathrm{PDO}/\log 2)\log o_0$. That is why the fitted base points printed by the code differ from the scale anchor.

Read exact bin membership from the edges in `pd.cut`. By default each interval includes its right edge. The displayed utilisation label “<10%” therefore includes an exact value of 10%.
:::

A **reason code** identifies a characteristic with a large points shortfall relative to the highest-scoring bin for that characteristic. For example, the latest status shortfall for paid or unused is $18-0=18$. The baseline for the reason calculation is the best-scoring bin. The baseline for fitting is whichever bin you omitted.

Select a seeded random sample of declined clients with PD under the cap in the code. For each one, compare their bins with the best bins and print the largest shortfalls. The printed PD is from calibrated boosting. The points and reasons come from the separate scorecard.

```python
# Reason codes: for the declined clients with the highest PD, which characteristics cost them the most points?
best_in = tabp.groupby("characteristic").points.max()
Bte = Bn.loc[idx_te]
declined = np.where((pd_te > c_star) & (pd_te < .6))[0]
worst = np.random.default_rng(25).choice(declined, 3, replace=False)
for r in worst:
    row = Bte.iloc[r]
    short = {ch: best_in[ch] - pts[f"{ch}|{row[ch]}"] if f"{ch}|{row[ch]}" in pts.index else 0 for ch in Bte.columns}
    top = sorted(short.items(), key=lambda kv: -kv[1])[:3]
    print("client PD %.2f, score %.0f, declined. Reasons: %s" % (pd_te[r], s_te[r], "; ".join(f"{ch} = {row[ch]} (-{v:.0f} pts)" for ch, v in top)))
```

For the second client, low utilisation costs 14 points compared with the best utilisation bin. In this file low utilisation can include clients who have paid in full or who use the card very little. The result describes a fitted association. Changing a balance need not change a client's actual risk or explain their boosting-based decline. For a live points policy, you might merge unstable bins or enforce **monotonicity**, meaning the points can only move in one direction as the characteristic increases, where the business has reason to expect such a relationship.

### Do groups experience the same decisions?

Excluding sex from the main model still leaves the possibility of **proxies**, other inputs associated with sex. Start by asking what outcome you want to compare. Approval rates use all clients in a group. The share of defaulters declined uses only eventual defaulters, and the share of non-defaulters declined uses only clients who paid. Calibration compares observed default rates with PDs.

For example, suppose you decline two eventual defaulters and one of three clients who pay. The decline rate among defaulters is $2/2=100\%$, and the decline rate among clients who pay is $1/3$. The overall approval rate is $2/5$. Keep those denominators separate when you interpret the output.

In the next block, `m` selects a group, `&` combines conditions row by row and `~ap` selects declines. The bootstrap samples test clients with replacement and recomputes the difference between groups. The last fit uses sex only for a separate diagnostic comparison, outside the renewal rule.

```python
# Fairness check by sex on the test set. The models never saw sex.
sex = d.loc[idx_te, "sex"].to_numpy()
ap = pd_te < c_star
rows = []
for s_, nm in [(1, "men"), (2, "women")]:
    m = sex == s_
    rows.append((nm, m.sum(), yt[m].mean(), pd_te[m].mean(), ap[m].mean(), (~ap[m & (yt == 1)]).sum() / (m & (yt == 1)).sum(),
                 (~ap[m & (yt == 0)]).sum() / (m & (yt == 0)).sum(), yt[m & ap].mean(), roc_auc_score(yt[m], pd_te[m]), hosmer_lemeshow(pd_te[m], yt[m], 10)[1]))
fair = pd.DataFrame(rows, columns=["group", "n", "default rate", "mean PD", "approved", "defaulters declined", "good declined", "default rate | approved", "AUC", "HL p"]).set_index("group")
print(fair.round(3).T.to_string())
rng = np.random.default_rng(23)
gap_app, gap_cal = [], []
for _ in range(1000):
    i = rng.integers(0, len(yt), len(yt)); s_i, a_i, y_i, p_i = sex[i], ap[i], yt[i], pd_te[i]
    gap_app.append(a_i[s_i == 2].mean() - a_i[s_i == 1].mean())
    gap_cal.append((y_i[s_i == 2].mean() / p_i[s_i == 2].mean()) - (y_i[s_i == 1].mean() / p_i[s_i == 1].mean()))
print("approval rate, women minus men: %.3f (95%% bootstrap %.3f to %.3f)" % (ap[sex == 2].mean() - ap[sex == 1].mean(), *np.percentile(gap_app, [2.5, 97.5])))
print("observed/predicted default rate, women minus men: %.3f (95%% bootstrap %.3f to %.3f)" % (
      yt[sex == 2].mean() / pd_te[sex == 2].mean() - yt[sex == 1].mean() / pd_te[sex == 1].mean(), *np.percentile(gap_cal, [2.5, 97.5])))
hg_sex = HistGradientBoostingClassifier(learning_rate=.05, max_iter=400, early_stopping=True, validation_fraction=.15, random_state=0).fit(d.loc[idx_tr, RAW + ["sex"]], y[idx_tr])
print("test AUC if the boosting model were allowed to use sex: %.4f (without: %.4f)" % (roc_auc_score(yt, hg_sex.predict_proba(d.loc[idx_te, RAW + ["sex"]])[:, 1]), roc_auc_score(yt, p_te["boosting"])))
```

| Test metric | Men | Women |
|---|---:|---:|
| Observed default rate | 23.1% | 21.5% |
| Mean PD | 23.2% | 22.0% |
| Approved | 39.0% | 39.1% |
| Defaulters declined | 87.2% | 86.3% |
| Non-defaulters declined | 53.2% | 53.9% |
| AUC | 0.785 | 0.784 |
| HL p-value | 0.458 | 0.558 |

| Difference (women minus men) | Estimate | 95% bootstrap interval |
|---|---:|---:|
| Approval rate | 0.001 | −0.022 to 0.027 |
| Ratio of observed to predicted defaults | −0.017 | −0.099 to 0.064 |

The measured gaps are small here, with uncertainty in both directions. Adding sex in the diagnostic fit changes AUC from 0.7847 to 0.7844. That comparison tells you about ranking on this file.

Draw the reliability curve separately for each group and compare approval and decline rates on the bar chart.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.7))
for s_, nm, col in [(1, "men", C.blue), (2, "women", C.orange)]:
    m = sex == s_
    fy, fx = calibration_curve(yt[m], pd_te[m], n_bins=8, strategy="quantile")
    ax[0].plot(fx, fy, "o-", color=col, ms=4, label=nm)
ax[0].plot([0, .8], [0, .8], color=C.muted, ls="--", lw=1)
ax[0].set(xlabel="mean predicted probability in the bin", ylabel="observed default rate (test)", title="Calibrated within each group", xlim=(0, .8), ylim=(0, .8))
ax[0].legend(loc="upper left")
x = np.arange(3); w = .38
for k, (nm, col) in enumerate([("men", C.blue), ("women", C.orange)]):
    v = fair.loc[nm, ["approved", "defaulters declined", "good declined"]].to_numpy(float) * 100
    ax[1].bar(x + (k - .5) * w, v, w, color=col, label=nm)
    for xi, vi in zip(x + (k - .5) * w, v):
        ax[1].text(xi, vi + 1, "%.0f" % vi, ha="center", fontsize=8)
ax[1].set(xticks=x, xticklabels=["approved", "defaulters\ndeclined", "good clients\ndeclined"], ylabel="percent of the group (test)", title="Approval and error rates are almost equal", ylim=(0, 100))
ax[1].legend(loc="upper right")
plt.show()
```

Read the three kinds of bars using the denominators above. The reliability curves and HL results give limited evidence about calibration on this file. The sample covers only clients the issuer had already accepted. The audit leaves open whether proxies matter in future decisions, how prior lending selected these clients, and whether a policy satisfies the relevant jurisdiction's legal requirements.

When groups have different default rates, equal approval and equal error rates can conflict. If two groups share the same decline rates within each outcome class, the group with more defaulters gets more weight on the defaulter decline rate. Its overall approval rate will then differ unless the two class-specific decline rates are equal. Group calibration is a separate requirement. Here the underlying default rates are close.

### What can you monitor before new outcomes arrive?

**Drift** is a change in the distribution of inputs or scores across populations or time. The **population stability index** (PSI) measures drift by comparing the shares of clients in fixed bins. Use **quantiles**, cut points based on the ordered values of a reference population, to set the bin edges. Count both populations with the same edges so a change can show up in the bin shares.

Suppose the reference has shares $0.5,0.5$ and a new sample has shares $0.75,0.25$. The first bin gains $0.25$ and the second loses $0.25$. Multiplying each change by the log of the share ratio gives $0.25\ln(1.5)-0.25\ln(0.5)=0.25\ln(3)$, about 0.275. A gain has a positive log ratio and a loss a negative one, so both add to the index.

$$\mathrm{PSI}=\sum_i(a_i-e_i)\ln(a_i/e_i).$$

Here $e_i$ is the reference share and $a_i$ the comparison share in bin $i$. Identical shares give zero. The code drops repeated quantile edges with `np.unique`, extends the outer edges to infinity and floors shares at $10^{-4}$ so that the log is finite even for empty bins. It compares train and test scores, then treats selected subsets as examples of a changed client mix. The bootstrap resamples test clients against the fixed training reference.

```python
def psi(expected, actual, bins=10):
    """Population stability index with bin edges from quantiles of the reference sample."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1))); edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected); a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))

s_tr = score(idx_tr)
rng = np.random.default_rng(24)
noise = np.array([psi(s_tr, rng.choice(s_te, len(s_te), replace=True)) for _ in range(500)])
young = d.loc[idx_te, "age"].to_numpy() < 30
print("noise floor: PSI of a resample of the test scores against train: mean %.4f, 95th percentile %.4f; theory (bins-1)(1/n1+1/n2) = %.4f" % (
      noise.mean(), np.quantile(noise, .95), 9 * (1 / len(s_tr) + 1 / len(s_te))))
print("PSI of the score, train vs test: %.4f" % psi(s_tr, s_te))
print("PSI of the score, train vs test clients under 30: %.4f (%d clients)" % (psi(s_tr, s_te[young]), young.sum()))
hi = d.loc[idx_te, "limit_bal"].to_numpy() <= 50e3
print("PSI of the score, train vs test clients with limit <= 50k: %.4f (%d clients)" % (psi(s_tr, s_te[hi]), hi.sum()))
print("PSI by input, train vs test:", {c: round(psi(F.loc[idx_tr, c].to_numpy(float), F.loc[idx_te, c].to_numpy(float)), 4) for c in ["log_limit", "age", "util_mean", "payratio_mean"]})
```

| Comparison against training scores | Clients in comparison | PSI |
|---|---:|---:|
| Entire test set | 6,000 | 0.0013 |
| Test clients younger than 30 | 1,885 | 0.0276 |
| Test clients with limits up to NT\$ 50,000 | 1,482 | 0.4320 |

The low-limit subset stands out. Common credit-monitoring rules of thumb treat PSI below 0.1 as stable, 0.1 to 0.25 as worth watching, and above 0.25 as a signal to investigate. Treat those cutoffs as operational conventions and interpret them alongside the sample size and the population being compared.

::: details Going deeper
| Same-population yardstick against train | PSI |
|---|---:|
| Mean across test resamples | 0.0028 |
| 95th percentile across test resamples | 0.0048 |
| Approximate theoretical mean for ten bins | 0.0020 |

The resampling comparison is conditional on the realised test sample, so its variation builds on the train-to-test difference already present. The theoretical yardstick is $(k-1)(1/n_1+1/n_2)$, where $k$ is the number of bins and $n_1,n_2$ are the sample sizes. It comes from a small-difference approximation for bin shares under a common distribution. It gives a scale for sampling noise here, rather than a universal alert level.
:::

**Quick check.** The PSI is close to zero and you have no new default outcomes. Can you verify that predicted probabilities still match observed default rates?

::: details Answer
You can verify similar score shares in the chosen bins. Wait for outcomes to check calibration and the error rates of the policy. Risk can change at the same score.
:::

Audit codes and fit preprocessing on the data available to each fit.\
Check ranking and probability calibration on unseen clients.\
State the exposure, loss, revenue and horizon assumptions before choosing a rule.\
Use points to explain the scorecard, and audit the actual policy's group outcomes.\
Monitor score drift now and compare PD with defaults once outcomes arrive.

| If you need to know | Use |
|---|---|
| Whether a score separates defaulters from clients who pay | AUC and credit KS |
| Whether predicted probabilities agree with outcomes | Reliability curve, HL and Brier score |
| Which policy earns more under stated assumptions | Validation profit and a sensitivity grid |
| Whether the new score distribution has shifted | PSI with fixed reference bins |

## Exercises

**11.1 The credit KS.** Implement `ks_stat(score, y)` for descending risk scores. Return the maximum absolute gap between cumulative shares of defaulters and clients who pay. The checks use untied scores.

::: details Hint
Use the sort positions to reorder the outcomes. Compute two cumulative counts, then divide each by its own class total.
:::

```python exercise=11.1
def ks_stat(score, y):
    """Largest gap between cumulative bad and cumulative good shares, sorted by descending score."""
    raise NotImplementedError
```

```python check=11.1
rng = np.random.default_rng(1)
yy = (rng.random(3000) < .25).astype(int)
sc_ = rng.normal(size=3000) + 1.2 * yy
ref = stats.ks_2samp(sc_[yy == 1], sc_[yy == 0]).statistic
assert abs(ks_stat(sc_, yy) - ref) < 1e-9, "should equal the two-sample KS statistic between bads and goods, %.4f; got %.4f" % (ref, ks_stat(sc_, yy))
assert abs(ks_stat(np.arange(10.), np.array([0] * 5 + [1] * 5)) - 1) < 1e-9, "a perfect ranking has KS = 1"
assert ks_stat(rng.normal(size=4000), (rng.random(4000) < .3).astype(int)) < .08, "a useless score has KS near 0"
print("11.1 correct")
```

```python solution=11.1
def ks_stat(score, y):
    score, y = np.asarray(score, float), np.asarray(y)
    o = np.argsort(-score, kind="stable"); y = y[o]
    return float(np.max(np.abs(np.cumsum(y) / y.sum() - np.cumsum(1 - y) / (1 - y).sum())))
```

Check that a perfect ranking gives a gap of one. The short solution can count inside ties. See the tied-score note above before using it with rounded scores.

**11.2 Hosmer–Lemeshow.** Implement `hl_test(p, y, g=10)` returning `(statistic, p_value)`. Sort positions by probability and use `np.array_split` to make nearly equal groups. Compute the contribution for each group and use the chi-square reference with $g$ degrees of freedom for this fresh-data exercise. Assume each group has a mean strictly between zero and one.

::: details Hint
The sum of probabilities is the expected count and the sum of labels is the observed count. Use the chi-square survival function for the upper tail.
:::

```python exercise=11.2
def hl_test(p, y, g=10):
    """Hosmer-Lemeshow statistic and p-value on data the model has not seen."""
    raise NotImplementedError
```

```python check=11.2
rng = np.random.default_rng(2)
pp = rng.uniform(.02, .8, 5000)
good = (rng.random(5000) < pp).astype(int)
bad = (rng.random(5000) < np.clip(pp * 1.35, 0, 1)).astype(int)
s1, p1 = hl_test(pp, good); s2, p2 = hl_test(pp, bad)
grp = np.array_split(np.argsort(pp, kind="stable"), 10)
ref = sum((good[i].sum() - pp[i].sum()) ** 2 / (len(i) * pp[i].mean() * (1 - pp[i].mean())) for i in grp)
assert abs(s1 - ref) < 1e-6, "statistic should be %.4f, got %.4f" % (ref, s1)
assert abs(p1 - stats.chi2.sf(ref, 10)) < 1e-9, "p-value uses 10 degrees of freedom"
assert p2 < 1e-6, "probabilities 35% too low must be rejected"
print("11.2 correct")
```

```python solution=11.2
def hl_test(p, y, g=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    stat = 0.0
    for ix in np.array_split(np.argsort(p, kind="stable"), g):
        pb = p[ix].mean()
        stat += (y[ix].sum() - p[ix].sum()) ** 2 / (len(ix) * pb * (1 - pb))
    return float(stat), float(stats.chi2.sf(stat, g))
```

The check compares data generated from the stated probabilities with data generated from higher probabilities. Look for much stronger evidence of poor fit in the second case.

**11.3 Population stability index.** Implement `psi_value(expected, actual, bins=10)`. Use quantile edges from the reference sample and extend the outer edges to $\pm\infty$. For this exercise, use the requested quantile grid directly, as checked on continuous samples. Floor each share at $10^{-4}$ before calculating the index.

::: details Hint
Call `np.histogram` for both samples with the same edges. Divide counts by the corresponding sample size before applying the floor.
:::

```python exercise=11.3
def psi_value(expected, actual, bins=10):
    """PSI of `actual` against the reference sample `expected`."""
    raise NotImplementedError
```

```python check=11.3
rng = np.random.default_rng(3)
a = rng.normal(size=20000); b = rng.normal(size=20000); c_ = rng.normal(.5, 1, 20000)
assert psi_value(a, a) < 1e-9, "a sample against itself has PSI 0"
assert psi_value(a, b) < .01, "two samples from one distribution: PSI near 0"
assert .1 < psi_value(a, c_) < .4, "a half-standard-deviation shift gives PSI of about 0.2"
e = np.quantile(a, np.linspace(0, 1, 11)); e[0], e[-1] = -np.inf, np.inf
ea = np.clip(np.histogram(a, e)[0] / len(a), 1e-4, None); ac = np.clip(np.histogram(c_, e)[0] / len(c_), 1e-4, None)
assert abs(psi_value(a, c_) - np.sum((ac - ea) * np.log(ac / ea))) < 1e-9, "check the binning and the formula"
print("11.3 correct")
```

```python solution=11.3
def psi_value(expected, actual, bins=10):
    expected, actual = np.asarray(expected, float), np.asarray(actual, float)
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1)); edges[0], edges[-1] = -np.inf, np.inf
    e = np.clip(np.histogram(expected, edges)[0] / len(expected), 1e-4, None)
    a = np.clip(np.histogram(actual, edges)[0] / len(actual), 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))
```

Compare identical, independent same-distribution and shifted samples. The same-distribution samples can give a small positive value because their bin counts vary.

**11.4 The profit-optimal cutoff.** Implement `best_cutoff(pd_, y, ead, rev, lgd, grid)`. Use the strict rule `pd_ < c`. Sum the revenue for approved clients who pay and subtract the loss for approved defaulters. Return the first cutoff that attains the largest profit.

::: details Hint
Work through the four clients in the cutoff example. The mask should include only the first two at $c=0.25$.
:::

```python exercise=11.4
def best_cutoff(pd_, y, ead, rev, lgd, grid):
    """Cutoff in `grid` that maximises realised profit."""
    raise NotImplementedError
```

```python check=11.4
pdv = np.array([.1, .2, .3, .4]); yv_ = np.array([0, 0, 1, 1]); one = np.ones(4)
assert abs(best_cutoff(pdv, yv_, one, one, 1.0, np.array([.05, .15, .25, .35, .45])) - .25) < 1e-9, "approve the two clients below 0.25 only"
assert best_cutoff(pdv, np.zeros(4), one, one, 1.0, np.array([.05, .25, .5])) == .5, "nobody defaults: approve everyone"
assert best_cutoff(pdv, np.ones(4), one, one, 1.0, np.array([.05, .25, .5])) == .05, "everybody defaults: approve nobody"
print("11.4 correct")
```

```python solution=11.4
def best_cutoff(pd_, y, ead, rev, lgd, grid):
    pd_, y, ead, rev = (np.asarray(v, float) for v in (pd_, y, ead, rev))
    pr = [np.sum((pd_ < c) * ((1 - y) * rev - y * lgd * ead)) for c in grid]
    return grid[int(np.argmax(pr))]
```

The checks also cover portfolios where everyone pays or everyone defaults. Verify that the code reaches the appropriate extreme in each case.

**11.5 Points to double the odds.** Implement `scorecard_points(pd_, base_score=600, base_odds=50, pdo=20)` for a scalar or an array of probabilities strictly between zero and one. Convert to repayment odds and apply the scale from the scorecard section.

::: details Hint
Divide repayment odds by the base odds before taking the base-two logarithm. This makes the score at the base odds equal to the base points.
:::

```python exercise=11.5
def scorecard_points(pd_, base_score=600, base_odds=50, pdo=20):
    """Score for a default probability: higher score, safer client."""
    raise NotImplementedError
```

```python check=11.5
assert abs(scorecard_points(1 / 51) - 600) < 1e-9, "odds 50:1 are worth 600 points"
assert abs(scorecard_points(1 / 101) - 620) < 1e-9, "odds 100:1 are 20 points more"
assert abs(scorecard_points(1 / 26) - 580) < 1e-9, "odds 25:1 are 20 points fewer"
s_ = scorecard_points(np.array([.5, .1]))
assert s_[0] < s_[1] and abs(s_[0] - (600 - 20 * np.log2(50))) < 1e-9, "must work on arrays; 50:50 odds"
print("11.5 correct")
```

```python solution=11.5
def scorecard_points(pd_, base_score=600, base_odds=50, pdo=20):
    pd_ = np.asarray(pd_, float)
    factor = pdo / np.log(2)
    return base_score - factor * np.log(base_odds) + factor * np.log((1 - pd_) / pd_)
```

The checks compare the base odds with doubled and halved odds. Confirm that safer clients receive higher points.

## What a company would ask

**“Can you give us a PD for each existing client?”** Deliver a probability with a named horizon, the reliability curve and the HL check from held-out clients. Show the portfolio's default rate alongside the predictions. The issuer's current population may have a different rate.

**“Which credit lines should we renew?”** Give the cutoff selected on validation, scenario profit on test and comparisons with approving all or none. Supply the LGD, yield and exposure assumptions and the grid that shows when the decision changes.

**“Does the policy affect groups differently?”** Show which inputs the model uses, which it excludes and why. Compare approval, error rates and calibration with intervals, and state which clients are represented in the audit.

## Interview

**Your model has AUC 0.78. What else do you need before it goes live?**

::: details Answer
Check calibration because pricing and provisions use the probabilities. Specify the decision rule and assumptions about loss and revenue. Test later clients when dated data become available and set up group comparisons, score drift checks and outcome-based monitoring.
:::

**What is the difference between the KS used in credit and the KS test?**

::: details Answer
Start from the same maximum gap between the cumulative score distributions of defaulters and non-defaulters. In credit the gap describes ranking separation. The test p-value measures the evidence against identical distributions under its assumptions. In the boosting example the gap was 0.449 and the p-value was $1.3\times10^{-188}$. The shuffled-label results provide a scale for gaps under random ordering.
:::

**Why can a model with a better AUC be a worse model?**

::: details Answer
Ordering may improve while probabilities get worse. In the weighted logistic example AUC stays close to the original, but the mean prediction is 0.4354 against 0.2212 observed. A price or loss estimate that uses those probabilities can be badly biased. Also inspect the highest-risk groups, where a probability error can matter even when the overall average looks close.
:::

## Take it further

**Extension.** Test a varying LGD. If you can find loss amounts and exposures at default, use them to estimate the unrecovered share. For a scenario exercise, draw LGD from a beta distribution, a distribution on the interval from zero to one, with a mean of 0.45. Compare the resulting profit interval with the constant-LGD case. Then compare the per-client rule with the single cutoff over the sensitivity grid.

**References**

- I-Cheng Yeh and Che-hui Lien, "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients", *Expert Systems with Applications* 36 (2009). The source of the data.
- Naeem Siddiqi, *Credit Risk Scorecards* (Wiley, 2006). Binning, points and reason codes.
- Glenn Brier, "Verification of forecasts expressed in terms of probability", *Monthly Weather Review* 78 (1950).

### Your project

This is portfolio project 1. Prepare a public repository that a recruiter can read in five minutes.

1. **Decision.** Write one sentence that says who keeps a credit line, what the rule earns on the untouched test set, and under which assumptions.
2. **Structure.** Include `README.md`, `data/` with the shareable source file or a download script, `notebooks/` or `src/` with your functions, `tests/` with at least one test, and `requirements` or `pyproject.toml`.
3. **README.** Put the AUC with its interval, the calibration result and the test profit per 1,000 clients in the first three lines. Include the assumptions table, sensitivity grid and figures. Add a section called “What this does not show” covering missing dates, existing clients, assumed LGD and yield, and fairness limits.
4. **Evaluation.** Fix the random seeds. Use training and validation to choose models, calibrators and cutoffs, then report the test set once. Exclude `id` and sex from the policy's features. Specify what to monitor before defaults arrive and what to check after.
5. **Extension.** Choose monotonic scorecard constraints, a different loss model or a bootstrap interval for profit. Write what you tried and where it failed.
