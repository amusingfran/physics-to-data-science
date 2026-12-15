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

A bank issues credit cards and has to decide, client by client, who keeps a line open for the next year. Approve too many and the defaults eat the interest. Approve too few and revenue walks away. The credit committee wants three things: a probability of default for each client, an approval rule it can defend to a regulator, and a number in money.

This is portfolio project 1. It asks for a model, but most of the work is deciding what to trust. Does the model rank clients well? Are its probabilities true? What do they buy, under assumptions nobody has given you? Does it treat men and women alike? Will it still work next year?

## The data

A row is one credit card client of a Taiwanese issuer, with 30,000 clients and 25 columns. The file comes from Yeh and Lien (2009). It has the credit limit, sex, education, marital status, age, six months of repayment status (`pay_1` is September, the most recent), six bills, six payments, and `default`: whether the client missed the payment the next month. Amounts are in New Taiwan dollars (NT\$). The default rate is 22.12%, with no missing values and no duplicated rows.

Two limits to state at once. There is **no date column**, so a time split is impossible: I split at random, and the test result is what you would get if next year looked exactly like this year. And these are existing clients with six months of behaviour, not applicants. The model is a behavioural score for renewing lines, not an application scorecard.

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

d = load("credit_default")
print(d.shape, "default rate %.4f" % d.default.mean(), " duplicated rows:", int(d.duplicated().sum()), " missing:", int(d.isna().sum().sum()))
print(d[["limit_bal", "age", "bill_amt1", "pay_amt1"]].describe().round(0).to_string())
```

## Look before you model: codes, order, leakage

**Undocumented codes.** The documentation lists education 1 to 4 and marital status 1 to 3, and repayment status -1 (paid duly) and 1 to 9. The file also contains education 0, 5 and 6, marital status 0, and repayment status -2 and 0. Codes 4, 5 and 6 of education have default rates of 5.7%, 6.4% and 15.7% on 123, 280 and 51 clients, against 19% to 25% for the documented levels, so they are not noise to merge blindly. The surprise is `pay_1`: clients coded -1 (paid duly) default more (16.8%) than those coded 0, who pay at least the minimum and revolve (12.8%). A model that treats the column as a number cannot represent this, which is why I give the three codes separate indicators. Also 1,930 clients have a negative bill in some month (credit balances), which I leave as they are.

**Row order carries information.** I cut the row order into tenths. The default rate goes from 19.1% to 25.8%, and a chi-square test against independence gives $p=5\times10^{-8}$. The file was not shuffled. Never use `id` as a feature. It also means that a split by row order would be a biased split, which is why I split at random.

**Leakage.** Three kinds. Time leakage (using information from after the decision) cannot be checked without dates; `pay_1` is September's status and the default is October's payment, which is plausible at scoring time but is the first thing to confirm with the data owner. Row-order leakage is the `id` above. Preprocessing leakage is the one you build by accident, and I show it: target-encode the many-valued pair (limit, age), 1,854 distinct cells for 18,000 training rows, using the labels of the rows you train on. The naive encoding gives an AUC of 0.733 on its own training rows and 0.578 on validation. Encoding out of fold gives 0.574 on the training rows, honest and matching 0.578. The gap is pure memorisation.

```python
for col in ["education", "marriage", "pay_1"]:
    print(d.groupby(col).default.agg(n="size", rate="mean").round(3).T.to_string(), "\n")
print("clients with a negative bill in some month:", int((d[[f"bill_amt{k}" for k in range(1, 7)]] < 0).any(axis=1).sum()))
bins = pd.cut(d.id, 10)
t = pd.crosstab(bins, d.default)
print("default rate by tenth of the row order:", (t[1] / t.sum(axis=1)).round(3).tolist())
print("chi-square test of 'default is independent of row order': p = %.1e" % stats.chi2_contingency(t)[1])
```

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
for a_, b_ in KFold(5, shuffle=True, random_state=0).split(idx_tr):
    m = y_tr.iloc[a_].groupby(tr_cell.iloc[a_]).mean()
    oof.iloc[b_] = tr_cell.iloc[b_].map(m).to_numpy()
oof = oof.fillna(y_tr.mean())
from sklearn.metrics import roc_auc_score
va_enc = va_cell.map(y_tr.groupby(tr_cell).mean()).fillna(y_tr.mean())
print("distinct (limit, age) cells: %d of %d training rows" % (tr_cell.nunique(), len(tr_cell)))
print("naive encoding : AUC on its own training rows %.3f, on validation %.3f" % (roc_auc_score(y_tr, naive), roc_auc_score(y_va, va_enc)))
print("out-of-fold encoding: AUC on its own training rows %.3f (honest), on validation %.3f" % (roc_auc_score(y_tr, oof), roc_auc_score(y_va, va_enc)))
```

## Two models and how well they rank

I split 60/20/20 (18,000 train, 6,000 validation, 6,000 test), stratified. Everything chosen (models, calibrators, cutoffs) is chosen on train and validation, and the test set is used once to report. The baseline is a logistic regression on engineered features: log limit, months late, the three `pay_1` codes, utilisation (bill over limit), repayment ratio, and education and marital flags. The challenger is gradient boosting (`HistGradientBoostingClassifier`) on the raw columns. Neither sees sex or `id`.

Five-fold cross-validation on the training data gives an AUC of 0.764 for the logistic model and 0.780 for boosting. On validation it is 0.766 and 0.778. On the test set, AUC is 0.771 (95% bootstrap interval 0.755 to 0.786) and 0.785 (0.769 to 0.796). Boosting is better by about 0.014, in the same direction in all three samples, and it is not a large gain.

**Two KS.** Credit people report the KS statistic: the largest gap between the cumulative share of defaulters and of good clients going down the score. It is exactly the two-sample KS statistic of the chapters on goodness of fit, applied to the scores of the two groups, and my function agrees with `ks_2samp` to three decimals: 0.419 for logistic, 0.449 for boosting. In credit, 0.3 to 0.5 is read as "good". The p-value of the same test is $10^{-163}$ and $10^{-188}$, and it is useless: with 1,327 defaulters and 4,673 others it rejects anything. With the labels shuffled 1,000 times, KS has a mean of 0.027 and a largest value of 0.066. Report KS as an effect size with an interval, never as a test. Also note that the test assumes independent scores, and scores from a model fitted on the same data are not.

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

## Do the probabilities mean what they say?

Ranking is not calibration. A lender prices and provisions with the probabilities, so they must be true: among clients scored 30%, about 30% should default. This is the goodness-of-fit question of this chapter. The tools are the reliability curve, the Hosmer-Lemeshow (HL) test and the Brier score.

HL sorts clients by predicted risk, makes $g$ equal groups, and compares observed and expected defaults with $\sum (O-E)^2/(n\bar p(1-\bar p))$. The null distribution is $\chi^2$ with $g$ degrees of freedom on data the model has not seen, and $g-2$ on the data it was fitted to. I check by simulation, drawing outcomes from the boosting model's own test probabilities 4,000 times. The mean statistic is 9.96, and the test at 5% rejects 4.7% of the time with 10 degrees of freedom, but 11.0% with 8: using the training rule on fresh data would reject a correct model one time in nine.

On the test set the results are in the table. Raw boosting is well calibrated (HL $p=0.206$, mean predicted 0.2210 against 0.2212 observed). The logistic model is rejected ($p=0.0005$) although it is close: its Brier skill is 0.207 against 0.229. With 6,000 clients, HL sees small departures. Isotonic regression fitted on the validation set made things worse (HL 26.9, $p=0.003$): it is a step function with many parameters, and 6,000 clients are not enough. Platt scaling (a logistic regression on the logit of the score, 2 parameters) keeps HL at $p=0.230$. I use Platt-scaled boosting as the PD from here on. To see what a bad calibration looks like, the "balanced" class weights, a common fix for imbalance, leave AUC almost unchanged (0.772) but the mean predicted probability becomes 0.435 and HL is 1,448: every probability is nonsense, and the Brier skill is negative (-0.061). Choose weights for ranking if you like, but never read the output as a probability. Finally HL depends on the grouping: for the boosting model with 5, 10, 20 and 50 groups the p-values are 0.358, 0.206, 0.397 and 0.275. Pick $g$ before you look.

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

## From probability to money

Lenders think in expected loss, $\mathrm{EL}=\mathrm{PD}\times\mathrm{LGD}\times\mathrm{EAD}$: probability of default, loss given default (the share of the exposure not recovered) and exposure at default. The file has PD only. LGD and the revenue are not in the data, so I declare them in the table above, together with a credit-conversion factor for the unused limit. They are invented, and the next two figures show what happens when you move them.

For a check in money, I sum the expected loss by decile of PD on the test set. The expected total is 50,159 NT\$ thousand and the realised one 48,796, a ratio of 1.03 on an exposure of 587,736. The top decile (mean PD 0.707) predicts 14,824 and realises 14,903. Calibration in probability turned into calibration in money.

**The cutoff.** Approving a client who pays earns the yield on their average balance, and approving one who defaults loses LGD times the exposure. I scan cutoffs on the validation set and take the profit-maximising one: approve if PD $<0.125$, which approves 40.6% of validation clients. On the test set, in NT\$ thousand per 1000 clients: approving everyone loses 3,926, the cutoff earns 724 (39.1% approved, default rate among approved 7.6%), and a client-by-client rule (approve if expected profit is positive, which uses each client's own exposure) earns 1,208. An oracle that knew the outcomes would earn 4,207, an upper bound. The cutoff that would have been best on the test set is 0.130, earning 749: choosing on validation cost little here.

**Sensitivity.** The grid has the cutoff chosen on validation for each pair of LGD and yield, and the test profit it earns. Cutoffs run from 0.04 to 0.29. At a 4% yield nothing pays (profit near 0, approve almost nobody). At LGD 85% and yield 12% the best cutoff still loses 131: the right decision is to approve nobody. The cell with LGD 45% and yield 8% loses 9 on test although validation chose the cutoff, which is the noise of a decision based on 6,000 clients. The decision "approve about two clients in five" is robust only within a band of the two assumptions. Outside it, the model is not the problem. The price is.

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

## Scorecard, fairness and drift

**Scorecard.** Regulators and credit officers like additive points. I bin six characteristics (last month's status, months late, utilisation, repayment ratio, limit, age; no sex, marital status or education), fit a logistic regression on the bins and convert coefficients to points, scaled so that 600 points mean 50 good clients per bad one and 20 points double the odds. It has 23 bins and a test AUC of 0.777, against 0.785 for boosting and 0.771 for the logistic model: the simplest model gives up 0.008. Scores run from 440 to 581. The table holds one surprise, from the data: "revolving" earns 18 points and "paid or unused" 0. Reason codes list, for a declined client, the characteristics where they lose the most points against the best bin. They are not causal and can sound odd: the second client is told that low utilisation counts against them, because in this file it goes with clients who have paid in full or hardly use the card. A real scorecard constrains such bins to be monotone, or merges them.

**Fairness by sex.** The models never saw sex, but that proves nothing, so I measure outcomes on the test set. Women default less (21.5% against 23.1%) and their mean PD is lower (0.220 against 0.232). The approval rates are the same, 39.1% and 39.0%, and the difference of 0.001 has a bootstrap interval of -0.022 to 0.027. Defaulters declined: 86.3% and 87.2%. Good clients declined: 53.9% and 53.2%. AUC is 0.784 and 0.785, and the model is calibrated within each group (HL $p=0.558$ and 0.458; ratio of observed to predicted differs by -0.017, interval -0.099 to 0.064). Letting boosting use sex changes the test AUC from 0.7847 to 0.7844: nothing to gain. What this shows is limited. It shows no large gap in approval, error rates or calibration on this file. It does not show that the data are free of proxies, that past lending was fair (we only see clients who were accepted), or that the rule meets a legal standard, which differs by country. Where base rates differ, equal approval, equal error rates and calibration cannot in general all hold together. Here the base rates are close, which is why all three nearly do.

**Drift.** The population stability index compares the distribution of the score now with the one at training, with bin edges from the reference quantiles: PSI $=\sum (a_i-e_i)\ln(a_i/e_i)$. The usual reading is below 0.1 stable, 0.1 to 0.25 watch, above 0.25 act. First the noise floor: resampling the test scores against train gives a mean of 0.0028 and a 95th percentile of 0.0048 (theory for ten bins: 0.0020), so anything under 0.01 is nothing. Train against test is 0.0013. A shifted population shows differently: clients under 30 give 0.028 (1,885 clients), and clients with a limit of NT\$ 50,000 or less give 0.432 (1,482 clients), the alarm level. A new customer mix would be noticed. PSI does not say whether the score is still right, only that its inputs changed, so monitor calibration once outcomes arrive.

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

## Exercises

**11.1 The credit KS.** Write `ks_stat(score, y)`: the largest gap between the cumulative share of defaulters (`y == 1`) and of good clients when clients are sorted from the highest score (riskiest) down.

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

**11.2 Hosmer-Lemeshow.** Write `hl_test(p, y, g=10)` returning `(statistic, p_value)`: sort by predicted probability, split into `g` groups with `np.array_split`, sum $(O-E)^2/(n\bar{p}(1-\bar{p}))$ over groups, and use $\chi^2$ with `g` degrees of freedom (fresh data).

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

**11.3 Population stability index.** Write `psi_value(expected, actual, bins=10)`: edges are the quantiles of `expected` (outer edges at $\pm\infty$), shares are clipped below at 1e-4, and PSI $=\sum (a_i - e_i)\ln(a_i/e_i)$.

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

**11.4 The profit-optimal cutoff.** Write `best_cutoff(pd_, y, ead, rev, lgd, grid)`: approve a client if `pd_ < c`; realised profit is revenue `rev` for approved clients who pay and minus `lgd * ead` for approved clients who default. Return the `c` in `grid` with the highest profit (the first one if tied).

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

**11.5 Points to double the odds.** Write `scorecard_points(pd_, base_score=600, base_odds=50, pdo=20)`: the score of a client with default probability `pd_`, where `base_odds` good clients per bad client is worth `base_score` points and every `pdo` points double the odds.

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


## What a company would ask

**"Can you give us the probability of default for each client?"** A good answer delivers calibrated probabilities with the reliability curve and an HL test on held-out data, not only an AUC, and says that the portfolio default rate in the file may not be the bank's.

**"What cutoff should we use?"** A good answer gives the cutoff with the assumptions table (LGD, yield, exposure), a sensitivity grid showing where the decision flips, and the profit on untouched data against the alternatives (approve all, approve none).

**"Is the model fair?"** A good answer states which definition was measured (approval, error rates, calibration by group), gives intervals, says what the check cannot show, and names what is excluded from the inputs and why.

## Interview

**Your model has AUC 0.78. What else do you need before it goes live?**

::: details Answer
Calibration (the probabilities are used for pricing and provisions), a cutoff or policy tied to money with its assumptions, a validation on data from a later period (impossible here, and a reason for caution), fairness and stability checks, and a monitoring plan. AUC says only how well clients are ordered.
:::

**What is the difference between the KS used in credit and the KS test?**

::: details Answer
The statistic is the same: the maximum gap between the cumulative distributions of scores of defaulters and non-defaulters. Credit practice reads it as an effect size (0.3 to 0.5 is good). The test turns it into a p-value, which with thousands of clients is always tiny and says nothing about usefulness. Here it was 0.449 with a p-value of $10^{-188}$ and a shuffled-label maximum of 0.066.
:::

**Why can a model with a better AUC be a worse model?**

::: details Answer
AUC only uses the order. Balanced class weights left AUC at 0.772 but pushed the mean predicted probability to 0.435 against 0.221 observed, so any provision, price or expected loss computed from it is wrong. Also a model can rank well and be miscalibrated in one region, such as the high-risk tail, where the money is.
:::

## Take it further

**Extension.** The loss is not the same for every client. Replace the constant LGD by a model of the loss given default if you can find data, or draw LGD from a distribution (for example a beta with mean 0.45) and show how the profit interval widens. Then compare the per-client rule with the single cutoff over the sensitivity grid.

**References.**
- I-Cheng Yeh and Che-hui Lien, "The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients", *Expert Systems with Applications* 36 (2009). The source of the data.
- Naeem Siddiqi, *Credit Risk Scorecards* (Wiley, 2006). Binning, points and reason codes.
- Glenn Brier, "Verification of forecasts expressed in terms of probability", *Monthly Weather Review* 78 (1950).

### Your project

This chapter is project 1. Publish it as a public repository that a recruiter can read in five minutes.

1. **Question and decision.** One sentence: who keeps a credit line, and what profit does the rule earn on untouched data, under which assumptions.
2. **Structure.** `README.md`, `data/` (the file is licensed for sharing; or a script that downloads it), `notebooks/` or `src/` with functions, `tests/` with at least one test, `requirements` or `pyproject.toml`.
3. **README.** The result in the first three lines (AUC with interval, calibration, profit per 1000 clients on test), the assumptions table, the sensitivity grid, the figures, and a section called "What this does not show" (no dates, behavioural clients, invented LGD and yield, fairness limits).
4. **Rules.** Fix random seeds. Choose models, calibrators and cutoffs on validation and report the test set once. Never use `id` or sex as features. Say how you would monitor it.
5. **Extend it** with your own choice: monotone constraints for the scorecard, a different loss model, or a bootstrap interval on the profit. Write what you tried and what did not work.
