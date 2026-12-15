---
id: "07"
title: "Signal or background: the MAGIC telescope"
part: lab
weeks: "6"
hours: 18
data: [magic]
summary: Build a signal/background classifier from scratch and with scikit-learn, choose a threshold by physics and by cost, avoid leakage, and check that the predicted probabilities can be believed.
---

## The problem

A telescope on La Palma sees flashes of Cherenkov light from showers in the atmosphere. A few come from gamma rays, which point back at their source and are what astronomers want. Most come from cosmic-ray hadrons, which arrive from everywhere and make wider, messier images. Each flash is summarised by ten numbers describing the shape of its image. The collaboration must decide which events to keep for the source analysis. Keep too many hadrons and the source drowns. Cut too hard and you throw away the gammas you built the telescope for.

You will build a classifier, choose its threshold in two different ways, and check two things beyond the AUC: that the validation did not cheat, and that the probabilities the model outputs can be believed.

## The data

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
d = load("magic")
print(d.shape, "| gamma share: %.4f" % d.is_gamma.mean(), "| missing:", int(d.isna().sum().sum()))
print(d.groupby("is_gamma").median().T.round(2).rename(columns={0: "hadron", 1: "gamma"}).to_string())
dup = d[d.duplicated(keep=False)]
print("rows that are exact copies of another row: %d (%d distinct); their gamma share: %.2f" % (len(dup), len(dup.drop_duplicates()), dup.is_gamma.mean()))
```

The file is a Monte Carlo simulation of the telescope, from the UCI repository. Each row is one simulated event: ten image features (Hillas parameters, such as length and width of the ellipse, `f_alpha`, the angle between the image axis and the direction to the source, and `f_dist`, the distance from the image centre to the source) and the true class. There are 19,020 rows, 64.8% gamma, no missing values.

Two things to note. First, the medians already show where the signal is: `f_alpha` is 9.7 degrees for gammas and 43.4 for hadrons, while `f_width` is nearly the same (17.1 and 17.4). Second, the file contains 230 rows that are exact copies of another row (115 distinct rows), and every one of them is a hadron. The data are simulated, so I do not know why; I treat it as a warning. Also, 65% gammas is how the file was built. It is not the ratio in the sky, where hadrons dominate by a large factor, and that will matter for the threshold.

## Logistic regression by gradient descent

```python
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, log_loss

y = d.is_gamma.to_numpy(); X = d.drop(columns="is_gamma")
X_dev, X_te, y_dev, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)       # test set: touched once, at the end
X_tr, X_va, y_tr, y_va = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=0)
print("train %d, validation %d, test %d" % (len(y_tr), len(y_va), len(y_te)))

def sigmoid(z): return 1 / (1 + np.exp(-z))

def gd_logistic(A, y, lr=1.0, steps=5000):
    """Minimise the mean log-loss by full-batch gradient descent. A has no intercept column; returns (intercept, weights, loss history)."""
    A1 = np.column_stack([np.ones(len(A)), A]); w = np.zeros(A1.shape[1]); hist = []
    for _ in range(steps):
        p = sigmoid(A1 @ w)
        w -= lr * A1.T @ (p - y) / len(y)
        hist.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return w[0], w[1:], np.array(hist)

sc = StandardScaler().fit(X_tr)                          # scaling learned on the training rows only
b0, w, hist = gd_logistic(sc.transform(X_tr), y_tr)
sk = LogisticRegression(alpha=0, max_iter=5000, tol=1e-10).fit(sc.transform(X_tr), y_tr)
print("loss after 100, 1000, 5000 steps: %.4f, %.4f, %.4f" % (hist[99], hist[999], hist[-1]))
print("largest coefficient difference from scikit-learn: %.1e" % max(abs(b0 - sk.intercept_[0]), np.abs(w - sk.coef_[0]).max()))
p_lr = sigmoid(b0 + sc.transform(X_va) @ w)
print("validation AUC %.4f, log-loss %.4f" % (roc_auc_score(y_va, p_lr), log_loss(y_va, p_lr)))
print(pd.Series(w, X.columns).round(2).sort_values().to_string())
```

Logistic regression models $P(\text{gamma}\mid x) = \sigma(b + w\cdot x)$ and minimises the mean log-loss $-\overline{y\ln p + (1-y)\ln(1-p)}$. Its gradient is $X^T(p-y)/n$, and the loss is convex, so plain gradient descent on standardised features finds the global minimum. The loss falls from 0.4580 after 100 steps to 0.4576 after 1000 and does not move after that. Against scikit-learn with no penalty (and a tight tolerance) the largest coefficient difference is 1.2e-7. With scikit-learn's default tolerance it was 3.4e-3: the library had stopped early, not my loop.

The validation AUC is 0.8332 and the log-loss 0.4627. The signs make physical sense: longer images (`f_length`, coefficient -1.23) and larger `f_alpha` (-1.18) mean hadron. Do not read the small coefficients as unimportant: `f_conc` (+0.13) and `f_conc1` (-0.69) correlate at 0.98, so the pair is shared in an arbitrary way.

## Four models and an honest comparison

The test set (3804 events) stays untouched until the end. The remaining rows are split into training and validation, and I also run 5-fold cross-validation on all non-test rows to see how much the AUC moves with the split.

```python
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline

models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    "tree (depth 6)": DecisionTreeClassifier(max_depth=6, random_state=0),
    "random forest": RandomForestClassifier(200, n_jobs=-1, random_state=0),
    "hist. gradient boosting": HistGradientBoostingClassifier(random_state=0),
}
cv = StratifiedKFold(5, shuffle=True, random_state=1)
rows = []
for name, mdl in models.items():
    s = cross_val_score(mdl, X_dev, y_dev, cv=cv, scoring="roc_auc")
    mdl.fit(X_tr, y_tr)
    rows.append(dict(model=name, cv_auc=s.mean().round(4), cv_sd=s.std().round(4), val_auc=round(roc_auc_score(y_va, mdl.predict_proba(X_va)[:, 1]), 4)))
print(pd.DataFrame(rows).to_string(index=False))
```

The cross-validated AUC is 0.8381 +- 0.0096 for logistic regression, 0.8770 +- 0.0044 for a depth-6 tree, 0.9353 +- 0.0035 for a random forest and 0.9336 +- 0.0038 for histogram gradient boosting. The validation AUCs (0.8332, 0.8767, 0.9286, 0.9277) are within about 2 spreads of the cross-validated ones. Forest and boosting are indistinguishable at this sample size; the gap to logistic regression is far larger than the spread. Nonlinear boundaries matter here: the features interact (width and length together describe the shape).

## ROC, precision and a threshold you can defend

AUC averages over all thresholds. The physics question is at one end of the curve. What gamma efficiency do you keep when only a small fraction of hadrons pass?

```python
from scipy import stats
P_va = {k: m.predict_proba(X_va)[:, 1] for k, m in models.items()}
P_te = {k: m.predict_proba(X_te)[:, 1] for k, m in models.items()}
hgb = "hist. gradient boosting"

def eff_at_acceptance(y, s, acc):
    """Gamma efficiency when the cut lets through a fraction acc of hadrons."""
    thr = np.quantile(s[y == 0], 1 - acc)
    return (s[y == 1] > thr).mean(), thr

short = {"logistic": "logistic", "random forest": "forest", hgb: "boosting"}       # the tree has too few distinct scores to set a 5% cut
print("distinct scores of the depth-6 tree on validation: %d" % len(np.unique(P_va["tree (depth 6)"])))
for acc in (0.20, 0.05, 0.02, 0.01):
    print("hadron acceptance %3.0f%%: gamma efficiency " % (100 * acc) + ", ".join("%s %.2f" % (short[k], eff_at_acceptance(y_va, P_va[k], acc)[0]) for k in short))
```

```python hide
fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.7))
for (k, v), col in zip(P_va.items(), (C.blue, C.orange, C.aqua, C.magenta)):
    f, t, _ = roc_curve(y_va, v); a.plot(f, t, color=col, label=k)
a.set_xscale("log"); a.set_xlim(1e-3, 1); a.set_xlabel("hadron acceptance (false positive rate)"); a.set_ylabel("gamma efficiency (true positive rate)")
a.set_title("Boosting and forests win", fontsize=11); a.legend(fontsize=8, loc="upper left")
s = P_va[hgb]; order = np.argsort(-s); tp = np.cumsum(y_va[order]); k = np.arange(1, len(s) + 1)
rec = tp / y_va.sum(); fpr_ = (k - tp) / (1 - y_va).sum()
for prior, col in ((y_va.mean(), C.blue), (0.01, C.orange), (0.001, C.red)):
    prec = rec * prior / (rec * prior + fpr_ * (1 - prior))
    b.plot(rec, prec, color=col, label="gamma share %.3g" % prior)
b.set_xlabel("gamma efficiency (recall)"); b.set_ylabel("precision of the selected sample"); b.set_ylim(0, 1.02)
b.set_title("Same classifier, different sky", fontsize=11); b.legend(fontsize=8, loc="center right")
plt.show()
```

At 2% hadron acceptance on validation the logistic model keeps 11% of gammas, the forest 44% and boosting 40%. At 1% they keep 3%, 35% and 30%. The AUC gap understates the gap at the operating point. The depth-6 tree has only 46 distinct scores on validation, so it cannot set a 5% cut and I left it out of the table.

The right panel shows the effect of the class ratio. The precision of the selected sample depends on how many hadrons there are, not only on the classifier. Now fix the rule on validation and measure on test.

```python
# Physics rule: fix the hadron acceptance on the validation set, then measure on the test set
eff_va, thr = eff_at_acceptance(y_va, P_va[hgb], 0.02)
sc_te = P_te[hgb]
n_h, n_g = (y_te == 0).sum(), (y_te == 1).sum()
acc_te = (sc_te[y_te == 0] > thr).sum(); eff_te = (sc_te[y_te == 1] > thr).sum()
ci = lambda k, n: stats.binomtest(int(k), int(n)).proportion_ci(method="wilson")
print("threshold %.3f chosen for 2%% hadron acceptance on validation" % thr)
print("test: hadron acceptance %.3f (95%% CI %.3f-%.3f), gamma efficiency %.3f (%.3f-%.3f)" % (
    acc_te / n_h, *ci(acc_te, n_h), eff_te / n_g, *ci(eff_te, n_g)))
tpr, fpr = eff_te / n_g, acc_te / n_h
for prior in (y_te.mean(), 0.01, 0.001):
    print("gamma share %.4f: precision of the selected events %.3f" % (prior, tpr * prior / (tpr * prior + fpr * (1 - prior))))

# Cost rule: a missed gamma costs 1, an accepted hadron costs 5 (assumed units)
c_fn, c_fp = 1.0, 5.0
grid = np.linspace(0.01, 0.99, 197)
cost = lambda y, s, t: (c_fn * ((s <= t) & (y == 1)).sum() + c_fp * ((s > t) & (y == 0)).sum()) / len(y)
cv_cost = np.array([cost(y_va, P_va[hgb], t) for t in grid]); t_best = grid[cv_cost.argmin()]
print("cost-optimal threshold on validation %.3f; theory for calibrated probabilities c_fp/(c_fp+c_fn) = %.3f" % (t_best, c_fp / (c_fp + c_fn)))
print("test cost per event: at 0.5 %.4f, at the validation optimum %.4f, at 5/6 %.4f" % tuple(cost(y_te, sc_te, t) for t in (0.5, t_best, 5 / 6)))
```

The cut set on validation for 2% hadron acceptance (threshold 0.948) gives 2.5% on the test set (95% CI 0.018 to 0.034) and a gamma efficiency of 0.398 (0.379 to 0.418). The target is inside the interval, so the validation estimate was fine, but a threshold chosen on 3800 events carries that uncertainty into the acceptance, and you should report the interval.

The precision of the selected sample is 0.967 in the file, where gammas are 64.8% of events. If gammas are 1% of events it is 0.140, and at 0.1% it is 0.016, with the same classifier and the same cut. The gamma share of 1% and 0.1% are illustrations, not measured sky ratios. This is the point of the note below.

::: note The class ratio is part of the answer
Precision, the cost-optimal threshold and the probabilities all depend on the prior. In the file, a score of 0.5 is a coin toss between classes that are 65:35. In the sky, a score of 0.5 from a model trained on this file means something much more hadron-like. To move to another prior, multiply the odds by the ratio of the new to the old prior odds. ROC and AUC do not change; precision does.
:::

For the cost rule, a missed gamma costs 1 and an accepted hadron 5, in arbitrary units I assumed. With calibrated probabilities the cost-minimising threshold is $c_{fp}/(c_{fp}+c_{fn}) = 5/6 = 0.833$. On validation the best threshold is 0.805. On test, the cost per event is 0.4876 at the default threshold 0.5, 0.3320 at 0.805 and 0.3249 at 5/6. The theoretical threshold did as well as the tuned one; the default threshold of 0.5 cost 50% more. This only works because the probabilities are about right, which we test below.

## Leakage: when the cross-validation lies

Leakage is information from the validation rows reaching the model before validation. Here is the cleanest case. Take 400 rows with their real labels and 2000 columns of pure noise, so the true AUC is 0.5. Pick the 20 columns that best correlate with the label, then cross-validate a logistic regression on those 20.

```python
rng = np.random.default_rng(7)
idx = rng.choice(len(y), 400, replace=False)
Xn, yn = rng.normal(size=(400, 2000)), y[idx]
from sklearn.feature_selection import SelectKBest, f_classif
sel = SelectKBest(f_classif, k=20)
cv5 = StratifiedKFold(5, shuffle=True, random_state=2)
leaky = cross_val_score(LogisticRegression(max_iter=500), sel.fit_transform(Xn, yn), yn, cv=cv5, scoring="roc_auc")     # selection saw every label
clean = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=500)), Xn, yn, cv=cv5, scoring="roc_auc")
print("selection outside the folds: AUC %.3f; selection inside each fold: AUC %.3f (truth: 0.5)" % (leaky.mean(), clean.mean()))
```

The leaked estimate is 0.769 and the honest one 0.510, for data in which no feature carries information. The same rule applies to scalers, imputers and any threshold you tune. A second, smaller leak is in the file itself: the 230 duplicated rows (115 distinct). A random split puts one copy in training and one in test.

```python
dd = d.copy(); dd["row"] = np.arange(len(dd)); dd["dup"] = dd.drop(columns=["row", "is_gamma"]).duplicated(keep=False)
print("duplicated rows: %d of %d; in the test set %d, of which %d have a twin in training" % (
    dd.dup.sum(), len(dd), dd.loc[X_te.index, "dup"].sum(),
    dd.loc[X_te.index].merge(dd.loc[X_tr.index].drop(columns=["row"]), on=list(X.columns)).shape[0]))
```

Of the 40 duplicated rows in the test set, 27 match a training row exactly. That is small, and they are all hadrons, so it inflates the score slightly. Remove duplicates before splitting.

## Which features matter

Permutation importance shuffles one column of the validation set and measures how much the AUC drops. It needs no refit, and it is computed on data the model did not train on.

```python
from sklearn.inspection import permutation_importance
pi = permutation_importance(models[hgb], X_va, y_va, scoring="roc_auc", n_repeats=8, random_state=0)
imp = pd.DataFrame({"drop_in_AUC": pi.importances_mean.round(4), "sd": pi.importances_std.round(4)}, X.columns).sort_values("drop_in_AUC", ascending=False)
print(imp.head(6).to_string())
print("correlation f_conc vs f_conc1: %.2f; f_length vs f_width: %.2f" % (X.f_conc.corr(X.f_conc1), X.f_length.corr(X.f_width)))
```

`f_alpha` dominates: shuffling it drops the validation AUC by 0.1852 (sd 0.0046 over 8 shuffles). `f_width` and `f_size` follow (0.0885 and 0.0881), then `f_length` (0.0475), `f_conc` (0.0409) and `f_dist` (0.0173). Permutation importance has a known weakness: for correlated features, shuffling one leaves the other to carry the signal, so importance is shared or understated. `f_conc` and `f_conc1` correlate at 0.98 and `f_length` and `f_width` at 0.77. Importance says which columns the model uses, not which ones cause the class.

## Can you believe the probabilities?

A score that ranks well is not a probability. The reliability curve bins the test events by predicted probability and compares each bin's mean prediction with the observed gamma share. The Hosmer-Lemeshow statistic turns that into a number: with $g$ bins of predicted mean $\bar p_j$ and observed count $O_j$ out of $n_j$,

$$H = \sum_{j=1}^{g} \frac{(O_j - n_j \bar p_j)^2}{n_j \bar p_j (1-\bar p_j)}.$$

On data the model has not seen, $H$ is about $\chi^2$ with $g$ degrees of freedom. On the training data, where parameters were fitted, the literature uses $g-2$. Check the claim by simulation: draw labels from the model's own probabilities, so it is calibrated by construction.

```python
def hosmer_lemeshow(y, p, g=10):
    order = np.argsort(p); H = 0.0
    for ix in np.array_split(order, g):
        n_j, pbar, o = len(ix), p[ix].mean(), y[ix].sum()
        H += (o - n_j * pbar) ** 2 / (n_j * pbar * (1 - pbar))
    return H, stats.chi2.sf(H, g)

rng = np.random.default_rng(77)
p_ref = P_te["logistic"]
sim = np.array([hosmer_lemeshow(rng.binomial(1, p_ref), p_ref)[0] for _ in range(2000)])
print("simulated H under perfect calibration: mean %.2f (chi2 with 10 dof: 10), 95th percentile %.1f (chi2: %.1f)" % (sim.mean(), np.quantile(sim, .95), stats.chi2.ppf(.95, 10)))
print("share of simulated p-values below 0.05: %.3f" % (stats.chi2.sf(sim, 10) < 0.05).mean())
for k, v in P_te.items():
    H, pv = hosmer_lemeshow(y_te, v); print("%-24s H = %7.1f, p = %.2g, Brier %.4f, log-loss %.4f" % (k, H, pv, np.mean((v - y_te) ** 2), log_loss(y_te, np.clip(v, 1e-6, 1 - 1e-6))))
```

Under perfect calibration the simulated $H$ has a mean of 9.94 and a 95th percentile of 18.2, against 10 and 18.3 for $\chi^2_{10}$, and 4.8% of simulated p-values fall below 0.05. So on fresh data the right reference is $\chi^2_g$.

On the test set, the logistic model has $H$ = 14.8 (p = 0.14), the random forest 31.6 (p = 0.00046) and boosting 21.0 (p = 0.021). The tree is badly calibrated, $H$ = 80.0. The Brier scores (0.1452, 0.1269, 0.0950, 0.0939 for logistic, tree, forest and boosting) and log-losses (0.4519, 0.4415, 0.3120, 0.3083) rank the models like the AUC does.

Notice the contradiction: logistic regression passes the test and is the worst classifier, while boosting has the best log-loss and is rejected at the 5% level. Calibration and discrimination are different properties. The plot shows why the p-values must be read with the size of the deviation: the forest curve sits below the diagonal in the lowest bins, so it overstates the gamma probability for the events it is least sure of, by a few percentage points.

```python hide
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.plot([0, 1], [0, 1], color=C.muted, ls="--", lw=1, label="perfect")
for (k, v), col in zip(P_te.items(), (C.blue, C.orange, C.aqua, C.magenta)):
    if k.startswith("tree"): continue
    gs = np.array_split(np.argsort(v), 10)
    ax.plot([v[i].mean() for i in gs], [y_te[i].mean() for i in gs], "o-", ms=4, color=col, label=k)
ax.set_xlabel("mean predicted gamma probability (test, 10 equal-count bins)"); ax.set_ylabel("observed gamma share")
ax.set_title("All models are close to calibrated, none is perfect", fontsize=11); ax.legend(fontsize=8)
plt.show()
```

## Exercises

```python exercise=7.1
def fit_logistic_gd(A, y, lr=1.0, steps=4000):
    """Logistic regression by full-batch gradient descent on the mean log-loss.
    A: (n, k) standardised features, y: 0/1. Return (intercept, weights)."""
    raise NotImplementedError
```

```python check=7.1
import numpy as np
rng = np.random.default_rng(3)
A = rng.normal(size=(2000, 3)); true_w = np.array([1.5, -2.0, 0.0]); b_true = 0.5
y = (rng.random(2000) < 1 / (1 + np.exp(-(b_true + A @ true_w)))).astype(float)
b, w = fit_logistic_gd(A, y)
w = np.asarray(w)
p = 1 / (1 + np.exp(-(b + A @ w)))
grad = np.r_[np.mean(p - y), A.T @ (p - y) / len(y)]
assert np.abs(grad).max() < 1e-4, "at the minimum the gradient of the mean log-loss is zero; yours is %.1e" % np.abs(grad).max()
assert np.allclose(w, true_w, atol=0.35) and abs(b - b_true) < 0.3, "coefficients should be near the generating ones"
print("7.1 correct")
```

```python solution=7.1
def fit_logistic_gd(A, y, lr=1.0, steps=4000):
    A1 = np.column_stack([np.ones(len(A)), A]); w = np.zeros(A1.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(A1 @ w)))
        w -= lr * A1.T @ (p - y) / len(y)
    return w[0], w[1:]
```

Efficiency at a fixed hadron acceptance. Use the quantile of the hadron scores as the cut and count the gammas strictly above it.

```python exercise=7.2
def efficiency_at_acceptance(y, score, acceptance):
    """Fraction of class-1 events above the cut that lets a fraction `acceptance` of class-0 events through."""
    raise NotImplementedError
```

```python check=7.2
import numpy as np
from scipy import stats
rng = np.random.default_rng(4)
y = np.r_[np.zeros(40000), np.ones(40000)]; s = np.r_[rng.normal(0, 1, 40000), rng.normal(2, 1, 40000)]
for acc in (0.2, 0.05, 0.01):
    expect = stats.norm.sf(stats.norm.isf(acc) - 2)
    assert abs(efficiency_at_acceptance(y, s, acc) - expect) < 0.015, "acceptance %.2f: expected about %.3f" % (acc, expect)
assert efficiency_at_acceptance(y, s, 0.5) > efficiency_at_acceptance(y, s, 0.05)
print("7.2 correct")
```

```python solution=7.2
def efficiency_at_acceptance(y, score, acceptance):
    y = np.asarray(y); score = np.asarray(score)
    thr = np.quantile(score[y == 0], 1 - acceptance)
    return float((score[y == 1] > thr).mean())
```

The Hosmer-Lemeshow statistic. Sort by predicted probability, split into `g` groups of (nearly) equal size with `np.array_split`, and return $H$ and its p-value from $\chi^2$ with `g` degrees of freedom (fresh data).

```python exercise=7.3
def hosmer_lemeshow(y, p, g=10):
    """Return (H, p_value) with g equal-count groups and g degrees of freedom."""
    raise NotImplementedError
```

```python check=7.3
import numpy as np
from scipy import stats
p = np.r_[np.full(10, 0.2), np.full(10, 0.8)]; y = np.r_[np.ones(4), np.zeros(6), np.ones(6), np.zeros(4)]
H, pv = hosmer_lemeshow(y, p, g=2)
ref = (4 - 2) ** 2 / (10 * .2 * .8) + (6 - 8) ** 2 / (10 * .8 * .2)
assert abs(H - ref) < 1e-9, "expected H = %.4f, got %.4f" % (ref, H)
assert abs(pv - stats.chi2.sf(ref, 2)) < 1e-9, "p-value uses g degrees of freedom"
rng = np.random.default_rng(5)
q = rng.random(20000)
assert hosmer_lemeshow(rng.binomial(1, q), q)[1] > 1e-3, "calibrated probabilities should not be rejected"
assert hosmer_lemeshow(rng.binomial(1, q), q ** 2)[1] < 1e-6, "squared probabilities are badly miscalibrated"
print("7.3 correct")
```

```python solution=7.3
def hosmer_lemeshow(y, p, g=10):
    y = np.asarray(y, float); p = np.asarray(p, float); H = 0.0
    for ix in np.array_split(np.argsort(p, kind="stable"), g):
        n_j, pbar = len(ix), p[ix].mean()
        H += (y[ix].sum() - n_j * pbar) ** 2 / (n_j * pbar * (1 - pbar))
    return H, stats.chi2.sf(H, g)
```

Moving a probability to another class prior: multiply the odds by (new prior odds) / (old prior odds).

```python exercise=7.4
def shift_prior(p, prior_old, prior_new):
    """Probabilities that a model trained with gamma share prior_old should output if the gamma share were prior_new."""
    raise NotImplementedError
```

```python check=7.4
import numpy as np
assert abs(shift_prior(0.5, 0.5, 0.01) - 0.01) < 1e-12, "a coin-toss score at equal priors becomes the new prior"
p = np.array([0.1, 0.5, 0.9])
assert np.allclose(shift_prior(p, 0.3, 0.3), p)
o = lambda x: x / (1 - x)
assert np.allclose(o(shift_prior(p, 0.65, 0.001)), o(p) * o(0.001) / o(0.65))
print("7.4 correct")
```

```python solution=7.4
def shift_prior(p, prior_old, prior_new):
    p = np.asarray(p, float)
    odds = p / (1 - p) * (prior_new / (1 - prior_new)) / (prior_old / (1 - prior_old))
    return odds / (1 + odds)
```

## What a company would ask

- **"Our model flags fraud with an AUC of 0.95. Can we deploy?"** Ask for the fraud rate in production versus in the training data, and report precision and recall at that rate and at the review capacity the team has. Give the threshold rule in cost terms with the assumptions written down.
- **"Which inputs drive the model?"** Give permutation importance on held-out data with its spread, say that correlated inputs share credit, and do not call it causal.
- **"Is the score a probability?"** Show a reliability plot on fresh data, the Hosmer-Lemeshow or Brier numbers, the size of the deviation, and a recalibration if it matters for pricing or cost.

## Interview

**Why must feature selection happen inside cross-validation?**

::: details Answer
Selecting on all labels lets the labels reach the model through the choice of columns. In the demonstration, selecting 20 of 2000 noise columns before cross-validation gave an AUC of 0.769 on data where the truth is 0.5. Inside each fold it gave 0.510. The same holds for scalers, imputers and thresholds.
:::

**The test says the model is not calibrated (p = 0.02) but the reliability curve looks fine. What do you do?**

::: details Answer
Look at the size of the deviations and at the sample. A p-value is small when either the effect is large or the sample is big. With 3804 test events, a deviation of a few percentage points in some bins is detectable. Ask whether it changes the decision, for example the cost-optimal threshold, and report Brier or log-loss. Recalibrate on a separate set (Platt or isotonic) if it matters.
:::

**The classifier was trained on 65% gammas. In use, gammas are rare. What changes?**

::: details Answer
Discrimination (ROC, AUC) does not change. Precision falls, here from 0.967 to 0.140 at a 1% gamma share, and calibrated probabilities need the odds rescaled by the ratio of the prior odds. Thresholds set by cost must be recomputed with the new prior.
:::

## Take it further

Recalibrate the random forest with isotonic regression fitted on the validation set and rerun the Hosmer-Lemeshow test on the test set. Does the log-loss improve, and does the AUC change?

- Trevor Hastie, Robert Tibshirani, Jerome Friedman, The Elements of Statistical Learning, 2nd ed., Springer 2009 (chapter 7 on validation and chapter 15 on random forests).
- David Hosmer and Stanley Lemeshow, Applied Logistic Regression, 3rd ed., Wiley 2013.
- Bock et al., "Methods for multidimensional event classification: a case study using images from a Cherenkov gamma-ray telescope", Nucl. Instrum. Methods A 516 (2004) 511 (the origin of the data).
