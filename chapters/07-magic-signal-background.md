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

A telescope on La Palma records flashes of Cherenkov light from atmospheric showers. The astronomy team looks for gamma rays from a source. Showers from cosmic-ray hadrons are far more common and can produce similar flashes. The team must choose which events to keep for analysis. A loose cut leaves too much background. A tight cut can discard the gamma rays the team needs. You can use the image shape to decide which events are worth keeping.

By the end you can

- fit logistic regression by following its loss gradient,
- compare classifiers on rows held out from fitting,
- choose a score cut for a background limit or a cost,
- spot information that reached a model through its evaluation data,
- check whether model probabilities agree with observed class frequencies.

You will use [array shapes and indexing](01-python-for-julia-users.html), [conditional probability and likelihood](02-probability-by-simulation.html) and [reference distributions](04-goodness-of-fit-1.html).

## The data

The UCI MAGIC data come from a Monte Carlo simulation, which generates events by sampling from a model of the showers and telescope. Each row represents one simulated event. A **feature** is an input available when you make a prediction. The ten features here are Hillas parameters, summaries of an image such as its elliptical length and width. `f_alpha` is the angle between the image axis and the direction to the candidate source. `f_dist` is the distance from the image centre to that source in the camera image.

A **label** is the outcome you want to predict. The simulated truth, `is_gamma`, is 1 for gamma and 0 for hadron. Load the table and inspect its shape, which gives rows first and columns second. The mean of a zero–one column is the fraction of ones.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
d = load("magic")
print(d.shape, "| gamma share: %.4f" % d.is_gamma.mean(), "| missing:", int(d.isna().sum().sum()))
```

There are 19,020 events and no missing entries. The gamma share is 64.84%. This is how the simulated file was assembled. In observations of the sky, hadrons dominate.

Use `groupby` to split rows by label before taking medians. `.T` transposes the result so you can read across one feature at a time.

```python
print(d.groupby("is_gamma").median().T.round(2).rename(columns={0: "hadron", 1: "gamma"}).to_string())
```

| Median feature | Hadron | Gamma |
|---|---:|---:|
| `f_alpha` (degrees) | 43.38 | 9.71 |
| `f_width` (table units) | 17.38 | 17.05 |

Gamma images tend to align more closely with the source direction. The similar median widths leave open whether width helps when combined with other features.

Check for exact repeated rows before splitting the data. `duplicated(keep=False)` makes a Boolean mask that marks every copy in a repeated group. Indexing with that mask keeps the marked rows.

```python
dup = d[d.duplicated(keep=False)]
print("rows that are exact copies of another row: %d (%d distinct); their gamma share: %.2f" % (len(dup), len(dup.drop_duplicates()), dup.is_gamma.mean()))
```

There are 230 marked rows representing 115 distinct rows. All are hadrons. The origin of the repeats is unknown. We keep the original split to measure the overlap later. Because copies can appear on both sides, treat these scores as a demonstration. Before estimating performance on independent events, assign every copy of a row to the same fold.

## Logistic regression by gradient descent

### Which rows can you learn from?

A **classifier** assigns a class or a score used to choose a class. Give it three sets of rows with different jobs. The **training set** estimates model parameters. The **validation set** helps you compare rules and choose thresholds. The **test set** evaluates choices once they are fixed. A **stratified split** keeps approximately the same class shares in each set.

Separate the labels `y` from the feature table `X`. `.to_numpy()` gives a one-dimensional label array and `.drop(columns=...)` makes a table without that column. The first split holds out a fifth of all rows for testing. The second holds out a quarter of the remainder for validation. `random_state` fixes the random split.

```python
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve, log_loss

y = d.is_gamma.to_numpy(); X = d.drop(columns="is_gamma")
X_dev, X_te, y_dev, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)       # test set: touched once, at the end
X_tr, X_va, y_tr, y_va = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=0)
print("train %d, validation %d, test %d" % (len(y_tr), len(y_va), len(y_te)))
```

| Set | Events | Role |
|---|---:|---|
| Training | 11,412 | Fit |
| Validation | 3,804 | Compare and choose |
| Test | 3,804 | Evaluate fixed rules |

### How does a score become a probability?

Start by giving each feature a weight and adding an **intercept**, a constant that shifts every score. Larger scores should give larger gamma probabilities. **Logistic regression** passes that linear score through the **sigmoid**, an S-shaped function that maps a real number into the interval between zero and one.

For a hand calculation, give one feature the values $-1,0,1$ and use labels $0,0,1$. Start the intercept and weight at zero. All three scores are zero and the sigmoid gives $1/(1+1)=1/2$ for every event.

For a row with feature vector $x$, the score and predicted probability are

$$z=b+w\cdot x,\qquad p=\sigma(z)=\frac{1}{1+\exp(-z)}.$$

Here $b$ is the intercept, $w$ is the vector of feature weights and $p$ is the estimated probability of a gamma. The score is the log of the predicted gamma odds, where **odds** means $p/(1-p)$.

Define the sigmoid separately. `np.exp` applies the exponential to each element when `z` is an array. At the initial zero scores, you can predict the output without running the fit.

```python
def sigmoid(z): return 1 / (1 + np.exp(-z))
```

### How should the weights change?

A model should pay a bigger penalty when it gives the observed class a tiny probability. **Log-loss** is the mean negative natural logarithm of the probability assigned to the observed class. In the hand example, each observed class gets probability $1/2$, so the mean loss is $-\ln(1/2)=\ln 2$. A confident mistake gets a much larger penalty because the logarithm tends to minus infinity near zero.

For $n$ rows, with label $y_i$ and predicted gamma probability $p_i$ on row $i$, write

$$L=-\frac{1}{n}\sum_{i=1}^{n}[y_i\ln p_i+(1-y_i)\ln(1-p_i)].$$

The label switches on the $\ln p_i$ term for gammas and the $\ln(1-p_i)$ term for hadrons. This is the negative average log-likelihood from [Chapter 2](02-probability-by-simulation.html), with a binary outcome on each row.

**Gradient descent** subtracts the gradient of the loss times a **learning rate**, the step size multiplier. For the intercept the gradient is the mean of $p_i-y_i$. That gives $(1/2+1/2-1/2)/3=1/6$ in the example. The weight gradient is the mean of $x_i(p_i-y_i)$, which gives $(-1/2+0-1/2)/3=-1/3$. With learning rate one, the new intercept is $-1/6$ and the new weight is $1/3$.

For $k$ features, use the $n$ by $k+1$ matrix $A_1$ with a leading column of ones. Let $\theta$ contain the intercept followed by the $k$ weights. Then the gradient and update are

$$\nabla L=\frac{A_1^T(p-y)}{n},\qquad \theta_{\mathrm{new}}=\theta-\eta\nabla L.$$

The column of ones gives the intercept its own update. $\eta$ is the learning rate. `A1 @ w` in the code makes one score per row, and `A1.T @ (p - y)` makes one sum per parameter. Each step uses all rows, so this is **full-batch** gradient descent.

```python
def gd_logistic(A, y, lr=1.0, steps=5000):
    """Minimise the mean log-loss by full-batch gradient descent. A has no intercept column; returns (intercept, weights, loss history)."""
    A1 = np.column_stack([np.ones(len(A)), A]); w = np.zeros(A1.shape[1]); hist = []
    for _ in range(steps):
        p = sigmoid(A1 @ w)
        w -= lr * A1.T @ (p - y) / len(y)
        hist.append(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return w[0], w[1:], np.array(hist)
```

The function returns the intercept, the feature weights and an array of losses. Each saved loss uses the probabilities computed for that step, before the weight update. Look for a falling loss that levels off when you call the function.

### Can you reproduce the library fit?

Features with very different scales can make one learning rate awkward. **Standardisation** subtracts a column's training mean and divides by its training standard deviation. `.fit(X_tr)` stores those two values per column. `.transform(...)` applies the stored values, including to rows outside training. This keeps the validation rows from influencing the fit through preprocessing.

```python
sc = StandardScaler().fit(X_tr)                          # scaling learned on the training rows only
```

Compare the loss at early and late steps. Then compare the fitted weights with those from scikit-learn on the same standardised training data. `alpha=0` in the course’s pinned scikit-learn version removes the penalty on large weights so both fits target the same loss.

```python
b0, w, hist = gd_logistic(sc.transform(X_tr), y_tr)
sk = LogisticRegression(alpha=0, max_iter=5000, tol=1e-10).fit(sc.transform(X_tr), y_tr)
print("loss after 100, 1000, 5000 steps: %.4f, %.4f, %.4f" % (hist[99], hist[999], hist[-1]))
print("largest coefficient difference from scikit-learn: %.1e" % max(abs(b0 - sk.intercept_[0]), np.abs(w - sk.coef_[0]).max()))
```

| Step | Training log-loss |
|---:|---:|
| 100 | 0.4580 |
| 1,000 | 0.4576 |
| 5,000 | 0.4576 |

The loss levels off at the displayed precision. It is **convex**, meaning every local minimum is a global one. Convexity still requires a suitable step size for gradient descent. The largest coefficient difference from the library is $1.2\times10^{-7}$ in this run.

::: details Going deeper
The optimiser tolerance `tol` controls when the library solver stops. An earlier run with its default tolerance reported a coefficient gap of $3.4\times10^{-3}$. A tighter tolerance lets the solver take the smaller steps needed for a closer comparison.
:::

Apply the training scaler to validation and compute the probabilities. Read the loss on these new rows and scan the sorted weights for the sign of the angle coefficient. The printout also gives AUC, a measure of how well the model ranks gammas above hadrons. The next section shows how to read it.

```python
p_lr = sigmoid(b0 + sc.transform(X_va) @ w)
print("validation AUC %.4f, log-loss %.4f" % (roc_auc_score(y_va, p_lr), log_loss(y_va, p_lr)))
print(pd.Series(w, X.columns).round(2).sort_values().to_string())
```

Validation log-loss is 0.4627. The strongest negative weights are for `f_length` ($-1.23$) and `f_alpha` ($-1.18$). Holding the other features fixed, increasing either pushes the prediction towards hadron. Features that move together can share weight. We will check this before interpreting small coefficients.

**Quick check.** With all initial scores zero, what happens to the intercept if most training labels are gamma?

::: details Answer
The mean of $p_i-y_i$ is negative, since the mean label exceeds $1/2$. Subtracting that gradient raises the intercept and increases all scores on the next step.
:::

## Four models and an honest comparison

### Can you rank gammas above hadrons?

**Discrimination** is the ability to rank positives above negatives. Choose a **threshold**, or cut, and keep events with scores above it. A retained gamma is a **true positive** and a retained hadron is a **false positive**. **Recall**, also called the true positive rate or gamma efficiency, is the fraction of all gammas retained. The **false positive rate**, or hadron acceptance, is the fraction of all hadrons retained.

Take gamma scores $0.9,0.6$ and hadron scores $0.7,0.2$. At a cut of $0.5$, recall is $2/2$ and hadron acceptance is $1/2$. Move the cut above $0.7$ and below $0.9$. You now keep one gamma and no hadrons. The **ROC curve** plots recall vertically against the false positive rate horizontally across cuts.

The **ROC AUC**, area under that curve, equals the fraction of gamma–hadron score pairs in which the gamma ranks higher, counting a tie as half. In the example the gamma wins three of the four comparisons, so AUC is $3/4$. It measures ranking across cuts and leaves you to choose the cut for your decision.

### Can a model learn a rule that bends?

Logistic regression with these inputs has a straight boundary at a fixed score. A **decision tree** uses successive feature cuts to split the rows into regions. Its depth limits the number of splits along a path. A **random forest** averages predictions from trees trained with random variation in the rows and candidate features. **Gradient boosting** adds small models in sequence to reduce the current loss. The histogram version groups feature values into bins to find splits efficiently.

One validation split can be lucky. **Cross-validation** divides the development data into subsets called folds. Fit on all but one fold, score the held-out fold, then rotate until each fold has been held out. Here the folds are stratified, and the development data are all rows outside the test set. A **pipeline** puts ordered transformations and the model together so that each fold learns its own scaler from its training rows.

Define the four models. The logistic model here uses the library's default penalty and provides a reference for the tree models.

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
```

Use the same five folds for all models. The loop cross-validates a model, then fits it on `X_tr` for the fixed validation comparison. `predict_proba` returns one row per event, with a hadron and a gamma probability. `[:, 1]` takes all rows from the second column, which is class 1.

```python
cv = StratifiedKFold(5, shuffle=True, random_state=1)
rows = []
for name, mdl in models.items():
    s = cross_val_score(mdl, X_dev, y_dev, cv=cv, scoring="roc_auc")
    mdl.fit(X_tr, y_tr)
    rows.append(dict(model=name, cv_auc=s.mean().round(4), cv_sd=s.std().round(4), val_auc=round(roc_auc_score(y_va, mdl.predict_proba(X_va)[:, 1]), 4)))
print(pd.DataFrame(rows).to_string(index=False))
```

| Model | Mean fold AUC | Standard deviation across folds | Fixed validation AUC |
|---|---:|---:|---:|
| Logistic | 0.8381 | 0.0096 | 0.8332 |
| Tree (depth 6) | 0.8770 | 0.0044 | 0.8767 |
| Random forest | 0.9353 | 0.0035 | 0.9286 |
| Histogram gradient boosting | 0.9336 | 0.0038 | 0.9277 |

Both ensembles, models that combine multiple trees, rank events better than the logistic reference here. Width and length together describe shape, so the gain is consistent with the value of allowing feature interactions, where the effect of one input depends on another. The fixed validation AUCs lie within about two fold standard deviations of their respective means. The gap between forest and boosting is small relative to the fold spread, which describes variation across these folds. A formal comparison would need to account for their overlapping training rows.

**Quick check.** If you square every score between zero and one, does AUC change? Could the events above a fixed cut change?

::: details Answer
The ordering and ties stay the same, so AUC stays the same. Scores can cross below the old cut. For instance, $0.6$ becomes $0.36$ and no longer passes a cut of $0.5$.
:::


## ROC, precision and a threshold you can defend

### How much gamma signal survives a background cap?

The astronomy team cares about the low-acceptance end of the ROC curve. For a target acceptance $a$, find the $1-a$ **quantile** of the validation hadron scores, a cut chosen so that about a fraction $1-a$ of those scores falls at or below it. Then count the validation gammas strictly above that cut and divide by the number of validation gammas. With $G$ gammas and $G_{\mathrm{pass}}$ above the cut, efficiency is $G_{\mathrm{pass}}/G$.

Try hadron scores $0.1,0.3,0.5,0.7$ and gamma scores $0.5,0.9$. The median hadron score is $(0.3+0.5)/2=0.4$. Both gammas pass and half of the hadrons pass. Tied scores can make some target acceptances unattainable with a strict deterministic cut.

Collect one probability array per model in a dictionary. The test arrays are prepared here for later evaluation. Use only validation scores to compare choices. In the function, `s[y == 0]` filters to hadrons and the mean of the Boolean comparison on the gammas gives the fraction passing.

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

| Target hadron acceptance | Logistic gamma efficiency | Forest | Boosting |
|---:|---:|---:|---:|
| 20% | 71% | 91% | 90% |
| 5% | 27% | 58% | 58% |
| 2% | 11% | 44% | 40% |
| 1% | 3% | 35% | 30% |

The ensembles keep far more gammas than logistic regression at the tight cuts. This difference is easier to see here than in the AUC. The depth-six tree has only 46 distinct validation scores. Its score jumps are too coarse to set the 5% cut in this comparison.

### How pure is the retained sample?

**Precision** is the fraction of retained events that are gammas. Imagine retaining two gammas and one hadron. Precision is $2/(2+1)=2/3$. If twice as many hadrons arrive with the same chance of passing, expect two retained hadrons and precision falls to $2/(2+2)=1/2$.

Let $\pi$ be the **class prior**, or gamma probability before seeing any features. If recall is $r$ and hadron acceptance is $f$, then $r\pi$ is the fraction of all events that are retained gammas and $f(1-\pi)$ is the fraction that are retained hadrons. Divide by the total retained fraction to get

$$\mathrm{precision}=\frac{r\pi}{r\pi+f(1-\pi)}.$$

Plot the validation ROC and the boosting precision at several assumed priors. For the right panel, the hidden code sorts events by decreasing score and accumulates the count of gammas in successive prefixes. The hadron count is the prefix length minus the gamma count. Each prefix provides the two rates for the precision formula.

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

Read the left panel near the low-acceptance end. The logarithmic horizontal scale spreads out the small false positive rates. In the right panel, compare precision at the same recall as the hypothetical gamma share falls.

### What happens when you freeze the physics cut?

Use boosting as the worked example. Fix the cut using validation hadron scores, then count which test rows pass. A **Wilson interval** is a confidence interval for a binomial pass probability based on inverting a score test. Here it describes uncertainty from estimating the pass fraction with a finite number of independent test events of each class.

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
```

The validation cut is 0.948 for the 2% hadron-acceptance target.

| Test rate | Observed fraction | 95% Wilson interval |
|---|---:|---:|
| Hadron acceptance | 0.025 | 0.018–0.034 |
| Gamma efficiency | 0.398 | 0.379–0.418 |

The hadron interval covers the target. It also allows background acceptance above the target, so the point estimate and interval belong together in a report. The interval is conditional on the chosen cut and assumes independent trials. It leaves out variation from choosing the cut on a different validation set, the effect of the duplicate rows and differences between simulation and observations.

::: details Going deeper
For $n$ independent cases and observed pass fraction $\hat q$, the Wilson interval keeps the candidate rates $q$ for which $|\hat q-q|\le z\sqrt{q(1-q)/n}$. Here $z$ is the standard-normal cutoff for the chosen confidence level. The variance uses each candidate $q$. Inverting the inequality yields an interval inside the probability range, including when the observed fraction is zero or one. In SciPy, `binomtest` supplies the count and sample size to `.proportion_ci(method="wilson")`.
:::

Now translate the test rates into precision under three priors. In the loop, only the assumed gamma share changes.

```python
tpr, fpr = eff_te / n_g, acc_te / n_h
for prior in (y_te.mean(), 0.01, 0.001):
    print("gamma share %.4f: precision of the selected events %.3f" % (prior, tpr * prior / (tpr * prior + fpr * (1 - prior))))
```

| Gamma share | Precision at the same cut |
|---:|---:|
| Test file (0.6483) | 0.967 |
| Illustration (0.0100) | 0.140 |
| Illustration (0.0010) | 0.016 |

The illustrative shares show how quickly purity can fall when background dominates. They are scenarios, with no measured sky ratio assumed.

### How do you move a probability to another class mix?

For a probability to be **calibrated**, events assigned similar probabilities should occur at those rates. Suppose the probabilities describe the original mix and only the prior changes. If the distribution of inputs within each class stays fixed, the evidence from the image stays the same. Bayes' rule changes the odds by the ratio of the new to old prior odds.

Write $O(u)=u/(1-u)$ for the odds of any probability $u$. If $p$ is the old calibrated prediction and $\pi_{\mathrm{old}}$ and $\pi_{\mathrm{new}}$ are the two priors, then

$$O(p_{\mathrm{new}})=O(p)\frac{O(\pi_{\mathrm{new}})}{O(\pi_{\mathrm{old}})},\qquad
p_{\mathrm{new}}=\frac{O(p_{\mathrm{new}})}{1+O(p_{\mathrm{new}})}.$$

For a hand calculation use $p=1/2$, $\pi_{\mathrm{old}}=1/2$ and $\pi_{\mathrm{new}}=1/5$. The old prediction and old prior each have odds one. The new odds are $1/4$ and convert back to probability $1/5$. In the MAGIC file the mix is about 65:35, so a file prediction of one half would already be evidence in favour of hadron relative to that prior.

Under this prior-only change, each fixed cut on the original score keeps the same class-conditional rates, meaning rates within each class. The ROC and AUC stay the same and precision changes. If, for example, the telescope starts producing different images for hadron showers, first check whether those rates still hold.

### What cut minimises the expected cost?

Suppose you pay $c_{\mathrm{fp}}$ for each hadron kept and $c_{\mathrm{fn}}$ for each gamma missed. Assume correct decisions cost zero. With a calibrated gamma probability $p$, the expected cost to keep an event is $c_{\mathrm{fp}}(1-p)$ and the expected cost to discard it is $c_{\mathrm{fn}}p$. The costs tie at

$$p_*=\frac{c_{\mathrm{fp}}}{c_{\mathrm{fp}}+c_{\mathrm{fn}}}.$$

Keep the event when $p>p_*$. For $c_{\mathrm{fp}}=5$, $c_{\mathrm{fn}}=1$ and $p=0.8$, keeping costs $5(0.2)=1$ on average and discarding costs $1(0.8)=0.8$. Discard it. These costs are assumptions in arbitrary units.

The experiment also tries cuts directly on the validation set. `np.linspace` creates an evenly spaced grid and `.argmin()` gives the index of its lowest validation cost. The test calculation compares three rules fixed in advance of reading the test costs.

```python
# Cost rule: a missed gamma costs 1, an accepted hadron costs 5 (assumed units)
c_fn, c_fp = 1.0, 5.0
grid = np.linspace(0.01, 0.99, 197)
cost = lambda y, s, t: (c_fn * ((s <= t) & (y == 1)).sum() + c_fp * ((s > t) & (y == 0)).sum()) / len(y)
cv_cost = np.array([cost(y_va, P_va[hgb], t) for t in grid]); t_best = grid[cv_cost.argmin()]
print("cost-optimal threshold on validation %.3f; theory for calibrated probabilities c_fp/(c_fp+c_fn) = %.3f" % (t_best, c_fp / (c_fp + c_fn)))
print("test cost per event: at 0.5 %.4f, at the validation optimum %.4f, at 5/6 %.4f" % tuple(cost(y_te, sc_te, t) for t in (0.5, t_best, 5 / 6)))
```

| Rule | Threshold | Test cost per event |
|---|---:|---:|
| Half | 0.500 | 0.4876 |
| Lowest validation cost on the grid | 0.805 | 0.3320 |
| Formula for calibrated probabilities | $5/6$ (0.833) | 0.3249 |

The half cut costs about 50% more than the formula cut on these test rows. The formula and the validation choice give similar costs in this comparison. This tests decisions on the file mix. If prevalence or costs change, revisit the cut. With calibrated probabilities at the new prior and the same costs, the formula still gives the same probability cutoff, while the corresponding cut on the original score changes.

**Quick check.** If hadron acceptance and gamma efficiency stay fixed but gammas get rarer, what happens to precision?

::: details Answer
It falls. The gamma contribution shrinks relative to the hadron contribution among retained events.
:::

## Leakage and feature importance

### Can noise look predictive?

**Leakage** is the use of information unavailable at prediction time or reserved for evaluation. Suppose two noise features on four rows are $0,1,0,1$ and $1,1,0,0$. If you inspect all the labels and discover that they match the first feature, selecting that feature tells your model something about the held-out labels. A fold split made after selection cannot undo that choice.

Create 2,000 independent noise columns for 400 rows with real labels. `rng.choice(..., replace=False)` picks distinct row indices. The features come from the random generator, so they contain no label information in the population.

```python
rng = np.random.default_rng(7)
idx = rng.choice(len(y), 400, replace=False)
Xn, yn = rng.normal(size=(400, 2000)), y[idx]
```

The real labels are kept only to give the example a class mix. Expect a fresh AUC of about one half from a rule trained on these features.

Now compare selecting the twenty columns before and during cross-validation. `SelectKBest` ranks features by a univariate test, which compares the classes using one column at a time. `fit_transform` learns which columns to keep and returns just those columns. Inside a pipeline that choice is made again using only the fitting rows of each fold.

```python
from sklearn.feature_selection import SelectKBest, f_classif
sel = SelectKBest(f_classif, k=20)
cv5 = StratifiedKFold(5, shuffle=True, random_state=2)
leaky = cross_val_score(LogisticRegression(max_iter=500), sel.fit_transform(Xn, yn), yn, cv=cv5, scoring="roc_auc")     # selection saw every label
clean = cross_val_score(make_pipeline(SelectKBest(f_classif, k=20), LogisticRegression(max_iter=500)), Xn, yn, cv=cv5, scoring="roc_auc")
print("selection outside the folds: AUC %.3f; selection inside each fold: AUC %.3f (truth: 0.5)" % (leaky.mean(), clean.mean()))
```

Selecting outside the folds gives AUC 0.769. Keeping selection inside gives 0.510, close to chance. Use the same boundary for scaling and for **imputation**, which replaces missing entries using a rule learned on the training rows. If you tune a threshold, use training or validation information and evaluate it on untouched rows.

### Can the same event appear on both sides?

The exact duplicates give the model effectively repeated inputs. Use the original row indices to find test duplicates and an exact join, `.merge(..., on=list(X.columns))`, to match test inputs to training inputs. Recall from [Chapter 1](01-python-for-julia-users.html) that a join matches rows on the values of the named columns.

```python
dd = d.copy(); dd["row"] = np.arange(len(dd)); dd["dup"] = dd.drop(columns=["row", "is_gamma"]).duplicated(keep=False)
print("duplicated rows: %d of %d; in the test set %d, of which %d have a twin in training" % (
    dd.dup.sum(), len(dd), dd.loc[X_te.index, "dup"].sum(),
    dd.loc[X_te.index].merge(dd.loc[X_tr.index].drop(columns=["row"]), on=list(X.columns))["row"].nunique()))
```

Of the 40 duplicated test rows, 27 have a training twin. Those matches can make the test score optimistic, though this count alone cannot measure the direction or size of the effect on AUC. For a fresh evaluation, remove unintended duplicates before splitting, or keep known repeated measurements of the same event together.

**Quick check.** Why does a pipeline fix the noise-selection example while leaving the duplicate problem in place?

::: details Answer
The pipeline controls which rows each fitting step can see. The split must also keep related rows together. A training twin remains available to the model if it was assigned to training by the split.
:::

### Which columns does boosting rely on?

What happens to the ranking if you break the link between one feature and the row it belongs to? **Permutation importance** is the drop in held-out performance after shuffling one input column. Keep the fitted model, other columns and labels fixed.

Imagine two gammas score $0.9,0.8$ and two hadrons score $0.2,0.1$ when the model uses a single feature as the score. All four gamma–hadron pairs rank correctly. If shuffling that feature gives the gammas $0.9,0.1$ and the hadrons $0.8,0.2$, only two pairs rank correctly. AUC drops from $1$ to $1/2$ in that shuffle.

Shuffle each column eight times on validation and record the mean drop and its standard deviation. Read `drop_in_AUC` as the original AUC minus shuffled AUC. The spread describes the random shuffles of this particular validation set.

```python
from sklearn.inspection import permutation_importance
pi = permutation_importance(models[hgb], X_va, y_va, scoring="roc_auc", n_repeats=8, random_state=0)
imp = pd.DataFrame({"drop_in_AUC": pi.importances_mean.round(4), "sd": pi.importances_std.round(4)}, X.columns).sort_values("drop_in_AUC", ascending=False)
print(imp.head(6).to_string())
print("correlation f_conc vs f_conc1: %.2f; f_length vs f_width: %.2f" % (X.f_conc.corr(X.f_conc1), X.f_length.corr(X.f_width)))
```

| Shuffled input | Mean drop in AUC | Standard deviation |
|---|---:|---:|
| `f_alpha` | 0.1852 | 0.0046 |
| `f_width` | 0.0885 | 0.0042 |
| `f_size` | 0.0881 | 0.0042 |
| `f_length` | 0.0475 | 0.0017 |
| `f_conc` | 0.0409 | 0.0021 |
| `f_dist` | 0.0173 | 0.0008 |

Shuffling the angle hurts most. Width matters to the fitted model even with the similar class medians you saw earlier.

| Feature pair | Correlation |
|---|---:|
| `f_conc` and `f_conc1` | 0.98 |
| `f_length` and `f_width` | 0.77 |

Correlation measures how closely columns vary together in a linear pattern. A correlated partner can carry some of the information when its neighbour is shuffled. Shuffling can also create feature combinations seldom seen in the original data. The importance is about the fitted model under that intervention. It cannot show that a feature causes the class.

::: details Going deeper
The logistic coefficients for the concentration summaries `f_conc` and `f_conc1` are $+0.13$ and $-0.69$. The first is the recorded concentration of the two brightest pixels and the second is the concentration of the brightest pixel. The sign and size of an individual coefficient can be sensitive to the fit when the inputs carry overlapping information. Inspect them as a pair before drawing conclusions.
:::


## Can you believe the probabilities?

### Do predictions agree with observed frequencies?

If a model assigns a group of events a gamma probability near $0.75$, would you expect about three quarters of them to be gammas? That is a calibration question. Discrimination asks which individual events get higher scores. A model can rank well and still give probabilities that are too high or too low.

Try predictions $0.2,0.2,0.8,0.8$ with labels $0,0,0,1$. Split the events into two groups by probability. The first group has mean prediction $0.2$ and observed gamma share $0/2$. The second group has mean prediction $0.8$ and observed share $1/2$.

A **reliability curve** plots the observed gamma share against the mean prediction for each group of similarly scored events. A point below the diagonal means the group has fewer gammas than predicted. Even calibrated predictions produce scatter because each group has a finite sample.

### How large are the gaps relative to sampling noise?

The **Hosmer–Lemeshow statistic** adds squared observed–expected count differences after scaling by an approximate variance for each group. In the first group of the example, expect $2(0.2)=0.4$ gammas and observe zero. The variance used here is $2(0.2)(0.8)=0.32$. The contribution is $(0-0.4)^2/0.32=0.5$.

$$H=\sum_{j=1}^{g}\frac{(O_j-n_j\bar p_j)^2}{n_j\bar p_j(1-\bar p_j)}.$$

Here $g$ counts the groups, $j$ indexes them, $O_j$ counts observed gammas, $n_j$ counts all events in group $j$ and $\bar p_j$ averages their predictions. Use groups whose mean predictions are strictly between zero and one.

Sort the indices with `np.argsort(p)` and use `np.array_split` to divide them into nearly equal-sized groups. This keeps the predicted probabilities paired with their labels. The function returns the statistic and an upper-tail p-value, the reference probability of a statistic at least as large as the observed one.

```python
def hosmer_lemeshow(y, p, g=10):
    order = np.argsort(p); H = 0.0
    for ix in np.array_split(order, g):
        n_j, pbar, o = len(ix), p[ix].mean(), y[ix].sum()
        H += (o - n_j * pbar) ** 2 / (n_j * pbar * (1 - pbar))
    return H, stats.chi2.sf(H, g)
```

Treat the chi-square reference with $g$ **degrees of freedom**, one squared standardised gap per group, as an approximation for fresh independent events and fixed predictions. Recall the [chi-square checks in Chapter 4](04-goodness-of-fit-1.html). Here you can test the approximation at the actual predictions before using it.

Keep the test probabilities from logistic regression fixed and simulate independent zero–one labels, each with the event's predicted chance of gamma. Under this simulated **null distribution**, the distribution of the score when the assigned probabilities are correct, unusually large $H$ should be rare. `stats.chi2.ppf` gives the theoretical cutoff for comparison.

```python
rng = np.random.default_rng(77)
p_ref = P_te["logistic"]
sim = np.array([hosmer_lemeshow(rng.binomial(1, p_ref), p_ref)[0] for _ in range(2000)])
print("simulated H under perfect calibration: mean %.2f (chi2 with 10 dof: 10), 95th percentile %.1f (chi2: %.1f)" % (sim.mean(), np.quantile(sim, .95), stats.chi2.ppf(.95, 10)))
print("share of simulated p-values below 0.05: %.3f" % (stats.chi2.sf(sim, 10) < 0.05).mean())
```

| Summary under simulated calibration | Simulation | Chi-square with 10 degrees of freedom |
|---|---:|---:|
| Mean $H$ | 9.94 | 10 |
| 95th percentile | 18.2 | 18.3 |
| Fraction with p-value below 0.05 | 0.048 | 0.05 |

The approximation works well for this simulation of independent labels at the logistic probabilities. Sparse groups, ties and probabilities near zero or one deserve care. The result does not validate the reference for every set of predictions.

::: details Going deeper
Under independent labels with individual probabilities $p_i$, the within-group variance of the count is $\sum_i p_i(1-p_i)$. The statistic uses $n_j\bar p_j(1-\bar p_j)$ instead. They agree for identical probabilities within a group. The usual $g-2$ reference in the literature concerns the classical test on data used to fit a logistic model. With fixed predictions on fresh rows, this calculation uses $g$ as an approximate reference. Simulating fresh labels from the fixed probabilities can also supply a reference specific to the predictions.
:::

### Which probability errors matter for the decision?

Alongside the grouped test, use two scores that measure prediction error at the event level. The **Brier score** is the mean squared error of the predicted probabilities against the zero–one labels, $n^{-1}\sum_i(p_i-y_i)^2$ for $n$ events. In the four-event example it is $(0.04+0.04+0.64+0.04)/4=0.19$. Log-loss assigns a much larger penalty when the model assigns vanishing probability to the observed class.

Run the grouped test and both scores on the test set. For log-loss, `np.clip` keeps extreme probabilities away from zero and one before the logarithm. Lower Brier and log-loss values mean better probability scores on these rows.

```python
for k, v in P_te.items():
    H, pv = hosmer_lemeshow(y_te, v); print("%-24s H = %7.1f, p = %.2g, Brier %.4f, log-loss %.4f" % (k, H, pv, np.mean((v - y_te) ** 2), log_loss(y_te, np.clip(v, 1e-6, 1 - 1e-6))))
```

| Model | $H$ | Approximate p-value | Brier | Log-loss |
|---|---:|---:|---:|---:|
| Logistic | 14.8 | 0.14 | 0.1452 | 0.4519 |
| Tree (depth 6) | 80.0 | $5\times10^{-13}$ | 0.1269 | 0.4415 |
| Random forest | 31.6 | 0.00046 | 0.0950 | 0.3120 |
| Histogram gradient boosting | 21.0 | 0.021 | 0.0939 | 0.3083 |

Logistic regression has the weakest ranking and the largest p-value. The grouped test gives little evidence of miscalibration for logistic regression at this sample size. Boosting gives the lowest log-loss, even though the grouped test flags a departure from perfect calibration at the 5% level. Read a p-value alongside the probability errors that would affect the cut.

Plot the reliability curves for logistic regression and the two ensembles. The code omits the shallow tree. Each point is one group, and the dashed line shows agreement between prediction and observed rate.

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

In the lowest forest bins, the points lie below the diagonal by a few percentage points. The forest slightly overstates their gamma probability. Check deviations near the relevant decision boundary before deciding whether to adjust probabilities.

::: details Going deeper
**Recalibration** learns a mapping from model scores to new probabilities. **Platt scaling** fits a logistic mapping of the score. **Isotonic regression** fits a nondecreasing mapping so that higher scores still receive at least as high a probability. It can introduce ties. Fit the mapping on data held out from model fitting, then evaluate the mapped probabilities on fresh rows.
:::

**Quick check.** If a monotone rescaling leaves AUC unchanged, what would convince you it improved the probabilities?

::: details Answer
Compare the original and rescaled scores on fresh rows. Look for smaller gaps in the reliability curve, especially near your cut, and check Brier score or log-loss. AUC alone cannot detect this improvement.
:::

### If you see this, use this

Fit on training data, choose on validation and evaluate frozen choices on test.\
Use ROC for ranking and the relevant cut for a decision.\
Carry the class prior into precision and probability estimates.\
Check probability reliability where decisions depend on it.

| If you need to | Use |
|---|---|
| Limit accepted background | A validation hadron quantile and a test acceptance interval |
| Trade one mistake against another | Expected costs with calibrated probabilities or a validation cost sweep |
| Check a suspicious validation result | Preprocessing inside folds and an audit for related rows |
| Check how the model uses a feature | Permutation importance on held-out rows |
| Check whether probabilities match frequencies | A reliability curve and grouped calibration check |

For a fresh calibration study, keep equal predictions together when forming bins and simulate a separate reference for each fitted model. A split through a tied score can change the bin counts without changing any prediction.

## Exercises

Implement each function in the stub, then run its check. The checks show the expected outputs and tolerances. Use the reference solution after making your own attempt.

**7.1** Fit logistic regression by full-batch gradient descent. Assume the input columns are already standardised. Return a scalar intercept and one weight per feature.

::: details Hint
A leading column of ones turns the intercept update into the same matrix operation as the feature updates.
:::

```python exercise=7.1
def fit_logistic_gd(A, y, lr=1.0, steps=4000):
    """Logistic regression by full-batch gradient descent on the mean log-loss.
    A: (n, k) standardised features, y: 0/1. Return (intercept, weights)."""
    raise NotImplementedError
```

The check simulates labels with known parameters and measures the gradient at your fitted parameters.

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

A small gradient shows the fitted parameters are near a stationary point of the loss. Compare your update with the reference implementation.

```python solution=7.1
def fit_logistic_gd(A, y, lr=1.0, steps=4000):
    A1 = np.column_stack([np.ones(len(A)), A]); w = np.zeros(A1.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(A1 @ w)))
        w -= lr * A1.T @ (p - y) / len(y)
    return w[0], w[1:]
```

The returned weight array leaves the intercept out because it is returned separately.

**7.2** Return the gamma efficiency at a requested hadron acceptance. Use the hadron quantile and count gammas strictly above the cut.

```python exercise=7.2
def efficiency_at_acceptance(y, score, acceptance):
    """Fraction of class-1 events above the cut that lets a fraction `acceptance` of class-0 events through."""
    raise NotImplementedError
```

The check compares your result with a known normal-distribution tail and tests how the result changes when the cut is relaxed.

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

The higher-acceptance rule in the check retains more gammas. Compare the filtering and the comparison operator with the reference implementation.

```python solution=7.2
def efficiency_at_acceptance(y, score, acceptance):
    y = np.asarray(y); score = np.asarray(score)
    thr = np.quantile(score[y == 0], 1 - acceptance)
    return float((score[y == 1] > thr).mean())
```

The returned mean divides by the number of gammas.

**7.3** Return the Hosmer–Lemeshow statistic and the approximate upper-tail p-value for fresh data. Sort by probability and use `np.array_split` to form nearly equal-sized groups. Assume the groups are nonempty and their mean probabilities lie strictly between zero and one.

```python exercise=7.3
def hosmer_lemeshow(y, p, g=10):
    """Return (H, p_value) with g equal-count groups and g degrees of freedom."""
    raise NotImplementedError
```

The check covers two equal-sized groups and uses simulated labels to compare calibrated and distorted probabilities.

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

Look for a much smaller p-value when the probabilities are squared. Compare the grouping and degrees of freedom with the reference implementation.

```python solution=7.3
def hosmer_lemeshow(y, p, g=10):
    y = np.asarray(y, float); p = np.asarray(p, float); H = 0.0
    for ix in np.array_split(np.argsort(p, kind="stable"), g):
        n_j, pbar = len(ix), p[ix].mean()
        H += (y[ix].sum() - n_j * pbar) ** 2 / (n_j * pbar * (1 - pbar))
    return H, stats.chi2.sf(H, g)
```

The p-value uses the group count for the fresh-data reference.

**7.4** Convert a prediction from one class prior to another. Assume both priors and the input probabilities are strictly between zero and one. Support a single probability or an array.

```python exercise=7.4
def shift_prior(p, prior_old, prior_new):
    """Probabilities that a model trained with gamma share prior_old should output if the gamma share were prior_new."""
    raise NotImplementedError
```

The check tests a coin-toss prediction, equal old and new priors and a vector of predictions with a prior shift.

```python check=7.4
import numpy as np
assert abs(shift_prior(0.5, 0.5, 0.01) - 0.01) < 1e-12, "a coin-toss score at equal priors becomes the new prior"
p = np.array([0.1, 0.5, 0.9])
assert np.allclose(shift_prior(p, 0.3, 0.3), p)
o = lambda x: x / (1 - x)
assert np.allclose(o(shift_prior(p, 0.65, 0.001)), o(p) * o(0.001) / o(0.65))
print("7.4 correct")
```

With equal priors the adjustment factor is one. Compare the odds conversion and its inverse with the reference implementation.

```python solution=7.4
def shift_prior(p, prior_old, prior_new):
    p = np.asarray(p, float)
    odds = p / (1 - p) * (prior_new / (1 - prior_new)) / (prior_old / (1 - prior_old))
    return odds / (1 + odds)
```

The result is on the probability scale again, so it can be compared with a probability cutoff.

## What a company would ask

**“Our model flags fraud with an AUC of 0.95. Can we deploy?”**

Ask how common fraud is in production and how many alerts the review team can inspect. Deliver precision and recall at a feasible cut. State the assumed cost of each error and how the cut trades them off.

**“Which inputs drive the model?”**

Report permutation importance and the spread across shuffles on held-out rows. Identify correlated inputs that can substitute for one another. Frame the result as how the model uses its inputs.

**“Can we use the scores to price risk?”**

Show a reliability curve and probability scores on fresh rows. Report how far the estimates are off in the ranges that affect pricing. If you fit a recalibration mapping, evaluate it on data held out from that fit.

## Interview

**Why must feature selection happen inside cross-validation?**

::: details Answer
The choice of columns can encode held-out labels. Fit the selector on each fold's training rows, then score the held-out fold using the selected columns. Apply the same fitting boundary to preprocessing and to decision rules learned from data.
:::

**The calibration test gives $p=0.02$ and the reliability curve looks close to the diagonal. What do you do?**

::: details Answer
Check the magnitude and location of the gaps. With thousands of test events, gaps of a few percentage points can be detectable. Ask whether those errors change the cut or the expected cost. Compare probability scores and, if needed, fit a recalibration mapping on separate data.
:::

**The classifier was trained on about 65% gammas. In use, gammas are rare. What changes?**

::: details Answer
If the feature distributions within each class stay fixed, ROC and AUC stay the same. At the same cut precision falls. Use the ratio of prior odds to adjust calibrated probabilities, then apply the cost rule on the adjusted scale.
:::

## Take it further

Fit an isotonic mapping from random forest scores to labels on the validation set. Apply the frozen mapping to test scores and rerun the grouped calibration check. Compare Brier score, log-loss and AUC before and after mapping. Pay attention to ties and groups whose mean predictions reach zero or one, where the grouped statistic above is undefined. For an eventual deployment claim, reserve fresh data for an evaluation after you choose a mapping.

- Trevor Hastie, Robert Tibshirani, Jerome Friedman, The Elements of Statistical Learning, 2nd ed., Springer 2009 (chapter 7 on validation and chapter 15 on random forests).
- David Hosmer and Stanley Lemeshow, Applied Logistic Regression, 3rd ed., Wiley 2013.
- Bock et al., "Methods for multidimensional event classification: a case study using images from a Cherenkov gamma-ray telescope", Nucl. Instrum. Methods A 516 (2004) 511 (the origin of the data).
