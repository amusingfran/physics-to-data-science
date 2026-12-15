---
id: "B11"
title: Two hundred alerts a day
part: clients
weeks: "20"
hours: 24
data: [card_fraud]
summary: A card issuer's analysts can review 200 alerts a day. Choose which 200 transactions to flag, test it honestly on a later day, and say how much money it would save.
client: Banco Meridional, a regional card issuer
sector: finance
budget: 22 to 26 hours, USD 1,600 to 2,600 (an assumption, see the last section)
---

## The message

> **Subject:** fraud alerts
>
> Hi. I run the fraud desk. We have eight analysts and between them they can look at about 200 flagged transactions a day. Today the rules flag far more than that, so analysts pick whatever looks worst, and I cannot tell whether we are catching the fraud that matters.
>
> We sent you two days of anonymised card transactions with the fraud label. I want to know which 200 to flag each day, how many real frauds that finds, and how much money it saves. My boss does not trust a model unless it was tested on data from after it was built.
>
> Thanks, the head of fraud

## What you have

The fraud desk can review 200 alerts per day. You have 22 to 26 hours and a week and a half to show which list to review and what it would have caught.

By the end you can build a later-day test, rank transactions against a fixed review capacity, compare fraud counts with euros, and explain where a savings estimate stops applying. Review [classification metrics](07-magic-signal-background.html), [expected loss](11-credit-risk.html) and [ranking by recoverable value](B04-who-to-call-first.html).

Each row is a card transaction by a European cardholder during two days in September 2013. The ULB Machine Learning Group data come from OpenML. The bank and its manager are fictional. `class` is the recorded label, with one for fraud. `amount` is transaction value, treated here as euros. `time` is seconds since the first transaction.

The inputs `v1` through `v28` are anonymous numerical features from principal component analysis (PCA), which constructs orthogonal directions of decreasing variance. These columns have no supplied business interpretation.

Turn the elapsed seconds into day bins with `//`, integer division. Then use `groupby("day")` to tally rows, frauds and fraud euros separately for each day. The `lambda` is a short function for the last sum. It uses the row index to look up the fraud label for each amount.

```python
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import average_precision_score, roc_auc_score
from coursekit import load, path, sql, C, style
plt = style()

d = load("card_fraud")
d["day"] = (d["time"] // 86400).astype(int)
print(d.shape, "| seconds covered:", d["time"].max(), "| frauds:", int(d["class"].sum()), f"({100 * d['class'].mean():.2f}%)")
print("exact duplicate rows:", int(d.duplicated().sum()), "| of them frauds:", int(d[d["class"] == 1].duplicated().sum()))
print(d.groupby("day").agg(rows=("class", "size"), frauds=("class", "sum"), fraud_money=("amount", lambda a: a[d.loc[a.index, "class"] == 1].sum())).round(0).to_string())
fa = d.loc[d["class"] == 1, "amount"]
print("fraud amount: median", fa.median(), "| mean", round(fa.mean(), 1), "| max", fa.max(), "| share of frauds under 10 euros:", round((fa < 10).mean(), 2))
```

Fraud accounts for 0.17% of the transactions, so a model that flags nothing would have high overall accuracy and no value to the desk. The amount distribution is uneven. Compare its median (€9.25) with its mean (€122.20).

We keep the 1,081 exact repeats, including 19 fraud repeats. The file lacks identifiers to establish which repeats are errors. In a follow-up, use transaction IDs to determine whether a repeat represents a separate review and whether repeated records cross the split.

::: details Going deeper
PCA can turn two correlated measurements into one direction along which most variation lies and a perpendicular direction with less variation. It orders directions by variation, irrespective of fraud. We use the supplied PCA columns and cannot audit how or when the source fitted that transformation. A prospective replay needs the same feature definitions available when the transaction arrives.
:::

## Before you start

Answer these questions before looking at the worked solution.

::: details When would the first day's labels become available?
The replay assumes that all first-day training labels are available before scoring the second day. Ask how long it actually takes to confirm or dispute a transaction. Reproduce that delay in an operational test, using only labels confirmed by each training cutoff.
:::

::: details What if the highest fraud probability belongs to a tiny purchase?
Try two rankings. Probability aims to find more frauds. Probability times amount estimates euros at risk if the probability is calibrated, meaning transactions assigned similar probabilities actually turn out fraudulent that often. Ask what fraction of the money could be stopped and whether a missed small fraud has other consequences for the customer.
:::

::: details What is the best a reviewer could do with this budget?
Use the known labels to put the largest actual frauds first and stop at 200. Even this list can review only 200 of the 211 known frauds on the later day. Use it as a ceiling on this data, alongside a random list of the same length.
:::

::: details Can a live system take the highest 200 scores of the day?
It can identify that list after the day ends. A live system has to make decisions as transactions arrive. Ask how much response time is available, then test a rule that allocates reviews as the day unfolds.
:::

::: details A small example before you commit to a method
A flagged fraud worth 100 euros yields 40 euros in expected recovery under an assumed 40% recovery rate, before review costs. To estimate uncertainty, draw whole rows with replacement, rank each new sample and record its top-list total. An interval from these repeats reflects variation within the sample. It cannot measure how next month’s fraud patterns will change.
:::

## Deliverable

Assume the analyst ranks a full day of transactions as a batch after the day closes. This measures retrospective review value. A live blocking rule would need an arrival-time simulation and a way to ration the daily budget.

1. Supply a scoring function and a ranked list of the 200 later-day alerts. Include row identifiers, scores and amounts so the results can be traced.
2. Write a one-page memo with the action first. Report counts and euros with intervals and state the savings assumptions.
3. Compare ranking rules at the same capacity and chart gross euros against capacity.
4. Include code that reruns from the source table.

| If the desk asks about | Show |
|---|---|
| How many flags are worth a review | Precision at capacity |
| The share of all frauds found | Recall |
| Euros prevented and the cost of extra reviews | Flagged fraud value, prevention assumption and review cost |
| Whether the policy will work on future days | A later, untouched test period |

Scoring (10 points, two per row)

| Check | What earns credit |
|---|---|
| Split | Train on the earlier day and explain the random-split contrast. |
| Capacity | Compare counts, precision and euros with random and perfect lists at 200. |
| Objective | Compare probability and probability times amount. |
| Uncertainty | Give intervals and say which variation they cover. |
| Memo | Lead with an action, state assumptions and set limits on a two-day study. |

## Reference solution

### Which scores would be available on a later day?

Fit on the first day and apply the fitted models to the second day. Logistic regression models the log of the fraud odds as a linear function of the inputs. Gradient boosting adds small decision trees in sequence to reduce prediction error. Compare them on the same day.

`np.log1p(amount)` computes $\log(1+\mathrm{amount})$, which keeps zero at zero and compresses large amounts. `tr[F]` selects the feature columns of the training rows. Fit the model with those columns and the training labels. Use `[:, 1]` on the prediction array to take the fraud score for each later-day transaction.

```python
d["la"] = np.log1p(d["amount"])
F = [f"v{i}" for i in range(1, 29)] + ["la"]
tr, te = d[d["day"] == 0], d[d["day"] == 1]
y = te["class"].to_numpy(); amt = te["amount"].to_numpy()
models = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
          "boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=0)}
score = {}
for name, m in models.items():
    m.fit(tr[F], tr["class"])
    score[name] = m.predict_proba(te[F])[:, 1]
    print(f"{name:9s} AUC {roc_auc_score(y, score[name]):.3f}  average precision {average_precision_score(y, score[name]):.3f}")
print("train frauds:", int(tr["class"].sum()), "| test frauds:", int(y.sum()), "| test fraud money:", round(amt[y == 1].sum()))
```

AUC is the chance a fraud outranks a nonfraud, counting ties as half. **Average precision** weights precision by the increases in recall as you extend the flagged list. Precision is the share of flags that are fraud, and recall is the share of frauds flagged. Both AUC and average precision favour logistic regression here, but neither says how many euros the desk can prevent with its fixed budget.

### How does a ranking change the decision?

Try this hand example. You can review just one transaction.

| Transaction | Estimated fraud probability | Amount | Expected euros at risk |
|---|---:|---:|---:|
| A | 0.8 | €5 | €4 |
| B | 0.2 | €100 | €20 |
| C | 0.1 | €30 | €3 |

The probability rule picks A. The amount-aware rule picks B. For transaction $i$, expected euros at risk are $p_i A_i$, with $p_i$ its fraud probability and $A_i$ its amount. This weights each potential loss by the chance it occurs.

Now reveal the labels. Suppose A and C were fraud and B was legitimate. Reviewing A gives precision $1/1$ and recall $1/2$. Reviewing B gives zero for both and prevents no loss. A ranking based on expected value can miss on any particular list. Its evaluation has to use the outcomes that actually occurred.

`np.argsort(-score)` returns row positions from highest score to lowest. Take the first `K` positions, then use the Boolean array `caught` to sum the flagged amounts only where fraud was confirmed. `judge` treats the sum as gross savings under full prevention and subtracts €4 per review for net savings. The perfect list uses the known outcomes and the random reference averages repeated lists.

```python
K, COST = 200, 4.0
def judge(order, k=K):
    top = order[:k]
    caught = y[top] == 1
    return {"frauds found": int(caught.sum()), f"precision@{k}": caught.mean(), "money saved": amt[top][caught].sum(),
            "net of alert cost": amt[top][caught].sum() - COST * k}
rng = np.random.default_rng(0)
rules = {
    "logistic, by probability": np.argsort(-score["logistic"]),
    "logistic, by probability x amount": np.argsort(-(score["logistic"] * amt)),
    "boosting, by probability": np.argsort(-score["boosting"]),
    "largest amounts": np.argsort(-amt),
    "perfect list": np.argsort(-(y * 1e9 + y * amt)),
}
table = pd.DataFrame({k: judge(v) for k, v in rules.items()}).T
rand = pd.DataFrame([judge(rng.permutation(len(y))) for _ in range(200)]).mean()
table.loc["random 200 (mean of 200 draws)"] = rand
print(table.round(2).to_string())
```

| Later-day ranking at 200 reviews | Frauds found | Gross euros under full prevention |
|---|---:|---:|
| Logistic by probability | 134 | 11,461 |
| Logistic by probability times amount | 63 | 15,982 |
| Boosting by probability | 101 | 10,046 |
| Largest amounts | 0 | 0 |
| Perfect list | 200 | 26,889 |
| Random list, replay average | 0.26 | 20.59 |

The amount-aware ranking trades some fraud detections for higher flagged fraud value. Its precision is about 32%. The perfect list leaves out 11 frauds worth less than €1 in total. The random list shows why the capacity constraint matters even for a baseline. To export the amount-aware list, use its stored order from `rules`, slice the first `K` positions and select those rows from `te` with `.iloc`.

**Quick check.** The review list found 63 frauds. Which denominator gives precision, 200 or 211?

::: details Answer
Use 200, the number reviewed. Divide by 211, the number of frauds on the later day, to get recall.
:::

### Would a larger team pay for itself?

Keep the rankings fixed and call `judge(order, k)` with each capacity. The resulting table holds gross euros, so compare adjacent capacities before subtracting the extra review cost.

```python
caps = [25, 50, 100, 200, 400, 800]
curve = pd.DataFrame({name: [judge(order, k)["money saved"] for k in caps] for name, order in rules.items() if name in
                      ("logistic, by probability", "logistic, by probability x amount", "perfect list")}, index=caps)
print(curve.round(0).to_string())
```

Plot the same table. The vertical marker is the desk's current capacity. Read changes in euros between capacities from the table, since the plot spaces capacities on a logarithmic axis.

```python hide
fig, ax = plt.subplots()
ax.plot(caps, curve["perfect list"], "o--", color=C.muted, label="perfect list")
ax.plot(caps, curve["logistic, by probability x amount"], "o-", color=C.orange, label="by probability x amount")
ax.plot(caps, curve["logistic, by probability"], "o-", color=C.blue, label="by probability")
ax.axvline(200, color=C.grid, lw=2, zorder=0)
ax.set_xscale("log"); ax.set_xticks(caps, [str(c) for c in caps]); ax.minorticks_off()
ax.set_xlabel("alerts reviewed per day"); ax.set_ylabel("fraud money saved on the test day (euros)")
ax.set_title("Ranking by probability x amount saves more at every capacity")
ax.legend(); plt.show()
```

| Rule | Gross gain from 200 extra reviews | Net gain with €4 per review and full prevention |
|---|---:|---:|
| Logistic by probability times amount | €894 | €94 |
| Logistic by probability | €4,270 | €3,470 |

The extra 200 reviews cost $200\times €4=€800$. If the desk can stop only a fraction $s$ of flagged value, net benefit at capacity $K$ is $sM-cK$, where $M$ is flagged fraud value and $c$ is cost per review. A common positive prevention fraction and common review cost preserve the value ranking at a fixed capacity. Prevention that varies by transaction or response time can change the ranking.

### How uncertain is this day's result?

A [bootstrap](02-probability-by-simulation.html) draws transactions with replacement, keeping each score, amount and label together. Re-rank each draw and recalculate the first 200. The endpoints are percentiles, which mark cutoffs in those resampled outcomes.

```python
best = "logistic, by probability x amount" if table.loc["logistic, by probability x amount", "money saved"] >= table.loc["logistic, by probability", "money saved"] else "logistic, by probability"
s_best = score["logistic"] * amt if "amount" in best else score["logistic"]
boot = []
for _ in range(500):
    i = rng.integers(0, len(y), len(y))
    top = np.argsort(-s_best[i])[:K]
    ok = y[i][top] == 1
    boot.append((ok.sum(), amt[i][top][ok].sum()))
boot = np.array(boot)
print("chosen rule:", best)
print("frauds found: 95% interval", np.percentile(boot[:, 0], [2.5, 97.5]), "| money saved: 95% interval", np.percentile(boot[:, 1], [2.5, 97.5]).round(0))
```

| Amount-aware rule | Middle 95% of resampled results |
|---|---:|
| Frauds found | 50 to about 78 |
| Gross euros under full prevention | 10,769 to 22,170 |

The fitted model stays fixed, and the resampling assumes transactions within the day can be treated as separate draws. In this example, both logistic rankings were compared on the second day and the higher-value rule was chosen there. These intervals describe the chosen rule on that day under resampling. A prospective estimate needs a further test period after the choice is fixed. Two days also leave variation across days, seasons and changing fraud patterns unmeasured.

::: details Going deeper
The bootstrap first uses `i` to make a resampled array. Then `top` indexes positions **within that draw**, which may include the same original transaction more than once. Use `y[i][top]`, with both index operations, to read the matching outcomes.
:::

### What happens when you mix both days?

Freeze the rule and test it prospectively on another day before claiming repeatable savings. A resample of day two cannot provide that day.

For contrast, permute all row positions, split the permutation in half and fit the same logistic pipeline. Read the two ranking metrics first. Treat the printed precision lines as results for different lists.

```python
idx = np.random.default_rng(5).permutation(len(d))
a, b = d.iloc[idx[: len(d) // 2]], d.iloc[idx[len(d) // 2:]]
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(a[F], a["class"])
sc = m.predict_proba(b[F])[:, 1]; yb = b["class"].to_numpy()
top = np.argsort(-sc)[: K // 2]       # 100 flags for a mixed-day diagnostic, a different review budget
print(f"random split: AUC {roc_auc_score(yb, sc):.3f}, average precision {average_precision_score(yb, sc):.3f}, precision@100 {yb[top].mean():.2f}")
print(f"time split  : AUC {roc_auc_score(y, score['logistic']):.3f}, average precision {average_precision_score(y, score['logistic']):.3f}, precision@200 {table.loc['logistic, by probability', 'precision@200']:.2f}")
```

| Evaluation | AUC | Average precision | Precision at the printed capacity |
|---|---:|---:|---:|
| Random rows from both days | 0.980 | 0.760 | 0.84 at 100 |
| Train earlier, score later | 0.958 | 0.643 | 0.67 at 200 |

The mixed split can place related transactions and both days' patterns in training and evaluation. The 100 selected rows are drawn from half the rows of **both** days. The printed code comment's daily-capacity interpretation is incorrect. For an operational comparison, score an entire unseen day and apply the same 200-review rule.

::: details Memo to the head of fraud
**Pilot the amount-aware ranking with human reviewers. Keep the current staffing while you collect a longer time-ordered test.**

On the later day, the amount-aware list found 63 frauds and flagged about €15,982 of fraudulent purchases. That is about 59% of the day's fraud value. The probability-only list found 134 frauds and flagged about €11,461. The desk should track both outcomes because a missed low-value fraud can still matter to a customer.

At €4 per review and full prevention of flagged fraud, the amount-aware list would net about €15,182 that day. Within-day resampling yielded about 50 to 78 frauds and €10,769 to €22,170 in gross value. Doubling review capacity added about €94 net under the same assumptions on this day.

The trial ranked a complete day's transactions and chose the rule on that day. To test a live queue, allocate reviews as transactions arrive, measure how much timely review actually stops, and check a small sample of unflagged transactions. Track when labels arrive before setting a retraining schedule, such as a weekly review. The anonymous inputs limit the explanations a reviewer can give.
:::

## What to charge and what to say no to

For 22 to 26 hours, quote USD 1,600 to 2,600 as an assumed price for the scoring code, comparison, memo and rerunnable notebook. Keep live integration and monitoring as separate work.

Decline a promised production catch rate or automatic blocking based on this replay. Ask for several months of transactions with review times and confirmed outcomes to test the hourly queue and estimate future performance.
