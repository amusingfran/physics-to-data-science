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

One table of 284,807 card transactions made over two days in September 2013 by European cardholders: seconds since the first transaction (`time`), 28 anonymised numeric features from a PCA (`v1` to `v28`), the `amount`, and `class` (1 = fraud). There are 492 frauds, 0.17% of rows.

The data is real (the ULB Machine Learning Group credit-card dataset, from OpenML). The bank and the manager are invented. The features are anonymised, so you cannot explain them in business terms. Amounts are in euros as far as the source says.

Budget: 22 to 26 hours, one week and a half.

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

## Before you start

::: details What does "tested after it was built" mean when you have two days?
Train on the first day, test on the second. A random split mixes the days and lets the model see the same fraud rings and the same hours it will be tested on. Show how big the difference is.
:::

::: details What is the right metric when you can only look at 200?
Precision at 200 (how many of the 200 are fraud), the number of frauds found, and the money behind them. AUC says little when only the top of the list is ever read. Also compare with the best possible: with 211 frauds in a day and room for 200, even a perfect list cannot exceed 200.
:::

::: details Is a fraud of 2 euros worth an analyst's minute?
Probably not. Rank by expected money (probability times amount), not by probability, and compare. Say what you assume about cost per alert and the share of the money that a timely alert saves.
:::

::: details What do you do with the duplicates and the tiny training set?
Count the duplicates and say whether you kept them. With 281 frauds in the training day, a flexible model may lose to a simple one: try both.
:::

## Deliverable

1. **A scoring function** and the list of the 200 flagged transactions for the test day.
2. **A one-page memo**: what to do, expected frauds found and money saved with an interval, assumptions, what is not known.
3. **A comparison** of ranking rules at 200 a day, and a curve of money against daily capacity.
4. **The code**, rerunnable from the raw table.

Scoring (10 points):

- **2** The split is by time and a random split is shown for contrast.
- **2** Metrics fit the job: precision at 200, frauds found, money, compared with random and with the perfect list.
- **2** Ranking by expected money is compared with ranking by probability.
- **2** Uncertainty is stated for the test day.
- **2** The memo starts with the action, labels money assumptions and admits what two days cannot show.

## Reference solution

Train on day 1 (the first 86,400 seconds), test on day 2. Two models: logistic regression and gradient boosting, with the amount as a logarithm. Half of the frauds cost under 10 euros, and the duplicate rows (1,081, of which 19 frauds) are kept because nothing says they are errors. Logistic regression wins (AUC 0.958 against 0.769), as is common with 281 positives.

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

All rules are judged on 200 alerts. Assumptions: a flagged fraud is stopped and its whole amount saved, and each alert costs 4 euros of analyst time. The perfect list leaves out 11 frauds worth under 1 euro together.

```python
K, COST = 200, 4.0
def judge(order, k=K):
    top = order[:k]
    caught = y[top] == 1
    return {"frauds found": int(caught.sum()), "precision@200": caught.mean(), "money saved": amt[top][caught].sum(),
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

Ranking by probability finds the most frauds (134, precision 0.67) but saves 11,461 euros; ranking by probability times amount finds 63 frauds and saves 15,982. Flagging the largest amounts finds none: big transactions are not where the fraud is. Random picks catch 0.26 frauds a day.

```python
caps = [25, 50, 100, 200, 400, 800]
curve = pd.DataFrame({name: [judge(order, k)["money saved"] for k in caps] for name, order in rules.items() if name in
                      ("logistic, by probability", "logistic, by probability x amount", "perfect list")}, index=caps)
print(curve.round(0).to_string())
```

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

On this day, going from 200 to 400 alerts adds 894 euros for the amount-aware rule and 4,270 for the probability rule. How sure are we about one day? Resample the test day's transactions, re-rank each resample with the same scores, and look at the spread. This is only sampling noise within the day; a different day can differ more.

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

Last, the contrast the boss would ask for: the same model with a random split of both days. It looks better than it is, with AUC 0.980 against 0.958 and average precision 0.760 against 0.643 on the later day.

```python
idx = np.random.default_rng(5).permutation(len(d))
a, b = d.iloc[idx[: len(d) // 2]], d.iloc[idx[len(d) // 2:]]
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(a[F], a["class"])
sc = m.predict_proba(b[F])[:, 1]; yb = b["class"].to_numpy()
top = np.argsort(-sc)[: K // 2]       # half of the rows, so half of the daily capacity
print(f"random split: AUC {roc_auc_score(yb, sc):.3f}, average precision {average_precision_score(yb, sc):.3f}, precision@100 {yb[top].mean():.2f}")
print(f"time split  : AUC {roc_auc_score(y, score['logistic']):.3f}, average precision {average_precision_score(y, score['logistic']):.3f}, precision@200 {table.loc['logistic, by probability', 'precision@200']:.2f}")
```

::: details Memo to the head of fraud
**What to do.** Each day, score every transaction with the logistic model and flag the 200 with the highest probability times amount. Retrain it on the latest data every week and keep a small review sample of unflagged transactions to see what you miss. Do not hire for more capacity yet: a second 200 alerts would add little under this ranking.

**Why.** Trained on day 1 and tested on day 2, the list found 63 of 211 frauds and 15,982 euros of 26,889 (59% of the fraud money). Ranking by probability alone finds more frauds (134) but saves less (11,461 euros), because half of all frauds are under 10 euros. A random list saves about 21 euros. The 95% interval for the day is 50 to 78 frauds and 10,769 to 22,170 euros.

**Money (assumptions).** I assumed that a flagged fraud is stopped and its full amount saved, and that an alert costs 4 euros of analyst time. On those terms the net is about 15,182 euros on the test day. Replace both with your numbers; the ranking does not depend on them.

**What I do not know.** Two days from one month in 2013 say nothing about seasons or about how fraudsters adapt. The interval covers sampling noise within one day only. The features are anonymised, so I cannot explain a flag to an analyst. The 200 were chosen after seeing the whole day, while a live system must decide hour by hour, which I did not test. Fewer frauds found may matter to customers in ways money does not show.
:::

## What to charge and what to say no to

At 22 to 26 hours, quote about USD 1,600 to 2,600 (an assumption: hours x your rate) for the scoring code, the comparison, the memo and a rerunnable notebook. These are assumptions, not market rates.

Say no to promising a catch rate in production: two days cannot show it. Say no to an automatic block without a reviewer, and to a live system as part of this fee; that needs hourly testing, monitoring and a longer history. Ask for at least several months of data before anyone signs a number.
