---
id: "B04"
title: Who do we call first?
part: clients
weeks: "11"
hours: 16
data: [credit_default]
summary: A collections team can phone 500 clients a month. Rank the accounts by the money that is at stake, not by who is most likely to miss a payment.
client: Crédito del Valle, a small consumer lender
sector: finance
budget: 14 to 18 hours, USD 900 to 1,500 (an assumption, see the last section)
---

## The message

> **Asunto:** a quién le marcamos primero
>
> Hola. Soy Rodrigo, de cobranza. Mi equipo alcanza a llamar a unos 500 clientes al mes, no más, y la verdad no sé si estamos llamando a los correctos. Ahorita marcamos a los que según el sistema son más probables de no pagar, pero el mes pasado recuperamos poquísimo. Un compañero dice que mejor llamemos a los que más deben, y otro que hay que meterle "inteligencia artificial".
>
> Te mando la cartera completa de este mes, son 30 mil cuentas. Necesito la lista de los 500, y que me digas cuánto dinero crees que nos va a traer, porque mi director me lo va a preguntar el lunes. Si se puede, que no sea una caja negra, que mis supervisores entiendan por qué le toca a cada quien.
>
> Gracias, Rodrigo

::: details English translation
**Subject:** who we dial first

Hi. I am Rodrigo, from collections. My team can call about 500 clients a month, no more, and honestly I do not know whether we are calling the right ones. Right now we dial the ones the system says are most likely to miss a payment, but last month we recovered very little. A colleague says we should call the ones who owe the most, and another says we need to throw "artificial intelligence" at it.

I am sending the whole portfolio for this month, 30 thousand accounts. I need the list of 500, and for you to tell me how much money you think it will bring us, because my director is going to ask me on Monday. If possible, it should not be a black box, so my supervisors understand why each person is on the list.

Thanks, Rodrigo
:::

## What you have

You have one row per credit-card account from a Taiwanese bank (UCI “Default of credit card clients”). The lender and manager in the message are fictional. The April to September 2005 history includes credit limits, statements, payments and repayment status. Positive status codes count months late. The label, the outcome you want to predict, is whether the account missed the following month's payment.

Amounts are in New Taiwan dollars (NT\$). Keep that currency throughout. The file gives a portfolio snapshot with no dates by account and no record of what a call changed. Budget 14 to 18 hours and deliver by Monday morning, five working days away.

By the end you can

- estimate a probability for each account using a model that held that account out,
- check whether similar predicted probabilities match observed frequencies,
- compare four call lists under the same capacity limit,
- estimate net recovery under a stated assumption and design a way to test it.

Review [classification](07-magic-signal-background.html), [random assignment](10-experiments.html) and [credit risk](11-credit-risk.html). Run the cells in order. Start by checking whether an ID repeats, how often clients missed a payment and whether balances can be negative. In pandas, a mean of zero-or-one outcomes gives their share. `value_counts()` gives a separate count for each code.

```python
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from coursekit import load, path, sql, C, style
plt = style()

d = load("credit_default")
print(d.shape, "| clients who missed next month's payment:", f"{100 * d.default.mean():.1f}%", "| duplicated ids:", int(d.id.duplicated().sum()))
print("education codes:", d.education.value_counts().sort_index().to_dict())
print("repayment status last month:", d.pay_1.value_counts().sort_index().to_dict())
print("negative statement balances:", int((d.bill_amt1 < 0).sum()), "| mean balance:", round(d.bill_amt1.mean()))
```

**Terms for the call list.** Capacity means at most 500 distinct accounts in a month. A missed-payment probability is an estimated chance between zero and one. A held-out prediction comes from a model fitted on other accounts. The balance at stake is the latest statement balance floored at zero, since a negative balance represents a credit. Expected unpaid balance is that amount times the probability. Net recovery is any extra cash caused by calling after subtracting the cost of the calls.

There are 30,000 accounts and no duplicated IDs. The missed-payment rate is 22.1%. Look at the 590 negative balances before deciding what amount to put at risk. Treat the undocumented education codes as unknown categories when interpreting the data. Keep the raw codes for the demographic comparison and omit the entire education field, along with sex, marital status and age, from the proposed policy.

## Before you start

::: details What information will be available when the team calls?
Use features, the inputs available at decision time, such as the latest statement balance and previous payments. Reserve next month's missed-payment flag for fitting and evaluating on historical rows. Using the flag as an input is leakage, the use of information that arrives after the decision.
:::

::: details What should you do with demographic columns?
Compare the same model with and without sex, education, marital status and age. Consider the questionable codes and whether the lender can justify their use. Leaving those fields out still leaves room for bias through other inputs.
:::

::: details What money can the file support?
A missed payment tells you which accounts missed their payment. The latest positive statement balance gives you a proxy, an indirect measure of the amount at stake. Actual loss, cash already collected and extra cash caused by calling each require more evidence.
:::

::: details How do you rehearse the decision?
Use cross-validation, which rotates held-out groups called folds. Predict each account while its fold is held out. Build each 500-account list from those scores, then use the outcomes to compare lists. A later month would be needed to test how the chosen rule travels through time.
:::

## Deliverable

Before opening the solution, sketch the path from past statements to scores, from scores to a list, and from the list to the money comparison. Keep the estimated balance at stake and the assumed recovery in separate columns.

1. Prepare a CSV with 500 rows in call order. Include ID, rank, missed-payment probability, balance, expected unpaid amount and a plain reason.
2. Write a one-page memo that opens with Monday's action and gives a recovery range with its assumptions and evidence limits.
3. Compare probability, balance, expected unpaid and a random list using the same capacity and the same outcome measure.
4. Supply code that a reviewer can rerun on the source data.

Scoring (10 points):

- **2** Use held-out predictions and evaluate the money captured by each list.
- **2** Compare expected unpaid with the other rules and quantify the uncertainty.
- **2** Explain how and why you handled the demographic fields.
- **2** Work through the recovery share and call cost under several assumptions.
- **2** State the action, the single-snapshot limit and the absence of call outcomes.

## Reference solution

### Can you trust the probability enough to multiply by money?

Suppose two accounts have predicted probabilities of 20% and both pay, while two with 80% both miss. The second pair ranks above the first. Their observed rates are 0% and 100%, which differ from the assigned probabilities. With so few accounts those gaps could be chance, but the example distinguishes the two questions.

Recall [ROC AUC and calibration](07-magic-signal-background.html). AUC is the chance that a missed-payment account outranks a paying account, with a tie counting half. Calibration is agreement between predicted probabilities and observed event rates among accounts with similar scores.

Read the cell in three passes. First, the lists build column names for the six months. `util` is the fraction of the credit limit used, and `pay_ratio` scales a payment by the prior balance, flooring the divisor at one. Next, `cross_val_predict` trains on the other folds and puts held-out predictions back in original row order. `[:, 1]` takes the missed-payment probability from the two class columns.

Finally, `pd.qcut` makes ten groups of roughly equal account count, from low scores to high. `groupby` runs the two averages within each group. Compare the two columns row by row.

```python
pay = [f"pay_{i}" for i in range(1, 7)]; bill = [f"bill_amt{i}" for i in range(1, 7)]; paid = [f"pay_amt{i}" for i in range(1, 7)]
d["util"] = d.bill_amt1 / d.limit_bal
d["pay_ratio"] = d.pay_amt1 / d.bill_amt2.clip(lower=1)
base = ["limit_bal"] + pay + bill + paid + ["util", "pay_ratio"]
sens = ["sex", "education", "marriage", "age"]
y = d.default.to_numpy()
cv = StratifiedKFold(5, shuffle=True, random_state=0)
hgb = lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, random_state=0)
oof = {}
for name, cols, model in [("logistic regression", base, make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
                          ("gradient boosting", base, hgb()), ("gradient boosting + sex, age, ...", base + sens, hgb())]:
    oof[name] = cross_val_predict(model, d[cols], y, cv=cv, method="predict_proba")[:, 1]
    print(f"{name:34s} AUC {roc_auc_score(y, oof[name]):.3f}")
d["pd"] = oof["gradient boosting"]
d["bucket"] = pd.qcut(d.pd, 10, labels=False)
cal = d.groupby("bucket").agg(predicted=("pd", "mean"), missed=("default", "mean"))
print(cal.iloc[[0, 4, 7, 8, 9]].round(2).to_string())
```

| Model | ROC AUC |
|---|---:|
| Logistic regression | 0.720 |
| Gradient boosting | 0.783 |
| Gradient boosting with demographic fields | 0.784 |

Keep the boosted model with account history only. The AUC gain from the added fields is small. In the highest score group, the predicted rate is 0.69 and the observed rate is 0.71. These groups check broad calibration on this snapshot. The selected list may have a different mix of balances and probabilities, so check its totals as well.

::: details Going deeper
Logistic regression models log odds as a linear combination of inputs. The pipeline learns the input scaling inside each training fold. Gradient boosting adds small decision trees in sequence to improve the fit. The stratified split keeps roughly the same missed-payment share in each fold. These comparisons share the same folds used to choose the model, so they serve as exploratory checks rather than a fresh validation of the selected policy.
:::

### Which account gets the last call?

In a hand example, account A has an 80% chance of missing on NT\$500. Account B has a 40% chance on NT\$3,000. The expected unpaid proxy is NT\$400 for A and NT\$1,200 for B. Give B the slot if your aim is to cover the larger expected balance at stake.

Write the score as $pB$, where $p$ is the missed-payment probability and $B$ is the positive statement balance, set to zero for a credit. After the outcome is known, use $yB$, where $y$ is one for a missed payment and zero otherwise. The second quantity counts the whole positive balance when a payment is missed. It is an unpaid balance proxy, so the amount of the missed instalment or the eventual loss could differ.

In the cell, `clip(lower=0)` makes the positive balance. `nlargest` selects the highest rows for a named column. The random draw gives a reference list. Read the amount and the count side by side.

```python
d["exposure"] = d.bill_amt1.clip(lower=0)
d["expected"] = d.pd * d.exposure
d["unpaid"] = d.default * d.exposure                     # known only because this is past data
total = d.unpaid.sum()
rng = np.random.default_rng(7)
picks = {"by probability": d.nlargest(500, "pd"), "by balance": d.nlargest(500, "exposure"),
         "by expected unpaid": d.nlargest(500, "expected"), "at random": d.sample(500, random_state=1)}
tab = pd.DataFrame({k: {"clients who missed": int(v.default.sum()), "unpaid, NT$ millions": v.unpaid.sum() / 1e6,
                        "share of all unpaid": v.unpaid.sum() / total, "mean balance, NT$ thousands": v.exposure.mean() / 1e3}
                    for k, v in picks.items()}).T
print(tab.round(2).to_string())
print(f"all 30,000 accounts: unpaid NT$ {total / 1e6:.0f} million; the model expected {d.expected.sum() / 1e6:.0f} million")
top = picks["by expected unpaid"]
print(f"top 500 by expected unpaid: model expected {top.pd.sum():.0f} defaults and NT$ {top.expected.sum() / 1e6:.1f} million; actual {top.default.sum()} and {top.unpaid.sum() / 1e6:.1f}")
print("accounts chosen by both rankings:", len(set(picks["by probability"].index) & set(top.index)))
```

| Selection rule | Missed payments | Unpaid balance proxy (NT\$ million) | Share of portfolio proxy | Mean balance (NT\$ thousand) |
|---|---:|---:|---:|---:|
| Probability | 401 | 15.09 | 5% | 39.04 |
| Balance | 125 | 49.28 | 15% | 387.93 |
| Expected unpaid | 313 | 72.26 | 22% | 244.10 |
| Random draw | 106 | 5.86 | 2% | 52.68 |

This pooled out-of-fold comparison is an internal replay. Each account was scored by a model fitted on other accounts, but pooled outcomes informed the choice of model and ranking. Only 40 accounts appear on both the probability and expected-unpaid lists. The portfolio proxy totals NT\$322 million against NT\$320 million predicted. For the selected list, read the narrower check below.

| Top 500 by expected unpaid | Predicted | Observed from labels and balances |
|---|---:|---:|
| Missed payments | 309 | 313 |
| Unpaid balance proxy (NT\$ million) | 69.9 | 72.3 |

**Quick check.** Can a list find more missed payments and capture less money?

::: details Answer
Yes. Many small balances can add up to less than a smaller set of large balances. That is what happens when you compare the probability and expected-unpaid lists.
:::

### Does the selection procedure hold up on unseen accounts?

Set aside one fifth of the accounts at a time in an outer holdout. Within the remaining accounts, use inner held-out scores to choose between the two account-history models by AUC and then choose the ranking by its unpaid balance proxy. Use the same call fraction as the original list, $500/30{,}000$. This gives 400 slots in each inner comparison and 100 distinct accounts per outer test fold. Refit the chosen model on all inner accounts before scoring the outer holdout. Each call decision within an outer test fold uses a model and ranking selected without that fold's outcomes.

```python
call_fraction = 500 / len(d)
selected = []
for train_idx, hold_idx in cv.split(d, y):
    inner, held = d.iloc[train_idx], d.iloc[hold_idx].copy()
    models = {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
              "gradient boosting": hgb()}
    scores = {
        name: cross_val_predict(model, inner[base], inner.default, cv=cv, method="predict_proba")[:, 1]
        for name, model in models.items()
    }
    name = max(scores, key=lambda key: roc_auc_score(inner.default, scores[key]))
    inner = inner.assign(pd=scores[name], expected=scores[name] * inner.exposure)
    columns = ("pd", "exposure", "expected")
    rule = max(columns, key=lambda col: inner.nlargest(round(len(inner) * call_fraction), col).unpaid.sum())

    p = models[name].fit(inner[base], inner.default).predict_proba(held[base])[:, 1]
    held = held.assign(pd=p, expected=p * held.exposure)
    slots = round(len(held) * call_fraction)
    chosen = held.nlargest(slots, rule)
    assert chosen.id.nunique() == slots
    selected.append({"model": name, "ranking column": rule, "calls": slots,
                     "chosen rule": chosen.unpaid.sum() / 1e6,
                     "probability": held.nlargest(slots, "pd").unpaid.sum() / 1e6,
                     "balance": held.nlargest(slots, "exposure").unpaid.sum() / 1e6})
outer = pd.DataFrame(selected)
print(outer.round(2).to_string(index=False))
print("Total unpaid proxy (NT$ millions):", outer[["chosen rule", "probability", "balance"]].sum().round(2).to_dict())
```

All five inner comparisons selected gradient boosting and the expected-unpaid ranking. Across the five outer test lists, the selected policy captured NT\$72.28 million in unpaid balance proxy, compared with NT\$14.14 million for probability and NT\$48.67 million for balance. This evaluates the selection procedure within one portfolio at the same call fraction. It uses five 100-account lists. For a future month, freeze the policy in advance and test a single 500-account list on a later portfolio.

### How stable is the comparison?

Use a [bootstrap](02-probability-by-simulation.html), which resamples accounts with replacement. In each resample, rebuild both lists and subtract their proxy totals. Using the same resample for both lists lets you compare them under the same change in account mix.

```python
diff = []
for _ in range(300):
    s = d.iloc[rng.integers(0, len(d), len(d))]
    diff.append(s.nlargest(500, "expected").unpaid.sum() - s.nlargest(500, "pd").unpaid.sum())
lo, mid, hi = np.percentile(diff, [2.5, 50, 97.5]) / 1e6
print(f"expected-unpaid ranking minus probability ranking: NT$ {mid:.1f} million (central 95% of row resamples {lo:.1f} to {hi:.1f})")

fig, ax = plt.subplots()
samp = d.sample(6000, random_state=3)
ax.scatter(samp.pd, samp.exposure.clip(lower=1e3) / 1e3, s=4, color=C.muted, alpha=.35, label="Other accounts (sample)")
for key, col, lab in [("by probability", C.orange, "Top 500 by probability"), ("by expected unpaid", C.blue, "Top 500 by expected unpaid")]:
    ax.scatter(picks[key].pd, picks[key].exposure.clip(lower=1e3) / 1e3, s=7, color=col, label=lab)
ax.set_yscale("log"); ax.set_xlabel("Probability of missing next payment"); ax.set_ylabel("Balance at last statement (NT$ thousands, log scale)")
ax.set_title("Probability alone picks small balances"); ax.set_ylim(0.8, 8e3)
ax.legend(markerscale=2, loc="upper left", ncol=3, fontsize=8)
plt.show()
```

The original pooled lists differ by NT\$57.17 million. The median difference across resamples is NT\$56.5 million. The central 95% of resampled differences runs from NT\$50.4 to 64.0 million. In the scatter plot, compare the vertical placement of the two sets of selected accounts. The logarithmic balance axis gives equal spacing to equal ratios.

::: details Going deeper
`rng.integers` draws row positions, so `iloc` can select the same account more than once. `np.percentile` finds the lower, middle and upper cutoffs of the resulting differences. A repeated ID can take multiple slots in a resampled top 500. This is conditional row-resampling sensitivity with the original scores fixed. The outer check above uses unique IDs and refits models. Future portfolio performance needs a later snapshot, and the extra cash caused by calling needs a pilot.
:::

### What would have to happen for calls to pay off?

Incremental recovery is the extra cash collected because a call was made. Suppose the historical proxy is NT\$6,000 for two calls. At an assumed extra recovery share of 20% and NT\$100 per call, the net scenario is $0.20\times6{,}000-2\times100=1{,}000$ NT\$.

For one account with a 20% chance of missing and NT\$10,000 at stake, the expected unpaid proxy is NT\$2,000. If calling adds cash equal to an assumed 10% of that proxy, the scenario gives NT\$200 before cost and NT\$100 net at NT\$100 per call. The data estimate the missed-payment probability. The 10% recovery share is a scenario assumption.

Use $rU-nc$, where $r$ is the assumed extra recovery share, $U$ is the historical proxy among the selected accounts, $n$ is the number of calls and $c$ is the cost per call. The illustration holds $r$ fixed across rankings. In the cell, `pivot` makes one row per assumed share and one column per ranking.

```python
COST = 100                                                       # assumed NT$ per call
rows = []
for share in (0.10, 0.20, 0.30):
    for k in ["by probability", "by expected unpaid"]:
        rows.append((share, k, share * picks[k].unpaid.sum() / 1e6 - COST * 500 / 1e6))
rec = pd.DataFrame(rows, columns=["share recovered", "ranking", "net NT$ millions"]).pivot(index="share recovered", columns="ranking", values="net NT$ millions")
print(rec.round(1).to_string())
print(f"calls cost NT$ {COST * 500 / 1e6:.2f} million for 500; the lowest-ranked account has an expected unpaid balance proxy of NT$ {top.expected.min() / 1e3:.0f} thousand")

fig, ax = plt.subplots()
order = ["at random", "by probability", "by balance", "by expected unpaid"]
ax.bar(order, [picks[k].unpaid.sum() / 1e6 for k in order], color=[C.muted, C.orange, C.aqua, C.blue])
ax.set_ylabel("Unpaid balances among the 500 (NT$ millions)")
ax.set_title("Choosing by expected unpaid money finds the most")
plt.show()
```

| Assumed extra recovery share | Expected-unpaid list net (NT\$ million) | Probability list net (NT\$ million) |
|---|---:|---:|
| 10% | 7.2 | 1.5 |
| 20% | 14.4 | 3.0 |
| 30% | 21.6 | 4.5 |

The calls cost NT\$0.05 million at the assumed price. The smallest score in the selected list is about NT\$86 thousand. The chart shows the historical proxy before applying the recovery or cost assumptions.

**Quick check.** How would you estimate the share that comes from the call itself?

::: details Answer
Within a comparable pool of eligible accounts, randomly assign a no-call group, for example 100 accounts, and keep the same follow-up window in both groups. Compare average cash collected from assigned-call and no-call accounts. Payments in the no-call group tell you how much cash could arrive without contact. The historical proxy alone tells you neither group's recovery.
:::

### How does a supervisor use the list?

`apply(..., axis=1)` passes one account row at a time to `reason`. The reason gives last month's status as context and shows the two inputs to the ordering score, positive balance and predicted missed-payment probability. Rank comes from multiplying those two inputs. The boosted probability combines many account-history features. The note provides no attribution for the model's prediction.

```python
def reason(r):
    late = {-2: "no use last month", -1: "paid in full", 0: "revolving"}.get(r.pay_1, f"{int(r.pay_1)} months late")
    return f"{late}; balance NT$ {r.exposure / 1e3:,.0f}k; {100 * r.pd:.0f}% chance of missing"
call_list = top.assign(reason=top.apply(reason, axis=1)).reset_index(drop=True)
call_list.insert(0, "rank", call_list.index + 1)
call_list = call_list[["rank", "id", "pd", "exposure", "expected", "reason"]]
print(call_list.head(4).round(2).to_string(index=False))
print("repayment status among the 500:", top.pay_1.value_counts().sort_index().to_dict())
```

The first four rows are a preview. Check that the first row has rank one and the largest expected unpaid amount. The status counts show that most selected accounts were two months late. To export your full list from the notebook, use `call_list.to_csv("call_list.csv", index=False)`. The explicit rank column already provides the ordering.

::: details Memo to the client (in Spanish)
**El lunes.** Usa la lista ordenada por saldo en riesgo para un piloto. Empieza por las cuentas con mayor saldo multiplicado por probabilidad de no pagar. Reserva al azar un grupo comparable sin llamada y mide cuánto se cobra en ambos grupos durante el mismo plazo.

**Qué encontramos.** En la prueba histórica, la nueva lista concentró saldos por 72.3 millones de NT\$ en cuentas que omitieron el pago. La lista por probabilidad concentró 15.1 millones. Estas cifras usan el saldo completo del estado de cuenta como aproximación.

**Cuánto podría aportar.** Si la llamada genera cobros adicionales equivalentes al 20% de ese saldo, la nueva lista daría unos 14.4 millones de NT\$ netos y la anterior 3.0 millones. El cálculo descuenta 100 NT\$ por llamada. Con supuestos de 10% a 30%, el rango para la nueva lista es de 7.2 a 21.6 millones.

**Límites.** La prueba usa una sola cartera histórica y el pago del mes siguiente. Faltan fechas por cuenta y resultados de llamadas. Excluimos sexo, educación, estado civil y edad de la lista.
:::

::: details English version
**Monday.** Use the balance-at-risk order for a pilot. Start with accounts that rank highest by balance times chance of missing the payment. Randomly hold back a comparable no-call group and measure cash collected in both groups over the same time window.

**What the replay found.** The new list identified NT\$72.3 million in statement balances on accounts that missed a payment. The probability list identified NT\$15.1 million. These figures use full statement balances as a proxy for the money at stake.

**Possible proceeds.** At an assumed extra recovery share of 20%, the new list would net about NT\$14.4 million against NT\$3.0 million for the old list. Both deduct NT\$100 per call. At assumed shares of 10% to 30%, the new list ranges from NT\$7.2 to 21.6 million.

**Limits.** The replay uses a single historical snapshot and the following month's outcome. The file lacks account dates and call results. The list excludes sex, education, marital status and age.
:::

## What to charge and what to say no to

A fixed quote of USD 900 to 1,500 for 14 to 18 hours is an assumption based on hours and rate. Include one month's list and memo. Price a monthly refresh or a script for the team separately, and scope the call experiment with the lender.

Keep the quote tied to the evidence. Offer a range under stated recovery assumptions, omit sensitive demographic inputs and ask for a later portfolio snapshot before projecting next month's performance. A deeper model needs evidence of improved list value to justify additional work.
