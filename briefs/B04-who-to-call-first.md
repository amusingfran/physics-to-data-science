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

One table of 30,000 credit-card accounts, one row each: credit limit, six months of repayment status (-2 to 8, where positive numbers are months late), six monthly statement balances, six monthly payments, and whether the client missed the payment the following month. Demographic columns (sex, education, marital status, age) are there too.

The data is real: it comes from a bank in Taiwan, April to September 2005 (UCI "Default of credit card clients"). The company and the manager are invented. Amounts are in New Taiwan dollars (NT\$). Keep them in NT\$ and do not convert them. The file has no dates per client and no recovery data, so you cannot know what a call brings in, only what was left unpaid.

Budget: 14 to 18 hours. Deadline: Monday morning, so five working days.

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

## Before you start

::: details What does "the money at stake" mean here?
A call is worth something when the client would otherwise not pay and the amount is large. The amount that can be lost is roughly what the client owes at the last statement. Probability times balance is an expected unpaid amount. The probability alone ignores whether the client owes 500 or 500,000.
:::

::: details How do you test a ranking when you only have one month?
Predict every account with a model that has not seen it (cross-validation: each account is predicted by a model trained on the other folds). Then, because the file says who really missed the payment, add up the unpaid balances among the 500 you would have called. That is the number the director will want, and it comes from outcomes, not from the model's opinion.
:::

::: details Are there columns that should stay out?
Sex, marital status and age are in the file. A collections order built on them is hard to defend, and the codes are doubtful (education has values the documentation does not mention). Compare the model with and without them. If the gain is nothing, leave them out and say so.
:::

::: details What is missing for a real roll-out?
There are no dates per client, so the model cannot be tested forward in time. There is no data on whether a call changed anything. Both limits belong in the memo, and the second one decides how you word the money.
:::

::: details Why not just buy a bigger model?
Check what a simple model gives first. Then check whether a better model moves the answer more than the choice of ranking does. In collections, the ranking rule usually matters more than the model.
:::

## Deliverable

1. **The list**: a CSV with the 500 accounts, in order, with the probability of missing the payment, the balance, the expected unpaid amount and one plain reason per row.
2. **A one-page memo** in plain language, starting with what to do on Monday, then the expected money with its assumptions and its range, then what is not known.
3. **A comparison** of at least three rules for choosing 500 accounts (by probability, by balance, by expected unpaid amount, and at random), judged on unpaid money among the accounts chosen.
4. **The code**, rerunnable from the raw file.

Scoring (10 points):

- **2** Predictions come from models that did not see the account, and the ranking is judged by unpaid money, not only by AUC.
- **2** The ranking by expected unpaid amount is compared with probability, balance and random, with an uncertainty range.
- **2** Sensitive columns are handled on purpose and the choice is explained.
- **2** Money is stated with its assumptions (share recovered by a call, cost per call) and a range.
- **2** The memo is in plain language, starts with the action, and says what is not known (no dates, no call outcomes).

## Reference solution

First the model. Features are what the team could see on the day: limit, repayment status, balances and payments. The demographic columns are tested and then dropped. Every prediction comes from a model trained on the other four folds.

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

Now the money. The balance at the last statement is the amount that can go unpaid (negative balances are credit, counted as zero). Expected unpaid is probability times balance. Compare four ways to pick 500.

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

How sure are we that the new ranking is better? Resample the clients, re-pick 500 each time, and look at the difference in unpaid money.

```python
diff = []
for _ in range(300):
    s = d.iloc[rng.integers(0, len(d), len(d))]
    diff.append(s.nlargest(500, "expected").unpaid.sum() - s.nlargest(500, "pd").unpaid.sum())
lo, mid, hi = np.percentile(diff, [2.5, 50, 97.5]) / 1e6
print(f"expected-unpaid ranking minus probability ranking: NT$ {mid:.1f} million (95% interval {lo:.1f} to {hi:.1f})")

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

What the calls could bring in depends on something the file does not contain: the share of the unpaid money a call recovers. Show a range, not one number.

```python
COST = 100                                                       # assumed NT$ per call
rows = []
for share in (0.10, 0.20, 0.30):
    for k in ["by probability", "by expected unpaid"]:
        rows.append((share, k, share * picks[k].unpaid.sum() / 1e6 - COST * 500 / 1e6))
rec = pd.DataFrame(rows, columns=["share recovered", "ranking", "net NT$ millions"]).pivot(index="share recovered", columns="ranking", values="net NT$ millions")
print(rec.round(1).to_string())
print(f"calls cost NT$ {COST * 500 / 1e6:.2f} million for 500; the smallest account on the list is expected to leave NT$ {top.expected.min() / 1e3:.0f} thousand unpaid")

fig, ax = plt.subplots()
order = ["at random", "by probability", "by balance", "by expected unpaid"]
ax.bar(order, [picks[k].unpaid.sum() / 1e6 for k in order], color=[C.muted, C.orange, C.aqua, C.blue])
ax.set_ylabel("Unpaid balances among the 500 (NT$ millions)")
ax.set_title("Choosing by expected unpaid money finds the most")
plt.show()
```

The list itself, with a reason per row that a supervisor can read.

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

::: details Memo to the client (in Spanish)
**Qué hacer el lunes.** Llama a las 500 cuentas de la lista adjunta, en ese orden, en lugar de las 500 con mayor probabilidad. La lista multiplica la probabilidad de que cada cliente no pague por lo que debe en el último estado de cuenta. Empieza por el número 1.

**Por qué.** Con los datos de este mes, los 500 más probables deben en promedio 39 mil NT\$; los 500 de la lista nueva, 244 mil. De estos últimos, 313 sí dejaron de pagar: 72.3 millones de NT\$ sin pagar, contra 15.1 millones de la lista anterior (401 incumplimientos). Al azar serían 5.9 millones; llamando a los saldos más grandes, 49.3.

**Cuánto dinero.** El archivo dice lo que quedó sin pagar, no lo que recupera una llamada. Si recupera 20% (un supuesto), la lista nueva trae unos 14.4 millones de NT\$ y la anterior unos 3.0, ya con 100 NT\$ por llamada; con 10%, 7.2 millones; con 30%, 21.6. Dile a tu director que el 20% es una suposición, y mídelo dejando 100 cuentas sin llamar.

**Lo que no sabemos.** Probamos con una sola foto de la cartera (seis meses de historial, de abril a septiembre de 2005, y lo que pasó el mes siguiente), sin fechas por cliente. No sabemos cómo se comporta en otros meses ni si una llamada cambia quién paga. No usamos sexo, edad ni estado civil (AUC 0.784 con ellos, 0.783 sin ellos).
:::

::: details English version
**What to do on Monday.** Call the 500 accounts on the attached list, in that order, instead of the 500 with the highest probability. The list multiplies how likely each client is to miss the payment by what they owe at the last statement. Start at rank 1.

**Why.** In this month's data, the 500 most likely clients owe an average of 39 thousand NT\$; the 500 on the new list, 244 thousand. Of the latter, 313 did miss the payment: 72.3 million NT\$ unpaid, against 15.1 million for the old list (401 missed payments). At random it would be 5.9 million; calling the biggest balances, 49.3.

**How much money.** The file shows what was left unpaid, not what a call recovers. If a call recovers 20% (an assumption), the new list brings about 14.4 million NT\$ and the old one about 3.0, after 100 NT\$ per call; at 10%, 7.2 million; at 30%, 21.6. Tell your director the 20% is a guess, and measure it by leaving 100 accounts uncalled.

**What we do not know.** We tested on a single snapshot of the portfolio (six months of history, April to September 2005, and what happened the next month), with no dates per client. We do not know how it behaves in other months or whether a call changes who pays. We did not use sex, age or marital status (AUC 0.784 with them, 0.783 without).
:::

## What to charge and what to say no to

These figures are assumptions to adapt, not market facts. For a consumer lender, 14 to 18 hours is about USD 900 to 1,500 (an assumption: hours x your rate), fixed, including the list for one month and the memo. A monthly refresh could be a small fixed fee, or a script their team runs. Offer to design the group that is not called; it is the only way to learn what calls bring in.

Say no to:

- **A single number for the money.** Give the range and write the recovery share down as an assumption, with who must confirm it.
- **Using sex, age or marital status** to order the calls, even if the model improves a little.
- **"Deep learning".** The ranking rule changed the answer several times over. The model changed it by a few percent.
- **A promise that next month will look like this month.** One file without dates cannot say that.
