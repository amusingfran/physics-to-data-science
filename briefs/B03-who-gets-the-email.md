---
id: "B03"
title: Who gets the e-mail?
part: clients
weeks: "9"
hours: 14
data: [hillstrom]
summary: A shop ran a three-way e-mail test and now wants to know which customers to mail. Decide who gets which e-mail, and say how sure you are.
client: Ridgeway Wear, an online clothing shop for men and women
sector: small business
budget: 10 to 14 hours, USD 500 to 900 (an assumption, see the last section)
---

## The message

> **Subject:** the e-mail test, what now?
>
> Hi! In the spring we tried two newsletters: one with men's clothes, one with women's, and a third of the list got nothing. Looking at my report, men's seems to win, but the money per person is tiny and I do not trust it. Before the autumn send I need to decide who gets what. Only the good customers? Men's e-mail to the men and women's to the women?
>
> An e-mail costs me about half a cent, my margin is around 40%, and the list is about 50,000 people. Tell me how much money this will make me, because I am deciding whether to keep paying for the e-mail tool.
>
> Thanks, Ben

## What you have

One file from the test: 64,000 customers, one row each. For every customer you have what was known before the e-mail (months since the last purchase, money spent in the past year, whether they bought men's or women's items, new or old customer, area, channel), which of the three groups they were randomly assigned to, and what happened in the next two weeks: did they visit the site, did they buy, how much did they spend.

The data is real. It was published in 2008 by an analyst, Kevin Hillstrom, from a test run by an online retailer; the company and the owner here are invented. The amounts are US dollars. Two warnings: there is no column for gender, only for past purchases, and there is nothing after the two-week window.

Budget: 10 to 14 hours. Deadline: 5 working days.

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

h = load("hillstrom")
h["arm"] = h.segment.map({"No E-Mail": "none", "Mens E-Mail": "mens", "Womens E-Mail": "womens"})
print(h.shape, "| missing values:", int(h.isna().sum().sum()))
print(h.zip_code.value_counts().to_dict())
print(h.arm.value_counts().to_dict())
print(h.head(3).drop(columns="segment").to_string())
```

## Before you start

::: details Was the test really random, and how would you know?
Count the three groups and compare what was known before the e-mail across them. If the groups differ before the e-mail, nothing after it can be read as an effect. Do this before computing any lift.
:::

::: details What is the outcome, and why is it awkward?
Spend, per customer, for two weeks. Almost everybody spends nothing, and the few who buy spend very different amounts. A normal-theory interval on a mean of mostly zeros deserves suspicion. Use a bootstrap and say how many buyers there are in each group.
:::

::: details What does "targeting" mean when you only know past purchases?
Ben wants men's e-mails for men. The file has no gender. It has "bought men's items" and "bought women's items", and some customers bought both. A rule built on that is a rule about purchases, not about people.
:::

::: details How many groups are you allowed to look at?
Each split by area, channel, newcomer or past spending gives a few more comparisons, and every comparison has a chance to look interesting. Decide beforehand which ones you will look at, and judge a targeting rule on customers it has not seen.
:::

::: details What does an e-mail really cost?
The tool costs half a cent per e-mail, and that is all Ben counts. Unsubscribes, people who stop opening, and the long-run effect are not in a two-week file. Say that the cost you use is the cost you can see.
:::

## Deliverable

A one-page answer for Ben plus a notebook:

1. **The decision**: who gets which e-mail, in one sentence at the top.
2. **Money**: expected extra profit per 1,000 e-mails and for the whole list, each with an interval, with margin, cost and list size written down.
3. **How sure**: what you checked (random assignment), what you could not show, and what test would settle it.
4. **A table** a non-technical person can read: group, customers, visit rate, purchase rate, spend per customer.
5. **The code**, rerunnable from the raw file.

Scoring (10 points):

- **2** Random assignment is checked before any lift is computed.
- **2** The lift in spend per customer has an interval that respects the many zeros, and is given per 1,000 e-mails in money.
- **2** Targeting is judged on customers the rule has not seen, and the verdict follows the result.
- **2** Assumptions (margin, cost, list size) are stated and the answer says what would change it.
- **2** The memo starts with the action, has no jargon, and says what is not known.

## Reference solution

Was it random? Compare the group sizes, then compare what was known before the e-mail.

```python
print("group sizes:", h.arm.value_counts().to_dict(), "| equal-split test p =", round(stats.chisquare(h.arm.value_counts()).pvalue, 2))
pre = pd.DataFrame({"recency": h.recency, "history": h.history, "mens": h.mens, "womens": h.womens, "newbie": h.newbie,
                    "urban": (h.zip_code == "Urban") * 1, "web": (h.channel == "Web") * 1})
smd = {}
for arm in ["mens", "womens"]:
    a, c = pre[h.arm == arm], pre[h.arm == "none"]
    smd[arm] = ((a.mean() - c.mean()) / np.sqrt((a.var() + c.var()) / 2)).round(3)
print(pd.DataFrame(smd).T.to_string())
print("largest standardised difference:", float(pd.DataFrame(smd).abs().to_numpy().max()))
```

The three groups look like the same people. Now the outcome table.

```python
t = h.groupby("arm").agg(customers=("spend", "size"), visit=("visit", "mean"), purchase=("conversion", "mean"), spend=("spend", "mean"), buyers=("conversion", "sum"))
t["spend_per_buyer"] = h[h.spend > 0].groupby("arm").spend.mean()
print(t.loc[["none", "mens", "womens"]].round(4).to_string())
print("share of customers who spent anything:", round(100 * (h.spend > 0).mean(), 2), "%")
```

The lift per customer, with a bootstrap interval, and a permutation test for the men's e-mail against nothing.

```python
rng = np.random.default_rng(2024)
spend = {a: h.spend[h.arm == a].to_numpy() for a in ["none", "mens", "womens"]}
def lift(arm, B=3000):
    a, c = spend[arm], spend["none"]
    d = a.mean() - c.mean()
    bs = np.array([rng.choice(a, len(a)).mean() - rng.choice(c, len(c)).mean() for _ in range(B)])
    return d, np.percentile(bs, [2.5, 97.5])
res = {arm: lift(arm) for arm in ["mens", "womens"]}
for arm, (d, ci) in res.items():
    print(f"{arm}: lift {d:.3f} dollars per customer, 95% interval {ci[0]:.3f} to {ci[1]:.3f}")
allv = np.concatenate([spend["mens"], spend["none"]])
null = [(lambda p: p[:len(spend["mens"])].mean() - p[len(spend["mens"]):].mean())(rng.permutation(allv)) for _ in range(5000)]
p_perm = (np.sum(np.abs(null) >= abs(res["mens"][0])) + 1) / (len(null) + 1)
print(f"permutation p, men's vs nothing: {p_perm:.4f} (5,000 shuffles; this is the smallest value it can give)")
dm = spend["mens"].mean() - spend["womens"].mean()
se = np.sqrt(spend["mens"].var(ddof=1) / len(spend["mens"]) + spend["womens"].var(ddof=1) / len(spend["womens"]))
print(f"men's minus women's: {dm:.3f} +- {se:.3f} (z = {dm / se:.1f})")
```

Now money. The assumptions are Ben's own: margin 40%, 0.5 cents per e-mail, a list of 50,000. Chapter 10 gets 221 dollars of profit per 1,000 e-mails because it assumes a 30% margin and one cent per e-mail, so here the margin and the cost are the assumptions that differ, and the figure is 303.

```python
MARGIN, COST, LIST = 0.40, 0.005, 50_000
money = {}
for arm, (d, ci) in res.items():
    per1000 = np.array([d, *ci]) * 1000            # extra revenue per 1,000 e-mails
    money[arm] = MARGIN * per1000 - COST * 1000      # extra profit per 1,000 e-mails
    print(f"{arm}: extra revenue {per1000[0]:.0f} dollars per 1,000 e-mails; extra profit {money[arm][0]:.0f} "
          f"(95% interval {money[arm][1]:.0f} to {money[arm][2]:.0f})")
print(f"if the margin were 20% instead: {0.2 * res['mens'][0] * 1000 - COST * 1000:.0f} dollars of profit per 1,000 men's e-mails")
print(f"whole list of {LIST:,}, men's e-mail: {LIST / 1000 * money['mens'][0]:,.0f} dollars of extra profit "
      f"(interval {LIST / 1000 * money['mens'][1]:,.0f} to {LIST / 1000 * money['mens'][2]:,.0f})")

fig, ax = plt.subplots()
for i, (arm, col) in enumerate([("mens", C.blue), ("womens", C.orange)]):
    m = money[arm]
    ax.errorbar(m[0], i, xerr=[[m[0] - m[1]], [m[2] - m[0]]], fmt="o", color=col, capsize=4)
ax.set_yticks([0, 1], ["Men's e-mail", "Women's e-mail"]); ax.set_ylim(1.5, -0.5); ax.set_xlim(0)
ax.set_xlabel("Extra profit per 1,000 e-mails (dollars, vs sending nothing)")
ax.set_title("Both e-mails pay; the men's one pays more")
plt.show()
```

Targeting. The first look: lift by what customers bought before, with its uncertainty.

```python
h["buyer"] = np.select([(h.mens == 1) & (h.womens == 1), h.mens == 1, h.womens == 1], ["bought both", "men's only", "women's only"], "neither")
def lift_se(df, arm):
    a, c = df.spend[df.arm == arm], df.spend[df.arm == "none"]
    return a.mean() - c.mean(), np.sqrt(a.var() / len(a) + c.var() / len(c))
rows = []
for k, df in h.groupby("buyer"):
    for arm in ["mens", "womens"]:
        d, s = lift_se(df, arm); rows.append((k, arm, len(df), d, s))
sub = pd.DataFrame(rows, columns=["past", "email", "n", "lift", "se"])
print(sub.pivot(index="past", columns="email", values=["lift", "se"]).round(2).to_string())
# how many subgroup lifts look "different" from the rest, across five splits, and how many would by luck
h["hist_band"] = pd.cut(h.history, [0, 100, 200, 350, 500, 1e6], labels=["<100", "100-200", "200-350", "350-500", ">500"])
hits = tests = 0
for dim in ["buyer", "newbie", "channel", "zip_code", "hist_band"]:
    for k in h[dim].dropna().unique():
        for arm in ["mens", "womens"]:
            d1, s1 = lift_se(h[h[dim] == k], arm); d0, s0 = lift_se(h[h[dim] != k], arm)
            tests += 1; hits += abs(d1 - d0) / np.hypot(s1, s0) > 1.96
print(f"{hits} of {tests} subgroup comparisons look different at 5%; luck alone would give about {0.05 * tests:.1f}")

fig, ax = plt.subplots()
y = np.arange(len(sub))
name = {"mens": "men's", "womens": "women's"}
ax.errorbar(sub.lift, y, xerr=1.96 * sub.se, fmt="none", ecolor=C.muted, capsize=3)
for arm, col in [("mens", C.blue), ("womens", C.orange)]:
    m = (sub.email == arm).to_numpy()
    ax.scatter(sub.lift[m], y[m], color=col, zorder=3, label=f"{name[arm]} e-mail")
ax.legend(loc="lower right")
ax.axvline(0, color=C.muted)
ax.set_yticks(y, [f"{p} (n={n:,})" for p, n in zip(sub.past, sub.n)]); ax.invert_yaxis()
ax.set_xlabel("Extra spend per customer (dollars), with 95% interval")
ax.set_title("Most segment intervals overlap, so segments cannot be ranked")
plt.show()
```

The honest test of a targeting rule: build it on one half of the customers, judge it on the other half, many times. Cells are past purchases times new or old. Because assignment was random, the profit of a rule can be estimated on held-out customers by counting only those whose random group matches what the rule chooses.

```python
h["profit"] = MARGIN * h.spend - COST * (h.arm != "none")
h["cell"] = h.buyer + " | " + np.where(h.newbie == 1, "new", "old")
arms = ["none", "mens", "womens"]
def best_arm(train):
    return train.groupby(["cell", "arm"]).profit.mean().unstack()[arms].idxmax(axis=1)
def policy_value(test, rule):
    chosen = test.cell.map(rule)
    return test.profit[test.arm == chosen].sum() / (len(test) / 3)      # each customer had a 1 in 3 chance of the matching group
gains, v_rule, v_mens = [], [], []
for _ in range(200):
    idx = rng.permutation(len(h)); train, test = h.iloc[idx[:32000]], h.iloc[idx[32000:]]
    rule = best_arm(train)
    v_rule.append(policy_value(test, rule)); v_mens.append(test.profit[test.arm == "mens"].mean()); gains.append(v_rule[-1] - v_mens[-1])
gains = np.array(gains)
print(f"men's e-mail to everyone: {np.mean(v_mens):.3f} dollars profit per customer; targeted rule: {np.mean(v_rule):.3f}")
print(f"rule minus men's-to-all: mean {gains.mean():.3f}, middle 90% of splits {np.percentile(gains, 5):.3f} to {np.percentile(gains, 95):.3f}; rule wins in {np.mean(gains > 0):.0%} of splits")
print(best_arm(h).to_string())

fig, ax = plt.subplots()
ax.hist(gains, bins=25, color=C.blue)
ax.axvline(0, color=C.orange)
ax.set_xlabel("Targeted rule minus men's e-mail to everyone (dollars of profit per customer, held-out half)")
ax.set_ylabel("Number of random splits")
ax.set_title("Targeting does not beat men's e-mail to everyone")
plt.show()
```

How big would a test have to be to settle a small targeting difference?

```python
sd = h.spend.std()
for delta in (0.3, 0.15):
    n = 2 * ((1.96 + 0.84) * sd / delta) ** 2
    print(f"to detect {delta} dollars per customer between two e-mails (80% power, 5%): about {n:,.0f} customers per group; the whole test had {len(h) // 3:,.0f}")
```

::: details Memo to the client
**What to do.** Send the men's e-mail to your whole list in the autumn. Do not split the list by customer type yet. Keep paying for the e-mail tool: on your numbers it pays for itself many times over. Keep a random 10% of the list as a no-e-mail group, so the next test can answer the questions this one could not.

**The money.** Assumptions: margin 40%, half a cent per e-mail, a list of 50,000. In the spring test, the men's e-mail brought in 77 cents more per customer than sending nothing (interval 50 to 106 cents). For every 1,000 e-mails that is about 770 dollars of extra sales and about 303 dollars of extra profit after the e-mail cost (interval 195 to 419). For the whole list: about 15,100 dollars of extra profit (interval 9,800 to 21,000). The women's e-mail also paid, but less: about 165 dollars of extra profit per 1,000 e-mails (interval 61 to 265). Men's beats women's by 35 cents per customer; that is likely but not certain (about 2 standard errors).

**Who gets which.** We tried to build a rule that picks the men's, the women's or no e-mail by what customers bought before and whether they are new. We judged it on customers it had not seen, 200 times. It did not beat sending the men's e-mail to everybody: on average it was 4 cents per customer worse. Some groups look like they prefer one e-mail: 4 of 32 comparisons stand out, where luck alone would give about 1.6. That is a hint, not proof, because the intervals overlap and the rule built on it did not hold up. The e-mail costs so little that even a weak response is worth sending.

**What is not known.** We see two weeks after one send. We do not know whether people unsubscribe, get tired or buy less later. The file has no gender, only past purchases, so "men's to men" cannot be done. Customers are from a retailer's test published in 2008, not yours. If your margin is 20% instead of 40%, the men's e-mail still earns about 149 dollars per 1,000 e-mails; the decision does not change. To learn about segments you need a test of roughly 40,000 customers per group for a difference of 30 cents, and far more for smaller ones.
:::

## What to charge and what to say no to

These figures are assumptions to adapt, not market facts. A first analysis of an A/B test for a small shop might take 10 to 14 hours, so about USD 500 to 900 (an assumption: hours x your rate), fixed. Offer a second, separately priced piece: designing and sizing the next test with a permanent hold-out group, which is where the segment question gets answered.

Say no to:

- **A promise about segments.** The data does not support one. Offer the test that would.
- **"How much will this make" as one number.** Always give the interval and the three assumptions that produce it.
- **Using the whole list as if it were the test.** The test customers are a sample from another company's list. Your result for Ben's list is an estimate, not a measurement.
- **Machine learning for its own sake.** A model is only worth building when it beats "mail everybody" on customers it has not seen.
