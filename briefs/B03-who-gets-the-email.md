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

Ben needs a rule for the autumn send and a dollar estimate he can use to decide whether to renew his e-mail tool. By the end you can:

- Check whether the recorded allocation is consistent with the test design.
- Estimate extra spend per customer and show its uncertainty.
- Convert extra spend into extra profit under stated assumptions.
- Choose a targeting rule on one group of customers and test it on a separate group.

Use [resampling from Chapter 2](02-probability-by-simulation.html), [count tests from Chapter 4](04-goodness-of-fit-1.html) and [the e-mail experiment in Chapter 10](10-experiments.html).

There is one row per customer in a real online retailer's experiment, published by Kevin Hillstrom in 2008. Ridgeway Wear and Ben are fictional. An **arm** is an assigned experimental condition. Here the arms are men's e-mail, women's e-mail and no e-mail. The no-e-mail arm is the **control**, the condition used for comparison. **Random allocation** means chance determines which arm each customer enters. Here each arm was planned to have a one-in-three assignment probability.

Before assignment the retailer knew purchase history, time since last purchase, past product types, new-customer status, area and channel. After assignment it recorded site visits, purchases and spend in US dollars over two weeks. A purchase records what someone bought, which could be for someone else. The experiment records neither customer gender nor behaviour beyond the two-week follow-up.

The budget allows 10 to 14 hours over five working days.

Run the setup and then follow the solution cells in order. `map` replaces the experiment's original labels with shorter arm names. Look for the three labels in `value_counts()` and check that the variables used to choose a message would be known before any send.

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

The table has 64,000 customers and no missing cells. The area label spelled `Surburban` comes from the source. Keep its rows together when counting by area.

## Before you start

::: details How would you audit an equal random split?
Check the assigned counts against the planned split. Compare groups on facts measured before assignment. Chance produces some differences even in a valid experiment. Verify the assignment procedure and delivery records if possible, especially if a discrepancy is large.
:::

::: details Who belongs in the spending average?
Count every assigned customer, including people who spent zero. Spending among buyers alone describes a group whose membership the message may have changed.
:::

::: details What does targeting mean here?
A targeting policy maps known customer attributes to an action. Here you can use past purchases and whether the customer is new. Ask whether the rule improves profit per eligible customer against sending the men's e-mail to everyone.
:::

::: details How many comparisons will you inspect?
Each split adds opportunities to find an apparent winner by chance. Write down the planned comparisons. Keep customers used to choose actions separate from those used to evaluate the rule.
:::

::: details Which costs can you include?
Use Ben's per-message cost and contribution margin, the fraction of extra sales he retains before e-mail cost. Ask about the fixed tool fee and any other costs before signing off on renewal. A two-week file cannot measure fatigue or long-run lost sales.
:::

Check allocation before using outcomes. Average spend over everyone assigned and compare each message with the same control. Price the extra spend, then test any targeting rule against a fixed send policy.

| If you need to know this | Use this |
|---|---|
| How uncertain is extra spend? | Resample customers within assigned arms |
| Could the observed gap occur under no effect? | Shuffle assignments under the randomization design |
| Does a tailored send improve profit? | Learn on one group and score on a held-out group |

## Deliverable

Draft a one-page answer for Ben and a notebook:

1. State who should get which e-mail in one sentence.
2. Show expected extra profit and an interval per 1,000 sends and for the list. Include margin, send cost and list size.
3. Report the allocation checks, limits of the evidence and the test you would run next.
4. Give a readable table of arm, number assigned, visit rate, purchase rate and spend per customer.
5. Supply code rerunnable from the raw file.

Scoring (10 points):

- **2** Check the assigned counts and pre-e-mail variables before estimating effects.
- **2** Include all assigned customers in spend and resampling, and convert the estimate and interval to money per 1,000 e-mails.
- **2** Compare the targeting rule against a fixed baseline on customers held aside from rule selection.
- **2** State the assumptions and explain what could change the decision.
- **2** Lead with the decision in plain language and describe what the test leaves open.

## Reference solution

### Check the allocation

How different can random groups look before the first e-mail? Suppose three arms get 9, 10 and 11 people when each was expected to get 10. The count differences are small. Pearson's chi-square from [Chapter 4](04-goodness-of-fit-1.html) adds $(O_j-E_j)^2/E_j$ over arms $j$. Here $O_j$ is the observed count and $E_j$ is the planned expected count. The example gives $(1+0+1)/10=0.2$.

Next ask whether groups differ in what you knew beforehand. A **standardized mean difference** divides the difference between means by a common spread. Suppose the two groups' average time since purchase is 6 and 5 months, with standard deviations 2 and 2 months. The difference is $(6-5)/\sqrt{(2^2+2^2)/2}=0.5$ in units of that common spread. The denominator is the square root of the average of the two group variances.

`stats.chisquare` compares the observed counts with equal counts by default. Its p-value is the reference probability of a count discrepancy at least this large under the equal split. The balance table subtracts the control's mean from each treatment mean. With a 0/1 variable such as past purchase of men's items, its mean gives a fraction of customers.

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

The equal-split p-value is 0.90. The largest absolute standardized mean difference is 0.011 among the printed variables. These checks give little reason to question the recorded split. They leave assignment logs, unmeasured variables and delivery records to separate checks.

### Keep the zero-spend customers in the average

Would higher spend per buyer mean higher spend per person on the list? Try a hand example with dollar amounts. The mailed arm records 0, 0 and 12, while the control records 0, 0 and 6. The average across everyone is $12/3=4$ for the mailed arm and $6/3=2$ for the control. The difference is $4-2=2$ dollars per customer. Subtracting the two buyer-only means would give $12-6=6$ dollars per buyer, a different measure.

The **lift** here is the absolute change from control, $\bar{x}_a-\bar{x}_0$, where $\bar{x}_a$ is mean spend across all customers assigned to the e-mail and $\bar{x}_0$ is the control mean. The same principle applies to the event rates. `groupby("arm").agg(...)` gathers one row per arm and takes the mean of the 0/1 visit and purchase columns. Buyer counts sum the purchase flags.

```python
t = h.groupby("arm").agg(customers=("spend", "size"), visit=("visit", "mean"), purchase=("conversion", "mean"), spend=("spend", "mean"), buyers=("conversion", "sum"))
t["spend_per_buyer"] = h[h.spend > 0].groupby("arm").spend.mean()
print(t.loc[["none", "mens", "womens"]].round(4).to_string())
print("share of customers who spent anything:", round(100 * (h.spend > 0).mean(), 2), "%")
```

| Arm | Assigned | Visit rate | Purchase rate | Spend per assigned customer | Buyers |
|---|---:|---:|---:|---:|---:|
| None | 21,306 | 10.62% | 0.57% | \$0.6528 | 122 |
| Men's | 21,307 | 18.28% | 1.25% | \$1.4226 | 267 |
| Women's | 21,387 | 15.14% | 0.88% | \$1.0772 | 189 |

Only 0.9% spent anything. Look at the purchase rate and the separately printed spend per buyer. For the men's message, the purchase rate is higher while buyer spend is close to control. Buyer-only figures are descriptive because the messages can affect who buys.

**Quick check.** A customer receives an e-mail and spends nothing. Where does that customer appear in the lift calculation?

::: details Answer
Their zero goes into the assigned arm's sum and they count as one person in its denominator. Both contributions matter when you estimate dollars per person you could mail.
:::

### Separate uncertainty from a test of no effect

A **bootstrap** repeatedly draws customers from the observed groups, allowing the same customer to be drawn again. From the mailed example 0, 0, 12 you could draw 0, 12, 12, giving $24/3=8$ dollars for one resampled mean. A separate draw from control gives its mean. Repeating the difference shows how sensitive the lift is to which customers appear. The percentile interval uses the central range of these resampled differences. A 95% confidence interval comes from a procedure designed to cover the true lift in about 95% of repeated studies under its assumptions.

A **permutation test** rearranges exchangeable labels under the null hypothesis, the reference claim. Here the sharp null says the men's message changes no individual's spend compared with no e-mail. Shuffle the pooled outcomes and then cut at the original arm size to simulate reallocating them. Compare the absolute observed gap with the shuffled gaps for a two-sided test. A shuffle tests no effect. The bootstrap estimates sampling variation at the observed arm distributions.

`rng.choice` samples with replacement by default. `np.percentile` gets the two bootstrap endpoints. The cell continues with the same seeded generator for the shuffles. It also subtracts women's from men's directly. A **standard error** measures how much an estimate would vary over repeated samples. For independent arms, add the estimated variances of their means and take the square root.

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

| Contrast | Extra dollars per assigned customer | Uncertainty |
|---|---:|---|
| Men's vs none | 0.770 | 95% bootstrap interval 0.500 to 1.061 |
| Women's vs none | 0.424 | 95% bootstrap interval 0.165 to 0.675 |
| Men's vs women's | 0.345 | Standard error 0.160 |

The permutation p-value prints as 0.0002. With the observed test included by the add-one rule, the smallest reportable value is $1/(5{,}000+1)$, so this run has reached its resolution.

The direct comparison is around 2.2 standard errors above zero. This gives some evidence for men's over women's, with more uncertainty than the comparison of men's against no send. The intervals against control do not provide the interval for the direct difference.

### Translate sales into profit

**Incremental spend** is extra sales relative to the no-send group. The **margin** is the share of those sales left after the cost of the goods. **Incremental profit** here subtracts the e-mail cost from that contribution. At a 40% margin, an extra \$0.02 per recipient contributes \$0.008 before the \$0.005 send cost. The net is \$0.003 per send, or \$150 for 50,000 sends before fixed costs. Apply the same arithmetic to the interval endpoints to show how uncertainty in spend carries through to profit.

For Ben, use $N(m d-c)$, with $N$ e-mails, margin $m$, absolute spend lift $d$ in dollars per customer and cost $c$ in dollars per send. With positive margin and fixed cost, apply the same calculation to each endpoint of the lift interval. Ben's assumptions are 40%, \$0.005 and a 50,000-person list.

The cell stores the point and interval endpoints in one array per arm. It scales those dollars per person to dollars per thousand, then applies margin and cost. The plot shows the point estimates with the converted intervals.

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

| Send | Extra sales per 1,000 | Extra profit per 1,000 | 95% interval for extra profit |
|---|---:|---:|---:|
| Men's | \$770 | \$303 | \$195 to \$419 |
| Women's | \$424 | \$165 | \$61 to \$265 |

At a 20% margin, men's e-mail gives about \$149 extra profit per thousand. Chapter 10's \$221 per thousand uses a 30% margin and a one-cent cost. The assumptions explain why the same study yields a different quote.

| Men's e-mail projection | Extra profit (USD) | 95% interval (USD) |
|---|---:|---:|
| Full list, 50,000 sends | 15,147 | 9,755 to 20,965 |
| Random 10% control, 45,000 sends | about 13,600 | about 8,800 to 18,900 |

Multiply the full-list figures by $45{,}000/50{,}000=0.9$ for the second row and round to the nearest hundred dollars. Both projections apply spring-test effects to Ben's autumn list. The intervals cover estimated lift under fixed cost and margin, with additional uncertainty from the new audience, season and later customer behaviour. Subtract the fixed renewal fee to assess the tool.

### Explore segments, then test the decision

Past purchases can suggest which content to try. They are separate from customer gender. `np.select` checks the “bought both” condition first so that these customers land in one group. `lift_se` uses the same all-person lift in each group and reports its standard error. `pivot` puts the two e-mails in adjacent columns for easy comparison.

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

Among past buyers of women's items only, the lifts are \$0.62 for the men's message and \$0.63 for the women's message. The sampling variation is large compared with that difference. The plotted bands are approximate 95% intervals for each lift against control. Comparing e-mails or comparing groups requires a direct contrast.

::: details Going deeper
The exploratory scan checks past purchase group, new status, channel, area and prior spend band. It compares each subgroup's lift with the lift in its complement, using the difference divided by the combined standard error. Four of 32 comparisons cross the approximate 5% cutoff. Under correctly calibrated tests and no subgroup differences, the expected count is $32\times0.05=1.6$. The comparisons overlap in people, and the scan gives no adjusted significance claim.
:::

### Estimate policy value on held-out customers

A **cell** here is a group with the same past-purchase category and new-customer status. On one half of the customers, choose the action with highest observed average profit in each cell. The other half is the **held-out group**. Its outcomes stay out of the choice and are used to score the fixed rule. For example, if the first half favors women's e-mail for customers who previously bought women's items only, keep that choice fixed while scoring the second half. **Policy value** is expected profit per eligible person under the rule, including people it would leave unmailed.

How can you score a rule that would send a different message from the one a customer actually received? The random assignment supplies a sample of matches. With three equally likely arms, each person has a one-in-three chance of receiving the rule's action. Count a matching person's profit three times to represent those random assignments. For a toy test with six people and two matches yielding \$2 and \$4, the estimate is $3(2+4)/6=3$ dollars per eligible person. A nonmatch contributes zero to the weighted sum and still counts in its denominator.

`groupby` and `unstack` make a table of mean profits by cell and arm. `idxmax(axis=1)` finds the highest-mean arm along each row. In the held-out half, `map` looks up the chosen arm, and `policy_value` multiplies the matching sum by three before dividing by the full test size. The original comparison uses the observed mean of the held-out men's arm as the baseline. The supplementary comparison scores men's-to-all with the same three-times weighting as the targeted rule on the same splits. Both weighted estimates divide by the full test size, so the two policies use the same assignment probabilities and denominator.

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
v_mens_weighted = []
mens_to_all = pd.Series("mens", index=h.cell.unique())
for _ in range(200):
    idx = rng.permutation(len(h)); train, test = h.iloc[idx[:32000]], h.iloc[idx[32000:]]
    rule = best_arm(train)
    v_rule.append(policy_value(test, rule)); v_mens.append(test.profit[test.arm == "mens"].mean()); gains.append(v_rule[-1] - v_mens[-1])
    v_mens_weighted.append(policy_value(test, mens_to_all))
gains = np.array(gains)
weighted_gains = np.array(v_rule) - np.array(v_mens_weighted)
print(f"men's e-mail to everyone: {np.mean(v_mens):.3f} dollars profit per customer; targeted rule: {np.mean(v_rule):.3f}")
print(f"rule minus men's-to-all: mean {gains.mean():.3f}, middle 90% of splits {np.percentile(gains, 5):.3f} to {np.percentile(gains, 95):.3f}; rule wins in {np.mean(gains > 0):.0%} of splits")
print(f"men's-to-all with the same weights: {np.mean(v_mens_weighted):.3f} dollars profit per customer")
print(f"common weights, rule minus men's-to-all: mean {weighted_gains.mean():.3f}, "
      f"middle 90% of splits {np.percentile(weighted_gains, 5):.3f} to {np.percentile(weighted_gains, 95):.3f}. "
      f"Rule wins in {np.mean(weighted_gains > 0):.0%} of splits")
print(best_arm(h).to_string())

fig, ax = plt.subplots()
ax.hist(gains, bins=25, color=C.blue)
ax.axvline(0, color=C.orange)
ax.set_xlabel("Targeted rule minus men's e-mail to everyone (dollars of profit per customer, held-out half)")
ax.set_ylabel("Number of random splits")
ax.set_title("Original comparison across the 200 splits")
plt.show()
```

| Held-out result across 200 splits | Original comparison | Same weights for both policies |
|---|---:|---:|
| Men's to all, profit per eligible customer | \$0.558 | \$0.557 |
| Targeted rule, profit per eligible customer | \$0.518 | \$0.518 |
| Average targeted minus men's | −\$0.040 | −\$0.040 |
| Middle 90% of split differences | −\$0.137 to +\$0.032 | −\$0.139 to +\$0.033 |
| Splits with a positive difference | 26% | 24% |

Both comparisons put targeting about four cents per eligible customer below men's-to-all on average. Profit levels and differences are rounded separately. The middle 90% describes variation across overlapping splits of the same experiment. A confidence interval for the policy difference would require accounting for the shared data.

The rule fit to all rows chooses women's only for new customers who previously bought women's items only. That printed rule has used everyone's outcomes. Its value on those same rows would overstate the evidence for targeting. The held-out comparisons give no reason to replace men's to all with this learned rule.

**Quick check.** Can you route the men's e-mail to customers identified as men by this file?

::: details Answer
The file records past purchases by product type and has no customer gender. You can test a rule based on prior purchases.
:::

### Size a follow-up experiment

**Power** is the probability of detecting a specified effect under the assumed model and test. Ben needs to choose a smallest difference worth acting on. If the noise stays the same, detecting half the difference requires about four times as many customers per arm.

The cell uses the overall spend standard deviation, `sd`, as a planning estimate of per-person noise. It computes a sample size for each of two target differences, in dollars per customer. Read `len(h) // 3` as the original test's approximate size per arm.

```python
sd = h.spend.std()
for delta in (0.3, 0.15):
    n = 2 * ((1.96 + 0.84) * sd / delta) ** 2
    print(f"to detect {delta} dollars per customer between two e-mails (80% power, 5%): about {n:,.0f} customers per group; the whole test had {len(h) // 3:,.0f}")
```

| Spend difference to detect | Planned customers per arm |
|---|---:|
| \$0.30 | 39,391 |
| \$0.15 | 157,563 |

The experiment had about 21,333 in each arm. Segment-specific comparisons generally use even fewer observations. A 10% no-send group on Ben's current list is a way to measure his overall send effect, with a separate power calculation needed for the actual split and any targeting comparison.

::: details Going deeper
For two equally sized arms, the standard error of a mean difference is approximately $s\sqrt{2/n}$, where $s$ is the common spend standard deviation and $n$ is customers per arm. Use $n=2[(1.96+0.84)s/\delta]^2$, where $\delta$ is the target difference. The two normal cutoffs come from a two-sided 5% test and 80% power. This is a planning approximation for independent rows with comparable variance in the two arms.
:::

::: details Memo to the client
**What to do.** Use the men's e-mail as the default and randomly leave 10% of your list unmailed so you can measure what happens at your shop. The tested purchase-history rule earned less on average than using the men's message for everyone.

| Spring test, per 1,000 sends | Extra profit | Estimated range |
|---|---:|---:|
| Men's | \$303 | \$195 to \$419 |
| Women's | \$165 | \$61 to \$265 |

These figures use your 40% margin and half-cent cost. For a full 50,000-person send, the men's projection is about \$15,100, with an estimated range of \$9,800 to \$21,000. With a tenth of the list unmailed, 45,000 sends are projected to yield about \$13,600, with an estimated range of \$8,800 to \$18,900. Compare that expected contribution against your fixed renewal fee.

The estimate comes from another retailer's test and covers two weeks. Your customers may respond differently. We cannot see later sales or unsubscribes. Past purchases tell us what somebody bought. A larger test designed to compare the two messages directly would give a better basis for deciding whether to target by purchase history.
:::

## What to charge and what to say no to

A fixed quote of USD 500 to 900 for 10 to 14 hours is an assumption for this analysis. Price design and sizing of the follow-up separately, including the no-send group and the decision it should inform.

- Base claims about smaller groups on a planned comparison with enough customers.
- Give a range with margin, send cost and list size whenever you quote a profit projection.
- Treat the other retailer's result as the basis of a projection and use Ben's own random comparison to measure his outcome.
- Require a targeting model to beat the fixed send rule on customers held aside before putting it into use.
