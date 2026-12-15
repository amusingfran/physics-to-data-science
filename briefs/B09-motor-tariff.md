---
id: "B09"
title: A fairer motor tariff
part: clients
weeks: "18"
hours: 30
data: [motor_freq, motor_sev]
summary: A small insurer prices motor liability by driver age alone. Build a tariff from claim counts and claim amounts, and show on held-out policies that it separates cheap risks from expensive ones.
client: Aseguradora Norte, a small motor insurer
sector: finance
budget: 28 to 32 hours, USD 2,000 to 3,200 (an assumption, see the last section)
---

## The message

> **Subject:** our tariff is unfair, I think
>
> Hello. I am the pricing manager at a small motor insurer. Today we price third-party liability almost only by the age of the driver. Young drivers complain, and I suspect we lose money on customers who look harmless. We have the number of claims per policy and, separately, the amount of each claim.
>
> Can you build us a fairer tariff? I need to know which factors matter, how much each one should move the price, and some proof that it works before I take it to the committee. Please keep it explainable: the committee will not accept a black box.
>
> Regards, the pricing manager

## What you have

Would you take a change to the age-only tariff to the committee? A tariff is the set of rules used to turn policy features into prices. By the end you can reconcile the two files, model paid claim frequency and size, build a sample price, and test how well the full model ranks unseen policies. Review [joins](08-sql-1-chinook.html), [messy data](09-sql-2-messy-retail.html), [simulated checks](04-goodness-of-fit-1.html) and [decisions from risk scores](11-credit-risk.html).

The data come from freMTPL2, a French motor third-party liability portfolio (OpenML, CC0). Third-party liability pays for covered harm to others. The client is fictional and amounts are treated as euros, in line with the source. There are no dates. You have two weeks and 28 to 32 hours.

| Table | Unit of observation | What to keep straight |
|---|---|---|
| `motor_freq` | One policy | Its exposure is the fraction of a year it was in force. It has a reported claim count and rating factors, the features you might use in pricing. |
| `motor_sev` | One paid claim row | It has a policy key, `id_pol`, and a claim amount. Several rows can share a policy key. |

The rating factors are area, vehicle power, vehicle age, driver age, bonus-malus, brand, fuel and region. Bonus-malus is a claims-history scale here, with 50 the best level.

Suppose policy A ran for half a year and paid claims of €100 and €300. Policy B ran for a full year and had no paid claims. Group the claim rows by policy before joining. The portfolio has two paid claims over $0.5+1=1.5$ policy-years, or $2/1.5$ claims per policy-year. Joining raw claim rows and adding exposure would count A's half-year twice.

Run the reconciliation first. `.isin()` tests whether a claim's key appears in the policy table, and `~` reverses that test. Count matched claim rows by policy with `.groupby().size()`. A left join keeps every policy, and `fillna` supplies zero for policies without a matched paid row.

```python
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from coursekit import load, path, sql, C, style
plt = style()

f, s = load("motor_freq"), load("motor_sev")
orphan = ~s["id_pol"].isin(f["id_pol"])
print("policies:", len(f), "| claims in motor_freq:", int(f["claim_nb"].sum()), "| claim rows in motor_sev:", len(s))
print("claim rows whose policy is not in motor_freq:", int(orphan.sum()), "on", s.loc[orphan, "id_pol"].nunique(), "policies;",
      f"{100 * s.loc[orphan, 'claim_amount'].sum() / s['claim_amount'].sum():.1f}% of the money")
paid = s[~orphan].groupby("id_pol").size().rename("n_paid")
p = f.merge(paid, left_on="id_pol", right_index=True, how="left").fillna({"n_paid": 0})
p["n_paid"] = p["n_paid"].astype(int)
print("paid claim rows matched:", int(p["n_paid"].sum()), "| reported claims:", int(p["claim_nb"].sum()),
      "| policies with more paid than reported:", int((p["n_paid"] > p["claim_nb"]).sum()),
      "| policies with reported > paid:", int((p["claim_nb"] > p["n_paid"]).sum()))
print("exposure above 1 year:", int((p["exposure"] > 1).sum()), "policies, maximum", p["exposure"].max())
```

| Reconciliation item | Count or amount |
|---|---:|
| Policies | 678,013 |
| Reported claims | 36,102 |
| Paid claim rows | 26,639 |
| Paid rows without a matching policy (orphan rows) | 195 on 6 policy keys |
| Share of paid money in orphan rows | 1.3% |
| Matched paid rows | 26,444 |
| Policies with fewer paid rows than reported claims | 9,117 |
| Policies with more paid rows than reported claims | 0 |
| Exposure above one year | 1,224 policies, maximum 2.01 years |

The unmatched rows cannot be linked to rating factors. In the model, the outcome is matched paid claims because the cost file describes those payments. A reported claim without a paid row could be open, unpaid or absent from the cost file. Record the gap and test how switching the count changes the fitted factors.

## Before you start

::: details What outcome does the committee want to price?
Ask when the paid file was extracted, how open claims are tracked and whether you can recover the missing policy keys. Decide whether you want a tariff for observed payments or expected final settlement costs. With these files you can demonstrate the first.
:::

::: details Should a short policy have the same annual rate as a full-year policy?
A month provides less time at risk than a year. Start with expected counts proportional to exposure and check claims per year of exposure by duration group. A high rate on short contracts could reflect events after which customers cancel. You need dates to test that explanation.
:::

::: details How should rare, large losses enter the price?
Look at the share of cost attached to large claims. A few can move the average a lot. Agree what claim size to cap during fitting and how to restore an allowance for amounts above the cap.
:::

::: details What evidence would support a tariff change?
Ask for a later cohort of policies with sufficiently mature claims for an evaluation over time. Here you can use a random holdout, a set of policies reserved for evaluation. Ask the committee which factors are allowable and what fairness means to it. Ranking claim costs does not answer either question.
:::

::: details A small example before you commit to a method
Try one paid claim per ten policy-years at an average cost of 500 currency units. Multiplying frequency by severity gives an expected cost of 50 per policy-year. A cap limits what one large claim contributes to the fit. Keep a separate estimate of the cost above the cap when pricing the full promise.
:::

## Deliverable

For the dispersion check, divide each squared count error by its fitted mean, sum and divide by residual degrees of freedom. Simulate Poisson counts from the fitted means to obtain a conditional comparison. For severity, cap individual costs and record the excess separately. Estimate an allowance for that excess from training claims.

For each policy, reconcile its count and time at risk. Model how often it claims, then how much a claim costs. Use a holdout for the ranking test. Keep the assumptions needed to turn expected claim cost into a customer price visible.

1. Produce reference-level multipliers and confidence intervals for each fitted rating factor. Label the frequency and severity tables separately. For a log-link model, exponentiate each coefficient and both endpoints of its confidence interval. Use each model's actual reference level. Include a reference row at 1.
2. Write a one-page memo with an action, evidence and limits.
3. Plot actual and predicted cost per year by held-out tariff group and report the top-to-bottom cost ratio with an interval.
4. Include code rerunnable from both raw tables.

Score two points each for reconciling both files and choosing a target, using and checking exposure with a simulated dispersion reference, handling the size of large losses with a cap and an allowance, evaluating ranking on held-out policies with an interval, and giving the committee an actionable memo with clearly labelled assumptions.

## Reference solution

### Does a half-year imply half as many claims?

Claim frequency is the expected number of claims per year of exposure. At an annual frequency of 0.08, policies in force for 0.25, 0.5 and 1 year have expected counts of $0.08\times0.25=0.02$, $0.08\times0.5=0.04$ and $0.08\times1=0.08$ under proportional exposure. These are averages across similar policies. An individual count is an integer.

Start by capping exposure at one year and the count outcome at four, as modeling choices to document. Then bin ages, power, bonus-malus and exposure into ranges. `pd.cut` assigns each number to an interval. The seeded mask reserves policies before fitting. In the training table, compare the sum of capped paid counts divided by the sum of exposure in each band.

```python
print("exposures over a year:", (p.exposure > 1).sum())
print("policies above count cap:", (p.n_paid > 4).sum(), "excess claims:", (p.n_paid - 4).clip(lower=0).sum())
p["exposure"] = p["exposure"].clip(upper=1)
p["y"] = p["n_paid"].clip(upper=4)
p["age_b"] = pd.cut(p["driv_age"], [17, 21, 25, 30, 40, 50, 60, 70, 120], labels=["18-21", "22-25", "26-30", "31-40", "41-50", "51-60", "61-70", "71+"])
p["veh_age_b"] = pd.cut(p["veh_age"], [-1, 0, 1, 2, 5, 10, 15, 200], labels=["0", "1", "2", "3-5", "6-10", "11-15", "16+"])
p["bm_b"] = pd.cut(p["bonus_malus"], [0, 50, 60, 75, 100, 300], labels=["50", "51-60", "61-75", "76-100", "101+"])
p["pow_b"] = pd.cut(p["veh_power"], [0, 5, 7, 9, 20], labels=["<=5", "6-7", "8-9", "10+"])
p["exp_b"] = pd.cut(p["exposure"], [0, .05, .1, .25, .5, .75, .99, 1], labels=["<=0.05", "0.05-0.1", "0.1-0.25", "0.25-0.5", "0.5-0.75", "0.75-0.99", "1"])
p["area"], p["veh_brand"], p["veh_gas"], p["region"] = [p[c].astype(str) for c in ["area", "veh_brand", "veh_gas", "region"]]
# The first category of each factor is its reference level in the model: put the most common (or the cheapest) first.
for col, base in [("area", "C"), ("age_b", "41-50"), ("bm_b", "50"), ("veh_age_b", "6-10"), ("pow_b", "6-7"), ("veh_gas", "Diesel"), ("veh_brand", "B1")]:
    levels = list(p[col].astype("category").cat.categories)
    p[col] = pd.Categorical(p[col].astype(str), categories=[base] + [l for l in levels if l != base])
p["region"] = p["region"].astype("category")
test_mask = np.random.default_rng(9).random(len(p)) < 0.2
tr, te = p[~test_mask].copy(), p[test_mask].copy()
print(len(tr), len(te))
by_exp = tr.groupby("exp_b", observed=True).agg(policies=("y", "size"), claims=("y", "sum"), years=("exposure", "sum"))
by_exp["paid claims per year"] = by_exp["claims"] / by_exp["years"]
print(by_exp.round(3).to_string())
```

| Split or exposure check | Result |
|---|---:|
| Training policies | 541,696 |
| Held-out policies | 136,317 |
| Claims per year at exposure up to 0.05 years | 0.312 |
| Claims per year near one but below the full-year group | 0.075 |
| Claims per year in the full-year group | 0.055 |

Duration is associated with observed annual rates. The exposure band lets the model adjust for that association. Cancellation after a claim is one possible explanation.

::: details Going deeper
For each categorical factor, the model reports coefficients relative to a reference category, the baseline level. The category setup places chosen levels first. Where the code does not set a level explicitly, check the fitted design before labelling its table. The exposure band labelled `1` covers the rightmost interval above 0.99 and through 1. For quoting, the model evaluates that band at exactly one year.
:::

### How does the model use exposure?

Use a Poisson model for the count. It represents variation around a fitted mean count and has variance equal to that mean. Let $t_i$ be years of exposure for policy $i$, and $r_i$ its annual frequency. The model uses $\mu_i=t_i r_i$ as its expected count. Taking logs gives $\log\mu_i=\log t_i+\log r_i$. The offset is the term $\log t_i$, with its coefficient fixed at one. This performs the same multiplication by duration as in the hand calculation.

The formula string tells `glm`, the generalized linear model interface, which outcome and factors to use. The first fit uses the offset alone for exposure. The next adds an exposure band to the annual rate. The third fit changes the outcome to the capped reported count. Each keeps the other rating factors in the formula.

To check dispersion, take each squared count residual $(y_i-\mu_i)^2$, divide by its Poisson variance $\mu_i$, sum over policies, and divide by residual degrees of freedom, the number of observations minus the number of independent fitted coefficients. Here $y_i$ is the observed count used in that fit. The result is the Pearson dispersion statistic. Compare it with the statistic from simulated Poisson counts at the fitted means. Overdispersion means more spread than the model allows.

```python
rating = ('area + age_b + bm_b + veh_age_b'
          ' + pow_b + veh_gas + veh_brand + region')
pois = sm.families.Poisson()
off = lambda d: np.log(d["exposure"])
m_off = smf.glm("y ~ " + rating, tr, family=pois, offset=off(tr)).fit()
m_exp = smf.glm("y ~ exp_b + " + rating, tr, family=pois, offset=off(tr)).fit()
tr["claim_nb4"] = tr["claim_nb"].clip(upper=4)
m_rep = smf.glm("claim_nb4 ~ exp_b + " + rating, tr, family=pois, offset=off(tr)).fit()

def pearson_phi(m, d, target):
    mu = m.fittedvalues
    return float(((d[target] - mu) ** 2 / mu).sum() / m.df_resid), mu

rng = np.random.default_rng(1)
rows = []
for name, m, tgt in [("paid, offset only", m_off, "y"), ("paid, + exposure band", m_exp, "y"), ("reported, + exposure band", m_rep, "claim_nb4")]:
    phi, mu = pearson_phi(m, tr, tgt)
    null = [((rng.poisson(mu) - mu) ** 2 / mu).sum() / m.df_resid for _ in range(40)]
    rows.append({"model": name, "Pearson phi": phi, "null mean": np.mean(null), "null sd": np.std(null)})
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

| Training model | Observed dispersion | Simulated mean | Simulated standard deviation |
|---|---:|---:|---:|
| Paid, offset only for exposure | 1.735 | 1.003 | 0.017 |
| Paid, add exposure band | 1.157 | 1.003 | 0.012 |
| Reported, add exposure band | 1.133 | 0.999 | 0.008 |

Adding the band removes much of the excess. Some remains. The simulation holds fitted means fixed and never refits the model on simulated data, so read it as a dispersion diagnostic under those means. A refitted check would repeat the fit as in [Chapter 4](04-goodness-of-fit-1.html).

**Quick check.** A comparable policy runs for half the time. What does the offset alone do to its expected count?

::: details Answer
It halves the expected count. An exposure-band term can also change the annual rate when the shorter time puts the policy in a different band.
:::

### How do you read a factor multiplier?

A relativity is a multiplier relative to a reference level, holding the other model terms fixed. The coefficients are on the log-frequency scale. `np.exp` converts each coefficient and its interval endpoints to the multiplier scale. For example, if a reference annual rate is 0.08 and one factor's relativity is 1.25, the rate becomes $0.08\times1.25=0.10$.

```python
bm = lambda m: np.exp(m.params.filter(like="bm_b")).round(2).rename(lambda k: k.split("T.")[1].rstrip("]")).to_dict()
print("bonus-malus relativities, paid claims:    ", bm(m_exp))
print("bonus-malus relativities, reported claims:", bm(m_rep))
phi = pearson_phi(m_exp, tr, "y")[0]
res = smf.glm("y ~ exp_b + " + rating, tr, family=pois, offset=off(tr)).fit(scale="X2")   # quasi-Poisson: standard errors times sqrt(phi)
def table(m, key, base):
    ci = m.conf_int().filter(regex=f"^{key}\\[", axis=0)
    out = pd.DataFrame({"relativity": np.exp(m.params.filter(regex=f"^{key}\\[")), "low": np.exp(ci[0]), "high": np.exp(ci[1])})
    out.index = [i.split("T.")[1].rstrip("]") for i in out.index]
    return pd.concat({base: out.round(2)})
rel = pd.concat([table(res, "age_b", "driver age (vs 41-50)"), table(res, "bm_b", "bonus-malus (vs 50)"),
                 table(res, "veh_age_b", "vehicle age (vs 6-10)"), table(res, "veh_gas", "fuel (vs Diesel)"), table(res, "area", "area (vs C)")])
print(rel.to_string())
```

For the highest bonus-malus band, the paid-count fit gives a multiplier of 7.15, with a confidence interval from 6.63 to 7.71. The interval describes estimation uncertainty for the multiplier. The same band's multiplier falls to 5.15 when you model reported counts. The choice of count matters to the proposed tariff.

The age 18–21 frequency multiplier is 1.11 relative to ages 41–50. Ages 26–30 are lowest at 0.53. The 71+ band also has a point estimate above one, at 1.02. Its interval includes one, while the 18–21 interval excludes it. These are associations conditional on the other factors, including bonus-malus.

::: details Going deeper
`fit(scale="X2")` uses the Pearson dispersion to scale the covariance estimate. In this quasi-Poisson adjustment, standard errors are multiplied by the square root of the estimated dispersion. The mean formula stays the same. The intervals address coefficient uncertainty under this model and variance adjustment.
:::

### What should one claim cost in the model?

Severity is the expected amount per paid claim. To see what capping does, take illustrative claim amounts of €100, €300 and €900 and cap each at €500. You model €100, €300 and €500, totalling €900. The original total is €1,300, so multiplying capped costs by $1{,}300/900\approx1.44$ restores that total on this sample. This multiplier is a large-loss load. Applying it to every group assumes the same proportional allowance in every group.

Read the first lines of output as an exploratory check across all matched claims. “Money above” in that printout refers to the full amounts of claims above the threshold. The amount removed by capping is only the excess over the threshold. The severity fit and the load use claim rows joined to training policies. The Gamma model is for positive continuous amounts. Its log link expresses fitted effects as multipliers of expected capped severity.

```python
amt = s.loc[~orphan, "claim_amount"]
for cap in [10_000, 25_000, 50_000, 100_000]:
    print(f"cap {cap:>7,}: {100 * (amt > cap).mean():.2f}% of claims above, {100 * amt[amt > cap].sum() / amt.sum():.1f}% of the money above")
CAP = 50_000
sv = s[~orphan].merge(tr[["id_pol", "area", "age_b", "bm_b", "veh_age_b", "pow_b", "veh_gas"]], on="id_pol")
sv["capped"] = sv["claim_amount"].clip(upper=CAP)
m_sev = smf.glm('capped ~ area + age_b + bm_b + veh_age_b + pow_b + veh_gas',
                sv, family=sm.families.Gamma(sm.families.links.Log())).fit(scale="X2")
ci = np.exp(m_sev.conf_int()).drop("Intercept")
print("severity coefficients:", len(ci), "| intervals that exclude 1:", int(((ci[0] > 1) | (ci[1] < 1)).sum()))
print(np.exp(m_sev.params.filter(regex="^age_b\\[")).round(2).rename(lambda k: k.split("T.")[1].rstrip("]")).to_dict())
load_factor = sv["claim_amount"].sum() / sv["capped"].sum()
print(f"mean capped claim {sv['capped'].mean():.0f}, mean uncapped {sv['claim_amount'].mean():.0f}, large-loss load {100 * (load_factor - 1):.1f}%")
```

Claims above €50,000 are 0.33% of matched paid claims and account for 29.9% of their total amount before capping. In training, the mean capped claim is €1,750 and the mean uncapped claim is €2,313. The ratio computed before rounding gives a 32.2% large-loss load.

Six of 26 severity intervals exclude one. The shown multiplier for ages 18–21 is 1.40. Treat the intervals as individual comparisons, and check the large-loss allowance by group when you have enough data. The cap audit saw the whole portfolio. For a confirmatory test, choose the cap using development data and lock it before examining the next holdout.

**Quick check.** Compared with the age reference, what is the approximate pure-premium multiplier for ages 18–21 with all other factors and the load unchanged?

::: details Answer
Multiply the frequency relativity 1.11 by the severity relativity 1.40 to get about 1.55. Both models contribute, and the common load cancels in the ratio.
:::

### Does the full model rank unseen policies?

The annual pure premium is expected claims cost before expenses and margin. Multiply expected paid claims in a full year by expected capped amount per claim and by the large-loss load. For the earlier policy A, a modeled annual frequency of 0.08 and capped severity of €300 give $0.5\times0.08\times300=12$ euros of expected capped cost during its half-year of cover. The annual quote uses the full-year frequency. With an illustrative load of 1.44 and that same full-year rate, the pure premium is $0.08\times300\times1.44=34.56$ euros.

In the evaluation code, `.map()` looks up each policy's total capped losses. An unmatched lookup becomes zero. `pred_cost` uses observed policy duration to compare predictions with the actual period of cover. `tariff` instead evaluates the frequency model at a full year to rank risks for quoting. The load is common and the lift calculation stays in capped euros.

```python
cap_loss = s[~orphan].assign(capped=lambda d: d["claim_amount"].clip(upper=CAP)).groupby("id_pol")["capped"].sum()
te["loss"] = te["id_pol"].map(cap_loss).fillna(0.0)
te["pred_cost"] = m_exp.predict(te, offset=off(te)) * m_sev.predict(te)
tariff = te.assign(exp_b="1", exposure=1.0)
te["tariff"] = m_exp.predict(tariff, offset=np.zeros(len(te))) * m_sev.predict(te)   # expected capped cost per full year
te = te.sort_values("tariff")
te["decile"] = pd.qcut(te["exposure"].cumsum(), 10, labels=False)
lift = te.groupby("decile").agg(years=("exposure", "sum"), actual=("loss", "sum"), predicted=("pred_cost", "sum"))
lift["actual per year"] = lift["actual"] / lift["years"]
lift["predicted per year"] = lift["predicted"] / lift["years"]
flat = te["loss"].sum() / te["exposure"].sum()
print(lift[["actual per year", "predicted per year"]].round(1).T.to_string())
print("flat price per year:", round(flat, 1))
```

The code sorts by annual cost and uses `qcut` on cumulative exposure to form ten ordered groups. Because all exposures are positive, cumulative exposure has the same order as row rank. Quantile cuts of those row values give roughly equal policy counts. They do not guarantee roughly equal policy counts despite the chart label. Divide each group's losses and predicted costs by its own exposure, as the code does. If the committee requires equal-exposure groups, cut at fixed fractions of total exposure instead and recompute the comparison.

Read the bars as observed cost and the markers as predicted cost per year. The horizontal line is the average capped cost across the held-out policies.

```python hide
fig, ax = plt.subplots()
x = np.arange(10)
ax.bar(x, lift["actual per year"], color=C.blue, label="actual (held-out policies)")
ax.plot(x, lift["predicted per year"], "o-", color=C.orange, label="tariff prediction")
ax.axhline(flat, color=C.muted, lw=1, ls="--", label="one flat price")
ax.set_xticks(x, [str(i + 1) for i in x])
ax.set_xlabel("tenth of the book by tariff price (1 = cheapest), equal years of exposure")
ax.set_ylabel("capped claim cost per year of exposure (euros)")
ax.set_title("The tariff separates cheap from expensive risks on unseen policies")
ax.legend(); plt.show()
```

The highest-priced group cost €363.1 per year of cover in capped claims, compared with €129.7 across the holdout. That is evidence of risk separation. Compare the middle groups as well. Observed costs need not be strictly ordered and agreement with predictions can vary by group.

The denominator uses exposure capped at one year. Frequency fitting caps the number of paid claims, but the observed cost includes all matched rows after limiting the cost of each. The source has 1,224 exposures above a year. Eight policies exceed the count cap, accounting for 39 claims beyond it. That mismatch matters for calibration. Read this plot as a ranking check.

What would a simpler age-only rule do? Estimate cost per year in each training age band, map those estimates to held-out policies and compare absolute errors on the same capped cost target. Weight each prediction by its actual exposure in the prepared test table.

```python
age_training = tr.assign(cost=tr.id_pol.map(cap_loss).fillna(0))
age_totals = age_training.groupby("age_b", observed=True)[["cost", "exposure"]].sum()
age_rates = age_totals.cost / age_totals.exposure
age_cost = te.age_b.map(age_rates).astype(float) * te.exposure
assert age_cost.notna().all()
print("Mean absolute euros per policy, age only and full model:",
      (age_cost - te.loss).abs().mean(), (te.pred_cost - te.loss).abs().mean())
```

The age-only error is about €130.43 per policy and the full-model error about €128.70. Lower means less absolute error per policy. This score rewards proximity to the typical loss, which can be zero. A committee also needs a comparison of portfolio totals and group calibration before replacing its actual tariff.

To put an interval on separation, the bootstrap resamples held-out policies with replacement, retaining each policy's group, loss and exposure. Recalculate the cost per year in the top and bottom groups and divide. The final prediction fixes the reference factors in each model and multiplies by the large-loss load.

```python
rng = np.random.default_rng(3)
d = te[["decile", "loss", "exposure"]].to_numpy()
ratios = []
for _ in range(300):
    b = d[rng.integers(0, len(d), len(d))]
    top = b[b[:, 0] == 9]; bot = b[b[:, 0] == 0]
    ratios.append((top[:, 1].sum() / top[:, 2].sum()) / (bot[:, 1].sum() / bot[:, 2].sum()))
point = lift["actual per year"].iloc[9] / lift["actual per year"].iloc[0]
print(f"most expensive tenth / cheapest tenth, actual cost per year: {point:.1f}  (95% bootstrap {np.percentile(ratios, 2.5):.1f} to {np.percentile(ratios, 97.5):.1f})")
base_rate = float(m_exp.predict(tariff.iloc[:1].assign(area="C", age_b="41-50", bm_b="50", veh_age_b="6-10", pow_b="6-7", veh_gas="Diesel", veh_brand="B1", region="R24"), offset=np.zeros(1)).iloc[0]
                  * m_sev.predict(tariff.iloc[:1].assign(area="C", age_b="41-50", bm_b="50", veh_age_b="6-10", pow_b="6-7", veh_gas="Diesel")).iloc[0] * load_factor)
print(f"pure premium of the reference risk (area C, age 41-50, bonus-malus 50, vehicle 6-10, diesel): {base_rate:.0f} euros per year")
```

The top group cost 5.8 times the bottom group, with a 95% bootstrap interval from 4.0 to 8.7. The interval holds the fitted models and group assignments fixed. It does not cover model refitting, future shifts or different choices of factors.

The reference pure premium is about €103 a year, using area C, ages 41–50, bonus-malus 50, vehicle age 6–10, power band 6–7, Diesel, brand B1 and region R24. If expenses and margin together take 35% of the charged premium, the assumed price is $103/(1-0.35)\approx158$ euros. Use both sets of multipliers where applicable to reproduce prices from these models. Frequency-only multipliers would describe a tariff with constant severity.

::: details Memo to the pricing manager
**Action.** Take five candidate factors to the committee for review: bonus-malus, driver age, vehicle age, area and fuel. Refit and test that reduced tariff before using it. The model tested here also uses power, brand and region in frequency, and power in severity. If the reduced model passes review and a later test, pilot it on new business and track experience for a year before repricing renewals.

**Evidence.** In the random holdout, the highest-priced group cost 5.8 times the lowest per year of cover (95% interval 4.0 to 8.7) on capped claims. Bonus-malus had the largest frequency multiplier among the factors shown. Estimates by age are conditional on the other factors.

**Illustrative price.** The full model gives about €103 in annual claims cost for the stated reference policy, including the roughly 32% large-loss load on claims capped at €50,000. With expenses and margin assumed to take 35% of premium, the price is about €158. Price another policy using its frequency and severity predictions, with the same stated load and expense assumptions.

**Limits.** The random split cannot measure performance on later policies. The paid files omit some reported claims, and the association between shorter cover and higher annual frequency is unexplained. Ask for dated data and claim development before relying on the prices. Have the committee review fairness and allowable factors separately from predictive performance.
:::

## What to charge and what to say no to

Quote an assumed USD 2,000 to 3,200 for 28 to 32 hours covering the tariff analysis, multiplier tables, memo and code. Set the actual quote using your rate and the scope agreed with the client.

Decline a guarantee of profit or loss ratio, the proportion of premium spent on claims. The random split tests ranking in this portfolio. Price optimization also needs demand data showing how purchases respond to price. Keep the proposed tariff explainable, get a legal view before using area, region or age, and require dated evidence for a forward validation.
