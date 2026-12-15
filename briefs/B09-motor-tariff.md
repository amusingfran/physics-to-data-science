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

Two tables. `motor_freq` has 678,013 policies, one row each, with the exposure (fraction of a year the policy was in force), the number of claims and eight rating factors: area, vehicle power, vehicle age, driver age, bonus-malus (a no-claims discount scale, 50 is the best), brand, fuel and region. `motor_sev` has one row per claim paid, with `id_pol` and the amount.

The data is real: a French motor third-party liability portfolio (freMTPL2, from OpenML, CC0). The insurer and the manager are invented. The amounts are in euros as far as the source says, and there are no dates, so no split by time is possible: you will split policies at random and say so.

Budget: 28 to 32 hours, two weeks.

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

## Before you start

::: details The two tables do not agree. Which one do you believe?
Count. Some claim rows belong to policies missing from the policy table: you cannot rate them. Among matched policies, reported claims often outnumber paid rows. A tariff prices cost, so decide on purpose which count you model, show whether the choice matters, and write it down.
:::

::: details Is a policy that lasted one week the same as one that lasted a year?
The model assumes expected claims proportional to exposure. Check it: compute claims per year of exposure by exposure band.
:::

::: details How do you model cost?
Frequency times severity: a Poisson model with log exposure as offset, and a Gamma model on amounts. Look at what a handful of huge claims do to the total before fitting.
:::

::: details Why does a random split need a sentence, and is accurate the same as fair?
There are no dates, so a random split may be optimistic by an unknown amount. And an accurate factor can still be restricted by law or judgement: list the factors and let the committee object.
:::

## Deliverable

1. **A relativities table**: for each factor, each level's multiplier relative to a reference, with a confidence interval.
2. **A one-page memo** starting with what to do, then the evidence, then what is not known.
3. **A lift chart** on policies the model did not see, and the ratio between the most and least expensive tenth of the book, with an interval.
4. **The code**, rerunnable from the two raw tables.

Scoring (10 points):

- **2** The two tables are reconciled with numbers (orphan claims, reported against paid claims) and the choice of target is justified.
- **2** The Poisson model uses exposure correctly, the proportionality assumption is checked, and overdispersion is tested against a simulated null.
- **2** Severity handles the heavy tail with a stated cap and a large-loss load.
- **2** The lift chart and its top-to-bottom ratio come from held-out policies, with an interval.
- **2** The memo starts with the action, labels prices as assumptions and says what is not known.

## Reference solution

The 195 orphan claim rows (1.3% of the money) are dropped. No policy has more paid than reported claims, but 9,117 have fewer (36,102 reported, 26,444 paid), so the target is paid claims. Exposure is capped at one year. The surprise is in the next table: policies in force under 5% of a year have 0.31 paid claims per year against 0.055 for full years, probably cancellations after a claim. An exposure band enters as a control.

```python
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

The dispersion check simulates Poisson counts from the fitted means and recomputes the Pearson statistic $\hat\phi$. With offset only, $\hat\phi = 1.74$ against a null of 1.00 (sd 0.02): mostly the exposure problem. With the band it is 1.16 (null sd 0.01), above chance but mild, so the intervals scale standard errors (quasi-Poisson). Switching the target to reported claims moves the bonus-malus 101+ relativity from 7.15 to 5.15.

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

Bonus-malus dominates (worst band 7.15 times the best). Against ages 41-50 only 18-21 is dearer (1.11), partly because bonus-malus carries age. Claims above 50,000 are 0.33% of claims and 29.9% of the money, so severity is fitted on amounts capped there and the rest returns as one flat load.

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

Now the held-out test. For each test policy the model gives expected paid claims at its true exposure times expected capped severity. The tariff rank uses the full-year exposure band, since exposure length is not something you can price on.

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

::: details Memo to the pricing manager
**What to do.** Replace the age-only tariff with a five-factor tariff: bonus-malus, driver age, vehicle age, area and fuel. Price on the relativities in the table, cap claims at 50,000 euros when estimating, and add a flat 32% large-loss load. Roll it out on new business first and watch it for a year before repricing the renewal book. Do not bring brand, vehicle power or region to the committee yet: they are in the model as controls, but I have not shown that they earn a place.

**Why.** On 136,317 policies that the model never saw, the most expensive tenth of the book cost 5.8 times the cheapest tenth per year of cover (95% interval 4.0 to 8.7). The top tenth costs 363 euros per year of capped claims against 130 on average, so a flat price subsidises it. Bonus-malus is the strongest factor: the worst band costs 7.15 times the best (interval 6.63 to 7.71). Young drivers are less of a problem than believed: only ages 18-21 are above the 41-50 reference (1.11), and ages 26-30 are the cheapest (0.53).

**Prices (assumptions).** The reference risk (area C, age 41-50, bonus-malus 50, vehicle 6-10 years, diesel) has a pure premium of about 103 euros per year. If expenses and margin take 35% of the premium, an assumption of mine, its price is about 158 euros. Multiply by the relativities for the others.

**What I do not know.** The data have no dates, so the test is a random split and may be optimistic. Short policies claim far more per year than full ones, a cancellation effect I controlled for but did not explain. 9,117 policies reported claims that were never paid, and I treated them as costing nothing. Severity hardly depends on the factors (6 of 26 intervals exclude 1). The overdispersion left after the controls is mild (1.16), and the intervals allow for it.
:::

## What to charge and what to say no to

At 28 to 32 hours, quote about USD 2,000 to 3,200 (an assumption: hours x your rate) for the tariff, the relativities table, the memo and the code. These are assumptions for the exercise, not market rates: check yours.

Say no to promising a profit or a loss ratio: the test measures separation of risks on a random split, not future results. Say no to price optimisation (how much demand falls when a price rises) because there is no demand data, and to a black-box model for the committee when a table of multipliers does the job. Ask for the legal view before using region or age, and for dates before anyone calls the result validated.
