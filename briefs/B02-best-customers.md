---
id: "B02"
title: Who are our best customers, and why did sales fall?
part: clients
weeks: "8"
hours: 16
data: [online_retail]
summary: The owner thinks sales fell and wants to know which customers to protect. First check that sales really fell, then find the customers that matter.
client: Larkfield Gifts, an online gift shop
sector: small business
budget: 14 to 18 hours, USD 700 to 1,100 (an assumption, see the last section)
---

## The message

> **Subject:** sales are down, need to know who to look after
>
> Hi. I opened my sales report this morning and 2011 is below 2010, and December looks terrible. I think we lost customers, probably the good ones, to a competitor. I want to know who our best customers actually are so I can look after them, maybe send them something for Christmas. I also want to know why sales fell, and whether it is the website, the prices or what.
>
> Could you give me something I can look at every month, like a little dashboard, and one page that tells me what to do? My brother-in-law says I should use "AI" for this. I do not know. I just need to know who to call.
>
> Thanks, Dana

## What you have

Dana needs to decide whom to call before Christmas. By the end you can:

- Test a reported sales decline over matching dates and times.
- Describe registered accounts by order timing, frequency and value.
- Compare return rates for groups with comparable follow-up.
- Build and defend a call list with visible cutoffs.

A **matched window** uses the same calendar dates and time cutoff in each year. A **registered account** has a customer number that links its orders. A **cohort** groups accounts by when their first observed order occurred. **Follow-up** is the time the file lets you observe after that first order. See [retail cleaning and cohorts](09-sql-2-messy-retail.html) and [the sales definitions from B01](B01-disagreeing-spreadsheets.html) for more practice.

One row is an invoice line, with a product code, quantity, price in pounds, date and time, customer number and country. These are real UK online gift-ware sales from UCI's Online Retail II data set. The shop and owner are fictional. The 25 months in the file run from December 2009 to 9 December 2011, so the last month is partial.

Product categories, pre-discount prices, marketing spend, visits and competitor activity are unavailable. The invoice data can show which sales changed. A claim about why they changed needs other evidence.

The budget allows 14 to 18 hours. Dana needs the work within a week for the Christmas orders.

Load the data and check its last timestamp before you sum anything. `duplicated()` marks each exact repeat after its first appearance. The mean of the true/false mask from `isna()` is the fraction with missing customer numbers. Check the units of that fraction.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()

raw = load("online_retail")
print(raw.shape, raw.invoice_date.min(), "to", raw.invoice_date.max())
print("exact duplicate rows:", raw.duplicated().sum(), "| customer number missing:", round(100 * raw.customer_id.isna().mean(), 1), "%")
print("cancelled-invoice lines:", raw.invoice.str.startswith("C").sum(), "| lines with price 0 or less:", (raw.price <= 0).sum())
```

The preview shows 34,335 repeated rows and missing customer numbers on 22.8% of raw lines. The missing-line share and the missing-sales share have different denominators. Compute the latter after cleaning.

## Before you start

::: details Which comparison would you trust?
Write the start and end of both windows. Compare January through November with the same eleven months and compare December through the same time of day. The last full month and the last partial month give the owner different amounts of time to sell.
:::

::: details What counts as one sale and one order?
Keep signed merchandise amounts, remove the cross-export repeats and state the assumption you use for exact repeats within each export. Count distinct non-cancelled invoices when you measure order frequency.
:::

::: details Who can you put on a call list?
A registered account has a customer number you can follow across orders. Guest sales still count toward revenue. The missing ID shared by guest lines cannot link them to one account.
:::

::: details Which strong customers should get attention?
Ask whether Dana values past money, recent activity or frequent orders. A big buyer might order cases for resale. Confirm that with Dana. Check whether the ranking depends on one unusually good period.
:::

::: details When does a customer count as new or gone?
A first observed order near the beginning of the file might follow years of orders outside it. A long gap might be normal for seasonal buyers. Choose a visible inactivity rule for the call list and keep it separate from a claim that a customer has left.
:::

Match the sales windows before explaining changes. Track accounts by ID and count orders by invoice. Use inactivity to prioritize calls and record how threshold changes affect the list.

| If you see this | Use this |
|---|---|
| A partial final month | Same calendar dates and time cutoff across years |
| A drop among last year's top accounts | Reverse which year selects the accounts |
| Different follow-up lengths | Compare return rates at the same months since first observed purchase |

## Deliverable

Draft one e-mail with:

1. A **one-page note** that starts with what to do, then explains the sales comparison, whom to call and what remains uncertain.
2. A **dashboard sketch**, one figure with four panels, readable labels and visible coverage of the partial month.
3. A **customer list** as a CSV, with customer ID and a reason for each call.
4. The **code** to repeat the work from the raw table.

Scoring (10 points):

- **2** Match months and days in the sales comparisons and report the changes.
- **2** Quantify repeats, cancellations, non-products and guests, with the inclusion rules visible.
- **2** Define order frequency, recency and monetary value, then test how a threshold change affects the list.
- **2** Explain how selecting top customers or starting observation late can change the story.
- **2** Make each chart panel answer a question Dana asked.

## Reference solution

### Establish the sales measure

How much did Dana sell after returns? For goods lines of £40, £30 and −£10, net goods sales equal $40+30-10=60$ pounds. On a cancellation, the negative amount already carries the deduction. Keep it in the monthly sum.

Run the starter cell first. The next cell uses `drop_duplicates` across all columns, then `assign` to calculate quantity times price. The mask excludes known non-merchandise codes. The `cancel` flag lets later steps distinguish a cancelled invoice from an order. `groupby("month")` forms one total per calendar month.

```python
d = raw.drop_duplicates().assign(amount=lambda x: x.quantity * x.price)
NOT_GOODS = {"POST", "DOT", "C2", "M", "m", "D", "S", "ADJUST", "ADJUST2", "AMAZONFEE", "B", "CRUK", "TEST001", "TEST002", "BANK CHARGES"}
g = d[~d.stock_code.isin(NOT_GOODS) & ~d.stock_code.str.startswith("gift_")].copy()
g["cancel"] = g.invoice.str.startswith("C")
g["month"] = g.invoice_date.dt.to_period("M")
print(f"dropped {len(raw) - len(d)} repeated rows and {len(d) - len(g)} lines that are postage, fees or test items; {len(g)} lines left")
net = g.groupby("month").amount.sum()
print("net goods sales, all months:", round(net.sum()), "| months in table:", len(net))
```

| Cleaning check | Rows |
|---|---:|
| Raw cancelled-invoice lines | 19,494 |
| Raw lines with nonpositive price | 6,207 |
| Exact repeats removed | 34,335 |
| Postage, fees and other non-goods removed | 5,799 |
| Clean goods lines remaining | 1,027,237 |

The nonpositive-price count is a diagnostic. This solution classifies lines by code and cancellation status. B01 explains why removing exact repeats can include legitimate scans inside one sheet. Use the original invoices to resolve that uncertainty where it matters. This run gives £18,927,399 of net goods sales across the file.

### Test the change with equal windows

Compare 1 December through 9 December at 12:50 in 2010 and 2011. Suppose December 2010 brought in £100, of which £30 came in by that cutoff. Suppose the matching dates and times in 2011 brought in £36. Include guest goods sales in both totals and use registered IDs for account comparisons. The matched change is $(36/30-1)\times100=20\%$. The formula is $(S_1/S_0-1)\times100\%$, where $S_1$ is later sales and $S_0$ is earlier sales over a comparable window. The full £100 is a different comparison.

A mask combines the date comparisons with `&`. In `dec_to_date`, `cut.replace(year=y)` keeps the same month, day and time in the earlier year. The January–November sums use month labels as slice endpoints. Predict which comparisons will show a decline before running the cell.

```python
cut = pd.Timestamp("2011-12-09 12:50")                       # last moment in the file
year = lambda y: g.amount[g.invoice_date.dt.year == y].sum()
dec_to_date = lambda y: g.amount[(g.invoice_date >= f"{y}-12-01") & (g.invoice_date <= cut.replace(year=y))].sum()
cmp = pd.Series({
    "calendar 2011 vs 2010": year(2011) / year(2010) - 1,
    "last month vs month before": net["2011-12"] / net["2011-11"] - 1,
    "Jan-Nov 2011 vs Jan-Nov 2010": net["2011-01":"2011-11"].sum() / net["2010-01":"2010-11"].sum() - 1,
    "1-9 Dec 2011 vs 1-9 Dec 2010": dec_to_date(2011) / dec_to_date(2010) - 1})
print((100 * cmp).round(1).to_string())
print("In 2010, December was", round(100 * net["2010-12"] / net["2010-11"]), "% of November")

fig, ax = plt.subplots()
ax.barh(cmp.index[::-1], 100 * cmp.values[::-1], color=[C.blue if v > 0 else C.orange for v in cmp.values[::-1]])
ax.axvline(0, color=C.muted)
ax.set_xlabel("Change in net sales (%)")
ax.set_title("Sales only fall when the comparison is unfair")
plt.show()
```

| Comparison | Net goods sales change |
|---|---:|
| Calendar 2011 to date vs calendar 2010 | −1.3% |
| Partial December 2011 vs full November 2011 | −69.1% |
| January–November 2011 vs the same months of 2010 | +2.3% |
| December through the matched cutoff | +18.2% |

Use the matched comparisons to answer the client. November and December differ even when both are complete. December 2010 brought in 54% of that November's total.

**Quick check.** Which result belongs in the note if Dana asks about completed months in 2011?

::: details Answer
Use the January–November change of +2.3%. Put December through the matched cutoff on a separate line.
:::

Use the next cell to ask a narrower question about a possible full December. It takes the share of each past December earned by the cutoff, then divides this December's partial total by each share. In the hand example, applying last year's share gives $36/(30/100)=120$ pounds for the full month.

```python
share_by_day9 = {y: dec_to_date(y) / net[f"{y}-12"] for y in (2009, 2010)}
print({y: round(float(v), 2) for y, v in share_by_day9.items()})
lo, hi = [dec_to_date(2011) / v for v in sorted(share_by_day9.values(), reverse=True)]
print(f"if December 2011 follows those years, it ends near {lo / 1e6:.2f} to {hi / 1e6:.2f} million, against {net['2010-12'] / 1e6:.2f} million in 2010")
```

::: details Going deeper
The prior shares round to 0.46 for 2009 and 0.49 for 2010. Using those years as scenarios gives about £0.90 to £0.96 million, compared with £0.76 million in December 2010. Both scenarios reuse past timing patterns. With two past Decembers, the range has no measured probability of containing the eventual total.
:::

### Turn orders into account measures

**RFM** combines recency, frequency and monetary value. Recency is time since the latest qualifying purchase. Frequency counts non-cancelled invoices, and money is net goods sales after signed cancellations.

Suppose an account has two lines on invoice A worth £20 and £30, one line on B worth £40 and a £10 cancellation. Frequency is two orders and net money is $20+30+40-10=80$ pounds. Use the latest date of A and B to compute elapsed time before the reporting date.

Filter to rows with a customer number and use `.nunique()` to count distinct invoices. `.max()` finds the last qualifying timestamp. Pandas `.dt.days` keeps whole elapsed days as of 10 December 2011. The spending-share denominator is net goods sales of ranked registered accounts with at least one qualifying order. Here a qualifying order is a non-cancelled invoice with a goods line.

```python
known = g[g.customer_id.notna()]
orders = known[~known.cancel].groupby("customer_id").invoice.nunique()
rfm = pd.DataFrame({"orders": orders, "money": known.groupby("customer_id").amount.sum(),
                    "last": known[~known.cancel].groupby("customer_id").invoice_date.max()}).dropna()
rfm["days_since"] = (pd.Timestamp("2011-12-10") - rfm["last"]).dt.days
guest_share = g[~g.cancel & g.customer_id.isna()].amount.sum() / g[~g.cancel].amount.sum()
s = rfm.money.sort_values(ascending=False)
print(f"{len(rfm)} registered customers; guests are {100 * guest_share:.1f}% of goods sales")
print("share of ranked accounts’ net goods sales from the top 1% / 10% / 20%:", [round(float(s.head(int(len(s) * p)).sum() / s.sum()), 2) for p in (.01, .1, .2)])
print(f"{100 * (rfm.orders == 1).mean():.0f}% of customers ordered once and bring {100 * rfm.money[rfm.orders == 1].sum() / rfm.money.sum():.1f}% of the money")
print(rfm.loc[s.index[:3], ["orders", "money", "days_since"]].round(0).to_string())
```

The solution can rank 5,853 registered customers with a qualifying order. Guests contribute 13.1% of non-cancelled goods sales.

| Ranked registered accounts | Share of ranked accounts’ net goods sales |
|---|---:|
| Highest-spending 1% | 31% |
| Highest-spending 10% | 63% |
| Highest-spending 20% | 77% |
| Ordered once, 28% of accounts | 3.3% |

Look at the three account rows under the shares. The order counts put their high spending in context. Large quantities could reflect resale, which Dana can check from account records.

### Decide who is due a call

An account with six orders and `days_since` of 90 is core under this rule. At 91 days with the same order count, it moves to lapsing regulars. **Churn** means loss of a customer under a specified inactivity rule. This list marks accounts worth contacting and cannot establish permanent loss.

`apply(segment, axis=1)` sends an account row to the function. Read the tests as at most 90 whole days for recent and at least six orders for regular. The next loop changes one cutoff at a time. Look at how much work the alternative lists would create.

```python
def segment(r, recent=90, regular=6):
    if r.days_since <= recent:
        return "Core (recent, regular)" if r.orders >= regular else "Recent, not yet regular"
    return "Lapsing regulars" if r.orders >= regular else "Gone or one-off"
rfm["segment"] = rfm.apply(segment, axis=1)
seg = rfm.groupby("segment").agg(customers=("money", "size"), money=("money", "sum"), avg_money=("money", "mean"))
seg["share_of_money"] = (seg.money / seg.money.sum()).round(2)
print(seg.round(0).assign(share_of_money=seg.share_of_money).to_string())
for rec, reg in [(60, 6), (120, 6), (90, 4), (90, 10)]:
    alt = rfm.apply(segment, axis=1, recent=rec, regular=reg)
    print(f"recent={rec}, regular={reg}: lapsing regulars = {(alt == 'Lapsing regulars').sum()} customers, {rfm.money[alt == 'Lapsing regulars'].sum() / rfm.money.sum():.0%} of money")

fig, ax = plt.subplots()
order = ["Core (recent, regular)", "Lapsing regulars", "Recent, not yet regular", "Gone or one-off"]
w = 0.38
ax.barh(np.arange(4) + w / 2, 100 * seg.loc[order, "customers"] / len(rfm), w, color=C.blue, label="Share of customers")
ax.barh(np.arange(4) - w / 2, 100 * seg.loc[order, "share_of_money"], w, color=C.orange, label="Share of money")
ax.set_yticks(range(4), order); ax.invert_yaxis(); ax.set_xlabel("Percent of registered customers or of their money")
ax.set_title("A quarter of the customers bring most of the money")
ax.legend()
plt.show()
```

The core group contains 1,406 accounts and contributes 73% of net goods sales among ranked registered accounts with a qualifying order. Lapsing regulars contribute 8%, a share based on past spending.

| Recent within | Minimum orders | Lapsing accounts | Share of ranked accounts’ net goods sales | Change from the 90-day, six-order list |
|---:|---:|---:|---:|---|
| 90 days | 6 | 380 | 8% | Baseline |
| 60 days | 6 | 530 | 12% | 150 added |
| 120 days | 6 | 297 | 7% | 83 removed |
| 90 days | 4 | 773 | 12% | 393 added |
| 90 days | 10 | 124 | 5% | 256 removed |

Choose the list size for the calling capacity and the shop's normal gaps between orders. The chart labels “Gone or one-off” based on the cutoffs. Read that label as older and below the qualifying order count.

### Ask what changed within the matched months

Use account IDs to separate activity present in both windows from activity seen in only one. Suppose accounts A and B contribute £70 and £30 in the first window, while A and C contribute £60 and £45 in the second. A accounts for −£10 of change, B's absence for −£30 and C's appearance for +£45. Their sum is +£5. C could have shopped before the first window.

`index.isin` finds account IDs present in the other year's grouped totals. `reindex` then puts the same selected accounts into both years, and `fillna(0)` gives absent accounts zero observed spend for that comparison. Here presence is based on any goods line, including cancelled invoices. The cohort panel later uses non-cancelled orders to define activity.

```python
win = lambda y: known[(known.invoice_date >= f"{y}-01-01") & (known.invoice_date < f"{y}-12-01")].groupby("customer_id").amount.sum()
r10, r11 = win(2010), win(2011)
kept, lost = r10[r10.index.isin(r11.index)].sum(), r10[~r10.index.isin(r11.index)].sum()
kept11, new = r11[r11.index.isin(r10.index)].sum(), r11[~r11.index.isin(r10.index)].sum()
guests = lambda y: g.amount[(g.invoice_date >= f"{y}-01-01") & (g.invoice_date < f"{y}-12-01") & g.customer_id.isna()].sum()
print(f"registered, Jan-Nov: 2010 {r10.sum() / 1e6:.2f} M, 2011 {r11.sum() / 1e6:.2f} M ({100 * (r11.sum() / r10.sum() - 1):.1f}%)")
print(f"guests, Jan-Nov: 2010 {guests(2010) / 1e6:.2f} M, 2011 {guests(2011) / 1e6:.2f} M ({100 * (guests(2011) / guests(2010) - 1):.0f}%)")
print(f"accounts present in both windows: net goods sales of {kept / 1e6:.2f} M in 2010 and {kept11 / 1e6:.2f} M in 2011 ({100 * (kept11 / kept - 1):.1f}%)")
print(f"accounts present only in 2010: {lost / 1e6:.2f} M in net goods sales. Present only in 2011: {new / 1e6:.2f} M")
top10 = r10.nlargest(len(r10) // 10).index
top11 = r11.nlargest(len(r11) // 10).index
print(f"top tenth of 2010: spent {r10[top10].sum() / 1e6:.2f} M, then {r11.reindex(top10).fillna(0).sum() / 1e6:.2f} M in 2011")
print(f"top tenth of 2011: spent {r11[top11].sum() / 1e6:.2f} M, but {r10.reindex(top11).fillna(0).sum() / 1e6:.2f} M in 2010")
```

| January–November | 2010 | 2011 |
|---|---:|---:|
| Registered accounts | £7.43m | £7.38m |
| Guest lines | £0.94m | £1.19m |
| Accounts present in both windows | £6.39m | £6.01m |
| Accounts present in one window only | £1.05m | £1.37m |

Registered net goods sales slipped 0.7% as guest net goods sales grew 27%. Net goods sales from accounts present in both windows fell 5.9%. An account seen in only one window might have ordered before or after it. Activity with missing IDs gives you no way to track a move between guest and registered purchases.

| Accounts selected by | 2010 sales | 2011 sales |
|---|---:|---:|
| Top tenth in 2010 | £4.36m | £3.68m |
| Top tenth in 2011 | £3.55m | £4.40m |

**Regression to the mean** is the tendency for extreme observations selected partly for noise to be less extreme on repeat measurement. The group selected in 2010 spent about 16% less in 2011. The group selected in 2011 had spent about 19% less in 2010. Real changes in large orders may also contribute. The table cannot tell you which individual accounts left.

### Track returns by time since first observed order

A **cohort** groups accounts by a common starting period, here the quarter of first observed order. **Retention** here is the share of that cohort who order in a particular later month. If a cohort has four customers and two order in month one, its month-one retention is $2/4=50\%$. An account can contribute in month three after skipping months one and two.

`drop_duplicates` keeps one customer-month pair. Subtract the first observed month from each active month to get age `k`. `unstack()` puts those ages in columns. Divide each row by its month-zero cohort size and follow the same age across cohorts.

```python
first = known[~known.cancel].groupby("customer_id").month.min()
act = known[~known.cancel][["customer_id", "month"]].drop_duplicates()
act["k"] = (act.month - act.customer_id.map(first)).apply(lambda x: x.n)
act["cohort"] = act.customer_id.map(first).dt.asfreq("Q")
ret = act.groupby(["cohort", "k"]).customer_id.nunique().unstack()
ret = ret.div(ret[0], axis=0).loc["2010Q1":"2011Q1", 1:8]
size = act[act.k == 0].groupby("cohort").size().loc["2010Q1":"2011Q1"]
print((100 * ret).round(0).astype(int).to_string())
print("cohort sizes:", size.tolist())
print("average monthly return rate, months 1-8:", round(100 * ret.to_numpy().mean(), 1), "%")
```

The first value, 21% for 2010 Q1 at month one, is the rounded share who ordered one month after their own first observed order. Across the displayed cells the unweighted average is 18.0%. The quarter sizes differ, so that average gives each cell equal weight, regardless of its customer count.

The displayed cohorts have complete calendar follow-up through month eight for this file. The start of observation still hides earlier histories, and the Q4 cohort starts during the Christmas period. Compare these rates as descriptions of return timing under those conditions.

**Quick check.** If an account misses month two, is it lost?

::: details Answer
The month-two cell only records whether the account ordered that month. It can return later, and the file may end before its next purchase.
:::

### Show the evidence and export the call list

Use the dashboard sketch to answer four questions. Look for when sales changed, how many registered accounts ordered, when cohorts came back and how much spending the largest accounts represent.

::: details Going deeper
`plt.subplots(2, 2)` gives a grid of axes. Hollow December markers flag the same partial period on both the net sales and registered-customer panels. The retention image uses an age-by-cohort grid. In the concentration panel, `cumsum()` adds each next account's money in rank order.
:::

```python
act_c = known[~known.cancel].groupby(["month"]).customer_id.nunique()
fig, axs = plt.subplots(2, 2, figsize=(10.5, 6.2))
ax = axs[0, 0]
for yr, col in [(2010, C.blue), (2011, C.orange)]:
    sy = net[net.index.year == yr]
    ax.plot(sy.index.month, sy / 1e3, color=col, marker="o", ms=4, label=str(yr))
ax.plot(12, net["2011-12"] / 1e3, "o", mfc="white", color=C.orange)
ax.set_title("1. Net sales by month"); ax.set_xlabel("Month (Dec 2011: 9 days)"); ax.set_ylabel("Thousand pounds"); ax.set_ylim(0); ax.legend()
ax = axs[0, 1]
for yr, col in [(2010, C.blue), (2011, C.orange)]:
    sy = act_c[act_c.index.year == yr]
    ax.plot(sy.index.month, sy, color=col, marker="o", ms=4, label=str(yr))
ax.plot(12, act_c["2011-12"], "o", mfc="white", color=C.orange)
ax.set_title("2. Customers who ordered"); ax.set_xlabel("Month (Dec 2011: 9 days)"); ax.set_ylabel("Registered customers"); ax.set_ylim(0); ax.legend()
ax = axs[1, 0]
im = ax.imshow(100 * ret.to_numpy(), cmap="Blues", vmin=0, vmax=30, aspect="auto")
ax.set_yticks(range(len(ret)), [str(i) for i in ret.index]); ax.set_xticks(range(8), range(1, 9)); ax.grid(False)
for i in range(ret.shape[0]):
    for j in range(8):
        ax.text(j, i, f"{100 * ret.iloc[i, j]:.0f}", ha="center", va="center", fontsize=8, color="white" if ret.iloc[i, j] > 0.2 else C.ink)
ax.set_title("3. Who comes back (% of cohort)"); ax.set_xlabel("Months after first order"); ax.set_ylabel("First-order quarter")
ax = axs[1, 1]
cum = 100 * s.cumsum().to_numpy() / s.sum()
ax.plot(100 * np.arange(1, len(s) + 1) / len(s), cum, color=C.blue)
ax.set_title("4. Few customers, most of the money"); ax.set_xlabel("Customers, biggest first (%)"); ax.set_ylabel("Cumulative share of money (%)")
fig.suptitle("Dashboard sketch: sales are level, the base is concentrated", fontweight="bold", x=0.01, ha="left")
plt.show()
```

Both December 2011 points cover only the transactions recorded through 12:50 on the ninth.

For the list, filter the account table to lapsing regulars and sort by net money, largest first. The reason field converts the order count and days since last order to text Dana can read. Keep the customer ID when you save the CSV so she can locate each account.

```python
lapsing = rfm[rfm.segment == "Lapsing regulars"].sort_values("money", ascending=False)
lapsing = lapsing.assign(reason=lambda x: "ordered " + x.orders.astype(int).astype(str) + " times, last " + x.days_since.astype(str) + " days ago")
print(len(lapsing), "customers;", f"{lapsing.money.sum() / 1e6:.2f} M of past sales;", "top 20 hold", f"{lapsing.money.head(20).sum() / 1e6:.2f} M")
print(lapsing[["money", "reason"]].head(4).round(0).to_string())
```

Start with the top 20, which account for £0.41 million of the lapsing group's £1.37 million in past sales. That money shows the size of the relationships. It gives no estimate of revenue gained by making the calls.

::: details Memo to the client
**What to do.** Call the 20 biggest regular customers who have gone quiet. Use the rest of the list as time allows. Refresh the report when you have a complete December.

| Matched comparison | Change in goods sales after returns |
|---|---:|
| January–November vs the same months last year | +2.3% |
| Early December through the same cutoff last year | +18.2% |

December in this file stops on the ninth. January through November grew overall because guest net goods sales grew. Over those months, spending on registered accounts fell 0.7%. We need more evidence to say why.

Start with people who ordered at least six times but last ordered more than 90 days ago. The list has 380 accounts. Ask the largest buyers about their usual order schedule and whether they buy for resale. A different gap or order minimum changes the list.

The invoices do not tell us whether customers tried a competitor, had trouble on the website or reacted to prices. We can see when an account first appears in the file. Some of those accounts may have shopped with you before.
:::

## What to charge and what to say no to

Allow 14 to 18 hours and use USD 700 to 1,100 as an assumed fixed quote for cleaning, comparisons, the list, the dashboard sketch and the note. Agree on a separate price for a monthly refresh or include a script Dana can run.

- Present the matched sales comparisons and discuss possible causes only with relevant evidence.
- Use the readable calling rule for this engagement. A predictive churn model needs an agreed outcome and a later period for evaluation.
- Scope a live dashboard and its maintenance separately from the sketch.
- Ask for visits, price history or competitor evidence before taking on those questions.
