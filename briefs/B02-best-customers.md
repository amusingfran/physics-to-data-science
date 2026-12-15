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

One table of invoice lines for 25 months, from December 2009 to 9 December 2011: invoice number, product code, quantity, price in pounds, date and time, customer number and country. The sales are real. They come from a UK online gift-ware shop (the UCI "Online Retail II" data set); the company and the owner are invented around them. The same data is used in the SQL chapters and in brief B01, where the sheets are split. Here it arrives as one table, so you must clean it yourself.

What the table does not have: product categories, prices before discounts, marketing spend, website visits, competitors. Anything the owner says about the website, the prices or a competitor cannot be tested with these columns, and you must say so.

Budget: 14 to 18 hours. Deadline: one week, because she wants it before the Christmas orders.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()

raw = load("online_retail")
print(raw.shape, raw.invoice_date.min(), "to", raw.invoice_date.max())
print("exact duplicate rows:", raw.duplicated().sum(), "| customer number missing:", round(100 * raw.customer_id.isna().mean(), 1), "%")
print("cancelled-invoice lines:", raw.invoice.str.startswith("C").sum(), "| lines with price 0 or less:", (raw.price <= 0).sum())
```

## Before you start

::: details Did sales fall, compared with what?
Her report compares a whole year with a whole year, and the last month with the month before. The last month in the file stops on 9 December, and December is never like November. Before you look for a cause, find the comparison that is fair: the same months, the same days. If the fall is not there, the question changes.
:::

::: details What is a "customer" here, and who is missing?
Almost a quarter of the lines have no customer number: guests who bought without an account. You can describe the registered customers, not the guests. Say which share of the money they are.
:::

::: details What is one sale?
The file mixes products with postage, bank charges, a marketplace fee and test items, and it contains cancellations (invoice starting with C) and exact repeated rows, some of them because two exports overlapped by nine days. Decide what counts, count it once, and show the effect of each choice.
:::

::: details What will fool you in "best customers"?
Money is concentrated: a few accounts buy in boxes of dozens, and look like shops, not households. A customer picked because they spent a lot last year will, on average, spend less next year even if nothing changed, only because the unusually good year was partly luck. Check that before you say "our best customers are leaving".
:::

::: details What is "new" at the start of a table?
In January 2010 almost everybody looks new because the file has no history before December 2009. A drop in "new customers" from 2010 to 2011 is partly an artefact of the window. Say how large, or do not use it.
:::

## Deliverable

One e-mail with:

1. A **one-page note** in plain English that starts with what Dana should do this month, then the answer to "did sales fall", then the customers, then what is not known.
2. A **dashboard sketch**: one figure with four panels she could look at every month, with a title that states the finding and units on every axis. It can be a picture. It does not need to be a live tool.
3. A **customer list**: the customers worth a phone call, as a CSV, with the reason for each.
4. The **code**, runnable from the raw table.

Scoring (10 points):

- **2** The sales-fell claim is tested with fair comparisons (same months, same days) and the answer is given with numbers.
- **2** The data is cleaned in steps and each step is quantified (duplicates, cancellations, non-products, guests).
- **2** Best customers are defined by money and by recency and frequency, with the thresholds written down and a sensitivity remark.
- **2** The note names one regression-to-the-mean or window artefact and avoids the false story.
- **2** The dashboard sketch is readable by a non-technical owner and every panel answers a question she asked.

## Reference solution

Clean first. Both exports of the nine overlapping days are in the table, so exact duplicates are not an option, they are a fact. Keep goods only, and keep cancellations as negative lines so that returns are counted in net sales.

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

Test the claim "sales fell" with four comparisons. The first two are the ones in her report.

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

How much of December is still to come? Two past Decembers are all we have, so treat this as a rough range.

```python
share_by_day9 = {y: dec_to_date(y) / net[f"{y}-12"] for y in (2009, 2010)}
print({y: round(float(v), 2) for y, v in share_by_day9.items()})
lo, hi = [dec_to_date(2011) / v for v in sorted(share_by_day9.values(), reverse=True)]
print(f"if December 2011 follows those years, it ends near {lo / 1e6:.2f} to {hi / 1e6:.2f} million, against {net['2010-12'] / 1e6:.2f} million in 2010")
```

Now the customers. Registered customers only. Frequency is the number of invoices, money is net of cancellations, recency is days since the last order on 10 December 2011.

```python
known = g[g.customer_id.notna()]
orders = known[~known.cancel].groupby("customer_id").invoice.nunique()
rfm = pd.DataFrame({"orders": orders, "money": known.groupby("customer_id").amount.sum(),
                    "last": known[~known.cancel].groupby("customer_id").invoice_date.max()}).dropna()
rfm["days_since"] = (pd.Timestamp("2011-12-10") - rfm["last"]).dt.days
guest_share = g[~g.cancel & g.customer_id.isna()].amount.sum() / g[~g.cancel].amount.sum()
s = rfm.money.sort_values(ascending=False)
print(f"{len(rfm)} registered customers; guests are {100 * guest_share:.1f}% of goods sales")
print("share of money from the top 1% / 10% / 20% of customers:", [round(float(s.head(int(len(s) * p)).sum() / s.sum()), 2) for p in (.01, .1, .2)])
print(f"{100 * (rfm.orders == 1).mean():.0f}% of customers ordered once and bring {100 * rfm.money[rfm.orders == 1].sum() / rfm.money.sum():.1f}% of the money")
print(rfm.loc[s.index[:3], ["orders", "money", "days_since"]].round(0).to_string())
```

Segment with plain rules, written down so that Dana can read them: bought in the last 90 days or not, six orders or more or not.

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

Are the best customers leaving? Compare the same eleven months in both years, and be careful with who you select.

```python
win = lambda y: known[(known.invoice_date >= f"{y}-01-01") & (known.invoice_date < f"{y}-12-01")].groupby("customer_id").amount.sum()
r10, r11 = win(2010), win(2011)
kept, lost = r10[r10.index.isin(r11.index)].sum(), r10[~r10.index.isin(r11.index)].sum()
kept11, new = r11[r11.index.isin(r10.index)].sum(), r11[~r11.index.isin(r10.index)].sum()
guests = lambda y: g.amount[(g.invoice_date >= f"{y}-01-01") & (g.invoice_date < f"{y}-12-01") & g.customer_id.isna()].sum()
print(f"registered, Jan-Nov: 2010 {r10.sum() / 1e6:.2f} M, 2011 {r11.sum() / 1e6:.2f} M ({100 * (r11.sum() / r10.sum() - 1):.1f}%)")
print(f"guests, Jan-Nov: 2010 {guests(2010) / 1e6:.2f} M, 2011 {guests(2011) / 1e6:.2f} M ({100 * (guests(2011) / guests(2010) - 1):.0f}%)")
print(f"customers who bought in both years spent {kept / 1e6:.2f} M in 2010 and {kept11 / 1e6:.2f} M in 2011 ({100 * (kept11 / kept - 1):.1f}%)")
print(f"those who did not come back spent {lost / 1e6:.2f} M in 2010; those new in 2011 spent {new / 1e6:.2f} M")
top10 = r10.nlargest(len(r10) // 10).index
top11 = r11.nlargest(len(r11) // 10).index
print(f"top tenth of 2010: spent {r10[top10].sum() / 1e6:.2f} M, then {r11.reindex(top10).fillna(0).sum() / 1e6:.2f} M in 2011")
print(f"top tenth of 2011: spent {r11[top11].sum() / 1e6:.2f} M, but {r10.reindex(top11).fillna(0).sum() / 1e6:.2f} M in 2010")
```

Retention by first-order quarter, for the dashboard. Only cohorts with eight months of follow-up are shown, and the Q4 cohort is a Christmas cohort.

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

A sketch of the monthly dashboard.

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
ax.set_title("2. Customers who ordered"); ax.set_xlabel("Month"); ax.set_ylabel("Registered customers"); ax.set_ylim(0); ax.legend()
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

Last, the call list: lapsing regulars, biggest first, and how many.

```python
lapsing = rfm[rfm.segment == "Lapsing regulars"].sort_values("money", ascending=False)
lapsing = lapsing.assign(reason=lambda x: "ordered " + x.orders.astype(int).astype(str) + " times, last " + x.days_since.astype(str) + " days ago")
print(len(lapsing), "customers;", f"{lapsing.money.sum() / 1e6:.2f} M of past sales;", "top 20 hold", f"{lapsing.money.head(20).sum() / 1e6:.2f} M")
print(lapsing[["money", "reason"]].head(4).round(0).to_string())
```

::: details Memo to the client
**What to do.** Do not send Christmas gifts to everybody. Phone the 20 largest lapsing regulars this week, then work down the list of 380. Then look again after Christmas, with the full month of December in the file.

**Did sales fall? No.** Your report compares things that are not comparable. Calendar 2011 is lower than 2010 by 1.3% only because the file stops on 9 December. December was weaker than November in 2010: it was 54% of November. Comparing the same eleven months, January to November, sales are 2.3% higher in 2011. Comparing the first nine days of December, they are 18.2% higher. If December 2011 follows the two Decembers we have seen, it will end near 0.90 to 0.96 million pounds, against 0.76 million last year. That range rests on two past years only.

**Who are the best customers?** About 5,800 customers have an account. They account for 87% of goods sales (the rest are guests, whom we cannot follow). The top 10% of customers bring 63% of the money, and the top 1% bring 31%. Customers who ordered 6 times or more and bought in the last 90 days are 1,406 people and 73% of the money. Several of the biggest buy in large quantities, so they probably resell your products. Please confirm.

**The part to worry about.** 380 customers with 6 or more orders have not ordered in 90 days. They spent 1.37 million pounds with you in total, 8% of the money. Some are on a Christmas break, some are lost. Phoning them is cheap. The 20 largest hold 0.41 million of that.

**What is not known.** We cannot test the website, the prices or a competitor: those are not in the file. We do not know the gap between orders that is normal for each customer, so "lapsing" is a rule of thumb (90 days, 6 orders), and other thresholds change the list from 124 to 773 customers. We cannot say whether new customers fell, because the file starts in December 2009 and almost everybody looks new at the start. Among registered customers, January to November is flat (down 0.7%): those who bought in both years spent 5.9% less in 2011, the ones who did not return had spent 1.05 million, and new ones brought 1.37 million. The growth comes from guest orders. The top tenth of 2010 spent 16% less in 2011, but the top tenth of 2011 had spent 19% less in 2010: big accounts go up and down, and picking them after a good year makes them look like they are leaving. It is not an exodus.
:::

## What to charge and what to say no to

These are assumptions to adapt, not market figures. A fixed price of about USD 700 to 1,100 (an assumption: hours x your rate) for 14 to 18 hours covers the cleaning, the fair comparisons, the segments, the sketch and the page. The call list is the part she will use, so put your time there, not in the chart. A monthly refresh could be a second, small fixed fee, or a script she runs herself.

Say no to:

- **Explaining the cause of a fall that is not there.** Do not invent a reason because she asked for one.
- **"Use AI."** A rule she can read and phone from is worth more now than a churn model on 5,800 customers.
- **A live dashboard tool.** The sketch is the deliverable. A tool is a second project with a maintenance fee.
- **Claims about the website, prices or the competitor.** The file has nothing on them.
