---
id: "B06"
title: Our power bill keeps going up
part: clients
weeks: "14"
hours: 14
data: [steel_energy]
summary: A steel plant's electricity bill is rising and nobody knows why. Find when the energy goes, what is waste, and which days to ask about.
client: a small steel-coil processing plant
sector: industry
budget: 12 to 16 hours, USD 700 to 1,100 (an assumption, see the last section)
---

## The message

> **Subject:** the electricity bill
>
> Hello, the power bill at our plant goes up every few months and my manager says it is "the market". I do not fully believe him. Last year we fitted a meter on the main supply and it logged every 15 minutes; the file is attached. Can you tell me when the energy goes, what is simply wasted, and whether we pay penalties we could avoid? I am not an engineer. I need one page I can take to the board next month and a list of days the shift managers should explain. We cannot stop production to test anything.
>
> Thanks, the plant manager

## What you have

One file: a year of 15-minute meter readings for 2018, 35,040 rows. The readings are real, from a steel-products plant in South Korea (the UCI "Steel Industry Energy Consumption" data set). The company and the plant manager are invented around them. Each row has energy (kWh), lagging and leading reactive energy (kvarh), the power factor, CO2, and a load-type label.

What you do not have: bills, a tariff, prices, production counts, weather, or any year before 2018. Say so in the first line of your memo. Budget: 12 to 16 hours. Deadline: ten days. Dollar figures need prices, so you will state the ones you assume and show how to replace them.

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()

raw = load("steel_energy").rename(columns={
    "usage_kwh": "kwh", "lagging_current_reactive_power_kvarh": "lag_kvarh", "leading_current_reactive_power_kvarh": "lead_kvarh",
    "co2_tco2": "co2_t", "lagging_current_power_factor": "pf_lag", "leading_current_power_factor": "pf_lead"})
print(raw.shape, raw.date.min(), "to", raw.date.max())
print("rows per calendar day:", raw.groupby(raw.date.dt.date).size().value_counts().to_dict())
print(raw.date.diff().value_counts().head(3).to_string())
print(raw.iloc[93:97][["date", "kwh", "nsm"]].to_string())
print("rows labelled Light_Load that used more than 20 kWh:", int(((raw.load_type == "Light_Load") & (raw.kwh > 20)).sum()))
```

Look closely at the rows around midnight before you add anything up.

## Before you start

::: details What does the client pay for?
Energy (kWh), often also the highest 15-minute power of the month (kW), and sometimes a power-factor penalty. The file cannot say which apply. Ask for two recent bills before you promise any saving, and write every price you assume at the top of the memo.
:::

::: details Is "going up" energy or price?
One year cannot show a trend across years. It can show a trend inside 2018. If kWh fell while the bill rose, look at price, peak charges and penalties.
:::

::: details Can you trust the clock?
Check the step between consecutive rows before you group by hour. Count the rows per day, and check which date the 00:00 row really belongs to. Decide too whether a stamp marks the start or the end of its interval.
:::

::: details What does the load-type label mean?
Test it before you use it. Check whether the rows with that label really look like light load. Define idle from the readings instead.
:::

::: details What is waste without production numbers?
You cannot say what a ton of steel should cost. You can say what the plant draws when it is not producing, and whether that changes with the season. Call that the avoidable part, and say it is a definition.
:::

::: details Which averages are legal?
A monthly power factor comes from monthly sums of kWh and kvarh, not from the mean of 15-minute percentages. The two can differ noticeably in some months.
:::

## Deliverable

Five items, delivered by e-mail:

1. `memo.md`: one page for the board, starting with what to do, every dollar figure marked assumed or measured.
2. `monthly.csv`: kWh, idle night power, power factor and peak kW per month.
3. `days_to_ask_about.csv`: closures, non-stop runs and unusually high days, with the rule used.
4. One chart for the shift managers: power by hour and weekday.
5. `assumptions.md`: each price and rule you assumed, and where to change it.

Scoring (10 points):

- **2** The clock problem is found and fixed, and totals reconcile to the file by two routes.
- **2** Idle versus producing is defined from the data, with the share of energy in each.
- **2** Reactive power and peak demand are quantified, with the assumptions stated.
- **2** The memo starts with actions, ranked by money, and says what the data cannot show.
- **2** The odd days are listed with a rule and a caution that no cause is known.

## Reference solution

Fix the clock first, then check that the file adds up by more than one route. The 00:00 row belongs to the end of the day, so it gets the next date.

```python
s = raw.copy()
s["end"] = s.date + pd.to_timedelta((s.nsm == 0).astype(int), unit="D")      # the 00:00 row belongs to the next day
s = s.sort_values("end").reset_index(drop=True)
s["start"] = s.end - pd.Timedelta("15min")
s["day"], s["month"], s["hour"] = s.start.dt.normalize(), s.start.dt.month, s.start.dt.hour
s["kw"] = s.kwh * 4                                                           # kWh in 15 min -> average kW
print("after the fix:", s.end.diff().value_counts().to_dict(), "| last stamp", s.end.max())

tot_sql = sql("SELECT SUM(usage_kwh) AS k, SUM(lagging_current_reactive_power_kvarh) AS r FROM steel_energy")
monthly = s.groupby("month").kwh.sum()
print(f"total kWh: pandas {s.kwh.sum():,.2f} | SQL {tot_sql.k[0]:,.2f} | sum of months {monthly.sum():,.2f}")
pf_back = 100 * s.kwh / np.hypot(s.kwh, s.lag_kvarh)
print("power factor recomputed from kWh and kvarh, max abs gap:", round((pf_back - s.pf_lag)[s.kwh > 0].abs().max(), 3))
print("tCO2 per MWh from a straight-line fit:", round(1000 * np.polyfit(s.kwh, s.co2_t, 1)[0], 3))
h1, h2 = monthly.loc[1:6].sum(), monthly.loc[7:12].sum()
print(f"first half {h1:,.0f} kWh, second half {h2:,.0f} kWh, change {100 * (h2 / h1 - 1):.1f}%; January alone {100 * monthly[1] / monthly.sum():.1f}% of the year")

```

When is it used? Average power by hour and weekday, on the corrected clock.

```python
s["weekday"] = s.start.dt.day_of_week
grid = s.pivot_table(index="hour", columns="weekday", values="kw", aggfunc="mean")
fig, ax = plt.subplots(figsize=(7.2, 4.6))
im = ax.imshow(grid.values, aspect="auto", origin="upper", cmap="Blues")
ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
ax.set_yticks(range(0, 24, 3), [f"{h:02d}:00" for h in range(0, 24, 3)])
ax.grid(False)
fig.colorbar(im, ax=ax, label="average power (kW)")
ax.set_title("The plant works 08:00 to 21:00, and stops for lunch at noon")
plt.show()
share_wd = s[s.weekday < 5].kwh.sum() / s.kwh.sum()
print(f"weekdays carry {100 * share_wd:.1f}% of the kWh; Saturday {100 * s[s.weekday == 5].kwh.sum() / s.kwh.sum():.1f}%, Sunday {100 * s[s.weekday == 6].kwh.sum() / s.kwh.sum():.1f}%")
noon = grid.loc[12, :4].mean(), grid.loc[11, :4].mean()
print(f"weekday average at 12:00-13:00 {noon[0]:.0f} kW against {noon[1]:.0f} kW at 11:00-12:00")
eve = grid.loc[18:20]
print("18:00-21:00 average kW by weekday:", eve.mean().round(0).astype(int).to_dict())
```

Now the part that is idle. The histogram of power per interval has two lumps, so fit two Gaussians to the logarithm and cut where they are equally likely.

```python
from sklearn.mixture import GaussianMixture

x = np.log(s.kwh.clip(lower=1)).to_numpy().reshape(-1, 1)
gm = GaussianMixture(2, n_init=3, random_state=0).fit(x)
low = int(np.argmin(gm.means_.ravel()))
grid_x = np.linspace(0, np.log(160), 4000).reshape(-1, 1)
cut = float(np.exp(grid_x[np.argmin(np.abs(gm.predict_proba(grid_x)[:, low] - 0.5)), 0]))
s["active"] = s.kwh >= cut
fig, ax = plt.subplots()
ax.hist(s.kwh, bins=np.geomspace(1, 160, 70), color=C.blue)
ax.axvline(cut, color=C.orange)
ax.set_xscale("log")
ax.set_xlabel("energy in 15 minutes (kWh, log scale)")
ax.set_ylabel("intervals")
ax.set_title(f"Two states: idle below {cut:.1f} kWh, producing above")
plt.show()
share = s.groupby("active").kwh.agg(["size", "sum"])
print(f"cut at {cut:.2f} kWh per 15 min ({4 * cut:.0f} kW)")
print("share of intervals: idle {:.1f}%, active {:.1f}%".format(*(100 * share["size"] / share["size"].sum())))
print("share of energy:    idle {:.1f}%, active {:.1f}%".format(*(100 * share["sum"] / share["sum"].sum())))
print("idle power overall:", round(s[~s.active].kw.mean(), 1), "kW")
```

Idle power is the floor you pay for when nothing is made. Look at it by month, at night when nobody is there.

```python
night = s[s.hour.between(2, 5) & ~s.active]
night_kw = night.groupby("month").kw.mean()
fig, ax = plt.subplots()
ax.bar(night_kw.index, night_kw.values, color=[C.orange if m in (1, 2) else C.blue for m in night_kw.index])
ax.set_xticks(range(1, 13), list("JFMAMJJASOND"))
ax.set_xlabel("month of 2018")
ax.set_ylabel("average power, 02:00-06:00 (kW)")
ax.set_title("In January and February the night floor is well above summer")
plt.show()
PRICE = 0.10      # USD per kWh, an assumption: replace with the plant's own average from the bill
idle = s[~s.active]
by_m = idle.groupby("month").kwh.agg(["mean", "size"])
floor = by_m["mean"].nsmallest(3).mean()          # the three best months set the target
excess_kwh = ((by_m["mean"] - floor) * by_m["size"]).sum()
print(f"January-February night floor is {100 * (night_kw[[1, 2]].mean() / night_kw[[8, 9]].mean() - 1):.0f}% above August-September")
print(f"night floor: January {night_kw[1]:.1f} kW, February {night_kw[2]:.1f} kW, September {night_kw[9]:.1f} kW")
print(f"idle energy in the year: {idle.kwh.sum():,.0f} kWh = {100 * idle.kwh.sum() / s.kwh.sum():.1f}% of the total, USD {idle.kwh.sum() * PRICE:,.0f}")
print(f"idle energy above the three best months' level: {excess_kwh:,.0f} kWh = {100 * excess_kwh / s.kwh.sum():.1f}% of the year, USD {excess_kwh * PRICE:,.0f}")
```

Power factor and reactive energy. The bill usually charges for a monthly average power factor, so compute it from the monthly sums and not as the mean of the 15-minute values.

```python
mon = s.groupby("month").agg(kwh=("kwh", "sum"), lag=("lag_kvarh", "sum"), lead=("lead_kvarh", "sum"))
mon["pf_month"] = 100 * mon.kwh / np.hypot(mon.kwh, mon.lag)
mean_of_15min = s.groupby("month").pf_lag.mean()
print("monthly lagging power factor (%):", mon.pf_month.round(1).to_dict())
print("mean of the 15-minute values for October:", round(mean_of_15min[10], 1), "against", round(mon.pf_month[10], 1), "from the sums")
by_hour = s.groupby("hour")[["lag_kvarh", "lead_kvarh"]].mean()
fig, ax = plt.subplots()
ax.plot(by_hour.index, by_hour.lag_kvarh, color=C.blue, label="lagging (inductive)")
ax.plot(by_hour.index, by_hour.lead_kvarh, color=C.orange, label="leading (capacitive)")
ax.set_xlabel("hour of day (start of interval)")
ax.set_ylabel("reactive energy per 15 min (kvarh)")
ax.set_title("At noon and after 21:00 the plant pushes capacitive power back")
ax.legend()
plt.show()
quiet = by_hour.loc[[12, 21]]
print("leading kvarh per 15 min at 12:00 and 21:00:", quiet.lead_kvarh.round(1).to_dict(), "| lagging:", quiet.lag_kvarh.round(1).to_dict())
PEN = 0.002       # assumed rule: 0.2% of the energy charge per point below 90% (check the tariff)
penalty = ((90 - mon.pf_month).clip(lower=0) * PEN * mon.kwh * PRICE)
print("months below 90%:", [int(m) for m in mon.index[mon.pf_month < 90]], "| assumed penalty for the year: USD", round(penalty.sum()))
print(f"leading reactive energy is {100 * s.lead_kvarh.sum() / s.lag_kvarh.sum():.0f}% of the lagging one over the year")
```

Demand. Many industrial tariffs charge for the highest 15-minute power of the month. The file cannot say if this one does, but it can say what is at stake.

```python
peak = s.groupby("month").kw.max()
near = s.groupby("month").kw.quantile(0.995)         # level that is exceeded in 0.5% of the intervals
top = s.loc[s.kw.nlargest(5).index, ["start", "kw"]]
print("monthly peak kW:", peak.round(0).astype(int).to_dict())
print("highest 15-minute readings:", [(str(a)[:16], round(b)) for a, b in top.itertuples(index=False)])
DEMAND = 8.0      # USD per kW per month, an assumption: take it from the bill, or set it to 0 if there is no demand charge
cut_kw = (peak - near).sum()
print(f"clipping each month's peak down to its 99.5th percentile removes {cut_kw:,.0f} kW-months = USD {cut_kw * DEMAND:,.0f} at the assumed rate")
```

Which days are odd? There are three kinds, and they need different questions. First the days the plant did not run on a weekday, then the days it ran almost non-stop, then the ordinary working days that drew more power than their neighbours.

```python
d = s.groupby("day").agg(kwh=("kwh", "sum"), act=("active", "sum"))
d["act_h"] = d.act / 4
d["act_kw"] = s[s.active].groupby("day").kw.mean()          # average power while producing
d["idle_kw"] = s[~s.active].groupby("day").kw.mean()
d["weekday"] = d.index.day_of_week

closed = d[(d.act_h < 2) & (d.weekday < 5)]
print(f"{len(closed)} weekdays without production:", [str(i.date())[5:] for i in closed.index])
print("their average idle power:", round(closed.idle_kw.mean(), 1), "kW, against", round(d[d.act_h < 2].idle_kw.mean(), 1), "kW on all idle days")
long_run = d[d.act_h >= 22]
print(f"{len(long_run)} days with 22+ producing hours:", [str(i.date())[5:] for i in long_run.index],
      f"= {100 * long_run.kwh.sum() / d.kwh.sum():.1f}% of the year's kWh")

normal = d[(d.weekday < 5) & d.act_h.between(8, 14)].copy()   # an ordinary shift pattern
ref = normal.act_kw.rolling(21, center=True, min_periods=8).median()
rel = normal.act_kw / ref - 1                                   # distance from the three-week norm
scale = 1.4826 * (rel - rel.median()).abs().median()
normal["rel_pct"], normal["z"] = 100 * rel, (rel - rel.median()) / scale
print(f"{len(normal)} ordinary days; typical day-to-day spread {100 * scale:.0f}% of the norm; days beyond 3 robust SD: {(normal.z.abs() > 3).sum()}")
print(normal.nlargest(4, "z")[["kwh", "act_h", "act_kw", "rel_pct", "z"]].round(1).to_string())
```

::: details The memo to the client
**Subject: where the energy goes, and four things to check**

**What to do, in order of money.** Dollar figures use assumed prices: USD 0.10 per kWh, USD 8 per kW-month of peak, a penalty of 0.2% per power-factor point under 90%. Replace them with your bill.

1. **Send me 24 months of bills.** The meter file covers only 2018. Inside 2018 your energy went down: the second half used 15.9% fewer kWh than the first. If the bill still rose, look at price, peak charges and penalties, not at the plant.
2. **Ask whether you pay for peak power.** The highest reading was 629 kW on 22 November at 09:30, and three of the five highest fall between 09:00 and 11:00. Cutting each month's peak to its 99.5th percentile is worth about USD 6,300 a year if a demand charge exists. It is the biggest item and the only one that may not exist.
3. **Walk the plant at 03:00 in January.** The night load is 18 to 20 kW in January and February against 11.5 kW in August and September, 63% more. Bringing it down to summer level saves about 10,400 kWh, USD 1,040 a year. I cannot tell the cause.
4. **Have the electrician check the capacitor bank.** At noon and after 21:00 the plant sends about 17 to 18 kvarh per 15 minutes of leading reactive energy back, against under 1 lagging. Monthly power factor is under 90% from May to November, lowest in October at 86.3%. Under my assumed rule that costs USD 155 a year, so it is a check, not a project. Read the contract: some charge for leading power.

**What the data say.** The plant works Monday to Friday, 08:00 to 21:00, and stops at noon (32 kW against 274 kW the hour before). Of the year's kWh, 92% goes in producing intervals and 8.0% (77,176 kWh, about USD 7,700) in idle ones. **There is no large hidden waste in this file**: the bill is mostly the production hours. Cutting that needs energy per ton, and you did not send tonnage.

**Days to ask about.** Thirteen weekdays without production (holidays and a summer stop by their dates; I had no calendar). Seven days of near non-stop work between 18 and 26 January, 4.3% of the year's energy. Two ordinary days far above their neighbours: 6 July (+65% while producing) and 4 September (+57%). I do not know why. The list says where to ask, not what happened.

**What I did not do.** I did not use the load-type column, and I corrected the 00:00 rows, which were dated a day early. Totals match the file by three routes.
:::

## What to charge and what to say no to

These figures are assumptions to adapt, not market facts. A first engagement like this could be quoted as 12 to 16 hours at USD 55 to 70 an hour, so USD 700 to 1,100, fixed price, with one round of questions included. The clock and reconciliation take two hours, the idle split three, reactive power and peaks three, the odd days two, the memo and chart four.

Say no to:

- **Promising savings.** You can rank where to look. The bill, the contract and the plant decide what is saved.
- **Specifying or buying equipment.** A capacitor bank, a peak controller or a sub-metering system belongs to an electrician or an energy engineer.
- **Calling a day "wrong".** You flag a day that is unusual. Only the shift manager knows why.
- **A forecast of next year's bill.** You have one year and no prices. It is a different job and needs the bills.
- **Free updates.** Offer a fixed fee per quarter, or a script the plant can run on new meter files.
