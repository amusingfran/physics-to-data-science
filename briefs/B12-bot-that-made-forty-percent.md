---
id: "B12"
title: The bot that made 40%
part: clients
weeks: "24"
hours: 14
data: [btc_hourly]
summary: A client's moving-average bitcoin bot shows +40% in its backtest. Find out how that number was produced, what survives costs and a fair test, and what to tell the client.
client: Hollin Ridge Capital, a one-person trading account
sector: finance
budget: 12 to 16 hours, USD 800 to 1,300 (an assumption, see the last section)
---

## The message

> **Subject:** my bot made 40%, is it real?
>
> Hi. I wrote a little bitcoin bot in Python. It buys when a fast moving average of the price crosses above a slow one and sells when it crosses below. I tested it on the twelve months before I started it, August 2021 to July 2022, and it made 40% while bitcoin itself lost almost half. I tried a few settings and kept the best.
>
> I am thinking of moving my savings into it. Before I do, could someone who knows statistics tell me whether the 40% is real? Please be blunt. My code is attached, but I am not sure it is right.
>
> Thanks, Marc

## What you have

One table of hourly bitcoin prices against the US dollar, January 2020 to December 2025 (open, high, low, close, volume). The prices are real: they come from Binance's public data archive, and the client, their bot and their savings are invented around them. This is a teaching exercise in testing a claim, not investment advice.

The file has 31 missing hours out of 52,608 and no fees column. The fee level, the amount of money and what the client means by "settings" are things to ask. Budget: 12 to 16 hours. Deadline: one week.

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

raw = load("btc_hourly")
print(raw.shape, raw.ts.min(), "to", raw.ts.max())
full = pd.date_range("2020-01-01", "2025-12-31 23:00", freq="h")
print("hours in the calendar:", len(full), "| hours in the file:", len(raw), "| missing:", len(full) - len(raw))
gaps = full.difference(pd.DatetimeIndex(raw.ts))
print("missing hours fall on", sorted(set(gaps.strftime("%Y-%m-%d")))[:6], "...")
px = raw.set_index("ts").close.reindex(full).ffill()      # a missing hour keeps the last price: zero return
ret = px.pct_change().fillna(0).to_numpy()
print(f"close from {px.iloc[0]:,.0f} to {px.iloc[-1]:,.0f} USD; largest hourly move {100*np.abs(ret).max():.1f}%")
```

## Before you start

::: details What exactly did the backtest do, bar by bar?
A moving-average signal is known only at the close of an hour. A backtest that multiplies it by the return of that same hour buys before the rise that produced the signal. Ask for the line and reproduce the number with and without the fix.
:::

::: details How many things did the client try?
"A few settings" must become a count: pairs of averages, and why this twelve months. Every extra try raises the best result pure noise can give.
:::

::: details What does it cost, and better than what?
Fees apply on each side, so count the trades. Bitcoin fell almost half in the client's window, so beating holding is easy; also compare with staying half invested, and look at what happened after the window.
:::

## Deliverable

One e-mail with: a one-page memo (verdict in the first two lines); a table from the claimed number to the corrected one; two figures (the search, and the post-launch comparison); a standard error on every out-of-sample number; the code.

Scoring (10 points):

- **2** The 40% is reproduced and the number of tries is stated.
- **2** The look-ahead bug is found and its effect quantified.
- **2** Costs come from a stated assumption, shown at more than one fee.
- **2** Comparison with buy and hold and a no-skill alternative after the search period, with a standard error.
- **2** The verdict says what the evidence can and cannot show, recommends no trade, and a non-statistician could act on it.

## Reference solution

First the bot as the client describes it: long when the fast average of the close is above the slow one, in cash otherwise. The client tried 36 pairs on the twelve months before he launched it and kept the best.

```python
def sma(x, n):
    cs = np.cumsum(np.insert(x, 0, 0.0)); out = np.full(len(x), np.nan); out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out

P = px.to_numpy()
grid = [(f, s) for f in (6, 12, 24, 48, 72, 96) for s in (120, 168, 240, 336, 480, 720)]
S = np.column_stack([(sma(P, f) > sma(P, s)) & ~np.isnan(sma(P, s)) for f, s in grid]).astype(float)   # signal known at the close of bar t
S_ok = np.vstack([np.zeros((1, len(grid))), S[:-1]])                                                     # what you could hold during bar t
turn = lambda pos: np.abs(np.diff(pos, axis=0, prepend=0.0))
stretch = (full >= "2021-08-01") & (full < "2022-08-01")
def total(pos, mask, cost=0.0):
    """Compounded return per column: position x bar return, minus cost x change of position, bar by bar."""
    return np.prod(1 + pos[mask] * ret[mask, None] - cost * turn(pos)[mask], axis=0) - 1

claim = total(S, stretch)                    # the client's backtest: the signal earns the bar it was computed from
best = int(claim.argmax()); f_b, s_b = grid[best]
print(f"36 parameter pairs on 2021-08-01 .. 2022-07-31; best pair (fast {f_b} h, slow {s_b} h): {100*claim[best]:+.1f}%")
print("top five of 36:", np.round(100 * np.sort(claim)[::-1][:5], 1), "| median of 36:", round(100 * np.median(claim), 1), "%")
print(f"buy and hold the same twelve months: {100*(np.prod(1+ret[stretch])-1):+.1f}%")
```

How wrong is one line of code? The same 36 signals, shifted by one bar so that a signal computed at a close is traded after it.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ok = total(S_ok, stretch)
ax[0].hist(100 * claim, bins=np.arange(-60, 45, 5), color=C.muted, alpha=.6, label="signal earns its own bar (client)")
ax[0].hist(100 * ok, bins=np.arange(-60, 45, 5), color=C.blue, alpha=.7, label="signal traded one bar later")
ax[0].axvline(100 * claim[best], color=C.orange, lw=2)
ax[0].set(xlabel="return over 2021-08 to 2022-07 (%)", ylabel="parameter pairs (of 36)", title="The best of 36 is the tail of a bad draw")
ax[0].legend(fontsize=8, loc="upper left")
cum = lambda pos, c: np.cumprod(1 + pos[stretch, best] * ret[stretch] - c * turn(pos)[stretch, best])
t = full[stretch]
ax[1].plot(t, 100 * (cum(S, 0) - 1), color=C.orange, label="client's backtest")
ax[1].plot(t, 100 * (cum(S_ok, 0) - 1), color=C.blue, label="one bar later, no costs")
ax[1].plot(t, 100 * (cum(S_ok, 0.001) - 1), color=C.aqua, label="one bar later, 0.1% per trade")
ax[1].plot(t, 100 * (np.cumprod(1 + ret[stretch]) - 1), color=C.red, label="buy and hold")
ax[1].set(ylabel="cumulative return (%)", title="Same pair, three levels of honesty"); ax[1].legend(fontsize=8)
fig.autofmt_xdate(); plt.show()
```

```python
rows = []
for name, pos, c in [("client's backtest (same-bar signal), no costs", S, 0.0), ("signal traded one bar later, no costs", S_ok, 0.0),
                     ("one bar later, 0.05% per trade", S_ok, 0.0005), ("one bar later, 0.10% per trade", S_ok, 0.001),
                     ("one bar later, 0.20% per trade", S_ok, 0.002)]:
    rows.append((name, 100 * total(pos, stretch, c)[best]))
rows += [("buy and hold", 100 * (np.prod(1 + ret[stretch]) - 1)), ("half invested all the time (equal-weight analogue)", 100 * (np.prod(1 + 0.5 * ret[stretch]) - 1))]
print(pd.DataFrame(rows, columns=["same pair, same twelve months", "return %"]).round(1).to_string(index=False))
print(f"trades in the twelve months: {turn(S_ok)[stretch, best].sum():.0f}, i.e. {turn(S_ok)[stretch, best].sum() / 365:.2f} a day")
n_ge = 0; allw = []
for s0 in pd.date_range("2020-01-01", "2024-12-01", freq="MS"):
    m = (full >= s0) & (full < s0 + pd.DateOffset(months=12))
    allw.append((total(S, m).max(), total(S_ok, m).max(), np.prod(1 + ret[m]) - 1))
allw = np.array(allw)
print(f"61 twelve-month windows: best-of-36 with the bug beat +40% in {(allw[:, 0] > .4).sum()}, median best {100*np.median(allw[:, 0]):.0f}%;",
      f"with the shift in {(allw[:, 1] > .4).sum()}, median best {100*np.median(allw[:, 1]):.0f}%")
```

Is the surviving gain more than luck? Shuffle the timing: keep each signal exactly as it is (so its trading frequency and cost are untouched) and slide the returns around the twelve months by a random number of days. For every shift take the best of the 36 pairs. If "best of 36" earns this much on shifted data, the search alone explains it.

```python
rng = np.random.default_rng(12)
T = len(full); Tw = stretch.sum(); L = np.log1p(ret[stretch]); Pw = S_ok[stretch]; cw = 0.001 * turn(S_ok)[stretch].sum(0)
shifts = rng.integers(7 * 24, Tw - 7 * 24, size=4000)
idx = (np.arange(Tw)[None, :] + shifts[:, None]) % Tw
null_best = np.expm1((L[idx] @ Pw).max(1))                         # best of 36, gross
null_best_net = np.expm1((L[idx] @ Pw - cw[None, :]).max(1))       # best of 36, after costs (log approximation)
obs_g, obs_n = total(S_ok, stretch)[best], total(S_ok, stretch, 0.001)[best]
p_g = (1 + (null_best >= obs_g).sum()) / (1 + len(null_best)); p_n = (1 + (null_best_net >= obs_n).sum()) / (1 + len(null_best_net))
print(f"best of 36 on shifted returns, gross: median {100*np.median(null_best):.1f}%, 95th percentile {100*np.quantile(null_best, .95):.1f}%; observed {100*obs_g:.1f}%, p = {p_g:.3f}")
print(f"after 0.1% costs: null median {100*np.median(null_best_net):.1f}%, observed {100*obs_n:.1f}%, p = {p_n:.3f}")
```

```python hide
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.hist(100 * null_best, bins=60, color=C.muted, alpha=.7, label="best of 36, returns slid by a random shift")
ax.axvline(100 * obs_g, color=C.blue, lw=2, label=f"observed, one bar later: {100*obs_g:.1f}%")
ax.axvline(100 * claim[best], color=C.orange, lw=2, label=f"client's number: {100*claim[best]:.1f}%")
ax.set(xlabel="return over twelve months (%), gross", ylabel="shifts (of 4000)", title="Best of 36 on shuffled timing often earns what the bot earned"); ax.legend(fontsize=8)
plt.show()
```

Now the test the client never ran: the pair the client kept, traded live from the day after the backtest ends, with costs. Daily returns, block bootstrap for the uncertainty.

```python
live = full >= "2022-08-01"
pos_b = S_ok[:, best]
strat = pos_b * ret - 0.001 * turn(pos_b[:, None])[:, 0]
series = {"bot (6h/480h), 0.1% per trade": strat, "buy and hold": ret, "half invested": 0.5 * ret}
def daily(r, mask): return np.expm1(np.log1p(r[mask]).reshape(-1, 24).sum(1))
def sharpe(d): return d.mean() / d.std(ddof=1) * np.sqrt(365)
def block_idx(n, B, blk, rng):
    nb = -(-n // blk); st = rng.integers(0, n, size=(B, nb))
    return ((st[:, :, None] + np.arange(blk)[None, None, :]) % n).reshape(B, -1)[:, :n]
d = {k: daily(v, live) for k, v in series.items()}
bi = block_idx(len(d["buy and hold"]), 4000, 14, np.random.default_rng(5))
out = []
for k, v in d.items():
    sh = np.array([sharpe(v[i]) for i in bi[:1000]])
    out.append((k, 100 * (np.prod(1 + v) - 1), sharpe(v), sh.std(), 100 * (np.cumprod(1 + v) / np.maximum.accumulate(np.cumprod(1 + v)) - 1).min()))
print(pd.DataFrame(out, columns=["2022-08-01 .. 2025-12-31", "return %", "Sharpe", "SE (block bootstrap)", "max drawdown %"]).round(2).to_string(index=False))
diff = d["bot (6h/480h), 0.1% per trade"] - d["buy and hold"]
dsh = np.array([sharpe(d["bot (6h/480h), 0.1% per trade"][i]) - sharpe(d["buy and hold"][i]) for i in bi[:1000]])
print(f"Sharpe bot minus Sharpe buy and hold: {sharpe(d['bot (6h/480h), 0.1% per trade']) - sharpe(d['buy and hold']):+.2f}, SE {dsh.std():.2f}")
```

Finally, an honest version of the whole search: every quarter, choose the best of the 36 pairs on the previous twelve months (after costs), and trade the choice for the next quarter.

```python
NR = S_ok * ret[:, None] - 0.001 * turn(S_ok)                       # net bar returns of the 36 strategies
cl = np.vstack([np.zeros((1, 36)), np.cumsum(np.log1p(NR), axis=0)])   # cl[t] = log wealth before bar t
qs = pd.date_range("2021-01-01", "2025-10-01", freq="QS")
chosen, pos_wf = [], np.zeros(T)
for q in qs:
    a, b0 = full.searchsorted(q), full.searchsorted(q - pd.DateOffset(years=1))
    e = full.searchsorted(q + pd.DateOffset(months=3))
    k = int((cl[a] - cl[b0]).argmax()); chosen.append(grid[k]); pos_wf[a:e] = S_ok[a:e, k]
wf = pos_wf * ret - 0.001 * turn(pos_wf[:, None])[:, 0]              # a switch between pairs pays for its own trades
span = full >= "2021-01-01"
dw, db = daily(wf, span), daily(ret, span)
print("pairs chosen, most frequent:", pd.Series([f"{f}/{s}" for f, s in chosen]).value_counts().head(4).to_dict())
print(f"walk-forward 2021-01 .. 2025-12: return {100*(np.prod(1+dw)-1):+.0f}%, Sharpe {sharpe(dw):.2f}; buy and hold {100*(np.prod(1+db)-1):+.0f}%, Sharpe {sharpe(db):.2f}")
```

```python hide
fig, ax = plt.subplots(figsize=(8, 4))
tl = full[live]
ax.plot(tl[::24], 100 * (np.cumprod(1 + d["bot (6h/480h), 0.1% per trade"]) - 1), color=C.blue, label="the client's pair, 0.1% per trade")
ax.plot(tl[::24], 100 * (np.cumprod(1 + d["buy and hold"]) - 1), color=C.red, label="buy and hold")
ax.plot(tl[::24], 100 * (np.cumprod(1 + d["half invested"]) - 1), color=C.aqua, label="half invested")
ax.set(ylabel="cumulative return (%)", title="After launch the bot earned less than holding, with similar risk-adjusted return"); ax.legend(fontsize=8)
fig.autofmt_xdate(); plt.show()
```

::: details Memo to the client
**Verdict: no edge is shown. The 40% comes mostly from how it was measured.**

The 40% reproduces: the best of 36 pairs (fast 6 h, slow 480 h) gives +39.4% on August 2021 to July 2022 when each signal earns the hour it was computed from. That is look-ahead. Traded one hour later it is +11.9%; with 0.1% per trade (an assumption; 60 trades) +5.4%; with 0.2%, -0.7%. Holding lost 43.8% and half invested lost 20.5%, so avoiding part of a crash is real but comes with any rule that is often out of the market.

Luck explains the rest. With the bug, 53 of 61 twelve-month windows give a best-of-36 above 40%. Sliding the returns around the year at random and taking the best of 36 gives a median of 8.3% gross, 0.7% net; the bot's 11.9% and 5.4% have p of 0.45 and 0.44.

After launch (August 2022 to December 2025, 0.1% fees): bot +152%, holding +276%, half invested +113%. Sharpe ratios 0.97, 1.05, 1.05, each uncertain by about 0.5; bot minus holding -0.09, SE 0.35. Re-choosing the pair each quarter gives +136% against +203% for holding since 2021. The bot is not shown to be worse or better.

Not tested: your real fees, size, and any period outside this file. The claim is unproven.
:::

## What to charge and what to say no to

An assumption, not a market quote: 12 to 16 hours at USD 800 to 1,300, fixed for memo, table and code; a rerun on new data is a separate line. Say no to a forecast for next year, to any advice to put savings in or out of the bot or bitcoin (that needs a licensed adviser who knows the client's situation), and to tuning the bot further on the same history, which is how the 40% was made.
