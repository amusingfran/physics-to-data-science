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

The BTC/USDT file labels each hourly bar by its opening time in UTC. Its closing price becomes known at the end of that hour. The replay assumes you can trade at that close for the following interval. USDT is used as a dollar proxy.

The client wants to know whether an apparent gain justifies relying on the bot. You have one week and 12 to 16 hours to reconstruct the result and check it against a later period.

By the end you can line up a signal with the return it can earn, charge for changes in position, check how searching many settings affects the reference, and compare later performance with two passive rules. Review [reference experiments](02-probability-by-simulation.html), [returns](19-returns.html), [risk](20-value-at-risk.html), [strategy comparisons](21-factors.html) and [backtest design](22-honest-backtest.html).

The Binance public archive supplies hourly bitcoin prices in US dollars from January 2020 through December 2025. Each **bar** summarizes one hour of trading with open, high, low, close and volume. The client and bot are fictional. There are no trades by the client and no fee column.

Make an hourly calendar with `date_range`, then align the closing price to it with `reindex`. `ffill` carries the previous close through a gap. `pct_change` gives the fractional change from one close to the next, a close-to-close **return**. The very first return is set to zero because the previous close is outside the table.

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
print(f"close from {px.iloc[0]:,.0f} to {px.iloc[-1]:,.0f} USDT; largest hourly move {100*np.abs(ret).max():.1f}%")
```

Compare the calendar and the file. There are 31 missing hours. Filling them puts a zero return in those slots and assigns the price change across the gap to the first later quote. It also lets the averages count the carried price and lets the replay trade through gaps. The filled series cannot establish what orders could have executed in those hours. Check the timestamps and execution assumptions before treating the replay as an operational test.

## Before you start

Answer each question before looking at the reconstruction.

::: details When can the bot trade on a crossing?
Ask for the source line and the timestamps used for signals and fills. A **trailing average** uses the current and preceding closes. You learn whether the fast average is above the slow one only when the current close arrives. The close-to-close move ending there has already happened.
:::

::: details What exactly was tried?
Ask for every pair of average lengths and how the client chose the window. Record the original winner and keep it fixed while correcting the timing and fees. A best result from a search benefits from selection bias, the tendency of a search to favour unusually good observed results.
:::

::: details What would you pay and what would you compare against?
Count a change from cash to bitcoin and a change back as separate trades. Ask about order size, fees and slippage, the difference between the assumed price and the price actually received. Compare against buying and holding, and against keeping half the account invested throughout the same period.
:::

::: details A small example before you commit to a method
If you use the closing price at 10 to compute a signal, the return from 9 to 10 is already over. Apply the signal to the next interval under the stated execution assumption. Charge for each change in position. Choose parameters on earlier observations and lock them before examining the later period.
:::

## Deliverable

Use this reconstruction when the original program is unavailable. Hold one unit of exposure if the fast trailing mean exceeds the slow mean, otherwise stay in cash.

| Setting | Values |
|---|---|
| Fast hours | 6, 12, 24, 48, 72, 96 |
| Slow hours | 120, 168, 240, 336, 480, 720 |
| Selection window | August 2021 through July 2022 |
| Benchmarks | Hold throughout, or reset to half exposure each hour without fees |
| Uncertainty | Compound to days, resample shared 14-day blocks and take the standard deviation across replayed estimates |

Compare crediting the current bar with holding only from the next bar. Choose the original winner on the current-bar version and hold it fixed through the corrections. Charge on entry and exit.

Send one email with a one-page memo whose first two lines give the verdict. Attach a table that traces the claim through timing and fee corrections, a figure showing the search, a figure comparing later performance, and the code. Include a standard error for every later-period estimate you report. A **standard error** is the spread of an estimate over repeated samples. The reference code provides it for Sharpe ratios and their paired difference, so use the guidance below to extend the uncertainty calculations in your submission.

| If the question is about | Use |
|---|---|
| Trading at an available price | Align each position with the next bar |
| The effect of trading costs | Hold the pair fixed and change the fee |
| How large a searched result can get | Compare with shifted-return searches |
| Performance after selection | Freeze the pair and replay later bars |
| Repeated tuning | Select on past data, then trade the following period |

Scoring (10 points, two per row)

| Check | What earns credit |
|---|---|
| Claim | Reproduce the approximate 40% and count the tries. |
| Timing | Explain and measure the effect of look-ahead. |
| Costs | State the cost assumption and show more than one fee. |
| Later test | Compare passive rules over the same dates and attach standard errors. |
| Verdict | Explain why the study does not justify trading on the claim and what evidence is missing. |

## Reference solution

### Which bar can earn the signal?

Take three consecutive closes of 100, 90 and 110 USDT. At the second close the fast average of length one is 90 and the slow average of length two is $(100+90)/2=95$. The signal is cash. At the third close the fast average is 110 and the slow average is $(90+110)/2=100$. The signal now says buy. Crediting the new position with $110/90-1=22.2\%$ uses **look-ahead**, information that arrives after the decision. The position during that rise was cash.

The return on bar $t$ is $r_t=P_t/P_{t-1}-1$, where $P_t$ is that bar's closing price. Let $s_t$ be one when the fast average is above the slow average and zero otherwise. The position $h_t$ during bar $t$ is $s_{t-1}$. The model approximates a fill at the preceding close once its signal has been calculated.

Build one column per pair of average lengths. `sma` uses the difference between two cumulative sums to obtain each window's price sum. `S` has one row per hour, and `S_ok` shifts its signal columns by one row. To reproduce the claim, first score the original alignment and use `argmax` to find its winner.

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

The best of the 36 pairs is 6/480 hours, with a same-bar gain of 39.4%. The median pair gives −12.5%. Keep the winner fixed so the next comparison isolates timing.

::: details Going deeper
For the three hand-example closes, prefix sums including the initial zero are $0,100,190,300$. The sum of the last two closes is $300-100=200$. The slow average is $200/2=100$. In `total`, `ret[mask, None]` adds a length-one column axis so the same hourly returns multiply each strategy column. `axis=0` compounds down time and leaves one result per pair.
:::

### How much disappears when you fix timing and charge for trades?

**Turnover** measures the amount of position changed. For successive positions 0, 1 and 0, the changes are one unit on entry and one on exit. At a fee of 0.1% per unit changed, the account pays on both sides. For example, if the entry bar earns 2% and the exit goes to cash, the two wealth factors are $1+0.02-0.001=1.019$ and $1-0.001=0.999$. The compounded return is $1.019\times0.999-1\approx1.80\%$.

In the code the wealth factor for hour $t$ is $1+h_t r_t-c|h_t-h_{t-1}|$. Here $c$ is the fee per unit traded. Multiply the factors through the period and subtract one for the total return.

Compare histograms for all pairs, then read the time paths for the original winner. The chart changes timing and then adds one fee assumption for that same pair.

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

The histogram shows how the timing change affects the entire search. In the time plot, compare the orange and blue lines to isolate timing, then compare blue and aqua to isolate fees.

Build a table holding the winner and dates fixed. Below it, the loop shifts the start month, repeats the full search and reports how many window winners clear the client's headline.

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
print(f"{len(allw)} twelve-month windows: best-of-36 with the bug beat +40% in {(allw[:, 0] > .4).sum()}, median best {100*np.median(allw[:, 0]):.0f}%;",
      f"with the shift in {(allw[:, 1] > .4).sum()}, median best {100*np.median(allw[:, 1]):.0f}%")
```

| August 2021–July 2022 | Return |
|---|---:|
| Original winner, same-bar signal, no fees | +39.4% |
| Same pair, next bar, no fees | +11.9% |
| Next bar, 0.05% fee | +8.6% |
| Next bar, 0.10% fee | +5.4% |
| Next bar, 0.20% fee | −0.7% |
| Buy and hold | −43.8% |
| Half invested each hour | −20.5% |

The corrected pair traded 60 times in the claim period. The half-invested benchmark targets half exposure each hour and ignores rebalancing costs. Both passive rules help you judge whether avoiding some exposure during a falling market is enough to explain why that comparison looks favourable.

The window scan counts 53 wins above +40% with the timing error and 41 after the shift, where each window picks its own best pair. The inclusive monthly start dates from January 2020 through December 2024 give $5\times12=60$ starts. These windows overlap, so their outcomes cannot be read as independent trials.

**Quick check.** After fixing the timing, why keep the 6/480 pair for the correction table?

::: details Answer
The question is what the original choice would have earned with feasible timing and fees. Picking a different winner would mix the correction with another search.
:::

### Would the search find similar gains with different timing?

A **circular shift** rotates a series with wraparound. For four returns of 1%, −2%, 3% and −1%, one possible shift gives −2%, 3%, −1% and 1%. You keep their order around the circle and change their alignment with the positions. This keeps patterns in the returns apart from where the endpoints meet, while the strategy positions and trade costs stay fixed.

For each sampled shift, compare all 36 strategies and record the maximum. This gives a **null distribution**, a distribution of results under a reference scenario, here the assumed range of alternative alignments. The code compares those maxima with the corrected return of the **original** winner. Its upper-tail fraction measures how often a shifted search reaches that return. It is a search benchmark. The observed statistic comes from a pair chosen with the timing error while the shifted statistic maximizes the corrected result, so the two selection procedures differ.

In the cell, `idx` is a matrix of rotated row indices. The matrix product `L[idx] @ Pw` adds shifted log returns during the hours each strategy held bitcoin. The shifts are measured in hours and exclude alignments within one week of the original at either end of the circle.

```python
rng = np.random.default_rng(12)
T = len(full); Tw = stretch.sum(); L = np.log1p(ret[stretch]); Pw = S_ok[stretch]; cw = 0.001 * turn(S_ok)[stretch].sum(0)
shifts = rng.integers(7 * 24, Tw - 7 * 24, size=4000)
idx = (np.arange(Tw)[None, :] + shifts[:, None]) % Tw
null_best = np.expm1((L[idx] @ Pw).max(1))                         # best of 36, gross
null_best_net = np.expm1((L[idx] @ Pw - cw[None, :]).max(1))       # best of 36, after costs (log approximation)
obs_g, obs_n = total(S_ok, stretch)[best], total(S_ok, stretch, 0.001)[best]
p_g = (1 + (null_best >= obs_g).sum()) / (1 + len(null_best)); p_n = (1 + (null_best_net >= obs_n).sum()) / (1 + len(null_best_net))
print(f"best of 36 on shifted returns, gross: median {100*np.median(null_best):.1f}%, 95th percentile {100*np.quantile(null_best, .95):.1f}%; observed {100*obs_g:.1f}%, reference tail fraction = {p_g:.3f}")
print(f"after 0.1% costs: null median {100*np.median(null_best_net):.1f}%, observed {100*obs_n:.1f}%, reference tail fraction = {p_n:.3f}")
```

| Circular-shift benchmark | Median shifted winner | Corrected original winner | Reference tail fraction |
|---|---:|---:|---:|
| Gross | +8.3% | +11.9% | 0.447 |
| With 0.10% fee | +0.7% | +5.4% | 0.435 |

The corrected result is common under this benchmark. The test does not identify why the bot earned its historical return. In particular, plausible shifts need not be equally representative when the market changes regime, meaning its return behaviour changes over time.

::: details Going deeper
`log1p` changes each gross wealth factor into an additive log return, and `expm1` converts back to a return. Gross log returns sum exactly because positions are zero or one. The net shift calculation subtracts total proportional fees from the log return as a small-fee approximation. The observed net result uses exact compounding. The reference also uses a wraparound seam and treats the chosen year as given, so any search over years is outside the comparison.
:::

Plot the gross reference and locate the blue line for the corrected result and the orange line for the original claim. The simulated distribution is for shifted winners, even though the corrected observed line refers to one frozen pair.

```python hide
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.hist(100 * null_best, bins=60, color=C.muted, alpha=.7, label="best of 36, returns slid by a random shift")
ax.axvline(100 * obs_g, color=C.blue, lw=2, label=f"observed, one bar later: {100*obs_g:.1f}%")
ax.axvline(100 * claim[best], color=C.orange, lw=2, label=f"client's number: {100*claim[best]:.1f}%")
ax.set(xlabel="return over twelve months (%), gross", ylabel="shifts (of 4000)", title="Best of 36 on shuffled timing often earns what the bot earned"); ax.legend(fontsize=8)
plt.show()
```

**Quick check.** Does a tail fraction near 0.45 show that luck caused the gain?

::: details Answer
No. It says that the shifted search often reaches the corrected gain under this timing reference. Other explanations and other reference designs remain possible.
:::

### What happened after the pair was picked?

Freeze the pair and replay August 2022 through December 2025 at the assumed 0.10% fee. Compare cumulative return, annualized Sharpe and maximum drawdown. The [Sharpe ratio](21-factors.html) divides mean excess return by its standard deviation on a consistent time scale. Here the cash rate is assumed zero and the daily ratio is multiplied by $\sqrt{365}$ for a market that trades every day. **Drawdown** measures the drop from an earlier wealth peak. For a path of $100,120,90$, the final drawdown is $90/120-1=-25\%$.

`daily` groups each 24-hour slice and compounds it. The [block bootstrap](19-returns.html) resamples consecutive chunks of daily returns so neighbouring days within a chunk stay together. Read the printed standard errors as bootstrap spreads of Sharpe. The two strategies in the Sharpe difference use the same sampled dates, retaining their shared exposure to market moves.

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
def drawdown(v):
    wealth = np.r_[1., np.cumprod(1 + v)]
    return (wealth / np.maximum.accumulate(wealth) - 1).min()
out = []
for k, v in d.items():
    sh = np.array([sharpe(v[i]) for i in bi[:1000]])
    out.append((k, 100 * (np.prod(1 + v) - 1), sharpe(v), sh.std(), 100 * drawdown(v)))
print(pd.DataFrame(out, columns=["2022-08-01 .. 2025-12-31", "return %", "Sharpe", "SE (block bootstrap)", "max drawdown %"]).round(2).to_string(index=False))
diff = d["bot (6h/480h), 0.1% per trade"] - d["buy and hold"]
dsh = np.array([sharpe(d["bot (6h/480h), 0.1% per trade"][i]) - sharpe(d["buy and hold"][i]) for i in bi[:1000]])
print(f"Sharpe bot minus Sharpe buy and hold: {sharpe(d['bot (6h/480h), 0.1% per trade']) - sharpe(d['buy and hold']):+.2f}, SE {dsh.std():.2f}")
```

| Later-period replay | Total return | Sharpe | Sharpe SE | Maximum drawdown |
|---|---:|---:|---:|---:|
| Frozen bot | +151.91% | 0.97 | 0.58 | −26.92% |
| Buy and hold | +276.28% | 1.05 | 0.53 | −35.43% |
| Half invested | +113.44% | 1.05 | 0.53 | −18.73% |

The bot earned less than buy and hold and experienced a smaller peak-to-trough drop. Its Sharpe difference versus holding is −0.09 with standard error 0.35. That comparison is too imprecise to establish which rule has the higher Sharpe. Positive scaling of the bitcoin returns leaves mean divided by standard deviation unchanged in the frictionless half-invested benchmark.

Use the supplied shared block indices to evaluate total return and maximum drawdown on each resampled daily path. Use the standard deviation across paths for each estimate's standard error. For a difference, subtract the two estimates inside each paired resample before taking its spread. Include initial wealth so a loss on the first day counts. Daily observations miss intraday declines.

```python
path_stats = {}
for name, values in d.items():
    path_stats[name] = np.array([[np.prod(1 + values[i]) - 1, drawdown(values[i])] for i in bi[:1000]])
    print(name, "SE in percentage points for return and drawdown:", 100 * path_stats[name].std(axis=0))
paired_paths = path_stats["bot (6h/480h), 0.1% per trade"] - path_stats["buy and hold"]
print("paired difference SEs in percentage points:", 100 * paired_paths.std(axis=0))
```

The last line measures uncertainty in the differences between strategies. Drawdown depends on the order of the path, so block length and joins between sampled blocks matter.

### Would choosing a new pair each quarter help?

A **walk-forward** test repeats the whole decision in order. Use the previous twelve months to select the best net-performing pair, then use it for the following quarter. Do that again at the next boundary. The trade cost at a switch depends on the change in actual position, including when the parameter pair changes.

The difference between two cumulative log wealth entries gives the log wealth change over the training window. `searchsorted` finds the array positions of the dates, and `pos_wf[a:e]` writes the chosen positions into the following quarter only.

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

The quarterly replay gives +136% versus +203% for holding over January 2021 to December 2025. The most frequent pair is 48/720, while the original 6/480 pair is picked three times. The walk-forward period starts before the frozen-pair holdout, so compare each rule only with its benchmark over the same dates. The replay prints point estimates and supplies no quarterly-rule standard errors. To add uncertainty for a fixed realized quarterly path, apply paired daily-block resampling over that span. To include variation from reselecting pairs, you would need a resampling design that reruns selection using each replay's available past.

Use the final figure for the later-period frozen pair. Check that all three lines start in August 2022 and read each endpoint against the corresponding strategy in the later-period table.

```python hide
fig, ax = plt.subplots(figsize=(8, 4))
tl = full[live]
ax.plot(tl[::24], 100 * (np.cumprod(1 + d["bot (6h/480h), 0.1% per trade"]) - 1), color=C.blue, label="the client's pair, 0.1% per trade")
ax.plot(tl[::24], 100 * (np.cumprod(1 + d["buy and hold"]) - 1), color=C.red, label="buy and hold")
ax.plot(tl[::24], 100 * (np.cumprod(1 + d["half invested"]) - 1), color=C.aqua, label="half invested")
ax.set(ylabel="cumulative return (%)", title="After launch the bot earned less than holding, with similar risk-adjusted return"); ax.legend(fontsize=8)
fig.autofmt_xdate(); plt.show()
```

The bot finishes between holding and the half-invested benchmark. This is a replay of historical prices under a fill and fee assumption. It contains no evidence of orders placed by the client.

::: details Memo to the client
**Do not use the 40% backtest as a reason to trade the bot. The corrected test does not establish an advantage.**

I reproduced +39.4% for the best of 36 settings. The original calculation credited the signal with a price move that had already happened by the time the signal was known. The same settings earned +11.9% after correcting the timing and +5.4% after charging 0.10% per trade. At a 0.20% fee the return turned negative.

Searches with the price changes shifted in time often reached the corrected gain. The comparison puts that gain in context and leaves its cause unresolved.

In the later historical replay the bot gained about 152% and holding gained about 276%, under the assumptions above. The bot's Sharpe, a measure of average return relative to variability, was close to holding with substantial uncertainty. Choosing new settings each quarter also left the bot behind holding on that replay's dates.

Before relying on a claim about execution, test a frozen rule prospectively with recorded prices, fees and order sizes. This review addresses the backtest, and a decision about your savings requires advice tailored to your circumstances.
:::

## What to charge and what to say no to

Quote USD 800 to 1,300 for 12 to 16 hours as an assumed price for the memo, comparisons and rerunnable code. Treat a later rerun with fee and execution records as a separate item.

Keep the work scoped to evaluating the claim. Decline a forecast, a recommendation about the client's savings, and more tuning on the same history. Any new rule selected on this file needs a fresh test period.
