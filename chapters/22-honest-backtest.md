---
id: "22"
title: An honest backtest
part: quant
weeks: "24"
hours: 16
data: [ff_industries, ff_factors, btc_hourly]
summary: Test a trading rule without fooling yourself: one day of delay, costs, a standard error on the Sharpe ratio, the expected best of many tries, and a null distribution for "just luck".
---

## The problem

A colleague says a rule earned a Sharpe ratio of 1.3 in a backtest, a replay of past decisions. The rule holds the US stock market when its value is above its recent average and holds cash otherwise. Your colleague picked it after trying hundreds of variants. Would you sign off on the evidence?

By the end you can

- trace which return a closing signal can earn and charge each change of position,
- estimate uncertainty in a Sharpe ratio, which measures average return above cash per unit of return volatility,
- compare a winning rule with what a search could find by chance under a stated model,
- test a selection process on later data and explain what evidence survives.

Use [compounding and the cash benchmark](19-returns.html), [turnover and walk-forward evaluation](21-factors.html), and [null distributions](04-goodness-of-fit-1.html). The decision here is about evidence for a historical claim.

## The data

| Table | One row | What you use |
|---|---|---|
| `ff_factors`, Kenneth French Data Library | One US trading day | `mkt_rf` is the market's excess return, its return above cash. The cash proxy `rf` is the risk-free rate for that day. Add them to recover the market's total return. |
| `ff_industries`, Kenneth French Data Library | One US trading day | Each of ten columns gives the return of an industry portfolio weighted by the market value of its companies. Average across those columns for a comparison portfolio with equal weights across industries each day. |
| `btc_hourly`, Binance public archive | One hourly BTC/USDT price bar, timestamped at the start of the hour in UTC | Use `close`, the price at the end of the hour. Missing hours require a choice before taking daily closes. |

Returns are decimals in the stock tables. The source loader converts the French library's missing-value codes to `NaN`, Python's missing numeric value. In the setup cell, first trace `merge(..., on="date")`, which keeps dates present in both stock tables. Then follow `mean(axis=1)` across the industry columns of each row.

For Bitcoin, `reindex(full)` places the recorded prices on a complete hourly grid. `ffill()` carries the last known price into a gap. `resample("D").last()` groups by UTC day and takes the last available value on that grid. Read the date range and the missing-data counts before comparing performance.

```python
import numpy as np, pandas as pd
from scipy import stats
from coursekit import load, path, sql, C, style
plt = style()

ff = load("ff_factors"); ind = load("ff_industries"); btc = load("btc_hourly")
d = ff.merge(ind, on="date")
d = d[d.date >= "1963-07-01"].reset_index(drop=True)
names = ["nodur", "durbl", "manuf", "enrgy", "hitec", "telcm", "shops", "hlth", "utils", "other"]
mrf = d.mkt_rf.to_numpy(); rf = d.rf.to_numpy(); r = mrf + rf              # market excess, risk-free, market total return (decimals per day)
ew = d[names].mean(axis=1).to_numpy()                                       # equal-weight ten industries, rebalanced daily
T = len(d)
print(T, "days", d.date.min().date(), "to", d.date.max().date(), "| NaN in the columns used:", int(d[names + ["mkt_rf", "rf"]].isna().sum().sum()))
full = pd.date_range(btc.ts.min(), btc.ts.max(), freq="h")
px = btc.set_index("ts").close.reindex(full).ffill()
bd = px.resample("D").last()
print("bitcoin:", len(btc), "hourly rows,", len(full) - len(btc), "missing hours filled with the last price ->", len(bd), "daily closes")
print("annual excess return and Sharpe of the market, whole sample: %.1f%%, %.2f" % (252 * 100 * mrf.mean(), np.sqrt(252) * mrf.mean() / mrf.std()))
```

The stock sample contains 15,940 trading days, from July 1963 through October 2026. The columns used have no missing values after the join and date filter.

Bitcoin starts with 52,577 recorded hours. The code fills 31 gaps, then constructs 2,192 daily closes. A filled price is a carry-forward assumption. Trades during those hours could have occurred at other prices.

## The same rule, with and without one line of code

### Which day's move can you earn?

A **moving average** is the mean of the latest prices in a window. Here you average the level of a total-return index, the value of reinvesting in the market starting from one unit. For three illustrative closes of 100, 102 and 104, the last three-close average is $(100+102+104)/3=102$. The close of 104 is above it, so the rule signals to hold the market.

The **signal** is the decision computed at the close. The **position** is the exposure held over a return interval, here one for the market and zero for cash. In this model a signal at close $t$ sets the position for the next close-to-close return. Applying it to the return ending at close $t$ creates **look-ahead**, because the calculation uses information from the end of the interval to decide exposure for that same interval. The one-day alignment assumes you can act at the boundary between the two return intervals. Real fills can differ.

Trace the five signals from exercise 22.1. The signal to leave at the third close takes effect over day four. Assume zero position before day one and a cost of 0.10% each time the position changes.

| Day | Asset return | Signal at close | Position with one-day delay | Cost | Net return |
|---|---:|---:|---:|---:|---:|
| 1 | 1% | 1 | 0 | 0 | 0 |
| 2 | −2% | 1 | 1 | 0.10% | −2.10% |
| 3 | 3% | 0 | 1 | 0 | 3% |
| 4 | 1% | 1 | 0 | 0.10% | −0.10% |
| 5 | −1% | 1 | 1 | 0.10% | −1.10% |

Let $x_t$ be the asset return above cash on day $t$, $s_t$ the signal at that close, $w_t=s_{t-1}$ the position, and $c$ the cost per unit of position change. The rule's net excess return $y_t$ is

$$y_t=w_t x_t-c|w_t-w_{t-1}|.$$

The absolute change $|w_t-w_{t-1}|$ is the rule's **turnover**, the amount traded. On day four in the example, that change is $|0-1|=1$. You pay for leaving even though your market exposure that day is zero. One **basis point** (bp) is 0.01 percentage points, so the stock test's 5 bp is a cost fraction of $0.0005$.

**Quick check.** In the table, which positive return disappears if you use the same-day signal with zero costs?

::: details Answer
Day three's 3% return disappears. The signal to leave was computed only after that return was recorded.
:::

### What survives delay and costs?

Compare three versions of the 200-day rule. Read the next cell in passes. First, `np.cumprod(1 + r)` multiplies successive daily growth factors to get index levels. The moving average function `sma` inserts a zero before computing cumulative sums, then subtracts the sum just before a window from the sum at its end. The rule stays in cash until an average is available.

Next, follow `backtest`. `np.r_` joins the initial cash positions and the lagged signals. `np.diff(..., prepend=0.0)` subtracts each previous position from the current one and measures the first move from cash. The function returns both the net excess returns and the positions so you can check alignment separately from costs.

Recall the [Sharpe ratio](21-factors.html). The code estimates it as $\sqrt{P}\bar x/s$, where $\bar x$ and $s$ are the mean and sample standard deviation of daily excess returns, and $P=252$ is the stock trading-day convention for one year. `ddof=1` divides the sum of squared deviations by the observation count minus one when computing the sample variance. Annual excess return in the table is $P\bar x$, converted to percent. This is a scaled mean. The growth chart compounds each day's total return.

A **standard error** (SE) measures how much an estimate would vary across repetitions. In the [block bootstrap](19-returns.html), you assemble each repeat by drawing consecutive stretches of days with replacement to retain some local dependence. Here `block_idx` constructs 1,000 index paths from 21-day stretches, wrapping at the end and trimming each path to the sample length. `x[i]` gathers the returns for each path and `sharpe` reduces the last axis, days, to one estimate per path. Their spread gives the SE.

```python
idx = np.cumprod(1 + r)                                          # market total-return index
def sma(x, n):
    cs = np.cumsum(np.insert(x, 0, 0.0)); out = np.full(len(x), np.nan); out[n - 1:] = (cs[n:] - cs[:-n]) / n
    return out
sig = (idx > sma(idx, 200)).astype(float); sig[:199] = 0            # known at the close of day t

def backtest(excess, signal, cost=0.0, lag=1):
    """Daily excess return of a long-or-cash rule. position(t) = signal(t - lag); cost per unit of position change."""
    pos = np.r_[np.zeros(lag), signal[:len(signal) - lag]] if lag else signal
    return pos * excess - cost * np.abs(np.diff(pos, prepend=0.0)), pos

def block_idx(n, B, blk, rng):
    nb = -(-n // blk); st = rng.integers(0, n, size=(B, nb))
    return ((st[:, :, None] + np.arange(blk)[None, None, :]) % n).reshape(B, -1)[:, :n]
def sharpe(x): return np.sqrt(252) * x.mean(-1) / x.std(-1, ddof=1)
BI = block_idx(T, 1000, 21, np.random.default_rng(22))              # one set of block-bootstrap index paths, reused
def sh_se(x, idx=None):
    i = BI if idx is None else idx
    return float(sharpe(x)), float(sharpe(x[i[:, :len(x)]]).std())

cases = {"buy and hold (market)": mrf, "equal weight, ten industries": ew - rf}
for k, (lab, lag, c) in {"rule, signal earns the same day": ("lag0", 0, 0.0), "rule, one day later, no costs": ("lag1", 1, 0.0), "rule, one day later, 5 bp per trade": ("lag1c", 1, 0.0005)}.items():
    cases[k] = backtest(mrf, sig, c, lag)[0]
rows = [(k, 252 * 100 * v.mean(), *sh_se(v)) for k, v in cases.items()]
print(pd.DataFrame(rows, columns=["1963-07 .. 2026-10", "excess return %/yr", "Sharpe", "SE"]).round(2).to_string(index=False))
pos1 = backtest(mrf, sig, 0.0005, 1)[1]
print(f"position changes: {np.abs(np.diff(pos1)).sum():.0f} in {T/252:.0f} years = {np.abs(np.diff(pos1)).sum() / (T/252):.1f} a year; time invested {100*pos1.mean():.0f}%")
```

| Version | Excess return (%/yr) | Sharpe | SE |
|---|---:|---:|---:|
| Buy and hold the market | 7.28 | 0.45 | 0.13 |
| Equal weight across industries | 7.62 | 0.50 | 0.13 |
| Same-day signal | 14.06 | 1.33 | 0.12 |
| One-day delay, before costs | 6.49 | 0.61 | 0.14 |
| One-day delay, with costs | 6.21 | 0.58 | 0.14 |

Compare the same-day and delayed rows before costs. The gap is $14.06-6.49=7.57$ percentage points a year from alignment alone. Then compare the two delayed rows to isolate the assumed cost.

The delayed rule changes position 357 times, or 5.6 times per year. It holds the market on 74% of trading days. The delayed rule with costs has less excess return than buy and hold and a higher Sharpe because its daily returns vary less. The equal-weight portfolio incurs no rebalancing charge in this comparison, which favors it.

Run the plotting cell to see what the timing error does to compounded wealth. The code adds the cash return back before compounding. Follow the gap between the same-day and delayed paths on the log scale, where equal vertical steps represent equal growth factors.

```python hide
fig, ax = plt.subplots(figsize=(9, 4))
for k, c in zip(["rule, signal earns the same day", "rule, one day later, 5 bp per trade", "buy and hold (market)", "equal weight, ten industries"], [C.orange, C.blue, C.muted, C.aqua]):
    ax.plot(d.date, np.cumprod(1 + cases[k] + rf), color=c, label=k)
ax.set(yscale="log", ylabel="growth of 1 dollar (log scale)", title="One line of code turns a market-timing rule into a money machine"); ax.legend(fontsize=8)
plt.show()
```

## Two hundred strategies

### How much can a search find in noise?

Imagine three rules with estimated Sharpe ratios of −0.3, 0 and 0.3 in one run. Selecting the largest reports 0.3. Even if the estimates are centered on zero over repeated runs, selecting the winner systematically favors unusually good observations. This is **selection bias**.

Now simulate independent strategies with zero average return and the same amount of data per strategy. The array `z` has a repeat axis, a strategy axis and a day axis, in that order. `mean(-1)` and `std(-1)` summarize days, leaving one estimate per repeat and strategy. `max(1)` picks a fresh winner in each repeat. Compare the variation of one estimate with the distribution of those winners.

```python
rng = np.random.default_rng(2)
Nt = 200; years = 10; n = 252 * years
def best_of_noise(N, n, B=1000):
    z = rng.standard_normal((B, N, n)).astype(np.float32)
    s = np.sqrt(252) * z.mean(-1) / z.std(-1)
    return s.max(1), s.std()
best, sd1 = best_of_noise(Nt, n, 300)
print(f"{Nt} strategies of pure noise, {years} years each: single-strategy Sharpe sd {sd1:.2f}; best of {Nt}: median {np.median(best):.2f}, 95th percentile {np.quantile(best, .95):.2f}")
g = np.euler_gamma
def expected_max_sharpe(n_trials, sr_sd):
    """Expected maximum of n_trials Sharpe ratios that are all really zero, each with standard deviation sr_sd."""
    if n_trials < 2: return 0.0
    return sr_sd * ((1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
print(f"formula: {expected_max_sharpe(Nt, 1 / np.sqrt(years)):.2f}; sqrt(2 ln N) x sd = {np.sqrt(2 * np.log(Nt)) / np.sqrt(years):.2f}")
```

| Quantity for the independent-noise example | Annualised Sharpe scale |
|---|---:|
| Standard deviation of one estimate | 0.32 |
| Median winning estimate | 0.85 |
| 95th percentile of the winning estimate | 1.08 |
| Approximation to the mean winning estimate | 0.87 |
| Rough large-search approximation to the mean | 1.03 |

These runs search 200 independent strategies with ten years of daily data each. A winner near a Sharpe of one fits within the range of this noise experiment. The median is the midpoint across repeat winners. The expected maximum averages their values and answers a different question.

::: details Going deeper
For independent daily returns with zero true Sharpe, the large-sample annualised standard error is approximately $\sigma=\sqrt{P/n}=1/\sqrt{Y}$, where $n$ is the number of observations, $P$ the periods per year, and $Y=n/P$ the sample length in years. Here $1/\sqrt{10}$ rounds to 0.32.

For $N>1$ independent, approximately normal Sharpe estimates centered at zero, the expected maximum is approximately

$$\sigma[(1-\gamma)\Phi^{-1}(1-1/N)+\gamma\Phi^{-1}(1-1/(Ne))].$$

$\Phi^{-1}$ is the standard normal quantile function. In Python, `stats.norm.ppf(q)` returns the value with fraction `q` of the standard normal distribution below it. The approximation blends two upper quantiles using the Euler–Mascheroni constant $\gamma$. Here $e$ is the base of natural logarithms. A rougher large-$N$ approximation is $\sigma\sqrt{2\ln N}$, where $\ln$ denotes the natural logarithm. For one trial the expected maximum is its mean, zero.

Exercise 22.3 uses the large-sample standard error for independent, identically distributed Gaussian returns. Set $a=\bar x/s$ on the original time scale, then compute $\sqrt{(1+a^2/2)/n}\sqrt{P}$ for the annualised SE. With illustrative returns of $-1\%,1\%,3\%$, the mean is $1\%$ and the sample standard deviation is $\sqrt{(2^2+0^2+2^2)/2}=2\%$. Thus $a=0.5$ and the formula at $P=1$ gives $\sqrt{(1+0.5^2/2)/3}\approx0.61$. The tiny example shows the arithmetic. It is too short to rely on the approximation.

Andrew Lo discusses Sharpe uncertainty and serial dependence in "The statistics of Sharpe ratios", *Financial Analysts Journal* 58 (2002).
:::

### How alike are the actual rules?

Now search the stock data using 200 lengths from 5 to 403 trading days. Read the arrays from top to bottom. `column_stack` makes each candidate signal one column and each date one row. `SIG[:-1]` drops the last row so that adding an initial cash row places every decision one day later in `POS`. The column `mrf[:, None]` has one return per date, which NumPy applies across all positions that day. Subtract `CS`, the costs, to get `EX`.

`EX.T` puts days last for `sharpe`, and `argmax()` returns the column number of the best estimate. Read the overall range and correlation now. Save the cost and era lines for the next section.

```python
lens = np.arange(5, 405, 2)                                     # 200 moving-average lengths: the strategy family
SIG = np.column_stack([np.nan_to_num((idx > sma(idx, L)).astype(float)) for L in lens])
POS = np.vstack([np.zeros((1, 200)), SIG[:-1]])                   # one day of delay
CS = 0.0005 * np.abs(np.diff(POS, axis=0, prepend=0.0))
EX = POS * mrf[:, None] - CS                                    # net daily excess returns, 200 columns
shs = sharpe(EX.T)
k = int(shs.argmax())
print(f"200 moving-average lengths, 1963-2026, one day delay, 5 bp: Sharpe from {shs.min():.2f} to {shs.max():.2f}; best L = {lens[k]} with {shs[k]:.2f}; buy and hold {sharpe(mrf):.2f}")
print(f"trades per year for the best: {np.abs(np.diff(POS[:, k])).sum() / (T/252):.1f}")
print("best rule, Sharpe by cost per unit of position change (bp):", {int(c * 1e4): round(float(sharpe(POS[:, k] * mrf - c * np.abs(np.diff(POS[:, k], prepend=0.0)))), 2) for c in [0, .0005, .001, .0025, .005]})
yr_ = d.date.dt.year.to_numpy()
print("best rule vs buy and hold by era (5 bp):", {f"{a}-{b}": (round(float(sharpe(EX[(yr_ >= a) & (yr_ <= b), k])), 2), round(float(sharpe(mrf[(yr_ >= a) & (yr_ <= b)])), 2)) for a, b in [(1963, 1979), (1980, 1999), (2000, 2012), (2013, 2026)]})
sd_trials = shs.std()
print(f"spread of the 200 Sharpe ratios: {sd_trials:.2f}; neighbouring lengths are almost the same strategy (median correlation between columns {np.median(np.corrcoef(EX.T)[np.triu_indices(200, 1)]):.2f})")
```

The individual Sharpes range from 0.47 to 0.70. The winner is the 7-day average. Buy and hold scores 0.45 over the same period.

The median correlation between strategy returns is 0.85. Correlation measures how closely two series move together. The spread of their Sharpe estimates is 0.04. Counting related lengths as independent trials overstates the number of distinct chances to get lucky within this family.

**Quick check.** If you add an exact copy of a rule to the search, what happens to the winning Sharpe in any repeat?

::: details Answer
It stays the same. Both copies always earn the same returns, so the extra column gives the search no new chance to find a larger score.
:::

### How high is the benchmark for the winner?

The **deflated Sharpe ratio** is an approximate score comparing a selected Sharpe estimate with a benchmark adjusted for multiple trials. Here that benchmark is the expected winner from independent zero-Sharpe trials. Over about 63 years the independent zero-Sharpe standard error on the annualised scale is about $1/\sqrt{63}=0.13$. The threshold from the search rises with more trials and falls as individual estimates become more precise.

In the code, `args` is a dictionary of named function inputs. `**args` passes those inputs by name. The calculation uses daily Sharpe units internally and converts the printed threshold to the annual scale. Watch how the score changes as you vary the trial count.

```python
def deflated_sharpe(sr, n_trials, sr_sd, n_obs, skew=0.0, kurt=3.0):
    """Approximate score against a benchmark for the best of n_trials zero-Sharpe strategies.
    sr, sr_sd are per-period (not annualised); kurt is the ordinary kurtosis (3 for a normal)."""
    sr0 = expected_max_sharpe(n_trials, sr_sd)
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n_obs - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)))
x = EX[:, k]
args = dict(sr=x.mean() / x.std(ddof=1), n_obs=T, skew=stats.skew(x), kurt=stats.kurtosis(x, fisher=False))
sd_indep = 1 / np.sqrt(T)                                        # sd of one per-day Sharpe estimate when the true value is zero
for nt in [1, 10, 200]:
    print(f"trials counted = {nt:3d}: luck threshold {np.sqrt(252) * expected_max_sharpe(nt, sd_indep):.2f} (annualised), deflated score = {deflated_sharpe(n_trials=nt, sr_sd=sd_indep, **args):.3f}")
```

| Trials counted | Annualised benchmark | Deflated Sharpe score |
|---:|---:|---:|
| 1 | 0.00 | 1.000 |
| 10 | 0.20 | 1.000 |
| 200 | 0.35 | 0.997 |

The output labels the score as a probability. Interpret it as approximate evidence against a Sharpe at or below the benchmark under the calculation's assumptions. A printed 1.000 reflects rounding. The calculation illustrates the effect of sample length, but its independent-trials benchmark and sampling assumptions give limited guidance for this related family on one market history.

::: details Going deeper
The code passes the daily Sharpe estimate $a$, benchmark $a_0$, and sample count $n$ into the standard normal cumulative distribution function, `stats.norm.cdf`. Its argument is

$$(a-a_0)\sqrt{n-1}/\sqrt{1-g_1 a+(g_2-1)a^2/4}.$$

Here $g_1$ is skewness, a measure of asymmetry, and $g_2$ is kurtosis, the fourth standardized moment with normal value three. The correction allows these moments of an individual return series to differ from the Gaussian values. Serial dependence between days and the dependence among candidate rules remain outside this calculation.
:::

## Is it just luck? A null distribution

### What if you kept the trading schedule and changed the timing?

Use the idea from [Chapter 4](04-goodness-of-fit-1.html). A **null distribution** describes scores you would see if the model under test held and you repeated the analysis. Here the reference asks how well the whole search can do when the recorded positions meet market history at different alignments. A **circular shift** moves values by a fixed offset and wraps entries displaced at one end around to the other.

For a hand example, take returns of $2\%,-1\%,3\%,0\%$. A left shift of one gives $-1\%,3\%,0\%,2\%$. A position pattern of cash, market, cash, market earns $-1\%,0\%$ on its invested days in the original alignment and $3\%,2\%$ in the shifted alignment. Its trades and fees have stayed fixed. Repeat the shift against every candidate position pattern together, then pick the best score on that alignment.

The shifts preserve the return values, their sequence up to the wrap, and the dependence among candidate position patterns. They retain the positive average market return and allow a long position to benefit from it. The reference assumes substantially displaced alignments are suitable comparisons for timing. Returns and trading rules derived from those returns may behave differently in different eras, so the shift test is conditional on that choice of reference.

Read the cell in three parts. First, the generator samples 1,500 shifts with at least 252 trading days of separation around the circle. Next, `best_under_shifts` uses the same displaced returns for all columns on each repeat. The statistic uses a net mean but approximates the variance with a gross second moment, the average squared return before fees. Finally, compare the observed maximum with the shifted maxima using the same score.

```python
rng = np.random.default_rng(23)
M = 1500
shifts = rng.integers(252, T - 252, size=M)
def best_under_shifts(gross_excess, P, costs_total):
    """Best-of-columns Sharpe-like statistic when the return series is circularly shifted against the positions."""
    out = np.empty(len(shifts))
    for a in range(0, len(shifts), 250):
        sh = shifts[a:a + 250]
        ii = (np.arange(T)[None, :] + sh[:, None]) % T
        Rm = gross_excess[ii]
        m = (Rm @ P - costs_total[None, :]) / T
        s2 = ((Rm ** 2) @ P) / T
        out[a:a + 250] = (np.sqrt(252) * m / np.sqrt(np.maximum(s2 - m ** 2, 1e-18))).max(1)
    return out
cost_tot = CS.sum(0)
obs_stat = (lambda m, s2: np.sqrt(252) * m / np.sqrt(s2 - m ** 2))((mrf @ POS - cost_tot) / T, ((mrf ** 2) @ POS) / T).max()
null = best_under_shifts(mrf, POS, cost_tot)
p = (1 + (null >= obs_stat).sum()) / (1 + len(null))
print(f"observed best-of-200 statistic {obs_stat:.2f}; shifted-return null: median {np.median(null):.2f}, 95th percentile {np.quantile(null, .95):.2f}; p = {p:.3f}")
print(f"for reference, buy and hold has the same statistic of {np.sqrt(252) * mrf.mean() / np.sqrt((mrf**2).mean() - mrf.mean()**2):.2f}")
```

::: details Going deeper
The matrix `Rm` has one row per shift in the current batch. `Rm @ P` sums the returns earned by each position column for each shift. Subtracting `costs_total` and dividing by the number of days gives the net daily mean $m$.

Since the positions are zero or one, `(Rm ** 2) @ P` sums squared gross returns for each rule. Dividing by the day count gives the gross second moment $q$. The approximate variance is $q-m^2$. An exact variance of net returns would square returns after subtracting each day's fee. The code limits work to batches of 250 shifts to keep the matrices smaller and takes the maximum along the rule axis.
:::

The **reference tail fraction** here measures the upper-tail frequency under the shift reference. If $B$ is the number of shifts and $b$ counts shifted maxima at least as large as the observed maximum, the code uses $(1+b)/(1+B)$. For example, if the observed score is 6 and the shifted maxima are 2, 4, 6 and 9, the estimate is $(1+2)/(1+4)=3/5$. Count ties. For the actual simulation the floor is $1/(1+1500)$, about 0.0007.

| Comparison on the shift statistic | Score |
|---|---:|
| Median best shifted rule | 0.43 |
| 95th percentile of best shifted rule | 0.55 |
| Observed best rule | 0.70 |
| Buy and hold | 0.45 |

The fraction rounds to 0.001. The observed alignment need not be exchangeable with these restricted shifts, so the label “p-value” in the output is only approximate. On this history, the observed family winner is unusual relative to the chosen displaced alignments. The inference covers this family and this reference. It gives no estimate of future performance or of what another search would find.

Plot the shifted maxima and locate the line for the observed winner. Buy and hold, which has no timing switch, lies near the middle of the reference distribution.

```python hide
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(null, bins=40, color=C.muted, alpha=.7, label="best of 200 rules, returns slid by a random shift")
ax.axvline(obs_stat, color=C.blue, lw=2, label=f"observed best rule: {obs_stat:.2f}")
ax.axvline(np.sqrt(252) * mrf.mean() / mrf.std(), color=C.orange, lw=2, label="buy and hold")
ax.set(xlabel="annualised Sharpe ratio of the best rule", ylabel="shifts (of 1500)", title="The best of 200 rules lies outside what shuffled timing delivers"); ax.legend(fontsize=8)
plt.show()
```

**Quick check.** Why compare with the best shifted rule even if you already know the real winner?

::: details Answer
The observed score benefited from searching every length. Each shifted repeat needs the same chance to pick a winner. Keeping only the original winner would answer a different question.
:::

### How much depends on fees and the era?

Return to the cost and era lines from the moving-average search. The 7-day winner changes position 47 times per year. Vary the cost while keeping that rule fixed. The rates are assumptions applied equally across eras.

| Cost per position change (bp) | Sharpe of the 7-day rule |
|---:|---:|
| 0 | 0.93 |
| 5 | 0.70 |
| 10 | 0.48 |
| 25 | −0.20 |
| 50 | −1.30 |

Buy and hold scores 0.45. The rule is slightly above that at 10 bp. Straight-line interpolation between the 10 and 25 bp rows gives a crossing near $10+15(0.48-0.45)/(0.48+0.20)\approx11$ bp. Treat that as a rough guide from rounded values. The code tested only the listed fees.

| Era | Fixed 7-day rule at 5 bp | Buy and hold |
|---|---:|---:|
| 1963–1979 | 1.92 | 0.18 |
| 1980–1999 | 1.20 | 0.73 |
| 2000–2012 | −0.35 | 0.11 |
| 2013–2026 | 0.33 | 0.78 |

The strongest results come before 2000. Earlier trading may have been dearer, but this test contains no measurements of historical execution costs. These era scores describe a rule chosen with the whole sample in view. The next test makes the choice anew using only earlier data.

## Walk-forward, and the verdict

### What would you have selected at the time?

In [walk-forward evaluation](21-factors.html), you repeat selection on past observations and score on the following unseen period. Suppose candidates A and B have training Sharpes of 0.6 and 0.4 and later Sharpes of 0.1 and 0.7. Select A and record 0.1 for the later period. If you pick B because of the 0.7, you have used the evaluation period for selection.

The stock test starts in 1973. For test year $y$, `train` is a Boolean mask, an array of true or false values selecting rows from years $y-10$ through $y-1$. A second mask, `test`, selects year $y$. The code scores every column on `train`, keeps the winning column, then copies that column's `test` returns into `wf`. Returns measured on those later rows are **out of sample** for that year's choice. The choice of the family and the evaluation procedure can still reflect earlier research on the same history.

Read the first table as a comparison on matching days. The rows use the same bootstrap seed to draw the same stretches for each strategy and the market. The SE of a Sharpe difference comes from subtracting the two scores within each repeat. This **paired** calculation lets the estimates move together when the same stretches are drawn.

```python
years_idx = d.date.dt.year.to_numpy()
wf = np.zeros(T); chosen = []
for y in range(1973, 2027):
    train = (years_idx >= y - 10) & (years_idx < y); test = years_idx == y
    kk = int(sharpe(EX[train].T).argmax()); chosen.append(lens[kk]); wf[test] = EX[test, kk]
span = years_idx >= 1973
b, e = mrf[span], ew[span] - rf[span]
res = []
for lab, x in [("walk-forward rule (choose on 10 years, trade next year)", wf[span]), ("buy and hold (market)", b), ("equal weight, ten industries", e)]:
    ii = block_idx(len(x), 1000, 21, np.random.default_rng(9))
    res.append((lab, 252 * 100 * x.mean(), sharpe(x), sharpe(x[ii]).std(), sharpe(x) - sharpe(b), (sharpe(x[ii]) - sharpe(b[ii])).std() if lab != "buy and hold (market)" else np.nan))
print(pd.DataFrame(res, columns=["1973 .. 2026-10, 5 bp", "excess %/yr", "Sharpe", "SE", "minus buy&hold", "SE of difference"]).round(2).to_string(index=False))
for a, b_ in [(1973, 1999), (2000, 2012), (2013, 2026)]:
    mm = (years_idx >= a) & (years_idx <= b_)
    print(f"  {a}-{b_}: walk-forward Sharpe {sharpe(wf[mm]):.2f}, buy and hold {sharpe(mrf[mm]):.2f}, equal weight {sharpe(ew[mm] - rf[mm]):.2f}")
print("lengths chosen, median and range:", int(np.median(chosen)), (int(min(chosen)), int(max(chosen))), "| share of years the choice differs from the previous year:", round(float(np.mean(np.diff(chosen) != 0)), 2))
```

| Strategy, 1973 through October 2026 | Excess return (%/yr) | Sharpe | SE | Difference from holding | SE of difference |
|---|---:|---:|---:|---:|---:|
| Walk-forward, 5 bp | 8.25 | 0.73 | 0.14 | +0.28 | 0.10 |
| Buy and hold | 7.69 | 0.45 | 0.14 | 0.00 | — |
| Equal weight across industries | 7.97 | 0.49 | 0.14 | +0.04 | 0.03 |

| Test era | Walk-forward Sharpe | Buy and hold | Equal weight |
|---|---:|---:|---:|
| 1973–1999 | 1.14 | 0.51 | 0.53 |
| 2000–2012 | 0.25 | 0.11 | 0.25 |
| 2013–2026 | 0.60 | 0.78 | 0.74 |

The full-period walk-forward advantage is concentrated in the first era. In the most recent era it trails both comparisons. The chosen length has a median of 7 days and a range from 5 to 353. The choice changes in 42% of year-to-year comparisons.

At a year boundary the precomputed daily cost in `EX` assumes you previously held the new rule's position. Your actual position came from the old rule. Stitching the returns can therefore miss a trade or charge for one that did not happen. The first training window also starts in July 1963, so the first calendar year is partial.

Start in cash and carry the actual position across each year boundary. Use the same chosen lengths so the only change is the fee calculation.

```python
actual_pos = np.zeros(T)
for year, length in enumerate(chosen, start=1973):
    rows_year = years_idx == year
    actual_pos[rows_year] = POS[rows_year, np.flatnonzero(lens == length)[0]]
actual_net = actual_pos * mrf - 0.0005 * np.abs(np.diff(actual_pos, prepend=0.0))
print("days changed:", np.count_nonzero(~np.isclose(actual_net[span], wf[span])))
print("Sharpe charging actual trades:", round(sharpe(actual_net[span]), 2))
```

Three daily returns change, while the Sharpe still rounds to 0.73. An unchanged rounded summary can hide incorrect daily charges. The Bitcoin replay below also inherits its rule’s previous position. A fresh account starting in cash would need to pay for opening that position.

**Quick check.** The old rule ends December in cash. The new rule would have been long on the last day of December and is also long on the first trading day of January. What fee does the stitched result miss?

::: details Answer
It misses the entry into the market. The precomputed new-rule column sees a position of one on both days. The actual position goes from zero to one.
:::

### Does the result carry over to Bitcoin?

Use the same decision pattern on daily Bitcoin returns. Search lengths from 5 to 204 days, fit on 2020–2022 and freeze the choice for 2023–2025. `pct_change()` computes each close divided by its preceding close minus one, and the first return is filled with zero because it has no previous close in the sample. The code uses cash at zero and a cost of 10 bp per unit of position change.

Follow `tr` and `te`, the training and testing masks, before looking at `kb`, the winning column index. Bitcoin trades every day, so the Sharpe scale uses $\sqrt{365}$. A separate bootstrap uses 14-day blocks. Compare the frozen winner with holding on the same unseen days.

```python
# the same family on bitcoin, daily: choose on 2020-2022, trade 2023-2025
bx = bd.pct_change().fillna(0).to_numpy(); bidx = np.cumprod(1 + bx)
Lb = np.arange(5, 205, 1)
BS = np.column_stack([np.nan_to_num((bidx > sma(bidx, L)).astype(float)) for L in Lb])
BP = np.vstack([np.zeros((1, len(Lb))), BS[:-1]])
BEX = BP * bx[:, None] - 0.001 * np.abs(np.diff(BP, axis=0, prepend=0.0))          # 10 bp per change of position
by = bd.index.year.to_numpy()
tr, te = by <= 2022, by >= 2023
def sh365(x): return np.sqrt(365) * x.mean(-1) / x.std(-1, ddof=1)
kb = int(sh365(BEX[tr].T).argmax())
ii = block_idx(te.sum(), 1000, 14, np.random.default_rng(4))
f = lambda x: (sh365(x), sh365(x[ii]).std())
print(f"bitcoin, {len(Lb)} lengths, 10 bp per trade: best in 2020-2022 is L = {Lb[kb]}, Sharpe {sh365(BEX[tr, kb]):.2f} in sample")
print("2023-2025 (out of sample): rule Sharpe %.2f (SE %.2f); buy and hold %.2f (SE %.2f)" % (*f(BEX[te, kb]), *f(bx[te])))
print("median out-of-sample Sharpe over all lengths: %.2f; share of lengths that beat buy and hold: %.2f" % (np.median(sh365(BEX[te].T)), np.mean(sh365(BEX[te].T) > sh365(bx[te]))))
```

| Period | Strategy or quantity | Sharpe | SE |
|---|---|---:|---:|
| 2020–2022 | Winning length of 110 days | 1.53 | — |
| 2023–2025 | Frozen 110-day rule | 1.32 | 0.54 |
| 2023–2025 | Buy and hold | 1.42 | 0.55 |
| 2023–2025 | Median across all lengths | 1.21 | — |

Only 12% of lengths beat buy and hold in the test period. The frozen rule trails by 0.10, small relative to the uncertainty in the individual estimates. Those SEs describe the two estimates separately. Estimating the uncertainty of the gap would require a paired comparison, as in the stock test.

## The verdict, written down

You can reproduce the claimed stock Sharpe of 1.33 by letting the closing signal earn the move that produced it. With a one-day delay and 5 bp per position change, the same 200-day rule earns 0.58.

The family winner beats most circular-shift winners on the full history under the stated reference. Its advantage depends on the assumed fees and is concentrated in the early eras. The recent stock comparison and the Bitcoin test give no clear case for persistent outperformance. Real historical costs and the cause of the later decline remain open.

| If you see this | Do this |
|---|---|
| Signal uses the close of the return interval | Trace position and return dates by hand before measuring performance. |
| A rule wins a large search | Repeat the whole search under a stated null. |
| A long-run average hides recent weakness | Compare eras and freeze choices before scoring later data. |

**Recap.** Delay the signal to match the information available. Charge changes in held positions. Compare search winners with search winners. Keep the later test separate from selection.

## Exercises

### 22.1 · Align a trade and charge its cost

Implement `backtest_returns` and use the five-day table to trace the sign and cost of each return. For this exercise take the delay to be an integer from zero to the number of observations. Try zero lag to see how the same-day signal changes exposure.

::: details Hint
Build the position array before calculating returns. Prepend cash when taking differences so that an opening trade counts. Handle zero lag by using the signal directly.
:::

```python exercise=22.1
def backtest_returns(ret, signal, cost, lag=1):
    """Net daily returns of a rule that holds `signal` (0 or 1) times the asset. The position on day t is
    the signal of day t - lag (position 0 for the first `lag` days). Each unit change of position costs `cost`
    (a fraction), charged on the day the position changes. Return an array the length of ret."""
    raise NotImplementedError
```

```python check=22.1
ret = np.array([0.01, -0.02, 0.03, 0.01, -0.01])
sig = np.array([1, 1, 0, 1, 1])
out = backtest_returns(ret, sig, 0.001, lag=1)
pos = np.array([0, 1, 1, 0, 1])
exp = pos * ret - 0.001 * np.abs(np.diff(pos, prepend=0))
assert np.allclose(out, exp), f"position is the previous day's signal; expected {exp}, got {out}"
out0 = backtest_returns(ret, sig, 0.0, lag=0)
assert np.allclose(out0, sig * ret), "lag 0 earns the same day (the look-ahead bug)"
assert len(out) == 5, "same length as the input"
r = np.random.default_rng(0).standard_normal(500) * 0.01
s = (r > 0).astype(float)
assert backtest_returns(r, s, 0.0, 0).sum() > 5 * backtest_returns(r, s, 0.0, 1).sum() + 1, "a signal that knows the same day's sign makes a fortune: that is the bug"
print("22.1 correct")
```

```python solution=22.1
def backtest_returns(ret, signal, cost, lag=1):
    ret, signal = np.asarray(ret, float), np.asarray(signal, float)
    pos = np.r_[np.zeros(lag), signal[:len(signal) - lag]] if lag else signal
    return pos * ret - cost * np.abs(np.diff(pos, prepend=0.0))
```

### 22.2 · Approximate the best Sharpe from noise

Implement the expected maximum in the folded derivation. Take the trial count and the standard deviation of one estimate on the same scale as your desired output.

::: details Hint
Return zero for a single trial before asking for normal quantiles. For more trials, compute the two probabilities first, then pass them to `stats.norm.ppf`.
:::

```python exercise=22.2
def expected_best_sharpe(n_trials, sr_sd):
    """Expected maximum of n_trials independent Sharpe ratios whose true value is zero and whose
    estimation standard deviation is sr_sd. Use the approximation
    sr_sd * ((1 - g) * Phi^-1(1 - 1/N) + g * Phi^-1(1 - 1/(N e))) with g the Euler-Mascheroni constant. Return 0 for N = 1."""
    raise NotImplementedError
```

```python check=22.2
rng = np.random.default_rng(5)
assert expected_best_sharpe(1, 0.3) == 0, "one trial has no selection effect"
for N in [10, 100, 1000]:
    sim = rng.standard_normal((20000, N)).max(1).mean() * 0.5
    got = expected_best_sharpe(N, 0.5)
    assert abs(got - sim) < 0.04, f"N={N}: simulation says {sim:.3f}, got {got:.3f}"
assert expected_best_sharpe(200, 1.0) > expected_best_sharpe(20, 1.0), "more trials, larger expected best"
assert abs(expected_best_sharpe(50, 2.0) - 2 * expected_best_sharpe(50, 1.0)) < 1e-9, "linear in the standard deviation"
print("22.2 correct")
```

```python solution=22.2
def expected_best_sharpe(n_trials, sr_sd):
    if n_trials < 2:
        return 0.0
    g = np.euler_gamma
    return sr_sd * ((1 - g) * stats.norm.ppf(1 - 1 / n_trials) + g * stats.norm.ppf(1 - 1 / (n_trials * np.e)))
```

### 22.3 · Report a Sharpe and its standard error

Use the Gaussian approximation in the folded example. Return the annualised ratio and the annualised SE for the supplied number of periods per year.

::: details Hint
Use the sample standard deviation to get the per-period ratio. Use that ratio inside the SE formula, and multiply both estimates by the square root of the annual period count at the end.
:::

```python exercise=22.3
def sharpe_se_iid(x, periods=252):
    """Annualised Sharpe ratio and its large-sample standard error for independent returns x:
    SE = sqrt((1 + SR_p**2 / 2) / n) * sqrt(periods), with SR_p the per-period Sharpe ratio. Return (sharpe, se)."""
    raise NotImplementedError
```

```python check=22.3
rng = np.random.default_rng(6)
x = 0.0005 + 0.01 * rng.standard_normal(4000)
s, se = sharpe_se_iid(x)
spp = x.mean() / x.std(ddof=1)
assert abs(s - spp * np.sqrt(252)) < 1e-9, "annualise the point estimate by sqrt(periods)"
assert abs(se - np.sqrt((1 + spp ** 2 / 2) / 4000) * np.sqrt(252)) < 1e-9, "standard error formula"
sims = [sharpe_se_iid(0.0005 + 0.01 * rng.standard_normal(4000))[0] for _ in range(400)]
assert abs(np.std(sims) - se) < 0.15 * se, "the formula should match the spread of Sharpe ratios across repeated samples"
assert abs(sharpe_se_iid(x, periods=365)[0] - spp * np.sqrt(365)) < 1e-9, "periods is a parameter"
print("22.3 correct")
```

```python solution=22.3
def sharpe_se_iid(x, periods=252):
    x = np.asarray(x, float); n = len(x)
    spp = x.mean() / x.std(ddof=1)
    return float(spp * np.sqrt(periods)), float(np.sqrt((1 + spp ** 2 / 2) / n) * np.sqrt(periods))
```

### 22.4 · Test the best of a family under circular shifts

Use a matrix with days in rows and one already delayed position series per column. This exercise works without fees and uses the ordinary sample Sharpe for every column. Use that same statistic on the original returns and on each circular shift.

::: details Hint
`np.roll` moves entries and wraps them around. Shape the return vector as `excess[:, None]` before multiplying it by the positions. Take the maximum over columns each time and count ties in the upper tail.
:::

```python exercise=22.4
def shift_pvalue(excess, positions, n_shifts=500, seed=0):
    """Is the best of the columns of `positions` (T x K, values 0/1, already lagged) luck?
    statistic = largest annualised (252) Sharpe ratio of positions[:, k] * excess over k.
    Null: slide `excess` circularly by a random shift between 10 and T - 10 days, keep the positions, recompute the largest.
    Return (observed, p) with p = (1 + #null >= observed) / (1 + n_shifts)."""
    raise NotImplementedError
```

```python check=22.4
rng = np.random.default_rng(7)
T_ = 1500
noise = 0.01 * rng.standard_normal(T_)
P = (rng.uniform(size=(T_, 30)) > 0.5).astype(float)
obs, p = shift_pvalue(noise, P, 300, seed=1)
assert 0.05 < p <= 1, f"random positions on noise are luck; p should not be small, got {p}"
leak = np.column_stack([P[:, :29], (noise > 0).astype(float)])
obs2, p2 = shift_pvalue(noise, leak, 300, seed=1)
assert p2 < 0.01 and obs2 > obs, "one column that knows the sign of the same day's return cannot be luck"
a, _ = shift_pvalue(noise, P[:, :1], 50, seed=2)
want = np.sqrt(252) * (P[:, 0] * noise).mean() / (P[:, 0] * noise).std(ddof=1)
assert abs(a - want) < 1e-6, "the observed statistic is the plain annualised Sharpe ratio of the best column"
print("22.4 correct")
```

```python solution=22.4
def shift_pvalue(excess, positions, n_shifts=500, seed=0):
    excess, positions = np.asarray(excess, float), np.asarray(positions, float)
    T_ = len(excess)
    def stat(x):
        s = x[:, None] * positions
        return (np.sqrt(252) * s.mean(0) / s.std(0, ddof=1)).max()
    rng = np.random.default_rng(seed)
    obs = stat(excess)
    null = np.array([stat(np.roll(excess, int(k))) for k in rng.integers(10, T_ - 10, size=n_shifts)])
    return float(obs), float((1 + (null >= obs).sum()) / (1 + n_shifts))
```

## What a company would ask

**"Our analyst backtested a rule and got a Sharpe of 1.8. Can we use it?"** Ask to see a dated signal, the earliest possible fill and the return the code assigns to it. Replay the rule with that alignment and stated fees. Report the Sharpe, its uncertainty, the search size and both comparison portfolios.

**"How many years of data do we need?"** For independent observations and a small per-period Sharpe, the annualised SE is roughly $1/\sqrt{Y}$ with $Y$ years. To place an estimate of 0.5 two standard errors above zero, solve $2/\sqrt{Y}=0.5$ to get $Y=16$. A gap of 0.3 calls for a paired SE based on how the two strategies move together. More years or data from additional markets can help if they add relevant evidence.

**"We want to test 40 ideas this quarter."** Record the family and scoring rule before looking at the results. Use a reference that repeats the full search and preserves the dependence that matters, such as shifting returns against fixed positions or resampling blocks under an explicit null. Reserve a final period for testing the selected candidate once.

## Interview

**You test a rule and the Sharpe ratio is 1.5. What do you check first?**

::: details Answer
Trace the information available when exposure was set. If a signal uses a daily close, the first daily return it can earn in this model begins at that close. Once the dates line up, add costs, count the variants tried and compare the result with holding.
:::

**You tried 200 variants and the best has Sharpe 0.7 over 63 years. Is it luck?**

::: details Answer
Specify which chance mechanism you are testing. The best shifted rule reaches 0.55 at the 95th percentile and the observed result has a shift p-value of 0.001. That comparison is conditional on the search family and the displaced alignments. In the shorter independent-noise experiment the median winner was 0.85, so sample length and dependence matter.
:::

**The winner is unusual under the shift reference. Would you sign off on its trading evidence?**

::: details Answer
Check costs and the most recent unseen period. The full-sample fixed winner loses its advantage near 11 bp in the cost sensitivity comparison. In 2013–2026 the walk-forward result is 0.60 versus 0.78 for holding. A whole-history p-value leaves both questions open.
:::

## Take it further

**Extension.** At each month end, rank the industries by past return, skipping the most recent month, and hold the top three. This is a cross-sectional rule because you rank assets at the same time. Delay entry, charge turnover on the weights you hold and choose settings on earlier periods. For a timing reference, circularly offset the realised industry-return panel relative to the dated industry assignments. Move the return columns together to preserve their same-day dependence.

**References.**
- Marcos López de Prado, *Advances in Financial Machine Learning* (Wiley, 2018). Chapters on backtesting and the deflated Sharpe ratio.
- David Bailey and Marcos López de Prado, "The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality", *Journal of Portfolio Management* 40 (2014).
- Halbert White, "A reality check for data snooping", *Econometrica* 68 (2000).
