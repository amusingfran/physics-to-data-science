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

A friend shows you a backtest: a simple rule that holds the US stock market when it is above its moving average and sits in cash otherwise, with a Sharpe ratio of 1.3. They found it after trying a couple of hundred variants, and asks whether to trust it. The decision is yours to make about the evidence: is the number measuring the rule or the way it was measured, and what survives delay, costs and the number of tries? This chapter is about method and honest verdicts. It is education, not investment advice, and it never says what to trade.

## The data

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

## The same rule, with and without one line of code

A rule computed from the close of day $t$ can be traded only after that close. If the backtest multiplies the signal of day $t$ by the return of day $t$, the rule earns the move that produced its own signal. The code looks innocent. In the physics lab it is the equivalent of letting the detector trigger on a signal that is recorded after the event.

The table compares the same 200-day rule, a long position when the market index is above its 200-day average and cash at the risk-free rate otherwise, computed three ways, with buy and hold and an equal-weight mix of the ten industries (rebalanced daily, with no cost charged to it, which flatters it). Sharpe ratios are of daily excess returns, annualised, with block-bootstrap standard errors (21-day blocks). Costs are 5 basis points per unit of position change, an assumption.

The same-day version earns a Sharpe of 1.33 and 14.1% a year in excess of cash. Delay it by one day and it is 0.61 and 6.5%, and with costs 0.58 and 6.2%, against 0.45 and 7.3% for buy and hold (standard errors 0.12 to 0.14 on every Sharpe ratio). The rule trades 5.6 times a year and is invested 74% of the time. The bug alone made 7.6 percentage points a year. Note also that the honest rule earns about a point less than holding (6.2% against 7.3%); its higher Sharpe ratio comes from a smaller risk, not a bigger return.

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

```python hide
fig, ax = plt.subplots(figsize=(9, 4))
for k, c in zip(["rule, signal earns the same day", "rule, one day later, 5 bp per trade", "buy and hold (market)", "equal weight, ten industries"], [C.orange, C.blue, C.muted, C.aqua]):
    ax.plot(d.date, np.cumprod(1 + cases[k] + rf), color=c, label=k)
ax.set(yscale="log", ylabel="growth of 1 dollar (log scale)", title="One line of code turns a market-timing rule into a money machine"); ax.legend(fontsize=8)
plt.show()
```

## Two hundred strategies

Now the second way to fool yourself. If you try $N$ strategies that all have zero true Sharpe ratio and keep the best, the best is positive. How positive depends on $N$ and on how noisy a Sharpe ratio is. With ten years of daily data one Sharpe estimate has a standard deviation of $1/\sqrt{10} = 0.32$. Simulating 200 pure-noise strategies of ten years each, the best has a median Sharpe of 0.85, and a 95th percentile of 1.08. The formula for the expected maximum of $N$ standard normals, $\sigma\,[(1-\gamma)\Phi^{-1}(1-1/N) + \gamma\,\Phi^{-1}(1-1/(Ne))]$ with $\gamma$ Euler's constant, gives 0.87; the cruder $\sigma\sqrt{2\ln N}$ gives 1.03. A backtest with a Sharpe of 1 after 200 tries is what noise produces.

Our family is 200 moving-average lengths from 5 to 403 days, over 63 years, with a one-day delay and 5 basis points. Their Sharpe ratios run from 0.47 to 0.70; the best is a 7-day average, 0.70, against 0.45 for buy and hold. These 200 strategies are far from independent (median correlation between columns 0.85, spread of Sharpe ratios only 0.04), so "200 trials" overstates the effective number, but how much is hard to say, and the safe move is to test the whole family.

The deflated Sharpe ratio asks: given $N$ trials, what is the probability that the best one's true Sharpe ratio is above what the best of $N$ zero-Sharpe strategies would show? With 63 years of data a single estimate has a standard deviation of only $1/\sqrt{63} = 0.13$ per year, so the luck threshold is small: 0.20 for 10 trials and 0.35 for 200 trials. The probability is 1.000 for one and ten trials and 0.997 for 200. By this measure the number of tries does not explain a Sharpe of 0.70. Long samples help.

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

```python
def deflated_sharpe(sr, n_trials, sr_sd, n_obs, skew=0.0, kurt=3.0):
    """Probability that the true Sharpe exceeds what the best of n_trials zero-Sharpe strategies would show.
    sr, sr_sd are per-period (not annualised); kurt is the ordinary kurtosis (3 for a normal)."""
    sr0 = expected_max_sharpe(n_trials, sr_sd)
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(n_obs - 1) / np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)))
x = EX[:, k]
args = dict(sr=x.mean() / x.std(ddof=1), n_obs=T, skew=stats.skew(x), kurt=stats.kurtosis(x, fisher=False))
sd_indep = 1 / np.sqrt(T)                                        # sd of one per-day Sharpe estimate when the true value is zero
for nt in [1, 10, 200]:
    print(f"trials counted = {nt:3d}: luck threshold {np.sqrt(252) * expected_max_sharpe(nt, sd_indep):.2f} (annualised), probability the true Sharpe is above it = {deflated_sharpe(n_trials=nt, sr_sd=sd_indep, **args):.3f}")
```

## Is it just luck? A null distribution

The deflated Sharpe ratio assumes the trials are independent and the returns normal. A null distribution that needs neither: keep every position series exactly as it is, so trading frequency and costs do not change, and slide the market's return series around the 63 years by a random number of days, at least one year. Timing skill is now destroyed, but the autocorrelation of positions, the fat tails and the equity premium (positions are long 74% of the time) are kept. Take the best of the 200 rules on each shifted version. If the observed best is within that distribution, it is what a search over this family gives for free.

It is not. The shifted-return null has a median of 0.43 and a 95th percentile of 0.55; the observed best is 0.70, with $p = 0.001$ (1500 shifts, so the smallest possible p is about 0.0007). Buy and hold on this scale is 0.45, right in the middle of the null. A significant p-value says the timing is not luck. It does not say the rule is a strategy. Two checks follow.

How sensitive is it to costs? The best rule trades 47 times a year. Its Sharpe is 0.93 with no costs, 0.70 at 5 basis points, 0.48 at 10, $-0.20$ at 25 and $-1.30$ at 50. It is below buy and hold from about 11 basis points. The 5 basis points are a guess for every era, and the effect lives in the 1960s to 1990s, when trading was plausibly dearer; I did not measure that. By era the rule's Sharpe (with 5 basis points) against buy and hold is 1.92 against 0.18 in 1963-1979, 1.20 against 0.73 in 1980-1999, $-0.35$ against 0.11 in 2000-2012 and 0.33 against 0.78 in 2013-2026.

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

```python hide
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(null, bins=40, color=C.muted, alpha=.7, label="best of 200 rules, returns slid by a random shift")
ax.axvline(obs_stat, color=C.blue, lw=2, label=f"observed best rule: {obs_stat:.2f}")
ax.axvline(np.sqrt(252) * mrf.mean() / mrf.std(), color=C.orange, lw=2, label="buy and hold")
ax.set(xlabel="annualised Sharpe ratio of the best rule", ylabel="shifts (of 1500)", title="The best of 200 rules lies outside what shuffled timing delivers"); ax.legend(fontsize=8)
plt.show()
```

## Walk-forward, and the verdict

A walk-forward test follows the process an analyst could actually have followed. Every year from 1973, choose the best of the 200 lengths by Sharpe ratio over the previous ten years and trade it for the next year only. Out of sample, after 5 basis points of cost: Sharpe 0.73 (SE 0.14), against 0.45 for buy and hold, a difference of +0.28 with a standard error of 0.10. Equal weight of the ten industries is 0.49, only 0.04 above buy and hold (SE 0.03). The median chosen length is 7 days, the range 5 to 353, and the choice changes in 42% of years.

The by-era result is the important one. In 1973-1999 the walk-forward Sharpe is 1.14, against 0.51 for buy and hold and 0.53 for equal weight. In 2000-2012 it is 0.25 against 0.11 and 0.25. In 2013-2026 it is 0.60 against 0.78 and 0.74: below both. Most of the out-of-sample gain is in the first era.

On bitcoin, daily data, the same family with lengths 5 to 204 days and 10 basis points per position change: the best length on 2020-2022 is 110 days with an in-sample Sharpe of 1.53. On 2023-2025 it earns 1.32 (SE 0.54), buy and hold 1.42 (SE 0.55). Only 12% of the lengths beat buy and hold out of sample, and the median Sharpe over all lengths is 1.21. The rule neither failed nor beat the market, and the standard error of 0.54 dwarfs the difference of 0.10.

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

## The verdict, written down

Write it so that someone who skips the rest can still act on it.

**Claim:** a moving-average rule on the US market has a Sharpe ratio of 1.3.
**Finding:** the number comes from trading the signal on the day it was computed. With one day of delay it is 0.6, after 5 basis points of cost 0.58 against 0.45 for buy and hold.
**Luck:** the best of 200 lengths has a Sharpe of 0.70 and the best-of-200 shifted-return null reaches 0.55 at the 95th percentile ($p = 0.001$); deflation for 200 tries leaves 0.997. It is not luck, as a statement about 1963-2026 as a whole.
**But:** it falls below buy and hold at about 10 basis points and is negative by 25, and in 2013-2026 the walk-forward rule trails both holding and equal weight. The effect is in the 1960s to the 1990s.
**What we do not know:** real costs in each era, whether the post-2000 decay is a regime or an effect that was always partly an artefact, and anything about next year.

## Exercises

Four exercises. 22.1: a backtest with an explicit lag and costs, then see the bug. 22.2: the expected best of $N$ noise strategies. 22.3: the Sharpe ratio and its standard error. 22.4: the shifted-return p-value for the best of many columns.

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

**"Our analyst backtested a rule and got a Sharpe of 1.8. Can we use it?"** A good answer asks for the code line that aligns signal and return, repeats the test with a one-period delay, includes costs from a stated assumption, and asks how many variants were tried. It reports the result as a Sharpe with a standard error and a comparison with buy and hold and equal weight.

**"How many years of data do we need?"** A good answer says a Sharpe ratio of 0.5 has a standard error of about $1/\sqrt{\text{years}}$, so to separate 0.5 from 0 at two standard errors you need about 16 years, and to separate two strategies that differ by 0.3 many more; it then offers a longer or a cross-sectional sample.

**"We want to test 40 ideas this quarter."** A good answer registers the list and the evaluation rule in advance, uses a shifted-return or block-bootstrap null for the best of the family, and keeps the last period untouched until one idea is chosen.

## Interview

**You test a rule and the Sharpe ratio is 1.5. What do you check first?**

::: details Answer
That position at time $t$ uses only information up to $t-1$: delay the signal by one period and see what remains. Here the same-day Sharpe was 1.33 and the delayed one 0.58 (after costs). Then costs, then the number of variants tried, then the comparison with buy and hold.
:::

**You tried 200 variants and the best has Sharpe 0.7 over 63 years. Is it luck?**

::: details Answer
Compare it with the best of 200 under a null that destroys timing but keeps everything else, for example circular shifts of returns against positions. Here the null's 95th percentile was 0.55 and $p = 0.001$, so it is not luck. The expected best of 200 noise strategies with a 10-year sample is 0.85, so the same Sharpe in a short sample would say little. Length of the sample matters as much as the count.
:::

**The rule is not luck. Why not trade it?**

::: details Answer
Not luck is not the same as profitable. The edge fell below buy and hold above about 10 basis points of cost for the best length, and out of sample it was concentrated before 2000 (walk-forward Sharpe 1.14 then, 0.60 in 2013-2026 against 0.78 for buy and hold). A significant p-value over a long sample can hide an effect that has decayed.
:::

## Take it further

**Extension.** Replace the single-asset rule by a cross-sectional one: each month hold the three industries with the best past return, skipping the last month. Use the same machinery: one-day delay, costs on turnover, the walk-forward, and a null by shifting the industry labels in time.

**References.**
- Marcos López de Prado, *Advances in Financial Machine Learning* (Wiley, 2018). Chapters on backtesting and the deflated Sharpe ratio.
- David Bailey and Marcos López de Prado, "The deflated Sharpe ratio: correcting for selection bias, backtest overfitting and non-normality", *Journal of Portfolio Management* 40 (2014).
- Halbert White, "A reality check for data snooping", *Econometrica* 68 (2000).
- Andrew Lo, "The statistics of Sharpe ratios", *Financial Analysts Journal* 58 (2002).
