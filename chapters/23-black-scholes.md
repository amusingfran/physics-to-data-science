---
id: "23"
title: "Optional: Black-Scholes is the heat equation"
part: quant
weeks: "24"
hours: 8
data: [ff_factors, fred_rates]
summary: Map the Black-Scholes equation onto the heat equation, price an option three ways that agree, back out implied volatility, and measure how well delta hedging works with real daily returns.
---

## The problem

A bank's risk team asks whether a daily hedge makes it safe to sell a call. A European call gives its buyer the right to buy an asset at an agreed price on one date, the expiry. The seller collects a **premium**, the price of the option, today and owes the buyer any **payoff**, the amount the contract pays, at expiry. A hedge is an offsetting position that reduces exposure to price moves. When the asset rises, the seller may owe more on the call. Holding some shares earns money on the same move. The model’s **delta** measures how much the call price changes per unit change in the asset price, which tells the seller how many shares to hold per call on one share.

To assess the hedge, you need a price for the contract and a way to track what the seller gains or loses.

By the end you can

- turn the call payoff into an initial condition for the heat equation,
- compare a formula, a simulation and a grid calculation for the same price,
- infer volatility from a quote and compare it with the volatility that follows,
- account for a seller's hedge and compare historical losses with model simulations.

You will use the heat equation and Gaussian averages, [Monte Carlo and cumulative probabilities](02-probability-by-simulation.html), [log returns and annualisation](19-returns.html), and [trading costs in a historical replay](22-honest-backtest.html). The replay is an experiment on the model. It uses hypothetical option prices and trades.

## The data

Each joined row is a US market trading day. The [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) provides the market's daily **excess return** `mkt_rf`, the market return minus a cash benchmark, and the benchmark return `rf`. [FRED](https://fred.stlouisfed.org/) provides `dgs3mo`, the annualised three-month US Treasury yield in percent, which we use as a proxy for the pricing rate.

FRED also provides Cboe's `vixcls`. The **VIX** is an annualised measure of 30-day volatility derived from S&P 500 option prices across strikes, the prices at which contracts can be exercised. **Volatility** measures the spread of returns. Annualising puts that spread on a common yearly scale.

Load the tables and keep dates that occur in both. In pandas, `merge(..., how="inner")` takes this intersection, and `.isna().sum()` counts the missing values in each selected column.

```python
import numpy as np, pandas as pd
from scipy import stats, optimize, linalg
from coursekit import load, path, sql, C, style
plt = style()

ff = load("ff_factors"); fr = load("fred_rates")
d = ff.merge(fr[["date", "dgs3mo", "vixcls"]], on="date", how="inner")
d = d[d.date >= "1990-01-02"].reset_index(drop=True)
print(d.shape, d.date.min().date(), "to", d.date.max().date())
print("missing:", d[["dgs3mo", "vixcls"]].isna().sum().to_dict(), "| 3-month yield range (%):", d.dgs3mo.min(), "to", d.dgs3mo.max())
```

The joined table has 9,276 rows. Its date range and the gaps in the source series matter when you compare the measures.

| What the join reports | Value |
|---|---:|
| First day | 1990-01-02 |
| Last day | 2026-10-30 |
| Missing Treasury yields | 76 |
| Missing VIX values | 3 |
| Treasury yield range, annual percent | 0.00 to 8.26 |

Carry the last published yield and VIX forward with `ffill()`. On a day with a missing release you therefore use an older value, and never need a future reading. Then add the cash return back to the excess return to recover the market's **simple return** $R$, its proportional change in wealth that day.

Convert to the **log return** $\ln(1+R)$ with `np.log1p`, which computes this expression accurately for small $R$. **Realised volatility** is volatility estimated from observed returns. Here we multiply the standard deviation of daily log returns by $\sqrt{252}$, using 252 trading days per year as the annualisation convention.

```python
d[["dgs3mo", "vixcls"]] = d[["dgs3mo", "vixcls"]].ffill()      # a holiday for the Treasury or Cboe is not a market event: carry the last value
d["r"] = d.mkt_rf + d.rf                                        # US market total return, decimal per day
lr = np.log1p(d.r.to_numpy())
print("realised volatility of the market, whole period: %.1f%% a year; mean VIX %.1f" % (100 * lr.std() * np.sqrt(252), d.vixcls.mean()))
print("daily log returns: excess kurtosis %.1f, largest one-day fall (simple) %.1f%% on %s" % (stats.kurtosis(lr), 100 * d.r.min(), d.date[d.r.idxmin()].date()))
```

Read the first two rows of the table as measures with different horizons. The realised number pools daily returns across the full sample. The mean VIX averages index readings, each referring to a short forward horizon.

| Whole-sample statistic | Value |
|---|---:|
| Annualised realised volatility | 18.1% |
| Mean VIX | 19.4 |
| Daily log-return excess kurtosis | 10.2 |
| Largest daily fall, simple return | −12.0% |
| Date of largest daily fall | 2020-03-16 |

Positive **excess kurtosis**, the fourth standardised moment minus the Gaussian value of three, tells you that large deviations contribute more to the fourth moment than under a Gaussian. See [Chapter 5](05-goodness-of-fit-2.html). We will use simulated returns later to see how unusually large moves can affect a hedge.

**Quick check.** If the cash return is $0.001$ and the excess return is $-0.010$, which return goes into the wealth index?

::: details Answer
The total simple return is $-0.010+0.001=-0.009$. Multiply the previous wealth by $1-0.009=0.991$.
:::

## From Black-Scholes to the heat equation

### What do you owe at expiry?

The asset named in the contract is the **underlying**. Let $S$ be its current price, or **spot**, and $K$ the **strike**. At expiry the call buyer exercises when spot exceeds the strike. For strike $100$ and final spots $80,100,120$, the call pays $0,0,20$. The premium is a separate cash flow paid when the contract starts.

A European **put** gives the right to sell at the strike on the expiry date. It pays $20,0,0$ at those same spots. Write the call payoff as $\max(S-K,0)$ and the put payoff as $\max(K-S,0)$, with $S$ evaluated at expiry. A call minus a put has payoff $S-K$ at each spot.

This gives **put-call parity**, a price identity for a call and a put with the same strike and expiry and no dividends. Holding the call and owing the put gives the same final cash flow as holding the asset and owing $K$ at expiry. By **no arbitrage**, portfolios with the same future cash flows must have the same price when you can buy and sell them without friction. Otherwise you could buy the cheaper and sell the dearer for a sure gain. With $\tau$ years to expiry and a constant annual continuously compounded risk-free rate $r$, the identity is $C-P=S-Ke^{-r\tau}$, where $C$ and $P$ are today's option prices. The factor $e^{-r\tau}$ **discounts** a future payment to today's value.

### What expectation gives the premium?

Black-Scholes assumes a continuously tradable underlying with no dividends, a constant volatility $\sigma$, a constant rate $r$ and frictionless trading. Here $\sigma$ is annualised and entered as a decimal. In the model, carefully choosing how many shares to hold against the option cancels the random part of its *instantaneous* price change. That combined position must earn $r$ by no arbitrage. We will track the share holding when we do the daily hedge.

Let $V(\tau,S)$ be the option value with $\tau=T-t$, where $T$ is the expiry and $t$ the current time in years. The resulting Black-Scholes partial differential equation (PDE), a relation between derivatives of $V$, is

$$\frac{\partial V}{\partial \tau}=\frac{\sigma^2 S^2}{2}\frac{\partial^2 V}{\partial S^2}+r S\frac{\partial V}{\partial S}-rV,\qquad V(0,S)=\max(S-K,0).$$

The curvature term spreads the expiry payoff as you move further back from expiry. To see the spreading directly, use $x=\ln(S/K)$, the **log moneyness**, which measures spot relative to strike. The kink in the payoff is now at $x=0$. Write $V=e^{-r\tau}u$ to factor out discounting, then use $y=x+(r-\sigma^2/2)\tau$ to move with the drift, the coefficient of the first spatial derivative. This leaves

$$\frac{\partial u}{\partial \tau}=D\frac{\partial^2 u}{\partial y^2},\qquad D=\frac{\sigma^2}{2},\qquad u(0,y)=K\max(e^y-1,0).$$

::: details Going deeper
The chain rule gives $S V_S=V_x$ and $S^2 V_{SS}=V_{xx}-V_x$ when you express the value in $x$. The first derivative then has coefficient $r-\sigma^2/2$. Differentiating at fixed $x$ adds the same term when you switch to $y$, so it cancels.
:::

The heat kernel gives a Gaussian average of the initial payoff. Draw $Z$ from a standard normal, meaning mean zero and variance one. Evaluate the initial payoff at $y+\sigma\sqrt{\tau}Z$, then average and discount. The Gaussian displacement has variance $\sigma^2\tau$.

::: note Where the heat analogy ends
Increasing $\tau$ moves earlier on the market calendar. The profile being spread is a payoff. The Gaussian average uses the **risk-neutral measure**, pricing probabilities under which discounted tradable gains have zero expected change. Under these probabilities the stock grows at rate $r$ in expectation and the log price has drift $r-\sigma^2/2$. Historical returns describe a different question, what the stock actually did. Constant $D$ comes from assuming constant $\sigma$.
:::

**Quick check.** Where is the payoff's kink in the heat equation's initial condition?

::: details Answer
At $y=0$. At expiry $\tau=0$, so $y=\ln(S/K)$ and the kink is where $S=K$.
:::

### Can three calculations agree for one contract?

**Formula.** Integrating the Gaussian average gives

$$C=S N(d_1)-Ke^{-r\tau}N(d_2),\qquad d_1=\frac{\ln(S/K)+(r+\sigma^2/2)\tau}{\sigma\sqrt{\tau}},\qquad d_2=d_1-\sigma\sqrt{\tau}.$$

Here $N(a)$ is the standard normal cumulative distribution function, or the probability $Z\le a$. The value $N(d_2)$ is the risk-neutral probability the call finishes above the strike. The other argument comes from weighting the Gaussian by the terminal asset price in the part of the payoff that pays $S$.

Define the formula once. `np.asarray(..., float)` converts prices and times to floating-point arrays, including scalar inputs. `stats.norm.cdf` evaluates $N$ element by element. Use positive spot, strike, volatility and time in this implementation, and the payoff itself at expiry.

```python
def bs_call(S, K, r, sigma, tau):
    """Black-Scholes price of a European call; vectorised. tau in years."""
    S, K, tau = np.asarray(S, float), np.asarray(K, float), np.asarray(tau, float)
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / sq
    return S * stats.norm.cdf(d1) - K * np.exp(-r * tau) * stats.norm.cdf(d1 - sq)
```

The return value is a premium in the same units as spot and strike. Next evaluate a contract with spot and strike both $100$, annual rate $3\%$, volatility $20\%$ and half a year left. Approximate the PDE derivatives with nearby prices and times, using the usual centred differences. `lambda` defines a short unnamed function here so that `V` takes only spot and calendar time.

```python
S0, K, r0, sig, T0 = 100.0, 100.0, 0.03, 0.20, 0.5
exact = float(bs_call(S0, K, r0, sig, T0))
# 1) the PDE residual of the closed form, by central differences
h = 0.01; dt = 1e-4
V = lambda S, t: bs_call(S, K, r0, sig, T0 - t)
Vt = (V(S0, dt) - V(S0, -dt)) / (2 * dt)
Vs = (V(S0 + h, 0) - V(S0 - h, 0)) / (2 * h)
Vss = (V(S0 + h, 0) - 2 * V(S0, 0) + V(S0 - h, 0)) / h ** 2
print(f"closed form {exact:.4f}; PDE residual V_t + sigma^2 S^2 V_SS / 2 + r S V_S - r V = {Vt + 0.5 * sig**2 * S0**2 * Vss + r0 * S0 * Vs - r0 * exact:.1e}")
```

The **PDE residual** is the sum of terms that should cancel when you move them to one side. The printed value, $-2.7\times10^{-7}$, checks the formula at this input to the accuracy of the derivative approximations. It does not test how markets move.

**Monte Carlo.** Estimate the Gaussian average by sampling. Use an **antithetic pair**, two outcomes from opposite shocks $Z$ and $-Z$, and average their discounted payoffs. A high payoff from one shock tends to go with a lower one from its partner. For example, two pairs giving payoffs $(0,8)$ and $(2,4)$ give pair means $4$ and $3$, and a price estimate $(4+3)/2=3.5$.

The **standard error** (SE) measures the spread of estimates across new random samples. For $n$ independent pair means with sample standard deviation $s_{\mathrm{pair}}$, estimate it by $s_{\mathrm{pair}}/\sqrt{n}$. First compute a conservative benchmark. It divides the payoff standard deviation by the square root of the total number of payoffs, ignoring the reduction in variance from pairing. `np.r_[z, -z]` joins the shocks and their opposites.

```python
# 2) Monte Carlo: sample the heat kernel, a Gaussian of variance sigma^2 T in y
rng = np.random.default_rng(23)
z = rng.standard_normal(500_000); z = np.r_[z, -z]                          # antithetic pairs
y0 = np.log(S0 / K) + (r0 - 0.5 * sig ** 2) * T0
pay = K * np.maximum(np.exp(y0 + sig * np.sqrt(T0) * z) - 1, 0) * np.exp(-r0 * T0)
mc, mc_se = pay.mean(), pay.std() / np.sqrt(len(pay))                      # the SE ignores the antithetic gain: conservative
print(f"Monte Carlo {mc:.4f} +- {mc_se:.4f}  ({(mc - exact) / mc_se:+.1f} benchmark SEs from exact)")
pair_means = pay.reshape(2, -1).mean(axis=0)
pair_se = pair_means.std(ddof=1) / np.sqrt(pair_means.size)
print(f"Pair-based SE {pair_se:.4f}, gap {(mc-exact)/pair_se:+.2f} pair-based SEs")
```

Use the second line to judge the discrepancy. The two rows after reshaping put opposite shocks in the same column. For the call, the payoff is increasing in the shock, giving nonpositive covariance within a pair. For a calibrated sampling SE, use the pair means as in Exercise 23.2. With independent pairs, quadrupling their number roughly halves this SE.

**Finite differences.** Represent the payoff at grid points and advance it in steps of $\tau$. The curvature at a node with value $u_j$ is approximated by $(u_{j-1}-2u_j+u_{j+1})/(\Delta y)^2$, where $j$ is the node index and $\Delta y$ is the grid spacing. For neighbouring values $0,0,4$ on a grid with unit spacing, the middle curvature is $4$. Diffusion will raise that middle value and spread the kink.

The code uses **Crank–Nicolson**, which averages the curvature before and after each step. Since the new values enter the equation, the update solves a linear system. At the end `np.interp` linearly interpolates the result at the requested coordinate, before discounting. Compare the price errors before and after halving the spatial and time steps.

```python hide
# 3) Crank-Nicolson on u_tau = (sigma^2 / 2) u_yy
def heat_fd(nx=801, nt=400, L=1.5):
    """Theta-scheme on u_tau = (sigma^2 / 2) u_yy. The payoff has a kink, so the first four half-steps are fully implicit
    (a Rannacher start); this damps oscillations caused by the kink."""
    y = np.linspace(-L, L, nx); dy = y[1] - y[0]; dtau = T0 / nt
    u = K * np.maximum(np.exp(y) - 1, 0); n = nx - 2; tau_now = 0.0
    bnd = lambda t: K * (np.exp(L + 0.5 * sig ** 2 * t) - 1)                  # large-y asymptote; use zero on the left
    for theta, h_ in [(1.0, dtau / 2)] * 4 + [(0.5, dtau)] * (nt - 2):
        a = 0.5 * sig ** 2 * h_ / dy ** 2
        A = np.zeros((3, n)); A[0, 1:] = -theta * a; A[1] = 1 + 2 * theta * a; A[2, :-1] = -theta * a
        rhs = (1 - 2 * (1 - theta) * a) * u[1:-1] + (1 - theta) * a * (u[:-2] + u[2:])
        new_r = bnd(tau_now + h_)
        rhs[-1] += theta * a * new_r
        u[1:-1] = linalg.solve_banded((1, 1), A, rhs); u[0], u[-1] = 0.0, new_r
        tau_now += h_
    return np.interp(y0, y, u) * np.exp(-r0 * T0)
fd = heat_fd()
print(f"finite differences {fd:.4f}  (error {fd - exact:+.1e}); halving the grid step:", f"{heat_fd(nx=1601, nt=800) - exact:+.1e}")
```

Read across the table to distinguish the three checks. The residual checks the equation locally, the Monte Carlo benchmark measures sampling variation, and the refined grid checks discretisation, the error from representing a continuous problem with steps.

| Calculation | Call premium | Diagnostic |
|---|---:|---|
| Formula | 6.3710 | PDE residual $-2.7\times10^{-7}$ |
| Monte Carlo, one million payoffs | 6.3585 | Benchmark SE 0.0095, difference −1.3 benchmark SEs |
| Grid | 6.3711 | Price error $+3.5\times10^{-5}$ |
| Refined grid | | Price error $+8.7\times10^{-6}$ |

The grid error here falls by about a factor of four, consistent with second-order convergence in the step sizes for this calculation. Grids are practical for one or two state variables, the quantities you must track to determine value. Simulation is often easier for contracts whose payoff depends on the full price path. The checks here compare methods under one model.

::: details Going deeper
The initial kink can leave spurious oscillations with Crank–Nicolson alone. A **Rannacher start** takes four implicit half-steps, using only the new curvature, to damp them before switching to the averaged update. Each interior equation links only its own node and its neighbours. `linalg.solve_banded` stores those three diagonals and solves the resulting system.

The infinite domain is cut to $[-L,L]$. The left boundary uses zero. On the right, the large-$y$ approximation $K(e^{L+\sigma^2\tau/2}-1)$ comes from averaging the exponential without the payoff cutoff. At $L=4$ the initial exponential term alone is $100e^4\approx5460$. The earlier wide-grid trial reported an error near $7\times10^{-4}$ that did not shrink on refinement. This trial is outside the current run. If an error stops shrinking, vary the boundary and the mesh spacing separately before attributing the error to either one.

The current $L=1.5$ puts either edge about $1.5/(0.20\sqrt{0.5})\approx 10.6$ Gaussian displacement standard deviations from the grid centre. Both boundaries are far from the payoff kink for this example.
:::

**Quick check.** You refine the deterministic grid and the Monte Carlo result stays the same. What would reduce Monte Carlo sampling noise?

::: details Answer
Generate more independent pairs. The grid spacing does not enter that estimator.
:::

## Implied volatility, and what the market says

### What volatility would explain this price?

**Implied volatility** is the volatility that makes the model price match an option quote. Hold the spot, strike, rate and expiry fixed. A larger $\sigma$ makes a call more valuable because the payoff keeps the upside and is floored at zero.

Suppose your low and high trial volatilities are $10\%$ and $30\%$. Try their midpoint, $(10+30)/2=20\%$. If its model price exceeds the quote, search the lower half next and try $(10+20)/2=15\%$. This is **bisection**. Each step halves an interval whose endpoint prices enclose the quote.

For a no-dividend call, check the quote against the bounds $\max(0,S-Ke^{-r\tau})$ and $S$. The lower bound follows from put-call parity and nonnegative option values, and the upper bound follows from owning the asset, which covers the call payoff. A positive finite implied volatility needs a quote strictly between these bounds and bisection needs an interval that brackets the solution. The function rejects prices outside the open economic bounds and checks the trial prices before iterating.

Test the inverse by feeding it model prices generated from known volatilities. In the loop, `_` is a conventional name for a counter whose value you do not use.

```python
def implied_vol(price, S, K, r, tau, lo=1e-4, hi=5.0):
    """Volatility that makes the Black-Scholes call equal to price (bisection; the price is increasing in sigma)."""
    if min(S, K, tau) <= 0 or not max(0, S - K * np.exp(-r * tau)) < price < S:
        raise ValueError("Require a positive spot, strike, time and an interior quote")
    if not (0 < lo < hi and bs_call(S, K, r, lo, tau) <= price <= bs_call(S, K, r, hi, tau)):
        raise ValueError("Quote outside the trial price interval")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if bs_call(S, K, r, mid, tau) > price: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)
print("round trip:", [round(implied_vol(float(bs_call(100, 100, .03, s, .5)), 100, 100, .03, .5), 6) for s in (0.1, 0.2, 0.6)])
```

The recovered decimals are $0.1$, $0.2$ and $0.6$ in the same order as the inputs. This checks the inversion on synthetic quotes, where the answer is known.

Now send an array of strikes to `bs_call` with volatility held fixed. One call to the function prices the whole array.

```python
smile_K = np.array([80., 90., 100., 110., 120.])
print("one volatility across strikes gives these prices:", np.round(bs_call(100, smile_K, .03, .2, .5), 3))
```

Each entry is the model price of a different contract at the same volatility. Price falls as strike rises, because the buyer must pay more to exercise. To find a **volatility smile**, invert market quotes across strikes and look for a curve in the resulting volatilities. A curve tilted in one direction is often called a **skew**. The printed numbers are synthetic and illustrate the fixed-volatility benchmark.

| Strike | Model premium |
|---:|---:|
| 80 | 21.429 |
| 90 | 12.799 |
| 100 | 6.371 |
| 110 | 2.612 |
| 120 | 0.891 |

Another way to invert a quote is to use **vega**, the change in call price per unit change in volatility. For Black-Scholes, $\mathrm{vega}=S\sqrt{\tau}\,\phi(d_1)$, where $\phi$ is the standard normal density. If your trial price is $6$ and the quote is $5$, with vega $20$ per unit volatility, lower the trial volatility by $(6-5)/20=0.05$. That is a local linear approximation.

**Newton's method** repeats that calculation at each new volatility. With $\sigma_{\mathrm{old}}$ the current trial, $q$ the quote and $C(\sigma_{\mathrm{old}})$ the trial price, the update is $\sigma_{\mathrm{new}}=\sigma_{\mathrm{old}}-(C(\sigma_{\mathrm{old}})-q)/\mathrm{vega}$. A small vega can give a large step, especially for options far from the strike. Use price bounds and a bracket in practice, and check the remaining pricing error even if you cap the volatility step.

**Quick check.** Two strikes give different implied volatilities for the same expiry. Which volatility explains both quotes under the model?

::: details Answer
Neither fits both. Inverting the formula expresses each price on the same scale and exposes where the single-volatility assumption fails.
:::

### How did the VIX compare with what followed?

Use the VIX as an options-based benchmark. It combines prices across strikes in the S&P 500, while our realised return measure uses the broad US market series. The VIX horizon is 30 calendar days. We approximate that with the next 21 trading days. A gap is the VIX minus the following annualised realised volatility, both on a percentage scale. For a VIX of $18$ and realised volatility of $22\%$, the gap is $18-22=-4$ percentage points.

First calculate the standard deviation in each trailing window with `rolling(21).std()`. Then `shift(-21)` moves that result to the date immediately before the window starts. The final rows have no complete future window. The Boolean array `ok` keeps only dates with a following volatility estimate.

```python
fwd = pd.Series(lr).rolling(21).std().shift(-21).to_numpy() * np.sqrt(252) * 100     # realised over the next 21 trading days
vix = d.vixcls.to_numpy()
ok = ~np.isnan(fwd)
gap = (vix - fwd)[ok]
```

`gap` has one value per usable date. There are $9276-21=9255$ such dates. Consecutive estimates share most of their future returns, so a standard error based on independent days would discard that dependence.

Compute the mean gap and its SE with a **moving-block bootstrap**, which resamples contiguous runs of days with replacement. See [Chapter 19](19-returns.html). Read the mean as a sample average and its SE as a measure of uncertainty in that average under this resampling scheme.

```python
bi = ((np.random.default_rng(4).integers(0, ok.sum(), size=(1000, -(-ok.sum() // 21))))[:, :, None] + np.arange(21)).reshape(1000, -1)[:, :ok.sum()] % ok.sum()
print(f"mean VIX {vix[ok].mean():.1f}, mean realised volatility over the following 21 days {fwd[ok].mean():.1f}; mean gap {gap.mean():.1f} points, SE {gap[bi].mean(1).std():.1f}")
print(f"VIX above the volatility that followed on {100 * (gap > 0).mean():.0f}% of days; correlation of VIX with the realised volatility that followed: {np.corrcoef(vix[ok], fwd[ok])[0, 1]:.2f}")
print(f"at the lower 1% threshold for the gap, realised volatility exceeded VIX by about {-np.quantile(gap, .01):.0f} points")
```

The mean gap is positive. The fraction above zero says how often VIX was higher, while the [correlation](03-least-squares-nist.html) measures how strongly the two series varied together in a linear sense.

| Paired-window statistic | Value |
|---|---:|
| Mean VIX | 19.4 |
| Mean following annualised realised volatility | 15.4% |
| Mean gap | 4.0 percentage points |
| Block-bootstrap SE of the mean gap | 0.3 percentage points |
| Fraction of positive gaps | 84% |
| Correlation | 0.71 |
| Lower 1% threshold for the gap | about −20 percentage points |

A **quantile** is a threshold for a specified fraction of outcomes, as in [Chapter 20](20-value-at-risk.html). At the lower 1% threshold, realised volatility exceeded VIX by about 20 points. Still larger shortfalls can lie beyond it.

Plot one point per date against the line of equal volatility. The vertical distance from that line gives the realised-minus-VIX gap, with the opposite sign from `gap`.

```python hide
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(vix[ok], fwd[ok], s=3, alpha=.25, color=C.blue)
ax.plot([5, 90], [5, 90], color=C.muted, lw=1)
ax.set(xlabel="VIX (percent a year, implied)", ylabel="realised volatility over the next 21 days (percent a year)", title="VIX usually exceeds what follows, with exceptions")
plt.show()
```

Points below the line are dates when the VIX was higher. Points well above it show how large the reverse gap can be. This comparison describes volatility estimates. To assess a seller's profit you need the premium and every cash flow from the hedge.

::: details Going deeper
The bootstrap samples block starts with `integers`, adds the offsets `np.arange(21)` and wraps indices at the sample end using remainder `%`. The inserted axis `None` lets NumPy add every offset to every start. Each row of `bi` then holds one resampled history. This preserves local overlap within blocks, with joins between blocks breaking dependence. The SE depends on that block-length choice.
:::

**Quick check.** If the gap equals zero, must the realised volatility measure and the VIX refer to exactly the same contract and market?

::: details Answer
No. They can agree numerically even though one comes from broad-market returns and the other combines S&P 500 option prices.
:::

## Delta hedging with real returns

### What does the seller do after receiving the premium?

**Delta** is the derivative of the option price with respect to spot, $\Delta=\partial C/\partial S=N(d_1)$ for this call. If delta is $0.5$, a small one-unit rise in spot increases the call price by about half a unit. The seller owes that increase, so buying half a share offsets it to first order, meaning for the linear part of a small move. This offset is a **delta hedge**. Delta changes with spot and time, so the holding must be updated.

Track cash and shares separately. Suppose the premium is $6$, initial spot is $100$ and you buy $0.5$ shares. Cash is $6-0.5(100)=-44$, so you borrow. If spot then reaches $104$ and delta rises to $0.6$, buy the extra $0.1$ share. With zero interest and no fees, cash becomes $-44-(0.6-0.5)(104)=-54.4$.

With financing and fees, the update is

$$B_{\mathrm{new}}=B(1+f)-(\Delta_{\mathrm{new}}-\Delta)S-c|\Delta_{\mathrm{new}}-\Delta|S.$$

Here $B$ is cash before interest, $f$ is the daily cash return, $S$ is spot at the trade, and $c$ is the cost per unit of cash value traded. The absolute value charges a fee on both purchases and sales. The initial update buys the first holding out of the premium. At expiry the seller adds the value of the remaining shares and pays the call payoff. That final balance is **profit and loss** (P&L), or the hedge error for this seller. An unhedged seller only accrues interest on the premium and pays the same payoff.

Continuous rebalancing under the model, with correct volatility and rates and without trading costs, would replicate the payoff and give zero terminal P&L at the model premium. Trading at daily closes leaves changes between rebalances unhedged. This replay applies the same daily cash rate to borrowing and lending and charges no separate exit fee on the final stock value.

Implement the ledger across windows. `S` has a row per price path and includes the starting spot. `rf` has a row per path and one column per price change. A slice like `S[:, t]` selects the same day from all windows, so each loop iteration updates all the cash balances together.

```python
def delta_hedge(S, K, rf, sigma, r_model, tau0, c=0.0):
    """Seller's P&L (dollars) of a call sold at its Black-Scholes price and delta-hedged at every price in each row of S.
    S: (W, n+1) prices; rf: (W, n) daily financing rate; sigma: (W,) volatility used; tau0 in years; c: proportional cost on traded stock."""
    W, n1 = S.shape; n = n1 - 1; dt = tau0 / n
    price0 = bs_call(S[:, 0], K, r_model, sigma, tau0)
    def delta(Si, tau):
        return stats.norm.cdf((np.log(Si / K) + (r_model + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau)))
    dl = delta(S[:, 0], tau0)
    cash = price0 - dl * S[:, 0] - c * dl * S[:, 0]
    for t in range(1, n):
        cash = cash * (1 + rf[:, t - 1])
        new = delta(S[:, t], tau0 - t * dt)
        cash = cash - (new - dl) * S[:, t] - c * np.abs(new - dl) * S[:, t]
        dl = new
    cash = cash * (1 + rf[:, n - 1])
    pay = np.maximum(S[:, n] - K, 0)
    return cash + dl * S[:, n] - pay, price0, price0 * np.prod(1 + rf, axis=1) - pay      # hedged P&L, premium, unhedged P&L
```

The function returns three arrays, each with one value per path. With zero interest and costs, the hedged output is premium plus the sum of share holdings times the corresponding spot changes, minus what the seller owes at expiry. Exercise 23.4 isolates this case.

### How well did the daily hedge work?

The replay assumes same-close information and execution. Before trading, check when each quote was available and whether a trade at that price was possible.

Form a market wealth index by multiplying the daily growth factors with `np.cumprod`. Each window has 21 trading-day moves and starts where the preceding window ends, with no shared daily returns. A new call starts **at the money**, with its strike equal to that day's spot. Use only information available at that close to set the volatility, either the trailing 60-day estimate or that day's VIX divided by 100. Hold it fixed over the window.

Build the path matrix by stacking one column per day and align daily financing with the return that follows each trade. The starting Treasury yield is the annual model rate used in the formula. The observed daily cash benchmark finances the ledger.

```python
n_step = 21
P = np.cumprod(1 + d.r.to_numpy()); ret = d.r.to_numpy()
vol60 = pd.Series(lr).rolling(60).std().to_numpy() * np.sqrt(252)               # trailing, known at the start of each window
starts = np.arange(60, len(d) - n_step, n_step)                                  # non-overlapping calendar-month-like windows
Sw = np.column_stack([P[starts + j] for j in range(n_step + 1)])
rfw = np.column_stack([d.rf.to_numpy()[starts + j + 1] for j in range(n_step)])
r_mod = (d.dgs3mo.to_numpy()[starts] / 100)
print("windows:", len(starts), "| first", d.date[starts[0]].date(), "| last start", d.date[starts[-1]].date())
```

The printed dates describe the pricing decisions in 438 windows. The first starts on 1990-03-28 and the last starts on 2026-09-08. The underlying is a total-return proxy and the calls and fills are hypothetical, so the results describe this replay.

Run the same windows with and without fees. Assume 2 **basis points** per value traded, where one basis point is one hundredth of a percentage point. With a $100 trade, the fee is $100(0.0002)=0.02$. Divide each cash result by starting spot and multiply by 100 so that windows at different index levels can be compared.

```python
res = {}
for label, sg in [("priced at trailing 60-day volatility", vol60[starts]), ("priced at VIX", d.vixcls.to_numpy()[starts] / 100)]:
    out = {}
    for cname, c in [("no cost", 0.0), ("2 bp", 0.0002)]:
        hp, prem, up = delta_hedge(Sw, Sw[:, 0], rfw, sg, r_mod, n_step / 252, c)
        out[cname] = hp / Sw[:, 0] * 100
    out["unhedged"] = up / Sw[:, 0] * 100; out["premium"] = prem / Sw[:, 0] * 100
    res[label] = out
rows = []
for label, o in res.items():
    for k in ["premium", "unhedged", "no cost", "2 bp"]:
        x = o[k]; rows.append((label, k if k != "no cost" else "hedged, no cost", x.mean(), x.std() / np.sqrt(len(x)), x.std(), x.min()))
rows = [(a, "hedged, 2 bp" if b == "2 bp" else b, *rest) for a, b, *rest in rows]
print(pd.DataFrame(rows, columns=["option sold", "series (P&L in % of spot)", "mean", "SE of mean", "std", "worst"]).round(3).to_string(index=False))
```

Use `std` for spread across windows and `worst` for the lowest observed result. The printed `SE of mean` divides the spread by the square root of the number of windows. Read it as a benchmark that treats windows as independent. Non-overlapping returns can still have clustered volatility.

| Pricing volatility | Seller series | Mean | SE of mean | Standard deviation | Sample minimum |
|---|---|---:|---:|---:|---:|
| Trailing | Premium | 1.951 | 0.047 | 0.985 | 0.695 |
| Trailing | Unhedged | −0.352 | 0.129 | 2.692 | −12.486 |
| Trailing | Hedged, free | 0.059 | 0.037 | 0.780 | −3.162 |
| Trailing | Hedged, with fees | 0.022 | 0.037 | 0.784 | −3.224 |
| VIX | Premium | 2.354 | 0.043 | 0.890 | 1.181 |
| VIX | Unhedged | 0.053 | 0.123 | 2.581 | −11.340 |
| VIX | Hedged, free | 0.447 | 0.027 | 0.559 | −3.141 |
| VIX | Hedged, with fees | 0.412 | 0.027 | 0.561 | −3.202 |

Every entry is in percent of starting spot for a window. With trailing-volatility pricing, the daily hedge reduces the P&L standard deviation from 2.692% to 0.780% before costs. Offsetting small spot moves leaves exposure to large moves between trades and to changes in volatility.

Pricing at VIX raises the average premium from 1.951% to 2.354% of spot. It also changes the share holdings, so the P&L difference reflects both pricing and hedging.

The VIX-priced seller averages 0.447% before fees and 0.412% after fees in this sample. The observed losses coexist with that positive mean. The VIX was a proxy for pricing the hypothetical call, and the replay leaves open how actual option quotes, execution and later markets would affect results. A positive historical mean gives no **arbitrage**, which requires a sure gain under the relevant market assumptions.

### How much spread comes from daily trading alone?

Repeat the daily hedge on simulated paths with no fees, starting from the same collection of trailing volatility estimates. First generate **geometric Brownian motion**, a positive price process whose log returns over equal steps are independent normal draws at fixed volatility and drift within each path. Then replace the Gaussian shocks with standardised Student $t$ shocks. The **heavier tails** make very large shocks more likely, even with the same shock variance.

Compare those scenarios with the real replay under trailing-volatility pricing. For each scenario, look at the overall spread and at the threshold on the loss side.

```python hide
# the same hedge on simulated geometric Brownian motion with the same volatility, and with fat tails
rng = np.random.default_rng(7)
W = len(starts); sg = vol60[starts]
def sim_paths(kind):
    dtt = 1 / 252
    if kind == "gbm":
        z = rng.standard_normal((W * 40, n_step))
    else:
        nu = 3.5; z = rng.standard_t(nu, (W * 40, n_step)) / np.sqrt(nu / (nu - 2))
    s_ = np.tile(sg, 40)[:, None]
    lrs = (r_mod.mean() - 0.5 * s_ ** 2) * dtt + s_ * np.sqrt(dtt) * z
    return np.column_stack([np.ones(W * 40), np.exp(np.cumsum(lrs, 1))])
rows = []; sims = {}
real = res["priced at trailing 60-day volatility"]["no cost"]
for kind in ["gbm", "t"]:
    Ssim = sim_paths(kind)
    hp, prem, up = delta_hedge(Ssim, Ssim[:, 0], np.full((len(Ssim), n_step), r_mod.mean() / 252), np.tile(sg, 40), r_mod.mean(), n_step / 252)
    x = hp * 100; sims[kind] = x
    rows.append(("simulated, " + ("normal returns" if kind == "gbm" else "Student t (3.5 dof)"), x.mean(), x.std(), np.quantile(x, .01), stats.kurtosis(x)))
rows.append(("real daily returns", real.mean(), real.std(), np.quantile(real, .01), stats.kurtosis(real)))
print(pd.DataFrame(rows, columns=["hedged P&L, % of spot", "mean", "std", "1% quantile", "excess kurtosis"]).round(3).to_string(index=False))
```

The normal model leaves a daily hedging error even when you simulate from its own assumptions. Real paths give about twice the spread, and the Student $t$ experiment shows how a heavier-tailed shock assumption can extend losses.

| Paths, daily hedged P&L in % of spot | Mean | Standard deviation | Lower 1% quantile | Excess kurtosis |
|---|---:|---:|---:|---:|
| Simulated normal | 0.001 | 0.389 | −1.115 | 12.105 |
| Simulated Student $t$ | 0.043 | 0.904 | −3.004 | 158.490 |
| Historical returns | 0.059 | 0.780 | −2.129 | 9.407 |

At the lower 1% threshold, the historical P&L is −2.129% of spot versus −1.115% under Gaussian shocks. This comparison shows a larger historical loss tail in this experiment. It does not identify how much came from large shocks, time-varying volatility or departures from the other model assumptions.

::: details Going deeper
The Student $t$ stress scenario uses $\nu=3.5$ degrees of freedom. Here $\nu$ is a shape parameter controlling tail thickness. Dividing by $\sqrt{\nu/(\nu-2)}$ gives unit shock variance before applying the same daily volatility scale as in the normal simulation. The Student $t$ shocks have no finite fourth moment at this $\nu$, and exponentiating them also produces an extreme price model. The printed kurtosis is a finite-simulation summary. Use this scenario to probe sensitivity to large moves. Its mean is not a pricing result.
:::

Plot the historical and normal-simulation P&L on the same scale. The histogram uses density, so bar height represents relative concentration per unit of P&L over the plotted range.

```python hide
fig, ax = plt.subplots(figsize=(7.5, 4))
bins = np.linspace(-8, 4, 60)
ax.hist(real, bins=bins, density=True, color=C.blue, alpha=.7, label="real returns, hedged daily, priced at trailing volatility")
ax.hist(sims["gbm"], bins=bins, density=True, histtype="step", color=C.orange, lw=2, label="simulated, the model's own world (normal returns)")
ax.set(xlabel="seller's P&L after hedging (% of spot), one month", ylabel="density", title="With real returns the hedging error is twice as wide as the model says"); ax.legend(fontsize=7)
plt.show()
```

Compare the width around zero. The model's histogram is narrower even with the same daily rebalancing schedule. The plotted range omits values outside its bins, so read tail thresholds from the table.

**Quick check.** If average implied volatility exceeds average realised volatility, can a delta-hedged seller still lose money?

::: details Answer
Yes. The seller's ledger depends on the path, the expiry payoff, the hedge volatility and trading costs. A large market move between trades can leave a loss despite a higher starting premium.
:::

### Before you practise

Start with the expiry payoff and discount its risk-neutral expectation. Use the single-volatility formula to express a quote in volatility units. To evaluate a hedge, track the seller's cash and shares at every trade and inspect the loss tail.

| If you need to | Use |
|---|---|
| Price a European call under Black-Scholes | The closed form as a reference |
| Price a contract depending on the full path | Monte Carlo, with an SE based on independent sampling units |
| Solve a low-dimensional pricing PDE | A grid, with step and boundary checks |
| Express a valid quote in volatility units | An implied-volatility inversion |
| Assess a daily hedge | A replay with financing, fees and a model comparison |

## Exercises

Run the worked cells in order before starting. For each exercise, implement the stub, run its check and consult the folded solution after your attempt.

**23.1 · Price a put.** Implement `bs_put` for a scalar spot or an array. Start from the payoff identity you worked out for the call minus the put. Your return value should be today's premium. When spot is far above strike, the put is **out of the money**, meaning immediate exercise at that spot would give no payoff.

```python exercise=23.1
def bs_put(S, K, r, sigma, tau):
    """Black-Scholes price of a European put (no dividends). tau in years; S may be an array."""
    raise NotImplementedError
```

Try the spots $80,100,120$ together. You should get one put price per spot.

Run the check to test parity, the case of equal spot and strike at zero interest, array inputs and a put far out of the money.

```python check=23.1
c = bs_call(100.0, 105.0, 0.03, 0.25, 0.75)
p = bs_put(100.0, 105.0, 0.03, 0.25, 0.75)
assert abs((c - p) - (100.0 - 105.0 * np.exp(-0.03 * 0.75))) < 1e-9, "put-call parity: C - P = S - K exp(-r tau)"
assert abs(bs_put(100.0, 100.0, 0.0, 0.2, 1.0) - bs_call(100.0, 100.0, 0.0, 0.2, 1.0)) < 1e-9, "at the money with r = 0 call and put are equal"
S = np.array([80., 100., 120.])
assert np.allclose(bs_put(S, 100., 0.02, 0.3, 0.5), bs_call(S, 100., 0.02, 0.3, 0.5) - S + 100. * np.exp(-0.02 * 0.5)), "must accept arrays"
assert bs_put(200.0, 100.0, 0.01, 0.2, 0.1) < 1e-9, "deep out of the money is worth almost nothing"
print("23.1 correct")
```

A passing check prints `23.1 correct`. If parity fails, check that the discounted strike enters with a plus sign when solving for the put.

The reference evaluates the put directly with normal probabilities. Compare its signs with the call formula and the payoff identity.

```python solution=23.1
def bs_put(S, K, r, sigma, tau):
    S = np.asarray(S, float)
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / sq
    return K * np.exp(-r * tau) * stats.norm.cdf(-(d1 - sq)) - S * stats.norm.cdf(-d1)
```

`N(-a)=1-N(a)` follows from symmetry of the standard normal. It connects the direct formula with the parity calculation.

**23.2 · Estimate a call price and its sampling error.** In `heat_mc`, draw `n` standard normals with the supplied seed. For each draw average the discounted payoffs at that shock and its opposite. Return the mean of those pair means and their sample standard deviation divided by $\sqrt{n}$.

```python exercise=23.2
def heat_mc(S0, K, r, sigma, T, n=200_000, seed=0):
    """Price a European call by sampling the heat kernel: y = ln(S0/K) + (r - sigma^2/2) T + sigma sqrt(T) Z,
    discounted payoff K max(e^y - 1, 0) exp(-r T). Use n antithetic pairs (Z and -Z). Return (price, standard error)
    where the standard error is that of the average of the n pair means."""
    raise NotImplementedError
```

Check the shapes first. Two arrays of `n` discounted payoffs should give one vector of `n` pair means.

Run the check to compare with the closed form and to see how the SE changes when the number of pairs grows.

```python check=23.2
for (S0_, K_, r_, s_, T_) in [(100, 100, .03, .2, .5), (100, 120, .01, .3, 1.0), (90, 80, .05, .15, .25)]:
    p, se = heat_mc(S0_, K_, r_, s_, T_)
    ex = float(bs_call(S0_, K_, r_, s_, T_))
    assert se > 0 and se < 0.05, f"standard error looks wrong: {se}"
    assert abs(p - ex) < 4.5 * se, f"price {p:.4f} is {(p - ex) / se:.1f} standard errors from the closed form {ex:.4f}"
p1, se1 = heat_mc(100, 100, .03, .2, .5, n=20_000, seed=1)
p2, se2 = heat_mc(100, 100, .03, .2, .5, n=80_000, seed=1)
assert 1.6 < se1 / se2 < 2.5, "quadrupling n should halve the standard error"
print("23.2 correct")
```

A passing check prints `23.2 correct`. The two SEs should be about a factor of two apart when the number of pairs quadruples.

The reference uses a short payoff function to reuse the same calculation for both signs.

```python solution=23.2
def heat_mc(S0, K, r, sigma, T, n=200_000, seed=0):
    z = np.random.default_rng(seed).standard_normal(n)
    y0 = np.log(S0 / K) + (r - 0.5 * sigma ** 2) * T
    f = lambda zz: K * np.maximum(np.exp(y0 + sigma * np.sqrt(T) * zz) - 1, 0) * np.exp(-r * T)
    pair = 0.5 * (f(z) + f(-z))
    return float(pair.mean()), float(pair.std(ddof=1) / np.sqrt(n))
```

The argument `ddof=1` uses $n-1$ in the sample variance of the pair means. The divisor for the SE is still $\sqrt{n}$.

**23.3 · Invert a price with Newton's method.** In `implied_vol_newton`, start at the volatility in the docstring. Recompute price and vega on each iteration. Use the signed pricing difference to update the trial volatility, keep the iterates inside the stated bounds and stop when the absolute price difference is below the tolerance, the desired numerical threshold.

```python exercise=23.3
def implied_vol_newton(price, S, K, r, tau, tol=1e-10):
    """Implied volatility of a call by Newton's method with vega = S sqrt(tau) phi(d1). Start at sigma = 0.3 and
    keep iterates in [1e-4, 5]. Return sigma."""
    raise NotImplementedError
```

Check the direction of your step by hand. A trial price above the quote needs a lower volatility when vega is positive.

Run the check to recover known volatilities at different strikes.

```python check=23.3
for sg_ in [0.08, 0.2, 0.45, 0.9]:
    for K_ in [85., 100., 115.]:
        pr = float(bs_call(100., K_, 0.02, sg_, 0.5))
        got = implied_vol_newton(pr, 100., K_, 0.02, 0.5)
        assert abs(got - sg_) < 1e-5, f"sigma {sg_}, K {K_}: got {got}"
assert 1e-4 <= implied_vol_newton(float(bs_call(100., 100., 0.02, 0.2, 0.5)), 100., 100., 0.02, 0.5) <= 5
print("23.3 correct")
```

A passing check prints `23.3 correct`. These quotes are generated by the model and lie within the tested volatility range.

The reference uses `stats.norm.pdf` for the density $\phi$ and `np.clip` to bound a proposed update.

```python solution=23.3
def implied_vol_newton(price, S, K, r, tau, tol=1e-10):
    sigma = 0.3
    for _ in range(200):
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
        vega = S * np.sqrt(tau) * stats.norm.pdf(d1)
        diff = float(bs_call(S, K, r, sigma, tau)) - price
        if abs(diff) < tol:
            break
        sigma = float(np.clip(sigma - diff / max(vega, 1e-12), 1e-4, 5.0))
    return sigma
```

Notice the two distinct safeguards. The vega floor limits the division when the slope is near zero, and clipping keeps the trial in range. For new inputs, verify the final pricing difference.

**23.4 · Settle one hedge path.** Implement `hedge_error_one_path` at zero interest and with no fees. Receive the premium, hold the delta chosen at each spot until the next spot, and subtract the final payoff. Use the time left at the start of each step.

```python exercise=23.4
def hedge_error_one_path(S, K, sigma, tau0):
    """Seller's P&L of a call sold at its Black-Scholes price (r = 0) and delta-hedged at each price of the path S
    (length n+1, equal time steps over tau0 years, hedge set at S[0], ..., S[n-1]; no costs). P&L at expiry =
    premium + sum_t delta_t (S[t+1] - S[t]) - max(S[n] - K, 0)."""
    raise NotImplementedError
```

Verify that you record a gain when you hold a positive delta and the next spot rises. At expiry settle the call without evaluating another delta.

Run the check to compare with a step-by-step calculation and to compare the spread under two rebalancing frequencies in the simulated model.

```python check=23.4
rng = np.random.default_rng(8)
n, sg_, T_ = 50, 0.2, 0.25
S = 100 * np.exp(np.cumsum(np.r_[0, -0.5 * sg_ ** 2 * T_ / n + sg_ * np.sqrt(T_ / n) * rng.standard_normal(n)]))
pnl = hedge_error_one_path(S, 100., sg_, T_)
manual = float(bs_call(S[0], 100., 0., sg_, T_))
for t in range(n):
    tau = T_ - t * T_ / n
    d1 = (np.log(S[t] / 100.) + 0.5 * sg_ ** 2 * tau) / (sg_ * np.sqrt(tau))
    manual += stats.norm.cdf(d1) * (S[t + 1] - S[t])
manual -= max(S[-1] - 100., 0)
assert abs(pnl - manual) < 1e-8, f"expected {manual:.6f}, got {pnl:.6f}"
errs = []
for _ in range(300):
    Sp = 100 * np.exp(np.cumsum(np.r_[0, -0.5 * sg_ ** 2 * T_ / 200 + sg_ * np.sqrt(T_ / 200) * rng.standard_normal(200)]))
    errs.append(hedge_error_one_path(Sp, 100., sg_, T_))
errs5 = []
for _ in range(300):
    Sp = 100 * np.exp(np.cumsum(np.r_[0, -0.5 * sg_ ** 2 * T_ / 10 + sg_ * np.sqrt(T_ / 10) * rng.standard_normal(10)]))
    errs5.append(hedge_error_one_path(Sp, 100., sg_, T_))
assert np.std(errs) < 0.6 * np.std(errs5), "more frequent hedging must shrink the error"
print("23.4 correct")
```

A passing check prints `23.4 correct`. The spread comparison concerns a collection of simulated paths. Individual paths can have larger errors under more frequent hedging.

The reference uses the zero-rate ledger identity to accumulate share gains directly.

```python solution=23.4
def hedge_error_one_path(S, K, sigma, tau0):
    S = np.asarray(S, float); n = len(S) - 1
    pnl = float(bs_call(S[0], K, 0.0, sigma, tau0))
    for t in range(n):
        tau = tau0 - t * tau0 / n
        d1 = (np.log(S[t] / K) + 0.5 * sigma ** 2 * tau) / (sigma * np.sqrt(tau))
        pnl += stats.norm.cdf(d1) * (S[t + 1] - S[t])
    return pnl - max(S[-1] - K, 0.0)
```

The premium is entered once at the beginning and the payoff once at the end. Only the share gains accrue between them.

## What a company would ask

**“Why does the desk quote in implied volatility?”** Explain how to invert prices using each contract's spot, strike, rate and expiry. Show which strikes or expiries return different volatilities, and explain that the resulting curve describes prices on a common model scale.

**“How much risk did the daily hedge remove?”** Compare hedged and unhedged P&L on the same windows. Include the mean, spread, sample minimum, loss quantile and the fee assumption. Compare the historical tail with the simulated daily hedge and identify the proxy used for the option premium.

**“Can you price a contract whose payoff depends on the entire path?”** Decide which features of the path you need to simulate. Check the method on a standard European call with a known price. Separate the simulation's SE from error due to approximating the path with time steps. For a contract with only one or two state variables, a grid can be practical.

## Interview

**Why does the Black-Scholes equation not contain the expected return of the stock?**

::: details Answer
The stock position cancels the random part of the option's instantaneous change in the frictionless model. The combined position must earn the risk-free rate by no arbitrage. Under the corresponding pricing probabilities the log price has drift $r-\sigma^2/2$.
:::

**The historical hedge error was about twice as wide as for simulated normal returns. What does the comparison establish?**

::: details Answer
On the same daily schedule, the historical P&L standard deviation was 0.780% of spot, versus 0.389% in the normal simulation. Daily rebalancing leaves an error even in the model. The extra historical spread shows that the normal-return replay understated variation in this sample. It cannot tell you which difference between model and market caused the gap.
:::

**Is the average VIX gap an arbitrage?**

::: details Answer
The VIX pools many option prices, and the comparison uses broad-market realised volatility. A positive average gap does not guarantee positive P&L. The VIX-priced hedge averaged 0.447% of spot before fees and its lowest window was −3.141%.
:::

## Take it further

Measure what happens when you hedge weekly instead of daily on the simulated normal paths. Under regular model conditions, the spread of the hedging error is expected to scale approximately as $\sqrt{\Delta t}$, where $\Delta t$ is time between adjustments. Compare this with updating the hedge volatility from the trailing estimate at each close. As a model extension, let volatility follow its own stochastic process, a Heston-like model, and compare the hedge-error distributions.

- Fischer Black and Myron Scholes, "The pricing of options and corporate liabilities", *Journal of Political Economy* 81 (1973).
- Paul Wilmott, Sam Howison and Jeff Dewynne, *The Mathematics of Financial Derivatives* (Cambridge University Press, 1995). The heat-equation reduction and the finite-difference methods.
- John Hull, *Options, Futures, and Other Derivatives* (Pearson, many editions).
