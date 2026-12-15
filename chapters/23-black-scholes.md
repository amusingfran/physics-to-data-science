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

A bank asks you to explain to a group of risk analysts why one formula, from 1973, still prices options, and where it should not be trusted. You will do it the way a physicist would: show that it is the heat equation, check three numerical methods against each other, and then test its central promise, that a seller can hedge away the risk, with real daily returns of the US stock market. The chapter is optional and short. It is education about a model, not investment advice, and it does not recommend selling, buying or hedging anything.

## The data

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
d[["dgs3mo", "vixcls"]] = d[["dgs3mo", "vixcls"]].ffill()      # a holiday for the Treasury or Cboe is not a market event: carry the last value
d["r"] = d.mkt_rf + d.rf                                        # US market total return, decimal per day
lr = np.log1p(d.r.to_numpy())
print("realised volatility of the market, whole period: %.1f%% a year; mean VIX %.1f" % (100 * lr.std() * np.sqrt(252), d.vixcls.mean()))
print("daily log returns: excess kurtosis %.1f, largest one-day fall (simple) %.1f%% on %s" % (stats.kurtosis(lr), 100 * d.r.min(), d.date[d.r.idxmin()].date()))
```

## From Black-Scholes to the heat equation

For a European call with strike $K$ on a price $S$ with constant volatility $\sigma$ and interest rate $r$, the Black-Scholes equation in time to expiry $\tau = T - t$ is

$$\frac{\partial V}{\partial \tau} = \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} + r S \frac{\partial V}{\partial S} - r V, \qquad V(0, S) = \max(S - K, 0).$$

Three changes of variable remove everything except diffusion. Put $x = \ln S$ to make the coefficients constant. Write $V = e^{-r\tau} u$ to remove the decay term $-rV$. Move to the frame $y = x + (r - \sigma^2/2)\tau$ to remove the drift. What remains is

$$\frac{\partial u}{\partial \tau} = \frac{\sigma^2}{2}\frac{\partial^2 u}{\partial y^2}, \qquad u(0, y) = K \max(e^y - 1, 0).$$

That is the heat equation with diffusion constant $D = \sigma^2/2$, and its solution is the initial data smoothed by a Gaussian of variance $\sigma^2\tau$: $u(\tau, y) = \mathbb{E}\,[\,K\max(e^{y + \sigma\sqrt{\tau}Z} - 1, 0)\,]$ with $Z$ standard normal. Evaluating that integral gives the closed form with $N(d_1)$ and $N(d_2)$. So the price is the expected discounted payoff, three ways: closed form, sampling the Gaussian (Monte Carlo), or marching the PDE (finite differences).

::: note Where the analogy with heat breaks
Time runs backwards from the payoff, so $\tau$ is the forward time of the heat equation. The "temperature" is a payoff, not a measured profile. The diffusion is of the price under the risk-neutral measure, which is not the real-world dynamics, and $D$ is constant only because the model assumes constant volatility. The rest, a Green's function, a boost to a moving frame and an exponential decay, you know.
:::

```python
def bs_call(S, K, r, sigma, tau):
    """Black-Scholes price of a European call; vectorised. tau in years."""
    S, K, tau = np.asarray(S, float), np.asarray(K, float), np.asarray(tau, float)
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / sq
    return S * stats.norm.cdf(d1) - K * np.exp(-r * tau) * stats.norm.cdf(d1 - sq)

S0, K, r0, sig, T0 = 100.0, 100.0, 0.03, 0.20, 0.5
exact = float(bs_call(S0, K, r0, sig, T0))
# 1) the PDE residual of the closed form, by central differences
h = 0.01; dt = 1e-4
V = lambda S, t: bs_call(S, K, r0, sig, T0 - t)
Vt = (V(S0, dt) - V(S0, -dt)) / (2 * dt)
Vs = (V(S0 + h, 0) - V(S0 - h, 0)) / (2 * h)
Vss = (V(S0 + h, 0) - 2 * V(S0, 0) + V(S0 - h, 0)) / h ** 2
print(f"closed form {exact:.4f}; PDE residual V_t + sigma^2 S^2 V_SS / 2 + r S V_S - r V = {Vt + 0.5 * sig**2 * S0**2 * Vss + r0 * S0 * Vs - r0 * exact:.1e}")

# 2) Monte Carlo: sample the heat kernel, a Gaussian of variance sigma^2 T in y
rng = np.random.default_rng(23)
z = rng.standard_normal(500_000); z = np.r_[z, -z]                          # antithetic pairs
y0 = np.log(S0 / K) + (r0 - 0.5 * sig ** 2) * T0
pay = K * np.maximum(np.exp(y0 + sig * np.sqrt(T0) * z) - 1, 0) * np.exp(-r0 * T0)
mc, mc_se = pay.mean(), pay.std() / np.sqrt(len(pay))                      # the SE ignores the antithetic gain: conservative
print(f"Monte Carlo {mc:.4f} +- {mc_se:.4f}  ({(mc - exact) / mc_se:+.1f} standard errors from exact)")

# 3) Crank-Nicolson on u_tau = (sigma^2 / 2) u_yy
def heat_fd(nx=801, nt=400, L=1.5):
    """Theta-scheme on u_tau = (sigma^2 / 2) u_yy. The payoff has a kink, so the first four half-steps are fully implicit
    (a Rannacher start); plain Crank-Nicolson leaves an oscillation that does not shrink with the grid."""
    y = np.linspace(-L, L, nx); dy = y[1] - y[0]; dtau = T0 / nt
    u = K * np.maximum(np.exp(y) - 1, 0); n = nx - 2; tau_now = 0.0
    bnd = lambda t: K * (np.exp(L + 0.5 * sig ** 2 * t) - 1)                  # exact right boundary; the left one is 0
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

The three agree for a call with $S_0 = K = 100$, $r = 3\%$, $\sigma = 20\%$ and half a year: the closed form is 6.3710, the residual of the PDE evaluated on it is $-2.7\times10^{-7}$, Monte Carlo with a million samples gives 6.3585 with standard error 0.0095 (1.3 standard errors below), and Crank-Nicolson gives 6.3711, an error of $3.5\times10^{-5}$ that falls to $8.7\times10^{-6}$ when the grid is refined. Monte Carlo converges like $1/\sqrt{n}$ and is the method for payoffs that depend on the path. Finite differences converge like the square of the grid step and are the method for one or two dimensions.

Two things went wrong on the way to the finite-difference number, and both are instructive. The payoff has a kink, and plain Crank-Nicolson leaves a spurious oscillation, so the first steps are fully implicit. And the payoff grows like $e^y$: with the grid cut at $y = \pm 4$ the boundary value is $K e^4 \approx 5460$ and the error was $7\times10^{-4}$ and did not shrink when the grid was refined, because it came from the boundary, not from the step. Cutting the grid at $\pm 1.5$, ten standard deviations of the Gaussian, fixed it. When a numerical error does not fall with the step size, look at the boundaries.

## Implied volatility, and what the market says

```python
def implied_vol(price, S, K, r, tau, lo=1e-4, hi=5.0):
    """Volatility that makes the Black-Scholes call equal to price (bisection; the price is increasing in sigma)."""
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if bs_call(S, K, r, mid, tau) > price: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)
print("round trip:", [round(implied_vol(float(bs_call(100, 100, .03, s, .5)), 100, 100, .03, .5), 6) for s in (0.1, 0.2, 0.6)])
smile_K = np.array([80., 90., 100., 110., 120.])
print("one volatility across strikes gives these prices:", np.round(bs_call(100, smile_K, .03, .2, .5), 3))
```

The VIX is the market's own implied volatility for the next 30 days of the S&P 500, quoted in percent. It is not the volatility of one option, but it is the number the model's single $\sigma$ stands for. Compare it with the volatility that followed.

```python
fwd = pd.Series(lr).rolling(21).std().shift(-21).to_numpy() * np.sqrt(252) * 100     # realised over the next 21 trading days
vix = d.vixcls.to_numpy()
ok = ~np.isnan(fwd)
gap = (vix - fwd)[ok]
bi = ((np.random.default_rng(4).integers(0, ok.sum(), size=(1000, -(-ok.sum() // 21))))[:, :, None] + np.arange(21)).reshape(1000, -1)[:, :ok.sum()] % ok.sum()
print(f"mean VIX {vix[ok].mean():.1f}, mean realised volatility over the following 21 days {fwd[ok].mean():.1f}; mean gap {gap.mean():.1f} points, SE {gap[bi].mean(1).std():.1f}")
print(f"VIX above the volatility that followed on {100 * (gap > 0).mean():.0f}% of days; correlation of VIX with the realised volatility that followed: {np.corrcoef(vix[ok], fwd[ok])[0, 1]:.2f}")
print(f"in the worst 1% of days for the gap, realised volatility exceeded VIX by up to {-np.quantile(gap, .01):.0f} points")
```

```python hide
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.scatter(vix[ok], fwd[ok], s=3, alpha=.25, color=C.blue)
ax.plot([5, 90], [5, 90], color=C.muted, lw=1)
ax.set(xlabel="VIX (percent a year, implied)", ylabel="realised volatility over the next 21 days (percent a year)", title="Implied volatility sits above what followed, and misses the crashes")
plt.show()
```

## Delta hedging with real returns

The model's promise is that a seller who delta-hedges continuously ends with exactly zero. Trading daily, in a real market, leaves a hedging error. To measure it, take 438 non-overlapping 21-day windows of the US market from March 1990 to October 2026. At the start of each window, sell an at-the-money call at its Black-Scholes price with a volatility known on that day, hedge each close with $N(d_1)$ units of the index, finance at the daily risk-free rate, and settle at expiry. All results are in percent of the spot price. Two volatilities are used for pricing: the trailing 60-day realised volatility, and the VIX. Costs are 2 basis points of the stock traded, an assumption. The unhedged column is a seller who just keeps the premium.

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

n_step = 21
P = np.cumprod(1 + d.r.to_numpy()); ret = d.r.to_numpy()
vol60 = pd.Series(lr).rolling(60).std().to_numpy() * np.sqrt(252)               # trailing, known at the start of each window
starts = np.arange(60, len(d) - n_step, n_step)                                  # non-overlapping calendar-month-like windows
Sw = np.column_stack([P[starts + j] for j in range(n_step + 1)])
rfw = np.column_stack([d.rf.to_numpy()[starts + j + 1] for j in range(n_step)])
r_mod = (d.dgs3mo.to_numpy()[starts] / 100)
print("windows:", len(starts), "| first", d.date[starts[0]].date(), "| last start", d.date[starts[-1]].date())
```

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

```python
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

```python hide
fig, ax = plt.subplots(figsize=(7.5, 4))
bins = np.linspace(-8, 4, 60)
ax.hist(real, bins=bins, density=True, color=C.blue, alpha=.7, label="real returns, hedged daily, priced at trailing volatility")
ax.hist(sims["gbm"], bins=bins, density=True, histtype="step", color=C.orange, lw=2, label="simulated, the model's own world (normal returns)")
ax.set(xlabel="seller's P&L after hedging (% of spot), one month", ylabel="density", title="With real returns the hedging error is twice as wide as the model says"); ax.legend(fontsize=7)
plt.show()
```

Read the tables in order.

**Realised against implied.** Over the 9,255 days with a full 21-day window ahead, the VIX averages 19.4 and the volatility realised over the following 21 days averages 15.4, a gap of 4.0 points (SE 0.3). The VIX is above the volatility that followed on 84% of days. Its correlation with it is 0.71, so it carries information, but in the worst 1% of days realised volatility exceeded the VIX by up to 20 points. One $\sigma$ cannot be right for every strike and date.

**Hedging works, up to a point.** Priced at trailing volatility, the unhedged seller has a standard deviation of 2.69% of spot a month and a worst month of $-12.5$%. The hedged seller has 0.78% and a worst month of $-3.2$%. The mean is 0.06% (SE 0.04) before costs and 0.02% after 2 basis points: the option was priced at the volatility the market then showed, so there is nothing to earn on average. Hedging removes the direction, and what is left is volatility risk.

**The model's world is quieter than the market.** On simulated normal returns with the same volatilities the hedged error has a standard deviation of 0.39. With real returns it is 0.78, twice as wide, and the 1% quantile is $-2.13$ against $-1.12$. Simulated fat tails (Student $t$ with 3.5 degrees of freedom) give 0.90 with a 1% quantile of $-3.00$: the real data lie between the model and a heavy tail. Daily log returns have excess kurtosis 10.2, and the largest one-day fall in the sample is 12.0% (16 March 2020).

**Priced at the VIX.** The premium is 2.35% of spot instead of 1.95%, and the hedged seller averages +0.45% a month (SE 0.03; 0.41% after costs) with a worst month of $-3.1$%. That mean is the 4-point gap above, as seen through a hedge: buyers have historically paid more for protection than the volatility they later received. It describes 1990 to 2026 in this index, it ignores that the VIX is a blend of many options and not one at-the-money price, and it says nothing about the future or about what anyone should do. The left tail of the hedged column is the price of that average.

The model is best used as a quoting convention: you invert it to read the market's $\sigma$, then you look at how that $\sigma$ varies with strike and date.

## Exercises

Four exercises. 23.1: the put and put-call parity. 23.2: the Monte Carlo price from the heat kernel with its standard error. 23.3: implied volatility by Newton's method. 23.4: the hedging error of one path, checked step by step.

```python exercise=23.1
def bs_put(S, K, r, sigma, tau):
    """Black-Scholes price of a European put (no dividends). tau in years; S may be an array."""
    raise NotImplementedError
```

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

```python solution=23.1
def bs_put(S, K, r, sigma, tau):
    S = np.asarray(S, float)
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / sq
    return K * np.exp(-r * tau) * stats.norm.cdf(-(d1 - sq)) - S * stats.norm.cdf(-d1)
```

```python exercise=23.2
def heat_mc(S0, K, r, sigma, T, n=200_000, seed=0):
    """Price a European call by sampling the heat kernel: y = ln(S0/K) + (r - sigma^2/2) T + sigma sqrt(T) Z,
    discounted payoff K max(e^y - 1, 0) exp(-r T). Use n antithetic pairs (Z and -Z). Return (price, standard error)
    where the standard error is that of the average of the n pair means."""
    raise NotImplementedError
```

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

```python solution=23.2
def heat_mc(S0, K, r, sigma, T, n=200_000, seed=0):
    z = np.random.default_rng(seed).standard_normal(n)
    y0 = np.log(S0 / K) + (r - 0.5 * sigma ** 2) * T
    f = lambda zz: K * np.maximum(np.exp(y0 + sigma * np.sqrt(T) * zz) - 1, 0) * np.exp(-r * T)
    pair = 0.5 * (f(z) + f(-z))
    return float(pair.mean()), float(pair.std(ddof=1) / np.sqrt(n))
```

```python exercise=23.3
def implied_vol_newton(price, S, K, r, tau, tol=1e-10):
    """Implied volatility of a call by Newton's method with vega = S sqrt(tau) phi(d1). Start at sigma = 0.3 and
    keep iterates in [1e-4, 5]. Return sigma."""
    raise NotImplementedError
```

```python check=23.3
for sg_ in [0.08, 0.2, 0.45, 0.9]:
    for K_ in [85., 100., 115.]:
        pr = float(bs_call(100., K_, 0.02, sg_, 0.5))
        got = implied_vol_newton(pr, 100., K_, 0.02, 0.5)
        assert abs(got - sg_) < 1e-5, f"sigma {sg_}, K {K_}: got {got}"
assert 1e-4 <= implied_vol_newton(float(bs_call(100., 100., 0.02, 0.2, 0.5)), 100., 100., 0.02, 0.5) <= 5
print("23.3 correct")
```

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

```python exercise=23.4
def hedge_error_one_path(S, K, sigma, tau0):
    """Seller's P&L of a call sold at its Black-Scholes price (r = 0) and delta-hedged at each price of the path S
    (length n+1, equal time steps over tau0 years, hedge set at S[0], ..., S[n-1]; no costs). P&L at expiry =
    premium + sum_t delta_t (S[t+1] - S[t]) - max(S[n] - K, 0)."""
    raise NotImplementedError
```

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

## What a company would ask

**"Our trading desk quotes everything in implied volatility. Why?"** A good answer says that the formula is a monotonic map between price and one number, so volatility is a way of comparing options with different strikes and maturities, and that the market's volatility differs by strike (the smile), so the model is a convention rather than a law.

**"How well does delta hedging work?"** A good answer reports the distribution of the hedged profit and loss from real data, with mean, standard deviation and worst case, compared with the simulated error under the model, and says how it depends on the hedging frequency and costs.

**"Can you price this exotic payoff?"** A good answer chooses Monte Carlo if the payoff depends on the path, finite differences if there are one or two state variables, checks it against the closed form on a vanilla case, and reports the standard error.

## Interview

**Why does the Black-Scholes equation not contain the expected return of the stock?**

::: details Answer
Because the hedge removes it. A portfolio of the option and $-\Delta$ shares has no random term, so it must earn the risk-free rate whatever the drift. That is why the price depends on $\sigma$ and $r$ only, and why the Monte Carlo above uses the drift $r - \sigma^2/2$ and not the real one.
:::

**The hedged profit and loss in the data had a standard deviation twice that of the simulation. What does it say?**

::: details Answer
That the model's assumptions (constant volatility, normal increments, continuous trading) do not hold. In this experiment the error was 0.78% of spot against 0.39%, with 21 daily hedges. Daily hedging leaves discrete-time error even in the model's world, and real returns add jumps and changing volatility on top.
:::

**The VIX averaged 19.4 and the following realised volatility 15.4. Is that arbitrage?**

::: details Answer
No. It is an average premium for bearing the risk of the days when realised volatility exceeds the VIX by many points (up to 20 here), and the VIX is not one tradable option price. Hedging at the VIX made +0.45% of spot a month on average with a worst month of $-3.1$%; the average does not remove the tail.
:::

## Take it further

**Extension.** Replace the constant $\sigma$ by the trailing-volatility estimate updated daily in the hedge ratio, or add a Heston-like volatility that follows its own diffusion, and see how much of the hedging error disappears. Alternatively hedge weekly instead of daily and verify that the error grows like $\sqrt{\Delta t}$ as the model predicts.

**References.**
- Fischer Black and Myron Scholes, "The pricing of options and corporate liabilities", *Journal of Political Economy* 81 (1973).
- Paul Wilmott, Sam Howison and Jeff Dewynne, *The Mathematics of Financial Derivatives* (Cambridge University Press, 1995). The heat-equation reduction and the finite-difference methods.
- John Hull, *Options, Futures, and Other Derivatives* (Pearson, many editions).
