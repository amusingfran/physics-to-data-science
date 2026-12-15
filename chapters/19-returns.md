---
id: "19"
title: Returns are not normal
part: quant
weeks: "21"
hours: 22
data: [ff_factors]
summary: Test whether daily returns are normal with a null distribution that respects fitted parameters and serial dependence, then model the volatility clustering that breaks the test.
---

## The problem

Your risk team sets trading limits using a normal distribution with constant daily volatility. Volatility measures the spread of returns. Before you use that model to estimate value at risk (VaR), a loss cutoff for a chosen horizon and confidence level, check whether it puts enough probability on large moves. In this sample the normal model expects about one trading day in 63 years beyond four standard deviations, in either direction. The market records 92 such days.

By the end you can:

- Compound returns over time and combine asset returns for a portfolio.
- Compare normal and Student t tails with counts, plots and tests that repeat the fit.
- Detect volatility clustering by comparing returns with their squares and with shuffled days.
- Fit a daily variance model using past shocks and check what remains in the standardised returns.

Recall [tests with fitted parameters](05-goodness-of-fit-2.html), [autocorrelation](12-forecasting-load.html), and [innovations](14-sensors-hydraulic.html), the new shocks left after accounting for a model's prediction.

## The data

A row in the Fama–French daily factor file, from Ken French's Data Library, represents one US trading day. The market return is a weighted average. A company’s weight is proportional to its market value, the price per share times the number of shares. A company worth twice as much receives twice the weight. The Treasury bill return, `rf`, is a proxy for cash growth. The excess return `mkt_rf` already subtracts it. Add it back once to recover the market's simple total return, the fractional change in invested wealth.

If the excess return is 0.009 and the bill return is 0.001, a starting balance of 100 becomes $100(1+0.009+0.001)=101$. In the code, adding the two pandas columns performs this operation for every row. Inspect the date endpoints and missing-value counts before looking at the worst days.

```python
import numpy as np, pandas as pd
from scipy import stats, special, optimize, signal
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.numdiff import approx_hess
from coursekit import load, path, sql, C, style
plt = style()

ff = load("ff_factors")
ff["r"] = ff.mkt_rf + ff.rf          # simple daily return of the US market, decimal
print(ff.shape, ff.date.min().date(), ff.date.max().date())
print(ff.isna().sum().to_dict())
print("gap between rows (days):", ff.date.diff().dt.days.value_counts().sort_index().to_dict())
print(ff.assign(date=ff.date.dt.date).nsmallest(5, "r")[["date", "r"]].to_string(index=False))
```

The full file spans 1926-07-01 to 2026-10-30 and contains 26,360 rows. The first two entries in the loss table are 19 October 1987 and 16 March 2020, at −17.41% and −11.99%.

The unused momentum column has gaps. Successive trading rows can be more than a calendar day apart, as the gap counts show. The exchange also traded on Saturdays before 1952. Later you will compare these trading-day returns with Bitcoin hourly candles from Binance's archive for 2020–2025.

Keep the modern sample starting on 1963-07-01, a cutoff chosen before testing. The filter keeps matching rows and `reset_index(drop=True)` relabels them from zero. Then `np.log1p` computes the natural log of one plus each decimal return. Grouping by calendar year lets you compare spread across years. Multiplying daily standard deviation by $\sqrt{252}$ expresses it in annual units under the convention of 252 trading days and uncorrelated daily returns.

```python
d = ff[ff.date >= "1963-07-01"].reset_index(drop=True)
r = d.r.values
lr = np.log1p(r)
n = len(r)
print(n, "days from", d.date.min().date(), "to", d.date.max().date())
print("annualised vol, whole sample:", round(100 * lr.std() * np.sqrt(252), 1), "%")
vol_year = d.groupby(d.date.dt.year).r.std() * np.sqrt(252) * 100
print("annualised vol by calendar year: min", vol_year.idxmin(), round(vol_year.min(), 1), "max", vol_year.idxmax(), round(vol_year.max(), 1))
```

Check that the filter leaves 15,940 trading days. The whole-sample daily log-return spread annualises to 16.2%. The yearly comparison uses simple returns.

| Calendar year | Annualised volatility from simple returns |
|---|---:|
| 1964 | 5.0% |
| 2008 | 40.0% |

The eightfold gap gives you a reason to investigate whether periods of large moves alternate with calm stretches. Year-by-year sample spreads can also vary under a constant-volatility model, so return to this question with diagnostics that use time order.

::: details Going deeper
Use this notation key across the four finance chapters that follow.

| Expression | What to picture |
|---|---|
| `x[:, None]` | A vector of daily values becomes a column. Multiplying a table by it scales every entry in a row by the same daily value. This shape matching is called broadcasting. |
| `a.mean(axis=0)` | Reduce the row dimension, leaving one mean per column. Use `axis=1` for one mean per row. |
| `(x < 0).sum()` | Each true entry counts as one, so this counts negative observations. |
| `np.diff([2, 5, 4])` | Neighbouring differences are 3 and −1. |
| Simple return of −0.01 | A fall of 1%, or 100 basis points. One basis point is 0.01 percentage point. |
| Log loss | Negate the log return. A fall gives a positive loss. Use the exponential to convert a log return back to a wealth ratio. |
:::

## Compound wealth and measure daily tails

### Which returns can you add?

Start with wealth of 100 and the first three simple returns in exercise 19.2, $0.01,-0.02,0.03$. Multiply by each growth factor in sequence. The balances are $101$, $98.98$, and $101.9494$. The total simple return is $101.9494/100-1=1.9494\%$. Adding the three percentages gives 2%.

For wealth $P_t$ at the end of day $t$, write $r_t=P_t/P_{t-1}-1$ and the **log return** $\ell_t=\ln(1+r_t)$. The ratios telescope when multiplied, so taking logs gives $\sum_{t=1}^{T}\ell_t=\ln(P_T/P_0)$, with $T$ the number of days. In the example the sum is $\ln(1.01)+\ln(0.98)+\ln(1.03)=\ln(1.019494)$.

Across assets on the same day, add simple returns using the fractions of portfolio wealth invested at the start of that day as weights. For equal weights and returns of $1\%$ and $-2\%$, the portfolio return is $0.5(1\%)+0.5(-2\%)=-0.5\%$.

::: note Physics bridge
Log returns add under successive compounding, much as rapidities add under collinear boosts. For a portfolio the operation is different. Money balances add across positions, so convert to simple returns for the weighted sum.
:::

To compare the two definitions, make a table with one column for each return series and use `.agg` to compute the named summaries. The transpose `.T` makes each definition a row. A basis point (bp) is one hundredth of a percentage point. Multiplying a decimal return by $10^4$ gives basis points.

```python
tab = pd.DataFrame({"simple": r, "log": lr}).agg(["mean", "std", "skew", "kurt", "min", "max"]).T
tab["mean"] *= 1e4; tab["std"] *= 1e4; tab["min"] *= 100; tab["max"] *= 100
print(tab.round(2).rename(columns={"mean": "mean (bp)", "std": "std (bp)", "kurt": "excess kurt", "min": "min (%)", "max": "max (%)"}))
print()
print("1987-10-19: simple", round(100 * r[d.date == "1987-10-19"][0], 2), "%, log", round(100 * lr[d.date == "1987-10-19"][0], 2), "%")
cagr = np.exp(lr.sum() * 252 / n) - 1
print(f"annual return: arithmetic mean of simple x252 = {100*r.mean()*252:.2f}%, log mean x252 = {100*lr.mean()*252:.2f}%, compound growth = {100*cagr:.2f}%")
print(f"sigma^2/2 x252 = {100*0.5*lr.var()*252:.2f}%")
print("sum of log returns equals log of the compounded product:", np.isclose(lr.sum(), np.log(np.prod(1 + r))))
```

Skewness measures signed asymmetry through the standardised third central moment. Excess kurtosis uses the fourth central moment divided by the squared variance, then subtracts three, its normal benchmark. The fourth power gives extreme days large influence. See [distribution diagnostics](05-goodness-of-fit-2.html) for the interpretation.

| Quantity | Simple | Log |
|---|---:|---:|
| Skewness | −0.49 | −0.77 |
| Excess kurtosis | 15.57 | 18.06 |
| Return on 19 October 1987 | −17.41% | −19.13% |
| Daily mean multiplied by 252 | 11.60% | 10.28% |

The logarithm stretches large losses on this scale. Use log returns for the rest of the stock-market analysis so the definition stays consistent when you aggregate.

The compound annual growth rate is $\exp(252\overline{\ell})-1$, or 10.83%, where $\overline{\ell}$ is the mean daily log return. The output also prints 1.32% for half the annualised log-return variance. This approximates the difference between the two annualised means here. The approximation comes from expanding $r=\exp(\ell)-1$ to second order and neglecting the small squared daily log mean.

Can you turn the total log return into a final balance without reconstructing each day?

::: details Answer
Yes. Exponentiate the sum and multiply by the starting balance. The equality check in the output compares the log sum with the log of the product of daily growth factors.
:::

### How often should large moves happen?

Ask how many days should land far from the mean. With standardised values $-5,-1,0,4,6$, two cross the strict threshold $|z|>4$. The value $4$ sits on its boundary. For $n$ days and a model probability $p_k$ of crossing $k$ standard deviations in either direction, the expected count is $np_k$. Under the normal law, $p_k=2P(Z>k)$ for a standard normal variable $Z$.

Try a Student t as a second model. Its tails decay more slowly than the normal's, and its degrees of freedom $\nu$ control how quickly they decay. Smaller $\nu$ gives more probability to very large moves. Its location sets the centre and its scale sets the width. For $\nu>2$, its standard deviation is scale times $\sqrt{\nu/(\nu-2)}$.

Estimate the three parameters by maximum likelihood, which chooses the parameters under which the observed values have the highest joint density in the independent-sample model. The batch helper also prepares the Anderson–Darling score for the next section. Read its return values first. For one input series, each fitted parameter comes back as a one-element array.

```python
def fit_t(X, nus=np.geomspace(2.2, 80, 24), iters=40):
    """Maximum likelihood for a location-scale Student t, one fit per row of X, all rows at once.
    EM for location and scale on a grid of degrees of freedom, then a parabola in log(nu) and a final EM."""
    X = np.atleast_2d(X); B = len(X)
    mu0 = np.median(X, 1, keepdims=True); s0 = 1.4826 * np.median(np.abs(X - mu0), 1, keepdims=True)
    def em(nu, mu, s2):
        for _ in range(iters):
            w = (nu + 1) / (nu + (X - mu) ** 2 / s2)
            mu = (w * X).sum(1, keepdims=True) / w.sum(1, keepdims=True)
            s2 = (w * (X - mu) ** 2).mean(1, keepdims=True)
        return mu, s2
    def ll(nu, mu, s):
        z = (X - mu) / s
        return (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu * np.pi) - np.log(s)
                - (nu + 1) / 2 * np.log1p(z ** 2 / nu)).sum(1)
    L = np.array([ll(nu, *(lambda m, s2: (m, np.sqrt(s2)))(*em(nu, mu0, s0 ** 2))) for nu in nus]).T
    k = np.clip(L.argmax(1), 1, len(nus) - 2); a = np.arange(B)
    y0, y1, y2 = L[a, k - 1], L[a, k], L[a, k + 1]
    curv = y0 - 2 * y1 + y2
    step = np.where(curv < 0, 0.5 * (y0 - y2) / np.where(curv < 0, curv, -1), 0.0)
    dl = np.log(nus[1] / nus[0])
    nu = np.clip(np.exp(np.log(nus[k]) + step * dl), nus[0], nus[-1])[:, None]
    mu, s2 = em(nu, mu0, s0 ** 2)
    return mu[:, 0], np.sqrt(s2)[:, 0], nu[:, 0]

def ad_stat(u):
    """Anderson-Darling A^2 from probability integral transform values, one statistic per row."""
    u = np.clip(np.sort(u, axis=-1), 1e-12, 1 - 1e-12)
    m = u.shape[-1]; i = np.arange(1, m + 1)
    return -m - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[..., ::-1])), axis=-1)

mu_t, s_t, nu_t = fit_t(lr)
mu_t, s_t, nu_t = mu_t[0], s_t[0], nu_t[0]
print(f"Student t fit: nu = {nu_t:.2f}, scale = {1e4*s_t:.1f} bp, location = {1e4*mu_t:.1f} bp")
print("scipy.stats.t.fit for comparison:", np.round(stats.t.fit(lr)[0], 2))
```

Compare the helper's $\nu=2.97$ with SciPy's $2.95$. The fitted location is 7.1 bp and the scale is 62.4 bp per day.

::: details Going deeper
`fit_t` treats rows as separate samples and columns as observations. For each trial $\nu$ it alternates weight updates with weighted location and scale updates, an expectation-maximisation iteration. It searches a grid spaced uniformly in $\ln\nu$, then uses a parabola through neighbouring scores to refine the grid maximum. `[:, None]` adds a one-column dimension so one parameter per sample broadcasts across that sample's observations.
:::

Before counting crossings, see where the models disagree with the data. A quantile is the value at a specified cumulative probability. A [quantile–quantile plot](05-goodness-of-fit-2.html) matches sorted observations to model quantiles at the same ranks. Here `ppf` turns rank fractions into model quantiles. Both axes use the observed log returns' mean and standard deviation to set the units.

```python hide
z = (lr - lr.mean()) / lr.std()
fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
q = (np.arange(1, n + 1) - 0.5) / n
zs = np.sort(z)
ax[0].plot(stats.norm.ppf(q), zs, ".", ms=3, color=C.blue)
ax[0].plot([-8, 8], [-8, 8], color=C.muted, lw=1)
ax[0].set(xlabel="normal quantile (standard deviations)", ylabel="observed daily log return (standard deviations)",
          title="Normal: the tails are far too long")
tq = stats.t.ppf(q, nu_t, mu_t, s_t)
ax[1].plot((tq - lr.mean()) / lr.std(), zs, ".", ms=3, color=C.orange)
ax[1].plot([-8, 8], [-8, 8], color=C.muted, lw=1)
ax[1].set(xlabel=f"Student t quantile, nu = {nu_t:.1f} (standard deviations)", title="Student t: closer, still not exact")
plt.show()
```

Follow the diagonal outwards. The normal panel bends away in both tails and the largest loss lies near −19 standard deviations. The t panel tracks much more of the range.

Now count threshold crossings. The comparison `np.abs(z) > k` gives a Boolean per day and the sum counts true values. `sf` gives an upper-tail probability. The t column uses symmetric thresholds around the fitted t location, converting the observed standard-deviation unit into fitted scale units. The observed column centres on the sample mean, so the comparison with the t is approximate.

```python
rows = []
for k in [3, 4, 5, 6, 8]:
    rows.append((k, int((np.abs(z) > k).sum()), n * 2 * stats.norm.sf(k),
                 n * 2 * stats.t.sf(k * lr.std() / s_t, nu_t)))
print(pd.DataFrame(rows, columns=["|z| >", "observed days", "expected, normal", "expected, Student t"]).round(2).to_string(index=False))
z4 = np.sort(z ** 4)[::-1]
print(f"share of the fourth-moment sum from the largest day: {z4[0] / z4.sum():.2f}, from the 10 largest: {z4[:10].sum() / z4.sum():.2f}")
```

| Threshold | Observed days | Normal expected | Student t expected |
|---:|---:|---:|---:|
| 3 | 228 | 43.03 | 263.01 |
| 4 | 92 | 1.01 | 118.71 |
| 5 | 48 | 0.01 | 62.95 |
| 6 | 24 | 0.00 | 37.21 |
| 8 | 13 | 0.00 | 16.09 |

The t is much closer and puts more days across each threshold than were observed. The largest day supplies 37% of the fourth-power sum, and the ten largest absolute moves supply 62%. A t with $\nu\approx 3$ has no finite fourth moment. Under that model the sample kurtosis is a description of the crashes you happened to observe. This sensitivity also matters for Jarque–Bera, a normality check based on skewness and excess kurtosis.

Would you use 62.4 bp as the standard deviation when counting fitted t tail days?

::: details Answer
Use it as the scale in the t distribution. To form the cutoff in t units, multiply the chosen number of observed standard deviations by the observed daily standard deviation and divide by the fitted t scale.
:::

## Test fitted distributions and add trading days

### What would a good fit score after refitting?

Recall the [Anderson–Darling test](05-goodness-of-fit-2.html). It compares the fitted cumulative distribution function (CDF), the probability of a value at or below a cutoff, with the cumulative fractions in the sample. It gives extra weight to gaps in the tails. First turn each return $x$ into $u=F(x)$, its probability integral transform (PIT). Under a correct fixed continuous law, these probabilities are uniformly distributed.

For three sorted probabilities $0.2,0.5,0.8$, pair the first with one minus the last, the middle with one minus itself, and the last with one minus the first. The score is $-3-[\ln(0.04)+3\ln(0.25)+5\ln(0.64)]/3$. In general, with $m$ observations and $u_{(i)}$ the $i$th smallest probability, use

$$
A^2=-m-\frac{1}{m}\sum_{i=1}^m(2i-1)\left[\ln u_{(i)}+\ln(1-u_{(m+1-i)})\right].
$$

In `ad_stat`, `[..., ::-1]` reverses the last axis, and `clip` keeps logarithms away from zero arguments. In `normal_ad`, `keepdims=True` preserves one mean and one standard deviation per sample as columns, so subtraction and division broadcast across each row.

The **null distribution** is the distribution of the score under the model you propose to test. In each independently simulated normal sample, fit the mean and standard deviation, standardise and score. This makes the observed and simulated scores comparable. The normal statistic is **pivotal**, meaning its reference distribution after standardisation does not depend on the unknown true mean or standard deviation. Standard normal draws therefore suffice.

```python
rng = np.random.default_rng(19)
def normal_ad(x):
    x = np.asarray(x)
    return ad_stat(stats.norm.cdf((x - x.mean(-1, keepdims=True)) / x.std(-1, keepdims=True)))

# Normal with fitted mean and sd: the null of A^2 does not depend on the true mean or sd, so one simulation serves all data.
def normal_null(m, B=4000):
    return normal_ad(rng.standard_normal((B, m)))

sub = lr[(d.date >= "2010-01-01") & (d.date <= "2019-12-31")]
ns = len(sub)
null_s = normal_null(ns)
a_s = normal_ad(sub)
print(f"2010-2019, n = {ns}, vol {100 * sub.std() * np.sqrt(252):.1f} % a year: A2 = {a_s:.1f}; null 95% point = {np.quantile(null_s, .95):.3f}; p = {(1 + (null_s >= a_s).sum()) / (1 + len(null_s)):.4f}")
print(f"Jarque-Bera on the same days: {stats.jarque_bera(sub)[0]:.0f}, chi2(2) p = {stats.jarque_bera(sub)[1]:.1e}")
gf = stats.goodness_of_fit(stats.norm, sub, statistic="ad", n_mc_samples=999, rng=np.random.default_rng(1))
print(f"scipy.stats.goodness_of_fit (refits every time): A2 = {gf.statistic:.1f}, p = {gf.pvalue:.3f}")
print("Stephens' tabulated 5% point for A^2 with fitted mean and sd, large n: 0.752")
null_full = ad_stat(rng.uniform(size=(4000, ns)))
print(f"5% point if mean and sd had been fixed in advance: {np.quantile(null_full, .95):.2f}")
```

For the 2010–2019 sample, the fitted-model 95th percentile is 0.748, close to Stephens' tabulated 0.752. The fixed-parameter reference gives 2.47. Fitting pulls the curve toward each sample, so a fixed-parameter reference tends to give p-values that are too large for fitted models.

| Check, 2010–2019 | Observed result | Reference or reported tail |
|---|---:|---|
| Sample | 2,516 days | 15.2% annualised volatility |
| Fitted-normal Anderson–Darling | 36.1 | 0 exceedances in 4,000 simulations |
| Jarque–Bera | 2,265 | Nominal $\chi^2_2$ tail underflows to zero |
| SciPy refitted Anderson–Darling | 36.1 | 0.001, the floor with 999 simulations |

The p-value is an upper-tail probability under the proposed reference model. With $B$ simulations and $b$ simulated scores at least as big as the observed score, report $(1+b)/(1+B)$. Thus zero exceedances in 4,000 draws give about 0.00025 at the resolution of the simulation. An independent reference is a starting point here. Later you will check what dependence does to it.

For a t, the fitted reference depends on $\nu$. A **parametric bootstrap** simulates from the fitted model and repeats the fit to quantify the score you would see under that procedure. Fit location, scale and $\nu$ once on the observed data. Then generate rows of the same length from that fit, refit all three parameters in each row and count scores at least as large as the observed score.

```python
def t_ad_bootstrap(x, B=300, seed=0):
    """Parametric bootstrap for 'x is a Student t with fitted location, scale and nu'. Refits every simulated sample."""
    g = np.random.default_rng(seed)
    mu, s, nu = (v[0] for v in fit_t(x))
    stat = lambda X, m, sc, v: ad_stat(stats.t.cdf((X - m[:, None]) / sc[:, None], v[:, None]))
    a = stat(np.asarray(x)[None, :], np.array([mu]), np.array([s]), np.array([nu]))[0]
    X = mu + s * g.standard_t(nu, size=(B, len(x)))
    nulls = stat(X, *fit_t(X))
    return a, nulls, (mu, s, nu)

a_t, null_t, par_s = t_ad_bootstrap(sub, B=300)
print(f"2010-2019 Student t: nu = {par_s[2]:.2f}, A2 = {a_t:.2f}, bootstrap 95% point = {np.quantile(null_t, .95):.2f}, p = {(1 + (null_t >= a_t).sum()) / (1 + len(null_t)):.3f}")
a_f, null_f, par_f = t_ad_bootstrap(lr, B=200)
print(f"1963-2026 Student t: nu = {par_f[2]:.2f}, A2 = {a_f:.2f}, bootstrap 95% point = {np.quantile(null_f, .95):.2f}, p = {(1 + (null_f >= a_f).sum()) / (1 + len(null_f)):.3f}")
a_n = normal_ad(lr); null_n = normal_null(n, 2000)
print(f"1963-2026 normal: A2 = {a_n:.0f} against a null whose largest of 2000 draws is {null_n.max():.2f}")
```

| Sample | Fitted $\nu$ | $A^2$ | Bootstrap 95th percentile | Simulations at least as extreme |
|---|---:|---:|---:|---:|
| 2010–2019 | 2.87 | 2.39 | 0.68 | 0 of 300 |
| 1963–2026 | 2.97 | 7.14 | 0.68 | 0 of 200 |

The bootstrap p-values are about 0.0033 and 0.0050 at the respective simulation floors. For the full sample the normal score is 260, while the largest of 2,000 simulated scores is 1.51. A constant t gives a much closer fit than the normal. Both fits still show clear departures against their independent-day references.

If you hold the observed t parameters fixed when scoring each simulated row, which step is missing?

::: details Answer
Refitting. The observed score benefited from fitting, so each simulated score needs the same opportunity.
:::

### Does adding days erase the heavy tails?

Suppose four daily log returns in percent are $2,2,-2,-2$. Two nonoverlapping two-day sums in that order are $4,-4$. Rearrange the same days as $2,-2,2,-2$ and the sums become $0,0$. Shuffling preserves which daily values occur and changes which ones arrive together.

For independent, identically distributed (iid) daily returns with positive finite variance and a finite fourth moment, the excess kurtosis of a sum over $h$ days is the daily excess kurtosis divided by $h$. This is a moment identity. The iid central limit theorem uses finite variance to describe the limiting shape of standardised sums. It gives neither this fourth-moment identity nor a horizon at which sums are close to normal. A t with $2<\nu\leq 4$ has finite variance but no finite fourth moment.

::: details Going deeper
Write $v$ for daily variance and $m_4$ for the daily fourth central moment. The centred sum has variance $hv$ and fourth moment $hm_4+3h(h-1)v^2$. In the expansion, products with a factor appearing only once average to zero by independence and centring. The surviving terms are single fourth powers and pairs of squares. Dividing by $(hv)^2$ and subtracting three gives $(m_4/v^2-3)/h$. The printed comparison plugs the empirical daily kurtosis into this rule. Shuffling samples without replacement, so its finite-sample comparison need only be close.
:::

In `block_sums`, integer division `//` counts complete blocks. Truncate leftovers, reshape to one row per block, then sum across columns. Compare this with repeating the same procedure after `rng.permutation` shuffles the days.

```python
def excess_kurtosis(x):
    x = np.asarray(x); return ((x - x.mean()) ** 4).mean() / x.var() ** 2 - 3

def block_sums(x, h):
    m = len(x) // h
    return x[: m * h].reshape(m, h).sum(1)

rng = np.random.default_rng(21)
rows = []
for h in [1, 5, 21, 63, 252]:
    s_real = block_sums(lr, h)
    shuffled = [excess_kurtosis(block_sums(rng.permutation(lr), h)) for _ in range(100)]
    jb = stats.jarque_bera(s_real)
    rows.append((h, len(s_real), excess_kurtosis(s_real), np.mean(shuffled), excess_kurtosis(lr) / h, stats.skew(s_real), jb.pvalue))
agg = pd.DataFrame(rows, columns=["days h", "blocks", "kurt, real", "kurt, shuffled days", "iid theory kurt/h", "skew, real", "JB p-value"])
print(agg.round(3).to_string(index=False))
```

| Days per block | Blocks | Excess kurtosis, ordered | Excess kurtosis, shuffled | Daily estimate divided by horizon |
|---:|---:|---:|---:|---:|
| 1 | 15,940 | 18.057 | 18.057 | 18.057 |
| 5 | 3,188 | 5.572 | 3.592 | 3.611 |
| 21 | 759 | 4.246 | 0.824 | 0.860 |
| 63 | 253 | 1.265 | 0.224 | 0.287 |
| 252 | 63 | 0.232 | 0.042 | 0.072 |

The real blocks keep more tail weight around a month. Skewness is negative at every horizon and reaches −1.019 at 21 days. At 252 days Jarque–Bera gives $p=0.217$. With 63 blocks, the test may have little **power**, the chance of detecting a real departure. This result gives little assurance of normality at a yearly horizon.

Read the next plot for the gap between ordered and shuffled blocks on the log axes.

```python hide
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot(agg["days h"], agg["kurt, real"], "o-", color=C.blue, label="real returns")
ax.plot(agg["days h"], agg["kurt, shuffled days"], "s--", color=C.orange, label="same days in random order")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(agg["days h"]); ax.set_xticklabels(agg["days h"])
ax.set(xlabel="horizon h (trading days added up)", ylabel="excess kurtosis of h-day log return",
       title="Adding days up helps, but real returns stay fat-tailed longer than iid ones")
ax.legend()
plt.show()
```

Adding days reduces excess kurtosis in both series. The gap is evidence that time order matters. Check the sizes of adjacent moves directly before deciding how to model it.

What would repeated shuffling do to a stretch of unusually large daily moves?

::: details Answer
It would spread the large moves through the sample on average. The one-day distribution stays fixed, but adjacent blocks lose the original concentration of large moves.
:::

## Model the size of tomorrow's move

### Does memory show up in returns or their size?

Take four returns in percent, $-2,2,0,0$. Their mean is zero and the first pair contributes $(-2)(2)=-4$ to the sum of lag-one products. Square the same returns to get $4,4,0,0$. After subtracting their mean of $2$, the first pair contributes $(4-2)(4-2)=4$. Large adjacent moves can pull the signed and squared correlations in different directions.

Recall [autocorrelation and Ljung–Box](12-forecasting-load.html). The lag $k$ autocorrelation $\hat\rho_k$ divides the sum of centred products $k$ days apart by the sum of centred squares. Ljung–Box combines these correlations through a maximum lag $h$.

$$
Q=n(n+2)\sum_{k=1}^{h}\frac{\hat\rho_k^2}{n-k}.
$$

Here $n$ is the series length. A larger score means more evidence of correlation across the chosen lags under the reference model. For independent white noise, each correlation has approximate standard deviation $1/\sqrt n$, giving a pointwise band of about $\pm1.96/\sqrt n$. Ljung–Box uses an approximate $\chi^2_h$ reference under suitable white-noise assumptions. Fitted autoregressive and moving-average terms can reduce the reference degrees of freedom.

Run the same calculation on log returns, squared log returns and absolute log returns. In `acf`, `np.correlate` sums products at each shift. Dividing by the zero-lag value puts the result in correlation units. Check that Statsmodels agrees on the return statistic.

```python
def acf(x, nlags):
    x = np.asarray(x) - np.mean(x)
    c = np.correlate(x, x, "full")[len(x) - 1 : len(x) + nlags] / len(x)
    return c[1:] / c[0]

def ljung_box(x, h):
    """Q = n(n+2) sum_k rho_k^2 / (n-k) for k = 1..h; returns Q and the chi2(h) p-value."""
    m = len(x); rho = acf(x, h)
    Q = m * (m + 2) * np.sum(rho ** 2 / (m - np.arange(1, h + 1)))
    return Q, stats.chi2.sf(Q, h)

band = 1.96 / np.sqrt(n)
for name, series in [("r", lr), ("r^2", lr ** 2), ("|r|", np.abs(lr))]:
    Q, p = ljung_box(series, 10)
    print(f"{name:4s} rho_1 = {acf(series, 1)[0]:.3f}   Ljung-Box(10) Q = {Q:8.1f}   p = {p:.1e}")
print("statsmodels agrees:", np.isclose(acorr_ljungbox(lr, lags=[10]).lb_stat.iloc[0], ljung_box(lr, 10)[0]))
print(f"95% band for white noise: +-{band:.4f}")
```

| Series | Lag-one correlation | Ljung–Box $Q$ through lag 10 | Nominal p-value |
|---|---:|---:|---:|
| Returns | 0.016 | 30.6 | 0.00067 |
| Squared returns | 0.206 | 6,568.1 | Rounds to zero |
| Absolute returns | 0.262 | 12,428.6 | Rounds to zero |

In a linear regression on yesterday's return alone, squaring the lag-one correlation suggests about 0.03% of variance explained. The stronger correlations in the sizes of moves support a volatility model even with weak linear predictability of the return itself. The nominal return p-value uses a reference that can be badly miscalibrated by dependent squares.

Use the plot to see how far the correlations persist in trading days. The shaded band is the pointwise white-noise guide.

```python hide
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for a, series, ttl, col in [(ax[0], lr, "Returns: almost no memory", C.blue), (ax[1], lr ** 2, "Squared returns: long memory", C.orange)]:
    rho = acf(series, 40)
    a.bar(np.arange(1, 41), rho, color=col, width=0.7)
    a.axhspan(-band, band, color=C.muted, alpha=0.25)
    a.set(xlabel="lag (trading days)", title=ttl)
ax[0].set_ylabel("autocorrelation")
plt.show()
```

The first return correlation is near the band edge of $\pm0.0155$, while correlations in squared returns decay over months. This pattern is **volatility clustering**. Stretches with large absolute returns tend to alternate with stretches with small returns.

Could a series with zero return autocorrelation still have predictable squared returns?

::: details Answer
Yes. Independent signs can multiply a slowly changing size. Signs cancel in the return products on average, but squaring keeps the changing size.
:::

### How should yesterday's shock change today's variance?

A **conditional variance** is the spread you forecast using information available before the return. Write $e_t=\ell_t-\mu$ for the day's return minus its mean and $h_t$ for its forecast variance. An exponentially weighted moving average (**EWMA**) uses

$$
h_t=\lambda h_{t-1}+(1-\lambda)e_{t-1}^2.
$$

The weight $\lambda$ keeps part of the previous forecast and $1-\lambda$ weights yesterday's squared shock. Repeated substitution reduces the weight of older shocks geometrically. The example uses the RiskMetrics daily weight $\lambda=0.94$.

Use exercise 19.2's numbers to trace the timing. With $\lambda=0.9$, $h_0=0.0001$ and the first two shocks $0.01,-0.02$, you get $h_1=0.9(0.0001)+0.1(0.01)^2=0.0001$. The second forecast is $h_2=0.9(0.0001)+0.1(-0.02)^2=0.00013$.

In this retrospective calculation the initial variance uses the first 30 returns and centring uses the full-sample mean. The update uses lagged shocks, but a live forecast needs an initial variance and mean from data already available at that forecast date.

```python
def ewma_var(x, lam=0.94, init=None):
    """h_t = lam h_{t-1} + (1-lam) x_{t-1}^2: variance known at the end of day t-1 for day t."""
    x = np.asarray(x); h0 = x[:30].var() if init is None else init
    inp = (1 - lam) * np.r_[h0, x[:-1] ** 2]
    return signal.lfilter([1.0], [1.0, -lam], inp, zi=[lam * h0])[0]

h_ewma = ewma_var(lr - lr.mean())
print("EWMA sigma, annualised: min", round(100 * np.sqrt(252 * h_ewma.min()), 1), "% max", round(100 * np.sqrt(252 * h_ewma.max()), 1), "%")
e = lr - lr.mean()
zz = e / np.sqrt(h_ewma)
print("EWMA standardised returns: std", round(zz.std(), 3), "excess kurtosis", round(excess_kurtosis(zz), 2), " Ljung-Box(10) of z^2: p =", f"{ljung_box(zz ** 2, 10)[1]:.2f}")
```

| EWMA diagnostic | Result |
|---|---:|
| Annualised volatility range | 3.3%–84.9% |
| Standard deviation after scaling | 1.054 |
| Excess kurtosis after scaling | 3.59 |
| Ljung–Box on scaled squares, lag 10 | Nominal $p<0.005$ |

The code divides each shock by $\sqrt{h_t}$ to express it in units of forecast daily volatility. This brings excess kurtosis down from 18.06. The resulting spread is a little above the target of one and the squares still show dependence.

::: details Going deeper
`np.r_` joins the starting value to the squared shocks with the last shock removed. `signal.lfilter` applies a linear recurrence without a Python loop. Its denominator `[1.0, -lam]` feeds back $\lambda$ times the previous forecast. The initial state makes the first output equal the starting variance.
:::

Which output entry first changes if the shock at index 1 doubles?

::: details Answer
Index 2. The forecast at index 1 uses shocks through index 0.
:::

### Can you learn how fast volatility returns to its usual level?

GARCH(1,1), a generalised autoregressive conditional heteroskedasticity model, lets the conditional variance change and estimates the update weights. The two ones indicate one lag of the squared shock and one lag of variance.

$$
h_t=\omega+\alpha e_{t-1}^2+\beta h_{t-1},\qquad e_t=\sqrt{h_t}\,\varepsilon_t.
$$

Here $\omega$ is a positive baseline term, $\alpha$ controls the response to yesterday's shock and $\beta$ carries yesterday's forecast forward. The innovation $\varepsilon_t$ has mean zero and variance one under the model. In percentage units, if $\omega=0.02$, $\alpha=0.1$, $\beta=0.8$, yesterday's variance was $1$ and its shock was $-2$, then today's variance is $0.02+0.1(4)+0.8(1)=1.22$ in percent squared. EWMA sits at the boundary $\omega=0$, $\alpha=1-\lambda$, $\beta=\lambda$.

For normal innovations the negative log-likelihood is the sum of $\tfrac12[\ln(2\pi h_t)+e_t^2/h_t]$ over observations. The second term penalises large shocks relative to the forecast. The first prevents the fit from improving the score by inflating variance without limit. The t alternative replaces the normal density with a t density scaled to unit innovation variance.

Read the fit code in three passes. `garch_var` starts with the sample variance in both lag slots and returns one variance for each observation. `garch_nll` scores that path. Finally, `garch_fit` uses constrained minimisation to choose the parameters, including $\nu$ for the t. The input `y` is in percent per day, so $\omega$ is in percent squared. Check the two convergence flags before comparing likelihoods.

```python
def garch_var(e, omega, alpha, beta, h0=None):
    """h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}, as a linear filter. Starts at the sample variance."""
    h0 = np.var(e) if h0 is None else h0
    inp = omega + alpha * np.r_[h0, e[:-1] ** 2]
    return signal.lfilter([1.0], [1.0, -beta], inp, zi=[beta * h0])[0]

def garch_nll(theta, y, dist):
    mu, omega, alpha, beta = theta[:4]
    e = y - mu; h = garch_var(e, omega, alpha, beta)
    if dist == "normal":
        return 0.5 * np.sum(np.log(2 * np.pi * h) + e ** 2 / h)
    nu = theta[4]
    return -np.sum(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
                   - 0.5 * np.log(h) - (nu + 1) / 2 * np.log1p(e ** 2 / (h * (nu - 2))))

def garch_fit(y, dist):
    y = np.asarray(y)
    x0 = [y.mean(), 0.05 * y.var(), 0.08, 0.90] + ([6.0] if dist == "t" else [])
    bounds = [(None, None), (1e-9, None), (1e-4, 0.5), (0.5, 0.9999)] + ([(2.2, 100)] if dist == "t" else [])
    cons = [{"type": "ineq", "fun": lambda th: 0.9999 - th[2] - th[3]}]
    res = optimize.minimize(garch_nll, x0, args=(y, dist), method="SLSQP", bounds=bounds, constraints=cons,
                            options={"maxiter": 500, "ftol": 1e-10})
    return res

y = 100 * lr                       # percent per day: keeps the optimiser well scaled
fits = {dist: garch_fit(y, dist) for dist in ["normal", "t"]}
names = ["mu", "omega", "alpha", "beta", "nu"]
out = {}
for dist, res in fits.items():
    se = np.sqrt(np.diag(np.linalg.inv(approx_hess(res.x, garch_nll, args=(y, dist)))))
    out[dist] = pd.Series({f"{nm}": f"{v:.4f} ({s:.4f})" for nm, v, s in zip(names, res.x, se)}
                          | {"log-likelihood": f"{-res.fun:.1f}", "converged": res.success})
print(pd.DataFrame(out).fillna("-").loc[names + ["log-likelihood", "converged"]].to_string())
for dist, res in fits.items():
    mu_, om, al, be = res.x[:4]
    print(f"{dist:6s} persistence alpha+beta = {al + be:.4f}, half-life of a shock = {np.log(0.5) / np.log(al + be):.0f} days, "
          f"long-run vol = {np.sqrt(252 * om / (1 - al - be)):.1f} % a year")
print("AIC normal", round(2 * 4 + 2 * fits["normal"].fun, 1), " AIC t", round(2 * 5 + 2 * fits["t"].fun, 1))
```

| Fit | $\alpha$ (standard error) | $\beta$ (standard error) | $\nu$ (standard error) | Log-likelihood | AIC |
|---|---:|---:|---:|---:|---:|
| Normal | 0.1019 (0.0051) | 0.8882 (0.0055) | — | −19,629.6 | 39,267.2 |
| Student t | 0.0947 (0.0056) | 0.9020 (0.0054) | 6.5910 (0.3353) | −19,229.6 | 38,469.2 |

The t adds 400 to the log-likelihood for one extra parameter. [AIC](05-goodness-of-fit-2.html), twice the parameter count minus twice the log-likelihood, also favours it in this sample. After allowing the daily spread to change, the fitted t needs much lighter innovation tails than the t fitted to all daily returns at once. Even a mixture of conditional normals with different widths generally has heavier tails than a single normal.

Imagine pooling velocities from a gas measured at changing temperatures. Even if each temperature gives a normal fit to a velocity component, pooling widths changes the distribution. In GARCH the width responds to past shocks, so time order carries information that a static temperature mixture leaves out.

| Fit | Persistence $\alpha+\beta$ | Variance shock half-life | Implied annualised long-run volatility |
|---|---:|---:|---:|
| Normal | 0.9901 | 69 days | 17.7% |
| Student t | 0.9967 | 209 days | 24.1% |

Persistence measures how much of a variance forecast's departure from its long-run level carries forward each day in expectation. The t estimate is very close to one, so its implied long-run level is sensitive to small estimation errors. Use the conditional path to describe near-term risk and treat the long-run figure with caution.

::: details Going deeper
With unit-variance innovations, the expected squared future shock equals its forecast variance. Writing $s=\alpha+\beta$, the mean variance solves $\bar h=\omega+s\bar h$, so $\bar h=\omega/(1-s)$ when $s<1$. The time for a departure to shrink by half in expectation solves $s^k=0.5$, giving $k=\ln(0.5)/\ln s$. The t denominator $1-s$ is about 0.0033.

The code approximates the Hessian, the matrix of second derivatives of the negative log-likelihood at the optimum. The square roots of the diagonal of its inverse are curvature-based standard errors under the fitted likelihood assumptions. High persistence and model misspecification limit how much confidence to place in those errors.
:::

Compare the daily paths. The plotting block converts the t fit from percent to decimal units before recomputing the variance, then puts both volatilities back in annual percent. Dividing $\omega$ by $10^4$ accounts for the square of the unit conversion.

```python hide
mu_g, om_g, al_g, be_g, nu_g = fits["t"].x
h_g = garch_var(y / 100 - mu_g / 100, om_g / 1e4, al_g, be_g)
vol_g = np.sqrt(252 * h_g) * 100
vol_e = np.sqrt(252 * h_ewma) * 100
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.plot(d.date, vol_g, color=C.blue, lw=1, label="GARCH(1,1), Student t innovations")
ax.plot(d.date, vol_e, color=C.orange, lw=1, label="EWMA, lambda = 0.94")
ax.set_yscale("log"); ax.set_yticks([5, 10, 20, 40, 80]); ax.set_yticklabels(["5", "10", "20", "40", "80"])
ax.set(xlabel="date", ylabel="conditional volatility (% per year, log scale)",
       title="Volatility clusters: calm for years, then 1987, 2008, 2020")
ax.legend(loc="upper left")
plt.show()
print("correlation of the two volatility paths:", round(np.corrcoef(vol_g, vol_e)[0, 1], 3))
```

The paths correlate at 0.984. Does that make their peaks interchangeable? Take the maximum of each series separately within each year.

```python
annual_peaks = pd.DataFrame({"GARCH t": vol_g, "EWMA": vol_e}, index=d.date.to_numpy())
print(annual_peaks.groupby(annual_peaks.index.year).max().loc[[1987, 2020]].round(2))
```

The annualised peak for GARCH reaches about 99% in 1987 and 101% in 2020. The EWMA peaks stay lower in both years. This is an in-sample comparison. At horizons of weeks, GARCH's variance forecasts revert toward a long-run level, while EWMA keeps the current forecast flat in expectation. Forecast performance requires a separate evaluation on later data.

Why did the fitted t degrees of freedom rise after you modelled volatility?

::: details Answer
Some extreme raw moves occurred when the forecast spread was large. Measuring them in units of that day's spread makes many of them less extreme, so the model needs lighter innovation tails.
:::

## Check what remains after scaling

### Are the remaining shocks independent and well modelled?

Compute the standardised residual $z_t=e_t/\sqrt{h_t}$. For three shocks $-2,1,2$ in percent with forecast standard deviations $2,1,1$ in percent, the residuals are $-1,1,2$. Compare the first and third shocks. They have the same magnitude in percent, yet the third is twice as large in units of its forecast spread.

The model claims that the residuals are independent draws from one innovation law. First look for remaining autocorrelation in $z$ and $z^2$. The code uses a two-degree-of-freedom adjustment for the squared GARCH residuals to account for the fitted variance coefficients. Treat the resulting chi-square p-values as approximate diagnostics.

```python
def std_resid(res, dist):
    mu_, om, al, be = res.x[:4]
    e = (y - mu_) / 100
    h = garch_var(e, om / 1e4, al, be)
    return e / np.sqrt(h)

rows = []
for name, zr in [("raw returns", (lr - lr.mean()) / lr.std()), ("EWMA", zz), ("GARCH normal", std_resid(fits["normal"], "normal")),
                 ("GARCH t", std_resid(fits["t"], "t"))]:
    lb1 = acorr_ljungbox(zr ** 2, lags=[10], model_df=2 if "GARCH" in name else 0).lb_pvalue.iloc[0]
    lb0 = acorr_ljungbox(zr, lags=[10]).lb_pvalue.iloc[0]
    rows.append((name, zr.std(), stats.skew(zr), excess_kurtosis(zr), lb0, lb1))
print(pd.DataFrame(rows, columns=["series", "std", "skew", "excess kurt", "LB(10) p, z", "LB(10) p, z^2"]).round(3).to_string(index=False))
```

| Series | Excess kurtosis | Skewness | Nominal Ljung–Box p for squares |
|---|---:|---:|---:|
| Raw returns | 18.057 | −0.773 | Rounds to zero |
| EWMA | 3.586 | −0.630 | Rounds to zero |
| GARCH normal | 2.767 | −0.545 | 0.294 |
| GARCH t | 2.955 | −0.568 | 0.097 |

The squared-residual diagnostic flags far less dependence after GARCH. Dependence at other lags or in other features remains possible. The Ljung–Box p-values on signed GARCH residuals round to zero at three decimals, providing evidence of dependence under this reference. To measure its size, inspect the largest absolute correlation over the same lags below. Both GARCH residual series still lean toward large negative moves.

Now inspect the shape with the same fitted-distribution tests. The t bootstrap refits a distribution to each independently simulated residual sample. It holds the estimated variance filter fixed on the observed side. A test of the full procedure would simulate returns from the fitted GARCH model, refit that model to each return series, then filter and score each set of residuals.

```python
z_t = std_resid(fits["t"], "t")
nu_gt = fits["t"].x[4]
# Does z look like a Student t? Same parametric bootstrap, refitting location, scale and nu on every simulated sample.
a_z, null_z, par_z = t_ad_bootstrap(z_t, B=200, seed=5)
print(f"GARCH-t residuals: nu from the residuals alone = {par_z[2]:.2f} (from the joint fit {nu_gt:.2f}); "
      f"A2 = {a_z:.2f}, bootstrap 95% point = {np.quantile(null_z, .95):.2f}, p = {(1 + (null_z >= a_z).sum()) / (1 + len(null_z)):.3f}")
z_n = std_resid(fits["normal"], "normal")
print(f"GARCH-normal residuals vs normal: A2 = {normal_ad(z_n):.1f}; null 95% point {np.quantile(null_n, .95):.2f}; Monte Carlo p = {(1 + (null_n >= normal_ad(z_n)).sum()) / (1 + len(null_n)):.4f}")
for residual in [z_n, z_t]:
    print("largest absolute correlation over lags 1–10:",
          max(abs(pd.Series(residual).autocorr(lag)) for lag in range(1, 11)))
```

| Residual test | $A^2$ | Reference 95th percentile |
|---|---:|---:|
| Normal GARCH versus fitted normal | 50.3 | 0.75 |
| t GARCH versus refitted t | 10.06 | 0.52 |

The largest absolute correlations are about 0.094 and 0.096 for the normal and t filters respectively. These magnitudes answer a different question from the significance test.

The normal score exceeds the simulated reference range, whose p-value resolution is about 0.0005. The residual-only t fit gives $\nu=6.75$, near the joint estimate of $6.59$. None of the 200 independent t simulations reaches the observed score, giving a p-value near 0.005 at the simulation floor.

A symmetric t can account for heavy tails, but the leftover negative skew offers one explanation for this discrepancy. If falling prices raise future volatility more than equal rises, asymmetric models such as GJR-GARCH or EGARCH can let positive and negative shocks affect future volatility differently. The large residual scores give strong evidence of shape mismatch against the references shown. Their exact significance for the complete fitted procedure would require the full simulation and refit.

If squared residuals pass the lag-ten check, what question remains about the innovation distribution?

::: details Answer
Whether its shape matches the assumed law. A series can have uncorrelated squares and still have asymmetric or heavy tails.
:::

### Would the same workflow survive gaps in hourly Bitcoin prices?

An hourly candle summarises trades in one hour. Use its closing price as the endpoint of that hour. A continuous trading schedule still leaves missing records in the archive. If four consecutive grid entries have close prices $100,101,\text{missing},103$, the return from $100$ to $101$ is valid. The next two differences have missing endpoints. Directly comparing $103$ with $101$ would treat a two-hour move as one hour.

`pd.date_range` makes the full hourly grid and `reindex` inserts missing values at absent timestamps. Then `.diff()` subtracts the previous log price, keeping gaps visible. For aggregation, first reshape the grid into blocks. The mask `~np.isnan(a).any(1)` keeps a block only if every hourly return exists. For the separate Ljung–Box calculation, `dropna` compresses the usable sequence, so adjacent entries can straddle gaps. Interpret those lags in retained observations as an approximation to hours.

```python
btc = load("btc_hourly")
grid = pd.date_range(btc.ts.min(), btc.ts.max(), freq="h")
px = btc.set_index("ts").close.reindex(grid)
lh = np.log(px).diff()                       # NaN for a return that spans a missing hour
print(f"{len(btc)} hourly candles from {btc.ts.min().date()} to {btc.ts.max().date()}; {len(grid) - len(btc)} hours missing, {int(lh.isna().sum())} returns lost")
xb = lh.dropna().values
print(f"annualised volatility {100 * xb.std() * np.sqrt(24 * 365):.0f} %, largest hourly move {100 * np.abs(xb).max():.1f} %")
rows = []
for h in [1, 24, 168]:
    a = lh.values[: len(lh) // h * h].reshape(-1, h)
    sums = a[~np.isnan(a).any(1)].sum(1)           # only blocks with no missing hour
    nu_b = fit_t(sums)[2][0]
    rows.append((h, len(sums), excess_kurtosis(sums), stats.skew(sums), nu_b))
print(pd.DataFrame(rows, columns=["hours h", "blocks", "excess kurt", "skew", "Student t nu"]).round(2).to_string(index=False))
by_hour = lh.dropna().groupby(lh.dropna().index.hour).std()
print(f"std of the hourly return by UTC hour: quietest {1e4 * by_hour.min():.0f} bp (hour {by_hour.idxmin()}), busiest {1e4 * by_hour.max():.0f} bp (hour {by_hour.idxmax()})")
for name, series in [("r", xb), ("r^2", xb ** 2)]:
    print(f"hourly {name:4s} Ljung-Box(24): p = {ljung_box(series, 24)[1]:.1e}")
```

The file contains 52,577 candles and lacks 31 grid hours. The calculation drops 47 returns, including the first difference, which has no previous price. The annualised hourly spread is 63%, roughly four times the stock-market estimate under the respective annualisation conventions. The largest hourly log move is 20.1% in magnitude.

| Hours per block | Complete blocks | Excess kurtosis | Skewness | Fitted t $\nu$ |
|---:|---:|---:|---:|---:|
| 1 | 52,561 | 54.01 | −0.95 | 2.20 |
| 24 | 2,176 | 27.72 | −1.63 | 2.64 |
| 168 | 297 | 3.02 | −0.33 | 4.18 |

The hourly fit hits the lower limit of the search. Read 2.20 as a boundary result. The spread also varies by hour of day. It is 52 bp at 05:00 UTC and 87 bp at 14:00 UTC. The hourly return check through lag 24 gives a nominal $p=6.3\times10^{-27}$ and the squared-return p-value underflows to zero. These diagnostics motivate time-dependent modelling, including a possible hour-of-day effect.

Should you drop gaps before reshaping prices into daily blocks?

::: details Answer
Keep the full grid until you form the blocks. Dropping gaps first can combine observations from different calendar intervals and hide missing hours inside a block.
:::

## See what dependence does to the reference

### Can a correct normal law fail a test built for independent days?

Distinguish the **marginal** law, which pools observations across time, from the **conditional** law, which describes the next return given its past. A process can have a normal marginal law with dependence in the signed returns. It can also have normal conditional laws with a changing variance, producing heavier tails when you pool the observations.

For a picture of the second case, imagine equally likely conditional variances of $1$ and $4$. For centred normals the pooled variance is $(1+4)/2=2.5$ and the pooled fourth moment is $(3+48)/2=25.5$. A single normal with variance $2.5$ would have fourth moment $3(2.5)^2=18.75$. The difference comes from the changing spread alone.

Simulate two ways for independence to fail. An autoregression of order one, AR(1), adds a fraction $\rho$ of yesterday's value to today's Gaussian shock. Scaling the shocks by $\sqrt{1-\rho^2}$ gives unit variance in the stationary law. Here the filter starts from zero, so the first observations have a short variance transient, while all remain Gaussian. The GARCH simulator instead makes the width respond to history and uses independent, zero-mean normal innovations. It discards an initial burn-in, a stretch used to reduce the effect of the starting variance.

Each row represents a simulated series of 2,516 days. Across 1,000 repeats, count how often each test rejects using its nominal 5% threshold. Near 5%, the binomial standard error of that fraction is about 0.7 percentage points. The code averages Boolean comparisons to get the rejection rates.

```python
rng = np.random.default_rng(7)
B, m = 1000, 2516
null_m = normal_null(m, 4000)
crit = np.quantile(null_m, .95)

# (a) Normal marginal exactly, but with memory in the level: Gaussian AR(1)
rows = []
for rho in [0.0, 0.3, 0.6]:
    eps = rng.standard_normal((B, m)) * np.sqrt(1 - rho ** 2)
    X = signal.lfilter([1.0], [1.0, -rho], eps, axis=1)
    rows.append((f"AR(1), rho = {rho}", np.mean(normal_ad(X) > crit)))

# (b) GARCH(1,1) with normal innovations, fitted values; no linear memory at all
mu_n, om_n, al_n, be_n = fits["normal"].x
def garch_sim(om, al, be, size, g, burn=300, innov=None):
    Bn, T = size
    h = np.full(Bn, om / (1 - al - be)); out = np.empty((Bn, T))
    for t in range(T + burn):
        e = np.sqrt(h) * (g.standard_normal(Bn) if innov is None else innov(Bn))
        h = om + al * e ** 2 + be * h
        if t >= burn:
            out[:, t - burn] = e
    return out
G = garch_sim(om_n / 1e4, al_n, be_n, (B, m), rng)
rows.append(("GARCH-normal: AD normal test", np.mean(normal_ad(G) > crit)))
jb = np.array([stats.jarque_bera(g).pvalue for g in G])
rows.append(("GARCH-normal: Jarque-Bera", np.mean(jb < 0.05)))
lbp = np.array([ljung_box(g, 10)[1] for g in G])
rows.append(("GARCH-normal: Ljung-Box(10) on returns", np.mean(lbp < 0.05)))
print(pd.DataFrame(rows, columns=["data generated as", "rejection rate at nominal 5%"]).round(3).to_string(index=False))
print("excess kurtosis of the simulated GARCH-normal series: median", round(np.median([excess_kurtosis(g) for g in G]), 2))
```

| Simulation and test | Rejection rate at nominal 5% |
|---|---:|
| Gaussian AR(1), $\rho=0$, normal Anderson–Darling | 5.6% |
| Gaussian AR(1), $\rho=0.3$, normal Anderson–Darling | 6.0% |
| Gaussian AR(1), $\rho=0.6$, normal Anderson–Darling | 10.6% |
| Normal-innovation GARCH, normal Anderson–Darling | 99.9% |
| Normal-innovation GARCH, Jarque–Bera | 99.9% |
| Normal-innovation GARCH, Ljung–Box on returns | 53.0% |

For the Gaussian AR example, stronger dependence makes the independent reference too narrow for the statistic. In GARCH, rejecting marginal normality is compatible with normal innovations because variance changes. The signed returns have zero autocorrelation by construction, yet the test of autocorrelation rejects too often with this reference.

The simulated normal GARCH sample has median excess kurtosis of 2.06, well below the observed 18.06. This fitted simulation explains some tail weight through clustering. The remaining gap and the residual diagnostics motivate heavier-tailed innovations.

### How uncertain is the measured kurtosis when shocks cluster?

A **moving-block bootstrap** draws contiguous runs with replacement, joins them and keeps enough observations to match the original sample length. For four values $a,b,c,d$ and a block length of two, a draw of the runs $(b,c)$ and $(a,b)$ gives $b,c,a,b$. Pairs within each run survive. The join between runs introduces a new pair. A block length of one reduces to sampling individual observations with replacement.

Compare the two resampling procedures for 2010–2019. For each replicate compute excess kurtosis and take the middle 90% of the replicate values. Inspect how the endpoints move when each resampled stretch lasts 20 trading days.

```python
# (c) How uncertain is a kurtosis estimate? iid bootstrap against moving-block bootstrap, 2010-2019.
rng = np.random.default_rng(3)
def block_boot_kurt(x, block, B=1000):
    m = len(x); nb = int(np.ceil(m / block))
    starts = rng.integers(0, m - block + 1, size=(B, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(B, -1)[:, :m]
    X = x[idx]
    return ((X - X.mean(1, keepdims=True)) ** 4).mean(1) / X.var(1) ** 2 - 3
k_iid = block_boot_kurt(sub, 1)
k_blk = block_boot_kurt(sub, 20)
print(f"2010-2019 excess kurtosis {excess_kurtosis(sub):.2f}; bootstrap 90% interval, iid: [{np.quantile(k_iid, .05):.1f}, {np.quantile(k_iid, .95):.1f}], "
      f"20-day blocks: [{np.quantile(k_blk, .05):.1f}, {np.quantile(k_blk, .95):.1f}]")
```

| Resampling scheme | 90% percentile interval around the sample estimate of 4.54 |
|---|---|
| Individual days | [3.1, 6.3] |
| Moving blocks of 20 days | [2.5, 6.8] |

The block interval is wider here. It retains some of the tendency for large moves to occur together, so uncertainty about kurtosis grows. The interval describes sampling uncertainty in the kurtosis estimate. For a formal goodness-of-fit p-value near a decision threshold, simulate and refit an appropriate dependent null or use a block-based test calibrated for that null. Resampling the observed returns in blocks alone keeps their observed departure from the model.

The observed normal scores are far beyond their independent-reference cutoffs, roughly 50 to 350 times as large. The t scores are closer, at about 4 to 20 times their cutoffs, and still indicate substantial departures. The simulations show why the reported independent tails should be read as diagnostics under their stated assumptions.

::: details Going deeper
In `block_boot_kurt`, the axes of the index array identify replicate, block and offset. `starts[:, :, None]` adds the offset axis, and adding `np.arange(block)` turns each start into consecutive indices. Reshape to one row per replicate, truncate the last block, then use that array to select returns. A block retains dependence up to its length within runs. Longer blocks preserve more order and leave fewer independently chosen runs.
:::

Why could both normality tests reject nearly every normal-innovation GARCH series?

::: details Answer
They score the pooled returns against one fixed normal law. A varying conditional width changes that pooled law even when the shocks in forecast-volatility units are normal.
:::

### Before you practise

- Compound wealth with growth factors and sum log returns over time.
- Refit any distribution parameters when you build a simulated reference for a fitted score.
- Use squared or absolute returns to look for memory in size.
- Forecast variance from past shocks, then check the scaled shocks for both dependence and shape.
- Extend the reference to account for time dependence when it matters to the decision.

| If you see this | Use this |
|---|---|
| A large gap between observed and predicted tail counts | A QQ plot and a refitted distribution test |
| Weak signed correlation and persistent correlation in the squares | EWMA or GARCH followed by residual diagnostics |
| A narrow uncertainty interval built from shuffled or independently resampled days | Compare with contiguous-block resampling for the statistic |
| A borderline fitted-model test with dependent observations | A reference calibrated under the dependent null |

## Exercises

**Exercise 19.1.** Take a one-dimensional array of PIT probabilities strictly between zero and one. Return $A^2$ using the paired ranks in the formula above. For the one-point input $0.5$, the two logs give $-1-\ln(0.5)-\ln(0.5)=2\ln 2-1$.

::: details Hint
Sort once, construct ranks from 1 through the sample length, and reverse the sorted array for the second log. `np.log1p(-u)` evaluates $\ln(1-u)$.
:::

```python exercise=19.1
def anderson_darling(u):
    """A^2 for a 1-D array of PIT values in (0, 1)."""
    raise NotImplementedError
```

```python check=19.1
assert abs(anderson_darling(np.array([0.5])) - (2 * np.log(2) - 1)) < 1e-9, "one observation at 0.5 gives 2 ln 2 - 1"
g = np.random.default_rng(0)
u = g.uniform(size=7)
us = np.sort(u); ref = -7 - sum((2 * i - 1) * (np.log(us[i - 1]) + np.log(1 - us[7 - i])) for i in range(1, 8)) / 7
assert abs(anderson_darling(u) - ref) < 1e-9, "does not match the formula; sort first and pair u_(i) with u_(n+1-i)"
assert abs(anderson_darling(u[::-1]) - ref) < 1e-9, "the order of the input must not matter"
m = np.mean([anderson_darling(g.uniform(size=50)) for _ in range(3000)])
assert abs(m - 1) < 0.06, f"for a fully specified model the mean of A^2 is 1, you got {m:.3f}"
print("19.1 correct")
```

```python solution=19.1
def anderson_darling(u):
    u = np.sort(np.asarray(u, dtype=float))
    m = len(u)
    i = np.arange(1, m + 1)
    return -m - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[::-1])))
```

**Exercise 19.2.** Return one EWMA variance per shock. Entry zero is the supplied $h_0$. At index $t>0$, combine the previous variance with the squared shock at index $t-1$.

::: details Hint
Allocate an array of the input length and start the loop at index 1. Use the hand calculation above to check the first two updates.
:::

```python exercise=19.2
def ewma_variance(x, lam, h0):
    """Array of h_0 ... h_{T-1}; h_t uses only x_0 ... x_{t-1}."""
    raise NotImplementedError
```

```python check=19.2
x = np.array([0.01, -0.02, 0.03, 0.0, -0.01])
h = ewma_variance(x, 0.9, 1e-4)
assert len(h) == 5 and abs(h[0] - 1e-4) < 1e-15, "h[0] must be h0"
assert abs(h[1] - (0.9 * 1e-4 + 0.1 * 0.01 ** 2)) < 1e-15, "h[1] = lam h0 + (1-lam) x0^2"
ref = [1e-4]
for t in range(1, 5):
    ref.append(0.9 * ref[-1] + 0.1 * x[t - 1] ** 2)
assert np.allclose(h, ref, rtol=1e-12), "recursion differs from the definition"
x2 = x.copy(); x2[-1] = 0.5
assert np.allclose(ewma_variance(x2, 0.9, 1e-4), h), "the last return must not change any of the h values (look-ahead)"
print("19.2 correct")
```

```python solution=19.2
def ewma_variance(x, lam, h0):
    x = np.asarray(x, dtype=float)
    h = np.empty(len(x)); h[0] = h0
    for t in range(1, len(x)):
        h[t] = lam * h[t - 1] + (1 - lam) * x[t - 1] ** 2
    return h
```

**Exercise 19.3.** Return the Gaussian GARCH log-likelihood for `y`. Form $e=y-\mu$ and initialise both the previous variance and the previous squared shock to the sample variance of $e$ before the first update.

::: details Hint
Update variance before scoring each observation. Store the current squared shock for the next iteration. The function returns the log-likelihood, so change the sign of the negative log-likelihood formula in the worked section.
:::

```python exercise=19.3
def garch_loglik(y, mu, omega, alpha, beta):
    """Sum over t of log N(e_t; 0, h_t) with h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}."""
    raise NotImplementedError
```

```python check=19.3
g = np.random.default_rng(1)
y = g.standard_normal(60) * 0.01 + 0.0003
mu, om, al, be = 0.0003, 2e-6, 0.08, 0.9
e = y - mu; h0 = e.var(); hh = h0; ll = 0.0; prev2 = h0
for t in range(60):
    hh = om + al * prev2 + be * hh
    ll += -0.5 * (np.log(2 * np.pi * hh) + e[t] ** 2 / hh)
    prev2 = e[t] ** 2
assert abs(garch_loglik(y, mu, om, al, be) - ll) < 1e-8, "log-likelihood differs from the loop; the first h uses h0 for both e_{-1}^2 and h_{-1}"
assert garch_loglik(y, mu, om, al, be) > garch_loglik(y, mu, om, 0.5, 0.45) - 50, "sanity"
print("19.3 correct")
```

```python solution=19.3
def garch_loglik(y, mu, omega, alpha, beta):
    e = np.asarray(y, dtype=float) - mu
    h0 = e.var()
    h = np.empty(len(e)); prev_h, prev_e2 = h0, h0
    for t in range(len(e)):
        h[t] = omega + alpha * prev_e2 + beta * prev_h
        prev_h, prev_e2 = h[t], e[t] ** 2
    return -0.5 * np.sum(np.log(2 * np.pi * h) + e ** 2 / h)
```

**Exercise 19.4.** Return a refitted Anderson–Darling bootstrap p-value for a normal model. Simulate `B` independent samples the same length as `x`, using the given seed. Fit the mean and standard deviation in each sample and in the observed data, then return $(1+b)/(1+B)$ with $b$ the number of simulated scores at least as large as the observed score.

::: details Hint
Standard normal draws suffice because the fitted-normal score is pivotal. Write one scoring operation and use it on the observed data and every simulation.
:::

```python exercise=19.4
def normal_ad_pvalue(x, B=499, seed=0):
    """Parametric-bootstrap p-value of the AD test of normality (mean and sd fitted, refitted for every simulated sample)."""
    raise NotImplementedError
```

```python check=19.4
g = np.random.default_rng(11)
p_norm = [normal_ad_pvalue(g.standard_normal(100) * 3 + 5, B=199, seed=i) for i in range(150)]
rate = np.mean(np.array(p_norm) < 0.05)
assert 0.005 <= rate <= 0.12, f"on truly normal samples about 5% of p-values should be below 0.05, you got {rate:.3f}"
assert abs(np.mean(p_norm) - 0.5) < 0.08, f"p-values under the null should average 0.5, you got {np.mean(p_norm):.2f}"
p_t = normal_ad_pvalue(g.standard_t(3, size=500), B=199, seed=0)
assert p_t < 0.02, f"a t(3) sample of 500 must be rejected, p = {p_t:.3f}"
assert normal_ad_pvalue(np.arange(1.0, 30.0), B=99) >= 0.01
print("19.4 correct")
```

```python solution=19.4
def normal_ad_pvalue(x, B=499, seed=0):
    x = np.asarray(x, dtype=float)
    def a2(X):
        z = (X - X.mean(-1, keepdims=True)) / X.std(-1, keepdims=True)
        u = np.clip(np.sort(stats.norm.cdf(z), axis=-1), 1e-15, 1 - 1e-15)
        m = X.shape[-1]; i = np.arange(1, m + 1)
        return -m - np.mean((2 * i - 1) * (np.log(u) + np.log1p(-u[..., ::-1])), axis=-1)
    obs = a2(x)
    sims = a2(np.random.default_rng(seed).standard_normal((B, len(x))))
    return (1 + np.sum(sims >= obs)) / (1 + B)
```

**Exercise 19.5.** Return the Ljung–Box score and upper-tail p-value through lag `h`. Use $h-\text{model_df}$ degrees of freedom. The exercise uses $\text{model_df}<h$.

::: details Hint
Centre the input once. For lag $k$, multiply `x[k:]` by `x[:-k]` elementwise and divide the sum by the full centred sum of squares. Changing degrees of freedom changes the reference probability, while $Q$ stays fixed.
:::

```python exercise=19.5
def ljung_box_q(x, h, model_df=0):
    """Return (Q, p-value) for lags 1..h."""
    raise NotImplementedError
```

```python check=19.5
from statsmodels.stats.diagnostic import acorr_ljungbox as _lb
g = np.random.default_rng(2)
x = g.standard_normal(300); x[1:] += 0.3 * x[:-1]
Q, p = ljung_box_q(x, 8)
ref = _lb(x, lags=[8])
assert abs(Q - ref.lb_stat.iloc[0]) < 1e-8, f"Q = {Q:.4f}, expected {ref.lb_stat.iloc[0]:.4f}"
assert abs(p - ref.lb_pvalue.iloc[0]) < 1e-8, "p-value differs"
Q2, p2 = ljung_box_q(x, 8, model_df=2)
assert abs(Q2 - Q) < 1e-10 and abs(p2 - stats.chi2.sf(Q, 6)) < 1e-8, "with model_df=2 the degrees of freedom are 6"
print("19.5 correct")
```

```python solution=19.5
def ljung_box_q(x, h, model_df=0):
    x = np.asarray(x, dtype=float) - np.mean(x)
    m = len(x)
    c0 = np.sum(x * x)
    rho = np.array([np.sum(x[k:] * x[:-k]) / c0 for k in range(1, h + 1)])
    Q = m * (m + 2) * np.sum(rho ** 2 / (m - np.arange(1, h + 1)))
    return Q, stats.chi2.sf(Q, h - model_df)
```

## What a company would ask

**1. "Our VaR assumes normal returns. Is that a problem?"** Use the firm's returns. Deliver a one-page assessment with a QQ plot, observed and expected tail counts beyond three, four and five standard deviations, and a fitted-model test with its dependence assumptions. Compare a t and a volatility-filtered alternative on later data in the [VaR chapter](20-value-at-risk.html).

**2. "Which volatility should size our positions: a 20-day standard deviation, EWMA or GARCH?"** Position sizing means choosing the amount invested. Compare forecasts of tomorrow's squared return over a period reserved for evaluation. Estimate all model inputs with data available before each forecast. The in-sample EWMA and GARCH paths correlate at 0.984. Test whether the different multiweek forecasts improve decisions.

**3. "Does the GARCH model pass its tests?"** Show the change in squared-residual correlation and the remaining shape discrepancy. Include the negative skewness and Anderson–Darling scores alongside the nominal p-values. Describe how you would simulate and refit the full model to assess its remaining errors.

## Interview

**You fit a Student t to returns and run `kstest` with the fitted parameters. What is wrong?**

::: details Answer
The standard Kolmogorov–Smirnov reference assumes the CDF was fixed in advance. Fitting brings the CDF closer to the sample. For the t, simulate from the fitted law, refit all parameters on each repeat and rebuild the reference. For fitted-normal Anderson–Darling, standard normal draws suffice because the refitted score is pivotal. In this example the refitted 95th percentile was about 0.75 and the fixed-model value was 2.47.
:::

**Returns pass Ljung-Box but squared returns fail badly. What does that mean?**

::: details Answer
There may be little linear predictability in signed returns and substantial predictability in their size. Here lag-one return correlation is 0.016 and squared-return correlation is 0.206. Treat the signed-series p-value cautiously under clustering. The nominal test rejected 53% of simulated GARCH series with zero return autocorrelation.
:::

**Monthly returns are sums of 21 daily ones. Why does the CLT not make them normal?**

::: details Answer
Log returns add, but 21 days is a finite horizon and their sizes are dependent. The iid central limit theorem concerns the limiting shape for finite variance. The separate kurtosis rule needs a finite fourth moment. Shuffling gives 21-day excess kurtosis of 0.824 and the original order gives 4.246. The diagnostic uses 759 nonoverlapping blocks.
:::

## Take it further

Fit GJR-GARCH by hand and ask whether the residual skewness moves from about −0.57 toward zero and whether the t diagnostic improves. In the GARCH update replace $\alpha$ by $\alpha+\gamma\mathbb{1}[e_{t-1}<0]$. The indicator is one after a negative shock and zero otherwise, and $\gamma$ adds a separate response to negative shocks of the same size. The lagged shocks can still serve as inputs to the linear filter. Repeat on daily Bitcoin blocks that contain a full set of hourly returns.

References:

- Rama Cont, "Empirical properties of asset returns: stylized facts and statistical issues", Quantitative Finance 1 (2001), 223-236.
- Tim Bollerslev, "Generalized autoregressive conditional heteroskedasticity", Journal of Econometrics 31 (1986), 307-327.
- Alexander McNeil, Rudiger Frey and Paul Embrechts, Quantitative Risk Management, Princeton University Press (2nd edition, 2015).
