---
id: "01"
title: Python for Julia and Mathematica users
part: lab
weeks: "1"
hours: 20
data: [nist_gauss3, nist_certified]
summary: Translate what you already know from Mathematica and Julia into working Python, avoid its five classic traps, and use it to find the two peaks in a real spectrum.
---

## The problem

A collaborator asks for the centres of two overlapping peaks in a scan. You can see a crest and a shoulder, a stretch where the signal flattens on the side of the crest. What positions can you report? You know how to work with arrays, functions and plots in Julia or Mathematica. Here you will do the analysis in Python.

By the end you can

- inspect a labelled table and match a reading to a channel,
- predict which edits affect the original data,
- translate array operations and choose the axis to summarize,
- locate candidate peak centres and compare them with a reference fit,
- save an analysis so someone else can rerun it.

## The data

Open the notebook from this chapter and run its first cell before any imports. It locates `coursekit`, the folder of data helpers included with this course. For a local copy, follow [the setup instructions](guide.html) and keep the notebook inside the project. Run cells from the top down. Checks appear below each task. The worked answers fold open on the chapter web page.

Gauss3 comes from NIST's Statistical Reference Datasets. NIST simulated two Gaussian peaks on an exponential baseline, the background under the peaks, and added noise. Each row gives a channel $x$ and a response $y$ in arbitrary units. Use the channel to report a location and the row position to address a Python array.

A **module** groups reusable code. An **import** makes that code available, and an **alias** gives it a local name. Use `np` for NumPy, which works with numerical arrays, and `pd` for pandas, which works with tables. Import the course tools for loading data (`load`), finding input files (`path`), querying tables (`sql`) and styling plots (`C` and `style`).

```python
import numpy as np, pandas as pd
from coursekit import load, path, sql, C, style
plt = style()
```

The cell makes these names available. Parentheses call a function. Here `style()` returns the plotting interface stored in `plt`.

Load the scan. It is a **DataFrame**, a table with named columns and an **index**, the labels of its rows. A single column such as `g.x` is a **Series**, a labelled vector. Read `.shape` as the row count followed by the column count.

```python
g = load("nist_gauss3")
print(g.shape, list(g.columns), "x from", g.x.min(), "to", g.x.max())
```

The shape is `(250, 2)`. The channel labels range from 1 to 250.

Use `head` to preview the first few rows and `to_string` to format them as text.

```python
print(g.head(3).to_string())
```

The first response belongs to channel 1. The 0 on the left is the row label. Keep those two numbers separate when you report a peak location.

How would you describe the typical response and its spread? For readings 2, 4 and 9, the **mean** is $(2+4+9)/3=5$. A **quantile** marks a chosen cumulative fraction of the readings. The **median** is the halfway quantile, here the middle reading, 4.

**Sample variance** adds squared deviations from the mean and divides by $n-1$, where $n$ counts the readings. The **sample standard deviation** (SD) is its square root and has the units of the readings. For the example the variance is $(9+1+16)/(3-1)=13$ and the SD is $\sqrt{13}$.

Use `describe()` to display these summaries. `count` counts present values, and `round(2)` rounds the display to two decimal places. A missing value is an absent or unusable entry.

```python
print(g.y.describe().round(2).to_string())
```

| What to compare | What the output shows |
|---|---|
| Present responses and rows | Both counts are 250. The scan has no missing values. |
| Mean and median | 60.53 and 58.98 response units, respectively. |
| Sample SD | 40.15 response units across channels. |

The SD across channels includes variation in the signal and baseline. To measure noise alone you would need repeated readings or a model that accounts for the changing signal.

**Quick check.** Which number belongs in a report of the first reading's location?

::: details Answer
Channel 1. The label 0 identifies the row in the DataFrame.
:::

## The Rosetta table

An **array** stores indexed values of a common data type. A Python **list** is an ordered collection whose entries can be changed. Use this translation table as a reference. An **anonymous function** is written without a name. To **map** a function is to apply it to each item. A **dictionary** maps keys such as `"a"` to values such as `1`.

| Task | Mathematica | Julia | Python (NumPy) |
|---|---|---|---|
| First element | `a[[1]]` | `a[1]` | `a[0]` |
| Last element | `a[[-1]]` | `a[end]` | `a[-1]` |
| Elements 2 to 4 | `a[[2;;4]]` | `a[2:4]` | `a[1:4]` |
| Range 0 to 1 in 5 points | `Subdivide[0,1,4]` | `range(0,1,length=5)` | `np.linspace(0, 1, 5)` |
| Elementwise square | `a^2` | `a .^ 2` | `a ** 2` |
| Matrix product | `A . B` | `A * B` | `A @ B` |
| Solve $Ax=b$ | `LinearSolve[A,b]` | `A \ b` | `np.linalg.solve(A, b)` |
| Function | `f[x_] := x^2` | `f(x) = x^2` | `def f(x): return x**2` |
| Anonymous function | `#^2 &` | `x -> x^2` | `lambda x: x**2` |
| Map over a list | `f /@ list` | `f.(list)` or `map(f, list)` | `[f(v) for v in lst]` or `f(arr)` |
| Association / Dict | `<\|"a"->1\|>` | `Dict("a"=>1)` | `{"a": 1}` |
| Loop | `Do[..., {i, n}]` | `for i in 1:n` | `for i in range(n):` |
| Plot | `ListPlot[...]` | `plot(x, y)` | `plt.plot(x, y)` |
| Table | `Dataset[...]` | `DataFrame(...)` | `pd.DataFrame(...)` |

## Indexing, views and mutability

### Where does a slice stop?

Python counts array positions from zero. For `[10, 11, 12, 13, 14]`, position 1 holds 11 and `-1` addresses the last item. A **slice** selects a range of positions. The slice `a[1:4]` keeps positions 1 through 3. For in-range bounds $i\leq j$, `a[i:j]` has $j-i$ elements. The slices `a[:k]` and `a[k:]` split an array at position `k`.

Use `np.arange(10, 20)` to make consecutive integers starting at 10 and stopping before 20. Predict which entries the slice will print.

```python
a = np.arange(10, 20)
print("a[0], a[-1]:", a[0], a[-1], "| a[1:4]:", a[1:4], "| a[:3] + a[3:] has", len(a[:3]) + len(a[3:]), "elements")
```

Find `[11 12 13]` in the output. The printed lengths on the two sides of the split add to the original length.

### Which edits reach the source?

A basic NumPy slice is a **view**. It shares storage with its source. **Mutation** means changing an existing object. For `[10, 11, 12, 13, 14]`, the first item of `a[2:5]` shares a location with the third item of `a`. Test that link by editing `b`.

```python
b = a[2:5]            # a view: no copy
b[0] = 99
print("after b[0] = 99, a[2] is", a[2])
```

The new value appears at `a[2]`. In Julia, `a[3:5]` selects the corresponding positions and creates a copy. Use Julia's `@view` to share storage.

A **copy** here owns separate storage. Make a copy of the same slice and change its second value.

```python
c = a[2:5].copy()     # an independent copy
c[1] = -1
print("after c[1] = -1, a[3] is", a[3])
```

The source at `a[3]` stays at 13. Reading a selection made with a list of positions also gives a copy. Try changing `d`.

```python
d = a[[0, 1, 2]]      # fancy (list) indexing copies
d[0] = -5
print("fancy index is a copy: a[0] is", a[0])
```

The first entry of `a` stays at 10. Assignment directly to an indexed selection, as in `a[[0, 1]] = 0`, writes into `a`.

A **mask** selects positions where a condition is true. Use a comparison to make a mask and apply it to `a`.

```python
mask = a > 15         # boolean mask
print("a > 15 selects", a[mask])
```

The selected values include the 99 from the earlier edit. Reading `a[mask]` makes a copy of the kept values.

::: details Going deeper
Memory order tells you which axis changes fastest as you walk through storage. NumPy normally creates arrays in row-major order, where the last axis changes fastest. It can represent column-major order too. Julia uses column-major order, where the first axis changes fastest. Mathematica can also use packed arrays, which store numeric values in a contiguous block. Check the layout and interface contract when passing raw storage to compiled code. Julia's `!` suffix signals mutation by convention. In Python, check the function's contract for how it treats its inputs.
:::

### Does a call start with a fresh list?

A **default argument** supplies a value when the caller omits it. Python evaluates it once, when `def` defines the function. Indentation marks which lines belong to the function. The same rule marks the body of a loop or conditional.

Trace three calls with values 1, 2 and 3. Each call to `collect` appends to one shared list. Use `None`, Python's value for absence, to signal that the function should create a fresh list. `acc is None` checks whether `acc` refers to that exact object. The conditional expression chooses `[]` only in that case.

```python
def collect(v, acc=[]):          # the bug
    acc.append(v)
    return acc

def collect_ok(v, acc=None):     # the fix
    acc = [] if acc is None else acc
    acc.append(v)
    return acc

print("buggy:", collect(1), collect(2), collect(3))
print("fixed:", collect_ok(1), collect_ok(2), collect_ok(3))
```

All three calls run before `print` displays their returns. The buggy version displays the same final list three times. The fixed version has a separate list for each call that omits `acc`.

Assignment to a second name also shares the object. Use `list(x)` when you want a separate outer list. `is not` tests whether two references point to different objects.

```python
x = [1, 2, 3]; y = x; y.append(4)
print("y = x does not copy:", x, "| list(x) does:", x is not list(x))
```

Appending through `y` changes what `x` displays. Copying the outer list would still share any mutable objects stored inside it.

**Quick check.** How can you edit a basic NumPy slice while preserving the source?

::: details Answer
Call `.copy()` on the slice before changing it.
:::

## Broadcasting, vectorising and the language basics

### How far is each channel from each trial centre?

Multiplication has a meaning set by the object. A Python list `[1, 2] * 2` gives `[1, 2, 1, 2]` by repetition. A NumPy array `np.array([1, 2]) * 2` gives `[2, 4]` by scaling each entry. For matrix multiplication use `@`.

Draw a grid for channels 10 and 12 and trial centres 9 and 13. In the first row the distances are $10-9=1$ and $13-10=3$. In the second they are $12-9=3$ and $13-12=1$. In general, $d_{ij}=\lvert x_i-c_j\rvert$, where $x_i$ is the channel for row $i$ and $c_j$ is the candidate for column $j$.

An **axis** identifies one dimension of an array. Its **shape** lists the dimension lengths. **Broadcasting** aligns compatible dimensions so one expression can fill that grid. Reading from the trailing dimensions, the lengths must match or one of them must be one. A column with shape $(n,1)$ and a row with shape $(1,m)$ produce shape $(n,m)$, where $n$ counts channels and $m$ counts candidates. Julia uses a dot to express the broadcast. NumPy performs it as part of the array operation.

Use `.values` to read the channels as a NumPy array. In an array index, `None` inserts a length-one axis. `[:, None]` makes a column and `[None, :]` makes a row. `np.abs` takes absolute values. `argmin(0)` reduces the row axis to one position of a minimum per column.

```python
import time
centres = np.array([50.0, 112.0, 148.0])
dist = np.abs(g.x.values[:, None] - centres[None, :])
print("shape", dist.shape, "| nearest channel to each candidate:", g.x.values[dist.argmin(0)])
```

The shape is `(250, 3)`. Each supplied candidate has an exact channel match. In the next section you will use the responses to find candidates from the scan itself.

**Quick check.** What would `dist.argmin(1)` give you?

::: details Answer
One candidate position per channel. It finds the minimum across the columns of each row.
:::

### Does the faster calculation do the same work?

For `[2, 3, 4]`, you can accumulate $2^2+3^2+4^2=29$ one term at a time or take the vector's dot product with itself. **Vectorization** expresses repeated work as an array operation, letting a compiled routine perform the loop. A compiled routine can execute machine instructions without stepping through each iteration in Python.

Use `np.tile` to repeat the response array so the timings are easier to compare. Sum the squares in a Python loop and then with `np.dot`. Use `np.isclose` because finite-precision arithmetic can round differently when operations are ordered differently.

```python
# Vectorising: the same sum of squares by loop and by array expression
y = g.y.values
big = np.tile(y, 2000)
t0 = time.perf_counter(); s_loop = 0.0
for v in big:
    s_loop += v * v
t1 = time.perf_counter(); s_vec = np.dot(big, big); t2 = time.perf_counter()
print("same answer:", np.isclose(s_loop, s_vec), "| array version faster by a factor of at least 20:", (t1 - t0) / (t2 - t1) > 20)
```

Check `same answer` first. The recorded run also passed the speed threshold of a factor of 20. Treat that speed as a measurement of this run.

::: details Going deeper
`perf_counter()` reads a clock for elapsed time. Subtract the start from the end of each computation, then divide the loop time by the array time. Array size, library implementation and machine load affect the ratio.
:::

### How do you return a named result?

A **keyword argument** supplies a value by parameter name, as in `ndigits=3`. Parameters after `*` must be passed by name. The function returns a dictionary with keys for the label, number of entries and mean. For readings 2, 4 and 9, the count would be 3 and the mean would be 5.

Define the function and call it on the scan. `len` counts entries, `float` converts the mean to Python's floating-point number type, and `round` rounds it to the requested precision.

```python
def summary(values, *, ndigits=2, label="y"):
    """Keyword-only options after the star: a good habit for anything with many settings."""
    return {"label": label, "n": len(values), "mean": round(float(np.mean(values)), ndigits)}

stats_ = summary(y, ndigits=3)
```

The returned result is in `stats_`. Access a field by its key, as in `stats_["mean"]`.

An **f-string** inserts the values of expressions inside braces. Use `:.2f` for two decimal places and `:.2e` for scientific notation, a coefficient times a power of ten.

```python
print(f"{stats_['label']}: n = {stats_['n']}, mean = {stats_['mean']:.2f}, in scientific form {stats_['mean']:.2e}")
```

Both formats describe the same mean response. The display gives 60.53 in decimal form and `6.05e+01` in scientific form.

### How do you build one collection from another?

A **comprehension** builds a collection by iteration. Read the `for` clause first, then any `if` filter, then the expression that creates the new entry. `range(5)` produces positions 0 through 4. `v % 2 == 0` keeps values with zero remainder when divided by two.

Make a list of squared even values and a dictionary of response values keyed by position labels.

```python
squares = [v ** 2 for v in range(5) if v % 2 == 0]           # list comprehension
lookup = {f"ch{i}": float(y[i]) for i in range(3)}            # dict comprehension
print(squares, lookup)
```

The squares are `[0, 4, 16]`. The key `ch0` names the response at position zero. That response belongs to channel 1.

### Where should you look when a lookup fails?

An **exception** reports an operation that could not complete. A **traceback** lists calls leading to the failure. Attempt the lookup inside `try` and use `except KeyError` to catch a missing dictionary key. The code prints the tail of the traceback.

```python
import traceback
try:
    lookup["ch7"]
except KeyError:
    print("\n".join(traceback.format_exc().splitlines()[-3:]))
```

Start at `KeyError: 'ch7'`, then find the failing expression above it. `IndexError` usually means a position is out of bounds. `TypeError` signals an unsupported type or operation. `ValueError` signals an unacceptable value of a type that the operation accepts.

**Quick check.** If a dictionary lookup gives `KeyError`, what should you inspect first?

::: details Answer
Inspect the key in the last line and compare it with the keys actually stored in the dictionary.
:::

## pandas in ten lines, then the spectrum

### How does the response vary by region?

For responses 2, 4, 9 and 11 in groups A, A, B and B, the means are $(2+4)/2=3$ and $(9+11)/2=10$. **Aggregation** computes a summary over rows. Grouping lets you keep one summary per region.

Copy the table before adding a derived column. A **bin** is an interval used to group values. `pd.cut` assigns each channel to an interval.

```python
df = g.copy()                                       # 1. never modify a loaded frame by accident
df["bin"] = pd.cut(df.x, bins=5)                    # 2. a new column
```

`df` now carries a bin label for every row. Use `g` when you want the loaded table without derived columns.

Filter with a string using `query`, then sort the full copied table by response using `sort_values`. The first element of `.shape` counts the filtered rows.

```python
print(df.query("y > 120").shape[0], "points above 120")                 # 3. filter with a string
print(df.sort_values("y", ascending=False).head(2).to_string())         # 4. sort
```

There are 19 readings above 120 response units. The ranked preview still displays the original row labels and the corresponding channels.

Use `groupby` to form the groups and `agg` to calculate the mean, sample SD and count per group. `observed=True` keeps groups represented in the scan. An interval written `(a, b]` excludes its lower edge and includes its upper edge.

```python
print(df.groupby("bin", observed=True).y.agg(["mean", "std", "count"]).round(1).to_string())   # 5. split-apply-combine
```

The interval $(100.6,150.4]$ has the largest mean, 116.6 response units. It contains both certified centres listed below.

### When do you select by label or by position?

Divide each response by the maximum to see it as a fraction of that maximum. Create a column of true and false values from the comparison with one half. `value_counts` counts the outcomes and `to_dict` displays the counts as a dictionary.

```python
df["y_rel"] = df.y / df.y.max()                     # 6. vectorised arithmetic
df["above"] = df.y_rel > 0.5                        # 7. boolean column
print(df.above.value_counts().to_dict())            # 8. counts
```

Read `True: 108` as the number of readings above half the maximum. You would need their channel locations to infer the width of a contiguous feature.

Select channels by testing the `x` values. `between` includes both endpoints by default. `.loc` here accepts a row mask and a column label. `.iloc` uses row and column positions, and its slice stops are excluded.

```python
print(df.loc[df.x.between(100, 120), "y"].mean().round(2))              # 9. label-based selection
print(df.iloc[:2, :2].to_string())                  # 10. position-based selection
```

The first output gives a mean response of 126.53 over channels 100 through 120. The second gives the first two rows and columns by position.

**Quick check.** If a copy of the table is sorted by response, how can you get `y` at channel 110?

::: details Answer
Use `df.loc[df.x == 110, "y"]`. Sorting can move the row to a new position.
:::

### Can smoothing reveal both centres?

A **moving average** takes the mean in each successive window of readings. For 1, 2, 3, 4 and 5 with a window of three, compute $(1+2+3)/3$, $(2+3+4)/3$ and $(3+4+5)/3$. Align the resulting `[2, 3, 4]` with the middle position of each window.

For a window with $w=2h+1$ readings,

$$m_i=\frac{1}{w}\sum_{k=-h}^{h}y_{i+k}.$$

Here $m_i$ is the average at position $i$, $h$ is the number of neighbours on either side and $y_{i+k}$ is the reading $k$ positions away. With $n$ readings there are $n-w+1$ full windows.

Use `np.convolve` to slide nine weights of $1/9$ across the scan. The `valid` setting keeps full windows. Take four channels off each end of `x` to get the matching centre positions.

```python
from scipy.signal import savgol_filter

x = g.x.values
ma = np.convolve(y, np.ones(9) / 9, mode="valid")         # moving average, 9 points
x_ma = x[4:-4]
```

|ma| and |x_ma| now line up. Use |x_ma| to look up the channel corresponding to a moving-average position.

A **Savitzky–Golay filter** fits a low-degree polynomial in each local window. A cubic is a polynomial of degree three. This fit can preserve peak shapes better than a moving average, which can flatten sharp features. Fit local cubics over 21 readings. Use `argmax()` to find the position of the largest value and use that position to look up a channel.

```python
sg = savgol_filter(y, 21, 3)
print("argmax of the raw data: x =", x[y.argmax()], "| of the moving average:", x_ma[ma.argmax()], "| of Savitzky-Golay:", x[sg.argmax()])
```

| Series | Channel of maximum response |
|---|---:|
| Raw readings | 110 |
| Moving average | 113 |
| Savitzky–Golay smooth | 113 |

Both smoothers pick the same crest. The later feature lies on its shoulder. To see it, look for a stretch where the curve bends downward even while the signal is falling.

### Where does the curve bend downward?

For equally spaced readings 12, 10 and 5, the consecutive changes are $10-12=-2$ and $5-10=-5$. The change in slope at unit spacing is $-5-(-2)=-3$ per squared channel. The negative sign tells you the slope is decreasing. Here **curvature** refers to the second derivative, the change of slope per unit of $x$.

Ask the local cubic for its second derivative with `deriv=2`, using a wider window. The scan spacing is one channel, which agrees with the default spacing used by the filter. Negate the derivative so each downward bend becomes a positive feature. A local maximum is higher than its immediate neighbours in this scan. Use `height` to keep maxima in the negated derivative at least half as high as its largest value. The function returns positions and peak properties. Use `_` for the properties that this analysis sets aside.

```python
d2 = savgol_filter(y, 41, 3, deriv=2)                      # second derivative of the smooth curve
from scipy.signal import find_peaks
idx, _ = find_peaks(-d2, height=0.5 * (-d2).max())          # strongly negative curvature = a peak
```

`idx` now holds positions in the original scan. To see how well they estimate the centres, compare their channels with NIST's reference values.

The reference values in `nist_certified` are fitted parameters, quantities adjusted to match the scan. NIST adjusted the baseline and both peaks together. Select Gauss3 and the centre parameters `b4` and `b7`. `isin` tests membership, and `&` combines the two masks element by element.

```python
cert = load("nist_certified")
true_pos = cert[(cert.problem == "Gauss3") & cert.parameter.isin(["b4", "b7"])].certified.values
print("curvature minima at x =", x[idx], "| certified peak positions:", true_pos.round(2))
```

| Feature | Curvature minimum (channel) | Certified fitted centre (channel, rounded) |
|---|---:|---:|
| Earlier peak | 109 | 111.64 |
| Later peak | 149 | 147.76 |

Plot the raw and smoothed responses beside the derivative. In the derivative panel the points mark candidates and the dashed lines mark certified centres.

```python hide
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
axs[0].plot(x, y, ".", ms=3, color=C.muted, label="data")
axs[0].plot(x_ma, ma, color=C.orange, lw=1.5, label="moving average, 9 points")
axs[0].plot(x, sg, color=C.blue, lw=1.5, label="Savitzky-Golay, 21 points")
axs[0].set_xlabel("x (channel)"); axs[0].set_ylabel("y (arbitrary units)")
axs[0].set_title("One maximum, two peaks"); axs[0].legend(fontsize=8)
axs[1].plot(x, d2, color=C.blue)
axs[1].axhline(0, color=C.muted, lw=1)
for k_, t_ in enumerate(true_pos):
    axs[1].axvline(t_, color=C.orange, lw=1.2, ls="--", label="certified position" if k_ == 0 else None)
axs[1].plot(x[idx], d2[idx], "o", color=C.red, label="found")
axs[1].set_xlabel("x (channel)"); axs[1].set_ylabel("second derivative (units of y per x^2)")
axs[1].set_title("Two curvature minima"); axs[1].legend(fontsize=8)
plt.show()
```

The shoulder on the left corresponds to the later dip on the right. The candidates sit farther apart than the fitted centres. The overlap, baseline, smoothing and noise can all affect the minimum locations.

**Bias** is the average estimated value over repeated samples minus the target. These offsets come from a single scan, so use them to judge this scan and use repeated simulations to study bias. To estimate the centres and their uncertainty, fit both peaks and the baseline together as in [Chapter 3](03-least-squares-nist.html). The result depends on the suitability of that model.

**Quick check.** If the global maximum is stable across both smoothers, have you located the later centre?

::: details Answer
No. Both maxima come from the combined response. The second derivative gives a candidate for the shoulder even without a separate maximum there.
:::

## Git in six commands

Which version of your script produced the report? **Version control** records changes so you can recover an earlier version. A Git **repository** holds that history. **Staging** selects changes for the next snapshot. A **commit** records that snapshot with a message. A **remote** is another copy of the repository, and a **push** sends commits to it.

Suppose you edit `analysis.py`, `README.md` and `scratch.txt`. Stage the first two and your next commit records their staged changes. If you edit `analysis.py` again before committing, stage that file again to include the latest edit.

These commands are for your own terminal. The chapter runner does not execute them. Use `git init` once if the folder needs a repository. Before pushing, connect a remote repository you have permission to write to with `git remote add origin URL`. If Git asks you to set a default destination for the current branch, use `git push -u origin HEAD` on the first push.

```bash
git init                         # make this folder a repository (once)
git status                       # what changed since the last save
git add analysis.py README.md    # choose what goes into the next save
git commit -m "Find both peaks in Gauss3"   # save, with a message that says why
git log --oneline                # the history
git push                         # send to GitHub (after: git remote add origin <url>)
```

Read `git status` to see what is staged. After the commit, check its message in `git log --oneline`. Make small commits with messages that say why the change matters. Give the README enough information for a colleague to run the script.

Add a `.gitignore` to list local paths Git should leave untracked. Keep passwords, API keys (credentials for services), `.env` files (often used to store credentials) and large raw data out of commits. Deleting a secret from the working folder leaves any earlier committed copy in the history.

**Quick check.** When can a collaborator with access to the remote see your new commit there?

::: details Answer
After the push succeeds.
:::

### Before you practise

Read row labels, array positions and channel values separately. Follow shared storage before editing. Choose the axis that holds the values you mean to summarize. Use curvature for candidates and a joint fit for centre estimates. Save the analysis and run instructions in Git.

| If you see this | Use this |
|---|---|
| An edit must leave the source alone | Copy the selection. |
| One operation for every pair of channels and centres | Broadcast a column against a row. |
| One summary per group | Group on a key and aggregate. |
| A hidden peak on a shoulder | Inspect curvature and compare with a joint fit. |
| A script someone else needs to run | Commit the script and README. |

Smoothing blends neighbouring channels. An asymmetric shoulder can move the maximum. Compare the positions across plausible smoothing windows before reporting candidates. That spread measures sensitivity to your settings. A measurement uncertainty needs a noise model and repeated fits, which you will study in [least squares](03-least-squares-nist.html).

## Exercises

Complete each function in its stub. The check uses assertions, conditions that raise an error if they are false. Read the supplied inputs and expected behaviour before opening the solution. Some checks use simulated inputs from a random number generator. Its seed is a starting value that lets the check reproduce the same sequence. A solution shows one implementation you can compare with yours.

### Mean versus standard error

How much would the mean move if you collected another independent sample under the same conditions? The **standard error** (SE) measures how an estimate varies across repeated samples. When the observations are independent draws from the same population with finite variance, estimate the SE of the mean as $s/\sqrt{n}$, where $s$ is the sample SD and $n$ is the number of readings. For 1, 2 and 3, $s=\sqrt{(1+0+1)/(3-1)}=1$ and the estimated SE is $1/\sqrt{3}$.

**1.1** Return the estimated SE of the mean from a list or NumPy array with at least two readings. The check compares a hand-sized example, a constant sample and a larger generated sample.

::: details Hint
Convert the input with `np.asarray`. NumPy's `std(ddof=1)` divides by $n-1$ before taking the square root. `ddof` sets how much NumPy subtracts from the sample size in that denominator. `np.sqrt` takes a square root.
:::

```python exercise=1.1
def standard_error(values):
    """Standard error of the mean: sample standard deviation (ddof=1) divided by sqrt(n)."""
    raise NotImplementedError
```

```python check=1.1
assert abs(standard_error([1.0, 2.0, 3.0, 4.0]) - 0.6454972243679028) < 1e-9, "sd(ddof=1) = 1.291, n = 4"
assert abs(standard_error(np.array([5.0, 5.0, 5.0]))) < 1e-12, "no spread, no error"
r = np.random.default_rng(0).normal(0, 2, 10_000)
assert abs(standard_error(r) - 0.02) < 0.002, "sigma / sqrt(n) = 0.02"
print("1.1 correct")
```

```python solution=1.1
def standard_error(values):
    v = np.asarray(values, float)
    return v.std(ddof=1) / np.sqrt(len(v))
```

Compare the zero result for the constant input with the positive result for varying readings.

### Grouped summaries by hand

**1.2** Return a dictionary of means from paired keys and values, using Python dictionaries. For keys `["a", "b", "a"]` and values `[2, 7, 4]`, group `"a"` receives 2 and 4. Group `"b"` receives 7. The check also covers empty inputs and compares with pandas.

::: details Hint
Use `zip(keys, values)` to go through the two inputs together as pairs. Keep a total and a count per key. `d.get(k, 0)` returns zero when key `k` is absent.
:::

```python exercise=1.2
def group_mean(keys, values):
    """Mean of values per key, by hand with a dict (no pandas). Return a dict key -> mean."""
    raise NotImplementedError
```

```python check=1.2
out = group_mean(["a", "b", "a", "c", "b", "a"], [1, 10, 3, 7, 20, 5])
assert out == {"a": 3.0, "b": 15.0, "c": 7.0}, "got %s" % out
assert group_mean([], []) == {}, "empty input gives an empty dict"
ks = list(np.random.default_rng(1).integers(0, 4, 200)); vs = list(np.random.default_rng(2).normal(size=200))
ref = pd.Series(vs).groupby(ks).mean()
got = group_mean(ks, vs)
assert all(abs(got[k] - ref[k]) < 1e-9 for k in ref.index), "must agree with pandas groupby"
print("1.2 correct")
```

```python solution=1.2
def group_mean(keys, values):
    total, count = {}, {}
    for k, v in zip(keys, values):
        total[k] = total.get(k, 0.0) + v
        count[k] = count.get(k, 0) + 1
    return {k: total[k] / count[k] for k in total}
```

Follow how the solution keeps counts and totals separate until it computes each mean.

### Check whether two readings add to a target

**1.3** Return a pair of positions `(i, j)` with `i < j` whose values sum to the target, or `None` when there is no such pair. Search in one pass using a dictionary. For `[4, 2, 8]` and a target of 10, the 8 needs an earlier 2. Return `(1, 2)`. The check includes equal values at different positions.

::: details Hint
`enumerate(nums)` supplies a position and value on each iteration. For a value `v`, look for `target - v` among previously visited values before recording `v`. The order prevents a reading from being paired with itself.
:::

```python exercise=1.3
def two_sum(nums, target):
    """Return a pair of indices (i, j), i < j, with nums[i] + nums[j] == target, or None. Use a dict: one pass."""
    raise NotImplementedError
```

```python check=1.3
i, j = two_sum([2, 7, 11, 15], 9)
assert (i, j) == (0, 1), "2 + 7 = 9 at positions 0 and 1"
assert two_sum([1, 2, 3], 100) is None, "no pair: None"
nums = list(np.random.default_rng(3).integers(0, 10**6, 20_000)); nums[17_000] = 10**6 + 5; nums[3] = 7
i, j = two_sum(nums, 10**6 + 12)
assert i < j and nums[i] + nums[j] == 10**6 + 12, "the pair must add up and i < j"
i, j = two_sum([3, 3], 6)
assert (i, j) == (0, 1), "the same value twice, at different positions, is allowed"
print("1.3 correct")
```

```python solution=1.3
def two_sum(nums, target):
    seen = {}
    for j, v in enumerate(nums):
        if target - v in seen:
            return seen[target - v], j
        seen[v] = j
    return None
```

Check the lookup order for the duplicate case. The first copy must already be in the dictionary when the second arrives.

### Average each full window

**1.4** Return one moving average per full window, in input order. Assume the window length is between one and the input length. An explicit loop over full slices works. The check covers an example by hand, agreement with pandas and a window of one.

::: details Going deeper
A cumulative sum records the total of all readings before each position. For 2, 5, 4 and 1, start at zero to get totals 0, 2, 7, 11 and 12. If $P_k$ is the total before position $k$, subtract $P_i$ from $P_{i+w}$ to get the sum for the window starting at $i$ with length $w$. For the window containing 5 and 4, this gives $(11-2)/2=4.5$ after dividing by the length. `np.insert` can add the initial zero before `np.cumsum` computes the running totals.
:::

```python exercise=1.4
def moving_average(y, window):
    """Mean of each run of `window` consecutive values ('valid' mode): output length len(y) - window + 1."""
    raise NotImplementedError
```

```python check=1.4
out = np.asarray(moving_average([1, 2, 3, 4, 5], 3))
assert out.shape == (3,) and np.allclose(out, [2, 3, 4]), "got %s" % out
v = np.random.default_rng(5).normal(size=500)
assert np.allclose(moving_average(v, 9), pd.Series(v).rolling(9).mean().dropna().values), "must match pandas rolling"
assert np.allclose(moving_average(v, 1), v), "window 1 changes nothing"
print("1.4 correct")
```

```python solution=1.4
def moving_average(y, window):
    y = np.asarray(y, float)
    c = np.cumsum(np.insert(y, 0, 0.0))
    return (c[window:] - c[:-window]) / window
```

Check that the first and last full windows are both counted. A window of one gives back the original values.

### Parse numbers copied from a spreadsheet

To **parse** text is to interpret it according to a format. For `[" 3,5 ", "12 V", "n/a"]` the task yields `[3.5, 12.0, nan]`. `nan` means “not a number” and represents a missing result here. It preserves the position of the unusable input.

**1.5** Return one number or `nan` per item. Accept a decimal comma, a leading sign and scientific notation such as `1e3`. Remove trailing unit text for the supplied examples and keep the numerical magnitude, so `4%` yields `4.0`. The check compares both the values and the positions of the missing results.

::: details Going deeper
A **regular expression** describes a text pattern. In the solution, `re.match` starts at the beginning of the input and allows leading whitespace. `[-+]?` means an optional sign, `\d+` means one or more digits and `(?:...)` groups a piece of the pattern. The optional pieces allow a decimal part and an exponent. `group(1)` extracts the matched number, and `replace(",", ".")` prepares a decimal comma for `float`.
:::

```python exercise=1.5
def parse_numbers(items):
    """Turn dirty strings into floats: strip spaces, accept a decimal comma ('3,5'), drop a trailing unit
    letters/symbols (e.g. '12.5 V', '4%'), and return nan for anything else ('n/a', '')."""
    raise NotImplementedError
```

```python check=1.5
out = parse_numbers(["3.5", " 4,25 ", "12.5 V", "4%", "n/a", "", "-0.5", "1e3"])
want = [3.5, 4.25, 12.5, 4.0, np.nan, np.nan, -0.5, 1000.0]
out = np.asarray(out, float)
assert out.shape == (8,), "one output per input"
assert np.allclose(out, want, equal_nan=True), "got %s, wanted %s" % (out, want)
assert isinstance(parse_numbers(["1"]), (list, np.ndarray)), "return a list or an array"
print("1.5 correct")
```

```python solution=1.5
import re
def parse_numbers(items):
    out = []
    for s in items:
        m = re.match(r"\s*([-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)", str(s))
        out.append(float(m.group(1).replace(",", ".")) if m else float("nan"))
    return out
```

Check that every input uses exactly one output slot, including the strings that produce a missing result.

## What a company would ask

**"Can you take over this notebook and tell me why the numbers changed?"**

Check for a function with a mutable default, an edit through a view or a column added to a shared table. Rerun from a clean **kernel**, the process that holds the notebook variables. Deliver a list of shared objects and a **diff**, a record of which outputs changed between runs.

**"Convert our Excel macro into something repeatable."**

An Excel macro is a recorded or programmed sequence of spreadsheet operations. Deliver a script that reads the file, cleans it in named steps, checks row counts and value ranges, and writes the result. Document any ambiguous rules from the macro and include run instructions in the repository's README.

**"Find the peaks in these instrument traces, every night."**

Deliver a function that reads each trace and returns a table of positions. Document the smoothing window and how overlapping peaks can shift the detected positions. Give uncertainty from a validated estimate or use the joint fit in [Chapter 3](03-least-squares-nist.html) to estimate the component centres.

## Interview

**What does `b = a[2:5]; b[0] = 99` do to `a` in NumPy, and how is that different from Julia?**

::: details Answer
In NumPy, `b` is a view, so `a[2]` becomes 99. A Julia slice `a[3:5]` selects the same three elements using Julia's one-based positions and makes a copy. Use `@view` in Julia for sharing and `.copy()` in NumPy for independent storage. Reading a NumPy selection with a list of positions or a mask makes a copy.
:::

**Why is `def f(x, acc=[])` dangerous?**

::: details Answer
The default list is created once, when the function is defined, and shared by every call that omits the argument. In the chapter, three calls returned the same growing list. Use `None` as the default and create the list inside.
:::

**When should you vectorise, and when is a loop fine?**

::: details Answer
Use an array operation when it expresses the computation clearly. The recorded array timing beat the Python loop by more than a factor of 20 for the repeated scan. A loop can be clearer for small arrays or when each step depends on the preceding one. Measure the computation on inputs of the size you expect to receive.
:::

## Take it further

Write a function `find_peaks_by_curvature(x, y, window)` that returns peak positions and test it on a simulated two-peak signal with known positions. Repeat with independently generated noise at each separation. How does the average position error change with the separation divided by the peak width? When do the two peaks merge into one curvature minimum?

### References

- Wes McKinney, *Python for Data Analysis*, O'Reilly, 3rd edition.
- Scott Chacon and Ben Straub, *Pro Git*, Apress, free at git-scm.com/book.
- The NumPy documentation page "Broadcasting", numpy.org/doc.
