# Learning edition

The original build changed four benchmark timings in 09 and test timings or formatting in 13 and 18. Compare against the original before release. Each section below contains its part of the shared glossary. Use the earliest introduction for repeated terms.

## Phase 1 · Chapters 01–05

| File | Exact excerpt and learning obstacle | Scope | Status |
|---|---|---|---|
| chapters/01-python-for-julia-users.md | “The rest of the language in one block” combines function options, containers, formatting and exceptions before the reader can check any one skill. | full | Edited · checks passed |
| chapters/02-probability-by-simulation.md | “the p-values must be uniform” precedes the discrete exception. The first KS output also precedes the definition of a p-value. | full | Edited · checks passed |
| chapters/03-least-squares-nist.md | “A new reading will fall within 0.236 of it.” This promises certainty and obscures the repeated-sampling meaning of a prediction interval. | full | Edited · checks passed |
| chapters/04-goodness-of-fit-1.md | “The null is right” compresses moments, false alarms and power into one verdict. The reader needs to build the reference distribution and see what each check can establish. | full | Edited · checks passed |
| chapters/05-goodness-of-fit-2.md | “A $D$ of 0.006 will not change a decision” assumes a tolerance before asking which tail matters or what an error costs. | full | Edited · checks passed |

### Shared teaching pattern

Keep fixed sections, first imports, execution order, seeds, data, results and all exercise/check/solution code intact. Use subheadings inside existing sections. For each new idea ask a decision question, give the intuition, work through three to six values by hand, then name the symbols. Introduce each short block with its purpose and follow it with one output to inspect. Apply it to the data, state the limit and ask a prediction question with a folded answer. Link earlier definitions on reuse. Use tables for comparisons and at most two results per paragraph. End the body with up to six lines of recap and an “If you see this, use this” table. Fold specialist material under `::: details Going deeper`. The numbered sequences below pair each concept with its likely error in parentheses.

### 04 · Curves and counts — style reference

**Prerequisites.** Array axes and grouped tables (01), simulated tails and likelihood (02), fitted residuals, RSS and uncertainty (03).

**By the end you can** check a test's false alarm rate and power, diagnose a missing peak, choose a noise estimate for a curve test, calibrate a sparse histogram test and assess whether rental intervals need more variance.

**Body, in teaching order**

1. Would you sign off on a sensor curve? Choose a discrepancy (choosing after seeing the result), repeat the entire fit under the null (holding the fitted curve fixed), then count the upper tail (reading it as model probability). Use the six offsets in 4.1. Dividing by 0.5 gives pulls of magnitude 1, 1, 2, 2, 0, 4. Squaring and adding gives 26. Fitting two independent parameters leaves 6 − 2 = 4 directions. Explain the reference assumptions before calling `sf`. Separate the straight-line simulation's mean and variance check from its rejection rate. Compare power at a fixed bend across sample sizes (taking non-rejection as confirmation).
2. Inspect Gauss3 pulls in channel order (missing waves in an overlay). Mark ++ / −− / + as three runs (counting sign changes alone). Explain both tails and what a shuffle holds fixed (treating shuffled fitted residuals as proof of independent errors). Compare runs with squared pulls (losing order). Trace the certified scale to the full fit before reading either p-value (assuming external calibration). Contrast absolute fit with improvement from adding a peak (assuming a textbook F reference when peak location and width disappear under the null). Keep the reported comparison and label its nominal tail.
3. Refit simulated Misra1a curves (using n instead of n − p). Read the reduced statistic against its central quantile band (using a universal tolerance). Compare actual with quoted noise, then change neighbour correlation (blaming the mean curve alone). Substitute RSS/(n − p) for the variance to show cancellation (rescaling to pass). Split replicate scatter within levels from systematic departures between levels (counting repeats as distinct settings). Explain both F denominators and assumptions.
4. For fixed totals, compute one Pearson contribution and identify the last constrained bin (subtracting one twice). Distinguish expected from observed counts (merging on observed noise). Exercise 4.4 merges only the trailing bins. Compare fitting raw values with fitting grouped counts (subtracting fitted parameters mechanically). For independent Poisson bins fit the dimuon rate, score Pearson and deviance including empty bins, simulate, refit and score again (reusing the original expectations). Tabulate observed tails separately from simulated rejection rates. Treat five expected as a heuristic.
5. Compare bike hours within progressively narrower groups (mixing rates). Compute variance divided by mean before scaling to D (assuming an exact chi-square law). Discuss dependence and residual variation (inferring a cause from dispersion). End with a choice among external errors, replicate F, fixed-total Pearson, Poisson refitting and grouped dispersion. Ask what evidence a vendor must provide if reduced chi-square equals one.

**Fold.** Residual projection algebra, runs variance derivation, AR(1) generation, batched Poisson solver and variance-curve fitting. Keep the assumptions, calibration limits and exercise formulas visible.

### 01 · Python for Julia and Mathematica users

**Prerequisites.** Julia or Mathematica arrays, functions and plotting. Assume no Python syntax.

**By the end you can** load and inspect a table, predict which edits propagate, translate array operations, locate two candidate peaks and save reproducible work.

**Body.** 1. Explain imports, aliases and the first row (confusing channel with position). Trace a half-open slice (including the stop), then a view and a copy (assuming isolation). 2. Contrast list repetition and array multiplication (expecting arithmetic on lists). Trace assignment and repeated default arguments (expecting a fresh list). 3. Draw the distance grid before broadcasting (reducing the wrong axis). Compare loop and array results before timing (assuming a fixed speedup). Split functions, dictionaries, comprehensions, formatting and traceback reading (looking at the first stack frame). 4. Select by label and position (mixing them), group and aggregate (forgetting the group key). Average consecutive triples from 1 through 5 (misaligning the shortened output), then read curvature beside certified fitted centres (identifying a shoulder by maximum alone). 5. Explain staging, committing and remote setup (assuming a local save publishes). Prepare exercises with SD versus SE, dictionary lookup, paired iteration and missing values. Ask which edit changes the loaded spectrum.

**Fold.** Memory order, timing mechanics, cumulative sums and regular-expression syntax. Keep the translation table and secret-handling warning visible.

### 02 · Probability by simulation

**Prerequisites.** Chapter 01 masks, axes, loops, grouped counts and standard error.

**By the end you can** simulate a sampling distribution, estimate the fraud share among alerts, calibrate a tail test, estimate a censored rate and check interval coverage.

**Body.** 1. Identify draws versus experiments (averaging the wrong axis). Compare running means and standardized means (assuming raw observations become normal). Use Cauchy tails to expose missing moment assumptions. 2. Connect trials, counts, gaps and normal approximations (swapping rate and scale or ignoring integer cutoffs). Build the fraud table from expected hits and false alarms (reversing the conditioning). 3. Count three of [1,2,2,3] at or below 2 (dropping ties). Move from CDF to PIT and inverse sampling (assuming continuity for counts). Define KS, null and p-value before output. Contrast inclusive simulated tails with strict survival probabilities (off by one), then continuous and stepped null p-values (requiring every histogram to be flat). 4. Compare likelihood across rates (treating density as point probability). Count two events over 1 + 2 + 3 + 3 units of exposure (dropping survivors). Compare Wald and likelihood intervals by coverage (assigning probability to a fixed parameter). Resample the mass-window median (mistaking precision for peak accuracy). Ask what a survivor contributes.

**Fold.** Total variation arithmetic, DKW proof intuition, root finding and repeated simulation machinery. Explain visibly that the current DKW calculation checks right endpoints only, so its printed fraction cannot establish simultaneous coverage. Flag the finite-sample “unbiased” wording in check 2.3.

### 03 · Least squares with certified answers

**Prerequisites.** Chapters 01–02, matrix algebra and derivatives.

**By the end you can** choose a stable linear solver, audit nonlinear fits from two starts, diagnose misleading convergence and report uncertainty for a mean or a new reading.

**Body.** 1. Subtract a constant fit of 2 from [1,2,3] and sum squared residuals (confusing errors with residuals). Form design columns (assuming linear means straight). Compare QR with normal equations against a reference (trusting an inverse on poorly scaled columns). 2. Connect Gaussian likelihood to RSS (assuming arbitrary errors). Compare variance denominators (forgetting fitted directions). 3. Trace one Jacobian update (using the step as the answer). Compare starts, worst relative digits, RSS and tolerances across NIST problems (equating stable RSS with stable coefficients). 4. Read covariance and correlation (discarding cross terms). Propagate through the gradient and add new-reading variance only for prediction (confusing pointwise and simultaneous coverage). Check simulated coverage beside real sign runs (assuming the simulation validates the real curve). 5. Diagnose plateau warnings and swapped peak labels (treating every different parameter vector as a worse fit). Ask which interval a customer needs for one reading.

**Fold.** Rational elimination, optimizer options, batched gradient products and sign enumeration. Explain why column scaling changes numerical sensitivity without adding information.

### 05 · Whole distributions

**Prerequisites.** Chapters 02–04, especially PIT, likelihood, power and refitting.

**By the end you can** locate distribution errors visually, choose and calibrate a test, judge effect size beside model rank, compare two samples and control false discoveries.

**Body.** 1. Trace one sorted sample through ECDF, QQ, PP and PIT (mixing value and probability axes). Compare both jump edges for KS (checking only right edges), integrated gaps for CvM and tail weighting for AD (assuming one test always wins). 2. Compare fixed and fitted normal nulls (using fixed critical values after fitting). Repeat estimation with Lilliefors and the exponential bootstrap (skipping refits). Interpret MAGIC subsamples and simulation floors (claiming exact tiny probabilities). 3. Report D and the relevant tail cost (equating significance with impact). Compare nested likelihoods (using Wilks at a boundary), then AIC/BIC (assuming the winner fits). 4. Shuffle class labels (ignoring exchangeability). Sort the four p-values in 5.4, trace the last BH crossing and restore order (stopping at the first miss). Compare Bonferroni and BH (confusing any false claim with the average false share). Ask which guarantee a sensor investigation needs.

**Fold.** AD log stabilization, gamma iteration and reverse cumulative minima. Keep boundary conditions, BH dependence assumptions and finite simulation resolution visible. Flag the comparison plot using n = 40 for the fixed curve after computing fitted D at n = 50.

## Shared glossary · first teaching chapter

| First | Terms | Working definitions |
|---|---|---|
| 01 | Module, import, alias | A module groups code. An import makes it available. An alias gives it a local name. |
| 01 | List, array, shape, axis | A list is an ordered mutable collection. A NumPy array stores indexed values of a common data type. Shape lists dimension lengths. An axis identifies one dimension. |
| 01 | Slice, mask, view, copy | A slice selects a range excluding its stop. A mask selects true positions. A view shares storage. A copy owns separate storage. |
| 01 | Mutation, default argument, None | Mutation changes an existing object. A default supplies an omitted argument and is evaluated at definition. None represents absence. |
| 01 | Broadcasting, vectorization | Broadcasting aligns compatible dimensions. Vectorization expresses repeated operations as array operations. |
| 01 | Dictionary, comprehension, traceback | A dictionary maps keys to values. A comprehension builds a collection by iteration. A traceback lists calls leading to an error. |
| 01 | DataFrame, Series, index, aggregation | A labelled table, a labelled one-dimensional column, row labels and a summary computed over rows, respectively. |
| 01 | Mean, median, quantile | The mean is the sum divided by count. A quantile marks a chosen cumulative fraction. The median is the halfway quantile. |
| 01 | Sample variance, standard deviation (SD), standard error (SE) | Sample variance sums squared deviations from the mean and divides by n − 1. SD is its square root. SE measures how an estimate varies across repeated samples. |
| 01 | Moving average, Savitzky–Golay filter, bias | A moving average takes successive window means. The filter fits local polynomials. Bias is the expected estimate minus its target. |
| 01 | Repository, staging, commit, push | A repository stores project history. Staging selects changes. A commit records a snapshot. A push sends commits to a remote repository. |
| 02 | Random variable, distribution, expectation, independence | A numerical outcome, its probability law, its probability-weighted mean and the property that learning one outcome leaves the others' probabilities unchanged. |
| 02 | Seed, Monte Carlo, sampling distribution | A seed initializes a reproducible random stream. Monte Carlo estimates by repeated random draws. A sampling distribution describes a statistic across repeated samples. |
| 02 | Binomial, Poisson, exponential | Counts of successes in independent equal-probability trials, counts of independent arrivals over fixed exposure at constant rate, and waiting times between those arrivals. |
| 02 | Normal, standard score, Cauchy, IQR, skewness | A normal law is a symmetric Gaussian. A standard score measures distance from the mean in SD units. Cauchy tails preclude a mean. IQR spans the middle half. Skewness is the standardized third central moment. |
| 02 | Law of large numbers, central limit theorem | For independent identically distributed draws with finite absolute mean, averages settle toward the mean. With finite positive variance, standardized averages approach a standard normal law. |
| 02 | Base rate, sensitivity, false alarm rate, Bayes' theorem | The underlying positive fraction, alert probability among positives and alert probability among negatives. Bayes combines these to obtain the positive fraction among alerts. |
| 02 | PMF, density, CDF, survival function | Point probability for discrete values, probability per unit for continuous values, probability at or below a cutoff and probability strictly above it. |
| 02 | ECDF, PIT, DKW band, KS distance | ECDF counts the sample fraction at or below a cutoff. PIT applies a model CDF to observations. DKW bounds simultaneous ECDF error. KS is the largest absolute cumulative gap. |
| 02 | Null hypothesis, discrepancy, null distribution, p-value | The model under test, a score for disagreement, the score's distribution under that model and the chance under it of a score at least as extreme as observed. |
| 02 | Significance level, power, conservative test | Target false rejection rate, rejection probability under a specified alternative and a test whose actual false rejection rate stays below target. |
| 02 | Likelihood, MLE, consistency | Likelihood evaluates observed data probability or density across parameter values. An MLE maximizes it. A consistent estimate approaches its target as samples grow. |
| 02 | Right censoring, exposure, hazard | An event is known to occur later than follow-up. Exposure counts observed time at risk. Hazard is the instantaneous event rate among survivors. |
| 02 | Confidence interval, coverage, Wald interval, likelihood-ratio interval | A range from a repeated-sampling procedure and its chance of containing the target. Wald uses SE multiples. Likelihood ratios limit the drop from maximum log-likelihood. |
| 02 | Chi-square distribution, degrees of freedom | A sum of independent squared standard normals. Its degrees of freedom count independent contributions. |
| 02 | Percentile bootstrap, permutation test, QQ plot | Resample observations with replacement and use statistic quantiles as endpoints. A permutation test rearranges exchangeable labels. QQ pairs corresponding quantiles. |
| 02 | A/B test, lift, tenure | A randomized comparison of two versions, the improvement over a baseline and time as a customer. State whether lift is absolute or relative. |
| 03 | Residual, RSS, least squares, design matrix | Observed minus fitted value, sum of squared residuals, minimizing that sum and the matrix of predictor columns multiplying coefficients. |
| 03 | Condition number, QR, SVD | A measure of sensitivity to perturbations. QR factors a matrix into orthogonal and triangular parts. SVD separates orthogonal directions and their scales. |
| 03 | Jacobian, Gauss–Newton, damping, tolerance | Matrix of model derivatives, iterative local least-squares updates, limiting those updates and a numerical stopping threshold. |
| 03 | Covariance, correlation, delta method | Joint variation, covariance divided by both SDs and propagation of uncertainty through a local linear approximation. |
| 03 | Student t, pointwise confidence band, prediction band, run | A heavier-tailed reference for standardized estimates with estimated noise. The bands target a mean and one future observation at each fixed input. A run is a consecutive stretch of one sign. |
| 04 | Test size, calibration, critical value | Actual null rejection probability for the model considered, agreement of operating rates with their targets and a cutoff for rejection. |
| 04 | Pull, chi-square statistic, reduced chi-square | Residual divided by quoted noise SD, sum of squared pulls and that sum divided by residual degrees of freedom. |
| 04 | Nested models, F statistic, pure error, lack of fit | Restrictions recover the smaller model. F compares sums of squares per degree of freedom. Pure error is within-setting scatter. Lack of fit is residual variation beyond it. |
| 04 | Multinomial, Pearson statistic, deviance | Allocation of a fixed total among categories, sum of squared count gaps divided by expected counts and twice the log-likelihood gain from fitting every bin freely. |
| 04 | Parametric bootstrap, refit | Generate new samples from the fitted probability model. Re-estimate its parameters separately on each sample using the original procedure. |
| 04 | Overdispersion, negative binomial, quasi-Poisson | Conditional variance exceeds the model's. The negative binomial here adds variance proportional to mean squared. Quasi-Poisson scales the mean by a dispersion factor to model variance. |
| 05 | Feature, excess kurtosis, PP plot | A measured or derived variable, standardized fourth central moment minus three and a comparison of model probabilities with sample rank fractions. |
| 05 | CvM, AD, Lilliefors | Cramér–von Mises integrates squared CDF gaps. Anderson–Darling upweights tail gaps. Lilliefors calibrates KS with parameters re-estimated. |
| 05 | Effect size, Wilks' theorem, boundary | Magnitude of a departure. Wilks gives a large-sample chi-square reference for regular nested likelihood comparisons. A boundary is an edge of allowed parameter values. |
| 05 | AIC, BIC | Akaike and Bayesian information criteria rank fits to the same observations by penalizing negative twice maximized log-likelihood by two or log sample size per parameter, respectively. Lower ranks first. |
| 05 | Exchangeability, family-wise error rate, false discovery rate | Relabelling preserves the joint law. Family-wise error is the probability of any false rejection. FDR averages the false fraction among rejections, counting zero when none occur. |
| 05 | Bonferroni, Benjamini–Hochberg (BH) | Bonferroni divides the family threshold by test count. BH uses increasing rank thresholds to control FDR under independence or suitable positive dependence. |

# Phase 1 · Chapters 06–13 and 90

| Filename | Short exact quote and issue | Scope | Status |
|---|---|---|---|
| 06-cern-find-a-particle.md | “The block below defines everything once.” Nine helpers bury the contribution of one bin. | full | Edited · checks passed |
| 07-magic-signal-background.md | “Its gradient is” appears after the entire training loop. | full | Edited · checks passed |
| 08-sql-1-chinook.md | “The invoice header says one total, the invoice lines say another” implies disagreement before the join introduces it. | partial | Edited · checks passed |
| 09-sql-2-messy-retail.md | “First, flag every line with a window function” assumes syntax taught later. | full | Edited · checks passed |
| 10-experiments.md | “because the e-mail works for everyone” infers individual benefit from subgroup averages. | full | Edited · checks passed |
| 11-credit-risk.md | “The file has PD only.” The file records outcomes. The model estimates probabilities. | full | Edited · checks passed |
| 12-forecasting-load.md | “A lag of 24 hours is fine” conflicts with midnight on D−1 for later hours of D. | full | Edited · checks passed |
| 13-ship-it.md | “The app below is the real file” leads into an entire module before tracing one interaction. | partial | Edited · checks passed |
| 90-sql-gym.md | “If you need more than five minutes” offers a time limit without diagnosing the failed skill. | partial | Edited · checks passed |

## Teaching plans

Each path gives the dependency order with the typical error in parentheses. Start with a decision and hand trace, explain symbols, then split code by idea with an output cue after each step. Link prior concepts in one sentence. Keep limits visible, tabulate result clusters and fold quick-check answers separately from **Going deeper**. Before practice add a recap of up to six lines and a task-to-method table. Preserve fixed sections, execution order, seeds and assessed code.

### 06 · CERN

**Prerequisites** — 01 arrays, 02 Poisson sampling, 03 fit curvature, 04 count diagnostics, 05 likelihood ratios.

**You will be able to** check masses, fit a peak, diagnose shape and scale errors, and report scan-adjusted significance.

**Path** — Mass subtraction (trusting rounded inputs) → density (comparing unequal bins by count) → integrated signal plus background (using height as yield) → Poisson fit (dropping empty bins) → pulls and simulations (skipping refits) → mass stability (claiming the offset proves its cause) → scan (treating the winner as prespecified) → injection (claiming discovery).

**Body** — Use the first bin of 6.2 to show zero observed and one expected contributes two to deviance. Separate helpers by job. Compare J/psi shapes in a table, then ask whether the improved Z fit suffices. Keep Upsilon, the zero boundary, simulation uncertainty and known-background assumption of 6.5 visible. Ask which statistic to save per search.

**Fold** — Hessian, Voigt integration, ordered masses and Jacobian, vectorised Fisher scoring and optimiser cross-check.

### 07 · MAGIC

**Prerequisites** — 01 array shapes, 02 conditional probability, 04–05 reference distributions.

**You will be able to** implement logistic training, compare classifiers, set cuts for acceptance or cost, detect leakage, and assess calibration.

**Path** — Split (duplicate twins across sets) → scaling (learning from validation) → sigmoid and loss (using a raw score as probability) → gradient update (omitting intercept) → tree ensembles (declaring a winner from fold spread) → ROC cut (confusing recall and precision) → prior and cost (transferring the file mix to the sky) → permutation importance (assuming causation) → reliability (equating ranking with calibration).

**Body** — Trace a zero score through one update before the loop. Explain matrix dimensions, fit, transform and positive-class slicing separately. Equate the two expected mistakes to derive the cost cut. State the stable class-conditional distributions required for prior adjustment. Keep selection inside folds, duplicate overlap, correlated features and test intervals visible. Ask whether identical rankings imply identical costs.

**Fold** — Optimiser tolerance, Wilson calculation, grouped-test simulation and recalibration options. Mark the chi-square reference approximate.

### 08 · Chinook

**Prerequisites** — 01 DataFrames and dictionaries. Assume no SQL.

**You will be able to** specify grain, filter groups, reconcile joined revenue, and find missing sales safely.

**Path** — Table and key (confusing invoices with lines) → SELECT and sorting (assuming LIMIT picks the largest) → grouping (using WHERE on totals) → join (summing repeated headers) → NULL and anti-join (using NOT IN with missing values) → CASE and dates (losing boundary values) → CTE (averaging invoices instead of customer totals).

**Body** — Keep the owner’s questions. Explain SQLite storage, DuckDB execution and dictionary expansion. Trace one multi-line invoice, predict repeated totals and reconcile three paths. Distinguish billing and customer country. Introduce scalar subqueries at first use. Ask whether one unsold track makes its album unsold.

**Fold** — Loader and comparison internals, dialect differences including alias support, pandas missing-key behaviour after a visible warning.

### 09 · Retail

**Prerequisites** — 08 grain, CASE, NULL, joins and CTEs.

**You will be able to** reconcile cleaning, compute changes and ranks, compare eligible cohorts, build RFM segments, and read a query plan.

**Path** — Scope (calling a partial month a fall) → duplicate numbering (assuming identical lines prove error) → waterfall (adding overlapping flags) → monthly windows (lagging lines) → ranks (ignoring ties) → retention (equating absent follow-up with zero returns) → RFM (rewarding longer inactivity) → EXPLAIN (reading estimates as measurements).

**Body** — Trace a negative cancellation through two flags and one reason. Teach PARTITION BY before the flag query. Reconcile counts and signed amounts by reason, state tolerance limits and show duplicate sensitivity. Keep anonymous sales out of customer denominators. Trace one customer-month through the pivot. Similar pooled rates cannot establish continuous loyalty. Ask which cohorts can contribute at a given age.

**Fold** — Regex dialects, ranking variants, timing harness and scan optimisation.

### 10 · E-mail experiments

**Prerequisites** — 02 bootstrap, 04 size and power, 05 permutation and multiplicity, 07 odds.

**You will be able to** audit assignment, estimate incremental outcomes, plan sample size and stopping, assess subgroup claims, and write a conditional profit recommendation.

**Path** — Counts and balance (treating a pass as proof) → mean difference (dropping nonbuyers) → uncertainty (trusting sparse resamples) → MDE (confusing lift with points) → repeated looks and families (using one-test cutoffs) → CUPED (using later information) → interaction (comparing separate significance labels) → confounding and parallel trends (assuming adjustment removes all bias) → profit (crediting every sale).

**Body** — Work 60 versus 40 against 50 each from 10.1. Separate null and power simulations. Flag that the balance loop reshuffles separately per covariate, losing joint dependence. Separate six control comparisons from the direct campaign contrast. Show before/after differences side by side. Convert spend and interval endpoints to money under explicit assumptions. Ask what could reverse the decision.

**Fold** — Batch resampling, root solving, model formula syntax, variance algebra and subgroup simulation mechanics.

### 11 · Credit risk

**Prerequisites** — 05 KS, 07 classification and calibration, 10 decision sensitivity.

**You will be able to** audit inputs, assess risk probabilities, compare policies, explain points, and monitor group differences and drift.

**Path** — Population (generalising renewals to applicants) → codes and encoding (using a row’s own label) → AUC and KS (reporting significance as separation) → calibration (reading weighted scores as PD) → profit (calling assumed losses observed) → cutoff (optimising on test) → reasons (explaining boosting with a separate scorecard) → group audit (claiming fairness from excluded sex) → PSI (inferring accuracy from stable scores).

**Body** — Trace a held-out encoding and flag the full-training fallback mean. Explain validation calibration before test comparisons. Trace the four clients in 11.4. Display annual yield versus next-month default, missing dates, estimated exposure and sensitivity beside the policy. Ask what can be monitored before outcomes arrive. Keep project requirements visible.

**Fold** — Feature clipping, tied-score KS caveat in 11.1, grouping sensitivity, point conversion algebra and PSI simulations.

### 12 · Electricity load

**Prerequisites** — 01 indexed data, 02 quantiles and bootstrap, 07 boosting and leakage.

**You will be able to** audit availability, compare chronological forecasts, quantify paired error uncertainty, check coverage, and choose a purchase quantile.

**Path** — Local day and UTC (assuming 24 hours) → issue time and lags (using later observations) → rolling level (assuming a fixed midnight endpoint) → expanding folds (randomising hours) → MASE (using test data for scale) → weather and lockdown (calling noisy observations archived forecasts) → day blocks (ignoring dependence across days) → coverage (trusting nominal bands) → cost (assuming equal penalties).

**Body** — Draw a timeline. For noon on D, lag 24 uses noon on D−1, after the stated issue time. The rolling mean ends at each target minus 24 hours. Label results retrospective. Flag interpolation and observed radiation even in the noisy variant. Compare forecasts on common hours. Use 12.3 to derive 60/(60+20). Ask why the operator shift uses earlier errors only.

**Fold** — Calendar harmonics, weather simulation, coarse PIT, Ljung–Box derivation and conformal extensions. Keep residual dependence visible.

### 13 · Ship it

**Prerequisites** — 01 functions and Git, 12 time zones, metrics and blocks.

**You will be able to** extract importable functions, verify refactoring, design a failure-sensitive test and data contract, report uncertainty, and demonstrate the app.

**Path** — Module (depending on cell state) → contract (accepting unusable history) → parity (comparing mean to median) → planted fault (claiming all leaks ruled out) → day sums (resampling models separately) → cache (assuming reruns refit everything) → handoff (omitting retrieval and dependencies).

**Body** — Trace a cost edit from widget to quantile to plot. Predict which columns move under corruption. State tested horizon, weather exclusion and interpolation risk. Contrast hour weighting with 12’s day averages and note different seeds. Introduce gap detection before 13.4. Distinguish course paths from proposed layout and browser-free checks from deployment. Ask whether the first local day fits the UTC month slice. Flag missing prior-month hours and rounded endpoint quantiles for review.

**Fold** — Introspection, subprocess parsing, complete unchanged app listing and hosting walkthrough.

### 90 · SQL gym

**Prerequisites** — 08 joins and grouping, 09 windows and cohorts. Define dataset fields locally.

**You will be able to** specify outputs, reconcile joins, construct ordered windows, and debug failed checks across five datasets.

**Path** — Setup (omitting CH for Chinook) → Q1–8 grain and order (counting values instead of rows) → Q9–16 reconciliation and conditional aggregates (changing denominators) → Q17–20 ranks, runs and cohorts (merging separate runs or losing nonreturners) → Q21–24 median, sessions, duplicates and growth (counting lines as sessions or resetting January).

**Body** — Add a recap and pattern chooser before Easy. Valid retail lines retain duplicates here and Q23 uses all lines. Teach quoted identifiers, cents before tie-breaking in Q17 and the consecutive-cycle assumption in Q18. Trace exactly 30 days versus a longer gap. Ask whether the first month’s change is zero. Diagnose columns, count, order and values in sequence.

**Fold** — Per-task hints, portability notes and helper mechanics. Preserve all 24 assessed triples.

## Shared glossary

| First chapter | Term | Definition |
|---|---|---|
| 01 | DataFrame | Table with named columns and a row index. |
| 02 | Null distribution | Distribution of a statistic when the null model generates the data. |
| 02 | p-value | Probability under the null of a result at least as extreme by the chosen test rule. |
| 02 | Bootstrap | Repeated resampling of observed units with replacement to estimate sampling variation. |
| 02 | Coverage | Fraction of repetitions in which an interval contains its target. |
| 03 | Standard error | Standard deviation of an estimator across repeated samples. |
| 04 | Degrees of freedom | Independent directions of variation left after constraints and fitting in the reference model. |
| 04 | Size and power | Rejection probability under the null and under a specified alternative, respectively. |
| 04 | Pull | Observed minus fitted value divided by its modelled noise scale. |
| 04 | Poisson deviance | Twice the log-likelihood advantage of fitting each bin separately over the proposed count model. |
| 05 | KS distance | Largest absolute gap between cumulative distribution functions. |
| 05 | Permutation test | Recompute a statistic after rearrangements justified by the null. |
| 05 | Bonferroni | Divide the family error budget among tests to control the chance of any false rejection. |
| 05 | Benjamini–Hochberg | Ranked p-value procedure controlling the expected false share of discoveries under suitable dependence conditions. |
| 06 | Yield and resolution | Expected signal count and spread introduced by measurement, respectively. |
| 06 | Binned Poisson likelihood | Product of Poisson probabilities for independent counts at their model means. |
| 06 | Toy | Simulated dataset analysed like the observation. |
| 06 | Local and global p-values | Null tail probabilities at one fixed position and for the maximum across the search. |
| 06 | Look-elsewhere effect | More search locations give noise more chances to produce a large maximum. |
| 06 | Trials factor | Global p-value divided by local p-value at the observed threshold. |
| 06 | Asimov significance | Approximate median discovery significance calculated from expected counts under the signal model. |
| 07 | Feature and label | Prediction input and outcome to predict. |
| 07 | Training, validation and test sets | Rows used to fit, choose and independently evaluate the final rule, respectively. |
| 07 | Stratified split | Split preserving approximate class shares. |
| 07 | Cross-validation | Rotate held-out folds to evaluate fits made on the other folds. |
| 07 | Leakage | Use of information unavailable at prediction time or reserved for evaluation. |
| 07 | Pipeline | Ordered transformations and model fitted together within each training split. |
| 07 | Logistic regression | Maps a linear score to probability through the sigmoid, one divided by one plus the exponential of the negative score. |
| 07 | Log-loss | Mean negative logarithm of the probability assigned to the observed class. |
| 07 | Gradient descent | Parameter updates opposite the loss gradient, scaled by a learning rate. |
| 07 | Tree, forest and boosting | A tree splits inputs into regions. A forest averages randomised trees. Boosting adds models sequentially to reduce loss. |
| 07 | Recall and false positive rate | Fractions selected among actual positives and actual negatives, respectively. |
| 07 | Precision | Fraction of selected cases that are actual positives. |
| 07 | ROC and AUC | Recall plotted against false positive rate as the cut varies, and area under that curve. |
| 07 | Class prior and odds | Class probability before observing features, and probability divided by its complement. |
| 07 | Discrimination | Ability to rank positives above negatives. |
| 07 | Probability calibration | Agreement between predicted probabilities and event rates among similar predictions. |
| 07 | Reliability curve | Observed event rates plotted against group mean predictions. |
| 07 | Hosmer–Lemeshow statistic | Sum of squared observed–expected event gaps scaled by approximate variance in risk groups. |
| 07 | Brier score | Mean squared difference between probability and binary outcome. |
| 07 | Permutation importance | Performance loss after shuffling one input on held-out rows. |
| 07 | Platt scaling and isotonic regression | Logistic score mapping and fitted nondecreasing mapping used to recalibrate predictions. |
| 08 | Grain and key | What one row represents and the fields used to identify or match it. |
| 08 | Revenue | Sales value summed over the stated transactions and period. |
| 08 | Aggregate | Calculation reducing a group of rows to one value. |
| 08 | Join and fan-out | A join pairs matching rows. Fan-out repeats a row when it has multiple matches. |
| 08 | Reconciliation | Checking independently computed totals for the same scope and investigating differences. |
| 08 | NULL | SQL marker for missing or unknown information. |
| 08 | Anti-join | Left rows with no matching right row. |
| 08 | CTE | Common table expression, a named query result within a statement. |
| 09 | Waterfall | Ordered accounting assigning each row to its first applicable rule. |
| 09 | Window and partition | Calculation retaining each row and the group within which it operates. |
| 09 | LAG | Value from an earlier row in the specified order. |
| 09 | Cohort and retention | Customers grouped by first observed purchase month and their share active at a given later age. |
| 09 | RFM | Days since last purchase, distinct invoice count and total spend at a reference date. |
| 09 | Query plan | Operations the engine chooses to obtain the requested result. |
| 10 | Arm and control | Assigned experimental group and reference group receiving the baseline condition. |
| 10 | Sample ratio mismatch | Arm counts differing from planned proportions beyond a chosen chance threshold. |
| 10 | Conversion | A customer making a purchase during the outcome window. |
| 10 | Percentage points | Difference between rates expressed as percentages. |
| 10 | Minimum detectable effect | Effect size giving target power at a specified sample size and test level. |
| 10 | Peeking | Repeatedly checking accumulating outcomes to decide when to stop. |
| 10 | Holm procedure | Sequential testing of ordered p-values using remaining test counts to control family error. |
| 10 | CUPED | Adjustment subtracting variation predicted by centred pre-treatment information. |
| 10 | Interaction | Treatment effect varying with another variable on a specified scale. |
| 10 | Confounding | Common influence on exposure and outcome distorting their comparison. |
| 10 | Difference in differences | Treated change minus control change, relying on parallel untreated trends for causal interpretation. |
| 10 | Gross margin and break-even | Revenue share left after product costs and the point where incremental profit is zero. |
| 11 | PD | Estimated probability of default over a stated horizon. |
| 11 | Target encoding | Replacing a category with an outcome summary learned from labelled rows. |
| 11 | Out-of-fold prediction | Prediction for a row from a fit excluding its fold. |
| 11 | Utilisation | Billed balance divided by credit limit. |
| 11 | Brier skill | One minus model Brier score divided by reference Brier score. |
| 11 | CCF and EAD | Assumed fraction of unused credit drawn at default and resulting total exposure at default. |
| 11 | LGD and expected loss | Unrecovered share at default and, here, PD times LGD times EAD. |
| 11 | Scorecard and PDO | Additive credit points and the increment doubling repayment odds. |
| 11 | Reason code | Characteristic associated with a points shortfall relative to a reference bin. |
| 11 | Population stability index | Sum of bin-share changes weighted by log share ratios to measure distribution drift. |
| 12 | Load and energy | Power demanded in MW and its integral over time in MWh. |
| 12 | Forecast origin and horizon | When a forecast is issued and time from issue to target. |
| 12 | Expanding-window backtest | Repeated historical evaluation with longer training histories preceding each test period. |
| 12 | Seasonal naive | Forecast repeating the observation one seasonal period earlier. |
| 12 | MAE, MAPE and MASE | Mean absolute error, mean absolute percentage error relative to actuals, and MAE divided by training seasonal-naive MAE. |
| 12 | Block bootstrap | Resampling whole groups to retain dependence within them. |
| 12 | Pinball loss | Absolute miss weighted by quantile level for underprediction and its complement for overprediction. |
| 12 | Critical quantile | Shortage cost divided by combined shortage and surplus unit costs under linear penalties. |
| 12 | Autocorrelation and Ljung–Box | Correlation with lagged values and a joint check for correlations through specified lags. |
| 12 | Probability integral transform | Forecast cumulative probability evaluated at the realised outcome. |
| 13 | Refactoring | Changing code structure while preserving intended behaviour. |
| 13 | Data contract | Explicit checks on input structure, ranges and completeness. |
| 13 | Planted fault | Deliberate mistake used to verify a test can detect it. |
| 13 | Cache | Stored result reused for equivalent inputs. |
| 90 | Gaps and islands | Identifying boundaries and consecutive runs in ordered data. |
| 90 | Sessionisation | Grouping ordered events by a rule for when a new session starts. |

## Phase 1 review of chapters 14–23

| Filename | Short exact quote and issue | Scope | Status |
|---|---|---|---|
| chapters/14-sensors-hydraulic.md | “AUC of a single threshold” confuses score ranking across cutoffs with accuracy at one cutoff. | full | Edited · checks passed |
| chapters/15-reservoir-from-space.md | “The first three combine in quadrature” gives a rule without explaining dependence or what the resulting bar measures. | full | Edited · checks passed |
| chapters/16-solar-and-weather.md | “There is no trend in the series” turns a noisy slope estimate into certainty. | full | Edited · checks passed |
| chapters/17-extreme-rain.md | “whatever the parent distribution” omits conditions for a limiting law and suggests an exact fit. | full | Edited · checks passed |
| chapters/18-production.md | “at least `days` days before” reverses the lower bound in the 18.3 prompt. The code uses the preceding window. | partial | Edited · checks passed |
| chapters/19-returns.md | “would make the excess kurtosis” attributes fourth-moment scaling to a finite-variance limit theorem. | full | Edited · checks passed |
| chapters/20-value-at-risk.md | “monotone, translation invariant, positively homogeneous and subadditive” lists four properties without showing their implications for losses. | full | Edited · checks passed |
| chapters/21-factors.md | “Alpha is what is left” leaves the intercept and daily residual easy to confuse. | full | Edited · checks passed |
| chapters/22-honest-backtest.md | “A significant p-value says the timing is not luck.” The inference depends on the chosen shifts and search family. | full | Edited · checks passed |
| chapters/23-black-scholes.md | “Put $x = \ln S$” conflicts with the strike-scaled payoff and code, which require $x=\ln(S/K)$. | full | Edited · checks passed |

## Teaching plans

Each sequence runs in dependency order. Parentheses identify the mistake to catch. Each fold belongs in `::: details Going deeper`. Keep decision limits visible. Use the existing examples and check inputs for hand calculations. Introduce each Python operation with its purpose, then identify one output to inspect. Preserve execution order, seeds and all exercise code. Link earlier concepts on recall. End each new idea with a prediction question and folded answer. Before exercises, give a recap of at most six lines and a short decision table where useful.

### 14 · Listening to a machine

- **You will** rank sensors, validate on blocks, set a leak alarm, check filter errors and prioritise drift investigations.
- **Prerequisites** include ROC curves, grouped validation, normal scores, multiple tests (05) and serial dependence (12).
- **Sequence** — cycle summaries (lose waveform shape) → AUC (reverse ranking looks useless) → blocked folds (edges can leak) → point limits (single-point probability applied to a maximum) → lower CUSUM (wrong sign or reset) → Kalman update (use the updated state to predict itself) → drift tests (assign a cause from a rejection).
- **Body** — trace four drops from 14.2, compare one-sided waiting times, then do the first update in 14.3. Separate process and sensor variance. Tabulate split scores and flow versus temperature diagnostics. Explain why dependent windows weaken KS and BH guarantees. Ask which alarm catches a persistent small drop.
- **Fold** — sequential likelihood connection, log-variance optimisation and simulation truncation. Describe Ljung–Box calibration as approximate even for raw data.

### 15 · Reservoir extent

- **You will** classify valid pixels, compare thresholds, test a fitted mixture, quantify area sensitivity and identify the missing information for storage.
- **Prerequisites** include array indexing, CDFs, QQ plots and refitted bootstrap tests (04–05).
- **Sequence** — cube axes and scaling (treat missing codes as light) → clear mask (count cloud as land) → NDWI (divide by zero) → automatic cuts (assume the upper component is water) → fit check (assume spaced pixels are independent) → area (use pixel width) → volume (equate surface fraction with capacity).
- **Body** — calculate the first pixel in 15.1 before vectorising. Compare a clear scene with drought. Show Otsu class weights and one mixture assignment. Separate threshold, shoreline and shared-source disagreement from hidden area. Label the combined bar a sensitivity estimate. Keep nesting, unresolved processing changes and shoreline speed checks visible. Ask what a gauge would add. One level alone cannot identify the full curve.
- **Fold** — EM iterations, refit versus fixed simulations, dilation mechanics and the offline catalogue example. Retain the offset warning.

### 16 · Solar yield

- **You will** compute yield and performance ratio, estimate a P90 interval, compare feasible forecasts and evaluate payback scenarios.
- **Prerequisites** include regression, sampling uncertainty, power and time-based validation (12).
- **Sequence** — hourly energy (ignore duration or capacity) → performance ratio (mix horizontal and tilted light) → temperature slope (claim field precision from simulation) → clock alignment (mistake common inputs for validation) → exceedance yield (reverse the percentile) → forecast (use future weather) → cash flow (confuse payback and discounted value).
- **Body** — convert one hour from 16.1. Separate UTC years from local days. Mark the lower tail on sorted yields, then compare empirical and normal P90, uncertainty and power. Label the payback table's mean as normal-model P50. Walk through 16.5 and show which assumed prices change the decision. Ask whether the weather comparison could be deployed tomorrow.
- **Fold** — Faiman coefficients, regression covariance, vectorised test simulations and circular smoothing. Preserve the shared ERA5 limitation.

### 17 · Extreme rain

- **You will** construct two storm samples, estimate return levels, check tail fit and stability, and price a specified trigger.
- **Prerequisites** include survival probabilities, maximum likelihood, simulated nulls and reanalysis (12, 16).
- **Sequence** — annual maximum (treat a missing day as known dry) → return period (read it as a schedule) → GEV (reverse SciPy shape) → independent peaks (count consecutive days twice) → GPD excess (fit raw peaks) → refit and trend checks (infer climate cause) → premium (swap gauge and grid).
- **Body** — use the first five entries of 17.4 to separate storms and subtract the threshold. Compare shape signs, support and the zero-shape limit. Distinguish a storm rate from annual exceedance probability. Show threshold stability, uncertain extrapolation and failed refits before pricing. Ask how a gauge multiplier changes the grid trigger. Correct the printed “100-year return period” label for the 100 mm trigger.
- **Fold** — likelihood implementation, simulated sign recovery, AD rank pairing and trend optimiser. Keep the stationarity and basis-risk caveats visible.

### 18 · Monday production run

- **You will** interpret command results, enforce a contract, verify safe retries, route alarms and compare two text classifiers.
- **Prerequisites** include Wilson intervals (07), PSI (11), forecasting and packaging (12–13) and sensor drift (14).
- **Sequence** — command (parse logs as data) → contract (stop on every warning) → retry (append duplicates) → as-of feature (include Monday) → drift (page on every small p-value) → deployment (assume a sketch ran) → paired evaluation (compare interval overlap).
- **Body** — retain the Monday incident and planted faults. Split subprocess capture, JSON parsing and file inspection. Trace the inclusive start and exclusive end in 18.3. Contrast model reload with byte checks. Keep the same-hour weather leak explicit. Map input changes to investigation and sustained bias to action. Ask which discordant cases count in the paired test. Keep the example counts labelled illustrative.
- **Fold** — Poisson offset, scheduler syntax, API, container and Spark sketches. Flag the container's model path mismatch with the service and the historical data requirement before suggesting reuse.

### 19 · Return distributions

- **You will** compound returns, compare tail models, detect clustering, fit conditional variances and reassess residuals under dependence.
- **Prerequisites** include fitted-distribution tests (05), autocorrelation (12) and innovations (14).
- **Sequence** — market plus bill return (double-count cash) → log compounding (sum simple returns) → tail counts (use t scale as SD) → aggregation (assume a finite fourth moment) → squared returns (infer independence from weak linear memory) → EWMA and GARCH (use today's shock) → residuals (treat an iid refit as a full model simulation).
- **Body** — compound the first returns in 19.2 and trace one variance update. Compare shuffled and ordered blocks, then separate marginal and conditional normality. Derive the fourth-moment condition for the iid kurtosis rule. Identify in-sample initialisation. Show residual tests, dependence simulations and Bitcoin gap handling. Ask why the fitted degrees of freedom change after scaling.
- **Fold** — batched t fitting, linear filters, Hessian errors, persistence sensitivity and block-index construction. Flag the Bitcoin input missing from the front matter for review.

### 20 · Testing loss forecasts

- **You will** forecast VaR and ES, test hit counts and timing, measure test size and power, and qualify a risk decision.
- **Prerequisites** include binomial probabilities, likelihood ratios, rolling validation and volatility filtering (19).
- **Sequence** — loss sign (use the upper return tail) → rolling window (include target day) → VaR and ES (confuse cutoff with severity) → hits (ignore clustering) → transition likelihood (count days instead of pairs) → simulation (equate nominal and actual size) → decision (treat a green zone as proof).
- **Body** — mark the last training row and first forecast. Count adjacent transitions for a short slice of 20.2. Contrast zero hits with seven in 250. Compare the five methods by rate, timing and mean of realised loss/ES ratios. Separate chi-square and simulated p-values. Explain all four coherence properties in loss units. Ask whether doubling the hit probability doubles VaR.
- **Fold** — grid t refits, safe zero-count logs, Markov simulation and rolling parameter error. Keep regime comparisons, sparse-event power and ES diagnostic limits visible.

### 21 · Factors and portfolios

- **You will** estimate exposures, assess a fee claim, identify common modes and compare net strategies with paired uncertainty.
- **Prerequisites** include linear regression, eigenvectors, Bonferroni (05) and return dependence (19).
- **Sequence** — excess returns (subtract cash twice) → factor regression (call alpha skill) → HAC errors (expect changed coefficients) → multiple comparisons (report the winner alone) → correlation modes (treat an asymptotic edge as exact) → weights (ignore shorts and cash) → paired comparison (resample strategies separately).
- **Body** — expand one fitted day into intercept, factor contributions and residual. Show one Bartlett lag for 21.1. Distinguish rolling single-factor and joint betas. Compare the shuffled maximum with the noise edge. Trace a monthly rebalance from drifting holdings through costs. Ask which objective lower volatility satisfies even with an uncertain Sharpe gain.
- **Fold** — full covariance algebra, eigenvector orientation, Ledoit–Wolf estimation and circular indexing. Distinguish the raw-return projection in code from a standardised principal component.

### 22 · Trading-rule evidence

- **You will** audit execution timing, charge for trades, adjust for strategy search and judge performance on later periods.
- **Prerequisites** include compounding (19), backtests, turnover and paired Sharpe comparisons (21).
- **Sequence** — close signal (earn its generating move) → position change (charge each holding day) → best of many (compare to one random rule) → deflation (treat correlated trials as independent) → circular shifts (retain only the original winner) → walk-forward (select using test years).
- **Body** — trace the five signals in 22.1. Separate delay and cost effects. Compare independent noise with the correlated family. Repeat selection per shift and explain the approximate statistic uses a gross second moment. Ask what survives later eras and Bitcoin. Note that stitching precomputed rule returns can mischarge trades at yearly switches. Keep conclusions conditional on costs and the null.
- **Fold** — extreme-value approximation, higher-moment correction, shift batching and iid Sharpe uncertainty. Distinguish the simulated median from the expected maximum.

### 23 · Option pricing and hedging

- **You will** map a call payoff to diffusion, verify three prices, invert a quote and account for a seller's hedge.
- **Prerequisites** include the heat equation, Gaussian expectations, log returns (19) and trading costs (21–22).
- **Sequence** — contract (confuse premium and payoff) → risk-neutral pricing (use historical drift) → log moneyness (omit strike) → numerical check (count paired draws as independent) → inversion (ignore price bounds) → VIX comparison (treat an index as one quote) → hedge ledger (reverse the seller's sign).
- **Body** — evaluate the expiry payoff at the spots in 23.1. Use $x=\ln(S/K)$ throughout and define both normal arguments. Compare residual, sampling error and grid refinement. Separate the printed conservative SE from pair-mean SE in 23.2. Show parity, vega and one cash update. Compare hedged tails with simulated paths. Ask why a volatility gap cannot guarantee profit. A percentile marks a threshold, never a worst-case cap.
- **Fold** — Rannacher start, banded solver, boundary sensitivity, overlapping-window bootstrap and simulated stress paths. Keep the proxy, discrete trading and cost assumptions visible.

## Shared glossary additions and cross-references

First chapter means the first use in this sense, including previews. Define preview terms there and link back when the full method appears.

| Term | Definition | First chapter |
|---|---|---|
| False discovery rate | Expected fraction of rejected hypotheses that are true, counting zero when none are rejected. | 05 |
| Benjamini–Hochberg | Sort p-values and reject through the last rank meeting its scaled cutoff. Control requires valid p-values and suitable dependence. | 05 |
| Bonferroni correction | Divide the family error budget by the number of tests to bound the chance of any false rejection. | 05 |
| Wilson interval | Range of binomial success probabilities compatible with the observed fraction under a score test. | 07 |
| Population stability index (PSI) | Sum of changes in bin shares times their log ratios, using fixed reference bins. | 11 |
| Backtest | Replay past decisions using information available at each decision time. | 12 |
| Reanalysis | Reconstruction of past weather combining observations with a model. | 12 |
| Ljung–Box test | Joint check for autocorrelation across selected lags using an approximate reference distribution. | 12 |
| Data contract | Explicit rules for acceptable inputs and how to handle violations. | 13 |
| Waveform | Time-ordered readings within one cycle. | 14 |
| Control chart | A sequence of measurements compared with limits obtained from a reference process. | 14 |
| CUSUM | A running sum of deviations beyond an allowance that resets when evidence reverses. | 14 |
| Average run length | Expected number of observations until the first alarm under stated conditions. | 14 |
| Local-level model | A hidden level changes by random increments and is observed with measurement noise. | 14 |
| Kalman filter and gain | A recursive state estimator. The gain weights the prediction error in each update. | 14 |
| Innovation | Observation minus its prediction made before seeing it. | 14 |
| Parametric insurance | A contract that pays when a specified observable index meets a trigger. | 15 |
| Band and reflectance | A band covers a wavelength range. Surface reflectance measures the fraction of incident light reflected there after atmospheric correction. | 15 |
| SCL | Provider's scene classification layer assigning a class to each pixel. | 15 |
| Water mask | Boolean grid marking pixels classified as water. | 15 |
| NDWI and MNDWI | Green minus near-infrared reflectance divided by their sum. The modified index substitutes shortwave infrared. | 15 |
| Otsu threshold | Histogram cut maximising the weighted separation of the two class means. | 15 |
| Gaussian mixture and EM | Weighted sum of normal densities. Expectation–maximisation alternates membership weights and parameter updates. | 15 |
| Mixed pixel | A measurement covering more than one surface type. | 15 |
| Bathymetry | Underwater terrain that determines how area varies with water level. | 15 |
| kWp and specific yield | kWp measures rated peak power. Specific yield is energy produced per unit of rated power. | 16 |
| Capacity factor | Energy delivered divided by energy at continuous rated power over the same period. | 16 |
| Irradiance and irradiation | Incoming power per area and its integral over time, respectively. | 16 |
| Performance ratio | Specific yield divided by equivalent hours of reference sunlight on the panel plane. | 16 |
| P50 and P90 | Annual yields exceeded with probabilities 50% and 90%, respectively. P90 is the lower tenth percentile. | 16 |
| Climatology and persistence | Forecasts based on the historical seasonal average and the latest observation, respectively. | 16 |
| Payback and NPV | Payback is time to recover initial cost. Net present value subtracts that cost from discounted future net cash flows. | 16 |
| GEV and Gumbel | Generalised extreme value family models block maxima. Gumbel is its zero-shape limit. | 17 |
| Return level | Magnitude with annual exceedance probability equal to the reciprocal of the return period in years. | 17 |
| Declustering | Group nearby exceedances into events and keep one peak per event. | 17 |
| Generalised Pareto distribution (GPD) | Approximate law for the amount by which a peak exceeds a high threshold. | 17 |
| Fair premium and loading | Expected payout and the extra amount charged above it. | 17 |
| Basis risk | Risk that an index payout differs from the loss experienced. | 17 |
| Idempotence | Repeating a job on identical inputs leaves the same state without duplicate effects. | 18 |
| Atomic replacement | Publish a completed file in one rename so readers avoid partial contents. | 18 |
| Exit code | Integer a process returns to its caller to signal success or the type of failure. | 18 |
| Bias ratio | Total realised demand divided by total forecast demand over the same window. | 18 |
| Simple and log returns | Relative change in invested wealth and the natural log of its growth factor, respectively. | 19 |
| Risk-free proxy and excess return | The bill return represents cash growth. Excess return subtracts that benchmark from total return. | 19 |
| Basis point | One hundredth of a percentage point. | 19 |
| Volatility clustering | Periods of large absolute returns alternate with stretches of small moves. Volatility measures return spread. | 19 |
| Jarque–Bera test | Normality check combining departures in skewness and kurtosis. | 19 |
| Pivotal statistic | Statistic whose reference distribution is independent of unknown model parameters. | 19 |
| EWMA | Exponentially weighted moving average that gives older observations progressively less weight. | 19 |
| GARCH(1,1) | Conditional variance model combining a constant, the previous squared shock and the previous variance. | 19 |
| Moving-block bootstrap | Resampling contiguous runs to preserve short-range dependence. | 19 |
| Value at risk (VaR) | Loss quantile for a chosen horizon and confidence level. | 19 |
| Expected shortfall (ES) | Average loss in the worst fraction of outcomes beyond the chosen confidence level, accounting for ties at the cutoff. | 20 |
| Hit | Day when realised loss exceeds forecast VaR. | 20 |
| Kupiec test | Likelihood-ratio comparison of observed and target hit rates. | 20 |
| Christoffersen independence test | Checks whether yesterday's hit status helps predict today's hit. | 20 |
| Conditional coverage test | Joint check of hit rate and first-order independence. | 20 |
| Coherent risk measure | Respects loss ordering, certain cash shifts, positive scaling and subadditivity. Combined risk cannot exceed the sum of separate risks. | 20 |
| Factor | Return series representing a common source of portfolio variation. | 21 |
| SMB, HML and momentum | Return spreads of small minus large firms, high minus low book-to-market firms and recent winners minus losers. | 21 |
| Alpha and beta | Factor regression intercept and sensitivity to a factor holding the others fixed. | 21 |
| Newey–West (HAC) | Covariance estimator allowing unequal residual variances and short-range serial dependence. | 21 |
| Marchenko–Pastur edge | Limiting boundary of sample eigenvalues under an independent noise model. | 21 |
| Covariance shrinkage | Blend a sample covariance with a more stable target to reduce estimation noise. | 21 |
| Sharpe ratio | Mean excess return divided by its standard deviation over matching periods. | 21 |
| Turnover | Sum of absolute asset weight changes traded at a rebalance under this cost convention. | 21 |
| Walk-forward evaluation | Repeatedly estimate on past observations and evaluate on the next unseen period. | 21 |
| Signal and position | Decision computed from available data and exposure actually held after the execution delay. | 22 |
| Deflated Sharpe ratio | Approximate score comparing a selected Sharpe estimate with a benchmark adjusted for multiple trials. | 22 |
| Circular shift | Move a series by a fixed offset and wrap displaced entries to the opposite end. | 22 |
| European call and put | Rights to buy and sell, respectively, at the agreed strike on the expiry date. | 23 |
| Spot, strike and premium | Current underlying price, contracted exercise price and price paid for the option. | 23 |
| Risk-neutral measure | Pricing probabilities under which discounted tradable gains have zero expected change. | 23 |
| Antithetic pair | Two simulated outcomes using opposite random shocks, averaged as one sampling unit. | 23 |
| Implied and realised volatility | Volatility matching an option quote under a model and volatility estimated from observed returns. | 23 |
| VIX | Annualised 30-day volatility index derived from prices of S&P 500 options across strikes. | 23 |
| Delta and vega | Option price sensitivities to spot and volatility, respectively. | 23 |
| Delta hedge | Holding offsetting exposure to reduce first-order sensitivity to the underlying price. | 23 |

# Phase 1 | Client briefs and supporting pages

Full means rebuild the teaching sequence throughout the guidance and solution. Partial means keep the working structure and revise specific passages. Preserve all client messages, translations, sources, licences, budgets, fixed headings, code order, seeds and existing results. These are reading findings for review. No execution or validation is claimed.

| Filename | Short exact quote and issue | Scope | Status |
|---|---|---|---|
| briefs/B01-disagreeing-spreadsheets.md | “Prove it with the rows.” Distinct keys hide repeat counts. The memo also risks confusing cleaned December totals with net goods. | full | Edited · checks passed |
| briefs/B02-best-customers.md | “It is not an exodus.” The long memo blends selection effects, guest sales and unobserved histories into a categorical verdict. | full | Edited · checks passed |
| briefs/B03-who-gets-the-email.md | “If the groups differ before the e-mail” introduces an absolute veto even though random allocation allows imbalance. | full | Edited · checks passed |
| briefs/B04-who-to-call-first.md | “The file shows what was left unpaid” treats a balance multiplied by a missed-payment flag as an observed loss. | full | Edited · checks passed |
| briefs/B05-bikes-next-week.md | “Intervals.” Several fit dates and error windows follow without a timeline or a distinction between demand and staffing failures. | full | Edited · checks passed |
| briefs/B06-steel-power-bill.md | “when nothing is made” infers production from a fitted low-use group without output records. | full | Edited · checks passed |
| briefs/B07-alarm-nobody-trusts.md | “three weeks of silent running” sounds conclusive despite dependent windows and reuse of development cycles. | full | Edited · checks passed |
| briefs/B08-solar-bank-estimate.md | “would cut the 4% to about 2%” presents an assumed measurement scenario as a guaranteed improvement. | full | Edited · checks passed |
| briefs/B09-motor-tariff.md | “Multiply by the relativities for the others.” Frequency multipliers alone cannot reproduce the combined model tested. | full | Edited · checks passed |
| briefs/B10-ai-for-the-fab.md | “never before the split” conflicts with the initial screen for missing and constant columns on all units. | full | Edited · checks passed |
| briefs/B11-fraud-two-hundred-a-day.md | “half of the daily capacity” halves the budget for half of two days while comparing with a full day. | full | Edited · checks passed |
| briefs/B12-bot-that-made-forty-percent.md | “Luck explains the rest.” A timing test cannot establish the cause of the surviving gain. | full | Edited · checks passed |
| pages/career.md | “Publish from 70.” An additive score can reward a project with leakage or no reproducible run. | partial | Edited · checks passed |
| pages/gof.md | “Only the third one changes.” The choice of discrepancy and relevant tail also depends on the question. | partial | Edited · checks passed |
| pages/guide.md | “Commit and push” assumes Git knowledge and a configured destination. Friday alone cannot fit a full brief. | partial | Edited · checks passed |
| pages/interviews.md | “the mismatch is not chance” overstates a test. The SQL growth answer also skips absent months. | partial | Edited · checks passed |

## Teaching plans

For each file, read the goals as “By the end you can …”. Follow the arrows in order. Parentheses identify the mistake to elicit at each step. Link the prerequisites with a one-sentence reminder. Keep the core decision and all limits visible within the relevant section. Use `::: details Going deeper` for extensions.

For briefs, keep the questions folded under Before you start. End that section with a recap of at most six lines and a compact situation-to-method table where useful. Keep the five scoring criteria. Within the automatically folded Reference solution, ask for a prediction, work one small example from existing rows or visible arithmetic, name each symbol and unit, then introduce one new operation per block. Point to the output that settles the question. Put the proposed check answer in its own fold. Keep memo folds, give the action first and tabulate runs of more than two results. Show who owns each assumption and which requests exceed scope.

### B01
- Goals — Align exports, quantify overlap, reconcile the web report, document monthly goods sales. Requires 01 and 08–09, especially joins and missing identifiers.
- Order — Row unit (invoice equals line) → date and key normalization (ambiguous day first) → cross-sheet overlap (matching distinct keys proves multiplicity) → within-sheet repeats (all are errors) → signed returns (subtract twice).
- Body — Trace one invoice through two totals. Compare web eligibility against `rest`, then bridge raw to net with `clean`. Flag the partial month and distinguish the December chart from the goods figure in both languages. Check which total retains guest sales. Fold export construction and the stock-code inventory.

### B02
- Goals — Test the decline, segment accounts, compare return rates, defend a call list. Requires 09 and B01 cleaning rules.
- Order — Equal observation windows (whole versus partial December) → identified buyers (guests form one account) → recency, frequency and money (lines count as orders) → cohort age (first seen means new) → regression to the mean (decline proves departure).
- Body — Match cutoffs, classify one account on the boundary, reverse the year used to select top spenders, read one retention cell and show how changing the rule changes calls. Check whether a missing return proves churn. Fold dashboard mechanics and the two-year December scenario.

### B03
- Goals — Audit allocation, estimate incremental spend, convert lift to profit, test a targeting policy. Requires 02, 04 and 10.
- Order — Balance (any difference invalidates assignment) → per-person lift (exclude zeros) → resampling (shuffle to estimate precision) → margin and cost (revenue equals profit) → held-out policy (choose and score on the same people).
- Body — Trace a nonbuyer through both means. Compare the two messages directly. Explain why a matching assignment counts three times under equal allocation. Separate full-list projections from a future holdout. Check whether past purchases identify gender. Fold the subgroup scan and power algebra. Keep the limits of repeated splits visible.

### B04
- Goals — Produce unseen-account scores, assess calibration, compare four lists, price a recovery scenario. Requires 07, 10 and 11.
- Order — Available features (use next month's outcome) → out-of-fold probability (AUC guarantees calibration) → positive balance (credit counts as debt) → expected exposure (highest probability wins) → incremental recovery (missed payment means full loss).
- Body — Compare two accounts by multiplication. Separate the score, retrospective balance proxy and assumed call effect in both memos. Show how a random no-call group would identify extra recovery. Check what remains unknown after ranking. Fold model settings and bootstrap mechanics. Retain sensitive-feature review and the single-month limit.

### B05
- Goals — Build a forecast at a fixed cutoff, beat or retain baselines, check bounds, choose staffing. Requires 07 and 12.
- Order — Hour grid (absence proves zero) → available lags (use realized weather) → time split (random hours mimic deployment) → recent error quantile (every rush hour is covered) → rounded capacity (exceedance equals shortage).
- Body — Draw the fit, error and test windows. Trace one hour through staff rounding and lost margin. Distinguish the Sunday routine from the final Tuesday start, and a back-transformed log prediction from an arithmetic mean. Check when the cheaper rule changes. Fold weather comparison and chart construction. State the ride-duration approximation.

### B06
- Goals — Repair timestamps, reconcile energy, identify unusual shifts, price conditional savings. Requires 01, 08 and 12.
- Order — Interval end (midnight belongs to the displayed date) → energy versus demand (sum kW) → mixture split (low use proves closure) → tariff components (average percentages) → robust comparison (outlier proves waste).
- Body — Walk across midnight and convert one quarter-hour. Read the heat map, compare shares of time and energy, then distinguish the night plot from the all-idle savings calculation. Label the rolling reference as eligible days. Check which costs disappear without a demand charge. Fold mixture fitting and median-based scaling.

### B07
- Goals — Select a sensor on early cycles, trace the rule, bound false alarms, design a pilot. Requires 07 and 14.
- Order — Service baseline (use one forever) → persistent drop (one low cycle suffices) → test block (tune on final cycles) → event unit (cycles equal episodes) → upper limit (zero observed means impossible).
- Body — Hand-trace consecutive readings. Separate final counts from the pooled development estimate. Explain overlapping windows, independence assumptions and healthy-cycle volume before discussing pilot duration. Check whether a week with no faults validates detection. Fold valve model internals. Flag that the best single valve feature was screened on all rows.

### B08
- Goals — Scale simulated yield, separate losses from uncertainty, compute two P90 horizons, stress assumptions. Requires 02 and 16.
- Order — DC rating (ignore AC clipping) → retained fractions (apply built-in losses twice) → exceedance (P90 is the high tail) → averaging (all uncertainty shrinks) → degradation (mix first-year and lifetime figures).
- Body — Trace one hourly value into annual units. Mark the lower tail, label the normal approximation and show why only independent weather variance divides by ten. Separate bootstrap uncertainty in a level from weather risk. Check how reducing assumed data uncertainty changes P50. Fold normality diagnostics and monthly detail. Keep certification limits visible.

### B09
- Goals — Reconcile paid claims, model exposure-adjusted frequency, estimate severity, evaluate a tariff. Requires 04, 08–09 and 11.
- Order — Policy versus claim (duplicate exposure in a join) → offset (partial year equals full year) → dispersion (Poisson variance always holds) → capped severity (discard excess permanently) → annual rank (separation proves fairness).
- Body — Follow one policy through count, years, capped amount and load. Decode one reference multiplier and its interval. Separate the full model's held-out lift from the proposed reduced tariff. Check whether a frequency ratio equals a price ratio. Fold category setup and scaled-error derivation. Flag that quantile-binning cumulative exposure by row rank does not ensure equal exposure totals, and the null simulation holds fitted means fixed.

### B10
- Goals — Audit feature timing, compare splits, test for leakage, specify evidence for purchase. Requires 02, 07, 11 and 14.
- Order — Available sensor (anonymous implies timely) → time drift (random folds forecast) → fold-local preprocessing (global screening is invisible) → shuffled labels (same question as a fixed-score test) → power (weak evidence excludes all skill).
- Body — Contrast a calendar-only score with each split. Trace one held-out unit through preprocessing. Distinguish shuffling test labels from retraining on shuffled labels. Check why test failures drive sample size. Fold rank algebra and power approximation. Record global screening as a limitation of this run.

### B11
- Goals — Define review capacity, score a later day, compare money and counts, bound the savings claim. Requires 07, 11 and B04.
- Order — Time split (labels arrive immediately) → precision at capacity (divide by all frauds) → ranking (more frauds means more money) → net benefit (every flagged euro is saved) → bootstrap (one day measures seasonality).
- Body — Hand-rank a short list both ways. Compare random and perfect bounds with the same budget. Read marginal gains net of extra reviews. Check whether an end-of-day list can be used live. Fold PCA background and resampling code detail. Flag unequal random-split capacity and choosing the rule on the evaluation day.

### B12
- Goals — Reconstruct the claim, correct timing and fees, evaluate the search, compare later performance. Requires 02 and 19–22.
- Order — Hourly close (earn the signal's own return) → turnover (charge only entry) → search (test one winner in isolation) → timing null (failure to reject proves luck) → later replay (simulation equals actual trading).
- Body — Align three bars, freeze the original pair, then change one assumption per table row. Distinguish shifted maxima from the corrected original winner and quarterly reselection. Check which comparisons share dates. Fold matrix operations and log-cost approximation. Flag the window-count label for verification and the requested standard errors missing outside Sharpe comparisons.

### Career
- Goals — Support a headline with evidence, audit a project, target roles, scope a paid diagnosis. Requires 01, one project and 13 for deployment.
- Order — Evidence (week confers title) → rubric (points excuse invalid tests) → dated sample (represents all employers) → scope (notebook alone meets every contract).
- Body — Score one real project, require reproducibility and honest validation before publishing, map a gap to a role, and connect deliverables to B01. Check what evidence supports a headline. Fold detailed listings and pricing arithmetic. Keep privacy cautions visible and mark heuristics as advice.

### Goodness of fit
- Goals — Choose a discrepancy, identify the reference law, reproduce a fitted null, explain practical importance. Requires 02–05 with links onward for applications.
- Order — Data type (one test fits all) → discrepancy (ignore tails) → fitting and constraints (use fixed tables after fitting) → reference (simulation always exact) → decision (large p proves fit).
- Body — Compare fixed and fitted versions of one example. Group the lookup by data type and explain symbols. Separate PIT uniformity from interval coverage. Check why a simulated sample needs refitting. Fold rare cases and API details while retaining assumptions and all rows.

### Guide
- Goals — Start a notebook, plan a week, attempt a brief, transfer progress. Requires no Python.
- Order — Environment (terminal command in a cell) → saved copy (browser saves everything) → practice (reading a solution is mastery) → brief budget (one Friday suffices) → progress (notebooks include checkmarks).
- Body — Offer Mac and Colab paths with visible success cues. Show how to distribute brief hours, find Core items and redo a missed task. Explain local commits and remote sharing separately. Check what to save before switching devices. Fold recovery tips. Preserve button IDs and status region.

### Interviews
- Goals — Trace SQL and Python answers, defend a test, select a metric, deliver a case recommendation, score a mock round. Requires 01–05, 07–12 and a project.
- Order — Row unit (join multiplies revenue) → edge cases (previous row always means previous month) → statistical assumptions (independence implicit) → decision metric (accuracy suffices) → case evidence (hypothesis becomes fact).
- Body — Keep prompts visible and answers folded. Ask for a hand prediction and one failure case before each answer. Trace a missing month, a fitted KS test and the planned allocation using the supplied counts. Check which facts a case actually gives. Keep Spanish practice and the timed rubric. Fold derivations and long implementations separately from short spoken answers.

## Shared glossary

First chapter identifies the initial teaching location for the indicated meaning. Brief or page IDs cover additions. Define locally when a brief is attempted early. Use the same wording for reminders.

| First chapter | Terms and definitions |
|---|---|
| Guide | A notebook combines prose, runnable cells and outputs. A kernel runs cells and keeps their variables. A terminal accepts shell commands. A commit records a local snapshot. A push sends commits to a remote repository. |
| 01 | A moving average takes the mean over a sliding window. A groupby operation partitions rows by key for separate calculations. |
| 01 | A DataFrame is a labelled table. A Series is a labelled vector. A mask selects rows with true values. An index labels rows. A merge matches tables on key values. An assertion stops execution if a condition fails. |
| 01 | Standard error is the standard deviation of an estimate over repeated samples. A README explains a project's purpose and how to run it. |
| 02 | The KS statistic is the largest absolute gap between cumulative distributions. A QQ plot pairs corresponding quantiles. A likelihood ratio compares how well two models support the observations. |
| 02 | A null hypothesis specifies the reference scenario. A statistic summarizes a sample. Its null distribution describes repeated values under that scenario. A p-value is the probability under the null of a result at least as extreme by the chosen rule. |
| 02 | Power is the probability of rejecting the null under a specified alternative. A confidence interval comes from a procedure designed to cover the true parameter at a stated long-run rate. Coverage is the fraction of repetitions that contain the target. |
| 02 | A bootstrap estimates sampling variation by resampling with replacement. A permutation test rearranges exchangeable observations or labels under the null. A quantile marks a specified fraction of the distribution at or below it. |
| 02 | A cumulative distribution function (CDF) gives the probability of a value at or below a threshold. The probability integral transform (PIT) evaluates the model CDF at the observation. Right censoring means follow-up ends before the event time is known. |
| 02 | Exposure time is time observed at risk. Lift is a change against a comparison group. Specify absolute units or relative percent. |
| 03 | A residual is observed minus fitted value. Degrees of freedom count independent directions remaining after constraints and fitting in the relevant model. |
| 04 | A nested model is obtained by restricting a larger model. |
| 04 | A discrepancy measures disagreement with a model. A pull divides a residual by its stated uncertainty. Pearson chi-square sums squared count differences divided by expected counts. Reduced chi-square divides chi-square by its degrees of freedom. |
| 04 | A parametric bootstrap simulates from a fitted model and repeats the analysis, including fitting. Overdispersion means variance exceeds the model's prediction. |
| 07 | A pipeline applies ordered transformations and a model together. A random forest averages decision trees trained with random variation in rows and candidate features. |
| 05 | Input drift means a change in the distribution of predictors. Concept drift means a change in the outcome distribution conditional on predictors. |
| 07 | A feature is an input available at decision time. A label is the observed target. Leakage allows unavailable information into training or evaluation. Imputation replaces missing entries using a stated rule. |
| 07 | Cross-validation rotates held-out subsets called folds. Validation guides choices. A test set evaluates the frozen choice. A baseline is the reference rule to beat. |
| 07 | Precision is the share of flags that are true positives. Recall is the share of positives flagged. ROC AUC is the chance a positive outranks a negative, counting ties as half. Calibration means observed frequencies agree with assigned probabilities. A reliability curve plots those frequencies against probabilities. |
| 07 | Logistic regression models log odds as a linear function of inputs. Log-loss averages the negative log probability assigned to the observed class. Gradient boosting adds models in sequence to reduce a loss. |
| 08 | A common table expression (CTE) names a query result for use within a statement. Grain states what one row represents. Join fan-out occurs when multiple matches repeat an input row. Revenue is sales value under the stated inclusion rules. |
| 09 | RFM combines recency, order frequency and monetary value. |
| 09 | A cohort groups people by a shared starting period. Retention measures the share active again at a given age. Recency measures time since the latest qualifying purchase. A lag retrieves an earlier observation in a specified order. |
| 10 | An arm is an assigned experimental condition. Control is the comparison condition. Margin here is the fraction of incremental sales retained before contact costs. Incremental profit is extra retained revenue less extra costs. |
| 10 | A sample ratio mismatch is an allocation discrepancy large enough to warrant investigation under the planned random split. |
| 11 | Default is the specified failure to pay within a horizon. PD is its probability. EAD is the amount exposed at default. LGD is the share lost given default. Expected loss averages potential losses weighted by probability. An out-of-fold score comes from a model trained without that row's fold. |
| 12 | A backtest replays past decisions with the information then available. Horizon is how far ahead a forecast looks. Mean absolute error (MAE) averages unsigned errors. An exceedance occurs above a bound. Reanalysis reconstructs historical conditions using observations and a model. |
| 13 | Look-ahead uses information that arrives after the decision. |
| 14 | A cycle is one recorded operating interval. A false alarm is a flag while the target fault is absent. Detection delay measures time from onset to the first flag. |
| 16 | P50 is median energy. P90 is energy equalled or exceeded with probability 90% under the stated model and horizon. Yield is energy per unit of rated capacity. |
| 19 | A return is fractional change in value. A block bootstrap resamples consecutive chunks to retain local dependence. |
| 21 | Turnover measures the amount of position changed. |
| 21 | The Sharpe ratio divides mean excess return by its standard deviation on a consistent time scale. Walk-forward evaluation repeats selection on past data and scoring on the following period. |
| 22 | Selection bias arises when the search systematically favours unusually good observed results. |
| B01 | A bridge table reconciles totals through signed adjustments. Net goods sales combine merchandise sales and signed returns. A data dictionary records each field's meaning, unit and calculation. |
| B02 | Regression to the mean is the tendency for extreme observations selected partly for noise to be less extreme on repeat measurement. Churn means loss of a customer under a specified inactivity rule. |
| B03 | A standardized mean difference divides a difference of means by a common spread. A targeting policy maps known customer attributes to an action. Policy value is the expected outcome per eligible person under that rule. |
| B04 | Collections is the process of seeking overdue payments. The unpaid balance proxy counts positive statement balances on accounts with a missed payment. Incremental recovery is money collected because of contact beyond what would otherwise arrive. |
| B05 | Capacity is service volume available per period. Lost margin is the assumed contribution forgone per unserved rental. |
| B06 | A tariff states billing rules. A demand charge prices peak interval power. Monthly lagging power factor here divides summed active energy by the magnitude formed from summed active and lagging reactive energy. |
| B06 | A Gaussian mixture represents a distribution as weighted normal components. Median absolute deviation is the median distance from the sample median. |
| B07 | Persistence requires consecutive qualifying cycles. The rule of three approximates a one-sided 95% upper probability limit by three divided by the number of independent comparable trials with zero events. A silent pilot logs decisions without acting on them. |
| B08 | Clipping limits output at inverter capacity. Curtailment restricts otherwise available generation. Degradation is progressive capacity or yield loss. Systematic uncertainty reflects an unknown effect shared across periods. |
| B09 | Claim frequency is expected claims per policy-year. Severity is average cost per claim. An offset enters a linear predictor with coefficient fixed at one. A relativity multiplies a reference rate. A large-loss load restores expected cost above a cap. Pure premium covers expected claims before expenses and margin. |
| B10 | A shuffled-label check breaks feature-outcome links to reveal accidental information use. |
| B11 | Principal component analysis (PCA) constructs orthogonal directions of decreasing variance. Precision at K is the fraction of the first K flags confirmed positive. Average precision weights precision by increases in recall across thresholds. |
| B12 | A bar summarizes trading during a fixed interval. A trailing average uses only the current and preceding observations. Drawdown measures decline from a previous wealth peak. A circular shift rotates a series with wraparound. |
| Career | Scope lists work included, exclusions and deliverables. A fixed price covers that agreed scope. |
| Interviews | A vintage groups loans by origination period. A take-home is a task completed outside the interview. A credible interval contains a specified share of posterior probability given the model, prior and observations. |

## Editorial glossary updates after 01–05 and 07–13

|First lesson|Term|Use across lessons|
|---|---|---|
|02|Monte Carlo error|Variation from running a finite number of simulated trials. Distinguish this from variation across samples of physical observations.|
|04|Refit|Estimate the unknown parameters again on each simulated sample, using the original fitting procedure.|
|07|Class prevalence|Fraction of the population belonging to the positive class. Specify whether it describes the sample or deployment.|
|09|Eligible cohort|Group whose follow-up window falls inside the observation period. State whether the last month is complete.|
|12|Forecast origin|Time at which you issue the prediction. Inputs must already be available at that instant.|

## Editorial glossary updates for 06 and 14–23

|First application in this group|Term|Interpretation to carry forward|
|---|---|---|
|06|Global p-value|Tail probability for the maximum over the repeated search under the null.|
|14|Capped mean wait|Average of the alarm time or the simulation limit, whichever arrives first.|
|15|Sensitivity estimate|How much the mapped area moves under specified processing choices. It has no automatic coverage guarantee.|
|16|Calendar alignment|Compare like local dates using a shared month and day, with complete observation windows.|
|17|Return level|Level exceeded with a stated annual probability under the specified model.|
|18|Idempotence|Repeating a successful operation leaves the intended final state unchanged.|
|19|Volatility clustering|Large absolute returns tend to occur near other large absolute returns.|
|20|Exceedance|A realised loss strictly beyond a specified risk threshold.|
|21|Factor exposure|Slope measuring how the fitted return changes with a given factor, holding the other regressors fixed.|
|22|Walk-forward evaluation|Choose a rule with past data and evaluate it on the following period, then move the cutoff forward.|
|23|Antithetic pair|Two simulated payoffs made with opposite shocks. Treat the pair mean as one sampling unit.|

## Editorial glossary updates for briefs and guides

|Material|Term|Use|
|---|---|---|
|B01|Reconciliation|Account for each change from a source total to the reported total under stated inclusion rules.|
|B03|Incremental profit|Difference in expected profit between two decisions on comparable customers, including contact costs.|
|B05|Forecast horizon|Time between issuing a forecast and the period it covers.|
|B07|Silent pilot|Record alarms and outcomes without changing the operator’s actions.|
|B08|Annual P90|Yield met or exceeded with 90% model probability in one year. State the horizon before comparing cutoffs.|
|B09|Exposure|Time at risk expressed in policy-years.|
|B11|Review capacity|Number of transactions a team can investigate in a specified period.|
|Guide|Progress export|Browser checkmarks and card history saved separately from notebook work.|

## Release verification

All 40 source files passed individual checks. The combined build verified 132 exercises. The test suite passed 24 tests. Browser checks covered 43 pages at 390 and 1440 CSS pixels. Reader reviews used simulated learners. The reviews cannot establish how well a human learner will perform.
