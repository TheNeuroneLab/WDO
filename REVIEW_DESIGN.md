# Reviewer experiments

This analysis follows the original study and was designed in response to peer review. The new comparisons are retrospective and the specifications below are set before examining their outputs. The replication records the results of every planned comparison.

## Empirical inference

Use the original six panels and 756-session monthly formation histories. Use 21 calendar sessions for the principal audit. Compare the full menus on common origins that pass both horizons' 5 bp initial-gap criterion. Enumerate identical unordered pairs across horizons. The principal matched-pair criterion requires both initial gaps to reach 1% of the lower ES and limits their ratio to two. Repeat with the same full-history winner at both horizons. Average pair-level numerators and denominators within origins and resample whole months. Use a circular moving-block bootstrap with 9,999 draws and a primary block of 36 months, with 24, 48, and 60 for sensitivity. Report percentile intervals and keep estimates for all panels and horizons. These intervals are pointwise under a weak-dependence approximation. Zero or sparse events can give degenerate empirical intervals.

## Mechanism and known truth

Cross state persistence, scenario count, and loss construction in a stationary two-state simulation. Hold the marginal one-day distribution constant with persistence. Compare single-day, compounded disjoint ten-day, and compounded overlapping ten-day scenarios at matched counts. Remove the same maximum fraction of ordered scenario starts within a count. Compare chronology with jointly shuffled daily vectors, then rebuild the horizon returns. Calculate population ranking analytically under the conditional Gaussian log-loss model, including its ten-day state-count distribution. Evaluate disjoint test replications for incremental discrimination of population ranking errors beyond the baseline normalized gap. Retain the full factorial results and truth parameters.

On historical quarter ends, compare exact 21-session observed scores with 99 joint daily-vector shuffles that rebuild both horizons. Also permute the already-formed ten-day loss rows to hold baseline ES fixed while changing scenario chronology. Treat these randomizations as different reference distributions. For the alternative estimator use lagged 0.94 EWMA portfolio volatilities and origin-scale standardized daily innovations, preserving joint row chronology and retaining the pre-omission filter during an audit.

## Diagnostics and prospective evaluation

At quarter ends compare the calendar audit with finite-deletion influence at the full-history threshold, fixed stress dates defined in the original diagnostics, 100 uniformly sampled feasible episodes, and a 199-draw paired circular block bootstrap with 30 scenario starts per block. Treat agreement with exhaustive finite-budget reversal as a diagnostic recovery test, rather than as evidence of forecasting ability.

For forward evaluation use December origins and common next-calendar-year returns of the original winner and runner-up. Predict a same-pair rank reversal conditional on the original ES gap. Compare expanding-window risk scores with and without normalized exact pairwise regret and the censored shortest reversal length. Fit only on earlier decisions with completed annual outcomes. Account for synchronized outcomes across panels by blocking evaluation years. Report loss and discrimination measures, including unfavorable changes.

## Weight, bounds, and computation

On all December origins across the six panels and two horizons, evaluate every admissible episode and every candidate breakpoint for comparisons involving the original winner. Report both episode-level and origin-level misses at weights 0 and 1 and at the original 0 / 0.25 / 0.50 / 0.75 / 1 grid. Count strict and 5 bp reversals separately. Measure the error in ES from freezing the threshold against the implementable full-rank displacement bound. Establish sign-certification rates per episode and per origin and validate certificates against exact scores.

Compare the native scan with same-language direct re-sorting and exact selection. Force identical loss inputs and output shapes, use single-process measurements for individual scans, and record wall time, process peak resident memory, output size, and numerical agreement. Document source-vintage checksums, the deterministic seeds, commands, and exact environment used.

## Supplemental mechanism contrast

To address the remaining change in calendar span when matching the number of disjoint and overlapping paths, add a fixed-calendar simulation arm. Each start uses the identical ten-day sequence of latent states as in the overlapping arm, with fresh conditionally Gaussian shocks for each path. The marginal population ES stays the same, and the contrast isolates reuse of innovations while preserving the dependence in state counts. The first three simulation arms and their estimands retain their original definitions.

## Supplemental threshold screen

The original rank-displacement bound uses the largest possible absolute subgradient at the original threshold. As a secondary calculation, use the actual retained subgradient at that threshold. Store the chronological prefix sum of full-history tail dual weights, allocating fractional mass equally across boundary ties. The sign of the retained subgradient restricts the direction to the episode's minimizing threshold. Multiply its magnitude by the distance to the appropriate bound on the surviving quantile rank. This bound uses only full-history ranks and prefix sums. Compare its certification coverage with the original bound and validate both against the exact signs. Coverage measures eligible exact sign checks that could be skipped.

## Reproduction

Run the base study and the reviewer commands in the repository README. The base study records the data archive digests, sample dates, and Python library versions. The review scripts record the seed, worker count, and simulation or resampling sizes. The time benchmark records the compiler, platform, and measurement repeats. The C++ benchmark includes generating the fixed synthetic loss array and allocating the score buffer in each timed call. Its RSS measurements cover the full process.

The study records source URLs and checksums for all six vintages. The French Data Library asks users to obtain its files directly. The study's public code and data manifest support source verification. [French Data Library terms](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html)

The circular-block inference applies a standard moving-block approach to the chronological origin series. The EWMA filter follows the volatility-updated historical simulation construction. The influence comparator applies the local deletion approximation to the frozen ES objective. [Künsch (1989)](https://doi.org/10.1214/aos/1176347265), [Hull and White (1998)](https://doi.org/10.21314/JOR.1998.001), [Giordano, Meager, and Broderick](https://doi.org/10.1098/rsta.2025.0001)
