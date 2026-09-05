# Surrogate_Internal_Standard_Analysis

Use the Iterative Curve Building file to make curves.

Use the MAB Calculations file to apply curves to QC data.

Each .py has its own README, and an example running command is listed at the top of the .py files.

## Weighting patch (2026-09-05)

The iterative curve-fitting entry point now implements conventional analytical weighting semantics:

- `1/x` minimizes `Σ (1/x_i) r_i²`
- `1/x2` minimizes `Σ (1/x_i²) r_i²`
- `none` performs ordinary least squares

This corrects the prior direct use of `np.polyfit(..., w=1/x)` / `w=1/x²`, which effectively squared those intended weights inside NumPy's least-squares objective. No search-mode, threshold, or curve-selection behavior was otherwise changed.
