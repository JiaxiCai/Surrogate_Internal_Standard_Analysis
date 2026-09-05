#!/usr/bin/env python3
"""Compatibility entry point with corrected analytical weighting semantics.

This module preserves the original surrogate-IS workflow and command-line
interface. The only behavioral change is the implementation of weighted least
squares: ``1/x`` and ``1/x2`` now denote the actual objective weights
Σ w_i (y_i - ŷ_i)^2.

NumPy's ``polyfit(..., w=...)`` applies the supplied values to the unsquared
residuals, so the least-squares objective contains ``w**2``. Therefore the
square root of the desired objective weight must be supplied to ``polyfit``.
"""

import numpy as np

import Systematic_Surrogate_IS_Benchmarking_Iterative_Curve_Fitting_legacy as _legacy
from Systematic_Surrogate_IS_Benchmarking_Iterative_Curve_Fitting_legacy import *  # noqa: F401,F403


def wls_fit(x: np.ndarray, y: np.ndarray, weighting: str):
    """Weighted linear fit with conventional analytical objective weights.

    ``weighting='1/x'`` minimizes Σ (1/x_i) r_i².
    ``weighting='1/x2'`` minimizes Σ (1/x_i²) r_i².
    ``weighting='none'`` performs ordinary least squares.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)

    if weighting == "1/x":
        objective_w = 1.0 / x
        objective_w[~np.isfinite(objective_w)] = 1.0
    elif weighting == "1/x2":
        objective_w = 1.0 / (x ** 2)
        objective_w[~np.isfinite(objective_w)] = 1.0
    else:
        objective_w = None

    if objective_w is not None:
        # np.polyfit minimizes Σ (polyfit_w_i * residual_i)^2,
        # so use sqrt(objective weight) to obtain the intended WLS objective.
        polyfit_w = np.sqrt(objective_w)
        m, b = np.polyfit(x, y, 1, w=polyfit_w)
    else:
        m, b = np.polyfit(x, y, 1)

    y_pred = m * x + b
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    rmse = float(np.sqrt(ss_res / len(y))) if len(y) else np.nan
    mean_y = float(np.mean(y)) if len(y) else np.nan
    rmse_ratio = rmse / mean_y if (mean_y != 0 and np.isfinite(mean_y)) else np.nan

    return float(m), float(b), float(r2), float(rmse_ratio)


# All imported legacy fitting/selection functions resolve wls_fit through the
# legacy module's global namespace. Rebind it once so every existing code path
# receives the corrected weighting without changing any other algorithm.
_legacy.wls_fit = wls_fit


if __name__ == "__main__":
    _legacy.main()
