"""Bai et al. matched-pair fixed-effect OLS point-estimator comparator.

Source: https://arxiv.org/html/2302.04380v3#S4.SS2, equation (15), Remark 4.3.
The difference regression has one global intercept; there are NO context
intercepts, sample splitting, ridge penalties, or selected tuning parameters.
Only the point estimator is implemented, not its asymptotic variance theorem.
"""
from __future__ import annotations
import numpy as np

RELATIVE_CUTOFF = 1e-12
ESTIMABILITY_TOLERANCE = 1e-10
SCALES = np.array([.2, .0980665, .0980665] * 3)


def visible_features(E, contexts):
    """The same observable normalization as the primary regional estimator."""
    z = np.asarray(E, float).copy() / SCALES
    contexts = np.asarray(contexts)
    for c in np.unique(contexts):
        take = contexts == c
        z[take] -= z[take].mean(axis=(0, 1))
    for region in np.unique(contexts % 3):
        take = contexts % 3 == region
        rms = np.sqrt(np.mean(z[take] ** 2, axis=(0, 1)))
        z[take] /= np.maximum(rms, 1e-8)
    return z


def solve_difference_ols(x, R):
    """OLS intercept, diagnosing nuisance-rank loss separately from estimability."""
    x, R = np.asarray(x, float), np.asarray(R, float)
    scalar = R.ndim == 1
    if scalar:
        R = R[:, None]
    if x.ndim != 2 or R.ndim != 2 or len(x) != len(R) or len(x) == 0:
        raise ValueError("Invalid difference-regression arrays")
    if not np.isfinite(x).all() or not np.isfinite(R).all():
        raise ValueError("Nonfinite observations")
    design = np.column_stack([np.ones(len(x)), x])
    U, singular, Vt = np.linalg.svd(design, full_matrices=True)
    rank = int(np.sum(singular > RELATIVE_CUTOFF * singular[0]))
    coefficients = Vt[:rank].T @ ((U[:, :rank].T @ R) / singular[:rank, None])
    null_intercept_norm = float(np.linalg.norm(Vt[rank:, 0]))
    identified = null_intercept_norm <= ESTIMABILITY_TOLERANCE
    minimum_norm_intercept = coefficients[0].copy()
    estimate = minimum_norm_intercept if identified else np.full(R.shape[1], np.nan)
    adjusted_contrasts = R - x @ coefficients[1:]
    if not identified:
        adjusted_contrasts[:] = np.nan
    # Unit-level pair-FE OLS retains all such fits, even if conditioning is poor.
    full_rank = rank == design.shape[1]
    return {
        "estimate": float(estimate[0]) if scalar else estimate,
        "minimum_norm_intercept": float(minimum_norm_intercept[0]) if scalar else minimum_norm_intercept,
        "coefficients": coefficients[:, 0] if scalar else coefficients,
        "pair_contrasts": adjusted_contrasts[:, 0] if scalar else adjusted_contrasts,
        "rank": rank,
        "columns": design.shape[1],
        "residual_df": len(design) - rank,
        "identified": identified,
        "status": "identified_full_rank" if identified and full_rank else "identified_rank_deficient" if identified else "unidentified_intercept",
        "null_intercept_norm": null_intercept_norm,
        "condition": float(singular[0] / singular[-1]) if full_rank else float("inf"),
        "retained_condition": float(singular[0] / singular[rank - 1]),
        "smallest_relative_singular": float(singular[-1] / singular[0]),
    }


def evaluate_pfe(E, y, off, contexts):
    """Return OFF-minus-ON benefit from observed endpoints only.

    Equivalent to regressing endpoint y on an OFF indicator, the nine z
    covariates, and one indicator for each pair. With ON coded as treatment,
    this benefit is the negative of that treatment coefficient.
    """
    E, y = np.asarray(E, float), np.asarray(y, float)
    off, contexts = np.asarray(off), np.asarray(contexts)
    n = len(E)
    if E.shape != (n, 2, 9) or y.ndim not in (2, 3) or y.shape[:2] != (n, 2):
        raise ValueError("Require observed endpoint features and outcomes")
    if off.shape != (n,) or not np.isin(off, [0, 1]).all():
        raise ValueError("Invalid OFF endpoint assignments")
    if contexts.shape != (n,) or not np.isin(contexts, np.arange(18)).all():
        raise ValueError("Use original context IDs 0 through 17")
    counts = np.unique(contexts, return_counts=True)[1]
    if len(set(counts.tolist())) != 1:
        raise ValueError("Published equal-pair weighting requires balanced context counts here")
    if not np.isfinite(E).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite observations")
    z = visible_features(E, contexts)
    A = 1 - 2 * off
    x = A[:, None] * (z[:, 0] - z[:, 1])
    R = A * (y[:, 0] - y[:, 1]) if y.ndim == 2 else A[:, None] * (y[:, 0] - y[:, 1])
    return solve_difference_ols(x, R)
