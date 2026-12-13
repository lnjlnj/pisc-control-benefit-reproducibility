"""Observed-record LOPO interval with prespecified context target weights.

This extension leaves the original frozen implementation unchanged. Feature
processing and single/double-exclusion ridge fitting are imported unchanged.
The signed variance is conservative in expectation under the design assumptions;
the Student-t interval remains a working approximation, not a coverage theorem.
"""
from collections.abc import Mapping
from itertools import combinations

import numpy as np
from scipy.stats import t

from observed_intervals import batched_slopes, normalized_features


def _integer_labels(values, name, n, allowed):
    """Reject fractional/string/Boolean labels before any integer conversion."""
    array = np.asarray(values)
    if array.shape != (n,) or array.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a one-dimensional numeric integer-label array')
    if not np.isfinite(array).all() or not np.equal(array, np.floor(array)).all():
        raise ValueError(f'{name} must contain finite integer labels')
    if not np.isin(array, allowed).all():
        raise ValueError(f'{name} contains an unsupported label')
    return array.astype(np.int64)


def _context_weight_array(groups, context_weights):
    if context_weights is None:
        alpha = np.full(len(groups), 1.0 / len(groups))
    elif isinstance(context_weights, Mapping):
        keys = list(context_weights)
        _integer_labels(keys, 'context weight keys', len(keys), np.arange(18))
        if set(keys) != set(groups.tolist()):
            raise ValueError('context_weights must specify every observed context and no others')
        alpha = np.asarray([context_weights[int(c)] for c in groups], dtype=float)
    else:
        alpha = np.asarray(context_weights, dtype=float)
    if (alpha.shape != (len(groups),) or not np.isfinite(alpha).all()
            or np.any(alpha < 0) or not np.isclose(alpha.sum(), 1.0, rtol=0, atol=1e-12)):
        raise ValueError('context_weights must be finite, nonnegative and sum to one')
    return alpha


def observed_interval(E, y, off, contexts, context_weights=None, level=.95):
    """Return a weighted estimate and observed double-exclusion working interval.

    context_weights: None for equal weights; an integer-context-ID mapping; or
    a vector aligned with sorted unique context IDs. Prespecify these target
    weights independently of assignments/outcomes. All contexts must have the
    same number m >= 2 of selected pairs and belong to one impact region.
    y can be (pairs, 2) or (pairs, 2, controllers); returned estimate is a vector.
    """
    E = np.asarray(E, dtype=float)
    y = np.asarray(y, dtype=float)
    if E.ndim != 3 or E.shape[1:] != (2, 9) or len(E) == 0:
        raise ValueError('E must have shape (number of pairs, 2, 9)')
    n = len(E)
    if y.ndim == 2:
        y = y[..., None]
    if y.ndim != 3 or y.shape[:2] != (n, 2) or y.shape[2] == 0:
        raise ValueError('y must contain one executed outcome per endpoint')
    if not np.isfinite(E).all() or not np.isfinite(y).all():
        raise ValueError('E and y must contain finite observations')
    off = _integer_labels(off, 'off', n, [0, 1])
    contexts = _integer_labels(contexts, 'contexts', n, np.arange(18))
    if not np.isscalar(level) or not np.isfinite(level) or not 0 < level < 1:
        raise ValueError('level must lie strictly between zero and one')
    groups = np.unique(contexts)
    C = len(groups)
    sizes = np.array([np.sum(contexts == c) for c in groups])
    if len(np.unique(contexts % 3)) != 1 or not np.all(sizes == sizes[0]) or sizes[0] < 2:
        raise ValueError('Require one region with equal allocation >= 2 per context')
    m = int(sizes[0])
    alpha = _context_weight_array(groups, context_weights)
    group_index = np.searchsorted(groups, contexts)
    weights = alpha[group_index] / m

    # These two operations are the unchanged original feature/fitting routines.
    pairs = np.array(list(combinations(range(n), 2)), dtype=int)
    exclusions = [(i,) for i in range(n)] + [tuple(ij) for ij in pairs]
    z = normalized_features(E, contexts)
    beta = batched_slopes(z, y, off, contexts, exclusions).mean(axis=1)
    delta = z[:, 0] - z[:, 1]
    correction = np.einsum('ip,ipk->ik', delta, beta[:n])
    A = 1 - 2 * off
    raw = A[:, None] * (y[:, 0] - y[:, 1])
    contrasts = raw - A[:, None] * correction

    within_variances = np.stack([
        np.var(contrasts[contexts == c], axis=0, ddof=1) for c in groups])
    base = np.sum(alpha[:, None]**2 * within_variances / m, axis=0)
    ii, jj = pairs.T
    double_i = np.einsum('ip,ipk->ik', delta[ii], beta[n:])
    double_j = np.einsum('ip,ipk->ik', delta[jj], beta[n:])
    gamma = ((A[ii]*A[jj])[:, None] * (correction[ii]-double_i)
             * (correction[jj]-double_j))
    factor = np.where(contexts[ii] == contexts[jj], m/(m-1), 1.0)
    covariance = 2*np.sum((weights[ii]*weights[jj]*factor)[:, None]*gamma, axis=0)
    signed = base + covariance
    positive = base + np.maximum(covariance, 0.0)
    estimate = weights @ contrasts
    df = C*(m-1)
    half = t.ppf((1+level)/2, df)*np.sqrt(positive)
    return dict(
        estimate=estimate, lower=estimate-half, upper=estimate+half,
        variance_base=base, variance_signed=signed, variance_positive=positive,
        covariance_correction=covariance, correction=correction,
        pair_contrasts=contrasts, raw_estimate=weights @ raw,
        interval_kind='observed_weighted_double_exclusion_t_working_interval',
        df=df, context_ids=groups, context_weights=alpha, pair_weights=weights)


# Explicit alias for callers that import both weighted and original functions.
observed_interval_weighted = observed_interval
