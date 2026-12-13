"""Observed-record inference. No reference outcomes, calibration, or file access.

Signed variance is conservative in expectation under the documented randomized
design with fixed assignment-independent covariates. Student-t inversion is a
small-sample working interval, NOT an exact coverage theorem. Shared measurement
bias is not identified by this estimator.
"""
from itertools import combinations
import numpy as np
from scipy.stats import t

SCALES = np.array([.2, .0980665, .0980665] * 3)


def normalized_features(E, contexts):
    z = np.asarray(E, float).copy() / SCALES
    for c in np.unique(contexts):
        z[contexts == c] -= z[contexts == c].mean(axis=(0, 1))
    return z / np.maximum(np.sqrt(np.mean(z ** 2, axis=(0, 1))), 1e-8)


def batched_slopes(z, y, off, contexts, exclusions, target_df=2.):
    n, _, p = z.shape
    masks = np.ones((len(exclusions), n), bool)
    for row, excluded in enumerate(exclusions):
        masks[row, list(excluded)] = False
    ep = np.stack([off, 1-off])
    xx = z[np.arange(n)[None, :], ep]
    yy = y[np.arange(n)[None, :], ep]
    X = np.broadcast_to(xx, (len(masks), 2, n, p)).copy()
    for c in np.unique(contexts):
        ids = np.flatnonzero(contexts == c)
        keep = masks[:, ids]
        mean = np.einsum('fi,aip->fap', keep, xx[:, ids]) / np.maximum(keep.sum(1), 1)[:, None, None]
        X[:, :, ids] -= mean[:, :, None]
    X *= masks[:, None, :, None]
    gram = np.einsum('faip,faiq->fapq', X, X)
    eig, vec = np.linalg.eigh(gram)
    eig = np.maximum(eig, 0.)
    active = eig[..., -1] >= 1e-12
    floor = np.maximum(eig[..., -1] * 1e-6, 1e-30)
    needs = np.sum(eig / (eig + floor[..., None]), axis=-1) > target_df
    lo = floor.copy(); hi = np.maximum(eig[..., -1] * 100., floor)
    for _ in range(55):
        mid = (lo + hi) / 2
        high_df = np.sum(eig / (eig + mid[..., None]), axis=-1) > target_df
        lo = np.where(high_df, mid, lo)
        hi = np.where(high_df, hi, mid)
    lam = np.where(needs, hi, floor)
    inv = (vec / (eig + lam[..., None])[..., None, :]) @ np.swapaxes(vec, -1, -2)
    inv *= active[..., None, None]
    xy = np.einsum('faip,aik->fapk', X, yy)
    return inv @ xy


def observed_interval(E, y, off, contexts, level=.95):
    E = np.asarray(E, float); y = np.asarray(y, float)
    off = np.asarray(off, int); contexts = np.asarray(contexts, int)
    if y.ndim == 2:
        y = y[..., None]
    n = len(E); groups = np.unique(contexts); C = len(groups)
    sizes = np.array([np.sum(contexts == c) for c in groups])
    if E.shape != (n, 2, 9) or y.shape[:2] != (n, 2) or off.shape != (n,):
        raise ValueError('Require observed E, two executed endpoints and assignments')
    if not np.isfinite(E).all() or not np.isfinite(y).all() or not np.isin(off, [0, 1]).all():
        raise ValueError('Nonfinite input or invalid assignment')
    if len(np.unique(contexts % 3)) != 1 or not np.all(sizes == sizes[0]) or sizes[0] < 2:
        raise ValueError('Require one region with equal allocation >= 2 per context')
    m = int(sizes[0]); w = 1 / n
    pairs = np.array(list(combinations(range(n), 2)), dtype=int)
    exclusions = [(i,) for i in range(n)] + [tuple(ij) for ij in pairs]
    z = normalized_features(E, contexts)
    beta = batched_slopes(z, y, off, contexts, exclusions).mean(axis=1)
    delta = z[:, 0] - z[:, 1]
    correction = np.einsum('ip,ipk->ik', delta, beta[:n])
    A = 1 - 2 * off
    raw = A[:, None] * (y[:, 0] - y[:, 1])
    contrasts = raw - A[:, None] * correction
    base = sum(np.var(contrasts[contexts == c], axis=0, ddof=1) for c in groups) / (C*C*m)
    ii, jj = pairs.T
    double_i = np.einsum('ip,ipk->ik', delta[ii], beta[n:])
    double_j = np.einsum('ip,ipk->ik', delta[jj], beta[n:])
    gamma = (A[ii]*A[jj])[:, None] * (correction[ii]-double_i) * (correction[jj]-double_j)
    factor = np.where(contexts[ii] == contexts[jj], m/(m-1), 1.)
    covariance = 2*w*w*np.sum(factor[:, None]*gamma, axis=0)
    signed = base + covariance
    positive = base + np.maximum(covariance, 0.)
    estimate = contrasts.mean(axis=0)
    half = t.ppf((1+level)/2, C*(m-1))*np.sqrt(positive)
    return dict(estimate=estimate, lower=estimate-half, upper=estimate+half,
                variance_base=base, variance_signed=signed, variance_positive=positive,
                covariance_correction=covariance, correction=correction,
                pair_contrasts=contrasts, raw_estimate=raw.mean(axis=0),
                interval_kind='observed_double_exclusion_t_working_interval', df=C*(m-1))
