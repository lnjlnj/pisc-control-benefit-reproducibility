"""One observed LOPO fit reused for fixed target-weight aggregations."""
from itertools import combinations
import numpy as np
from scipy.stats import t
from observed_intervals_weighted import _integer_labels, _context_weight_array
from observed_intervals import normalized_features, batched_slopes


def fit_primary(E, y, off, contexts):
    E, y = np.asarray(E, float), np.asarray(y, float)
    if E.ndim != 3 or E.shape[1:] != (2, 9):
        raise ValueError('Invalid feature shape')
    n = len(E)
    if y.ndim == 2:
        y = y[..., None]
    if y.ndim != 3 or y.shape[:2] != (n, 2) or not np.isfinite(E).all() or not np.isfinite(y).all():
        raise ValueError('Invalid observed outcomes')
    off = _integer_labels(off, 'off', n, [0, 1])
    contexts = _integer_labels(contexts, 'contexts', n, np.arange(18))
    groups, counts = np.unique(contexts, return_counts=True)
    if len(set(counts.tolist())) != 1 or counts[0] < 2 or len(set((groups % 3).tolist())) != 1:
        raise ValueError('Require equal per-context allocation in one region')
    pairs = np.array(list(combinations(range(n), 2)), int)
    exclusions = [(i,) for i in range(n)]+[tuple(ij) for ij in pairs]
    z = normalized_features(E, contexts)
    beta = batched_slopes(z, y, off, contexts, exclusions).mean(axis=1)
    delta = z[:, 0]-z[:, 1]
    correction = np.einsum('ip,ipk->ik', delta, beta[:n])
    A = 1-2*off
    raw = A[:, None]*(y[:, 0]-y[:, 1])
    contrasts = raw-A[:, None]*correction
    ii, jj = pairs.T
    di = np.einsum('ip,ipk->ik', delta[ii], beta[n:])
    dj = np.einsum('ip,ipk->ik', delta[jj], beta[n:])
    gamma = (A[ii]*A[jj])[:, None]*(correction[ii]-di)*(correction[jj]-dj)
    return dict(contrasts=contrasts, raw=raw, correction=correction, gamma=gamma,
                pairs=pairs, groups=groups, contexts=contexts, m=int(counts[0]))


def aggregate_fit(fit, alpha, level=.95):
    groups, contexts, m = fit['groups'], fit['contexts'], fit['m']
    alpha = _context_weight_array(groups, alpha)
    weights = alpha[np.searchsorted(groups, contexts)]/m
    within = np.stack([np.var(fit['contrasts'][contexts == c], axis=0, ddof=1) for c in groups])
    raw_within = np.stack([np.var(fit['raw'][contexts == c], axis=0, ddof=1) for c in groups])
    base = np.sum(alpha[:, None]**2*within/m, axis=0)
    raw_base = np.sum(alpha[:, None]**2*raw_within/m, axis=0)
    ii, jj = fit['pairs'].T
    factors = np.where(contexts[ii] == contexts[jj], m/(m-1), 1.)
    covariance = 2*np.sum((weights[ii]*weights[jj]*factors)[:, None]*fit['gamma'], axis=0)
    estimate = weights @ fit['contrasts']
    raw_estimate = weights @ fit['raw']
    positive = base+np.maximum(covariance, 0)
    critical = t.ppf((1+level)/2, len(groups)*(m-1))
    return dict(estimate=estimate, lower=estimate-critical*np.sqrt(positive),
        upper=estimate+critical*np.sqrt(positive), variance_base=base,
        variance_signed=base+covariance, variance_positive=positive,
        covariance_correction=covariance, raw_estimate=raw_estimate, raw_variance=raw_base,
        raw_lower=raw_estimate-critical*np.sqrt(raw_base),
        raw_upper=raw_estimate+critical*np.sqrt(raw_base), weights=weights)
