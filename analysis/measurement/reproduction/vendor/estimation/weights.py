"""Observed-feature/assignment-only weights. Never imports an audit module."""
import numpy as np
from estimator import SCALES, _demean, _regularized_inverse, pair_weights
from armwise import representation


def transfer_representation(E, cs, route='raw', scope='source_CD'):
    """Target context means may use unlabeled B; fitted scale/basis uses donors only."""
    if scope == 'adapt_all':
        return representation(E, cs, route)
    train_mask = cs < 12 if scope == 'source_CD' else cs >= 12
    if scope not in ('source_CD', 'local_B'):
        raise ValueError('Unknown training scope')
    blocks = []
    for region in range(3):
        ids = np.flatnonzero(cs % 3 == region)
        if len(ids) == 0:
            continue
        donor = train_mask[ids]
        raw = E[ids].reshape(-1, 9) / SCALES
        centered = _demean(raw, np.repeat(cs[ids], 2))
        fit = centered[np.repeat(donor, 2)]
        if len(fit) < 4:
            continue
        if route == 'raw':
            z = centered / np.maximum(np.sqrt(np.mean(fit ** 2, axis=0)), 1e-8)
        elif route == 'pca':
            _, sv, vt = np.linalg.svd(fit, full_matrices=False)
            if sv @ sv < 1e-16:
                continue
            k = min(3, int(np.searchsorted(np.cumsum(sv ** 2)/(sv @ sv), .95) + 1), int(np.sum(sv > sv[0]*1e-7)))
            z = (centered @ vt[:k].T) / (sv[:k]/np.sqrt(len(fit)))
        else:
            raise ValueError('Unknown representation')
        blocks.append((ids, z.reshape(len(ids), 2, -1)))
    return blocks


def armwise_weights(E, cs, off, route='raw', blocks=None, scope='adapt_all', targets=None):
    """W depends on observed E and other pairs' assignments, never outcomes.

    Adapt_all is exactly the inherited separate-arm formula. Each diagonal pair
    is excluded before both arm regressions. Source_CD forbids every B donor.
    """
    E = np.asarray(E, float); cs = np.asarray(cs, int); off = np.asarray(off, int)
    p = len(E)
    if E.shape != (p, 2, 9) or cs.shape != (p,) or off.shape != (p,) or not np.isfinite(E).all() or not np.isin(off, [0, 1]).all():
        raise ValueError('Invalid visible packet')
    if blocks is None:
        blocks = transfer_representation(E, cs, route, scope)
    allowed = np.ones(p, bool) if scope == 'adapt_all' else cs < 12 if scope == 'source_CD' else cs >= 12
    if scope not in ('adapt_all', 'source_CD', 'local_B'):
        raise ValueError('Invalid scope')
    target = np.ones(p, bool) if targets is None else np.asarray(targets, bool)
    W = np.zeros((p, p, 2))
    for ids, z in blocks:
        for local, i in enumerate(ids):
            if not target[i]:
                continue
            keep = (ids != i) & allowed[ids]
            trainids = ids[keep]
            if len(trainids) < 2:
                continue
            delta = z[local, 0] - z[local, 1]
            for arm in (0, 1):
                endpoints = off[trainids] if arm == 0 else 1-off[trainids]
                train = z[keep][np.arange(len(trainids)), endpoints]
                xr = _demean(train, cs[trainids])
                inv, _, _ = _regularized_inverse(xr.T @ xr, 2.)
                W[i, trainids, endpoints] += .5 * (delta @ inv @ xr.T)
    assert not W[np.arange(p), np.arange(p)].any()
    assert not W[:, ~allowed].any()
    return W


def apply_weights(W, y, off, cs, targets=None):
    """One visible outcome at each endpoint; accepts one controller per call."""
    y = np.asarray(y, float); off = np.asarray(off, int); cs = np.asarray(cs, int)
    p = len(cs)
    if y.shape != (p, 2) or not np.isfinite(y).all():
        raise ValueError('Require exactly one observed Q at each endpoint')
    A = 1-2*off
    correction = np.einsum('ije,je->i', W, y)
    contrast = A*(y[:, 0]-y[:, 1]-correction)
    target = np.ones(p, bool) if targets is None else np.asarray(targets, bool)
    return float(pair_weights(cs[target]) @ contrast[target])
