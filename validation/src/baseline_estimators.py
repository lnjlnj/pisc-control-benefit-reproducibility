"""Observed-record-only estimators for context-balanced validation.

All methods estimate the same context-balanced mean using the same observed
outcomes. Context IDs retain the original convention: ``context % 3`` is the
impact region. No reference outcomes, collision inputs, or scoring targets are
accepted. These are implementation comparisons, not implementations of a newly
claimed statistical method or of the published paired fixed-effect adjustment.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import numpy as np

METHODS = (
    "raw", "primary", "common_slope", "direct_difference", "first_window",
    "no_regional_normalization",
)
REFERENCE_ROOT = (Path(__file__).resolve().parents[2] / "analysis" /
               "measurement" / "reproduction")


def _load_reference():
    """Load the frozen source without changing existing import bindings or files."""
    names = ("estimator", "armwise", "weights")
    saved = {name: sys.modules.get(name) for name in names}
    old_path = sys.path[:]
    old_bytecode = sys.dont_write_bytecode
    loaded = {}
    try:
        sys.dont_write_bytecode = True
        for name in names:
            path = REFERENCE_ROOT / "vendor" / "estimation" / f"{name}.py"
            spec = importlib.util.spec_from_file_location(f"_shared_estimation_{name}", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            loaded[name] = module
        path = REFERENCE_ROOT / "vendor" / "observed_estimate.py"
        spec = importlib.util.spec_from_file_location("_shared_estimation_observed", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        loaded["observed"] = module
    finally:
        sys.path[:] = old_path
        sys.dont_write_bytecode = old_bytecode
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous
    return loaded


_REFERENCE = _load_reference()
_demean = _REFERENCE["estimator"]._demean
_regularized_inverse = _REFERENCE["estimator"]._regularized_inverse
_pair_weights = _REFERENCE["estimator"].pair_weights
_SCALES = _REFERENCE["estimator"].SCALES.copy()


def _validate_design(E, off, contexts):
    E = np.asarray(E, dtype=float)
    off = np.asarray(off)
    contexts = np.asarray(contexts)
    n = len(E)
    if E.shape != (n, 2, 9) or n == 0:
        raise ValueError("E must have shape (number of pairs, 2, 9)")
    if not np.isfinite(E).all():
        raise ValueError("E contains nonfinite values")
    if off.shape != (n,) or not np.isin(off, [0, 1]).all():
        raise ValueError("off must identify the observed OFF endpoint, 0 or 1")
    if (contexts.shape != (n,) or not np.isfinite(contexts).all() or
            not np.equal(contexts, np.floor(contexts)).all() or
            not np.isin(contexts, np.arange(18)).all()):
        raise ValueError("contexts must use the original integer IDs 0 through 17")
    return E, off.astype(int), contexts.astype(int)


def _blocks(E, contexts, regional_normalization=True):
    """Preserve the primary method's context centering and visible-feature scope."""
    blocks = []
    for region in range(3):
        ids = np.flatnonzero(contexts % 3 == region)
        if len(ids) < 3:
            continue
        centered = _demean(E[ids].reshape(-1, 9) / _SCALES,
                           np.repeat(contexts[ids], 2))
        if regional_normalization:
            centered = centered / np.maximum(
                np.sqrt(np.mean(centered ** 2, axis=0)), 1e-8)
        blocks.append((ids, centered.reshape(len(ids), 2, 9)))
    return blocks


def baseline_weights(E, off, contexts, method="primary"):
    """Return W[i,j,e] predicting the unsigned-endpoint mismatch d_i.

    W uses only visible pre-control features and donor assignments. W[i,i,:]
    is zero, and changing off[i] leaves W[i] unchanged. The direct-difference
    model regresses R_j on A_j * (z_j0-z_j1), with context intercepts. The
    common-slope model regresses endpoint outcomes on features, using separate
    context-by-arm intercepts and one shared slope. Both use the primary
    feature-only ridge rule (target effective degrees of freedom = 2).
    """
    E, off, contexts = _validate_design(E, off, contexts)
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {METHODS}")
    n = len(E)
    if method == "raw":
        return np.zeros((n, n, 2))
    if method == "primary":
        return _REFERENCE["observed"].weight_matrix(E, off, contexts, "armwise_raw")
    if method == "first_window":
        first = E.copy()
        first[:, :, 3:] = 0.0
        return _REFERENCE["observed"].weight_matrix(first, off, contexts, "armwise_raw")
    if method == "no_regional_normalization":
        return _REFERENCE["weights"].armwise_weights(
            E, contexts, off, route="raw",
            blocks=_blocks(E, contexts, regional_normalization=False))

    W = np.zeros((n, n, 2))
    for ids, z in _blocks(E, contexts):
        for local, i in enumerate(ids):
            keep = ids != i
            donors = ids[keep]
            if len(donors) < 2:
                continue
            delta = z[local, 0] - z[local, 1]
            if method == "common_slope":
                train = z[keep].reshape(-1, 9)
                # Arm 0 is OFF. Remove independent context-by-arm intercepts.
                arm = (np.arange(2)[None, :] != off[donors, None]).astype(int)
                groups = (2 * contexts[donors, None] + arm).reshape(-1)
                xr = _demean(train, groups)
                inv, _, _ = _regularized_inverse(xr.T @ xr, 2.0)
                W[i, donors, :] = (delta @ inv @ xr.T).reshape(-1, 2)
            else:  # direct_difference
                assignments = 1 - 2 * off[donors]
                train = assignments[:, None] * (z[keep, 0] - z[keep, 1])
                xr = _demean(train, contexts[donors])
                inv, _, _ = _regularized_inverse(xr.T @ xr, 2.0)
                # R_j = A_j(y_j0-y_j1); store its linear endpoint weights.
                h = (delta @ inv @ xr.T) * assignments
                W[i, donors, 0] = h
                W[i, donors, 1] = -h
    if np.any(W[np.arange(n), np.arange(n)]):
        raise AssertionError("Current-pair outcomes leaked into their correction")
    return W


def evaluate_baseline(E, y, off, contexts, method="primary"):
    """Compute an estimate, corrected pair contrasts and mismatch predictions.

    y is (pairs, 2) or (pairs, 2, controllers). For the former, estimate is a
    float and pair_contrasts/correction have shape (pairs,). For the latter,
    estimate has shape (controllers,) and contrasts/correction are
    (pairs, controllers). weights always has shape (pairs, pairs, 2).
    ``correction`` is d_hat, before multiplication by assignment A_i.
    """
    E, off, contexts = _validate_design(E, off, contexts)
    y = np.asarray(y, dtype=float)
    n = len(E)
    if y.ndim not in (2, 3) or y.shape[:2] != (n, 2):
        raise ValueError("y must contain one executed outcome per endpoint")
    if not np.isfinite(y).all():
        raise ValueError("y contains nonfinite values")
    scalar = y.ndim == 2
    if scalar:
        y = y[:, :, None]
    W = baseline_weights(E, off, contexts, method)
    correction = np.einsum("ije,jec->ic", W, y)
    pair_contrasts = (1 - 2 * off)[:, None] * (y[:, 0] - y[:, 1] - correction)
    estimate = _pair_weights(contexts) @ pair_contrasts
    return {
        "estimate": float(estimate[0]) if scalar else estimate,
        "pair_contrasts": pair_contrasts[:, 0] if scalar else pair_contrasts,
        "correction": correction[:, 0] if scalar else correction,
        "weights": W,
    }
