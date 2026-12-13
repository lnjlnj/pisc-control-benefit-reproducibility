"""Exhaustive algebra check for the observed stratified LOPO variance.

Independent synthetic check: never reads an experimental library or its results.
The estimator functions accept executed outcomes only. Potential outcomes
appear solely in the synthetic experiment/scoring harness.
"""
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np


def feature_transform(features, contexts):
    z = features.copy()
    for c in np.unique(contexts):
        mask = contexts == c
        z[mask] -= z[mask].mean(axis=(0, 1))
    return z / np.maximum(np.sqrt(np.mean(z * z, axis=(0, 1))), 1e-8)


def excluded_predictions(z, y, off_endpoint, contexts, excluded, targets):
    """Armwise ridge; scaling is feature-only, fitting excludes full pairs."""
    keep = np.array([i not in excluded for i in range(len(z))])
    selected = np.flatnonzero(keep)
    betas = []
    for arm in (0, 1):
        ep = off_endpoint[selected] if arm == 0 else 1 - off_endpoint[selected]
        x = z[selected, ep].copy()
        response = y[selected, ep]
        for c in np.unique(contexts[selected]):
            same = contexts[selected] == c
            x[same] -= x[same].mean(axis=0)
        gram = x.T @ x
        maxeig = np.linalg.eigvalsh(gram)[-1]
        if maxeig < 1e-14:
            beta = np.zeros(z.shape[-1])
        else:
            # A training-feature-only ridge rule. The theorem applies to any
            # assignment-excluded rule, not only the study's effective-df rule.
            lam = 0.4 * maxeig
            beta = np.linalg.solve(gram + lam * np.eye(gram.shape[0]), x.T @ response)
        betas.append(beta)
    delta = z[np.asarray(targets), 0] - z[np.asarray(targets), 1]
    return 0.5 * delta @ (betas[0] + betas[1])


def observed_variance(features, y, off_endpoint, contexts):
    n = len(features)
    C = len(np.unique(contexts))
    m = n // C
    z = feature_transform(features, contexts)
    A = 1 - 2 * off_endpoint
    d_hat = np.array([
        excluded_predictions(z, y, off_endpoint, contexts, {i}, [i])[0]
        for i in range(n)
    ])
    contrasts = A * (y[:, 0] - y[:, 1]) - A * d_hat
    V0 = sum(np.var(contrasts[contexts == c], ddof=1)
             for c in np.unique(contexts)) / (C * C * m)
    gamma_hat = np.zeros((n, n))
    K = 0.0
    for i, j in combinations(range(n), 2):
        double = excluded_predictions(z, y, off_endpoint, contexts, {i, j}, [i, j])
        gh = A[i] * A[j] * (d_hat[i] - double[0]) * (d_hat[j] - double[1])
        gamma_hat[i, j] = gamma_hat[j, i] = gh
        coefficient = m / (m - 1) if contexts[i] == contexts[j] else 1.0
        K += 2.0 / n**2 * coefficient * gh
    return contrasts, V0 + K, V0 + max(0.0, K), gamma_hat


def exhaustive_check(C, N, m, seed):
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(C, N, 2, 3))
    c_offset = np.arange(C)[:, None, None]
    x0, x1, x2 = (features[..., q] for q in range(3))
    off_truth = 4.0 + c_offset + 0.9 * x0 + 0.5 * x1**2 + 0.3 * x2
    on_truth = off_truth - (0.8 + 0.3 * x0 + 0.2 * x2**2) + 0.2 * np.cos(x1)
    tau = np.mean(off_truth - on_truth, axis=-1)
    contexts = np.repeat(np.arange(C), m)
    estimates, variances, positives = [], [], []
    max_cov_error = 0.0
    max_mean_error = 0.0
    assignments = list(product((0, 1), repeat=C * m))
    for picks in product(list(combinations(range(N), m)), repeat=C):
        locs = [(c, i) for c, chosen in enumerate(picks) for i in chosen]
        f = np.array([features[c, i] for c, i in locs])
        y0 = np.array([off_truth[c, i] for c, i in locs])
        y1 = np.array([on_truth[c, i] for c, i in locs])
        tau_selected = np.array([tau[c, i] for c, i in locs])
        local_contrasts, local_gammas = [], []
        for pattern in assignments:
            off_endpoint = np.array(pattern)
            # Only the assigned branch is passed into the estimator.
            y = np.where(np.arange(2)[None, :] == off_endpoint[:, None], y0, y1)
            contrasts, V, Vplus, gh = observed_variance(f, y, off_endpoint, contexts)
            estimates.append(contrasts.mean())
            variances.append(V)
            positives.append(Vplus)
            local_contrasts.append(contrasts)
            local_gammas.append(gh)
        zz = np.asarray(local_contrasts)
        actual_covariance = np.cov(zz, rowvar=False, ddof=0)
        mean_gamma = np.mean(local_gammas, axis=0)
        offdiag = ~np.eye(C * m, dtype=bool)
        max_cov_error = max(max_cov_error, np.max(np.abs(
            actual_covariance[offdiag] - mean_gamma[offdiag])))
        max_mean_error = max(max_mean_error, np.max(np.abs(zz.mean(axis=0) - tau_selected)))
    true_variance = float(np.var(estimates))
    mean_V = float(np.mean(variances))
    expected_excess = float(np.var(tau, axis=1, ddof=1).sum() / (C * C * N))
    identity_error = abs(mean_V - true_variance - expected_excess)
    result = dict(
        C=C, N=N, m=m, exhaustive_designs=len(estimates),
        estimate_mean=float(np.mean(estimates)), target=float(tau.mean()),
        true_variance=true_variance, mean_signed_variance=mean_V,
        mean_positive_variance=float(np.mean(positives)),
        observed_excess=mean_V - true_variance, derived_excess=expected_excess,
        variance_identity_absolute_error=identity_error,
        maximum_pair_covariance_absolute_error=float(max_cov_error),
        maximum_conditional_pair_mean_absolute_error=float(max_mean_error),
        signed_negative_fraction=float(np.mean(np.asarray(variances) < 0)),
        positive_negative_count=int(np.sum(np.asarray(positives) < -1e-14)),
    )
    assert identity_error < 1e-10, result
    assert max_cov_error < 1e-10, result
    assert max_mean_error < 1e-10, result
    assert abs(np.mean(estimates) - tau.mean()) < 1e-10, result
    assert np.mean(positives) >= mean_V - 1e-12, result
    assert np.min(positives) >= -1e-14, result
    return result


if __name__ == '__main__':
    checks = [exhaustive_check(2, 3, 2, 20261204),
              exhaustive_check(2, 4, 3, 20261205)]
    report = dict(status='passed', checks=checks,
                  scope='Exact finite enumeration of assignment-excluded armwise ridge; not a confidence coverage theorem.')
    output = Path(__file__).resolve().parents[1] / 'results' / 'variance_identity_check.json'
    output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))
