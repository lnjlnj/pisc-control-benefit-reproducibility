"""Contract checks for observed-only validation estimators; never writes sources."""
from __future__ import annotations

import inspect
import json
import numpy as np
from baseline_estimators import METHODS, _REFERENCE, evaluate_baseline, baseline_weights


def main():
    rng = np.random.default_rng(2026120401)
    contexts = np.repeat(np.arange(0, 18, 3), 3)
    E = rng.normal(size=(18, 2, 9))
    off = rng.integers(0, 2, 18)
    y = rng.normal(size=(18, 2, 3))
    result = {}
    for method in METHODS:
        ref = evaluate_baseline(E, y, off, contexts, method)
        assert np.isfinite(ref["estimate"]).all()
        assert ref["pair_contrasts"].shape == (18, 3)
        assert not np.any(ref["weights"][np.arange(18), np.arange(18)])
        # Endpoint names cannot affect the estimator, including a single donor.
        for ids in [np.array([4]), np.arange(18)]:
            es, ys, os = E.copy(), y.copy(), off.copy()
            es[ids] = es[ids, ::-1]
            ys[ids] = ys[ids, ::-1]
            os[ids] = 1 - os[ids]
            swap = evaluate_baseline(es, ys, os, contexts, method)
            np.testing.assert_allclose(swap["pair_contrasts"], ref["pair_contrasts"], atol=1e-10)
        # The current pair's observed outcomes and assignment cannot train d_hat_i.
        changed = y.copy()
        changed[4] += 1234
        perturbed = evaluate_baseline(E, changed, off, contexts, method)
        np.testing.assert_allclose(perturbed["correction"][4], ref["correction"][4], atol=1e-12)
        flipped = off.copy()
        flipped[4] = 1 - flipped[4]
        np.testing.assert_allclose(baseline_weights(E, flipped, contexts, method)[4], ref["weights"][4], atol=1e-12)
        # Rank deficiency and absent feature information must produce finite answers.
        for es in [np.zeros_like(E), np.repeat(E[:, :, :1], 9, axis=2)]:
            out = evaluate_baseline(es, y, off, contexts, method)
            assert np.isfinite(out["estimate"]).all()
        zero = evaluate_baseline(np.zeros_like(E), y, off, contexts, method)
        raw = evaluate_baseline(E, y, off, contexts, "raw")
        np.testing.assert_allclose(zero["estimate"], raw["estimate"], atol=1e-12)
        # Single-controller and vectorized calls agree exactly up to arithmetic.
        single = evaluate_baseline(E, y[:, :, 1], off, contexts, method)
        np.testing.assert_allclose(single["estimate"], ref["estimate"][1], atol=1e-12)
        # Reordering pairs does not alter the target or fitted corrections.
        order = rng.permutation(18)
        perm = evaluate_baseline(E[order], y[order], off[order], contexts[order], method)
        np.testing.assert_allclose(perm["pair_contrasts"], ref["pair_contrasts"][order], atol=1e-10)
        # Minimal and unbalanced contexts remain finite, using context-balanced weights.
        take = np.array([0, 1, 3, 4, 5])
        small = evaluate_baseline(E[take], y[take], off[take], contexts[take], method)
        assert np.isfinite(small["estimate"]).all()
        result[method] = "passed"
    np.testing.assert_array_equal(
        baseline_weights(E, off, contexts, "primary"),
        _REFERENCE["observed"].weight_matrix(E, off, contexts, "armwise_raw"))
    # Verify the requested public input contract has no truth or label argument.
    assert list(inspect.signature(evaluate_baseline).parameters) == ["E", "y", "off", "contexts", "method"]
    result["primary_legacy_weight_parity"] = "exact"
    result["public_input_contract"] = "observed records only"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
