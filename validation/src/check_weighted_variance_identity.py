"""Independent finite enumeration for fixed unequal context weights."""
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from observed_intervals import observed_interval as original_interval
from observed_intervals_weighted import observed_interval
from replay_data import draw, load_bank


def exhaustive(C, N, m, alpha, seed):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(C, N, 2, 9))
    x0, x1, x2 = E[..., 0], E[..., 1], E[..., 2]
    y0 = 4 + np.arange(C)[:, None, None] + .9*x0 + .5*x1**2 + .3*x2
    y1 = y0 - (.8+.3*x0+.2*x2**2) + .2*np.cos(x1)
    tau = (y0-y1).mean(axis=-1)
    contexts = np.repeat(3*np.arange(C), m)
    estimates, signed, positive = [], [], []
    assignment_patterns = list(product((0, 1), repeat=C*m))
    for picks in product(list(combinations(range(N), m)), repeat=C):
        indices = [(c, i) for c, chosen in enumerate(picks) for i in chosen]
        f = np.array([E[c, i] for c, i in indices])
        q0 = np.array([y0[c, i] for c, i in indices])
        q1 = np.array([y1[c, i] for c, i in indices])
        for pattern in assignment_patterns:
            off = np.array(pattern)
            y = np.where(np.arange(2)[None, :] == off[:, None], q0, q1)
            result = observed_interval(f, y, off, contexts, context_weights=alpha)
            estimates.append(result['estimate'][0])
            signed.append(result['variance_signed'][0])
            positive.append(result['variance_positive'][0])
    truth = np.asarray(alpha) @ tau.mean(axis=1)
    variance = np.var(estimates)
    excess = np.sum(np.asarray(alpha)**2*np.var(tau, axis=1, ddof=1)/N)
    discrepancy = abs(np.mean(signed)-variance-excess)
    result = dict(C=C, N=N, m=m, alpha=list(alpha), designs=len(estimates),
        mean_estimate=float(np.mean(estimates)), target=float(truth),
        empirical_variance=float(variance), mean_signed_variance=float(np.mean(signed)),
        mean_positive_variance=float(np.mean(positive)), derived_excess=float(excess),
        identity_absolute_error=float(discrepancy),
        negative_signed_fraction=float(np.mean(np.asarray(signed) < 0)))
    assert discrepancy < 1e-10, result
    assert abs(np.mean(estimates)-truth) < 1e-10, result
    assert np.mean(positive) >= np.mean(signed)-1e-12, result
    assert np.min(positive) >= -1e-14, result
    return result


def real_equivalence_and_labels():
    bank = load_bank()
    max_error = 0.
    for scope in ['rear', 'middle', 'front']:
        packets = draw(bank, scope, 52, seed=2026120401, phase=1)
        for scenario in ['design', 'joint']:
            packet = packets[scenario]
            old = original_interval(**packet)
            new = observed_interval(**packet)
            for name in ['estimate', 'lower', 'upper', 'variance_base', 'variance_signed',
                         'variance_positive', 'covariance_correction', 'correction',
                         'pair_contrasts', 'raw_estimate']:
                max_error = max(max_error, float(np.max(abs(old[name]-new[name]))))
            groups = np.unique(packet['contexts'])
            alpha = np.array([2/9 if (c//3) % 2 else 1/9 for c in groups])
            a = observed_interval(**packet, context_weights=alpha)
            b = observed_interval(**packet, context_weights=dict(zip(groups.tolist(), alpha.tolist())))
            assert np.array_equal(a['estimate'], b['estimate'])
    assert max_error < 1e-11, max_error
    packet = draw(bank, 'rear', 0, seed=2026120401, phase=1)['design']
    invalid = []
    for field, replacement in [
        ('off', packet['off'].astype(float)+.5),
        ('off', packet['off'].astype(str)),
        ('off', packet['off'].astype(bool)),
        ('contexts', packet['contexts'].astype(float)+.2),
        ('contexts', packet['contexts'].astype(str)),
        ('contexts', np.full(len(packet['contexts']), np.nan)),
    ]:
        bad = dict(packet)
        bad[field] = replacement
        try:
            observed_interval(**bad)
        except ValueError:
            invalid.append(field + ':' + str(replacement.dtype))
        else:
            raise AssertionError('Malformed labels accepted: '+field)
    for weights in [[1]*6, [-1, .4, .4, .4, .4, .4], [np.nan]*6,
                    {0: 1.}, {str(c): 1/6 for c in np.unique(packet['contexts'])},
                    [.5, .5]]:
        try:
            observed_interval(**packet, context_weights=weights)
        except ValueError:
            invalid.append('invalid weights')
        else:
            raise AssertionError('Malformed weights accepted')
    # Integral floats are valid labels; fractional values are never truncated.
    float_packet = dict(packet)
    float_packet['off'] = packet['off'].astype(float)
    float_packet['contexts'] = packet['contexts'].astype(float)
    assert np.array_equal(observed_interval(**packet)['estimate'],
                          observed_interval(**float_packet)['estimate'])
    return dict(default_vs_frozen_max_absolute_error=max_error,
                malformed_input_cases_rejected=len(invalid),
                array_mapping_weights_equal=True, integral_float_labels_accepted=True)


if __name__ == '__main__':
    result = dict(status='passed', enumeration=[
        exhaustive(2, 3, 2, [.2, .8], 202612041),
        exhaustive(2, 4, 3, [.73, .27], 202612042),
        exhaustive(2, 3, 2, [0., 1.], 202612043)],
        interface_checks=real_equivalence_and_labels(),
        scope='Variance expectation identity and implementation checks only; no confidence coverage theorem.')
    output = Path(__file__).resolve().parents[1]/'results/weighted_variance_identity_check.json'
    output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
