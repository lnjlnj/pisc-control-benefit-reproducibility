"""Prespecified raw interval and interval-center reporting extension.

Does not change the main validation's estimators, seeds, calibration or files.
The original calibration has already been frozen; truth is used only to score.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import norm, t

from replay_data import load_bank, draw, reference_target, ORIGINAL

ROOT = Path(__file__).resolve().parents[1]
SCOPES = ['rear', 'middle', 'front']
CONTROLLERS = ['BPC', 'SMC', 'PIB']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extension_protocol():
    main_path = ROOT / 'protocol' / 'observed_validation.json'
    main = json.loads(main_path.read_text())
    dependencies = [Path(__file__), ROOT / 'src' / 'replay_data.py', main_path]
    dependencies += [ORIGINAL / f'results/{s}/frozen_calibration.json' for s in SCOPES]
    plan = dict(
        version=1, date='2026-12-04', extension='raw_intervals_and_center_reporting',
        count=main['count'], seed=main['seed'], phase=main['phase'],
        scopes=main['scopes'], scenarios=main['scenarios'],
        raw_interval='mean(A*(y0-y1)) +/- t(.975,12)*sqrt(sum_c(var(R_c,ddof=1)/3)/36)',
        raw_calibration='Frozen original raw design constants for design; frozen original raw joint constants for every other scenario.',
        comparisons='Paired same-replay width and coverage differences; no tuning or changed algorithm.',
        center='Arithmetic midpoint of each interval, distinct from the uncentered point estimate and from the bias-corrected point alone.',
        theory='Descriptive computational validation; no added coverage theorem. Shared reference errors remain stress cases.',
        hashes={str(p): sha(p) for p in dependencies})
    destination = ROOT / 'protocol' / 'raw_interval_extension.json'
    if destination.exists():
        if json.loads(destination.read_text()) != plan:
            raise RuntimeError('Raw extension protocol changed; do not overwrite it.')
    else:
        destination.write_text(json.dumps(plan, indent=2) + '\n', encoding='utf-8')
    return plan


def wilson(k, n):
    z = norm.ppf(.975)
    p = k/n
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return center-half, center+half


def summary(frame):
    rows = []
    for keys, group in frame.groupby(['scope', 'scenario', 'controller', 'rule'], sort=False):
        error = group.estimate_m - group.truth_m
        center_error = (group.lower_m + group.upper_m)/2 - group.truth_m
        covered = (group.lower_m <= group.truth_m) & (group.truth_m <= group.upper_m)
        lo, hi = wilson(int(covered.sum()), len(group))
        rows.append(dict(zip(['scope', 'scenario', 'controller', 'rule'], keys)) | dict(
            n=len(group), point_bias_cm=100*error.mean(),
            point_rmse_cm=100*np.sqrt(np.mean(error**2)),
            interval_center_bias_cm=100*center_error.mean(),
            interval_center_rmse_cm=100*np.sqrt(np.mean(center_error**2)),
            coverage=covered.mean(), coverage_mc_low=lo, coverage_mc_high=hi,
            width_cm=100*(group.upper_m-group.lower_m).mean(),
            truth_below_interval_fraction=(group.truth_m < group.lower_m).mean(),
            truth_above_interval_fraction=(group.truth_m > group.upper_m).mean()))
    return pd.DataFrame(rows)


def generate_raw(plan):
    bank = load_bank()
    frames = []
    for scope in plan['scopes']:
        destination = ROOT / 'results' / scope / 'raw_interval_replays.csv'
        destination.parent.mkdir(exist_ok=True)
        if destination.exists():
            existing = pd.read_csv(destination)
            expected = plan['count']*len(plan['scenarios'])*len(CONTROLLERS)*2
            if len(existing) != expected:
                raise RuntimeError(f'Incomplete raw cache: {destination}')
            frames.append(existing)
            continue
        truth = reference_target(bank, scope)
        cal = json.loads((ORIGINAL/f'results/{scope}/frozen_calibration.json').read_text())['calibrations']
        rows = []
        for b in range(plan['count']):
            packets = draw(bank, scope, b, seed=plan['seed'], phase=plan['phase'])
            for scenario in plan['scenarios']:
                p = packets[scenario]
                y, off, contexts = p['y'], p['off'], p['contexts']
                R = (1-2*off)[:, None]*(y[:, 0]-y[:, 1])
                groups = np.unique(contexts)
                C = len(groups)
                m = len(R)//C
                variance = sum(np.var(R[contexts == c], axis=0, ddof=1) for c in groups)/(C*C*m)
                se = np.sqrt(variance)
                estimate = R.mean(axis=0)
                half = t.ppf(.975, C*(m-1))*se
                frozen = cal['design' if scenario == 'design' else 'joint']['raw']
                bias = np.array(frozen['bias_m'])
                rules = {
                    'raw_context_t': (estimate-half, estimate+half),
                    'raw_original_frozen_simulation_calibration': (
                        estimate-bias-se*np.array(frozen['upper_score']),
                        estimate-bias-se*np.array(frozen['lower_score']))}
                for rule, (lo, hi) in rules.items():
                    for j, controller in enumerate(CONTROLLERS):
                        rows.append(dict(scope=scope, scenario=scenario, rule=rule,
                            replay=b, controller=controller, estimate_m=estimate[j],
                            truth_m=truth[j], lower_m=lo[j], upper_m=hi[j],
                            covered=lo[j] <= truth[j] <= hi[j], base_variance=variance[j]))
            if (b+1) % 256 == 0:
                print('raw', scope, b+1, plan['count'], flush=True)
        frame = pd.DataFrame(rows)
        frame.to_csv(destination, index=False)
        frames.append(frame)
    raw = pd.concat(frames, ignore_index=True)
    summary(raw).to_csv(ROOT/'results/raw_interval_summary.csv', index=False)
    return raw


def derive_comparisons(plan, raw):
    primary_paths = [ROOT/f'results/{s}/interval_replays.csv' for s in plan['scopes']]
    if not all(p.exists() for p in primary_paths):
        print('Raw summaries complete; primary replay files not all available. Run --summaries-only after completion.', flush=True)
        return
    primary = pd.concat([pd.read_csv(p) for p in primary_paths], ignore_index=True)
    summary(primary).to_csv(ROOT/'results/primary_interval_center_summary.csv', index=False)
    mapping = {
        'double_exclusion_t': 'raw_context_t',
        'context_t_diagnostic': 'raw_context_t',
        'original_frozen_simulation_calibration': 'raw_original_frozen_simulation_calibration'}
    rows = []
    for keys, group in primary.groupby(['scope', 'scenario', 'controller', 'rule'], sort=False):
        scope, scenario, controller, rule = keys
        comparator = raw[(raw.scope == scope) & (raw.scenario == scenario) &
                         (raw.controller == controller) & (raw.rule == mapping[rule])]
        paired = group.merge(comparator, on=['scope', 'scenario', 'controller', 'replay'],
                             suffixes=('_primary', '_raw'), validate='one_to_one')
        if len(paired) != plan['count']:
            raise RuntimeError(f'Incomplete paired width comparison: {keys}')
        if np.max(abs(paired.truth_m_primary-paired.truth_m_raw)) > 1e-12:
            raise RuntimeError('Targets differ in paired comparison')
        wp = 100*(paired.upper_m_primary-paired.lower_m_primary)
        wr = 100*(paired.upper_m_raw-paired.lower_m_raw)
        delta = wp-wr
        mean_delta = delta.mean()
        mc_se = delta.std(ddof=1)/np.sqrt(len(delta))
        coverage_primary = ((paired.lower_m_primary <= paired.truth_m_primary) &
                            (paired.truth_m_primary <= paired.upper_m_primary)).astype(float)
        coverage_raw = ((paired.lower_m_raw <= paired.truth_m_raw) &
                        (paired.truth_m_raw <= paired.upper_m_raw)).astype(float)
        dc = coverage_primary-coverage_raw
        dcse = dc.std(ddof=1)/np.sqrt(len(dc))
        rows.append(dict(scope=scope, scenario=scenario, controller=controller,
            primary_rule=rule, raw_rule=mapping[rule], n=len(paired),
            primary_width_cm=wp.mean(), raw_width_cm=wr.mean(),
            width_difference_cm=mean_delta,
            width_difference_mc_low_cm=mean_delta-1.96*mc_se,
            width_difference_mc_high_cm=mean_delta+1.96*mc_se,
            width_reduction_percent=100*(1-wp.mean()/wr.mean()),
            primary_coverage=coverage_primary.mean(), raw_coverage=coverage_raw.mean(),
            coverage_difference=dc.mean(), coverage_difference_mc_low=dc.mean()-1.96*dcse,
            coverage_difference_mc_high=dc.mean()+1.96*dcse))
    pd.DataFrame(rows).to_csv(ROOT/'results/paired_interval_comparison.csv', index=False)
    files = primary_paths+[ROOT/f'results/{s}/raw_interval_replays.csv' for s in plan['scopes']]
    provenance = dict(extension_protocol_sha256=sha(ROOT/'protocol/raw_interval_extension.json'),
                      input_hashes={str(p): sha(p) for p in files},
                      statement='Only derived reports; primary replay files and algorithms unchanged.')
    (ROOT/'results/raw_interval_derived_provenance.json').write_text(
        json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    print('Paired raw comparisons and primary interval-center summaries complete.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--summaries-only', action='store_true')
    args = parser.parse_args()
    plan = extension_protocol()
    if args.summaries_only:
        raw = pd.concat([pd.read_csv(ROOT/f'results/{s}/raw_interval_replays.csv')
                         for s in plan['scopes']], ignore_index=True)
    else:
        raw = generate_raw(plan)
    derive_comparisons(plan, raw)
