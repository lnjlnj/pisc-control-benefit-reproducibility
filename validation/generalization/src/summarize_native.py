"""Complete-attempt summaries for the prespecified native-library validation.

No estimator, calibration, truth construction or tuning lives in this module.
Unconditional performance is reported only when every attempted replay in a
group is evaluable. Clearly labelled conditional summaries retain diagnostic
information without silently discarding failed or unidentified attempts.
"""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

SUCCESS = {'ok', 'success', 'identified_full_rank', 'identified_rank_deficient'}
SCOPES = ['rear', 'middle', 'front']
BASE_KEYS = ['scope', 'scenario', 'mixture', 'controller', 'metric', 'unit']


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _finite(series):
    return np.isfinite(pd.to_numeric(series, errors='coerce').to_numpy(dtype=float))


def _identified(series):
    def convert(value):
        if pd.isna(value):
            return False
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if str(value).strip().lower() in {'true', '1', '1.0'}:
            return True
        if str(value).strip().lower() in {'false', '0', '0.0'}:
            return False
        raise ValueError(f'Unsupported identified flag: {value!r}')
    return np.array([convert(value) for value in series], dtype=bool)


def _success(frame):
    return frame.status.fillna('').astype(str).isin(SUCCESS).to_numpy()


def _point_valid(frame):
    return (_success(frame) & _identified(frame.identified)
            & _finite(frame.estimate) & _finite(frame.truth))


def _wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(.975)
    p = k/n
    denominator = 1+z*z/n
    center = (p+z*z/(2*n))/denominator
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
    return center-half, center+half


def _error_stats(error):
    error = np.asarray(error, dtype=float)
    if len(error) == 0:
        return dict(bias=np.nan, rmse=np.nan, abs_error_p99=np.nan, abs_error_max=np.nan)
    return dict(bias=float(error.mean()), rmse=float(np.sqrt(np.mean(error**2))),
                abs_error_p99=float(np.quantile(abs(error), .99)),
                abs_error_max=float(np.max(abs(error))))


def _statuses(frame):
    return json.dumps(frame.status.fillna('<missing>').astype(str).value_counts().to_dict(),
                      sort_keys=True, separators=(',', ':'))


def _centimeter_columns(row, names):
    is_lateral = row['metric'] == 'lateral_deviation' and row['unit'] == 'm'
    for name in names:
        row[name+'_cm'] = 100*row[name] if is_lateral else np.nan
    return row


def _validate_attempt_keys(frame, kind, scope):
    if len(frame) == 0:
        raise ValueError(f'Empty {kind} data for {scope}')
    if set(frame.scope) != {scope}:
        raise ValueError(f'Incorrect scope in {kind} data for {scope}')
    group_keys = BASE_KEYS + [kind]
    if frame.duplicated(group_keys+['replay']).any():
        raise ValueError(f'Duplicate replay key in {scope} {kind}')
    universe = set(frame.replay.tolist())
    for keys, group in frame.groupby(group_keys, dropna=False, sort=False):
        if set(group.replay.tolist()) != universe:
            raise ValueError(f'Missing attempted replay rows: {scope}, {keys}')


def interval_summary(frame):
    rows = []
    for keys, group in frame.groupby(BASE_KEYS+['rule'], sort=False, dropna=False):
        n = len(group)
        truth_finite = _finite(group.truth)
        estimate_finite = _finite(group.estimate)
        bounds_valid = (_finite(group.lower) & _finite(group.upper)
                        & (group.lower.to_numpy() <= group.upper.to_numpy()))
        good = _success(group) & truth_finite & estimate_finite & bounds_valid
        complete = bool(good.all())
        selected = group.loc[good]
        point = _error_stats(selected.estimate-selected.truth)
        center = _error_stats((selected.lower+selected.upper)/2-selected.truth)
        coverage = ((selected.lower <= selected.truth) & (selected.truth <= selected.upper))
        low, high = _wilson(int(coverage.sum()), len(selected))
        conditional = dict(bias=point['bias'], rmse=point['rmse'],
            interval_center_bias=center['bias'], interval_center_rmse=center['rmse'],
            coverage=float(coverage.mean()) if len(selected) else np.nan,
            coverage_mc_low=low, coverage_mc_high=high,
            width=float((selected.upper-selected.lower).mean()) if len(selected) else np.nan,
            truth_below_interval_fraction=float((selected.truth < selected.lower).mean()) if len(selected) else np.nan,
            truth_above_interval_fraction=float((selected.truth > selected.upper).mean()) if len(selected) else np.nan)
        row = dict(zip(BASE_KEYS+['rule'], keys)) | dict(
            n_attempted=n, n_evaluable=int(good.sum()), n_failed_or_unscorable=int((~good).sum()),
            n_target_missing=int((~truth_finite).sum()),
            n_estimate_nonfinite=int((~estimate_finite).sum()),
            n_interval_missing_or_invalid=int((~bounds_valid).sum()),
            n_status_failed=int((~_success(group)).sum()), complete=complete,
            status_counts_json=_statuses(group))
        row.update({name: value if complete else np.nan for name, value in conditional.items()})
        row.update({'conditional_'+name: value for name, value in conditional.items()})
        # This alternative counts an interval-construction failure as noncoverage,
        # but is undefined if even one physical scoring target is unavailable.
        all_attempt_coverage = int(coverage.sum())/n if truth_finite.all() else np.nan
        alow, ahigh = _wilson(int(coverage.sum()), n) if truth_finite.all() else (np.nan, np.nan)
        row.update(coverage_all_attempts_as_failure=all_attempt_coverage,
                   coverage_all_attempts_mc_low=alow, coverage_all_attempts_mc_high=ahigh)
        if 'variance_signed' in group:
            signed = pd.to_numeric(group.variance_signed, errors='coerce')
            row['conditional_negative_signed_variance_fraction'] = float((signed[good] < 0).mean()) if good.any() else np.nan
        if 'covariance_correction' in group:
            correction = pd.to_numeric(group.covariance_correction, errors='coerce')
            row['conditional_nonpositive_covariance_fraction'] = float((correction[good] <= 0).mean()) if good.any() else np.nan
        rows.append(_centimeter_columns(row, [
            'bias', 'rmse', 'interval_center_bias', 'interval_center_rmse', 'width',
            'conditional_bias', 'conditional_rmse', 'conditional_interval_center_bias',
            'conditional_interval_center_rmse', 'conditional_width']))
    return pd.DataFrame(rows)


def point_summary(frame):
    rows = []
    for keys, group in frame.groupby(BASE_KEYS+['method'], sort=False, dropna=False):
        good = _point_valid(group)
        complete = bool(good.all())
        stats = _error_stats(group.loc[good, 'estimate']-group.loc[good, 'truth'])
        row = dict(zip(BASE_KEYS+['method'], keys)) | dict(
            n_attempted=len(group), n_evaluable=int(good.sum()),
            n_failed_or_unscorable=int((~good).sum()),
            n_target_missing=int((~_finite(group.truth)).sum()),
            n_estimate_nonfinite=int((~_finite(group.estimate)).sum()),
            n_unidentified=int((~_identified(group.identified)).sum()),
            n_status_failed=int((~_success(group)).sum()), complete=complete,
            status_counts_json=_statuses(group))
        row.update({name: value if complete else np.nan for name, value in stats.items()})
        row.update({'conditional_'+name: value for name, value in stats.items()})
        rank = pd.to_numeric(group['rank'], errors='coerce').dropna()
        condition = pd.to_numeric(group['condition'], errors='coerce').dropna()
        row.update(rank_min=float(rank.min()) if len(rank) else np.nan,
                   rank_max=float(rank.max()) if len(rank) else np.nan,
                   condition_median=float(condition.median()) if len(condition) else np.nan,
                   condition_max=float(condition.max()) if len(condition) else np.nan,
                   weighted_pfe_extension=bool(_identified(group.weighted_pfe_extension).any()))
        rows.append(_centimeter_columns(row, [
            'bias', 'rmse', 'abs_error_p99', 'abs_error_max',
            'conditional_bias', 'conditional_rmse',
            'conditional_abs_error_p99', 'conditional_abs_error_max']))
    return pd.DataFrame(rows)


def paired_mse_summary(frame):
    rows = []
    primary = frame[frame.method == 'primary']
    for keys, group in frame.groupby(BASE_KEYS+['method'], sort=False, dropna=False):
        base_keys = keys[:-1]
        ref = primary
        for field, value in zip(BASE_KEYS, base_keys):
            ref = ref[ref[field] == value]
        if len(ref) != len(group) or set(ref.replay) != set(group.replay):
            raise ValueError(f'Incomplete pairing to primary: {keys}')
        paired = group.merge(ref, on=BASE_KEYS+['replay'], suffixes=('_method', '_primary'),
                             validate='one_to_one')
        if not np.allclose(paired.truth_method, paired.truth_primary, rtol=1e-12,
                           atol=1e-12, equal_nan=True):
            raise ValueError(f'Mismatched paired scoring targets: {keys}')
        left = paired.rename(columns={name+'_method': name for name in ['status', 'identified', 'estimate', 'truth']})
        right = paired.rename(columns={name+'_primary': name for name in ['status', 'identified', 'estimate', 'truth']})
        good = _point_valid(left) & _point_valid(right)
        complete = bool(good.all())
        scored = paired.loc[good]
        delta = ((scored.estimate_method-scored.truth_method)**2
                 -(scored.estimate_primary-scored.truth_primary)**2).to_numpy()
        mean = float(delta.mean()) if len(delta) else np.nan
        se = float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta) > 1 else np.nan
        row = dict(zip(BASE_KEYS+['method'], keys)) | dict(
            comparator='primary', difference_direction='method MSE minus primary MSE',
            squared_unit=f'({keys[-2]})^2',
            n_attempted=len(paired), n_paired_evaluable=int(good.sum()),
            n_failed_or_unscorable=int((~good).sum()), complete=complete,
            mse_difference=mean if complete else np.nan,
            mse_difference_mc_low=mean-1.96*se if complete else np.nan,
            mse_difference_mc_high=mean+1.96*se if complete else np.nan,
            conditional_mse_difference=mean,
            conditional_mse_difference_mc_low=mean-1.96*se,
            conditional_mse_difference_mc_high=mean+1.96*se)
        for name in ['mse_difference', 'mse_difference_mc_low', 'mse_difference_mc_high',
                     'conditional_mse_difference', 'conditional_mse_difference_mc_low',
                     'conditional_mse_difference_mc_high']:
            row[name+'_cm2'] = 10000*row[name] if row['metric'] == 'lateral_deviation' and row['unit'] == 'm' else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def summarize(result_dir):
    result_dir = Path(result_dir)
    inputs, intervals, points = [], [], []
    for scope in SCOPES:
        ipath = result_dir/scope/'interval_replays.csv'
        ppath = result_dir/scope/'point_replays.csv'
        current_i, current_p = pd.read_csv(ipath), pd.read_csv(ppath)
        _validate_attempt_keys(current_i, 'rule', scope)
        _validate_attempt_keys(current_p, 'method', scope)
        if set(current_i.replay) != set(current_p.replay):
            raise ValueError(f'Interval and point replay sets differ: {scope}')
        inputs.extend([ipath, ppath])
        intervals.append(current_i)
        points.append(current_p)
    iframe, pframe = pd.concat(intervals, ignore_index=True), pd.concat(points, ignore_index=True)
    isummary, psummary = interval_summary(iframe), point_summary(pframe)
    comparisons = paired_mse_summary(pframe)
    outputs = {
        'interval_summary.csv': isummary,
        'point_summary.csv': psummary,
        'paired_mse_vs_primary.csv': comparisons,
    }
    for name, table in outputs.items():
        table.to_csv(result_dir/name, index=False)
    incomplete = int((~isummary.complete).sum()+(~psummary.complete).sum())
    manifest = dict(
        status='complete' if incomplete == 0 else 'complete_with_failed_or_unscorable_groups',
        summarizer_sha256=_sha(__file__), input_sha256={str(p): _sha(p) for p in inputs},
        output_sha256={name: _sha(result_dir/name) for name in outputs},
        interval_rows=len(iframe), point_rows=len(pframe),
        interval_groups=len(isummary), point_groups=len(psummary),
        paired_mse_groups=len(comparisons), incomplete_performance_groups=incomplete,
        interval_failed_or_unscorable_attempt_rows=int(isummary.n_failed_or_unscorable.sum()),
        point_failed_or_unscorable_attempt_rows=int(psummary.n_failed_or_unscorable.sum()),
        distinct_replays_by_scope={s: int(iframe[iframe.scope == s].replay.nunique()) for s in SCOPES},
        interpretation=[
            'Rows across methods, mixtures, metrics and controllers reuse replay draws; row counts are not independent experiments.',
            'Unconditional performance is withheld if any attempted replay is failed or unscorable.',
            'Conditional columns explicitly describe the evaluable subset, with all failure counts retained.',
            'Wilson intervals quantify Monte Carlo precision, not physical uncertainty or a confidence-coverage theorem.',
            'Paired MSE differences are method minus primary, in squared native units; lateral outcomes also include cm2.',
            'The high-speed target is a reweighting of the same new library, not an independent second library.'])
    manifest = _json_safe(manifest)
    (result_dir/'summary_manifest.json').write_text(
        json.dumps(manifest, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('result_dir')
    args = parser.parse_args()
    print(json.dumps(summarize(args.result_dir), indent=2, allow_nan=False))
