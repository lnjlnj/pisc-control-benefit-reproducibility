"""Frozen new-library validation. Formal execution requires --run-full.

--smoke loads only the original bank, using labeled synthetic auxiliary fixtures
when old yaw/sideslip outcomes are unavailable. It never reads the new library.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys
import time

for _thread_setting in ['OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS']:
    os.environ.setdefault(_thread_setting, '1')
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t

HERE = Path(__file__).resolve().parents[1]
VALIDATION_ROOT = HERE.parent
sys.path.insert(0, str(VALIDATION_ROOT/'src'))
from replay_data import draw, ORIGINAL, PLAN as ORIGINAL_PLAN
from baseline_estimators import evaluate_baseline
from published_pfe import evaluate_pfe
from shared_load_data import load_bank, context_weights, reference_target, METRICS
from shared_fit import fit_primary, aggregate_fit

NATIVE = VALIDATION_ROOT/'input_library'
CONTROLLERS = ['BPC', 'SMC', 'PIB']
NUMERICAL_ERRORS = (ValueError, np.linalg.LinAlgError, FloatingPointError)


def read_plan():
    return json.loads((VALIDATION_ROOT/'protocol/generalization.json').read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_manifest():
    paths = list((HERE/'src').glob('*.py'))
    paths += [VALIDATION_ROOT/'src'/name for name in [
        'replay_data.py', 'observed_intervals.py', 'observed_intervals_weighted.py',
        'baseline_estimators.py', 'published_pfe.py']]
    paths += list((ORIGINAL/'vendor').rglob('*.py'))
    paths += [VALIDATION_ROOT/'protocol/generalization.json', ORIGINAL/'protocol/analysis_plan.json',
              NATIVE/'protocol/extraction_registration_v1.json']
    paths += [ORIGINAL/f'results/{s}/frozen_calibration.json' for s in read_plan()['scopes']]
    return dict(version=1, purpose='Frozen scoring code before new-library scientific evaluation',
        numpy_version=np.__version__, scipy_version=scipy.__version__, pandas_version=pd.__version__,
        hashes={str(p.resolve()): sha(p) for p in sorted(paths)})


def freeze_code(create=False):
    manifest = source_manifest()
    path = HERE/'protocol/code_hashes.json'
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise RuntimeError('Frozen scoring dependencies changed; do not overwrite the manifest')
    elif create:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    else:
        raise RuntimeError('Run --freeze after smoke/audit and before --run-full')
    return manifest


def check_native_ready():
    manifest_path = NATIVE/'results/extraction_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('status') != 'COMPLETE' or manifest.get('runs') != 864:
        raise RuntimeError('Complete extraction of all 864 trajectories required')
    directory = NATIVE/'data/compatible'
    files = ['reference_features.npz', 'early_samples_100hz.npz', 'trajectories_100hz.npz', 'additional_metrics.npz']
    hashes = {name: sha(directory/name) for name in files}
    if hashes != manifest['npz_sha256']:
        raise RuntimeError('Extracted bank hashes disagree with extraction manifest')
    plan = read_plan()
    for scope in plan['scopes']:
        if sha(ORIGINAL/f'results/{scope}/frozen_calibration.json') != plan['original_calibrations'][scope]:
            raise RuntimeError('Original calibration constants changed')
    return directory, dict(extraction_manifest_sha256=sha(manifest_path), npz_sha256=hashes)


def selected_indices(scope, replay, seed, phase):
    rng = np.random.default_rng(np.random.SeedSequence([seed, phase, replay]))
    blocks = np.concatenate([rng.choice(6, 3, replace=False) for _ in range(18)])
    contexts = np.repeat(np.arange(18), 3)
    take = np.isin(contexts, ORIGINAL_PLAN['scopes'][scope])
    return contexts[take], blocks[take]


def executed_metric(metric_bank, contexts, blocks, off):
    q = metric_bank[contexts, blocks]
    isoff = np.arange(2)[None, :] == off[:, None]
    arms = [np.where(isoff, 0, k) for k in [1, 2, 3]]
    return np.stack([np.take_along_axis(q, a[..., None], axis=-1)[..., 0] for a in arms], axis=-1)


def point_fit(packet, method, primary_fit=None):
    """Estimator layer: accepts only executed records, never metric truth."""
    y = packet['y']
    n, _, K = y.shape
    finite = np.isfinite(y).all(axis=(0, 1))
    contrasts = np.full((n, K), np.nan)
    statuses = np.full(K, 'missing_executed_outcome', dtype=object)
    diagnostics = dict(identified=False, rank=np.nan, condition=np.nan)
    if not finite.any():
        return contrasts, statuses, diagnostics
    p = dict(packet)
    p['y'] = y[..., finite]
    try:
        if method == 'primary' and primary_fit is not None and finite.all():
            contrasts[:] = primary_fit['contrasts']
            statuses[:] = 'ok'
            diagnostics['identified'] = True
        elif method == 'published_pfe':
            fitted = evaluate_pfe(**p)
            contrasts[:, finite] = fitted['pair_contrasts']
            statuses[finite] = fitted['status']
            diagnostics = {key: fitted[key] for key in ['identified', 'rank', 'condition']}
        else:
            fitted = evaluate_baseline(**p, method=method)
            contrasts[:, finite] = fitted['pair_contrasts']
            statuses[finite] = 'ok'
            diagnostics['identified'] = True
    except NUMERICAL_ERRORS as exc:
        statuses[finite] = 'numerical_failure:' + type(exc).__name__ + ':' + str(exc)
    return contrasts, statuses, diagnostics


def raw_statistics(packet, alpha):
    groups, counts = np.unique(packet['contexts'], return_counts=True)
    if not np.all(counts == 3):
        raise ValueError('Registered allocation requires three pairs per context')
    weights = alpha[np.searchsorted(groups, packet['contexts'])]/3
    R = (1-2*packet['off'])[:, None]*(packet['y'][:, 0]-packet['y'][:, 1])
    variance = sum(alpha[j]**2*np.var(R[packet['contexts'] == c], axis=0, ddof=1)/3
                   for j, c in enumerate(groups))
    point = weights @ R
    half = t.ppf(.975, 12)*np.sqrt(variance)
    return dict(estimate=point, variance=variance, lower=point-half, upper=point+half, weights=weights)


def append_rows(path, rows):
    if rows:
        pd.DataFrame(rows).to_csv(path, mode='a', header=not path.exists(), index=False)
        rows.clear()


def run_scope(scope, count, bank_dir, result_dir, smoke):
    plan = read_plan()
    bank, metric_banks, metadata = load_bank(bank_dir, allow_smoke_auxiliary=smoke)
    groups = np.array(ORIGINAL_PLAN['scopes'][scope])
    mixtures = {name: context_weights(groups, name) for name in plan['context_mixtures']}
    targets = {(metric, mixture): reference_target(q, groups, alpha)
               for metric, q in metric_banks.items() for mixture, alpha in mixtures.items()}
    calibrations = json.loads((ORIGINAL/f'results/{scope}/frozen_calibration.json').read_text())['calibrations']
    output = Path(result_dir)/scope
    output.mkdir(parents=True, exist_ok=True)
    interval_path, point_path = output/'interval_replays.csv', output/'point_replays.csv'
    if interval_path.exists() or point_path.exists():
        raise RuntimeError('Refusing to overwrite existing replay records: '+str(output))
    interval_rows, point_rows = [], []
    start = time.perf_counter()
    for b in range(count):
        packets = draw(bank, scope, b, seed=plan['replay_seed'], phase=plan['replay_phase'])
        for scenario in plan['scenarios']:
            packet = packets[scenario]
            fit, fit_failure = None, ''
            try:
                fit = fit_primary(**packet)
            except NUMERICAL_ERRORS as exc:
                fit_failure = 'numerical_failure:' + type(exc).__name__ + ':' + str(exc)
            aggregate = {}
            for mixture, alpha in mixtures.items():
                raw = raw_statistics(packet, alpha)
                a = aggregate_fit(fit, alpha) if fit is not None else None
                aggregate[mixture] = (raw, a)
                for method in ['raw', 'primary']:
                    if method == 'raw':
                        estimate, variance = raw['estimate'], raw['variance']
                        lower, upper = raw['lower'], raw['upper']
                        signed, covariance, status = variance, np.zeros(3), 'ok'
                    elif a is not None:
                        estimate, variance = a['estimate'], a['variance_base']
                        lower, upper = a['lower'], a['upper']
                        signed, covariance, status = a['variance_signed'], a['covariance_correction'], 'ok'
                    else:
                        estimate = variance = lower = upper = signed = covariance = np.full(3, np.nan)
                        status = fit_failure
                    original_method = 'raw' if method == 'raw' else 'armwise_raw'
                    frozen = calibrations['design' if scenario == 'design' else 'joint'][original_method]
                    rules = {
                        method + ('_observed_t' if method == 'raw' else '_observed_double_t'): (lower, upper),
                        method + '_original_frozen_simulation_calibration': (
                            estimate-np.array(frozen['bias_m'])-np.sqrt(variance)*np.array(frozen['upper_score']),
                            estimate-np.array(frozen['bias_m'])-np.sqrt(variance)*np.array(frozen['lower_score']))}
                    truth = targets[('lateral_deviation', mixture)]
                    for rule, (lo, hi) in rules.items():
                        for k, controller in enumerate(CONTROLLERS):
                            interval_rows.append(dict(scope=scope, scenario=scenario, mixture=mixture,
                                replay=b, controller=controller, metric='lateral_deviation', unit='m', rule=rule,
                                estimate=estimate[k], truth=truth[k], lower=lo[k], upper=hi[k], status=status,
                                variance_base=variance[k], variance_signed=signed[k], covariance_correction=covariance[k]))
            if scenario in ['design', 'joint']:
                for method in plan['methods']:
                    contrasts, statuses, diagnostic = point_fit(packet, method, primary_fit=fit)
                    for mixture in mixtures:
                        weights = aggregate[mixture][0]['weights']
                        estimates = weights @ contrasts
                        for k, controller in enumerate(CONTROLLERS):
                            point_rows.append(dict(scope=scope, scenario=scenario, mixture=mixture, replay=b,
                                controller=controller, metric='lateral_deviation', unit='m', method=method,
                                estimate=estimates[k], truth=targets[('lateral_deviation', mixture)][k],
                                status=statuses[k], **diagnostic,
                                weighted_pfe_extension=method == 'published_pfe' and mixture != 'balanced'))
        # Additional metrics: exact native executed outcomes, clean early features,
        # point estimates only; never use lateral-response interval calibration.
        clean = packets['design']
        contexts, blocks = selected_indices(scope, b, plan['replay_seed'], plan['replay_phase'])
        if not np.array_equal(contexts, clean['contexts']):
            raise AssertionError('Auxiliary selection differs from main replay')
        auxiliary = ['postcontrol_yaw', 'postcontrol_sideslip']
        all_y = np.concatenate([executed_metric(metric_banks[m], contexts, blocks, clean['off']) for m in auxiliary], axis=-1)
        packet = dict(clean)
        packet['y'] = all_y
        for method in plan['methods']:
            contrasts, statuses, diagnostic = point_fit(packet, method)
            for mixture, alpha in mixtures.items():
                weights = alpha[np.searchsorted(groups, contexts)]/3
                estimates = weights @ contrasts
                for mi, metric in enumerate(auxiliary):
                    for k, controller in enumerate(CONTROLLERS):
                        j = mi*3+k
                        truth = targets[(metric, mixture)][k]
                        status = statuses[j] if np.isfinite(truth) else 'target_missing:' + str(statuses[j])
                        point_rows.append(dict(scope=scope, scenario='exact_native', mixture=mixture, replay=b,
                            controller=controller, metric=metric, unit=METRICS[metric]['unit'], method=method,
                            estimate=estimates[j], truth=truth, status=status, **diagnostic,
                            weighted_pfe_extension=method == 'published_pfe' and mixture != 'balanced'))
        if (b+1) % 128 == 0 or b+1 == count:
            append_rows(interval_path, interval_rows)
            append_rows(point_path, point_rows)
            print(scope, b+1, count, 'elapsed_s', round(time.perf_counter()-start, 2), flush=True)
    report = dict(scope=scope, status='COMPLETE', replays=count, elapsed_s=time.perf_counter()-start,
                  metadata=metadata, interval_sha256=sha(interval_path), point_sha256=sha(point_path))
    (output/'completion.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', action='store_true')
    action.add_argument('--smoke', action='store_true')
    action.add_argument('--run-full', action='store_true')
    action.add_argument('--summarize-only', action='store_true')
    parser.add_argument('--bank-dir', type=Path)
    parser.add_argument('--count', type=int, default=2, help='Smoke count only, at most 8')
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError('--workers must be positive')
    if args.freeze:
        freeze_code(create=True)
        print('SCORING_CODE_FROZEN; formal evaluation was not started')
        return
    if args.summarize_only:
        from summarize_native import summarize
        summarize(args.output or HERE/'results/native_validation')
        return
    plan = read_plan()
    if args.smoke:
        directory = (args.bank_dir or ORIGINAL/'data').resolve()
        if directory != (ORIGINAL/'data').resolve() or not 1 <= args.count <= 8:
            raise ValueError('Smoke must use the original bank and 1--8 replays')
        count = args.count
        result_dir = args.output or HERE/'results/smoke'
        provenance = dict(mode='SMOKE_ONLY', old_bank_override=str(directory),
                          auxiliary='Synthetic smoke fixtures if old auxiliary metrics are absent; no scientific interpretation.')
    else:
        freeze_code(create=False)
        directory, provenance = check_native_ready()
        if args.bank_dir is not None:
            raise ValueError('Formal bank path is fixed by the extraction manifest')
        count = plan['replays_per_region']
        result_dir = args.output or HERE/'results/native_validation'
        provenance['mode'] = 'FORMAL_NEW_FINITE_LIBRARY_VALIDATION'
    result_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = result_dir/'runtime_manifest.json'
    if runtime_path.exists():
        raise RuntimeError('Output already initialized; choose a new smoke output or inspect formal partial records')
    provenance.update(status='STARTED', count=count, seed=plan['replay_seed'], phase=plan['replay_phase'],
                      scoring_plan_sha256=sha(VALIDATION_ROOT/'protocol/generalization.json'),
                      code_manifest_sha256=sha(HERE/'protocol/code_hashes.json') if (HERE/'protocol/code_hashes.json').exists() else None)
    runtime_path.write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    started = time.perf_counter()
    if args.workers == 1:
        reports = [run_scope(s, count, directory, result_dir, args.smoke) for s in plan['scopes']]
    else:
        with ProcessPoolExecutor(max_workers=min(3, args.workers)) as pool:
            jobs = [pool.submit(run_scope, s, count, directory, result_dir, args.smoke) for s in plan['scopes']]
            reports = [job.result() for job in jobs]
    from summarize_native import summarize
    summarize(result_dir)
    provenance.update(status='COMPLETE', elapsed_s=time.perf_counter()-started, scopes=reports)
    runtime_path.write_text(json.dumps(provenance, indent=2)+'\n', encoding='utf-8')
    print('COMPLETE', provenance['mode'], 'seconds', round(provenance['elapsed_s'], 2), flush=True)


if __name__ == '__main__':
    main()
