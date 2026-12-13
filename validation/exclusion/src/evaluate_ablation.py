"""Separate frozen in-sample diagnostic; never changes the primary method."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
VALIDATION_ROOT = ROOT.parent
sys.path.insert(0, str(VALIDATION_ROOT/'src'))
from replay_data import draw, ORIGINAL, PLAN
from observed_intervals import normalized_features, batched_slopes
from observed_intervals_weighted import _integer_labels

SEED, PHASE, COUNT = 2026120421, 1, 1024
SCOPES, SCENARIOS = ['rear', 'middle', 'front'], ['design', 'joint']
METHODS, CONTROLLERS = ['raw', 'primary', 'no_pair_exclusion'], ['BPC', 'SMC', 'PIB']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(create=False):
    dependencies = [Path(__file__), ROOT/'src/check_ablation.py']
    dependencies += [VALIDATION_ROOT/'src'/name for name in [
        'replay_data.py', 'observed_intervals.py', 'observed_intervals_weighted.py']]
    dependencies += [ORIGINAL/'protocol/analysis_plan.json',
                     VALIDATION_ROOT/'input_library/protocol/input_registration.json',
                     VALIDATION_ROOT/'protocol/generalization.json']
    protocol = dict(version=1, date='2026-12-04', seed=SEED, phase=PHASE, replays_per_region=COUNT,
        scopes=SCOPES, scenarios=SCENARIOS, methods=METHODS, contexts='balanced only; six equal weights',
        unchanged='Same nine features, selected-set normalization, separate OFF/ON slopes, within-context branch centering, feature-only slope EDF2 rule, 18 pairs and 36 executed outcomes.',
        changed='Primary excludes current pair: 17 records per arm. Diagnostic fits all 18 pairs once: 18 records per arm and current-pair response reuse.',
        interpretation='In-sample diagnostic, not an unbiased candidate. Differences include self-use and 18 versus 17 training records; do not attribute every difference exclusively to bias.',
        scoring='Exact physical finite-library target per bank/region/controller; no empirical calibration, interval, parameter selection or primary replacement.',
        banks='Original and freshly seeded native library separately; same replay draws and balanced targets, no pooling as independent libraries.',
        failure_policy='Retain every attempted row; incomplete all-attempt metrics are missing, with labeled conditional diagnostics.',
        hashes={str(p.resolve()): sha(p) for p in dependencies})
    path = ROOT/'protocol/frozen_extension.json'
    if path.exists():
        if json.loads(path.read_text()) != protocol:
            raise RuntimeError('Frozen extension changed; do not overwrite protocol')
    elif create:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(protocol, indent=2)+'\n', encoding='utf-8')
    else:
        raise RuntimeError('Freeze extension before scientific evaluation')
    return protocol


def predictions(E, y, off, contexts):
    """Observed-only API. Full fit differs solely in its exclusion mask."""
    E, y = np.asarray(E, float), np.asarray(y, float)
    n = len(E)
    off = _integer_labels(off, 'off', n, [0, 1])
    contexts = _integer_labels(contexts, 'contexts', n, np.arange(18))
    if E.shape != (18, 2, 9) or y.shape != (18, 2, 3) or not np.isfinite(E).all() or not np.isfinite(y).all():
        raise ValueError('Require the registered regional observed packet')
    groups, counts = np.unique(contexts, return_counts=True)
    if len(groups) != 6 or not np.all(counts == 3) or len(np.unique(groups % 3)) != 1:
        raise ValueError('Invalid regional allocation')
    z = normalized_features(E, contexts)
    exclusions = [(i,) for i in range(n)]+[()]
    beta = batched_slopes(z, y, off, contexts, exclusions).mean(axis=1)
    delta = z[:, 0]-z[:, 1]
    lo = np.einsum('ip,ipk->ik', delta, beta[:n])
    full = delta @ beta[-1]
    A = (1-2*off)[:, None]
    raw = A*(y[:, 0]-y[:, 1])
    contrasts = {'raw': raw, 'primary': raw-A*lo, 'no_pair_exclusion': raw-A*full}
    return dict(estimates={m: value.mean(axis=0) for m, value in contrasts.items()},
                correction_primary=lo, correction_no_pair_exclusion=full,
                contrasts=contrasts, full_slopes=beta[-1])


def load_input(source):
    if source == 'original':
        directory = ORIGINAL/'data'
        manifest_hash = None
    elif source == 'native':
        root = VALIDATION_ROOT/'input_library'
        manifest_path = root/'results/extraction_manifest.json'
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('status') != 'COMPLETE' or manifest.get('runs') != 864:
            raise RuntimeError('Complete native extraction required')
        directory = root/'data/compatible'
        for name, expected in manifest['npz_sha256'].items():
            if sha(directory/name) != expected:
                raise RuntimeError('Native extracted file changed: '+name)
        manifest_hash = sha(manifest_path)
    else:
        raise ValueError('Unknown source')
    filenames = ['reference_features.npz', 'early_samples_100hz.npz', 'trajectories_100hz.npz']
    keys = ['Q', 'samples', 'xy']
    arrays = []
    for filename, key in zip(filenames, keys):
        with np.load(directory/filename) as data:
            arrays.append(data[key])
    return tuple(arrays), dict(source=source, directory=str(directory),
        extraction_manifest_sha256=manifest_hash, hashes={name: sha(directory/name) for name in filenames})


def run_scope(scope, source, count, output):
    bank, _ = load_input(source)
    Q = bank[0][PLAN['scopes'][scope]]
    truth = (Q[..., 0, None]-Q[..., 1:]).mean(axis=(0, 1, 2))
    rows = []
    started = time.perf_counter()
    for b in range(count):
        packets = draw(bank, scope, b, seed=SEED, phase=PHASE)
        for scenario in SCENARIOS:
            p = packets[scenario]
            raw = ((1-2*p['off'])[:, None]*(p['y'][:, 0]-p['y'][:, 1])).mean(axis=0)
            values = {'raw': raw, 'primary': np.full(3, np.nan), 'no_pair_exclusion': np.full(3, np.nan)}
            status = {'raw': 'ok', 'primary': 'not_computed', 'no_pair_exclusion': 'not_computed'}
            try:
                values = predictions(**p)['estimates']
                status = {method: 'ok' for method in METHODS}
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                status.update(primary='numerical_failure:'+str(exc), no_pair_exclusion='numerical_failure:'+str(exc))
            for method in METHODS:
                for k, controller in enumerate(CONTROLLERS):
                    rows.append(dict(bank=source, scope=scope, scenario=scenario, replay=b,
                        controller=controller, method=method, estimate_m=values[method][k],
                        truth_m=truth[k], status=status[method]))
        if (b+1) % 256 == 0:
            print(source, scope, b+1, count, 'seconds', round(time.perf_counter()-started, 2), flush=True)
    pd.DataFrame(rows).to_csv(Path(output)/f'{scope}_replays.csv', index=False)
    return dict(scope=scope, elapsed_s=time.perf_counter()-started, rows=len(rows))


def summarize(output):
    output = Path(output)
    frame = pd.concat([pd.read_csv(output/f'{scope}_replays.csv') for scope in SCOPES], ignore_index=True)
    frame.to_csv(output/'replays.csv', index=False)
    summaries, comparisons = [], []
    group_keys = ['bank', 'scope', 'scenario', 'controller']
    for keys, group in frame.groupby(group_keys+['method'], sort=False):
        if group.replay.duplicated().any():
            raise ValueError('Duplicate attempted replay')
        good = (group.status == 'ok') & np.isfinite(group.estimate_m) & np.isfinite(group.truth_m)
        error = 100*(group.loc[good, 'estimate_m']-group.loc[good, 'truth_m'])
        complete = bool(good.all())
        stats = dict(bias_cm=float(error.mean()), rmse_cm=float(np.sqrt(np.mean(error**2))),
                     error_variance_cm2=float(np.var(error))) if len(error) else dict(bias_cm=np.nan, rmse_cm=np.nan, error_variance_cm2=np.nan)
        row = dict(zip(group_keys+['method'], keys)) | dict(n_attempted=len(group), n_evaluable=int(good.sum()),
            n_failed_or_unscorable=int((~good).sum()), complete=complete)
        row.update({key: value if complete else np.nan for key, value in stats.items()})
        row.update({'conditional_'+key: value for key, value in stats.items()})
        summaries.append(row)
        reference = frame[frame.method == 'primary']
        for key, value in zip(group_keys, keys[:-1]):
            reference = reference[reference[key] == value]
        pair = group.merge(reference, on=group_keys+['replay'], suffixes=('_method', '_primary'), validate='one_to_one')
        if len(pair) != len(group) or len(pair) != len(reference):
            raise ValueError('Unmatched attempted replays')
        np.testing.assert_allclose(pair.truth_m_method, pair.truth_m_primary, rtol=0, atol=1e-12)
        valid = ((pair.status_method == 'ok') & (pair.status_primary == 'ok') &
                 np.isfinite(pair.estimate_m_method) & np.isfinite(pair.estimate_m_primary) & np.isfinite(pair.truth_m_method))
        e = 100*(pair.loc[valid, 'estimate_m_method']-pair.loc[valid, 'truth_m_method'])
        p = 100*(pair.loc[valid, 'estimate_m_primary']-pair.loc[valid, 'truth_m_primary'])
        delta = e**2-p**2
        mean = float(delta.mean()) if len(delta) else np.nan
        se = float(delta.std(ddof=1)/np.sqrt(len(delta))) if len(delta)>1 else np.nan
        complete = bool(valid.all())
        comparisons.append(dict(zip(group_keys+['method'], keys)) | dict(
            comparator='primary', n_attempted=len(pair), n_evaluable=int(valid.sum()), complete=complete,
            mse_difference_cm2=mean if complete else np.nan,
            mse_difference_mc_low_cm2=mean-1.96*se if complete else np.nan,
            mse_difference_mc_high_cm2=mean+1.96*se if complete else np.nan,
            bias_difference_cm=float((e-p).mean()) if complete else np.nan,
            conditional_mse_difference_cm2=mean))
    pd.DataFrame(summaries).to_csv(output/'summary.csv', index=False)
    pd.DataFrame(comparisons).to_csv(output/'paired_mse_vs_primary.csv', index=False)
    report = dict(status='COMPLETE', attempt_rows=len(frame), summary_groups=len(summaries),
        incomplete_groups=sum(not row['complete'] for row in summaries),
        interpretation='No-pair-exclusion is an in-sample diagnostic, not a design-unbiased candidate; self-use and 18-versus-17 branch training counts change together. No interval or primary replacement is claimed.',
        output_hashes={name: sha(output/name) for name in ['replays.csv', 'summary.csv', 'paired_mse_vs_primary.csv']})
    (output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (output/'interpretation.txt').write_text(report['interpretation']+'\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--source', choices=['original', 'native'])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    if args.freeze:
        freeze(create=True)
        print('NO_PAIR_EXTENSION_FROZEN; evaluation not started')
        return
    if args.source is None or args.workers < 1 or (args.smoke and args.source != 'original'):
        raise ValueError('Select source; smoke only accepts original; workers must be positive')
    freeze(create=False)
    _, provenance = load_input(args.source)
    count = 4 if args.smoke else COUNT
    output = ROOT/'results'/('smoke' if args.smoke else args.source)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise RuntimeError('Refusing to overwrite existing results: '+str(output))
    runtime = dict(status='STARTED', source=args.source, count=count, seed=SEED, phase=PHASE,
        protocol_sha256=sha(ROOT/'protocol/frozen_extension.json'), input_provenance=provenance)
    (output/'runtime.json').write_text(json.dumps(runtime, indent=2)+'\n', encoding='utf-8')
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(3, args.workers)) as pool:
        jobs = [pool.submit(run_scope, scope, args.source, count, output) for scope in SCOPES]
        timings = [job.result() for job in jobs]
    report = summarize(output)
    runtime.update(status='COMPLETE', timings=timings, elapsed_s=time.perf_counter()-started,
                   result_report_sha256=sha(output/'report.json'))
    (output/'runtime.json').write_text(json.dumps(runtime, indent=2)+'\n', encoding='utf-8')
    print('COMPLETE', args.source, report['attempt_rows'], 'rows', round(runtime['elapsed_s'], 2), 'seconds', flush=True)


if __name__ == '__main__':
    main()
