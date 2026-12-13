"""Explicit-path loading; no native scientific result is read at import time."""
from pathlib import Path
import numpy as np

METRICS = {
    'lateral_deviation': dict(unit='m', key='Q'),
    'postcontrol_yaw': dict(unit='deg/s', key='max_abs_yaw_rate_postcontrol_deg_s'),
    'postcontrol_sideslip': dict(unit='deg', key='max_abs_beta_postcontrol_speed_ge5ms_deg'),
}


def load_bank(bank_dir, allow_smoke_auxiliary=False):
    directory = Path(bank_dir)
    with np.load(directory/'reference_features.npz') as data:
        Q = data['Q']
    with np.load(directory/'early_samples_100hz.npz') as data:
        samples = data['samples']
    with np.load(directory/'trajectories_100hz.npz') as data:
        xy = data['xy']
    if Q.shape != (18, 6, 2, 4) or samples.shape != (18, 6, 2, 27, 3) or xy.shape != (18, 6, 2, 4, 501, 2):
        raise ValueError('Incompatible reference bank shapes')
    if not all(np.isfinite(a).all() for a in [Q, samples, xy]):
        raise ValueError('Nonfinite main bank')
    path = directory/'additional_metrics.npz'
    synthetic = False
    if path.exists():
        with np.load(path) as data:
            yaw = data[METRICS['postcontrol_yaw']['key']]
            beta = data[METRICS['postcontrol_sideslip']['key']]
            count = data['beta_valid_native_samples']
        if yaw.shape != Q.shape or beta.shape != Q.shape or count.shape != Q.shape:
            raise ValueError('Incompatible additional metric shapes')
        if not np.isfinite(yaw).all() or not np.array_equal(np.isnan(beta), count == 0):
            raise ValueError('Additional metric validity/count mismatch')
    elif allow_smoke_auxiliary:
        # Software fixtures only, not yaw or sideslip scientific measurements.
        yaw, beta = 2*Q + .1, .5*Q + .2
        beta = beta.copy()
        beta[0, 0, 0, 3] = np.nan  # Exercise missing fixed-target/observed-outcome handling.
        synthetic = True
    else:
        raise FileNotFoundError(path)
    return (Q, samples, xy), {
        'lateral_deviation': Q, 'postcontrol_yaw': yaw, 'postcontrol_sideslip': beta,
    }, dict(bank_directory=str(directory.resolve()), synthetic_smoke_auxiliary=synthetic)


def context_weights(contexts, mixture):
    groups = np.unique(contexts)
    if mixture == 'balanced':
        return np.full(len(groups), 1/len(groups))
    if mixture == 'high_speed_weighted':
        # Original context order: vehicle, speed (54 then 66), impact region.
        alpha = np.array([2/9 if (int(c)//3) % 2 else 1/9 for c in groups])
        if len(groups) != 6 or not np.isclose(alpha.sum(), 1):
            raise ValueError('High-speed mixture requires the six registered contexts')
        return alpha
    raise ValueError('Unknown target mixture')


def reference_target(metric_bank, context_ids, alpha):
    """Scoring only. Missing components do not silently change the target."""
    q = metric_bank[np.asarray(context_ids)]
    context_effects = (q[..., 0, None]-q[..., 1:]).mean(axis=(1, 2))
    return np.asarray(alpha) @ context_effects
