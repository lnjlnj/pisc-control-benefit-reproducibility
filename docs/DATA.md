# Data dictionary and provenance

## Regional measurement bank

Files are under `analysis/measurement/reproduction/data/`.

- `reference_features.npz`: `Q`, shape `(18, 6, 2, 4)`, metres. Axes: context, input pair, endpoint, OFF/BPC/SMC/PIB branch.
- `early_samples_100hz.npz`: `samples`, shape `(18, 6, 2, 27, 3)`. Early yaw-rate and longitudinal/lateral-acceleration streams. Channel scales and sample times are in `analysis/measurement/reproduction/protocol/analysis_plan.json` and `validation/src/replay_data.py`.
- `trajectories_100hz.npz`: `xy`, shape `(18, 6, 2, 4, 501, 2)`, metres. Longitudinal/lateral trajectories, 0–5 s at 100 Hz, used to propagate shared reference and observation errors before peak extraction.
- `validation_<region>.npz`: estimates, scales and source-decomposition arrays for 512 calibration plus 1024 validation draws.

Contexts follow vehicle, nominal speed, impact region. Region sets are explicit in the plan. Every evaluated regional sample selects three of six pairs in each of six contexts and executes one OFF and one ON branch per pair.

## Pooled 108-outcome and transfer bank

`vehicle_analysis/data/analysis_bank.npz` contains Q with shape `(3,18,6,2,4)` and E with shape `(6,3,18,6,2,9)`. The first Q axis is mismatch amplitude (low/medium/high); the first E axis is the feature layer (`imu1`, `imu2`, `noise`, `clock_plus`, `clock_minus`, `short80`). These tensors retain the precision produced by `analysis_common.primary`. Catalog NPZ files store the exact selections and assignments.

`vehicle_analysis/data/cached_errors.npz` aggregates per-directory errors without rounding. Each pooled scenario is `(256,8,7,3)`, using the seven method names defined by `observed_estimate.METHODS`; transfer is `(3,6,64,8,3,3)` for held vehicle, held input block, directory, assignment, method and controller. All folds are retained. [cache_provenance.json](cache_provenance.json) records the source digests and aggregation rule.

## Independent input bank

`validation/input_library/data/compatible/` has the same Q/sample/trajectory axes and additionally `additional_metrics.npz`. Yaw peak: absolute yaw rate from 200 ms to 5 s, degrees/s. Sideslip peak: absolute sideslip over the same interval among samples with speed >= 5 m/s, degrees. Missing eligible samples have explicit validity counts. The input seed is 2026120411; replay seed is 2026120421, phase 1. The standalone `angular` command uses balanced context weights and exact outcomes.

The lateral-response interval analysis uses this independent bank with original calibration frozen. `data/generalization/` retains every interval and point replay and the complete summaries. Balanced weights are 1/6 per context; high-speed weights are 1/9 for each 54 km/h context and 2/9 for each 66 km/h context. Both retain three selected pairs per context. The changed weights define another target on the same bank, not a new collision-input law.

The original-bank comparisons and stress tests use replay seed 2026120401, phase 1. The exclusion diagnostic uses seed 2026120421. Other calibration/validation settings are recorded in their analysis plans; catalog-based evaluations use their stored catalogs. The plans retain the chronology of analysis choices, including settings fixed after earlier results were inspected.

## Provenance transformations

CSV replay rows are gzip-compressed; public loaders reconstruct floating point numbers at their recorded CSV precision. Native extracted audit JSON is compressed without changing its bytes. Source/destination digests and transformations are listed in `provenance.json`; `manifest.json` verifies public files. Internal absolute installation paths have no role in portable calculations. Raw HDF5 sources and commercial installation dependencies are not shipped.

Generalization CSV archives preserve their complete source bytes without parsing, rounding, filtering or row selection. Their hashes and destinations are recorded in `data/generalization/provenance.json`.
