# Independent-input replay and frozen calibration

The registered input seed 2026120411 produced 216 new endpoints and 864 trajectories under the same nominal medium-amplitude input law and CarSim model. None of the endpoint physical-input tuples duplicates the original medium-amplitude library. This is an additional finite simulation library. It is not a new vehicle model or physical crash-test dataset.

The original calibration files are checked against the SHA-256 digests in `validation/protocol/generalization.json` before reproduction. Calibration bias and quantiles remain fixed. The estimation procedure fits its response models to each replay's executed records, with no tuning or method selection using evaluation outcomes. Complete reference branches define the library-specific target only in the scoring layer.

## Commands

```sh
python -B reproduce.py generalization --output outputs/generalization --workers 3
python -B reproduce.py generalization-summary --output outputs/generalization_summary
python -B reproduce.py generalization-smoke --output outputs/generalization_smoke --workers 1
```

The full command generates 1024 replays per region using replay seed 2026120421 and phase 1. The summary command recalculates results from all archived attempts without refitting. The smoke command uses three replays per region, is labelled `SOFTWARE_SMOKE_NOT_SCIENTIFIC`, and uses actual supplied derived arrays rather than synthetic outcomes.

## Targets and measurements

Each region has six vehicle/speed contexts. Both analyses select three of six pairs per context and execute one OFF and one ON branch per selected pair: 18 pairs, 36 outcomes per controller.

- `balanced`: each context weight is 1/6.
- `high_speed_weighted`: each 54 km/h context has weight 1/9; each 66 km/h context has weight 2/9. The total weight becomes 1/3 versus 2/3. This changes the target mixture only; it uses the same input bank, replay selections and fitting procedure.

The eight scenarios are `design`, `joint`, `clock`, `clock_interp`, `reference_bias`, `differential_reference`, `noise_x3`, and `clock_drift`. Their measurement perturbations are defined by `validation/src/replay_data.py` and the analysis protocol. The design scenario uses original design calibration; every other scenario uses original joint calibration.

## Complete outputs

| File under `data/generalization/` | Contents |
|---|---|
| `interval_summary.csv` | All 576 groups: 3 regions × 8 scenarios × 2 mixtures × 3 controllers × 4 interval rules |
| `point_summary.csv` | All registered point methods, including rank/identification and complete-attempt status diagnostics |
| `paired_mse_vs_primary.csv` | Registered paired comparisons with the primary estimator |
| `<region>/interval_replays.csv.gz` | Every interval attempt; all 589824 rows across the three regions |
| `<region>/point_replays.csv.gz` | Every point-estimation attempt, including angular metrics, both mixtures and all registered methods |
| `input_registration.json` | Original pre-run input-library registration |
| `provenance.json` | Source hashes, input overlap check, calibration/data checks and lossless compression provenance |

The four interval rules are raw executed-record t, raw original frozen simulation calibration, primary executed-record double-exclusion t, and primary original frozen simulation calibration. The seven point methods are evaluated in `design` and `joint`; exact angular outcomes also retain all seven methods. The remaining six stress scenarios have the registered raw/primary interval evaluations, not invented seven-method comparisons.

All source CSV bytes are retained under lossless gzip compression. Summary columns distinguish complete-attempt results from conditional diagnostics if failures occur. No rows are removed for low coverage or unfavorable error. In the joint scenario, the primary executed-record interval covers 97.2%–98.1% at the rear-side balanced target but 92.5%–94.2% at the mid-side balanced target. Original frozen calibration covers 95.7%–97.0% at the rear-side balanced target and 94.0%–95.3% at its high-speed-weighted target. These differences are part of the released result, not a universal coverage guarantee.
