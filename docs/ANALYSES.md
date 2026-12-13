# Analysis guide

Run commands from the repository root with the pinned dependencies installed. Each action accepts `--output` to keep generated results separate from supplied data. The command `python -B reproduce.py verify` checks packaged files before analysis.

| Analysis | Data and implementation | Command |
|---|---|---|
| Regional measurement-error evaluation | Recorded streams, frozen calibration and `analysis/measurement/reproduction/src/regional_evaluation.py` | `python -B reproduce.py original` |
| Executed-record intervals and same-budget estimator comparisons | `validation/src/observed_intervals.py`, `baseline_estimators.py`, `published_pfe.py`; supplied regional records | `python -B reproduce.py observed-validation --workers 3` |
| Fixed-calibration observation-error stress tests | `validation/src/replay_data.py` and `validation/protocol/observed_validation.json` | `python -B reproduce.py observed-validation --workers 3` |
| Pair-exclusion diagnostic | `validation/exclusion/src/evaluate_ablation.py` | `python -B reproduce.py exclusion` |
| Pooled 108-outcome estimation | `vehicle_analysis/data/analysis_bank.npz`, replay catalog and `vehicle_analysis/src/evaluate.py` | `python -B reproduce.py pooled` |
| Vehicle and input-block holdouts | The same outcome/feature tensors and `vehicle_analysis/protocol/transfer_catalog.npz` | `python -B reproduce.py transfer` |
| Pooled feature and measurement scenarios | Eight scenario error tensors and the recorded feature layers | `python -B reproduce.py pooled --scenario noise` (or another supported scenario) |
| Vehicle, impact, tire and integration-step characterization | Extracted metrics in `vehicle_analysis/data/audit/` and the associated analysis modules | `python -B reproduce.py characterization` |
| Mass and inertia interventions | `mass_inertia/data/audit/mechanism_outcomes.json.gz` and `mass_inertia/src/analyze_mechanism.py` | `python -B reproduce.py mass-inertia` |
| Angular outcome estimation | Independent 216-endpoint/864-trajectory bank; post-control yaw and sideslip peaks | `python -B reproduce.py angular` |
| Independent-input interval evaluation | `validation/input_library/data/compatible/`, original frozen calibration and `validation/protocol/generalization.json` | `python -B reproduce.py generalization --workers 3` |
| Reaggregate all independent-input attempts | Complete compressed replay records in `data/generalization/` | `python -B reproduce.py generalization-summary` |
| Reaggregate other archived evaluations | Regional, pooled, transfer and angular caches | `python -B reproduce.py summary` |
| Render numerical result plots | Supplied derived arrays and analysis outputs | `python -B reproduce.py figures` |
| Check software execution on a small sample | Supplied recorded data and the same estimator paths | `python -B reproduce.py smoke`; `python -B reproduce.py generalization-smoke --workers 1` |

The pooled and transfer catalogs preserve the exact selections and assignments used to create the stored errors. Summary actions recompute metrics from those records without choosing favorable folds. Characterization uses extracted simulation results; generating fresh trajectories requires a compatible CarSim installation.

Independent-input outputs include `data/generalization/interval_summary.csv` (576 groups), `point_summary.csv`, `paired_mse_vs_primary.csv`, and each region's complete compressed replay records. The higher-speed weights define a different target on the same bank; they do not change pair selection or the physical-input generation law. Undercoverage and unfavorable comparisons remain in the outputs. See [GENERALIZATION.md](GENERALIZATION.md) for the design and [DATA.md](DATA.md) for arrays, units and provenance.

The mathematical notes [interval_derivation.tex](interval_derivation.tex) and [weighted_interval_notes.tex](weighted_interval_notes.tex) describe the executed-record variance and fixed-weight extension. Their implementation checks are `validation/src/check_variance_identity.py` and `validation/src/check_weighted_variance_identity.py`. Measured computing times are recorded in `validation/results/computational_cost.json` and depend on the original hardware and environment.

[VALIDATION.json](VALIDATION.json) and [GENERALIZATION_VALIDATION.json](GENERALIZATION_VALIDATION.json) retain the actual command results and numerical comparisons. These are records of completed checks, not timings or accuracy claims for a later environment.

[RUNTIME_VALIDATION.json](RUNTIME_VALIDATION.json) records portable command checks, comparisons with the complete stored summaries and data-integrity checks.
