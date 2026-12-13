# PISC control-benefit reproducibility

Python code and simulation-derived data for evaluating control benefit under nonrepeatable impact inputs. The analyses cover paired adjustment, measurement-error propagation, uncertainty intervals, estimator comparisons, vehicle/input holdouts and validation on independently sampled inputs.

## Quick start

Use Python 3.11 and run commands from the repository root:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B reproduce.py verify
python -B reproduce.py smoke --output outputs/smoke
python -B reproduce.py summary --output outputs/summary
```

Choose a new output directory for each run. `verify` checks file hashes. `smoke` runs three replays per region to check the software path. `summary` recomputes full statistics from stored replay records without refitting the estimators.

## Run an analysis

```sh
python -B reproduce.py original --output outputs/regional --workers 3
python -B reproduce.py observed-validation --output outputs/intervals --workers 3
python -B reproduce.py exclusion --output outputs/exclusion --workers 3
python -B reproduce.py angular --output outputs/angular --workers 3
python -B reproduce.py generalization --output outputs/generalization --workers 3
python -B reproduce.py generalization-summary --output outputs/generalization_summary
python -B reproduce.py pooled --output outputs/pooled
python -B reproduce.py transfer --output outputs/transfer
python -B reproduce.py figures --output outputs/figures
python -B reproduce.py characterization --output outputs/characterization
python -B reproduce.py mass-inertia --output outputs/mass_inertia
```

| Command | Calculation |
|---|---|
| `original` | Regional calibration and validation: 512 calibration draws and 1024 validation draws per region |
| `observed-validation` | Executed-record intervals, same-budget estimators and eight measurement scenarios; 1024 replays per region |
| `exclusion` | Pair-excluded versus full-sample fitting |
| `angular` | Peak yaw-rate and sideslip benefit estimates from exact simulated outcomes |
| `generalization` | Independent-input validation with frozen calibration and two target mixtures |
| `generalization-summary` | Reaggregates every stored independent-input replay |
| `pooled` | Three-region estimation with 108 executed outcomes; supports measurement scenarios |
| `transfer` | Vehicle/input holdouts with 96 source and 12 target outcomes |
| `figures` | Plots and numerical tables from stored regional results |
| `characterization` | Input-factor, tire-parameter and integration-step sensitivity |
| `mass-inertia` | Mass and yaw-inertia sensitivity from extracted run outcomes |

Full runs use the stored seeds, sampling budgets and analysis rules. BLAS uses one thread per worker. Each output directory contains a `run.json` status and timing record. See [the analysis guide](docs/ANALYSES.md) for implementations and files.

## Data and code

- `analysis/measurement/`: regional measurement propagation, calibration, data and plotting.
- `validation/`: intervals, estimator comparisons, pair exclusion and independent-input evaluation.
- `vehicle_analysis/`: pooled estimation, vehicle/input holdouts and input characterization.
- `mass_inertia/`: intervention outcomes and sensitivity calculations.
- `data/`: complete angular and independent-input replay records and summaries.
- `examples/`: observed-record estimator interface and example inputs.
- `docs/`: data dictionary, analysis guide, interval derivations and validation records.
- `manifest.json`: file hashes; `provenance.json`: dataset origins and processing.

Regional and independent-input analyses use 18 selected pairs and 36 executed outcomes per controller. The independent bank contains 216 input endpoints and 864 trajectories under the same nominal input law, with no exact physical-input tuple shared with the reference medium-amplitude bank. Speed weighting changes the target weights while retaining the same bank and three selected pairs per context. Pooled and transfer analyses have separate targets and budgets.

Estimator functions use executed outcomes and early-response features. Complete reference branches are used separately to score estimates. All registered comparisons are retained, including low coverage and increased error. See [the data dictionary](docs/DATA.md) for shapes, units and seeds, and [the independent-input guide](docs/GENERALIZATION.md) for complete outputs.

## Simulation inputs

Statistical analyses run without CarSim using the supplied derived observations. Native trajectory generation requires CarSim 2024.1 and matching vehicle and experiment settings. Commercial solver binaries, licenses, installed vehicle databases and the complete raw simulation campaign are not included. These observations come from simulation.

## Citation and license

`CITATION.cff` identifies this software repository. No software or data redistribution license has been specified. Python dependencies retain their respective licenses.
