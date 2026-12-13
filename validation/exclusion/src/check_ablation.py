"""Original-bank software checks; never reads new native scientific results."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent/'src'))
from observed_intervals_weighted import observed_interval
from replay_data import draw
from evaluate_ablation import predictions, load_input


def main():
    bank, _ = load_input('original')
    max_difference = 0.
    self_use = []
    for scope in ['rear', 'middle', 'front']:
        packets = draw(bank, scope, 6, seed=2026120421, phase=1)
        for scenario in ['design', 'joint']:
            packet = packets[scenario]
            new = predictions(**packet)
            old = observed_interval(**packet)
            error = float(np.max(abs(new['estimates']['primary']-old['estimate'])))
            max_difference = max(max_difference, error)
            assert error < 1e-11
            altered = dict(packet)
            altered['y'] = packet['y'].copy()
            altered['y'][0, 0] += 1.
            changed = predictions(**altered)
            assert np.array_equal(new['correction_primary'][0], changed['correction_primary'][0])
            influence = float(np.max(abs(new['correction_no_pair_exclusion'][0]-changed['correction_no_pair_exclusion'][0])))
            assert influence > 1e-10
            self_use.append(influence)
    report = dict(status='PASS', old_bank_only=True, primary_max_absolute_difference=max_difference,
        current_pair_outcome_invariance_primary=True, diagnostic_self_use_confirmed=True,
        full_fit_current_pair_influences=self_use)
    output = ROOT/'reports/software_check.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
