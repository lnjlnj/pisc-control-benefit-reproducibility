from pathlib import Path
import json
import numpy as np
import pandas as pd
import argparse
ap=argparse.ArgumentParser(description='Compare completed reproduction output folders with archived scientific results')
ap.add_argument('--runs',type=Path,required=True,help='Directory containing observed_validation, original, angular, pooled, transfer, exclusion and summary_final output folders')
P=ap.parse_args().runs.resolve()
R=Path(__file__).resolve().parents[1]
checks=[]
def check(name,a,b,tol=1e-9):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float)
    assert a.shape==b.shape,(name,a.shape,b.shape)
    assert np.allclose(a,b,rtol=tol,atol=tol,equal_nan=True), (name,float(np.nanmax(abs(a-b))))
    checks.append(dict(name=name,values=a.size,max_absolute_difference=float(np.nanmax(abs(a-b))) if a.size else 0))
def csv(name,new,old,keys):
    a=pd.read_csv(new).sort_values(keys).reset_index(drop=True);b=pd.read_csv(old).sort_values(keys).reset_index(drop=True)
    assert a[keys].equals(b[keys]),name
    cols=[c for c in a.select_dtypes(include='number').columns if c in b.columns]
    check(name,a[cols],b[cols])

csv('angular all 36 summaries',P/'angular/angular_summary.csv',P/'summary_final/angular_summary.csv',['scope','metric','controller','method'])
for name in ['interval_summary','baseline_summary','regional_summary','raw_interval_summary','pfe_summary','pfe_comparisons','primary_interval_center_summary']:
    keys={'interval_summary':['scope','scenario','controller','rule'],'baseline_summary':['scope','scenario','controller','method'],'regional_summary':['scope','scenario','controller','method'],'raw_interval_summary':['scope','scenario','controller','rule'],'pfe_summary':['scope','scenario','controller'],'pfe_comparisons':['scope','scenario','controller','comparator'],'primary_interval_center_summary':['scope','scenario','controller','rule']}[name]
    a=pd.read_csv(P/f'observed_validation/results/{name}.csv');b=pd.read_csv(R/f'validation/results/{name}.csv.gz')
    actualkeys=[c for c in keys if c in a.columns and c in b.columns]
    # Retain all string grouping columns (e.g. method names in paired comparison tables).
    actualkeys=list(dict.fromkeys(actualkeys+[c for c in a.select_dtypes(include='object').columns if c in b.columns]))
    csv('observed-validation '+name,P/f'observed_validation/results/{name}.csv',R/f'validation/results/{name}.csv.gz',actualkeys)
for s in ['rear','middle','front']:
    new=np.load(P/f'original/{s}_replays.npz');old=np.load(R/f'analysis/measurement/reproduction/data/validation_{s}.npz')
    for key in ['estimates','scales','components','truth']:check('original '+s+' '+key,new[key],old[key])
for command,filename in [('pooled','correction_primary.json'),('transfer','transfer.json')]:
    a=json.loads((P/command/'results'/filename).read_text())['rows'];b=json.loads((R/'vehicle_analysis/results'/filename).read_text())['rows']
    for key in ['mse_m2','rmse_cm','bias_cm']:check(command+' '+key,[r[key] for r in a],[r[key] for r in b])
csv('exclusion all regional summaries',P/'exclusion/summary.csv',R/'validation/exclusion/results/original/summary.csv.gz',['bank','scope','scenario','method','controller'])
report={'status':'passed','checks':checks,'total_numeric_values':sum(c['values'] for c in checks),'tolerance':1e-9}
(P/'numerical_comparison.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
